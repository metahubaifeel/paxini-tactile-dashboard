#!/usr/bin/env python3
"""Screenshot a live page with headless Chrome over the DevTools protocol.

Why: the dashboard is a streaming page, so a screenshot has to be taken a few
seconds after load (once SSE samples have arrived).  Chrome's plain --screenshot
fires at the load event, and grabbing the desktop from X does not work when the
session is idle/frozen.  So we drive headless Chrome via CDP with a tiny
stdlib-only WebSocket client.

    python3 tools/shot.py URL OUT.png [--wait 6] [--width 1560] [--height 1000]

No extra Python packages: socket + base64 + hashlib only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request


class WS:
    """Minimal RFC6455 client: text frames out, JSON payloads in."""

    def __init__(self, url: str) -> None:
        assert url.startswith("ws://")
        hostport, _, path = url[5:].partition("/")
        host, _, port = hostport.partition(":")
        self.sock = socket.create_connection((host, int(port or 80)), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET /{path} HTTP/1.1\r\n"
            f"Host: {hostport}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("websocket handshake failed")
            buf += chunk
        head, _, rest = buf.partition(b"\r\n\r\n")
        if b"101" not in head.split(b"\r\n")[0]:
            raise RuntimeError(f"websocket handshake rejected: {head!r}")
        self._buf = bytearray(rest)

    def send(self, text: str) -> None:
        payload = text.encode()
        header = bytearray([0x81])  # FIN + text
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", n)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", n)
        mask = os.urandom(4)
        header += mask
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _fill(self, n: int) -> None:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("socket closed")
            self._buf += chunk

    def recv(self) -> str:
        while True:
            self._fill(2)
            b0, b1 = self._buf[0], self._buf[1]
            length = b1 & 0x7F
            pos = 2
            if length == 126:
                self._fill(4)
                length = struct.unpack(">H", self._buf[2:4])[0]
                pos = 4
            elif length == 127:
                self._fill(10)
                length = struct.unpack(">Q", self._buf[2:10])[0]
                pos = 10
            if b1 & 0x80:  # masked from server: unmask
                self._fill(pos + 4 + length)
                mask = self._buf[pos:pos + 4]
                payload = bytes(
                    c ^ mask[i % 4] for i, c in enumerate(self._buf[pos + 4:pos + 4 + length])
                )
                del self._buf[:pos + 4 + length]
            else:
                self._fill(pos + length)
                payload = bytes(self._buf[pos:pos + length])
                del self._buf[:pos + length]
            opcode = b0 & 0x0F
            if opcode == 0x1:
                return payload.decode()
            if opcode == 0x8:
                raise RuntimeError("websocket closed by peer")
            # ignore ping/pong/binary


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def shot(url: str, out: str, wait: float, width: int, height: int, pre_eval: str | None = None) -> None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise SystemExit("google-chrome not found")
    port = free_port()
    profile = tempfile.mkdtemp(prefix="cdp-shot-")
    proc = subprocess.Popen(
        [
            chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
            "--no-first-run", "--no-default-browser-check",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={profile}",
            f"--window-size={width},{height}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ws_url = None
        deadline = time.time() + 20
        while time.time() < deadline and ws_url is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                    targets = json.load(r)
                for t in targets:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        ws_url = t["webSocketDebuggerUrl"]
                        break
            except Exception:
                time.sleep(0.3)
        if not ws_url:
            raise SystemExit("could not reach Chrome DevTools endpoint")

        ws = WS(ws_url)
        msg_id = 0

        def call(method: str, params: dict | None = None) -> dict:
            nonlocal msg_id
            msg_id += 1
            mine = msg_id
            ws.send(json.dumps({"id": mine, "method": method, "params": params or {}}))
            while True:
                msg = json.loads(ws.recv())
                if msg.get("id") == mine:
                    if "error" in msg:
                        raise RuntimeError(f"{method}: {msg['error']}")
                    return msg.get("result", {})

        call("Emulation.setDeviceMetricsOverride", {
            "width": width, "height": height, "deviceScaleFactor": 1, "mobile": False,
        })
        call("Page.enable")
        call("Page.navigate", {"url": url})
        time.sleep(wait)
        if pre_eval:
            call("Runtime.evaluate", {"expression": pre_eval, "returnByValue": True})
            time.sleep(1.2)  # let the next frames render with the new state
        res = call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        data = base64.b64decode(res["data"])
        with open(out, "wb") as f:
            f.write(data)
        print(f"wrote {out} ({len(data) // 1024} KB)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--wait", type=float, default=6.0, help="seconds to let SSE data arrive")
    ap.add_argument("--width", type=int, default=1560)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--eval", dest="pre_eval", default=None,
                    help="JS to run before the capture (e.g. switch a view mode)")
    args = ap.parse_args()
    shot(args.url, args.out, args.wait, args.width, args.height, args.pre_eval)
    return 0


if __name__ == "__main__":
    sys.exit(main())

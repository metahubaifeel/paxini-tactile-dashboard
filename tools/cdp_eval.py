#!/usr/bin/env python3
"""Evaluate a JS expression in a live page (headless Chrome + CDP)."""
from __future__ import annotations
import argparse, base64, json, shutil, subprocess, sys, tempfile, time, urllib.request
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from shot import WS, free_port

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("expr")
    ap.add_argument("--wait", type=float, default=5.0)
    args = ap.parse_args()
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    port = free_port(); profile = tempfile.mkdtemp(prefix="cdp-eval-")
    proc = subprocess.Popen([chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
        f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
        "--window-size=1400,900", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ws_url = None; deadline = time.time() + 20
        while time.time() < deadline and not ws_url:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                    for t in json.load(r):
                        if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                            ws_url = t["webSocketDebuggerUrl"]; break
            except Exception:
                time.sleep(0.3)
        ws = WS(ws_url); mid = 0
        def call(method, params=None):
            nonlocal mid; mid += 1; mine = mid
            ws.send(json.dumps({"id": mine, "method": method, "params": params or {}}))
            while True:
                msg = json.loads(ws.recv())
                if msg.get("id") == mine:
                    return msg.get("result", {})
        call("Page.enable"); call("Page.navigate", {"url": args.url}); time.sleep(args.wait)
        res = call("Runtime.evaluate", {"expression": args.expr, "returnByValue": True, "awaitPromise": True})
        val = res.get("result", {}).get("value")
        print(json.dumps(val, ensure_ascii=False, indent=2) if isinstance(val, (dict, list)) else val)
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill()
        shutil.rmtree(profile, ignore_errors=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())

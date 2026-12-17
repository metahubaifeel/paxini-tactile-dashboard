#!/usr/bin/env python3
"""PaXini GEN3 tactile board — live browser dashboard + control API.

    python3 serve.py            # live board on /dev/ttyACM1
    ./run.sh                    # same thing
    python3 serve.py --demo     # synthetic data, no hardware

What it computes from the AA56 auto-push stream (2 modules x 85 points here):

  * per-point 3-axis force field   Fx int8 / Fy int8 / Fz uint8, 1 LSB = 0.1 N
  * 6-axis wrench per module       F = sum(f_i),  M = sum(r_i x f_i)   [N, N*mm]
  * contact blobs                  connected components above a threshold,
                                   with centroid / peak / force / velocity (tracked)
  * centre of pressure (COP)       fz-weighted centroid of the whole pad
  * slip risk                      |Fxy| / Fz  (friction-cone ratio)
  * sensor health                  noise floor, saturation, active taxels

HTTP
----
    GET  /                    dashboard (web/index.html + style.css + app.js)
    GET  /static/<file>       static assets
    GET  /meta                device, layout, point geometry, dimensions
    GET  /history             last ~16 s of per-module aggregates (chart backfill)
    GET  /events              Server-Sent Events, one JSON sample per frame
    GET  /api/latest          latest full sample (wrench, contacts, cop, slip, health)
    GET  /rezero              capture the current resting state as the new zero
    GET  /record/start|stop|status|download|csv
    GET  /replay/list|start|stop
    GET  /healthz

Only the Python standard library plus numpy / pyserial are used.
"""

from __future__ import annotations

import argparse
import collections
import json
import queue
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np

from paxini_link import (
    BAUDRATE,
    DEFAULT_PORT,
    PaxiniLink,
    module_name,
    point_positions,
)

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
RECORDINGS = ROOT / "recordings"

DEFAULT_HTTP_PORT = 8791
HISTORY_SAMPLES = 1500
RECORD_MAX_S = 300.0
CONTACT_THRESHOLD_N = 0.30  # a taxel counts as "in contact" above this
HEALTH_WINDOW = 128  # frames kept for the noise-floor estimate (~1.4 s)


# ---------------------------------------------------------------------------
# Recorder: full 3-axis point field + resultants -> compressed .npz
# ---------------------------------------------------------------------------


class Recorder:
    def __init__(self, max_seconds: float = RECORD_MAX_S) -> None:
        self.max_seconds = max_seconds
        self.active = False
        self.t: list[float] = []
        self.z: list[np.ndarray] = []  # uint8 (modules, points)
        self.x: list[np.ndarray] = []  # int8
        self.y: list[np.ndarray] = []  # int8
        self.res: list[np.ndarray] = []  # int16 (modules, 3)
        self.names: list[str] = []
        self.meta_extra: dict = {}
        self.started_mono = 0.0
        self.started_wall = 0.0
        self.auto_stopped = False
        self.last: dict | None = None

    def start(self, names: list[str], meta_extra: dict | None = None) -> None:
        self.active = True
        self.t.clear(); self.z.clear(); self.x.clear(); self.y.clear(); self.res.clear()
        self.names = list(names)
        self.meta_extra = meta_extra or {}
        self.started_mono = time.monotonic()
        self.started_wall = time.time()
        self.auto_stopped = False

    def add(
        self,
        t_s: float,
        z_u8: np.ndarray,
        x_i8: np.ndarray,
        y_i8: np.ndarray,
        res_i16: np.ndarray,
    ) -> None:
        if not self.active:
            return
        self.t.append(round(t_s, 5))
        self.z.append(z_u8)
        self.x.append(x_i8)
        self.y.append(y_i8)
        self.res.append(res_i16)
        if time.monotonic() - self.started_mono > self.max_seconds:
            self.auto_stopped = True
            self.active = False

    def status(self) -> dict:
        elapsed = time.monotonic() - self.started_mono if self.started_mono else 0.0
        return {
            "active": self.active,
            "frames": len(self.t),
            "elapsed": round(elapsed, 2),
            "auto_stopped": self.auto_stopped,
            "last": self.last,
        }

    def stop(self) -> dict:
        self.active = False
        n = len(self.t)
        if n == 0:
            return {"ok": False, "reason": "nothing recorded"}
        RECORDINGS.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(self.started_wall))
        path = RECORDINGS / f"paxini_{stamp}.npz"
        meta = {
            "modules": self.names,
            "n_frames": n,
            "duration_s": round(self.t[-1] - self.t[0], 3) if n > 1 else 0.0,
            "z_unit": "uint8, 0.1 N, baseline-subtracted, clipped >= 0",
            "xy_unit": "int8, 0.1 N, signed shear, baseline-subtracted",
            "res_unit": "raw int16 counts from the board",
            "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started_wall)),
            **self.meta_extra,
        }
        np.savez_compressed(
            path,
            t=np.asarray(self.t, dtype=np.float64),
            z=np.stack(self.z),
            x=np.stack(self.x),
            y=np.stack(self.y),
            res=np.stack(self.res),
            meta=json.dumps(meta),
        )
        self.last = {
            "file": path.name,
            "frames": n,
            "size_kb": round(path.stat().st_size / 1024, 1),
            "duration_s": meta["duration_s"],
        }
        self.t.clear(); self.z.clear(); self.x.clear(); self.y.clear(); self.res.clear()
        return {"ok": True, **self.last}


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------


class State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.clients: list[queue.Queue] = []
        self.history: collections.deque = collections.deque(maxlen=HISTORY_SAMPLES)
        self.meta: dict = {}
        self.layout: list[int] = []
        self.fps = 0.0
        self.frames = 0
        self.dropped = 0
        self.bad = 0
        self.bitrate = 0.0
        self.error: str | None = None
        self.started = time.monotonic()
        self.last_frame_wall = 0.0
        self.baseline: dict[str, np.ndarray] | None = None
        self.zero_requested = False
        self.recorder = Recorder()
        self.last_sample: dict | None = None
        # geometry derived from the layout
        self.P_m: dict[str, np.ndarray] = {}      # point coords in metres
        self.spacing_mm: dict[str, float] = {}
        self.adjacency: dict[str, np.ndarray] = {}
        # contact tracking + health buffers
        self.tracks: dict[str, list[dict]] = {}
        self.track_seq = 0
        self.z_window: dict[str, collections.deque] = {}
        self.rest_sigma: dict[str, np.ndarray] = {}   # per-taxel resting noise (N)
        # replay
        self.replay_active = False
        self.replay_stop = threading.Event()
        self.replay_thread: threading.Thread | None = None
        self.replay_info: dict | None = None
        self.replaying = False  # set by replay thread, checked by serial thread

    # -- SSE ---------------------------------------------------------------
    def add_client(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=48)
        with self.lock:
            self.clients.append(q)
        return q

    def drop_client(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def broadcast(self, payload: str) -> None:
        with self.lock:
            clients = list(self.clients)
        for q in clients:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    pass

    def record_history(self, t_ms: float, modules: list[dict]) -> None:
        with self.lock:
            self.history.append(
                {
                    "t": round(t_ms, 1),
                    "mx": [m["max"] for m in modules],
                    "sm": [m["sum"] for m in modules],
                    "mn": [m["mean"] for m in modules],
                    "mg": [m["fmag"] for m in modules],
                }
            )


STATE = State()


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def prepare_geometry(layout: list[int]) -> None:
    P_m, spacing_mm, adjacency = {}, {}, {}
    for i, n in enumerate(layout):
        name = module_name(i, len(layout))
        xyz, _ = point_positions(n)  # mm
        P_m[name] = xyz * 1e-3
        # median nearest-neighbour spacing in the plane
        xy = xyz[:, :2]
        d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(d, 1e9)
        sp = float(np.median(d.min(axis=1)))
        spacing_mm[name] = sp
        adjacency[name] = d <= sp * 1.75  # neighbours for blob segmentation
    with STATE.lock:
        STATE.layout = layout
        STATE.P_m = P_m
        STATE.spacing_mm = spacing_mm
        STATE.adjacency = adjacency
        STATE.tracks = {module_name(i, len(layout)): [] for i in range(len(layout))}
        STATE.z_window = {
            module_name(i, len(layout)): collections.deque(maxlen=HEALTH_WINDOW)
            for i in range(len(layout))
        }
        STATE.rest_sigma = {}


def build_meta(port_name: str, layout: list[int]) -> dict:
    modules = []
    for i, n in enumerate(layout):
        xyz, source = point_positions(n)
        modules.append(
            {
                "name": module_name(i, len(layout)),
                "label": f"模块 {i + 1}",
                "points": n,
                "xyz": [[round(float(x), 3), round(float(y), 3), round(float(z), 3)]
                        for x, y, z in xyz],
                "geometry": source,
                "dims": {
                    "w": round(float(xyz[:, 0].max() - xyz[:, 0].min()), 1),
                    "h": round(float(xyz[:, 1].max() - xyz[:, 1].min()), 1),
                    "dome": round(float(xyz[:, 2].max() - xyz[:, 2].min()), 1),
                },
                "spacing_mm": round(STATE.spacing_mm.get(module_name(i, len(layout)), 0.0), 2),
            }
        )
    return {
        "port": port_name,
        "usb": usb_info(port_name),
        "baud": BAUDRATE,
        "protocol": "AA56 auto-push",
        "layout": layout,
        "payload_bytes": sum(6 + 3 * n for n in layout),
        "force_unit": "N (0.1 N resolution, 8-bit per axis per taxel)",
        "baseline_zeroed": True,
        "contact_threshold_n": CONTACT_THRESHOLD_N,
        "modules": modules,
        "server_started": time.time(),
    }


def usb_info(port_name: str) -> dict:
    try:
        from serial.tools import list_ports

        for p in list_ports.comports():
            if p.device == port_name:
                return {
                    "device": p.device,
                    "description": p.description,
                    "manufacturer": p.manufacturer,
                    "serial": p.serial_number,
                    "vid_pid": f"{p.vid:04x}:{p.pid:04x}" if p.vid and p.pid else None,
                }
    except Exception:
        pass
    return {"device": port_name}


# ---------------------------------------------------------------------------
# Signal processing: contacts, COP, slip, health
# ---------------------------------------------------------------------------


def find_contacts(name: str, fz: np.ndarray, fx: np.ndarray, fy: np.ndarray, now: float) -> list[dict]:
    """Connected components of taxels above the threshold, with tracking ids."""
    n = fz.shape[0]
    mask = fz >= CONTACT_THRESHOLD_N
    if not mask.any():
        with STATE.lock:
            STATE.tracks[name] = []
        return []
    adj = STATE.adjacency[name]
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        if not mask[i]:
            continue
        for j in range(i + 1, n):
            if mask[j] and adj[i, j]:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[int]] = {}
    for i in range(n):
        if mask[i]:
            groups.setdefault(find(i), []).append(i)

    xy = STATE.P_m[name][:, :2] * 1e3  # mm
    spacing = STATE.spacing_mm.get(name, 1.5)
    blobs = []
    for idxs in groups.values():
        idx = np.asarray(idxs)
        w = fz[idx]
        wsum = float(w.sum())
        cx = float((xy[idx, 0] * w).sum() / wsum)
        cy = float((xy[idx, 1] * w).sum() / wsum)
        blobs.append(
            {
                "n": int(idx.size),
                "area_mm2": round(float(idx.size) * spacing * spacing, 1),
                "peak": round(float(w.max()), 2),
                "fz": round(wsum, 2),
                "fx": round(float(fx[idx].sum()), 2),
                "fy": round(float(fy[idx].sum()), 2),
                "cx": round(cx, 2),
                "cy": round(cy, 2),
            }
        )
    blobs.sort(key=lambda b: -b["fz"])

    # greedy nearest-centroid tracking so blobs keep their id while they move
    prev = STATE.tracks.get(name, [])
    used = set()
    out = []
    for b in blobs:
        best, best_d = None, 1e9
        for k, t in enumerate(prev):
            if k in used:
                continue
            d = float(np.hypot(t["cx"] - b["cx"], t["cy"] - b["cy"]))
            if d < best_d:
                best, best_d = k, d
        if best is not None and best_d < 5.0:
            t = prev[best]
            used.add(best)
            dt = max(now - t["t"], 1e-3)
            b["id"] = t["id"]
            b["vx"] = round((b["cx"] - t["cx"]) / dt, 1)
            b["vy"] = round((b["cy"] - t["cy"]) / dt, 1)
            b["speed"] = round(float(np.hypot(b["vx"], b["vy"])), 1)
        else:
            with STATE.lock:
                STATE.track_seq += 1
                b["id"] = STATE.track_seq
            b["vx"] = 0.0
            b["vy"] = 0.0
            b["speed"] = 0.0
        b["t"] = now
        out.append(b)
    with STATE.lock:
        STATE.tracks[name] = out
    return out


def pad_health(name: str, raw_n: np.ndarray) -> dict:
    """Noise floor / saturation / active taxel count for one module.

    ``raw_n`` is the *raw* (pre-baseline) fz in Newtons, so the noise number
    reports what the board actually does at rest.
    """
    buf = STATE.z_window[name]
    buf.append(np.asarray(raw_n, dtype=np.float32))
    arr = np.stack(buf)  # (T, N) in Newtons
    noise = float(arr.std(axis=0).mean()) if arr.shape[0] > 4 else 0.0
    sat = int((arr[-1] >= 25.5).sum())
    active = int((arr[-1] >= CONTACT_THRESHOLD_N).sum())
    return {"noise": round(noise, 3), "sat": sat, "active": active}


def process_module(
    name: str,
    f3: np.ndarray,
    raw_z: np.ndarray,
    res: np.ndarray,
    now: float,
) -> dict:
    """Compute every derived quantity for one module from its (N,3) force field."""
    fx, fy, fz = f3[:, 0], f3[:, 1], f3[:, 2]
    P = STATE.P_m.get(name)
    F_vec = f3.sum(axis=0)
    if P is not None and P.shape[0] == f3.shape[0]:
        M_vec = np.cross(P, f3).sum(axis=0) * 1e3
    else:
        M_vec = np.zeros(3)
    mag = np.linalg.norm(f3, axis=1)
    wsum = float(fz.sum())
    if wsum > 1e-6:
        xy = P[:, :2] * 1e3 if P is not None else np.zeros((fz.size, 2))
        cop = [round(float((xy[:, 0] * fz).sum() / wsum), 2),
               round(float((xy[:, 1] * fz).sum() / wsum), 2)]
    else:
        cop = None
    shear = float(np.hypot(F_vec[0], F_vec[1]))
    # a shear/normal ratio is meaningless when the normal force is at noise
    # level (it would read >1 from 0.2 N of jitter), so require >= 0.5 N
    slip_ok = float(F_vec[2]) >= 0.5
    slip_ratio = float(shear / F_vec[2]) if slip_ok else 0.0
    contacts = find_contacts(name, fz, fx, fy, now)
    health = pad_health(name, raw_z)
    return {
        "n": name,
        "z": [int(round(v * 10)) for v in fz],
        "x": [int(round(v * 10)) for v in fx],
        "y": [int(round(v * 10)) for v in fy],
        "max": round(float(fz.max()), 2),
        "mean": round(float(fz.mean()), 3),
        "sum": round(wsum, 2),
        "fmag": round(float(mag.max()), 2),
        "w": [round(float(v), 3) for v in (*F_vec, *M_vec)],
        "res": [int(v) for v in res],
        "cop": cop,
        "slip": {"ratio": round(slip_ratio, 3), "shear": round(shear, 2),
                 "normal": round(float(F_vec[2]), 2), "valid": bool(slip_ok)},
        "contacts": [
            {k: c[k] for k in ("id", "n", "area_mm2", "peak", "fz", "fx", "fy",
                               "cx", "cy", "speed")}
            for c in contacts
        ],
        "health": health,
    }


# ---------------------------------------------------------------------------
# Live serial reader
# ---------------------------------------------------------------------------


def run_serial(port_name: str) -> None:
    attempt = 0
    while True:
        attempt += 1
        try:
            _serial_session(port_name)
            reason = "stream ended"
        except Exception as exc:  # noqa: BLE001
            reason = f"{type(exc).__name__}: {exc}"
        with STATE.lock:
            STATE.error = f"板卡未连接，重连中（{reason}）"
            STATE.baseline = None
            STATE.fps = 0.0
        print(f"[serial] disconnected: {reason}; reconnecting", flush=True)
        STATE.broadcast(json.dumps({"error": f"串口中断，正在重连… ({reason})"}))
        time.sleep(2.0)


def _resolve_port(port_name: str) -> str:
    """Use the configured port; if it vanished (USB re-enumeration), scan for a Paxini."""
    import os
    if os.path.exists(port_name):
        return port_name
    try:
        from serial.tools import list_ports
        for p in list_ports.comports():
            if "paxini" in (p.description or "").lower() or "paxini" in (p.manufacturer or "").lower():
                if p.device != port_name:
                    print(f"[serial] {port_name} missing, using {p.device} ({p.description})", flush=True)
                return p.device
    except Exception:
        pass
    return port_name


def _serial_session(port_name: str) -> None:
    port_name = _resolve_port(port_name)
    link = PaxiniLink(port_name)
    try:
        link.open()
        link.enable_stream()
        layout = link.measure_layout(timeout_s=3.0)
        prepare_geometry(layout)
        meta = build_meta(port_name, layout)
        with STATE.lock:
            STATE.meta = meta
        print(f"[serial] layout {layout}, payload {meta['payload_bytes']} B", flush=True)

        t_prev: float | None = None
        period = 0.011
        fps_ema = 0.0
        bytes_prev = 0
        bitrate_ema = 0.0

        while True:
            frame = link.read_frame(timeout_s=2.0)
            if frame is None:
                with STATE.lock:
                    STATE.error = "板卡无数据（2 秒超时）"
                print("[serial] timeout, re-sending enable sequence", flush=True)
                link.enable_stream()
                continue

            if STATE.replaying:
                t_prev = frame.t
                continue  # a recording is playing; drop live frames

            if t_prev is not None:
                dt = frame.t - t_prev
                if dt > 0:
                    inst = min(130.0, max(40.0, 1.0 / dt))
                    fps_ema = inst if fps_ema == 0 else 0.92 * fps_ema + 0.08 * inst
                    if 0.004 < dt < 0.05:
                        period = 0.9 * period + 0.1 * dt
                    if STATE.frames > 10 and 1.8 * period < dt < 0.25:
                        missing = int(round(dt / max(period, 1e-4))) - 1
                        if missing > 0:
                            with STATE.lock:
                                STATE.dropped += missing
            t_prev = frame.t

            total_bytes = link.rx_bytes
            inst_bit = max(0.0, (total_bytes - bytes_prev) * 8.0 / 91.0)
            bytes_prev = total_bytes
            bitrate_ema = inst_bit if bitrate_ema == 0 else 0.9 * bitrate_ema + 0.1 * inst_bit

            with STATE.lock:
                STATE.frames += 1
                STATE.fps = fps_ema
                STATE.bitrate = bitrate_ema
                STATE.bad = link.discarded
                STATE.error = None
                STATE.last_frame_wall = time.time()
                if STATE.zero_requested or STATE.baseline is None:
                    if STATE.frames > 20 or STATE.zero_requested:
                        STATE.baseline = {k: v.copy() for k, v in frame.force.items()}
                        STATE.zero_requested = False
                        print("[serial] baseline zero captured", flush=True)
                baseline = STATE.baseline

            names = [module_name(i, len(layout)) for i in range(len(layout))]
            res_list = []
            f3_list = []
            raw_z_list = []
            for name in names:
                arr = frame.force.get(name)
                if arr is None:
                    break
                base = baseline.get(name) if baseline else None
                rest = float(arr[:, 2].max()) < 0.25

                # --- resting noise estimate (per taxel sigma, only learned at rest)
                if rest:
                    buf = STATE.z_window.get(name)
                    if buf is not None and len(buf) > 8:
                        w = np.stack(buf)                      # (T, N) raw Newtons
                        inst = w.std(axis=0).astype(np.float64)
                        prev = STATE.rest_sigma.get(name)
                        STATE.rest_sigma[name] = inst if prev is None else 0.9 * prev + 0.1 * inst
                sigma = STATE.rest_sigma.get(name)
                gate = np.clip(2.5 * sigma, 0.25, 0.40) if sigma is not None else 0.25

                delta = arr - base if (base is not None and base.shape == arr.shape) else arr
                # --- common-mode rejection: the board occasionally jumps a whole
                # module by 1-2 LSB (supply/ADC wobble).  A real press is local,
                # a glitch moves every taxel, so subtract the per-axis median.
                if delta.shape[0] >= 8:
                    delta = delta - np.median(delta, axis=0)
                # --- per-taxel deadband: anything below the noise gate is zero.
                # No bias on real contacts, only 1-2 LSB jitter / drift disappears.
                fz = np.where(delta[:, 2] >= gate, delta[:, 2], 0.0)
                fx = np.where(np.abs(delta[:, 0]) >= gate, delta[:, 0], 0.0)
                fy = np.where(np.abs(delta[:, 1]) >= gate, delta[:, 1], 0.0)
                f3_list.append(np.stack([fx, fy, np.clip(fz, 0.0, None)], axis=1))
                raw_z_list.append(arr[:, 2].copy())            # raw, for the noise floor
                res_list.append(np.asarray(frame.resultant.get(name, np.zeros(3)), dtype=np.int16))
            if len(f3_list) != len(names):
                continue

            # ---- auto-zero drift tracking: while a module is untouched (raw fz
            # well below the contact threshold) slowly pull its baseline toward
            # the current reading, so power-up/re-enumeration offsets (all taxels
            # sitting at 0.2 N) fade out on their own instead of looking like force
            if baseline is not None:
                new_base = dict(baseline)
                changed = False
                for i, name in enumerate(names):
                    arr = frame.force.get(name)
                    b = baseline.get(name)
                    if arr is None or b is None or b.shape != arr.shape:
                        continue
                    if float(arr[:, 2].max()) < 0.25:
                        new_base[name] = b + np.clip(0.004 * (arr - b), -0.05, 0.05)
                        changed = True
                if changed:
                    with STATE.lock:
                        STATE.baseline = new_base
                    baseline = new_base

            publish_sample(frame.t, names, f3_list, res_list, raw_z=raw_z_list)
    finally:
        link.close()


def publish_sample(
    t_mono: float,
    names: list[str],
    f3_list: list[np.ndarray],
    res_list: list[np.ndarray],
    raw_z: list[np.ndarray] | None = None,
) -> None:
    """Compute the derived quantities, push to the chart history and SSE."""
    now = time.monotonic()
    t_ms = (t_mono - STATE.started) * 1000.0
    modules = []
    for i, name in enumerate(names):
        f3 = f3_list[i]
        rz = raw_z[i] if raw_z is not None else f3[:, 2]
        modules.append(process_module(name, f3, rz, res_list[i], now))
    # record the exact wire quantisation (0.1 N steps) of this frame
    rec = STATE.recorder
    if rec.active and not STATE.replaying:
        z_u8 = np.stack([np.clip(np.rint(m["z"]), 0, 255).astype(np.uint8) for m in modules])
        x_i8 = np.stack([np.clip(np.rint(m["x"]), -128, 127).astype(np.int8) for m in modules])
        y_i8 = np.stack([np.clip(np.rint(m["y"]), -128, 127).astype(np.int8) for m in modules])
        res_i16 = np.stack([np.asarray(m["res"], dtype=np.int16) for m in modules])
        rec.add(t_mono - STATE.started, z_u8, x_i8, y_i8, res_i16)
        if rec.auto_stopped:
            info = rec.stop()
            print(f"[record] auto-stopped: {info}", flush=True)
            STATE.broadcast(json.dumps({"recording": info}))

    with STATE.lock:
        STATE.last_sample = {
            "t": round(t_ms, 1),
            "fps": round(STATE.fps, 1),
            "frame": STATE.frames,
            "drop": STATE.dropped,
            "rep": STATE.replaying,
            "modules": modules,
        }
    STATE.record_history(t_ms, modules)
    STATE.broadcast(
        json.dumps(
            {
                "t": round(t_ms, 1),
                "fps": round(STATE.fps, 1),
                "frame": STATE.frames,
                "drop": STATE.dropped,
                "rep": STATE.replaying,
                "modules": modules,
            },
            separators=(",", ":"),
        )
    )


# ---------------------------------------------------------------------------
# Demo source
# ---------------------------------------------------------------------------


def run_demo() -> None:
    """Synthetic two-module stream: a moving press + shear + a second contact."""
    layout = [85, 85]
    prepare_geometry(layout)
    meta = build_meta("/dev/ttyACM1 (demo)", layout)
    with STATE.lock:
        STATE.meta = meta
        STATE.fps = 91.0
        STATE.bitrate = meta["payload_bytes"] * 8 * 91
    mods_xyz = [np.asarray(m["xyz"], dtype=np.float64) for m in meta["modules"]]
    names = [module_name(i, 2) for i in range(2)]
    t0 = time.monotonic()
    next_t = t0
    period = 1 / 91.0
    fps_ema = 91.0
    last_t = t0
    while True:
        now = time.monotonic()
        dt = now - last_t
        if dt > 0:
            fps_ema = 0.9 * fps_ema + 0.1 * min(130.0, 1.0 / dt)
        last_t = now
        phase = now - t0
        f3_list, res_list = [], []
        for i, xyz in enumerate(mods_xyz):
            # main press: wanders across the pad, periodically lifts off
            lift = 0.55 + 0.45 * np.sin(phase * 0.55 + i * 1.9)
            cx = 0.3 + 4.8 * np.sin(phase * 0.62 + i * 2.1)
            cy = 9.2 + 5.8 * np.cos(phase * 0.88 + i * 1.3)
            d2 = (xyz[:, 0] - cx) ** 2 + (xyz[:, 1] - cy) ** 2
            fz = 2.9 * lift * np.exp(-d2 / 8.0)
            # second, smaller and lighter contact that appears now and then
            if np.sin(phase * 0.31 + i) > 0.3:
                d2b = (xyz[:, 0] + 4.0) ** 2 + (xyz[:, 1] - 4.0) ** 2
                fz = fz + 1.3 * np.exp(-d2b / 3.0)
            shear = 0.45 * fz
            fx = shear * np.sin(phase * 0.5 + i * 1.7)
            fy = shear * np.cos(phase * 0.5 + i * 1.7)
            f3 = np.stack([fx, fy, fz], axis=1)
            f3_list.append(f3)
            res_list.append(np.array([120 * np.sin(phase + i), 90 * np.cos(phase * 0.7),
                                      600 * fz.max()], dtype=np.int16))
        if STATE.replaying:
            time.sleep(1 / 91)   # a recording is playing on top of the demo
            continue
        with STATE.lock:
            STATE.frames += 1
            STATE.fps = fps_ema
            STATE.last_frame_wall = time.time()
        publish_sample(now, names, f3_list, res_list)
        next_t += period
        delay = next_t - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_t = time.monotonic()


# ---------------------------------------------------------------------------
# Replay of a recorded .npz
# ---------------------------------------------------------------------------


def replay_list() -> list[dict]:
    if not RECORDINGS.is_dir():
        return []
    out = []
    for p in sorted(RECORDINGS.glob("*.npz"), reverse=True)[:20]:
        try:
            with np.load(p, allow_pickle=False) as d:
                meta = json.loads(str(d["meta"])) if "meta" in d else {}
                out.append(
                    {
                        "file": p.name,
                        "frames": int(d["t"].shape[0]),
                        "duration_s": meta.get("duration_s") or round(float(d["t"][-1] - d["t"][0]), 2),
                        "modules": meta.get("modules", []),
                        "size_kb": round(p.stat().st_size / 1024, 1),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            out.append({"file": p.name, "error": str(exc)})
    return out


def stop_replay() -> None:
    STATE.replay_stop.set()
    t = STATE.replay_thread
    if t is not None and t.is_alive():
        t.join(timeout=2.0)
    STATE.replay_thread = None
    STATE.replaying = False
    with STATE.lock:
        STATE.replay_active = False
        STATE.replay_info = None
        STATE.baseline = None
        STATE.error = None


def start_replay(filename: str, speed: float = 1.0, loop: bool = True) -> dict:
    stop_replay()
    path = (RECORDINGS / filename).resolve()
    if not str(path).startswith(str(RECORDINGS.resolve())) or not path.is_file():
        return {"ok": False, "reason": "file not found"}
    with np.load(path, allow_pickle=False) as d:
        t = np.asarray(d["t"], dtype=np.float64)
        z = np.asarray(d["z"])
        x = np.asarray(d["x"]) if "x" in d else np.zeros_like(z, dtype=np.int8)
        y = np.asarray(d["y"]) if "y" in d else np.zeros_like(z, dtype=np.int8)
        res = np.asarray(d["res"]) if "res" in d else np.zeros((t.size, z.shape[1], 3))
        meta = json.loads(str(d["meta"])) if "meta" in d else {}
    names = meta.get("modules") or [module_name(i, z.shape[1]) for i in range(z.shape[1])]
    layout = [int(z.shape[2])] * int(z.shape[1])
    prepare_geometry(layout)
    with STATE.lock:
        STATE.meta = build_meta_for_replay(path.name, layout, names)
        STATE.replay_active = True
        STATE.replay_info = {"file": path.name, "frames": int(t.size),
                             "duration_s": float(t[-1] - t[0]) if t.size > 1 else 0.0,
                             "speed": speed, "loop": loop, "names": names}
        STATE.error = None
        STATE.baseline = None
    STATE.replay_stop.clear()
    STATE.replaying = True

    def run() -> None:
        try:
            while not STATE.replay_stop.is_set():
                t_start = time.monotonic()
                for i in range(t.size):
                    if STATE.replay_stop.is_set():
                        return
                    target = t_start + (t[i] - t[0]) / max(speed, 0.05)
                    delay = target - time.monotonic()
                    if delay > 0:
                        time.sleep(min(delay, 0.05))
                        while time.monotonic() < target and not STATE.replay_stop.is_set():
                            time.sleep(0.001)
                    if STATE.replay_stop.is_set():
                        return
                    fx = x[i].astype(np.float32) / 10.0
                    fy = y[i].astype(np.float32) / 10.0
                    fz = z[i].astype(np.float32) / 10.0
                    f3_list = [np.stack([fx[k], fy[k], fz[k]], axis=1) for k in range(z.shape[1])]
                    res_list = [res[i, k] for k in range(z.shape[1])]
                    with STATE.lock:
                        STATE.frames += 1
                        STATE.fps = 91.0 * speed
                        STATE.last_frame_wall = time.time()
                    publish_sample(time.monotonic(), names, f3_list, res_list,
                                   raw_z=[fz[k] for k in range(z.shape[1])])
                if not loop:
                    break
        finally:
            STATE.replaying = False

    STATE.replay_thread = threading.Thread(target=run, name="paxini-replay", daemon=True)
    STATE.replay_thread.start()
    return {"ok": True, "file": path.name, "frames": int(t.size), "speed": speed, "loop": loop}


def build_meta_for_replay(filename: str, layout: list[int], names: list[str]) -> dict:
    meta = build_meta(f"replay:{filename}", layout)
    for m, nm in zip(meta["modules"], names):
        m["name"] = nm
        m["label"] = f"模块 {names.index(nm) + 1}"
    return meta


# ---------------------------------------------------------------------------
# CSV export of a recording (wrench + COP + contacts)
# ---------------------------------------------------------------------------


def recording_csv(filename: str) -> tuple[str, bytes] | None:
    path = (RECORDINGS / filename).resolve()
    if not str(path).startswith(str(RECORDINGS.resolve())) or not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as d:
        t = np.asarray(d["t"], dtype=np.float64)
        z = np.asarray(d["z"])
        x = np.asarray(d["x"]) if "x" in d else np.zeros_like(z, dtype=np.int8)
        y = np.asarray(d["y"]) if "y" in d else np.zeros_like(z, dtype=np.int8)
        meta = json.loads(str(d["meta"])) if "meta" in d else {}
    names = meta.get("modules") or [module_name(i, z.shape[1]) for i in range(z.shape[1])]
    layout = [z.shape[2]] * z.shape[1]
    prepare_geometry(layout)
    header = ["t_s"]
    for nm in names:
        header += [f"{nm}_{c}" for c in ("Fx_N", "Fy_N", "Fz_N", "Mx_Nmm", "My_Nmm", "Mz_Nmm",
                                          "cop_x_mm", "cop_y_mm", "max_fz_N", "n_contacts")]
    lines = [",".join(header)]
    for i in range(t.size):
        row = [f"{t[i]:.5f}"]
        for k, nm in enumerate(names):
            fx = x[i, k].astype(np.float64) / 10.0
            fy = y[i, k].astype(np.float64) / 10.0
            fz = z[i, k].astype(np.float64) / 10.0
            f3 = np.stack([fx, fy, fz], axis=1)
            P = STATE.P_m.get(nm)
            F = f3.sum(axis=0)
            M = np.cross(P, f3).sum(axis=0) * 1e3 if P is not None else np.zeros(3)
            fzsum = fz.sum()
            if fzsum > 1e-6 and P is not None:
                copx = float((P[:, 0] * 1e3 * fz).sum() / fzsum)
                copy = float((P[:, 1] * 1e3 * fz).sum() / fzsum)
            else:
                copx = copy = float("nan")
            ncont = int((fz >= CONTACT_THRESHOLD_N).sum())
            row += [f"{F[0]:.3f}", f"{F[1]:.3f}", f"{F[2]:.3f}",
                    f"{M[0]:.2f}", f"{M[1]:.2f}", f"{M[2]:.2f}",
                    f"{copx:.2f}", f"{copy:.2f}", f"{fz.max():.2f}", str(ncont)]
        lines.append(",".join(row))
    return f"{path.stem}.csv", ("\n".join(lines) + "\n").encode()


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj: object, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _static(self, rel: str) -> None:
        path = (WEB / rel).resolve()
        if not str(path).startswith(str(WEB.resolve())) or not path.is_file():
            self._send(404, b"not found", "text/plain")
            return
        self._send(200, path.read_bytes(),
                   CONTENT_TYPES.get(path.suffix, "application/octet-stream"))

    def do_GET(self) -> None:  # noqa: N802
        path, _, query = self.path.partition("?")
        q = parse_qs(query)

        def arg(name: str, default: str = "") -> str:
            return q.get(name, [default])[0]

        if path == "/":
            self._static("index.html")
        elif path.startswith("/static/"):
            self._static(path[len("/static/"):])
        elif path == "/meta":
            with STATE.lock:
                self._json(STATE.meta)
        elif path == "/history":
            with STATE.lock:
                samples = list(STATE.history)
                now_ms = (time.monotonic() - STATE.started) * 1000.0
            self._json({"now": round(now_ms, 1), "samples": samples})
        elif path == "/events":
            self._events()
        elif path == "/api/latest":
            with STATE.lock:
                sample = STATE.last_sample
                rep = STATE.replay_info
            self._json({"ok": sample is not None, "replay": rep, "sample": sample})
        elif path == "/rezero":
            with STATE.lock:
                STATE.zero_requested = True
            self._json({"ok": True})
        elif path == "/record/start":
            with STATE.lock:
                names = [m["name"] for m in STATE.meta.get("modules", [])]
                extra = {
                    "geometry": [m.get("geometry") for m in STATE.meta.get("modules", [])],
                }
                STATE.recorder.start(names, extra)
            self._json({"ok": True, "recording": True})
        elif path == "/record/stop":
            self._json(STATE.recorder.stop())
        elif path == "/record/status":
            self._json(STATE.recorder.status())
        elif path == "/record/download":
            self._download(arg("f"), "attachment")
        elif path == "/record/csv":
            res = recording_csv(arg("f"))
            if res is None:
                self._send(404, b"not found", "text/plain")
            else:
                name, body = res
                self._send(200, body, "text/csv; charset=utf-8",
                           {"Content-Disposition": f'attachment; filename="{name}"'})
        elif path == "/replay/list":
            self._json({"ok": True, "files": replay_list()})
        elif path == "/replay/start":
            speed = float(arg("speed", "1") or 1)
            loop = arg("loop", "1") not in ("0", "false")
            self._json(start_replay(arg("f"), speed=speed, loop=loop))
        elif path == "/replay/stop":
            stop_replay()
            self._json({"ok": True})
        elif path == "/healthz":
            with STATE.lock:
                self._json(
                    {
                        "ok": STATE.error is None,
                        "error": STATE.error,
                        "frames": STATE.frames,
                        "fps": round(STATE.fps, 1),
                        "dropped": STATE.dropped,
                        "bad": STATE.bad,
                        "layout": STATE.layout,
                        "clients": len(STATE.clients),
                        "recording": STATE.recorder.active,
                        "replay": STATE.replay_info,
                        "uptime_s": round(time.monotonic() - STATE.started, 1),
                    }
                )
        else:
            self._send(404, b"not found", "text/plain")

    def _download(self, name: str, disposition: str = "attachment") -> None:
        path = (RECORDINGS / name).resolve()
        if not name or not str(path).startswith(str(RECORDINGS.resolve())) or not path.is_file():
            self._send(404, b"not found", "text/plain")
            return
        body = path.read_bytes()
        self._send(200, body, "application/octet-stream",
                   {"Content-Disposition": f'attachment; filename="{path.name}"'})

    def _events(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        q = STATE.add_client()
        try:
            with STATE.lock:
                err = STATE.error
            if err:
                self.wfile.write(f"data: {json.dumps({'error': err})}\n\n".encode())
                self.wfile.flush()
            while True:
                try:
                    msg = q.get(timeout=10.0)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    continue
                self.wfile.write(f"data: {msg}\n\n".encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            STATE.drop_client(q)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="PaXini tactile live dashboard")
    ap.add_argument("--port", type=int, default=DEFAULT_HTTP_PORT)
    ap.add_argument("--port-name", default=DEFAULT_PORT)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    if args.demo:
        threading.Thread(target=run_demo, daemon=True).start()
        print("[demo] synthetic 2 x 85 point stream", flush=True)
    else:
        threading.Thread(target=run_serial, args=(args.port_name,), daemon=True).start()

    httpd = None
    last_exc: Exception | None = None
    for offset in range(0, 20):
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", args.port + offset), Handler)
            if offset:
                print(f"[http] port {args.port} busy, using {args.port + offset}", flush=True)
            break
        except OSError as exc:
            last_exc = exc
    if httpd is None:
        raise SystemExit(f"could not bind an HTTP port: {last_exc}")
    httpd.daemon_threads = True
    url = f"http://localhost:{httpd.server_address[1]}"
    print("=" * 62)
    print("  PaXini 触觉板 · 实时看板")
    print(f"  {url}")
    print(f"  serial {args.port_name} @ {BAUDRATE}   Ctrl+C 停止")
    print("=" * 62, flush=True)
    if not args.no_open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    return 0


if __name__ == "__main__":
    sys.exit(main())

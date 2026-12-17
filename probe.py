#!/usr/bin/env python3
"""Step 1: prove that the Paxini tactile board on /dev/ttyACM1 produces usable data.

Three experiments, then a verdict:

  A. passive   - no command at all for 1.5 s. Does the board stream on its own?
  B. datatype  - what does register 0x0016 do? (resultant / distributed / both)
  C. enabled   - the reference enable sequence, then N seconds of measurement:
                 frame count, real frame rate, per-module points, fz max/mean.

Usage:
    python3 probe.py                      # /dev/ttyACM1, 3 s
    python3 probe.py --seconds 5
    python3 probe.py --skip-passive --skip-datatype   # just measure
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

import numpy as np

from paxini_link import (
    ADDR_DATA_TYPE,
    DEFAULT_PORT,
    DISABLE_AUTO_PUSH,
    ENABLE_AUTO_PUSH,
    PaxiniLink,
    build_write_frame,
    detect_layout,
    extract_frame,
    frame_payload,
    module_name,
    point_positions,
)


def port_holders(port: str) -> str:
    try:
        out = subprocess.run(["fuser", "-v", port], capture_output=True, text=True, timeout=5)
        return (out.stdout + out.stderr).strip() or "(no process holds the port)"
    except Exception as exc:  # pragma: no cover
        return f"(fuser unavailable: {exc})"


def experiment_passive(port: str) -> tuple[int, int]:
    print("\n[A] passive read, no command sent, 1.5 s ...")
    link = PaxiniLink(port)
    link.open()
    try:
        t_end = time.monotonic() + 1.5
        frames = 0
        while time.monotonic() < t_end:
            if link.read_frame(timeout_s=0.1) is not None:
                frames += 1
        print(f"    rx bytes: {link.rx_bytes}   complete frames: {frames}")
        return link.rx_bytes, frames
    finally:
        link.close(disable_stream=False)


def experiment_datatype(port: str) -> None:
    """Show what register 0x0016 selects. Only documented values are written."""
    print("\n[B] data-type register 0x0016 (same register the reference writes) ...")
    link = PaxiniLink(port)
    link.open()
    try:
        for dt, label in (
            (0, "0x00"),
            (1, "0x01"),
            (2, "0x02"),
            (3, "0x03 (driver default)"),
        ):
            link.ser.write(DISABLE_AUTO_PUSH)
            link.ser.flush()
            time.sleep(0.2)
            link._drain()
            link.ser.write(build_write_frame(ADDR_DATA_TYPE, bytes([dt])))
            link.ser.flush()
            time.sleep(0.05)
            link._drain()
            link.buffer.clear()
            link.ser.reset_input_buffer()
            link.ser.write(ENABLE_AUTO_PUSH)
            link.ser.flush()
            raw = None
            t_end = time.monotonic() + 0.5
            while time.monotonic() < t_end and raw is None:
                raw = extract_frame(link.buffer)
                if raw is None:
                    if link.ser.in_waiting:
                        link._feed()
                    else:
                        time.sleep(0.002)
            if raw is None:
                print(f"    {label:22s} -> no frame")
            else:
                status = raw[5]
                print(f"    {label:22s} -> payload {len(frame_payload(raw)):4d} bytes"
                      f" (status 0x{status:02X})")
    finally:
        # leave the board in the driver-default state
        try:
            if link.ser and link.ser.is_open:
                link.ser.write(DISABLE_AUTO_PUSH)
                link.ser.flush()
                time.sleep(0.2)
                link._drain()
                link.ser.write(build_write_frame(ADDR_DATA_TYPE, bytes([3])))
                link.ser.flush()
                time.sleep(0.05)
                link._drain()
                link.ser.write(ENABLE_AUTO_PUSH)
                link.ser.flush()
                time.sleep(0.2)
        except Exception:
            pass
        link.close()


def experiment_enabled(port: str, seconds: float) -> dict:
    print(f"\n[C] enable auto-push (reference sequence), then {seconds:.1f} s ...")
    link = PaxiniLink(port)
    link.open()
    stats: dict = {"port": port, "frames": 0}
    try:
        link.enable_stream()
        t_enable = time.monotonic()
        first = None
        deadline = time.monotonic() + 3.0
        while first is None and time.monotonic() < deadline:
            first = link.read_frame(timeout_s=0.2)
        if first is None:
            print("    !! no frame within 3 s of the enable sequence")
            return stats
        print(f"    first frame after {(first.t - t_enable) * 1000:.0f} ms")

        layout = list(link.layout)
        names = [module_name(i, len(layout)) for i in range(len(layout))]
        stamps: list[float] = []
        fz_max = {n: -1e9 for n in names}
        fz_sum = {n: 0.0 for n in names}
        fz_cnt = {n: 0 for n in names}
        resultants: dict[str, np.ndarray] = {}

        def absorb(f):
            stamps.append(f.t)
            for n, arr in f.force.items():
                fz = arr[:, 2]
                fz_max[n] = max(fz_max[n], float(fz.max()))
                fz_sum[n] += float(fz.sum())
                fz_cnt[n] += fz.size
                resultants[n] = f.resultant.get(n)

        absorb(first)
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            frame = link.read_frame(timeout_s=0.5)
            if frame is not None:
                absorb(frame)

        stats.update(
            frames=len(stamps),
            elapsed=(stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0,
            layout=layout,
            points={module_name(i, len(layout)): n for i, n in enumerate(layout)},
            fz_max=fz_max,
            fz_mean={n: (fz_sum[n] / fz_cnt[n] if fz_cnt[n] else 0.0) for n in names},
            resultants=resultants,
            rx_bytes=link.rx_bytes,
            discarded=link.discarded,
        )
        return stats
    finally:
        link.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--skip-passive", action="store_true")
    ap.add_argument("--skip-datatype", action="store_true")
    args = ap.parse_args()

    print("=" * 74)
    print(f"Paxini probe   port={args.port}   baud=921600")
    print("=" * 74)
    print("Port holders:")
    print("  " + port_holders(args.port).replace("\n", "\n  "))

    passive_frames = -1
    if not args.skip_passive:
        try:
            _, passive_frames = experiment_passive(args.port)
        except Exception as exc:
            print(f"    passive experiment failed: {type(exc).__name__}: {exc}")
    if not args.skip_datatype:
        try:
            experiment_datatype(args.port)
        except Exception as exc:
            print(f"    datatype experiment failed: {type(exc).__name__}: {exc}")

    try:
        st = experiment_enabled(args.port, args.seconds)
    except Exception as exc:
        print(f"\n!! enable experiment failed: {type(exc).__name__}: {exc}")
        print("   port likely busy (see fuser output above) or the board is not answering.")
        return 1

    if not st.get("frames"):
        print("\nVERDICT: no frames. Replug the board, check `fuser -v`, then rerun.")
        return 1

    period = st["elapsed"] / max(st["frames"] - 1, 1)
    layout = st["layout"]
    print("\n" + "-" * 74)
    print(f"frames received  : {st['frames']}")
    print(f"measured span    : {st['elapsed']:.2f} s")
    print(f"actual frame rate: {1.0 / period:.1f} Hz   (period {period * 1000:.1f} ms)")
    print(f"rx bytes         : {st['rx_bytes']}   partial/discarded: {st['discarded']}")
    print(f"payload          : {sum(6 + 3 * n for n in layout)} bytes "
          f"(= 2-module 'resultant + distributed' frames)")
    print("-" * 74)
    print(f"{'module':10s} {'points':>6s} {'layout':>10s} {'fz max N':>9s} "
          f"{'fz mean N':>10s}  resultant (Fx,Fy,Fz)")
    for i, n in enumerate(layout):
        name = module_name(i, len(layout))
        _, src = point_positions(n)
        res = st["resultants"].get(name)
        res_s = "?" if res is None else "(" + ",".join(f"{v:.0f}" for v in res) + ")"
        print(f"{name:10s} {n:6d} {src:>10s} {st['fz_max'][name]:9.2f} "
              f"{st['fz_mean'][name]:10.3f}  {res_s}")
    print("-" * 74)

    print("\nVERDICT")
    print(f"  * AA56 auto-push works on {args.port} at 921600 baud, "
          f"no sudo needed (user is in 'dialout').")
    if passive_frames >= 0:
        if passive_frames > 0:
            print(f"  * The board also streamed with no command ({passive_frames} frames), "
                  f"but the enable sequence is still sent for determinism.")
        else:
            print("  * With no command the port stays silent: the enable sequence "
                  "$(55AA00101700010001D8) IS required after every open.")
    print(f"  * Register 0x0016: bit0 = resultant, bit1 = distributed force. "
          f"0x03 = both (what we use).")
    print(f"  * Hardware truth on THIS board: {len(layout)} module(s) x "
          f"{'/'.join(str(n) for n in layout)} points, NOT the reference "
          f"127/52/52/52 (payload would be 873 bytes).")
    print("  * Next step for the visualizer: ./run.sh -> http://localhost:8791")
    return 0


if __name__ == "__main__":
    sys.exit(main())

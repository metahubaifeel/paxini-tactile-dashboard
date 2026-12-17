#!/usr/bin/env python3
"""Synthesise the 85-point fingertip layout for this board.

The reference repo ships measured point clouds for the 15 mm / 52-point and
26 mm / 127-point fingertip modules, but not for the 85-point module this board
streams.  The physical sensor (see the photos) is a fingertip-shaped silicone
cap: a ~15 mm wide, ~21 mm long oval dome.  So we take the *measured* 15 mm
/fingertip geometry (52 real points, 15 x 21 mm footprint, z = 1.9..6.7 mm dome)
and add 33 points by farthest-point sampling inside the same convex outline;
their height is interpolated from the measured surface.

Result: 85 points with the real footprint and real dome curvature, 52 of which
are exactly the manufacturer's measured positions.

This is a stand-in until the manufacturer's point table for the 85-point
module is available: drop the real CSV in layouts/ and point
paxini_link._COORD_CSV at it, nothing else changes.

    python3 tools/make_85pt_layout.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

import os

# measured 15 mm / 52-point cloud from the vendor reference repo; override with
# PAXINI_REFERENCE_ASSETS=/path/to/assets if it lives elsewhere
_REF_DIR = Path(os.environ.get("PAXINI_REFERENCE_ASSETS", "").strip() or ".")
REF = _REF_DIR / "paxini_fingertip_15mm_52pts.csv"
OUT = Path(__file__).resolve().parents[1] / "layouts" / "paxini_fingertip_15mm_85pts_synth.csv"
TARGET = 85


def load_csv(path: Path) -> np.ndarray:
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    # the header is "idx,X,Y,Z" -> DictReader keys are '', 'X', 'Y', 'Z'
    return np.array([[float(r["X"]), float(r["Y"]), float(r["Z"])] for r in rows], dtype=np.float64)


def convex_hull(pts: np.ndarray) -> np.ndarray:
    """Andrew monotone chain on XY; returns hull vertices counter-clockwise."""
    p = sorted(map(tuple, pts[:, :2]))
    if len(p) <= 3:
        return np.array(p)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    upper = []
    for q in reversed(p):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def inside_hull(hull: np.ndarray, x: float, y: float) -> bool:
    n = len(hull)
    for i in range(n):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % n]
        if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) < 0:
            return False
    return True


def dist_to_hull_edges(hull: np.ndarray, x: float, y: float) -> float:
    best = 1e9
    n = len(hull)
    for i in range(n):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % n]
        t = ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / ((x2 - x1) ** 2 + (y2 - y1) ** 2)
        t = min(1.0, max(0.0, t))
        dx, dy = x - (x1 + t * (x2 - x1)), y - (y1 + t * (y2 - y1))
        best = min(best, math.hypot(dx, dy))
    return best


def surface_z(src: np.ndarray, x: float, y: float, sigma: float = 2.2) -> float:
    """Gaussian-weighted interpolation of the measured surface height."""
    d2 = (src[:, 0] - x) ** 2 + (src[:, 1] - y) ** 2
    w = np.exp(-d2 / (2 * sigma * sigma))
    return float((w * src[:, 2]).sum() / w.sum())


def main() -> int:
    src = load_csv(REF)
    hull = convex_hull(src)

    # candidate grid inside the outline (shrunk a little so edge points stay
    # neatly inside the silicone cap)
    cand = []
    step = 0.30
    x0, x1 = src[:, 0].min(), src[:, 0].max()
    y0, y1 = src[:, 1].min(), src[:, 1].max()
    ys = np.arange(y0, y1 + 1e-9, step)
    for r, y in enumerate(ys):
        xoff = (step / 2) if (r % 2) else 0.0
        for x in np.arange(x0, x1 + 1e-9, step):
            xx = x + xoff
            if inside_hull(hull, xx, y) and dist_to_hull_edges(hull, xx, y) > 0.55:
                cand.append((xx, y))
    cand = np.array(cand)

    # keep the 52 measured points, then add the farthest-point samples
    chosen = [(float(x), float(y)) for x, y in src[:, :2]]
    chosen_arr = np.array(chosen)
    n_add = TARGET - len(chosen)
    for _ in range(n_add):
        # distance from each candidate to the nearest chosen point
        d = np.min(
            np.sqrt(
                (cand[:, None, 0] - chosen_arr[None, :, 0]) ** 2
                + (cand[:, None, 1] - chosen_arr[None, :, 1]) ** 2
            ),
            axis=1,
        )
        idx = int(np.argmax(d))
        new_pt = (float(cand[idx, 0]), float(cand[idx, 1]))
        chosen.append(new_pt)
        chosen_arr = np.vstack([chosen_arr, new_pt])

    pts = []
    for i, (x, y) in enumerate(chosen):
        if i < len(src):
            pts.append((x, y, float(src[i, 2]), "measured"))
        else:
            pts.append((x, y, surface_z(src, x, y), "interp"))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["", "X", "Y", "Z", "source"])
        for i, (x, y, z, kind) in enumerate(pts, start=1):
            w.writerow([i, f"{x:.4f}", f"{y:.4f}", f"{z:.4f}", kind])

    P = np.array([[p[0], p[1], p[2]] for p in pts])
    D = np.sqrt(((P[:, None, :2] - P[None, :, :2]) ** 2).sum(-1))
    np.fill_diagonal(D, 1e9)
    print(f"wrote {OUT}")
    print(f"  points: {len(P)}  (measured {len(src)} + interp {len(P) - len(src)})")
    print(f"  x {P[:,0].min():.1f}..{P[:,0].max():.1f} mm   y {P[:,1].min():.1f}..{P[:,1].max():.1f} mm"
          f"   z {P[:,2].min():.2f}..{P[:,2].max():.2f} mm")
    print(f"  nearest-neighbour spacing: min {D.min(1).min():.2f}  median {np.median(D.min(1)):.2f}"
          f"  max {D.min(1).max():.2f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

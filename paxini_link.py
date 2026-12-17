"""Minimal standalone Paxini GEN3 tactile link (AA56 auto-push).

Protocol parsing is re-implemented from the reference driver
``midas hand/midas_hand_api/midas_hand_api/tactile/paxini.py`` (read-only, never
imported or modified here).

Wire format of one auto-push frame::

    AA 56 | ?? | len_lo len_hi | status | payload (len-1 bytes) | LRC

* ``frame[0:2]``  = AA 56 header
* ``frame[3:5]``  = little-endian body length (status byte included)
* ``frame[5]``    = status, 0 = ok
* ``frame[6:-1]`` = payload
* ``frame[-1]``   = LRC = (-sum(frame[:-1])) & 0xFF

Payload = one block per module, in board order::

    6 bytes      resultant force  (Fx, Fy, Fz as little-endian int16)
    N * 3 bytes  distributed force, one point per 3 bytes:
                 Fx int8, Fy int8, Fz uint8, 1 LSB = 0.1 N

Register 0x0016 selects what is pushed (verified on hardware):
bit0 = resultant, bit1 = distributed. 0x03 (both) is the driver default.

NOTE on module geometry: the reference driver assumes 4 blocks of
127/52/52/52 points (payload 873 bytes). The board in this folder pushes
**2 blocks of 85 points** (payload 522 = 2 * (6 + 85*3)). ``detect_layout``
therefore probes the payload length instead of trusting the reference table.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import serial

BAUDRATE = 921_600
DEFAULT_PORT = "/dev/ttyACM1"

HEAD_AUTO_PUSH = b"\xAA\x56"
HEAD_REQUEST = b"\x55\xAA"

ENABLE_AUTO_PUSH = bytes.fromhex("55AA00101700010001D8")
DISABLE_AUTO_PUSH = bytes.fromhex("55AA00101700010000D9")

ADDR_DATA_TYPE = 0x0016
DATA_TYPE_RESULTANT_AND_DISTRIBUTED = 0x03

FORCE_SCALE_N = 0.1

# Reference hardware (Midas hand): 4 modules.
REFERENCE_LAYOUT: dict[int, list[int]] = {
    873: [127, 52, 52, 52],
}
# Board in this folder: 2 modules of 85 points.
KNOWN_LAYOUTS: dict[int, list[int]] = {
    **REFERENCE_LAYOUT,
    522: [85, 85],
}

# Point coordinate CSVs. The 127/52-point clouds are the manufacturer's measured
# ones shipped with the reference repo (read-only reference).  The board in this
# folder streams an 85-point fingertip module that has no published table, so
# layouts/ holds a synthesised one built from the measured 15 mm fingertip
# geometry (see tools/make_85pt_layout.py).  Replace the file to use the real
# table; nothing else needs to change.
_LOCAL_LAYOUTS = Path(__file__).resolve().parent / "layouts"
_COORD_CSV: dict[int, Path] = {
    85: _LOCAL_LAYOUTS / "paxini_fingertip_15mm_85pts_synth.csv",
}
_COORD_LABEL = {
    127: "26mm·127pt",
    52: "15mm·52pt",
    85: "15mm·85pt·仿",
}
# Optional: the vendor reference repo ships measured clouds for the 127- and
# 52-point modules. Point PAXINI_REFERENCE_ASSETS at its assets/ folder to use
# them; without it those layouts fall back to a plain grid (the 85-point module
# this board streams uses the bundled synthetised layout above).
_ref_assets = os.environ.get("PAXINI_REFERENCE_ASSETS", "").strip()
if _ref_assets:
    _dir = Path(_ref_assets)
    for _n, _fname in ((127, "paxini_fingertip_26mm_127pts.csv"),
                       (52, "paxini_fingertip_15mm_52pts.csv")):
        if (_dir / _fname).is_file():
            _COORD_CSV[_n] = _dir / _fname


def lrc(data: bytes) -> int:
    return (-sum(data)) & 0xFF


def build_write_frame(address: int, payload: bytes) -> bytes:
    frame = (
        HEAD_REQUEST
        + bytes([0x00, 0x10])
        + address.to_bytes(2, "little")
        + len(payload).to_bytes(2, "little")
        + payload
    )
    return frame + bytes([lrc(frame)])


# ---------------------------------------------------------------------------
# Layout detection
# ---------------------------------------------------------------------------


def detect_layout(payload_len: int) -> list[int]:
    """Return the point count of each module block in a payload of this size.

    A block is ``6 + 3*N`` bytes (resultant + N distributed points). Known
    payload sizes are answered from a table; otherwise the block count is the
    largest ``k`` in 1..8 for which the payload splits evenly.
    """
    if payload_len in KNOWN_LAYOUTS:
        return list(KNOWN_LAYOUTS[payload_len])
    if payload_len == 0:
        return []
    best: Optional[list[int]] = None
    for k in range(1, 9):
        rest = payload_len - 6 * k
        if rest > 0 and rest % (3 * k) == 0:
            n = rest // (3 * k)
            if n > 0:
                best = [n] * k  # keep the largest k (finest split)
    if best:
        return best
    raise ValueError(f"cannot infer a module layout for a {payload_len}-byte payload")


def module_name(index: int, count: int) -> str:
    if count >= 4 and index < 4:
        return ("thumb", "index", "middle", "ring")[index]
    return f"module{index + 1}"


def _load_coords(path: Path) -> np.ndarray:
    import csv

    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append((float(row["X"]), float(row["Y"]), float(row["Z"])))
    return np.asarray(rows, dtype=np.float64)


def point_positions(n_points: int) -> tuple[np.ndarray, str]:
    """Return (N,3) point positions in mm plus a short label for the geometry.

    The third column is the height above the base plane: the PaXini fingertip
    modules are curved silicone caps, so Z describes the dome that the points
    sit on (1.9 -> 6.7 mm for the 15 mm module).
    """
    path = _COORD_CSV.get(n_points)
    if path is not None and path.exists():
        xyz = _load_coords(path)
        if xyz.shape[0] == n_points:
            return xyz, _COORD_LABEL.get(n_points, f"{n_points}pt")
    # Fall back to a flat grid with a fingertip-like aspect ratio.
    best = None
    for cols in range(2, n_points + 1):
        rows = int(np.ceil(n_points / cols))
        aspect = cols / rows
        score = abs(np.log(aspect / 0.72))
        if best is None or score < best[0]:
            best = (score, cols, rows)
    _, cols, rows = best
    idx = np.arange(n_points)
    xyz = np.zeros((n_points, 3), dtype=np.float64)
    xyz[:, 0] = idx % cols
    xyz[:, 1] = idx // cols
    return xyz, f"grid:{cols}x{rows}"


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def parse_force_vectors(data: bytes, n_points: int) -> np.ndarray:
    """Parse N*3 distributed-force bytes into an (N, 3) float array in Newtons."""
    expected = n_points * 3
    if len(data) < expected:
        raise ValueError(f"expected {expected} force bytes, got {len(data)}")
    raw = (
        np.frombuffer(data[:expected], dtype=np.uint8)
        .reshape(n_points, 3)
        .astype(np.int16)
    )
    vec = np.empty((n_points, 3), dtype=np.float64)
    vec[:, 0] = np.where(raw[:, 0] <= 127, raw[:, 0], raw[:, 0] - 256)
    vec[:, 1] = np.where(raw[:, 1] <= 127, raw[:, 1], raw[:, 1] - 256)
    vec[:, 2] = raw[:, 2]  # Fz unsigned, per the protocol document
    return vec * FORCE_SCALE_N


def parse_payload_resultant_only(payload: bytes) -> list[tuple[int, int, int]]:
    """Parse a resultant-only payload: 6 bytes (3 x int16) per module."""
    out = []
    for off in range(0, len(payload) - 5, 6):
        out.append(
            tuple(
                int.from_bytes(payload[off + 2 * i : off + 2 * i + 2], "little", signed=True)
                for i in range(3)
            )
        )
    return out


def parse_payload(payload: bytes, layout: list[int]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Split a payload into per-module (N,3) distributed force and (3,) resultant."""
    distributed: dict[str, np.ndarray] = {}
    resultant: dict[str, np.ndarray] = {}
    offset = 0
    for i, n in enumerate(layout):
        block = 6 + 3 * n
        if len(payload) < offset + block:
            raise ValueError(
                f"payload too short for block {i}: have {len(payload)} bytes, "
                f"need {offset + block}"
            )
        raw_res = payload[offset : offset + 6]
        res = np.array(
            [int.from_bytes(raw_res[2 * j : 2 * j + 2], "little", signed=True) for j in range(3)],
            dtype=np.float64,
        )
        name = module_name(i, len(layout))
        resultant[name] = res
        distributed[name] = parse_force_vectors(payload[offset + 6 : offset + block], n)
        offset += block
    return distributed, resultant


def extract_frame(buffer: bytearray, max_body: int = 8192) -> Optional[bytes]:
    """Pop one complete, LRC-valid AA56 frame from ``buffer`` (None if incomplete)."""
    while True:
        head = buffer.find(HEAD_AUTO_PUSH)
        if head < 0:
            keep = buffer[-1:] if buffer.endswith(HEAD_AUTO_PUSH[:1]) else b""
            buffer.clear()
            buffer.extend(keep)
            return None
        if head > 0:
            del buffer[:head]
        if len(buffer) < 5:
            return None
        body_len = int.from_bytes(buffer[3:5], "little")
        if body_len < 1 or body_len > max_body:
            del buffer[0]
            continue
        total = 5 + body_len + 1
        if len(buffer) < total:
            return None
        frame = bytes(buffer[:total])
        if frame[-1] != lrc(frame[:-1]):
            del buffer[0]
            continue
        del buffer[:total]
        return frame


def frame_body_len(frame: bytes) -> int:
    return int.from_bytes(frame[3:5], "little")


def frame_status(frame: bytes) -> int:
    return frame[5]


def frame_payload(frame: bytes) -> bytes:
    return frame[6 : 5 + frame_body_len(frame)]


@dataclass
class Frame:
    t: float  # monotonic timestamp at parse time
    force: dict[str, np.ndarray] = field(default_factory=dict)     # (N,3) N
    resultant: dict[str, np.ndarray] = field(default_factory=dict)  # (3,) raw int16


class PaxiniLink:
    """Blocking reader for the AA56 auto-push stream."""

    def __init__(
        self,
        port: str = DEFAULT_PORT,
        *,
        layout: Optional[list[int]] = None,
        baudrate: int = BAUDRATE,
        dtr: bool = False,
        rts: bool = True,
        settle_s: float = 0.75,
    ) -> None:
        self.port = port
        self.layout = layout
        self.baudrate = baudrate
        self.dtr = dtr
        self.rts = rts
        self.settle_s = settle_s
        self.ser: Optional[serial.Serial] = None
        self.buffer = bytearray()
        self.rx_bytes = 0
        self.discarded = 0

    # -- lifecycle ---------------------------------------------------------
    def open(self) -> None:
        self.ser = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=1,
            write_timeout=0.5,
            inter_byte_timeout=0.001,
            exclusive=True,
            xonxoff=False,
            rtscts=False,
        )
        self.ser.dtr = self.dtr
        self.ser.rts = self.rts
        time.sleep(self.settle_s)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

    def close(self, *, disable_stream: bool = True) -> None:
        if self.ser is None:
            return
        try:
            if disable_stream and self.ser.is_open:
                self.ser.write(DISABLE_AUTO_PUSH)
                self.ser.flush()
        except (OSError, serial.SerialException):
            pass
        try:
            self.ser.close()
        except Exception:
            pass
        self.ser = None

    def __enter__(self) -> "PaxiniLink":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- commands (only the sequence already validated in paxini.py) -------
    def enable_stream(self, *, drain_s: float = 0.15) -> None:
        assert self.ser is not None
        self.ser.write(DISABLE_AUTO_PUSH)
        self.ser.flush()
        time.sleep(0.2)
        self._drain(quiet_s=drain_s)
        self.ser.write(
            build_write_frame(ADDR_DATA_TYPE, bytes([DATA_TYPE_RESULTANT_AND_DISTRIBUTED]))
        )
        self.ser.flush()
        time.sleep(0.05)
        self._drain(quiet_s=drain_s)
        self.buffer.clear()
        self.ser.reset_input_buffer()
        self.ser.write(ENABLE_AUTO_PUSH)
        self.ser.flush()

    def _drain(self, *, quiet_s: float = 0.15, timeout_s: float = 1.0) -> None:
        assert self.ser is not None
        deadline = time.monotonic() + timeout_s
        quiet_at = time.monotonic() + quiet_s
        while time.monotonic() < deadline:
            n = self.ser.in_waiting
            if n:
                self.ser.read(n)
                quiet_at = time.monotonic() + quiet_s
            elif time.monotonic() >= quiet_at:
                break
            else:
                time.sleep(0.005)

    # -- reading -----------------------------------------------------------
    def _feed(self) -> None:
        assert self.ser is not None
        n = self.ser.in_waiting
        if n:
            chunk = self.ser.read(n)
            self.rx_bytes += len(chunk)
            self.buffer.extend(chunk)

    def read_frame(self, timeout_s: float = 1.0) -> Optional[Frame]:
        """Return the next complete parsed frame, or None on timeout."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            raw = extract_frame(self.buffer)
            if raw is not None:
                frame = self._to_frame(raw)
                if frame is not None:
                    return frame
                continue
            if self.ser.in_waiting:
                self._feed()
            else:
                time.sleep(0.001)
        return None

    def measure_layout(self, timeout_s: float = 2.0) -> list[int]:
        """Wait for one frame and infer the module layout from its payload size."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            raw = extract_frame(self.buffer)
            if raw is not None:
                self.layout = detect_layout(len(frame_payload(raw)))
                return self.layout
            if self.ser.in_waiting:
                self._feed()
            else:
                time.sleep(0.001)
        raise TimeoutError("no frame received while measuring the layout")

    def _to_frame(self, raw: bytes) -> Optional[Frame]:
        status = frame_status(raw)
        if status != 0:
            raise RuntimeError(f"board reported error status 0x{status:02X}")
        payload = frame_payload(raw)
        if self.layout is None:
            self.layout = detect_layout(len(payload))
        try:
            distributed, resultant = parse_payload(payload, self.layout)
        except ValueError:
            self.discarded += 1
            return None
        return Frame(t=time.monotonic(), force=distributed, resultant=resultant)

"""Packets between the Mac (robot body) and the Pi (onboard computer). UDP, little-endian, fixed size.

SENSORS  Mac -> Pi  every 5 ms (wall mode) or per tick (sim mode): raw sensor readings + sim time + clock flags
TARGETS  Pi  -> Mac every 20 ms: 16 motor targets + command used + source + echoed timestamps + actuator mode
         (+ the Pi's own sensor-to-reply latency, only when the sensor packet asked for it with FLAG_WANT_DWELL)
RADIO    Mac -> Pi  every 20 ms: the command + command-source mode (radio vs stick)

Lost packets are not resent; the receiver keeps the newest one (`Newest`), like a sensor bus.
"""
from __future__ import annotations

import socket
import struct
import sys
import time
from dataclasses import dataclass, field

import numpy as np

PROTO = 4
PROTO_LEGACY = 3         # accept v3 sensor/target/radio bodies (byte-identical to v4)
SENSOR_PORT = 47010      # the Pi listens here (SENSORS and RADIO)
TARGET_PORT = 47011      # the Mac listens here (TARGETS)

_HDR = struct.Struct("<BBII")                 # proto, kind, run_id, seq
_SENS = struct.Struct("<ddB16f16f4f3f")       # t_send, t_sim, flags, q, dq, quat_wxyz, gyro
_TGT = struct.Struct("<Ifdd16f3fBB")          # sensor_seq, compute_ms, t_echo, t_sim_echo, targets, cmd, src, act_mode
_TGT_DWELL = struct.Struct("<f")              # optional tail: dwell_ms
_RAD = struct.Struct("<6fB")                  # vx, vy, wz, pose_h, pose_pitch, pose_roll, cmd_mode
# v4 handshake (own message): sha256 hex (64 ascii) + threads + load_sim code
_HS = struct.Struct("<64sBB")                # policy_sha256, threads, load_sim (0=off,1=hw,2=auto)

K_SENS, K_TGT, K_RAD, K_HS = 1, 2, 3, 4

LOAD_SIM_CODES = {"off": 0, "hw": 1, "auto": 2}
LOAD_SIM_NAMES = {v: k for k, v in LOAD_SIM_CODES.items()}

# Sensors.flags bitmask
FLAG_SIM_CLOCK = 1       # Pi must not free-run on wall time; step only when FLAG_TICK_REQ is set
FLAG_TICK_REQ = 2        # run one policy step on this sensor packet and reply immediately
# Report Targets.dwell_ms on the reply. Opt-in so an older Mac never receives the longer packet; an older Pi
# ignores the bit and the Mac falls back to its own round trip.
FLAG_WANT_DWELL = 4

# Targets.src (actual source used on this tick)
SRC_NONE, SRC_RADIO, SRC_STICK = 0, 1, 2
SRC_NAMES = {SRC_NONE: "none", SRC_RADIO: "radio", SRC_STICK: "stick"}

# Radio.mode (command source policy for the run)
CMD_MODE_AUTO, CMD_MODE_RADIO, CMD_MODE_STICK = 0, 1, 2
CMD_MODE_NAMES = {CMD_MODE_AUTO: "auto", CMD_MODE_RADIO: "radio", CMD_MODE_STICK: "stick"}

# Targets.act_mode (for staged radio-loss / hardware safe-state handling)
ACT_ACTIVE, ACT_DAMP, ACT_DISABLE = 0, 1, 2

# Rising-edge pad bits (Xbox A/B/X/Y) in Targets.pad_bits when the stick is on the Pi.
PAD_A, PAD_B, PAD_X, PAD_Y = 1, 2, 4, 8


@dataclass
class Sensors:
    run_id: int
    seq: int
    t_send: float
    q: np.ndarray
    dq: np.ndarray
    quat_wxyz: np.ndarray
    gyro: np.ndarray
    t_sim: float = 0.0
    flags: int = 0


@dataclass
class Targets:
    run_id: int
    seq: int
    sensor_seq: int
    compute_ms: float
    t_echo: float
    targets: np.ndarray
    cmd: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))   # the (vx, vy, wz) the policy got
    src: int = SRC_NONE
    t_sim_echo: float = 0.0
    act_mode: int = ACT_ACTIVE
    # Pi-side latency: kernel arrival of the sensor packet -> this reply leaving (ms). The part of the round trip
    # the robot also has (wake-up + compute + anything else holding the Pi), without the Mac and the cable.
    # Negative = not reported.
    dwell_ms: float = -1.0
    # Optional trailer after dwell (same opt-in): latest HealthMonitor max temp (°C). Negative = not reported.
    max_temp_c: float = -1.0
    # Optional trailer after max_temp: rising-edge bitmask of Pi USB pad (PAD_A/B/X/Y). Negative = not reported.
    pad_bits: float = -1.0


@dataclass
class Radio:
    run_id: int
    seq: int
    cmd: np.ndarray
    mode: int = CMD_MODE_RADIO


@dataclass
class Handshake:
    """v4 Mac↔Pi identity: policy sha, torch threads, load_sim. Sensor/target bodies stay v3-identical."""
    run_id: int
    seq: int
    policy_sha256: str
    threads: int = 1
    load_sim: str = "off"  # off | hw | auto


def _f(a, n):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    if a.size != n:
        raise ValueError(f"expected {n} values, got {a.size}")
    return a.tolist()


def pack(m) -> bytes:
    if isinstance(m, Sensors):
        body = _SENS.pack(float(m.t_send), float(m.t_sim), int(m.flags),
                          *_f(m.q, 16), *_f(m.dq, 16), *_f(m.quat_wxyz, 4), *_f(m.gyro, 3))
        kind = K_SENS
    elif isinstance(m, Targets):
        body = _TGT.pack(int(m.sensor_seq), float(m.compute_ms), float(m.t_echo), float(m.t_sim_echo),
                         *_f(m.targets, 16), *_f(m.cmd, 3), int(m.src), int(m.act_mode))
        if m.dwell_ms >= 0.0:
            body += _TGT_DWELL.pack(float(m.dwell_ms))
            # Always pair dwell with max_temp when reporting dwell (older Macs ignore the extra float).
            body += _TGT_DWELL.pack(float(m.max_temp_c if m.max_temp_c is not None else -1.0))
            # Pad edges are opt-in after max_temp; older Macs that only expect 2 trailers still match sizes
            # without this float, so only append when reported (>= 0).
            if m.pad_bits is not None and float(m.pad_bits) >= 0.0:
                body += _TGT_DWELL.pack(float(m.pad_bits))
        kind = K_TGT
    elif isinstance(m, Radio):
        body = _RAD.pack(*_f(m.cmd, 6), int(m.mode))
        kind = K_RAD
    elif isinstance(m, Handshake):
        sha = (m.policy_sha256 or "").encode("ascii")[:64]
        sha = sha + b"\0" * (64 - len(sha))
        ls = LOAD_SIM_CODES.get(str(m.load_sim).lower(), 0)
        body = _HS.pack(sha, int(m.threads) & 0xFF, int(ls) & 0xFF)
        kind = K_HS
    else:
        raise TypeError(type(m))
    return _HDR.pack(PROTO, kind, m.run_id, m.seq) + body


def unpack(b: bytes):
    """The message in `b`, or None if it is not a valid packet of this protocol."""
    if len(b) < _HDR.size:
        return None
    proto, kind, run_id, seq = _HDR.unpack_from(b)
    body = b[_HDR.size:]
    # Sensor/target/radio: accept v3 or v4 headers (bodies are byte-identical).
    if kind in (K_SENS, K_TGT, K_RAD) and proto not in (PROTO, PROTO_LEGACY):
        return None
    if kind == K_HS and proto != PROTO:
        return None
    if kind == K_SENS and len(body) == _SENS.size:
        v = _SENS.unpack(body)
        a = np.asarray(v[3:], dtype=np.float32)
        return Sensors(run_id, seq, v[0], a[0:16], a[16:32], a[32:36], a[36:39], t_sim=v[1], flags=v[2])
    if kind == K_TGT and len(body) in (_TGT.size, _TGT.size + _TGT_DWELL.size,
                                       _TGT.size + 2 * _TGT_DWELL.size,
                                       _TGT.size + 3 * _TGT_DWELL.size):
        v = _TGT.unpack_from(body)
        dwell = max_temp = pad_bits = -1.0
        if len(body) >= _TGT.size + _TGT_DWELL.size:
            dwell = _TGT_DWELL.unpack_from(body, _TGT.size)[0]
        if len(body) >= _TGT.size + 2 * _TGT_DWELL.size:
            max_temp = _TGT_DWELL.unpack_from(body, _TGT.size + _TGT_DWELL.size)[0]
        if len(body) >= _TGT.size + 3 * _TGT_DWELL.size:
            pad_bits = _TGT_DWELL.unpack_from(body, _TGT.size + 2 * _TGT_DWELL.size)[0]
        return Targets(run_id, seq, v[0], v[1], v[2], np.asarray(v[4:20], dtype=np.float32),
                       np.asarray(v[20:23], dtype=np.float32), v[23], t_sim_echo=v[3], act_mode=v[24],
                       dwell_ms=dwell, max_temp_c=max_temp, pad_bits=pad_bits)
    if kind == K_RAD and len(body) == _RAD.size:
        v = _RAD.unpack(body)
        return Radio(run_id, seq, np.asarray(v[:6], dtype=np.float32), mode=v[6])
    if kind == K_HS and len(body) == _HS.size:
        sha_b, threads, ls = _HS.unpack(body)
        sha = sha_b.split(b"\0", 1)[0].decode("ascii", errors="replace")
        return Handshake(run_id, seq, sha, threads=int(threads),
                         load_sim=LOAD_SIM_NAMES.get(int(ls), "off"))
    return None


def check_execution(handshake: Handshake | None, execution: dict | None) -> str | None:
    """Return a refuse reason if job.execution is present and mismatches the Pi handshake; else None.

    When `execution` is absent/empty, skip (legacy jobs / Task 5 tests).
    """
    if not execution:
        return None
    if handshake is None:
        return "Pi did not send a v4 handshake (redeploy onboard.py?)"
    want_sha = str(execution.get("policy_sha256") or "")
    if want_sha and handshake.policy_sha256 != want_sha:
        return (f"policy_sha256 mismatch: job {want_sha[:12]}… vs Pi {handshake.policy_sha256[:12]}…")
    if "threads" in execution and int(execution["threads"]) != int(handshake.threads):
        return f"threads mismatch: job {execution['threads']} vs Pi {handshake.threads}"
    if "load_sim" in execution and str(execution["load_sim"]) != str(handshake.load_sim):
        return f"load_sim mismatch: job {execution['load_sim']!r} vs Pi {handshake.load_sim!r}"
    return None


class Newest:
    """Keeps only messages newer than the last accepted one. A different run_id starts over (new_run = True)."""

    def __init__(self):
        self.run_id = None
        self.seq = -1
        self.new_run = False

    def accept(self, m) -> bool:
        self.new_run = False
        if m.run_id != self.run_id:
            self.new_run = self.run_id is not None
            self.run_id, self.seq = m.run_id, m.seq
            return True
        if m.seq <= self.seq:
            return False
        self.seq = m.seq
        return True


# Kernel arrival stamps (CLOCK_REALTIME, comparable with time.time()). They include the time a datagram sat in
# the socket while the receiving thread was held up, which a stamp taken after recv() would miss.
if sys.platform.startswith("linux"):
    _TS_OPT = _TS_CMSG = getattr(socket, "SO_TIMESTAMPNS", 35)     # struct timespec
    _TS_FMT, _TS_SCALE = struct.Struct("@ll"), 1e-9
elif sys.platform == "darwin":
    _TS_OPT, _TS_CMSG = getattr(socket, "SO_TIMESTAMP", 0x400), 0x02  # SCM_TIMESTAMP, struct timeval
    _TS_FMT, _TS_SCALE = struct.Struct("@li"), 1e-6
else:
    _TS_OPT = _TS_CMSG = _TS_FMT = None
    _TS_SCALE = 0.0


def enable_rx_timestamps(sock) -> bool:
    """Ask the kernel to stamp every datagram's arrival. False where unsupported (recv_stamped then stamps on read)."""
    if _TS_OPT is None:
        return False
    try:
        sock.setsockopt(socket.SOL_SOCKET, _TS_OPT, 1)
        return True
    except OSError:
        return False


def recv_stamped(sock, stamped: bool, bufsize: int = 2048):
    """(bytes, addr, arrival wall time). Raises BlockingIOError on an empty non-blocking socket, like recvfrom."""
    if not stamped:
        b, addr = sock.recvfrom(bufsize)
        return b, addr, time.time()
    b, anc, _flags, addr = sock.recvmsg(bufsize, socket.CMSG_SPACE(16))
    now = time.time()
    for level, kind, data in anc:
        if level == socket.SOL_SOCKET and kind == _TS_CMSG and len(data) >= _TS_FMT.size:
            sec, frac = _TS_FMT.unpack_from(data)
            t = sec + frac * _TS_SCALE
            if 0.0 <= now - t < 5.0:             # outside that, the wall clock stepped: use the read time
                return b, addr, t
    return b, addr, now

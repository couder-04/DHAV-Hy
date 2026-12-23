"""The rest of the robot's onboard work, running next to the policy on the same Raspberry Pi 4.

On the real robot the policy does not have the Pi to itself (imp.txt line 42: "Policy runs at 50 Hz (200 Hz loop
beneath it). Onboard computer is an RPi 4B"): the 200 Hz motor CAN daemon, the 200 Hz IMU/AHRS reader and the RC
receiver parser all wake up between policy ticks on the same four Cortex-A72 cores, which share ONE 1 MB L2 cache.
Every wake-up walks their own buffers and evicts the policy's weights, so inference on a busy robot is slower and
much spikier than inference on an idle bench Pi. LoadSim reproduces that contention so `compute_ms` measured here
is not optimistic.

Mode: off (idle bench Pi) | hw (always on) | auto (on when running on ARM, i.e. on the Pi itself).
"""
from __future__ import annotations

import platform
import threading
import time

import numpy as np

DAEMONS = {"motor": 200.0, "imu": 200.0, "rc": 50.0}      # name -> wake-up rate (Hz)
L2_KB = 1024                                              # Pi 4 shared L2


def resolve_load_sim(mode: str, machine: str | None = None, system: str | None = None) -> bool:
    """Whether the onboard-load threads should run.

    'auto' means "on the robot's computer, nowhere else": Linux on ARM. Checking the architecture alone would also
    catch an Apple Silicon dev Mac, where these threads would only slow the test suite down.
    """
    if mode == "hw":
        return True
    if mode == "off":
        return False
    if mode != "auto":
        raise ValueError(f"load-sim mode must be off, hw or auto; got {mode!r}")
    mach = (machine if machine is not None else platform.machine()).lower()
    sysname = (system if system is not None else platform.system()).lower()
    return sysname == "linux" and mach in ("aarch64", "arm64", "armv7l")


class LoadSim:
    """One thread per onboard daemon, each waking at its own rate and touching `buf_kb` of its own memory."""

    def __init__(self, enabled: bool = True, buf_kb: int = 256, rates: dict[str, float] | None = None):
        self.enabled = bool(enabled)
        self.buf_kb = max(1, int(buf_kb))
        self.rates = dict(rates or DAEMONS)
        self.ticks = {k: 0 for k in self.rates}
        self.late = {k: 0 for k in self.rates}
        self._bufs: dict[str, np.ndarray] = {}
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def burst(self, name: str) -> None:
        """One daemon wake-up: a cache-line-strided read-modify-write over its buffer."""
        buf = self._bufs.get(name)
        if buf is None:
            buf = self._bufs[name] = np.zeros(self.buf_kb * 1024 // 8, dtype=np.float64)
        buf[::8] += 1.0                       # 8 float64 = one 64 B cache line
        self.ticks[name] += 1

    def _loop(self, name: str) -> None:
        period = 1.0 / float(self.rates[name])
        nxt = time.monotonic()
        while not self._stop.is_set():
            self.burst(name)
            nxt += period
            slack = nxt - time.monotonic()
            if slack > 0:
                self._stop.wait(slack)
            else:
                self.late[name] += 1
                nxt = time.monotonic()

    def start(self) -> None:
        if not self.enabled or self._threads:
            return
        for name in self.rates:
            t = threading.Thread(target=self._loop, args=(name,), daemon=True, name=f"hwload-{name}")
            t.start()
            self._threads.append(t)

    def close(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(1.0)
        self._threads.clear()

    def summary(self) -> dict:
        return {"enabled": self.enabled, "buf_kb": self.buf_kb,
                "daemons": {k: round(v, 1) for k, v in self.rates.items()},
                "wakeups": dict(self.ticks), "late_wakeups": dict(self.late)}

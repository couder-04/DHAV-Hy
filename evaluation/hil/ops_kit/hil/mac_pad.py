"""Mac-side Xbox / gamepad with RC-like deadzone, expo and update rate (Flysky / Radiomaster feel)."""
from __future__ import annotations

import struct
import threading
import time
from pathlib import Path


# Match typical RC: ~10% deadzone, expo curve, ~50–100 Hz poll (we use 50 Hz).
DEADZONE = 0.10
EXPO = 0.35
RATE_HZ = 50.0


def _shape(x: float, dz: float = DEADZONE, expo: float = EXPO) -> float:
    ax = abs(x)
    if ax < dz:
        return 0.0
    y = (ax - dz) / (1.0 - dz)
    y = y * (1.0 - expo) + (y * y * y) * expo
    return y if x >= 0.0 else -y


class MacPad:
    """Linux/macOS joystick reader. Axes: 0=strafe(vy), 1=forward(vx), 3=turn(wz) by default (Xbox)."""

    def __init__(self, path: str = "auto", axes=(1, 0, 3), buttons=(0, 1, 2, 3),
                 vx_max: float = 1.0, wz_max: float = 1.0):
        self.axes_i = tuple(int(a) for a in axes)
        self.buttons_i = tuple(int(b) for b in buttons)  # A B X Y
        self.vx_max, self.wz_max = float(vx_max), float(wz_max)
        self.axes = [0.0] * 8
        self.buttons = [0] * 16
        self._edge = [0] * 16
        self.dev = None
        self.path = self._find(path)
        self._stop = threading.Event()
        if self.path:
            self.dev = open(self.path, "rb", buffering=0)
            threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _find(path: str) -> str | None:
        if path and path not in ("auto", "none"):
            return path if Path(path).exists() else None
        if path == "none":
            return None
        for p in ("/dev/input/js0", "/dev/input/js1"):
            if Path(p).exists():
                return p
        return None

    def _loop(self):
        # js_event: time u32, value i16, type u8, number u8
        fmt = "<IhBB"
        n = struct.calcsize(fmt)
        period = 1.0 / RATE_HZ
        while not self._stop.is_set():
            t0 = time.monotonic()
            while True:
                try:
                    import select
                    r, _, _ = select.select([self.dev], [], [], 0.0)
                    if not r:
                        break
                    data = self.dev.read(n)
                except Exception:
                    break
                if not data or len(data) < n:
                    break
                _, value, typ, number = struct.unpack(fmt, data)
                if typ & 0x02 and number < len(self.axes):          # axis
                    self.axes[number] = max(-1.0, min(1.0, value / 32767.0))
                elif typ & 0x01 and number < len(self.buttons):      # button
                    self.buttons[number] = 1 if value else 0
            dt = period - (time.monotonic() - t0)
            if dt > 0:
                time.sleep(dt)

    def cmd(self) -> tuple[float, float, float]:
        """(vx, vy, wz) in [-max, max] with deadzone + expo."""
        if not self.path:
            return 0.0, 0.0, 0.0
        ax = self.axes
        # Xbox: left Y (forward, often inverted), left X (strafe), right X (turn)
        vx = -_shape(ax[self.axes_i[0]]) * self.vx_max
        vy = _shape(ax[self.axes_i[1]]) * self.vx_max * 0.5
        wz = _shape(ax[self.axes_i[2]]) * self.wz_max
        return float(vx), float(vy), float(wz)

    def edge(self, name: str) -> bool:
        """True once when A/B/X/Y is pressed."""
        idx = {"A": 0, "B": 1, "X": 2, "Y": 3}.get(name)
        if idx is None or idx >= len(self.buttons_i):
            return False
        b = self.buttons_i[idx]
        down = self.buttons[b] if b < len(self.buttons) else 0
        was = self._edge[b]
        self._edge[b] = down
        return bool(down and not was)

    def close(self):
        self._stop.set()
        if self.dev is not None:
            try:
                self.dev.close()
            except Exception:
                pass

"""The pilot's RC downlink, from the start line to the robot up to 100 m away.

On eval day the pilot stands at the start and the robot ends the dash 100 m downrange (imp.txt lines 10, 16-17),
so the commands it obeys are not the commands the pilot's thumb is making: a 2.4 GHz link adds frame + RF latency,
each channel arrives quantised to the transmitter's resolution (11 bit on common FrSky/Spektrum gear), and link
margin falls with distance, so frames go missing in bursts exactly where the pilot needs crisp braking.

RCLink.tick() returns the command that actually reached the robot, or None when no frame got through. The caller
simply does not transmit on a None, which leaves the existing onboard RC-loss path in charge (imp.txt line 24:
"On RC loss, the robot goes to the stance position defined in the repo").
"""
from __future__ import annotations

import collections

import numpy as np

DEFAULT_LIMITS = {"vx": (-0.5, 8.0), "vy": (-1.0, 1.0), "wz": (-3.0, 3.0)}


def limits_from_deploy_cfg(cfg: dict | None) -> dict:
    """The stick-to-velocity range each channel spans, from the policy's own deploy.yaml."""
    lim = dict(DEFAULT_LIMITS)
    tw = (cfg or {}).get("twist_command") or {}
    for key, name in (("lin_vel_x", "vx"), ("lin_vel_y", "vy"), ("ang_vel_z", "wz")):
        if key in tw:
            lim[name] = (float(tw[key][0]), float(tw[key][1]))
    return lim


class RCLink:
    def __init__(self, limits: dict | None = None, latency_ms: float = 18.0, jitter_ms: float = 6.0,
                 bits: int = 11, drop_prob: float = 0.004, drop_burst_ms: tuple[float, float] = (40.0, 150.0),
                 range_m: float = 100.0, range_factor: float = 3.0, seed: int = 0, enabled: bool = True):
        self.enabled = bool(enabled)
        lim = dict(DEFAULT_LIMITS)
        lim.update(limits or {})
        self.lim = [tuple(float(v) for v in lim[k]) for k in ("vx", "vy", "wz")]
        self.latency_s = max(0.0, float(latency_ms)) * 1e-3
        self.jitter_s = max(0.0, float(jitter_ms)) * 1e-3
        self.levels = max(1, (1 << int(bits)) - 1)
        self.drop_prob = max(0.0, float(drop_prob))
        self.drop_burst_s = (float(drop_burst_ms[0]) * 1e-3, float(drop_burst_ms[1]) * 1e-3)
        self.range_m = max(1e-6, float(range_m))
        self.range_factor = max(0.0, float(range_factor))
        self.rng = np.random.default_rng([int(seed), 911])
        self.reset()

    def reset(self) -> None:
        self._q: collections.deque[tuple[float, np.ndarray]] = collections.deque()
        self._last: np.ndarray | None = None
        self._blackout_until = -1.0
        self.frames_sent = 0
        self.frames_lost = 0
        self.bursts = 0
        self.max_burst_ms = 0.0

    def quantise(self, cmd) -> np.ndarray:
        """Each channel as the transmitter actually encodes it: `bits` steps across that axis' deploy.yaml range."""
        out = np.zeros(3, np.float32)
        for i, (lo, hi) in enumerate(self.lim):
            v = float(np.clip(np.asarray(cmd, np.float64).ravel()[i], lo, hi))
            span = hi - lo
            if span <= 0:
                out[i] = v
                continue
            u = round((v - lo) / span * self.levels) / self.levels
            out[i] = lo + u * span
        return out

    def _loss_prob(self, dist_m: float) -> float:
        reach = min(1.0, max(0.0, float(dist_m) / self.range_m))
        return min(1.0, self.drop_prob * (1.0 + self.range_factor * reach))

    def tick(self, t: float, cmd, dist_m: float = 0.0) -> np.ndarray | None:
        """One transmitter frame at wall/sim time `t`, with the robot `dist_m` downrange. None = nothing arrived."""
        if not self.enabled:
            return np.asarray(cmd, np.float32)
        t = float(t)
        if t >= self._blackout_until and self.rng.random() < self._loss_prob(dist_m):
            dur = float(self.rng.uniform(*self.drop_burst_s))
            self._blackout_until = t + dur
            self.bursts += 1
            self.max_burst_ms = max(self.max_burst_ms, dur * 1e3)
        if t < self._blackout_until:
            self.frames_lost += 1
            return None
        self.frames_sent += 1
        lat = self.latency_s
        if self.jitter_s > 0:
            lat = max(0.0, lat + float(self.rng.uniform(-self.jitter_s, self.jitter_s)))
        self._q.append((t + lat, self.quantise(cmd)))
        arrived = None
        while self._q and self._q[0][0] <= t + 1e-9:        # a frame due within a nanosecond has landed
            arrived = self._q.popleft()[1]
        if arrived is not None:
            self._last = arrived
        return None if self._last is None else self._last.copy()

    def summary(self) -> dict:
        total = self.frames_sent + self.frames_lost
        return {"enabled": self.enabled, "latency_ms": round(self.latency_s * 1e3, 2),
                "jitter_ms": round(self.jitter_s * 1e3, 2), "levels": self.levels,
                "frames": total, "frames_lost": self.frames_lost,
                "loss_fraction": round(self.frames_lost / total, 4) if total else 0.0,
                "dropout_bursts": self.bursts, "max_burst_ms": round(self.max_burst_ms, 1)}

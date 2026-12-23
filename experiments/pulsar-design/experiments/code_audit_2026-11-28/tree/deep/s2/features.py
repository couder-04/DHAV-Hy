"""Stage 2 input channels built from the frames (build contract B; research pages R1-R3).

Every group is causal: the value at tick t reads frames 0..t only. Three forms give the same numbers (to 1e-6):
  batch(frames)        numpy, one episode (T, 60) or a stack (B, T, 60)
  batch_torch(frames)  torch, (B, T, 60) or (T, 60), any device, float64 by default
  Stream               reset() once per episode, then step(frame) every 20 ms (the robot's form)
Each returns (values, fill): fill is True where an entry is a start fill (no real frame behind it).

Groups (switched on and off by the config `features: {...}`, see Config; all off by default, the user picks):
  phys_plus    16 joint torques from the PD law (hip, thigh, calf; wheels from the speed loop, motor-capped),
               4 wheel forces, 4 rim speeds, pitch and roll by atan2 (26)
  run_mean     whole-run average (T = inf) of the chosen channels: c_n = (x_1 + ... + x_n) / n
  stores       evidence stores for grip (gated by slip), motor (by saturation), payload (by knee torque in a quiet
               stance): P, b, b/P, 1/sqrt(P), count (5 each). P = P0 + sum w, b = P0 y0 + sum w y (information form)
  events       peak, count, time since the last event, for slip and saturation (3 each)
  delay_lags   EMA_T of a_(t-k) * d(qdot)_t, k = 0..5, pooled per leg (4 legs x 6 lags = 24)
  thin_filter  F2 rows (ages 10, 15, ..., 45) taken from a 5-frame box average instead of a single frame (H1 path),
               plus their mask (1 = real row)
  age          t and log(1 + t), t = tick x 0.02 s, no cap
Fill: `zero_after_norm`: normalise() sets every fill entry to exactly 0 after scaling (with the mask beside it).

The per-frame maths (torques, gates, readings) is one function for all three forms. The parts that run over time
(sums, maxima, fades, stores) are written twice: closed form over the whole episode, and as a step recursion.
The test (tests/s2/test_features.py) checks the two against each other.
"""
from collections import deque
from dataclasses import dataclass, fields

import numpy as np
from scipy.signal import lfilter

from deep.s1 import sense
from deep.s2 import targets as TG
from deep.s0 import worlds as W

DT = sense.DT
LEG_J = [j for j in range(16) if j % 4 != 3]            # hip, thigh, calf of FL, FR, RL, RR
KNEE, WHEEL = sense.KNEE, sense.WHEEL
STORES = ("grip", "motor", "payload")
EVENTS = ("slip", "sat")
STORE_OUT = ("P", "b", "mean", "inv_sqrt_P", "count")
EVENT_OUT = ("peak", "count", "since")
SAT_CLIP = 5.0               # saturation ratio |tau asked| / cap is clipped here (cap -> 0 near no-load speed)
EPS = 1e-6

# Hip and thigh constants the collect does not save yet (deploy.yaml of the drivers: kp 40, kd 1, scale 0.125 / 0.25,
# effort 40 / 40 / 80). Saved values win; hip/thigh kp and kd fall back to the driver's calf values.
LEG_DEFAULTS = dict(scale_hip=0.125, scale_thigh=0.25, effort_hip=40.0, effort_thigh=40.0, effort_calf=W.KNEE_EFFORT)


@dataclass
class Config:
    """`features: {...}` in a run config. Groups are off by default: an experiment switches on what it tests."""
    phys_plus: bool = False
    run_mean: bool = False
    stores: bool = False
    events: bool = False
    delay_lags: bool = False
    thin_filter: bool = False
    age: bool = False
    fill: str = "zero_after_norm"     # the only fill these groups use; sense.py's F1/F2 take it via FILLS too
    # parameters
    run_mean_of: tuple = ("frame",)   # "frame" (60 channels) and/or "phys_plus" (26)
    clip_legs: bool = True            # leg torques clipped at the effort limit, as the actuator does
    store_mode: str = "event"         # "event": one reading per event (its mean), "frame": one per frame
    store_p0: float = 1.0             # prior weight P0 (> 0): the stores read the prior before any evidence
    store_y0: tuple = (0.0, 0.0, 0.0)  # prior reading per store (grip, motor, payload)
    slip_thr: float = 0.3             # m/s: |rim speed - median rim speed| of a wheel (as slip_flag_*)
    quiet_gyro: float = 0.3           # rad/s: payload evidence only in a quiet stance ...
    quiet_qd: float = 0.5             # rad/s: ... with slow leg joints ...
    knee_min: float = 1.0             # N m: ... and loaded knees
    peak_keep: float = 1.0            # gamma in M_t = max(gamma M_(t-1), e_t); 1 keeps the largest ever
    lag_k: int = 5                    # lags 0..lag_k
    lag_fade_s: float = 1.0           # T of the EMA (option C start: s / (1 - a^n))
    n_raw: int = 10                   # thin_filter rows at the F2 ages of sense.ages(n_raw, n_thin, thin_every)
    n_thin: int = 8
    thin_every: int = 5
    thin_box: int = 5                 # box length (frames), ending at the sampled frame (delay (box - 1) / 2 ticks)
    thin_mask: bool = True

    @classmethod
    def from_dict(cls, d=None):
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        bad = set(d) - known
        if bad:
            raise ValueError(f"unknown features keys: {sorted(bad)}")
        for k in ("run_mean_of", "store_y0"):
            if k in d:
                d[k] = tuple(d[k])
        c = cls(**d)
        c.check()
        return c

    def check(self):
        if self.fill != "zero_after_norm":
            raise ValueError(f"features fill {self.fill!r}: only 'zero_after_norm' is defined")
        if self.store_mode not in ("event", "frame"):
            raise ValueError(f"store_mode {self.store_mode!r}")
        if not self.store_p0 > 0:
            raise ValueError("store_p0 must be > 0 (the prior weight)")
        if len(self.store_y0) != len(STORES) or set(self.run_mean_of) - {"frame", "phys_plus"}:
            raise ValueError("store_y0 needs 3 values; run_mean_of takes 'frame' and 'phys_plus'")
        return self


GROUPS = ("phys_plus", "run_mean", "stores", "events", "delay_lags", "thin_filter", "age")


# ----------------------------------------------------------------------------- names
def frame_names():
    j = TG.JOINTS
    return (["cmd_vx", "cmd_vy", "cmd_wz", "gyro_x", "gyro_y", "gyro_z", "grav_x", "grav_y", "grav_z"]
            + [f"q_{n}" for n in j] + [f"qdot_{n}" for n in j] + [f"act_{n}" for n in j]
            + ["pose_height", "pose_pitch", "pose_roll"])


def phys_names():
    return ([f"tau_{n}" for n in TG.JOINTS] + [f"f_wheel_{w}" for w in TG.WHEELS] + [f"rim_{w}" for w in TG.WHEELS]
            + ["pitch", "roll"])


def thin_ages(c):
    return sense.ages(c.n_raw, c.n_thin, c.thin_every)[c.n_raw:]          # F2 ages, oldest first (45, 40, ..., 10)


def group_names(c):
    """Channel names of every switched-on group, in output order."""
    src = {"frame": frame_names(), "phys_plus": phys_names()}
    out = {}
    if c.phys_plus:
        out["phys_plus"] = phys_names()
    if c.run_mean:
        out["run_mean"] = [f"mean_{n}" for s in c.run_mean_of for n in src[s]]
    if c.stores:
        out["stores"] = [f"store_{s}_{o}" for s in STORES for o in STORE_OUT]
    if c.events:
        out["events"] = [f"event_{e}_{o}" for e in EVENTS for o in EVENT_OUT]
    if c.delay_lags:
        out["delay_lags"] = [f"lag{k}_{w}" for k in range(c.lag_k + 1) for w in TG.WHEELS]
    if c.thin_filter:
        out["thin_filter"] = ([f"thin{a}_{n}" for a in thin_ages(c) for n in frame_names()]
                              + ([f"thin{a}_mask" for a in thin_ages(c)] if c.thin_mask else []))
    if c.age:
        out["age"] = ["age_t", "age_log1p_t"]
    return out


def names(c):
    return [n for v in group_names(c).values() for n in v]


def columns(c):
    """Column index ranges per group, like sense.layer_columns (for ablation, permutation and importance.py)."""
    cols, s = {}, 0
    for g, v in group_names(c).items():
        cols[g] = np.arange(s, s + len(v))
        s += len(v)
    return cols


def size(c):
    return sum(len(v) for v in group_names(c).values())


# ----------------------------------------------------------------------------- backends (numpy / torch, same calls)
class _Np:
    def f(self, x):
        return np.asarray(x, dtype=np.float64)

    def const(self, v, like):
        return np.asarray(v, dtype=np.float64)

    def clip(self, x, lo, hi):
        return np.minimum(np.maximum(x, lo), hi)

    def where(self, c, a, b):
        return np.where(c, a, b)

    def maximum(self, a, b):
        return np.maximum(a, b)

    def sort(self, x):
        return np.sort(x, axis=-1)

    def amax(self, x):
        return x.max(-1)

    def cat(self, xs):
        return np.concatenate(xs, -1)

    def stack(self, xs, ax):
        return np.stack(xs, ax)

    def cumsum(self, x, ax):
        return np.cumsum(x, axis=ax)

    def cummax(self, x, ax):
        return np.maximum.accumulate(x, axis=ax)

    def gather(self, x, idx):                  # along the last axis, per element
        return np.take_along_axis(x, idx, axis=-1)

    def take_time(self, x, idx):               # along axis -2, the same rows for every batch member
        return np.take(x, idx, axis=-2)

    def arange(self, n, like):
        return np.arange(n, dtype=np.float64)

    def iarange(self, n, like):
        return np.arange(n)

    def zeros(self, shape, like):
        return np.zeros(shape)

    def flt(self, b):
        return b.astype(np.float64)

    def false_like(self, v):
        return np.zeros(v.shape, bool)

    def to_int(self, x):
        return x.astype(np.int64)

    def ema(self, x, a):                       # s_t = a s_(t-1) + (1 - a) x_t from s = 0, along axis -2
        return lfilter([1 - a], [1, -a], x, axis=-2)

    sqrt, exp, log, log1p, abs, atan2, hypot = np.sqrt, np.exp, np.log, np.log1p, np.abs, np.arctan2, np.hypot
    isfinite = np.isfinite


class _Th:
    def __init__(self, dtype=None, device=None):
        import torch
        self.t, self.dtype, self.device = torch, dtype or torch.float64, device

    def f(self, x):
        x = x if isinstance(x, self.t.Tensor) else self.t.as_tensor(np.asarray(x))
        return x.to(dtype=self.dtype, device=self.device if self.device is not None else x.device)

    def const(self, v, like):
        return self.t.as_tensor(np.asarray(v, dtype=np.float64), dtype=like.dtype, device=like.device)

    def clip(self, x, lo, hi):
        return self.t.minimum(self.t.maximum(x, self._b(lo, x)), self._b(hi, x))

    def _b(self, v, like):
        return v if isinstance(v, self.t.Tensor) else self.t.as_tensor(v, dtype=like.dtype, device=like.device)

    def where(self, c, a, b):
        ref = next((v for v in (a, b) if isinstance(v, self.t.Tensor)), None)
        dt = ref.dtype if ref is not None else self.dtype
        return self.t.where(c, self.t.as_tensor(a, dtype=dt, device=c.device),
                            self.t.as_tensor(b, dtype=dt, device=c.device))

    def maximum(self, a, b):
        return self.t.maximum(a, self._b(b, a))

    def sort(self, x):
        return self.t.sort(x, dim=-1).values

    def amax(self, x):
        return x.amax(-1)

    def cat(self, xs):
        return self.t.cat(xs, -1)

    def stack(self, xs, ax):
        return self.t.stack(xs, ax)

    def cumsum(self, x, ax):
        return self.t.cumsum(x, dim=ax)

    def cummax(self, x, ax):
        return self.t.cummax(x, dim=ax).values

    def gather(self, x, idx):
        return self.t.gather(x, -1, idx)

    def take_time(self, x, idx):
        return self.t.index_select(x, x.dim() - 2, self.t.as_tensor(idx, device=x.device))

    def arange(self, n, like):
        return self.t.arange(n, dtype=like.dtype, device=like.device)

    def iarange(self, n, like):
        return self.t.arange(n, device=like.device)

    def zeros(self, shape, like):
        return self.t.zeros(shape, dtype=like.dtype, device=like.device)

    def flt(self, b):
        return b.to(self.dtype)

    def false_like(self, v):
        return self.t.zeros(v.shape, dtype=self.t.bool, device=v.device)

    def to_int(self, x):
        return x.long()

    def ema(self, x, a):
        s, out = self.t.zeros_like(x[..., 0, :]), []
        for i in range(x.shape[-2]):
            s = a * s + (1 - a) * x[..., i, :]
            out.append(s)
        return self.t.stack(out, -2)

    def sqrt(self, x):
        return self.t.sqrt(x)

    def exp(self, x):
        return self.t.exp(x)

    def log(self, x):
        return self.t.log(x)

    def log1p(self, x):
        return self.t.log1p(x)

    def abs(self, x):
        return self.t.abs(x)

    def atan2(self, a, b):
        return self.t.atan2(a, b)

    def hypot(self, a, b):
        return self.t.hypot(a, b)

    def isfinite(self, x):
        return self.t.isfinite(x)


NP = _Np()


def _hold_last(fr, xp):
    finite = xp.isfinite(fr)
    if xp is NP and finite.all():
        return fr
    # Put time last for the gather. The cumulative index refers only to this tick or an earlier tick.
    finite = finite.swapaxes(-1, -2)
    idx = xp.where(finite, xp.iarange(fr.shape[-2], fr), -1)
    last = xp.cummax(idx, -1)
    prev = xp.gather(fr.swapaxes(-1, -2), xp.maximum(last, 0))
    return xp.where(last >= 0, prev, 0.0).swapaxes(-1, -2)


def hold_last(frames):
    """Per channel, replace a missing reading with its last finite value or 0 before the first reading."""
    return _hold_last(NP.f(frames), NP)


# ----------------------------------------------------------------------------- per-frame maths (shared by all forms)
def consts(phys=None):
    """Per-joint PD constants (16,) and wheel constants from a driver's phys dict (sense.PHYS keys; hip/thigh keys
    optional, see LEG_DEFAULTS). A list of dicts gives one row per batch member (B, 16)."""
    if isinstance(phys, (list, tuple)):
        ks = [consts(p) for p in phys]
        return {k: np.stack([c[k] for c in ks]) for k in ks[0]}
    c = {**sense.PHYS, **LEG_DEFAULTS, **(phys or {})}
    kp, kd, sc, eff = np.zeros(16), np.zeros(16), np.zeros(16), np.full(16, np.inf)
    for i, part in enumerate(("hip", "thigh", "calf")):
        j = [4 * leg + i for leg in range(4)]
        kp[j] = c.get(f"kp_{part}", c["kp_calf"])
        kd[j] = c.get(f"kd_{part}", c["kd_calf"])
        sc[j] = c[f"scale_{part}"]
        eff[j] = c[f"effort_{part}"]
    return dict(kp=kp[LEG_J], kd=kd[LEG_J], scale=sc[LEG_J], effort=eff[LEG_J],
                kd_w=np.float64(c["kd_wheel"]), scale_w=np.float64(c["scale_wheel"]), r=np.float64(c["r_wheel"]),
                stall=np.float64(c["wheel_stall"]), noload=np.float64(c["wheel_noload"]))


def _k(K, name, x, xp, lead, joint):
    """A constant shaped to broadcast against x (..., n). Per-joint constants are (n,) or (B, n); wheel constants are
    () or (B,). Rows per batch member get `lead` time axes inserted after the batch axis."""
    v = xp.const(K[name], x)
    if v.ndim == (2 if joint else 1):
        v = v.reshape((v.shape[0],) + (1,) * lead + ((v.shape[1],) if joint else (1,)))
    return v


def frame_parts(fr, K, c, xp=NP, lead=1):
    """Everything that needs only the frame itself, for frames (..., 60). lead = time axes between batch and channel
    (1 for (B, T, 60), 0 for streaming (B, 60)). Returns a dict of (..., n) arrays and (...) gates/readings."""
    q, qd, a = fr[..., 9:25], fr[..., 25:41] / 0.05, fr[..., 41:57]
    gyro, g = fr[..., 3:6] / 0.25, fr[..., 6:9]
    kp, kd, sc, eff = (_k(K, n, fr, xp, lead, True) for n in ("kp", "kd", "scale", "effort"))
    tau_leg = kp * (sc * a[..., LEG_J] - q[..., LEG_J]) - kd * qd[..., LEG_J]
    if c.clip_legs:
        tau_leg = xp.clip(tau_leg, -eff, eff)
    kd_w, sc_w, r, stall, nl = (_k(K, n, fr, xp, lead, False) for n in ("kd_w", "scale_w", "r", "stall", "noload"))
    w = qd[..., WHEEL]
    tau_ask = kd_w * (sc_w * a[..., WHEEL] - w)                       # the speed loop (sense.physics_channels)
    cap = xp.where(tau_ask * w > 0, stall * xp.clip(1 - xp.abs(w) / nl, 0.0, 1.0), stall + 0 * w)
    tau_w = xp.clip(tau_ask, -cap, cap)
    f_w, rim = tau_w / r, w * r
    sh = tau_leg.shape[:-1]
    tau16 = xp.cat([tau_leg.reshape(sh + (4, 3)), tau_w.reshape(sh + (4, 1))]).reshape(sh + (16,))
    pitch = xp.atan2(-g[..., 0], xp.hypot(g[..., 1], g[..., 2]))      # = -asin(g_x) for |g| = 1 (sense.py sign)
    roll = xp.atan2(g[..., 1], -g[..., 2])                            # sense.roll_atan2
    phys = xp.cat([tau16, f_w, rim, pitch[..., None], roll[..., None]])
    # slip: a wheel's rim speed off the median of the four (the body speed is not in the frame)
    srt = xp.sort(rim)
    dev = xp.abs(rim - 0.5 * (srt[..., 1:2] + srt[..., 2:3]))
    slip_w = dev > c.slip_thr
    slip_mag = xp.amax(dev)
    n0 = W.MASS * W.G / 4
    y_grip = xp.amax(xp.where(slip_w, xp.abs(f_w), 0.0)) / n0         # traction used when it slips ~ mu (lower bound)
    # saturation: the speed loop asks for more torque than the motor curve gives
    sat_w = xp.abs(tau_ask) > cap
    ratio = xp.clip(xp.abs(tau_ask) / xp.maximum(cap, EPS), 0.0, SAT_CLIP)
    y_motor = xp.amax(xp.where(sat_w, xp.abs(w) / nl, 0.0))           # wheel speed share reached while capped
    # payload: knee torque in a quiet stance, per unit of gravity along the body's down axis
    quiet = (xp.sqrt((gyro * gyro).sum(-1)) < c.quiet_gyro) & (xp.amax(xp.abs(qd[..., LEG_J])) < c.quiet_qd)
    knee = xp.abs(tau16[..., KNEE]).sum(-1)
    pay_on = quiet & (knee > c.knee_min)
    y_pay = knee / xp.maximum(-g[..., 2], 0.5)
    return dict(frame=fr, phys=phys, qd=qd, a=a,
                gate=dict(grip=xp.flt(slip_w.any(-1)), motor=xp.flt(sat_w.any(-1)), payload=xp.flt(pay_on)),
                read=dict(grip=y_grip, motor=y_motor, payload=y_pay),
                mag=dict(slip=slip_mag, sat=xp.amax(ratio)),
                on=dict(slip=slip_w.any(-1), sat=sat_w.any(-1)))


def _shift(x, k, xp, ax=-1):
    """x delayed by k ticks along axis ax (-1 or -2), zeros before the start."""
    if k == 0:
        return x
    if ax == -1:
        if x.shape[-1] <= k:
            return xp.zeros(x.shape, x)
        return xp.cat([xp.zeros(tuple(x.shape[:-1]) + (k,), x), x[..., :-k]])
    if x.shape[-2] <= k:
        return xp.zeros(x.shape, x)
    return _cat_time(xp.zeros(tuple(x.shape[:-2]) + (k,) + tuple(x.shape[-1:]), x), x[..., :-k, :], xp)


def _cat_time(a, b, xp):
    if isinstance(a, np.ndarray):
        return np.concatenate([a, b], -2)
    return xp.t.cat([a, b], -2)


# ----------------------------------------------------------------------------- batch form (closed form over time)
def _store_batch(g, y, p0, y0, mode, xp):
    """One evidence store over a whole episode. g, y: (..., T). Returns P, b, b/P, 1/sqrt(P), count (each (..., T))."""
    T = g.shape[-1]
    rising = g * (1 - _shift(g, 1, xp))
    count = xp.cumsum(rising, -1)
    if mode == "frame":
        P = p0 + xp.cumsum(g, -1)
        b = p0 * y0 + xp.cumsum(g * y, -1)
    else:
        n = xp.iarange(T, g) + 0 * xp.to_int(g)                     # (..., T) tick index
        st = xp.cummax(xp.where(rising > 0, n, -1), -1)               # tick of the latest event start, -1 if none
        cy, cn = xp.cumsum(g * y, -1), xp.cumsum(g, -1)
        sti = xp.maximum(st, 0)
        cur_s = cy - xp.gather(cy - g * y, sti)                       # sums from that start (exclusive prefix)
        cur_n = cn - xp.gather(cn - g, sti)
        last = xp.where(count > 0, cur_s / xp.maximum(cur_n, 1.0), 0.0)   # running mean of the latest event
        closed = xp.cumsum(rising * _shift(last, 1, xp), -1)          # at each new start, the previous event's mean
        P = p0 + count
        b = p0 * y0 + closed + last
    return [P, b, b / P, 1 / xp.sqrt(P), count]


def _event_batch(on, mag, gamma, xp):
    T = on.shape[-1]
    n = xp.arange(T, mag) + 0 * mag
    if gamma == 1.0:
        peak = xp.cummax(mag, -1)
    else:                                       # max_s gamma^(t-s) e_s in log form (no overflow)
        lg = np.log(gamma)
        peak = xp.exp(n * lg + xp.cummax(xp.log(xp.maximum(mag, 1e-300)) - n * lg, -1))
        peak = xp.where(peak <= 1e-290, 0.0, peak)
    onf = xp.flt(on)
    count = xp.cumsum(onf * (1 - _shift(onf, 1, xp)), -1)
    last = xp.cummax(xp.where(on, n, -1.0), -1)
    since = xp.where(last >= 0, (n - last) * DT, (n + 1) * DT)        # before any event: as if one tick before t = 0
    return [peak, count, since]


def _batch(fr, c, K, xp):
    if fr.shape[-1] != sense.FRAME:
        raise ValueError(f"frames need {sense.FRAME} channels, got {fr.shape}")
    T = fr.shape[-2]
    fp = frame_parts(fr, K, c, xp, lead=1)
    n = xp.arange(T, fr)
    cnt = (n + 1)[:, None]
    out, fill = [], []

    def add(v, f=None):
        out.append(v)
        fill.append(f if f is not None else xp.false_like(v))

    if c.phys_plus:
        add(fp["phys"])
    if c.run_mean:
        src = xp.cat([fp[{"frame": "frame", "phys_plus": "phys"}[s]] for s in c.run_mean_of])
        add(xp.cumsum(src, -2) / cnt)
    if c.stores:
        parts = []
        for i, s in enumerate(STORES):
            parts += _store_batch(fp["gate"][s], fp["read"][s], c.store_p0, c.store_y0[i], c.store_mode, xp)
        add(xp.stack(parts, -1))
    if c.events:
        parts = []
        for e in EVENTS:
            parts += _event_batch(fp["on"][e], fp["mag"][e], c.peak_keep, xp)
        add(xp.stack(parts, -1))
    if c.delay_lags:
        qd = fp["qd"]
        dqd = qd - _shift(qd, 1, xp, -2)
        dqd = xp.where(n[:, None] > 0, dqd, 0.0)                     # no previous frame at t = 0
        a_f = np.exp(-DT / c.lag_fade_s)
        lags = []
        for k in range(c.lag_k + 1):
            p = _shift(fp["a"], k, xp, -2) * dqd
            lags.append(p.reshape(p.shape[:-1] + (4, 4)).mean(-1))    # pooled per leg (hip, thigh, calf, wheel)
        x = xp.cat(lags)
        add(xp.ema(x, a_f) / (1 - a_f ** cnt))
    if c.thin_filter:
        vals, fl = _thin_batch(fr, c, xp)
        add(vals, fl)
    if c.age:
        t = (n * DT)[:, None] + 0 * fr[..., :1]
        add(xp.cat([t, xp.log1p(t)]))
    if not out:
        z = fr[..., :0]
        return z, xp.false_like(z)
    return xp.cat(out), xp.cat(fill)


def _thin_batch(fr, c, xp):
    """Box average of frames at ages a .. a + box - 1 (only real frames), for every F2 age a."""
    T = fr.shape[-2]
    cs = _cat_time(xp.zeros(fr.shape[:-2] + (1, fr.shape[-1]), fr), xp.cumsum(fr, -2), xp)   # (.., T+1, 60)
    vals, real = [], []
    t = np.arange(T)
    for a in thin_ages(c):
        end = t - a                                                   # newest frame of the box
        start = np.maximum(end - c.thin_box + 1, 0)
        ok = end >= 0
        e1, s0 = np.where(ok, end + 1, 0), np.where(ok, start, 0)
        cnt = np.where(ok, e1 - s0, 1).astype(np.float64)[:, None]
        box = (xp.take_time(cs, e1) - xp.take_time(cs, s0)) / xp.const(cnt, fr)
        okc = xp.const(ok.astype(np.float64)[:, None], fr)
        vals.append(box * okc)                                        # fill rows: raw 0, exactly 0 after normalise()
        real.append(okc + 0 * fr[..., :1])
    v = xp.cat(vals)
    fill = xp.cat([r + 0 * fr for r in real]) < 0.5
    if c.thin_mask:
        m = xp.cat(real)
        v = xp.cat([v, m])
        fill = xp.cat([fill, xp.false_like(m)])
    return v, fill


def batch(frames, cfg=None, phys=None):
    """numpy batch form: frames (T, 60) or (B, T, 60) -> (values (.., T, C) float64, fill (.., T, C) bool)."""
    c = (cfg if isinstance(cfg, Config) else Config.from_dict(cfg)).check()
    fr = hold_last(frames)
    one = fr.ndim == 2
    K = consts(phys)
    if one and isinstance(phys, (list, tuple)):
        raise ValueError("one episode takes one phys dict")
    v, f = _batch(fr, c, K, NP)
    return v, f


def batch_torch(frames, cfg=None, phys=None, dtype=None, device=None):
    """torch batch form: frames (B, T, 60) or (T, 60) tensor -> (values, fill) tensors on the same device.
    float64 by default (parity 1e-6 with numpy); phys: one dict, or a list with one dict per batch member."""
    c = (cfg if isinstance(cfg, Config) else Config.from_dict(cfg)).check()
    xp = _Th(dtype, device)
    fr = _hold_last(xp.f(frames), xp)
    K = consts(phys)
    if isinstance(phys, (list, tuple)) and (fr.dim() != 3 or fr.shape[0] != len(phys)):
        raise ValueError("a list of phys dicts needs frames (B, T, 60) with B = len(phys)")
    return _batch(fr, c, K, xp)


# ----------------------------------------------------------------------------- streaming form (the robot's form)
class Stream:
    """reset() at the start of every episode, then step(frame) every 20 ms -> (values (C,), fill (C,)).
    frame: (60,) or (B, 60) for B episodes side by side (phys: one dict, or a list of B dicts)."""

    def __init__(self, cfg=None, phys=None):
        self.c = (cfg if isinstance(cfg, Config) else Config.from_dict(cfg)).check()
        self.K = consts(phys)
        self.depth = max(thin_ages(self.c)) + self.c.thin_box
        self.a_f = np.exp(-DT / self.c.lag_fade_s)
        self.reset()

    def reset(self):
        c = self.c
        self.n = 0
        self.frame = 0.0
        self.mean_s = 0.0
        self.st = {s: dict(P=c.store_p0, b=c.store_p0 * c.store_y0[i], count=0.0, closed=0.0, cs=0.0, cn=0.0,
                           prev=0.0) for i, s in enumerate(STORES)}
        self.ev = {e: dict(peak=0.0, count=0.0, last=-1.0, prev=0.0) for e in EVENTS}
        self.prev_qd = None
        self.acts = deque(maxlen=c.lag_k + 1)          # newest first after appendleft
        self.lag_s = 0.0
        self.frames = deque(maxlen=self.depth)         # newest last

    def step(self, frame):
        c = self.c
        fr = NP.f(frame)
        self.frame = fr = np.where(np.isfinite(fr), fr, self.frame)
        fp = frame_parts(fr, self.K, c, NP, lead=0)
        n = self.n
        self.n += 1
        out, fill = [], []

        def add(v, f=None):
            out.append(v)
            fill.append(np.zeros(v.shape, bool) if f is None else f)

        if c.phys_plus:
            add(fp["phys"])
        if c.run_mean:
            src = np.concatenate([fp[{"frame": "frame", "phys_plus": "phys"}[s]] for s in c.run_mean_of], -1)
            self.mean_s = self.mean_s + src
            add(self.mean_s / self.n)
        if c.stores:
            parts = []
            for i, s in enumerate(STORES):
                parts += self._store(self.st[s], fp["gate"][s], fp["read"][s], i)
            add(np.stack(parts, -1))
        if c.events:
            parts = []
            for e in EVENTS:
                st, on, m = self.ev[e], fp["on"][e], fp["mag"][e]
                st["peak"] = np.maximum(c.peak_keep * st["peak"], m)
                onf = on.astype(np.float64)
                st["count"] = st["count"] + onf * (1 - st["prev"])
                st["prev"] = onf
                st["last"] = np.where(on, float(n), st["last"])
                since = np.where(st["last"] >= 0, (n - st["last"]) * DT, (n + 1) * DT)
                parts += [st["peak"] + 0 * m, st["count"] + 0 * m, since + 0 * m]
            add(np.stack(parts, -1))
        if c.delay_lags:
            qd = fp["qd"]
            dqd = qd - self.prev_qd if self.prev_qd is not None else 0 * qd
            self.prev_qd = qd
            self.acts.appendleft(fp["a"])
            lags = []
            for k in range(c.lag_k + 1):
                ak = self.acts[k] if k < len(self.acts) else 0 * fp["a"]
                p = ak * dqd
                lags.append(p.reshape(p.shape[:-1] + (4, 4)).mean(-1))
            x = np.concatenate(lags, -1)
            self.lag_s = self.a_f * self.lag_s + (1 - self.a_f) * x
            add(self.lag_s / (1 - self.a_f ** self.n))
        if c.thin_filter:
            self.frames.append(fr)
            vals, real = [], []
            for a in thin_ages(c):
                if a <= n:
                    hi = min(a + c.thin_box - 1, n)                     # oldest age in the box that exists
                    box = sum(self.frames[-1 - k] for k in range(a, hi + 1)) / (hi - a + 1)
                    vals.append(box)
                    real.append(1.0)
                else:
                    vals.append(0 * fr)
                    real.append(0.0)
            v = np.concatenate(vals, -1)
            f = np.concatenate([np.full(fr.shape, r < 0.5) for r in real], -1)
            if c.thin_mask:
                m = np.concatenate([np.full(fr.shape[:-1] + (1,), r) for r in real], -1)
                v, f = np.concatenate([v, m], -1), np.concatenate([f, np.zeros(m.shape, bool)], -1)
            add(v, f)
        if c.age:
            t = n * DT + 0 * fr[..., :1]
            add(np.concatenate([t, np.log1p(t)], -1))
        if not out:
            return fr[..., :0], np.zeros(fr.shape[:-1] + (0,), bool)
        return np.concatenate(out, -1), np.concatenate(fill, -1)

    def _store(self, st, g, y, i):
        c = self.c
        rise = g * (1 - st["prev"])
        st["prev"] = g
        if c.store_mode == "frame":
            st["P"] = st["P"] + g
            st["b"] = st["b"] + g * y
        else:
            # a new event closes the last one: its mean joins the closed sum, and the running sums restart
            had = st["count"] > 0
            st["closed"] = st["closed"] + np.where((rise > 0) & had, st["cs"] / np.maximum(st["cn"], 1.0), 0.0)
            st["cs"] = np.where(rise > 0, 0.0, st["cs"]) + g * y
            st["cn"] = np.where(rise > 0, 0.0, st["cn"]) + g
            st["P"] = c.store_p0 + st["count"] + rise
            last = np.where(st["count"] + rise > 0, st["cs"] / np.maximum(st["cn"], 1.0), 0.0)
            st["b"] = c.store_p0 * c.store_y0[i] + st["closed"] + last
        st["count"] = st["count"] + rise
        P, b = st["P"] + 0 * y, st["b"] + 0 * y
        return [P, b, b / P, 1 / np.sqrt(P), st["count"] + 0 * y]


def stream_episode(frames, cfg=None, phys=None):
    """Streaming form over a whole episode (for tests and checks): (T, 60) -> (T, C), (T, C)."""
    s = Stream(cfg, phys)
    vs, fs = zip(*(s.step(f) for f in NP.f(frames)))
    return np.stack(vs), np.stack(fs)


# ----------------------------------------------------------------------------- fill: zero after normalisation
def fit_norm(X, fill=None):
    """Mean and std per column over the real entries only (fill entries left out). X (N, C) numpy."""
    X = np.asarray(X, dtype=np.float64)
    if fill is not None:
        X = np.where(fill, np.nan, X)
    with np.errstate(invalid="ignore"):
        m, s = np.nanmean(X, 0), np.nanstd(X, 0)
    return np.nan_to_num(m), np.maximum(np.nan_to_num(s, nan=1.0), EPS)


def normalise(X, mean, std, fill=None):
    """(X - mean) / std, then fill entries set to exactly 0 (zero_after_norm). numpy or torch."""
    Z = (X - mean) / std
    if fill is None:
        return Z
    if isinstance(Z, np.ndarray):
        return np.where(fill, 0.0, Z)
    return Z.masked_fill(fill, 0.0)


def history_fill(T, n_ch, n_raw=10, n_thin=8, thin_every=5, n_fades=2, use_count=False, use_mask=False):
    """Fill mask (T, size) for sense.history_features columns: F1/F2 entries whose row age >= n (frames seen)."""
    cols = sense.layer_columns(n_ch, n_raw, n_thin, n_fades, use_count, use_mask)
    width = max(int(v[-1]) for v in cols.values() if len(v)) + 1
    age = np.asarray(sense.ages(n_raw, n_thin, thin_every))
    rows = age[None, :] >= np.arange(1, T + 1)[:, None]               # (T, n_raw + n_thin)
    f = np.zeros((T, width), bool)
    f[:, :n_ch * (n_raw + n_thin)] = np.repeat(rows, n_ch, axis=1)
    return f

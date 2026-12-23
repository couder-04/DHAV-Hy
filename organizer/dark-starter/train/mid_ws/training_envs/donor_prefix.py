"""Donor-prefix episodes ("overlap training") for train_sf.py.

Only active when SF_DONOR=1 (train_sf.py imports this module solely inside that guard).

Command law: every command seen by a donor or the learner inside a donor episode is V4's c_ref
(build_v4_supervisor.py ~L757-865): c_ref slews toward a target by a_up=0.12 m/s per tick when
accelerating and a_dn (0.08 roll, 0.12 gallop) when decelerating; gallop modes add the anti-windup
ramp start (aw_margin 0.3) and, for MID-type experts, the braking floor c_ref >= v - dn_lead (2.0).
A new MID / learner takeover starts c_ref at the measured forward speed (bumpless).

Episode types, drawn per env at every reset:
  HIGH : P0a PROXY    roll proxy to v_r ~ U[2.3, 2.8] (timeout 3 s)
         P0b PROXY_MID fade proxy -> BatchedMid over 10 ticks, then MIDLEAD: BatchedMid drives,
                       target 8.5 (input clamped at 7.5 inside the donor); v >= 4.6 -> DRIVE.
                       Timeout 6 s from MID start -> handoff MID -> learner (p0b timeout).
         DRIVE       BatchedHigh drives, target 10 until v >= v_entry, then k ticks; MID->HIGH
                       weight ramps over 20 ticks at DRIVE start.
         FADE        donor -> learner over 20 ticks, command = c_ref slewing to c_new
         LEARN       learner alone; forced command released 3 s after handoff.
  ROLL : PROXY (roll to v_r ~ U[2.3, 3.3], timeout 3 s), FADE 10 ticks proxy -> learner,
         learner command slews from measured speed toward c_target ~ U[3.0, 7.5]. LEARN as above.
  ORD  : unchanged MID episode, learner from t=0.

SF_DONOR_ROLL=real replaces the ROLL proxy by final.pt's roll_net (BatchedRoll). The ROLL stage then
ends with V4's ROLL->MID gate (command >= 2.8 for 3 ticks, dwell >= 25, wheel odometry v_w >= 1.8,
|pitch| < 0.14), or times out after 5 s; the c_ref law is unchanged, its ROLL target is U[3.0, 3.5].

Executed action: a_exec = (1-w) a_donor + w a_learner, w = smoothstep(s), s linear in the fade.
PPO: blended ticks keep the stored learner sample; pure-donor ticks (w == 0) get advantage 0 after
advantage normalisation (rsl_rl PPO.compute_returns), so their surrogate gradient is zero.

Learner obs: rsl_rl's actor obs carries the applied action history at actor[246:342] (6 x 16, oldest
first). The learner's own raw action history is fed there instead whenever it differs from the applied
history (during the fade and for the 5 ticks after a blended tick). In donor episodes the learner's
command slots (actor[0:18:3]) are clamped at 7.5, the MID training range.
"""

from __future__ import annotations

import hashlib
import json
import os
import types
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

ORD, HIGH, ROLL = 0, 1, 2
PROXY, DRIVE, FADE, LEARN, MIDLEAD, PROXY_MID = 0, 1, 2, 3, 4, 5

ACT_DIM = 16
HIST = 6
ACT_SL = slice(246, 342)  # actor obs: applied action history, 6 frames x 16, oldest first
CMD_SL = slice(0, 18, 3)  # actor obs: cmd_vx slots of the 6-frame command history
LEARNER_CMD_MAX = 7.5

HIGH_MID_TARGET = 8.5  # donor MID command (its input is clamped at 7.5 inside BatchedMid)
HIGH_DRIVE_TARGET = 10.0
HIGH_MID_EXIT_V = 4.6  # vh_up_high
HIGH_PROXY_V = (2.0, 2.6)  # lowered from the spec band: wheels saturate near 2.8 m/s and the base lags the wheels
HIGH_PROXY_TIMEOUT_S = 3.0
HIGH_MID_TIMEOUT_S = 6.0
HIGH_DRIVE_TIMEOUT_S = 6.0
HIGH_MID_FADE_TICKS = 20  # MID -> HIGH weight ramp
HIGH_FADE_TICKS = 20  # donor -> learner
PROXY_MID_FADE_TICKS = 10  # proxy -> MID
K_WAIT_MAX = 12
ROLL_V = (
    2.0,
    2.6,
)  # lowered from the spec band: wheels saturate near 2.8 m/s and the base lags the wheels               # ROLL proxy target
ROLL_TARGET = (3.0, 7.5)  # learner takeover command, ROLL episodes
ROLL_FADE_TICKS = 10
ROLL_ACCEL = 1.5
ROLL_TIMEOUT_S = 3.0
ROLL_SPEED_TOL = 0.15
ROLL_REAL_V = (3.0, 3.5)  # SF_DONOR_ROLL=real command target; must exceed the 2.8 gate below
ROLL_REAL_TIMEOUT_S = 5.0  # SF_DONOR_ROLL=real ROLL stage timeout
# V4 ROLL -> MID gate (build_v4_supervisor.py DEFAULTS v_up_mid, v_mid_entry, dwell_min, slope_gallop)
V4_V_UP_MID = 2.8
V4_UP_TICKS = 3.0
V4_V_MID_ENTRY = 1.8
V4_DWELL_MIN = 25.0
V4_SLOPE_GALLOP = 0.14
# Wheel-odometry leg offsets: build_stage2_composite.py DEFAULT_Q0 (q0_list used by _fk)
ROLL_Q0 = (0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0, 0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0)
WHEEL_R = 0.086
WHEEL_SCALE = 5.0  # deploy.yaml Vel_* scale
RELEASE_AFTER_HANDOFF_S = 3.0
FALL_WINDOW_S = 2.0
ENTRY_BINS = (5.0, 6.0, 7.0, 8.0)  # histogram edges: <5, 5-6, 6-7, 7-8, >8

# V4 command-law constants (build_v4_supervisor.py cfg)
A_UP = 0.12
A_DN_ROLL = 0.08
A_DN_GALLOP = 0.12
DN_LEAD = 2.0
AW_MARGIN = 0.3
HANDOFF_FLOOR_V = 1.8  # HIGH -> MID bumpless clamp (V4)


# ----------------------------------------------------------------------------- pure helpers (tested)
def smoothstep_w(s: torch.Tensor) -> torch.Tensor:
    """w = s^2 (3 - 2 s) with s clamped to [0, 1]."""
    s = torch.clamp(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def blend_actions(a_donor: torch.Tensor, a_learner: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Executed action a_exec = (1-w) a_donor + w a_learner. w is (N,) or (N,1)."""
    if w.dim() == 1:
        w = w.unsqueeze(-1)
    return (1.0 - w) * a_donor + w * a_learner


def push_history(hist: torch.Tensor, newest: torch.Tensor) -> torch.Tensor:
    """hist (N, H, A) oldest first; drop the oldest frame and append newest (N, A)."""
    return torch.cat([hist[:, 1:], newest.unsqueeze(1)], dim=1)


def override_actor_actions(actor: torch.Tensor, hist: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return a new actor obs with [246:342] replaced by the learner's own history for rows in mask."""
    if not bool(mask.any()):
        return actor
    out = actor.clone()
    out[mask, ACT_SL] = hist[mask].reshape(int(mask.sum()), HIST * ACT_DIM)
    return out


def slew_command(
    c: torch.Tensor,
    tgt: torch.Tensor,
    v: torch.Tensor,
    a_dn: torch.Tensor,
    gallop: torch.Tensor,
    lead: torch.Tensor,
    a_up: float = A_UP,
    dn_lead: float = DN_LEAD,
    aw_margin: float = AW_MARGIN,
) -> torch.Tensor:
    """One tick of V4's command slew (build_v4_supervisor.py ~L843-865), per env.

    c, tgt, v, a_dn: (N,) floats. gallop / lead: (N,) bool. Returns the new c_ref (N,), >= 0.
    """
    away = tgt > c
    aw = gallop & (~away) & (c > 0.0)
    c = torch.where(aw, torch.maximum(tgt, torch.minimum(c, v + aw_margin)), c)
    dc = tgt - c
    lim = torch.where(away, torch.full_like(c, a_up), a_dn)
    c_prev = c
    c_new = c + torch.maximum(-lim, torch.minimum(lim, dc))
    brake_floor = torch.minimum(c_prev, v - dn_lead)
    c_new = torch.where(lead & (~away), torch.maximum(c_new, brake_floor), c_new)
    return torch.clamp(c_new, min=0.0)


def wheel_odom(c60: torch.Tensor) -> torch.Tensor:
    """V4 wheel odometry v_w (build_v4_supervisor.py _fk L294-340), batched over the rows of c60 (B, 60).

    c60 is the newest per-tick frame (final.pt curr_idx). Per leg, g = gravity in body frame, the wheel
    height along g is z and the rim speed is e = 0.086 * wheel_vel - foot x velocity; v_w is the mean e of the
    two lowest wheels (the two in contact).
    """
    q0 = torch.tensor(ROLL_Q0, dtype=c60.dtype, device=c60.device)
    gx, gy, gz = c60[:, 6], c60[:, 7], c60[:, 8]
    zs, es = [], []
    for leg in range(4):
        b = leg * 4
        qh = c60[:, 9 + b] + q0[b]
        qt = c60[:, 10 + b] + q0[b + 1]
        qc = c60[:, 11 + b] + q0[b + 2]
        dt_q = c60[:, 26 + b] * 20.0
        dc_q = c60[:, 27 + b] * 20.0
        dw_q = c60[:, 28 + b] * 20.0
        a2 = qt + qc
        sgn_s = 1.0 if leg in (0, 2) else -1.0
        hx = 0.2235 if leg < 2 else -0.2235
        hy = 0.0535 if leg in (0, 2) else -0.0535
        yl = sgn_s * 0.1442
        xl = -0.25 * torch.sin(qt) - 0.2209 * torch.sin(a2)
        zl = -0.25 * torch.cos(qt) - 0.2209 * torch.cos(a2)
        px = hx + xl
        py = hy + torch.cos(qh) * yl - torch.sin(qh) * zl
        pz = torch.sin(qh) * yl + torch.cos(qh) * zl
        zs.append(-(px * gx + py * gy + pz * gz))
        dpx = -0.25 * torch.cos(qt) * dt_q - 0.2209 * torch.cos(a2) * (dt_q + dc_q)
        es.append(0.086 * dw_q - dpx)
    z = torch.stack(zs, 1)
    e = torch.stack(es, 1)
    idx = torch.argsort(z, dim=1)[:, :2]
    return 0.5 * (e.gather(1, idx[:, 0:1]) + e.gather(1, idx[:, 1:2])).squeeze(1)


def wrap_compute_returns(orig_compute_returns, storage, mask_buf: torch.Tensor):
    """Wrap rsl_rl PPO.compute_returns: after GAE + normalisation, zero advantages where mask_buf[t, n]."""

    def compute_returns_masked(obs):
        orig_compute_returns(obs)
        T = storage.num_transitions_per_env
        m = mask_buf[:T]
        storage.advantages[m] = 0.0
        return float(m.float().mean().item())

    return compute_returns_masked


# ----------------------------------------------------------------------------- config
@dataclass
class DonorConfig:
    pt_path: str
    p_high: float
    p_roll: float
    roll_leg_idx: tuple
    roll_leg_mean: tuple
    roll_wheel_idx: tuple
    wheel_sign: float
    proxy_legs: str = "zero"  # 'zero': leg actions 0 (default pose); 'calib': leg_act_mean
    proxy_accel: float = ROLL_ACCEL  # wheel-speed ramp of the roll proxy, m/s^2
    roll: str = "proxy"  # 'proxy': hand-made roll proxy; 'real': final.pt roll_net (SF_DONOR_ROLL)


def config_from_env(environ: Any = None) -> DonorConfig:
    environ = os.environ if environ is None else environ
    pt = environ.get("SF_DONOR_PT", "").strip()
    if not pt:
        raise RuntimeError("SF_DONOR=1 requires SF_DONOR_PT (policy/final.pt of the donor MID/HIGH checkpoint)")
    roll = environ.get("SF_DONOR_ROLL", "proxy").strip().lower()
    if roll not in ("proxy", "real"):
        raise RuntimeError(f"SF_DONOR_ROLL must be 'proxy' or 'real', got {roll!r}")
    p_high = float(environ.get("SF_DONOR_P_HIGH", "0.25"))
    p_roll = float(environ.get("SF_DONOR_P_ROLL", "0.15"))
    if p_high < 0.0 or p_roll < 0.0 or p_high + p_roll > 1.0:
        raise RuntimeError(f"bad donor probabilities: P_HIGH={p_high}, P_ROLL={p_roll}")
    leg_idx: tuple = ()
    leg_mean: tuple = ()
    proxy_legs = "zero"
    # HIGH episodes open with the roll proxy (P0a), so the calibration is needed whenever either type exists
    if (p_high > 0.0 or p_roll > 0.0) and roll == "proxy":
        calib = environ.get("SF_DONOR_ROLL_CALIB", "").strip()
        if not calib:
            raise RuntimeError(
                "SF_DONOR with P_HIGH>0 or P_ROLL>0 requires SF_DONOR_ROLL_CALIB (json with leg_idx, leg_act_mean)"
            )
        with open(calib) as f:
            js = json.load(f)
        leg_idx = tuple(int(i) for i in js["leg_idx"])
        leg_mean = tuple(float(v) for v in js["leg_act_mean"])
        proxy_legs = environ.get("SF_DONOR_PROXY_LEGS", "zero").strip().lower()
        if proxy_legs not in ("zero", "calib"):
            raise RuntimeError(f"SF_DONOR_PROXY_LEGS must be 'zero' or 'calib', got {proxy_legs!r}")
        if proxy_legs == "zero":
            leg_mean = tuple(0.0 for _ in leg_mean)
        if len(leg_idx) != 12 or len(leg_mean) != 12 or len(set(leg_idx)) != 12:
            raise RuntimeError("roll calibration needs 12 unique leg_idx and 12 leg_act_mean values")
        if min(leg_idx) < 0 or max(leg_idx) >= ACT_DIM:
            raise RuntimeError("roll calibration leg_idx out of range")
    leg_set = set(leg_idx)
    wheel_idx = tuple(i for i in range(ACT_DIM) if i not in leg_set)
    if leg_idx and len(wheel_idx) != 4:
        raise RuntimeError("wheel indices must be the 4 non-leg action slots")
    # Wheel joints in robot.xml all have axis (0 1 0) in the chassis frame, so +action rolls +x.
    wheel_sign = float(environ.get("SF_DONOR_WHEEL_SIGN", "1.0"))
    proxy_accel = float(environ.get("SF_DONOR_PROXY_ACCEL", str(ROLL_ACCEL)))
    return DonorConfig(pt, p_high, p_roll, leg_idx, leg_mean, wheel_idx, wheel_sign, proxy_legs, proxy_accel, roll)


def _param_iter(donor: Any):
    if hasattr(donor, "parameters"):
        yield from donor.parameters()
        return
    found = False
    for v in vars(donor).values():
        if isinstance(v, torch.nn.Module):
            found = True
            yield from v.parameters()
    if not found:
        raise RuntimeError(f"cannot find parameters of donor {type(donor).__name__} to hash")


def param_hash(donor: Any) -> str:
    h = hashlib.sha256()
    for p in _param_iter(donor):
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------- controller
class DonorPrefix:
    """Per-env donor-prefix state machine. Hooks are attached to the unwrapped env and PPO instance."""

    def __init__(self, uenv: Any, cfg: DonorConfig, mid: Any, high: Any, roll: Any = None):
        self.env = uenv
        self.cfg = cfg
        self.mid = mid
        self.high = high
        self.roll = roll  # BatchedRoll when SF_DONOR_ROLL=real, else the proxy is used
        self.roll_real = roll is not None
        self.dev = uenv.device
        N = int(uenv.num_envs)
        self.N = N
        self.dt = float(getattr(uenv, "step_dt", 0.02))
        self.T_PROXY_HIGH = int(round(HIGH_PROXY_TIMEOUT_S / self.dt))
        self.T_PROXY = int(round(ROLL_TIMEOUT_S / self.dt))
        if self.roll_real:
            self.T_PROXY_HIGH = self.T_PROXY = int(round(ROLL_REAL_TIMEOUT_S / self.dt))
        self.T_MID = int(round(HIGH_MID_TIMEOUT_S / self.dt))
        self.T_DRIVE = int(round(HIGH_DRIVE_TIMEOUT_S / self.dt))
        self.T_REL = int(round(RELEASE_AFTER_HANDOFF_S / self.dt))
        self.T_FALL = int(round(FALL_WINDOW_S / self.dt))
        dev = self.dev
        self.p_high = cfg.p_high
        self.p_roll = cfg.p_roll
        z_long = lambda: torch.zeros(N, dtype=torch.long, device=dev)  # noqa: E731
        z_float = lambda: torch.zeros(N, device=dev)  # noqa: E731
        self.etype = z_long()
        self.phase = torch.full((N,), LEARN, dtype=torch.long, device=dev)
        self.t_ph = z_long()
        self.t_mid = z_long()
        self.t_hand = z_long()
        self.fade_k = z_long()
        self.hi_k = z_long()
        self.t_reach = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.k_wait = z_long()
        self.v_entry = z_float()
        self.reached = torch.zeros(N, dtype=torch.bool, device=dev)
        self.w = torch.ones(N, device=dev)
        self.hw = z_float()  # HIGH donor weight
        self.mw = z_float()  # MID donor weight (proxy weight = 1 - hw - mw)
        self.c_ref = z_float()  # V4 command state; the env command the robot observes
        self.c_learn = z_float()  # learner target: HIGH handoff sample / ROLL U[3, 7.5]
        self.roll_v = z_float()  # proxy target speed
        self.roll_s0 = z_float()
        self.roll_t = z_long()
        self.released = torch.zeros(N, dtype=torch.bool, device=dev)
        self.fresh = torch.ones(N, dtype=torch.bool, device=dev)
        self.roll_up = z_float()  # V4 up_mid_cnt: consecutive ROLL-stage ticks with command >= 2.8
        self.roll_dwell = z_float()  # V4 dwell since the ROLL stage began
        self.slope_lp = z_float()  # V4 slope_lp: pitch low-pass (tau 1 s)
        self.slope_init = torch.ones(N, dtype=torch.bool, device=dev)
        self._cmd_t = z_float()  # per-tick inputs of the gate, read in pre_step
        self._v_w_t = z_float()
        self._slope_t = z_float()
        self._roll_act = torch.zeros(N, dtype=torch.bool, device=dev)
        self.since_blend = torch.full((N,), HIST, dtype=torch.long, device=dev)
        self.hist = torch.zeros(N, HIST, ACT_DIM, device=dev)
        self.leg_idx = torch.tensor(cfg.roll_leg_idx, dtype=torch.long, device=dev)
        self.leg_mean = torch.tensor(cfg.roll_leg_mean, dtype=torch.float32, device=dev)
        self.wheel_idx = torch.tensor(cfg.roll_wheel_idx, dtype=torch.long, device=dev)
        self._in_step = False
        self._release_now = torch.zeros(N, dtype=torch.bool, device=dev)
        self.mask_buf: torch.Tensor | None = None
        self.mask_frac_last = float("nan")
        self.hashes: dict[str, str] = {}
        self._reset_stats()

    # ------------------------------------------------------------------ stats
    def _reset_stats(self) -> None:
        z = lambda: {HIGH: 0, ROLL: 0}  # noqa: E731
        self.st = {
            "roll_v_t": {1: [], 2: [], 3: []},  # ROLL P0 true forward speed at t = 1, 2, 3 s
            "episodes_ended": z(),
            "reached_high": 0,
            "reached_ended_high": 0,
            "handoffs": z(),
            "handoff_starts": z(),
            "proxy_reached": z(),
            "proxy_timeout": z(),
            "p0a_timeouts": 0,  # HIGH proxy (P0a) timeouts
            "p0b_timeouts": 0,  # HIGH MID-lead timeouts (6 s) -> learner
            "entry_speeds": [],
            "roll_handoff_v": [],
            "roll_handoff_vw": [],  # SF_DONOR_ROLL=real: speed at the ROLL -> MID gate
            "donor_falls": z(),
            "learner_falls": z(),
        }

    # ------------------------------------------------------------------ helpers
    def speed(self) -> torch.Tensor:
        return self.env.scene["robot"].data.root_link_lin_vel_b[:, 0]

    def _launch_term(self):
        cm = self.env.command_manager
        names = getattr(cm, "active_terms", [])
        return cm.get_term("launch") if "launch" in names else None

    def _draw_types(self, k: int) -> torch.Tensor:
        u = torch.rand(k, device=self.dev)
        et = torch.full((k,), ORD, dtype=torch.long, device=self.dev)
        et[u < self.p_high + self.p_roll] = ROLL
        et[u < self.p_high] = HIGH
        return et

    def _init_episodes(self, ids: torch.Tensor) -> None:
        k = int(ids.numel())
        if k == 0:
            return
        dev = self.dev
        et = self._draw_types(k)
        self.etype[ids] = et
        self.phase[ids] = torch.where(et == ORD, torch.full_like(et, LEARN), torch.full_like(et, PROXY))
        for buf in (self.t_ph, self.t_mid, self.t_hand, self.fade_k, self.hi_k, self.roll_t):
            buf[ids] = 0
        self.t_reach[ids] = -1
        self.reached[ids] = False
        self.k_wait[ids] = torch.randint(0, K_WAIT_MAX + 1, (k,), device=dev)
        self.v_entry[ids] = 5.0 + 3.0 * torch.rand(k, device=dev)
        self.hw[ids] = 0.0
        self.mw[ids] = 0.0
        if self.roll_real:
            self.roll_v[ids] = ROLL_REAL_V[0] + (ROLL_REAL_V[1] - ROLL_REAL_V[0]) * torch.rand(k, device=dev)
        else:
            self.roll_v[ids] = torch.where(
                et == HIGH,
                HIGH_PROXY_V[0] + (HIGH_PROXY_V[1] - HIGH_PROXY_V[0]) * torch.rand(k, device=dev),
                ROLL_V[0] + (ROLL_V[1] - ROLL_V[0]) * torch.rand(k, device=dev),
            )
        self.roll_up[ids] = 0.0
        self.roll_dwell[ids] = 0.0
        self.slope_init[ids] = True
        self.c_learn[ids] = ROLL_TARGET[0] + (ROLL_TARGET[1] - ROLL_TARGET[0]) * torch.rand(k, device=dev)
        spd = self.speed()[ids]
        self.roll_s0[ids] = spd
        self.c_ref[ids] = torch.clamp(spd, 0.0, LEARNER_CMD_MAX)
        self.released[ids] = False
        self.w[ids] = torch.where(et == ORD, 1.0, 0.0)

    def _sample_c_new(self, ids: torch.Tensor) -> None:
        """HIGH handoff target for the learner (p .35 vx=0; p .40 U[2,5]; p .25 U[5,7.5])."""
        n = int(ids.numel())
        if n == 0:
            return
        u = torch.rand(n, device=self.dev)
        vx = torch.where(
            u < 0.35,
            torch.zeros(n, device=self.dev),
            torch.where(
                u < 0.75, 2.0 + 3.0 * torch.rand(n, device=self.dev), 5.0 + 2.5 * torch.rand(n, device=self.dev)
            ),
        )
        self.c_learn[ids] = vx

    def _enter_fade(self, ids: torch.Tensor, hw: float, mw: float, bumpless_floor: float) -> None:
        """Learner takeover: the donor weights freeze at (hw, mw); c_ref starts at measured speed."""
        if int(ids.numel()) == 0:
            return
        self.phase[ids] = FADE
        self.fade_k[ids] = 0
        self.t_hand[ids] = 0
        self.hw[ids] = hw
        self.mw[ids] = mw
        self.c_ref[ids] = torch.clamp(self.speed()[ids], min=bumpless_floor, max=LEARNER_CMD_MAX)
        for t in (HIGH, ROLL):
            self.st["handoff_starts"][t] += int((self.etype[ids] == t).sum().item())

    def _enter_mid(self, ids: torch.Tensor) -> None:
        """HIGH: proxy -> MID fade. The MID command starts bumpless at measured speed."""
        if int(ids.numel()) == 0:
            return
        self.phase[ids] = PROXY_MID
        self.fade_k[ids] = 0
        self.t_mid[ids] = 0
        self.c_ref[ids] = torch.clamp(self.speed()[ids], min=0.0, max=LEARNER_CMD_MAX)

    # ------------------------------------------------------------------ reset hook
    def on_reset(self, ids: torch.Tensor, count: bool = True) -> None:
        if int(ids.numel()) == 0:
            return
        term = getattr(self.env, "reset_terminated", None)
        term = term[ids].bool() if term is not None else torch.zeros(ids.numel(), dtype=torch.bool, device=self.dev)
        et = self.etype[ids]
        ph = self.phase[ids]
        if count:
            for t in (HIGH, ROLL):
                self.st["episodes_ended"][t] += int((et == t).sum().item())
            self.st["reached_ended_high"] += int(((et == HIGH) & self.reached[ids]).sum().item())
        for t in (HIGH, ROLL):
            pre = (et == t) & term & ((ph == PROXY) | (ph == PROXY_MID) | (ph == MIDLEAD) | (ph == DRIVE))
            post = (et == t) & term & ((ph == FADE) | (ph == LEARN)) & (self.t_hand[ids] <= self.T_FALL)
            self.st["donor_falls"][t] += int(pre.sum().item())
            self.st["learner_falls"][t] += int(post.sum().item())
        self._init_episodes(ids)
        self.fresh[ids] = True

    # ------------------------------------------------------------------ command hook
    def _held(self) -> torch.Tensor:
        return (self.etype != ORD) & (~self.released)

    def _forced_cmd(self) -> torch.Tensor:
        """Donor / learner command in donor episodes: V4's c_ref, lateral and yaw zero."""
        out = torch.zeros(self.N, 3, device=self.dev)
        out[:, 0] = self.c_ref
        return out

    def _transition(self) -> None:
        """Advance per-env phases with the true forward speed after this tick's physics, then the c_ref law."""
        vx = self.speed()
        live = (~self.fresh) & (self.etype != ORD)
        self.t_ph[live] += 1
        self.t_hand[live & ((self.phase == FADE) | (self.phase == LEARN))] += 1
        self.t_mid[live & ((self.phase == PROXY_MID) | (self.phase == MIDLEAD))] += 1
        self.roll_t[live & ((self.phase == PROXY) | (self.phase == PROXY_MID) | (self.phase == FADE))] += 1
        # masks from the phases at the start of this tick (no chained transitions within one tick)
        m_prox = live & (self.phase == PROXY)
        m_pmid = live & (self.phase == PROXY_MID)
        m_mid = live & (self.phase == MIDLEAD)
        m_drive = live & (self.phase == DRIVE)
        m_fade = live & (self.phase == FADE)
        is_high = self.etype == HIGH

        # ROLL P0 speed trace (true forward speed at 1, 2, 3 s after reset)
        for k_s in (1, 2, 3):
            sel = live & (self.phase == PROXY) & (self.etype == ROLL) & (self.t_ph == int(round(k_s / self.dt)))
            if bool(sel.any()):
                self.st["roll_v_t"][k_s].extend(float(v) for v in vx[sel].tolist())
        if not self.roll_real and not getattr(self, "_wheel_diag_done", False):
            sel = live & (self.phase == PROXY) & (self.etype == ROLL) & (self.t_ph == int(round(1.0 / self.dt)))
            if bool(sel.any()):
                self._wheel_diag_done = True
                self._print_wheel_diag(sel.nonzero(as_tuple=False).flatten()[:4])

        # PROXY (ROLL episodes and HIGH P0a): reached v_r - tol (proxy) or V4 ROLL->MID gate (real), or timeout
        if self.roll_real:
            reach_p = self._roll_handoff(m_prox)
            ho = reach_p.nonzero(as_tuple=False).flatten()
            self.st["roll_handoff_v"].extend(float(v) for v in vx[ho].tolist())
            self.st["roll_handoff_vw"].extend(float(v) for v in self._v_w_t[ho].tolist())
        else:
            reach_p = m_prox & (vx >= self.roll_v - ROLL_SPEED_TOL)
        to_p = m_prox & (~reach_p) & (self.t_ph >= torch.where(is_high, self.T_PROXY_HIGH, self.T_PROXY))
        for t in (HIGH, ROLL):
            self.st["proxy_reached"][t] += int((reach_p & (self.etype == t)).sum().item())
            self.st["proxy_timeout"][t] += int((to_p & (self.etype == t)).sum().item())
        self.st["p0a_timeouts"] += int((to_p & is_high).sum().item())
        done_p = reach_p | to_p
        ids = (done_p & is_high).nonzero(as_tuple=False).flatten()
        self._enter_mid(ids)
        ids = (done_p & (~is_high)).nonzero(as_tuple=False).flatten()
        self._enter_fade(ids, hw=0.0, mw=0.0, bumpless_floor=0.0)  # ROLL learner takeover

        # PROXY_MID: proxy -> MID fade over 10 ticks
        self.fade_k[m_pmid] += 1
        ids = (m_pmid & (self.fade_k >= PROXY_MID_FADE_TICKS)).nonzero(as_tuple=False).flatten()
        if ids.numel():
            self.phase[ids] = MIDLEAD

        # MIDLEAD: BatchedMid drives; v >= 4.6 -> DRIVE (MID->HIGH ramp); 6 s timeout -> learner
        go = m_mid & (vx >= HIGH_MID_EXIT_V)
        ids = go.nonzero(as_tuple=False).flatten()
        if ids.numel():
            self.phase[ids] = DRIVE
            self.t_ph[ids] = 0
            self.hi_k[ids] = 0
            self.t_reach[ids] = -1
            self.reached[ids] = True
            self.st["reached_high"] += int(ids.numel())
        to_m = m_mid & (~go) & (self.t_mid >= self.T_MID)
        ids = to_m.nonzero(as_tuple=False).flatten()
        if ids.numel():
            self.st["p0b_timeouts"] += int(ids.numel())
            self._sample_c_new(ids)
            self._enter_fade(ids, hw=0.0, mw=1.0, bumpless_floor=0.0)

        # DRIVE: HIGH until v >= v_entry, waits k ticks, then handoff
        self.hi_k[m_drive] += 1
        reach = m_drive & (self.t_reach < 0) & (vx >= self.v_entry)
        self.t_reach[reach] = self.t_ph[reach]
        done = m_drive & (
            ((self.t_reach >= 0) & (self.t_ph - self.t_reach >= self.k_wait)) | (self.t_ph >= self.T_DRIVE)
        )
        ids = done.nonzero(as_tuple=False).flatten()
        if ids.numel():
            self.st["entry_speeds"].extend(float(v) for v in vx[ids].tolist())
            self._sample_c_new(ids)
            self._enter_fade(ids, hw=1.0, mw=0.0, bumpless_floor=HANDOFF_FLOOR_V)

        # FADE -> LEARN
        self.fade_k[m_fade] += 1
        fade_len = torch.where(self.etype == ROLL, ROLL_FADE_TICKS, HIGH_FADE_TICKS)
        fin = m_fade & (self.fade_k >= fade_len)
        ids = fin.nonzero(as_tuple=False).flatten()
        if ids.numel():
            self.phase[ids] = LEARN
            self.t_ph[ids] = 0
            self.hw[ids] = 0.0
            self.mw[ids] = 0.0
            for t in (HIGH, ROLL):
                self.st["handoffs"][t] += int((self.etype[ids] == t).sum().item())

        # release the forced command 3 s after the handoff started
        rel = live & (self.phase == LEARN) & (~self.released) & (self.t_hand >= self.T_REL)
        self.released |= rel
        self._release_now = rel

        self._refresh_weights()
        self._slew_c_ref(vx, live)

    def _refresh_weights(self) -> None:
        """Learner weight and donor weights for the next tick (FADE weights are frozen at entry)."""
        fade_len = torch.where(self.etype == ROLL, ROLL_FADE_TICKS, HIGH_FADE_TICKS).float()
        ph = self.phase
        s = self.fade_k.float() / fade_len
        w = torch.where(ph == FADE, smoothstep_w(s), torch.where(ph == LEARN, torch.ones_like(s), torch.zeros_like(s)))
        self.w = torch.where(self.etype == ORD, torch.ones_like(w), w)
        mid_ramp = smoothstep_w(self.fade_k.float() / PROXY_MID_FADE_TICKS)
        hi_ramp = smoothstep_w(self.hi_k.float() / HIGH_MID_FADE_TICKS)
        self.mw = torch.where(
            ph == PROXY_MID,
            mid_ramp,
            torch.where(
                ph == MIDLEAD,
                torch.ones_like(self.mw),
                torch.where(
                    ph == DRIVE,
                    1.0 - hi_ramp,
                    torch.where((ph == PROXY) | (ph == LEARN), torch.zeros_like(self.mw), self.mw),
                ),
            ),
        )
        self.hw = torch.where(
            ph == DRIVE,
            hi_ramp,
            torch.where(
                (ph == PROXY) | (ph == PROXY_MID) | (ph == MIDLEAD) | (ph == LEARN), torch.zeros_like(self.hw), self.hw
            ),
        )

    def _slew_c_ref(self, vx: torch.Tensor, live: torch.Tensor) -> None:
        """V4 command law for the env command of every donor / learner tick (held envs only)."""
        held = self._held()
        ph = self.phase
        tgt = torch.where(
            ph == PROXY,
            self.roll_v,
            torch.where(
                (ph == PROXY_MID) | (ph == MIDLEAD),
                torch.full_like(vx, HIGH_MID_TARGET),
                torch.where(ph == DRIVE, torch.full_like(vx, HIGH_DRIVE_TARGET), self.c_learn),
            ),
        )
        a_dn = torch.where(ph == PROXY, torch.full_like(vx, A_DN_ROLL), torch.full_like(vx, A_DN_GALLOP))
        gallop = ph != PROXY
        lead = (ph == PROXY_MID) | (ph == MIDLEAD) | (ph == FADE) | (ph == LEARN)  # MID-type braking floor
        new = slew_command(self.c_ref, tgt, vx, a_dn, gallop, lead)
        self.c_ref = torch.where(held, new, self.c_ref)

    def command_compute_hook(self, orig, dt_args: tuple, dt_kwargs: dict):
        cm = self.env.command_manager
        twist = cm.get_term("twist")
        if self._in_step:
            self._transition()
        held = self._held()
        rel = self._release_now
        self._release_now = torch.zeros_like(rel)
        launch = self._launch_term()
        if bool(rel.any()):
            twist.time_left[rel] = 0.0  # resample on this compute
            if launch is not None:
                launch.time_left[rel] = 0.0
        if bool(held.any()):
            twist.time_left[held] = 1e9  # suppress resampling while donor-driven
            if launch is not None:
                launch.active[held] = False  # launch schedule must not override the forced command
                launch.time_left[held] = 1e9
        out = orig(*dt_args, **dt_kwargs)
        if bool(held.any()):
            vals = self._forced_cmd()
            twist.vel_command_b[held] = vals[held]
            twist.vel_command_w[held] = vals[held]
            for attr in ("is_standing_env", "is_heading_env", "is_world_env"):
                if hasattr(twist, attr):
                    getattr(twist, attr)[held] = False
        return out

    # ------------------------------------------------------------------ step hooks
    def _roll_gate_inputs(self, obs: torch.Tensor) -> None:
        """Per-tick inputs of V4's ROLL -> MID gate, from obs(t) and the command applied at t (as the supervisor reads them)."""
        c60 = obs.index_select(1, self.roll.curr_idx)
        self._cmd_t = self.c_ref.clone()
        self._v_w_t = wheel_odom(c60)
        pitch = torch.asin(torch.clamp(c60[:, 6], -1.0, 1.0))
        self.slope_lp = torch.where(self.slope_init, pitch, self.slope_lp + 0.02 * (pitch - self.slope_lp))
        self.slope_init.fill_(False)
        self._slope_t = self.slope_lp.abs()

    def _roll_handoff(self, m_prox: torch.Tensor) -> torch.Tensor:
        """V4 ROLL -> MID gate (build_v4_supervisor.py L736-772) on the ROLL-stage rows; returns the rows that hand off.

        up_mid_cnt >= 3 (command >= v_up_mid for 3 ticks), dwell >= dwell_min, v_w >= v_mid_entry and
        |slope| < slope_gallop. Inactive here: the CLIMB branch, the payload term (permit_heavy = 1) and the
        gallop lock (only set after a MID stall).
        """
        up = self._cmd_t >= V4_V_UP_MID
        self.roll_up = torch.where(
            m_prox, torch.where(up, self.roll_up + 1.0, torch.zeros_like(self.roll_up)), self.roll_up
        )
        self.roll_dwell = self.roll_dwell + m_prox.float()
        return (
            m_prox
            & (self.roll_up >= V4_UP_TICKS)
            & (self.roll_dwell >= V4_DWELL_MIN)
            & (self._v_w_t >= V4_V_MID_ENTRY)
            & (self._slope_t < V4_SLOPE_GALLOP)
        )

    def _roll_proxy(self, a_d: torch.Tensor, rows: torch.Tensor) -> None:
        if int(rows.numel()) == 0:
            return
        s0 = self.roll_s0[rows]
        ve = self.roll_v[rows]
        delta = ve - s0
        ramp = torch.minimum(delta.abs(), self.cfg.proxy_accel * self.roll_t[rows].float() * self.dt)
        v_ref = s0 + torch.sign(delta) * ramp
        wheel_act = self.cfg.wheel_sign * v_ref / (WHEEL_R * WHEEL_SCALE)
        a_d[rows.unsqueeze(1), self.leg_idx.unsqueeze(0)] = self.leg_mean.unsqueeze(0)
        a_d[rows.unsqueeze(1), self.wheel_idx.unsqueeze(0)] = wheel_act.unsqueeze(1)

    def _print_wheel_diag(self, ids: torch.Tensor) -> None:
        robot = self.env.scene["robot"]
        if not hasattr(robot, "find_joints"):
            return
        names = ("FL_wheel_joint", "FR_wheel_joint", "RL_wheel_joint", "RR_wheel_joint")
        jids = robot.find_joints(names, preserve_order=True)[0]
        jv = robot.data.joint_vel[ids][:, jids]
        a_w = self._a_proxy[ids][:, list(self.cfg.roll_wheel_idx)]
        target = 5.0 * a_w  # Vel_* action scale 5.0 (deploy.yaml / robot_constants)
        vb = robot.data.root_link_lin_vel_b[ids, 0]
        for i in range(int(ids.numel())):
            print(
                f"[donor] wheel diag env={int(ids[i])} base_vx={float(vb[i]):.3f} "
                f"target_wheel_vel(FL,FR,RL,RR)={[round(float(x), 2) for x in target[i]]} "
                f"measured_wheel_vel(FL,FR,RL,RR)={[round(float(x), 2) for x in jv[i]]}",
                flush=True,
            )

    def pre_step(self, a_l: torch.Tensor, storage_idx: int | None) -> torch.Tensor:
        """Donor actions for this tick (a_d = pw*proxy + mw*MID + hw*HIGH) and the executed action."""
        w = self.w
        donor_env = self.etype != ORD
        if self.mask_buf is not None and storage_idx is not None and storage_idx < self.mask_buf.shape[0]:
            self.mask_buf[storage_idx] = (w <= 0.0) & donor_env
        ph = self.phase
        proxy_on = donor_env & ((ph == PROXY) | (ph == PROXY_MID) | (ph == FADE))
        mid_act = donor_env & (self.mw > 0.0) & ((ph == PROXY_MID) | (ph == MIDLEAD) | (ph == DRIVE) | (ph == FADE))
        high_act = donor_env & (self.hw > 0.0) & ((ph == DRIVE) | (ph == FADE))
        pw = torch.where(proxy_on, torch.clamp(1.0 - self.hw - self.mw, min=0.0), torch.zeros_like(self.hw))
        obs = self.env.obs_buf["actor"]
        # donor_nets protocol: act() every tick for all envs (HIGH's TCN ring is fed whether or not it runs)
        if self.roll_real:
            self._roll_gate_inputs(obs)
        a_mid = self.mid.act(obs, mid_act)
        a_high = self.high.act(obs, high_act)
        if self.roll_real:
            self._roll_act = proxy_on & (pw > 0.0)
            a_proxy = self.roll.act(obs, self._roll_act)
        else:
            a_proxy = torch.zeros_like(a_l)
            self._roll_proxy(a_proxy, (pw > 0.0).nonzero(as_tuple=False).flatten())
        self._a_proxy = a_proxy
        a_d = (
            pw.unsqueeze(1) * a_proxy
            + torch.where(mid_act.unsqueeze(1), a_mid, torch.zeros_like(a_mid)) * self.mw.unsqueeze(1)
            + torch.where(high_act.unsqueeze(1), a_high, torch.zeros_like(a_high)) * self.hw.unsqueeze(1)
        )
        a_exec = torch.where((w >= 1.0).unsqueeze(1), a_l, blend_actions(a_d, a_l, w))
        self._a_l = a_l
        self._a_exec = a_exec
        self._w_t = w.clone()
        self._mid_act = mid_act
        self._high_act = high_act
        return a_exec

    def post_step(self) -> None:
        obs = self.env.obs_buf
        actor = obs["actor"]
        keep = ~self.fresh
        own = torch.where((self._w_t > 0.0).unsqueeze(1), self._a_l, self._a_exec)
        self.hist = torch.where(keep.view(-1, 1, 1), push_history(self.hist, own), self.hist)
        blended = (self._w_t > 0.0) & (self._w_t < 1.0)
        since = torch.where(blended, torch.zeros_like(self.since_blend), torch.clamp(self.since_blend + 1, max=HIST))
        self.since_blend = torch.where(keep, since, self.since_blend)
        # donors see the action that was actually applied on this tick
        self.mid.observe_applied(self._a_exec, self._mid_act)
        self.high.observe_applied(self._a_exec, self._high_act)
        if self.roll_real:
            self.roll.observe_applied(self._a_exec, self._roll_act)
        self._start_fresh(actor)
        obs["actor"] = self._learner_obs(actor)

    def _learner_obs(self, actor: torch.Tensor) -> torch.Tensor:
        """Learner obs for the next tick: own action history when it differs, and the donor-episode cmd clamp."""
        ov = (self.w > 0.0) & (self.since_blend <= HIST - 1)
        cl = (self.etype != ORD) & (self.w > 0.0)
        if not bool(ov.any()) and not bool(cl.any()):
            return actor
        out = override_actor_actions(actor, self.hist, ov)
        if bool(cl.any()):
            if out is actor:
                out = actor.clone()
            out[cl, CMD_SL] = torch.clamp(out[cl, CMD_SL], max=LEARNER_CMD_MAX)
        return out

    def _start_fresh(self, actor: torch.Tensor) -> None:
        """Episodes reset this tick: learner history and donor state start from the new observation."""
        fresh_ids = self.fresh.nonzero(as_tuple=False).flatten()
        if fresh_ids.numel():
            self.hist[fresh_ids] = actor[fresh_ids][:, ACT_SL].reshape(-1, HIST, ACT_DIM)
            self.since_blend[fresh_ids] = HIST
            h_ids = fresh_ids[self.etype[fresh_ids] == HIGH]
            if h_ids.numel():
                self.mid.reset(h_ids, actor[h_ids])
                self.high.reset(h_ids, actor[h_ids])
            if self.roll is not None:
                r_ids = fresh_ids[self.etype[fresh_ids] != ORD]
                if r_ids.numel():
                    self.roll.reset(r_ids)
        self.fresh[:] = False

    # ------------------------------------------------------------------ install
    def attach(self, runner: Any) -> None:
        alg = runner.alg
        uenv = self.env
        if bool(getattr(alg, "normalize_advantage_per_mini_batch", False)):
            raise RuntimeError(
                "donor masking needs global advantage normalisation; "
                "normalize_advantage_per_mini_batch=True would undo the mask"
            )
        storage = alg.storage
        self.mask_buf = torch.zeros(int(storage.num_transitions_per_env), self.N, dtype=torch.bool, device=self.dev)

        orig_reset = uenv._reset_idx
        orig_step = uenv.step
        cm = uenv.command_manager
        orig_cm_compute = cm.compute
        orig_cr = alg.compute_returns
        orig_update = alg.update
        orig_save = runner.save
        ctl = self

        def reset_idx_donor(env_self, env_ids=None):
            orig_reset(env_ids)
            if env_ids is None:
                ids = torch.arange(ctl.N, device=ctl.dev)
            elif isinstance(env_ids, torch.Tensor):
                ids = env_ids.to(device=ctl.dev, dtype=torch.long)
            else:
                ids = torch.as_tensor(env_ids, device=ctl.dev, dtype=torch.long)
            ctl.on_reset(ids)

        def step_donor(env_self, action):
            a_exec = ctl.pre_step(action.to(ctl.dev), storage.step)
            ctl._in_step = True
            try:
                ret = orig_step(a_exec)
            finally:
                ctl._in_step = False
            ctl.post_step()
            return ret

        def cm_compute_donor(*args, **kwargs):
            return ctl.command_compute_hook(orig_cm_compute, args, kwargs)

        uenv._reset_idx = types.MethodType(reset_idx_donor, uenv)
        uenv.step = types.MethodType(step_donor, uenv)
        cm.compute = cm_compute_donor
        cr_masked = wrap_compute_returns(orig_cr, storage, self.mask_buf)

        def compute_returns_logged(obs):
            ctl.mask_frac_last = cr_masked(obs)

        alg.compute_returns = compute_returns_logged

        def update_logged(*a, **k):
            out = orig_update(*a, **k)
            ctl._emit(runner)
            return out

        alg.update = update_logged

        def save_checked(path, infos=None):
            ctl.check_donors()
            return orig_save(path, infos)

        runner.save = save_checked

        # initial episodes for every env, then the first observation the policy will see
        all_ids = torch.arange(self.N, device=self.dev)
        self.on_reset(all_ids, count=False)
        self._in_step = False
        self._transition_init_commands()
        uenv.obs_buf = uenv.observation_manager.compute(update_history=False)
        self._w_t = self.w.clone()
        self._a_exec = torch.zeros(self.N, ACT_DIM, device=self.dev)
        self._a_l = self._a_exec
        self._start_fresh(uenv.obs_buf["actor"])
        uenv.obs_buf["actor"] = self._learner_obs(uenv.obs_buf["actor"])
        self.hashes = {"mid": param_hash(self.mid), "high": param_hash(self.high)}
        print(
            f"[donor] installed: P_HIGH={self.p_high} P_ROLL={self.p_roll} wheel_sign={self.cfg.wheel_sign:g} "
            f"pt={self.cfg.pt_path} leg_idx={list(self.cfg.roll_leg_idx)} roll={self.cfg.roll}",
            flush=True,
        )

    def _transition_init_commands(self) -> None:
        cm = self.env.command_manager
        twist = cm.get_term("twist")
        held = self._held()
        if bool(held.any()):
            vals = self._forced_cmd()
            twist.vel_command_b[held] = vals[held]
            twist.vel_command_w[held] = vals[held]
            twist.time_left[held] = 1e9

    def check_donors(self) -> None:
        for name, donor in (("mid", self.mid), ("high", self.high)):
            h = param_hash(donor)
            if h != self.hashes.get(name):
                raise RuntimeError(f"donor '{name}' parameters changed during training")

    # ------------------------------------------------------------------ logging
    def _emit(self, runner: Any) -> None:
        st = self.st
        speeds = np.asarray(st["entry_speeds"], dtype=np.float64)
        if speeds.size:
            edges = list(ENTRY_BINS)
            bins = [int(np.sum(speeds < edges[0]))]
            for lo, hi in zip(edges[:-1], edges[1:]):
                bins.append(int(np.sum((speeds >= lo) & (speeds < hi))))
            bins.append(int(np.sum(speeds >= edges[-1])))
            spd = f"mean={speeds.mean():.2f} min={speeds.min():.2f} max={speeds.max():.2f}"
        else:
            bins = [0] * 5
            spd = "n/a"
        ended = st["episodes_ended"][HIGH]
        reach_frac = (st["reached_ended_high"] / ended) if ended else float("nan")
        it = getattr(runner, "current_learning_iteration", -1)
        rv = {k: np.asarray(v, dtype=np.float64) for k, v in st["roll_v_t"].items()}
        rv_txt = " ".join(
            f"t{k}s={a.mean():.2f}[{a.min():.2f},{a.max():.2f}]" if a.size else f"t{k}s=n/a" for k, a in rv.items()
        )
        line = (
            f"[donor] it={it} masked_frac={self.mask_frac_last:.4f} roll_P0_speed {rv_txt} "
            f"high_episodes_ended={ended} reached_high={st['reached_high']} "
            f"reached_frac_ended={reach_frac:.3f} "
            f"p0a_timeouts={st['p0a_timeouts']} p0b_timeouts={st['p0b_timeouts']} "
            f"proxy_reached(high={st['proxy_reached'][HIGH]}, roll={st['proxy_reached'][ROLL]}) "
            f"proxy_timeout(high={st['proxy_timeout'][HIGH]}, roll={st['proxy_timeout'][ROLL]}) "
            f"handoffs(high={st['handoffs'][HIGH]}/{st['handoff_starts'][HIGH]} started, "
            f"roll={st['handoffs'][ROLL]}/{st['handoff_starts'][ROLL]}) "
            f"high_entry_v[{spd}] bins(<5,5-6,6-7,7-8,>8)={bins} "
            f"donor_falls(high={st['donor_falls'][HIGH]}, roll={st['donor_falls'][ROLL]}) "
            f"learner_falls_2s(high={st['learner_falls'][HIGH]}, roll={st['learner_falls'][ROLL]})"
        )
        if st["roll_handoff_v"]:
            hv = np.asarray(st["roll_handoff_v"], dtype=np.float64)
            hw = np.asarray(st["roll_handoff_vw"], dtype=np.float64)
            line += (
                f" roll_handoff_vx[mean={hv.mean():.2f} min={hv.min():.2f} max={hv.max():.2f}]"
                f" roll_handoff_vw[mean={hw.mean():.2f} min={hw.min():.2f} max={hw.max():.2f}]"
            )
        print(line, flush=True)
        logger = getattr(runner, "logger", None)
        if logger is not None and getattr(logger, "writer", None) is not None:
            d = {
                "Donor/masked_frac": float(self.mask_frac_last),
                "Donor/high_episodes_ended": float(ended),
                "Donor/reached_high": float(st["reached_high"]),
                "Donor/reached_frac_ended_high": float(reach_frac) if ended else 0.0,
                "Donor/p0a_timeouts": float(st["p0a_timeouts"]),
                "Donor/p0b_timeouts": float(st["p0b_timeouts"]),
                "Donor/proxy_reached_high": float(st["proxy_reached"][HIGH]),
                "Donor/proxy_reached_roll": float(st["proxy_reached"][ROLL]),
                "Donor/proxy_timeout_high": float(st["proxy_timeout"][HIGH]),
                "Donor/proxy_timeout_roll": float(st["proxy_timeout"][ROLL]),
                "Donor/handoffs_high": float(st["handoffs"][HIGH]),
                "Donor/handoffs_roll": float(st["handoffs"][ROLL]),
                "Donor/handoff_starts_high": float(st["handoff_starts"][HIGH]),
                "Donor/handoff_starts_roll": float(st["handoff_starts"][ROLL]),
                "Donor/donor_falls_high": float(st["donor_falls"][HIGH]),
                "Donor/donor_falls_roll": float(st["donor_falls"][ROLL]),
                "Donor/learner_falls_2s_high": float(st["learner_falls"][HIGH]),
                "Donor/learner_falls_2s_roll": float(st["learner_falls"][ROLL]),
            }
            if speeds.size:
                d.update(
                    {
                        "Donor/high_entry_v_mean": float(speeds.mean()),
                        "Donor/high_entry_v_min": float(speeds.min()),
                        "Donor/high_entry_v_max": float(speeds.max()),
                    }
                )
            for name, b in zip(("lt5", "5_6", "6_7", "7_8", "gt8"), bins):
                d[f"Donor/high_entry_bin_{name}"] = float(b)
            logger.ep_extras.append(d)
        self._reset_stats()


def install_from_env(Runner: Any) -> None:
    """Called by train_sf.py (only when SF_DONOR=1): wraps Runner.__init__ to attach the donor hooks."""
    import donor_nets as DN  # noqa: E402  (BatchedHigh / BatchedMid)

    cfg = config_from_env()
    prev_init = Runner.__init__

    def init_with_donor(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        prev_init(self, env, train_cfg, log_dir=log_dir, device=device, **kwargs)
        uenv = getattr(self.env, "unwrapped", self.env)
        mid = DN.BatchedMid(cfg.pt_path, uenv.num_envs, uenv.device)
        high = DN.BatchedHigh(cfg.pt_path, uenv.num_envs, uenv.device)
        roll = DN.BatchedRoll(cfg.pt_path, uenv.num_envs, uenv.device) if cfg.roll == "real" else None
        DonorPrefix(uenv, cfg, mid, high, roll=roll).attach(self)

    Runner.__init__ = init_with_donor

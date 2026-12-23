"""Standing-start launch: schedule, whole-robot COM state, rewards, metrics.

Physics this encodes (full derivation in docs/launch_physics.md):

  Only ground forces move the COM, so the launch is the sum of three limits:
    traction  F <= mu N, per wheel
    pitch     I th_dd = lr Nr - lf Nf - h F, and Nf must stay >= 0
    motor     tau(w) = 14 (1 - w/45), minus losses
  Total support obeys N = m (g + z_dd), so a wheel in the air gives no thrust and a
  hop trades a short traction peak for a ballistic gap with none.

The existing policies launch by hopping off the hind wheels. These terms ask for
the opposite: stay on all four wheels, share traction in proportion to load so that
every wheel works at the same friction ratio (which puts more torque on the rear by
exactly the load transfer), keep the trunk from rearing, and blend from a low
fore-weighted stance to the running stance as speed builds. The stance is a function
of measured speed, not of a clock, so the policy needs no new input or hidden state.

Velocity and acceleration come from differencing the whole-robot COM. Only the COM
obeys m a = sum F; the base link can surge and pitch relative to the wheels and
flatter the number.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from . import brake as _brake
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

G = 9.81
WHEEL_R = 0.086
LEGS = ("FL", "FR", "RL", "RR")
# Clearance margins, m, from the collision geometry measured in the MJCF.
TRACK_MIN = 0.22        # wheel centres, left to right: wheels touch near 0.10 at speed
KNEE_MIN = 0.10         # knee to knee, left to right
HUB_MIN = 0.21          # wheel centres on one side or diagonal: touch at 2R = 0.172
KNEE_DROP = 0.075       # knee below trunk underside, 0.057, plus margin
TRACK_NOMINAL = 0.396


def _to_body(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate world vectors v [B,N,3] into the body frame of wxyz quaternion q [B,4]."""
    w = q[:, :1].unsqueeze(1)
    u = (-q[:, 1:]).unsqueeze(1).expand_as(v)
    t = 2.0 * torch.linalg.cross(u, v, dim=-1)
    return v + w * t + torch.linalg.cross(u, t, dim=-1)


class LaunchCommand(CommandTerm):
    """Per-env standing-start schedule layered on the twist command.

    Each episode a launching env holds zero command until t_go, then steps straight
    to v_go and keeps it for hold_s before releasing back to twist's own samples.
    Must be listed after twist so its override lands on the same tick.

    Arming: the rules give the driver velocity inputs only and require the standing
    pose at zero command, so a pre-launch crouch cannot have its own channel. A small
    forward nudge (arm_speed) held for arm_s before go is the trigger: same stick,
    same observation, and a zero command still stands normally.
    """

    cfg: "LaunchCommandCfg"

    def __init__(self, cfg: "LaunchCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.robot = env.scene["robot"]
        self._twist = None
        self.active = torch.zeros(n, dtype=torch.bool, device=dev)
        self.armed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.arming = torch.zeros(n, device=dev)
        self.t_go = torch.zeros(n, device=dev)
        self.v_go = torch.zeros(n, device=dev)
        self.wz_go = torch.zeros(n, device=dev)       # turn rate carried by a launch (DARK_L_WZ, off by default)
        self.stop_after = torch.zeros(n, dtype=torch.bool, device=dev)   # launch ends in a stop (DARK_L_STOP_PROB)
        self.since_go = torch.full((n,), -1.0, device=dev)
        self.window = torch.zeros(n, device=dev)
        self.pre = torch.zeros(n, device=dev)
        self.com = torch.zeros(n, 3, device=dev)
        self.com_prev = torch.zeros(n, 3, device=dev)
        self.vel = torch.zeros(n, 3, device=dev)
        self.acc = torch.zeros(n, 3, device=dev)
        self.acc_prev = torch.zeros(n, 3, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.wheel_ids = self.robot.find_bodies(tuple(f"{l}_wheel" for l in LEGS), preserve_order=True)[0]
        self.calf_ids = self.robot.find_bodies(tuple(f"{l}_calf_link" for l in LEGS), preserve_order=True)[0]
        self.h = torch.zeros(n, 12, device=dev)
        self.h_prev = torch.zeros(n, 12, device=dev)
        self.h_rate = torch.zeros(n, 12, device=dev)
        self.track = torch.full((n, 2), TRACK_NOMINAL, device=dev)
        self.h_low = torch.full((n,), 1.0, device=dev)
        self.track_sum = torch.zeros(n, 2, device=dev)
        self.track_sq = torch.zeros(n, 2, device=dev)
        self.track_n = torch.zeros(n, device=dev)
        self.v_at_go = torch.full((n,), float("nan"), device=dev)
        self.yaw_go = torch.zeros(n, device=dev)
        self.yaw_set = torch.zeros(n, dtype=torch.bool, device=dev)
        self.pos_go = torch.zeros(n, 2, device=dev)
        self.lat = torch.zeros(n, device=dev)
        self.dyaw = torch.zeros(n, device=dev)
        self.yaw_err = torch.zeros(n, device=dev)
        self._stamp = -1
        self.t_to = {L: torch.full((n,), -1.0, device=dev) for L in cfg.levels}
        self.x_start = torch.zeros(n, device=dev)
        self.x_1s = torch.full((n,), -1.0, device=dev)
        self.air_ticks = torch.zeros(n, device=dev)
        self.win_ticks = torch.zeros(n, device=dev)
        self.pitch_peak = torch.zeros(n, device=dev)
        self.stats = {f"t_to_{L:g}": float("nan") for L in cfg.levels}
        self.stats.update({"x_1s": float("nan"), "air_frac": float("nan"), "pitch_peak_deg": float("nan"),
                           "yaw_err_deg": float("nan"), "v_at_go_armed": float("nan"), "h_min": float("nan"),
                           "track_f": float("nan"), "track_r": float("nan"),
                           "track_f_std": float("nan"), "track_r_std": float("nan")})
        ids = []
        for leg in LEGS:
            ids += self.robot.find_joints((f"{leg}_thigh_joint", f"{leg}_calf_joint"), preserve_order=True)[0]
        self.leg_ids = torch.tensor(ids, device=dev)
        s = torch.tensor(cfg.q_stand, device=dev).unsqueeze(0)
        q = torch.tensor(cfg.q_set, device=dev).unsqueeze(0)
        self.q_stand, self.q_set = s, q
        self.metrics["launch_active"] = torch.zeros(n, device=dev)

    @property
    def command(self) -> torch.Tensor:
        return self.window.unsqueeze(1)

    @property
    def twist(self):
        if self._twist is None:
            self._twist = self._env.command_manager.get_term(self.cfg.twist_name)
        return self._twist

    def _com_now(self) -> torch.Tensor:
        return self.robot.data.data.subtree_com[:, self.robot.data.indexing.root_body_id]

    def refresh(self) -> None:
        """Update COM kinematics once per env step, whoever asks first.

        Rewards run before commands in the env step, so the first reward triggers
        this; otherwise they would all act on values one tick stale.
        """
        step = self._env.common_step_counter
        if self._stamp == step:
            return
        self._stamp = step
        dt = self._env.step_dt
        self.com = self._com_now().clone()
        vel = (self.com - self.com_prev) / dt
        self.acc_prev = self.acc.clone()
        acc = (vel - self.vel) / dt
        f = self.fresh.unsqueeze(1)
        self.vel = torch.where(f, torch.zeros_like(vel), vel)
        self.acc = torch.where(f, torch.zeros_like(acc), acc)
        self.acc_prev = torch.where(f, torch.zeros_like(acc), self.acc_prev)
        self.com_prev = self.com.clone()
        self._clearance(dt)
        self.fresh[:] = False
        t = self._env.episode_length_buf.float() * dt
        self.since_go = torch.where(self.active, t - self.t_go, torch.full_like(t, -1.0))
        self.window = (self.active & (self.since_go >= 0.0) & (self.since_go < self.cfg.window_s)).float()
        self.pre = (self.active & (self.since_go < 0.0)).float()
        self.arming = (self.armed & self.active & (self.since_go < 0.0)
                       & (self.since_go >= -self.cfg.arm_s)).float()
        # Heading held since go. A dash is measured along the lane, and every fast gait
        # so far curved 20 to 40 degrees off it from a small yaw bias per stride.
        yaw = self.robot.data.heading_w
        start = self.active & (self.since_go >= 0.0) & ~self.yaw_set
        self.yaw_go = torch.where(start, yaw, self.yaw_go)
        self.pos_go = torch.where(start.unsqueeze(1), self.robot.data.root_link_pos_w[:, :2], self.pos_go)
        self.yaw_set = self.yaw_set | start
        run = self.yaw_set & (self.since_go < self.cfg.hold_s)
        ref = self.yaw_go + self.wz_go * self.since_go.clamp(min=0.0)   # heading the command asks for since go
        err = torch.atan2(torch.sin(yaw - ref), torch.cos(yaw - ref))
        self.dyaw = torch.where(run, err, torch.zeros_like(err))
        self.yaw_err = torch.maximum(self.yaw_err, self.dyaw.abs())
        # Sideways offset from the line the robot was pointing along at go (DARK_L_LANE_S seconds, 0 = off).
        d = self.robot.data.root_link_pos_w[:, :2] - self.pos_go
        lat = -d[:, 0] * torch.sin(self.yaw_go) + d[:, 1] * torch.cos(self.yaw_go)
        lane = self.yaw_set & (self.since_go < float(os.environ.get("DARK_L_LANE_S", "0")))
        self.lat = torch.where(lane, lat, torch.zeros_like(lat))

    def _clearance(self, dt: float) -> None:
        """Signed clearances h [B,12], m, from forward kinematics; h >= 0 is safe.

        0,1   track width, front and rear, wheel centres
        2,3   knee to knee across the body, front and rear
        4..7  wheel centre distance: FL-RL, FR-RR, FL-RR, FR-RL
        8..11 each knee below the trunk underside
        """
        d = self.robot.data
        q = d.root_link_quat_w
        base = d.root_link_pos_w.unsqueeze(1)
        hub = _to_body(q, d.body_link_pos_w[:, self.wheel_ids] - base)
        knee = _to_body(q, d.body_link_pos_w[:, self.calf_ids] - base)
        wf = hub[:, 0, 1] - hub[:, 1, 1]
        wr = hub[:, 2, 1] - hub[:, 3, 1]
        self.track = torch.stack((wf, wr), dim=1)
        kf = knee[:, 0, 1] - knee[:, 1, 1]
        kr = knee[:, 2, 1] - knee[:, 3, 1]
        pairs = ((0, 2), (1, 3), (0, 3), (1, 2))
        hubd = torch.stack([torch.norm(hub[:, a] - hub[:, b], dim=-1) for a, b in pairs], dim=1)
        h = torch.cat((wf.unsqueeze(1) - TRACK_MIN, wr.unsqueeze(1) - TRACK_MIN,
                       kf.unsqueeze(1) - KNEE_MIN, kr.unsqueeze(1) - KNEE_MIN,
                       hubd - HUB_MIN, -knee[:, :, 2] - KNEE_DROP), dim=1)
        rate = (h - self.h_prev) / dt
        f = self.fresh.unsqueeze(1)
        self.h_rate = torch.where(f, torch.zeros_like(rate), rate)
        self.h_prev = h.clone()
        self.h = h
        low = h.min(dim=1).values
        self.h_low = torch.where(self.fresh, low, torch.minimum(self.h_low, low))
        moving = self.vel[:, 0] > 1.0
        self.track_sum += self.track * moving.unsqueeze(1)
        self.track_sq += (self.track ** 2) * moving.unsqueeze(1)
        self.track_n += moving.float()

    def speed_blend(self) -> torch.Tensor:
        """How far into the set stance, as a function of COM speed only.

        Rises to 1 by v_peak, falls to 0 by v_rise. v_peak 0 starts fully in the
        stance, the pre-crouched case. No clock, so no hidden state in the policy.
        Only an armed launch has a set stance: crouching during the run spends
        support while grip is the limit, and the optimiser refuses to do it.
        """
        c = self.cfg
        v = self.vel[:, 0]
        fall = ((c.v_rise - v) / max(c.v_rise - c.v_peak, 1e-3)).clamp(0.0, 1.0)
        if c.v_peak <= 0.0:
            return fall * self.armed.float()
        return (v / c.v_peak).clamp(0.0, 1.0) * fall * self.armed.float()

    def q_ref(self) -> torch.Tensor:
        s = self.speed_blend().unsqueeze(1)
        return self.q_stand + s * (self.q_set - self.q_stand)

    def _finish(self, env_ids: torch.Tensor) -> None:
        """Fold finished launches into a slow running average for logging."""
        done = env_ids[self.active[env_ids] & (self.since_go[env_ids] > self.cfg.window_s)]
        if len(done) == 0:
            return
        k = 0.05
        def ema(name, val):
            cur = self.stats[name]
            self.stats[name] = val if math.isnan(cur) else cur + k * (val - cur)
        for L in self.cfg.levels:
            v = self.t_to[L][done]
            got = v >= 0.0
            if got.any():
                ema(f"t_to_{L:g}", float(v[got].mean()))
        x = self.x_1s[done]
        if (x >= 0).any():
            ema("x_1s", float(x[x >= 0].mean()))
        ema("air_frac", float((self.air_ticks[done] / self.win_ticks[done].clamp(min=1.0)).mean()))
        ema("pitch_peak_deg", float(self.pitch_peak[done].mean()))
        ema("yaw_err_deg", float(self.yaw_err[done].mean()) * 180.0 / math.pi)
        ema("h_min", float(self.h_low[done].mean()))
        n = self.track_n[done].clamp(min=1.0).unsqueeze(1)
        mean = self.track_sum[done] / n
        var = (self.track_sq[done] / n - mean ** 2).clamp(min=0.0)
        ema("track_f", float(mean[:, 0].mean()))
        ema("track_r", float(mean[:, 1].mean()))
        ema("track_f_std", float(var[:, 0].sqrt().mean()))
        ema("track_r_std", float(var[:, 1].sqrt().mean()))
        a = done[self.armed[done]]
        if len(a) > 0:
            v = self.v_at_go[a]
            v = v[torch.isfinite(v)]
            if len(v) > 0:
                ema("v_at_go_armed", float(v.mean()))

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        self._finish(env_ids)
        dev = self.device
        c = self.cfg
        self.active[env_ids] = torch.rand(n, device=dev) < c.prob
        self.armed[env_ids] = torch.rand(n, device=dev) < c.arm_prob
        self.t_go[env_ids] = c.t_go[0] + torch.rand(n, device=dev) * (c.t_go[1] - c.t_go[0])
        self.t_go[env_ids] += self.armed[env_ids].float() * c.arm_s
        cap = float(self.twist.cfg.ranges.lin_vel_x[1])
        lo = max(c.v_min, c.v_frac * cap)
        self.v_go[env_ids] = lo + torch.rand(n, device=dev) * max(cap - lo, 0.0)
        wmax = float(os.environ.get("DARK_L_WZ", "0"))
        wprob = float(os.environ.get("DARK_L_WZ_PROB", "0"))
        turn = torch.rand(n, device=dev) < wprob
        self.wz_go[env_ids] = (torch.rand(n, device=dev) * 2.0 - 1.0) * wmax * turn.float()
        self.stop_after[env_ids] = torch.rand(n, device=dev) < float(os.environ.get("DARK_L_STOP_PROB", "0"))
        self.fresh[env_ids] = True
        self.yaw_set[env_ids] = False
        self.yaw_err[env_ids] = 0.0
        self.track_sum[env_ids] = 0.0
        self.track_sq[env_ids] = 0.0
        self.track_n[env_ids] = 0.0
        self.v_at_go[env_ids] = float("nan")
        self.since_go[env_ids] = -1.0
        self.window[env_ids] = 0.0
        for L in c.levels:
            self.t_to[L][env_ids] = -1.0
        self.x_1s[env_ids] = -1.0
        self.air_ticks[env_ids] = 0.0
        self.win_ticks[env_ids] = 0.0
        self.pitch_peak[env_ids] = 0.0

    def _update_command(self) -> None:
        self.refresh()
        tw = self.twist
        hold = self.active & (self.since_go < 0.0)
        go = self.active & (self.since_go >= 0.0) & (self.since_go < self.cfg.hold_s)
        cmd = tw.vel_command_b
        cmd[hold] = 0.0
        arm = self.arming > 0.5
        cmd[arm, 0] = self.cfg.arm_speed
        cmd[go, 0] = self.v_go[go]
        cmd[go, 1:] = 0.0
        cmd[go, 2] = self.wz_go[go]
        stop = self.active & self.stop_after & (self.since_go >= self.cfg.hold_s)
        _sh = float(os.environ.get("DARK_L_STOP_HOLD", "0") or 0.0)   # 0 = old: zero command until the episode ends
        if _sh > 0.0:
            stop = stop & (self.since_go < self.cfg.hold_s + _sh)
        cmd[stop] = 0.0                               # the launch ends in a stop: brake from launch speed and stand
        climb = getattr(tw, "is_climb_env", None)     # C1: launches on tall-riser tiles stay slow too
        if climb is not None and bool(getattr(tw.cfg, "climb_terrains", ())):
            cmd[climb, 0] = cmd[climb, 0].clamp(max=float(tw.cfg.climb_vx_cap))

    def _update_metrics(self) -> None:
        self.refresh()
        w = self.window > 0.5
        just = self.active & (self.since_go >= 0.0) & (self.since_go < self._env.step_dt * 1.5)
        self.x_start = torch.where(just, self.com[:, 0], self.x_start)
        self.v_at_go = torch.where(just, self.vel[:, 0], self.v_at_go)
        for L, t in self.t_to.items():
            hit = w & (t < 0.0) & (self.vel[:, 0] >= L)
            t[hit] = self.since_go[hit]
        at_1s = self.active & (self.x_1s < 0.0) & (self.since_go >= 1.0)
        self.x_1s[at_1s] = (self.com[:, 0] - self.x_start)[at_1s]
        support = 1.0 + self.acc[:, 2] / G
        self.air_ticks += (w & (support < 0.15)).float()
        self.win_ticks += w.float()
        pitch = torch.asin(self.robot.data.projected_gravity_b[:, 0].clamp(-1.0, 1.0)).abs() * 180.0 / math.pi
        self.pitch_peak = torch.where(w, torch.maximum(self.pitch_peak, pitch), self.pitch_peak)
        self.metrics["launch_active"] = self.active.float()


@dataclass(kw_only=True)
class LaunchCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # only at reset
    twist_name: str = "twist"
    prob: float = 0.8                    # share of episodes that are a standing launch
    t_go: tuple[float, float] = (0.0, 1.2)   # 0 is the rule-book start: go from the spawn stance
    v_min: float = 1.5
    v_frac: float = 0.3                  # v_go drawn from [v_frac*cap, cap]: tracking needs mid speeds
    hold_s: float = 4.0
    window_s: float = 1.5                # launch rewards act on this span after go
    v_peak: float = 0.0                  # stance fully set at this COM speed
    v_rise: float = 2.5                  # stance back to running by this COM speed
    levels: tuple[float, ...] = (1.0, 2.0, 2.5, 2.8)
    # Order: FL FR RL RR, each (thigh, calf).
    q_stand: tuple[float, ...] = (0.65, -1.44, 0.65, -1.44, 0.87, -1.37528, 0.87, -1.37528)
    q_set: tuple[float, ...] = (0.65, -1.44, 0.65, -1.44, 0.87, -1.37528, 0.87, -1.37528)
    pitch_set: float = 0.0               # nose-down, rad, in the set stance
    arm_prob: float = 0.0                # share of launches preceded by the arming nudge
    arm_speed: float = 0.15              # m/s, held for arm_s before go
    arm_s: float = 0.8
    track_target: float = 0.32           # wheel track while running, m; stands at 0.396
    track_std: float = 0.05
    cbf_alpha: float = 10.0              # 1/s: closing speed allowed per metre of clearance
    gate_by_cpg: bool = False            # 1: fade 4-wheel launch penalties once CPG gate opens into gallop

    def build(self, env: "ManagerBasedRlEnv") -> LaunchCommand:
        return LaunchCommand(self, env)


# --- rewards ---------------------------------------------------------------
def _term(env, name: str) -> LaunchCommand:
    t = env.command_manager.get_term(name)
    t.refresh()
    return t


def _roll_window(env, t: LaunchCommand):
    if getattr(t.cfg, "gate_by_cpg", False) and "gait" in env.command_manager._terms:
        gait_term = env.command_manager.get_term("gait")
        return t.window * (1.0 - gait_term.gate).clamp(0.0, 1.0)
    return t.window


def _wheel_forces(env, sensor_name: str):
    """Tick-averaged (traction, normal) per wheel [B,4]. Single samples chatter."""
    data = env.scene[sensor_name].data
    f = data.force_history.mean(dim=2) if data.force_history is not None else data.force
    return torch.hypot(f[..., 0], f[..., 1]), f[..., 2].abs()


def launch_speed(env, v_norm: float | None = None, launch_name: str = "launch", cap_to_go: bool = False):
    """COM forward speed through the launch: its integral is distance covered.

    cap_to_go stops paying above the commanded speed, or a launch at cmd 2 is paid to
    reach 1.5 * v_norm (4.5 m/s at default v_norm=3.0, 8.25 m/s at DARK_L_VNORM=5.5).
    """
    if v_norm is None:
        v_norm = float(os.environ.get("DARK_L_VNORM", "3.0"))
    t = _term(env, launch_name)
    v = t.vel[:, 0]
    if cap_to_go:
        v = torch.minimum(v, t.v_go)
    return t.window * (v / v_norm).clamp(-1.0, 1.5)


def overspeed(env, command_name: str = "twist", margin: float = 0.1):
    """Exterior penalty on running above the command: max(0, v - cmd - margin)^2.

    A Gaussian tracking kernel is flat in its tail: at cmd 2 with sigma 0.8, 3.9 m/s pays
    exp(-5.6) = 0.004, so a policy already overspeeding feels no pull back. The quadratic
    has slope 2 e, which grows with the error and is exactly zero at any speed the robot
    cannot exceed, so it cannot touch a sprint commanded above the top speed.
    """
    cmd = env.command_manager.get_command(command_name)[:, 0]
    v = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    cmd = _brake.forward_ref(env, cmd).clamp(min=0.0)       # same raw input as the tracking terms (shared cache)
    return (v - cmd - margin).clamp(min=0.0).square()


def launch_support(env, low: float = 0.7, high: float = 1.5, launch_name: str = "launch"):
    """Keep total support near weight: N/mg = 1 + z_dd/g.

    Below `low` is a hop or a drop and thrust collapses with it; above `high` is a
    slam, the jerk the frame and the wheels have to absorb.
    """
    t = _term(env, launch_name)
    rho = 1.0 + t.acc[:, 2] / G
    return _roll_window(env, t) * (((low - rho).clamp(min=0.0) / low) ** 2 + ((rho - high).clamp(min=0.0) / high) ** 2)


def launch_front_load(env, sensor_name: str, share: float = 0.12, launch_name: str = "launch"):
    """Front axle's share of the load must stay above `share`: pitch avoidance."""
    t = _term(env, launch_name)
    _, n = _wheel_forces(env, sensor_name)
    front = n[:, :2].sum(dim=1) / n.sum(dim=1).clamp(min=1.0)
    return _roll_window(env, t) * ((share - front).clamp(min=0.0) / share)


def launch_grip_balance(env, sensor_name: str, launch_name: str = "launch"):
    """Load-weighted spread of the friction ratio F_i/N_i across wheels.

    Zero when every wheel works at the same fraction of its grip, which is the
    optimum under F_i <= mu N_i and hands the rear more torque in proportion to its
    extra load. The wheel torque split is therefore the load split, not a free choice.
    """
    t = _term(env, launch_name)
    F, N = _wheel_forces(env, sensor_name)
    total = N.sum(dim=1, keepdim=True).clamp(min=1.0)
    u = F / N.clamp(min=2.0)
    mean = F.sum(dim=1, keepdim=True) / total
    return _roll_window(env, t) * ((N / total) * (u - mean).abs().clamp(max=1.0)).sum(dim=1)


def launch_pitch(env, launch_name: str = "launch", span: float = 0.25, rate: float = 3.0):
    """Trunk pitch against the stance reference, plus pitch rate."""
    t = _term(env, launch_name)
    asset = env.scene["robot"]
    th = torch.asin(asset.data.projected_gravity_b[:, 0].clamp(-1.0, 1.0))
    ref = t.speed_blend() * t.cfg.pitch_set
    q = asset.data.root_link_ang_vel_b[:, 1]
    return _roll_window(env, t) * (((th - ref) / span) ** 2 + (q / rate) ** 2)


def launch_slip(env, sensor_name: str, deadband: float = 0.15, max_slip: float = 2.0,
                launch_name: str = "launch"):
    """Rim speed against hub speed on loaded wheels, past a working deadband.

    A wheel at the friction limit slips a little; beyond that the excess is heat in
    simulation and a torn tyre on the real ground, where sliding friction falls.
    """
    t = _term(env, launch_name)
    asset = env.scene["robot"]
    ids = getattr(env, "_gait_axle_ids", None)
    if ids is None:
        ids = asset.find_sites(("FL_axle", "FR_axle", "RL_axle", "RR_axle"), preserve_order=True)[0]
        env._gait_axle_ids = ids
    jid = getattr(env, "_gait_wheel_jids", None)
    if jid is None:
        jid = asset.find_joints(tuple(f"{l}_wheel_joint" for l in LEGS), preserve_order=True)[0]
        env._gait_wheel_jids = jid
    q = asset.data.root_link_quat_w
    w_, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx, fy = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w_ * z)
    v = asset.data.site_lin_vel_w[:, ids]
    v_fwd = v[..., 0] * fx.unsqueeze(1) + v[..., 1] * fy.unsqueeze(1)
    slip = (v_fwd - asset.data.joint_vel[:, jid] * WHEEL_R).abs()
    slip = (slip - deadband).clamp(min=0.0, max=max_slip)
    _, n = _wheel_forces(env, sensor_name)
    return _roll_window(env, t) * (slip * (n > 5.0).float()).mean(dim=1)


def launch_jerk(env, launch_name: str = "launch", scale: float = 10.0):
    """Tick-to-tick change in COM acceleration: the shock through the structure."""
    t = _term(env, launch_name)
    d = (t.acc - t.acc_prev)[:, [0, 2]]
    return (t.window + t.pre) * ((d / scale) ** 2).sum(dim=1)


def launch_heading(env, span: float = 0.35, launch_name: str = "launch"):
    """Heading error since go, for the whole held command, not just the launch window."""
    t = _term(env, launch_name)
    return ((t.dyaw / span) ** 2).clamp(max=4.0)


def launch_lane(env, span: float = 0.8, launch_name: str = "launch"):
    """Squared sideways offset from the launch line; 2.5 m is the lane edge."""
    t = _term(env, launch_name)
    return ((t.lat / span) ** 2).clamp(max=9.0)


def leg_barrier(env, launch_name: str = "launch", psi0: float = 1.0):
    """Control barrier condition on every leg clearance (Ames et al. 2019).

    h(q) >= 0 is the safe set. If psi = h_dot + alpha h >= 0 holds along a trajectory then
    h(0) >= 0 gives h(t) >= h(0) e^(-alpha t) >= 0: the set is forward invariant, and a pair
    may close only at alpha times its remaining gap. The reward is the squared violation of
    that inequality, in the spirit of barrier reward shaping (Ranjan et al. 2024), so it is
    silent however close two legs are, as long as they are not closing too fast to stop.
    """
    t = _term(env, launch_name)
    psi = t.h_rate + t.cfg.cbf_alpha * t.h
    v = (-psi / psi0).clamp(min=0.0, max=3.0)
    return (v ** 2).sum(dim=1)


def leg_track(env, launch_name: str = "launch"):
    """Equal, constant straddle, front and rear (Hildebrand 1959, the running horse).

    The target widens back to the standing track at rest. Running narrower lowers the roll
    moment N W/2 of a two-wheel stance, so the target width is a real trade against speed.
    """
    t = _term(env, launch_name)
    s = (t.vel[:, 0] / 2.0).clamp(0.0, 1.0).unsqueeze(1)
    want = TRACK_NOMINAL + s * (t.cfg.track_target - TRACK_NOMINAL)
    return torch.exp(-((t.track - want) ** 2).sum(dim=1) / (t.cfg.track_std ** 2))


def launch_arm_hold(env, launch_name: str = "launch", span: float = 0.25):
    """Arming is a crouch at creeping speed, not a run-up before the go signal."""
    t = _term(env, launch_name)
    return t.arming * (((t.vel[:, 0] - t.cfg.arm_speed) / span) ** 2).clamp(max=16.0)


def self_contact_strike(env, sensor_name: str = "self_collision", force: float = 50.0):
    """Termination: a real strike ends the episode, and with it all future reward.

    The hard case of Constraints as Terminations (Chane-Sane et al. 2024). This relies on
    the return being positive, which it is by the time the gait exists: an episode ended
    early then costs what the rest of the run would have paid.
    """
    data = env.scene[sensor_name].data
    return (torch.norm(data.force_history, dim=-1) > force).any(dim=(1, 2))


def launch_stance(env, std: float = 1.2, launch_name: str = "launch"):
    """Track the set stance while arming, then the speed schedule out of it.

    std is wide on purpose: the set stance is about 1.7 rad of joint travel from
    standing, and a narrow kernel gives no gradient until the robot is already there.
    """
    t = _term(env, launch_name)
    q = env.scene["robot"].data.joint_pos[:, t.leg_ids]
    e = ((q - t.q_ref()) ** 2).sum(dim=1)
    return t.armed.float() * (t.window + t.arming) * torch.exp(-e / (std * std))


def launch_stand_pose(env, wide: float = 1.5, narrow: float = 0.4, launch_name: str = "launch"):
    """At zero command, wait in the calibrated standing pose.

    The robot is handed over zero-calibrated standing and the dash starts from
    standing, so a policy whose rest pose is a crouch lurches before the run begins.
    The fast gait policies went further and folded until calf and thigh struck the
    trunk at 300 N. That pose is a radian from standing, where a narrow kernel has no
    gradient, so the wide term pulls from far away and the narrow one sets the finish.
    """
    t = _term(env, launch_name)
    q = env.scene["robot"].data.joint_pos[:, t.leg_ids]
    e = ((q - t.q_stand) ** 2).sum(dim=1)
    cmd = _brake.gated_cmd(env, env.command_manager.get_command(t.cfg.twist_name))   # DARK_BRAKE_GATE
    idle = (torch.norm(cmd, dim=1) < 0.05).float() * (1.0 - t.arming)
    return idle * 0.5 * (torch.exp(-e / (wide * wide)) + torch.exp(-e / (narrow * narrow)))


# --- curriculum (log only) -------------------------------------------------
def launch_log(env, env_ids, launch_name: str = "launch"):
    t = env.command_manager.get_term(launch_name)
    return {k: torch.tensor(0.0 if math.isnan(v) else v, device=env.device) for k, v in t.stats.items()}

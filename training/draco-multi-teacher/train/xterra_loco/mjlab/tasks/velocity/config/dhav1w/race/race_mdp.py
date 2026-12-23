"""DRACO race-pipeline MDP terms for DHAV-Hy.

Everything in this module is TRAINING-ONLY. The deployed actor is unchanged:
360-d term-major history in, 16 actions out, plain ELU MLP, no normalizer --
exactly what the evaluator's ``_build_torch_policy`` can load.

Contents
--------
* RaceVelocityCommand   -- an RC-driver command model (slam launches from a
                           standstill, a +-1 m/s delta-v band, yaw at speed
                           inside the friction envelope, low-speed omni,
                           throttle release / braking, stick jitter, deadband).
* RaceRefCommand        -- a FEASIBLE reference that the tracking rewards score
                           against: the raw stick command, rate-limited to what
                           the robot can physically do. The policy SEES the raw
                           stick (as on the real RC); the reward never asks for
                           the impossible, so slam launches stop being unstable.
* race_speed_gate       -- forward-cap curriculum gated on BOTH tracking error
                           and fall rate (raised only when the fleet is fast
                           AND safe; lowered when falls rise). State is stored
                           under ``_xt_speed_race_*`` so the repo runner saves
                           and restores it on --resume.
* CatProbe              -- computes the per-step constraint vector consumed by
                           RacePPO (Constraints-as-Terminations).
* LateralImpulse        -- the PS's 250 N x 0.1 s lateral push (randomized
                           150-350 N, 0.08-0.12 s, in the robot's own y axis).
* actuator_wear         -- per-episode PD-gain mismatch, torque derating,
                           battery sag of the DC torque-speed curve, wheel
                           velocity-loop gain mismatch.
* aux observation terms -- privileged targets for the training-only estimator
                           head (true velocity, friction, payload, COM, wear).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    XTerraVelocityCommand,
    XTerraVelocityCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET = SceneEntityCfg("robot")

# ----------------------------------------------------------------------------
# Lanes of the driver model
# ----------------------------------------------------------------------------
LANE_BASE = 0      # whatever the stock repo sampler produced (incl. at-cap)
LANE_LAUNCH = 1    # standstill, then full-stick slam to the cap
LANE_DV = 2        # next command within +-dv of the CURRENT speed
LANE_YAWSPEED = 3  # fast forward + yaw inside the friction envelope
LANE_OMNI = 4      # low-speed lateral / yaw / reverse tracking (PS criterion)
LANE_BRAKE = 5     # throttle release -> zero command from whatever speed
LANE_LAUNCHED = 6  # a launch lane after its slam fired


class RaceVelocityCommand(XTerraVelocityCommand):
    """Repo velocity command + an RC-driver lane model.

    The observed command is what a human with a Flysky/Radiomaster stick
    produces: steps (slams), holds, small tremor (OU jitter) and a centre
    deadband. Lane membership is re-drawn at every resample.
    """

    cfg: "RaceVelocityCommandCfg"

    def __init__(self, cfg: "RaceVelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        n, d = self.num_envs, self.device
        self.lane = torch.zeros(n, dtype=torch.long, device=d)
        self.launch_t = torch.zeros(n, device=d)
        self.launch_tgt = torch.zeros(n, 3, device=d)
        self.clean = torch.zeros(n, 3, device=d)
        # Driver INTENT: the clean command after heading/world/standing logic,
        # before tremor and deadband. Piecewise-constant in xy, which the repo's
        # stateful terms (directional_progress, track_avg_lin_vel_xy) need: they
        # start a new "leg" whenever cmd_xy changes by any amount.
        self.intent = torch.zeros(n, 3, device=d)
        self.jit = torch.zeros(n, 3, device=d)
        # Highest forward intent this episode (v2 curriculum: speed frontier).
        self.vmax = torch.zeros(n, device=d)
        self._jit_std = torch.tensor(cfg.jitter_std, device=d)
        for name in ("lane_launch", "lane_dv", "lane_yawspeed", "lane_omni", "lane_brake"):
            self.metrics[name] = torch.zeros(n, device=d)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.vmax.zero_()
        else:
            self.vmax[env_ids] = 0.0
        return super().reset(env_ids)

    # -- helpers -------------------------------------------------------------
    def _caps(self) -> tuple[float, float, float]:
        r = self.cfg.ranges
        return float(r.lin_vel_x[1]), float(r.lin_vel_y[1]), float(r.ang_vel_z[1])

    def _yaw_envelope(self, vx: torch.Tensor, cap_w: float) -> torch.Tensor:
        """|wz| allowed at forward speed vx: a_lat = v*w <= lat_acc_max."""
        return (self.cfg.lat_acc_max / vx.abs().clamp(min=0.5)).clamp(max=cap_w)

    @staticmethod
    def _u(n: int, lo: float, hi: float, device) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, device=device)

    # -- sampling ------------------------------------------------------------
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        n = env_ids.numel()
        if n == 0:
            return
        d = self.device
        c = self.cfg
        cap_x, cap_y, cap_w = self._caps()
        moving = ~self.is_standing_env[env_ids]
        u = torch.rand(n, device=d)
        lane = torch.full((n,), LANE_BASE, dtype=torch.long, device=d)
        lo = 0.0
        for p, lane_id in (
            (c.p_launch, LANE_LAUNCH),
            (c.p_dv, LANE_DV),
            (c.p_yaw_speed, LANE_YAWSPEED),
            (c.p_omni, LANE_OMNI),
            (c.p_brake, LANE_BRAKE),
        ):
            sel = moving & (u >= lo) & (u < lo + p)
            lane[sel] = lane_id
            lo += p
        cmd = self.vel_command_b[env_ids].clone()
        v_cur = self.robot.data.root_link_lin_vel_b[env_ids, 0]

        m = lane == LANE_LAUNCH
        if m.any():
            k = int(m.sum())
            ids = env_ids[m]
            cmd[m] = 0.0
            self.launch_t[ids] = self._u(k, *c.launch_hold_s, d)
            tgt = torch.zeros(k, 3, device=d)
            tgt[:, 0] = cap_x * self._u(k, *c.launch_frac, d)
            tgt[:, 2] = self._u(k, -c.launch_wz, c.launch_wz, d)
            self.launch_tgt[ids] = tgt

        m = lane == LANE_DV
        if m.any():
            k = int(m.sum())
            vx = (v_cur[m] + self._u(k, -c.dv_band, c.dv_band, d)).clamp(
                -min(c.x_reverse, cap_x), cap_x
            )
            env_w = self._yaw_envelope(vx, cap_w)
            lat_scale = (1.0 - vx.abs() / max(cap_x, 1e-3)).clamp(0.2, 1.0)
            cmd[m, 0] = vx
            cmd[m, 1] = self._u(k, -1.0, 1.0, d) * cap_y * 0.5 * lat_scale
            cmd[m, 2] = self._u(k, -1.0, 1.0, d) * env_w

        m = lane == LANE_YAWSPEED
        if m.any():
            k = int(m.sum())
            vx = cap_x * self._u(k, *c.yawspeed_frac, d)
            env_w = self._yaw_envelope(vx, cap_w)
            sign = torch.where(torch.rand(k, device=d) < 0.5, -1.0, 1.0)
            cmd[m, 0] = vx
            cmd[m, 1] = 0.0
            cmd[m, 2] = sign * self._u(k, 0.35, 1.0, d) * env_w

        m = lane == LANE_OMNI
        if m.any():
            k = int(m.sum())
            cmd[m, 0] = self._u(k, -1.0, 1.0, d) * min(c.omni_vx, cap_x)
            cmd[m, 1] = self._u(k, -1.0, 1.0, d) * cap_y
            cmd[m, 2] = self._u(k, -1.0, 1.0, d) * cap_w

        m = lane == LANE_BRAKE
        if m.any():
            cmd[m] = 0.0

        special = lane != LANE_BASE
        sids = env_ids[special]
        if sids.numel() > 0:
            # Lanes own their yaw; keep the stock heading controller and the
            # the repo's measurement lanes off them.
            self.is_heading_env[sids] = False
            self.is_world_env[sids] = False
            self.is_forward_env[sids] = False
            self.is_atcap_env[sids] = False
            self.is_lowspeed_env[sids] = False
            self.is_probe_env[sids] = False

        self.lane[env_ids] = lane
        self.vel_command_b[env_ids] = cmd
        self.vel_command_w[env_ids] = cmd
        self.clean[env_ids] = cmd
        self.intent[env_ids] = cmd
        self.jit[env_ids] = 0.0
        for name, lid in (("lane_launch", LANE_LAUNCH), ("lane_dv", LANE_DV),
                          ("lane_yawspeed", LANE_YAWSPEED), ("lane_omni", LANE_OMNI),
                          ("lane_brake", LANE_BRAKE)):
            self.metrics[name][env_ids] = (lane == lid).float()

    # -- per-step ------------------------------------------------------------
    def _update_command(self) -> None:
        dt = self._env.step_dt
        # Start from the clean sample every step: jitter never accumulates.
        self.vel_command_b[:] = self.clean
        lm = self.lane == LANE_LAUNCH
        if lm.any():
            self.launch_t[lm] -= dt
            fire = lm & (self.launch_t <= 0.0)
            if fire.any():
                self.clean[fire] = self.launch_tgt[fire]
                self.vel_command_b[fire] = self.launch_tgt[fire]
                self.lane[fire] = LANE_LAUNCHED
        super()._update_command()  # heading / standing overrides
        self.intent.copy_(self.vel_command_b)
        torch.maximum(self.vmax, self.intent[:, 0], out=self.vmax)
        # Driver tremor: OU process, stationary std = jitter_std.
        a = math.exp(-dt / max(self.cfg.jitter_tau, 1e-3))
        self.jit.mul_(a).add_(
            math.sqrt(1.0 - a * a) * self._jit_std * torch.randn_like(self.jit)
        )
        moving = (~self.is_standing_env) & (self.clean.abs().sum(dim=1) > 1e-3)
        self.vel_command_b += torch.where(moving.unsqueeze(1), self.jit, 0.0)
        # RC centre deadband.
        db = self.cfg.deadband
        if db > 0.0:
            self.vel_command_b[self.vel_command_b.abs() < db] = 0.0


@dataclass(kw_only=True)
class RaceVelocityCommandCfg(XTerraVelocityCommandCfg):
    p_launch: float = 0.20
    p_dv: float = 0.25
    p_yaw_speed: float = 0.15
    p_omni: float = 0.15
    p_brake: float = 0.05
    launch_hold_s: tuple[float, float] = (0.2, 1.5)
    launch_frac: tuple[float, float] = (0.85, 1.0)
    launch_wz: float = 0.15
    dv_band: float = 1.0
    x_reverse: float = 1.0
    yawspeed_frac: tuple[float, float] = (0.6, 1.0)
    lat_acc_max: float = 3.0
    """Lateral-acceleration budget (m/s^2) of the yaw envelope |wz| <= a/|vx|.
    3.0 is ~0.6 g * mu 0.5: grass-safe; the PS wants comfortable yaw at speed."""
    omni_vx: float = 1.0
    jitter_std: tuple[float, float, float] = (0.03, 0.02, 0.04)
    jitter_tau: float = 0.5
    deadband: float = 0.02

    def build(self, env: "ManagerBasedRlEnv") -> RaceVelocityCommand:
        return RaceVelocityCommand(self, env)


def upgrade_to_race_command(env_cfg, **overrides) -> RaceVelocityCommandCfg:
    """Swap the twist term for RaceVelocityCommandCfg, keeping every field."""
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    if not isinstance(old, RaceVelocityCommandCfg):
        new = RaceVelocityCommandCfg(
            **{f.name: getattr(old, f.name) for f in _dc.fields(old)}
        )
        env_cfg.commands["twist"] = new
    new = env_cfg.commands["twist"]
    for k, v in overrides.items():
        setattr(new, k, v)
    return new


# ----------------------------------------------------------------------------
# Driver intent (piecewise-constant view of the twist command)
# ----------------------------------------------------------------------------
class RaceIntentCommand(CommandTerm):
    """Read-only view of ``RaceVelocityCommand.intent`` (no tremor/deadband)."""

    cfg: "RaceIntentCommandCfg"

    def __init__(self, cfg: "RaceIntentCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self._src = None
        self._zeros = torch.zeros(self.num_envs, 3, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        if self._src is None:
            self._src = self._env.command_manager.get_term(self.cfg.source)
        return getattr(self._src, "intent", self._src.command)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pass

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        pass


@dataclass(kw_only=True)
class RaceIntentCommandCfg(CommandTermCfg):
    source: str = "twist"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: "ManagerBasedRlEnv") -> RaceIntentCommand:
        return RaceIntentCommand(self, env)


# ----------------------------------------------------------------------------
# Feasible reference
# ----------------------------------------------------------------------------
class RaceRefCommand(CommandTerm):
    """Rate-limited copy of the stick command. Rewards track THIS.

    Accelerating (|cmd| growing, same sign) uses ``acc``; everything else
    (braking, reversing, releasing) uses ``dec``. Also keeps the high-band
    tracking statistics the speed gate reads.
    """

    cfg: "RaceRefCommandCfg"

    def __init__(self, cfg: "RaceRefCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.entity_name]
        self.ref = torch.zeros(self.num_envs, 3, device=self.device)
        self._acc = torch.tensor(cfg.acc, device=self.device)
        self._dec = torch.tensor(cfg.dec, device=self.device)
        for k in ("hs_err", "hs_mag", "hs_cnt", "hs_vx", "hs_wz_err", "hs_wz_mag", "hs_wz_got",
                  "ref_abs_err_x", "ref_abs_err_wz"):
            self.metrics[k] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.ref

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # Only on reset (resampling_time_range is huge): robots spawn at rest.
        self.ref[env_ids] = 0.0

    def _update_command(self) -> None:
        term = self._env.command_manager.get_term(self.cfg.source)
        src = getattr(term, "intent", term.command)  # intent, not tremor
        dt = self._env.step_dt
        inc = (src.abs() > self.ref.abs()) & (src * self.ref >= 0.0)
        rate = torch.where(inc, self._acc, self._dec) * dt
        self.ref += torch.clamp(src - self.ref, -rate, rate)

    def _update_metrics(self) -> None:
        v = self.robot.data.root_link_lin_vel_b
        w = self.robot.data.root_link_ang_vel_b[:, 2]
        src_term = self._env.command_manager.get_term(self.cfg.source)
        cap = float(src_term.cfg.ranges.lin_vel_x[1])
        err_x = (self.ref[:, 0] - v[:, 0]).abs()
        hi = (self.ref[:, 0].abs() > 0.75 * cap) & (cap > 0.3)
        z = torch.zeros_like(err_x)
        self.metrics["hs_err"] += torch.where(hi, err_x, z)
        self.metrics["hs_mag"] += torch.where(hi, self.ref[:, 0].abs(), z)
        self.metrics["hs_cnt"] += hi.float()
        self.metrics["hs_vx"] += torch.where(hi, v[:, 0], z)
        # steering at speed: yaw-rate tracking while fast AND asked to turn
        turn = hi & (self.ref[:, 2].abs() > 0.15)
        self.metrics["hs_wz_err"] += torch.where(turn, (self.ref[:, 2] - w).abs(), z)
        self.metrics["hs_wz_mag"] += torch.where(turn, self.ref[:, 2].abs(), z)
        # signed share of the asked turn actually delivered (drive.py's yaw_follow)
        self.metrics["hs_wz_got"] += torch.where(turn, w * torch.sign(self.ref[:, 2]), z)
        steps = max(self._env.max_episode_length, 1)
        self.metrics["ref_abs_err_x"] += err_x / steps
        self.metrics["ref_abs_err_wz"] += (self.ref[:, 2] - w).abs() / steps


@dataclass(kw_only=True)
class RaceRefCommandCfg(CommandTermCfg):
    entity_name: str = "robot"
    source: str = "twist"
    acc: tuple[float, float, float] = (3.5, 2.5, 6.0)
    """Accelerating limits (vx m/s^2, vy m/s^2, wz rad/s^2)."""
    dec: tuple[float, float, float] = (5.0, 3.0, 8.0)
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: "ManagerBasedRlEnv") -> RaceRefCommand:
        return RaceRefCommand(self, env)


# ----------------------------------------------------------------------------
# Gated speed curriculum
# ----------------------------------------------------------------------------
def race_speed_gate(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str = "twist",
    ref_name: str = "race_ref",
    x_start: float = 1.0,
    x_max: float = 3.4,
    step: float = 0.1,
    err_promote: float = 0.12,
    err_demote: float = 0.25,
    fall_promote: float = 0.03,
    fall_demote: float = 0.08,
    min_episodes: int = 1500,
    x_floor: float = 0.8,
) -> dict[str, torch.Tensor]:
    """Raise the forward cap only when the fleet is FAST and SAFE.

    rel_err = sum|ref_x - v_x| / sum|ref_x| over high-band steps (|ref|>0.75 cap)
    fall    = terminated (not timed-out) episodes / finished episodes
    Promote when rel_err < err_promote AND fall < fall_promote; demote when
    either crosses its demote bar. Decided every ``min_episodes`` episodes.
    """
    import os

    cmd = env.command_manager.get_term(command_name)
    ref = env.command_manager.get_term(ref_name)
    x_start = float(os.environ.get("RACE_CAP_START", x_start))
    x_max = float(os.environ.get("RACE_CAP_MAX", x_max))
    # Plain python floats only: the repo runner persists every ``_xt_speed*``
    # attribute into the checkpoint and restores 1-D tensors onto the device.
    if getattr(env, "_xt_speed_race_cap", None) is None:
        env._xt_speed_race_cap = float(x_start)
    if getattr(env, "_xt_speed_race_acc", None) is None or torch.is_tensor(
        env._xt_speed_race_acc
    ):
        env._xt_speed_race_acc = [0.0, 0.0, 0.0, 0.0]  # err, mag, done, fell
    acc = env._xt_speed_race_acc
    if env_ids is not None and len(env_ids) > 0 and ref is not None:
        acc[0] += float(ref.metrics["hs_err"][env_ids].sum().item())
        acc[1] += float(ref.metrics["hs_mag"][env_ids].sum().item())
        acc[2] += float(len(env_ids))
        term = getattr(env, "reset_terminated", None)
        if term is not None:
            acc[3] += float(term[env_ids].float().sum().item())
    cap = min(float(env._xt_speed_race_cap), x_max)
    if acc[2] >= min_episodes:
        rel_err = acc[0] / acc[1] if acc[1] > 0 else float("nan")
        fall = acc[3] / max(acc[2], 1.0)
        if acc[1] > 0 and rel_err < err_promote and fall < fall_promote:
            cap = min(cap + step, x_max)
        elif (acc[1] > 0 and rel_err > err_demote) or fall > fall_demote:
            cap = max(cap - step, x_floor)
        env._xt_speed_race_last_err = float(rel_err)
        env._xt_speed_race_last_fall = float(fall)
        env._xt_speed_race_acc = [0.0, 0.0, 0.0, 0.0]
    env._xt_speed_race_cap = float(cap)
    cmd.cfg.ranges.lin_vel_x = (-min(1.0, cap), cap)
    return {
        "race_cap_x": torch.tensor(cap),
        "race_rel_err": torch.tensor(getattr(env, "_xt_speed_race_last_err", float("nan"))),
        "race_fall_rate": torch.tensor(getattr(env, "_xt_speed_race_last_fall", float("nan"))),
    }


# ----------------------------------------------------------------------------
# CaT constraint probe
# ----------------------------------------------------------------------------
CAT_NAMES = ("torque", "jvel", "selfcol", "tilt", "angrate", "jlimit")


# ----------------------------------------------------------------------------
# Overdrive (RACE_OVERDRIVE=1): room for a "rolling trot" above the wheel limit
# ----------------------------------------------------------------------------
WHEEL_LIMIT = 3.44  # 40 rad/s x 0.086 m: where the wheel motors run out of torque


def _cmd_gate(env, lo: float, hi: float, command_name: str = "twist") -> torch.Tensor:
    """0 below forward command lo, 1 above hi, linear in between."""
    cx = env.command_manager.get_command(command_name)[:, 0]
    return ((cx - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0)


def speed_gated(inner, lo: float = 3.2, hi: float = 3.5, scale_hi: float = 0.2):
    """Wrap an existing reward term so its weight fades to ``scale_hi`` when the
    stick asks for more than the wheels can give. Below ``lo`` the term is
    untouched, so normal driving (and COT) is shaped exactly as before.

    Works for function terms and class terms (built as cls(cfg, env), called as
    obj(env, **params)); the params are not changed, so the manager resolves
    SceneEntityCfg exactly as for the original term."""

    class _Gated:
        def __init__(self, cfg, env):
            self.inner = inner(cfg, env) if isinstance(inner, type) else inner

        def reset(self, env_ids=None):
            if hasattr(self.inner, "reset"):
                self.inner.reset(env_ids)

        def __call__(self, env, **params):
            r = self.inner(env, **params)
            g = _cmd_gate(env, lo, hi)
            return r * (1.0 - g * (1.0 - scale_hi))

    _Gated.__name__ = f"speed_gated_{getattr(inner, '__name__', 'term')}"
    return _Gated


def overspeed_bonus(env, start: float = 3.3, span: float = 1.0, lo: float = 3.4, hi: float = 3.6,
                    command_name: str = "twist") -> torch.Tensor:
    """Dense reward for forward speed beyond ``start`` when the stick asks for
    overdrive; 0 otherwise. Capped at ``span`` m/s of excess."""
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    return (vx - start).clamp(0.0, span) * _cmd_gate(env, lo, hi, command_name)


class CatProbe:
    """Reward-slot term that computes the constraint vector c[B, K] >= 0.

    Stores it on ``env._race_cons`` for RacePPO; returns zeros, so it never
    touches the reward. Runs in the reward phase, i.e. on PRE-reset state.
    """

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        p = cfg.params
        self.legs: SceneEntityCfg = p["leg_cfg"]
        self.sensor = p.get("self_collision_sensor", "self_collision")
        self.tilt0 = float(p.get("tilt0", 0.60))
        self.rate0 = float(p.get("rate0", 4.0))
        env._race_cons_names = CAT_NAMES

    def __call__(self, env, leg_cfg, self_collision_sensor="self_collision",
                 tilt0=0.6, rate0=4.0) -> torch.Tensor:
        from mjlab.envs.mdp.rewards import joint_pos_limits

        asset = env.scene["robot"]
        c_tq = xr.torque_reserve(env, u0=0.90, asset_cfg=leg_cfg)
        c_jv = xr.joint_velocity_reserve(env, u0=0.85, asset_cfg=leg_cfg, max_excess=1.0)
        try:
            sensor = env.scene[self_collision_sensor]
            fh = sensor.data.force_history
            if fh is not None:
                c_sc = (torch.norm(fh, dim=-1) > 5.0).any(dim=1).float().sum(dim=-1)
            else:
                c_sc = sensor.data.found.float().sum(dim=-1)
        except KeyError:
            c_sc = torch.zeros(env.num_envs, device=env.device)
        g = asset.data.projected_gravity_b
        tilt = torch.acos(torch.clamp(-g[:, 2], -1.0, 1.0))
        c_tilt = (tilt - tilt0).clamp(min=0.0)
        w = asset.data.root_link_ang_vel_b[:, :2]
        c_rate = (torch.norm(w, dim=1) - rate0).clamp(min=0.0)
        c_jl = joint_pos_limits(env, asset_cfg=leg_cfg)
        cons = torch.stack([c_tq, c_jv, c_sc, c_tilt, c_rate, c_jl], dim=1)
        env._race_cons = torch.nan_to_num(cons, nan=0.0, posinf=10.0)
        return torch.zeros(env.num_envs, device=env.device)


def self_contact_penalty(env, sensor_name: str = "self_collision",
                         force_threshold: float = 5.0) -> torch.Tensor:
    """Substeps (0..history) with any self-contact above force_threshold."""
    sensor = env.scene[sensor_name]
    fh = sensor.data.force_history
    if fh is not None:
        return (torch.norm(fh, dim=-1) > force_threshold).any(dim=1).float().sum(dim=-1)
    return sensor.data.found.float().sum(dim=-1)


# ----------------------------------------------------------------------------
# Disturbances / actuator realism
# ----------------------------------------------------------------------------
class LateralImpulse:
    """PS push: a lateral (robot-y) force for ~0.1 s, every few seconds.

    Mode "step". Force magnitude U(force_range), sign random, applied at the
    base with a body-frame point offset (a push on the trunk side/top makes a
    roll moment too). A small random yaw torque models an off-centre hit.
    """

    def __init__(self, cfg, env: "ManagerBasedRlEnv"):
        p = cfg.params
        self.asset = env.scene[p["asset_cfg"].name]
        self.n = env.num_envs
        self.d = env.device
        self.dt = env.step_dt
        self.cool = p["cooldown_s"]
        self.active = torch.zeros(self.n, dtype=torch.bool, device=self.d)
        self.remain = torch.zeros(self.n, device=self.d)
        self.next = self._cool(self.n)
        self.f_b = torch.zeros(self.n, 3, device=self.d)
        self.tau_b = torch.zeros(self.n, 3, device=self.d)
        off = p.get("body_point_offset", (0.0, 0.0, 0.0))
        self.offset = torch.tensor(off, device=self.d, dtype=torch.float32)

    def _cool(self, k: int) -> torch.Tensor:
        lo, hi = self.cool
        return lo + (hi - lo) * torch.rand(k, device=self.d)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.n, device=self.d)
        self.active[env_ids] = False
        self.remain[env_ids] = 0.0
        self.next[env_ids] = self._cool(len(env_ids))
        self.f_b[env_ids] = 0.0
        self.tau_b[env_ids] = 0.0

    def __call__(self, env, env_ids, force_range, duration_s, cooldown_s,
                 asset_cfg, yaw_torque=10.0, body_point_offset=(0.0, 0.0, 0.0),
                 level_axis=None, snag_prob=0.0, snag_force=(150.0, 400.0),
                 snag_duration_s=(0.03, 0.06), snag_offset=(0.30, 0.18, -0.30), snag_min_vx=1.5,
                 snag_scale_attr=None):
        """snag_prob > 0: when an impulse fires while the robot runs faster than
        snag_min_vx, it is (with that probability) a SNAG instead of a side push:
        a short backward force applied low at a front corner of the trunk, i.e.
        the pitch-forward + yaw jolt of a front wheel catching an unseen curb at
        speed. Same wrench slot as the side push, so the two never overwrite."""
        del env_ids, cooldown_s, body_point_offset
        body_ids = asset_cfg.body_ids  # resolved by the manager ("base")
        self.remain[self.active] -= self.dt
        self.active &= self.remain > 0.0
        self.next[~self.active] -= self.dt
        trig = (~self.active) & (self.next <= 0.0)
        if trig.any():
            k = int(trig.sum())
            mag = force_range[0] + (force_range[1] - force_range[0]) * torch.rand(k, device=self.d)
            scale = torch.ones(k, device=self.d)
            if level_axis is not None:  # v2: force grows with this env's level
                from .race_v2 import LVL, lvl
                scale = lvl(env)[trig, LVL[level_axis]]
            mag = mag * scale
            sign = torch.where(torch.rand(k, device=self.d) < 0.5, -1.0, 1.0)
            f = torch.zeros(k, 3, device=self.d)
            f[:, 1] = sign * mag
            tau = torch.cross(self.offset.expand(k, 3), f, dim=1)
            tau[:, 2] += (2.0 * torch.rand(k, device=self.d) - 1.0) * yaw_torque
            dur = duration_s[0] + (duration_s[1] - duration_s[0]) * torch.rand(k, device=self.d)
            # race R: snags grow with a global level (env attribute) while the PS side
            # push stays at full strength from the start.
            g_snag = float(getattr(env, snag_scale_attr, 0.0)) if snag_scale_attr else 1.0
            if snag_prob > 0.0 and g_snag > 0.0:
                vx = self.asset.data.root_link_lin_vel_b[trig, 0]
                sn = (torch.rand(k, device=self.d) < snag_prob * min(1.0, 0.25 + g_snag)) & (vx > snag_min_vx)
                if snag_scale_attr:
                    scale = scale * 0.0 + g_snag
                if sn.any():
                    m = int(sn.sum())
                    fs = torch.zeros(m, 3, device=self.d)
                    fs[:, 0] = -(snag_force[0] + (snag_force[1] - snag_force[0])
                                 * torch.rand(m, device=self.d)) * scale[sn]
                    off = torch.tensor(snag_offset, device=self.d, dtype=torch.float32).expand(m, 3).clone()
                    off[:, 1] *= sign[sn]   # left or right front corner
                    f[sn] = fs
                    tau[sn] = torch.cross(off, fs, dim=1)
                    dur[sn] = snag_duration_s[0] + (snag_duration_s[1] - snag_duration_s[0]) * torch.rand(m, device=self.d)
            self.f_b[trig] = f
            self.tau_b[trig] = tau
            self.remain[trig] = dur
            self.active[trig] = True
            self.next[trig] = self._cool(k)
        q = self.asset.data.root_link_quat_w
        f_w = quat_apply(q, self.f_b) * self.active.unsqueeze(1)
        t_w = quat_apply(q, self.tau_b) * self.active.unsqueeze(1)
        if isinstance(body_ids, slice):
            body_ids = self.asset.find_bodies("base")[0]
        nb = len(body_ids)
        self.asset.write_external_wrench_to_sim(
            f_w.unsqueeze(1).expand(-1, nb, -1).contiguous(),
            t_w.unsqueeze(1).expand(-1, nb, -1).contiguous(),
            body_ids=body_ids,
        )


def actuator_wear(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor | None,
    kp_scale: tuple[float, float] = (0.85, 1.15),
    kd_scale: tuple[float, float] = (0.8, 1.2),
    torque_scale: tuple[float, float] = (0.85, 1.0),
    sag_scale: tuple[float, float] = (0.90, 1.0),
    vmax_scale: tuple[float, float] = (0.95, 1.0),
    wheel_kd_scale: tuple[float, float] = (0.7, 1.3),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET,
    level_axis: str | None = None,
) -> None:
    """Per-episode actuator mismatch / wear / battery state.

    One draw per env per episode, shared by all joints of a group (a battery
    sags for every motor at once; a firmware gain error is per model). Writes
    IN PLACE into the fused-group parameter views. Saves the drawn scales on
    ``env._race_wear`` (B, 3): [leg kp, saturation (battery), wheel kd].
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    k = env_ids.numel()
    if k == 0:
        return

    if level_axis is not None:  # v2: deviation from nominal grows with level
        from .race_v2 import LVL, lvl
        s_lv = lvl(env)[env_ids, LVL[level_axis]].unsqueeze(1)
    else:
        s_lv = None

    def u(rng):
        x = rng[0] + (rng[1] - rng[0]) * torch.rand(k, 1, device=env.device)
        return x if s_lv is None else 1.0 + (x - 1.0) * s_lv

    s_kp, s_kd, s_tq, s_sag, s_vm, s_wkd = (
        u(kp_scale), u(kd_scale), u(torque_scale), u(sag_scale), u(vmax_scale), u(wheel_kd_scale)
    )
    if not hasattr(env, "_race_wear"):
        env._race_wear = torch.ones(env.num_envs, 3, device=env.device)
    for act in asset.actuators:
        names = " ".join(getattr(act.cfg, "target_names_expr", ()))
        is_wheel = "wheel" in names
        if getattr(act, "default_stiffness", None) is None:
            continue
        if is_wheel:
            act.damping[env_ids] = act.default_damping[env_ids] * s_wkd
        else:
            act.stiffness[env_ids] = act.default_stiffness[env_ids] * s_kp
            act.damping[env_ids] = act.default_damping[env_ids] * s_kd
        act.force_limit[env_ids] = act.default_force_limit[env_ids] * s_tq
        if getattr(act, "saturation_effort", None) is not None:
            act.saturation_effort[env_ids] = float(act.cfg.saturation_effort) * s_sag
            act.velocity_limit_motor[env_ids] = float(act.cfg.velocity_limit) * s_vm
    env._race_wear[env_ids, 0] = s_kp.squeeze(1)
    env._race_wear[env_ids, 1] = (s_sag * s_vm).squeeze(1)
    env._race_wear[env_ids, 2] = s_wkd.squeeze(1)


# ----------------------------------------------------------------------------
# Terminations
# ----------------------------------------------------------------------------
def tilt_exceeds(env, limit_deg: float = 65.0,
                 asset_cfg: SceneEntityCfg = _DEFAULT_ASSET) -> torch.Tensor:
    """Hardware-cutoff mirror: |pitch| or |roll| beyond limit (PS: 70 deg)."""
    g = env.scene[asset_cfg.name].data.projected_gravity_b
    roll = torch.atan2(g[:, 1], -g[:, 2]).abs()
    pitch = torch.atan2(-g[:, 0], torch.sqrt(g[:, 1] ** 2 + g[:, 2] ** 2)).abs()
    lim = math.radians(limit_deg)
    return (roll > lim) | (pitch > lim)


# ----------------------------------------------------------------------------
# Privileged aux observations (estimator-head targets; never fed to the actor)
# ----------------------------------------------------------------------------
def aux_lin_vel(env, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_link_lin_vel_b / 2.0


def aux_wheel_friction(env, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    gids = asset.indexing.geom_ids[asset_cfg.geom_ids]
    fr = env.sim.model.geom_friction[:, gids, :]  # (B, G, 3)
    mu = fr[..., 0].mean(dim=1, keepdim=True)
    roll = fr[..., 2].mean(dim=1, keepdim=True) * 50.0
    return torch.cat([mu - 0.75, roll], dim=1)


def aux_payload(env, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    bid = asset.indexing.body_ids[asset_cfg.body_ids]
    mass = env.sim.model.body_mass[:, bid].reshape(env.num_envs, -1)[:, :1]
    ipos = env.sim.model.body_ipos[:, bid].reshape(env.num_envs, -1, 3)[:, 0]
    m0 = env.sim.get_default_field("body_mass")[bid].reshape(-1)[:1]
    p0 = env.sim.get_default_field("body_ipos")[bid].reshape(-1, 3)[0]
    return torch.cat([(mass - m0) / 10.0, (ipos - p0) / 0.1], dim=1)


def aux_wear(env) -> torch.Tensor:
    w = getattr(env, "_race_wear", None)
    if w is None:
        return torch.zeros(env.num_envs, 3, device=env.device)
    return w - 1.0


# ----------------------------------------------------------------------------
# Energy / COT shaping
# ----------------------------------------------------------------------------
def positive_mech_power(env, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET) -> torch.Tensor:
    """sum max(0, tau*qdot) over all 16 joints (W). The PS COT numerator."""
    return xr.mechanical_power_pos(env, asset_cfg=asset_cfg)


# ----------------------------------------------------------------------------
# DRACO race (R): steering gradient, skating shaping, robustness curriculum
# ----------------------------------------------------------------------------
def track_ang_vel_z_lin(env, command_name: str = "race_ref", scale: float = 1.0,
                        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET) -> torch.Tensor:
    """clamp(1 - |cmd_wz - w_z| / scale, 0, 1): the yaw counterpart of the repo's
    track_lin_vel_x/y_lin. The repo's yaw term is only the exp kernel with
    std <= 0.25 rad/s, which is ~0 with ~0 slope for a robot that ignores a
    0.5 rad/s request, so PPO never finds steering (measured: the pilot and the
    setters' policy deliver 0-11 % of a commanded turn). This linear term keeps
    a constant slope at any error."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 2]
    err = (cmd - asset.data.root_link_ang_vel_b[:, 2]).abs()
    return torch.clamp(1.0 - err / scale, min=0.0, max=1.0)


WHEEL_BODIES = ("FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel")


class SkateSweep:
    """Part B shaping (overdrive commands only): pay the legs for sweeping the
    wheel hubs BACKWARD relative to the trunk while those wheels touch the
    ground. A grounded wheel then rolls at (v_body - v_sweep), below the wheel
    motor's 40 rad/s limit, while the body goes faster than 3.44 m/s: the
    roller-skating stroke. Signed: dragging a grounded hub forward again costs
    the same, so the only net gain is to recover the leg in the AIR (a stride),
    which is exactly the hybrid rolling-stepping gait that can beat the wheel
    limit. Zero below the overdrive command band."""

    def __init__(self, cfg, env):
        asset = env.scene["robot"]
        self.wheel_ids = [asset.find_bodies(n)[0][0] for n in WHEEL_BODIES]
        self.sensor_name = cfg.params.get("sensor_name", "wheels_ground_contact")

    def __call__(self, env, sensor_name="wheels_ground_contact", lo=3.3, hi=3.6, max_v=1.0,
                 command_name="twist"):
        asset = env.scene["robot"]
        g = _cmd_gate(env, lo, hi, command_name)
        v_w = asset.data.body_link_lin_vel_w[:, self.wheel_ids]            # (B, 4, 3)
        v_r = asset.data.root_link_lin_vel_w.unsqueeze(1)                    # (B, 1, 3)
        q = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, 4, -1)
        from mjlab.utils.lab_api.math import quat_apply_inverse
        rel_b = quat_apply_inverse(q.reshape(-1, 4), (v_w - v_r).reshape(-1, 3)).reshape(-1, 4, 3)
        sweep = (-rel_b[..., 0]).clamp(-max_v, max_v)                       # backward = +
        try:
            found = env.scene[sensor_name].data.found
            contact = (found.reshape(found.shape[0], -1)[:, :4] > 0).float()
        except Exception:
            contact = torch.ones_like(sweep)
        return g * (sweep * contact).sum(dim=1) / 4.0


# ----------------------------------------------------------------------------
# DRACO race C (curb step): contact-triggered lift, edge-hit penalty, overspeed
# ----------------------------------------------------------------------------
def _wheel_forces(env, sensor_name: str) -> torch.Tensor:
    """(B, 4, 3) net wheel-terrain force, world frame (reduce="netforce"), FL FR RL RR."""
    f = env.scene[sensor_name].data.force
    return f.reshape(f.shape[0], -1, 3)[:, :4]


def _edge_hit(f: torch.Tensor, f_min: float, ratio: float) -> torch.Tensor:
    """A wheel is pressed against an EDGE when the horizontal part of its ground
    force is both large and comparable to the vertical part (rolling on a floor
    gives mostly vertical force; striking a curb face gives mostly horizontal)."""
    fxy = f[..., :2].norm(dim=-1)
    return (fxy > f_min) & (fxy > ratio * f[..., 2].abs())


class CurbReflex:
    """Contact-triggered lift reward (idea: CTBC, arXiv 2509.02986 — lifting rewards
    switched on by wheel-obstacle contact, so the robot keeps rolling on flat ground
    and lifts only the leg that hit something). Our version, for a blind quadruped
    on a 10 cm curb (> 8.6 cm wheel radius, cannot be rolled up):

    * trigger: a wheel's ground force is an edge hit (``_edge_hit``) for ``n_confirm``
      consecutive policy steps (filters single-step contact flicker);
    * latch: that leg stays "reflex-on" for ``hold_s`` seconds;
    * reward while latched: the wheel hub's height above the LOWEST hub, scaled to
      [0, 1] at ``lift_full`` metres (terrain-independent; a hub on the curb top or in
      the air counts). Zero otherwise, so flat-ground rolling is not changed.
    """

    def __init__(self, cfg, env):
        asset = env.scene["robot"]
        self.wheel_ids = [asset.find_bodies(n)[0][0] for n in WHEEL_BODIES]
        n, dev = env.num_envs, env.device
        self.streak = torch.zeros(n, 4, device=dev)
        self.latch = torch.zeros(n, 4, device=dev)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.streak.zero_(); self.latch.zero_()
        else:
            self.streak[env_ids] = 0.0; self.latch[env_ids] = 0.0

    def __call__(self, env, sensor_name="wheels_ground_contact", f_min=40.0, ratio=0.8,
                 n_confirm=2, hold_s=0.4, lift_full=0.10):
        asset = env.scene["robot"]
        hit = _edge_hit(_wheel_forces(env, sensor_name), f_min, ratio).float()
        self.streak = (self.streak + 1.0) * hit
        fire = self.streak >= n_confirm
        self.latch = torch.where(fire, torch.full_like(self.latch, hold_s),
                                 (self.latch - env.step_dt).clamp(min=0.0))
        z = asset.data.body_link_pos_w[:, self.wheel_ids, 2]                 # (B, 4)
        lift = ((z - z.min(dim=1, keepdim=True).values) / lift_full).clamp(0.0, 1.0)
        on = (self.latch > 0).float()
        env._race_reflex_on = on.mean()
        return (on * lift).sum(dim=1)


def wheel_edge_hit(env, sensor_name="wheels_ground_contact", f_min=40.0, ratio=0.8,
                   f_scale=150.0) -> torch.Tensor:
    """Penalty: horizontal force of wheels striking edges (legged_gym's feet-stumble,
    for wheels). Pays the policy to meet curbs with a light, lifting wheel."""
    f = _wheel_forces(env, sensor_name)
    hit = _edge_hit(f, f_min, ratio).float()
    return (hit * (f[..., :2].norm(dim=-1) / f_scale).clamp(max=2.0)).sum(dim=1)


def overspeed(env, command_name="race_ref", margin=0.15, min_cmd=0.3,
              asset_cfg: SceneEntityCfg = _DEFAULT_ASSET) -> torch.Tensor:
    """Penalty for going FASTER than the (rate-limited) forward command by more than
    ``margin``. Measured: with 10 kg the race-long policy drove 3.05 m/s at a 2.5 m/s
    stick, so a lower stick could not make it safer. Linear, capped at 1 m/s."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = asset.data.root_link_lin_vel_b[:, 0]
    over = (vx - cmd - margin).clamp(min=0.0, max=1.0)
    return over * (cmd > min_cmd).float()


def race_robust_curriculum(
    env,
    env_ids: torch.Tensor,
    command_name: str = "twist",
    ref_name: str = "race_ref",
    cap: float = 3.4,
    window: int = 2000,
    up_fall: float = 0.05,
    down_fall: float = 0.15,
    step: float = 0.1,
) -> dict[str, torch.Tensor]:
    """DRACO race curriculum. Deliberately simple, so it cannot dead-lock:

    * the forward command range is FIXED at (-1, cap) from iteration 0 (the
      warm-start pilot already holds 3.1 m/s; no speed gate to get stuck);
    * terrain difficulty is the repo's own per-robot ``terrain_levels`` term;
    * ONE global level g in [0, 1] scales the new snag disturbances: every
      ``window`` finished episodes, g += step if the fall rate < up_fall,
      g -= step if > down_fall, else unchanged. It always moves when the
      robots are safe.

    Also reports what the notebook prints live: fall rate, high-speed tracking
    error and measured speed, and the share of a commanded turn delivered at
    speed. State lives under ``_xt_speed_robust`` (saved with checkpoints)."""
    cap = float(cap)
    st = getattr(env, "_xt_speed_robust", None)
    if not isinstance(st, dict) or "g" not in st:
        st = {"g": 0.0, "acc": [0.0] * 8,
              "last": {"fall": float("nan"), "rel_err": float("nan"), "vx_hi": float("nan"),
                       "yaw_follow": float("nan")}}
        env._xt_speed_robust = st
    cmd = env.command_manager.get_term(command_name)
    ref = env.command_manager.get_term(ref_name)
    acc = st["acc"]  # done, fell, hs_err, hs_mag, hs_vx, hs_cnt, wz_got, wz_mag
    if env_ids is not None and len(env_ids) > 0:
        ids = env_ids.to(env.device, dtype=torch.long)
        real = env.episode_length_buf[ids] > 0
        if bool(real.any()):
            ids = ids[real]
            acc[0] += float(ids.numel())
            acc[1] += float(env.reset_terminated[ids].float().sum())
            m = ref.metrics
            acc[2] += float(m["hs_err"][ids].sum()); acc[3] += float(m["hs_mag"][ids].sum())
            acc[4] += float(m["hs_vx"][ids].sum()); acc[5] += float(m["hs_cnt"][ids].sum())
            acc[6] += float(m["hs_wz_got"][ids].sum()); acc[7] += float(m["hs_wz_mag"][ids].sum())
    if acc[0] >= window:
        fall = acc[1] / acc[0]
        st["last"] = {"fall": fall,
                      "rel_err": acc[2] / acc[3] if acc[3] > 0 else float("nan"),
                      "vx_hi": acc[4] / acc[5] if acc[5] > 0 else float("nan"),
                      "yaw_follow": acc[6] / acc[7] if acc[7] > 0 else float("nan")}
        if fall < up_fall:
            st["g"] = min(1.0, st["g"] + step)
        elif fall > down_fall:
            st["g"] = max(0.0, st["g"] - step)
        st["acc"] = [0.0] * 8
    env._race_snag_g = float(st["g"])
    cmd.cfg.ranges.lin_vel_x = (-1.0, cap)
    env._xt_speed_race_cap = float(cap)  # read by export/bench like v1
    last = st["last"]
    return {k: torch.tensor(float(v)) for k, v in {
        "race_cap_x": cap, "race_fall_rate": last["fall"], "race_rel_err": last["rel_err"],
        "race_vx_hi": last["vx_hi"], "race_yaw_follow": last["yaw_follow"], "race_snag_lvl": st["g"],
    }.items()}


# ============================================================================
# RMA4 Skating Stability Rewards & Dynamic Roll-Banking
# ============================================================================

def rma_speed_gate(env, command_name: str = "twist", v_start: float = 2.5, v_end: float = 3.5) -> torch.Tensor:
    """Smooth gating factor [0.0, 1.0] as forward command increases."""
    cmd = env.command_manager.get_command(command_name)
    vx = cmd[:, 0].abs()
    return torch.clamp((vx - v_start) / max(v_end - v_start, 1e-6), 0.0, 1.0)


def lateral_velocity_penalty(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET,
    v_start: float = 2.5,
    v_end: float = 3.5,
) -> torch.Tensor:
    """Penalize lateral velocity error relative to command at high speed."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    err = asset.data.root_link_lin_vel_b[:, 1] - cmd[:, 1]
    gate = rma_speed_gate(env, command_name, v_start, v_end)
    return gate * torch.square(err)


def heading_drift_penalty(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET,
    v_start: float = 2.5,
    v_end: float = 3.5,
) -> torch.Tensor:
    """Penalize yaw angle drift away from straight forward heading."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    straight = (cmd[:, 1].abs() < 0.2) & (cmd[:, 2].abs() < 0.2)
    gate = rma_speed_gate(env, command_name, v_start, v_end)
    return gate * straight.float() * torch.square(torch.sin(asset.data.heading_w))


def slip_excess(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    command_name: str = "twist",
    wheel_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(".*_wheel_joint",)),
    v_start: float = 3.0,
    v_end: float = 3.6,
    deadband: float = 0.35,
) -> torch.Tensor:
    """Penalize excessive wheel spin above a controlled-slip deadband during skating."""
    asset = env.scene[wheel_cfg.name]
    sensor = env.scene[sensor_name]
    force = sensor.data.force
    wheel_ids = [i for i, n in enumerate(asset.joint_names) if n.endswith("_wheel_joint")]
    active = torch.norm(force, dim=-1) > 1.0 if force is not None else torch.ones(
        (env.num_envs, len(wheel_ids)), dtype=torch.bool, device=env.device)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    surf = asset.data.joint_vel[:, wheel_ids] * 0.086
    excess = torch.abs(surf - vx.unsqueeze(1)) - deadband
    excess = torch.clamp(excess, min=0.0)
    gate = rma_speed_gate(env, command_name, v_start, v_end)
    return gate * torch.sum(torch.square(excess) * active.float(), dim=1)


def high_speed_com(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    command_name: str = "twist",
    site_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    v_start: float = 3.0,
    v_end: float = 3.6,
    alpha: float = 0.05,
    safety_margin: float = 0.02,
) -> torch.Tensor:
    """Penalize CoM drifting near or outside the dynamic support polygon."""
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
    pen = xr.com_outside_support_polygon(
        env, sensor_name, site_cfg, alpha=alpha, safety_margin=safety_margin, min_contacts=3
    )
    gate = rma_speed_gate(env, command_name, v_start, v_end)
    return gate * pen


def phase_contact(
    env: "ManagerBasedRlEnv",
    sensor_name: str = "wheels_ground_contact",
    command_name: str = "twist",
    v_start: float = 3.0,
    v_end: float = 3.6,
    duty: float = 0.50,
) -> torch.Tensor:
    """Reward ground contact matching the CPG diagonal stance cycle."""
    cmd = env.command_manager.get_command(command_name)
    vx = cmd[:, 0]
    gate = rma_speed_gate(env, command_name, v_start, v_end)
    f = torch.clamp(1.5 + 0.4 * (vx - 3.0), 1.5, 4.0)
    t = env.episode_length_buf.to(vx.dtype) * float(env.step_dt)
    base = 2.0 * math.pi * f * t
    sensor = env.scene[sensor_name]
    force = sensor.data.force
    if force is None:
        return torch.zeros(env.num_envs, device=env.device)
    contact = torch.norm(force, dim=-1) > 1.0
    offsets = torch.tensor([0.0, math.pi, math.pi, 0.0], device=env.device)
    phase = (base.unsqueeze(1) + offsets.unsqueeze(0)) % (2.0 * math.pi)
    u = phase / (2.0 * math.pi)
    desired = ((u >= 0.5) & (u < 0.5 + duty)).float()
    out = torch.mean(1.0 - torch.abs(contact.float() - desired), dim=1)
    return gate * out


def dynamic_roll_banking(
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET,
    v_min: float = 1.5,
    wz_min: float = 0.15,
) -> torch.Tensor:
    """Motorcycle roll-banking reward: lean inward by phi_bank = atan(vx * wz / g)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    wz = cmd[:, 2]
    ay = vx * wz
    phi_target = torch.atan(ay / 9.81)
    roll_meas = torch.asin(torch.clamp(asset.data.projected_gravity_b[:, 1], -1.0, 1.0))
    active = (vx.abs() >= v_min) & (wz.abs() >= wz_min)
    roll_err = torch.abs(roll_meas - phi_target)
    return active.float() * torch.exp(-torch.square(roll_err) / 0.05)

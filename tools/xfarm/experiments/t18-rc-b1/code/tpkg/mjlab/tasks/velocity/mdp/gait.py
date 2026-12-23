"""CPG integration for mjlab: command term, action term, rewards, curriculum.

The CPG is a command term so its state is per-env, reset with the episode and
advanced once per policy tick. Policy output is a residual on top of the CPG
feed-forward (Policies Modulating Trajectory Generators, Iscen et al. 2018).
"""
from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions.actions import (
    JointPositionAction,
    JointPositionActionCfg,
    JointVelocityAction,
    JointVelocityActionCfg,
)
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from tpkg.mjlab.gait import cpg
import os as _os
_FREE_SWING = _os.environ.get("DARK_CLIMB_FREE_SWING", "0") == "1"   # C2; default off

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

WHEEL_R = cpg.WHEEL_RADIUS


class CpgCommand(CommandTerm):
    cfg: "CpgCommandCfg"

    def __init__(self, cfg: "CpgCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.robot = env.scene["robot"]
        self.wheel_ids = (
            self.robot.find_joints(("FL_wheel_joint", "FR_wheel_joint", "RL_wheel_joint", "RR_wheel_joint"), preserve_order=True)[0]
            if cfg.wheel_lead > 0.0 else None
        )
        self.theta = torch.zeros(n, 4, device=dev)
        self.r = torch.zeros(n, device=dev)
        self.dr = torch.zeros(n, device=dev)
        self.v_ref = torch.zeros(n, device=dev)
        self.lat_ref = torch.zeros(n, device=dev)       # sideways reference (cpg.LAT_STEP; stays 0 when off)
        self.on_lat = torch.zeros(n, device=dev)
        self.hip_off = torch.zeros(n, 4, device=dev)
        self.latch = torch.zeros(n, device=dev)
        self.gate = torch.ones(n, device=dev)
        self.psi = torch.zeros(n, device=dev)
        self.psi_i = torch.zeros(n, device=dev)
        self.wz_added = torch.zeros(n, device=dev)
        self.offsets = torch.zeros(n, 4, 2, device=dev)
        self.wheel_ff = torch.zeros(n, 4, device=dev)
        self.contact_des = torch.ones(n, 4, device=dev)
        self.swing_height = torch.zeros(n, 4, device=dev)
        self._obs = torch.zeros(n, 10, device=dev)
        self.metrics["contact_match"] = torch.zeros(n, device=dev)
        self.metrics["gait_on"] = torch.zeros(n, device=dev)
        self.metrics["gallop_blend"] = torch.zeros(n, device=dev)
        self._refresh()

    @property
    def command(self) -> torch.Tensor:
        return self._obs

    def _refresh(self) -> None:
        c = self.cfg
        _, beta, _, _, on = cpg.schedule(self.v_ref, c.freq_scale, b_max=c.b_max)
        self.gate = cpg.launch_gate(self.latch, self.v_ref, c.v_release)
        on = on * self.gate
        if cpg.LAT_STEP > 0.0:
            on = torch.max(on, self.on_lat)
            self.hip_off = cpg.hip_offsets(self.theta, self.r, self.v_ref, self.lat_ref, c.freq_scale, cpg.LAT_STEP * cpg.LAT_SIGN, b_max=c.b_max)
        self.offsets = cpg.leg_offsets(self.theta, self.r, self.v_ref, c.clearance,
                                       c.press, c.freq_scale, c.zdrop, c.stroke, b_max=c.b_max)
        self.contact_des = cpg.contact_schedule(self.theta, beta, on)
        self.wheel_ff = cpg.wheel_targets(self.theta, self.v_ref, c.wheel_kd, c.tau_stance,
                                          c.freq_scale, self.gate, c.tau_launch_f, c.tau_launch_r,
                                          c.wheel_law, b_max=c.b_max)
        phi = self.theta / (2.0 * math.pi)
        b = beta.unsqueeze(1)
        s = ((phi - b) / (1.0 - b)).clamp(0.0, 1.0)
        self.swing_height = c.clearance * torch.sin(math.pi * s) * (phi >= b) * on.unsqueeze(1)
        self._obs = cpg.gait_obs(self.theta, self.v_ref, c.freq_scale, self.gate,
                                 self.on_lat if cpg.LAT_STEP > 0.0 else None, b_max=c.b_max)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        self.v_ref[env_ids] = 0.0
        self.lat_ref[env_ids] = 0.0
        self.on_lat[env_ids] = 0.0
        self.latch[env_ids] = 0.0
        self.psi[env_ids] = 0.0
        self.psi_i[env_ids] = 0.0
        self.wz_added[env_ids] = 0.0
        self.r[env_ids] = 0.0
        self.dr[env_ids] = 0.0
        psi = cpg.phase_bias(torch.zeros(n, device=self.device), self.cfg.delta, self.cfg.rotary)
        start = torch.rand(n, 1, device=self.device)
        self.theta[env_ids] = torch.remainder((psi + start) * 2.0 * math.pi, 2.0 * math.pi)

    def _update_command(self) -> None:
        c = self.cfg
        cmd = self._env.command_manager.get_command(c.twist_name)[:, 0]
        if c.yaw_k > 0.0:
            tw = self._env.command_manager.get_term(c.twist_name).vel_command_b
            raw = tw[:, 2] - self.wz_added
            w, g = self.robot.data.root_link_ang_vel_b, self.robot.data.projected_gravity_b
            rate = cpg.heading_rate(w[:, 1], w[:, 2], g[:, 1], g[:, 2])
            self.psi, self.psi_i, wz = cpg.yaw_hold(self.psi, self.psi_i, rate, raw, self.v_ref,
                                                    self._env.step_dt, c.yaw_k, c.yaw_i)
            tw[:, 2] = wz
            self.wz_added = wz - raw
        on_lat = None
        if cpg.LAT_STEP > 0.0:
            vy = self._env.command_manager.get_command(c.twist_name)[:, 1]
            self.lat_ref = cpg.lat_update(self.lat_ref, vy, self._env.step_dt, c.accel)
            self.on_lat = cpg.lat_on(self.lat_ref, cpg.LAT_STEP)
            on_lat = self.on_lat
        v_wheel = (
            self.robot.data.joint_vel[:, self.wheel_ids].mean(dim=1) * WHEEL_R
            if c.wheel_lead > 0.0 and self.wheel_ids is not None else None
        )
        self.theta, self.r, self.dr, self.v_ref, self.latch = cpg.advance(
            self.theta, self.r, self.dr, self.v_ref, cmd, self._env.step_dt, c.delta,
            c.coupling, c.accel, c.freq_scale, self.latch, c.accel_launch, c.v_release, c.rotary,
            on_lat=on_lat, b_max=c.b_max, v_wheel=v_wheel, wheel_lead=c.wheel_lead)
        self._refresh()

    def _update_metrics(self) -> None:
        sensor = self._env.scene[self.cfg.sensor_name]
        contact = torch.norm(sensor.data.force, dim=-1) > 5.0
        want = self.contact_des > 0.5
        _, _, g, _, on = cpg.schedule(self.v_ref, self.cfg.freq_scale, b_max=self.cfg.b_max)
        match = (contact == want).float().mean(dim=1)
        active = on > 0.5
        m = self.metrics["contact_match"]
        self.metrics["contact_match"] = torch.where(active, m + 0.02 * (match - m), m)
        self.metrics["gait_on"] += 0.02 * (on - self.metrics["gait_on"])
        self.metrics["gallop_blend"] += 0.02 * (g - self.metrics["gallop_blend"])


@dataclass(kw_only=True)
class CpgCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # only at reset
    twist_name: str = "twist"
    sensor_name: str = "wheels_ground_contact"
    delta: float = 0.08       # hind lag behind diagonal fore leg, cycles
    coupling: float = 10.0    # w, AllGaits
    accel: float = 2.5        # speed-reference ramp, m/s^2
    clearance: float = 0.06   # swing lift, m
    press: float = 0.01       # stance press, m
    freq_scale: float = 1.0
    zdrop: float = 0.0        # running stance lowered by this much, m (scaled by the gait amplitude)
    stroke: float = 1.0       # leg sweep: multiplier on the half stroke of the foot path
    wheel_kd: float = 0.5    # wheel damping gain, N.m.s/rad (WHEEL_DAMPING, deploy.yaml)
    tau_stance: float = 3.0   # stance torque pulse, N.m: losses + rolling + 15 N traction
    wheel_law: float = 1.0    # 0: the network alone sets the wheels while running
    rotary: float = 0.0       # gallop footfall: 0 transverse (horse), 1 rotary (cheetah)
    yaw_k: float = 0.0        # heading outer loop gain, 1/s; 0 off
    yaw_i: float = 0.0        # heading integral gain, 1/s^2; k^2/4 is critically damped
    hip_adduct: float = 0.0   # hip target limit toward the midline, rad; 0 off
    hip_abduct: float = 0.5   # away from the midline, rad
    accel_launch: float = 0.0  # launch-mode speed ramp, m/s^2; 0 disables launch mode
    v_release: float = 2.5    # speed reference where the gait starts to take over, m/s
    tau_launch_f: float = 3.7  # launch torque lead, front wheel, N.m
    tau_launch_r: float = 6.7  # rear wheel: F_r/F_f = N_r/N_f at a = 7.85, plus I*alpha and losses
    b_max: float = 3.5        # gallop schedule span above 3.0 m/s (3.5 -> 6.5 m/s; 5.0 -> 8.0 m/s)
    wheel_lead: float = 0.0   # launch-band v_ref lead cap over mean wheel rim speed, m/s; 0 off

    def build(self, env: "ManagerBasedRlEnv") -> CpgCommand:
        return CpgCommand(self, env)


class CpgJointPositionAction(JointPositionAction):
    """target = default + scale*raw + CPG offset. Hip takes no feed-forward."""

    cfg: "CpgJointPositionActionCfg"

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        term = self._env.command_manager.get_term(self.cfg.gait_name)
        off = term.offsets[:, self.cfg.leg]
        self._processed_actions[:, 1:3] = self._processed_actions[:, 1:3] + off
        if cpg.LAT_STEP > 0.0:
            self._processed_actions[:, 0] = self._processed_actions[:, 0] + term.hip_off[:, self.cfg.leg]
        if term.cfg.hip_adduct > 0.0:
            lo, hi = cpg.hip_limits(term.cfg.hip_adduct, term.cfg.hip_abduct, self.device)
            self._processed_actions[:, 0] = self._processed_actions[:, 0].clamp(
                float(lo[self.cfg.leg]), float(hi[self.cfg.leg]))


@dataclass(kw_only=True)
class CpgJointPositionActionCfg(JointPositionActionCfg):
    leg: int = 0
    gait_name: str = "gait"

    def build(self, env: "ManagerBasedRlEnv") -> CpgJointPositionAction:
        return CpgJointPositionAction(self, env)


class CpgJointVelocityAction(JointVelocityAction):
    """Wheel target = scale*raw + CPG rolling law, re-clipped to the same +-40 rad/s."""

    cfg: "CpgJointVelocityActionCfg"

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        ff = self._env.command_manager.get_term(self.cfg.gait_name).wheel_ff[:, self.cfg.leg]
        p = self._processed_actions + ff.unsqueeze(1)
        if self._clip is not None:
            p = torch.clamp(p, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
        self._processed_actions = p


@dataclass(kw_only=True)
class CpgJointVelocityActionCfg(JointVelocityActionCfg):
    leg: int = 0
    gait_name: str = "gait"

    def build(self, env: "ManagerBasedRlEnv") -> CpgJointVelocityAction:
        return CpgJointVelocityAction(self, env)


def upgrade_action(old, leg: int):
    kw = {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.init}
    cls = CpgJointVelocityActionCfg if isinstance(old, JointVelocityActionCfg) else CpgJointPositionActionCfg
    return cls(**kw, leg=leg)


def nan_guarded(func, name: str):
    """Obs term wrapper: zero non-finite values and report the term, once per 500 hits.

    A single NaN in any env aborts the whole rsl_rl run, and its error names only
    the group, so this both keeps training alive and identifies the culprit.
    """
    @functools.wraps(func)
    def wrapped(env, *a, **kw):
        v = func(env, *a, **kw)
        bad = ~torch.isfinite(v)
        if bad.any():
            hits = getattr(env, "_nan_hits", {})
            hits[name] = hits.get(name, 0) + 1
            env._nan_hits = hits
            if hits[name] % 500 == 1:
                ids = bad.reshape(bad.shape[0], -1).any(dim=1).nonzero().flatten()[:4].tolist()
                print(f"[nan-guard] term={name} hit#{hits[name]} envs={ids} "
                      f"elems={int(bad.sum())} step={env.common_step_counter}", flush=True)
            v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        return v
    return wrapped


# --- rewards ---------------------------------------------------------------
def _force_term(env, sensor_name: str, sigma: float) -> torch.Tensor:
    f = torch.norm(env.scene[sensor_name].data.force, dim=-1)
    return 1.0 - torch.exp(-(f / sigma) ** 2)


def gait_stance_force(env, sensor_name: str, sigma: float = 60.0, gait_name: str = "gait"):
    """Periodic composition (Siekmann 2021): pay for load while scheduled stance."""
    c = env.command_manager.get_term(gait_name).contact_des
    return (c * _force_term(env, sensor_name, sigma)).mean(dim=1)


def gait_swing_force(env, sensor_name: str, sigma: float = 60.0, gait_name: str = "gait"):
    """Cost of load while scheduled swing. Zero when all legs are scheduled stance."""
    c = env.command_manager.get_term(gait_name).contact_des
    return ((1.0 - c) * _force_term(env, sensor_name, sigma)).mean(dim=1)


def gait_phase_lock(env, sensor_name: str, sigma: float = 60.0, tau: float = 0.1, gait_name: str = "gait"):
    """Soft-min over legs of schedule agreement A_i = C_i F_i + (1 - C_i)(1 - F_i), in [0, 1].

    gait_stance_force and gait_swing_force average over legs, so one leg can leave its
    schedule at a quarter of the cost. Measured on rotary r2 at 7 m/s (2 kHz, CPG phase
    read from the policy): FL was never loaded in its stance window and carried all its
    load in swing, A = .56 against .79-.86 for the other legs. The soft-min
    -tau log(mean_i exp(-A_i / tau)) lies between min_i A_i and min_i A_i + tau log 4,
    so the term is set by the worst leg and no leg can be traded away.
    """
    c = env.command_manager.get_term(gait_name).contact_des
    f = _force_term(env, sensor_name, sigma)
    a = c * f + (1.0 - c) * (1.0 - f)
    return -tau * (torch.logsumexp(-a / tau, dim=1) - math.log(a.shape[1]))


def gait_swing_clearance(env, std: float = 0.03, gait_name: str = "gait"):
    """Track the CPG swing arc: exp(-(z_wheel_bottom - z_des)^2 / std^2) during swing."""
    term = env.command_manager.get_term(gait_name)
    asset = env.scene["robot"]
    ids = getattr(env, "_gait_axle_ids", None)
    if ids is None:
        ids = asset.find_sites(("FL_axle", "FR_axle", "RL_axle", "RR_axle"), preserve_order=True)[0]
        env._gait_axle_ids = ids
    z = asset.data.site_pos_w[:, ids, 2] - env.scene.env_origins[:, 2].unsqueeze(1) - WHEEL_R
    err = z - term.swing_height
    if _FREE_SWING:                       # C2: on tall-riser tiles, lifting above the reference is not penalised
        tw = env.command_manager.get_term("twist")
        climb = getattr(tw, "is_climb_env", None)
        if climb is not None:
            err = torch.where(climb.unsqueeze(1), err.clamp(max=0.0), err)
    return ((1.0 - term.contact_des) * torch.exp(-(err / std) ** 2)).mean(dim=1)


def wheel_rolling_slip(env, sensor_name: str, max_slip: float = 2.0):
    """|v_hub_forward - omega R| on loaded wheels: traction wasted as sliding."""
    asset = env.scene["robot"]
    ids = getattr(env, "_gait_axle_ids", None)
    if ids is None:
        ids = asset.find_sites(("FL_axle", "FR_axle", "RL_axle", "RR_axle"), preserve_order=True)[0]
        env._gait_axle_ids = ids
    jid = getattr(env, "_gait_wheel_jids", None)
    if jid is None:
        jid = asset.find_joints(("FL_wheel_joint", "FR_wheel_joint", "RL_wheel_joint",
                                 "RR_wheel_joint"), preserve_order=True)[0]
        env._gait_wheel_jids = jid
    q = asset.data.root_link_quat_w
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx, fy = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)
    v = asset.data.site_lin_vel_w[:, ids]
    v_fwd = v[..., 0] * fx.unsqueeze(1) + v[..., 1] * fy.unsqueeze(1)
    slip = (v_fwd - asset.data.joint_vel[:, jid] * WHEEL_R).abs().clamp(max=max_slip)
    loaded = (torch.norm(env.scene[sensor_name].data.force, dim=-1) > 5.0).float()
    return (slip * loaded).mean(dim=1)


def wheel_friction_cone(env, sensor_name: str, mu: float = 0.35, f_min: float = 20.0):
    """Sideways grip used beyond the friction cone: relu(|F_lat| / F_z - mu) on loaded wheels.

    Flat ground: the netforce is in the world frame, so F_z is the normal load and the
    sideways part is the force perpendicular to the heading. A wheel past the cone slides.
    """
    asset = env.scene["robot"]
    f = env.scene[sensor_name].data.force
    q = asset.data.root_link_quat_w
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx, fy = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)
    lat = (-f[..., 0] * fy.unsqueeze(1) + f[..., 1] * fx.unsqueeze(1)).abs()
    fz = f[..., 2].clamp(min=0.0)
    loaded = (fz > f_min).float()
    return ((lat / fz.clamp(min=f_min) - mu).clamp(min=0.0, max=2.0) * loaded).mean(dim=1)


def hip_stance_hold(env, gait_name: str = "gait"):
    """Hip side-swing held at its default while the leg is scheduled stance; free in swing."""
    asset = env.scene["robot"]
    jid = getattr(env, "_gait_hip_jids", None)
    if jid is None:
        jid = asset.find_joints(("FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"),
                                preserve_order=True)[0]
        env._gait_hip_jids = jid
    dev = (asset.data.joint_pos[:, jid] - asset.data.default_joint_pos[:, jid]).abs()
    c = env.command_manager.get_term(gait_name).contact_des
    return (c * dev).mean(dim=1)


# --- curriculum ------------------------------------------------------------
def speed_from_gait_tracking(
    env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str, x_start: float,
    x_max: float, err_up: float = 0.20, err_down: float = 0.40, match_up: float = 0.70,
    step_up: float = 0.10, step_down: float = 0.05, gait_name: str = "gait",
    x_reverse: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Raise the forward cap only when the fleet tracks it AND keeps the gait.

    Fixes the deadlock in `speed_from_terrain_level`, where a 0.5 m/s cap could
    never earn the 12 m promotion the cap itself depended on. Uses the pooled
    relative error at the top of the command band, exactly what the at-cap lane
    measures, and refuses promotion to a wheels-only policy via contact_match.
    """
    term = env.command_manager.get_term(command_name)
    gait = env.command_manager.get_term(gait_name)
    cap = getattr(env, "_gait_cap", None)
    if cap is None:
        cap = float(x_start)
        env._gait_last_cap_step = 0
    if len(env_ids) > 0:
        err = term.metrics["band_x_err"][env_ids].sum()
        mag = term.metrics["band_x_mag"][env_ids].sum()
        st = env.common_step_counter
        if mag > 0.0 and st - env._gait_last_cap_step >= 500:
            rel = float(err / mag)
            match = float(gait.metrics["contact_match"][env_ids].mean())
            env._gait_rel = rel
            env._gait_match = match
            if rel < err_up and (match > match_up or cap < 1.0):
                cap = min(cap + step_up, x_max)
                env._gait_last_cap_step = st
            elif rel > err_down:
                cap = max(cap - step_down, x_start)
                env._gait_last_cap_step = st
    env._gait_cap = cap
    term.cfg.ranges.lin_vel_x = (-x_reverse, cap)
    dev = env.device
    return {
        "speed_cap_x": torch.tensor(cap, device=dev),
        "rel_err": torch.tensor(getattr(env, "_gait_rel", 0.0), device=dev),
        "contact_match": torch.tensor(getattr(env, "_gait_match", 0.0), device=dev),
    }

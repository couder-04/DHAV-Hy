"""xfarm 3.0: the section-7 items the starter task cannot model, made real.

xfarm 0.3 / 2.0 listed 11 section-7 items as ``unsupported`` (a warning, never trained).
This layer applies them with the ranges of ``randomisation.resolved`` (so
``domain_rand.section7_overrides`` still decides every range), using event terms that
were trained and checked in the team's sim-to-real recipe:

  voltage_scale, kt_scale   DC-motor envelope per episode: tau_sat = sat0 k_tau k_V,
                            tau_cap = cap0 k_tau, v_nl = v_nl0 k_V (k_V one per robot = battery)
  kp_scale, kd_scale        leg PD gains (position groups only)
  wheel_vel_gain_scale      wheel velocity-loop gain (kd of the wheel group)
  wheel_radius_rel          wheel cylinder radius x (1 + rel)
  cmd_delay_legs_ms / _wheels_ms   actuator delay in physics substeps, re-drawn per policy step
  obs_delay_ms              actor observation delay (policy steps) on gyro, gravity, q, dq
  imu_bias                  per-episode additive bias on gyro and gravity
  rolling_resistance        condim-6 wheel contacts + rolling (Crr x wheel radius) and
                            torsional friction (this is also what the real eval XML uses)
  power_cap                 optional penalty above a pack power limit (off unless a value is set)

Training stress (opt-in, ``realism.payload: true``): payload -1 .. +12 kg on the trunk with
COM +-7 cm xy / -3 .. +14 cm z, the suite's stress range (section 7 keeps it evaluation-only).
"""

from __future__ import annotations

import dataclasses
import math
import re
from typing import Any

WHEEL_RADIUS_M = 0.086
WHEEL_GEOMS = r".*_wheel_collision"
LEG_JOINT_RE = r".*_(hip|thigh|calf)_joint"
WHEEL_JOINT_RE = r".*_wheel_joint"
OBS_DELAY_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
TORSION_M = (0.005, 0.03)
DELAY_HOLD = 0.75
TRUNK_KG = 7.312
PAYLOAD_KG = (-1.0, 12.0)
COM_XY_M = 0.07
COM_Z_M = (-0.03, 0.14)
HANDLED = ("voltage_scale", "kt_scale", "kp_scale", "kd_scale", "wheel_vel_gain_scale", "wheel_radius_rel",
           "cmd_delay_legs_ms", "cmd_delay_wheels_ms", "obs_delay_ms", "imu_bias", "rolling_resistance",
           "power_cap")


# ----------------------------------------------------------------------------- event terms
def _env_ids(env, env_ids):
    import torch
    return torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device).long()


def _uniform(lo_hi, shape, device):
    import torch
    lo, hi = lo_hi
    return torch.rand(shape, device=device) * (hi - lo) + lo


def _actuators(env, pattern, fields):
    acts = []
    for act in env.scene["robot"].actuators:
        if not all(getattr(act, f, None) is not None for f in fields):
            continue
        if pattern is not None and not all(re.fullmatch(pattern, n) for n in act.target_names):
            continue
        acts.append(act)
    return acts


class motor_envelope:
    """Per-episode DC-motor envelope (in-place writes: fused actuator tensors are views)."""
    FIELDS = ("saturation_effort", "velocity_limit_motor", "force_limit")

    def __init__(self, cfg, env):
        self.acts = _actuators(env, None, self.FIELDS)
        if not self.acts:
            raise ValueError("motor_envelope: no DC-motor actuator groups")
        self.nom = [{f: getattr(a, f).clone() for f in self.FIELDS} for a in self.acts]

    def __call__(self, env, env_ids, strength_range=(0.9, 1.1), voltage_range=(0.85, 1.05)):
        ids = _env_ids(env, env_ids)
        k_v = _uniform(voltage_range, (len(ids), 1), env.device)
        for act, nom in zip(self.acts, self.nom):
            k_tau = _uniform(strength_range, (len(ids), len(act.target_names)), env.device)
            act.saturation_effort[ids] = nom["saturation_effort"][ids] * k_tau * k_v
            act.force_limit[ids] = nom["force_limit"][ids] * k_tau
            act.velocity_limit_motor[ids] = nom["velocity_limit_motor"][ids] * k_v


class pd_gains:
    """kp / kd scaling on the actuator groups whose joints all match ``joint_pattern``."""

    def __init__(self, cfg, env):
        pat = cfg.params.get("joint_pattern", LEG_JOINT_RE)
        self.acts = _actuators(env, pat, ("default_stiffness", "default_damping"))
        if not self.acts:
            raise ValueError(f"pd_gains: no PD group matching {pat!r}")

    def __call__(self, env, env_ids, kp_range=(1.0, 1.0), kd_range=(1.0, 1.0), joint_pattern=LEG_JOINT_RE):
        ids = _env_ids(env, env_ids)
        for act in self.acts:
            shape = (len(ids), len(act.target_names))
            act.set_gains(ids, kp=act.default_stiffness[ids] * _uniform(kp_range, shape, env.device),
                          kd=act.default_damping[ids] * _uniform(kd_range, shape, env.device))


def power_over_cap(env, cap_w: float):
    data = env.scene["robot"].data
    return ((data.qfrc_actuator * data.joint_vel).abs().sum(-1) - cap_w).clamp(min=0.0) / cap_w


# ----------------------------------------------------------------------------- apply
def _rng(r: dict, key: str):
    v = r.get(key)
    return None if v is None else tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else v


def apply_realism(env_cfg: Any, exp: dict, r: dict) -> tuple[list[str], dict]:
    """Apply the HANDLED section-7 items with ranges ``r`` (randomisation.resolved)."""
    cfg_r = exp.get("realism", True)
    if cfg_r is False:
        return [], {"realism": "disabled"}
    cfg_r = cfg_r if isinstance(cfg_r, dict) else {}
    try:
        from mjlab.envs.mdp import dr
        from mjlab.managers.event_manager import EventTermCfg
        from mjlab.managers.reward_manager import RewardTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        from mjlab.utils.noise import UniformNoiseCfg
        from mjlab.utils.noise.noise_cfg import NoiseModelWithAdditiveBiasCfg
    except Exception as e:  # noqa: BLE001
        return [f"realism: mjlab unavailable ({type(e).__name__}); section-7 extras not applied"], {}
    warn, rep = [], {}
    ev, robot = env_cfg.events, env_cfg.scene.entities["robot"]
    kt, volt = _rng(r, "kt_scale"), _rng(r, "voltage_scale")
    if kt or volt:
        ev["xf_motor_envelope"] = EventTermCfg(func=motor_envelope, mode="reset", params={
            "strength_range": kt or (1.0, 1.0), "voltage_range": volt or (1.0, 1.0)})
        rep["kt_scale"] = rep["voltage_scale"] = "applied"
    kp, kd = _rng(r, "kp_scale"), _rng(r, "kd_scale")
    if kp or kd:
        ev["xf_leg_pd"] = EventTermCfg(func=pd_gains, mode="reset", params={
            "kp_range": kp or (1.0, 1.0), "kd_range": kd or (1.0, 1.0), "joint_pattern": LEG_JOINT_RE})
        rep["kp_scale"] = rep["kd_scale"] = "applied"
    wk = _rng(r, "wheel_vel_gain_scale")
    if wk:
        ev["xf_wheel_kd"] = EventTermCfg(func=pd_gains, mode="reset", params={
            "kp_range": (1.0, 1.0), "kd_range": wk, "joint_pattern": WHEEL_JOINT_RE})
        rep["wheel_vel_gain_scale"] = "applied"
    wr = _rng(r, "wheel_radius_rel")
    if wr:
        ev["xf_wheel_radius"] = EventTermCfg(func=dr.geom_size, mode="reset", params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=(WHEEL_GEOMS,)),
            "ranges": (1.0 + wr[0], 1.0 + wr[1]), "operation": "scale", "axes": [0]})
        rep["wheel_radius_rel"] = "applied"
    dl, dw = _rng(r, "cmd_delay_legs_ms"), _rng(r, "cmd_delay_wheels_ms")
    if dl or dw:
        sub_ms = 1000.0 * env_cfg.sim.mujoco.timestep if hasattr(env_cfg, "sim") else 5.0
        art, acts = robot.articulation, []
        for act in art.actuators:
            rng = dw if all("wheel" in e for e in act.target_names_expr) else dl
            if rng:
                act = dataclasses.replace(act, delay_min_lag=int(round(rng[0] / sub_ms)),
                                          delay_max_lag=int(round(rng[1] / sub_ms)),
                                          delay_update_period=env_cfg.decimation, delay_hold_prob=DELAY_HOLD)
            acts.append(act)
        robot = dataclasses.replace(robot, articulation=dataclasses.replace(art, actuators=tuple(acts)))
        rep["cmd_delay_legs_ms"] = rep["cmd_delay_wheels_ms"] = f"applied ({sub_ms:g} ms substeps)"
    od = _rng(r, "obs_delay_ms")
    if od:
        lag = int(round(od[1] / (1000.0 * env_cfg.sim.mujoco.timestep * env_cfg.decimation)))
        for name in OBS_DELAY_TERMS:
            t = env_cfg.observations["actor"].terms.get(name)
            if t is not None:
                t.delay_min_lag, t.delay_max_lag, t.delay_hold_prob = 0, lag, 0.5
        rep["obs_delay_ms"] = f"applied (0..{lag} policy steps)"
    ib = _rng(r, "imu_bias")
    if ib:
        for name in ("base_ang_vel", "projected_gravity"):
            t = env_cfg.observations["actor"].terms.get(name)
            if t is not None:
                t.noise = NoiseModelWithAdditiveBiasCfg(noise_cfg=t.noise,
                                                        bias_noise_cfg=UniformNoiseCfg(n_min=ib[0], n_max=ib[1]))
        rep["imu_bias"] = "applied"
    rr = _rng(r, "rolling_resistance")
    if rr:
        cols, changed = [], False
        for col in robot.collisions:
            if isinstance(col.condim, dict) and any(re.fullmatch(k, "FL_wheel_collision") for k in col.condim):
                col = dataclasses.replace(col, condim={k: (6 if re.fullmatch(k, "FL_wheel_collision") else v)
                                                       for k, v in col.condim.items()})
                changed = True
            cols.append(col)
        if changed:
            robot = dataclasses.replace(robot, collisions=tuple(cols))
            wheels = SceneEntityCfg("robot", geom_names=(WHEEL_GEOMS,))
            for name, axis, rng in (("xf_wheel_torsion", 1, TORSION_M),
                                    ("xf_wheel_rolling", 2, (rr[0] * WHEEL_RADIUS_M, rr[1] * WHEEL_RADIUS_M))):
                ev[name] = EventTermCfg(func=dr.geom_friction, mode="reset", params={
                    "asset_cfg": wheels, "ranges": rng, "operation": "abs", "axes": [axis], "shared_random": True})
            rep["rolling_resistance"] = "applied (condim 6)"
        else:
            warn.append("realism.rolling_resistance: no per-geom condim entry for the wheels; not applied")
    pc = r.get("power_cap")
    if pc:
        env_cfg.rewards["xf_power_cap"] = RewardTermCfg(func=power_over_cap, weight=-1.0, params={"cap_w": float(pc)})
        rep["power_cap"] = "applied"
    if cfg_r.get("payload"):
        bi = ev.get("base_inertia")
        if bi is not None:
            ev["base_inertia"] = dataclasses.replace(bi, params={
                **bi.params, "alpha_range": tuple(0.5 * math.log((TRUNK_KG + kg) / TRUNK_KG) for kg in PAYLOAD_KG),
                "t1_range": (-COM_XY_M, COM_XY_M), "t2_range": (-COM_XY_M, COM_XY_M), "t3_range": COM_Z_M})
            rep["payload"] = "applied (training stress)"
        else:
            warn.append("realism.payload: the task has no base_inertia event; not applied")
    env_cfg.scene.entities["robot"] = robot
    return warn, rep

"""RMA10 = RMA9 + what the official envsuite showed was missing (all knobs via R10_* env vars).

* gait: the CPG prior and the gait rewards only switched on above 3 m/s COMMAND, so everything below was an
  asymmetric limp (RR leg frozen, RR wheel carrying the load). Gate lowered (R10_GAIT_V0/V1), plus explicit
  diagonal-sync / pair-antiphase / wheel-torque-balance rewards.
* heading: integrated yaw-drift penalty on straight commands (the open-loop 'circles' in the dash).
* torque: training margin below the evaluator's 80 % of available torque (R10_TORQ_FRAC) with a real weight.
* terrain: the suite's 10 cm stairs and discrete bumps/obstacles were absent from RMA9 training.
* sensing: constant per-episode gyro bias and gravity bias (benchmark factors gyro_bias / gravity_bias, levels to
  0.04) on top of white noise, and a larger per-episode encoder offset.
"""
from __future__ import annotations
import copy, os
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.terrains import HfDiscreteObstaclesTerrainCfg
from mjlab.utils.noise import noise_cfg as nc
from xterra_loco.mjlab.terrains import BoxStairsArenaTerrainCfg
from xterra_loco.mjlab.tasks.velocity.mdp import rma10_rewards as r10
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma9_env_cfg import dhav1w_rma9_env_cfg


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def dhav1w_rma10_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_rma9_env_cfg(play=play)
    g0, g1 = _f("R10_GAIT_V0", 3.0), _f("R10_GAIT_V1", 3.6)          # gait REWARD gate
    c0, c1 = _f("R10_CPG_V0", 3.0), _f("R10_CPG_V1", 3.6)            # CPG prior gate (changing it caused over-command falls)

    # ---- gait: CPG diagonal trot prior and the existing gait rewards active from g0..g1 m/s instead of 3.0..3.6
    for leg in ("FL", "FR", "RL", "RR"):
        a = cfg.actions.get(f"Pos_{leg}")
        if a is not None and hasattr(a, "v_on"):
            a.v_on, a.v_off = c0, c1
    for name, r in cfg.rewards.items():
        if "v_start" in r.params and "v_end" in r.params:
            r.params = {**r.params, "v_start": g0, "v_end": g1}
    P = {"command_name": "twist", "v_start": g0}
    cfg.rewards["trot_diag_sync"] = RewardTermCfg(func=r10.trot_diag_sync, weight=-_f("R10_SYNC_W", 3.0), params=dict(P))
    cfg.rewards["trot_pair_antiphase"] = RewardTermCfg(func=r10.trot_pair_antiphase, weight=-_f("R10_ANTI_W", 0.02), params=dict(P))
    cfg.rewards["wheel_torque_balance"] = RewardTermCfg(
        func=r10.wheel_torque_balance, weight=-_f("R10_BAL_W", 0.5), params={"command_name": "twist", "v_start": 1.0})

    # ---- exact trot: only the trot pattern may carry leg motion (pronk / rock / roll penalised) and the legs must step
    if _f("R10_PURE_W", 0.0) > 0:
        v0 = _f("R10_TROT_V", 1.5)
        cfg.rewards["trot_mode_purity"] = RewardTermCfg(func=r10.trot_mode_purity, weight=-_f("R10_PURE_W", 0.0), params={"command_name": "twist", "v_start": v0})
        cfg.rewards["trot_amplitude"] = RewardTermCfg(func=r10.trot_amplitude, weight=_f("R10_AMP_W", 0.0), params={"command_name": "twist", "v_start": v0, "cap": _f("R10_AMP_CAP", 0.12)})

    # ---- precise low-speed tracking (max reliable speed / dash depend on <=10 % error from 0.25 m/s)
    if _f("R10_REL_W", 0.0) > 0:
        cfg.rewards["rel_vx_track"] = RewardTermCfg(func=r10.rel_vx_track, weight=-_f("R10_REL_W", 0.0), params={"command_name": "twist"})

    # ---- heading drift
    cfg.rewards["heading_drift"] = RewardTermCfg(func=r10.heading_drift, weight=-_f("R10_HEAD_W", 1.5), params={"command_name": "twist", "k": _f("R10_HEAD_K", 1.0)})

    # ---- torque margin
    cfg.rewards["torque_over_frac"] = RewardTermCfg(
        func=r10.torque_over_frac, weight=-_f("R10_TORQ_W", 0.3), params={"frac": _f("R10_TORQ_FRAC", 0.65)})

    # ---- terrain: stairs + discrete bumps/obstacles (suite: 10 cm stairs, bumps to 10 cm)
    if _f("R10_TERRAIN", 1.0) > 0:
        terr = cfg.scene.terrain
        gen = terr.terrain_generator
        if _f("R10_STAIRS", 0.0) > 0:   # stair climbing is out of scope for now (default off)
            gen.sub_terrains["stairs"] = BoxStairsArenaTerrainCfg(
                proportion=_f("R10_STAIRS", 0.0), step_width=0.6, step_height_range=(0.04, 0.10), platform_width=2.0)
        else:
            gen.sub_terrains.pop("stairs", None)
        gen.sub_terrains["discrete_obstacles"] = HfDiscreteObstaclesTerrainCfg(
            proportion=_f("R10_OBST", 0.10), obstacle_width_range=(0.06, 0.16), obstacle_height_range=(0.04, 0.10),
            num_obstacles=16, horizontal_scale=0.2, platform_width=1.0)
        if "flat" in gen.sub_terrains: gen.sub_terrains["flat"].proportion = 0.20
        if "random_rough" in gen.sub_terrains: gen.sub_terrains["random_rough"].proportion = 0.25
        for k in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
            if k in gen.sub_terrains: gen.sub_terrains[k].proportion = 0.12

    # ---- sensing realism (benchmark: gyro_bias, gravity_bias up to 0.04, encoder offset up to 0.04 rad)
    gb, vb, eb = _f("R10_GYRO_BIAS", 0.04), _f("R10_GRAV_BIAS", 0.04), _f("R10_ENC_BIAS", 0.04)
    if not play:
        for term, b in (("base_ang_vel", gb), ("projected_gravity", vb)):
            t = cfg.observations["actor"].terms.get(term)
            if t is not None and b > 0 and t.noise is not None:
                t.noise = nc.NoiseModelWithAdditiveBiasCfg(
                    noise_cfg=t.noise, bias_noise_cfg=nc.UniformNoiseCfg(n_min=-b, n_max=b, operation="abs"))
        ev = cfg.events.get("encoder_bias")
        if ev is not None and eb > 0:
            ev.params = {**ev.params, "bias_range": (-eb, eb)}

    # ---- remaining modelled dynamics / actuation factors (benchmark: strength mismatch to 0.15, air drag to 2 N/(m/s)^2,
    # cable drag to 10 N, cable tug to 8 N std); trained over the lower three levels of each
    if not play and _f("R10_FULL", 1.0) > 0:
        from mjlab.envs.mdp import dr
        from mjlab.managers.event_manager import EventTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        from xterra_loco.mjlab.tasks.velocity.mdp import rma10_events as e10
        cfg.events["dr_strength_mismatch"] = EventTermCfg(func=dr.pd_gains, mode="startup", params=dict(
            kp_range=(0.88, 1.12), kd_range=(1.0, 1.0), asset_cfg=SceneEntityCfg("robot", joint_names=(".*",))))
        cfg.events["trunk_drag_cable"] = EventTermCfg(func=e10.trunk_drag_cable, mode="step", params=dict(
            drag_max=_f("R10_DRAG", 1.0), cable_max=_f("R10_CABLE", 6.0), tug_max=_f("R10_TUG", 4.0),
            asset_cfg=SceneEntityCfg("robot", body_names=("base",))))
        cfg.events["action_lpf"] = EventTermCfg(func=e10.sample_action_lpf, mode="reset", params=dict(lpf_max=_f("R10_LPF", 0.4)))
        # thermal derating: hot windings cut torque (benchmark: scale 1 -> 0.5 between 80 and 120 C)
        cfg.events["dr_thermal"] = EventTermCfg(func=dr.effort_limits, mode="startup", params=dict(
            effort_limit_range=(_f("R10_THERMAL", 0.6), 1.0), asset_cfg=SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"))))
        # encoder backlash / compliance / quantisation on the actor joint_pos observation
        t = cfg.observations["actor"].terms["joint_pos"]
        base = t.func
        t.func = e10.joint_pos_encoder
        t.params = {**t.params, "base_func": base, "backlash_max": _f("R10_BACKLASH", 0.01), "compliance_max": _f("R10_COMPLIANCE", 0.001), "quant": _f("R10_QUANT", 0.003)}
    return cfg

"""RMA6 full action-term task (new file; old configs untouched)."""
from __future__ import annotations
import copy
from mjlab.envs import ManagerBasedRlEnvCfg
from xterra_loco.mjlab.terrains import BoxStairsArenaTerrainCfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma5_env_cfg import dhav1w_rma5_env_cfg
from rma6.action_term import RMA6ActionCfg


def dhav1w_rma6_action_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_rma5_env_cfg(play=play)
    cfg.actions = {"RMA6": RMA6ActionCfg(entity_name="robot", command_name="twist")}
    cfg.metrics.pop("wheel_command_saturation", None)
    from xterra_loco.mjlab.tasks.velocity.mdp.observations import rma6_phase_gait_obs
    for group in ("actor", "critic"):
        g = cfg.observations.get(group)
        if g is not None and "rma5_phase_gait" in g.terms:
            g.terms["rma5_phase_gait"].func = rma6_phase_gait_obs
    for name in ("action_rate", "smoothness", "wheel_action_rate", "wheel_action_smoothness"):
        term = cfg.rewards.get(name)
        if term is not None:
            term.params = {**term.params, "action_term_names": ("RMA6",)}

    # P3-style DR ranges on the full RMA6 task.
    ev = cfg.events.get("base_inertia")
    if ev is not None:
        ev.params = {**ev.params,
                     "alpha_range": (0.0, 0.485),
                     "t1_range": (-0.07, 0.07),
                     "t2_range": (-0.07, 0.07),
                     "t3_range": (0.0, 0.14)}
    fr = cfg.events.get("foot_friction")
    if fr is not None:
        fr.params["ranges"] = (0.05, 1.60)
    push = cfg.events.get("push_robot")
    if push is not None:
        push.interval_range_s = (3.0, 8.0)
    if hasattr(cfg.commands.get("twist"), "rel_standing_envs"):
        cfg.commands["twist"].rel_standing_envs = 0.15

    # Add a stairs sub-terrain to the RMA4/RMA5 terrain set.
    terrain = cfg.scene.terrain
    if terrain is not None and terrain.terrain_generator is not None:
        gen = copy.deepcopy(terrain.terrain_generator)
        gen.sub_terrains["stairs"] = BoxStairsArenaTerrainCfg(
            proportion=0.12, step_width=0.6,
            step_height_range=(0.06, 0.20), platform_width=2.0)
        if "flat" in gen.sub_terrains:
            gen.sub_terrains["flat"].proportion = 0.20
        if "random_rough" in gen.sub_terrains:
            gen.sub_terrains["random_rough"].proportion = 0.20
        terrain.terrain_generator = gen
    return cfg


def dhav1w_rma6_s2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stage 2: command cap to 6.5 m/s, 80%-torque and straight-line terms."""
    from mjlab.managers import CurriculumTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from xterra_loco.mjlab.tasks.velocity.mdp import rma6_rewards as r6
    from xterra_loco.mjlab.tasks.velocity.mdp.rma6_curriculum import speed_from_perf
    cfg = dhav1w_rma6_action_env_cfg(play=play)
    cfg.curriculum.pop("speed_levels", None)
    cfg.curriculum["speed_levels"] = CurriculumTermCfg(
        func=speed_from_perf,
        params={"command_name": "twist", "x_min": 2.0, "x_max": 6.5})
    for name, kw in (("track_lin_vel_x", {"std_max": 2.2}), ("directional_progress", {"max_progress_rate": 6.5})):
        term = cfg.rewards.get(name)
        if term is not None:
            term.params = {**term.params, **kw}
    cfg.rewards["torque_over_80"] = RewardTermCfg(func=r6.torque_over_80, weight=-0.05, params={})
    cfg.rewards["straight_hold"] = RewardTermCfg(func=r6.straight_hold, weight=-0.5, params={})
    return cfg

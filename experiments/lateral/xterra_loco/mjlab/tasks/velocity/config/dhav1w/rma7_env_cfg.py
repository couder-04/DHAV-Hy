"""RMA7: RMA4 CPG task with a broad command distribution, gated speed curriculum and gate-aware terms."""
from __future__ import annotations
import os
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma4_env_cfg import dhav1w_rma4_env_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import rma6_rewards as r6
from xterra_loco.mjlab.tasks.velocity.mdp.rma6_curriculum import speed_from_perf


def dhav1w_rma7_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_rma4_env_cfg(play=play)
    cfg.curriculum.pop("speed_levels", None)
    cfg.curriculum["speed_levels"] = CurriculumTermCfg(
        func=speed_from_perf,
        params={"command_name": "twist", "x_min": 2.5, "x_max": 6.0, "up": 0.2, "hi": float(os.environ.get("R7_HI", "0.75")),
                "count_falls": os.environ.get("R7_COUNT_FALLS", "0") == "1"})
    twist = cfg.commands["twist"]
    twist.rel_standing_envs = float(os.environ.get("R7_STAND", "0.12"))   # standing / start-from-rest
    twist.rel_lowspeed_envs = 0.20   # MRS needs 0.25..1.5 m/s within 10%
    twist.rel_atcap_envs = 0.30
    cfg.rewards["torque_over_80"] = RewardTermCfg(func=r6.torque_over_80, weight=-float(os.environ.get("R7_TORQUE_W", "0.05")), params={})
    shw = float(os.environ.get("R7_STAND_HIP_W", "0"))
    if shw > 0:  # command-gated hip stance penalty: keeps rear legs from pinching/crossing when standing
        cfg.rewards["stand_hip_pose"] = RewardTermCfg(func=r6.stand_hip_pose, weight=-shw, params={})
    cfg.rewards["straight_hold"] = RewardTermCfg(func=r6.straight_hold, weight=-0.5, params={})
    tw = float(os.environ.get("R7_TERM_W", "0"))
    if tw > 0:  # penalise non-timeout terminations so dying (e.g. leg crossing) is never cheaper than standing
        from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
        cfg.rewards["termination_penalty"] = RewardTermCfg(func=gpr.is_terminated, weight=-tw, params={})
    return cfg

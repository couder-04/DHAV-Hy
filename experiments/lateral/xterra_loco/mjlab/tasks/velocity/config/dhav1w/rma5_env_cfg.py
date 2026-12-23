"""RMA5 76-d observation task built on the RMA4 CPG action prior."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma4_env_cfg import (
    dhav1w_rma4_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.observations import rma5_phase_gait_obs


def dhav1w_rma5_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_rma4_env_cfg(play=play)
    for group in ("actor", "critic"):
        g = cfg.observations.get(group)
        if g is not None:
            g.terms["rma5_phase_gait"] = ObservationTermCfg(
                func=rma5_phase_gait_obs,
                params={"command_name": "twist"},
            )
    return cfg

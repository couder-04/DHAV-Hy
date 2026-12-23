"""RMA8: RMA7 recipe on the rma2_fix_full lineage with rma2's stairs/obstacle terrain restored."""
from __future__ import annotations
import copy
from mjlab.envs import ManagerBasedRlEnvCfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma7_env_cfg import dhav1w_rma7_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma2_env_cfg import dhav1w_rma2_env_cfg


def dhav1w_rma8_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_rma7_env_cfg(play=play)
    ref = dhav1w_rma2_env_cfg(play=play)
    cfg.scene.terrain.terrain_generator = copy.deepcopy(ref.scene.terrain.terrain_generator)
    for attr in ("max_init_terrain_level",):
        if hasattr(ref.scene.terrain, attr):
            setattr(cfg.scene.terrain, attr, getattr(ref.scene.terrain, attr))
    return cfg

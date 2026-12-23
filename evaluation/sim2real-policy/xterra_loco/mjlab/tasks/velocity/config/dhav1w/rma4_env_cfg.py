"""RMA4: diagonal phase clock + CPG leg prior on top of RMA3."""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma3_env_cfg import (
    WHEEL_ROLL_ASPHALT,
    dhav1w_rma3_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.rma4_actions import CPGPositionActionCfg

_LEGS = ("FL", "FR", "RL", "RR")
_PHASE = {"FL": 0.0, "RR": 0.0, "FR": math.pi, "RL": math.pi}


def dhav1w_rma4_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_rma3_env_cfg(mode="reward", play=play)
    for leg in _LEGS:
        name = f"Pos_{leg}"
        old = cfg.actions[name]
        cfg.actions[name] = CPGPositionActionCfg(
            entity_name=old.entity_name,
            actuator_names=old.actuator_names,
            scale=old.scale,
            offset=old.offset,
            preserve_order=old.preserve_order,
            clip=old.clip,
            use_default_offset=old.use_default_offset,
            leg=leg,
            phase_offset=_PHASE[leg],
            f0=1.5,
            kf=0.4,
            f_min=1.5,
            f_max=4.0,
            v0=3.0,
            v_on=3.0,
            v_off=3.6,
            amp_thigh=0.15,
            amp_thigh_k=0.10,
            amp_thigh_max=0.50,
            amp_calf=0.10,
            amp_calf_k=0.08,
            amp_calf_max=0.35,
            calf_lag=0.20,
        )
    return cfg

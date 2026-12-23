"""S4 algorithm arms 4-1 (Aux-PPO heads) and 4-2 (fading anchor), as PPO extra losses (D97)."""

from deep.s4.auxiliary.anchor import AnchorConfig, AnchorLoss, anchor_distance
from deep.s4.auxiliary.heads import AuxiliaryConfig, AuxiliaryHeads, AuxiliaryLoss
from deep.s4.auxiliary.targets import (
    AuxiliaryTarget,
    privileged_field_columns,
    world_value_columns,
)

__all__ = [
    "AnchorConfig",
    "AnchorLoss",
    "AuxiliaryConfig",
    "AuxiliaryHeads",
    "AuxiliaryLoss",
    "AuxiliaryTarget",
    "anchor_distance",
    "privileged_field_columns",
    "world_value_columns",
]

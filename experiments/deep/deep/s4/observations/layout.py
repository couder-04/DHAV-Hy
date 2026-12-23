"""Actor input layout of B0, design E0: S1 frame, S2 belief and S3 contract side by side (M1.5).

Pipeline page s4-st-in: actor input = S1 frame (60) + S2 belief (113, round 3) + S3 outputs
(~37, D42), about 210 numbers, concatenated directly (E0, D74). The order below is frozen by a
test; a change of any size is a new layout, never a silent shift.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from deep.s1.frame_layout import FRAME_SIZE
from deep.s2.belief_vector import S2_BELIEF_SIZE
from deep.s3.limiter.contract import S3_OUTPUT_SIZE

# The S3 -> S4 contract (D42 + mode scores + safe-mode flag): 37 numbers.
S3_CONTRACT_SIZE = S3_OUTPUT_SIZE


@dataclass(frozen=True)
class ActorObservationLayout:
    """Sizes of the three actor input blocks, in input order."""

    frame_size: int = FRAME_SIZE
    belief_size: int = S2_BELIEF_SIZE
    contract_size: int = S3_CONTRACT_SIZE

    @property
    def block_slices(self) -> dict[str, slice]:
        """Return the slice of each block: "s1_frame", "s2_belief", "s3_contract"."""
        belief_start = self.frame_size
        contract_start = belief_start + self.belief_size
        return {
            "s1_frame": slice(0, belief_start),
            "s2_belief": slice(belief_start, contract_start),
            "s3_contract": slice(contract_start, contract_start + self.contract_size),
        }

    @property
    def size(self) -> int:
        """Total actor input size (210 for B0)."""
        return self.frame_size + self.belief_size + self.contract_size


def assemble_actor_observations(
    frame: Tensor, belief: Tensor, contract: Tensor, layout: ActorObservationLayout
) -> Tensor:
    """Concatenate the blocks into float32 (num_envs, layout.size) actor inputs.

    Parameters
    ----------
    frame : Tensor
        float (num_envs, 60) evaluator frame, `deep.s1.frame_layout` order.
    belief : Tensor
        float (num_envs, belief_size) S2 belief, `deep.s2.belief_vector` column order.
    contract : Tensor
        float (num_envs, contract_size) S3 contract in its contract order.
    """
    blocks = (("s1_frame", frame), ("s2_belief", belief), ("s3_contract", contract))
    for name, block in blocks:
        expected = layout.block_slices[name].stop - layout.block_slices[name].start
        if block.shape[-1] != expected:
            raise ValueError(f"{name} has {block.shape[-1]} columns, expected {expected}")
    return torch.cat([block.float() for _, block in blocks], dim=-1)

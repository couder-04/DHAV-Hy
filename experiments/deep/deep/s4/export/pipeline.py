"""The exported policy: evaluator input history -> S2 -> S3 limiter -> actor -> 16 actions."""

import torch
from torch import Tensor, nn

from deep.s1.frame_layout import FRAME_SIZE
from deep.s3.limiter.belief_layout import LimiterBeliefView

# Organisers' deploy.yaml history layouts (their evaluator, read-only reference).
TERM_MAJOR_LAYOUT = "term_major_oldest_first"
STEP_MAJOR_LAYOUT = "step_major_newest_first"
# Widths of the 60-d frame's terms: command, body rate, gravity, joint pos, joint vel,
# last action, pose command (deep.s1.frame_layout.FRAME_SLICES order).
FRAME_TERM_WIDTHS = (3, 3, 3, 16, 16, 16, 3)


def history_frames(
    observation: Tensor, history_ticks: int, is_term_major: bool, term_widths: list[int]
) -> Tensor:
    """Return float32 (batch, history_ticks, 60) frames, oldest first.

    ``observation`` is float32 (batch, history_ticks * 60) as the evaluator
    passes it: step-major newest first, or term-major oldest first (each
    term's ticks oldest to newest, terms in frame order); ``term_widths``
    are the frame's term widths (``FRAME_TERM_WIDTHS``, summing to 60).
    """
    batch_size = observation.shape[0]
    if not is_term_major:
        return observation.reshape(batch_size, history_ticks, -1).flip(1)
    blocks = []
    start = 0
    for width in term_widths:
        stop = start + width * history_ticks
        blocks.append(observation[:, start:stop].reshape(batch_size, history_ticks, width))
        start = stop
    return torch.cat(blocks, dim=2)


class PipelinePolicy(nn.Module):
    """S2 + S3 + actor behind the evaluator's ``policy(obs)`` call (batch 1, stateful).

    State (S2 memory, limiter governor) lives in the parts' buffers. The
    limiter reads the S2 belief vector through ``LimiterBeliefView`` built
    from the S2 network's ``spike_values`` buffer.
    ``reset()`` clears it; with ``is_reset_on_backfilled_history`` the policy
    also resets when every history slot holds the same frame, which is how
    the evaluator primes the history after its own reset.
    """

    def __init__(
        self,
        parts: tuple[nn.Module, nn.Module, nn.Module],
        history_ticks: int,
        history_layout: str,
        *,
        is_reset_on_backfilled_history: bool,
    ) -> None:
        super().__init__()
        if sum(FRAME_TERM_WIDTHS) != FRAME_SIZE:
            raise ValueError("frame term widths must cover the 60-d frame")
        if history_layout not in (TERM_MAJOR_LAYOUT, STEP_MAJOR_LAYOUT):
            raise ValueError(f"unknown history layout {history_layout!r}")
        if is_reset_on_backfilled_history and history_ticks < 2:
            raise ValueError("backfill detection needs at least 2 history ticks")
        self.s2_network, self.limiter, self.actor = parts
        spike_values = getattr(self.s2_network, "spike_values", None)
        if not isinstance(spike_values, Tensor):
            raise ValueError("the S2 network needs a spike_values buffer (two-part head values)")
        self.belief_view = LimiterBeliefView(spike_values)
        self.history_ticks = history_ticks
        self.is_term_major = history_layout == TERM_MAJOR_LAYOUT
        self.is_reset_on_backfilled_history = is_reset_on_backfilled_history
        self.term_widths = list(FRAME_TERM_WIDTHS)

    @torch.jit.export
    def reset(self) -> None:
        """Clear the S2 and limiter state."""
        self.s2_network.reset()
        self.limiter.reset(None)

    def actor_input(self, frames: Tensor) -> Tensor:
        """Return float32 (batch, ACTOR_INPUT_SIZE): newest frame, S2 belief, S3 vector."""
        belief, ensemble_spread = self.s2_network(frames)
        frame = frames[:, -1]
        contract = self.limiter(frame[:, 0:3], self.belief_view(belief), ensemble_spread, frame)
        return torch.cat((frame, belief, contract), dim=1)

    def forward(self, observation: Tensor) -> Tensor:
        """Return float32 (batch, 16) actions for float32 (batch, history_ticks * 60) input."""
        frames = history_frames(
            observation, self.history_ticks, self.is_term_major, self.term_widths
        )
        if self.is_reset_on_backfilled_history and bool((frames == frames[:, :1]).all()):
            self.reset()
        return self.actor(self.actor_input(frames))

"""The exported policy: evaluator input history -> S2 -> S3 limiter -> actor -> 16 actions."""

import torch
from torch import Tensor, nn

from deep.s1.frame_layout import FRAME_SIZE
from deep.s3.limiter.belief_layout import LimiterBeliefView
from deep.s3.limiter.contract import S3_OUTPUT_SIZE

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
    also resets when a new frame fills every history slot, which is how
    the evaluator primes the history after its own reset; with
    ``is_reset_on_first_call`` (D109 Q31) the first call after loading resets
    too (``has_run`` is saved False with the file).
    """

    has_run: Tensor
    previous_frame: Tensor

    def __init__(  # noqa: PLR0913
        self,
        parts: tuple[nn.Module, nn.Module, nn.Module],
        history_ticks: int,
        history_layout: str,
        *,
        is_reset_on_backfilled_history: bool,
        is_reset_on_first_call: bool = False,
        actor_observation_clip: float | None = None,
        is_s3_off: bool = False,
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
        self.is_reset_on_first_call = is_reset_on_first_call
        self.register_buffer("has_run", torch.zeros((), dtype=torch.bool))
        self.register_buffer("previous_frame", spike_values.new_zeros((1, FRAME_SIZE)))
        self.term_widths = list(FRAME_TERM_WIDTHS)
        if actor_observation_clip is not None and actor_observation_clip <= 0.0:
            raise ValueError("actor_observation_clip must be positive")
        # S3 removal arm: must match training (`RobotEnvironmentConfig.is_s3_off`).
        self.is_s3_off: bool = is_s3_off
        self.actor_observation_clip: float = (
            0.0 if actor_observation_clip is None else float(actor_observation_clip)
        )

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
        if self.is_s3_off:
            contract = torch.zeros_like(contract)
        inputs = torch.cat((frame, belief, contract), dim=1)
        if self.actor_observation_clip > 0.0:
            inputs = inputs.clamp(-self.actor_observation_clip, self.actor_observation_clip)
        return inputs

    def forward(self, observation: Tensor) -> Tensor:
        """Return float32 (batch, 16) actions for float32 (batch, history_ticks * 60) input."""
        frames = history_frames(
            observation, self.history_ticks, self.is_term_major, self.term_widths
        )
        first_call = not bool(self.has_run)
        newest_frame = frames[:, -1]
        # A rolling history with at least two slots still contains the preceding frame.
        is_backfilled = (
            self.is_reset_on_backfilled_history
            and (first_call or not torch.equal(newest_frame, self.previous_frame))
            and bool((frames == frames[:, :1]).all())
        )
        if (self.is_reset_on_first_call and first_call) or is_backfilled:
            self.reset()
        if self.is_reset_on_backfilled_history:
            self.previous_frame.copy_(newest_frame.detach())
        self.has_run.fill_(True)
        return self.actor(self.actor_input(frames))


class S3OffPipelinePolicy(nn.Module):
    """S2 + actor policy without any S3 limiter: 37 zero contract inputs (5 Dec decision)."""

    has_run: Tensor
    previous_frame: Tensor

    def __init__(  # noqa: PLR0913
        self,
        parts: tuple[nn.Module, nn.Module],
        history_ticks: int,
        history_layout: str,
        *,
        is_reset_on_backfilled_history: bool,
        is_reset_on_first_call: bool = False,
        actor_observation_clip: float | None = None,
    ) -> None:
        super().__init__()
        if sum(FRAME_TERM_WIDTHS) != FRAME_SIZE:
            raise ValueError("frame term widths must cover the 60-d frame")
        if history_layout not in (TERM_MAJOR_LAYOUT, STEP_MAJOR_LAYOUT):
            raise ValueError(f"unknown history layout {history_layout!r}")
        if is_reset_on_backfilled_history and history_ticks < 2:
            raise ValueError("backfill detection needs at least 2 history ticks")
        if actor_observation_clip is not None and actor_observation_clip <= 0.0:
            raise ValueError("actor_observation_clip must be positive")
        self.s2_network, self.actor = parts
        self.history_ticks = history_ticks
        self.is_term_major = history_layout == TERM_MAJOR_LAYOUT
        self.is_reset_on_backfilled_history = is_reset_on_backfilled_history
        self.is_reset_on_first_call = is_reset_on_first_call
        self.s3_contract_size = S3_OUTPUT_SIZE
        self.term_widths = list(FRAME_TERM_WIDTHS)
        self.actor_observation_clip: float = (
            0.0 if actor_observation_clip is None else float(actor_observation_clip)
        )
        reference = next(
            iter((*self.s2_network.buffers(), *self.s2_network.parameters())),
            torch.zeros((), dtype=torch.float32),
        )
        self.register_buffer("has_run", torch.zeros((), dtype=torch.bool, device=reference.device))
        self.register_buffer(
            "previous_frame",
            torch.zeros((1, FRAME_SIZE), dtype=torch.float32, device=reference.device),
        )

    @torch.jit.export
    def reset(self) -> None:
        """Clear the S2 state."""
        self.s2_network.reset()

    def actor_input(self, frames: Tensor) -> Tensor:
        """Return float32 (batch, ACTOR_INPUT_SIZE): newest frame, S2 belief, zero S3 vector."""
        belief, _ = self.s2_network(frames)
        frame = frames[:, -1]
        contract = frame.new_zeros((frame.shape[0], self.s3_contract_size))
        inputs = torch.cat((frame, belief, contract), dim=1)
        if self.actor_observation_clip > 0.0:
            inputs = inputs.clamp(-self.actor_observation_clip, self.actor_observation_clip)
        return inputs

    def forward(self, observation: Tensor) -> Tensor:
        """Return float32 (batch, 16) actions for float32 (batch, history_ticks * 60) input."""
        frames = history_frames(
            observation, self.history_ticks, self.is_term_major, self.term_widths
        )
        first_call = not bool(self.has_run)
        newest_frame = frames[:, -1]
        is_backfilled = (
            self.is_reset_on_backfilled_history
            and (first_call or not torch.equal(newest_frame, self.previous_frame))
            and bool((frames == frames[:, :1]).all())
        )
        if (self.is_reset_on_first_call and first_call) or is_backfilled:
            self.reset()
        if self.is_reset_on_backfilled_history:
            self.previous_frame.copy_(newest_frame.detach())
        self.has_run.fill_(True)
        return self.actor(self.actor_input(frames))

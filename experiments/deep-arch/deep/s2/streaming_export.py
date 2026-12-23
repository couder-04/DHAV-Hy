"""Export a round-4 best checkpoint as a 50 Hz TorchScript belief network for S4."""

import argparse
import json
import warnings
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import torch
from torch import Tensor, nn
from torch.jit._trace import TracerWarning
from torch.jit.frontend import FrontendError

from deep.s2 import networks, targets
from deep.s2.belief_vector import BELIEF_COLUMN_NAMES, TWO_PART_HEAD_NAMES, check_two_part_heads
from deep.s2.networks.age import TICK_PERIOD_S
from deep.s2.networks.blocks import FADES_S
from deep.s2.networks.chunk import ChunkClock
from deep.s2.networks.h1_parts import to_units
from deep.s2.networks.lru import LRU, LRUBlock, LRUState
from deep.s2.networks.store_updates import EvidenceState
from deep.s2.networks.tcn import TCN, TCNState
from deep.s2.sigma_floors import _physical_sigma_floor, logsig_lo
from deep.s2.streaming_tcn import FastTCNTick, supports_fast_tcn_export
from deep.training.preparation import network_options
from deep.training.sources import packed_inputs


def _belief_layout(model: TCN | LRU, names: Sequence[str]) -> tuple[list[int], Tensor]:
    gaussian = [names[index] for index in model.gauss_indices]
    bernoulli = [names[index] for index in model.bern_indices]
    spikes = [gaussian[index] for index in model.spike_positions]
    belief_heads = {column.rsplit(".", 1)[0] for column in BELIEF_COLUMN_NAMES}
    missing = belief_heads.difference(names)
    if missing:
        raise ValueError(f"checkpoint is missing belief heads: {sorted(missing)}")
    check_two_part_heads([name for name in spikes if name in belief_heads])
    packed = (
        [f"{name}.mu" for name in gaussian]
        + [f"{name}.sigma" for name in gaussian]
        + [f"{name}.p" for name in bernoulli]
        + [f"{name}.p" for name in spikes]
    )
    spike_values = model.sc.spike_value[[names.index(name) for name in TWO_PART_HEAD_NAMES]]
    if not torch.isfinite(spike_values).all():
        raise ValueError("checkpoint is missing fitted spike values for the belief")
    return [packed.index(name) for name in BELIEF_COLUMN_NAMES], spike_values


class _Tick(nn.Module):
    """Adapt one network chunk to a tensor-only transition that can be traced."""

    belief_columns: Tensor
    gaussian_labels: Tensor
    bernoulli_labels: Tensor
    lower_bound: Tensor | None
    physical_floor: Tensor | None

    def __init__(self, model: TCN | LRU, columns: list[int]) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("belief_columns", model.ch_m.new_tensor(columns, dtype=torch.long))
        self.register_buffer(
            "gaussian_labels", model.ch_m.new_tensor(model.gauss_indices, dtype=torch.long)
        )
        self.register_buffer(
            "bernoulli_labels", model.ch_m.new_tensor(model.bern_indices, dtype=torch.long)
        )
        self.register_buffer("lower_bound", logsig_lo(model))
        self.register_buffer("physical_floor", _physical_sigma_floor(model))
        if isinstance(model, TCN) and model.store is not None:
            # The fused training scan uses NumPy to find surprise ticks. At one tick,
            # the reference tensor update makes the same decision on the model device.
            model.store.settings = replace(model.store.settings, is_surprise_fused=False)

    def initial_state(self) -> list[Tensor]:
        """Build one row of priors in the same order the transition reads and writes."""
        model = self.model
        reference = model.ch_m
        if isinstance(model, LRU):
            blocks = cast(Sequence[LRUBlock], model.blocks)
            return [
                tensor
                for block in blocks
                for tensor in (
                    block.zero_state(1, reference).convolution_history,
                    reference.new_zeros((1, block.conv.conv.out_channels)),
                )
            ]
        state = model.zero_state(1, reference)
        fading = reference.new_zeros((1, len(FADES_S) * model.config.n_ch))
        priors = [*state.convolution_histories, state.derivative_history, fading]
        if model.store is not None:
            shape = (1, model.store.w.out_features)
            priors.extend((reference.new_ones(shape), reference.new_zeros(shape)))
            if model.store.settings.fast_s is not None:
                priors.extend((reference.new_ones(shape), reference.new_zeros(shape)))
        return priors

    def _tcn_tick(
        self, model: TCN, channels: Tensor, state: list[Tensor], clock: ChunkClock
    ) -> tuple[Tensor, list[Tensor]]:
        block_count = len(model.blocks)
        histories = state[:block_count]
        derivative, fades = state[block_count : block_count + 2]
        evidence = updated_evidence = None
        if model.store is not None:
            sums = state[block_count + 2 :]
            slow: EvidenceState = (sums[0], sums[1])
            if model.store.has_updated_rule:
                fast = (sums[2], sums[3]) if model.store.settings.fast_s is not None else None
                updated_evidence = (slow, fast)
            else:
                evidence = slow
        features, carry = model.trunk_chunk(
            channels, TCNState(histories, derivative, fades, evidence, updated_evidence), clock
        )
        assert carry.fades is not None
        next_state = [*carry.convolution_histories, carry.derivative_history, carry.fades]
        if carry.evidence is not None:
            next_state.extend(carry.evidence)
        if carry.updated_evidence is not None:
            slow, fast = carry.updated_evidence
            next_state.extend(slow)
            if fast is not None:
                next_state.extend(fast)
        return features, next_state

    def forward(
        self, channels: Tensor, ticks: Tensor, state: list[Tensor]
    ) -> tuple[Tensor, list[Tensor]]:
        """Read one tick per robot and return its belief and next tensor histories."""
        model = self.model
        channels = model.normalise_channels(channels).unsqueeze(1)
        periods = torch.full_like(channels[..., 0], TICK_PERIOD_S)
        clock = ChunkClock(periods_s=periods, episode_start_ticks=ticks)
        if isinstance(model, TCN):
            features, carry = self._tcn_tick(model, channels, state, clock)
        else:
            histories = [
                LRUState(history, hidden)
                for history, hidden in zip(state[::2], state[1::2], strict=True)
            ]
            features, next_histories = model.trunk_chunk(channels, histories, clock)
            carry = []
            for history in next_histories:
                assert history.recurrent_hidden is not None
                carry.extend((history.convolution_history, history.recurrent_hidden))
        predictions = to_units(
            model,
            model._apply_heads(features.squeeze(1)),
            sigma_bounds=(self.lower_bound, self.physical_floor),
            label_indices=(self.gaussian_labels, self.bernoulli_labels),
        )
        parts = []
        for key in ("mu", "sigma", "p", "spike_p"):
            part = predictions[key]
            assert part is not None
            parts.append(part)
        belief = torch.cat(parts, dim=-1).index_select(-1, self.belief_columns)
        return belief.float(), carry


class StreamingBelief(nn.Module):
    """Manage TorchScript stream histories and tick counters independently per robot."""

    spike_values: Tensor
    priors: list[Tensor]
    state: list[Tensor]
    ticks: Tensor

    def __init__(
        self, tick: nn.Module, priors: list[Tensor], spike_values: Tensor, n_channels: int
    ) -> None:
        super().__init__()
        self.tick = tick
        self.n_channels = n_channels
        self.priors = priors
        self.state = []
        self.ticks = torch.empty(0, dtype=torch.long)
        # The entries correspond to TWO_PART_HEAD_NAMES and retain checkpoint precision.
        self.register_buffer("spike_values", spike_values.detach())

    @torch.jit.export
    def reset_envs(self, env_mask: Tensor) -> None:
        """Restore the priors and zero the clocks for the selected robot rows."""
        if env_mask.ndim != 1 or env_mask.dtype != torch.bool:
            raise ValueError("S2 reset_envs expects a one-dimensional bool mask")
        if not self.state:
            return
        if env_mask.shape[0] != self.ticks.shape[0]:
            raise ValueError("S2 reset_envs mask must match the current batch size")
        mask = env_mask.to(self.ticks.device)
        self.ticks.masked_fill_(mask, 0)
        for index, tensor in enumerate(self.state):
            row_mask = mask
            for _ in range(tensor.ndim - 1):
                row_mask = row_mask.unsqueeze(-1)
            self.state[index] = torch.where(row_mask, self.priors[index], tensor)

    def forward(self, channels: Tensor, actions: Tensor | None = None) -> Tensor:
        """Consume float (robot, channel) inputs. The round-4 trunks only read channels."""
        if channels.ndim != 2 or channels.shape[1] != self.n_channels:
            raise ValueError("S2 channels must have shape (robots, n_channels)")
        batch_size = channels.shape[0]
        if (
            not self.state
            or self.ticks.shape[0] != batch_size
            or self.ticks.device != channels.device
        ):
            self.ticks = channels.new_zeros((batch_size,), dtype=torch.long)
            self.state = []
            for index, saved_prior in enumerate(self.priors):
                prior = saved_prior.to(channels.device)
                self.priors[index] = prior
                shape = list(prior.shape)
                shape[0] = batch_size
                self.state.append(prior.expand(shape))
        inputs = channels if channels.dtype == torch.float32 else channels.float()
        belief, self.state = self.tick(inputs, self.ticks, self.state)
        self.ticks.add_(1)
        return belief


def export_streaming(
    run_dir: Path,
    output: Path,
    device: str | torch.device = "cpu",
    *,
    use_fast_tcn: bool = True,
) -> torch.jit.ScriptModule:
    """Load the trainer's best checkpoint and save a clean, batched streaming module."""
    run = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(run_dir / "checkpoint/best.pt", map_location="cpu", weights_only=True)
    config = networks.GuesserConfig.from_dict(checkpoint["cfg"])
    arch, _, _ = network_options(run)
    if arch != config.extra.get("arch"):
        raise ValueError("run_config.json architecture does not match checkpoint/best.pt")
    model = networks.build(config, 0)
    if not isinstance(model, (TCN, LRU)):
        raise ValueError(f"S2 streaming export does not support arch {arch!r}")
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to(device).eval().requires_grad_(False)
    _, channels = packed_inputs(run)
    if len(channels) != config.n_ch:
        raise ValueError("run_config.json channel layout does not match checkpoint/best.pt")
    guesses = run.get("guesses", "default")
    names = config.extra.get(
        "head_names", targets.DEFAULT_GUESSES if guesses == "default" else guesses
    )
    if [targets.HEAD_BY_NAME_WITH_OPTIONAL[name].kind for name in names] != config.kinds:
        raise ValueError("run_config.json head layout does not match checkpoint/best.pt")
    columns, spikes = _belief_layout(model, names)
    tick: nn.Module
    if use_fast_tcn and supports_fast_tcn_export(model):
        tick = FastTCNTick(cast(TCN, model), columns).eval()
    else:
        tick = _Tick(model, columns).eval()
    priors = tick.initial_state()
    example = (
        model.ch_m.new_zeros((1, config.n_ch)),
        model.ch_m.new_zeros((1,), dtype=torch.long),
        priors,
    )
    try:
        transition = torch.jit.script(tick)
    except (RuntimeError, TypeError, OSError, FrontendError):
        with warnings.catch_warnings():
            # Architecture, state structure and the chunk's single tick are fixed for the trace.
            warnings.simplefilter("ignore", TracerWarning)
            transition = cast(torch.jit.ScriptModule, torch.jit.trace(tick, example, strict=False))
    scripted = torch.jit.script(StreamingBelief(transition, priors, spikes, config.n_ch).eval())
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as scratch:
        temporary = Path(scratch) / output.name
        scripted.save(str(temporary))
        temporary.replace(output)
    return scripted


def main() -> None:
    """Export a trained S2 run for torch.jit.load."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    export_streaming(args.run_dir, args.output, args.device)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

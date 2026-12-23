Do not use any tools or run any commands. Everything you need is in this message. Answer directly.

# Read-only code audit of the S2 round 2 job (28 Nov 2026)

You are auditing Python code that is running RIGHT NOW on a GPU cluster (job 812964, 2 x A100, 99 training runs
plus data collection on 32 CPU cores). The files below are an exact copy of that code (`COMMIT`:
`4b2aa6e+round2-batched-uncommitted diff:ea4295132ac7 + mps/probe 0600`). Only the pasted files are available; say
when a finding depends on code you cannot see.

## What the code is meant to do (brief text follows below)
- Stage 2 ("S2") is a guesser: from the robot's 60-number frames at 50 Hz it predicts 53 hidden world quantities
  (42 continuous as Gaussian mu, sigma; 11 yes/no as Bernoulli), trained with Gaussian NLL / cross-entropy.
- Round 2: bases tcn_store, tcn, lru; switches W1-W9, one per run, 3 seeds; controls K1 (oracle input), K2
  (shuffled labels), K5 (attn_full ceiling). 12 s episodes STITCHED into sequences of random length 24-60 s with the
  network state carried across seams; truncated backprop in 12 s chunks (D29). Robot values (payload, payload_z,
  motor, battery_r, bus_sag, cmd_delay_ms, obs_delay_ms, tick_s) scored only within one episode, never across a seam
  (D30). An update = 8 stitched sequences, batched on the GPU. Up to 3 runs per GPU with NVIDIA MPS. Collection of
  new data on spare CPUs.
- Known and already handled (do not report again): W2 surprise-reset threshold 3/sqrt(P) is mis-scaled and W2 is
  removed from round 2; one-at-a-time sequences were replaced by batching; collection `--episodes` divisibility and
  missing PyYAML were fixed.

## What to look for (in order of importance)
1. Bugs that silently change the numbers: wrong maths vs the brief, sign or unit errors, off-by-one in time or ticks,
   state not carried / wrongly carried across seams or chunks, padding or masks that let padded ticks into the loss or
   the score, label leaks (future or truth information reaching the inputs), train/val/test leaks between splits,
   batching that mixes sequences, RNG/seed reuse that makes "3 seeds" not independent, scaler fitted on the wrong set.
2. Silent failures: exceptions swallowed, exit code 0 on failure, endless retries, NaN/inf not caught, a run reported
   DONE when it is not, files overwritten by parallel processes, non-atomic writes.
3. Resource waste on the cluster: idle GPU, CPU oversubscription (BLAS threads x processes), memory growth.
Do NOT report style, naming, docstrings or formatting.

## Output format (Markdown, nothing else)
For each finding:
### F<n> [HIGH|MEDIUM|LOW] <one-line claim>
- Where: `path:line` (exact)
- What happens: the concrete failure, with a worked example (inputs -> wrong output)
- Evidence: the code lines quoted (short)
- How to confirm: one command or test that would show it
- Confidence: high / medium / low
End with "Checked and fine": the main things you verified as correct, one line each.
If nothing is real in your files, say so. Precision matters more than count: a false alarm costs a GPU day.

## Brief text
# Brief: S2 round 2 — switches on three bases, in parallel, plus new data on spare CPUs (design, 26 Nov 2026)

Decisions behind it: D24-D32 in design/LEDGER.md; design record design/stages/02-s2-final-design.md (steps 1-6).
For the implementer in `deep`: pipeline code, tests, then one job. Follow deep/STYLE.md; golden tests stay equal
for the old paths; every new thing behind a flag. Ask the user before submitting.

## A. Code (each with a test)
1. Stitched training and validation (brief_s2_stitching.md, D29, D30).
2. Switches (each a config flag, off by default):
   - W1 store leak `P <- lam P + w`, `b <- lam b + w z`, `lam = e^(-dt / 12 s)` on stores feeding ground heads (grip,
     rolling, resistance, sinkage, slope, side_slope, stickiness); for lru: gate floor `a_t <= e^(-dt / 12 s)` on units
     feeding those heads (design note: proposed mapping).
   - W2 surprise reset: per store, if `abs(z - b/P) > 3 / sqrt(P)` then `P <- P / 4`, `b <- b / 4`. **Changed by D34 (27 Nov): not run in round 2; in round 3 the test is `abs(z - b/P) > 3 sqrt(1/w + 1/P)`; see question_w2_2026-11-27.md.**
   - W3 fast + slow store per constant (fast lam = e^(-dt / 2 s)); the head reads both.
   - W4 one store per named constant (store k feeds head k only).
   - W5 `age_mode`: `capped_12s` (log(1 + min(t, 12))) and `none`; the screen's mode stays the default.
   - W6 physics inputs: leg-FK speed (fix the step 2 formula: joint angles relative to the default pose, signs),
     slip `r w - v` per wheel, step probe d_fr / d_lr; all from the 60 numbers only.
   - W7 driver adversary: a 2-layer judge on the trunk features predicts the driver id; gradient reversal with
     lambda 0.1; training drivers only.
   - W8 tick_s floor 0.0001 s.
   - W9 dropout 0.1 on trunk features, one mask per sequence.
3. Collector changes for round 3 data (flags): matched worlds (each world seed driven by K drivers, K = 3), exciting
   segments (hard brake, wheel spin, action steps, 1.5 s standstills) mixed into commands, OU noise on actions
   (sigma 0.1 of the action scale, tau 0.2 s), more mid-run patch changes, and robot values carried across stitched
   seams where a world is reused. Defaults unchanged.

## B. The job (one node, rpgpu009 or as the user says; 48 CPUs, 2 x A100 80 GB; see B3)
- Matrix: tcn_store {base, W1..W9}, tcn {base, W5..W9}, lru {base, W1(gate floor), W5..W9}; 3 seeds = 69 runs;
  69,660 updates each (3x, D31); same sampler order per seed for every config.
- Pack as many runs per GPU as fit without slowing each below ~70 % of its alone speed (measure in a smoke stage);
  slowest first.
- Reserve cores for the data loaders; run the round 3 collection on the remaining cores (~32) in the same job, into a
  new folder; it must not slow the training below the same 70 % line.
- After each run: the standard tables (D26: prior, baselines, K2, per-head gains, c_k) and the step 4 scorer with the
  seam and long-run slices; the 2-SE rule per switch vs its base on 3 seeds.

## B2. Controls in the same job (user, 26 Nov 22:45)
K1 (true values as extra inputs) and K2 (labels from another episode) once per base x 3 seeds, K5 (attn_full,
3x updates) x 3 seeds: 21 runs, scored like the others (brief_s2_ceilings.md task 3; formulas in
design/stages/02-s2-final-design.md, step 2 appendix).

## B3. Both GPUs full, CPUs collecting, spare room filled (user, 26 Nov 23:00; one node, corrected 23:10)
The user: max both GPUs of the one node, collect data on its CPUs at the same time, and add more useful
experiments **only if** VRAM / RAM / cores are left over. We have one node with two GPUs, not two nodes.
- **Split of the 90 runs** (69 + 21 controls) over the two GPUs by GPU time, not by count: one shared queue,
  slowest runs first, both GPUs busy from the start; rebalance after the smoke stage if one GPU would finish much
  later.
- **Packing** as in B (each run >= ~70 % of its alone speed); measure GPU memory, GPU use and step speed per GPU in
  the smoke stage and write them to the log.
- **CPUs:** loaders first, then round 3 collection on the rest (~32 cores), same 70 % line; RAM kept under ~85 %.
- **Fill queue** — starts only after every main run is placed and room is measured; any item that would push a main
  run below the 70 % line, or RAM above 85 %, waits; stop starting new fill items when the main runs are within
  ~1 h of the job's end. In this order (the user may strike or reorder any item before the job):
  1. Seeds 3 and 4 for every config whose 3-seed result is within 2 SE of its base (turns "unclear" into a verdict).
  2. The other arms the user named, base only on the stitched data, 3 seeds: tok, lru_wide, mtgru.
  3. lru base at 6x updates (it was still improving at the end of the screen).
  4. Long-run stress check: every finished checkpoint streamed over 60 s stitched val_score sequences; log the
     state norm per 1 s and the gain per 12 s block (D29 risk check).
  5. CPU only: the report module and the step 4 scorer on each finished run, as soon as it finishes.
  Fill results go into the same report, marked "fill", and never replace a main run.

## C. Report (REPORTS.md)
Per base and switch: gains on val_score and on the held-out driver, the seam / grip-change / long-run slices, wins by
the 2-SE rule; runs done / failed; GPU memory, GPU use and packing per GPU; fill items run or skipped (and why); collection: episodes per hour, total, checks. No verdicts.

# Brief: S2 training on stitched 24-60 s sequences (design session, 26 Nov 2026, decision D29)

For the implementer in `deep` (pipeline code); follow deep/STYLE.md; golden tests stay equal for the unstitched
path; ask the user before any job. Design choices below are decided (D29) unless marked open.

1. **Sampler**: build training sequences by concatenating whole train episodes (same split, same cleaning) to a
   random total length U[24, 60] s; never mix train with validation episodes; record per tick the sequence id, the
   episode id and `seam_age_s` (time since the last seam). Keep the 12 s path as the default (flag `--stitch`).
2. **State**: carry the recurrent / store / fade state across seams (no reset at a seam; reset only at a sequence
   start). Truncated backprop in chunks of 12 s with the state carried (detached) between chunks.
3. **Age input**: keep the current behaviour as a flag; add `age_mode` with `capped_12s` and `none` (open: which
   one the screen uses; the design session decides after seeing both cost nothing).
4. **Validation**: stitch val_score and val_heldout the same way with a fixed seed, so scores are comparable across
   arms; keep the unstitched sets too.
5. **Scoring**: extend the step 4 scorer (design session scripts `experiments/s2_reference_2026-11-26/`) or the
   standard report module with slices by `seam_age_s` (0-1, 1-3, 3-6, > 6 s) and by sequence time (0-12, 12-24,
   24-48, 48-60 s), and a state-norm-over-time table per arm.
6. **Tests**: a synthetic test that a stitched sequence equals its episodes concatenated; that state is carried at a
   seam and reset at a sequence start; that chunked backprop gives the same loss as one chunk for short sequences.
7. **Robot values scored inside one episode (D30)**: payload, payload_z, motor, battery_r, bus_sag, cmd_delay_ms,
   obs_delay_ms, tick_s are scored only from a seam to the next seam; ground values everywhere.
Report in REPORTS.md (tests, golden, a dry run); no training job until the user and the design session agree the
shortlist and the budget.

## YOUR AREA 3: files below

===== FILE deep/s2/networks/__init__.py =====
"""Build Stage 2 predictors for evaluator channels and H1 history features.

Episode arms consume padded channel histories or stream one tick at a time.
Guesser consumes prebuilt H1 feature rows. Both return standardised head tensors
from forward and physical-unit predictions from predict. GuesserConfig reads
checkpoint settings, and ARCHS describes the episode models built on Base.

    from deep.s2.networks import GuesserConfig, build
    config = GuesserConfig.from_dict(checkpoint["cfg"])
    model = build(config, 0)
"""

from deep.s2.networks.attention import AttnFull
from deep.s2.networks.base import Base
from deep.s2.networks.config import ACTIVATIONS, LOG_SIGMA_RANGE, GuesserConfig
from deep.s2.networks.fades import t_eff_from_bank
from deep.s2.networks.gru import MTGRU, MTGRUSpread
from deep.s2.networks.h1 import Core, Guesser
from deep.s2.networks.h1_attention import Attention
from deep.s2.networks.h1_legacy import LearnedEMA, SequenceGuesser
from deep.s2.networks.h1_parts import (
    Heads,
    Scalers,
    ScalerSamples,
    migrate_checkpoint,
    set_logit_shift,
    to_units,
)
from deep.s2.networks.h1_sequence import H1Sequence
from deep.s2.networks.lru import LRU, LRUWide
from deep.s2.networks.mlp import MLP5
from deep.s2.networks.registry import ARCHS, ArchSpec, build, solve_scale, weight_counts
from deep.s2.networks.tcn import TCN, EvidenceStore, TCNStore
from deep.s2.networks.tokens import Tokens

__all__ = [
    "ACTIVATIONS",
    "ARCHS",
    "LOG_SIGMA_RANGE",
    "LRU",
    "MLP5",
    "MTGRU",
    "TCN",
    "ArchSpec",
    "Attention",
    "AttnFull",
    "Base",
    "Core",
    "EvidenceStore",
    "Guesser",
    "GuesserConfig",
    "H1Sequence",
    "Heads",
    "LRUWide",
    "LearnedEMA",
    "MTGRUSpread",
    "ScalerSamples",
    "Scalers",
    "SequenceGuesser",
    "TCNStore",
    "Tokens",
    "build",
    "migrate_checkpoint",
    "set_logit_shift",
    "solve_scale",
    "t_eff_from_bank",
    "to_units",
    "weight_counts",
]

===== FILE deep/s2/networks/age.py =====
"""Sequence age features for batch and streaming episode networks."""

import math

import torch
from torch import Tensor

TICK_PERIOD_S = 0.02
AGE_CAP_S = 12.0
AGE_MODES = ("default", "capped_12s", "none")


def age_seconds(elapsed_s: Tensor, age_mode: str) -> Tensor:
    """Apply the configured age mode to floating elapsed seconds of any shape."""
    if age_mode == "none":
        return torch.zeros_like(elapsed_s)
    if age_mode == "capped_12s":
        return elapsed_s.clamp_max(AGE_CAP_S)
    return elapsed_s


def log_age(
    episode_count: int,
    tick_count: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    *,
    age_mode: str = "default",
) -> Tensor:
    """Return unitless log age (episode, tick, 1) in the requested dtype."""
    elapsed_s = torch.arange(tick_count, device=device, dtype=dtype) * TICK_PERIOD_S
    return (
        torch.log1p(age_seconds(elapsed_s, age_mode))
        .view(1, tick_count, 1)
        .expand(episode_count, tick_count, 1)
    )


def age_step(
    episode_count: int,
    tick_index: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    *,
    age_mode: str = "default",
) -> Tensor:
    """Return unitless log age for one tick, (episode, 1) in the requested dtype."""
    elapsed_s = tick_index * TICK_PERIOD_S
    if age_mode == "none":
        elapsed_s = 0.0
    elif age_mode == "capped_12s":
        elapsed_s = min(elapsed_s, AGE_CAP_S)
    return torch.full((episode_count, 1), math.log1p(elapsed_s), device=device, dtype=dtype)


def update_age_columns(
    channels: Tensor,
    columns: list[int],
    means: Tensor,
    age_mode: str,
    *,
    elapsed_s: Tensor | None = None,
) -> Tensor:
    """Apply the clock to raw age columns of float (..., channel) inputs.

    Columns hold seconds and unitless log age, respectively. The optional
    float32 (tick,) elapsed seconds replace the episode clock during stitching.
    """
    if not columns or (elapsed_s is None and age_mode == "default"):
        return channels
    seconds_column, log_column = columns
    channels = channels.clone()
    if age_mode == "none":
        # Encoding the channel mean makes both normalized inputs exactly zero.
        channels[..., columns] = means[columns].to(channels.dtype)
    elif elapsed_s is not None:
        elapsed_s = age_seconds(elapsed_s, age_mode)
        channels[..., seconds_column] = elapsed_s
        channels[..., log_column] = torch.log1p(elapsed_s)
    else:
        channels[..., seconds_column].clamp_max_(AGE_CAP_S)
        channels[..., log_column].clamp_max_(math.log1p(AGE_CAP_S))
    return channels

===== FILE deep/s2/networks/attention.py =====
"""Whole-episode self-attention reference."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn

from deep.s2.networks.age import age_seconds
from deep.s2.networks.base import Base, rounded_width, scale_of
from deep.s2.networks.blocks import TICK_PERIOD_S, KeyValueCache, PreNormLayer
from deep.s2.networks.chunk import ChunkClock
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import mlp


@dataclass(frozen=True)
class AttentionOptions:
    """Depth and head count for whole-episode attention."""

    layer_count: int = 3
    head_count: int = 4


_DEFAULT_ATTENTION_OPTIONS = AttentionOptions()


class AttnFull(Base[list[KeyValueCache | None]]):
    """Attend across the whole episode using log age and sinusoidal time features.

    The bidirectional configuration reads future ticks and is available in batch mode.
    """

    PERIODS_S = torch.logspace(math.log10(0.04), math.log10(100.0), 16)
    periods: Tensor

    def __init__(
        self,
        config: GuesserConfig,
        feature_width: int,
        width_scale: float | None = None,
        options: AttentionOptions = _DEFAULT_ATTENTION_OPTIONS,
    ) -> None:
        width = rounded_width(128 * scale_of(config, width_scale), options.head_count)
        super().__init__(config, feature_width, 128)
        self.is_causal = bool(config.extra.get("attn_causal", True))
        self.is_chunk_efficient = config.extra.get("attn_efficient_chunks", False)
        self.register_buffer("periods", self.PERIODS_S.clone())
        self.stem = nn.Linear(config.n_ch + 1, width)
        self.temb = nn.Linear(2 * len(self.PERIODS_S), width)
        self.layers = nn.ModuleList(
            PreNormLayer(width, options.head_count, 2 * width) for _ in range(options.layer_count)
        )
        self.norm = nn.LayerNorm(width)
        self.out = mlp((width, 128), "elu", include_last_activation=True)

    def _embed(self, channels: Tensor, elapsed_s: Tensor) -> Tensor:
        elapsed_s = age_seconds(elapsed_s, self.age_mode)
        if elapsed_s.dim() == 1:  # one clock for the batch: (1, tick)
            elapsed_s = elapsed_s.unsqueeze(0)
        phase_rad = 2 * math.pi * elapsed_s.unsqueeze(-1) / self.periods.view(1, 1, -1)
        time_features = torch.cat([phase_rad.sin(), phase_rad.cos()], -1)
        if self.age_mode == "none":
            time_features = torch.zeros_like(time_features)
        age = torch.log1p(elapsed_s).unsqueeze(-1).expand(channels.shape[0], -1, 1)
        return self.stem(torch.cat([channels, age.to(channels.dtype)], -1)) + self.temb(
            time_features.to(channels.dtype)
        )

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) with whole-episode attention."""
        ticks = torch.arange(channels.shape[1], device=channels.device, dtype=torch.float32)
        features = self._embed(channels, ticks * TICK_PERIOD_S)
        for layer in self.layers:
            features = layer(features, is_causal=self.is_causal)
        return self.out(self.norm(features))

    def zero_state(self, episode_count: int, reference: Tensor) -> list[KeyValueCache | None]:
        """Start an empty key/value cache for each attention layer."""
        if not self.is_causal:
            raise RuntimeError(
                "attn_full with attn_causal=False reads the future: it has no streaming form"
            )
        return [None] * len(self.layers)

    def trunk_step(
        self, channels: Tensor, state: list[KeyValueCache | None], tick_index: int
    ) -> tuple[Tensor, list[KeyValueCache | None]]:
        """Encode a float (episode, channel) tick and append its keys and values."""
        ticks = torch.full((1,), float(tick_index), device=channels.device)
        features = self._embed(channels.unsqueeze(1), ticks * TICK_PERIOD_S)
        caches: list[KeyValueCache | None] = []
        for layer, cache in zip(cast(Iterable[PreNormLayer], self.layers), state, strict=True):
            features, next_cache = layer.step(features, cache)
            caches.append(next_cache)
        return self.out(self.norm(features))[:, 0], caches

    @property
    def supports_chunks(self) -> bool:
        """Carry all earlier keys and values when attention is causal."""
        return self.is_causal

    def trunk_chunk(
        self, channels: Tensor, state: list[KeyValueCache | None], clock: ChunkClock
    ) -> tuple[Tensor, list[KeyValueCache | None]]:
        """Encode float (episode, tick, channel) and return detached key/value caches."""
        if not self.is_causal:
            raise NotImplementedError("stitched attn_full requires causal attention")
        features = self._embed(channels, clock.times_s(channels))
        caches: list[KeyValueCache | None] = []
        for layer, cache in zip(cast(Iterable[PreNormLayer], self.layers), state, strict=True):
            features, (keys, values) = layer.chunk(
                features, cache, is_efficient=self.is_chunk_efficient
            )
            caches.append((keys.detach(), values.detach()))
        return self.out(self.norm(features)), caches

===== FILE deep/s2/networks/base.py =====
"""Shared channel normalisation, heads and streaming lifecycle for registry arms."""

from abc import abstractmethod
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from deep.s2.networks.age import AGE_MODES, update_age_columns
from deep.s2.networks.blocks import Device, no_amp
from deep.s2.networks.chunk import ChunkClock
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.driver_judge import DriverJudge
from deep.s2.networks.h1_parts import (
    HeadOutputs,
    Heads,
    Predictions,
    Scalers,
    head_indices,
    to_units,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def scale_of(config: GuesserConfig, width_scale: float | None = None) -> float:
    """Prefer the explicit width scale, then the saved scale, then the original sizes."""
    return float(config.extra.get("scale", 1.0) if width_scale is None else width_scale)


def rounded_width(width: float, multiple: int = 1) -> int:
    """Round to a positive width divisible by the required multiple."""
    return max(multiple, int(round(width / multiple)) * multiple)


class Base[StreamState](nn.Module):
    """Run an arm's trunk and shared heads over episodes or consecutive frames."""

    ch_m: Tensor
    ch_s: Tensor
    base_rate: "NDArray[np.floating]"

    def __init__(self, config: GuesserConfig, feature_width: int, trunk_width: int) -> None:
        super().__init__()
        self.config = config
        self.age_mode = str(config.extra.get("age_mode", "default"))
        if self.age_mode not in AGE_MODES:
            raise ValueError(f"net.age_mode {self.age_mode!r}: one of {AGE_MODES}")
        self.age_columns: list[int] = config.extra.get("age_columns", [])
        self.is_scan_enabled = bool(config.extra.get("scan", True))
        self.sc = Scalers(feature_width, len(config.kinds), config.n_next, config.n_act)
        self.register_buffer("ch_m", torch.zeros(config.n_ch))
        self.register_buffer("ch_s", torch.ones(config.n_ch))
        self.gauss_indices = head_indices(config.kinds, "gauss")
        self.bern_indices = head_indices(config.kinds, "bern")
        self.heads = Heads(trunk_width, config.kinds, config.mdn)
        self.trunk_width = trunk_width
        self.dropout_probability = float(config.extra.get("trunk_dropout", 0.0))
        if not 0 <= self.dropout_probability < 1:
            raise ValueError("net.trunk_dropout must be in [0, 1)")
        self.needs_tick_periods = any(
            config.extra.get(key) is not None
            for key in ("store_leak_s", "store_fast_s", "lru_keep_cap_s")
        )
        judge = config.extra.get("driver_adversary")
        self.driver_judge = DriverJudge(trunk_width, judge) if judge is not None else None
        self._stream_state: StreamState | None = None
        self._tick_index = 0

    def normalise_channels(self, channels: Tensor, *, elapsed_s: Tensor | None = None) -> Tensor:
        """Standardise float (..., channel) input, replacing missing values with zero."""
        if self.age_columns:
            channels = update_age_columns(
                channels, self.age_columns, self.ch_m, self.age_mode, elapsed_s=elapsed_s
            )
        return torch.nan_to_num((channels - self.ch_m) / self.ch_s, nan=0.0).clamp(-10, 10)

    def dropout_mask(self, episode_count: int, reference: Tensor) -> Tensor | None:
        """Sample one inverted-dropout float32 mask (episode, 1, trunk feature)."""
        if not self.training or not self.dropout_probability:
            return None
        keep = 1.0 - self.dropout_probability
        shape = (episode_count, 1, self.trunk_width)
        return torch.rand(shape, device=reference.device).lt(keep).float() / keep

    def _apply_heads(
        self, features: Tensor, mask: Tensor | None = None, *, is_training_output: bool = False
    ) -> HeadOutputs:
        with no_amp(features):
            features = features.float()
            if mask is not None:
                trunk = features[..., : self.trunk_width] * mask
                features = torch.cat((trunk, features[..., self.trunk_width :]), -1)
            outputs = self.heads(features)
            if is_training_output and self.training and self.driver_judge is not None:
                outputs["driver_logits"] = self.driver_judge(features[..., : self.trunk_width])
            return outputs

    @abstractmethod
    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) to (episode, tick, trunk feature)."""
        raise NotImplementedError

    @abstractmethod
    def zero_state(self, episode_count: int, reference: Tensor) -> StreamState:
        """Create stream state for the given episode count on the reference device."""
        raise NotImplementedError

    @abstractmethod
    def trunk_step(
        self, channels: Tensor, state: StreamState, tick_index: int
    ) -> tuple[Tensor, StreamState]:
        """Encode float (episode, channel), returning trunk features and updated state."""
        raise NotImplementedError

    def forward(
        self,
        features: Tensor | None,
        channels: Tensor,
        actions: Tensor | None = None,
        *,
        periods_s: Tensor | None = None,
    ) -> HeadOutputs:
        """Predict float32 (..., head) from float (episode, tick, channel).

        The features and actions parameters share the episode-model calling
        convention. Registry trunks only read channels.
        """
        trunk = self._encode_episode(channels, periods_s)
        return self._apply_heads(
            trunk, self.dropout_mask(channels.shape[0], channels), is_training_output=True
        )

    def _encode_episode(self, channels: Tensor, periods_s: Tensor | None) -> Tensor:
        normalised = self.normalise_channels(channels)
        if self.needs_tick_periods:
            if periods_s is None:
                raise ValueError("recorded tick periods are required for this network")
            state = self.zero_state(channels.shape[0], channels)
            trunk, _ = self.trunk_chunk(normalised, state, ChunkClock(periods_s=periods_s))
            return trunk
        return self.trunk(normalised)

    @property
    def supports_chunks(self) -> bool:
        """Whether this arm can carry causal state between training chunks."""
        return False

    def trunk_chunk(
        self, channels: Tensor, state: StreamState, clock: ChunkClock
    ) -> tuple[Tensor, StreamState]:
        """Encode float (episode, tick, channel) and return detached stream state."""
        raise NotImplementedError(f"{type(self).__name__} does not support stitched training")

    def forward_chunk(
        self, channels: Tensor, state: StreamState, clock: ChunkClock
    ) -> tuple[HeadOutputs, Tensor, StreamState]:
        """Return float32 head outputs, trunk features and detached stream state."""
        elapsed_s = clock.times_s(channels) if self.age_columns else None
        features, next_state = self.trunk_chunk(
            self.normalise_channels(channels, elapsed_s=elapsed_s), state, clock
        )
        mask = clock.dropout_mask if self.training else None
        if self.training and self.dropout_probability and mask is None:
            raise ValueError("training with trunk dropout requires a sequence mask")
        return self._apply_heads(features, mask, is_training_output=True), features, next_state

    def reset(self, episode_count: int, device: Device | None = None) -> None:
        """Start new streaming episodes, clearing runtime histories."""
        parameter = next(self.parameters())
        reference = torch.zeros((), device=device or parameter.device, dtype=torch.float32)
        self._stream_state = self.zero_state(episode_count, reference)
        self._tick_index = 0

    def step(
        self, channels: Tensor, actions: Tensor | None = None, *, periods_s: Tensor | None = None
    ) -> HeadOutputs:
        """Consume float (episode, channel) and return float32 (episode, head)."""
        if self._stream_state is None:
            raise RuntimeError("call reset(B) before step()")
        normalised = self.normalise_channels(channels)
        if self.needs_tick_periods:
            if periods_s is None:
                raise ValueError("recorded tick periods are required for this network")
            clock = ChunkClock(self._tick_index, periods_s=periods_s.unsqueeze(-1))
            features, self._stream_state = self.trunk_chunk(
                normalised.unsqueeze(1), self._stream_state, clock
            )
            features = features.squeeze(1)
        else:
            features, self._stream_state = self.trunk_step(
                normalised, self._stream_state, self._tick_index
            )
        self._tick_index += 1
        return self._apply_heads(features)

    @torch.no_grad()
    def predict(
        self,
        features: Tensor | None,
        channels: Tensor,
        actions: Tensor | None = None,
        *,
        periods_s: Tensor | None = None,
    ) -> Predictions:
        """Predict (episode, tick, head) in original units from float episode channels."""
        return to_units(self, self._apply_heads(self._encode_episode(channels, periods_s)))

    @torch.no_grad()
    def predict_step(
        self, channels: Tensor, actions: Tensor | None = None, *, periods_s: Tensor | None = None
    ) -> Predictions:
        """Consume float (episode, channel) and predict (episode, head) in original units."""
        return to_units(self, self.step(channels, actions, periods_s=periods_s))

===== FILE deep/s2/networks/blocks.py =====
"""Causal scans, histories, convolutions and attention for sequence networks."""

from collections.abc import Iterable, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.age import (
    TICK_PERIOD_S,
    age_step,  # noqa: F401 - retained as a public helper
    log_age,  # noqa: F401 - retained as a public helper
)

FADES_S = (0.25, 1.0, 2.5, 5.0)

type Device = torch.device | str
type KeyValueCache = tuple[Tensor, Tensor]


def no_amp(reference: Tensor) -> torch.autocast:
    """Suspend autocast on the reference tensor's device."""
    return torch.autocast(device_type=reference.device.type, enabled=False)


def linear_scan_loop(keep: Tensor, drive: Tensor, initial: Tensor | None = None) -> Tensor:
    """Run the recurrence one tick at a time in float32.

    Parameters
    ----------
    keep, drive : Tensor
        Tensors broadcastable to (episode, tick, channel). Keep is unitless
        and drive is in the units of the recurrence state.
    initial : Tensor, optional
        State at tick -1, broadcastable to (episode, channel). Defaults to zero.

    Returns
    -------
    Tensor
        Float32 states (episode, tick, channel), in drive units.
    """
    with no_amp(drive):
        keep, drive = torch.broadcast_tensors(keep.float(), drive.float())
        state = (
            torch.zeros_like(drive[:, 0])
            if initial is None
            else initial.float().expand_as(drive[:, 0])
        )
        states = []
        for tick_index in range(drive.shape[1]):
            state = keep[:, tick_index] * state + drive[:, tick_index]
            states.append(state)
        return torch.stack(states, 1)


def linear_scan(
    keep: Tensor | None,
    drive: Tensor,
    initial: Tensor | None = None,
    *,
    log_keep: Tensor | None = None,
) -> Tensor:
    """Run the diagonal recurrence with an associative float32 scan.

    Parameters
    ----------
    keep, drive : Tensor
        Tensors broadcastable to (episode, tick, channel). Keep is unitless
        and drive is in state units. Pass None for keep when using log_keep.
    initial : Tensor, optional
        State at tick -1, broadcastable to (episode, channel).
    log_keep : Tensor, optional
        Natural log of keep. Summing logs reduces roundoff for slow fades.

    Returns
    -------
    Tensor
        Float32 states (episode, tick, channel), in drive units.
    """
    with no_amp(drive):
        if log_keep is not None:
            coefficients, drive = torch.broadcast_tensors(log_keep.float(), drive.float())
            coefficients = coefficients.contiguous()
        else:
            assert keep is not None
            coefficients, drive = torch.broadcast_tensors(keep.float(), drive.float())
        if initial is not None:
            first_keep = coefficients[:, :1]
            if log_keep is not None:
                first_keep = first_keep.exp()
            drive = torch.cat(
                [drive[:, :1] + first_keep * initial.float().unsqueeze(1), drive[:, 1:]], 1
            )

        tick_count, offset = drive.shape[1], 1
        while offset < tick_count:
            suffix = coefficients[:, offset:]
            prefix = coefficients[:, :-offset]
            factor = suffix.exp() if log_keep is not None else suffix
            drive = torch.cat(
                [drive[:, :offset], drive[:, offset:] + factor * drive[:, :-offset]], 1
            )
            if 2 * offset < tick_count:
                # The last pass consumes the drives without composing more coefficients.
                combined = suffix + prefix if log_keep is not None else suffix * prefix
                coefficients = torch.cat([coefficients[:, :offset], combined], 1)
            offset *= 2
        return drive


def recurrence(
    keep: Tensor | None,
    drive: Tensor,
    initial: Tensor | None = None,
    *,
    log_keep: Tensor | None = None,
    is_scan_enabled: bool = True,
) -> Tensor:
    """Apply keeps broadcastable to the float32 drive.

    Supply keeps in product or log form. The drive and result have shape
    (episode, tick, channel) and use the units of the recurrence state.
    """
    if is_scan_enabled:
        return linear_scan(keep, drive, initial, log_keep=log_keep)
    if keep is None:
        assert log_keep is not None
        keep = log_keep.exp()
    return linear_scan_loop(keep, drive, initial)


def _fade_log_keep(fades_s: Sequence[float], device: Device) -> Tensor:
    return torch.tensor(
        [-TICK_PERIOD_S / fade_s for fade_s in fades_s], device=device, dtype=torch.float32
    )


def slow_fades(
    channels: Tensor, fades_s: Sequence[float] = FADES_S, *, is_scan_enabled: bool = True
) -> Tensor:
    """Return bias-corrected exponential averages in fade-major order.

    Parameters
    ----------
    channels : Tensor
        Float input (episode, tick, channel), in normalised channel units.
    fades_s : sequence of float
        Time constants in seconds.
    is_scan_enabled : bool
        Use the parallel scan. False selects the G0 sequential fallback.

    Returns
    -------
    Tensor
        Float32 (episode, tick, fade * channel), in input units.
    """
    averages, _ = fades_chunk(channels, None, 0, fades_s, is_scan_enabled=is_scan_enabled)
    return averages


def fades_chunk(
    channels: Tensor,
    initial: Tensor | None,
    start_tick: int,
    fades_s: Sequence[float] = FADES_S,
    *,
    is_scan_enabled: bool = True,
) -> tuple[Tensor, Tensor]:
    """Return float32 averages and the last uncorrected state in channel units.

    Channels are (episode, tick, channel). Averages are (episode, tick,
    fade * channel) and the initial and last state are (episode, fade * channel).
    """
    with no_amp(channels):
        channels = channels.float()
        episode_count, tick_count, channel_count = channels.shape
        log_keep = _fade_log_keep(fades_s, channels.device)
        fade_count = len(fades_s)
        width = fade_count * channel_count
        drive = (-torch.expm1(log_keep)).view(1, 1, fade_count, 1) * channels.unsqueeze(2)
        state = recurrence(
            None,
            drive.reshape(episode_count, tick_count, width),
            initial,
            log_keep=log_keep.repeat_interleave(channel_count).view(1, 1, width),
            is_scan_enabled=is_scan_enabled,
        )
        ticks = torch.arange(
            start_tick + 1,
            start_tick + tick_count + 1,
            device=channels.device,
            dtype=torch.float32,
        )
        correction = -torch.expm1(log_keep.view(1, fade_count) * ticks.view(tick_count, 1))
        averages = (
            state.view(episode_count, tick_count, fade_count, channel_count)
            / correction.view(1, tick_count, fade_count, 1)
        ).reshape(episode_count, tick_count, width)
        return averages, state[:, -1]


def fades_step(
    state: Tensor | None, channels: Tensor, tick_index: int, fades_s: Sequence[float] = FADES_S
) -> tuple[Tensor, Tensor]:
    """Advance the fade bank for float channels (episode, channel).

    Return state and corrected averages, both float32 tensors with shape
    (episode, fade * channel) and the same units as the input.
    """
    with no_amp(channels):
        channels = channels.float()
        log_keep = _fade_log_keep(fades_s, channels.device)
        channel_count = channels.shape[1]
        update_weight = (-torch.expm1(log_keep)).repeat_interleave(channel_count)
        repeated_channels = channels.repeat(1, len(fades_s))
        # Updating the difference avoids rounding the keep of slow fades.
        state = (
            update_weight * repeated_channels
            if state is None
            else state + update_weight * (repeated_channels - state)
        )
        correction = (-torch.expm1(log_keep * (tick_index + 1))).repeat_interleave(channel_count)
        return state, state / correction


class CausalConv(nn.Module):
    """One-dimensional convolution with zero history at each episode start."""

    def __init__(
        self,
        input_width: int,
        output_width: int,
        kernel_ticks: int,
        *,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.padding_ticks = (kernel_ticks - 1) * dilation
        self.conv = nn.Conv1d(
            input_width, output_width, kernel_ticks, dilation=dilation, groups=groups
        )

    def forward(self, channels: Tensor) -> Tensor:
        """Convolve float (episode, tick, input channel) to (episode, tick, output channel)."""
        convolved = self.conv(functional.pad(channels.transpose(1, 2), (self.padding_ticks, 0)))
        return convolved.transpose(1, 2)

    def zero_state(self, episode_count: int, reference: Tensor) -> Tensor:
        """Clear float history (episode, input channel, padding tick) on the reference device."""
        return reference.new_zeros(episode_count, self.conv.in_channels, self.padding_ticks)

    def step(self, channels: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        """Convolve float (episode, input channel) and return the output and next history."""
        window = torch.cat([history.to(channels.dtype), channels.unsqueeze(-1)], -1)
        return self.conv(window)[..., 0], window[..., 1:]

    def chunk(self, channels: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        """Convolve float (episode, tick, input channel) with the carried history."""
        window = torch.cat([history.to(channels.dtype), channels.transpose(1, 2)], -1)
        history_start = window.shape[-1] - self.padding_ticks
        return self.conv(window).transpose(1, 2), window[..., history_start:]


def gather_rows(channels: Tensor, ages_ticks: Tensor) -> Tensor:
    """Gather (episode, tick, age, channel) from float (episode, tick, channel).

    Ages are a vector of tick offsets. The result keeps the input units
    and dtype, with zero history before the episode start.
    """
    tick_count = channels.shape[1]
    indices = torch.arange(tick_count, device=channels.device).view(tick_count, 1)
    indices = indices - ages_ticks.long().view(1, -1)
    return channels[:, indices.clamp_min(0)] * (indices >= 0).view(1, tick_count, -1, 1).to(
        channels.dtype
    )


def ring_rows(
    history: Tensor, channels: Tensor, ages_ticks: Tensor, tick_index: int
) -> tuple[Tensor, Tensor]:
    """Advance float (episode, depth, channel) history and read (episode, age, channel).

    The history dtype and input units are preserved. Ages are tick offsets.
    """
    history = torch.cat([history[:, 1:], channels.unsqueeze(1).to(history.dtype)], 1)
    depth_ticks = history.shape[1]
    is_available = (ages_ticks.long() <= tick_index).to(history.dtype).view(1, -1, 1)
    return history, history[:, depth_ticks - 1 - ages_ticks.long()] * is_available


def mha(
    attention: nn.MultiheadAttention,
    queries: Tensor,
    keys_values: Tensor,
    is_visible: Tensor | None = None,
    *,
    is_causal: bool = False,
) -> Tensor:
    """Apply attention projections to float (episode, token, embedding) tensors.

    The boolean mask (episode, key token) is True for visible keys.
    Return (episode, query token, embedding) in the projection dtype.
    """
    width, head_count = attention.embed_dim, attention.num_heads
    weight, bias = attention.in_proj_weight, attention.in_proj_bias
    assert bias is not None
    query = functional.linear(queries, weight[:width], bias[:width])
    key = functional.linear(keys_values, weight[width : 2 * width], bias[width : 2 * width])
    value = functional.linear(keys_values, weight[2 * width :], bias[2 * width :])
    episode_count, query_count, key_count = queries.shape[0], queries.shape[1], keys_values.shape[1]
    query, key, value = (
        tensor.reshape(episode_count, -1, head_count, width // head_count).transpose(1, 2)
        for tensor in (query, key, value)
    )
    mask = None if is_visible is None else is_visible.view(episode_count, 1, 1, key_count)
    attended = functional.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, is_causal=is_causal and mask is None
    )
    return attention.out_proj(attended.transpose(1, 2).reshape(episode_count, query_count, width))


class PreNormLayer(nn.Module):
    """Pre-norm attention and ReLU feed-forward layer with PyTorch state keys."""

    def __init__(self, width: int, head_count: int, feedforward_width: int) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, head_count, batch_first=True)
        self.linear1, self.linear2 = nn.Linear(width, feedforward_width), nn.Linear(
            feedforward_width, width
        )
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)

    def _feedforward(self, features: Tensor) -> Tensor:
        return features + self.linear2(functional.relu(self.linear1(self.norm2(features))))

    def forward(
        self, features: Tensor, is_visible: Tensor | None = None, *, is_causal: bool = False
    ) -> Tensor:
        """Transform float (episode, token, embedding), with an optional visible-key mask."""
        normalised = self.norm1(features)
        return self._feedforward(
            features + mha(self.self_attn, normalised, normalised, is_visible, is_causal=is_causal)
        )

    def step(self, features: Tensor, cache: KeyValueCache | None) -> tuple[Tensor, KeyValueCache]:
        """Advance float (episode, 1, embedding) and its causal key/value cache.

        Each cache tensor has shape (episode, head, ticks cached, head width).
        """
        return self.chunk(features, cache)

    def chunk(
        self, features: Tensor, cache: KeyValueCache | None, *, is_efficient: bool = False
    ) -> tuple[Tensor, KeyValueCache]:
        """Advance float (episode, tick, embedding) with a causal key/value cache."""
        attention = self.self_attn
        width, head_count = attention.embed_dim, attention.num_heads
        episode_count, tick_count = features.shape[:2]
        normalised = self.norm1(features)
        query, key, value = functional.linear(
            normalised, attention.in_proj_weight, attention.in_proj_bias
        ).chunk(3, -1)
        query, key, value = (
            tensor.reshape(episode_count, tick_count, head_count, width // head_count).transpose(
                1, 2
            )
            for tensor in (query, key, value)
        )
        if cache is not None:
            key, value = torch.cat([cache[0], key], 2), torch.cat([cache[1], value], 2)
        # A rectangular causal mask must align the queries with the newest keys.
        mask = None
        if tick_count > 1 and cache is not None:
            mask = _cached_attention_mask(query, key, is_efficient=is_efficient)
        attended = functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=tick_count > 1 and cache is None
        )
        attended = attention.out_proj(
            attended.transpose(1, 2).reshape(episode_count, tick_count, width)
        )
        return self._feedforward(features + attended), (key, value)


def _cached_attention_mask(query: Tensor, key: Tensor, *, is_efficient: bool) -> Tensor:
    """Align float queries with the newest keys without a dense GPU mask when enabled."""
    if is_efficient:
        from torch.nn.attention.bias import causal_lower_right  # noqa: PLC0415

        return causal_lower_right(query.shape[2], key.shape[2])
    key_ticks = torch.arange(key.shape[2], device=key.device)
    return key_ticks.unsqueeze(0) <= key_ticks[-query.shape[2] :].unsqueeze(1)


class Encoder(nn.Module):
    """Stack attention layers under the original TransformerEncoder key path."""

    def __init__(self, layers: Iterable[PreNormLayer]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(
        self, features: Tensor, is_visible: Tensor | None = None, *, is_causal: bool = False
    ) -> Tensor:
        """Transform float (episode, token, embedding), preserving its axes."""
        for layer in self.layers:
            features = layer(features, is_visible, is_causal=is_causal)
        return features

===== FILE deep/s2/networks/chunk.py =====
"""Clock inputs for chunks of a continuous stream."""

from dataclasses import dataclass

import torch
from torch import Tensor

from deep.s2.networks.age import TICK_PERIOD_S, age_seconds


@dataclass(frozen=True)
class ChunkClock:
    """Starting tick and optional recorded clock for a chunk.

    elapsed_s and periods_s are float32 seconds, (tick,) for one clock shared by the batch or
    (episode, tick) for padded stitched batches whose sequences have their own clocks.
    """

    start_tick: int = 0
    elapsed_s: Tensor | None = None
    periods_s: Tensor | None = None
    dropout_mask: Tensor | None = None

    def times_s(self, channels: Tensor) -> Tensor:
        """Return (tick,) or (episode, tick) float32 seconds for (episode, tick, channel) input."""
        if self.elapsed_s is not None:
            return self.elapsed_s
        return (
            torch.arange(
                self.start_tick,
                self.start_tick + channels.shape[1],
                device=channels.device,
                dtype=torch.float32,
            )
            * TICK_PERIOD_S
        )

    def log_age(self, channels: Tensor, age_mode: str) -> Tensor:
        """Return unitless float32 log age (episode, tick, 1) for the chunk."""
        age = torch.log1p(age_seconds(self.times_s(channels), age_mode))
        if age.dim() == 2:  # one clock per sequence
            return age.unsqueeze(-1)
        return age.view(1, -1, 1).expand(channels.shape[0], -1, 1)

===== FILE deep/s2/networks/config.py =====
"""Network configuration with the field names stored in Stage 2 checkpoints."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Self

from torch import nn

ACTIVATIONS = {"elu": nn.ELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}
LOG_SIGMA_RANGE = (-7.0, 5.0)


@dataclass(frozen=True)
class GuesserConfig:
    """Feature, head and architecture options shared by Stage 2 models."""

    n_in: int
    n_ch: int
    kinds: list[str]
    slices: dict[str, tuple[int, int]]
    n_raw: int = 10
    n_thin: int = 8
    hidden: tuple[int, ...] = (256, 128)
    act: str = "elu"
    arch: str = "mlp"
    h2_filters: int = 0
    h2_kernels: tuple[int, ...] = (2, 3, 5)
    h5_summary: int = 0
    h5_hidden: int = 128
    h5_weight: float = 0.5
    mdn: int = 0
    learned_fill: bool = False
    attn_d: int = 64
    attn_head_hidden: int = 64
    temporal: str = ""
    gru_hidden: int = 64
    ema_fades: tuple[float, ...] = (1.0, 3.0)
    n_next: int = 38
    n_act: int = 16
    sigma_floor: list[float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, saved_fields: Mapping[str, Any]) -> Self:
        """Read the original checkpoint fields, using defaults for omitted fields."""
        return cls(**saved_fields)

    def to_dict(self) -> dict[str, Any]:
        """Return a detached copy of the fields under their checkpoint names."""
        return asdict(self)

===== FILE deep/s2/networks/driver_judge.py =====
"""Training-only driver classification with gradient reversal at the trunk."""

import torch
from torch import Tensor, nn


class ReverseGradient(torch.autograd.Function):
    """Pass features forward and multiply their backward gradient by minus strength."""

    @staticmethod
    def forward(context: object, features: Tensor, strength: float) -> Tensor:
        """Return the input features with their original shape and dtype."""
        context.strength = strength
        return features.view_as(features)

    @staticmethod
    def backward(context: object, gradient: Tensor) -> tuple[Tensor, None]:
        """Reverse and scale the feature gradient, leaving the strength fixed."""
        return -context.strength * gradient, None


class DriverJudge(nn.Module):
    """Predict a training driver class at each float trunk feature vector."""

    def __init__(self, trunk_width: int, options: dict) -> None:
        super().__init__()
        self.strength = options["lambda"]
        self.network = nn.Sequential(
            nn.Linear(trunk_width, options["hidden"] or trunk_width),
            nn.ReLU(),
            nn.Linear(options["hidden"] or trunk_width, options["classes"]),
        )

    def forward(self, features: Tensor) -> Tensor:
        """Return driver logits (..., driver) from float features (..., trunk width)."""
        return self.network(ReverseGradient.apply(features, self.strength))

===== FILE deep/s2/networks/evidence.py =====
"""Learned writes and reads for the TCN evidence stores."""

from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.blocks import no_amp
from deep.s2.networks.store_updates import EvidenceState, StoreState, StoreUpdates, evidence_sums

_DEFAULT_UPDATES = StoreUpdates()


class EvidenceStore(nn.Module):
    """Accumulate precision and precision-weighted readings in float32."""

    def __init__(
        self, input_width: int, store_count: int, settings: StoreUpdates = _DEFAULT_UPDATES
    ) -> None:
        super().__init__()
        self.settings = settings
        self.w, self.z = nn.Linear(input_width, store_count), nn.Linear(input_width, store_count)
        with torch.no_grad():
            self.w.bias.fill_(-4.0)  # Start with roughly one unit of precision per second.

    def _evidence(self, features: Tensor) -> EvidenceState:
        weight = functional.softplus(self.w(features.float()))
        return weight, weight * self.z(features.float())

    @staticmethod
    def _read(precision: Tensor, weighted_sum: Tensor) -> Tensor:
        return torch.cat([weighted_sum / precision, precision.rsqrt(), precision.log()], -1)

    @property
    def has_updated_rule(self) -> bool:
        """Whether any switch changes the state update."""
        return any(
            value is not None
            for value in (self.settings.leak_s, self.settings.surprise_k, self.settings.fast_s)
        )

    def forward(self, features: Tensor, *, periods_s: Tensor | None = None) -> Tensor:
        """Read float32 (episode, tick, 3 * store) from (episode, tick, feature)."""
        if self.has_updated_rule:
            return self.updated_chunk(features, None, periods_s)[0]
        with no_amp(features):
            weight, weighted_reading = self._evidence(features)
            return self._read(1.0 + weight.cumsum(1), weighted_reading.cumsum(1))

    def step(self, features: Tensor, state: EvidenceState | None) -> tuple[Tensor, EvidenceState]:
        """Read float32 (episode, 3 * store) and update both (episode, store) sums."""
        with no_amp(features):
            weight, weighted_reading = self._evidence(features)
            precision, weighted_sum = (
                (1.0 + weight, weighted_reading)
                if state is None
                else (state[0] + weight, state[1] + weighted_reading)
            )
            return self._read(precision, weighted_sum), (precision, weighted_sum)

    def chunk(self, features: Tensor, state: EvidenceState | None) -> tuple[Tensor, EvidenceState]:
        """Read float32 (episode, tick, 3 * store) and carry the final evidence sums."""
        with no_amp(features):
            weight, weighted_reading = self._evidence(features)
            precision = weight.cumsum(1)
            weighted_sum = weighted_reading.cumsum(1)
            if state is None:
                precision = 1.0 + precision
            else:
                precision = state[0].unsqueeze(1) + precision
                weighted_sum = state[1].unsqueeze(1) + weighted_sum
            return self._read(precision, weighted_sum), (
                precision[:, -1].detach().clone(),
                weighted_sum[:, -1].detach().clone(),
            )

    def updated_chunk(
        self, features: Tensor, state: StoreState | None, periods_s: Tensor | None
    ) -> tuple[Tensor, StoreState]:
        """Read slow then fast float32 (episode, tick, 3 * store) features."""
        with no_amp(features):
            features = features.float()
            weight, reading = functional.softplus(self.w(features)), self.z(features)
            slow = evidence_sums(
                weight, reading, None if state is None else state[0], periods_s, self.settings
            )
            reads = self._read(*slow)
            fast_state = None
            if self.settings.fast_s is not None:
                fast_settings = replace(self.settings, leak_s=self.settings.fast_s, leak_columns=())
                fast = evidence_sums(
                    weight, reading, None if state is None else state[1], periods_s, fast_settings
                )
                reads = torch.cat((reads, self._read(*fast)), -1)
                fast_state = self._carry(fast)
            return reads, (self._carry(slow), fast_state)

    @staticmethod
    def _carry(sums: EvidenceState) -> EvidenceState:
        precision, weighted_sum = sums
        return precision[:, -1].detach().clone(), weighted_sum[:, -1].detach().clone()

===== FILE deep/s2/networks/fades.py =====
"""Fade method B readout from the H1 first layer."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from deep.s1.frame_layout import FADE_BANK_S


def t_eff_from_bank(
    first_layer_weight: ArrayLike,
    channel_count: int,
    raw_frame_count: int,
    thinned_frame_count: int,
    bank_s: Sequence[float] = FADE_BANK_S,
) -> tuple[float, list[float]]:
    """Return effective time constant in seconds and absolute weight mass per fade.

    First-layer weights are float (hidden feature, input feature). Fade columns
    follow the raw and thinned frame columns in fade-major order.
    """
    weights = np.abs(np.asarray(first_layer_weight))
    start = channel_count * (raw_frame_count + thinned_frame_count)
    mass = np.array(
        [
            weights[:, start + index * channel_count : start + (index + 1) * channel_count].sum()
            for index in range(len(bank_s))
        ]
    )
    return float(np.sum(mass * np.array(bank_s)) / max(mass.sum(), 1e-12)), mass.tolist()

===== FILE deep/s2/networks/gru.py =====
"""Multi-timescale GRU registry arms."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.base import Base, rounded_width, scale_of
from deep.s2.networks.blocks import TICK_PERIOD_S, CausalConv, age_step, log_age, no_amp
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import mlp


@dataclass(frozen=True)
class GRUOptions:
    """Initial slow update-gate options in units of ticks."""

    slow_keep_ticks: float = 100.0
    is_spread: bool = False


_DEFAULT_GRU_OPTIONS = GRUOptions()


@dataclass(frozen=True)
class GRUState:
    """Convolution history and hidden states for the current episodes."""

    convolution_history: Tensor
    fast_hidden: Tensor | None = None
    slow_hidden: Tensor | None = None


class MTGRU(Base[GRUState]):
    """Run a fast GRU on convolution features and a slow GRU on their combination."""

    def __init__(
        self,
        config: GuesserConfig,
        feature_width: int,
        width_scale: float | None = None,
        options: GRUOptions = _DEFAULT_GRU_OPTIONS,
    ) -> None:
        width_scale = scale_of(config, width_scale)
        stem_width = rounded_width(96 * width_scale)
        fast_width = rounded_width(152 * width_scale)
        slow_width = rounded_width(152 * width_scale)
        super().__init__(config, feature_width, 128)
        self.stem = nn.Linear(config.n_ch + 1, stem_width)
        self.conv = CausalConv(stem_width, stem_width, 5)
        self.fast = nn.GRU(stem_width, fast_width, batch_first=True)
        self.slow = nn.GRU(stem_width + fast_width, slow_width, batch_first=True)
        self.out = mlp((fast_width + slow_width, 128), "elu", include_last_activation=True)
        self._initialise_slow_gate(slow_width, options)

    @torch.no_grad()
    def _initialise_slow_gate(self, slow_width: int, options: GRUOptions) -> None:
        if options.is_spread:
            fades_s = torch.exp(torch.linspace(math.log(0.2), math.log(20.0), slow_width))
            update_bias = torch.log(fades_s / TICK_PERIOD_S - 1.0)
        else:
            update_bias = torch.full((slow_width,), math.log(options.slow_keep_ticks - 1.0))
        # PyTorch adds both bias vectors to the update gate's preactivation.
        for name in ("bias_ih_l0", "bias_hh_l0"):
            bias = getattr(self.slow, name)
            bias[slow_width : 2 * slow_width].copy_(update_bias.to(bias) / 2)

    def _stem_features(self, channels: Tensor, age: Tensor) -> Tensor:
        return functional.gelu(self.stem(torch.cat([channels, age], -1)))

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) with both recurrent timescales."""
        age = log_age(channels.shape[0], channels.shape[1], channels.device, age_mode=self.age_mode)
        features = functional.gelu(self.conv(self._stem_features(channels, age)))
        with no_amp(features):
            # Slow update gates can be close enough to one to round up in reduced precision.
            features = features.float()
            fast, _ = self.fast(features)
            slow, _ = self.slow(torch.cat([features, fast], -1))
        return self.out(torch.cat([fast, slow], -1))

    def zero_state(self, episode_count: int, reference: Tensor) -> GRUState:
        """Clear the convolution history and both GRU hidden states."""
        return GRUState(self.conv.zero_state(episode_count, reference))

    def trunk_step(
        self, channels: Tensor, state: GRUState, tick_index: int
    ) -> tuple[Tensor, GRUState]:
        """Encode a float (episode, channel) tick and advance both GRUs."""
        age = age_step(channels.shape[0], tick_index, channels.device, age_mode=self.age_mode)
        convolved, history = self.conv.step(
            self._stem_features(channels, age), state.convolution_history
        )
        features = functional.gelu(convolved)
        with no_amp(features):
            features = features.float().unsqueeze(1)
            fast, fast_hidden = self.fast(features, state.fast_hidden)
            slow, slow_hidden = self.slow(torch.cat([features, fast], -1), state.slow_hidden)
        return self.out(torch.cat([fast, slow], -1)[:, 0]), GRUState(
            history, fast_hidden, slow_hidden
        )


class MTGRUSpread(MTGRU):
    """Initialise slow GRU fades evenly in log space from 0.2 to 20 seconds."""

    def __init__(
        self, config: GuesserConfig, feature_width: int, width_scale: float | None = None
    ) -> None:
        super().__init__(config, feature_width, width_scale, GRUOptions(is_spread=True))

===== FILE deep/s2/networks/h1.py =====
"""H1 feature models with time filters, learned fill and next-frame decoding."""

from collections.abc import Iterable
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_attention import Attention
from deep.s2.networks.h1_parts import (
    HeadOutputs,
    Heads,
    Predictions,
    Scalers,
    head_indices,
    mlp,
    to_units,
)


class Core(nn.Module):
    """Project normalised features through the H1 MLP and its optional H2 and H5 paths."""

    def __init__(self, config: GuesserConfig) -> None:
        super().__init__()
        self.config = config
        input_width = config.n_in
        self.raw_slice = config.slices.get("F1")
        if config.h2_filters and self.raw_slice:
            self.convs = nn.ModuleList(
                nn.Conv1d(config.n_ch, config.h2_filters, kernel) for kernel in config.h2_kernels
            )
            input_width += sum(
                config.h2_filters * (config.n_raw - kernel + 1) for kernel in config.h2_kernels
            )
        else:
            self.convs = None
        self.trunk = mlp(
            (input_width,) + tuple(config.hidden), config.act, include_last_activation=True
        )
        self.heads = Heads(config.hidden[-1], config.kinds, config.mdn)
        if config.h5_summary:
            self.summary = nn.Linear(config.hidden[-1], config.h5_summary)
            gauss_count = config.kinds.count("gauss")
            decoder_width = (
                (config.n_ch if self.raw_slice else 0)
                + config.n_act
                + gauss_count
                + config.h5_summary
            )
            self.decoder = mlp((decoder_width, config.h5_hidden, config.n_next), config.act)
        else:
            self.summary = None

    def _filtered_features(self, features: Tensor) -> Iterable[Tensor]:
        if self.convs is None:
            return [features]
        raw_start, raw_stop = cast(tuple[int, int], self.raw_slice)
        frames = (
            features[..., raw_start:raw_stop]
            .reshape(-1, self.config.n_raw, self.config.n_ch)
            .transpose(1, 2)
        )
        return [features.reshape(-1, features.shape[-1])] + [
            functional.elu(convolution(frames)).flatten(1) for convolution in self.convs
        ]

    def _decode(
        self, features: Tensor, summary: Tensor, means: Tensor, actions: Tensor | None
    ) -> Tensor:
        parts = [summary, means]
        if self.raw_slice:
            raw_stop = self.raw_slice[1]
            newest = features.reshape(-1, features.shape[-1])[
                :, raw_stop - self.config.n_ch : raw_stop
            ]
            parts.insert(0, newest)
        if actions is None:
            actions = torch.zeros(summary.shape[0], self.config.n_act, device=summary.device)
        parts.insert(1, actions.reshape(summary.shape[0], -1))
        return self.decoder(torch.cat(parts, -1))

    def forward(self, features: Tensor, actions: Tensor | None = None) -> HeadOutputs:
        """Return float heads and optional summary and next frame from (sample, feature).

        Inputs and outputs are standardised. The action input is (sample, action).
        """
        hidden = self.trunk(torch.cat(tuple(self._filtered_features(features)), -1))
        output = self.heads(hidden)
        if self.summary is not None:
            summary = self.summary(hidden)
            output["summary"] = summary
            output["next"] = self._decode(features, summary, output["mu"], actions)
        return output


class Guesser(nn.Module):
    """Scale physical features and run the H1 MLP or cross-attention model."""

    def __init__(self, config: GuesserConfig) -> None:
        super().__init__()
        self.config = config
        self.sc = Scalers(config.n_in, len(config.kinds), config.n_next, config.n_act)
        self.gauss_indices = head_indices(config.kinds, "gauss")
        self.bern_indices = head_indices(config.kinds, "bern")
        if config.learned_fill:
            if not {"mask", "F1", "F2"}.issubset(config.slices):
                raise ValueError("learned_fill needs use_mask and both F1 and F2")
            mask_start, mask_stop = config.slices["mask"]
            self.fill_param = nn.Parameter(torch.zeros(mask_stop - mask_start, config.n_ch))
        self.core: Core | Attention
        if config.arch == "mlp":
            self.core = Core(config)
        elif config.arch == "attention":
            self.core = Attention(config)
        else:
            raise ValueError(config.arch)

    def normalise_features(self, features: Tensor) -> Tensor:
        """Return standardised float (sample, feature), preserving binary mask values."""
        normalised = ((features - self.sc.x_m) / self.sc.x_s).clamp(-10, 10)
        mask_slice = self.config.slices.get("mask")
        if mask_slice is not None:
            mask_start, mask_stop = mask_slice
            mask = features[:, mask_start:mask_stop]
            normalised = torch.cat(
                [normalised[:, :mask_start], mask, normalised[:, mask_stop:]], -1
            )
            if self.config.learned_fill:
                normalised = self._learned_fill(normalised, mask)
        return normalised

    def _learned_fill(self, features: Tensor, mask: Tensor) -> Tensor:
        row_start = self.config.slices["F1"][0]
        row_count = mask.shape[1]
        row_stop = row_start + row_count * self.config.n_ch
        rows = features[:, row_start:row_stop].reshape(-1, row_count, self.config.n_ch)
        mask = mask.unsqueeze(-1)
        rows = mask * rows + (1 - mask) * self.fill_param
        return torch.cat([features[:, :row_start], rows.flatten(1), features[:, row_stop:]], -1)

    def forward(self, features: Tensor, actions: Tensor | None = None) -> HeadOutputs:
        """Predict standardised float heads from float (sample, feature) in physical units."""
        normalised_actions = None if actions is None else (actions - self.sc.a_m) / self.sc.a_s
        return self.core(self.normalise_features(features), normalised_actions)

    @torch.no_grad()
    def predict(self, features: Tensor, actions: Tensor | None = None) -> Predictions:
        """Predict float (sample, head) in physical units and unitless probabilities."""
        return to_units(self, self.forward(features, actions))

===== FILE deep/s2/networks/h1_attention.py =====
"""H1 cross-attention over frame tokens with a query per target."""

import math

import torch
from torch import Tensor, nn

from deep.s2.networks.config import LOG_SIGMA_RANGE, GuesserConfig
from deep.s2.networks.h1_parts import HeadOutputs, head_indices, mlp


class Attention(nn.Module):
    """Read F1, F2 and F3 frame tokens with one learned query per head."""

    def __init__(self, config: GuesserConfig) -> None:
        super().__init__()
        self.config = config
        width = config.attn_d
        self.rows: list[tuple[int, int]] = []
        for name in ("F1", "F2", "F3"):
            if name in config.slices:
                start, stop = config.slices[name]
                self.rows.extend(
                    (start + row_index * config.n_ch, start + (row_index + 1) * config.n_ch)
                    for row_index in range((stop - start) // config.n_ch)
                )
        self.count_slice = config.slices.get("count")
        has_history = "F1" in config.slices and "F2" in config.slices
        self.mask_slice = config.slices.get("mask") if has_history else None
        self.key, self.val = nn.Linear(config.n_ch, width), nn.Linear(config.n_ch, width)
        self.pos = nn.Parameter(torch.zeros(len(self.rows), width))
        head_count = len(config.kinds)
        self.q = nn.Parameter(torch.randn(head_count, width) / math.sqrt(width))
        self.guess_emb = nn.Parameter(torch.zeros(head_count, width))
        input_width = width + (1 if self.count_slice else 0)
        self.head = mlp((input_width, config.attn_head_hidden, 2), config.act)

    def _mask_history(self, logits: Tensor, features: Tensor) -> Tensor:
        if self.mask_slice is None:
            return logits
        mask_start, mask_stop = self.mask_slice
        history_is_real = features[:, mask_start:mask_stop] > 0.5
        # The mask covers F1 and F2. F3 tokens are always visible.
        is_real = torch.cat(
            [
                history_is_real,
                torch.ones(
                    history_is_real.shape[0],
                    len(self.rows) - history_is_real.shape[1],
                    dtype=torch.bool,
                    device=history_is_real.device,
                ),
            ],
            1,
        )
        return logits.masked_fill(~is_real.unsqueeze(1), float("-inf"))

    def forward(self, features: Tensor, actions: Tensor | None = None) -> HeadOutputs:
        """Return float standardised (sample, head) values and (sample, head, token) weights."""
        tokens = torch.stack([features[:, start:stop] for start, stop in self.rows], 1)
        keys, values = self.key(tokens) + self.pos, self.val(tokens) + self.pos
        logits = torch.einsum("kd,btd->bkt", self.q, keys) / math.sqrt(self.config.attn_d)
        weights = self._mask_history(logits, features).softmax(-1)
        readout = torch.einsum("bkt,btd->bkd", weights, values) + self.guess_emb
        if self.count_slice:
            count_start, count_stop = self.count_slice
            counts = (
                features[:, count_start:count_stop].unsqueeze(1).expand(-1, readout.shape[1], -1)
            )
            readout = torch.cat([readout, counts], -1)
        output = self.head(readout)
        gauss_indices = head_indices(self.config.kinds, "gauss")
        bern_indices = head_indices(self.config.kinds, "bern")
        return {
            "mu": output[:, gauss_indices, 0],
            "logsig": output[:, gauss_indices, 1].clamp(*LOG_SIGMA_RANGE),
            "logsig_raw": output[:, gauss_indices, 1],
            "logit": output[:, bern_indices, 0],
            "alpha": weights,
        }

===== FILE deep/s2/networks/h1_legacy.py =====
"""Retired H3 GRU and fade-method C models retained for existing checks."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1 import Core
from deep.s2.networks.h1_parts import HeadOutputs, Predictions, Scalers, head_indices, to_units


class LearnedEMA(nn.Module):
    """Learn a bias-corrected exponential average per time constant and channel."""

    def __init__(
        self, channel_count: int, fades_s: Sequence[float], tick_period_s: float = 0.02
    ) -> None:
        super().__init__()
        keeps = torch.tensor([math.exp(-tick_period_s / fade_s) for fade_s in fades_s])
        keeps = keeps.unsqueeze(1).repeat(1, channel_count)
        self.theta = nn.Parameter(torch.log(keeps / (1 - keeps)))

    def fades_s(self, tick_period_s: float = 0.02) -> Tensor:
        """Return float time constants in seconds with shape (fade, channel)."""
        return -tick_period_s / torch.log(torch.sigmoid(self.theta))

    def forward(self, channels: Tensor) -> Tensor:
        """Average float (episode, tick, channel) into (episode, tick, fade * channel)."""
        keeps = torch.sigmoid(self.theta)
        state = torch.zeros(channels.shape[0], *keeps.shape, device=channels.device)
        averages = []
        keep_power = torch.ones_like(keeps)
        for tick_index in range(channels.shape[1]):
            state = keeps * state + (1 - keeps) * channels[:, tick_index].unsqueeze(1)
            keep_power = keep_power * keeps
            averages.append((state / (1 - keep_power)).flatten(1))
        return torch.stack(averages, 1)


class SequenceGuesser(nn.Module):
    """Retired H1 variant replacing F3 with a GRU (H3) or learned fades (method C).

    Existing size, guesser and P1 checks still instantiate this path.
    """

    ch_m: Tensor
    ch_s: Tensor

    def __init__(self, config: GuesserConfig, feature_width: int) -> None:
        super().__init__()
        self.config = config
        self.temporal: nn.GRU | LearnedEMA
        if config.temporal == "gru":
            self.temporal = nn.GRU(config.n_ch, config.gru_hidden, batch_first=True)
            temporal_width = config.gru_hidden
        elif config.temporal == "ema":
            self.temporal = LearnedEMA(config.n_ch, config.ema_fades)
            temporal_width = config.n_ch * len(config.ema_fades)
        else:
            raise ValueError(config.temporal)
        slices = dict(config.slices)
        slices["F3"] = (feature_width, feature_width + temporal_width)
        slices.pop("count", None)
        self.core = Core(
            GuesserConfig.from_dict(
                {**config.to_dict(), "n_in": feature_width + temporal_width, "slices": slices}
            )
        )
        self.sc = Scalers(feature_width, len(config.kinds), config.n_next, config.n_act)
        self.register_buffer("ch_m", torch.zeros(config.n_ch))
        self.register_buffer("ch_s", torch.ones(config.n_ch))
        self.gauss_indices = head_indices(config.kinds, "gauss")
        self.bern_indices = head_indices(config.kinds, "bern")

    def forward(
        self, features: Tensor, channels: Tensor, actions: Tensor | None = None
    ) -> HeadOutputs:
        """Predict standardised float heads (episode, tick, head) from episode histories."""
        episode_count, tick_count = features.shape[:2]
        normalised = ((features - self.sc.x_m) / self.sc.x_s).clamp(-10, 10)
        normalised_channels = (channels - self.ch_m) / self.ch_s
        if self.config.temporal == "gru":
            temporal, _ = self.temporal(normalised_channels)
        else:
            temporal = self.temporal(normalised_channels).clamp(-10, 10)
        joined = torch.cat([normalised, temporal], -1).reshape(episode_count * tick_count, -1)
        normalised_actions = (
            None
            if actions is None
            else ((actions - self.sc.a_m) / self.sc.a_s).reshape(episode_count * tick_count, -1)
        )
        output = self.core(joined, normalised_actions)
        return {
            name: value.reshape(episode_count, tick_count, *value.shape[1:])
            for name, value in output.items()
        }

    @torch.no_grad()
    def predict(
        self, features: Tensor, channels: Tensor, actions: Tensor | None = None
    ) -> Predictions:
        """Predict float (episode, tick, head) in physical units and unitless probabilities."""
        return to_units(self, self.forward(features, channels, actions))

===== FILE deep/s2/networks/h1_parts.py =====
"""Shared heads, scaling and checkpoint utilities for Stage 2 networks."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from deep.s2.networks.config import ACTIVATIONS, LOG_SIGMA_RANGE

if TYPE_CHECKING:
    from deep.s2.losses import LossModel

type HeadOutputs = dict[str, Tensor]
type Predictions = dict[str, Tensor | None]


def mlp(
    widths: Sequence[int], activation: str, *, include_last_activation: bool = False
) -> nn.Sequential:
    """Build a linear stack with the activation between layers."""
    layers = []
    for layer_index in range(len(widths) - 1):
        layers.append(nn.Linear(widths[layer_index], widths[layer_index + 1]))
        if layer_index < len(widths) - 2 or include_last_activation:
            layers.append(ACTIVATIONS[activation]())
    return nn.Sequential(*layers)


def head_indices(kinds: Sequence[str], kind: str) -> list[int]:
    """Return the indices of heads of the requested kind, in config order."""
    return [index for index, head_kind in enumerate(kinds) if head_kind == kind]


class Heads(nn.Module):
    """Project the trunk to Gaussian parameters and Bernoulli logits."""

    def __init__(self, input_width: int, kinds: Sequence[str], mixture_count: int) -> None:
        super().__init__()
        self.gauss_indices = head_indices(kinds, "gauss")
        self.bern_indices = head_indices(kinds, "bern")
        self.mixture_count = mixture_count
        fields_per_gaussian = 3 * mixture_count if mixture_count else 2
        self.lin = nn.Linear(
            input_width, fields_per_gaussian * len(self.gauss_indices) + len(self.bern_indices)
        )

    def add_store_reads(self, gauss_indices: list[int], read_width: int) -> None:
        """Give each routed Gaussian its own weights for its store's float readings."""
        store_count = len(gauss_indices)
        self.store_head_indices = gauss_indices
        self.store_read_width = read_width
        self.store_projections = nn.ModuleList(
            nn.Linear(read_width // store_count, 3 * self.mixture_count or 2, bias=False)
            for _ in gauss_indices
        )

    def _project(self, features: Tensor) -> Tensor:
        if not hasattr(self, "store_projections"):
            return self.lin(features)
        shared, reads = features.split((self.lin.in_features, self.store_read_width), -1)
        projected = self.lin(shared)
        store_count = len(self.store_head_indices)
        store_reads = reads.reshape(*reads.shape[:-1], -1, store_count)
        additions = []
        output_columns = []
        for store_index, (gauss_index, projection) in enumerate(
            zip(self.store_head_indices, self.store_projections, strict=True)
        ):
            additions.append(projection(store_reads[..., store_index]))
            if self.mixture_count:
                field_count = 3 * self.mixture_count
                output_columns.extend(
                    range(gauss_index * field_count, (gauss_index + 1) * field_count)
                )
            else:
                output_columns.extend((gauss_index, gauss_index + len(self.gauss_indices)))
        columns = torch.tensor(output_columns, device=features.device)
        return projected.index_add(-1, columns, torch.cat(additions, -1))

    def forward(self, features: Tensor) -> HeadOutputs:
        """Return float head tensors (..., head), in standardised units.

        Mixture components have shape (..., Gaussian head, component).
        The leading axes match the float input (..., trunk feature).
        """
        projected = self._project(features)
        gauss_count = len(self.gauss_indices)
        if self.mixture_count:
            mixture_width = 3 * self.mixture_count * gauss_count
            mixture = projected[..., :mixture_width].reshape(
                *projected.shape[:-1], gauss_count, 3, self.mixture_count
            )
            logits, means, raw_log_sigma = (
                mixture[..., 0, :],
                mixture[..., 1, :],
                mixture[..., 2, :],
            )
            log_sigma = raw_log_sigma.clamp(*LOG_SIGMA_RANGE)
            probability = logits.softmax(-1)
            mean = (probability * means).sum(-1)
            variance = (probability * (log_sigma.exp() ** 2 + means**2)).sum(-1) - mean**2
            return {
                "logit_pi": logits,
                "mu_m": means,
                "logsig_m_raw": raw_log_sigma,
                "logsig_m": log_sigma,
                "mu": mean,
                "logsig": 0.5 * variance.clamp_min(1e-12).log(),
                "logit": projected[..., mixture_width:],
            }
        raw_log_sigma = projected[..., gauss_count : 2 * gauss_count]
        return {
            "mu": projected[..., :gauss_count],
            "logsig": raw_log_sigma.clamp(*LOG_SIGMA_RANGE),
            "logsig_raw": raw_log_sigma,
            "logit": projected[..., 2 * gauss_count :],
        }


@dataclass(frozen=True)
class ScalerSamples:
    """Float arrays (sample, field) in the original units of each column.

    The optional bool array (sample,) identifies real next-frame targets.
    """

    features: NDArray[np.floating]
    labels: NDArray[np.floating]
    next_frames: NDArray[np.floating]
    actions: NDArray[np.floating]
    has_next_frame: NDArray[np.bool_] | None = None


class Scalers(nn.Module):
    """Fit and store per-column means, scales and calibration as buffers."""

    x_m: Tensor
    x_s: Tensor
    y_m: Tensor
    y_s: Tensor
    nx_m: Tensor
    nx_s: Tensor
    a_m: Tensor
    a_s: Tensor
    calib: Tensor
    logit_shift: Tensor

    def __init__(
        self, feature_count: int, head_count: int, next_frame_width: int, action_count: int
    ) -> None:
        super().__init__()
        for name, width in (
            ("x", feature_count),
            ("y", head_count),
            ("nx", next_frame_width),
            ("a", action_count),
        ):
            self.register_buffer(f"{name}_m", torch.zeros(width))
            self.register_buffer(f"{name}_s", torch.ones(width))
        self.register_buffer("calib", torch.ones(head_count))
        self.register_buffer("logit_shift", torch.zeros(head_count))

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        # Torch supplies load metadata and error lists to the inherited hook.
        shift_key = prefix + "logit_shift"
        if shift_key not in state_dict:
            # Checkpoints before calibration of Bernoulli logits used zero shift.
            state_dict[shift_key] = torch.zeros_like(self.logit_shift)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def fit(self, samples: ScalerSamples, kinds: Sequence[str]) -> None:
        """Fit from real samples, keeping Bernoulli labels in their original units."""
        next_frames = samples.next_frames
        if samples.has_next_frame is not None:
            has_next_frame = np.asarray(samples.has_next_frame, bool)[:, None]
            next_frames = np.where(has_next_frame & np.isfinite(next_frames), next_frames, np.nan)
        for name, values in (("x", samples.features), ("nx", next_frames), ("a", samples.actions)):
            with np.errstate(all="ignore"), warnings.catch_warnings():
                # An unobserved feature should keep the identity scaler.
                warnings.simplefilter("ignore", RuntimeWarning)
                mean, deviation = np.nanmean(values, 0), np.nanstd(values, 0)
            getattr(self, f"{name}_m").copy_(torch.tensor(np.nan_to_num(mean, nan=0.0)))
            getattr(self, f"{name}_s").copy_(
                torch.tensor(np.nan_to_num(deviation, nan=1.0)).clamp_min(1e-6)
            )
        labels = samples.labels
        gauss_indices = head_indices(kinds, "gauss")
        mean, deviation = np.zeros(labels.shape[1]), np.ones(labels.shape[1])
        mean[gauss_indices] = np.nanmean(labels[:, gauss_indices], 0)
        deviation[gauss_indices] = np.maximum(np.nanstd(labels[:, gauss_indices], 0), 1e-6)
        self.y_m.copy_(torch.tensor(mean))
        self.y_s.copy_(torch.tensor(deviation))


def to_units(model: "LossModel", output: HeadOutputs) -> Predictions:
    """Return floating head predictions (..., head) in their original units.

    Gaussian sigma retains its physical floor after calibration. Bernoulli
    probabilities apply the checkpoint's unitless logit correction.
    """
    # Losses import the head layout and scaler types during initialisation.
    from deep.s2.losses import _floored, _physical_sigma_floor  # noqa: PLC0415

    scalers = model.sc
    gauss_indices, bern_indices = model.gauss_indices, model.bern_indices
    mean = output["mu"] * scalers.y_s[gauss_indices] + scalers.y_m[gauss_indices]
    sigma = (
        _floored(model, output["logsig"], raw=output.get("logsig_raw")).exp()
        * scalers.y_s[gauss_indices]
        * scalers.calib[gauss_indices]
    )
    floor = _physical_sigma_floor(model)
    if floor is not None:
        sigma = torch.maximum(sigma, floor.to(sigma.dtype))
    probability = torch.sigmoid(output["logit"] + scalers.logit_shift[bern_indices])
    return {"mu": mean, "sigma": sigma, "p": probability, "summary": output.get("summary")}


def set_logit_shift(model: "LossModel", shift: Tensor | Sequence[float]) -> None:
    """Store the unitless correction for each Bernoulli head, in model order."""
    buffer = model.sc.logit_shift
    shift_tensor = torch.as_tensor(shift, dtype=buffer.dtype, device=buffer.device).reshape(-1)
    bern_indices = model.bern_indices
    if len(shift_tensor) != len(bern_indices):
        raise ValueError(
            f"logit_shift has {len(shift_tensor)} values for {len(bern_indices)} yes/no heads"
        )
    buffer[bern_indices] = shift_tensor


def migrate_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Move a legacy top-level logit shift to the scaler buffer in place."""
    state_dict, old_shift = checkpoint.get("state_dict", {}), checkpoint.get("logit_shift")
    if old_shift is None:
        return checkpoint
    if "sc.logit_shift" in state_dict:
        raise ValueError(
            "checkpoint has logit_shift both at top level and in the state dict: "
            "which one is right?"
        )
    kinds = checkpoint["cfg"]["kinds"]
    bern_indices = head_indices(kinds, "bern")
    old_shift = torch.as_tensor(old_shift, dtype=torch.float32).reshape(-1)
    if len(old_shift) != len(bern_indices):
        raise ValueError(
            f"checkpoint logit_shift has {len(old_shift)} values "
            f"for {len(bern_indices)} yes/no heads"
        )
    shift = torch.zeros(len(kinds))
    shift[bern_indices] = old_shift
    state_dict["sc.logit_shift"] = shift
    checkpoint.pop("logit_shift")
    return checkpoint

===== FILE deep/s2/networks/h1_sequence.py =====
"""Streaming H1 reference arm used by the Stage 2 trainer."""

import torch
from torch import Tensor

from deep.s1.history import HistoryConfig
from deep.s2.networks.base import Base
from deep.s2.networks.blocks import fades_step, gather_rows, ring_rows, slow_fades
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import mlp
from deep.s2.networks.tokens import HistoryState


class H1Sequence(Base[HistoryState]):
    """Run the H1 MLP on normalised history rows, slow averages and the history mask."""

    row_age: Tensor

    def __init__(self, config: GuesserConfig, feature_width: int) -> None:
        super().__init__(config, feature_width, tuple(config.hidden)[-1])
        ages_ticks = HistoryConfig(
            raw_frame_count=config.n_raw,
            thinned_frame_count=config.n_thin,
            thin_every_ticks=config.extra.get("thin_every", 5),
        ).frame_ages
        self.register_buffer("row_age", torch.tensor(ages_ticks, dtype=torch.float32))
        self.fades_s = tuple(float(fade_s) for fade_s in config.extra.get("fades_s", (1.0, 3.0)))
        self.history_depth_ticks = max(ages_ticks) + 1
        input_width = (
            len(ages_ticks) * config.n_ch + len(self.fades_s) * config.n_ch + len(ages_ticks)
        )
        self.net = mlp(
            (input_width,) + tuple(config.hidden), config.act, include_last_activation=True
        )

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) with the H1 history features."""
        episode_count, tick_count, _ = channels.shape
        rows = gather_rows(channels, self.row_age).reshape(episode_count, tick_count, -1)
        averages = slow_fades(channels, self.fades_s, is_scan_enabled=self.is_scan_enabled).to(
            channels.dtype
        )
        ticks = torch.arange(tick_count, device=channels.device, dtype=torch.float32).view(
            tick_count, 1
        )
        mask = (self.row_age.view(1, -1) <= ticks).to(channels.dtype)
        mask = mask.unsqueeze(0).expand(episode_count, tick_count, -1)
        return self.net(torch.cat([rows, averages, mask], -1))

    def zero_state(self, episode_count: int, reference: Tensor) -> HistoryState:
        """Create the empty frame ring for the given episodes."""
        return HistoryState(
            reference.new_zeros(episode_count, self.history_depth_ticks, self.config.n_ch)
        )

    def trunk_step(
        self, channels: Tensor, state: HistoryState, tick_index: int
    ) -> tuple[Tensor, HistoryState]:
        """Encode a float (episode, channel) tick and update history and fades."""
        ring, rows = ring_rows(state.ring, channels, self.row_age, tick_index)
        fades, averages = fades_step(state.fades, channels, tick_index, self.fades_s)
        mask = (
            (self.row_age <= tick_index)
            .to(channels.dtype)
            .view(1, -1)
            .expand(channels.shape[0], -1)
        )
        features = self.net(
            torch.cat([rows.flatten(1).to(channels.dtype), averages.to(channels.dtype), mask], -1)
        )
        return features, HistoryState(ring, fades)

===== FILE deep/s2/networks/lru.py =====
"""Gated diagonal-recurrence arms."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.base import Base, rounded_width, scale_of
from deep.s2.networks.blocks import TICK_PERIOD_S, CausalConv, age_step, log_age, no_amp, recurrence
from deep.s2.networks.chunk import ChunkClock
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import mlp
from deep.s2.networks.store_updates import positive_option


@dataclass(frozen=True)
class GateOptions:
    """Dimensionless input-gate exponent and initial reading."""

    exponent: float = 8.0
    initial_reading: float = 0.5


_DEFAULT_GATE_OPTIONS = GateOptions()


@dataclass(frozen=True)
class LRUState:
    """Convolution history and recurrent drive for a single block."""

    convolution_history: Tensor
    recurrent_hidden: Tensor | None = None


class LRUBlock(nn.Module):
    """Use an input gate to vary log-uniform initial time constants of 0.2 to 20 s."""

    def __init__(
        self,
        width: int,
        feedforward_width: int,
        gate: GateOptions = _DEFAULT_GATE_OPTIONS,
        *,
        keep_cap_s: float | None = None,
    ) -> None:
        super().__init__()
        self.conv = CausalConv(width, width, 4, groups=width)
        self.gate_a, self.gate_i = nn.Linear(width, width), nn.Linear(width, width)
        fades_s = torch.exp(torch.empty(width).uniform_(math.log(0.2), math.log(20.0)))
        keep = torch.exp(-TICK_PERIOD_S / fades_s) ** (1.0 / (gate.exponent * gate.initial_reading))
        self.log_lam = nn.Parameter(torch.log(keep / (1 - keep)))
        self.gate_exponent = gate.exponent
        self.keep_cap_s = keep_cap_s
        if gate.initial_reading != 0.5:
            with torch.no_grad():
                self.gate_a.bias.add_(math.log(gate.initial_reading / (1 - gate.initial_reading)))
        self.ffn = mlp((width, feedforward_width, width), "elu")
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)

    def log_coeffs(
        self, features: Tensor, *, periods_s: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return float32 log keep and drive, both shaped like the input (..., feature)."""
        with no_amp(features):
            features = features.float()
            log_keep = (
                self.gate_exponent
                * torch.sigmoid(self.gate_a(features))
                * functional.logsigmoid(self.log_lam.float())
            ).clamp(max=-1e-6)
            if self.keep_cap_s is not None:
                if periods_s is None:
                    raise ValueError("recorded tick periods are required for the LRU keep cap")
                log_keep = torch.minimum(log_keep, -periods_s.unsqueeze(-1) / self.keep_cap_s)
            # expm1 preserves the drive scale for keeps very close to one.
            drive = (
                torch.sqrt((-torch.expm1(2 * log_keep)).clamp_min(1e-12))
                * torch.sigmoid(self.gate_i(features))
                * features
            )
            return log_keep, drive

    def coeffs(self, features: Tensor, *, periods_s: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return float32 keep and drive, both shaped like the input (..., feature)."""
        log_keep, drive = self.log_coeffs(features, periods_s=periods_s)
        return log_keep.exp(), drive

    def _feedforward(self, features: Tensor) -> Tensor:
        return features + self.ffn(self.n2(features))

    def forward(self, features: Tensor, *, is_scan_enabled: bool = True) -> Tensor:
        """Transform float (episode, tick, feature), preserving its axes."""
        log_keep, drive = self.log_coeffs(self.conv(self.n1(features)))
        return self._feedforward(
            features + recurrence(None, drive, log_keep=log_keep, is_scan_enabled=is_scan_enabled)
        )

    def zero_state(self, episode_count: int, reference: Tensor) -> LRUState:
        """Clear convolution and recurrence histories for the given episodes."""
        return LRUState(self.conv.zero_state(episode_count, reference))

    def step(self, features: Tensor, state: LRUState) -> tuple[Tensor, LRUState]:
        """Transform float (episode, feature) and return the updated histories."""
        convolved, history = self.conv.step(self.n1(features), state.convolution_history)
        log_keep, drive = self.log_coeffs(convolved)
        with no_amp(drive):
            # Updating by the change in the keep avoids rounding the keep to one.
            hidden = state.recurrent_hidden
            hidden = drive if hidden is None else hidden + torch.expm1(log_keep) * hidden + drive
        return self._feedforward(features + hidden), LRUState(history, hidden)

    def chunk(
        self,
        features: Tensor,
        state: LRUState,
        *,
        is_scan_enabled: bool,
        periods_s: Tensor | None = None,
    ) -> tuple[Tensor, LRUState]:
        """Transform float (episode, tick, feature), carrying detached histories."""
        convolved, history = self.conv.chunk(self.n1(features), state.convolution_history)
        log_keep, drive = self.log_coeffs(convolved, periods_s=periods_s)
        hidden = recurrence(
            None, drive, state.recurrent_hidden, log_keep=log_keep, is_scan_enabled=is_scan_enabled
        )
        return self._feedforward(features + hidden), LRUState(
            history.detach().contiguous(), hidden[:, -1].detach().clone()
        )


class LRU(Base[list[LRUState]]):
    """Three gated diagonal-recurrence blocks with a readout from the first and last."""

    def __init__(
        self,
        config: GuesserConfig,
        feature_width: int,
        width_scale: float | None = None,
        gate: GateOptions = _DEFAULT_GATE_OPTIONS,
    ) -> None:
        width_scale = scale_of(config, width_scale)
        width, feedforward_width = rounded_width(150 * width_scale), rounded_width(
            224 * width_scale
        )
        super().__init__(config, feature_width, 128)
        self.stem = nn.Linear(config.n_ch + 1, width)
        keep_cap_s = positive_option(config.extra.get("lru_keep_cap_s"), "lru_keep_cap_s")
        self.blocks = nn.ModuleList(
            LRUBlock(width, feedforward_width, gate, keep_cap_s=keep_cap_s) for _ in range(3)
        )
        self.out = mlp((2 * width, 128), "elu", include_last_activation=True)

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) with the diagonal recurrences."""
        features = self.stem(
            torch.cat(
                [
                    channels,
                    log_age(
                        channels.shape[0],
                        channels.shape[1],
                        channels.device,
                        age_mode=self.age_mode,
                    ),
                ],
                -1,
            )
        )
        first = self.blocks[0](features, is_scan_enabled=self.is_scan_enabled)
        middle = self.blocks[1](first, is_scan_enabled=self.is_scan_enabled)
        last = self.blocks[2](middle, is_scan_enabled=self.is_scan_enabled)
        return self.out(torch.cat([first, last], -1))

    def zero_state(self, episode_count: int, reference: Tensor) -> list[LRUState]:
        """Clear the recurrent and convolution histories for each block."""
        blocks = cast(Sequence[LRUBlock], self.blocks)
        return [block.zero_state(episode_count, reference) for block in blocks]

    def trunk_step(
        self, channels: Tensor, state: list[LRUState], tick_index: int
    ) -> tuple[Tensor, list[LRUState]]:
        """Encode a float (episode, channel) tick and advance the three blocks."""
        age = age_step(channels.shape[0], tick_index, channels.device, age_mode=self.age_mode)
        features = self.stem(torch.cat([channels, age], -1))
        blocks = cast(Sequence[LRUBlock], self.blocks)
        first, first_state = blocks[0].step(features, state[0])
        middle, middle_state = blocks[1].step(first, state[1])
        last, last_state = blocks[2].step(middle, state[2])
        return self.out(torch.cat([first, last], -1)), [first_state, middle_state, last_state]

    @property
    def supports_chunks(self) -> bool:
        """Allow causal chunks with convolution and diagonal recurrence histories."""
        return True

    def trunk_chunk(
        self, channels: Tensor, state: list[LRUState], clock: ChunkClock
    ) -> tuple[Tensor, list[LRUState]]:
        """Encode float (episode, tick, channel) with detached outgoing histories."""
        features = self.stem(torch.cat([channels, clock.log_age(channels, self.age_mode)], -1))
        blocks = cast(Sequence[LRUBlock], self.blocks)
        options = {"is_scan_enabled": self.is_scan_enabled, "periods_s": clock.periods_s}
        first, first_state = blocks[0].chunk(features, state[0], **options)
        middle, middle_state = blocks[1].chunk(first, state[1], **options)
        last, last_state = blocks[2].chunk(middle, state[2], **options)
        return self.out(torch.cat([first, last], -1)), [first_state, middle_state, last_state]


class LRUWide(LRU):
    """Allow the input gate to speed up the initial fades by up to a factor of four."""

    def __init__(
        self, config: GuesserConfig, feature_width: int, width_scale: float | None = None
    ) -> None:
        super().__init__(config, feature_width, width_scale, GateOptions(16.0, 0.25))

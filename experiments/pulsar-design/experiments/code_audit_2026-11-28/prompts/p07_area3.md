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

===== FILE deep/s2/networks/mlp.py =====
"""Five-frame MLP baseline."""

import torch
from torch import Tensor

from deep.s2.networks.base import Base, rounded_width, scale_of
from deep.s2.networks.blocks import age_step, gather_rows, log_age, ring_rows
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import mlp


class MLP5(Base[Tensor]):
    """Read the five newest frames and log episode age."""

    FRAME_COUNT = 5
    row_age: Tensor

    def __init__(
        self, config: GuesserConfig, feature_width: int, width_scale: float | None = None
    ) -> None:
        width_scale = scale_of(config, width_scale)
        hidden_widths = tuple(rounded_width(width * width_scale) for width in config.hidden)
        super().__init__(config, feature_width, hidden_widths[-1])
        self.register_buffer("row_age", torch.arange(self.FRAME_COUNT, dtype=torch.float32))
        self.net = mlp(
            (self.FRAME_COUNT * config.n_ch + 1,) + hidden_widths,
            config.act,
            include_last_activation=True,
        )

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) using five-frame windows."""
        episode_count, tick_count, _ = channels.shape
        rows = gather_rows(channels, self.row_age).reshape(episode_count, tick_count, -1)
        age = log_age(
            episode_count, tick_count, channels.device, channels.dtype, age_mode=self.age_mode
        )
        return self.net(torch.cat([rows, age], -1))

    def zero_state(self, episode_count: int, reference: Tensor) -> Tensor:
        """Initialise the five-frame window with zero-valued history."""
        return reference.new_zeros(episode_count, self.FRAME_COUNT, self.config.n_ch)

    def trunk_step(self, channels: Tensor, state: Tensor, tick_index: int) -> tuple[Tensor, Tensor]:
        """Encode a float (episode, channel) tick and slide the history window."""
        ring, rows = ring_rows(state, channels, self.row_age, tick_index)
        age = age_step(
            channels.shape[0], tick_index, channels.device, channels.dtype, age_mode=self.age_mode
        )
        return self.net(torch.cat([rows.flatten(1).to(channels.dtype), age], -1)), ring

===== FILE deep/s2/networks/registry.py =====
"""Stage 2 registry and parameter-budget solver."""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import torch

from deep.s2.networks.attention import AttnFull
from deep.s2.networks.base import Base
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.gru import MTGRU, MTGRUSpread
from deep.s2.networks.lru import LRU, LRUWide
from deep.s2.networks.mlp import MLP5
from deep.s2.networks.tcn import TCN, TCNStore
from deep.s2.networks.tokens import Tokens

TARGET, TOL = 400_000, 0.05


@dataclass(frozen=True)
class ArchSpec:
    """Arm class and its participation in the screen and streaming parity gate."""

    model_class: Callable[[GuesserConfig, int, float], Base[Any]]
    is_screened: bool
    requires_parity: bool
    note: str


ARCHS = {
    "tcn": ArchSpec(TCN, True, True, "A: dilated causal convs + 4 slow averages"),
    "tcn_store": ArchSpec(
        TCNStore, True, True, "A + learned evidence stores (b/P, 1/sqrt P, log P)"
    ),
    "mtgru": ArchSpec(MTGRU, True, True, "B: fast GRU -> slow GRU, slow keep 2 s at the start"),
    "mtgru_spread": ArchSpec(MTGRUSpread, True, True, "B with slow fades log-spaced 0.2-20 s"),
    "lru": ArchSpec(LRU, True, True, "C: 3 gated diagonal recurrences (scan), gate range 2x"),
    "lru_wide": ArchSpec(LRUWide, True, True, "C with the gate range doubled (4x)"),
    "tok": ArchSpec(Tokens, True, True, "D: 22 tokens per step, 2 attention layers, 8 queries"),
    "mlp5": ArchSpec(MLP5, False, True, "baseline: 5 newest frames -> MLP (listed apart)"),
    "attn_full": ArchSpec(
        AttnFull, False, False, "offline reference: whole-episode causal attention (listed apart)"
    ),
}


def _weight_count(name: str, config: GuesserConfig, feature_width: int, scale: float) -> int:
    # Losses import the network types during initialisation.
    from deep.s2.losses import parameter_count  # noqa: PLC0415

    with torch.device("meta"):
        return parameter_count(ARCHS[name].model_class(config, feature_width, scale))


@lru_cache(maxsize=256)
def _solve(name: str, config_key: str, feature_width: int) -> float:
    config = GuesserConfig.from_dict(json.loads(config_key))
    lower, upper = 0.05, 8.0
    for _ in range(40):
        # Width rounding makes the weight count a step function of the scale.
        midpoint = 0.5 * (lower + upper)
        if _weight_count(name, config, feature_width, midpoint) < TARGET:
            lower = midpoint
        else:
            upper = midpoint
    return min(
        (lower, upper),
        key=lambda scale: abs(_weight_count(name, config, feature_width, scale) - TARGET),
    )


def solve_scale(config: GuesserConfig, feature_width: int = 0, name: str | None = None) -> float:
    """Return the width scale whose parameter count is closest to the screen budget."""
    name = name or config.extra["arch"]
    saved = config.to_dict()
    saved["extra"] = {key: value for key, value in saved["extra"].items() if key != "scale"}
    return _solve(name, json.dumps(saved, sort_keys=True, default=str), feature_width)


def build(config: GuesserConfig, feature_width: int) -> Base[Any]:
    """Build the configured arm and write the resolved scale back for checkpointing."""
    name = config.extra["arch"]
    spec = ARCHS[name]
    scale = config.extra.get("scale")
    if scale is None:
        scale = solve_scale(config, feature_width, name) if spec.is_screened else 1.0
    # Preserve the original caller-visible write-back and leave prior extra dict aliases intact.
    object.__setattr__(config, "extra", {**config.extra, "scale": float(scale)})
    return spec.model_class(config, feature_width, float(scale))


def weight_counts(
    config: GuesserConfig, feature_width: int = 0, names: Iterable[str] | None = None
) -> dict[str, tuple[int, float, bool]]:
    """Return (parameters, width scale, screened) per arm using the meta device."""
    counts = {}
    for name in names or ARCHS:
        extra = {key: value for key, value in config.extra.items() if key != "scale"} | {
            "arch": name
        }
        arm_config = replace(config, extra=extra)
        is_screened = ARCHS[name].is_screened
        scale = solve_scale(arm_config, feature_width, name) if is_screened else 1.0
        counts[name] = (_weight_count(name, arm_config, feature_width, scale), scale, is_screened)
    return counts

===== FILE deep/s2/networks/store_updates.py =====
"""Learned evidence sums with optional decay and surprise updates."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from deep.s2.networks.blocks import recurrence

type EvidenceState = tuple[Tensor, Tensor]
type StoreState = tuple[EvidenceState, EvidenceState | None]

CONSTANT_HEADS = (
    "rolling",
    "resistance",
    "air_drag",
    "cmd_delay_ms",
    "obs_delay_ms",
    "payload_z",
    "grip",
    "motor",
    "payload",
    "stickiness",
    "battery_r",
    "tick_s",
)
GROUND_HEADS = ("grip", "rolling", "resistance", "sinkage", "slope", "side_slope", "stickiness")


def positive_option(value: float | None, name: str) -> float | None:
    """Check an optional positive, finite network setting."""
    if value is not None and (type(value) not in (int, float) or not isfinite(value) or value <= 0):
        raise ValueError(f"net.{name} must be positive and finite or null")
    return value


@dataclass(frozen=True)
class StoreUpdates:
    """Decay constants in seconds and dimensionless surprise threshold."""

    leak_s: float | None = None
    fast_s: float | None = None
    surprise_k: float | None = None
    leak_columns: tuple[bool, ...] = ()

    @classmethod
    def from_options(cls, extra: dict, store_names: list[str]) -> "StoreUpdates":
        """Read learning rules and the mask for the slow-store decay."""
        scope = extra.get("store_leak_scope", "all")
        if scope not in ("all", "ground_heads") or (scope == "ground_heads" and not store_names):
            raise ValueError("net.store_leak_scope must be all, or ground_heads with W4")
        return cls(
            positive_option(extra.get("store_leak_s"), "store_leak_s"),
            positive_option(extra.get("store_fast_s"), "store_fast_s"),
            positive_option(extra.get("store_surprise_k"), "store_surprise_k"),
            tuple(name in GROUND_HEADS for name in store_names) if scope == "ground_heads" else (),
        )


def evidence_sums(
    weight: Tensor,
    reading: Tensor,
    state: EvidenceState | None,
    periods_s: Tensor | None,
    settings: StoreUpdates,
) -> EvidenceState:
    """Return float32 precision and weighted sum, each (episode, tick, store)."""
    initial = (
        state
        if state is not None
        else (torch.ones_like(weight[:, 0]), torch.zeros_like(weight[:, 0]))
    )
    weighted_reading = weight * reading
    if settings.leak_s is None and settings.surprise_k is None:
        return (
            initial[0].unsqueeze(1) + weight.cumsum(1),
            initial[1].unsqueeze(1) + weighted_reading.cumsum(1),
        )
    keep = torch.ones_like(weight[..., :1])
    if settings.leak_s is not None:
        if periods_s is None:
            raise ValueError("recorded tick periods are required for store decay")
        keep = torch.exp(-periods_s.unsqueeze(-1) / settings.leak_s)
        if settings.leak_columns:
            columns = torch.tensor(settings.leak_columns, device=weight.device)
            keep = torch.where(columns, keep, 1.0)
    keep = keep.expand_as(weight)
    if settings.surprise_k is None:
        joint = recurrence(
            torch.cat([keep, keep], -1),
            torch.cat([weight, weighted_reading], -1),
            torch.cat(initial, -1),
        )
        precision, weighted_sum = joint.chunk(2, -1)
        return precision, weighted_sum
    return surprise_sums(weight, reading, keep, initial, settings.surprise_k)


def surprise_sums(
    weight: Tensor, reading: Tensor, keep: Tensor, state: EvidenceState, threshold: float
) -> EvidenceState:
    """Read the prior before decay and shrink both sums before adding new evidence."""
    precision, weighted_sum = state
    precision_steps, weighted_steps = [], []
    for tick_weight, tick_reading, tick_keep in zip(
        weight.unbind(1), reading.unbind(1), keep.unbind(1), strict=True
    ):
        safe_precision = precision.clamp_min(torch.finfo(precision.dtype).tiny)
        is_surprise = (tick_reading - weighted_sum / safe_precision).abs() > (
            threshold * safe_precision.rsqrt()
        )
        carry = tick_keep * torch.where(is_surprise, 0.25, 1.0)
        precision = carry * precision + tick_weight
        weighted_sum = carry * weighted_sum + tick_weight * tick_reading
        precision_steps.append(precision)
        weighted_steps.append(weighted_sum)
    return torch.stack(precision_steps, 1), torch.stack(weighted_steps, 1)

===== FILE deep/s2/networks/tcn.py =====
"""Temporal convolutions with slow averages and optional evidence stores."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.base import Base, rounded_width, scale_of
from deep.s2.networks.blocks import (
    CausalConv,
    age_step,
    fades_chunk,
    fades_step,
    log_age,
    slow_fades,
)
from deep.s2.networks.chunk import ChunkClock
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.evidence import EvidenceStore
from deep.s2.networks.h1_parts import mlp
from deep.s2.networks.store_updates import CONSTANT_HEADS, EvidenceState, StoreState, StoreUpdates


@dataclass(frozen=True)
class TCNState:
    """Histories for convolutions, derivatives, fades and optional evidence."""

    convolution_histories: list[Tensor]
    derivative_history: Tensor
    fades: Tensor | None = None
    evidence: EvidenceState | None = None
    updated_evidence: StoreState | None = None


class TCN(Base[TCNState]):
    """Fuse dilated causal convolutions, derivatives and slow averages."""

    def __init__(
        self,
        config: GuesserConfig,
        feature_width: int,
        width_scale: float | None = None,
        *,
        store_count: int = 0,
    ) -> None:
        width_scale = scale_of(config, width_scale)
        trunk_width = rounded_width(144 * width_scale)
        slow_width = rounded_width(96 * width_scale)
        fusion_width = rounded_width(256 * width_scale)
        super().__init__(config, feature_width, fusion_width)
        self.stem = nn.Linear(config.n_ch, trunk_width)
        self.blocks = nn.ModuleList(
            CausalConv(trunk_width, trunk_width, 3, dilation=dilation) for dilation in (1, 2, 4, 8)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(trunk_width) for _ in range(4))
        self.deriv = CausalConv(config.n_ch, 32, 3)
        self.slow = mlp((4 * config.n_ch + 1, 128, slow_width), "elu", include_last_activation=True)
        store_heads = store_head_indices(config) if store_count else {}
        store_names = list(store_heads)
        if config.extra.get("store_per_constant", False) and store_count:
            store_count = len(store_names)
        settings = StoreUpdates.from_options(config.extra, store_names)
        self.store = EvidenceStore(trunk_width, store_count, settings) if store_count else None
        self.is_store_routed = bool(store_heads)
        read_width = 3 * store_count * (1 if settings.fast_s is None else 2)
        if self.is_store_routed:
            self.heads.add_store_reads(list(store_heads.values()), read_width)
        self.fuse = mlp(
            (
                trunk_width + 32 + slow_width + (0 if self.is_store_routed else read_width),
                fusion_width,
            ),
            "elu",
            include_last_activation=True,
        )

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) with convolutions and slow features."""
        features = self.stem(channels)
        for convolution, norm in zip(self.blocks, self.norms, strict=True):
            features = norm(features + functional.gelu(convolution(features)))
        slow = self.slow(
            torch.cat(
                [
                    slow_fades(channels, is_scan_enabled=self.is_scan_enabled),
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
        parts = [features, functional.gelu(self.deriv(channels)), slow]
        if self.store is not None:
            return self._fuse(parts, self.store(features))
        return self._fuse(parts)

    def _fuse(self, parts: list[Tensor], reads: Tensor | None = None) -> Tensor:
        if self.is_store_routed:
            return torch.cat((self.fuse(torch.cat(parts, -1)), reads), -1)
        if reads is not None:
            parts.append(reads)
        return self.fuse(torch.cat(parts, -1))

    def zero_state(self, episode_count: int, reference: Tensor) -> TCNState:
        """Clear the convolution, derivative, fade and evidence histories."""
        return TCNState(
            [
                block.zero_state(episode_count, reference)
                for block in cast(Iterable[CausalConv], self.blocks)
            ],
            self.deriv.zero_state(episode_count, reference),
        )

    def trunk_step(
        self, channels: Tensor, state: TCNState, tick_index: int
    ) -> tuple[Tensor, TCNState]:
        """Encode a float (episode, channel) tick and advance the temporal histories."""
        features = self.stem(channels)
        histories = []
        blocks = cast(Iterable[CausalConv], self.blocks)
        for convolution, norm, history in zip(
            blocks, self.norms, state.convolution_histories, strict=True
        ):
            convolved, updated_history = convolution.step(features, history)
            features = norm(features + functional.gelu(convolved))
            histories.append(updated_history)
        fades, slow_features = fades_step(state.fades, channels, tick_index)
        age = age_step(channels.shape[0], tick_index, channels.device, age_mode=self.age_mode)
        slow = self.slow(torch.cat([slow_features, age], -1))
        derivative, derivative_history = self.deriv.step(channels, state.derivative_history)
        parts = [features, functional.gelu(derivative), slow]
        evidence, updated_evidence, reading = None, None, None
        if self.store is not None:
            if self.store.has_updated_rule:
                reading, updated_evidence = self.store.updated_chunk(
                    features.unsqueeze(1), state.updated_evidence, None
                )
                reading = reading.squeeze(1)
            else:
                reading, evidence = self.store.step(features, state.evidence)
        return self._fuse(parts, reading), TCNState(
            histories, derivative_history, fades, evidence, updated_evidence
        )

    @property
    def supports_chunks(self) -> bool:
        """Allow causal chunks with convolution, fade and evidence histories."""
        return True

    def trunk_chunk(
        self, channels: Tensor, state: TCNState, clock: ChunkClock
    ) -> tuple[Tensor, TCNState]:
        """Encode float (episode, tick, channel) with detached outgoing histories."""
        features = self.stem(channels)
        histories = []
        blocks = cast(Iterable[CausalConv], self.blocks)
        for convolution, norm, history in zip(
            blocks, self.norms, state.convolution_histories, strict=True
        ):
            convolved, updated_history = convolution.chunk(features, history)
            features = norm(features + functional.gelu(convolved))
            histories.append(updated_history.detach().contiguous())
        averages, fades = fades_chunk(
            channels, state.fades, clock.start_tick, is_scan_enabled=self.is_scan_enabled
        )
        slow = self.slow(torch.cat([averages, clock.log_age(channels, self.age_mode)], -1))
        derivative, derivative_history = self.deriv.chunk(channels, state.derivative_history)
        parts = [features, functional.gelu(derivative), slow]
        evidence, updated_evidence, reading = None, None, None
        if self.store is not None:
            if self.store.has_updated_rule:
                reading, updated_evidence = self.store.updated_chunk(
                    features, state.updated_evidence, clock.periods_s
                )
            else:
                reading, evidence = self.store.chunk(features, state.evidence)
        return self._fuse(parts, reading), TCNState(
            histories,
            derivative_history.detach().contiguous(),
            fades.detach().clone(),
            evidence,
            updated_evidence,
        )


class TCNStore(TCN):
    """Temporal convolutions with learned evidence stores."""

    def __init__(
        self,
        config: GuesserConfig,
        feature_width: int,
        width_scale: float | None = None,
        *,
        store_count: int = 16,
    ) -> None:
        super().__init__(config, feature_width, width_scale, store_count=store_count)


def store_head_indices(config: GuesserConfig) -> dict[str, int]:
    """Map named class C/D constants to their Gaussian projection indices."""
    if not config.extra.get("store_per_constant", False):
        return {}
    names = config.extra.get("head_names")
    if names is None or len(names) != len(config.kinds):
        raise ValueError("net.store_per_constant requires the configured head names")
    gauss_names = (name for name, kind in zip(names, config.kinds, strict=True) if kind == "gauss")
    return {name: index for index, name in enumerate(gauss_names) if name in CONSTANT_HEADS}

===== FILE deep/s2/networks/tokens.py =====
"""Per-tick attention over recent history rows and slow averages."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from deep.s1.history import HistoryConfig
from deep.s2.networks.age import age_seconds
from deep.s2.networks.base import Base, rounded_width, scale_of
from deep.s2.networks.blocks import (
    FADES_S,
    TICK_PERIOD_S,
    Encoder,
    PreNormLayer,
    fades_step,
    gather_rows,
    mha,
    ring_rows,
    slow_fades,
)
from deep.s2.networks.config import GuesserConfig
from deep.s2.networks.h1_parts import mlp


@dataclass(frozen=True)
class HistoryState:
    """Frame ring and accumulated slow averages for streaming history arms."""

    ring: Tensor
    fades: Tensor | None = None


class Tokens(Base[HistoryState]):
    """Encode raw, thinned and averaged frame tokens, then read learned group queries."""

    row_age: Tensor

    def __init__(
        self,
        config: GuesserConfig,
        feature_width: int,
        width_scale: float | None = None,
        *,
        query_count: int = 8,
    ) -> None:
        width = rounded_width(96 * scale_of(config, width_scale), 4)
        super().__init__(config, feature_width, 128)
        ages_ticks = HistoryConfig(
            raw_frame_count=config.n_raw,
            thinned_frame_count=config.n_thin,
            thin_every_ticks=config.extra.get("thin_every", 5),
        ).frame_ages
        self.register_buffer("row_age", torch.tensor(ages_ticks, dtype=torch.float32))
        self.history_depth_ticks = max(ages_ticks) + 1
        self.tok = nn.Linear(config.n_ch, width)
        self.kind = nn.Parameter(torch.zeros(2 + len(FADES_S), width))
        self.step_age = nn.Linear(1, width)
        self.age_emb = nn.Linear(1, width)
        self.enc = Encoder(PreNormLayer(width, 4, 2 * width) for _ in range(2))
        self.q = nn.Parameter(torch.randn(query_count, width) * 0.02)
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.mix = PreNormLayer(width, 4, 2 * width)
        self.out = mlp((query_count * width, 128), "elu", include_last_activation=True)

    def _encode(self, rows: Tensor, slow: Tensor, ticks: Tensor) -> Tensor:
        sample_count, width = rows.shape[0], self.q.shape[1]
        tokens = self.tok(torch.cat([rows, slow.to(rows.dtype)], 1))
        kinds = torch.cat(
            [
                self.kind[0].expand(self.config.n_raw, width),
                self.kind[1].expand(self.config.n_thin, width),
                self.kind[2:],
            ],
            0,
        )
        ages_ticks = torch.cat([self.row_age, torch.zeros(len(FADES_S), device=rows.device)])
        tokens = tokens + kinds + self.age_emb(torch.log1p(ages_ticks).unsqueeze(-1))
        tokens = tokens + self.step_age(
            torch.log1p(age_seconds(ticks.float() * TICK_PERIOD_S, self.age_mode)).unsqueeze(-1)
        ).unsqueeze(1)
        # The ring pads pre-episode rows. Only real rows and fade reads may be attended to.
        is_visible = ages_ticks.view(1, -1) <= ticks.view(-1, 1).float()
        encoded = self.enc(tokens, is_visible)
        queries = self.q.unsqueeze(0).expand(sample_count, -1, -1).to(encoded.dtype)
        groups = mha(self.cross, queries, encoded, is_visible)
        return self.out(self.mix(groups).flatten(1))

    def trunk(self, channels: Tensor) -> Tensor:
        """Encode float (episode, tick, channel) as per-tick history tokens."""
        episode_count, tick_count, channel_count = channels.shape
        rows = gather_rows(channels, self.row_age)
        slow = slow_fades(channels, is_scan_enabled=self.is_scan_enabled).reshape(
            episode_count, tick_count, len(FADES_S), channel_count
        )
        ticks = torch.arange(tick_count, device=channels.device).repeat(episode_count)
        features = self._encode(
            rows.reshape(episode_count * tick_count, -1, channel_count),
            slow.reshape(episode_count * tick_count, -1, channel_count),
            ticks,
        )
        return features.reshape(episode_count, tick_count, -1)

    def zero_state(self, episode_count: int, reference: Tensor) -> HistoryState:
        """Create the empty frame ring for the given episodes."""
        return HistoryState(
            reference.new_zeros(episode_count, self.history_depth_ticks, self.config.n_ch)
        )

    def trunk_step(
        self, channels: Tensor, state: HistoryState, tick_index: int
    ) -> tuple[Tensor, HistoryState]:
        """Encode a float (episode, channel) tick and update the ring and fades."""
        episode_count, channel_count = channels.shape
        ring, rows = ring_rows(state.ring, channels, self.row_age, tick_index)
        fades, slow = fades_step(state.fades, channels, tick_index)
        features = self._encode(
            rows.to(channels.dtype),
            slow.view(episode_count, len(FADES_S), channel_count),
            torch.full((episode_count,), tick_index, device=channels.device),
        )
        return features, HistoryState(ring, fades)

===== FILE deep/s2/losses.py =====
"""Masked Gaussian and Bernoulli losses, H5 loss and physical sigma floors."""

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.config import LOG_SIGMA_RANGE, GuesserConfig
from deep.s2.networks.h1_parts import HeadOutputs, Scalers


class LossModel(Protocol):
    """Scalers and head layout used to compute losses and predictions."""

    config: GuesserConfig
    sc: Scalers
    gauss_indices: list[int]
    bern_indices: list[int]


class PriorModel(LossModel, Protocol):
    """Loss model with fitted training-set Bernoulli frequencies."""

    base_rate: NDArray[np.floating]


@dataclass(frozen=True)
class NextFrameTargets:
    """Float (..., channel) next frames in physical units and an optional bool mask (...,)."""

    frames: Tensor
    has_next_frame: Tensor | None = None


def _physical_sigma_floor(model: LossModel) -> Tensor | None:
    """Return float (Gaussian head,) sigma floors in physical units on the model device."""
    configured_floor = getattr(model.config, "sigma_floor", None)
    if configured_floor is None or not model.gauss_indices:
        return None
    deviations = model.sc.y_s
    key = (deviations.device, deviations.dtype, tuple(float(value) for value in configured_floor))
    # Include values so a changed floor cannot reuse a stale device tensor.
    cache = model.__dict__.setdefault("_floor_t", {})
    floor = cache.get(key)
    if floor is None:
        floor = torch.as_tensor(
            np.asarray(configured_floor, dtype=np.float64), dtype=deviations.dtype
        ).reshape(-1)
        gauss_count = len(model.gauss_indices)
        if len(floor) != gauss_count or not (torch.isfinite(floor) & (floor > 0)).all():
            raise ValueError(
                f"sigma_floor needs {gauss_count} finite values > 0 "
                f"(one per gauss head), got {configured_floor}"
            )
        floor = cache[key] = floor.to(deviations.device)
    return floor


def logsig_lo(model: LossModel) -> Tensor | None:
    """Return float (Gaussian head,) log sigma bounds in standardised units."""
    floor = _physical_sigma_floor(model)
    if floor is None:
        return None
    return floor.log() - model.sc.y_s[model.gauss_indices].log()


def _floored(
    model: LossModel, log_sigma: Tensor, *, is_mixture: bool = False, raw: Tensor | None = None
) -> Tensor:
    """Apply the physical floor to float (..., Gaussian head[, component]) log sigma.

    A configured floor replaces the global lower bound. Raw estimates can
    therefore pass below the global lower bound when the physical floor allows it.
    """
    lower_bound = logsig_lo(model)
    if lower_bound is None:
        return log_sigma
    lower_bound = lower_bound.unsqueeze(-1) if is_mixture else lower_bound
    estimate = log_sigma if raw is None else raw
    return torch.clamp(
        estimate, min=lower_bound, max=torch.clamp(lower_bound, min=LOG_SIGMA_RANGE[1])
    )


def gaussian_nll(model: LossModel, output: HeadOutputs, labels: Tensor) -> tuple[Tensor, Tensor]:
    """Return NLL (float) and finite-label mask (bool), shaped (..., Gaussian head).

    Labels are float (..., head) in physical units. Output parameters and NLL use
    standardised units. The mixture parameters include a final component axis.
    """
    scalers, indices = model.sc, model.gauss_indices
    targets = (labels[..., indices] - scalers.y_m[indices]) / scalers.y_s[indices]
    is_valid = torch.isfinite(targets)
    # Mask before calculating the residual so missing values cannot contaminate gradients.
    targets = torch.where(is_valid, targets, torch.zeros_like(targets))
    if model.config.mdn:
        is_component_valid = is_valid.unsqueeze(-1)
        log_sigma = _floored(
            model, output["logsig_m"], is_mixture=True, raw=output.get("logsig_m_raw")
        )
        log_sigma = torch.where(is_component_valid, log_sigma, 0.0)
        log_probability = torch.where(is_component_valid, output["logit_pi"], 0.0).log_softmax(-1)
        residual = (
            targets.unsqueeze(-1) - torch.where(is_component_valid, output["mu_m"], 0.0)
        ) / log_sigma.exp()
        nll = -torch.logsumexp(
            log_probability - 0.5 * residual**2 - log_sigma - 0.5 * math.log(2 * math.pi), -1
        )
    else:
        log_sigma = _floored(model, output["logsig"], raw=output.get("logsig_raw"))
        log_sigma = torch.where(is_valid, log_sigma, 0.0)
        residual = (targets - torch.where(is_valid, output["mu"], 0.0)) / log_sigma.exp()
        nll = 0.5 * residual**2 + log_sigma + 0.5 * math.log(2 * math.pi)
    return torch.where(is_valid, nll, torch.zeros_like(nll)), is_valid


def masked_bce(
    logits: Tensor, targets: Tensor, *, positive_weight: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Return float losses and bool validity for unitless float (..., Bernoulli head)."""
    is_valid = torch.isfinite(targets)
    cross_entropy = functional.binary_cross_entropy_with_logits(
        torch.where(is_valid, logits, 0.0),
        torch.where(is_valid, targets, 0.0),
        pos_weight=positive_weight,
        reduction="none",
    )
    return torch.where(is_valid, cross_entropy, 0.0), is_valid


def _next_frame_loss(model: LossModel, predicted: Tensor, targets: NextFrameTargets) -> Tensor:
    standardised = (targets.frames - model.sc.nx_m) / model.sc.nx_s
    predicted = predicted.reshape(standardised.shape)
    is_valid = torch.isfinite(standardised)
    if targets.has_next_frame is not None:
        is_valid = is_valid & targets.has_next_frame.bool().unsqueeze(-1)
    squared_error = (
        predicted - torch.where(is_valid, standardised, torch.zeros_like(standardised))
    ) ** 2
    return (
        model.config.h5_weight
        * torch.where(is_valid, squared_error, torch.zeros_like(squared_error)).sum()
        / is_valid.sum().clamp_min(1)
    )


def loss(
    model: LossModel,
    output: HeadOutputs,
    labels: Tensor,
    *,
    next_targets: NextFrameTargets | None = None,
    positive_weight: Tensor | None = None,
) -> tuple[Tensor | int, dict[str, Tensor]]:
    """Return total and detached scalar terms for float (..., head) physical labels.

    Gaussian NLL uses standardised parameters. Bernoulli logits and optional
    positive-class weights (Bernoulli head,) are unitless.
    """
    parts: dict[str, Tensor] = {}
    if model.gauss_indices:
        nll, is_valid = gaussian_nll(model, output, labels)
        parts["nll"] = nll.sum() / is_valid.sum().clamp_min(1)
    indices = model.bern_indices
    if indices:
        weights = (
            positive_weight
            if positive_weight is not None
            else torch.ones(len(indices), device=labels.device)
        )
        cross_entropy, is_valid = masked_bce(
            output["logit"], labels[..., indices], positive_weight=weights
        )
        parts["ce"] = cross_entropy.sum() / is_valid.sum().clamp_min(1)
    if model.config.h5_summary and next_targets is not None and "next" in output:
        parts["next"] = _next_frame_loss(model, output["next"], next_targets)
    return sum(parts.values()), {name: value.detach() for name, value in parts.items()}


def head_losses(
    model: LossModel, output: HeadOutputs, labels: Tensor, *, logit_shift: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Sum float losses and count finite entries for each Gaussian then Bernoulli head.

    Physical labels have shape (..., head). Losses use standardised parameters
    and unitless probabilities corrected by the optional shift (Bernoulli head,).
    """
    sums, counts = [], []
    if model.gauss_indices:
        nll, is_valid = gaussian_nll(model, output, labels)
        axes = tuple(range(nll.dim() - 1))
        sums.append(nll.sum(axes))
        counts.append(is_valid.sum(axes))
    indices = model.bern_indices
    if indices:
        shift = model.sc.logit_shift[indices] if logit_shift is None else logit_shift
        cross_entropy, is_valid = masked_bce(output["logit"] + shift, labels[..., indices])
        axes = tuple(range(cross_entropy.dim() - 1))
        sums.append(cross_entropy.sum(axes))
        counts.append(is_valid.sum(axes))
    return torch.cat(sums), torch.cat(counts)


def prior_losses(model: PriorModel, labels: NDArray[np.floating]) -> NDArray[np.floating]:
    """Score training means and base rates on float (sample, head) physical labels.

    Return mean losses (head,), with Gaussian heads first.
    """
    scalers = model.sc
    gauss_indices, bern_indices = model.gauss_indices, model.bern_indices
    parts = []
    if gauss_indices:
        targets = (
            labels[:, gauss_indices] - scalers.y_m[gauss_indices].cpu().numpy()
        ) / scalers.y_s[gauss_indices].cpu().numpy()
        parts.append(np.nanmean(0.5 * targets**2 + 0.5 * math.log(2 * math.pi), 0))
    if bern_indices:
        targets = labels[:, bern_indices]
        probability = np.clip(model.base_rate, 1e-4, 1 - 1e-4)
        parts.append(
            np.nanmean(
                -(targets * np.log(probability) + (1 - targets) * np.log(1 - probability)), 0
            )
        )
    return np.concatenate(parts)


def parameter_count(model: nn.Module) -> int:
    """Count scalar parameters, including frozen parameters."""
    return sum(parameter.numel() for parameter in model.parameters())

===== FILE deep/training/label_controls.py =====
"""Oracle input columns and episode-level shuffled-label controls."""

import numpy as np


def oracle_columns(labels: np.ndarray, scaler: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Return float32 (tick, 2 * head) standardized truths followed by missing indicators."""
    mean, deviation = scaler
    is_missing = ~np.isfinite(labels)
    standardized = np.where(is_missing, 0.0, (labels - mean) / deviation)
    return np.concatenate((standardized, is_missing), axis=-1).astype(np.float32)


def donor_indices(episode_count: int, seed: int) -> np.ndarray:
    """Draw a seeded permutation of the training episode indices with no fixed points."""
    if episode_count < 2:
        raise ValueError("train.shuffled_labels needs at least two training episodes")
    generator = np.random.default_rng(seed)
    recipients = np.arange(episode_count)
    while True:
        donors = generator.permutation(episode_count)
        if np.all(donors != recipients):
            return donors


def donor_labels(
    labels: np.ndarray, mask: np.ndarray, receiver_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fit donor float labels (tick, head) and bool mask (tick,) to the receiver's ticks."""
    overlap = min(len(labels), receiver_length)
    aligned_labels = np.full((receiver_length, labels.shape[1]), np.nan, dtype=np.float32)
    aligned_mask = np.zeros(receiver_length, dtype=bool)
    aligned_labels[:overlap] = labels[:overlap]
    aligned_mask[:overlap] = mask[:overlap]
    return aligned_labels, aligned_mask

===== FILE deep/training/driver_targets.py =====
"""Training driver ids and the per-real-tick cross-entropy objective."""

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional


def driver_classes(metadata: list[dict]) -> dict[int, int]:
    """Map packed training driver IDs to dense classifier indices."""
    drivers = {record.get("epi_driver") for record in metadata}
    if None in drivers or not drivers:
        raise ValueError("train.driver_adversary requires packed epi_driver values")
    return {driver: index for index, driver in enumerate(sorted(drivers))}


def driver_targets(
    metadata: list[dict], members: np.ndarray, classes: dict[int, int]
) -> np.ndarray:
    """Return int64 (episode,) classifier indices in episode-batch order."""
    return np.array([classes[metadata[member]["epi_driver"]] for member in members], dtype=np.int64)


def driver_loss(logits: Tensor, targets: Tensor, tick_count: int) -> Tensor:
    """Return the float32 CE sum for real ticks divided by the logical batch's tick count."""
    return (
        functional.cross_entropy(
            logits.flatten(0, -2).float(), targets.flatten(), ignore_index=-1, reduction="sum"
        )
        / tick_count
    )


def padded_targets(classes: Tensor, lengths: Tensor, ticks: int) -> Tensor:
    """Return int64 (episode, tick) driver indices, with -1 on padded ticks."""
    real_ticks = torch.arange(ticks, device=classes.device) < lengths.unsqueeze(-1)
    return torch.where(real_ticks, classes.unsqueeze(-1), -1)

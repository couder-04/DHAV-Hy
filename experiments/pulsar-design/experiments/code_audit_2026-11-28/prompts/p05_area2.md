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

## YOUR AREA 2: files below

===== FILE deep/s2/features/config.py =====
"""Read saved feature options and describe their ordered output columns."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np

from deep.s1.history import HistoryConfig
from deep.s2.targets import JOINT_NAMES, WHEEL_NAMES

FEATURE_GROUPS = ("phys_plus", "run_mean", "stores", "events", "delay_lags", "thin_filter", "age")
ROUND2_FEATURE_GROUPS = ("physics_inputs",)  # W6, apart so the screen group list is unchanged
EVIDENCE_STORE_NAMES = ("grip", "motor", "payload")
EVENT_NAMES = ("slip", "sat")
STORE_OUTPUT_NAMES = ("P", "b", "mean", "inv_sqrt_P", "count")
EVENT_OUTPUT_NAMES = ("peak", "count", "since")


@dataclass(frozen=True)
class FeatureConfig:
    """Configure feature groups using the field names saved under features."""

    phys_plus: bool = False
    run_mean: bool = False
    stores: bool = False
    events: bool = False
    delay_lags: bool = False
    thin_filter: bool = False
    age: bool = False
    fill: str = "zero_after_norm"
    run_mean_of: tuple[str, ...] = ("frame",)
    clip_legs: bool = True
    store_mode: str = "event"
    store_p0: float = 1.0
    store_y0: tuple[float, ...] = (0.0, 0.0, 0.0)
    slip_thr: float = 0.3
    quiet_gyro: float = 0.3
    quiet_qd: float = 0.5
    knee_min: float = 1.0
    peak_keep: float = 1.0
    lag_k: int = 5
    lag_fade_s: float = 1.0
    n_raw: int = 10
    n_thin: int = 8
    thin_every: int = 5
    thin_box: int = 5
    thin_mask: bool = True
    physics_inputs: bool = False

    @classmethod
    def from_dict(cls, values: Mapping[str, Any] | None = None) -> "FeatureConfig":
        """Read persisted feature options, defaulting any omitted field."""
        options = dict(values or {})
        unknown = set(options) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown features keys: {sorted(unknown)}")
        for sequence_name in ("run_mean_of", "store_y0"):
            if sequence_name in options:
                options[sequence_name] = tuple(options[sequence_name])
        return cls(**options).validate()

    def to_dict(self) -> dict[str, Any]:
        """Write feature options under the existing run-config keys."""
        saved = asdict(self)
        if not self.physics_inputs:
            saved.pop("physics_inputs")
        return saved

    def validate(self) -> "FeatureConfig":
        """Check the fill rule, evidence prior, and running mean inputs."""
        if self.fill != "zero_after_norm":
            raise ValueError(f"features fill {self.fill!r}: only 'zero_after_norm' is defined")
        if self.store_mode not in ("event", "frame"):
            raise ValueError(f"store_mode {self.store_mode!r}")
        if not self.store_p0 > 0:
            raise ValueError("store_p0 must be > 0 (the prior weight)")
        if len(self.store_y0) != len(EVIDENCE_STORE_NAMES) or set(self.run_mean_of) - {
            "frame",
            "phys_plus",
        }:
            raise ValueError("store_y0 needs 3 values; run_mean_of takes 'frame' and 'phys_plus'")
        return self

    def thinned_ages_ticks(self) -> list[int]:
        """Return the Stage 1 F2 ages in column order, in ticks."""
        history_config = HistoryConfig(
            raw_frame_count=self.n_raw,
            thinned_frame_count=self.n_thin,
            thin_every_ticks=self.thin_every,
        )
        return history_config.frame_ages[self.n_raw :]

    def group_names(self) -> dict[str, list[str]]:
        """Return enabled groups and their channel names in output order."""
        source_names = {"frame": frame_channel_names(), "phys_plus": physics_channel_names()}
        names_by_group = {}
        if self.phys_plus:
            names_by_group["phys_plus"] = source_names["phys_plus"]
        if self.run_mean:
            names_by_group["run_mean"] = [
                f"mean_{name}" for source in self.run_mean_of for name in source_names[source]
            ]
        if self.stores:
            names_by_group["stores"] = [
                f"store_{store}_{output}"
                for store in EVIDENCE_STORE_NAMES
                for output in STORE_OUTPUT_NAMES
            ]
        if self.events:
            names_by_group["events"] = [
                f"event_{event}_{output}" for event in EVENT_NAMES for output in EVENT_OUTPUT_NAMES
            ]
        if self.delay_lags:
            names_by_group["delay_lags"] = [
                f"lag{lag_ticks}_{wheel}"
                for lag_ticks in range(self.lag_k + 1)
                for wheel in WHEEL_NAMES
            ]
        if self.thin_filter:
            ages_ticks = self.thinned_ages_ticks()
            names_by_group["thin_filter"] = [
                f"thin{age_ticks}_{name}"
                for age_ticks in ages_ticks
                for name in source_names["frame"]
            ] + ([f"thin{age_ticks}_mask" for age_ticks in ages_ticks] if self.thin_mask else [])
        if self.age:
            names_by_group["age"] = ["age_t", "age_log1p_t"]
        if self.physics_inputs:
            names_by_group["physics_inputs"] = [
                *(f"fk_speed_{wheel}_m_s" for wheel in WHEEL_NAMES),
                *(f"fk_slip_{wheel}_m_s" for wheel in WHEEL_NAMES),
                "step_front_rear_m",
                "step_left_right_m",
            ]
        return names_by_group

    def names(self) -> list[str]:
        """Return the names of the output columns in order."""
        return [name for group_names in self.group_names().values() for name in group_names]

    def columns(self) -> dict[str, np.ndarray]:
        """Return one int64 index array (group_width,) per enabled group."""
        columns_by_group = {}
        start = 0
        for group, group_names in self.group_names().items():
            columns_by_group[group] = np.arange(start, start + len(group_names))
            start += len(group_names)
        return columns_by_group

    def size(self) -> int:
        """Return the number of output columns."""
        return sum(map(len, self.group_names().values()))


def frame_channel_names() -> list[str]:
    """Return the names of the 60 evaluator frame columns in order."""
    return (
        ["cmd_vx", "cmd_vy", "cmd_wz", "gyro_x", "gyro_y", "gyro_z", "grav_x", "grav_y", "grav_z"]
        + [f"q_{joint}" for joint in JOINT_NAMES]
        + [f"qdot_{joint}" for joint in JOINT_NAMES]
        + [f"act_{joint}" for joint in JOINT_NAMES]
        + ["pose_height", "pose_pitch", "pose_roll"]
    )


def physics_channel_names() -> list[str]:
    """Return the names of the 26 enhanced physics columns in order."""
    return (
        [f"tau_{joint}" for joint in JOINT_NAMES]
        + [f"f_wheel_{wheel}" for wheel in WHEEL_NAMES]
        + [f"rim_{wheel}" for wheel in WHEEL_NAMES]
        + ["pitch", "roll"]
    )

===== FILE deep/s2/features/delay_lags.py =====
"""Estimate action-to-joint-velocity delay with causal lag correlations."""

from collections import deque

import numpy as np

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.s2.features.array_backend import ArrayBackend, FeatureArray, shift_ticks
from deep.s2.features.config import FeatureConfig
from deep.s2.features.physics import FrameParts


def _pool_by_leg(products: FeatureArray) -> FeatureArray:
    return products.reshape(products.shape[:-1] + (4, 4)).mean(-1)


def delay_lags(parts: FrameParts, config: FeatureConfig, backend: ArrayBackend) -> FeatureArray:
    """Return (..., tick_count, 4 * (lag_k + 1)) correlations in rad/s.

    Columns are in lag then leg order. This keeps the input backend's
    conventions for filtering and output dtype.
    """
    speeds_rad_s = parts.joint_speeds_rad_s
    tick_indices = backend.float_range(parts.frames.shape[-2], parts.frames)
    speed_changes_rad_s = speeds_rad_s - shift_ticks(speeds_rad_s, 1, backend, axis=-2)
    speed_changes_rad_s = backend.where(tick_indices[:, None] > 0, speed_changes_rad_s, 0.0)
    decay = np.exp(-FRAME_PERIOD_S / config.lag_fade_s)
    correlations = backend.concatenate(
        [
            _pool_by_leg(
                shift_ticks(parts.last_actions, lag_ticks, backend, axis=-2) * speed_changes_rad_s
            )
            for lag_ticks in range(config.lag_k + 1)
        ]
    )
    tick_counts = (tick_indices + 1)[:, None]
    return backend.exponential_moving_sum(correlations, decay) / (1 - decay**tick_counts)


class DelayLagHistory:
    """Maintain recent action rows and exponential lag correlations."""

    def __init__(self, config: FeatureConfig, decay: float) -> None:
        self._decay = decay
        self._lag_count = config.lag_k + 1
        self._previous_speeds_rad_s = None
        self._actions: deque[np.ndarray] = deque(maxlen=self._lag_count)
        self._running_sum: FeatureArray = 0.0

    def step(self, parts: FrameParts, tick_count: int) -> np.ndarray:
        """Return float64 correlations (..., 4 * lag_count) in rad/s."""
        speeds_rad_s = parts.joint_speeds_rad_s
        speed_changes_rad_s = (
            speeds_rad_s - self._previous_speeds_rad_s
            if self._previous_speeds_rad_s is not None
            else 0 * speeds_rad_s
        )
        self._previous_speeds_rad_s = speeds_rad_s
        self._actions.appendleft(parts.last_actions)
        lagged_products = []
        for lag_ticks in range(self._lag_count):
            actions = (
                self._actions[lag_ticks]
                if lag_ticks < len(self._actions)
                else 0 * parts.last_actions
            )
            lagged_products.append(_pool_by_leg(actions * speed_changes_rad_s))
        correlations = np.concatenate(lagged_products, -1)
        self._running_sum = self._decay * self._running_sum + (1 - self._decay) * correlations
        return self._running_sum / (1 - self._decay**tick_count)

===== FILE deep/s2/features/events.py =====
"""Build causal peaks, counts, and ages for slip and saturation events."""

import numpy as np

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.s2.features.array_backend import ArrayBackend, FeatureArray, shift_ticks
from deep.s2.features.config import EVENT_NAMES, FeatureConfig
from deep.s2.features.physics import FrameParts


def _event_batch(
    is_active: FeatureArray,
    magnitude: FeatureArray,
    peak_keep: float,
    backend: ArrayBackend,
) -> list[FeatureArray]:
    tick_indices = backend.float_range(is_active.shape[-1], magnitude) + 0 * magnitude
    if peak_keep == 1.0:
        peak = backend.cumulative_max(magnitude, -1)
    else:
        # Compute the decayed maximum in log space to avoid overflow.
        log_keep = np.log(peak_keep)
        peak = backend.exponential(
            tick_indices * log_keep
            + backend.cumulative_max(
                backend.natural_log(backend.maximum(magnitude, 1e-300)) - tick_indices * log_keep,
                -1,
            )
        )
        peak = backend.where(peak <= 1e-290, 0.0, peak)
    active_weight = backend.to_float(is_active)
    count = backend.cumulative_sum(active_weight * (1 - shift_ticks(active_weight, 1, backend)), -1)
    last_tick = backend.cumulative_max(backend.where(is_active, tick_indices, -1.0), -1)
    since_s = backend.where(
        last_tick >= 0,
        (tick_indices - last_tick) * FRAME_PERIOD_S,
        (tick_indices + 1) * FRAME_PERIOD_S,
    )
    return [peak, count, since_s]


def event_features(parts: FrameParts, config: FeatureConfig, backend: ArrayBackend) -> FeatureArray:
    """Return (..., tick_count, 6) channels in backend dtype.

    Each event has peak magnitude (m/s for slip, ratio for saturation),
    event count, and time since the most recent active tick (s).
    """
    columns = []
    for name in EVENT_NAMES:
        columns.extend(
            _event_batch(
                parts.event_states[name], parts.event_magnitudes[name], config.peak_keep, backend
            )
        )
    return backend.stack(columns, -1)


class EventHistory:
    """Track one event type's peak, count, and last active tick."""

    def __init__(self, peak_keep: float) -> None:
        self._peak_keep = peak_keep
        self._peak: FeatureArray = 0.0
        self._count: FeatureArray = 0.0
        self._last_tick: FeatureArray = -1.0
        self._previous_weight: FeatureArray = 0.0

    def step(
        self, is_active: np.ndarray, magnitude: np.ndarray, tick_index: int
    ) -> list[FeatureArray]:
        """Return float64 peak, count, and age (s) arrays of shape (...,)."""
        self._peak = np.maximum(self._peak_keep * self._peak, magnitude)
        active_weight = is_active.astype(np.float64)
        self._count = self._count + active_weight * (1 - self._previous_weight)
        self._previous_weight = active_weight
        self._last_tick = np.where(is_active, float(tick_index), self._last_tick)
        # Before the first event, measure from one tick before the episode.
        since_s = np.where(
            self._last_tick >= 0,
            (tick_index - self._last_tick) * FRAME_PERIOD_S,
            (tick_index + 1) * FRAME_PERIOD_S,
        )
        return [self._peak + 0 * magnitude, self._count + 0 * magnitude, since_s + 0 * magnitude]

===== FILE deep/s2/features/evidence_stores.py =====
"""Build information-form evidence stores from gated per-frame readings."""

import numpy as np

from deep.s2.features.array_backend import ArrayBackend, FeatureArray, shift_ticks
from deep.s2.features.config import EVIDENCE_STORE_NAMES, FeatureConfig
from deep.s2.features.physics import FrameParts


def _event_reading_sum(
    gates: FeatureArray,
    readings: FeatureArray,
    rising: FeatureArray,
    count: FeatureArray,
    backend: ArrayBackend,
) -> FeatureArray:
    tick_indices = backend.integer_range(gates.shape[-1], gates) + 0 * backend.to_integer(gates)
    starts = backend.cumulative_max(backend.where(rising > 0, tick_indices, -1), -1)
    reading_prefix = backend.cumulative_sum(gates * readings, -1)
    gate_prefix = backend.cumulative_sum(gates, -1)
    start_indices = backend.maximum(starts, 0)
    # Subtract exclusive prefixes to isolate readings within the latest event.
    event_sum = reading_prefix - backend.gather_last(
        reading_prefix - gates * readings, start_indices
    )
    event_count = gate_prefix - backend.gather_last(gate_prefix - gates, start_indices)
    return backend.where(count > 0, event_sum / backend.maximum(event_count, 1.0), 0.0)


def _store_batch(
    gates: FeatureArray,
    readings: FeatureArray,
    config: FeatureConfig,
    store_index: int,
    backend: ArrayBackend,
) -> list[FeatureArray]:
    prior_weight = config.store_p0
    prior_reading = config.store_y0[store_index]
    rising = gates * (1 - shift_ticks(gates, 1, backend))
    count = backend.cumulative_sum(rising, -1)
    if config.store_mode == "frame":
        precision = prior_weight + backend.cumulative_sum(gates, -1)
        weighted_sum = prior_weight * prior_reading + backend.cumulative_sum(gates * readings, -1)
    else:
        last_mean = _event_reading_sum(gates, readings, rising, count, backend)
        closed_sum = backend.cumulative_sum(rising * shift_ticks(last_mean, 1, backend), -1)
        precision = prior_weight + count
        weighted_sum = prior_weight * prior_reading + closed_sum + last_mean
    return [
        precision,
        weighted_sum,
        weighted_sum / precision,
        1 / backend.square_root(precision),
        count,
    ]


def evidence_stores(
    parts: FrameParts, config: FeatureConfig, backend: ArrayBackend
) -> FeatureArray:
    """Return (..., tick_count, 15) columns with five per store.

    The output gives P, b, b/P, 1/sqrt(P), and event count in backend
    dtype. Each reading uses that store's physical units.
    """
    columns = []
    for store_index, name in enumerate(EVIDENCE_STORE_NAMES):
        columns.extend(
            _store_batch(
                parts.store_gates[name], parts.store_readings[name], config, store_index, backend
            )
        )
    return backend.stack(columns, -1)


class EvidenceStore:
    """Track a store's evidence across ticks for one or more episodes."""

    def __init__(self, config: FeatureConfig, store_index: int) -> None:
        self._is_frame_mode = config.store_mode == "frame"
        self._prior_weight = config.store_p0
        self._prior_weighted_sum = config.store_p0 * config.store_y0[store_index]
        self._precision: FeatureArray = self._prior_weight
        self._weighted_sum: FeatureArray = self._prior_weighted_sum
        self._count: FeatureArray = 0.0
        self._closed_sum: FeatureArray = 0.0
        self._event_sum: FeatureArray = 0.0
        self._event_count: FeatureArray = 0.0
        self._previous_gate: FeatureArray = 0.0

    def step(self, gate: np.ndarray, reading: np.ndarray) -> list[FeatureArray]:
        """Return this tick's five store values as float64 arrays of shape (...,)."""
        rise = gate * (1 - self._previous_gate)
        self._previous_gate = gate
        if self._is_frame_mode:
            self._precision = self._precision + gate
            self._weighted_sum = self._weighted_sum + gate * reading
        else:
            self._update_event(gate, reading, rise)
        self._count = self._count + rise
        precision = self._precision + 0 * reading
        weighted_sum = self._weighted_sum + 0 * reading
        return [
            precision,
            weighted_sum,
            weighted_sum / precision,
            1 / np.sqrt(precision),
            self._count + 0 * reading,
        ]

    def _update_event(self, gate: np.ndarray, reading: np.ndarray, rise: np.ndarray) -> None:
        # A rising gate closes the previous event and starts a new mean.
        self._closed_sum = self._closed_sum + np.where(
            (rise > 0) & (self._count > 0),
            self._event_sum / np.maximum(self._event_count, 1.0),
            0.0,
        )
        self._event_sum = np.where(rise > 0, 0.0, self._event_sum) + gate * reading
        self._event_count = np.where(rise > 0, 0.0, self._event_count) + gate
        self._precision = self._prior_weight + self._count + rise
        last_mean = np.where(
            self._count + rise > 0, self._event_sum / np.maximum(self._event_count, 1.0), 0.0
        )
        self._weighted_sum = self._prior_weighted_sum + self._closed_sum + last_mean

===== FILE deep/s2/features/kinematics.py =====
"""Derive longitudinal speed, slip and wheel-height differences from seen joints."""

from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE
from deep.s2.baselines import (
    CALF_LENGTH_M,
    CALF_REST_ANGLES_RAD,
    THIGH_LENGTH_M,
    THIGH_REST_ANGLES_RAD,
    WHEEL_RADIUS_M,
)
from deep.s2.features.array_backend import ArrayBackend, FeatureArray

# DHAV1W joint origins from dhav1w_rl.urdf, in FL, FR, RL, RR order.
HIP_FORWARD_M = (0.2235, 0.2235, -0.2235, -0.2235)
SIDE_SIGNS = (1, -1, 1, -1)
HIP_LATERAL_M = 0.0535
THIGH_LATERAL_M = 0.09435
WHEEL_LATERAL_M = 0.04596966
WHEEL_BELOW_CALF_M = 0.22088353


def physics_inputs(frames: FeatureArray, backend: ArrayBackend) -> FeatureArray:
    """Return floating (..., 10) extras from held frames (..., 60).

    The columns are four leg speeds and four slips (m/s), followed by the
    front-minus-rear and left-minus-right low wheel height differences (m).
    """
    joint_shape = frames.shape[:-1] + (4, 4)
    poses_rad = frames[..., FRAME_SLICES["joint_positions"]].reshape(joint_shape)
    speeds_rad_s = (
        frames[..., FRAME_SLICES["joint_speeds"]].reshape(joint_shape) / JOINT_SPEED_SCALE
    )
    thigh_rad, calf_rad = poses_rad[..., 1], poses_rad[..., 2]
    thigh_speed_rad_s, calf_speed_rad_s = speeds_rad_s[..., 1], speeds_rad_s[..., 2]
    # Positive leg pitch moves the wheel backward relative to the base, making its
    # compensating base-speed term positive, like the forward rolling contribution.
    rim_m_s = WHEEL_RADIUS_M * speeds_rad_s[..., 3]
    leg_m_s = (
        rim_m_s
        + THIGH_LENGTH_M * backend.cosine(thigh_rad) * thigh_speed_rad_s
        + CALF_LENGTH_M
        * backend.cosine(thigh_rad + calf_rad)
        * (thigh_speed_rad_s + calf_speed_rad_s)
    )
    slip_m_s = rim_m_s - backend.max_channel(leg_m_s)[..., None]
    gravity = frames[..., FRAME_SLICES["gravity_body_frame"]]
    wheel_down_m = _wheel_down_m(poses_rad, gravity, backend)
    # Maximum down projection is the minimum height in each pair.
    front_m = backend.maximum(wheel_down_m[..., 0], wheel_down_m[..., 1])
    rear_m = backend.maximum(wheel_down_m[..., 2], wheel_down_m[..., 3])
    left_m = backend.maximum(wheel_down_m[..., 0], wheel_down_m[..., 2])
    right_m = backend.maximum(wheel_down_m[..., 1], wheel_down_m[..., 3])
    return backend.concatenate(
        [leg_m_s, slip_m_s, (rear_m - front_m)[..., None], (right_m - left_m)[..., None]]
    )


def _wheel_down_m(
    poses_rad: FeatureArray, gravity: FeatureArray, backend: ArrayBackend
) -> FeatureArray:
    """Project four wheel-centre positions (m) onto the observed down unit vector."""
    hip_rad = poses_rad[..., 0]
    thigh_rad = poses_rad[..., 1] + backend.constant_like(THIGH_REST_ANGLES_RAD, poses_rad)
    calf_rad = poses_rad[..., 2] + backend.constant_like(CALF_REST_ANGLES_RAD, poses_rad)
    leg_forward_m = -THIGH_LENGTH_M * backend.sine(thigh_rad) - WHEEL_BELOW_CALF_M * backend.sine(
        thigh_rad + calf_rad
    )
    leg_up_m = -THIGH_LENGTH_M * backend.cosine(thigh_rad) - WHEEL_BELOW_CALF_M * backend.cosine(
        thigh_rad + calf_rad
    )
    side = backend.constant_like(SIDE_SIGNS, poses_rad)
    leg_lateral_m = side * (THIGH_LATERAL_M + WHEEL_LATERAL_M)
    hip_sine, hip_cosine = backend.sine(hip_rad), backend.cosine(hip_rad)
    forward_m = backend.constant_like(HIP_FORWARD_M, poses_rad) + leg_forward_m
    lateral_m = side * HIP_LATERAL_M + hip_cosine * leg_lateral_m - hip_sine * leg_up_m
    up_m = hip_sine * leg_lateral_m + hip_cosine * leg_up_m
    return forward_m * gravity[..., 0:1] + lateral_m * gravity[..., 1:2] + up_m * gravity[..., 2:3]

===== FILE deep/s2/features/physics.py =====
"""Prepare calibrated per-frame, evidence, and event channels."""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import ArrayLike

from deep.s0.physics import GRAVITY_M_S2, ROBOT_MASS_KG, WHEEL_COUNT
from deep.s1.frame_layout import (
    BODY_RATE_SCALE,
    FRAME_SLICES,
    JOINT_SPEED_SCALE,
    KNEE_JOINTS,
    WHEEL_JOINTS,
)
from deep.s2.features.array_backend import ArrayBackend, FeatureArray
from deep.s2.features.backends import NumpyBackend
from deep.s2.features.calibration import FeatureCalibration
from deep.s2.features.config import FeatureConfig

LEG_JOINT_INDICES = [index for index in range(16) if index % 4 != 3]
SATURATION_RATIO_LIMIT = 5.0
MINIMUM_TORQUE_CAP_NM = 1e-6
NOMINAL_WHEEL_LOAD_N = ROBOT_MASS_KG * GRAVITY_M_S2 / WHEEL_COUNT


def hold_last(frames: ArrayLike) -> np.ndarray:
    """Return float64 (..., tick_count, 60) frames with finite readings.

    Use the last finite reading in each channel, or zero before the
    first reading of that channel.
    """
    backend = NumpyBackend()
    return cast(np.ndarray, hold_last_array(backend.as_float_array(frames), backend))


def hold_last_array(frames: FeatureArray, backend: ArrayBackend) -> FeatureArray:
    """Forward-fill nonfinite entries using the input array's dtype and device."""
    is_finite = backend.is_finite(frames)
    # The all-finite shortcut is NumPy only: on a GPU tensor `.all()` would force a host sync.
    if isinstance(backend, NumpyBackend) and is_finite.all():
        return frames
    # Put time last so each gather can use a different tick per channel.
    is_finite = is_finite.swapaxes(-1, -2)
    indices = backend.where(is_finite, backend.integer_range(frames.shape[-2], frames), -1)
    last_indices = backend.cumulative_max(indices, -1)
    previous = backend.gather_last(frames.swapaxes(-1, -2), backend.maximum(last_indices, 0))
    return backend.where(last_indices >= 0, previous, 0.0).swapaxes(-1, -2)


@dataclass(frozen=True)
class FrameParts:
    """Derived arrays with the frame's leading axes and backend dtype.

    Physics has 26 columns. Joint speeds (rad/s) and actions each have
    16. Store readings, 0/1 gates, event magnitudes and Boolean event
    states have one value per frame.
    """

    frames: FeatureArray
    physics: FeatureArray
    joint_speeds_rad_s: FeatureArray
    last_actions: FeatureArray
    store_gates: dict[str, FeatureArray]
    store_readings: dict[str, FeatureArray]
    event_magnitudes: dict[str, FeatureArray]
    event_states: dict[str, FeatureArray]


@dataclass(frozen=True)
class _WheelValues:
    speed_rad_s: FeatureArray
    requested_torque_nm: FeatureArray
    cap_nm: FeatureArray
    torque_nm: FeatureArray
    force_n: FeatureArray
    rim_speed_m_s: FeatureArray
    no_load_speed_rad_s: FeatureArray


class FramePhysics:
    """Evaluate shared frame equations with one backend and calibration."""

    def __init__(
        self, config: FeatureConfig, calibration: FeatureCalibration, backend: ArrayBackend
    ) -> None:
        self.config = config
        self.calibration = calibration
        self.backend = backend

    def _constant(
        self, name: str, frames: FeatureArray, time_axes: int, *, is_joint: bool
    ) -> FeatureArray:
        values = self.backend.constant_like(getattr(self.calibration, name), frames)
        if values.ndim == (2 if is_joint else 1):
            channel_shape = (values.shape[1],) if is_joint else (1,)
            values = values.reshape((values.shape[0],) + (1,) * time_axes + channel_shape)
        return values

    def _leg_torques_nm(
        self, frames: FeatureArray, speeds_rad_s: FeatureArray, time_axes: int
    ) -> FeatureArray:
        positions_rad = frames[..., FRAME_SLICES["joint_positions"]][..., LEG_JOINT_INDICES]
        actions = frames[..., FRAME_SLICES["last_action"]][..., LEG_JOINT_INDICES]
        kp, kd, scale_rad, effort_nm = (
            self._constant(name, frames, time_axes, is_joint=True)
            for name in ("leg_kp", "leg_kd", "leg_action_scale_rad", "leg_effort_nm")
        )
        torques_nm = (
            kp * (scale_rad * actions - positions_rad) - kd * speeds_rad_s[..., LEG_JOINT_INDICES]
        )
        if self.config.clip_legs:
            torques_nm = self.backend.clip(torques_nm, -effort_nm, effort_nm)
        return torques_nm

    def _wheels(
        self, frames: FeatureArray, speeds_rad_s: FeatureArray, time_axes: int
    ) -> _WheelValues:
        backend = self.backend
        kd, scale_rad_s, radius_m, stall_nm, no_load_speed_rad_s = (
            self._constant(name, frames, time_axes, is_joint=False)
            for name in (
                "wheel_kd",
                "wheel_action_scale_rad_s",
                "wheel_radius_m",
                "wheel_stall_torque_nm",
                "wheel_no_load_speed_rad_s",
            )
        )
        speed_rad_s = speeds_rad_s[..., WHEEL_JOINTS]
        actions = frames[..., FRAME_SLICES["last_action"]][..., WHEEL_JOINTS]
        requested_torque_nm = kd * (scale_rad_s * actions - speed_rad_s)
        is_motoring = requested_torque_nm * speed_rad_s > 0
        cap_nm = backend.where(
            is_motoring,
            stall_nm
            * backend.clip(1 - backend.absolute(speed_rad_s) / no_load_speed_rad_s, 0.0, 1.0),
            stall_nm + 0 * speed_rad_s,
        )
        torque_nm = backend.clip(requested_torque_nm, -cap_nm, cap_nm)
        return _WheelValues(
            speed_rad_s,
            requested_torque_nm,
            cap_nm,
            torque_nm,
            torque_nm / radius_m,
            speed_rad_s * radius_m,
            no_load_speed_rad_s,
        )

    def frame_parts(self, frames: FeatureArray, *, time_axes: int = 1) -> FrameParts:
        """Compute features of (..., 60) frames without reading other ticks.

        Set time_axes to 1 for (episode_count, tick_count, 60) or 0
        for (episode_count, 60) when using per-episode calibration.
        """
        backend = self.backend
        speeds_rad_s = frames[..., FRAME_SLICES["joint_speeds"]] / JOINT_SPEED_SCALE
        gravity = frames[..., FRAME_SLICES["gravity_body_frame"]]
        leg_torques_nm = self._leg_torques_nm(frames, speeds_rad_s, time_axes)
        wheels = self._wheels(frames, speeds_rad_s, time_axes)
        leading_shape = leg_torques_nm.shape[:-1]
        torques_nm = backend.concatenate(
            [
                leg_torques_nm.reshape(leading_shape + (4, 3)),
                wheels.torque_nm.reshape(leading_shape + (4, 1)),
            ]
        ).reshape(leading_shape + (16,))
        pitch_rad = backend.arctan2(
            -gravity[..., 0], backend.hypotenuse(gravity[..., 1], gravity[..., 2])
        )
        roll_rad = backend.arctan2(gravity[..., 1], -gravity[..., 2])
        physics = backend.concatenate(
            [
                torques_nm,
                wheels.force_n,
                wheels.rim_speed_m_s,
                pitch_rad[..., None],
                roll_rad[..., None],
            ]
        )
        is_slipping, slip_m_s, grip = self._slip(wheels)
        is_saturated, saturation_ratio, motor = self._saturation(wheels)
        has_payload_evidence, payload = self._payload(frames, speeds_rad_s, torques_nm)
        return FrameParts(
            frames,
            physics,
            speeds_rad_s,
            frames[..., FRAME_SLICES["last_action"]],
            {
                "grip": backend.to_float(is_slipping),
                "motor": backend.to_float(is_saturated),
                "payload": backend.to_float(has_payload_evidence),
            },
            {"grip": grip, "motor": motor, "payload": payload},
            {"slip": slip_m_s, "sat": saturation_ratio},
            {"slip": is_slipping, "sat": is_saturated},
        )

    def _slip(self, wheels: _WheelValues) -> tuple[FeatureArray, FeatureArray, FeatureArray]:
        backend = self.backend
        # Rim speed relative to the median is available without a body speed sensor.
        sorted_speeds_m_s = backend.sort_channels(wheels.rim_speed_m_s)
        deviation_m_s = backend.absolute(
            wheels.rim_speed_m_s - 0.5 * (sorted_speeds_m_s[..., 1:2] + sorted_speeds_m_s[..., 2:3])
        )
        is_slipping = deviation_m_s > self.config.slip_thr
        grip = (
            backend.max_channel(backend.where(is_slipping, backend.absolute(wheels.force_n), 0.0))
            / NOMINAL_WHEEL_LOAD_N
        )
        return is_slipping.any(-1), backend.max_channel(deviation_m_s), grip

    def _saturation(self, wheels: _WheelValues) -> tuple[FeatureArray, FeatureArray, FeatureArray]:
        backend = self.backend
        is_saturated = backend.absolute(wheels.requested_torque_nm) > wheels.cap_nm
        ratio = backend.clip(
            backend.absolute(wheels.requested_torque_nm)
            / backend.maximum(wheels.cap_nm, MINIMUM_TORQUE_CAP_NM),
            0.0,
            SATURATION_RATIO_LIMIT,
        )
        motor = backend.max_channel(
            backend.where(
                is_saturated, backend.absolute(wheels.speed_rad_s) / wheels.no_load_speed_rad_s, 0.0
            )
        )
        return is_saturated.any(-1), backend.max_channel(ratio), motor

    def _payload(
        self, frames: FeatureArray, speeds_rad_s: FeatureArray, torques_nm: FeatureArray
    ) -> tuple[FeatureArray, FeatureArray]:
        backend = self.backend
        gyro_rad_s = frames[..., FRAME_SLICES["body_rate"]] / BODY_RATE_SCALE
        gravity = frames[..., FRAME_SLICES["gravity_body_frame"]]
        is_quiet = (
            backend.square_root((gyro_rad_s * gyro_rad_s).sum(-1)) < self.config.quiet_gyro
        ) & (
            backend.max_channel(backend.absolute(speeds_rad_s[..., LEG_JOINT_INDICES]))
            < self.config.quiet_qd
        )
        knee_load_nm = backend.absolute(torques_nm[..., KNEE_JOINTS]).sum(-1)
        return (
            is_quiet & (knee_load_nm > self.config.knee_min),
            knee_load_nm / backend.maximum(-gravity[..., 2], 0.5),
        )

===== FILE deep/s2/features/running_means.py =====
"""Compute causal whole-episode averages in batch or one tick at a time."""

from deep.s2.features.array_backend import ArrayBackend, FeatureArray
from deep.s2.features.config import FeatureConfig
from deep.s2.features.physics import FrameParts


def _mean_inputs(parts: FrameParts, config: FeatureConfig, backend: ArrayBackend) -> FeatureArray:
    channels = {"frame": parts.frames, "phys_plus": parts.physics}
    return backend.concatenate([channels[source] for source in config.run_mean_of])


def running_means(parts: FrameParts, config: FeatureConfig, backend: ArrayBackend) -> FeatureArray:
    """Average inputs through each tick of (..., tick_count, channel_count)."""
    values = _mean_inputs(parts, config, backend)
    tick_counts = (backend.float_range(parts.frames.shape[-2], parts.frames) + 1)[:, None]
    return backend.cumulative_sum(values, -2) / tick_counts


class RunningMean:
    """Accumulate float64 frame and enhanced physics channels."""

    def __init__(self, config: FeatureConfig, backend: ArrayBackend) -> None:
        self.config = config
        self.backend = backend
        self._sum = 0.0

    def step(self, parts: FrameParts, tick_count: int) -> FeatureArray:
        """Return the updated mean with shape (..., channel_count)."""
        self._sum = self._sum + _mean_inputs(parts, self.config, self.backend)
        return self._sum / tick_count

===== FILE deep/s2/features/streaming.py =====
"""Build causal Stage 2 features one frame at a time."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.s2.features.backends import NumpyBackend
from deep.s2.features.calibration import CalibrationInput, FeatureCalibration
from deep.s2.features.config import EVENT_NAMES, EVIDENCE_STORE_NAMES, FeatureConfig
from deep.s2.features.delay_lags import DelayLagHistory
from deep.s2.features.events import EventHistory
from deep.s2.features.evidence_stores import EvidenceStore
from deep.s2.features.kinematics import physics_inputs
from deep.s2.features.physics import FramePhysics
from deep.s2.features.running_means import RunningMean
from deep.s2.features.thin_filter import ThinnedHistory


class FeatureStream:
    """Accumulate float64 feature values and Boolean fill one tick at a time.

    Call reset at each episode boundary. Each frame has shape (60,) or
    (episode_count, 60). For parallel episodes, calibration can hold a
    saved dictionary per episode.
    """

    def __init__(
        self,
        config: FeatureConfig | Mapping[str, Any] | None = None,
        calibration: CalibrationInput = None,
    ) -> None:
        self.config = (
            config.validate()
            if isinstance(config, FeatureConfig)
            else FeatureConfig.from_dict(config)
        )
        self._backend = NumpyBackend()
        self._physics = FramePhysics(
            self.config, FeatureCalibration.from_saved(calibration), self._backend
        )
        self._history_depth = max(self.config.thinned_ages_ticks()) + self.config.thin_box
        self._lag_decay = np.exp(-FRAME_PERIOD_S / self.config.lag_fade_s)
        self._previous_frame: np.ndarray | float
        self.reset()

    @property
    def filled_frame(self) -> np.ndarray | float:
        """Return the last float64 frame after hold-last, or 0.0 after reset."""
        return self._previous_frame

    def reset(self) -> None:
        """Clear the saved frame and all per-episode recursions."""
        self._tick_count = 0
        self._previous_frame = 0.0
        self._mean = RunningMean(self.config, self._backend)
        self._stores = {
            name: EvidenceStore(self.config, index)
            for index, name in enumerate(EVIDENCE_STORE_NAMES)
        }
        self._events = {name: EventHistory(self.config.peak_keep) for name in EVENT_NAMES}
        self._lags = DelayLagHistory(self.config, self._lag_decay)
        self._thin = ThinnedHistory(self.config, self._history_depth)

    def step(self, frame: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Return float64 values and Boolean fill of shape (..., channel_count)."""
        config = self.config
        frame = self._backend.as_float_array(frame)
        frame = np.where(np.isfinite(frame), frame, self._previous_frame)
        self._previous_frame = frame
        parts = self._physics.frame_parts(frame, time_axes=0)
        tick_index = self._tick_count
        self._tick_count += 1
        values, fills = [], []

        def append(channels: np.ndarray, fill: np.ndarray | None = None) -> None:
            values.append(channels)
            fills.append(np.zeros(channels.shape, bool) if fill is None else fill)

        if config.phys_plus:
            append(parts.physics)
        if config.run_mean:
            append(self._mean.step(parts, self._tick_count))
        if config.stores:
            store_columns = [
                column
                for name, store in self._stores.items()
                for column in store.step(parts.store_gates[name], parts.store_readings[name])
            ]
            append(np.stack(store_columns, -1))
        if config.events:
            event_columns = [
                column
                for name, event in self._events.items()
                for column in event.step(
                    parts.event_states[name], parts.event_magnitudes[name], tick_index
                )
            ]
            append(np.stack(event_columns, -1))
        if config.delay_lags:
            append(self._lags.step(parts, self._tick_count))
        if config.thin_filter:
            append(*self._thin.step(frame, tick_index))
        if config.age:
            age_s = tick_index * FRAME_PERIOD_S + 0 * frame[..., :1]
            append(np.concatenate([age_s, np.log1p(age_s)], -1))
        if config.physics_inputs:
            append(physics_inputs(frame, self._backend))
        if not values:
            return frame[..., :0], np.zeros(frame.shape[:-1] + (0,), bool)
        return np.concatenate(values, -1), np.concatenate(fills, -1)

    def stream_episode(self, frames: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Reset and stream a (tick_count, 60) episode in tick order.

        Return float64 values and Boolean fill of shape
        (tick_count, channel_count).
        """
        self.reset()
        values, fill = zip(
            *(self.step(frame) for frame in self._backend.as_float_array(frames)), strict=True
        )
        return np.stack(values), np.stack(fill)

===== FILE deep/s2/features/thin_filter.py =====
"""Build Stage 2 F2 rows with causal box averages over evaluator frames."""

from collections import deque

import numpy as np

from deep.s2.features.array_backend import ArrayBackend, FeatureArray
from deep.s2.features.config import FeatureConfig


def thin_filter(
    frames: FeatureArray, config: FeatureConfig, backend: ArrayBackend
) -> tuple[FeatureArray, FeatureArray]:
    """Return (..., tick_count, width) box averages and Boolean fill mask.

    Each age contributes 60 channels with the source frame's units.
    The optional final columns indicate which ages contain real frames.
    """
    prefix_shape = frames.shape[:-2] + (1, frames.shape[-1])
    prefix_sum = backend.concatenate(
        [backend.zeros_like_shape(prefix_shape, frames), backend.cumulative_sum(frames, -2)], -2
    )
    values, real_rows = [], []
    tick_indices = np.arange(frames.shape[-2])
    for age_ticks in config.thinned_ages_ticks():
        end = tick_indices - age_ticks
        start = np.maximum(end - config.thin_box + 1, 0)
        has_row = end >= 0
        end_exclusive = np.where(has_row, end + 1, 0)
        start = np.where(has_row, start, 0)
        frame_counts = np.where(has_row, end_exclusive - start, 1).astype(np.float64)[:, None]
        box = (
            backend.take_ticks(prefix_sum, end_exclusive) - backend.take_ticks(prefix_sum, start)
        ) / backend.constant_like(frame_counts, frames)
        has_row_weight = backend.constant_like(has_row.astype(np.float64)[:, None], frames)
        values.append(box * has_row_weight)
        real_rows.append(has_row_weight + 0 * frames[..., :1])
    channels = backend.concatenate(values)
    fill = backend.concatenate([row + 0 * frames for row in real_rows]) < 0.5
    if config.thin_mask:
        mask_channels = backend.concatenate(real_rows)
        channels = backend.concatenate([channels, mask_channels])
        fill = backend.concatenate([fill, backend.false_like(mask_channels)])
    return channels, fill


class ThinnedHistory:
    """Keep enough recent frames for each box average."""

    def __init__(self, config: FeatureConfig, depth: int) -> None:
        self._config = config
        self._ages_ticks = tuple(config.thinned_ages_ticks())
        self._frames: deque[np.ndarray] = deque(maxlen=depth)

    def step(self, frame: np.ndarray, tick_index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return float64 values and Boolean fill of shape (..., width)."""
        self._frames.append(frame)
        values, real_rows = [], []
        for age_ticks in self._ages_ticks:
            if age_ticks <= tick_index:
                oldest_age_ticks = min(age_ticks + self._config.thin_box - 1, tick_index)
                box = sum(
                    self._frames[-1 - index] for index in range(age_ticks, oldest_age_ticks + 1)
                ) / (oldest_age_ticks - age_ticks + 1)
                values.append(box)
                real_rows.append(1.0)
            else:
                values.append(0 * frame)
                real_rows.append(0.0)
        channels = np.concatenate(values, -1)
        fill = np.concatenate([np.full(frame.shape, weight < 0.5) for weight in real_rows], -1)
        if self._config.thin_mask:
            mask = np.concatenate(
                [np.full(frame.shape[:-1] + (1,), weight) for weight in real_rows], -1
            )
            channels = np.concatenate([channels, mask], -1)
            fill = np.concatenate([fill, np.zeros(mask.shape, bool)], -1)
        return channels, fill

===== FILE deep/s2/targets/__init__.py =====
"""Describe recorded truth columns and derived labels for Stage 2.

Look up a saved column or label by name to get its Head record with
kind and reader stages. Recorded names follow the collection layout.

>>> from deep.s2.targets import HEAD_BY_NAME, RECORDED_HEAD_NAMES
>>> first_head = HEAD_BY_NAME[RECORDED_HEAD_NAMES[0]]
>>> first_head.read_by
('S3', 'S4')
"""

from deep.s2.targets.groups import (
    DEFAULT_GUESSES,
    E13_GUESSES,
    FALL_HORIZON_S,
    JOINT_NAMES,
    LABEL_MODES,
    NEW_CANDIDATES,
    SIGMA_FLOOR,
    WHEEL_NAMES,
)
from deep.s2.targets.heads import (
    DERIVED_HEADS,
    FALL_HEAD_NAMES,
    HEAD_BY_NAME,
    RECORDED_COLUMN_BY_NAME,
    RECORDED_HEAD_NAMES,
    RECORDED_HEADS,
    Head,
    HeadKind,
)

__all__ = [
    "DEFAULT_GUESSES",
    "DERIVED_HEADS",
    "E13_GUESSES",
    "FALL_HEAD_NAMES",
    "FALL_HORIZON_S",
    "HEAD_BY_NAME",
    "JOINT_NAMES",
    "LABEL_MODES",
    "NEW_CANDIDATES",
    "RECORDED_COLUMN_BY_NAME",
    "RECORDED_HEAD_NAMES",
    "RECORDED_HEADS",
    "SIGMA_FLOOR",
    "WHEEL_NAMES",
    "Head",
    "HeadKind",
]

===== FILE deep/s2/targets/groups.py =====
"""Group target names and label settings used in Stage 2 experiments."""

WHEEL_NAMES = ["FL", "FR", "RL", "RR"]
JOINT_NAMES = [
    f"{leg}_{joint}" for leg in WHEEL_NAMES for joint in ("hip", "thigh", "calf", "wheel")
]

FALL_HORIZON_S = {"fall_h05": 0.5, "fall_h10": 1.0}

# The combined guess list is the starting set for the O6 experiments.
E13_GUESSES = (
    ["vx", "vy", "vz", "height"]
    + [f"contact_{wheel}" for wheel in WHEEL_NAMES]
    + [f"slip_{wheel}" for wheel in WHEEL_NAMES]
    + ["grip", "payload", "slope", "motor", "push_recent"]
    + [f"use_{joint}" for joint in JOINT_NAMES]
    + ["cmd_delay_ms", "obs_delay_ms"]
)
NEW_CANDIDATES = [
    "vx_com",
    "vy_com",
    "rolling",
    "sinkage",
    "stickiness",
    "air_drag",
    "side_slope",
    "drop_recent",
    "tick_s",
    "resistance",
    "payload_z",
    "saturated",
    "bus_sag",
    "battery_r",
] + [f"slip_flag_{wheel}" for wheel in WHEEL_NAMES]
DEFAULT_GUESSES = E13_GUESSES + NEW_CANDIDATES

# M2 uses the lower bound until the first evidence event, then the
# actual value. M1 uses the actual value throughout and M3 uses the
# always-visible margin.
LABEL_MODES = {
    "grip": {"M1": "grip", "M2": "grip_bound", "M3": "grip_margin"},
    "motor": {"M1": "motor", "M2": "motor_bound", "M3": "torque_headroom"},
}

# Floors in each head's label units reflect label resolution or noise.
# This bounds the NLL gain from predicting a repeated nominal value.
SIGMA_FLOOR = {
    # speeds, m/s: 1 cm/s, far below the speed differences any later stage acts on
    "vx": 0.01,
    "vy": 0.01,
    "vz": 0.01,
    "vx_com": 0.01,
    "vy_com": 0.01,
    **{f"slip_{wheel}": 0.01 for wheel in WHEEL_NAMES},
    "height": 0.002,  # m: ray height over terrain; contact penetration is ~mm
    "grip": 0.005,  # mu, ratio
    "payload": 0.05,  # kg
    "payload_z": 0.005,  # m (range -0.03..0.21)
    "slope": 0.1,
    "side_slope": 0.1,  # degrees
    "motor": 0.005,  # kt x voltage, ratio
    "rolling": 0.005,  # c_r, ratio (range 0..0.34)
    "sinkage": 0.001,  # m: 1 mm
    "stickiness": 0.05,  # N (surface stick_n, range 0..9)
    "air_drag": 0.005,  # C_d A, m^2 (range 0..0.25)
    "resistance": 0.005,  # c_r + drag / (m g), ratio
    "cmd_delay_ms": 1.0,
    "obs_delay_ms": 1.0,  # ms
    "tick_s": 0.001,  # s: 1 ms on a 14-26 ms period
    "bus_sag": 0.001,  # ratio, typically 0.95 to 1.0
    "battery_r": 0.0005,  # ohm (range 0.02..0.05)
    **{f"use_{joint}": 0.005 for joint in JOINT_NAMES},  # |tau| / limit, ratio
}

===== FILE deep/s2/targets/heads.py =====
"""Define Stage 2 targets in the column order written by collect."""

from dataclasses import dataclass
from typing import Literal

HeadKind = Literal["gauss", "bern", "aux"]


@dataclass(frozen=True)
class Head:
    """Describe a named target, its output distribution, and its reader stages.

    Gaussian heads predict a mean and spread. Bernoulli heads predict a
    probability. Auxiliary columns supply labels, slices, or checks.
    """

    name: str
    kind: HeadKind
    read_by: tuple[str, ...]


# Keep this order aligned with the truth row written by collect.
RECORDED_HEADS = (
    Head("vx", "gauss", ("S3", "S4")),
    Head("vy", "gauss", ("S3", "S4")),
    Head("vz", "gauss", ("S4",)),
    Head("height", "gauss", ("S3", "S4")),
    Head("vx_com", "gauss", ("S3", "S4")),
    Head("vy_com", "gauss", ("S3", "S4")),
    Head("contact_FL", "bern", ("S4",)),
    Head("contact_FR", "bern", ("S4",)),
    Head("contact_RL", "bern", ("S4",)),
    Head("contact_RR", "bern", ("S4",)),
    Head("slip_FL", "gauss", ("S3",)),
    Head("slip_FR", "gauss", ("S3",)),
    Head("slip_RL", "gauss", ("S3",)),
    Head("slip_RR", "gauss", ("S3",)),
    Head("slip_flag_FL", "bern", ("S3",)),
    Head("slip_flag_FR", "bern", ("S3",)),
    Head("slip_flag_RL", "bern", ("S3",)),
    Head("slip_flag_RR", "bern", ("S3",)),
    Head("grip", "gauss", ("S3",)),
    Head("payload", "gauss", ("S3", "S4")),
    Head("payload_z", "gauss", ("S4",)),
    Head("slope", "gauss", ("S3", "S4")),
    Head("side_slope", "gauss", ("S3", "S4")),
    Head("motor", "gauss", ("S3",)),
    Head("rolling", "gauss", ("S3",)),
    Head("sinkage", "gauss", ("S3", "S4")),
    Head("stickiness", "gauss", ("S4",)),
    Head("air_drag", "gauss", ("S3",)),
    Head("resistance", "gauss", ("S3",)),
    Head("cmd_delay_ms", "gauss", ("S4",)),
    Head("obs_delay_ms", "gauss", ("S4",)),
    Head("tick_s", "gauss", ("S4",)),
    Head("bus_sag", "gauss", ("S3",)),
    Head("battery_r", "gauss", ("S3",)),
    Head("push_recent", "bern", ("S4", "S5")),
    Head("drop_recent", "bern", ("S4", "S5")),
    Head("saturated", "bern", ("S3", "S5")),
    Head("use_FL_hip", "gauss", ("S3", "S5")),
    Head("use_FL_thigh", "gauss", ("S3", "S5")),
    Head("use_FL_calf", "gauss", ("S3", "S5")),
    Head("use_FL_wheel", "gauss", ("S3", "S5")),
    Head("use_FR_hip", "gauss", ("S3", "S5")),
    Head("use_FR_thigh", "gauss", ("S3", "S5")),
    Head("use_FR_calf", "gauss", ("S3", "S5")),
    Head("use_FR_wheel", "gauss", ("S3", "S5")),
    Head("use_RL_hip", "gauss", ("S3", "S5")),
    Head("use_RL_thigh", "gauss", ("S3", "S5")),
    Head("use_RL_calf", "gauss", ("S3", "S5")),
    Head("use_RL_wheel", "gauss", ("S3", "S5")),
    Head("use_RR_hip", "gauss", ("S3", "S5")),
    Head("use_RR_thigh", "gauss", ("S3", "S5")),
    Head("use_RR_calf", "gauss", ("S3", "S5")),
    Head("use_RR_wheel", "gauss", ("S3", "S5")),
    Head("mu_used_FL", "aux", ()),
    Head("mu_used_FR", "aux", ()),
    Head("mu_used_RL", "aux", ()),
    Head("mu_used_RR", "aux", ()),
    Head("grip_bound", "aux", ()),
    Head("motor_bound", "aux", ()),
    Head("grip_margin", "aux", ()),
    Head("torque_headroom", "aux", ()),
    Head("fall", "aux", ()),
    Head("leg_hit", "aux", ()),
    Head("probe_active", "aux", ()),
    Head("event_slip", "aux", ()),
    Head("event_saturation", "aux", ()),
    Head("event_action_step", "aux", ()),
)

# Dataset labels derive these from the episode clock. An unfinished
# horizon or a blow-up leaves the label missing.
DERIVED_HEADS = (
    Head("fall_h05", "bern", ("S5",)),
    Head("fall_h10", "bern", ("S5",)),
)

RECORDED_HEAD_NAMES = [head.name for head in RECORDED_HEADS]
RECORDED_COLUMN_BY_NAME = {head.name: index for index, head in enumerate(RECORDED_HEADS)}
HEAD_BY_NAME = {head.name: head for head in (*RECORDED_HEADS, *DERIVED_HEADS)}
FALL_HEAD_NAMES = [head.name for head in DERIVED_HEADS]

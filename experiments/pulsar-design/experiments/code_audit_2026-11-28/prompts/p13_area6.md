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

## YOUR AREA 6: files below

===== FILE deep/standard_report/episode_source.py =====
"""Stream raw collect episodes with the trainer's clock, cleaning mask and scored ticks."""

from collections.abc import Collection, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from deep.data import labels, split
from deep.data.cleaning.filters import EpisodeFilters
from deep.data.cleaning.rules import episode_cut
from deep.data.pack.view import PackedView
from deep.data.split import keys
from deep.s2 import targets
from deep.training.prediction import OUTPUT_HEADS, PRED_SETS, PREDICTION_FIELDS, add_episode_rows
from deep.training.store import Store

FIT_SET = "val_fit"
ACTIVE_SETS = ("train", FIT_SET, *PRED_SETS)
SCREEN_HEADS = list(targets.DEFAULT_GUESSES)


@dataclass
class Episode:
    """One raw episode with the screen's float32 clock and supervision mask.

    Attributes
    ----------
    raw : dict
        Collect record (``seen``, ``truth``, ``sent``, ``t``, ``world``, ``key``, ...).
    set_name : str
        Split set of the episode key.
    time_s : ndarray
        Float64 (tick_count,) clock in seconds, rounded through float32 like the trainer.
    tick_indices : ndarray
        Int (tick_count,) tick index 0..tick_count-1.
    is_supervised : ndarray
        Bool (tick_count,) supervision mask after the cleaning cut.
    cut_tick : int
        Cleaning cut tick, -1 when the episode is not cut.
    is_blowup : bool
        Whether the cleaning rule marks the episode as a blow-up.
    """

    raw: dict[str, Any]
    set_name: str
    time_s: np.ndarray
    tick_indices: np.ndarray
    is_supervised: np.ndarray
    cut_tick: int
    is_blowup: bool

    @property
    def key(self) -> str:
        """Return the episode key."""
        return self.raw["key"]

    def get_labels(self, heads: Collection[str], modes: object = None) -> np.ndarray:
        """Return float32 labels (tick_count, head_count) in physical units, NaN if missing."""
        return labels.labels(
            self.raw["truth"], list(heads), modes, self.time_s, self.raw["world"]
        ).astype(np.float32)

    def trainer_record(self) -> dict[str, Any]:
        """Expose the packed trainer's episode fields used by the input builders."""
        return {
            "frames": np.asarray(self.raw["seen"], np.float32),
            "key": self.raw["key"],
            "epi": self.raw["idx"],
            "t": self.time_s,
            "tick": self.tick_indices,
            "cut": self.cut_tick,
            "events": np.empty((len(self.tick_indices), 0), np.float32),
        }


def make_episode(raw: dict[str, Any], set_name: str) -> Episode:
    """Run the pack cleaner on a one-episode view."""
    tick_count = len(raw["t"])
    view = SimpleNamespace(offsets=np.array([0, tick_count]))
    filters = EpisodeFilters.empty(cast("PackedView", view))
    stop_tick, is_blowup, _ = episode_cut(raw["truth"])
    record = {**raw, "e": 0, "rows": (0, tick_count), "act": raw["sent"]}
    bad_rows = filters.record(record, stop_tick, is_blowup=is_blowup)
    is_supervised = np.zeros(tick_count, bool)
    is_supervised[:stop_tick] = ~bad_rows
    return Episode(
        raw,
        set_name,
        np.asarray(raw["t"], np.float32).astype(np.float64),
        np.arange(tick_count),
        is_supervised,
        int(filters.cut_ticks[0]),
        is_blowup,
    )


def scored_ticks(episode: Episode) -> np.ndarray:
    """Return the int tick indices the trainer's prediction-row builder scores."""
    tick_count = len(episode.tick_indices)
    empty = np.empty((tick_count, 0), np.float32)
    store = SimpleNamespace(
        meta=[episode.trainer_record()],
        lens=[tick_count],
        sup=[episode.is_supervised],
        Y_host=empty,
        off=[0, tick_count],
    )
    rows: dict[str, list] = {name: [] for name in PREDICTION_FIELDS}
    add_episode_rows(rows, cast("Store", store), 0, dict.fromkeys(OUTPUT_HEADS, empty), stride=1)
    return rows["tick"][0]


def head_indices(heads: list[str], kind: str) -> list[int]:
    """Return positions of registry heads of the requested kind (``gauss`` or ``bern``)."""
    return [index for index, head in enumerate(heads) if targets.HEAD_BY_NAME[head].kind == kind]


@dataclass(frozen=True)
class SourceOptions:
    """Where the episodes come from.

    Attributes
    ----------
    split_path : Path
        Split manifest (``split.json``).
    folder_paths : tuple of Path
        Collect folders to read; a subset gives a partial (smoke) report.
    expected_split_hash : str or None
        Required ``split_hash`` of the manifest; None skips the check.
    """

    split_path: Path
    folder_paths: tuple[Path, ...]
    expected_split_hash: str | None = None


@dataclass
class EpisodeSource:
    """Resolve a split against local collect folders and stream cleaned episodes."""

    options: SourceOptions
    manifest: dict[str, Any] = field(init=False)
    directories: dict[str, Path] = field(init=False)
    counts: dict[str, dict[str, int]] = field(init=False)
    dropped_blowups: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        """Load the split, check its hash and resolve every listed folder."""
        self.manifest = split.load_split(self.options.split_path)
        expected_hash = self.options.expected_split_hash
        if expected_hash is not None and self.manifest["split_hash"] != expected_hash:
            raise ValueError(f"{self.options.split_path}: split hash differs from {expected_hash}")
        if not self.options.folder_paths:
            raise ValueError("No collect folders given")
        paths = list(self.options.folder_paths)
        self.directories = dict(sorted(zip(keys.folder_names(paths), paths, strict=True)))
        folders = self.manifest["folders"]
        for name, directory in self.directories.items():
            if name not in folders or keys.fingerprint(directory) != folders[name]["fingerprint"]:
                raise ValueError(f"{directory} does not match its folder in the split")
        self.counts = {name: {"episodes": 0, "rows": 0} for name in ACTIVE_SETS}

    @property
    def is_full(self) -> bool:
        """Whether every split folder is present."""
        return self.directories.keys() == self.manifest["folders"].keys()

    def episodes(
        self,
        sets: Collection[str],
        *,
        is_counting: bool = False,
        folders: Collection[str] | None = None,
        include_dropped: bool = False,
    ) -> Iterator[Episode]:
        """Yield cleaned episodes of the selected sets; count once per independent pass."""
        if is_counting:
            self._reset_counts()
        for name, directory in self.directories.items():
            if folders is not None and name not in folders:
                continue
            for raw in keys.iter_episodes(directory, name):
                set_name = self.manifest["set_of"].get(raw["key"])
                if set_name not in sets and not (is_counting and set_name in ACTIVE_SETS):
                    continue
                episode = make_episode(raw, set_name)
                if set_name == "train" and episode.is_blowup:
                    self.dropped_blowups += int(is_counting)
                    if include_dropped and set_name in sets:
                        yield episode
                    continue
                if is_counting and set_name in ACTIVE_SETS:
                    self._count(episode)
                if set_name in sets:
                    yield episode

    def _reset_counts(self) -> None:
        self.counts = {name: {"episodes": 0, "rows": 0} for name in ACTIVE_SETS}
        self.dropped_blowups = 0

    def _count(self, episode: Episode) -> None:
        if episode.set_name in PRED_SETS:
            row_count = len(scored_ticks(episode))
        else:
            row_count = int(episode.is_supervised.sum())
        self.counts[episode.set_name]["episodes"] += 1
        self.counts[episode.set_name]["rows"] += row_count

    def summary(self) -> dict[str, Any]:
        """Return the observed counts for a table's summary JSON."""
        return {
            "folders": list(self.directories),
            "split_hash": self.manifest["split_hash"],
            "counts": self.counts,
            "dropped_blowup_train": self.dropped_blowups,
            "full_split": self.is_full,
        }


def collect_folders(data_root: Path, names: Collection[str] | None = None) -> tuple[Path, ...]:
    """Return ``s2_collect_*_full`` folders under ``data_root``, or the named ones."""
    if names:
        return tuple(
            Path(name) if Path(name).is_dir() else data_root / name for name in sorted(names)
        )
    return tuple(sorted(data_root.glob("s2_collect_*_full")))

===== FILE deep/standard_report/events_score.py =====
"""Score push and drop onset windows using a per-run negative-tick threshold."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from deep.standard_report.prediction_rows import HeadRows

EVENT_HEADS = ("push_recent", "drop_recent")


@dataclass(frozen=True)
class EventWindow:
    """One observed label onset and the scored range in its positive window."""

    key: str
    start_s: float
    end_s: float
    score_slice: slice
    delays_s: np.ndarray


def event_windows(rows: "HeadRows", heads: list[str], offset: int) -> dict[str, list[EventWindow]]:
    """Extract observed zero-to-one transitions before a cleaning cut."""
    episode = rows.episode
    full_labels = episode.get_labels(heads)
    clock_s = episode.time_s - episode.time_s[0]
    stop = len(clock_s) if episode.cut_tick < 0 else episode.cut_tick
    result: dict[str, list[EventWindow]] = {}
    for column, head in enumerate(heads):
        positive = full_labels[:, column] == 1
        starts = (
            np.flatnonzero((full_labels[: stop - 1, column] == 0) & positive[1:stop]) + 1
            if stop > 1
            else []
        )
        positive[stop:] = False
        ends = np.flatnonzero(positive & ~np.r_[positive[1:], False])
        windows = []
        for start in starts:
            end = ends[np.searchsorted(ends, start)]
            left = int(rows.ticks.searchsorted(start))
            right = int(rows.ticks.searchsorted(end + 1))
            if rows.stitched is not None and (start > rows.ticks[-1] or end < rows.ticks[0]):
                continue
            windows.append(
                EventWindow(
                    episode.key,
                    float(clock_s[start]),
                    float(clock_s[end]),
                    slice(offset + left, offset + right),
                    clock_s[rows.ticks[left:right]] - clock_s[start],
                )
            )
        result[head] = windows
    return result


def score_events(
    probability: np.ndarray,
    labels: np.ndarray,
    windows: list[EventWindow],
    average_precision: float,
) -> tuple[dict, list[dict]]:
    """Set a conservative 1% empirical false-alarm threshold and score events.

    A detection requires a strict exceedance. Event delay uses the actual
    clock and is undefined for a missed event.
    """
    negatives = probability[labels == 0]
    maximum_alarms = len(negatives) // 100
    rank = len(negatives) - maximum_alarms - 1
    threshold = float(np.partition(negatives, rank)[rank]) if rank >= 0 else np.nan
    results = []
    for event in windows:
        detected = np.flatnonzero(probability[event.score_slice] > threshold)
        results.append(
            {
                "episode": event.key,
                "start_s": event.start_s,
                "end_s": event.end_s,
                "scored_positive_ticks": len(event.delays_s),
                "detected": bool(detected.size) if rank >= 0 else None,
                "delay_s": float(event.delays_s[detected[0]]) if detected.size else None,
            }
        )
    delays = [event["delay_s"] for event in results if event["detected"]]
    return (
        {
            "n_events": len(windows),
            "n_detected": len(delays) if rank >= 0 else None,
            "detection_rate": len(delays) / len(windows) if windows and rank >= 0 else None,
            "median_delay_s": float(np.median(delays)) if delays else None,
            "pr_auc": average_precision,
            "threshold": threshold,
            "n_negative_ticks": len(negatives),
            "false_alarm_rate": float((negatives > threshold).mean()) if rank >= 0 else None,
        },
        results,
    )

===== FILE deep/standard_report/hand_stores.py =====
"""Table hand_stores.csv: the causal grip bound and the standstill knee-torque payload store.

The grip bound uses the recorded per-driver ``kd_wheel`` and ``scale_wheel``,
the 0.086 m wheel radius and the nominal robot mass; wheel torque is the
unclipped PD request. The payload store keeps the last completed 1.5 s
standstill mean knee torque, mapped to kg by a line fitted on train.
"""

from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np

from deep.s0.physics import GRAVITY_M_S2, ROBOT_MASS_KG, WHEEL_COUNT, WHEEL_RADIUS_M
from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE, WHEEL_JOINTS
from deep.s1.physics_channels import PhysicsCalibration, physics_channels
from deep.s2.features import hold_last
from deep.standard_report.baseline_scoring import evaluate_guesses
from deep.standard_report.episode_source import Episode, EpisodeSource
from deep.standard_report.prior_model import Prior, fit_prior_scalers
from deep.standard_report.tables_io import write_csv, write_summary

HAND_STORE_HEADS = ["grip", "payload"]
STANDSTILL_S = 1.5
STILL_WHEEL_SPEED_M_S = 0.3
STILL_LINEAR_COMMAND_M_S = 0.05
STILL_YAW_COMMAND_RAD_S = 0.05
MIN_SLOPE_NM_KG = 1e-12


def rolling_knee_torque(
    time_s: np.ndarray, is_still: np.ndarray, torque_nm: np.ndarray
) -> np.ndarray:
    """Average knee torque over completed contiguous standstill windows.

    Parameters
    ----------
    time_s : ndarray
        Float64 (tick_count,) sorted tick times in seconds.
    is_still : ndarray
        Bool (tick_count,) ticks meeting the standstill conditions.
    torque_nm : ndarray
        Float64 (tick_count,) mean signed knee torque in N m.

    Returns
    -------
    ndarray
        Float64 (tick_count,) window mean torque in N m, NaN until a
        contiguous standstill run spans STANDSTILL_S.
    """
    ticks = np.arange(len(time_s))
    run_start = np.maximum.accumulate(np.where(is_still, 0, ticks + 1))
    window_start = np.searchsorted(time_s, time_s - STANDSTILL_S, side="right") - 1
    has_window = (window_start >= run_start) & is_still
    torque_cumsum_nm = np.r_[0, np.cumsum(torque_nm)]
    average_nm = np.full(len(time_s), np.nan)
    starts, ends = window_start[has_window], ticks[has_window] + 1
    average_nm[has_window] = (torque_cumsum_nm[ends] - torque_cumsum_nm[starts]) / (ends - starts)
    return average_nm


def frame_signals(episode: Episode) -> tuple[np.ndarray, np.ndarray]:
    """Return float64 (tick_count,) grip lower bound and standstill-window knee torque in N m."""
    all_calibrations = episode.raw["phys"]
    driver_index = episode.raw["driver_idx"]
    calibration = PhysicsCalibration.from_dict(
        all_calibrations[driver_index] if driver_index < len(all_calibrations) else {}
    )
    frames = hold_last(episode.raw["seen"]).astype(np.float64)
    wheel_speed_rad_s = frames[:, FRAME_SLICES["joint_speeds"]][:, WHEEL_JOINTS] / JOINT_SPEED_SCALE
    previous_action = frames[:, FRAME_SLICES["last_action"]][:, WHEEL_JOINTS]
    target_speed_rad_s = calibration.wheel_action_scale * previous_action
    wheel_torque_nm = calibration.wheel_kd * (target_speed_rad_s - wheel_speed_rad_s)
    normal_load_n = ROBOT_MASS_KG * GRAVITY_M_S2 / WHEEL_COUNT
    grip_bound = np.maximum.accumulate(
        np.max(np.abs(wheel_torque_nm), axis=1) / (WHEEL_RADIUS_M * normal_load_n)
    )

    command = frames[:, FRAME_SLICES["command"]]
    is_still = (
        (np.abs(command[:, :2]).max(1) < STILL_LINEAR_COMMAND_M_S)
        & (np.abs(command[:, 2]) < STILL_YAW_COMMAND_RAD_S)
        & (np.abs(wheel_speed_rad_s * WHEEL_RADIUS_M).max(1) < STILL_WHEEL_SPEED_M_S)
        & np.isfinite(episode.raw["seen"]).all(1)
    )
    knee_torque_nm = physics_channels(frames, calibration)[:, :4].mean(1)
    return grip_bound, rolling_knee_torque(episode.time_s, is_still, knee_torque_nm)


@dataclass
class LoadFit:
    """Least-squares line ``torque = empty_torque_nm + slope_nm_kg * payload_kg`` on train."""

    window_count: int
    empty_torque_nm: float | None
    slope_nm_kg: float | None


def fit_payload(source: EpisodeSource) -> LoadFit:
    """Fit the load line on completed standstill windows of supervised train ticks."""
    sums = np.zeros(5)
    for episode in source.episodes(("train",)):
        _, torque_nm = frame_signals(episode)
        truth_kg = episode.get_labels(["payload"])[:, 0].astype(np.float64)
        is_kept = episode.is_supervised & np.isfinite(torque_nm) & np.isfinite(truth_kg)
        torque_nm, payload_kg = torque_nm[is_kept], truth_kg[is_kept]
        sums += [
            len(payload_kg),
            payload_kg.sum(),
            torque_nm.sum(),
            payload_kg @ payload_kg,
            payload_kg @ torque_nm,
        ]
    count, mass_sum, torque_sum, mass_square_sum, cross_sum = sums
    if count == 0 or mass_square_sum <= mass_sum**2 / count:
        return LoadFit(int(count), None, None)
    slope_nm_kg = (cross_sum - mass_sum * torque_sum / count) / (
        mass_square_sum - mass_sum**2 / count
    )
    if abs(slope_nm_kg) < MIN_SLOPE_NM_KG:
        return LoadFit(int(count), None, None)
    empty_torque_nm = (torque_sum - slope_nm_kg * mass_sum) / count
    return LoadFit(int(count), float(empty_torque_nm), float(slope_nm_kg))


def predict_hand_stores(episode: Episode, load: LoadFit) -> dict[str, np.ndarray]:
    """Return ``{"causal_store": float64 (tick_count, 2)}`` grip bound and held payload in kg."""
    grip_bound, torque_nm = frame_signals(episode)
    last_valid_tick = np.maximum.accumulate(
        np.where(np.isfinite(torque_nm), episode.tick_indices, -1)
    )
    payload_kg = np.full(len(torque_nm), np.nan)
    if load.empty_torque_nm is not None and load.slope_nm_kg is not None:
        has_estimate = last_valid_tick >= 0
        payload_kg[has_estimate] = (
            torque_nm[last_valid_tick[has_estimate]] - load.empty_torque_nm
        ) / load.slope_nm_kg
    return {"causal_store": np.column_stack((grip_bound, payload_kg))}


def write_hand_stores(source: EpisodeSource, out_dir: Path) -> None:
    """Write hand_stores.csv and its summary (train streamed twice, then fit and score sets)."""
    prior = Prior(HAND_STORE_HEADS, fit_prior_scalers(source, HAND_STORE_HEADS))
    counts = source.summary()
    load = fit_payload(source)
    rows = evaluate_guesses(
        source, prior, HAND_STORE_HEADS, partial(predict_hand_stores, load=load)
    )
    write_csv(out_dir / "hand_stores.csv", rows)
    write_summary(
        out_dir,
        "hand_stores",
        counts,
        load_fit=asdict(load),
        payload_fit_available=load.slope_nm_kg is not None,
        standstill_s=STANDSTILL_S,
        wheel_threshold_m_s=STILL_WHEEL_SPEED_M_S,
        nominal_mass_kg=ROBOT_MASS_KG,
        linear_command_threshold_m_s=STILL_LINEAR_COMMAND_M_S,
        yaw_command_threshold_rad_s=STILL_YAW_COMMAND_RAD_S,
        sigma_fit_set="val_fit",
        gain_definition="baseline NLL minus matched prior NLL",
    )

===== FILE deep/standard_report/kinematic.py =====
"""Table kinematic_baselines.csv: wheel-lock and leg-Jacobian speed and slip estimates.

Both methods use their longitudinal speed estimate for ``vx`` and ``vx_com``
and subtract it from each rim speed for the four slip heads.
"""

from pathlib import Path

import numpy as np

from deep.s0.physics import WHEEL_RADIUS_M
from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE, WHEEL_JOINTS
from deep.s2.baselines import (
    CALF_COLUMNS,
    CALF_LENGTH_M,
    CALF_REST_ANGLES_RAD,
    THIGH_COLUMNS,
    THIGH_LENGTH_M,
    THIGH_REST_ANGLES_RAD,
)
from deep.s2.features import hold_last
from deep.s2.targets import WHEEL_NAMES
from deep.standard_report.baseline_scoring import evaluate_guesses
from deep.standard_report.episode_source import Episode, EpisodeSource
from deep.standard_report.prior_model import Prior, fit_prior_scalers
from deep.standard_report.tables_io import write_csv, write_summary

KINEMATIC_HEADS = ["vx", "vx_com", *(f"slip_{wheel}" for wheel in WHEEL_NAMES)]
WHEEL_LOCK_RANGE_M_S = 0.3


def locked_wheel_speed(rim_speed_m_s: np.ndarray) -> np.ndarray:
    """Mean rim speed of the largest wheel group whose speeds span at most 0.3 m/s.

    Parameters
    ----------
    rim_speed_m_s : ndarray
        Float64 (tick_count, 4) wheel rim speeds in m/s.

    Returns
    -------
    ndarray
        Float64 (tick_count,) speed in m/s. Ties favor the group mean nearest
        the four-wheel median; the median is used when no two wheels lock.
    """
    ordered = np.sort(rim_speed_m_s, axis=1)
    median_m_s = np.median(ordered, axis=1)
    estimate_m_s = median_m_s.copy()
    # Wider groups overwrite narrower ones, so the largest locked group wins.
    for width in range(2, 5):
        is_locked_group = ordered[:, width - 1 :] - ordered[:, : 5 - width] <= WHEEL_LOCK_RANGE_M_S
        groups = np.lib.stride_tricks.sliding_window_view(ordered, width, axis=1)
        group_mean_m_s = groups.mean(2)
        distance_m_s = np.where(
            is_locked_group, np.abs(group_mean_m_s - median_m_s[:, None]), np.inf
        )
        has_lock = is_locked_group.any(1)
        picks = distance_m_s.argmin(1)
        estimate_m_s[has_lock] = group_mean_m_s[np.flatnonzero(has_lock), picks[has_lock]]
    return estimate_m_s


def leg_speed(
    frames: np.ndarray, joint_speed_rad_s: np.ndarray, rim_speed_m_s: np.ndarray
) -> np.ndarray:
    """Return float64 (tick_count,) maximum longitudinal speed in m/s over the four legs.

    Each leg's speed comes from its Jacobian.
    """
    joint_position_rad = frames[:, FRAME_SLICES["joint_positions"]]
    thigh_rad = joint_position_rad[:, THIGH_COLUMNS] + THIGH_REST_ANGLES_RAD
    calf_rad = joint_position_rad[:, CALF_COLUMNS] + CALF_REST_ANGLES_RAD
    thigh_speed_rad_s = joint_speed_rad_s[:, THIGH_COLUMNS]
    calf_speed_rad_s = joint_speed_rad_s[:, CALF_COLUMNS]
    leg_speed_m_s = (
        rim_speed_m_s
        + THIGH_LENGTH_M * np.cos(thigh_rad) * thigh_speed_rad_s
        + CALF_LENGTH_M * np.cos(thigh_rad + calf_rad) * (thigh_speed_rad_s + calf_speed_rad_s)
    )
    return leg_speed_m_s.max(1)


def predict_kinematic(episode: Episode) -> dict[str, np.ndarray]:
    """Return ``{method: float64 (tick_count, 6)}`` guesses for KINEMATIC_HEADS from seen frames."""
    frames = hold_last(episode.raw["seen"]).astype(np.float64)
    joint_speed_rad_s = frames[:, FRAME_SLICES["joint_speeds"]] / JOINT_SPEED_SCALE
    rim_speed_m_s = WHEEL_RADIUS_M * joint_speed_rad_s[:, WHEEL_JOINTS]
    speed_by_method = {
        "wheel_lock": locked_wheel_speed(rim_speed_m_s),
        "leg_jacobian": leg_speed(frames, joint_speed_rad_s, rim_speed_m_s),
    }
    return {
        method: np.column_stack((speed_m_s, speed_m_s, rim_speed_m_s - speed_m_s[:, None]))
        for method, speed_m_s in speed_by_method.items()
    }


def write_kinematic(source: EpisodeSource, out_dir: Path) -> None:
    """Write kinematic_baselines.csv and its summary (one pass over train, val_fit, score sets)."""
    prior = Prior(KINEMATIC_HEADS, fit_prior_scalers(source, KINEMATIC_HEADS))
    counts = source.summary()
    rows = evaluate_guesses(source, prior, KINEMATIC_HEADS, predict_kinematic)
    write_csv(out_dir / "kinematic_baselines.csv", rows)
    write_summary(
        out_dir,
        "kinematic_baselines",
        counts,
        wheel_lock_range_m_s=WHEEL_LOCK_RANGE_M_S,
        wheel_radius_m=WHEEL_RADIUS_M,
        thigh_length_m=THIGH_LENGTH_M,
        calf_length_m=CALF_LENGTH_M,
        sigma_fit_set="val_fit",
        gain_definition="baseline NLL minus prior NLL",
    )

===== FILE deep/standard_report/label_stats.py =====
"""Table label_stats.csv: supervised train label statistics, plus an optional episode audit.

The audit (label_stats_episodes.csv) compares the recorded tick period and
payload against the sidecar metadata for every split episode, including
dropped train blow-ups.
"""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from deep.s0.physics import ROBOT_MASS_KG
from deep.s2.targets import HEAD_BY_NAME
from deep.standard_report.episode_source import ACTIVE_SETS, SCREEN_HEADS, Episode, EpisodeSource
from deep.standard_report.tables_io import csv_row, make_writer, write_csv, write_summary

STATS_HEADS = (
    SCREEN_HEADS
    + ["fall_h05", "fall_h10"]
    + ["grip_margin", "torque_headroom", "grip_bound", "motor_bound"]
)
SPECIAL_SPIKES = {"payload": "zero kg", "stickiness": "zero N"}
MASS_TOLERANCE_KG = 5.0
PERIOD_TOLERANCE_S = 1e-6
AUDIT_SETS = (*ACTIVE_SETS, "test")
PERCENTILES = (1, 50, 99)


def head_stats(head: str, spool_path: Path, row_count: int) -> dict:
    """Return one label_stats.csv row from a spool of finite float32 labels.

    Parameters
    ----------
    spool_path : Path
        Raw float32 file with the head's finite supervised train labels.
    row_count : int
        Supervised train rows, finite or not (the NaN share denominator).
    """
    values = np.fromfile(spool_path, dtype=np.float32)
    count = len(values)
    row = dict(
        head=head,
        kind=HEAD_BY_NAME[head].kind,
        n=count,
        n_rows=row_count,
        nan_share=(row_count - count) / row_count if row_count else None,
    )
    if not count:
        return row
    quantiles = np.percentile(values, PERCENTILES)
    _, value_counts = np.unique(values, return_counts=True)
    mode_share = int(value_counts.max()) / count
    has_zero_spike = head in SPECIAL_SPIKES
    row.update(
        mean=float(values.mean(dtype=np.float64)),
        std=float(values.std(dtype=np.float64)),
        min=float(values.min()),
        p1=float(quantiles[0]),
        p50=float(quantiles[1]),
        p99=float(quantiles[2]),
        max=float(values.max()),
        mode_share=mode_share,
        spike_share=(1 - np.count_nonzero(values) / count) if has_zero_spike else mode_share,
        spike_at=SPECIAL_SPIKES.get(head, "most frequent finite value"),
    )
    if row["kind"] == "bern":
        row["positive_share"] = float(np.count_nonzero(values > 0.5) / count)
    return row


def audit_episode(episode: Episode) -> dict:
    """Return one label_stats_episodes.csv row: tick period and mass offsets of one episode."""
    metadata = episode.raw["info"]
    tick_s, payload_kg = episode.get_labels(["tick_s", "payload"]).T
    period_s = float(metadata.get("period_s", np.nan))
    mass_kg = float(metadata.get("mass_kg", np.nan))
    requested_payload_kg = float(episode.raw["world"].get("payload_kg", np.nan))
    mass_offset_kg = mass_kg - ROBOT_MASS_KG - requested_payload_kg
    period_error_s = float(np.max(np.abs(tick_s.astype(np.float64) - period_s)))
    return {
        "episode": episode.raw["key"],
        "split": episode.set_name,
        "blowup": episode.is_blowup,
        "tick_count": len(tick_s),
        "tick_s": float(np.median(tick_s)),
        "period_s": period_s,
        "max_period_error_s": period_error_s,
        "period_mismatch": period_error_s > PERIOD_TOLERANCE_S,
        "payload_label_kg": float(np.median(payload_kg)),
        "world_payload_kg": requested_payload_kg,
        "deck_m": float(metadata.get("deck_m", np.nan)),
        "mass_kg": mass_kg,
        "mass_offset_kg": mass_offset_kg,
        "odd_mass": abs(mass_offset_kg) > MASS_TOLERANCE_KG,
    }


def stream_tables(
    source: EpisodeSource, out_dir: Path, scratch_dir: Path, *, include_episodes: bool
) -> tuple[list[dict], dict]:
    """Spool finite train labels per head (and write the audit); return rows and audit counts."""
    spool_paths = [scratch_dir / f"{head}.f32" for head in STATS_HEADS]
    row_count = 0
    audit_counts = dict(odd_mass_episodes=0, period_mismatches=0, audited_episodes=0)
    sets = AUDIT_SETS if include_episodes else ("train",)
    with ExitStack() as stack:
        spools = [stack.enter_context(path.open("wb")) for path in spool_paths]
        writer = None
        if include_episodes:
            audit_path = out_dir / "label_stats_episodes.csv"
            audit_file = stack.enter_context(audit_path.open("w", newline="", encoding="utf-8"))
        for episode in source.episodes(sets, is_counting=True, include_dropped=include_episodes):
            if include_episodes:
                audit = audit_episode(episode)
                if writer is None:
                    writer = make_writer(audit_file, list(audit))
                writer.writerow(csv_row(audit))
                audit_counts["odd_mass_episodes"] += int(audit["odd_mass"])
                audit_counts["period_mismatches"] += int(audit["period_mismatch"])
                audit_counts["audited_episodes"] += 1
            if episode.set_name == "train" and not episode.is_blowup:
                values = episode.get_labels(STATS_HEADS)[episode.is_supervised].T
                row_count += values.shape[1]
                for spool, column in zip(spools, values, strict=True):
                    column[np.isfinite(column)].tofile(spool)
    rows = [
        head_stats(head, path, row_count)
        for head, path in zip(STATS_HEADS, spool_paths, strict=True)
    ]
    return rows, audit_counts


def write_label_stats(
    source: EpisodeSource, out_dir: Path, *, include_episodes: bool = True
) -> None:
    """Write label_stats.csv (and label_stats_episodes.csv) with the summary.

    Memory: one episode plus one head column at a time; spool files of
    4 bytes per finite train label sit in a temporary folder under ``out_dir``.
    """
    with TemporaryDirectory(prefix=".label_stats-", dir=out_dir) as scratch:
        rows, audit_counts = stream_tables(
            source, out_dir, Path(scratch), include_episodes=include_episodes
        )
    write_csv(out_dir / "label_stats.csv", rows)
    write_summary(
        out_dir,
        "label_stats",
        source.summary(),
        **audit_counts,
        period_error_tolerance_s=PERIOD_TOLERANCE_S,
        mass_offset_tolerance_kg=MASS_TOLERANCE_KG,
        payload_definition="Signed world payload_kg copied to each tick",
        mass_definition="MuJoCo total model mass includes massive terrain geoms",
    )

===== FILE deep/standard_report/logistic_fit.py =====
"""Fit independent L2 logistic regressions on a bounded train sample with Adam."""

import numpy as np
from scipy.special import expit

LOGISTIC_ROWS = 300_000
LOGISTIC_EPOCHS = 8
LOGISTIC_BATCH = 2048
LOGISTIC_L2 = 1e-3
LOGISTIC_SEED = 812102
LOGISTIC_LEARNING_RATE = 0.003
ADAM_BETA_FIRST = 0.9
ADAM_BETA_SECOND = 0.999
# Written out, not as 1 - beta, so the updates match the reference bit for bit.
ADAM_GAIN_FIRST = 0.1
ADAM_GAIN_SECOND = 0.001
ADAM_EPSILON = 1e-8
PROBABILITY_CLIP = 1e-4


def train_sample(features: np.ndarray, labels: np.ndarray, base_rates: np.ndarray) -> np.ndarray:
    """Minimize masked binary cross-entropy plus L2 over full-sample epochs.

    Batches are contiguous blocks in a shuffled order; each column has its own
    weights and Adam moments; the intercept is not penalized.

    Parameters
    ----------
    features : ndarray
        Float32 (sample_count, width) H1 inputs, last column the intercept.
    labels : ndarray
        Float32 (sample_count, bern_head_count) 0/1 labels, NaN missing.
    base_rates : ndarray
        (bern_head_count,) train base rates.

    Returns
    -------
    ndarray
        Float32 (width, bern_head_count) logit weights, NaN for heads without samples.
    """
    weights = np.zeros((features.shape[1], labels.shape[1]), dtype=np.float32)
    probability = np.clip(base_rates, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    weights[-1] = np.log(probability / (1 - probability))
    first_moment, second_moment = np.zeros_like(weights), np.zeros_like(weights)
    block_starts = np.arange(0, len(features), LOGISTIC_BATCH)
    generator = np.random.default_rng(LOGISTIC_SEED)
    train_count = np.zeros(labels.shape[1], np.int64)
    for start in block_starts:
        train_count += np.isfinite(labels[start : start + LOGISTIC_BATCH]).sum(0)

    step = 0
    for epoch in range(LOGISTIC_EPOCHS):
        for start in generator.permutation(block_starts):
            step += 1
            rows = features[start : start + LOGISTIC_BATCH]
            truth = labels[start : start + LOGISTIC_BATCH]
            is_valid = np.isfinite(truth)
            residual = np.where(is_valid, expit(rows @ weights) - truth, 0.0)
            norm = np.maximum(train_count * len(rows) / len(features), 1).astype(np.float32)
            gradient = (rows.T @ residual) / norm
            gradient[:-1] += LOGISTIC_L2 * weights[:-1]
            first_moment = ADAM_BETA_FIRST * first_moment + ADAM_GAIN_FIRST * gradient
            second_moment = ADAM_BETA_SECOND * second_moment + ADAM_GAIN_SECOND * gradient**2
            rate = LOGISTIC_LEARNING_RATE / np.sqrt(1 + epoch)
            corrected_first = first_moment / (1 - ADAM_BETA_FIRST**step)
            corrected_second = second_moment / (1 - ADAM_BETA_SECOND**step)
            weights -= rate * corrected_first / (np.sqrt(corrected_second) + ADAM_EPSILON)
    weights[:, train_count == 0] = np.nan
    return weights

===== FILE deep/standard_report/packed_source.py =====
"""Adapt a main data pack to the report's episode stream."""

from collections.abc import Collection, Iterator
from pathlib import Path

import numpy as np

from deep.data.split import load_split
from deep.standard_report.episode_source import ACTIVE_SETS, Episode, EpisodeSource, SourceOptions
from deep.training.sources import PackedSource


class PackedEpisodeSource(EpisodeSource):
    """Stream the same cleaned data as the trainer, with the sealed set closed."""

    def __init__(self, pack_dir: Path, split_path: Path) -> None:
        self.pack_dir = pack_dir
        super().__init__(SourceOptions(split_path, ()))

    def __post_init__(self) -> None:
        """Read split assignments and initialize report counts."""
        self.manifest = load_split(self.options.split_path)
        self.directories = {name: self.pack_dir for name in sorted(self.manifest["folders"])}
        self.counts = {name: {"episodes": 0, "rows": 0} for name in ACTIVE_SETS}
        self._packed = None
        self._physics = None

    def __getstate__(self) -> dict:
        """Send pack paths to ridge workers so each process opens its own maps."""
        return {**self.__dict__, "_packed": None}

    @property
    def packed(self) -> PackedSource:
        """Open and clean the pack on first access."""
        if self._packed is None:
            self._packed = PackedSource(self.pack_dir, self.options.split_path)
            view = self._packed.view
            self._physics = [view.manifest["phys"].get(name, {}) for name in view.driver_names]
        return self._packed

    def _episode(self, index: int, set_name: str) -> Episode:
        packed = self.packed
        view = packed.view
        record = view.episode(index, names=("seen", "act", "truth", "t", "tick"))
        left, right = record["rows"]
        driver_index = view.driver_names.index(record["driver"])
        raw = dict(
            seen=record["seen"],
            sent=record["act"],
            truth=record["truth"],
            t=record["t"],
            world=record["world"],
            key=record["key"],
            folder=view.folder(index),
            phys=self._physics,
            driver_idx=driver_index,
            idx=index,
            info={"period_s": record["period"]},
        )
        masks = packed.train_rows if set_name == "train" else packed.row_ok
        return Episode(
            raw,
            set_name,
            np.asarray(record["t"], np.float64),
            np.asarray(record["tick"], np.int64),
            masks[left:right],
            int(packed.cut[index]),
            bool(packed.blow[index]),
        )

    def episodes(
        self,
        sets: Collection[str],
        *,
        is_counting: bool = False,
        folders: Collection[str] | None = None,
        include_dropped: bool = False,
    ) -> Iterator[Episode]:
        """Yield requested episode records in folder and pack order."""
        if is_counting:
            self._reset_counts()
        view = self.packed.view
        for index in view.episode_indices:
            if folders is not None and view.folder(index) not in folders:
                continue
            set_name = view.set_of(index)
            if set_name not in sets and not is_counting:
                continue
            episode = self._episode(index, set_name)
            if set_name == "train" and episode.is_blowup:
                self.dropped_blowups += int(is_counting)
                if include_dropped and set_name in sets:
                    yield episode
                continue
            if is_counting:
                self._count(episode)
            if set_name in sets:
                yield episode

===== FILE deep/standard_report/pairwise.py =====
"""Pair each switch with its configured base on the same seed and episodes."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deep.standard_report.bootstrap import interval_columns, ratio, weights
from deep.standard_report.tables_io import write_csv

ROUND_SEEDS = frozenset((0, 1, 2))
LAYOUT_FIELDS = ("keys", "heads", "families", "slices", "n_ticks")
WIN_FIELDS = ("arm", "reference_arm", "split", "head", "family", "slice")


@dataclass(frozen=True)
class RunScores:
    """One scored run, its split provenance and directory of additive statistics."""

    directory: Path
    summary: dict


def compare_episodes(switch_path: Path, base_path: Path) -> list[dict]:
    """Compute gain deltas and shared episode-bootstrap SE for each matched cell."""
    with (
        np.load(switch_path, allow_pickle=False) as switch,
        np.load(base_path, allow_pickle=False) as base,
    ):
        for name in LAYOUT_FIELDS:
            if not np.array_equal(switch[name], base[name]):
                raise ValueError(f"{switch_path} and {base_path}: {name} differs")
        counts = switch["n_ticks"].astype(np.float64)
        differences = switch["gain_sum"] - base["gain_sum"]
        cells = [switch[name] for name in LAYOUT_FIELDS[1:-1]]
    bootstrap = weights(len(counts))
    tick_totals = counts.sum(0)
    deltas = ratio(differences.sum(0), tick_totals)
    samples = ratio(bootstrap @ differences, bootstrap @ counts)
    rows = []
    for index, (head, family, name) in enumerate(zip(*cells, strict=True)):
        sample = samples[:, index]
        finite = sample[np.isfinite(sample)]
        standard_error = finite.std(ddof=1) if len(finite) > 1 else np.nan
        rows.append(
            dict(
                head=head,
                family=family,
                slice=name,
                n_episodes=np.count_nonzero(counts[:, index]),
                n_ticks=int(tick_totals[index]),
                delta_nats=deltas[index],
                bootstrap_se_nats=standard_error,
                defined_draws=len(finite),
                seed_win=bool(np.isfinite(standard_error) and deltas[index] < -2 * standard_error),
                **interval_columns(finite, "delta_nats"),
            )
        )
    return rows


def win_rows(rows: list[dict]) -> list[dict]:
    """Return the strict three-seed decision for each eligible contrast."""
    groups: dict[tuple, dict[int, dict]] = {}
    for row in rows:
        identity = tuple(row[field] for field in WIN_FIELDS)
        groups.setdefault(identity, {})[row["seed"]] = row
    results = []
    for identity, seeds in groups.items():
        eligible = seeds.keys() == ROUND_SEEDS and all(
            row["is_full"]
            and np.isfinite(row["delta_nats"])
            and np.isfinite(row["bootstrap_se_nats"])
            for row in seeds.values()
        )
        results.append(
            {
                **dict(zip(WIN_FIELDS, identity, strict=True)),
                "seeds_present": len(seeds),
                "all_three_seeds_win": (
                    all(row["seed_win"] for row in seeds.values()) if eligible else None
                ),
            }
        )
    return results


def write_pairwise(out_dir: Path, runs: list[RunScores], bases: Mapping[str, str]) -> None:
    """Compare configured arms and write seed-level differences and three-seed wins."""
    index = _pair_index(runs, bases)
    rows = []
    for (arm, seed), switch in sorted(index.items(), key=lambda item: item[1].directory.name):
        base_arm = bases.get(arm)
        base = index.get((base_arm, seed))
        if base is None or seed is None:
            continue
        summary = switch.summary
        if any(summary[name] != base.summary[name] for name in ("split_hash", "folders")):
            raise ValueError(f"{arm}_s{seed} and {base_arm}_s{seed}: split provenance differs")
        for split in summary["sets"]:
            if split not in base.summary["sets"]:
                continue
            filename = f"{split}_episode_sums.npz"
            rows.extend(
                dict(
                    arm=arm,
                    reference_arm=base_arm,
                    seed=seed,
                    split=split,
                    is_full=summary["full_screen"] and base.summary["full_screen"],
                    **row,
                )
                for row in compare_episodes(switch.directory / filename, base.directory / filename)
            )
    write_csv(out_dir / "pairwise.csv", rows)
    write_csv(out_dir / "wins.csv", win_rows(rows))


def graph_bases(runs: list[RunScores]) -> dict[str, str]:
    """Map each graph switch to its own unswitched arm."""
    return {
        f"{run.summary['arm']}/{run.summary['switch']}": run.summary["arm"]
        for run in runs
        if run.summary.get("variant") == "switch" and run.summary.get("switch")
    }


def _pair_index(runs: list[RunScores], bases: Mapping[str, str]) -> dict:
    selected_arms = set(bases) | set(bases.values())
    index = {}
    for run in runs:
        arm, seed = run.summary["arm"], run.summary["seed"]
        variant = run.summary.get("variant")
        if variant == "switch":
            arm = f"{arm}/{run.summary['switch']}"
        elif variant not in (None, "e1"):
            continue
        if arm not in selected_arms or seed is None:
            continue
        if (arm, seed) in index:
            raise ValueError(f"Pairwise scoring found multiple runs for {arm} seed {seed}")
        index[arm, seed] = run
    return index

===== FILE deep/standard_report/precision_recall.py =====
"""Exact average precision and compact episode bootstrap histograms."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from deep.standard_report.bootstrap import interval, ratio
from deep.standard_report.events_score import EVENT_HEADS, EventWindow, event_windows, score_events
from deep.standard_report.slice_layout import (
    COMMON_SLICES,
    FAMILY_STARTS,
    SEAM_BINS,
    STITCHED_SLICES,
)

if TYPE_CHECKING:
    from deep.standard_report.prediction_rows import HeadRows, ScoreHeads

AP_BINS = 256
INVALID_LABEL = 2


@dataclass(frozen=True)
class BernoulliEpisode:
    """Per-tick Bernoulli data retained for one run's ranking statistics."""

    probability: np.ndarray
    labels: np.ndarray
    codes: np.ndarray


def _average_precision(sorted_labels: np.ndarray, sorted_probability: np.ndarray) -> float:
    if not np.any(sorted_labels):
        return np.nan
    cumulative_positives = np.cumsum(sorted_labels, dtype=np.int64)
    ends = np.r_[
        np.flatnonzero(sorted_probability[1:] != sorted_probability[:-1]),
        len(sorted_probability) - 1,
    ]
    positives = cumulative_positives[ends]
    positive_increments = np.diff(positives, prepend=0)
    return float(np.dot(positive_increments, positives / (ends + 1)) / positives[-1])


def _ap_from_histogram(pos: np.ndarray, total: np.ndarray) -> np.ndarray:
    positive_count = pos.sum(-1)
    cumulative_pos = np.cumsum(pos, axis=-1)
    cumulative_total = np.cumsum(total, axis=-1)
    precision = np.divide(
        cumulative_pos,
        cumulative_total,
        out=np.zeros_like(cumulative_pos),
        where=cumulative_total > 0,
    )
    return ratio((precision * pos).sum(-1), positive_count)


def _rank_bins(sorted_probability: np.ndarray, sorted_labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Preserve every positive threshold when the distinct scores are sparse."""
    positive_scores = np.unique(sorted_probability[sorted_labels == 1])[::-1]
    if len(positive_scores) < AP_BINS:
        edges = np.unique(np.r_[positive_scores, sorted_probability[-1]])
    else:
        all_ranks = np.linspace(0, 1, AP_BINS // 2) ** 2
        positive_ranks = np.linspace(0, 1, AP_BINS // 2) ** 2
        all_cuts = sorted_probability[(all_ranks * (len(sorted_probability) - 1)).astype(int)]
        positive_cuts = positive_scores[(positive_ranks * (len(positive_scores) - 1)).astype(int)]
        edges = np.unique(np.r_[all_cuts, positive_cuts])
    return len(edges) - np.searchsorted(edges, sorted_probability, side="right"), len(edges)


def _ap_for_slice(
    sorted_labels: np.ndarray,
    sorted_probability: np.ndarray,
    episodes: np.ndarray,
    bootstrap: np.ndarray,
) -> tuple[float, float, float, float]:
    point = _average_precision(sorted_labels, sorted_probability)
    if not np.isfinite(point):
        return point, np.nan, np.nan, np.nan
    bins, bin_count = _rank_bins(sorted_probability, sorted_labels)
    slots = episodes * bin_count + bins
    size = bootstrap.shape[1] * bin_count
    total = np.bincount(slots, minlength=size).reshape(-1, bin_count).astype(np.float32)
    pos = np.bincount(slots[sorted_labels == 1], minlength=size).reshape(-1, bin_count)
    pos = pos.astype(np.float32)
    if bin_count == 1:
        draw_pos = bootstrap @ pos[:, 0]
        draw_ap = np.where(draw_pos > 0, ratio(draw_pos, bootstrap @ total[:, 0]), np.nan)
    else:
        draw_ap = _ap_from_histogram(bootstrap @ pos, bootstrap @ total)
    binned_point = float(_ap_from_histogram(pos.sum(0), total.sum(0)))
    low, high = interval(np.clip(draw_ap + point - binned_point, 0, 1))
    return point, low, high, abs(binned_point - point)


class PrecisionRecall:
    """Keep one run's Bernoulli data in RAM and discard it after scoring."""

    def __init__(self, run: "ScoreHeads") -> None:
        self.run = run
        self.episodes: list[BernoulliEpisode] = []
        self.windows: dict[str, list[EventWindow]] = {
            head: [] for head in EVENT_HEADS if head in run.bernoulli_heads
        }
        self.tick_count = 0

    def add(self, rows: "HeadRows", codes: np.ndarray) -> None:
        """Store finite labels and probabilities and index the event windows."""
        values = rows.values[:, self.run.bern]
        valid = np.isfinite(values)
        if not (
            ((values == 0) | (values == 1) | ~valid).all()
            and np.isfinite(rows.probability[valid]).all()
        ):
            raise ValueError(f"{rows.episode.key}: invalid Bernoulli labels or predictions")
        labels = np.where(valid, values, INVALID_LABEL).astype(np.uint8)
        self.episodes.append(BernoulliEpisode(rows.probability, labels, codes))
        for head, windows in event_windows(rows, list(self.windows), self.tick_count).items():
            self.windows[head].extend(windows)
        self.tick_count += len(rows.ticks)

    def results(
        self, bootstrap: np.ndarray, episode_indices: np.ndarray
    ) -> tuple[dict, list[dict], list[dict]]:
        """Score each Bernoulli head and its supported slices."""
        ap = {}
        events = []
        event_details = []
        if not self.episodes:
            return ap, events, event_details
        episodes = np.repeat(
            episode_indices.astype(np.int32),
            [len(item.labels) for item in self.episodes],
        )
        codes = np.concatenate([item.codes for item in self.episodes], axis=1)
        slices = COMMON_SLICES
        starts = FAMILY_STARTS
        if len(codes) > len(starts):
            slices += STITCHED_SLICES
            starts += (len(COMMON_SLICES), len(COMMON_SLICES) + len(SEAM_BINS))
        for column, head in enumerate(self.run.bernoulli_heads):
            probability = np.concatenate([item.probability[:, column] for item in self.episodes])
            labels = np.concatenate([item.labels[:, column] for item in self.episodes])
            order = np.flatnonzero(labels != INVALID_LABEL)
            order = order[np.argsort(probability[order])[::-1]]
            ranked_labels, ranked_probability = labels[order], probability[order]
            ranked_episodes, ranked_codes = episodes[order], codes[:, order]
            for family_index, start in enumerate(starts):
                stop = (*starts[1:], len(slices))[family_index]
                for index in range(start, stop):
                    membership = ranked_codes[family_index] == index - start
                    ap[(head, *slices[index])] = _ap_for_slice(
                        ranked_labels[membership],
                        ranked_probability[membership],
                        ranked_episodes[membership],
                        bootstrap,
                    )
            ap[(head, "first_event", "none")] = ap[(head, "overall", "all")]
            if head in self.windows:
                summary, details = score_events(
                    probability, labels, self.windows[head], ap[(head, "overall", "all")][0]
                )
                events.append(dict(head=head, **summary))
                event_details.extend(dict(head=head, **item) for item in details)
        return ap, events, event_details

===== FILE deep/standard_report/prediction_rows.py =====
"""Shared per-episode predictions and per-tick losses for Step 4."""

from dataclasses import dataclass

import numpy as np

from deep.standard_report.episode_source import Episode, head_indices
from deep.standard_report.prior_model import NORMAL_LOG_CONSTANT, Prior, gaussian_nll


@dataclass(frozen=True)
class ScoreHeads:
    """Head layout and training prior shared by a run's scored sets."""

    guesses: list[str]
    prior: Prior

    @property
    def gauss(self) -> list[int]:
        """Return Gaussian column indices in guess order."""
        return head_indices(self.guesses, "gauss")

    @property
    def bern(self) -> list[int]:
        """Return Bernoulli column indices in guess order."""
        return head_indices(self.guesses, "bern")

    @property
    def gaussian_heads(self) -> list[str]:
        """Return Gaussian names in array order."""
        return [self.guesses[index] for index in self.gauss]

    @property
    def bernoulli_heads(self) -> list[str]:
        """Return Bernoulli names in array order."""
        return [self.guesses[index] for index in self.bern]


@dataclass(frozen=True)
class StitchRows:
    """Stitched metadata on the scored ticks in one original episode segment.

    Each array has shape (scored_tick_count,). The sequence identifier is int64,
    the clocks are float32 seconds, and the trunk norm is unitless float32.
    """

    sequence_id: np.ndarray
    seam_age_s: np.ndarray
    sequence_time_s: np.ndarray
    trunk_norm: np.ndarray


@dataclass
class HeadRows:
    """One original episode segment's scored rows.

    Ticks are int64 (scored_tick_count,). Values and losses follow guess order
    with shape (scored_tick_count, head_count). Gaussian predictions and
    Bernoulli probabilities have one column per head of their respective kind.
    Values and Gaussian predictions are float32 in physical units. Losses
    are float64 nats per tick. Raw sigma is only needed for checkpoint checks.
    """

    episode: Episode
    ticks: np.ndarray
    values: np.ndarray
    mean: np.ndarray
    sigma: np.ndarray
    probability: np.ndarray
    raw_sigma: np.ndarray | None = None
    stitched: StitchRows | None = None
    model_loss: np.ndarray | None = None
    prior_loss: np.ndarray | None = None


def set_tick_losses(
    heads: ScoreHeads,
    rows: HeadRows,
    *,
    bernoulli_loss: np.ndarray | None = None,
    is_trainer_scale: bool = False,
) -> None:
    """Attach float64 NLLs with shape (scored_tick_count, head_count)."""
    mean, trainer_sigma, floor_sigma = heads.prior.gaussian(heads.gaussian_heads)
    gauss_truth = rows.values[:, heads.gauss]
    model_loss = np.full(rows.values.shape, np.nan)
    prior_loss = np.full(rows.values.shape, np.nan)
    if is_trainer_scale:
        label_sd = trainer_sigma.astype(np.float32)
        centered = (gauss_truth - mean.astype(np.float32)) / label_sd
        error = (gauss_truth.astype(np.float64) - rows.mean) / label_sd
        model_loss[:, heads.gauss] = gaussian_nll(
            error**2, rows.sigma.astype(np.float64) / label_sd
        )
        prior_loss[:, heads.gauss] = 0.5 * centered**2 + NORMAL_LOG_CONSTANT
    else:
        model_loss[:, heads.gauss] = gaussian_nll(
            (gauss_truth.astype(np.float64) - rows.mean) ** 2, rows.sigma
        )
        prior_loss[:, heads.gauss] = gaussian_nll((gauss_truth - mean) ** 2, floor_sigma)
    bern_truth = rows.values[:, heads.bern]
    if bernoulli_loss is None:
        probability = rows.probability.astype(np.float64)
        epsilon = np.finfo(np.float64).eps
        probability = np.clip(probability, epsilon, 1 - epsilon)
        model_loss[:, heads.bern] = _cross_entropy(bern_truth, probability)
    else:
        model_loss[:, heads.bern] = bernoulli_loss
    prior_probability = np.clip(heads.prior.scalers.base_rate, 1e-4, 1 - 1e-4)
    prior_loss[:, heads.bern] = _cross_entropy(bern_truth, prior_probability)
    is_missing = ~np.isfinite(rows.values)
    model_loss[is_missing] = np.nan
    prior_loss[is_missing] = np.nan
    rows.model_loss, rows.prior_loss = model_loss, prior_loss


def _cross_entropy(truth: np.ndarray, probability: np.ndarray) -> np.ndarray:
    return -(truth * np.log(probability) + (1 - truth) * np.log1p(-probability))

===== FILE deep/standard_report/prior_model.py =====
"""The train prior per head: trainer scalers, floored Gaussian scales and the NLL formula."""

import csv
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import torch

from deep.s2.losses import PriorModel
from deep.s2.targets import SIGMA_FLOOR
from deep.standard_report.episode_source import Episode, EpisodeSource, head_indices
from deep.training.raw_sets import RawEpisode, Scalers, fit_scalers
from deep.training.sources import packed_inputs

NORMAL_LOG_CONSTANT = 0.5 * math.log(2 * math.pi)
TRAIN_STRIDE = 4


@dataclass
class Prior:
    """Trainer scaler parameters per head and the separately floor-clamped Gaussian scales."""

    heads: list[str]
    scalers: Scalers

    def trainer_model(self) -> PriorModel:
        """Return the attributes that ``deep.s2.losses.prior_losses`` reads."""
        model = SimpleNamespace(
            sc=SimpleNamespace(
                y_m=torch.as_tensor(self.scalers.label_mean, dtype=torch.float32),
                y_s=torch.as_tensor(self.scalers.label_sd, dtype=torch.float32),
            ),
            gauss_indices=head_indices(self.heads, "gauss"),
            bern_indices=head_indices(self.heads, "bern"),
            base_rate=self.scalers.base_rate,
        )
        return cast("PriorModel", model)

    def gaussian(self, heads: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return float64 (head_count,) mean, trainer sigma and floored sigma, physical units.

        Mean and sigma pass through float32 because the trainer stores them so.
        """
        indices = [self.heads.index(head) for head in heads]
        mean = self.scalers.label_mean[indices].astype(np.float32).astype(np.float64)
        sigma = self.scalers.label_sd[indices].astype(np.float32).astype(np.float64)
        return mean, sigma, np.maximum(sigma, [SIGMA_FLOOR[head] for head in heads])


def gaussian_nll(squared_error: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Return the Gaussian NLL in nats from mean squared error and predictive sigma."""
    return 0.5 * squared_error / np.square(sigma) + np.log(sigma) + NORMAL_LOG_CONSTANT


def fit_prior_scalers(
    source: EpisodeSource,
    heads: list[str],
    *,
    stride_counts: dict[str, int] | None = None,
    observe: Callable[[Episode, np.ndarray], None] | None = None,
) -> Scalers:
    """Fit the trainer's scalers on a lazy stream of train episodes.

    ``stride_counts`` (optional) collects supervised stride-4 rows per folder;
    ``observe`` (optional) sees each episode with its (tick_count, head_count) labels.
    """
    build_inputs, input_names = packed_inputs({})

    def train_rows() -> Iterator[RawEpisode]:
        for episode in source.episodes(("train",), is_counting=True):
            if stride_counts is not None:
                folder = episode.raw["folder"]
                stride_rows = int(episode.is_supervised[::TRAIN_STRIDE].sum())
                stride_counts[folder] = stride_counts.get(folder, 0) + stride_rows
            record = episode.trainer_record()
            inputs, fill = build_inputs(record)
            values = episode.get_labels(heads)
            if observe is not None:
                observe(episode, values)
            yield record, inputs, fill, values, episode.is_supervised

    # fit_scalers iterates its rows once, so a generator keeps memory bounded.
    return fit_scalers(
        cast(list[RawEpisode], train_rows()),
        np.arange(len(heads)),
        len(input_names),
        (head_indices(heads, "gauss"), head_indices(heads, "bern")),
    )


def load_prior(path: Path, guesses: list[str]) -> Prior:
    """Read the train prior back from a ``priors.csv`` (its ``val_score`` rows).

    Bernoulli heads get mean 0 and sd 1, which the trainer never reads for them.
    """
    with path.open(encoding="utf-8", newline="") as table_file:
        rows = {
            row["head"]: row for row in csv.DictReader(table_file) if row["split"] == "val_score"
        }
    ordered = [rows[guess] for guess in guesses]
    is_gauss = [row["kind"] == "gauss" for row in ordered]
    gauss_rows = list(zip(ordered, is_gauss, strict=True))
    mean = np.array([float(row["mu_0"]) if gauss else 0.0 for row, gauss in gauss_rows])
    trainer_sigma = np.array(
        [float(row["trainer_sigma_0"]) if gauss else 1.0 for row, gauss in gauss_rows]
    )
    base_rate = np.array([float(row["p_0"]) for row in ordered if row["kind"] == "bern"])
    if not np.isfinite(base_rate).all():
        raise ValueError(f"{path}: invalid prior")
    if not ((base_rate >= 0) & (base_rate <= 1)).all():
        raise ValueError(f"{path}: base rate outside [0, 1]")
    return Prior(guesses, Scalers(np.empty(0), np.empty(0), mean, trainer_sigma, base_rate))

===== FILE deep/standard_report/priors.py =====
"""Table priors.csv: the train prior per head scored on both score splits.

Columns: ``head, split, n, trainer_loss, kind`` plus ``mu_0, trainer_sigma_0,
head_sigma_floor, sigma_0, floored_loss`` for Gaussian heads and ``p_0,
entropy_nats, floored_loss`` for Bernoulli heads. ``trainer_loss`` is the
trainer's prior loss (normalized label units for Gaussian heads);
``floored_loss`` is the Gaussian NLL in physical units with the head floor.
"""

import warnings
from pathlib import Path

import numpy as np
from scipy.special import xlogy

from deep.s2.losses import prior_losses
from deep.s2.targets import SIGMA_FLOOR
from deep.standard_report.episode_source import (
    SCREEN_HEADS,
    EpisodeSource,
    head_indices,
    scored_ticks,
)
from deep.standard_report.prior_model import Prior, fit_prior_scalers, gaussian_nll
from deep.standard_report.tables_io import write_csv, write_summary
from deep.training.prediction import PRED_SETS


def score_prior(source: EpisodeSource, prior: Prior) -> list[dict]:
    """Return priors.csv rows: trainer prior loss and floored Gaussian loss per split and head."""
    model = prior.trainer_model()
    gauss, bern = model.gauss_indices, model.bern_indices
    mean, _, floored_sigma = prior.gaussian([prior.heads[index] for index in gauss])
    head_count = len(prior.heads)
    label_count = {name: np.zeros(head_count, np.int64) for name in PRED_SETS}
    trainer_loss_sum = {name: np.zeros(head_count) for name in PRED_SETS}
    squared_error_sum = {name: np.zeros(len(gauss)) for name in PRED_SETS}

    for episode in source.episodes(PRED_SETS):
        name = episode.set_name
        values = episode.get_labels(prior.heads)[scored_ticks(episode)]
        is_valid = np.isfinite(values)
        label_count[name] += is_valid.sum(0)
        values[~is_valid] = np.nan
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Mean of empty slice", category=RuntimeWarning
            )
            episode_loss = prior_losses(model, values)
        trainer_loss_sum[name][gauss + bern] += (
            np.nan_to_num(episode_loss) * is_valid.sum(0)[gauss + bern]
        )
        squared_error_sum[name] += np.nansum((values[:, gauss] - mean) ** 2, axis=0)

    rows = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for name in PRED_SETS:
            trainer_loss = trainer_loss_sum[name] / label_count[name]
            mean_squared_error = squared_error_sum[name] / label_count[name][gauss]
            floored_loss = gaussian_nll(mean_squared_error, floored_sigma)
            rows += prior_rows(prior, name, label_count[name], trainer_loss, floored_loss)
    return rows


def prior_rows(
    prior: Prior,
    split_name: str,
    label_count: np.ndarray,
    trainer_loss: np.ndarray,
    floored_loss: np.ndarray,
) -> list[dict]:
    """Combine one split's losses with the fitted Gaussian or Bernoulli parameters.

    Parameters
    ----------
    label_count, trainer_loss : ndarray
        (head_count,) finite label counts and mean trainer prior loss.
    floored_loss : ndarray
        (gauss_head_count,) Gaussian NLL in physical units with the head floor.
    """
    gauss = head_indices(prior.heads, "gauss")
    bern = head_indices(prior.heads, "bern")
    mean, sigma, floored_sigma = prior.gaussian([prior.heads[index] for index in gauss])
    rows = []
    for index, head in enumerate(prior.heads):
        row: dict[str, object] = dict(
            head=head, split=split_name, n=label_count[index], trainer_loss=trainer_loss[index]
        )
        if index in gauss:
            position = gauss.index(index)
            row.update(
                kind="gauss",
                mu_0=mean[position],
                trainer_sigma_0=sigma[position],
                head_sigma_floor=SIGMA_FLOOR[head],
                sigma_0=floored_sigma[position],
                floored_loss=floored_loss[position],
            )
        else:
            probability = prior.scalers.base_rate[bern.index(index)]
            entropy_nats = -xlogy(probability, probability) - xlogy(
                1 - probability, 1 - probability
            )
            row.update(
                kind="bern",
                p_0=probability,
                entropy_nats=entropy_nats,
                floored_loss=trainer_loss[index],
            )
        rows.append(row)
    return rows


def write_priors(source: EpisodeSource, out_dir: Path) -> None:
    """Fit the train prior on the screen heads and write priors.csv and its summary.

    Streams the train set once (scaler fit) and both score sets once; memory is
    one episode at a time.
    """
    prior = Prior(SCREEN_HEADS, fit_prior_scalers(source, SCREEN_HEADS))
    rows = score_prior(source, prior)
    write_csv(out_dir / "priors.csv", rows)
    write_summary(
        out_dir,
        "priors",
        source.summary(),
        gaussian_trainer_loss="normalized label units",
        gaussian_floored_loss="physical units",
        bernoulli_clip=1e-4,
    )

===== FILE deep/standard_report/reference_details.py =====
"""Compare checkpoint-scoring diagnostics and episode sums with the design outputs."""

from pathlib import Path

import numpy as np

from deep.standard_report.csv_diff import TableDiff, compare_cell
from deep.standard_report.tables_io import read_json


def compare_archive(produced: Path, reference: Path) -> TableDiff:
    """Compare archive layout, exact counts, and float64 episode statistics."""
    diff = TableDiff(reference.name)
    if not produced.is_file():
        diff.problems.append("not produced")
        return diff
    with (
        np.load(produced, allow_pickle=False) as actual,
        np.load(reference, allow_pickle=False) as expected,
    ):
        if set(actual.files) != set(expected.files):
            diff.problems.append("archive fields differ")
        for field in set(actual.files) & set(expected.files):
            observed, stored = actual[field], expected[field]
            if observed.shape != stored.shape:
                diff.problems.append(f"{field}: shapes differ")
            elif stored.dtype.kind != "f":
                if not np.array_equal(observed, stored):
                    diff.problems.append(f"{field}: exact values differ")
            else:
                _compare_numbers(diff, field, observed, stored)
                if field == "sums":
                    count_columns = np.flatnonzero(expected["sum_fields"] == "covered_count")
                    if not np.array_equal(observed[..., count_columns], stored[..., count_columns]):
                        diff.problems.append("covered counts differ")
    return diff


def _compare_numbers(diff: TableDiff, field: str, observed: np.ndarray, stored: np.ndarray) -> None:
    finite = np.isfinite(stored)
    if not np.array_equal(observed[~finite], stored[~finite], equal_nan=True):
        diff.problems.append(f"{field}: nonfinite values differ")
    actual, expected = observed[finite], stored[finite]
    if not np.isfinite(actual).all():
        diff.problems.append(f"{field}: expected finite values")
        return
    difference = np.abs(actual - expected)
    diff.max_abs_diff = max(diff.max_abs_diff, float(difference.max(initial=0)))
    scaled = difference / np.maximum(1, np.abs(expected))
    diff.max_scaled_diff = max(diff.max_scaled_diff, float(scaled.max(initial=0)))


def compare_diagnostics(produced: Path, reference: Path) -> TableDiff:
    """Compare calibration and fit-subset totals, with exact episode and tick counts."""
    diff = TableDiff(reference.name)
    actual, expected = read_json(produced), read_json(reference)
    for field in ("counts", "fit_keys", "split_hash", "folders"):
        if actual.get(field) != expected.get(field):
            diff.problems.append(f"{field}: exact values differ")
    if "calibration" in expected:
        pending = [("calibration", actual.get("calibration"), expected["calibration"])]
        while pending:
            name, observed, stored = pending.pop()
            if isinstance(stored, dict):
                if not isinstance(observed, dict) or observed.keys() != stored.keys():
                    diff.problems.append(f"{name}: fields differ")
                    continue
                pending.extend(
                    (f"{name}.{key}", observed[key], value) for key, value in stored.items()
                )
            else:
                compare_cell(
                    diff, name, str(observed), str(stored), is_exact=name.endswith(".rows")
                )
    if "fit_totals" in expected:
        observed, stored = np.asarray(actual.get("fit_totals")), np.asarray(expected["fit_totals"])
        if observed.shape != stored.shape or not np.array_equal(observed[-1], stored[-1]):
            diff.problems.append("fit_totals: layout or counts differ")
        else:
            _compare_numbers(diff, "fit_totals", observed, stored)
    return diff

===== FILE deep/standard_report/report.py =====
"""Write the standard S2 report at a job's end.

Run tables read JSON only. Data tables stream one episode at a time or spool
labels to disk. Ridge holds one Gram matrix per mask group and worker plus a
300,000-row memory-mapped sample. The one-folder CPU reference used about
47 seconds and 1.3 GiB for ridge and 19 seconds and 1 GiB for h1 Step 4.
Step 4 loads one prediction split at a time or runs padded checkpoint batches.
Each split retains episode sums and the Bernoulli scores used for PR-AUC.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from deep.standard_report.csv_diff import read_rows
from deep.standard_report.data_steps import DATA_STEPS, DataStepOptions, run_data_steps
from deep.standard_report.episode_source import EpisodeSource, SourceOptions, collect_folders
from deep.standard_report.packed_source import PackedEpisodeSource
from deep.standard_report.pairwise import RunScores, graph_bases, write_pairwise
from deep.standard_report.prior_model import Prior
from deep.standard_report.run_tables import (
    find_run_folders,
    read_optional,
    run_identity,
    write_run_tables,
)
from deep.standard_report.step4 import SCORE_TABLES, ScoreOptions, score_run
from deep.standard_report.tables_io import write_csv

REPORT_STEPS = ("runs", *DATA_STEPS, "step4", "pairwise")


@dataclass(frozen=True)
class ReportOptions:
    """Table selection, data-step controls, and same-seed switch-to-base arm mappings."""

    steps: tuple[str, ...] = REPORT_STEPS
    data: DataStepOptions = DataStepOptions(worker_count=1)
    scoring: ScoreOptions = ScoreOptions()
    bases: Mapping[str, str] = field(default_factory=dict)
    head_groups: Mapping[str, str] | None = None
    screen_summary: Path | None = None


def report_source(data: tuple[Path, ...], split_path: Path) -> EpisodeSource:
    """Open a single training pack, raw collect folders, or a root of raw folders."""
    if len(data) == 1:
        root = data[0]
        if (root / "manifest.json").is_file():
            return PackedEpisodeSource(root, split_path)
        folders = collect_folders(root)
        if folders:
            data = folders
    return EpisodeSource(SourceOptions(split_path, data))


def _score_available(
    folder: Path, out_dir: Path, source: EpisodeSource, options: ScoreOptions
) -> list[RunScores]:
    runs = []
    prior_cache: dict[tuple[str, ...], Prior] = {}
    for directory in find_run_folders(folder):
        done = read_optional(directory / "DONE.json")
        if not done.get("guesses"):
            continue
        name = run_identity(directory, folder, done)
        config = read_optional(directory / "config.json")
        score_dir = (
            out_dir if folder == directory else out_dir / "runs" / directory.relative_to(folder)
        )
        summary = score_run(directory, score_dir, source, options, prior_cache=prior_cache)
        summary.update(run=name, variant=config.get("variant"), switch=config.get("switch"))
        runs.append(RunScores(score_dir, summary))
    return runs


def _combine_scores(out_dir: Path, runs: list[RunScores]) -> None:
    for table in SCORE_TABLES:
        rows = []
        for run in runs:
            _, records = read_rows(run.directory / table)
            rows.extend({**record, "run": run.summary["run"]} for record in records)
        write_csv(out_dir / table, rows)


def write_report(
    folder: Path, out_dir: Path, source: EpisodeSource | None, options: ReportOptions
) -> None:
    """Write selected tables. Pairwise scoring uses the Step 4 archives of this invocation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = options.steps
    if "runs" in steps:
        write_run_tables(
            folder, out_dir, head_groups=options.head_groups, summary_path=options.screen_summary
        )
    data_steps = [name for name in steps if name in DATA_STEPS]
    if source is not None:
        data_options = options.data
        if isinstance(source, PackedEpisodeSource):
            data_options = replace(data_options, has_episode_table=False)
        run_data_steps(source, out_dir, data_steps, data_options)
    elif data_steps or "step4" in steps or "pairwise" in steps:
        raise ValueError("Data and split are required for data tables and Step 4")
    if source is not None and ("step4" in steps or "pairwise" in steps):
        runs = _score_available(folder, out_dir, source, options.scoring)
        if not runs or runs[0].directory != out_dir:
            _combine_scores(out_dir, runs)
        if "pairwise" in steps:
            write_pairwise(out_dir, runs, {**graph_bases(runs), **options.bases})

===== FILE deep/standard_report/repredict.py =====
"""Re-predict a saved checkpoint in bounded episode batches on CPU or CUDA."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from deep.s2 import losses, networks
from deep.standard_report.episode_source import Episode
from deep.standard_report.prediction_rows import HeadRows, ScoreHeads, set_tick_losses
from deep.standard_report.prior_model import Prior
from deep.standard_report.run_tables import last_update_line
from deep.standard_report.tables_io import read_json
from deep.training.hashing import sha_file
from deep.training.prediction import PredictionOptions, autocast_context, predict
from deep.training.raw_sets import StoreLayout, build_set_store
from deep.training.run_config import TRAIN
from deep.training.sources import packed_inputs
from deep.training.store import Store

CPU_BATCH_LIMITS = {"tok": 4, "attn_full": 8}


@dataclass(frozen=True)
class CheckpointOptions:
    """Checkpoint inference device, maximum padded episodes, and reference loss convention."""

    device: str = "cpu"
    batch_size: int = TRAIN["pred_batch"]
    is_trainer_scale: bool = True


class CheckpointRun:
    """One verified model and the trainer's input filling and prediction conventions."""

    def __init__(self, directory: Path, prior: Prior, options: CheckpointOptions) -> None:
        self.name = directory.name
        self.options = options
        self.done = read_json(directory / "DONE.json")
        self.calibration = read_json(directory / "calibration.json")
        self.last_metrics = last_update_line(directory / "metrics.jsonl")
        checkpoint = self._read_checkpoint(directory)
        self.guesses = checkpoint["guesses"]
        self.modes = checkpoint["modes"]
        self.prior = prior
        self.heads = ScoreHeads(self.guesses, prior)
        self.gauss, self.bern = self.heads.gauss, self.heads.bern
        self.gaussian_heads = self.heads.gaussian_heads
        self.bernoulli_heads = self.heads.bernoulli_heads
        self.model = self._load_model(checkpoint)
        self.build_inputs, input_names = packed_inputs(checkpoint)
        if input_names != checkpoint["inputs"]:
            raise ValueError(f"{directory}: unexpected checkpoint input layout")
        self.layout = StoreLayout(
            np.arange(len(self.guesses)), self.model.ch_m.cpu().numpy(), self.gauss, self.bern
        )

    def _read_checkpoint(self, directory: Path) -> dict:
        for name in ("checkpoint/final.pt", "calibration.json", "metrics.jsonl"):
            expected = self.done.get("files", {}).get(name)
            if expected is not None and sha_file(directory / name) != expected:
                raise ValueError(f"{directory / name}: SHA-256 differs from DONE.json")
        checkpoint = networks.migrate_checkpoint(
            torch.load(directory / "checkpoint/final.pt", map_location="cpu", weights_only=True)
        )
        for recorded, completed in (
            ("resume_key", "resume_key"),
            ("update", "updates"),
            ("arch", "arch"),
            ("guesses", "guesses"),
            ("calib", "c_k"),
        ):
            if completed in self.done and checkpoint[recorded] != self.done[completed]:
                raise ValueError(f"{directory}: {recorded} differs from DONE.json")
        if checkpoint["calib"] != self.calibration["c_k"]:
            raise ValueError(f"{directory}: checkpoint calibration differs from calibration.json")
        return checkpoint

    def _load_model(self, checkpoint: dict) -> torch.nn.Module:
        config = networks.GuesserConfig.from_dict(checkpoint["cfg"])
        if config.mdn:
            raise ValueError(f"{self.name}: mixture checkpoint requires saved predictions")
        model = (
            networks.H1Sequence(config, 0)
            if checkpoint["arch"] == "h1"
            else networks.build(config, 0)
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        return model.to(self.options.device)

    def batch_size(self, requested: int) -> int:
        """Cap CPU batches for attention trunks with larger activations."""
        if self.options.device == "cpu":
            return min(requested, CPU_BATCH_LIMITS.get(self.done["arch"], requested))
        return requested

    def store(self, episodes: Sequence[Episode]) -> Store:
        """Build the same float32 physical labels and padded store as the trainer."""
        raw_rows = []
        for episode in episodes:
            record = episode.trainer_record()
            inputs, fill = self.build_inputs(record)
            values = episode.get_labels(self.guesses, self.modes)
            raw_rows.append((record, inputs, fill, values, episode.is_supervised))
        return build_set_store(raw_rows, self.layout, self.options.device, is_resident=True)

    @torch.no_grad()
    def predict(self, episodes: Sequence[Episode], *, is_scoring: bool) -> Iterator[HeadRows]:
        """Yield one episode's supervised rows with stable corrected-logit Bernoulli loss."""
        store = self.store(episodes)
        inputs, _ = store.gather(np.arange(len(store)), int(store.lens.max()))
        with autocast_context(self.options.device, self.done["precision"]):
            output = self.model(None, inputs)
        output = {
            name: value.float() if torch.is_tensor(value) else value
            for name, value in output.items()
        }
        calibrated = networks.to_units(self.model, output)
        saved_calibration = self.model.sc.calib.clone()
        self.model.sc.calib.fill_(1.0)
        try:
            raw_sigma = networks.to_units(self.model, output)["sigma"].cpu().numpy()
        finally:
            self.model.sc.calib.copy_(saved_calibration)
        host = {name: calibrated[name].cpu().numpy() for name in ("mu", "sigma", "p")}
        for index, episode in enumerate(episodes):
            ticks = np.flatnonzero(store.sup[index])
            values = store.Y_host[store.off[index] + ticks]
            rows = HeadRows(
                episode,
                ticks,
                values,
                *(host[name][index, ticks] for name in host),
                raw_sigma=raw_sigma[index, ticks],
            )
            if is_scoring:
                corrected = output["logit"][index, ticks] + self.model.sc.logit_shift[self.bern]
                bern_loss, _ = losses.masked_bce(
                    corrected, torch.as_tensor(values[:, self.bern], device=corrected.device)
                )
                set_tick_losses(
                    self.heads,
                    rows,
                    bernoulli_loss=bern_loss.cpu().numpy(),
                    is_trainer_scale=self.options.is_trainer_scale,
                )
            yield rows

    def verify_forward(self, episodes: Sequence[Episode]) -> None:
        """Cross-check scored rows and both sigma paths against the trainer."""
        store = self.store(episodes)
        options = PredictionOptions(precision=self.done["precision"], chunk=len(episodes))
        expected = predict(self.model, store, options)
        raw = predict(
            self.model,
            store,
            PredictionOptions(
                precision=options.precision, chunk=options.chunk, is_calibrated=False
            ),
        )
        local = list(self.predict(episodes, is_scoring=False))
        for field, name, reference in (
            ("ticks", "tick", expected),
            ("values", "Y", expected),
            ("mean", "mu", expected),
            ("sigma", "sigma", expected),
            ("probability", "p", expected),
            ("raw_sigma", "sigma", raw),
        ):
            values = np.concatenate([getattr(rows, field) for rows in local])
            np.testing.assert_array_equal(values, reference[name])


def batches(episodes: Iterator[Episode], size: int) -> Iterator[list[Episode]]:
    """Yield at most size episodes per inference batch."""
    while batch := list(islice(episodes, size)):
        yield batch

===== FILE deep/standard_report/ridge.py =====
"""Table ridge_baseline.csv: ridge and logistic readouts of the trainer's H1 inputs.

Ridge is fitted at train stride 4 (lambda picked per head by val_fit MSE,
unpenalized intercept); logistic regression on up to 300,000 uniformly
sampled stride-4 rows. Memory: one Gram (width^2 float64) per mask group per
worker plus a (300000, width) float32 memory-mapped sample under ``out_dir``.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from deep.standard_report.baseline_scoring import GaussianErrors, divide
from deep.standard_report.episode_source import FIT_SET, SCREEN_HEADS, EpisodeSource
from deep.standard_report.logistic_fit import (
    LOGISTIC_EPOCHS,
    LOGISTIC_L2,
    LOGISTIC_ROWS,
    LOGISTIC_SEED,
    PROBABILITY_CLIP,
    train_sample,
)
from deep.standard_report.prior_model import Prior, fit_prior_scalers
from deep.standard_report.ridge_features import (
    BERN,
    GAUSS,
    TRAIN_STRIDE,
    FeatureBatch,
    H1Features,
    bounded_batches,
)
from deep.standard_report.ridge_fit import LAMBDAS, MaskGroups, tune
from deep.standard_report.ridge_workers import (
    WorkerInputs,
    feature_rows,
    train_gaussian,
    worker_jobs,
)
from deep.standard_report.tables_io import write_csv, write_summary
from deep.training.prediction import PRED_SETS

GAUSS_HEADS = [SCREEN_HEADS[index] for index in GAUSS]
BERN_HEADS = [SCREEN_HEADS[index] for index in BERN]
MAX_BLAS_THREADS = 4


@dataclass
class FittedReadouts:
    """Picked ridge weights, logistic weights, val_fit RMS, val_fit counts and lambdas."""

    gaussian: np.ndarray
    logistic: np.ndarray
    sigma_rms: np.ndarray
    fit_count: np.ndarray
    lambdas: np.ndarray


def cross_entropy(truth: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Return the Bernoulli loss in nats."""
    return -(truth * np.log(probability) + (1 - truth) * np.log1p(-probability))


def score_split(
    feature_batches: Iterator[FeatureBatch], fit: FittedReadouts, prior: Prior, split_name: str
) -> list[dict]:
    """Score every finite label of one split against the prior on the same rows."""
    gaussian = GaussianErrors.empty(len(GAUSS))
    means, _, _ = prior.gaussian(GAUSS_HEADS)
    base_rate = np.clip(prior.scalers.base_rate, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    count = np.zeros(len(BERN), np.int64)
    finite_labels = np.zeros(len(BERN), np.int64)
    loss_sum, prior_loss_sum = np.zeros(len(BERN)), np.zeros(len(BERN))
    for features, labels in feature_batches:
        gaussian.update(labels[:, GAUSS].astype(np.float64), features @ fit.gaussian, means)
        truth = labels[:, BERN]
        logit = (features @ fit.logistic).astype(np.float64)
        has_label = np.isfinite(truth)
        is_known = has_label & np.isfinite(logit)
        finite_labels += has_label.sum(0)
        count += is_known.sum(0)
        loss_sum += np.where(is_known, np.logaddexp(0, logit) - truth * logit, 0.0).sum(0)
        prior_loss_sum += np.where(is_known, cross_entropy(truth, base_rate), 0.0).sum(0)
    loss, prior_loss = divide(loss_sum, count), divide(prior_loss_sum, count)
    gauss_rows = gaussian.rows(prior, GAUSS_HEADS, fit.sigma_rms, split_name)
    rows = [
        dict(kind="gauss", ridge_lambda=fit.lambdas[index], val_fit_n=fit.fit_count[index], **row)
        for index, row in enumerate(gauss_rows)
    ]
    rows.extend(
        dict(
            head=head,
            split=split_name,
            kind="bern",
            n=count[index],
            finite_labels=finite_labels[index],
            nll=loss[index],
            prior_nll=prior_loss[index],
            nll_gain=loss[index] - prior_loss[index],
            trainer_prior_nll=prior_loss[index],
            nll_gain_trainer_prior=loss[index] - prior_loss[index],
        )
        for index, head in enumerate(BERN_HEADS)
    )
    return rows


def estimated_seconds(
    source: EpisodeSource, timings: dict[str, float], sample_size: int, worker_count: int
) -> float:
    """Extrapolate the stage times to the full split (by folders and sample size)."""
    full_folders = len(source.manifest["folders"])
    tested_folders = len(source.directories)
    folder_ratio = full_folders / tested_folders
    full_waves = math.ceil(full_folders / worker_count)
    tested_waves = math.ceil(tested_folders / worker_count)
    sample_ratio = max(1, LOGISTIC_ROWS / sample_size) if sample_size else 1
    return (
        folder_ratio * (timings["scalers"] + timings[FIT_SET] + timings["score"])
        + full_waves / tested_waves * timings["gram"]
        + timings["solve"]
        + sample_ratio * timings["logistic"]
    )


def fit_readouts(
    source: EpisodeSource, scratch_dir: Path, worker_count: int
) -> tuple[FittedReadouts, Prior, H1Features, dict]:
    """Fit scalers, ridge and logistic readouts; return them with timing details."""
    timings: dict[str, float] = {}
    started = perf_counter()
    masks, folder_rows = MaskGroups(), {}
    scalers = fit_prior_scalers(
        source, SCREEN_HEADS, stride_counts=folder_rows, observe=masks.update
    )
    features = H1Features(scalers)
    timings["scalers"] = perf_counter() - started
    inputs = WorkerInputs(source, scalers, masks.groups(), scratch_dir)
    jobs, sample_size = worker_jobs(inputs, features.width, worker_count, folder_rows)
    grid, timings["gram"], timings["solve"] = train_gaussian(jobs, features.width)

    started = perf_counter()
    sample_features = np.load(scratch_dir / "sample_x.npy", mmap_mode="r")
    sample_labels = np.load(scratch_dir / "sample_y.npy", mmap_mode="r")
    logistic = train_sample(sample_features, sample_labels, scalers.base_rate)
    timings["logistic"] = perf_counter() - started

    started = perf_counter()
    validation = bounded_batches(feature_rows(source, features, (FIT_SET,)))
    gaussian, rms, fit_count, lambdas = tune(grid, validation)
    timings[FIT_SET] = perf_counter() - started
    details = dict(
        stage_seconds=timings,
        sample_size=sample_size,
        feature_count=features.width - 1,
        stride_train_rows=masks.rows,
        logistic_sample_rows=sample_size,
        gaussian_mask_groups=len(inputs.groups),
        workers_used=len(jobs),
    )
    fit = FittedReadouts(gaussian, logistic, rms, fit_count, lambdas)
    return fit, Prior(SCREEN_HEADS, scalers), features, details


def run_ridge(
    source: EpisodeSource, scratch_dir: Path, worker_count: int
) -> tuple[list[dict], dict]:
    """Fit and score the readouts; return ridge_baseline.csv rows and summary details."""
    fit, prior, features, details = fit_readouts(source, scratch_dir, worker_count)
    timings = details["stage_seconds"]
    started = perf_counter()
    rows = [
        row
        for split_name in PRED_SETS
        for row in score_split(
            bounded_batches(feature_rows(source, features, (split_name,))), fit, prior, split_name
        )
    ]
    timings["score"] = perf_counter() - started
    sample_size = details.pop("sample_size")
    details.pop("stage_seconds")
    summary_details = dict(
        stage_seconds=timings,
        elapsed_s=sum(timings.values()),
        estimated_full_run_s=estimated_seconds(source, timings, sample_size, worker_count),
        **details,
    )
    return rows, summary_details


def write_ridge(source: EpisodeSource, out_dir: Path, *, worker_count: int = 4) -> None:
    """Write ridge_baseline.csv and its summary; ``worker_count`` spawned shard processes."""
    torch.set_num_threads(1)
    with (
        TemporaryDirectory(prefix=".ridge-", dir=out_dir) as scratch,
        threadpool_limits(limits=min(worker_count, MAX_BLAS_THREADS)),
    ):
        rows, details = run_ridge(source, Path(scratch), worker_count)
    write_csv(out_dir / "ridge_baseline.csv", rows)
    write_summary(
        out_dir,
        "ridge_baseline",
        source.summary(),
        **details,
        train_stride=TRAIN_STRIDE,
        lambda_grid=LAMBDAS.tolist(),
        logistic_epochs=LOGISTIC_EPOCHS,
        logistic_l2=LOGISTIC_L2,
        logistic_seed=LOGISTIC_SEED,
        gain_definition="baseline NLL minus matched prior NLL",
    )

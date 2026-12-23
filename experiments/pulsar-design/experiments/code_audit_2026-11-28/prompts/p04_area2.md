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

===== FILE deep/data/cleaning/raw.py =====
"""Check raw collect folders and reproduce their grouped split."""

import glob
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data import episodes, split
from deep.data.cleaning.report import accounting, prefix_copies
from deep.data.cleaning.rules import PREFIX, check_status, episode_cut
from deep.s2 import targets

SETTING_KEYS = ("duration", "cmd_mode", "budget", "delays_always", "actuator")


def _prefix_hash(*arrays: NDArray) -> str:
    digest = hashlib.sha256()
    for values in arrays:
        digest.update(np.ascontiguousarray(values, np.float32).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class _Folder:
    directory: str | Path
    name: str
    columns: list[int]
    truth_column_count: int
    world_count: int


class _RawMeasurements:
    def __init__(self, prefix: int) -> None:
        self.prefix = prefix
        self.problems: list[str] = []
        self.reference: tuple[tuple[Any, ...], str | Path] | None = None
        self.seeds: dict[int, str] = {}
        self.episode_count = 0
        self.missing_columns: dict[str, list[str]] = {}
        self.records: list[dict[str, Any]] = []
        self.fingerprints: dict[str, list[str]] = {}
        self.nonfinite_counts = dict(
            frames_nonfinite_rows=0, truth_inf_rows=0, episodes_with_nonfinite_frames=0
        )
        self.nan_counts = np.zeros(len(targets.RECORDED_HEAD_NAMES))
        self.rows_before_cut = 0
        self.short_episodes = 0

    def add_folder(self, directory: str | Path, name: str) -> None:
        metadata = split.folder_meta(directory)
        signature = (tuple(metadata["drivers"]),) + tuple(
            metadata["args"].get(name_key) for name_key in SETTING_KEYS
        )
        self.reference = self.reference or (signature, directory)
        if signature != self.reference[0]:
            self.problems.append(
                f"{directory}: settings differ from {self.reference[1]}: "
                f"{signature} vs {self.reference[0]}"
            )
        unknown_columns = [
            column_name
            for column_name in metadata["truth_names"]
            if column_name not in targets.RECORDED_COLUMN_BY_NAME
        ]
        if unknown_columns:
            self.problems.append(
                f"{directory}: truth columns not in the Stage 2 target table: {unknown_columns}"
            )
            return
        missing = [
            column_name
            for column_name in targets.RECORDED_HEAD_NAMES
            if column_name not in metadata["truth_names"]
        ]
        if missing:
            self.missing_columns[name] = missing
        columns = split.truth_cols(metadata["truth_names"], directory)

        saved: dict[int, bool] = {}
        dropped: dict[int, Any] = {}
        folder = _Folder(
            directory, name, columns, len(metadata["truth_names"]), len(metadata["worlds"])
        )
        for path in sorted(glob.glob(f"{directory}/part_*.npz")):
            self._add_part(folder, Path(path), saved, dropped)
        self._record_outcomes(name, metadata, saved, dropped)

    def _add_part(
        self, folder: _Folder, part_path: Path, saved: dict[int, bool], dropped: dict[int, Any]
    ) -> None:
        directory, name = folder.directory, folder.name
        metadata_path = part_path.with_suffix(".json")
        if not metadata_path.exists():
            self.problems.append(f"{part_path}: no json")
            return
        with metadata_path.open() as metadata_file:
            info = json.load(metadata_file)
        valid_episode_ids = {
            episode_record["episode"]
            for episode_record in info["episodes"]
            if "error" not in episode_record
        }
        for episode_record in info["episodes"]:
            if "error" in episode_record:
                dropped[int(episode_record["episode"])] = episode_record["error"]
            elif "seed" in episode_record:
                seed = episode_record["seed"]
                if seed in self.seeds:
                    self.problems.append(
                        f"{directory}: world seed {seed} also in {self.seeds[seed]} "
                        "(duplicate world)"
                    )
                self.seeds[seed] = f"{name}#{episode_record['episode']}"
        with np.load(part_path) as archive:
            arrays = {
                name_key: archive[name_key]
                for name_key in ("seen", "clean", "sent", "truth", "t", "epi")
            }
        row_count = len(arrays["t"])
        expected_shapes = {
            "seen": (row_count, 60),
            "clean": (row_count, 60),
            "sent": (row_count, 16),
            "truth": (row_count, folder.truth_column_count),
            "epi": (row_count,),
        }
        bad_shape = [
            f"{name_key} {arrays[name_key].shape} want {shape}"
            for name_key, shape in expected_shapes.items()
            if arrays[name_key].shape != shape
        ]
        if bad_shape:
            self.problems.append(f"{part_path}: shapes {bad_shape}")
            return
        episode_ids = set(np.unique(arrays["epi"]).tolist())
        if episode_ids - valid_episode_ids:
            self.problems.append(
                f"{part_path}: frames for episodes not in its json: "
                f"{sorted(episode_ids - valid_episode_ids)[:5]}"
            )
        duplicate_ids = episode_ids & set(saved)
        if duplicate_ids:
            self.problems.append(f"{part_path}: episodes saved twice: {sorted(duplicate_ids)[:5]}")
        for episode_index in episode_ids:
            if (np.diff(arrays["t"][arrays["epi"] == episode_index]) <= 0).any():
                self.problems.append(f"{part_path}: episode {episode_index} frames out of order")
        self._measure_part(folder, part_path, arrays, saved)

    def _measure_part(
        self, folder: _Folder, part_path: Path, arrays: dict[str, NDArray], saved: dict[int, bool]
    ) -> None:
        order = np.lexsort((arrays["t"], arrays["epi"]))
        arrays = {name_key: values[order] for name_key, values in arrays.items()}
        truth = split.map_truth(arrays["truth"], folder.columns)
        for start_row, stop_row in episodes.episode_slices(arrays["epi"]):
            episode_index = int(arrays["epi"][start_row])
            if not 0 <= episode_index < folder.world_count:
                self.problems.append(
                    f"{part_path}: episode {episode_index} has no row in worlds.npz"
                )
                continue
            key = f"{folder.name}/{part_path.stem}/{episode_index}"
            episode_truth = truth[start_row:stop_row]
            stop_tick, is_blowup, _ = episode_cut(episode_truth)
            saved[episode_index] = is_blowup
            frames = [
                arrays[name_key][start_row:stop_row][:stop_tick]
                for name_key in ("seen", "clean", "sent")
            ]
            bad_rows = (
                ~np.all([np.isfinite(values).all(1) for values in frames], 0)
                if stop_tick
                else np.zeros(0, bool)
            )
            self.nonfinite_counts["frames_nonfinite_rows"] += int(bad_rows.sum())
            self.nonfinite_counts["episodes_with_nonfinite_frames"] += int(bad_rows.any())
            self.nonfinite_counts["truth_inf_rows"] += int(
                np.isinf(episode_truth[:stop_tick]).any(1).sum()
            )
            self.nan_counts += np.isnan(episode_truth[:stop_tick]).sum(0)
            self.rows_before_cut += stop_tick
            prefix_ticks = min(self.prefix, stop_row - start_row)
            self.short_episodes += prefix_ticks < self.prefix
            fingerprint = _prefix_hash(
                arrays["seen"][start_row : start_row + prefix_ticks],
                arrays["clean"][start_row : start_row + prefix_ticks],
                arrays["sent"][start_row : start_row + prefix_ticks],
            )
            self.fingerprints.setdefault(fingerprint, []).append(key)

    def _record_outcomes(
        self, name: str, metadata: dict[str, Any], saved: dict[int, bool], dropped: dict[int, Any]
    ) -> None:
        world_columns = {
            column_name: column_index
            for column_index, column_name in enumerate(metadata["world_names"])
        }
        for episode_index in range(len(metadata["worlds"])):
            world_row = metadata["worlds"][episode_index]
            outcome = (
                ("blowup" if saved[episode_index] else "usable")
                if episode_index in saved
                else ("dropped" if episode_index in dropped else "missing")
            )
            self.records.append(
                dict(
                    folder=name,
                    idx=episode_index,
                    driver=split.driver_name(metadata, int(world_row[world_columns["driver"]])),
                    cmd_delay=(
                        float(world_row[world_columns["cmd_delay_ms"]])
                        if "cmd_delay_ms" in world_columns
                        else np.nan
                    ),
                    outcome=outcome,
                    error=dropped.get(episode_index),
                )
            )
        self.episode_count += len(saved)

    def report(
        self,
        folder_count: int,
        partition: dict[str, Any] | None,
        split_problems: list[str],
        rebuild: dict[str, Any] | None,
    ) -> dict[str, Any]:
        report = {"split_rebuild": rebuild} if rebuild is not None else {}
        report["L2.1"] = dict(
            status=check_status(not self.problems and not split_problems),
            problems=self.problems[:40] + split_problems[:40],
            n_problems=len(self.problems) + len(split_problems),
            episodes=self.episode_count,
            folders=folder_count,
            distinct_world_seeds=len(self.seeds),
            missing_truth_columns=self.missing_columns,
            verdict="VALID" if not self.problems and not split_problems else "INVALID",
        )
        report["N2"] = accounting(self.records)
        report["N3"] = prefix_copies(self.fingerprints, partition, self.short_episodes)
        nan_share = {
            label_name: float(self.nan_counts[column_index] / max(self.rows_before_cut, 1))
            for column_index, label_name in enumerate(targets.RECORDED_HEAD_NAMES)
            if self.nan_counts[column_index]
        }
        report["L2.4"] = dict(
            status=check_status(
                self.nonfinite_counts["frames_nonfinite_rows"] == 0
                and self.nonfinite_counts["truth_inf_rows"] == 0
            ),
            rows_before_cut=int(self.rows_before_cut),
            label_nan_share=nan_share,
            **self.nonfinite_counts,
        )
        return report


def raw_checks(
    directories: Sequence[str | Path],
    *,
    split_json: str | Path | None = None,
    count: int | None = None,
    prefix: int = PREFIX,
) -> dict[str, Any]:
    """Check collect folders, including split membership and prefix overlap."""
    partition = split.load_split(split_json) if split_json else None
    names = split.folder_names(directories)
    measurements = _RawMeasurements(prefix)
    for directory, name in sorted(zip(directories, names, strict=False), key=lambda pair: pair[1]):
        measurements.add_folder(directory, name)
    if count is not None and measurements.episode_count < count:
        measurements.problems.append(
            f"only {measurements.episode_count} episodes, expected {count}"
        )
    split_problems: list[str] = []
    rebuild = None
    if partition is not None:
        rebuild = _check_partition(partition, directories, names, split_problems)
    return measurements.report(len(directories), partition, split_problems, rebuild)


def _check_partition(
    partition: dict[str, Any],
    directories: Sequence[str | Path],
    names: list[str],
    split_problems: list[str],
) -> dict[str, Any]:
    for directory, name in zip(directories, names, strict=False):
        if name not in partition["folders"]:
            split_problems.append(f"{name}: not in the split")
        elif split.fingerprint(directory) != partition["folders"][name]["fingerprint"]:
            split_problems.append(f"{name}: fingerprint differs from the split's")
    split_records, folders = split.scan(directories)
    split_problems += split.check_split(partition, split_records)
    for name, folder in folders.items():
        if (
            name in partition["folders"]
            and partition["folders"][name]["episodes"] != folder["episodes"]
        ):
            split_problems.append(
                f"{name}: {folder['episodes']} episodes, split has "
                f"{partition['folders'][name]['episodes']}"
            )
    return _rebuild(partition, split_records, folders, directories)


def _rebuild(
    partition: dict[str, Any],
    split_records: list[dict[str, Any]],
    folders: dict[str, Any],
    directories: Sequence[str | Path],
) -> dict[str, Any]:
    """Check whether rebuilt keys and sets are independent of folder order."""
    heldout = (
        partition["heldout_driver"]
        if partition["heldout_driver"] != partition["heldout_rule_pick"]
        else None
    )
    reversed_names = split.folder_names(list(directories)[::-1])[::-1]
    same_names = reversed_names == split.folder_names(directories)
    reversed_records = sorted(split_records, key=lambda record: record["folder"], reverse=True)
    rebuilt = split.build(
        reversed_records,
        folders,
        partition["gait_family"],
        options=split.SplitOptions(
            seed=partition["seed"], frac=tuple(partition["frac"]), heldout=heldout
        ),
    )
    is_stable = rebuilt["split_hash"] == partition["split_hash"] and same_names
    return dict(
        status=check_status(is_stable),
        same_names=same_names,
        split_hash=partition["split_hash"],
        rebuilt_hash=rebuilt["split_hash"],
    )

===== FILE deep/data/cleaning/report.py =====
"""Summarize check outcomes and persist cleaning artifacts."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from deep.data import split
from deep.data.analysis.statistics import round_report
from deep.data.cleaning.rules import PREFIX, check_status
from deep.data.pack.format import write_manifest

USABLE_MIN = 0.95  # N2: usable share per driver x delay-quartile cell, else reported apart


def accounting(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Count N2 outcomes by folder and by driver and command-delay quartile."""
    outcomes = {}
    for record in records:
        outcomes[record["outcome"]] = outcomes.get(record["outcome"], 0) + 1
    delay_ms = np.array([record["cmd_delay"] for record in records], np.float64)
    is_finite = np.isfinite(delay_ms)
    edges_ms = (
        np.quantile(delay_ms[is_finite], [0.25, 0.5, 0.75]) if is_finite.any() else np.zeros(3)
    )
    quartiles = np.where(
        is_finite, np.searchsorted(edges_ms, np.nan_to_num(delay_ms), side="right"), -1
    )
    cells: dict[str, dict[str, Any]] = {}
    for record, quartile in zip(records, quartiles, strict=False):
        cell = cells.setdefault(
            f"{record['driver']}|q{int(quartile) + 1 if quartile >= 0 else '?'}",
            dict(n=0, usable=0),
        )
        cell["n"] += 1
        cell["usable"] += record["outcome"] == "usable"
    for cell in cells.values():
        cell["share"] = cell["usable"] / cell["n"]
    apart = sorted(key for key, cell in cells.items() if cell["share"] < USABLE_MIN)
    per_folder = {}
    for record in records:
        folder_counts = per_folder.setdefault(record["folder"], dict(requested=0))
        folder_counts["requested"] += 1
        folder_counts[record["outcome"]] = folder_counts.get(record["outcome"], 0) + 1
    errors = {}
    for record in records:
        if record["error"]:
            key = str(record["error"]).split(":")[0][:60]
            errors[key] = errors.get(key, 0) + 1
    return dict(
        status=check_status(True, bool(apart)),
        requested=len(records),
        outcomes=outcomes,
        delay_quartile_edges=edges_ms.tolist(),
        cells=cells,
        reported_apart=apart,
        per_folder=per_folder,
        drop_reasons=errors,
    )


def prefix_copies(
    fingerprints: Mapping[str, list[str]],
    partition: dict[str, Any] | None = None,
    short_episodes: int = 0,
) -> dict[str, Any]:
    """Find identical prefixes and flag groups spanning multiple sets for N3.

    Represent test keys by their hash prefixes.
    """
    groups = []
    for fingerprint, keys in fingerprints.items():
        if len(keys) < 2:
            continue
        memberships = [split.set_of(partition, key) if partition else None for key in keys]
        shown = [
            f"test:{split.key_hash(key)[:12]}" if set_name == "test" else key
            for key, set_name in zip(keys, memberships, strict=False)
        ]
        groups.append(
            dict(
                keys=sorted(shown),
                sets=sorted(
                    {set_name for set_name in memberships if set_name and set_name != "excluded"}
                ),
                fingerprint=fingerprint[:16],
            )
        )
    cross = [group for group in groups if len(group["sets"]) > 1]
    return dict(
        status=check_status(not cross, bool(groups)),
        groups=groups[:40],
        n_groups=len(groups),
        cross_split=len(cross),
        short_episodes=int(short_episodes),
        prefix_ticks=PREFIX,
        checked_sets=partition is not None,
    )


def verdict(report: Mapping[str, Any]) -> str:
    """FAIL if any check FAILs, else warn if any warns, else pass."""
    statuses = [
        value["status"]
        for key, value in report.items()
        if isinstance(value, dict) and "status" in value
    ]
    return "FAIL" if "FAIL" in statuses else ("warn" if "warn" in statuses else "pass")


def report_body(report: Mapping[str, Any]) -> dict[str, Any]:
    """Return the JSON report contents and overall verdict."""
    return {
        **{key: value for key, value in report.items() if key != "_filters"},
        "verdict": verdict(report),
    }


def write(report: Mapping[str, Any], out_dir: str | Path) -> Path:
    """Write the rounded checks, head masks and optional row and episode filters."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filter_values = report.get("_filters")
    write_manifest(out_dir / "checks.json", round_report(report_body(report)))
    write_manifest(out_dir / "masks.json", report.get("masks", []))
    if filter_values is not None:
        np.savez_compressed(
            out_dir / "filters.npz",
            **{key: value for key, value in filter_values.items() if key != "counts"},
        )
    return out_dir

===== FILE deep/data/cleaning/rules.py =====
"""Compute expected world labels, cuts, and correlation checks."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import rankdata

from deep.data.collection.sensor_wrapper import timing_on
from deep.data.episodes import first_bad
from deep.s0.physics import surface_properties
from deep.s2 import targets

PREFIX = 50  # N3: ticks in a prefix fingerprint (1 s)


CLOCK_TOL_S = 1e-3  # clocks within 1 ms


POLICY_DT = 0.02  # nominal period; tick_s = POLICY_DT (1 + loop_rate) when the part json has none


SIGN_MIN_N = 10  # L2.6: fewer episodes with variation -> warn (insufficient)


COVER_MIN_OFF = 200  # L2.7: empty u-space bins FAIL only with at least this many off-nominal worlds


CONSTANTS = [
    "grip",
    "payload",
    "payload_z",
    "motor",
    "rolling",
    "stickiness",
    "air_drag",
    "cmd_delay_ms",
    "obs_delay_ms",
    "tick_s",
    "battery_r",
    "sinkage",
    "bus_sag",
]


SIGNS = {  # L2.6: (name, x from the world, y from the episode rows, expected sign of Spearman rho)
    "payload -> knee use": ("payload_kg", "knee_use", +1),
    "grip -> slip rate": ("surf_mu", "slip_rate", -1),
    "motor -> saturated share": ("motor", "sat_share", -1),
}


def check_status(is_pass: bool | np.bool_, has_warning: bool | np.bool_ = False) -> str:
    """Return the persisted pass, warn, or FAIL string."""
    return "pass" if is_pass and not has_warning else ("warn" if is_pass else "FAIL")


def episode_cut(truth: NDArray) -> tuple[int, bool, bool]:
    """Return the cut tick, blow-up flag, and fall flag for one episode."""
    first_bad_tick, is_fall = first_bad(truth)
    return (
        (len(truth) if first_bad_tick is None else first_bad_tick),
        first_bad_tick is not None and not is_fall,
        first_bad_tick is not None and is_fall,
    )


def effective_world(
    world_parameters: Mapping[str, float], settings: Mapping[str, object] | None
) -> dict[str, float]:
    """Return the episode world values with the folder's delay setting."""
    return timing_on(
        world_parameters, is_delay_always_enabled=bool((settings or {}).get("delays_always"))
    )


def expected_surface(world: Mapping[str, float]) -> dict[str, float]:
    """Use recorded surface values or reconstruct them from world parameters."""
    if all(
        name in world and np.isfinite(world[name])
        for name in ("surf_mu", "surf_c_r", "surf_stick_n")
    ):
        return dict(mu=world["surf_mu"], c_r=world["surf_c_r"], stick_n=world["surf_stick_n"])
    surface = surface_properties(world)
    return dict(mu=surface["mu"], c_r=surface["c_r"], stick_n=surface["stick_n"])


def world_rules(
    world: Mapping[str, float], timed_world: Mapping[str, float], period_s: float
) -> dict[str, float]:
    """Compute the expected world-fixed labels for L2.2 from the collect world row."""
    surface = expected_surface(world)
    delay_ticks = int(round(timed_world["obs_delay_ms"] / 1000 / period_s))
    return {
        "payload": world["payload_kg"],
        "payload_z": world["payload_z"] if world["payload_kg"] > 0 else 0.0,
        "motor": world["kt"] * world["voltage"],
        "battery_r": world["battery_r"],
        "air_drag": world["air_cda"],
        "rolling": surface["c_r"],
        "stickiness": surface["stick_n"],
        "tick_s": period_s,
        "cmd_delay_ms": timed_world["cmd_delay_ms"] + timed_world["jitter_ms"] / 2,
        "obs_delay_ms": 1000 * delay_ticks * period_s,
    }


def truth_tolerance(values: float) -> np.float64:
    """Return the numerical tolerance for a float32 truth value."""
    return 1e-5 * np.maximum(1.0, np.abs(values)) + 1e-6  # float32 storage


def grip_error(truth: NDArray, world: Mapping[str, float]) -> tuple[float, float]:
    """Measure deviation from the base or patch friction, starting at base friction."""
    surface_friction = expected_surface(world)["mu"]
    grip_values = truth[:, targets.RECORDED_COLUMN_BY_NAME["grip"]].astype(np.float64)
    allowed = np.array(
        [surface_friction]
        + (
            [
                surface_friction * (1 + world["patch_depth"]),
                surface_friction * (1 - world["patch_depth"]),
            ]
            if world["patch_count"] > 0
            else []
        )
    )
    errors = np.min(np.abs(grip_values[:, None] - allowed[None]), 1)
    errors[0] = abs(grip_values[0] - surface_friction)
    return float(np.nanmax(errors)) if len(errors) else 0.0, surface_friction


def _spearman(values: ArrayLike, outcomes: ArrayLike) -> tuple[float | None, int]:
    values, outcomes = np.asarray(values, np.float64), np.asarray(outcomes, np.float64)
    is_pass = np.isfinite(values) & np.isfinite(outcomes)
    values, outcomes = values[is_pass], outcomes[is_pass]
    if len(values) < 3 or np.ptp(values) == 0 or np.ptp(outcomes) == 0:
        return None, int(len(values))
    return float(np.corrcoef(rankdata(values), rankdata(outcomes))[0, 1]), int(len(values))


def sign_check(values: ArrayLike, outcomes: ArrayLike, expected_sign: int) -> dict[str, Any]:
    """Check whether an episode-level Spearman correlation has the expected sign.

    Warn when the magnitude of rho times sqrt(n - 1) is below two or the
    sample has too few varying episodes.
    """
    rho, episode_count = _spearman(values, outcomes)
    if rho is None or episode_count < SIGN_MIN_N:
        return dict(
            status="warn",
            rho=rho,
            n=episode_count,
            expected=expected_sign,
            note="insufficient variation",
        )
    score = rho * np.sqrt(episode_count - 1)
    return dict(
        status=check_status(np.sign(rho) == expected_sign, abs(score) < 2),
        rho=rho,
        n=episode_count,
        z=float(score),
        expected=expected_sign,
    )

===== FILE deep/data/episodes.py =====
"""Load recorded episodes and identify unusable ticks."""

import glob
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.s2 import targets

LOADER_VERSION = "p1-2026-11-24"
BLOWUP_SPEED_M_S = 20.0
ARRAY_NAMES = ("seen", "clean", "sent", "truth", "t", "epi")
_FOLDER_EPISODE_STRIDE = 10**7


@dataclass(frozen=True)
class Data:
    """Collected arrays in episode and tick order.

    Attributes
    ----------
    seen, clean : ndarray
        Observations of shape (row_count, 60) in recorded units and dtype.
    sent : ndarray
        Issued actions of shape (row_count, 16) in recorded units and dtype.
    truth : ndarray
        Shape (row_count, head_count), in recorded units and dtype.
    t, epi : ndarray
        Time in seconds and integer episode ID, of shape (row_count,).
    worlds : ndarray
        World parameters of shape (episode_count, world_column_count).
    world_epi : ndarray
        Integer episode ID of each world row, of shape (episode_count,).
    """

    seen: NDArray
    clean: NDArray
    sent: NDArray
    truth: NDArray
    t: NDArray
    epi: NDArray
    worlds: NDArray
    world_names: list[str]
    world_epi: NDArray
    phys: dict[int, dict[str, Any]] = field(default_factory=dict)
    digest: str = ""


# Cache by file identity so repeated checks can share a full-file digest.
_file_hashes: dict[tuple[str, int, int], str] = {}


def file_sha256(path: str | Path, chunk_bytes: int = 1 << 22) -> str:
    """Hash the full file, memoising by resolved path, size and timestamp."""
    file_path = Path(path)
    stat = file_path.stat()
    cache_identity = (str(file_path.resolve()), stat.st_size, stat.st_mtime_ns)
    if cache_identity not in _file_hashes:
        digest = hashlib.sha256()
        with file_path.open("rb") as source:
            for block in iter(lambda: source.read(chunk_bytes), b""):
                digest.update(block)
        _file_hashes[cache_identity] = digest.hexdigest()
    return _file_hashes[cache_identity]


def data_files(directory: str | Path) -> list[Path]:
    """List collect metadata, world arrays and each part with its sidecar."""
    directory = Path(directory)
    candidates = [directory / "collect.json", directory / "worlds.npz"]
    for part_path in sorted(glob.glob(f"{directory}/part_*.npz")):
        candidates += [Path(part_path), Path(part_path).with_suffix(".json")]
    return [path for path in candidates if path.exists()]


def _json_value(value: object) -> object:
    """Convert NumPy values to canonical JSON values for the cache key."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def cache_key(
    directories: Sequence[str | Path], config_values: dict[str, Any] | None = None
) -> str:
    """Hash the inputs, loader version and canonical configuration together.

    Directory order sets episode IDs. Absolute paths can change when a
    collect is moved, so the digest only uses the file names.
    """
    digest = hashlib.sha256(f"loader {LOADER_VERSION}\n".encode())
    for directory_index, directory in enumerate(directories):
        for path in data_files(directory):
            digest.update(f"{directory_index}/{path.name} {file_sha256(path)}\n".encode())
    digest.update(
        json.dumps(
            config_values or {}, sort_keys=True, separators=(",", ":"), default=_json_value
        ).encode()
    )
    return digest.hexdigest()


def _recorded_truth_positions(directory: Path) -> list[int]:
    with (directory / "collect.json").open(encoding="utf-8") as collect_file:
        recorded_names = json.load(collect_file)["truth_names"]
    unknown_names = [name for name in recorded_names if name not in targets.RECORDED_COLUMN_BY_NAME]
    if unknown_names:
        raise ValueError(
            f"{directory}: truth columns not in the Stage 2 target table: {unknown_names}"
        )
    return [
        recorded_names.index(name) if name in recorded_names else -1
        for name in targets.RECORDED_HEAD_NAMES
    ]


def _load_part(
    part_path: Path,
    truth_positions: list[int],
    episode_offset: int,
    parts: dict[str, list[NDArray]],
    driver_physics: dict[int, dict[str, Any]],
) -> None:
    with np.load(part_path) as part:
        for name, values in parts.items():
            array = part[name]
            if name == "truth" and len(array):
                # Earlier collects predate heads such as vx_com.
                array = np.stack(
                    [
                        (
                            array[:, position]
                            if position >= 0
                            else np.full(len(array), np.nan, array.dtype)
                        )
                        for position in truth_positions
                    ],
                    axis=1,
                )
            values.append(array + episode_offset if name == "epi" else array)
    with part_path.with_suffix(".json").open(encoding="utf-8") as part_file:
        part_physics = json.load(part_file)["phys"]
    for driver_index, constants in enumerate(part_physics):
        if driver_index in driver_physics and driver_physics[driver_index] != constants:
            earlier_constants = driver_physics[driver_index]
            raise ValueError(
                f"{part_path}: physics constants of driver {driver_index} differ "
                f"from an earlier part: {constants} vs {earlier_constants}"
            )
        driver_physics[driver_index] = constants


def load(directories: Sequence[str | Path]) -> Data:
    """Load collect directories and make episode IDs unique across them."""
    input_key = cache_key(directories)
    parts: dict[str, list[NDArray]] = {name: [] for name in ARRAY_NAMES}
    world_rows, world_episode_ids = [], []
    driver_physics: dict[int, dict[str, Any]] = {}
    world_names: list[str] = []
    for directory_index, directory in enumerate(directories):
        truth_positions = _recorded_truth_positions(Path(directory))
        episode_offset = directory_index * _FOLDER_EPISODE_STRIDE
        with np.load(Path(directory) / "worlds.npz") as world_file:
            world_names = list(world_file["names"])
            worlds = world_file["worlds"]
        world_rows.append(worlds)
        world_episode_ids.append(np.arange(len(worlds)) + episode_offset)
        for part_path in sorted(glob.glob(f"{directory}/part_*.npz")):
            _load_part(Path(part_path), truth_positions, episode_offset, parts, driver_physics)
    arrays = {name: np.concatenate(values) for name, values in parts.items()}
    row_order = np.lexsort((arrays["t"], arrays["epi"]))
    if cache_key(directories) != input_key:
        raise RuntimeError(f"data changed on disk while loading {directories}: load again")
    return Data(
        **{name: array[row_order] for name, array in arrays.items()},
        worlds=np.concatenate(world_rows),
        world_names=world_names,
        world_epi=np.concatenate(world_episode_ids),
        phys=driver_physics,
        digest=input_key[:16],
    )


def bad_tick_mask(truth: NDArray) -> NDArray[np.bool_]:
    """Find falls or non-finite or excessive body velocities.

    Parameters
    ----------
    truth : ndarray
        Recorded truth of shape (tick_count, head_count), with body
        velocities in m/s.

    Returns
    -------
    ndarray of bool
        Shape (tick_count,), with True at invalid ticks.
    """
    body_velocity_m_s = truth[
        :, [targets.RECORDED_COLUMN_BY_NAME[name] for name in ("vx", "vy", "vz")]
    ]
    return (
        (truth[:, targets.RECORDED_COLUMN_BY_NAME["fall"]] > 0.5)
        | ~np.isfinite(body_velocity_m_s).all(1)
        | (np.abs(body_velocity_m_s) > BLOWUP_SPEED_M_S).any(1)
    )


def episode_slices(episode_ids: NDArray) -> list[tuple[int, int]]:
    """Return half-open row bounds from a (row_count,) integer ID array."""
    boundaries = np.r_[0, np.flatnonzero(np.diff(episode_ids)) + 1, len(episode_ids)]
    return [
        (int(start), int(stop)) for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]


def first_bad(truth: NDArray) -> tuple[int | None, bool]:
    """Return the first invalid tick and whether its recorded flag is a fall."""
    bad_ticks = np.flatnonzero(bad_tick_mask(truth))
    if not len(bad_ticks):
        return None, False
    first_bad_tick = int(bad_ticks[0])
    return first_bad_tick, bool(
        truth[first_bad_tick, targets.RECORDED_COLUMN_BY_NAME["fall"]] > 0.5
    )


def world_of(data: Data, episode_id: int) -> dict[str, Any]:
    """Return the world parameters indexed by name for the given episode."""
    matching_rows = np.flatnonzero(data.world_epi == episode_id)
    return (
        dict(zip(data.world_names, data.worlds[matching_rows[0]], strict=False))
        if len(matching_rows)
        else {}
    )


def driver_of(data: Data, episode_id: int) -> int:
    """Return the episode's driver index, defaulting to the first driver."""
    return int(world_of(data, episode_id).get("driver", 0))

===== FILE deep/data/labels.py =====
"""Derive supervised labels and event tags from episode truth."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data.episodes import Data, episode_slices, first_bad, world_of
from deep.s2 import targets

# Allow float32 clock roundoff while keeping the slack below one tick.
HORIZON_SLACK_S = 1e-4
# The kicked start ends before the first scheduled push can start.
PUSH_KICK_S = 0.85
EVENT_NAMES = ["t_since_start", "slip_seen", "sat_seen", "t_to_fall"]
USE_UNDEFINED = 5.0
USE_CLIP = 2.0


def _clock_s(truth: NDArray, time_s: NDArray | None) -> NDArray[np.float64]:
    if time_s is not None:
        return np.asarray(time_s, np.float64)
    periods_s = truth[:, targets.RECORDED_COLUMN_BY_NAME["tick_s"]].astype(np.float64)
    periods_s = np.where(np.isfinite(periods_s) & (periods_s > 0), periods_s, 0.02)
    return np.concatenate([[0.0], np.cumsum(periods_s[:-1])])[: len(truth)]


def fall_within(truth: NDArray, time_s: NDArray | None, horizon_s: float) -> NDArray[np.float64]:
    """Label falls within the horizon and censor unobserved time.

    Returns
    -------
    ndarray of float64
        Array of shape (tick_count,). One marks a fall within the
        horizon in seconds. Zero marks a fully observed negative.
        NaN marks censored ticks, invalid rollouts and ticks after a fall.
    """
    clock_s = _clock_s(truth, time_s)
    values = np.full(len(clock_s), np.nan)
    if not len(clock_s):
        return values
    first_bad_tick, is_fall = first_bad(truth)
    if first_bad_tick is None:
        values[clock_s + horizon_s <= clock_s[-1] + HORIZON_SLACK_S] = 0.0
    elif is_fall:
        through_fall = slice(None, first_bad_tick + 1)
        values[through_fall] = (
            clock_s[first_bad_tick] - clock_s[through_fall] <= horizon_s + HORIZON_SLACK_S
        ).astype(float)
    return values


def push_label(values: NDArray, elapsed_s: NDArray, world: Mapping[str, Any] | None) -> NDArray:
    """Keep positive push labels for forces that were actually applied.

    Parameters
    ----------
    values, elapsed_s : ndarray
        Push flags in the recorded float dtype and elapsed seconds,
        both of shape (tick_count,).
    world : mapping or None
        World parameters by name. With zero scheduled push strength,
        only the kicked start can have a positive label.

    Returns
    -------
    ndarray
        Corrected flags, with the input shape and float dtype.
    """
    if not world or "push_dv" not in world or float(world["push_dv"]) != 0.0:
        return values
    keep = (
        elapsed_s < PUSH_KICK_S if int(world.get("start", 0)) == 3 else np.zeros(len(values), bool)
    )
    return np.where(keep | np.isnan(values), values, 0.0)


def _recorded_label(truth: NDArray, head_name: str, mode: str) -> NDArray:
    recorded_columns = targets.RECORDED_COLUMN_BY_NAME
    if mode == "M1" or head_name not in targets.LABEL_MODES:
        return truth[:, recorded_columns[head_name]]
    mode_columns = targets.LABEL_MODES[head_name]
    if mode == "M3":
        return truth[:, recorded_columns[mode_columns["M3"]]]
    if mode == "M2":
        event = "event_slip" if head_name == "grip" else "event_saturation"
        has_seen_event = np.maximum.accumulate(truth[:, recorded_columns[event]] > 0.5)
        return np.where(
            has_seen_event,
            truth[:, recorded_columns[head_name]],
            truth[:, recorded_columns[mode_columns["M2"]]],
        )
    raise ValueError(mode)


def labels(
    truth: NDArray,
    guess_names: Sequence[str],
    modes: Mapping[str, str] | None = None,
    time_s: NDArray | None = None,
    world: Mapping[str, Any] | None = None,
) -> NDArray:
    """Read or derive ordered training targets for one episode.

    Parameters
    ----------
    truth : ndarray
        Collected truth of shape (tick_count, recorded_head_count).
    time_s : ndarray or None
        Recorded seconds of shape (tick_count,), or use tick durations.

    Returns
    -------
    ndarray
        Shape (tick_count, head_count), in each head's physical units.
        Keep the recorded dtype unless a float64 fall head promotes it.
    """
    mode_by_head = modes or {}
    columns = []
    for head_name in guess_names:
        if head_name in targets.FALL_HORIZON_S:
            columns.append(fall_within(truth, time_s, targets.FALL_HORIZON_S[head_name]))
            continue
        values = _recorded_label(truth, head_name, mode_by_head.get(head_name, "M1"))
        if head_name.startswith("use_"):
            values = use_label(values)
        if head_name == "push_recent" and len(truth):
            clock_s = _clock_s(truth, time_s)
            values = push_label(values, clock_s - clock_s[0], world)
        columns.append(values)
    return np.stack(columns, axis=1)


def episode_labels(
    data: Data,
    guess_names: Sequence[str],
    modes: Mapping[str, str] | None = None,
    *,
    rows: NDArray[np.bool_] | None = None,
) -> NDArray:
    """Align episode targets to a boolean mask over the recorded rows.

    Returns
    -------
    ndarray
        Shape (selected_row_count, head_count), in each head's units and
        the promoted label dtype. Labels use the full selected episodes
        before applying the mask of shape (row_count,).
    """
    selected = []
    for start, stop in episode_slices(data.epi):
        if rows is not None and not rows[start:stop].any():
            continue
        episode_id = int(data.epi[start])
        values = labels(
            data.truth[start:stop],
            guess_names,
            modes,
            data.t[start:stop],
            world_of(data, episode_id),
        )
        selected.append(values if rows is None else values[rows[start:stop]])
    return np.concatenate(selected) if selected else np.zeros((0, len(guess_names)))


def event_tags(truth: NDArray, time_s: NDArray | None) -> tuple[NDArray[np.float64], list[str]]:
    """Mark the full-rate event history of one episode.

    Returns
    -------
    tags : ndarray of float64
        Shape (tick_count, 4). Elapsed seconds, cumulative slip and
        saturation flags, and seconds until the first invalid tick.
        The last column is NaN for episodes without any fall flag.
    names : list of str
        Column names in tag order.
    """
    clock_s = _clock_s(truth, time_s)
    tags = np.zeros((len(clock_s), len(EVENT_NAMES)))
    if not len(clock_s):
        return tags, list(EVENT_NAMES)
    recorded_columns = targets.RECORDED_COLUMN_BY_NAME
    slip_columns = [recorded_columns[f"slip_flag_{wheel}"] for wheel in targets.WHEEL_NAMES]
    has_slip = (truth[:, slip_columns] > 0.5).any(1)
    tags[:, 0] = clock_s - clock_s[0]
    tags[:, 1] = np.maximum.accumulate(has_slip)
    tags[:, 2] = np.maximum.accumulate(truth[:, recorded_columns["saturated"]] > 0.5)
    first_bad_tick, _ = first_bad(truth)
    has_fall = bool((truth[:, recorded_columns["fall"]] > 0.5).any())
    tags[:, 3] = (
        clock_s[first_bad_tick] - clock_s if first_bad_tick is not None and has_fall else np.nan
    )
    return tags, list(EVENT_NAMES)


def use_label(values: NDArray) -> NDArray:
    """Censor undefined load ratios and clip the remaining unitless values."""
    values = np.where(values > USE_UNDEFINED, np.nan, values)
    return np.minimum(values, USE_CLIP)

===== FILE deep/data/bundles.py =====
"""Assemble training features and sequence inputs from episodes."""

from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data.episodes import Data, bad_tick_mask, driver_of, episode_slices, world_of
from deep.data.labels import EVENT_NAMES, event_tags, labels
from deep.s1.fills import FILLS, FillStatistics, HistoryFill, MeanFill, RandomFill
from deep.s1.history import HistoryConfig, history_features, layer_columns
from deep.s1.physics_channels import PhysicsCalibration, channel_count, frame_channels
from deep.s2 import targets


@dataclass(frozen=True)
class FeatureConfig:
    """Feature-path options using the keys stored in Phase 1 configs."""

    n_raw: int = 10
    n_thin: int = 8
    thin_every: int = 5
    fades_s: tuple[float, ...] = (1.0, 3.0)
    use_count: bool = False
    use_mask: bool = True
    fill: str = "random"
    use_cmd: bool = True
    physics: bool = False
    layers: tuple[str, ...] = ("F1", "F2", "F3")
    stride: int = 4
    drop_after_fall: bool = True
    seen: str = "seen"

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "FeatureConfig":
        """Read the Phase 1 feature options, including JSON list values."""
        # Keep lists as supplied because asdict() is part of the cache key
        # and existing callers can inspect these values.
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the feature options using the original keys."""
        return asdict(self)

    def n_ch(self) -> int:
        """Return the channel width before history construction."""
        return channel_count(include_commands=self.use_cmd, include_physics=self.physics)

    def history_config(self) -> HistoryConfig:
        """Convert the saved feature options into Stage 1 history options."""
        return HistoryConfig.from_dict(vars(self))


@dataclass(frozen=True, kw_only=True)
class BundleOptions:
    """Label modes and fill policy common to features and sequences."""

    modes: dict[str, str] | None = None
    fill: HistoryFill | None = None
    statistics: FillStatistics | None = None


@dataclass(frozen=True, kw_only=True)
class SequenceOptions(BundleOptions):
    """Limit sequence length and control history and scoring rows."""

    max_ticks: int | None = None
    include_history: bool = True
    score_stride: int = 0


@dataclass(frozen=True)
class Bundle:
    """Training arrays and metadata in sampled tick order.

    Attributes
    ----------
    X, Y : ndarray of float32
        Shapes (row_count, feature_count) and (row_count, head_count).
    nxt, act : ndarray of float32
        Next observation channels (row_count, 38) and issued actions
        (row_count, 16), in recorded units.
    has_nxt : ndarray of bool
        Shape (row_count,). True if a next-frame target is valid.
    epi, tick : ndarray of int64
        Episode ID and within-episode tick, each of shape (row_count,).
        Cached bundles may omit tick.
    t : ndarray of float32
        Recorded time in seconds, shape (row_count,).
    events : ndarray of float32
        Full-rate tags sampled into shape (row_count, event_count).
    """

    X: NDArray[np.float32]
    Y: NDArray[np.float32]
    nxt: NDArray[np.float32]
    act: NDArray[np.float32]
    has_nxt: NDArray[np.bool_]
    epi: NDArray
    t: NDArray[np.float32]
    events: NDArray[np.float32]
    guesses: list[str]
    kinds: list[str]
    layer_cols: dict[str, NDArray]
    event_names: list[str] | None = None
    tick: NDArray[np.int64] | None = None


NEXT_COLS = np.r_[3:41]


def fill_stats(data: Data, config: FeatureConfig, episode_ids: Iterable[int]) -> FillStatistics:
    """Estimate fill statistics from the usable ticks of training episodes."""
    row_mask = np.isin(data.epi, list(episode_ids))
    for start, stop in episode_slices(data.epi):
        if row_mask[start]:
            bad_ticks = np.flatnonzero(bad_tick_mask(data.truth[start:stop]))
            if bad_ticks.size:
                row_mask[start + bad_ticks[0] : stop] = False
    frames = (data.seen if config.seen == "seen" else data.clean)[row_mask]
    channels = frame_channels(
        frames, include_commands=config.use_cmd, include_physics=config.physics
    )
    return FillStatistics(channels.mean(0), np.maximum(channels.std(0), 1e-6))


def _shared_fill(fill_name: str, options: BundleOptions) -> HistoryFill | None:
    if options.fill is not None:
        return options.fill
    strategy = FILLS[fill_name]
    if strategy is RandomFill:
        return RandomFill(options.statistics) if fill_name == "user" else None
    if strategy is MeanFill:
        if options.statistics is None:
            raise ValueError("zero_after_norm fill needs a mean from the training episodes")
        return MeanFill(options.statistics.mean)
    return strategy()


def _episode_fill(
    episode_id: int, statistics: FillStatistics | None, shared_fill: HistoryFill | None
) -> HistoryFill:
    if shared_fill is not None:
        return shared_fill
    if statistics is None:
        raise ValueError("random fill needs fill_stats from the training episodes")
    return RandomFill(statistics, seed=int(episode_id))


def _next_targets(
    frames: NDArray, bad_ticks: NDArray[np.bool_], current_mask: NDArray[np.bool_]
) -> tuple[NDArray, NDArray[np.bool_]]:
    next_frames = np.zeros((len(frames), len(NEXT_COLS)))
    next_frames[:-1] = frames[1:, NEXT_COLS]
    has_next = current_mask.copy()
    has_next[-1] = False
    has_next[:-1] &= ~bad_ticks[1:]
    return next_frames, has_next


def _feature_columns(
    config: FeatureConfig, history_config: HistoryConfig
) -> tuple[NDArray, dict[str, NDArray]]:
    columns_by_layer = layer_columns(config.n_ch(), history_config)
    always_include = ("count", "mask")
    layers = [
        name
        for name in ("F1", "F2", "F3") + always_include
        if name in columns_by_layer and (name in config.layers or name in always_include)
    ]
    columns = np.concatenate([columns_by_layer[name] for name in layers])
    remapped_columns = {}
    start = 0
    for name in layers:
        width = len(columns_by_layer[name])
        if width:
            remapped_columns[name] = np.arange(start, start + width)
            start += width
    return columns, remapped_columns


@dataclass(frozen=True)
class _Episode:
    """Views of one episode's arrays and the metadata used by the builders."""

    episode_id: int
    frames: NDArray
    truth: NDArray
    time_s: NDArray
    actions: NDArray
    world: dict[str, Any]
    start_row: int
    source_time_s: NDArray
    source_actions: NDArray
    calibration: PhysicsCalibration

    def channels(self, config: FeatureConfig) -> NDArray:
        return frame_channels(
            self.frames,
            include_commands=config.use_cmd,
            include_physics=config.physics,
            calibration=self.calibration,
        )


def _selected_episodes(
    data: Data, config: FeatureConfig, episode_ids: Collection[int] | None
) -> Iterable[_Episode]:
    frames = data.seen if config.seen == "seen" else data.clean
    for start, stop in episode_slices(data.epi):
        episode_id = int(data.epi[start])
        if episode_ids is not None and episode_id not in episode_ids:
            continue
        yield _Episode(
            episode_id=episode_id,
            frames=frames[start:stop],
            truth=data.truth[start:stop],
            time_s=data.t[start:stop],
            actions=data.sent[start:stop],
            world=world_of(data, episode_id),
            start_row=start,
            source_time_s=data.t,
            source_actions=data.sent,
            calibration=PhysicsCalibration.from_dict(
                data.phys.get(driver_of(data, episode_id), {})
            ),
        )


def _episode_features(
    episode: _Episode,
    config: FeatureConfig,
    guess_names: list[str],
    history_config: HistoryConfig,
    options: BundleOptions,
) -> dict[str, NDArray]:
    assert options.fill is not None
    features_by_tick = history_features(episode.channels(config), history_config, options.fill)
    kept_ticks = np.arange(0, len(episode.frames), config.stride)
    bad_mask = bad_tick_mask(episode.truth)
    if config.drop_after_fall:
        bad_ticks = np.flatnonzero(bad_mask)
        if len(bad_ticks):
            kept_ticks = kept_ticks[kept_ticks < bad_ticks[0]]
    target_values = labels(episode.truth, guess_names, options.modes, episode.time_s, episode.world)
    events, _ = event_tags(episode.truth, episode.time_s)
    next_frames, has_next = _next_targets(
        episode.frames, bad_mask, np.ones(len(episode.frames), bool)
    )
    return {
        "X": features_by_tick[kept_ticks].astype(np.float32),
        "Y": target_values[kept_ticks],
        "nxt": next_frames[kept_ticks],
        "act": episode.actions[kept_ticks],
        "has_nxt": has_next[kept_ticks],
        "epi": np.full(len(kept_ticks), episode.episode_id),
        "t": episode.time_s[kept_ticks],
        "events": events[kept_ticks],
        "tick": kept_ticks,
    }


_DEFAULT_BUNDLE_OPTIONS = BundleOptions()


def features(
    data: Data,
    config: FeatureConfig,
    guess_names: list[str],
    episode_ids: Collection[int] | None = None,
    *,
    options: BundleOptions = _DEFAULT_BUNDLE_OPTIONS,
) -> Bundle:
    """Build sampled history features and aligned training targets."""
    history_config = config.history_config()
    shared_fill = _shared_fill(config.fill, options)
    feature_parts = [
        _episode_features(
            episode,
            config,
            guess_names,
            history_config,
            replace(
                options, fill=_episode_fill(episode.episode_id, options.statistics, shared_fill)
            ),
        )
        for episode in _selected_episodes(data, config, episode_ids)
    ]
    columns, layer_mapping = _feature_columns(config, history_config)
    features_array = np.concatenate([part["X"] for part in feature_parts])
    merged = {
        name: np.concatenate([part[name] for part in feature_parts]).astype(np.float32)
        for name in ("Y", "nxt", "act", "t", "events")
    }
    return Bundle(
        X=features_array[:, columns].astype(np.float32),
        **merged,
        has_nxt=np.concatenate([part["has_nxt"] for part in feature_parts]),
        epi=np.concatenate([part["epi"] for part in feature_parts]),
        guesses=list(guess_names),
        kinds=[targets.HEAD_BY_NAME[name].kind for name in guess_names],
        layer_cols=layer_mapping,
        event_names=list(EVENT_NAMES),
        tick=np.concatenate([part["tick"] for part in feature_parts]).astype(np.int64),
    )

===== FILE deep/data/sequence_bundles.py =====
"""Build per-episode sequence inputs and scoring masks."""

from collections.abc import Collection
from dataclasses import replace
from typing import Any

import numpy as np

from deep.data.bundles import (
    FeatureConfig,
    SequenceOptions,
    _Episode,
    _episode_fill,
    _next_targets,
    _selected_episodes,
    _shared_fill,
    event_tags,
    labels,
)
from deep.data.episodes import Data, bad_tick_mask
from deep.s1.history import HistoryConfig, history_features


def _sequence_inputs(
    episode: _Episode, config: FeatureConfig, options: SequenceOptions
) -> tuple[_Episode, dict[str, Any]]:
    channels = episode.channels(config)
    actions = episode.actions.astype(np.float32)
    bad_mask = bad_tick_mask(episode.truth)
    bad_ticks = np.flatnonzero(bad_mask)
    valid = np.ones(len(episode.frames), bool)
    if config.drop_after_fall and len(bad_ticks):
        # Masked exploding values can still poison the backward pass.
        channels = channels.copy()
        channels[bad_ticks[0] :] = 0.0
        actions = actions.copy()
        actions[bad_ticks[0] :] = 0.0
        valid[bad_ticks[0] :] = False
    if options.score_stride:
        valid &= np.arange(len(episode.frames)) % options.score_stride == 0
    next_frames, has_next = _next_targets(episode.frames, bad_mask, valid)
    return episode, dict(ch=channels, act=actions, valid=valid, nxt=next_frames, has_nxt=has_next)


def _episode_sequence(
    episode: _Episode,
    config: FeatureConfig,
    guess_names: list[str],
    history_config: HistoryConfig,
    options: SequenceOptions,
) -> dict[str, Any]:
    # Derive labels and tags before truncating so the cutoff does not censor
    # events that were recorded after it.
    target_values = labels(episode.truth, guess_names, options.modes, episode.time_s, episode.world)
    events, _ = event_tags(episode.truth, episode.time_s)
    if options.max_ticks:
        limit = options.max_ticks
        # Keep the original upper bound even when a caller supplies a
        # negative limit and the slice drops ticks from the end.
        stop_row = episode.start_row + min(len(episode.frames), limit)
        episode = replace(
            episode,
            frames=episode.frames[:limit],
            truth=episode.truth[:limit],
            time_s=episode.source_time_s[episode.start_row : stop_row],
            actions=episode.source_actions[episode.start_row : stop_row],
        )
        target_values, events = target_values[:limit], events[:limit]
    episode, inputs = _sequence_inputs(episode, config, options)
    channels = inputs["ch"]
    if options.include_history:
        strategy = _episode_fill(episode.episode_id, options.statistics, options.fill)
        history = history_features(channels, history_config, strategy)
    else:
        history = np.zeros((len(channels), 0), np.float32)
    return dict(
        ch=channels.astype(np.float32),
        f12=history.astype(np.float32),
        y=target_values.astype(np.float32),
        nxt=inputs["nxt"].astype(np.float32),
        act=inputs["act"],
        valid=inputs["valid"],
        has_nxt=inputs["has_nxt"],
        epi=episode.episode_id,
        t=episode.time_s,
        events=events.astype(np.float32),
        tick=np.arange(len(episode.frames)),
    )


_DEFAULT_SEQUENCE_OPTIONS = SequenceOptions()


def sequences(
    data: Data,
    config: FeatureConfig,
    guess_names: list[str],
    episode_ids: Collection[int],
    *,
    options: SequenceOptions = _DEFAULT_SEQUENCE_OPTIONS,
) -> list[dict[str, Any]]:
    """Build row-aligned sequence dictionaries for the selected episodes.

    Returns
    -------
    list of dict
        Each episode holds float32 channel, history, label, action and
        next-frame matrices of shape (tick_count, column_count). The
        boolean masks, time in seconds and integer ticks have shape
        (tick_count,). Time keeps the dtype of the collect.
    """
    history_config = replace(
        config.history_config(), fade_times_s=(), include_count=False, include_mask=False
    )
    shared_fill = _shared_fill(config.fill, options) if options.include_history else None
    episode_options = replace(options, fill=shared_fill)
    return [
        _episode_sequence(episode, config, guess_names, history_config, episode_options)
        for episode in _selected_episodes(data, config, episode_ids)
    ]

===== FILE deep/s2/features/__init__.py =====
"""Build causal Stage 2 features from 60-channel evaluator frames.

FeatureConfig controls the groups and column layout. FeatureBuilder and
FeatureStream produce floating feature values and Boolean fill masks.
FeatureNormaliser scales values and zeros filled entries.

>>> from deep.s2.features import FeatureBuilder, FeatureConfig
>>> builder = FeatureBuilder(FeatureConfig(age=True))
>>> values, fill = builder.batch([[0.0] * 60])
"""

from deep.s2.features.array_backend import ArrayBackend
from deep.s2.features.backends import NumpyBackend, TorchBackend
from deep.s2.features.batch import MINIMUM_FEATURE_STD, FeatureBuilder, FeatureNormaliser
from deep.s2.features.calibration import FeatureCalibration
from deep.s2.features.config import FEATURE_GROUPS, FeatureConfig, frame_channel_names
from deep.s2.features.physics import hold_last
from deep.s2.features.streaming import FeatureStream

__all__ = [
    "FEATURE_GROUPS",
    "MINIMUM_FEATURE_STD",
    "ArrayBackend",
    "FeatureBuilder",
    "FeatureCalibration",
    "FeatureConfig",
    "FeatureNormaliser",
    "FeatureStream",
    "NumpyBackend",
    "TorchBackend",
    "frame_channel_names",
    "hold_last",
]

===== FILE deep/s2/features/array_backend.py =====
"""Define the common array API used by the Stage 2 feature kernels."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    import torch

# The shared kernels use tensor arithmetic and broadcasting. NumPy and
# Torch implement those operators with different type overloads.
type FeatureArray = Any
type ArrayInput = ArrayLike | torch.Tensor


class ArrayBackend(Protocol):
    """Define the array operations used by the shared feature kernels."""

    def as_float_array(self, values: ArrayInput) -> FeatureArray:
        """Convert inputs to the backend's floating dtype."""
        ...

    def constant_like(self, values: ArrayInput, reference: FeatureArray) -> FeatureArray:
        """Place constants in the reference dtype and device."""
        ...

    def clip(self, values: FeatureArray, lower: ArrayInput, upper: ArrayInput) -> FeatureArray:
        """Clip values between broadcastable bounds."""
        ...

    def where(
        self, condition: FeatureArray, when_true: ArrayInput, when_false: ArrayInput
    ) -> FeatureArray:
        """Select values according to a broadcastable mask."""
        ...

    def maximum(self, left: FeatureArray, right: ArrayInput) -> FeatureArray:
        """Compare arrays elementwise and keep the larger value."""
        ...

    def sort_channels(self, values: FeatureArray) -> FeatureArray:
        """Sort values along the last axis."""
        ...

    def max_channel(self, values: FeatureArray) -> FeatureArray:
        """Reduce the last axis to its maximum."""
        ...

    def concatenate(self, arrays: Sequence[FeatureArray], axis: int = -1) -> FeatureArray:
        """Join arrays along one existing axis."""
        ...

    def stack(self, arrays: Sequence[FeatureArray], axis: int) -> FeatureArray:
        """Join arrays along a new axis."""
        ...

    def cumulative_sum(self, values: FeatureArray, axis: int) -> FeatureArray:
        """Sum the prefix ending at each entry."""
        ...

    def cumulative_max(self, values: FeatureArray, axis: int) -> FeatureArray:
        """Find the maximum of the prefix ending at each entry."""
        ...

    def gather_last(self, values: FeatureArray, indices: FeatureArray) -> FeatureArray:
        """Gather per-element indices along the last axis."""
        ...

    def take_ticks(self, values: FeatureArray, indices: np.ndarray) -> FeatureArray:
        """Select the same tick indices across all episodes."""
        ...

    def float_range(self, length: int, reference: FeatureArray) -> FeatureArray:
        """Make floating tick indices starting from zero."""
        ...

    def integer_range(self, length: int, reference: FeatureArray) -> FeatureArray:
        """Make integer tick indices starting from zero."""
        ...

    def zeros_like_shape(self, shape: Sequence[int], reference: FeatureArray) -> FeatureArray:
        """Make zeros with the given shape."""
        ...

    def to_float(self, values: FeatureArray) -> FeatureArray:
        """Convert an array to the backend's floating dtype."""
        ...

    def false_like(self, values: FeatureArray) -> FeatureArray:
        """Make an all-false mask with the array's shape."""
        ...

    def to_integer(self, values: FeatureArray) -> FeatureArray:
        """Convert indices to int64."""
        ...

    def exponential_moving_sum(self, values: FeatureArray, decay: float) -> FeatureArray:
        """Apply the zero-start exponential filter along the tick axis."""
        ...

    def square_root(self, values: FeatureArray) -> FeatureArray:
        """Compute the elementwise square root."""
        ...

    def exponential(self, values: FeatureArray) -> FeatureArray:
        """Compute the elementwise exponential."""
        ...

    def natural_log(self, values: FeatureArray) -> FeatureArray:
        """Compute the elementwise natural logarithm."""
        ...

    def log_one_plus(self, values: FeatureArray) -> FeatureArray:
        """Compute the natural logarithm of one plus each value."""
        ...

    def absolute(self, values: FeatureArray) -> FeatureArray:
        """Return the elementwise absolute value."""
        ...

    def is_finite(self, values: FeatureArray) -> FeatureArray:
        """Mark finite entries with a Boolean mask."""
        ...

    def arctan2(self, left: FeatureArray, right: FeatureArray) -> FeatureArray:
        """Return the four-quadrant angle in radians."""
        ...

    def hypotenuse(self, left: FeatureArray, right: FeatureArray) -> FeatureArray:
        """Return the elementwise length of the two components."""
        ...

    def sine(self, angles_rad: FeatureArray) -> FeatureArray:
        """Compute the elementwise sine of angles in radians."""
        ...

    def cosine(self, angles_rad: FeatureArray) -> FeatureArray:
        """Compute the elementwise cosine of angles in radians."""
        ...


def shift_ticks(
    values: FeatureArray, delay_ticks: int, backend: ArrayBackend, *, axis: int = -1
) -> FeatureArray:
    """Delay a tick axis by the specified count and fill the prefix with 0."""
    if delay_ticks == 0:
        return values
    if values.shape[axis] <= delay_ticks:
        return backend.zeros_like_shape(values.shape, values)
    if axis == -1:
        prefix_shape = tuple(values.shape[:-1]) + (delay_ticks,)
        return backend.concatenate(
            [backend.zeros_like_shape(prefix_shape, values), values[..., :-delay_ticks]]
        )
    prefix_shape = tuple(values.shape[:-2]) + (delay_ticks,) + tuple(values.shape[-1:])
    return backend.concatenate(
        [backend.zeros_like_shape(prefix_shape, values), values[..., :-delay_ticks, :]], -2
    )

===== FILE deep/s2/features/backends.py =====
"""Implement the feature array API for NumPy and Torch."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, override

import numpy as np
from scipy.signal import lfilter

from deep.s2.features.array_backend import ArrayBackend, ArrayInput, FeatureArray

if TYPE_CHECKING:
    import torch


class NumpyBackend(ArrayBackend):
    """Build feature arrays with NumPy float64 and boolean masks."""

    @override
    def as_float_array(self, values: ArrayInput) -> FeatureArray:
        return np.asarray(values, dtype=np.float64)

    @override
    def constant_like(self, values: ArrayInput, reference: FeatureArray) -> FeatureArray:
        return np.asarray(values, dtype=np.float64)

    @override
    def clip(self, values: FeatureArray, lower: ArrayInput, upper: ArrayInput) -> FeatureArray:
        return np.minimum(np.maximum(values, lower), upper)

    @override
    def where(
        self, condition: FeatureArray, when_true: ArrayInput, when_false: ArrayInput
    ) -> FeatureArray:
        return np.where(condition, when_true, when_false)

    @override
    def maximum(self, left: FeatureArray, right: ArrayInput) -> FeatureArray:
        return np.maximum(left, right)

    @override
    def sort_channels(self, values: FeatureArray) -> FeatureArray:
        return np.sort(values, axis=-1)

    @override
    def max_channel(self, values: FeatureArray) -> FeatureArray:
        return values.max(-1)

    @override
    def concatenate(self, arrays: Sequence[FeatureArray], axis: int = -1) -> FeatureArray:
        return np.concatenate(arrays, axis)

    @override
    def stack(self, arrays: Sequence[FeatureArray], axis: int) -> FeatureArray:
        return np.stack(arrays, axis)

    @override
    def cumulative_sum(self, values: FeatureArray, axis: int) -> FeatureArray:
        return np.cumsum(values, axis=axis)

    @override
    def cumulative_max(self, values: FeatureArray, axis: int) -> FeatureArray:
        return np.maximum.accumulate(values, axis=axis)

    @override
    def gather_last(self, values: FeatureArray, indices: FeatureArray) -> FeatureArray:
        return np.take_along_axis(values, indices, axis=-1)

    @override
    def take_ticks(self, values: FeatureArray, indices: np.ndarray) -> FeatureArray:
        return np.take(values, indices, axis=-2)

    @override
    def float_range(self, length: int, reference: FeatureArray) -> FeatureArray:
        return np.arange(length, dtype=np.float64)

    @override
    def integer_range(self, length: int, reference: FeatureArray) -> FeatureArray:
        return np.arange(length)

    @override
    def zeros_like_shape(self, shape: Sequence[int], reference: FeatureArray) -> FeatureArray:
        return np.zeros(shape)

    @override
    def to_float(self, values: FeatureArray) -> FeatureArray:
        return values.astype(np.float64)

    @override
    def false_like(self, values: FeatureArray) -> FeatureArray:
        return np.zeros(values.shape, bool)

    @override
    def to_integer(self, values: FeatureArray) -> FeatureArray:
        return values.astype(np.int64)

    @override
    def exponential_moving_sum(self, values: FeatureArray, decay: float) -> FeatureArray:
        return lfilter([1 - decay], [1, -decay], values, axis=-2)

    @override
    def square_root(self, values: FeatureArray) -> FeatureArray:
        return np.sqrt(values)

    @override
    def exponential(self, values: FeatureArray) -> FeatureArray:
        return np.exp(values)

    @override
    def natural_log(self, values: FeatureArray) -> FeatureArray:
        return np.log(values)

    @override
    def log_one_plus(self, values: FeatureArray) -> FeatureArray:
        return np.log1p(values)

    @override
    def absolute(self, values: FeatureArray) -> FeatureArray:
        return np.abs(values)

    @override
    def is_finite(self, values: FeatureArray) -> FeatureArray:
        return np.isfinite(values)

    @override
    def arctan2(self, left: FeatureArray, right: FeatureArray) -> FeatureArray:
        return np.arctan2(left, right)

    @override
    def sine(self, angles_rad: FeatureArray) -> FeatureArray:
        """Compute the elementwise sine of angles in radians."""
        return np.sin(angles_rad)

    @override
    def cosine(self, angles_rad: FeatureArray) -> FeatureArray:
        """Compute the elementwise cosine of angles in radians."""
        return np.cos(angles_rad)

    @override
    def hypotenuse(self, left: FeatureArray, right: FeatureArray) -> FeatureArray:
        return np.hypot(left, right)


class TorchBackend(ArrayBackend):
    """Build feature tensors at a requested floating dtype and device."""

    def __init__(
        self, dtype: "torch.dtype | None" = None, device: "torch.device | str | int | None" = None
    ) -> None:
        # NumPy callers do not need to load Torch.
        import torch  # noqa: PLC0415

        self._torch = torch
        self.dtype = dtype or torch.float64
        self.device = device

    def _as_operand(self, values: ArrayInput, reference: FeatureArray) -> FeatureArray:
        if isinstance(values, self._torch.Tensor):
            return values
        return self._torch.as_tensor(values, dtype=reference.dtype, device=reference.device)

    @override
    def as_float_array(self, values: ArrayInput) -> FeatureArray:
        tensor = (
            values
            if isinstance(values, self._torch.Tensor)
            else self._torch.as_tensor(np.asarray(values))
        )
        return tensor.to(
            dtype=self.dtype, device=self.device if self.device is not None else tensor.device
        )

    @override
    def constant_like(self, values: ArrayInput, reference: FeatureArray) -> FeatureArray:
        return self._torch.as_tensor(
            np.asarray(values, dtype=np.float64), dtype=reference.dtype, device=reference.device
        )

    @override
    def clip(self, values: FeatureArray, lower: ArrayInput, upper: ArrayInput) -> FeatureArray:
        return self._torch.minimum(
            self._torch.maximum(values, self._as_operand(lower, values)),
            self._as_operand(upper, values),
        )

    @override
    def where(
        self, condition: FeatureArray, when_true: ArrayInput, when_false: ArrayInput
    ) -> FeatureArray:
        reference = next(
            (value for value in (when_true, when_false) if isinstance(value, self._torch.Tensor)),
            None,
        )
        dtype = reference.dtype if reference is not None else self.dtype
        return self._torch.where(
            condition,
            self._torch.as_tensor(when_true, dtype=dtype, device=condition.device),
            self._torch.as_tensor(when_false, dtype=dtype, device=condition.device),
        )

    @override
    def maximum(self, left: FeatureArray, right: ArrayInput) -> FeatureArray:
        return self._torch.maximum(left, self._as_operand(right, left))

    @override
    def sort_channels(self, values: FeatureArray) -> FeatureArray:
        return self._torch.sort(values, dim=-1).values

    @override
    def max_channel(self, values: FeatureArray) -> FeatureArray:
        return values.amax(-1)

    @override
    def concatenate(self, arrays: Sequence[FeatureArray], axis: int = -1) -> FeatureArray:
        return self._torch.cat(tuple(arrays), axis)

    @override
    def stack(self, arrays: Sequence[FeatureArray], axis: int) -> FeatureArray:
        return self._torch.stack(tuple(arrays), axis)

    @override
    def cumulative_sum(self, values: FeatureArray, axis: int) -> FeatureArray:
        return values.cumsum(dim=axis)

    @override
    def cumulative_max(self, values: FeatureArray, axis: int) -> FeatureArray:
        return values.cummax(dim=axis).values

    @override
    def gather_last(self, values: FeatureArray, indices: FeatureArray) -> FeatureArray:
        return self._torch.gather(values, -1, indices)

    @override
    def take_ticks(self, values: FeatureArray, indices: np.ndarray) -> FeatureArray:
        return self._torch.index_select(
            values, values.dim() - 2, self._torch.as_tensor(indices, device=values.device)
        )

    @override
    def float_range(self, length: int, reference: FeatureArray) -> FeatureArray:
        return self._torch.arange(length, dtype=reference.dtype, device=reference.device)

    @override
    def integer_range(self, length: int, reference: FeatureArray) -> FeatureArray:
        return self._torch.arange(length, device=reference.device)

    @override
    def zeros_like_shape(self, shape: Sequence[int], reference: FeatureArray) -> FeatureArray:
        return self._torch.zeros(tuple(shape), dtype=reference.dtype, device=reference.device)

    @override
    def to_float(self, values: FeatureArray) -> FeatureArray:
        return values.to(self.dtype)

    @override
    def false_like(self, values: FeatureArray) -> FeatureArray:
        return self._torch.zeros(values.shape, dtype=self._torch.bool, device=values.device)

    @override
    def to_integer(self, values: FeatureArray) -> FeatureArray:
        return values.long()

    @override
    def exponential_moving_sum(self, values: FeatureArray, decay: float) -> FeatureArray:
        running_sum = self._torch.zeros_like(values[..., 0, :])
        rows = []
        for tick_index in range(values.shape[-2]):
            running_sum = decay * running_sum + (1 - decay) * values[..., tick_index, :]
            rows.append(running_sum)
        return self._torch.stack(rows, -2)

    @override
    def square_root(self, values: FeatureArray) -> FeatureArray:
        return self._torch.sqrt(values)

    @override
    def exponential(self, values: FeatureArray) -> FeatureArray:
        return self._torch.exp(values)

    @override
    def natural_log(self, values: FeatureArray) -> FeatureArray:
        return self._torch.log(values)

    @override
    def log_one_plus(self, values: FeatureArray) -> FeatureArray:
        return self._torch.log1p(values)

    @override
    def absolute(self, values: FeatureArray) -> FeatureArray:
        return self._torch.abs(values)

    @override
    def is_finite(self, values: FeatureArray) -> FeatureArray:
        return self._torch.isfinite(values)

    @override
    def arctan2(self, left: FeatureArray, right: FeatureArray) -> FeatureArray:
        return self._torch.atan2(left, right)

    @override
    def sine(self, angles_rad: FeatureArray) -> FeatureArray:
        """Compute the elementwise sine of angles in radians."""
        return self._torch.sin(angles_rad)

    @override
    def cosine(self, angles_rad: FeatureArray) -> FeatureArray:
        """Compute the elementwise cosine of angles in radians."""
        return self._torch.cos(angles_rad)

    @override
    def hypotenuse(self, left: FeatureArray, right: FeatureArray) -> FeatureArray:
        return self._torch.hypot(left, right)

===== FILE deep/s2/features/batch.py =====
"""Build causal feature batches and normalise their real and filled values."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import ArrayLike

from deep.s1.frame_layout import FRAME_PERIOD_S, FRAME_SIZE
from deep.s2.features.array_backend import ArrayBackend, ArrayInput, FeatureArray
from deep.s2.features.backends import NumpyBackend, TorchBackend
from deep.s2.features.calibration import CalibrationInput, FeatureCalibration
from deep.s2.features.config import FeatureConfig
from deep.s2.features.delay_lags import delay_lags
from deep.s2.features.events import event_features
from deep.s2.features.evidence_stores import evidence_stores
from deep.s2.features.kinematics import physics_inputs
from deep.s2.features.physics import FramePhysics, hold_last, hold_last_array
from deep.s2.features.running_means import running_means
from deep.s2.features.thin_filter import thin_filter

if TYPE_CHECKING:
    import torch

MINIMUM_FEATURE_STD = 1e-6


class FeatureBuilder:
    """Build Stage 2 channels for one episode or a rectangular episode batch."""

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
        self._calibration = calibration

    def batch(self, frames: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Build float64 values and Boolean fill from NumPy-compatible frames.

        Input shape is (tick_count, 60) or (episode_count, tick_count, 60).
        Output arrays keep the leading axes and use config.size() channels.
        """
        frames = hold_last(frames)
        calibration = FeatureCalibration.from_saved(self._calibration)
        if frames.ndim == 2 and isinstance(self._calibration, (list, tuple)):
            raise ValueError("one episode takes one phys dict")
        return self._build(frames, calibration, NumpyBackend())

    def batch_torch(
        self,
        frames: ArrayInput,
        *,
        dtype: "torch.dtype | None" = None,
        device: "torch.device | str | int | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Build tensors from frames of shape (..., tick_count, 60).

        Output values use the requested dtype (float64 by default).
        The Boolean fill tensor has the same shape and device.
        """
        backend = TorchBackend(dtype, device)
        held_frames = cast("torch.Tensor", hold_last_array(backend.as_float_array(frames), backend))
        calibration = FeatureCalibration.from_saved(self._calibration)
        if isinstance(self._calibration, (list, tuple)) and (
            held_frames.dim() != 3 or held_frames.shape[0] != len(self._calibration)
        ):
            raise ValueError("a list of phys dicts needs frames (B, T, 60) with B = len(phys)")
        return self._build(held_frames, calibration, backend)

    def _build(
        self, frames: FeatureArray, calibration: FeatureCalibration, backend: ArrayBackend
    ) -> tuple[FeatureArray, FeatureArray]:
        if frames.shape[-1] != FRAME_SIZE:
            raise ValueError(f"frames need {FRAME_SIZE} channels, got {frames.shape}")
        config = self.config
        parts = FramePhysics(config, calibration, backend).frame_parts(frames)
        values, fills = [], []

        def append(channels: FeatureArray, fill: FeatureArray = None) -> None:
            values.append(channels)
            fills.append(backend.false_like(channels) if fill is None else fill)

        if config.phys_plus:
            append(parts.physics)
        if config.run_mean:
            append(running_means(parts, config, backend))
        if config.stores:
            append(evidence_stores(parts, config, backend))
        if config.events:
            append(event_features(parts, config, backend))
        if config.delay_lags:
            append(delay_lags(parts, config, backend))
        if config.thin_filter:
            append(*thin_filter(frames, config, backend))
        if config.age:
            tick_indices = backend.float_range(frames.shape[-2], frames)
            age_s = (tick_indices * FRAME_PERIOD_S)[:, None] + 0 * frames[..., :1]
            append(backend.concatenate([age_s, backend.log_one_plus(age_s)]))
        if config.physics_inputs:
            append(physics_inputs(frames, backend))
        if not values:
            empty = frames[..., :0]
            return empty, backend.false_like(empty)
        return backend.concatenate(values), backend.concatenate(fills)


@dataclass(frozen=True)
class FeatureNormaliser:
    """Store per-channel mean and standard deviation in the feature units.

    Each statistic has shape (channel_count,). Use float64 NumPy
    statistics for NumPy batches or tensors matching a Torch batch.
    """

    mean: FeatureArray
    std: FeatureArray

    @classmethod
    def fit(cls, values: ArrayLike, fill: ArrayLike | None = None) -> "FeatureNormaliser":
        """Fit float64 statistics from real entries of (row_count, channel_count)."""
        values = np.asarray(values, dtype=np.float64)
        if fill is not None:
            values = np.where(fill, np.nan, values)
        with np.errstate(invalid="ignore"):
            mean, std = np.nanmean(values, 0), np.nanstd(values, 0)
        return cls(
            np.nan_to_num(mean),
            np.maximum(np.nan_to_num(std, nan=1.0), MINIMUM_FEATURE_STD),
        )

    def normalise(self, values: FeatureArray, fill: FeatureArray = None) -> FeatureArray:
        """Scale (..., channel_count) values and set masked fill entries to 0."""
        scaled = (values - self.mean) / self.std
        if fill is None:
            return scaled
        if isinstance(scaled, np.ndarray):
            return np.where(fill, 0.0, scaled)
        return scaled.masked_fill(fill, 0.0)

    def to_dict(self) -> dict[str, list[float]]:
        """Serialise channel statistics under the mean and std keys."""
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, values: Mapping[str, ArrayLike]) -> "FeatureNormaliser":
        """Read saved mean and std as float64 vectors."""
        return cls(
            np.asarray(values["mean"], dtype=np.float64),
            np.asarray(values["std"], dtype=np.float64),
        )

===== FILE deep/s2/features/calibration.py =====
"""Read saved driver calibration for Stage 2 frame equations."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from deep.s0.physics import KNEE_EFFORT_NM, WHEEL_COUNT
from deep.s1.physics_channels import PhysicsCalibration

# Collection sidecars may omit the hip and thigh actuator overrides.
LEG_DEFAULTS = {
    "scale_hip": 0.125,
    "scale_thigh": 0.25,
    "effort_hip": 40.0,
    "effort_thigh": 40.0,
    "effort_calf": KNEE_EFFORT_NM,
}

type SavedCalibration = Mapping[str, float] | PhysicsCalibration | None
type CalibrationInput = (
    FeatureCalibration | SavedCalibration | list[SavedCalibration] | tuple[SavedCalibration, ...]
)


@dataclass(frozen=True)
class FeatureCalibration:
    """Float64 leg and wheel constants for one driver or a batch of drivers.

    Gains, action scales and torque limits are in PD controller units.
    The leg arrays have shape (12,) or (episode_count, 12). Wheel
    constants are scalars or arrays of shape (episode_count,).
    """

    leg_kp: np.ndarray
    leg_kd: np.ndarray
    leg_action_scale_rad: np.ndarray
    leg_effort_nm: np.ndarray
    wheel_kd: np.float64 | np.ndarray
    wheel_action_scale_rad_s: np.float64 | np.ndarray
    wheel_radius_m: np.float64 | np.ndarray
    wheel_stall_torque_nm: np.float64 | np.ndarray
    wheel_no_load_speed_rad_s: np.float64 | np.ndarray

    @classmethod
    def from_saved(cls, calibration: CalibrationInput = None) -> "FeatureCalibration":
        """Read sidecar or pack calibration with optional leg overrides."""
        if isinstance(calibration, FeatureCalibration):
            return calibration
        if isinstance(calibration, (list, tuple)):
            members = [cls.from_saved(member) for member in calibration]
            return cls(
                **{
                    name: np.stack([getattr(member, name) for member in members])
                    for name in vars(members[0])
                }
            )
        saved = (
            calibration.to_dict() if isinstance(calibration, PhysicsCalibration) else calibration
        )
        values = {**LEG_DEFAULTS, **(saved or {})}
        # The merge uses only keys that the original sidecars supply.
        physics = PhysicsCalibration.from_dict(
            {key: values[key] for key in PhysicsCalibration().to_dict() if key in values}
        )
        return cls(
            leg_kp=_leg_constants(
                [values.get(f"kp_{part}", physics.knee_kp) for part in ("hip", "thigh", "calf")]
            ),
            leg_kd=_leg_constants(
                [values.get(f"kd_{part}", physics.knee_kd) for part in ("hip", "thigh", "calf")]
            ),
            leg_action_scale_rad=_leg_constants(
                [values["scale_hip"], values["scale_thigh"], physics.knee_action_scale]
            ),
            leg_effort_nm=_leg_constants(
                [values[f"effort_{part}"] for part in ("hip", "thigh", "calf")]
            ),
            wheel_kd=np.float64(physics.wheel_kd),
            wheel_action_scale_rad_s=np.float64(physics.wheel_action_scale),
            wheel_radius_m=np.float64(physics.wheel_radius_m),
            wheel_stall_torque_nm=np.float64(physics.wheel_stall_torque_nm),
            wheel_no_load_speed_rad_s=np.float64(physics.wheel_no_load_speed_rad_s),
        )


def _leg_constants(per_joint: Sequence[float]) -> np.ndarray:
    """Tile one value per leg joint (hip, thigh, calf) over the four legs, shape (12,)."""
    constants = np.empty(3 * WHEEL_COUNT, dtype=np.float64)
    for joint_index, value in enumerate(per_joint):
        constants[joint_index::3] = value
    return constants

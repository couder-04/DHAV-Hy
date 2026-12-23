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

===== FILE deep/data/pack/__init__.py =====
"""Write collect episodes as memory-mapped packs with a sealed test shard.

Inputs are collect folders and a split manifest. PackWriter writes the
arrays and their hashes. PackedView maps selected train and validation sets.

Examples
--------
>>> writer = PackWriter(directories, split_path, pack_path)
>>> manifest = writer.write()
>>> view = open_packed(pack_path, sets=("train",))
"""

from deep.data.pack.format import DERIVED_NAMES, ROWS, SEALED
from deep.data.pack.verify import verify
from deep.data.pack.view import PackedView, open_packed
from deep.data.pack.writer import PackWriter, derived

__all__ = [
    "DERIVED_NAMES",
    "ROWS",
    "SEALED",
    "PackWriter",
    "PackedView",
    "derived",
    "open_packed",
    "verify",
]

===== FILE deep/data/pack/__main__.py =====
"""Pack a grouped episode split."""

from deep.data.pack.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

===== FILE deep/data/pack/cli.py =====
"""Write a pack from the command line."""

import argparse
import json
from pathlib import Path

from deep.data.episodes import file_sha256
from deep.data.pack.writer import PackWriter


def main(argv: list[str] | None = None) -> int:
    """Write the pack and print its manifest summary."""
    parser = argparse.ArgumentParser(
        prog="pack.py",
        description="Pack the split and seal the test episodes in a separate shard.",
    )
    parser.add_argument("--dirs", required=True, help="comma-separated collect folders")
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args(argv)
    directories = [directory for directory in arguments.dirs.split(",") if directory]
    if not directories:
        parser.error("--dirs needs at least one collect folder")
    try:
        arguments.out.mkdir(parents=True)
        manifest = PackWriter(directories, arguments.split, arguments.out).write()
    except (OSError, ValueError) as error:
        parser.exit(1, f"pack: {error}\n")
    path = arguments.out / "manifest.json"
    print(
        json.dumps(
            dict(
                episodes={name: counts["episodes"] for name, counts in manifest["counts"].items()},
                rows=manifest["rows"],
                split_hash=manifest["split_hash"],
                manifest=str(path),
                manifest_sha256=file_sha256(path),
            )
        )
    )
    return 0

===== FILE deep/data/pack/format.py =====
"""Define the persisted pack layout and atomic array and manifest writes."""

import json
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from deep.data import labels
from deep.s2 import targets

PACK_VERSION = "dp-2026-11-25"


SEALED = "test_sealed"


DERIVED_NAMES = ["fall_h05", "fall_h10", "push_recent"]  # push_recent = the relabelled one


N_FRAME, N_ACT = 60, 16


ROWS = {
    "seen": ((N_FRAME,), np.float32),
    "clean": ((N_FRAME,), np.float32),
    "truth": ((len(targets.RECORDED_HEAD_NAMES),), np.float32),
    "act": ((N_ACT,), np.float32),
    "t": ((), np.float32),
    "tick": ((), np.int32),
    "events": ((len(labels.EVENT_NAMES),), np.float32),
    "derived": ((len(DERIVED_NAMES),), np.float32),
}


SETTINGS = (
    "delays_always",
    "actuator",
    "duration",
    "seed",
    "cmd_mode",
    "budget",
)  # collect args the checks need


EPIS = {
    "epi_offsets": np.int64,
    "epi_set": np.int8,
    "epi_driver": np.int16,
    "epi_seed": np.int64,
    "epi_period": np.float64,
}


def write_manifest(path: str | Path, contents: object) -> None:
    """Atomically write the canonical JSON used by packs and checks."""
    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w") as manifest_file:
        json.dump(contents, manifest_file, indent=1, sort_keys=True)
    os.replace(temporary_path, path)


def save_array(path: str | Path, values: NDArray) -> None:
    """Atomically write an array with its supplied dtype and shape."""
    path = Path(path)
    temporary_path = path.with_name(path.stem + ".tmp.npy")
    np.save(temporary_path, values, allow_pickle=False)
    os.replace(temporary_path, path)

===== FILE deep/data/pack/shard.py =====
"""Fill the memory-mapped arrays and finalize one pack shard."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from deep.data.episodes import file_sha256
from deep.data.pack.format import EPIS, ROWS, save_array


@dataclass(frozen=True)
class EpisodePosition:
    """Metadata stored alongside the row arrays for one episode."""

    key: str
    set_code: int
    driver_index: int
    seed: int | None
    period_s: float


class ShardWriter:
    """Write one shard with fixed row and episode counts."""

    def __init__(
        self, directory: Path, row_count: int, episode_count: int, world_column_count: int
    ) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.temporary_paths = {name: directory / f"{name}.tmp.npy" for name in ROWS}
        self.row_arrays = {
            name: np.lib.format.open_memmap(
                self.temporary_paths[name], mode="w+", dtype=dtype, shape=(row_count,) + shape
            )
            for name, (shape, dtype) in ROWS.items()
        }
        self.episode_arrays: dict[str, NDArray] = {
            "world": np.full((episode_count, world_column_count), np.nan)
        }
        for name, dtype in EPIS.items():
            array_count = episode_count + 1 if name == "epi_offsets" else episode_count
            self.episode_arrays[name] = np.zeros(array_count, dtype)
        self.keys: list[str] = []
        self.row_count = 0
        self.episode_count = 0

    def add(self, position: EpisodePosition, world_row: NDArray, rows: dict[str, NDArray]) -> None:
        """Append one episode's world row and tick arrays."""
        stop_row = self.row_count + len(rows["t"])
        for name, values in rows.items():
            self.row_arrays[name][self.row_count : stop_row] = values
        index = self.episode_count
        self.episode_arrays["world"][index] = world_row
        self.episode_arrays["epi_set"][index] = position.set_code
        self.episode_arrays["epi_driver"][index] = position.driver_index
        self.episode_arrays["epi_seed"][index] = -1 if position.seed is None else int(position.seed)
        self.episode_arrays["epi_period"][index] = position.period_s
        self.episode_arrays["epi_offsets"][index + 1] = stop_row
        self.keys.append(position.key)
        self.row_count = stop_row
        self.episode_count += 1

    def close(self, key_name: str, encode_key: Callable[[str], str]) -> dict[str, dict[str, str]]:
        """Commit array files and return their manifest entries."""
        files = {}
        for name in ROWS:
            self.row_arrays.pop(name).flush()
            os.replace(self.temporary_paths[name], self.directory / f"{name}.npy")
            files[name] = f"{name}.npy"
        for name, values in self.episode_arrays.items():
            save_array(self.directory / f"{name}.npy", values)
            files[name] = f"{name}.npy"
        keys = np.array([encode_key(key) for key in self.keys], dtype=np.str_)
        save_array(self.directory / f"{key_name}.npy", keys)
        files[key_name] = f"{key_name}.npy"
        return {
            name: dict(file=filename, sha256=file_sha256(self.directory / filename))
            for name, filename in files.items()
        }

===== FILE deep/data/pack/verify.py =====
"""Verify array files against the saved pack manifest."""

import json
from collections.abc import Collection
from pathlib import Path
from typing import Any, cast

from deep.data.episodes import file_sha256


def verify(
    directory: str | Path,
    manifest: dict[str, Any] | None = None,
    names: Collection[str] | None = None,
) -> bool:
    """Check every selected array file against its saved SHA-256."""
    directory = Path(directory)
    if not manifest:
        with (directory / "manifest.json").open(encoding="utf-8") as manifest_file:
            manifest = cast("dict[str, Any]", json.load(manifest_file))
    mismatches = []
    for name, entry in manifest["files"].items():
        if names is not None and name not in names:
            continue
        digest = file_sha256(directory / entry["file"])
        if digest != entry["sha256"]:
            mismatches.append(f"{entry['file']}: {digest[:12]} != manifest {entry['sha256'][:12]}")
    if mismatches:
        raise ValueError(f"{directory}: files changed since packing: {mismatches}")
    return True

===== FILE deep/data/pack/view.py =====
"""Read selected non-sealed sets through memory-mapped pack arrays."""

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data.episodes import Data
from deep.data.pack.format import ROWS
from deep.data.pack.verify import verify
from deep.data.split.builder import SETS

EPISODE_ARRAYS = ("seen", "clean", "truth", "act", "t", "tick", "events", "derived")


class PackedView:
    """Read chosen episode sets in pack order."""

    def __init__(
        self,
        directory: str | Path,
        manifest: dict[str, Any],
        sets: Sequence[str],
        arrays: dict[str, NDArray],
    ) -> None:
        self.directory = Path(directory)
        self.manifest = manifest
        self.sets = tuple(sets)
        self.arrays = arrays
        self.offsets = arrays["epi_offsets"]
        self.keys = [str(key) for key in arrays["epi_key"]]
        set_codes = [SETS.index(set_name) for set_name in self.sets]
        self.episode_indices = np.flatnonzero(np.isin(arrays["epi_set"], set_codes))
        self.world_names: list[str] = manifest["world_names"]
        self.driver_names: list[str] = manifest["driver_names"]

    def __len__(self) -> int:
        """Return the number of selected episodes."""
        return len(self.episode_indices)

    @property
    def row_count(self) -> int:
        """Count the rows of selected episodes."""
        selected = self.episode_indices
        return int((self.offsets[selected + 1] - self.offsets[selected]).sum())

    def folder(self, episode_index: int | np.integer) -> str:
        """Find the collect folder name stored in an episode key."""
        return self.keys[episode_index].rsplit("/", 2)[0]

    def set_of(self, episode_index: int | np.integer) -> str:
        """Return the split set for a packed episode index."""
        return SETS[int(self.arrays["epi_set"][episode_index])]

    def world(self, episode_index: int | np.integer) -> dict[str, np.float64]:
        """Return the episode's physical parameters in world-table order."""
        return dict(zip(self.world_names, self.arrays["world"][episode_index], strict=False))

    def driver(self, episode_index: int | np.integer) -> str:
        """Return the episode's driver name."""
        return self.driver_names[int(self.arrays["epi_driver"][episode_index])]

    def episode(
        self, episode_index: int | np.integer, names: Sequence[str] = EPISODE_ARRAYS
    ) -> dict[str, Any]:
        """Read an episode's metadata and memory-mapped row slices.

        Returns
        -------
        dict
            Requested arrays of shape (tick_count, ...) in pack dtype and
            units, plus split, driver, world, period in seconds and the
            half-open packed row range.
        """
        start_row = int(self.offsets[episode_index])
        stop_row = int(self.offsets[episode_index + 1])
        result: dict[str, Any] = {name: self.arrays[name][start_row:stop_row] for name in names}
        result.update(
            e=int(episode_index),
            key=self.keys[episode_index],
            set=self.set_of(episode_index),
            driver=self.driver(episode_index),
            world=self.world(episode_index),
            seed=int(self.arrays["epi_seed"][episode_index]),
            period=float(self.arrays["epi_period"][episode_index]),
            rows=(start_row, stop_row),
        )
        return result

    def episodes(self, names: Sequence[str] = EPISODE_ARRAYS) -> Iterator[dict[str, Any]]:
        """Yield episode records for the selected sets in pack order."""
        for episode_index in self.episode_indices:
            yield self.episode(episode_index, names)

    def row_mask(self) -> NDArray[np.bool_]:
        """Mark selected rows in a boolean array of shape (packed_row_count,)."""
        mask = np.zeros(int(self.offsets[-1]), bool)
        for episode_index in self.episode_indices:
            mask[self.offsets[episode_index] : self.offsets[episode_index + 1]] = True
        return mask

    def rows(self, name: str) -> NDArray:
        """Copy the selected rows of an array in its stored dtype and shape."""
        array = self.arrays[name]
        parts = [
            array[self.offsets[index] : self.offsets[index + 1]] for index in self.episode_indices
        ]
        return np.concatenate(parts) if parts else np.zeros((0,) + array.shape[1:], array.dtype)

    def row_episode(self) -> NDArray[np.intp]:
        """Return one integer packed episode index per selected row."""
        selected = self.episode_indices
        tick_counts = self.offsets[selected + 1] - self.offsets[selected]
        return np.repeat(selected, tick_counts)

    def to_data(self) -> Data:
        """Copy the selected rows into a Data record for feature builders."""
        driver_indices = {name: index for index, name in enumerate(self.driver_names)}
        calibration = {driver_indices[name]: value for name, value in self.manifest["phys"].items()}
        return Data(
            seen=self.rows("seen"),
            clean=self.rows("clean"),
            sent=self.rows("act"),
            truth=self.rows("truth"),
            t=self.rows("t"),
            epi=self.row_episode(),
            worlds=np.asarray(self.arrays["world"][self.episode_indices]),
            world_names=list(self.world_names),
            world_epi=self.episode_indices.copy(),
            phys=calibration,
            digest=self.manifest["files"]["seen"]["sha256"][:16],
        )


def open_packed(
    directory: str | Path, sets: str | Sequence[str] = SETS, *, verify_hashes: bool = True
) -> PackedView:
    """Open and optionally verify the main shard for the requested sets."""
    requested = (sets,) if isinstance(sets, str) else tuple(sets)
    unknown = [set_name for set_name in requested if set_name not in SETS]
    if unknown:
        raise ValueError(f"open_packed opens only {SETS}; asked for {unknown} (test stays sealed)")
    directory = Path(directory)
    with (directory / "manifest.json").open(encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    if manifest.get("shard") != "main":
        raise ValueError(f"{directory} is not a main pack shard ({manifest.get('shard')})")
    if verify_hashes:
        verify(directory, manifest)
    arrays = {
        name: np.load(
            directory / entry["file"], mmap_mode="r" if name in ROWS else None, allow_pickle=False
        )
        for name, entry in manifest["files"].items()
    }
    return PackedView(directory, manifest, requested, arrays)

===== FILE deep/data/pack/writer.py =====
"""Write episode arrays and manifests for the regular and sealed pack shards."""

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data import episodes, labels, split
from deep.data.pack.format import DERIVED_NAMES, PACK_VERSION, SEALED, SETTINGS, write_manifest
from deep.data.pack.shard import EpisodePosition, ShardWriter
from deep.data.pack.verify import verify
from deep.s0.parameters import WORLD_PARAMETER_NAMES
from deep.s2 import targets


@dataclass(frozen=True)
class _Source:
    """Collect material identified by the split's folder name."""

    directory: str | Path
    name: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class _ShardSizes:
    """Episode and row counts established before opening memory maps."""

    sizes: dict[str, list[int]]
    counts: dict[str, dict[str, int]]
    heldout_driver: str


def derived(truth: NDArray, time_s: NDArray, world: Mapping[str, Any]) -> NDArray:
    """Return derived labels of shape (tick_count, 3) in float64."""
    return labels.labels(truth, DERIVED_NAMES, time_s=time_s, world=world)


def _sources(directories: Sequence[str | Path], partition: dict[str, Any]) -> list[_Source]:
    names = split.folder_names(directories)
    sources = []
    folders = partition["folders"]
    for directory, name in sorted(zip(directories, names, strict=False), key=lambda pair: pair[1]):
        if name not in folders:
            raise ValueError(
                f"{directory} (key name {name}) is not in the split; "
                f"split folders: {sorted(folders)}"
            )
        fingerprint = split.fingerprint(directory)
        if fingerprint != folders[name]["fingerprint"]:
            raise ValueError(
                f"{directory}: collect.json / worlds.npz differ from the split's "
                f"(fingerprint {fingerprint[:12]})"
            )
        sources.append(_Source(directory, name, split.folder_meta(directory)))
    missing = sorted(set(folders) - {source.name for source in sources})
    if missing:
        raise ValueError(f"split folders not given: {missing}")
    return sources


def _sizes(sources: Sequence[_Source], partition: dict[str, Any]) -> _ShardSizes:
    sizes = {"main": [0, 0], "test": [0, 0]}
    counts = {name: dict(episodes=0, rows=0) for name in (*split.SETS, "test", "excluded")}
    for source in sources:
        for episode in split.iter_episodes(
            source.directory, source.name, arrays=(), fm=source.metadata
        ):
            set_name = split.set_of(partition, episode["key"])
            if set_name is None:
                raise ValueError(
                    f"{episode['key']} is in no set of the split (data changed after the split?)"
                )
            row_count = len(episode["t"])
            counts[set_name]["episodes"] += 1
            counts[set_name]["rows"] += row_count
            if set_name != "excluded":
                shard_size = sizes["test" if set_name == "test" else "main"]
                shard_size[0] += row_count
                shard_size[1] += 1
    expected = {name: len(keys) for name, keys in partition["sets"].items()}
    measured = {name: counts[name]["episodes"] for name in split.SETS}
    test_count = counts["test"]["episodes"]
    if expected != measured or test_count != partition["test"]["n"]:
        raise ValueError(
            f"episodes per set differ from the split: {measured} + test {test_count} vs "
            f"{expected} + test {partition['test']['n']}"
        )
    return _ShardSizes(sizes, counts, partition["heldout_driver"])


def _driver_names(sources: Sequence[_Source]) -> list[str]:
    names = set()
    for source in sources:
        metadata = source.metadata
        driver_column = metadata["world_names"].index("driver")
        names.update(metadata["drivers"])
        names.update(
            split.driver_name(metadata, int(index))
            for index in np.unique(metadata["worlds"][:, driver_column])
        )
    return sorted(names)


def _world_columns(sources: Sequence[_Source]) -> list[str]:
    extra_columns = sorted(
        {name for source in sources for name in source.metadata["world_names"]}
        - set(WORLD_PARAMETER_NAMES)
    )
    return [*WORLD_PARAMETER_NAMES, *extra_columns, "driver_local"]


def _push_counts(sources: Sequence[_Source]) -> dict[str, int]:
    worlds = []
    for source in sources:
        metadata = source.metadata
        values, names = metadata["worlds"], metadata["world_names"]
        worlds.append(
            np.stack(
                [
                    values[:, names.index(name)] if name in names else np.full(len(values), np.nan)
                    for name in WORLD_PARAMETER_NAMES
                ],
                axis=1,
            )
        )
    table = np.concatenate(worlds) if worlds else np.zeros((0, 0))
    names = list(WORLD_PARAMETER_NAMES)
    push_count = table[:, names.index("push_count")] if len(table) else np.zeros(0)
    push_strength = table[:, names.index("push_dv")] if len(table) else np.zeros(0)
    start_kind = table[:, names.index("start")] if len(table) else np.zeros(0)
    return dict(
        worlds=int(len(table)),
        push_count_gt0=int((push_count > 0).sum()),
        push_count_gt0_dv_gt0=int(((push_count > 0) & (push_strength > 0)).sum()),
        kicked_start=int((start_kind == 3).sum()),
    )


def _append_episode(
    writer: ShardWriter,
    episode: dict[str, Any],
    position: EpisodePosition,
    world_columns: Sequence[str],
) -> None:
    truth, time_s = episode["truth"], episode["t"]
    event_values, _ = labels.event_tags(truth, time_s)
    rows = dict(
        seen=episode["seen"],
        clean=episode["clean"],
        truth=truth,
        act=episode["sent"],
        t=time_s,
        tick=np.arange(len(time_s)),
        events=event_values,
        derived=derived(truth, time_s, episode["world"]),
    )
    # Index the stored row by its declared names, as the old packer did: a worlds.npz row
    # shorter than its names raises IndexError here instead of being padded with NaN.
    column_by_name = {name: index for index, name in enumerate(episode["world_names"])}
    stored_row = episode["world_row"]
    world_row = np.array(
        [
            stored_row[column_by_name[name]] if name in column_by_name else np.nan
            for name in world_columns
        ]
    )
    world_row[world_columns.index("driver")] = position.driver_index
    world_row[world_columns.index("driver_local")] = episode["driver_idx"]
    writer.add(position, world_row, rows)


@dataclass(frozen=True)
class _PackLayout:
    """Driver and world column order shared by the main and sealed shards."""

    world_columns: list[str]
    driver_names: list[str]


def _fill_shards(
    shards: Mapping[str, ShardWriter],
    sources: Sequence[_Source],
    partition: dict[str, Any],
    layout: _PackLayout,
) -> dict[str, Any]:
    driver_indices = {name: index for index, name in enumerate(layout.driver_names)}
    set_codes = {name: index for index, name in enumerate(split.SETS)}
    physics = {}
    for source in sources:
        for episode in split.iter_episodes(source.directory, source.name, fm=source.metadata):
            set_name = split.set_of(partition, episode["key"])
            if set_name == "excluded":
                continue
            for index, calibration in enumerate(episode["phys"]):
                name = split.driver_name(source.metadata, index)
                if name in physics and physics[name] != calibration:
                    raise ValueError(
                        f"{episode['key']}: physics constants of driver {name} "
                        "differ from an earlier part"
                    )
                physics[name] = calibration
            if set_name is None:
                raise KeyError(set_name)
            is_test = set_name == "test"
            position = EpisodePosition(
                key=episode["key"],
                set_code=-1 if is_test else set_codes[set_name],
                driver_index=driver_indices[episode["driver"]],
                seed=episode["seed"],
                period_s=float(episode["info"].get("period_s", np.nan)),
            )
            _append_episode(
                shards["test" if is_test else "main"], episode, position, layout.world_columns
            )
    return physics


def _common_manifest(
    sources: Sequence[_Source],
    partition: dict[str, Any],
    layout: _PackLayout,
    physics: dict[str, Any],
) -> dict[str, Any]:
    return dict(
        pack_version=PACK_VERSION,
        loader_version=episodes.LOADER_VERSION,
        split_hash=partition["split_hash"],
        split_version=partition["version"],
        truth_names=list(targets.RECORDED_HEAD_NAMES),
        event_names=list(labels.EVENT_NAMES),
        derived_names=list(DERIVED_NAMES),
        world_names=layout.world_columns,
        driver_names=layout.driver_names,
        phys={name: physics[name] for name in sorted(physics)},
        folders={
            source.name: partition["folders"][source.name]["fingerprint"] for source in sources
        },
        folder_settings={
            source.name: {name: source.metadata["args"].get(name) for name in SETTINGS}
            for source in sources
        },
    )


class PackWriter:
    """Build an episode pack from collect folders and a grouped split."""

    def __init__(
        self,
        directories: Sequence[str | Path],
        split_path: str | Path,
        output_directory: str | Path,
        *,
        sealed_directory: str | Path | None = None,
    ) -> None:
        self.directories = directories
        self.split_path = split_path
        self.output_directory = Path(output_directory)
        self.sealed_directory = (
            Path(sealed_directory) if sealed_directory else self.output_directory / SEALED
        )

    def _existing(self, path: Path) -> dict[str, Any]:
        with path.open(encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
        partition = split.load_split(self.split_path)
        if (
            manifest.get("split_hash") != partition["split_hash"]
            or manifest.get("loader_version") != episodes.LOADER_VERSION
        ):
            raise ValueError(
                f"{self.output_directory} holds a pack of another split or loader version: "
                "not overwritten"
            )
        verify(self.output_directory, manifest)
        return manifest

    def write(self) -> dict[str, Any]:
        """Write both shards, or verify and return an existing complete pack."""
        manifest_path = self.output_directory / "manifest.json"
        if manifest_path.exists():
            return self._existing(manifest_path)
        partition = split.load_split(self.split_path)
        sources = _sources(self.directories, partition)
        layout = _PackLayout(_world_columns(sources), _driver_names(sources))
        sizing = _sizes(sources, partition)
        shards = {}
        for name, directory in (("main", self.output_directory), ("test", self.sealed_directory)):
            row_count, episode_count = sizing.sizes[name]
            shards[name] = ShardWriter(
                directory, row_count, episode_count, len(layout.world_columns)
            )
        physics = _fill_shards(shards, sources, partition, layout)
        for name, writer in shards.items():
            if [writer.row_count, writer.episode_count] != sizing.sizes[name]:
                raise RuntimeError(
                    f"{name}: pass 2 wrote {writer.row_count} rows / "
                    f"{writer.episode_count} episodes, "
                    f"pass 1 counted {sizing.sizes[name]}"
                )
        common = _common_manifest(sources, partition, layout, physics)
        return self._finalize(shards, common, sizing, _push_counts(sources))

    def _finalize(
        self,
        shards: Mapping[str, ShardWriter],
        common: dict[str, Any],
        sizing: _ShardSizes,
        push_counts: dict[str, int],
    ) -> dict[str, Any]:
        sealed_path = self.sealed_directory / "manifest.json"
        sealed = dict(
            common,
            shard="test_sealed",
            files=shards["test"].close("epi_key_sha256", split.key_hash),
            rows=sizing.sizes["test"][0],
            episodes=sizing.sizes["test"][1],
            note="sealed: job 1 never opens this folder; keys are SHA-256 of the split keys",
        )
        write_manifest(sealed_path, sealed)
        manifest = dict(
            common,
            shard="main",
            files=shards["main"].close("epi_key", str),
            rows=sizing.sizes["main"][0],
            episodes=sizing.sizes["main"][1],
            sets=list(split.SETS),
            counts=sizing.counts,
            heldout_driver=sizing.heldout_driver,
            push_counts_all_worlds=push_counts,
            sealed=dict(
                dir=os.path.relpath(self.sealed_directory, self.output_directory),
                manifest_sha256=episodes.file_sha256(sealed_path),
            ),
        )
        write_manifest(self.output_directory / "manifest.json", manifest)
        return manifest

===== FILE deep/data/split/__init__.py =====
"""Group collect folders into a reproducible split with sealed test keys.

Inputs are collect directories and a driver-to-gait map. Outputs are a
split manifest and in-memory set indices. The public API uses functions.

Examples
--------
>>> manifest = make_split(directories, path, gait_family=driver_families)
>>> partition = load_split(path)
>>> set_name = set_of(partition, episode_key)
"""

from deep.data.split.builder import (
    SETS,
    SplitOptions,
    build,
    check_split,
    load_split,
    make_split,
    set_of,
)
from deep.data.split.groups import split_episode_ids
from deep.data.split.keys import (
    driver_name,
    fingerprint,
    folder_meta,
    folder_names,
    iter_episodes,
    key_hash,
    map_truth,
    parts,
    scan,
    truth_cols,
)

__all__ = [
    "SETS",
    "SplitOptions",
    "build",
    "check_split",
    "driver_name",
    "fingerprint",
    "folder_meta",
    "folder_names",
    "iter_episodes",
    "key_hash",
    "load_split",
    "make_split",
    "map_truth",
    "parts",
    "scan",
    "set_of",
    "split_episode_ids",
    "truth_cols",
]

===== FILE deep/data/split/__main__.py =====
"""Build a grouped episode split."""

from deep.data.split.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

===== FILE deep/data/split/builder.py =====
"""Build, persist, and validate grouped episode splits."""

import json
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deep.data.split.groups import (
    SPLIT_VERSION,
    GroupPlacement,
    place_groups,
    world_groups,
)
from deep.data.split.heldout import HELDOUT_RULE, heldout_driver
from deep.data.split.keys import key_hash, scan, sha

FRAC = (0.64, 0.16, 0.20)
SETS = ("train", "val_fit", "val_score", "val_heldout")


@dataclass(frozen=True, kw_only=True)
class SplitOptions:
    """Seed, set fractions and optional held-out driver for a split."""

    seed: int = 0
    frac: Sequence[float] = FRAC
    heldout: str | None = None


def _canonical_json(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _driver_counts(records: Sequence[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    statistics: dict[str, tuple[int, int]] = {}
    for record in records:
        name = record["driver"]
        episode_count, falls = statistics.get(name, (0, 0))
        statistics[name] = (episode_count + 1, falls + int(record["fell"]))
    return statistics


def _allocate_sets(
    records_by_group: dict[str, list[dict[str, Any]]], heldout: str, options: SplitOptions
) -> tuple[dict[str, list[str]], list[str], dict[str, str]]:
    sets: dict[str, list[str]] = {name: [] for name in SETS}
    excluded, test_keys = {}, []
    remaining = {
        group: len(records)
        for group, records in records_by_group.items()
        if all(record["driver"] != heldout for record in records)
    }
    for group, records in records_by_group.items():
        if group in remaining:
            continue
        for record in records:
            if record["driver"] == heldout:
                sets["val_heldout"].append(record["key"])
            else:
                excluded[record["key"]] = f"shares world group {group} with the held-out driver"
    assigned = place_groups(
        sorted(remaining),
        remaining,
        GroupPlacement(options.frac, ("train", "val", "test"), options.seed, "sets"),
    )
    validation_groups = sorted(group for group, name in assigned.items() if name == "val")
    validation_sets = place_groups(
        validation_groups,
        remaining,
        GroupPlacement((0.5, 0.5), ("val_fit", "val_score"), options.seed, "half"),
    )
    for group, assigned_name in assigned.items():
        set_name = validation_sets.get(group, assigned_name)
        destination = test_keys if set_name == "test" else sets[set_name]
        destination.extend(record["key"] for record in records_by_group[group])
    return sets, test_keys, excluded


_DEFAULT_SPLIT_OPTIONS = SplitOptions()


def build(
    records: Sequence[dict[str, Any]],
    folders: dict[str, Any],
    gait_family: Mapping[str, str],
    *,
    options: SplitOptions = _DEFAULT_SPLIT_OPTIONS,
) -> dict[str, Any]:
    """Build a reproducible split manifest from collect scan results."""
    groups = world_groups(records)
    statistics = _driver_counts(records)
    rule_choice = heldout_driver(statistics, gait_family)
    heldout = options.heldout or rule_choice
    if heldout not in statistics:
        raise ValueError(f"held-out driver {heldout} has no episodes")
    families = {gait_family[name] for name in statistics}
    remaining_families = {gait_family[name] for name in statistics if name != heldout}
    if remaining_families != families:
        raise ValueError(
            f"holding out {heldout} removes gait family {gait_family[heldout]} from train"
        )
    records_by_group: dict[str, list[dict[str, Any]]] = {}
    for record, group in zip(records, groups, strict=False):
        records_by_group.setdefault(group, []).append(record)
    sets, test_keys, excluded = _allocate_sets(records_by_group, heldout, options)
    visible = {key for keys in sets.values() for key in keys} | excluded.keys()
    manifest = dict(
        version=SPLIT_VERSION,
        seed=int(options.seed),
        frac=list(options.frac),
        key_format="<folder>/<part>/<idx>: folder = shortest unique path suffix, "
        "part = part file stem, idx = episode number in its folder",
        folders=folders,
        gait_family=dict(sorted(gait_family.items())),
        drivers={
            name: dict(
                family=gait_family[name],
                episodes=count,
                falls=falls,
                fall_rate=falls / max(count, 1),
            )
            for name, (count, falls) in sorted(statistics.items())
        },
        heldout_driver=heldout,
        heldout_rule=HELDOUT_RULE,
        heldout_rule_pick=rule_choice,
        sets={name: sorted(keys) for name, keys in sets.items()},
        excluded=dict(sorted(excluded.items())),
        test=dict(n=len(test_keys), sha256=sorted(key_hash(key) for key in test_keys)),
        world_group={
            record["key"]: group
            for record, group in zip(records, groups, strict=False)
            if record["key"] in visible
        },
        world_seed={
            record["key"]: record["seed"] for record in records if record["key"] in visible
        },
        counts={
            **{name: len(keys) for name, keys in sets.items()},
            "test": len(test_keys),
            "excluded": len(excluded),
            "total": len(records),
        },
    )
    manifest["split_hash"] = sha(_canonical_json(manifest))
    return manifest


def _gait_map(gait_family: Mapping[str, str] | str | Path | None) -> dict[str, str]:
    if gait_family is None:
        raise ValueError(
            "make_split needs gait_family {driver name: family}: the family map is the user's"
        )
    if isinstance(gait_family, (str, Path)):
        with Path(gait_family).open(encoding="utf-8") as family_file:
            stored_family = json.load(family_file)
    else:
        stored_family = gait_family
    return {str(name): str(family) for name, family in stored_family.items()}


def make_split(
    directories: Sequence[str | Path],
    output_path: str | Path,
    *,
    gait_family: Mapping[str, str] | str | Path | None = None,
    options: SplitOptions = _DEFAULT_SPLIT_OPTIONS,
) -> dict[str, Any]:
    """Scan collect folders, atomically write split.json and return it."""
    manifest, _ = _make_split(directories, output_path, gait_family, options)
    return manifest


def _make_split(
    directories: Sequence[str | Path],
    output_path: str | Path,
    gait_family: Mapping[str, str] | str | Path | None,
    options: SplitOptions,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    family_map = _gait_map(gait_family)
    records, folders = scan(directories)
    manifest = build(records, folders, family_map, options=options)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(manifest, output_file, indent=1, sort_keys=True)
    os.replace(temporary_path, output_path)
    return manifest, records


def load_split(path: str | Path) -> dict[str, Any]:
    """Verify a split manifest and add indices for set membership."""
    with Path(path).open(encoding="utf-8") as split_file:
        manifest = json.load(split_file)
    digest = manifest.pop("split_hash", None)
    if digest != sha(_canonical_json(manifest)):
        raise ValueError(f"{path}: split_hash does not match the content (edited by hand?)")
    manifest["split_hash"] = digest
    manifest["set_of"] = {key: name for name, keys in manifest["sets"].items() for key in keys}
    manifest["test_hashes"] = set(manifest["test"]["sha256"])
    return manifest


def set_of(manifest: dict[str, Any], episode_key: str) -> str | None:
    """Find the set of a key, including excluded and sealed episodes."""
    if episode_key in manifest["set_of"]:
        return manifest["set_of"][episode_key]
    if key_hash(episode_key) in manifest["test_hashes"]:
        return "test"
    return "excluded" if episode_key in manifest["excluded"] else None


def _check_placement(
    manifest: dict[str, Any], records: Sequence[dict[str, Any]]
) -> tuple[dict[str, str], list[str]]:
    problems, placement, sets_by_group = [], {}, {}
    for record, group in zip(records, world_groups(records), strict=False):
        key = record["key"]
        set_name = set_of(manifest, key)
        if set_name is None:
            problems.append(f"{key}: in no set")
            continue
        placement[key] = set_name
        if set_name != "excluded":
            sets_by_group.setdefault(group, set()).add(set_name)
        is_heldout = record["driver"] == manifest["heldout_driver"]
        if is_heldout and set_name != "val_heldout":
            problems.append(f"{key}: held-out driver episode in {set_name}")
        if set_name == "val_heldout" and not is_heldout:
            problems.append(f"{key}: other driver in val_heldout")
    for group, sets in sets_by_group.items():
        if len(sets) > 1:
            problems.append(f"world group {group} crosses sets {sorted(sets)}")
    return placement, problems


def check_split(manifest: dict[str, Any], records: Sequence[dict[str, Any]]) -> list[str]:
    """Check exclusive membership, world groups, held-out driver and gait coverage."""
    placement, problems = _check_placement(manifest, records)
    counts = Counter(key for keys in manifest["sets"].values() for key in keys)
    problems.extend(f"{key}: in {count} sets" for key, count in counts.items() if count > 1)
    problems.extend(
        f"{key}: in a set and in test" for key in counts if key_hash(key) in manifest["test_hashes"]
    )
    if len(placement) != len(records):
        problems.append(f"{len(records) - len(placement)} episodes not placed")
    family = manifest["gait_family"]
    train_families = {
        family[record["driver"]] for record in records if placement.get(record["key"]) == "train"
    }
    if train_families != {family[name] for name in manifest["drivers"]}:
        problems.append(f"gait families in train {sorted(train_families)}, not all")
    return problems

===== FILE deep/data/split/cli.py =====
"""Build a grouped split from the command line."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from deep.data.split.builder import SplitOptions, _make_split


def main(argv: list[str] | None = None) -> int:
    """Build the split and print its manifest summary."""
    parser = argparse.ArgumentParser(
        prog="split.py",
        description="Build split.json from raw collect folders.",
        epilog="GAIT_FAMILY must point to the driver-to-family JSON map.",
    )
    parser.add_argument("--dirs", required=True, help="comma-separated collect folders")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=0, type=int)
    arguments = parser.parse_args(argv)
    directories = [directory for directory in arguments.dirs.split(",") if directory]
    if not directories:
        parser.error("--dirs needs at least one collect folder")
    gait_family = os.environ.get("GAIT_FAMILY")
    if not gait_family:
        parser.error("set GAIT_FAMILY to the driver-to-family JSON map")
    if os.path.lexists(arguments.out):
        parser.exit(1, f"output already exists: {arguments.out}\n")
    try:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".split-", dir=arguments.out.parent) as temporary_directory:
            path = Path(temporary_directory) / "split.json"
            partition, records = _make_split(
                directories, path, gait_family, SplitOptions(seed=arguments.seed)
            )
            os.link(path, arguments.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"split: {error}\n")
    print(
        json.dumps(
            dict(
                episodes=partition["counts"],
                rows=sum(record["steps"] for record in records),
                split_hash=partition["split_hash"],
                out=str(arguments.out),
            )
        )
    )
    return 0

===== FILE deep/data/split/groups.py =====
"""Group episodes by world identity and assign groups by hash."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from deep.data.split.keys import sha

SPLIT_VERSION = "sp-2026-11-25"


def world_groups(records: Sequence[dict[str, Any]]) -> list[str]:
    """Group episodes transitively by equal world seeds or parameter rows."""
    parents = list(range(len(records)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    first_by_tag = {}
    for index, record in enumerate(records):
        tags = [("world", record["world"])]
        if record["seed"] is not None:
            tags.insert(0, ("seed", int(record["seed"])))
        for tag in tags:
            previous_index = first_by_tag.setdefault(tag, index)
            current_root, previous_root = root(index), root(previous_index)
            if current_root != previous_root:
                parents[current_root] = previous_root
    keys_by_root: dict[int, list[str]] = {}
    for index, record in enumerate(records):
        keys_by_root.setdefault(root(index), []).append(record["key"])
    group_by_key = {}
    for keys in keys_by_root.values():
        # The hash keeps the group stable without exposing a sealed key.
        group = sha("group:" + min(keys))[:16]
        group_by_key.update(dict.fromkeys(keys, group))
    return [group_by_key[record["key"]] for record in records]


@dataclass(frozen=True)
class GroupPlacement:
    """Cumulative set fractions and deterministic hash inputs."""

    fractions: Sequence[float]
    sets: Sequence[str]
    seed: int
    salt: str


def place_groups(
    group_ids: Sequence[str], sizes: Mapping[str, int], placement: GroupPlacement
) -> dict[str, str]:
    """Assign world groups by the cumulative episode count in hash order."""
    order = sorted(
        group_ids,
        key=lambda group: sha(f"{SPLIT_VERSION}:{placement.seed}:{placement.salt}:{group}"),
    )
    edges = np.cumsum(placement.fractions) * sum(sizes[group] for group in group_ids)
    assigned, episode_count = {}, 0
    for group in order:
        index = int(np.searchsorted(edges, episode_count, side="right"))
        assigned[group] = placement.sets[min(index, len(placement.sets) - 1)]
        episode_count += sizes[group]
    return assigned


def split_episode_ids(
    episode_ids: ArrayLike, seed: int = 0, frac: Sequence[float] = (0.64, 0.16, 0.20)
) -> dict[str, set[int]]:
    """Shuffle individual episode IDs into the Phase 1 sets."""
    unique_ids = np.unique(episode_ids)
    generator = np.random.default_rng(seed)
    generator.shuffle(unique_ids)
    validation_start = int(frac[0] * len(unique_ids))
    test_start = int((frac[0] + frac[1]) * len(unique_ids))
    return {
        "train": set(unique_ids[:validation_start].tolist()),
        "val": set(unique_ids[validation_start:test_start].tolist()),
        "test": set(unique_ids[test_start:].tolist()),
    }

===== FILE deep/data/split/heldout.py =====
"""Select the held-out driver using the recorded fall rates."""

from collections import Counter
from collections.abc import Mapping

# This description is part of the persisted split hash.
HELDOUT_RULE = (
    "among drivers whose gait family has >= 2 drivers: the median fall rate (sort by fall rate, "
    "then name; index (n - 1) // 2); fall = the first bad step is a fall flag (dataset.first_bad)"
)


def heldout_driver(
    statistics: Mapping[str, tuple[int, int]], family_by_driver: Mapping[str, str]
) -> str:
    """Select the lower median fall rate among drivers in represented families."""
    missing = sorted(set(statistics) - set(family_by_driver))
    if missing:
        raise ValueError(
            f"gait_family has no family for drivers {missing} (the family map is the user's)"
        )
    family_sizes = Counter(family_by_driver[name] for name in statistics)
    candidates = sorted(
        (fall_count / max(episode_count, 1), name)
        for name, (episode_count, fall_count) in statistics.items()
        if family_sizes[family_by_driver[name]] >= 2
    )
    if not candidates:
        raise ValueError(
            "no gait family has >= 2 drivers: the held-out driver rule has no candidate"
        )
    return candidates[(len(candidates) - 1) // 2][1]

===== FILE deep/data/split/keys.py =====
"""Resolve stable keys and read the corresponding collect records."""

import glob
import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data import episodes
from deep.s0.parameters import WORLD_PARAMETER_NAMES
from deep.s2 import targets

WORLD_COLUMNS = [name for name in WORLD_PARAMETER_NAMES if name != "driver"]


def sha(text: str) -> str:
    """Hash canonical text using UTF-8 bytes."""
    return hashlib.sha256(text.encode()).hexdigest()


def key_hash(episode_key: str) -> str:
    """Encode a sealed episode key as its SHA-256 digest."""
    return sha(episode_key)


def folder_names(directories: Sequence[str | Path]) -> list[str]:
    """Find the shortest unique path suffix for each collect directory."""
    paths = [Path(directory).resolve() for directory in directories]
    if len(set(paths)) < len(paths):
        raise ValueError("the same folder is given twice")
    longest = max(len(path.parts) for path in paths)
    for suffix_size in range(1, longest):
        names = ["/".join(path.parts[1:][-suffix_size:]) for path in paths]
        if len(set(names)) == len(names):
            return names
    return ["/".join(path.parts[1:]) for path in paths]


def fingerprint(directory: str | Path) -> str:
    """Hash collect metadata and world-table contents independently of location."""
    digest = hashlib.sha256()
    for name in ("collect.json", "worlds.npz"):
        digest.update(f"{name} {episodes.file_sha256(Path(directory) / name)}\n".encode())
    return digest.hexdigest()


def folder_meta(directory: str | Path) -> dict[str, Any]:
    """Read collect metadata, its world table and driver names."""
    directory = Path(directory)
    with (directory / "collect.json").open(encoding="utf-8") as collect_file:
        metadata = json.load(collect_file)
    with np.load(directory / "worlds.npz") as world_archive:
        worlds = np.asarray(world_archive["worlds"], np.float64)
        world_names = [str(name) for name in world_archive["names"]]
    return dict(
        meta=metadata,
        args=metadata["args"] if isinstance(metadata.get("args"), dict) else {},
        worlds=worlds,
        world_names=world_names,
        truth_names=list(metadata["truth_names"]),
        drivers=[Path(driver).name for driver in metadata.get("drivers", [])],
    )


def parts(directory: str | Path) -> list[tuple[str, Path, dict[str, Any]]]:
    """List part stems, paths and sidecar metadata in part order."""
    records = []
    for part_name in sorted(glob.glob(f"{directory}/part_*.npz")):
        part_path = Path(part_name)
        sidecar = part_path.with_suffix(".json")
        metadata = {"episodes": [], "phys": []}
        if sidecar.exists():
            with sidecar.open(encoding="utf-8") as sidecar_file:
                metadata = json.load(sidecar_file)
        records.append((part_path.stem, part_path, metadata))
    return records


def truth_cols(truth_names: Sequence[str], where: str | Path = "") -> list[int]:
    """Map recorded names to part columns, using -1 for missing heads."""
    unknown_names = [name for name in truth_names if name not in targets.RECORDED_COLUMN_BY_NAME]
    if unknown_names:
        raise ValueError(f"{where}: truth columns not in the Stage 2 target table: {unknown_names}")
    return [
        truth_names.index(name) if name in truth_names else -1
        for name in targets.RECORDED_HEAD_NAMES
    ]


def map_truth(values: NDArray, columns: Sequence[int]) -> NDArray[np.float32]:
    """Align the float32 truth matrix to the recorded head order."""
    return np.stack(
        [
            values[:, column] if column >= 0 else np.full(len(values), np.nan, np.float32)
            for column in columns
        ],
        axis=1,
    ).astype(np.float32)


def driver_name(metadata: dict[str, Any], driver_index: int) -> str:
    """Resolve a local driver index against the collect metadata."""
    names = metadata["drivers"]
    return names[driver_index] if driver_index < len(names) else f"driver{driver_index}"


def world_id(metadata: dict[str, Any], world_index: int) -> str:
    """Hash the world row without its driver, filling missing values with NaN."""
    columns = {name: index for index, name in enumerate(metadata["world_names"])}
    worlds = metadata["worlds"]
    row = np.array(
        [
            worlds[world_index, columns[name]] if name in columns else np.nan
            for name in WORLD_COLUMNS
        ],
        np.float64,
    )
    return hashlib.sha256(row.tobytes()).hexdigest()[:24]


def _part_records(
    part_path: Path,
    folder_name: str,
    metadata: dict[str, Any],
    sidecar: dict[str, Any],
    row_arrays: dict[str, NDArray],
) -> Iterator[dict[str, Any]]:
    episode_ids = row_arrays["epi"]
    metadata_by_episode = {int(record["episode"]): record for record in sidecar.get("episodes", [])}
    for start_row, stop_row in episodes.episode_slices(episode_ids):
        episode_index = int(episode_ids[start_row])
        worlds = metadata["worlds"]
        if not 0 <= episode_index < len(worlds):
            raise ValueError(
                f"{part_path}: episode {episode_index} has no row in worlds.npz "
                f"({len(worlds)} rows)"
            )
        world_row = worlds[episode_index]
        world = dict(zip(metadata["world_names"], world_row, strict=False))
        driver_index = int(world.get("driver", 0))
        episode_info = metadata_by_episode.get(episode_index, {})
        yield dict(
            key=f"{folder_name}/{part_path.stem}/{episode_index}",
            folder=folder_name,
            part=part_path.stem,
            idx=episode_index,
            world=world,
            world_row=world_row,
            world_names=metadata["world_names"],
            driver=driver_name(metadata, driver_index),
            driver_idx=driver_index,
            seed=episode_info.get("seed"),
            info=episode_info,
            phys=sidecar.get("phys", []),
            **{name: values[start_row:stop_row] for name, values in row_arrays.items()},
        )


def iter_episodes(
    directory: str | Path,
    folder_name: str,
    arrays: Sequence[str] = ("seen", "clean", "sent", "truth"),
    fm: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield episode arrays and metadata in part, episode and clock order."""
    metadata = fm or folder_meta(directory)
    columns = truth_cols(metadata["truth_names"], directory) if "truth" in arrays else None
    for _, part_path, sidecar in parts(directory):
        with np.load(part_path) as archive:
            episode_ids, time_s = archive["epi"], archive["t"]
            if not len(episode_ids):
                continue
            order = np.lexsort((time_s, episode_ids))
            row_arrays = {name: archive[name][order] for name in arrays}
        if columns is not None:
            row_arrays["truth"] = map_truth(row_arrays["truth"], columns)
        if "epi" in row_arrays or "t" in row_arrays:
            # These arrays are already included in every episode record.
            duplicate = "t" if "t" in row_arrays else "epi"
            raise TypeError(f"dict() got multiple values for keyword argument '{duplicate}'")
        row_arrays = {"t": time_s[order], "epi": episode_ids[order], **row_arrays}
        yield from _part_records(part_path, folder_name, metadata, sidecar, row_arrays)


def scan(directories: Sequence[str | Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect episode and folder records used by the split rules."""
    names = folder_names(directories)
    records, folders, directory_by_digest = [], {}, {}
    for directory, folder_name in sorted(
        zip(directories, names, strict=False), key=lambda pair: pair[1]
    ):
        metadata = folder_meta(directory)
        digest = fingerprint(directory)
        if digest in directory_by_digest:
            duplicate = directory_by_digest[digest]
            raise ValueError(
                f"{directory} and {duplicate} have the same collect.json and worlds.npz "
                "(a copied folder)"
            )
        directory_by_digest[digest] = directory
        episode_count = 0
        for episode in iter_episodes(directory, folder_name, arrays=("truth",), fm=metadata):
            first_bad_tick, is_fall = episodes.first_bad(episode["truth"])
            records.append(
                dict(
                    key=episode["key"],
                    folder=folder_name,
                    driver=episode["driver"],
                    seed=episode["seed"],
                    world=world_id(metadata, episode["idx"]),
                    steps=len(episode["t"]),
                    fell=first_bad_tick is not None and is_fall,
                    blowup=first_bad_tick is not None and not is_fall,
                )
            )
            episode_count += 1
        folders[folder_name] = dict(
            fingerprint=digest,
            episodes=episode_count,
            requested=len(metadata["worlds"]),
            drivers=metadata["drivers"],
            collect_seed=metadata["args"].get("seed"),
        )
    counts = Counter(record["key"] for record in records)
    duplicates = sorted(key for key, count in counts.items() if count > 1)[:5]
    if duplicates:
        raise ValueError(f"episodes saved twice (same key): {duplicates}")
    return records, folders

===== FILE deep/data/cleaning/__init__.py =====
"""Check raw collect folders and packed training data.

Inputs are collect directories or a PackedView. Outputs include check
reports, usable-row filters, and head masks.

Examples
--------
>>> report = checks(pack_path)
>>> status = verdict(report)
>>> artifact_directory = write(report, output_directory)
"""

from deep.data.cleaning.checks import checks, packed_checks, raw_checks
from deep.data.cleaning.filters import filters
from deep.data.cleaning.masks import head_masks
from deep.data.cleaning.report import verdict, write
from deep.data.cleaning.rules import sign_check, world_rules

__all__ = [
    "checks",
    "filters",
    "head_masks",
    "packed_checks",
    "raw_checks",
    "sign_check",
    "verdict",
    "world_rules",
    "write",
]

===== FILE deep/data/cleaning/checks.py =====
"""Check episode labels, clocks, and coverage in a packed view."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from deep.data import analysis, pack, split
from deep.data.cleaning.filters import filters
from deep.data.cleaning.masks import head_masks
from deep.data.cleaning.measurements import PackedMeasurements
from deep.data.cleaning.raw import raw_checks
from deep.data.cleaning.rules import CLOCK_TOL_S, COVER_MIN_OFF, SIGNS, check_status, sign_check


def _check_coverage(
    view: pack.PackedView, expect_push: Sequence[int] | None, push_labels: dict[str, int]
) -> dict[str, Any]:
    coverage = analysis.coverage(
        np.asarray(view.arrays["world"][view.episode_indices]), view.world_names
    )
    empty_bins = sorted(
        key
        for key, parameter_report in coverage.items()
        if parameter_report.get("empty_bins") and parameter_report["n_off"] >= COVER_MIN_OFF
    )
    thin_bins = sorted(
        key
        for key, parameter_report in coverage.items()
        if parameter_report.get("empty_bins") and parameter_report["n_off"] < COVER_MIN_OFF
    )
    push_counts = dict(view.manifest.get("push_counts_all_worlds", {}))
    is_push_count_expected = True
    if expect_push is not None:
        is_push_count_expected = (
            push_counts.get("push_count_gt0_dv_gt0"),
            push_counts.get("kicked_start"),
        ) == tuple(expect_push)
    return dict(
        status=check_status(not empty_bins and is_push_count_expected, bool(thin_bins)),
        empty_bins=empty_bins,
        empty_bins_few_samples=thin_bins,
        push_counts_all_worlds=push_counts,
        expect_push=list(expect_push) if expect_push else None,
        push_labels=push_labels,
        coverage=coverage,
    )


def _measurement_report(
    measurements: PackedMeasurements, rules: dict[str, Any] | None
) -> dict[str, Any]:
    failed_labels = sorted(
        name for name, counts in measurements.label_errors.items() if counts["bad"]
    )
    nonfinite_counts = measurements.nonfinite_counts
    tag_errors = measurements.tag_errors
    clock_errors = measurements.clock_errors
    signs = {
        name: sign_check(world_values, outcomes, SIGNS[name][2])
        for name, (world_values, outcomes) in measurements.sign_samples.items()
    }
    sign_statuses = [statistics["status"] for statistics in signs.values()]
    return {
        "L2.2": dict(
            status=check_status(not failed_labels),
            labels=measurements.label_errors,
            failed=failed_labels,
        ),
        "L2.3": measurements.icc_report(rules),
        "L2.4": dict(
            status=check_status(
                nonfinite_counts["frames_nonfinite_rows"] == 0
                and nonfinite_counts["truth_inf_rows"] == 0
            ),
            inf_labels=measurements.infinite_labels,
            **nonfinite_counts,
        ),
        "L2.5": dict(
            status=check_status(
                all(
                    tag_errors[name] == 0
                    for name in (
                        "mismatch_events",
                        "mismatch_derived",
                        "nonbinary",
                        "nonmonotone",
                        "nonfinite_age",
                    )
                )
            ),
            **tag_errors,
        ),
        "clocks": dict(
            status=check_status(
                max(value for name, value in clock_errors.items() if name.startswith("max"))
                <= CLOCK_TOL_S
            ),
            tol_s=CLOCK_TOL_S,
            **clock_errors,
        ),
        "L2.6": dict(
            status=check_status("FAIL" not in sign_statuses, "warn" in sign_statuses), signs=signs
        ),
    }


def packed_checks(
    source: str | Path | pack.PackedView,
    *,
    rules: dict[str, Any] | None = None,
    expect_push: Sequence[int] | None = None,
    sets: Sequence[str] = split.SETS,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Run packed data checks, including row filters and head masks.

    Rules map within-episode label names to rule text. Expected push
    counts give the numbers of active pushes and kicked starts.
    """
    view = (
        source
        if isinstance(source, pack.PackedView)
        else pack.open_packed(source, sets, verify_hashes=verify_hashes)
    )
    measurements = PackedMeasurements(view)
    for episode in view.episodes():
        measurements.add(episode)
    report = _measurement_report(measurements, rules)
    report["L2.7"] = _check_coverage(view, expect_push, measurements.push_labels)
    filter_values = filters(view, episode_filters=measurements.episode_filters)
    report["filters"] = dict(status="pass", **filter_values["counts"])
    report["masks"] = head_masks(view, report, filter_values)
    report["_filters"] = filter_values
    report["fell_episodes"] = int(measurements.fallen_episodes[view.episode_indices].sum())
    return report


def checks(
    source: str | Path | Sequence[str | Path] | pack.PackedView, **options: object
) -> dict[str, Any]:
    """Run raw or packed checks according to the source type."""
    check_options = cast("dict[str, Any]", options)
    if isinstance(source, pack.PackedView) or (
        isinstance(source, (str, Path)) and (Path(source) / "manifest.json").exists()
    ):
        return packed_checks(source, **check_options)
    directories = [source] if isinstance(source, (str, Path)) else list(source)
    return raw_checks(directories, **check_options)

===== FILE deep/data/cleaning/cli.py =====
"""Validate raw folders and their pack from the command line."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from deep.data import pack
from deep.data.analysis.statistics import round_report
from deep.data.cleaning.checks import checks
from deep.data.cleaning.report import report_body
from deep.data.pack.format import write_manifest


def main(argv: list[str] | None = None) -> int:
    """Run the raw and packed checks and write the combined report."""
    parser = argparse.ArgumentParser(
        description="Run DRAW and D1 data checks on raw collect folders."
    )
    parser.add_argument("--dirs", required=True, help="comma-separated collect folders")
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args(argv)
    directories = [directory for directory in arguments.dirs.split(",") if directory]
    if not directories:
        parser.error("--dirs needs at least one collect folder")
    if os.path.lexists(arguments.out):
        parser.exit(1, f"output already exists: {arguments.out}\n")
    try:
        raw = report_body(checks(directories, split_json=arguments.split))
        status = raw["verdict"]
        body: dict[str, Any] = dict(DRAW=raw, masks=[])
        summary = dict(
            out=str(arguments.out),
            split_hash=raw["split_rebuild"]["split_hash"],
            episodes={"total": raw["L2.1"]["episodes"]},
            rows_before_cut=raw["L2.4"]["rows_before_cut"],
        )
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".clean-", dir=arguments.out.parent) as temporary_directory:
            if status != "FAIL":
                # D1 uses the same packed view as the graph job.
                pack_directory = Path(temporary_directory) / "pack"
                manifest = pack.PackWriter(directories, arguments.split, pack_directory).write()
                packed = report_body(checks(pack_directory))
                body.update(D1=packed, masks=packed["masks"])
                summary.update(
                    episodes={
                        name: counts["episodes"] for name, counts in manifest["counts"].items()
                    },
                    rows=manifest["rows"],
                )
                if packed["verdict"] != "pass":
                    status = packed["verdict"]
            body["verdict"] = status
            path = Path(temporary_directory) / "checks.json"
            write_manifest(path, round_report(body))
            os.link(path, arguments.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"clean: {error}\n")
    print(json.dumps(dict(summary, verdict=status, masks=len(body["masks"]))))
    return int(status == "FAIL")

===== FILE deep/data/cleaning/filters.py =====
"""Identify usable rows and training episodes in a pack."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data.cleaning.rules import episode_cut
from deep.data.pack.view import PackedView
from deep.data.split.builder import SETS


@dataclass(frozen=True)
class EpisodeFilters:
    """Pack-order arrays for cuts, blow-ups, and nonfinite frame rows."""

    cut_ticks: NDArray[np.int64]
    blowup_episodes: NDArray[np.bool_]
    nonfinite_rows: NDArray[np.bool_]

    @classmethod
    def empty(cls, view: PackedView) -> "EpisodeFilters":
        """Allocate filters before scanning the selected episodes."""
        episode_count = len(view.offsets) - 1
        return cls(
            np.full(episode_count, -1, np.int64),
            np.zeros(episode_count, bool),
            np.zeros(int(view.offsets[-1]), bool),
        )

    def record(
        self, episode: dict[str, Any], stop_tick: int, *, is_blowup: bool
    ) -> NDArray[np.bool_]:
        """Record the cut and return a pre-cut nonfinite row mask."""
        episode_index = episode["e"]
        self.blowup_episodes[episode_index] = is_blowup
        self.cut_ticks[episode_index] = stop_tick if stop_tick < len(episode["t"]) else -1
        is_frame_finite = (
            np.isfinite(episode["seen"]).all(1)
            & np.isfinite(episode["clean"]).all(1)
            & np.isfinite(episode["act"]).all(1)
        )
        bad_rows = ~is_frame_finite[:stop_tick]
        start_row = episode["rows"][0]
        self.nonfinite_rows[start_row : start_row + stop_tick] = bad_rows
        return bad_rows


def _scan_filters(view: PackedView) -> EpisodeFilters:
    values = EpisodeFilters.empty(view)
    for episode in view.episodes(names=("seen", "clean", "act", "truth", "t")):
        stop_tick, is_blowup, _ = episode_cut(np.asarray(episode["truth"]))
        values.record(episode, stop_tick, is_blowup=is_blowup)
    return values


def filters(view: PackedView, *, episode_filters: EpisodeFilters | None = None) -> dict[str, Any]:
    """Return row and episode masks in pack order.

    The row_ok and train_rows arrays have dtype bool and shape
    (row_count,). The bool episode_blowup array and int64 episode_cut
    array have shape (episode_count,). Cut positions are in ticks,
    with -1 for uncut episodes. Counts cover the view's episodes.
    """
    values = episode_filters if episode_filters is not None else _scan_filters(view)
    row_ok = np.zeros(int(view.offsets[-1]), bool)
    for episode_index in view.episode_indices:
        start_row, stop_row = map(int, view.offsets[episode_index : episode_index + 2])
        cut_tick = values.cut_ticks[episode_index]
        end_row = stop_row if cut_tick < 0 else start_row + int(cut_tick)
        row_ok[start_row:end_row] = True
    row_ok &= ~values.nonfinite_rows
    episode_count = len(view.offsets) - 1
    train_episodes = np.zeros(episode_count, bool)
    train_episodes[view.episode_indices] = np.asarray(view.arrays["epi_set"])[
        view.episode_indices
    ] == SETS.index("train")
    kept_episodes = train_episodes & ~values.blowup_episodes
    episode_of_row = np.repeat(np.arange(episode_count), np.diff(view.offsets))
    train_rows = row_ok & kept_episodes[episode_of_row]
    selected = np.zeros(episode_count, bool)
    selected[view.episode_indices] = True
    selected_rows = selected[episode_of_row]
    counts = dict(
        rows_view=int(selected_rows.sum()),
        rows_ok=int(row_ok.sum()),
        rows_cut=int((selected_rows & ~row_ok & ~values.nonfinite_rows).sum()),
        rows_nonfinite_masked=int(values.nonfinite_rows[selected_rows].sum()),
        episodes_view=int(selected.sum()),
        episodes_cut=int((values.cut_ticks[selected] >= 0).sum()),
        episodes_blowup=int(values.blowup_episodes[selected].sum()),
        episodes_blowup_train=int((values.blowup_episodes & train_episodes).sum()),
        train_rows=int(train_rows.sum()),
        train_episodes_kept=int(kept_episodes.sum()),
    )
    return dict(
        row_ok=row_ok,
        train_rows=train_rows,
        episode_blowup=values.blowup_episodes,
        episode_cut=values.cut_ticks,
        counts=counts,
    )

===== FILE deep/data/cleaning/masks.py =====
"""Build training head masks from packed check results."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from deep.data.analysis.information import head_label
from deep.data.pack.view import PackedView
from deep.s2 import targets

HEADS = list(targets.DEFAULT_GUESSES) + list(targets.FALL_HEAD_NAMES)


def head_masks(
    view: PackedView,
    report: Mapping[str, Any],
    filter_values: Mapping[str, Any],
    heads: Sequence[str] = HEADS,
) -> list[dict[str, str]]:
    """masks.json entries for heads that fail a data check (scope HEAD, task D1)."""
    masks: list[dict[str, str]] = []

    def add(head_name: str, check: str, reason: str) -> None:
        masks.append(dict(scope="HEAD", head=head_name, task="D1", check=check, reason=reason))

    for head_name in report["L2.2"]["failed"]:
        if head_name in heads:
            failure = report["L2.2"]["labels"][head_name]
            add(
                head_name,
                "L2.2",
                f"label differs from its world rule in {failure['bad']} of "
                f"{failure['episodes']} episodes "
                f"(max error {failure['max_err']:.3g}, e.g. {failure['worst']})",
            )
    for head_name in report["L2.4"]["inf_labels"]:
        if head_name in heads:
            add(
                head_name,
                "L2.4",
                f"inf before the cut in {report['L2.4']['inf_labels'][head_name]} episodes",
            )
    train_rows = filter_values["train_rows"]
    label_statistics = {
        head_name: [0, 0, 0.0, 0.0] for head_name in heads
    }  # finite, positive, sum, sum of squares
    for episode_index in view.episode_indices:
        start_row, stop_row = int(view.offsets[episode_index]), int(view.offsets[episode_index + 1])
        use_rows = train_rows[start_row:stop_row]
        if not use_rows.any():
            continue
        episode = view.episode(episode_index, names=("truth", "derived", "t"))
        for head_name in heads:
            label_values = head_label(episode, head_name)[use_rows]
            label_values = label_values[np.isfinite(label_values)]
            totals = label_statistics[head_name]
            totals[0] += len(label_values)
            totals[1] += int((label_values > 0.5).sum())
            totals[2] += float(label_values.sum())
            totals[3] += float((label_values**2).sum())
    for head_name, (count, positives, value_sum, squared_sum) in label_statistics.items():
        if count == 0:
            add(head_name, "train_rows", "never finite on the training rows (not recorded?)")
        elif targets.HEAD_BY_NAME[head_name].kind == "bern" and positives == 0:
            add(head_name, "train_rows", f"no positive on {count} training rows")
        elif targets.HEAD_BY_NAME[head_name].kind == "gauss" and squared_sum / count - (
            value_sum / count
        ) ** 2 <= 1e-12 * max(1.0, (value_sum / count) ** 2):
            add(head_name, "train_rows", f"constant on {count} training rows")
    return masks

===== FILE deep/data/cleaning/measurements.py =====
"""Accumulate per-episode measurements for the packed checks."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data import analysis, labels, pack
from deep.data.cleaning.filters import EpisodeFilters
from deep.data.cleaning.rules import (
    CLOCK_TOL_S,
    CONSTANTS,
    POLICY_DT,
    SIGNS,
    check_status,
    effective_world,
    episode_cut,
    expected_surface,
    grip_error,
    truth_tolerance,
    world_rules,
)
from deep.s2 import targets

GAUSSIAN_HEADS = [
    name for name in targets.RECORDED_HEAD_NAMES if targets.HEAD_BY_NAME[name].kind == "gauss"
]
GAUSSIAN_COLUMNS = [targets.RECORDED_COLUMN_BY_NAME[name] for name in GAUSSIAN_HEADS]


@dataclass(frozen=True)
class _Episode:
    record: dict[str, Any]
    truth: NDArray
    time_s: NDArray[np.float64]
    period_s: float
    stop_tick: int

    @property
    def before_cut(self) -> NDArray:
        """Include the first row for comparison to world-fixed values."""
        return self.truth[: max(self.stop_tick, 1)]


class PackedMeasurements:
    """Accumulate checks in pack order so ties identify the first episode."""

    def __init__(self, view: pack.PackedView) -> None:
        self.view = view
        self.settings = view.manifest.get("folder_settings", {})
        self.episode_filters = EpisodeFilters.empty(view)
        self.fallen_episodes = np.zeros(len(view.offsets) - 1, bool)
        self.label_errors: dict[str, dict[str, Any]] = {}
        self.clock_errors: dict[str, Any] = dict(
            max_t_vs_tick=0.0,
            max_dt_vs_tick=0.0,
            max_tag_vs_t=0.0,
            max_period_vs_tick=0.0,
            worst=None,
        )
        self.tag_errors = dict(
            mismatch_events=0,
            mismatch_derived=0,
            nonbinary=0,
            nonmonotone=0,
            rows=0,
            nonfinite_age=0,
        )
        self.nonfinite_counts = dict(frames_nonfinite_rows=0, truth_inf_rows=0)
        self.infinite_labels: dict[str, int] = {}
        self.icc_rows: list[NDArray] = []
        self.icc_episode_ids: list[NDArray] = []
        self.sign_samples: dict[str, tuple[list[float], list[float]]] = {
            name: ([], []) for name in SIGNS
        }
        self.push_labels = dict(
            episodes_raw_push=0,
            episodes_relabelled_push=0,
            episodes_zero_force_push_label=0,
        )

    def add(self, episode: dict[str, Any]) -> None:
        """Measure one selected episode against the recorded labels and world."""
        episode_index = episode["e"]
        truth = np.asarray(episode["truth"])
        time_s = np.asarray(episode["t"], np.float64)
        stop_tick, is_blowup, is_fall = episode_cut(truth)
        self.fallen_episodes[episode_index] = is_fall
        bad_rows = self.episode_filters.record(episode, stop_tick, is_blowup=is_blowup)
        self._measure_nonfinite(truth[:stop_tick], bad_rows)
        world = episode["world"]
        timed_world = effective_world(world, self.settings.get(self.view.folder(episode_index)))
        period_s = episode["period"]
        if not np.isfinite(period_s):
            period_s = POLICY_DT * (1 + timed_world["loop_rate"])
        values = _Episode(episode, truth, time_s, period_s, stop_tick)
        self._measure_world(values, timed_world)
        self._measure_clock(values)
        self._measure_tags(values)
        kept_ticks = np.arange(0, stop_tick, analysis.STRIDE)
        self.icc_rows.append(truth[kept_ticks][:, GAUSSIAN_COLUMNS])
        self.icc_episode_ids.append(np.full(len(kept_ticks), episode_index))
        self._measure_signs(values)
        self._measure_pushes(values)

    def _measure_nonfinite(self, truth: NDArray, bad_rows: NDArray[np.bool_]) -> None:
        self.nonfinite_counts["frames_nonfinite_rows"] += int(bad_rows.sum())
        infinite_truth = np.isinf(truth)
        self.nonfinite_counts["truth_inf_rows"] += int(infinite_truth.any(1).sum())
        for column_index in np.flatnonzero(infinite_truth.any(0)):
            name = targets.RECORDED_HEAD_NAMES[column_index]
            self.infinite_labels[name] = self.infinite_labels.get(name, 0) + 1

    def _measure_world(self, values: _Episode, timed_world: dict[str, float]) -> None:
        episode = values.record
        world = episode["world"]
        before_cut = values.before_cut
        period_s = values.period_s
        for label_name, expected in world_rules(world, timed_world, period_s).items():
            label_values = before_cut[:, targets.RECORDED_COLUMN_BY_NAME[label_name]].astype(
                np.float64
            )
            if not np.isfinite(label_values).any():
                continue  # not recorded in this folder
            error = float(np.nanmax(np.abs(label_values - expected)))
            counts = self.label_errors.setdefault(
                label_name, dict(episodes=0, bad=0, max_err=0.0, worst=None)
            )
            counts["episodes"] += 1
            if error > truth_tolerance(expected):
                counts["bad"] += 1
            if error > counts["max_err"]:
                counts["max_err"], counts["worst"] = error, episode["key"]
        if np.isfinite(before_cut[:, targets.RECORDED_COLUMN_BY_NAME["grip"]]).any():
            error, surface_friction = grip_error(before_cut, world)
            counts = self.label_errors.setdefault(
                "grip", dict(episodes=0, bad=0, max_err=0.0, worst=None)
            )
            counts["episodes"] += 1
            counts["bad"] += int(error > truth_tolerance(surface_friction))
            if error > counts["max_err"]:
                counts["max_err"], counts["worst"] = error, episode["key"]

    def _measure_clock(self, values: _Episode) -> None:
        episode, truth, time_s = values.record, values.truth, values.time_s
        period_s = values.period_s
        tick_count = len(time_s)
        if tick_count:
            label_time_s = labels._clock_s(truth, None)
            deviations_s = [
                float(np.max(np.abs((time_s - time_s[0]) - label_time_s))),
                (
                    float(
                        np.max(
                            np.abs(
                                np.diff(time_s)
                                - truth[:-1, targets.RECORDED_COLUMN_BY_NAME["tick_s"]]
                            )
                        )
                    )
                    if tick_count > 1
                    else 0.0
                ),
                float(
                    np.max(
                        np.abs(
                            np.asarray(episode["events"][:, 0], np.float64) - (time_s - time_s[0])
                        )
                    )
                ),
                float(
                    np.nanmax(
                        np.abs(truth[:, targets.RECORDED_COLUMN_BY_NAME["tick_s"]] - period_s)
                    )
                ),
            ]
            for key, deviation_s in zip(
                ("max_t_vs_tick", "max_dt_vs_tick", "max_tag_vs_t", "max_period_vs_tick"),
                deviations_s,
                strict=False,
            ):
                if deviation_s > self.clock_errors[key]:
                    self.clock_errors[key] = deviation_s
                    if deviation_s > CLOCK_TOL_S:
                        self.clock_errors["worst"] = (episode["key"], key)

    def _measure_tags(self, values: _Episode) -> None:
        episode, truth, time_s = values.record, values.truth, values.time_s
        world = episode["world"]
        tick_count = len(time_s)
        event_values = np.asarray(episode["events"], np.float64)
        expected_events, _ = labels.event_tags(truth, time_s)
        self.tag_errors["rows"] += tick_count
        self.tag_errors["mismatch_events"] += int(
            (~np.isclose(event_values, expected_events, atol=1e-5, equal_nan=True)).any(1).sum()
        )
        derived_values = np.asarray(episode["derived"], np.float64)
        expected_derived = pack.derived(truth, episode["t"], world)
        self.tag_errors["mismatch_derived"] += int(
            (~np.isclose(derived_values, expected_derived, atol=1e-6, equal_nan=True)).any(1).sum()
        )
        self.tag_errors["nonfinite_age"] += int((~np.isfinite(event_values[:, 0])).sum())
        for column_index in (1, 2):
            self.tag_errors["nonbinary"] += int(
                (~np.isin(event_values[:, column_index], (0.0, 1.0))).sum()
            )
            self.tag_errors["nonmonotone"] += int(
                (np.diff(event_values[:, column_index]) < 0).sum()
            )

    def _measure_signs(self, values: _Episode) -> None:
        before_cut, stop_tick = values.before_cut, values.stop_tick
        world = values.record["world"]
        if stop_tick >= 10:
            knee_use = labels.use_label(
                before_cut[
                    :,
                    [
                        targets.RECORDED_COLUMN_BY_NAME[f"use_{wheel}_calf"]
                        for wheel in targets.WHEEL_NAMES
                    ],
                ].astype(np.float64)
            )
            outcomes = dict(
                knee_use=float(np.nanmean(knee_use)) if np.isfinite(knee_use).any() else np.nan,
                slip_rate=float(
                    (
                        before_cut[
                            :,
                            [
                                targets.RECORDED_COLUMN_BY_NAME[f"slip_flag_{wheel}"]
                                for wheel in targets.WHEEL_NAMES
                            ],
                        ]
                        > 0.5
                    )
                    .any(1)
                    .mean()
                ),
                sat_share=float(
                    (before_cut[:, targets.RECORDED_COLUMN_BY_NAME["saturated"]] > 0.5).mean()
                ),
            )
            world_values = dict(
                payload_kg=world["payload_kg"],
                surf_mu=expected_surface(world)["mu"],
                motor=world["kt"] * world["voltage"],
            )
            for name, (world_name, outcome_name, _) in SIGNS.items():
                self.sign_samples[name][0].append(world_values[world_name])
                self.sign_samples[name][1].append(outcomes[outcome_name])

    def _measure_pushes(self, values: _Episode) -> None:
        truth, stop_tick = values.truth, values.stop_tick
        derived_values = np.asarray(values.record["derived"], np.float64)
        raw_push = truth[:stop_tick, targets.RECORDED_COLUMN_BY_NAME["push_recent"]] > 0.5
        relabelled_push = derived_values[:stop_tick, pack.DERIVED_NAMES.index("push_recent")] > 0.5
        self.push_labels["episodes_raw_push"] += int(raw_push.any())
        self.push_labels["episodes_relabelled_push"] += int(relabelled_push.any())
        self.push_labels["episodes_zero_force_push_label"] += int(
            raw_push.any() and not relabelled_push.any()
        )

    def icc_report(self, rules: dict[str, Any] | None) -> dict[str, Any]:
        """Report how constant labels vary within episodes."""
        values_by_head = (
            np.concatenate(self.icc_rows) if self.icc_rows else np.zeros((0, len(GAUSSIAN_HEADS)))
        )
        episode_ids = (
            np.concatenate(self.icc_episode_ids) if self.icc_episode_ids else np.zeros(0, int)
        )
        icc_by_head = {}
        for column_index, name in enumerate(GAUSSIAN_HEADS):
            values = (
                labels.use_label(values_by_head[:, column_index].astype(np.float64))
                if name.startswith("use_")
                else values_by_head[:, column_index]
            )
            icc_by_head[name] = analysis.icc(values, episode_ids)
        rules = rules or {}
        moving_constants = sorted(
            name
            for name in CONSTANTS
            if name in icc_by_head and (icc_by_head[name].get("episodes_varying") or 0) > 0
        )
        no_rule = [name for name in moving_constants if name not in rules]
        return dict(
            status=check_status(True, bool(no_rule)),
            icc=icc_by_head,
            moving_constants=moving_constants,
            rules=rules,
            no_rule=no_rule,
        )

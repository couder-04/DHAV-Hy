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

## YOUR AREA 5: files below

===== FILE param/s2_round2.sbatch =====
#!/usr/bin/env bash
# S2 round 2 on ONE param_iuac GPU node (brief_s2_round2.md B, B2, B3): smoke stage (speed and packing per base),
# then 99 runs (78 switch runs + 21 controls) in one shared queue over both A100s, the round 3 collection on the
# spare cores, the fill queue on spare room, and the standard report tables. Resubmit with the same OUT to resume.
#   export SRC=$X/pulsar_deep PACK=... SPLIT=... OUT=... [COLLECT_OUT=... COLLECT_DRIVERS=a,b,...]
#   sbatch --export=ALL [--reservation=iitp] [--nodelist=rpgpu009] param/s2_round2.sbatch
# Optional environment: SMOKE_ONLY=1, RUNS (comma list), FILL_ITEMS, RAM_CEILING (default 0.85), COLLECT_EPISODES
# (0 = until training ends), PATCH_CHANGES, COLLECT_SCRIPTS, COLLECT_ROOT, REFERENCE_DIR, MAX_RUNS_PER_GPU.
# Lists are built inside the job or exported before sbatch: --export=ALL,DATA=a,b cuts at the first comma.
#SBATCH --job-name=pulsar_s2_round2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
# --exclusive: the whole node, all CPU cores; --mem=0: PARAM nodes register no memory size
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=4-00:00:00
# walltime trap: TERM to this script 15 min before the end
#SBATCH --signal=B:TERM@900
#SBATCH --output=%x_%j.out
set -uo pipefail
: "${SRC:?}" "${PACK:?}" "${SPLIT:?}" "${OUT:?}"
SRC="$(cd "$SRC" && pwd)" || exit 1
PY="${PY:-$SRC/.venv/bin/python}"
cd "$SRC" || exit 1
mkdir -p "$OUT" || exit 1
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export MUJOCO_GL=glfw XFARM_GL=glfw          # PARAM nodes have no EGL/OSMesa (collection)
echo "$(date +%T) node $(hostname), cores $(nproc), job $SLURM_JOB_ID, code $(cat "$SRC/COMMIT" 2>/dev/null), out $OUT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || { echo "nvidia-smi failed"; exit 1; }
"$PY" -c "import torch, sys; print(torch.__version__, 'cuda', torch.cuda.device_count()); sys.exit(torch.cuda.device_count() < 2)" \
    || { echo "python env check failed"; exit 1; }
END_S=$(( $(date +%s) + $(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' '{ if (NF==4) print ($1*86400+$2*3600+$3*60+$4); else if (NF==3) print ($1*3600+$2*60+$3); else print ($1*60+$2) }') ))

ARGS=(--pack "$PACK" --split "$SPLIT" --out "$OUT" --devices cuda:0,cuda:1 --walltime-end-s "$END_S"
      --ram-ceiling "${RAM_CEILING:-0.85}" --max-runs-per-gpu "${MAX_RUNS_PER_GPU:-8}" --packing-rule "${PACKING_RULE:-throughput}")
[[ -n "${SMOKE_ONLY:-}" ]] && ARGS+=(--smoke-only)
[[ -n "${RUNS:-}" ]] && ARGS+=(--runs "$RUNS")
[[ -n "${FILL_ITEMS+x}" ]] && ARGS+=(--fill-items "$FILL_ITEMS")
[[ -n "${COLLECT_ROOT:-}" ]] && ARGS+=(--collect-root "$COLLECT_ROOT")
[[ -n "${REFERENCE_DIR:-}" ]] && ARGS+=(--reference-dir "$REFERENCE_DIR")
[[ -n "${PATCH_CHANGES:-}" ]] && ARGS+=(--patch-changes "$PATCH_CHANGES")

# Round 3 collection: only when every input is there (MuJoCo in the venv, scripts, every driver folder).
COLLECT_OK=1
for name in ${COLLECT_DRIVERS//,/ }; do [[ -d "$name" ]] || { echo "collection: driver missing: $name"; COLLECT_OK=0; }; done
[[ -n "${COLLECT_DRIVERS:-}" && -n "${COLLECT_OUT:-}" && -d "${COLLECT_SCRIPTS:-/nonexistent}" ]] || COLLECT_OK=0
if [[ -n "${COLLECT_DRIVERS:-}" ]] && ! "$PY" -c "import mujoco" 2>/dev/null; then
    # offline from our own uv cache (PyPI is not reachable on param); the pinned version of pyproject's extra
    X_ROOT="$(dirname "$SRC")"
    UV_CACHE_DIR="$X_ROOT/.uv-cache-pulsar" UV_PYTHON_INSTALL_DIR="$X_ROOT/.uv-python-pulsar" \
        "${UV:-$HOME/.local/bin/uv}" pip install --offline --python "$PY" "mujoco==3.10.0" || echo "mujoco install failed"
fi
"$PY" -c "import mujoco" 2>/dev/null || { echo "collection: mujoco not importable in $PY"; COLLECT_OK=0; }
if (( COLLECT_OK )); then
    ARGS+=(--collect-python "$PY" --collect-scripts "$COLLECT_SCRIPTS" --collect-drivers "$COLLECT_DRIVERS"
           --collect-out "$COLLECT_OUT" --collect-episodes "${COLLECT_EPISODES:-0}")
    echo "collection: on -> $COLLECT_OUT"
else
    echo "collection: SKIPPED (inputs missing, see above); training goes on"
fi

[[ -n "${PROBE_COUNTS:-}" ]] && ARGS+=(--probe-counts "$PROBE_COUNTS")
[[ -n "${REDO_SMOKE:-}" ]] && ARGS+=(--redo-smoke)

# NVIDIA MPS (MPS=1, default): the small kernels of the runs sharing a GPU run at the same time instead of
# taking turns. No admin rights needed on an exclusive node; the job runs without it if it fails to start.
if [[ "${MPS:-1}" == 1 ]]; then
    export CUDA_MPS_PIPE_DIRECTORY="/tmp/pulsar_mps_${SLURM_JOB_ID}/pipe" CUDA_MPS_LOG_DIRECTORY="$OUT/mps_${SLURM_JOB_ID}"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if nvidia-cuda-mps-control -d && sleep 2 && "$PY" -c "import torch; torch.zeros(1, device='cuda:1'); print('mps ok')"; then
        echo "MPS: on (pipe $CUDA_MPS_PIPE_DIRECTORY)"
        trap_mps() { echo quit | nvidia-cuda-mps-control; }
    else
        echo "MPS: failed to start, running without it"; echo quit | nvidia-cuda-mps-control 2>/dev/null
        unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
        trap_mps() { :; }
    fi
else
    trap_mps() { :; }
fi

"$PY" -m deep.jobs.round2 "${ARGS[@]}" &
pid=$!
trap 'echo "$(date +%T) signal: forwarding TERM"; kill -TERM "$pid" 2>/dev/null' TERM USR1
while true; do
    wait "$pid"; rc=$?
    kill -0 "$pid" 2>/dev/null || break
done
trap_mps
echo "$(date +%T) round 2 exit $rc; stages: $OUT/stages.jsonl; summary: $OUT/report/job_summary.json"
exit "$rc"

===== FILE deep/jobs/round2/__init__.py =====
"""S2 round 2 node job: smoke, one GPU queue for 99 runs, round 3 collection, fill, reports."""

===== FILE deep/jobs/round2/__main__.py =====
"""Command line of the S2 round 2 node job (param/s2_round2.sbatch calls it).

usage: python -m deep.jobs.round2 --pack DIR --split split.json --out DIR [--devices cuda:0,cuda:1]
           [--walltime-end-s EPOCH] [--collect-python PY --collect-scripts DIR --collect-drivers A,B
           --collect-out DIR] [--collect-root DIR --reference-dir DIR] [--smoke-only] [--dry]
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import FrameType

from deep.jobs.round2.job import Round2Job
from deep.jobs.round2.settings import (
    RAM_CEILING_SHARE,
    CollectionSettings,
    FillSettings,
    JobSettings,
    SmokeSettings,
)

# The round 3 data (brief A.3) with the s2_32k collection's settings (collect.json of 5399).
ROUND3_FLAGS = (
    "--duration",
    "12",
    "--cmd-mode",
    "driver",
    "--hold",
    "exponential",
    "--nominal-share",
    "0.2",
    "--soil-share",
    "0.5",
    "--errors-share",
    "0.5",
    "--drop-share",
    "0.5",
    "--budget",
    "16",
    "--delays-always",
    "--actuator",
    "measured",
    "--matched-worlds",
    "3",
    "--exciting-segments",
    "--action-noise-ou",
    "--carry-robot-values",
)


def parse(argv: list[str] | None) -> argparse.Namespace:
    """Return the parsed command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--pack", "--split", "--out"):
        parser.add_argument(name, required=True, type=Path)
    parser.add_argument("--devices", default="cuda:0,cuda:1")
    parser.add_argument("--walltime-end-s", type=float, default=time.time() + 7 * 24 * 3600)
    parser.add_argument("--cpus", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--collect-python", default="")
    parser.add_argument("--collect-scripts", default="")
    parser.add_argument("--collect-drivers", default="")
    parser.add_argument("--collect-out", type=Path, default=None)
    parser.add_argument("--collect-episodes", type=int, default=0, help="0 = until training ends")
    parser.add_argument("--patch-changes", type=int, default=None, help="unset = today's rule")
    parser.add_argument("--ram-ceiling", type=float, default=RAM_CEILING_SHARE)
    parser.add_argument("--collect-root", type=Path, default=None, help="s2_collect_* folders")
    parser.add_argument("--reference-dir", type=Path, default=None, help="design CSVs + split")
    parser.add_argument("--fill-items", default=",".join(FillSettings().items))
    parser.add_argument("--runs", default="", help="comma list of main run names (default all)")
    parser.add_argument("--smoke-updates", type=int, default=SmokeSettings().updates)
    parser.add_argument("--max-runs-per-gpu", type=int, default=SmokeSettings().max_runs_per_gpu)
    parser.add_argument("--probe-counts", default="", help="runs per GPU to measure, e.g. 3,4,5")
    parser.add_argument("--redo-smoke", action="store_true", help="measure the packing again")
    parser.add_argument(
        "--packing-rule",
        choices=("throughput", "speed_floor"),
        default=SmokeSettings().packing_rule,
    )
    parser.add_argument("--config-overrides", default="{}", help="JSON merged into every config")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--dry", action="store_true", help="CPU plumbing test on tiny data")
    return parser.parse_args(argv)


def collection_settings(arguments: argparse.Namespace) -> CollectionSettings:
    """Return the collection settings; off unless python, scripts and drivers are all set."""
    inputs = (arguments.collect_python, arguments.collect_scripts, arguments.collect_drivers)
    if not all(inputs) or arguments.collect_out is None:
        return CollectionSettings(ram_ceiling_share=arguments.ram_ceiling)
    prefix = [
        arguments.collect_python,
        "-m",
        "deep.data.collect",
        "--scripts",
        arguments.collect_scripts,
        "--drivers",
        arguments.collect_drivers,
        *ROUND3_FLAGS,
    ]
    if arguments.patch_changes is not None:
        prefix += ["--patch-changes", str(arguments.patch_changes)]
    return CollectionSettings(
        tuple(prefix),
        arguments.collect_out,
        target_episodes=arguments.collect_episodes,
        ram_ceiling_share=arguments.ram_ceiling,
    )


def settings_from(arguments: argparse.Namespace) -> JobSettings:
    """Return the job settings from the command line."""
    arguments.out.mkdir(parents=True, exist_ok=True)
    smoke = SmokeSettings(
        arguments.smoke_updates,
        max(1, arguments.smoke_updates // 6) if arguments.dry else SmokeSettings().log_every,
        arguments.max_runs_per_gpu,
        arguments.packing_rule,
        tuple(int(count) for count in arguments.probe_counts.split(",") if count),
        arguments.redo_smoke,
    )
    return JobSettings(
        pack=arguments.pack.resolve(),
        split=arguments.split.resolve(),
        out=arguments.out.resolve(),
        devices=tuple(arguments.devices.split(",")),
        cpu_count=arguments.cpus,
        walltime_end_s=arguments.walltime_end_s,
        python=sys.executable,
        reference_dir=arguments.reference_dir,
        collect_root=arguments.collect_root,
        smoke=smoke,
        collection=collection_settings(arguments),
        fill=FillSettings(tuple(item for item in arguments.fill_items.split(",") if item)),
        is_dry=arguments.dry,
        smoke_only=arguments.smoke_only,
        run_names=tuple(name for name in arguments.runs.split(",") if name),
        config_overrides=json.loads(arguments.config_overrides),
    )


def main(argv: list[str] | None = None) -> int:
    """Run the job; SIGTERM (the walltime trap) ends the runs and the collection first."""
    job = Round2Job(settings_from(parse(argv)))

    def on_term(signal_number: int, frame: FrameType | None) -> None:
        job.log.write("job", "terminated", signal=signal_number)
        job.pool.terminate()
        job.collection.stop()
        raise SystemExit(128 + signal_number)

    signal.signal(signal.SIGTERM, on_term)
    return job.run()


if __name__ == "__main__":
    sys.exit(main())

===== FILE deep/jobs/round2/fill.py =====
"""The B3 fill queue: extra work that starts only on room left after every main run is placed.

Items, in the brief's order (each switchable off): 1 seeds 3 and 4 for switches without a clear
three-seed win (and their bases), 2 tok / lru_wide / mtgru base stitched x 3 seeds, 3 lru base at 6x
updates, 4 the 60 s long-run stress check on every finished checkpoint. Item 5 (CPU report per run)
is the per-run report the job runs anyway. Fill runs are named and marked "fill".
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deep.jobs.round2.gpu_pool import RunTask
from deep.jobs.round2.settings import MAIN_UPDATES

EXTRA_SEEDS = (3, 4)
OTHER_ARMS = ("tok", "lru_wide", "mtgru")
LRU_LONG_UPDATES = 6 * 23_220  # 139,320 (B3 item 3)
ITEM_ORDER = ("extra_seeds", "other_arms", "lru_6x", "long_run_stress")


def stitched_config(name: str, arch: str, seed: int, updates: int) -> dict[str, Any]:
    """Return a round 2 style config: the screen's settings, stitched, `updates` updates."""
    return {
        "name": name,
        "arch": arch,
        "train": {"seed": seed, "updates": updates, "stitch": {"enabled": True}},
    }


@dataclass
class FillPlanner:
    """Builds fill tasks as their inputs appear; never repeats one."""

    items: tuple[str, ...]
    runs_dir: Path
    main_configs: dict[str, dict[str, Any]]
    planned: set[str] = field(default_factory=set)

    def static_tasks(self) -> list[tuple[int, dict[str, Any]]]:
        """Return (item rank, config) of items 2 and 3, known before any result."""
        configs = []
        if "other_arms" in self.items:
            for arch in OTHER_ARMS:
                configs += [
                    (
                        ITEM_ORDER.index("other_arms"),
                        stitched_config(f"{arch}_base_s{seed}", arch, seed, MAIN_UPDATES),
                    )
                    for seed in range(3)
                ]
        if "lru_6x" in self.items:
            configs += [
                (
                    ITEM_ORDER.index("lru_6x"),
                    stitched_config(f"lru_base6x_s{seed}", "lru", seed, LRU_LONG_UPDATES),
                )
                for seed in range(3)
            ]
        return self._new(configs)

    def extra_seed_tasks(self, unclear_arms: list[str]) -> list[tuple[int, dict[str, Any]]]:
        """Return seeds 3 and 4 of every unclear switch arm and of its base."""
        if "extra_seeds" not in self.items:
            return []
        configs = []
        for arm in unclear_arms:
            base = f"{arm.rpartition('_')[0]}_base"
            for source_arm in (arm, base):
                template = self.main_configs.get(f"{source_arm}_s0")
                if template is None:
                    continue
                for seed in EXTRA_SEEDS:
                    config = json.loads(json.dumps(template))
                    config["name"] = f"{source_arm}_s{seed}"
                    config["train"]["seed"] = seed
                    configs.append((ITEM_ORDER.index("extra_seeds"), config))
        return self._new(configs)

    def long_run_task(self, run_dir: Path, command: list[str]) -> RunTask | None:
        """Return the 60 s stress check of one finished run (item 4), once."""
        name = f"long60_{run_dir.name}"
        if "long_run_stress" not in self.items or name in self.planned:
            return None
        self.planned.add(name)
        return RunTask(
            name,
            {},
            run_dir.parent.parent / "fill_long_run" / run_dir.name,
            kind="fill",
            command=command,
        )

    def _new(self, configs: list[tuple[int, dict[str, Any]]]) -> list[tuple[int, dict[str, Any]]]:
        fresh = [(rank, config) for rank, config in configs if config["name"] not in self.planned]
        self.planned.update(config["name"] for _, config in fresh)
        return fresh

===== FILE deep/jobs/round2/gpu_pool.py =====
"""Run training processes on the GPUs: one shared queue, each run takes a share of one GPU."""

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deep.jobs.round2.settings import JobSettings

SHARE_TOLERANCE = 1e-6


@dataclass
class RunTask:
    """One training run: its config, folder, share of a GPU and expected GPU time."""

    name: str
    config: dict[str, Any]
    run_dir: Path
    gpu_share: float = 1.0
    expected_s: float = 0.0
    kind: str = "main"  # "main", "fill" or "smoke"
    command: list[str] | None = None  # a non-training GPU task (e.g. the long-run check)


@dataclass
class RunningTask:
    """A started task: its process, device and start time."""

    task: RunTask
    process: subprocess.Popen
    device: str
    start_s: float = field(default_factory=time.time)


class GpuPool:
    """Start tasks where a GPU has room; report finished ones. One process per task."""

    def __init__(self, settings: JobSettings) -> None:
        self.settings = settings
        self.running: list[RunningTask] = []

    def free_share(self, device: str) -> float:
        """Return the unused share of a device (1.0 when nothing runs there)."""
        used = sum(item.task.gpu_share for item in self.running if item.device == device)
        return 1.0 - used

    def device_for(self, task: RunTask) -> str | None:
        """Return the device with the most free share that fits the task, or None."""
        best = max(self.settings.devices, key=self.free_share)
        return best if self.free_share(best) + SHARE_TOLERANCE >= task.gpu_share else None

    def start(self, task: RunTask, device: str) -> RunningTask:
        """Launch the task's process on the device; its output goes to RUN_DIR/process.log."""
        task.run_dir.mkdir(parents=True, exist_ok=True)
        if task.command is not None:
            command = [device if part == "DEVICE" else part for part in task.command]
        else:
            command = self._training_command(task, device)
        environment = {
            **os.environ,
            "OMP_NUM_THREADS": str(self.settings.threads_per_run),
            "MKL_NUM_THREADS": str(self.settings.threads_per_run),
            "PYTHONUNBUFFERED": "1",
        }
        log = open(task.run_dir / "process.log", "a")  # noqa: SIM115 - closed with the process
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        running = RunningTask(task, process, device)
        self.running.append(running)
        return running

    def _training_command(self, task: RunTask, device: str) -> list[str]:
        config_path = task.run_dir / "run_config.json"
        with open(config_path, "w") as file:
            json.dump(task.config, file, indent=1)
        return [
            self.settings.python,
            "-m",
            "deep.jobs.round2.run_process",
            "--config",
            str(config_path),
            "--pack",
            str(self.settings.pack),
            "--split",
            str(self.settings.split),
            "--out",
            str(task.run_dir),
            "--device",
            device,
        ]

    def finished(self) -> list[tuple[RunningTask, int]]:
        """Remove and return the tasks whose process ended, with their exit codes."""
        ended = [(item, item.process.poll()) for item in self.running]
        ended = [(item, code) for item, code in ended if code is not None]
        for item, _ in ended:
            self.running.remove(item)
        return ended

    def wait_all(self, poll_s: float = 5.0) -> list[tuple[RunningTask, int]]:
        """Block until every running task ended; return them all."""
        done = []
        while self.running:
            done += self.finished()
            time.sleep(poll_s)
        return done

    def terminate(self) -> None:
        """Send SIGTERM to every running task (the walltime trap)."""
        for item in self.running:
            item.process.terminate()


def python_executable() -> str:
    """Return the interpreter running this job (the synced venv's python)."""
    return sys.executable

===== FILE deep/jobs/round2/job.py =====
"""The S2 round 2 node job: pre-flight, smoke, 99 runs in one GPU queue, collection, fill, reports.

Stages log to OUT/stages.jsonl; a resubmit skips finished stages and finished runs (the trainer
resumes the rest from its checkpoints).
"""

import json
import time
from pathlib import Path
from typing import Any

from deep.experiments import round2
from deep.jobs.round2.collection import CollectionRunner
from deep.jobs.round2.fill import FillPlanner
from deep.jobs.round2.gpu_pool import GpuPool, RunningTask, RunTask
from deep.jobs.round2.node_monitor import NodeMonitor
from deep.jobs.round2.pairing import arms_without_clear_win, write_job_pairwise
from deep.jobs.round2.preflight import check_inputs
from deep.jobs.round2.reports import (
    ReportQueue,
    data_table_command,
    reference_command,
    report_command,
)
from deep.jobs.round2.settings import FILL_STOP_BEFORE_END_S, JobSettings
from deep.jobs.round2.smoke import BaseSpeed, SmokeStage, load_packing

POLL_S = 10.0
END_MARGIN_S = 900.0  # a fill run must be expected to end 15 min before the walltime
FILL_CHECK_S = 600.0  # recompute the mid-job pairwise for fill item 1 every 10 min


def merged(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return config with overrides applied one level deep (dicts merged, other values replaced)."""
    result = json.loads(json.dumps(config))
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = {**result[key], **value}
        else:
            result[key] = value
    return result


def task_for(
    config: dict[str, Any], settings: JobSettings, speeds: dict[str, BaseSpeed], kind: str
) -> RunTask:
    """Return the run task: share 1/k of a GPU and expected time from the smoke speeds."""
    config = merged(config, settings.config_overrides)
    speed = speeds.get(config["arch"]) or speeds.get("tcn") or BaseSpeed()
    chosen = [wave for wave in speed.waves if wave["runs_per_gpu"] == speed.chosen_runs_per_gpu]
    packed = chosen[-1]["updates_per_s"] if chosen else []
    updates_per_s = (min(packed) if packed else 0.0) or speed.alone_updates_per_s or 1.0
    expected_s = config["train"]["updates"] / updates_per_s
    run_dir = settings.out / ("runs" if kind == "main" else "fill_runs") / config["name"]
    share = 1.0 / speed.chosen_runs_per_gpu
    return RunTask(config["name"], config, run_dir, share, expected_s, kind)


class Round2Job:
    """One submission of the round 2 job."""

    def __init__(self, settings: JobSettings) -> None:
        from deep.jobs.round2.stage_log import StageLog  # noqa: PLC0415

        self.settings = settings
        self.log = StageLog(settings.out)
        self.monitor = NodeMonitor(settings.out, period_s=2.0 if settings.is_dry else 30.0)
        self.pool = GpuPool(settings)
        self.reports = ReportQueue(settings)
        self.collection = CollectionRunner(settings.collection, self.monitor, self._spare_cores)
        configs = round2.run_configs()
        if settings.run_names:
            configs = [config for config in configs if config["name"] in settings.run_names]
        self.main_configs = {config["name"]: config for config in configs}
        self.fill = FillPlanner(settings.fill.items, settings.out / "runs", self.main_configs)
        self.status: dict[str, dict[str, Any]] = {}

    def run(self) -> int:
        """Run every stage; return 0 when at least one main run finished."""
        self.monitor.start()
        self.log.write("preflight", "start")
        self.log.write("preflight", "done", **check_inputs(self.settings))
        self._start_data_tables()
        speeds = self._smoke()
        if self.settings.smoke_only:
            self.log.write("job", "done", smoke_only=True)
            return 0
        self.collection.start()
        self.log.write(
            "main", "start", runs=len(self.main_configs), collection=self.collection.is_enabled
        )
        self._schedule(speeds)
        self.collection.stop()
        self.log.write("collection", "done")
        return self._finish()

    def _start_data_tables(self) -> None:
        if self.log.is_done("data_tables"):
            return
        data_dir = self.settings.out / "report" / "data"
        self.reports.submit(
            "data_tables", data_table_command(self.settings), data_dir / "report.log"
        )
        reference = reference_command(self.settings)
        if reference is not None:
            log_path = self.settings.out / "report" / "reference_match" / "report.log"
            self.reports.submit("reference_match", reference, log_path)

    def _smoke(self) -> dict[str, BaseSpeed]:
        if self.log.is_done("smoke") and not self.settings.smoke.is_redo:
            return load_packing(self.settings.out)
        templates = {}
        for config in self.main_configs.values():
            tag = config["name"].removeprefix(config["arch"] + "_").rsplit("_s", 1)[0]
            if config["name"].endswith("_s0") and tag in ("base", "K5"):
                templates[config["arch"]] = merged(config, self.settings.config_overrides)
        self.log.write("smoke", "start", bases=sorted(templates))
        speeds = SmokeStage(self.settings, templates, self.monitor).measure(self.collection.start)
        estimate = self._estimate_s(speeds)
        self.log.write(
            "smoke",
            "done",
            packing={base: speed.chosen_runs_per_gpu for base, speed in speeds.items()},
            main_estimate_h=round(estimate / 3600, 2),
        )
        return speeds

    def _estimate_s(self, speeds: dict[str, BaseSpeed]) -> float:
        tasks = [
            task_for(config, self.settings, speeds, "main") for config in self.main_configs.values()
        ]
        gpu_seconds = sum(task.expected_s * task.gpu_share for task in tasks)
        return gpu_seconds / max(len(self.settings.devices), 1)

    def _schedule(self, speeds: dict[str, BaseSpeed]) -> None:
        """One shared queue, slowest first; fill only after every main run is placed."""
        queue = sorted(
            (
                task_for(config, self.settings, speeds, "main")
                for config in self.main_configs.values()
            ),
            key=lambda task: -task.expected_s,
        )
        fill_queue: list[tuple[int, RunTask]] = []
        last_fill_check = 0.0
        is_final_check_done = False
        while queue or fill_queue or self.pool.running or not is_final_check_done:
            if not queue and not fill_queue and not self.pool.running:
                last_fill_check, is_final_check_done = 0.0, True  # one last look for fill work
            for item, code in self.pool.finished():
                self._on_finished(item, code, fill_queue, speeds)
            queue = self._start_from(queue)
            if not queue and time.time() - last_fill_check > FILL_CHECK_S:
                last_fill_check = time.time()
                fill_queue += [
                    (rank, task_for(config, self.settings, speeds, "fill"))
                    for rank, config in self._fill_configs()
                ]
                fill_queue.sort(key=lambda pair: (pair[0], -pair[1].expected_s))
            if not queue:
                fill_queue = self._start_fill(fill_queue)
            self.reports.pump()
            if not queue and not self.pool.running and fill_queue and not self._can_start_fill():
                break
            time.sleep(POLL_S if not self.settings.is_dry else 0.5)
        self.log.write("main", "done", status=self.status)

    def _fill_configs(self) -> list[tuple[int, dict[str, Any]]]:
        configs = self.fill.static_tasks()
        pairs_dir = self.settings.out / "report" / "pairwise_midjob"
        try:
            write_job_pairwise(self.settings.out / "report" / "runs", pairs_dir)
        except Exception as error:  # a failed mid-job pairing skips item 1 for now
            self.log.write("fill", "pairwise_failed", error=f"{type(error).__name__}: {error}")
            return configs
        return configs + self.fill.extra_seed_tasks(arms_without_clear_win(pairs_dir / "wins.csv"))

    def _start_from(self, queue: list[RunTask]) -> list[RunTask]:
        """Start queued main runs while a GPU has room; return those still waiting."""
        waiting = []
        for task in queue:
            device = self.pool.device_for(task)
            if device is None:
                waiting.append(task)
                continue
            self.pool.start(task, device)
            self.log.write(
                "run",
                "start",
                name=task.name,
                device=device,
                kind=task.kind,
                gpu_share=round(task.gpu_share, 3),
                expected_h=round(task.expected_s / 3600, 2),
            )
        return waiting

    def _can_start_fill(self) -> bool:
        left_s = self.settings.walltime_end_s - time.time()
        ceiling = self.settings.collection.ram_ceiling_share
        return left_s > FILL_STOP_BEFORE_END_S and self.monitor.latest.ram_share < ceiling

    def _start_fill(self, fill_queue: list[tuple[int, RunTask]]) -> list[tuple[int, RunTask]]:
        waiting = []
        for rank, task in fill_queue:
            ends_in_time = (
                time.time() + task.expected_s < self.settings.walltime_end_s - END_MARGIN_S
            )
            device = self.pool.device_for(task) if self._can_start_fill() else None
            if device is None or not ends_in_time:
                if ends_in_time:
                    waiting.append((rank, task))
                else:
                    self.log.write(
                        "fill", "skipped", name=task.name, reason="would not end before walltime"
                    )
                continue
            self.pool.start(task, device)
            self.log.write("run", "start", name=task.name, device=device, kind="fill")
        return waiting

    def _on_finished(self, item: RunningTask, code: int, fill_queue: list, speeds: dict) -> None:
        task = item.task
        elapsed_s = round(time.time() - item.start_s, 1)
        self.status[task.name] = dict(
            kind=task.kind, exit_code=code, elapsed_s=elapsed_s, device=item.device
        )
        self.log.write(
            "run", "end", name=task.name, kind=task.kind, exit_code=code, elapsed_s=elapsed_s
        )
        if code != 0 or task.command is not None:
            return
        self.reports.submit_run(task.run_dir)
        long_run = self.fill.long_run_task(task.run_dir, self._long_run_command(task.run_dir))
        if long_run is not None:
            long_run.gpu_share = task.gpu_share
            fill_queue.append((3, long_run))

    def _long_run_command(self, run_dir: Path) -> list[str]:
        out_dir = self.settings.out / "fill_long_run" / run_dir.name
        return [
            self.settings.python,
            "-m",
            "deep.jobs.round2.long_run",
            "--run",
            str(run_dir),
            "--pack",
            str(self.settings.pack),
            "--split",
            str(self.settings.split),
            "--out",
            str(out_dir),
            "--device",
            "DEVICE",
        ]

    def _spare_cores(self) -> int:
        used = (
            len(self.pool.running) * self.settings.threads_per_run
            + self.settings.report_workers
            + 2
        )
        return self.settings.cpu_count - used

    def _finish(self) -> int:
        """Job tables: runs.csv / head_gains.csv over all runs, pairwise per switch, summary."""
        self.reports.wait()
        out = self.settings.out
        for folder, name in ((out / "runs", "job"), (out / "fill_runs", "fill")):
            if folder.exists():
                command = report_command(self.settings, folder, out / "report" / name, ("runs",))
                self.reports.submit(f"tables:{name}", command, out / "report" / name / "report.log")
        results = self.reports.wait()
        pairs = write_job_pairwise(out / "report" / "runs", out / "report" / "job")
        done = [
            name
            for name, entry in self.status.items()
            if entry["kind"] == "main" and entry["exit_code"] == 0
        ]
        summary = dict(
            status=self.status,
            reports=results,
            pairs=pairs,
            peak_gpu_memory_mib=self.monitor.peak_gpu_memory_mib,
        )
        with open(out / "report" / "job_summary.json", "w") as file:
            json.dump(summary, file, indent=1, default=str)
        self.log.write("job", "done", main_done=len(done), main_total=len(self.main_configs))
        self.monitor.stop()
        return 0 if done else 1

===== FILE deep/jobs/round2/long_run.py =====
"""Fill item 4: stream a finished checkpoint over 60 s stitched val_score sequences (D29 check).

usage: python -m deep.jobs.round2.long_run --run RUN_DIR --pack DIR --split split.json --out DIR
           [--device cuda:0]
Writes `long_run_state_norm.csv` (trunk L2 norm per 1 s of sequence time: n, mean, p50, p95) and
`long_run_gain_blocks.csv` (per head and 12 s block: n and gain = model loss - trainer prior loss,
nats per tick; Gaussian heads in physical units, yes/no heads as log loss against the train rate).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

LONG_SEQUENCE_S = 60.0
BLOCK_S = 12.0
EDGE_PROBABILITY = 1e-6


def state_norm_rows(sequence_time_s: np.ndarray, trunk_norm: np.ndarray) -> list[dict]:
    """Return one row per whole second of sequence time: n, mean, p50 and p95 of trunk_norm."""
    seconds = np.floor(sequence_time_s).astype(np.int64)
    rows = []
    for second in np.unique(seconds):
        values = trunk_norm[seconds == second]
        rows.append(
            dict(
                second=int(second),
                n=len(values),
                mean=float(values.mean()),
                p50=float(np.percentile(values, 50)),
                p95=float(np.percentile(values, 95)),
            )
        )
    return rows


def gain_block_rows(predictions: dict, prior: dict, sequence_time_s: np.ndarray) -> list[dict]:
    """Return per head and 12 s block the tick count and the gain over the trainer prior.

    predictions: Y (tick, guess), mu / sigma (tick, Gaussian head), p (tick, yes/no head);
    prior: guesses, kinds, gauss / bern index lists, mean / sd (guess,), base rate (yes/no head,).
    """
    blocks = np.floor(sequence_time_s / BLOCK_S).astype(np.int64)
    rows = []
    for column, guess_index in enumerate(prior["gauss"]):
        truth = predictions["Y"][:, guess_index]
        mean, sigma = predictions["mu"][:, column], predictions["sigma"][:, column]
        model_loss = 0.5 * np.log(2 * np.pi * sigma**2) + (truth - mean) ** 2 / (2 * sigma**2)
        prior_sd = prior["sd"][guess_index]
        prior_loss = 0.5 * np.log(2 * np.pi * prior_sd**2) + (
            truth - prior["mean"][guess_index]
        ) ** 2 / (2 * prior_sd**2)
        rows += _block_rows(prior["guesses"][guess_index], blocks, truth, model_loss - prior_loss)
    for column, guess_index in enumerate(prior["bern"]):
        truth = predictions["Y"][:, guess_index]
        probability = np.clip(predictions["p"][:, column], EDGE_PROBABILITY, 1 - EDGE_PROBABILITY)
        rate = float(np.clip(prior["base"][column], EDGE_PROBABILITY, 1 - EDGE_PROBABILITY))
        model_loss = -(truth * np.log(probability) + (1 - truth) * np.log(1 - probability))
        prior_loss = -(truth * np.log(rate) + (1 - truth) * np.log(1 - rate))
        rows += _block_rows(prior["guesses"][guess_index], blocks, truth, model_loss - prior_loss)
    return rows


def _block_rows(head: str, blocks: np.ndarray, truth: np.ndarray, gain: np.ndarray) -> list[dict]:
    is_finite = np.isfinite(truth) & np.isfinite(gain)
    rows = []
    for block in np.unique(blocks):
        selected = is_finite & (blocks == block)
        start_s = int(block * BLOCK_S)
        rows.append(
            dict(
                head=head,
                block=f"{start_s}-{start_s + int(BLOCK_S)}",
                n=int(selected.sum()),
                gain=float(gain[selected].mean()) if selected.any() else "",
            )
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows (dicts with the same keys) as a CSV file."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["empty"])
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    """Re-predict one finished run on 60 s stitched val_score sequences and write the tables."""
    parser = argparse.ArgumentParser()
    for name in ("--run", "--pack", "--split", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args(argv)
    import torch  # noqa: PLC0415 - torch loads in this process only

    from deep.training import preparation, sources  # noqa: PLC0415
    from deep.training.prediction import PredictionOptions  # noqa: PLC0415
    from deep.training.run_config import StitchSettings  # noqa: PLC0415
    from deep.training.stitched_prediction import predict_stitched  # noqa: PLC0415

    run_dir, out_dir = Path(arguments.run), Path(arguments.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "run_config.json") as file:
        config = json.load(file)
    source = sources.PackedSource(arguments.pack, arguments.split, verify_hashes=False)
    prep = preparation.prepare(source, config, arguments.device)
    model, _, _ = preparation.build_model(prep, config)
    checkpoint = torch.load(run_dir / "checkpoint" / "final.pt", map_location=arguments.device)
    model.load_state_dict(checkpoint["state_dict"])
    long_sequences = StitchSettings(True, LONG_SEQUENCE_S, LONG_SEQUENCE_S, BLOCK_S, 1, 0)
    options = PredictionOptions("fp32", 32, prep.stride)
    predictions, metadata = predict_stitched(
        model, prep.stores["val_score"], long_sequences, options
    )
    write_csv(
        out_dir / "long_run_state_norm.csv",
        state_norm_rows(metadata["sequence_time_s"], metadata["trunk_norm"]),
    )
    prior = dict(
        guesses=prep.guesses, gauss=prep.g, bern=prep.b, mean=prep.y_m, sd=prep.y_s, base=prep.base
    )
    write_csv(
        out_dir / "long_run_gain_blocks.csv",
        gain_block_rows(predictions, prior, metadata["sequence_time_s"]),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

===== FILE deep/jobs/round2/node_monitor.py =====
"""Node telemetry for the round 2 job: GPU memory and use, RAM, CPU load, every 30 s."""

import csv
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

SAMPLE_PERIOD_S = 30.0
GPU_QUERY = "index,memory.used,memory.total,utilization.gpu"


@dataclass
class GpuSample:
    """One nvidia-smi reading of one GPU (MiB, percent)."""

    index: int
    memory_used_mib: float
    memory_total_mib: float
    utilisation_percent: float


@dataclass
class NodeSnapshot:
    """The latest node reading, read by the scheduler and the collection guard."""

    time_s: float = 0.0
    ram_share: float = 0.0
    load_1min: float = 0.0
    gpus: list[GpuSample] = field(default_factory=list)


def ram_share() -> float:
    """Return the used share of node RAM: (MemTotal - MemAvailable) / MemTotal (/proc/meminfo)."""
    values = {}
    with open("/proc/meminfo") as file:
        for line in file:
            name, amount = line.split(":", 1)
            values[name] = float(amount.split()[0])
    return 1.0 - values["MemAvailable"] / values["MemTotal"]


def gpu_samples() -> list[GpuSample]:
    """Return one sample per GPU, or [] where nvidia-smi is missing (CPU dry runs)."""
    try:
        text = subprocess.run(
            ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    samples = []
    for line in text.strip().splitlines():
        index, used, total, utilisation = (part.strip() for part in line.split(","))
        samples.append(GpuSample(int(index), float(used), float(total), float(utilisation)))
    return samples


class NodeMonitor:
    """Background sampler: writes telemetry/node.csv and gpu.csv, keeps the latest snapshot."""

    def __init__(self, out_dir: Path, period_s: float = SAMPLE_PERIOD_S) -> None:
        self.directory = out_dir / "telemetry"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.period_s = period_s
        self.latest = NodeSnapshot()
        self.peak_gpu_memory_mib: dict[int, float] = {}
        self.peak_ram_share = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        """Take a first sample now, then sample every period in the background."""
        self.sample()
        self._thread.start()

    def stop(self) -> None:
        """End the sampler thread."""
        self._stop.set()

    def reset_peaks(self) -> None:
        """Forget the GPU memory and RAM peaks (the smoke stage measures one packing at a time)."""
        self.peak_gpu_memory_mib = {}
        self.peak_ram_share = 0.0

    def sample(self) -> NodeSnapshot:
        """Read the node once, append it to the CSV files and return it."""
        snapshot = NodeSnapshot(time.time(), ram_share(), os.getloadavg()[0], gpu_samples())
        self.latest = snapshot
        self.peak_ram_share = max(self.peak_ram_share, snapshot.ram_share)
        _append(
            self.directory / "node.csv",
            ["time_s", "ram_share", "load_1min"],
            [round(snapshot.time_s, 1), round(snapshot.ram_share, 4), snapshot.load_1min],
        )
        for gpu in snapshot.gpus:
            peak = self.peak_gpu_memory_mib.get(gpu.index, 0.0)
            self.peak_gpu_memory_mib[gpu.index] = max(peak, gpu.memory_used_mib)
            _append(
                self.directory / "gpu.csv",
                ["time_s", "gpu", "memory_used_mib", "memory_total_mib", "utilisation_percent"],
                [
                    round(snapshot.time_s, 1),
                    gpu.index,
                    gpu.memory_used_mib,
                    gpu.memory_total_mib,
                    gpu.utilisation_percent,
                ],
            )
        return snapshot

    def _loop(self) -> None:
        while not self._stop.wait(self.period_s):
            self.sample()


def _append(path: Path, header: list[str], row: list) -> None:
    is_new = not path.exists()
    with open(path, "a", newline="") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(header)
        writer.writerow(row)

===== FILE deep/jobs/round2/pairing.py =====
"""Pair each switch with its own base from the per-run step 4 folders, without re-scoring."""

import csv
import json
from pathlib import Path

from deep.standard_report.pairwise import RunScores, write_pairwise


def scored_runs(report_runs_dir: Path) -> list[RunScores]:
    """Return every per-run step 4 folder that wrote its repredict summary."""
    runs = []
    for summary_path in sorted(report_runs_dir.glob("*/repredict_summary.json")):
        with open(summary_path) as file:
            runs.append(RunScores(summary_path.parent, json.load(file)))
    return runs


def own_bases(runs: list[RunScores]) -> dict[str, str]:
    """Map `<arch>_<tag>` to `<arch>_base` for every arm whose base was scored too."""
    arms = {run.summary["arm"] for run in runs}
    bases = {}
    for arm in arms:
        architecture, _, tag = arm.rpartition("_")
        if tag != "base" and f"{architecture}_base" in arms:
            bases[arm] = f"{architecture}_base"
    return bases


def write_job_pairwise(report_runs_dir: Path, out_dir: Path) -> dict[str, str]:
    """Write pairwise.csv and wins.csv (2-SE rule, 3 seeds) of the scored runs; return the pairs."""
    runs = scored_runs(report_runs_dir)
    bases = own_bases(runs)
    out_dir.mkdir(parents=True, exist_ok=True)
    if bases:
        write_pairwise(out_dir, runs, bases)
    return bases


def arms_without_clear_win(wins_path: Path) -> list[str]:
    """Return switch arms with three seeds and no head that wins on all three (fill item 1).

    The brief says "within 2 SE of its base"; with one row per head and slice, the job reads it as:
    no head wins on all three seeds (open question in REPORTS.md).
    """
    if not wins_path.exists():
        return []
    has_win: dict[str, bool] = {}
    with open(wins_path) as file:
        for row in csv.DictReader(file):
            if row["seeds_present"] != "3" or row["all_three_seeds_win"] == "":
                continue
            is_win = row["all_three_seeds_win"] == "True"
            has_win[row["arm"]] = has_win.get(row["arm"], False) or is_win
    return sorted(arm for arm, is_win in has_win.items() if not is_win)

===== FILE deep/jobs/round2/preflight.py =====
"""Pre-flight of the round 2 job: the pack and split against the KNOWN totals, GPUs, disk.

Lesson of 26 Nov: a pack check compares with the known numbers, not only with the split.
"""

import shutil

from deep.jobs.round2.settings import JobSettings

KNOWN_SET_EPISODES = {"val_score": 2102, "val_heldout": 3755}  # job 812102, split f3282695...
KNOWN_OPEN_EPISODES = 24_779  # job 812917: the pack without its sealed test shard (16 folders)
MIN_FREE_DISK_GB = 50.0


class PreflightError(RuntimeError):
    """An input does not match what the round 2 job was planned on."""


def check_inputs(settings: JobSettings) -> dict:
    """Return the checked counts; raise PreflightError on a mismatch (dry runs skip totals)."""
    from deep.training import sources  # noqa: PLC0415 - numpy-only, but keep the job import light

    source = sources.PackedSource(settings.pack, settings.split)
    counts = {name: len(episodes) for name, episodes in source.sets.items()}
    pack_episodes = len(source.view)
    free_gb = shutil.disk_usage(settings.out).free / 1e9
    record = dict(
        sets=counts,
        pack_episodes=pack_episodes,
        split_hash=source.split_id,
        free_disk_gb=round(free_gb, 1),
        devices=list(settings.devices),
    )
    if settings.is_dry:
        return record
    problems = [
        f"{name}: {counts.get(name)} episodes, expected {expected}"
        for name, expected in KNOWN_SET_EPISODES.items()
        if counts.get(name) != expected
    ]
    if pack_episodes != KNOWN_OPEN_EPISODES:
        problems.append(
            f"pack (test shard sealed): {pack_episodes} episodes, expected {KNOWN_OPEN_EPISODES}"
        )
    if free_gb < MIN_FREE_DISK_GB:
        problems.append(f"free disk {free_gb:.0f} GB < {MIN_FREE_DISK_GB:.0f} GB")
    problems += _gpu_problems(settings)
    if problems:
        raise PreflightError("; ".join(problems))
    return record


def _gpu_problems(settings: JobSettings) -> list[str]:
    import torch  # noqa: PLC0415

    wanted = [device for device in settings.devices if device.startswith("cuda")]
    if len(wanted) > torch.cuda.device_count():
        return [f"{len(wanted)} GPUs requested, {torch.cuda.device_count()} visible"]
    return []

===== FILE deep/jobs/round2/reports.py =====
"""The round 2 job's CPU reports: data tables once, per-run tables, the job tables at the end.

All of them call `python -m deep.standard_report` (D26: the same code after every training) in
their own processes, so a failing report never stops the training.
"""

import csv
import json
import subprocess
from collections import deque
from pathlib import Path

from deep.jobs.round2.settings import JobSettings

DATA_STEPS = ("priors", "label_stats", "kinematic", "hand_stores", "ridge")
REFERENCE_STEPS = ("priors", "label_stats", "kinematic", "hand_stores", "ridge")


def report_command(
    settings: JobSettings, folder: Path, out_dir: Path, steps: tuple[str, ...]
) -> list[str]:
    """Return the standard report command for a run or job folder."""
    command = [
        settings.python,
        "-m",
        "deep.standard_report",
        str(folder),
        "--out",
        str(out_dir),
        "--data",
        str(settings.pack),
        "--split",
        str(settings.split),
        "--device",
        "cpu",
        "--steps",
        *steps,
    ]
    prior = settings.out / "report" / "data" / "priors.csv"
    if "step4" in steps and prior_covers(prior, folder / "DONE.json"):
        command += ["--prior", str(prior)]
    return command


def prior_covers(prior_path: Path, done_path: Path) -> bool:
    """Return True when the job's priors.csv has every guess of the run (else step 4 fits one)."""
    if not prior_path.exists() or not done_path.exists():
        return False
    with open(prior_path) as file:
        heads = {row["head"] for row in csv.DictReader(file)}
    with open(done_path) as file:
        return set(json.load(file).get("guesses", [])) <= heads


def data_table_command(settings: JobSettings) -> list[str]:
    """Return the once-per-job data tables (prior, label stats, baselines) on the same split."""
    data = settings.collect_root or settings.pack
    return [
        settings.python,
        "-m",
        "deep.standard_report",
        str(settings.out / "runs"),
        "--out",
        str(settings.out / "report" / "data"),
        "--data",
        str(data),
        "--split",
        str(settings.split),
        "--steps",
        *DATA_STEPS,
        "--workers",
        "4",
    ]


def reference_command(settings: JobSettings) -> list[str] | None:
    """Return the full-data match against the design session's CSVs, or None without inputs."""
    if settings.reference_dir is None or settings.collect_root is None:
        return None
    return [
        settings.python,
        "-m",
        "deep.standard_report.check_reference",
        "data",
        "--data",
        str(settings.collect_root),
        "--split",
        str(settings.reference_dir / "split.json"),
        "--reference",
        str(settings.reference_dir),
        "--out",
        str(settings.out / "report" / "reference_match"),
        "--steps",
        *REFERENCE_STEPS,
    ]


def pair_arguments(run_names: list[str]) -> list[str]:
    """Return `--pair ARM_TAG=ARM_base` for every switch or control whose base is in the job."""
    arms = {name.rsplit("_s", 1)[0] for name in run_names}
    pairs = []
    for arm in sorted(arms):
        architecture, _, tag = arm.rpartition("_")
        base = f"{architecture}_base"
        if tag != "base" and base in arms:
            pairs += ["--pair", f"{arm}={base}"]
    return pairs


class ReportQueue:
    """Run report commands on the CPU, at most `workers` at a time, in submission order."""

    def __init__(self, settings: JobSettings) -> None:
        self.settings = settings
        self.pending: deque[tuple[str, list[str], Path]] = deque()
        self.running: list[tuple[str, subprocess.Popen]] = []
        self.results: dict[str, int] = {}

    def submit(self, name: str, command: list[str], log_path: Path) -> None:
        """Queue one report; it starts when a worker is free."""
        self.pending.append((name, command, log_path))
        self.pump()

    def submit_run(self, run_dir: Path) -> None:
        """Queue the per-run tables (run table and step 4 slices) of a finished run."""
        out_dir = self.settings.out / "report" / "runs" / run_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        command = report_command(self.settings, run_dir, out_dir, ("runs", "step4"))
        self.submit(f"run:{run_dir.name}", command, out_dir / "report.log")

    def pump(self) -> None:
        """Collect finished reports and start queued ones."""
        for name, process in list(self.running):
            if process.poll() is not None:
                self.results[name] = process.returncode
                self.running.remove((name, process))
        while self.pending and len(self.running) < self.settings.report_workers:
            name, command, log_path = self.pending.popleft()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            self.running.append((name, process))

    def wait(self) -> dict[str, int]:
        """Block until every queued report ended; return {name: exit code}."""
        while self.pending or self.running:
            self.pump()
            if self.running:
                self.running[0][1].wait()
        return self.results

===== FILE deep/jobs/round2/run_process.py =====
"""One training run in its own process (own RNG, own CUDA context): the job's unit of work.

usage: python -m deep.jobs.round2.run_process --config run.json --pack DIR --split split.json
           --out RUN_DIR --device cuda:0
A run with a valid DONE.json is skipped; otherwise the trainer resumes from its checkpoints.
"""

import argparse
import json
import sys
from pathlib import Path


def is_finished(run_dir: Path) -> bool:
    """Return True when the run wrote DONE.json with status done."""
    done_path = run_dir / "DONE.json"
    if not done_path.exists():
        return False
    with open(done_path) as file:
        return json.load(file).get("status") == "done"


def main(argv: list[str] | None = None) -> int:
    """Train one config; return 0 when its DONE.json is written."""
    parser = argparse.ArgumentParser()
    for name in ("--config", "--pack", "--split", "--out", "--device"):
        parser.add_argument(name, required=True)
    arguments = parser.parse_args(argv)
    run_dir = Path(arguments.out)
    if is_finished(run_dir):
        print(f"skip {run_dir.name}: DONE", flush=True)
        return 0
    from deep.training import sources, trainer  # noqa: PLC0415 - torch loads in the child only

    with open(arguments.config) as file:
        config = json.load(file)
    source = sources.PackedSource(arguments.pack, arguments.split, verify_hashes=False)
    trainer.train_run(config, source, run_dir, arguments.device)
    return 0 if is_finished(run_dir) else 1


if __name__ == "__main__":
    sys.exit(main())

===== FILE deep/jobs/round2/settings.py =====
"""Settings of the S2 round 2 node job (brief_s2_round2.md sections B, B2, B3)."""

from dataclasses import dataclass, field
from pathlib import Path

SPEED_FLOOR_SHARE = 0.70  # a packed run keeps >= 70 % of its alone speed (B, B3)
RAM_CEILING_SHARE = 0.85  # default: node RAM stays under 85 % (B3); job option --ram-ceiling
GPU_MEMORY_CEILING_SHARE = 0.90  # packing stops before 90 % of a GPU's memory
FILL_STOP_BEFORE_END_S = 3600.0  # no new fill item in the last hour (B3)
SMOKE_BASES = ("tcn_store", "tcn", "lru", "attn_full")  # attn_full = K5 on 60 s sequences
MAIN_UPDATES = 69_660  # 3x the screen's 23,220 (D31)


@dataclass(frozen=True)
class SmokeSettings:
    """Short stitched runs that measure speed and memory per base, alone and packed."""

    updates: int = 300
    log_every: int = 50
    max_runs_per_gpu: int = 8
    packing_rule: str = "throughput"  # or "speed_floor" (brief B: >= 70 % of alone speed)
    probe_counts: tuple[int, ...] = ()  # runs per GPU to measure; () = 1, 2, ... max_runs_per_gpu
    is_redo: bool = False  # measure again although an earlier submission finished the smoke stage


@dataclass(frozen=True)
class CollectionSettings:
    """Round 3 collection on the spare cores; off when `command_prefix` is empty."""

    command_prefix: tuple[str, ...] = ()
    out_dir: Path | None = None
    episodes_per_batch: int = 399  # a multiple of matched-worlds K = 3
    max_failed_batches: int = 5  # consecutive failures stop the collection (no busy loop)
    target_episodes: int = 0  # 0 = until the main training ends
    first_seed: int = 300_000
    niceness: int = 10
    ram_ceiling_share: float = RAM_CEILING_SHARE  # pause above, resume 5 points below


@dataclass(frozen=True)
class FillSettings:
    """Which B3 fill items may start (the user may strike any before the job)."""

    items: tuple[str, ...] = ("extra_seeds", "other_arms", "lru_6x", "long_run_stress")


@dataclass(frozen=True)
class JobSettings:
    """Everything the round 2 job reads; built once from the command line."""

    pack: Path
    split: Path
    out: Path
    devices: tuple[str, ...]
    cpu_count: int
    walltime_end_s: float  # epoch seconds when the scheduler kills the job
    python: str
    reference_dir: Path | None = None  # design CSVs for the full-data reference match
    collect_root: Path | None = None  # s2_collect_* folders for the data tables
    threads_per_run: int = 2
    report_workers: int = 2
    smoke: SmokeSettings = SmokeSettings()
    collection: CollectionSettings = CollectionSettings()
    fill: FillSettings = FillSettings()
    is_dry: bool = False
    smoke_only: bool = False
    run_names: tuple[str, ...] = field(default_factory=tuple)  # empty = every main run
    config_overrides: dict = field(default_factory=dict)  # dry runs: tiny nets and budgets

===== FILE deep/jobs/round2/smoke.py =====
"""Smoke stage: speed and memory of each base alone and packed k per GPU (B, B3).

A base is packed k per GPU while the total speed (k x the slowest packed run) still rises and the
GPU stays under 90 % memory (rule "throughput", user 27 Nov: full GPU capacity); rule
"speed_floor" is brief B's line (each packed run >= 70 % of its alone speed). Alone speeds are
measured before the collection starts; packed speeds with it running, so the chosen packing
already includes the collection's load.
"""

import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deep.jobs.round2.gpu_pool import GpuPool, RunTask
from deep.jobs.round2.node_monitor import NodeMonitor
from deep.jobs.round2.settings import (
    GPU_MEMORY_CEILING_SHARE,
    SMOKE_BASES,
    SPEED_FLOOR_SHARE,
    JobSettings,
)


@dataclass
class BaseSpeed:
    """Measured speed of one base: alone, per packing, and the packing chosen."""

    alone_updates_per_s: float = 0.0
    chosen_runs_per_gpu: int = 1
    best_total_updates_per_s: float = 0.0  # runs per GPU x the slowest packed run's speed
    waves: list[dict[str, Any]] = field(default_factory=list)


def run_speed(run_dir: Path) -> tuple[float, float]:
    """Return (median updates/s after the first log step, peak gpu_mem_mb) from metrics.jsonl."""
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return 0.0, 0.0
    with open(path) as file:
        records = [json.loads(line) for line in file if line.strip()]
    speeds = [record["updates_per_s"] for record in records[1:] or records]
    memory = [record.get("gpu_mem_mb") or 0.0 for record in records]
    return (statistics.median(speeds) if speeds else 0.0), (max(memory) if memory else 0.0)


def smoke_config(template: dict[str, Any], name: str, settings: JobSettings) -> dict[str, Any]:
    """Return the template run config shortened to the smoke budget under a new name."""
    config = json.loads(json.dumps(template))
    config["name"] = name
    config["train"]["updates"] = settings.smoke.updates
    config["train"]["log_every"] = settings.smoke.log_every
    return config


class SmokeStage:
    """Measure every smoke base on the node; write OUT/smoke/packing.json."""

    def __init__(
        self, settings: JobSettings, templates: dict[str, dict], monitor: NodeMonitor
    ) -> None:
        self.settings, self.templates, self.monitor = settings, templates, monitor
        self.directory = settings.out / "smoke" / time.strftime("%Y%m%d_%H%M%S")
        self.speeds = {base: BaseSpeed() for base in SMOKE_BASES if base in templates}

    def measure(self, start_collection: Callable[[], None]) -> dict[str, BaseSpeed]:
        """Alone speeds first (if probed), then start the collection, then the packings per base."""
        bases = list(self.speeds)
        smoke = self.settings.smoke
        counts = sorted(smoke.probe_counts or range(1, smoke.max_runs_per_gpu + 1))
        if counts[0] == 1:
            for pair in _pairs(bases, len(self.settings.devices)):
                self._wave({base: 1 for base in pair})
            counts = counts[1:]
        start_collection()
        open_bases = bases
        for runs_per_gpu in counts:
            if not open_bases:
                break
            for pair in _pairs(open_bases, len(self.settings.devices)):
                self._wave({base: runs_per_gpu for base in pair})
            open_bases = [
                base for base in open_bases if self.speeds[base].chosen_runs_per_gpu == runs_per_gpu
            ]
        self._write()
        return self.speeds

    def _wave(self, packing: dict[str, int]) -> None:
        """Run k copies of each base, one base per GPU, at the same time; record the result."""
        pool = GpuPool(self.settings)
        self.monitor.reset_peaks()
        tasks = {}
        for device, (base, count) in zip(self.settings.devices, packing.items(), strict=False):
            for copy_index in range(count):
                name = f"{base}_k{count}_{copy_index}"
                task = RunTask(
                    name,
                    smoke_config(self.templates[base], name, self.settings),
                    self.directory / name,
                    kind="smoke",
                )
                pool.start(task, device)
                tasks.setdefault(base, []).append((task, device))
        pool.wait_all()
        self.monitor.sample()
        for base, items in tasks.items():
            self._record(base, len(items), items)

    def _record(self, base: str, count: int, items: list[tuple[RunTask, str]]) -> None:
        speeds = [run_speed(task.run_dir)[0] for task, _ in items]
        device_index = int(items[0][1].split(":")[-1]) if ":" in items[0][1] else 0
        peak_mib = self.monitor.peak_gpu_memory_mib.get(device_index, 0.0)
        total_mib = next(
            (gpu.memory_total_mib for gpu in self.monitor.latest.gpus if gpu.index == device_index),
            0.0,
        )
        record = self.speeds[base]
        if count == 1:
            record.alone_updates_per_s = speeds[0]
        total_updates_per_s = count * min(speeds) if speeds else 0.0
        floor = SPEED_FLOOR_SHARE * record.alone_updates_per_s
        if self.settings.smoke.packing_rule == "throughput":  # user, 27 Nov: full GPU capacity
            is_fast_enough = total_updates_per_s > record.best_total_updates_per_s
        else:  # brief B: every packed run keeps >= 70 % of its alone speed
            is_fast_enough = bool(speeds) and min(speeds) >= floor and min(speeds) > 0
        has_memory = not total_mib or peak_mib <= GPU_MEMORY_CEILING_SHARE * total_mib
        has_ram = self.monitor.peak_ram_share <= self.settings.collection.ram_ceiling_share
        if count == 1 or (is_fast_enough and has_memory and has_ram):
            record.chosen_runs_per_gpu = count
            record.best_total_updates_per_s = total_updates_per_s
        record.waves.append(
            dict(
                runs_per_gpu=count,
                updates_per_s=speeds,
                peak_memory_mib=peak_mib,
                total_memory_mib=total_mib,
                is_fast_enough=is_fast_enough,
                has_memory=has_memory,
                has_ram=has_ram,
                peak_ram_share=round(self.monitor.peak_ram_share, 4),
                ram_share=self.monitor.latest.ram_share,
            )
        )

    def _write(self) -> None:
        packing = {base: vars(speed) for base, speed in self.speeds.items()}
        self.directory.mkdir(parents=True, exist_ok=True)
        for path in (self.directory / "packing.json", self.settings.out / "smoke" / "packing.json"):
            with open(path, "w") as file:
                json.dump(packing, file, indent=1)


def _pairs(bases: list[str], device_count: int) -> list[list[str]]:
    """Group bases so each wave puts one base on each device."""
    return [bases[start : start + device_count] for start in range(0, len(bases), device_count)]


def load_packing(out_dir: Path) -> dict[str, BaseSpeed]:
    """Read the last smoke stage's packing.json (resubmit after a finished smoke stage)."""
    with open(out_dir / "smoke" / "packing.json") as file:
        return {base: BaseSpeed(**values) for base, values in json.load(file).items()}

===== FILE deep/jobs/round2/stage_log.py =====
"""Append-only job log (`stages.jsonl`) that makes every stage resumable."""

import json
import time
from pathlib import Path
from typing import Any


class StageLog:
    """One JSON line per event; a stage whose `done` line exists is skipped on resubmit."""

    def __init__(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.path = out_dir / "stages.jsonl"

    def write(self, stage: str, event: str, **details: Any) -> None:  # noqa: ANN401
        """Append one event with a wall-clock time stamp (seconds since the epoch)."""
        record = {"time_s": round(time.time(), 1), "stage": stage, "event": event, **details}
        with open(self.path, "a") as file:
            file.write(json.dumps(record, default=str) + "\n")
        print(json.dumps(record, default=str), flush=True)

    def is_done(self, stage: str) -> bool:
        """Return True when the stage logged `done` in this or an earlier submission."""
        return any(
            record["stage"] == stage and record["event"] == "done" for record in self.records()
        )

    def records(self) -> list[dict[str, Any]]:
        """Return every logged event, oldest first."""
        if not self.path.exists():
            return []
        with open(self.path) as file:
            return [json.loads(line) for line in file if line.strip()]

===== FILE deep/jobs/gpu_process.py =====
"""One spawned process per card: the worker main loop and ProcWorker, which routes its results."""

import contextlib
import itertools
import multiprocessing as mp
import os
import queue
import threading
import traceback
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from deep.jobs.worker_spec import WorkerOptions, WorkerSpec, resolve, run_one

TRACE_FRAMES = 5
ROUTE_POLL_S = 0.5


def error_message(request_id: int, error: Exception) -> dict[str, Any]:
    """Return the result message of a failed request (error text and the last trace frames)."""
    return {
        "id": request_id,
        "ok": False,
        "error": f"{type(error).__name__}: {error}",
        "trace": traceback.format_exc(limit=TRACE_FRAMES),
    }


def worker_main(spec: WorkerSpec, requests: mp.Queue, results: mp.Queue) -> None:
    """Run in the spawned process: load the data once, then run each request in a thread."""
    os.environ.update(spec.env)
    device, options = spec.options.device, spec.options
    loaded = {"trainer": None, "view": None}

    def run(request_id: int, config: dict, out_dir: str) -> None:
        try:
            result = run_one(loaded["trainer"], config, loaded["view"], out_dir, device)
            results.put({"id": request_id, "ok": True, "out": str(result)})
        except Exception as error:  # reported to the scheduler, the worker goes on
            results.put(error_message(request_id, error))

    while True:
        message = requests.get()
        if message["op"] == "quit":
            return
        if message["op"] == "load":
            try:
                loaded["trainer"] = resolve(options.trainer)
                if loaded["view"] is None:
                    loaded["view"], info = resolve(options.loader)(spec.data, device)
                else:
                    info = {"ok": True, "note": "already resident"}
                results.put({"id": message["id"], "ok": True, "out": info})
            except Exception as error:  # reported to the scheduler (RES fails)
                results.put(error_message(message["id"], error))
        elif message["op"] == "run":
            if loaded["trainer"] is None:
                results.put({"id": message["id"], "ok": False, "error": "run before load"})
                continue
            arguments = (message["id"], message["cfg"], message["out_dir"])
            threading.Thread(target=run, args=arguments, daemon=True).start()


class ProcWorker:
    """A spawned process holding one card; requests by queue, results routed to Futures."""

    _ids = itertools.count()

    def __init__(self, spec: WorkerSpec) -> None:
        process_context = mp.get_context("spawn")
        self.gpu = spec.gpu
        self.req, self.res = process_context.Queue(), process_context.Queue()
        env = dict(spec.env)
        device = spec.options.device
        if device is None:
            # The process sees only its card, as cuda:0 (set before torch loads).
            env.setdefault("CUDA_VISIBLE_DEVICES", str(spec.gpu))
            device = "cuda:0"
        self.device = device
        options = WorkerOptions(device, spec.options.trainer, spec.options.loader)
        process_spec = WorkerSpec(spec.gpu, spec.data, options, env)
        self.proc = process_context.Process(
            target=worker_main,
            args=(process_spec, self.req, self.res),
            daemon=True,
            name=f"s2gpu{spec.gpu}",
        )
        self.proc.start()
        self.futs = {}
        self._alive = True
        threading.Thread(target=self._route, daemon=True).start()

    def _fail_waiting(self) -> None:
        """Fail every Future still waiting: the worker process died."""
        for future in self.futs.values():
            if not future.done():
                message = f"GPU {self.gpu} worker died (exit {self.proc.exitcode})"
                future.set_exception(RuntimeError(message))

    def _route(self) -> None:
        while self._alive:
            try:
                message = self.res.get(timeout=ROUTE_POLL_S)
            except queue.Empty:
                if not self.proc.is_alive():
                    self._fail_waiting()
                    return
                continue
            future = self.futs.pop(message["id"], None)
            if future is None:
                continue
            if message["ok"]:
                future.set_result(message["out"])
            else:
                error_text = message["error"] + "\n" + message.get("trace", "")
                future.set_exception(RuntimeError(error_text))

    def _send(self, operation: str, **fields: object) -> Future:
        request_id = next(self._ids)
        future = Future()
        self.futs[request_id] = future
        self.req.put({"op": operation, "id": request_id, **fields})
        return future

    def load(self) -> dict[str, Any]:
        """Load the data in the worker process; return the loader's info."""
        return self._send("load").result()

    def submit(self, config: dict, out_dir: str | Path) -> Future:
        """Send one run to the worker process; return its Future."""
        return self._send("run", cfg=config, out_dir=str(out_dir))

    def close(self, timeout_s: float = 10) -> None:
        """Ask the process to quit; terminate it after timeout_s."""
        self._alive = False
        with contextlib.suppress(OSError, ValueError):  # the queue is gone with a dead process
            self.req.put({"op": "quit"})
        self.proc.join(timeout_s)
        if self.proc.is_alive():
            self.proc.terminate()

===== FILE deep/jobs/gpu_worker.py =====
"""GPU workers for S2 job 1 (contract E).

One process per GPU (or several, as MPS clients), the data resident once per process, many runs side
by side, each on its own CUDA stream with its own model, optimiser and RNG state.

The trainer is reached through one adapter, so integration only has to point TRAINER at it
(contract C):
    train_run(config, data_view, out_dir, device, stream=None)
        -> run dir with DONE.json, metrics.jsonl, val_pred.npz
The data loader (LOADER) opens the pack once per process: trainer.resident(view, device) when the
trainer has it (the GPU copy of what training reads: seen frames, labels, masks, offsets), else the
memory-mapped PackedView.

Pool(gpus, ...) starts the processes (spawn: CUDA_VISIBLE_DEVICES is set before torch loads, so each
process sees one card as cuda:0). local_pool runs the same API in this process (CPU tests, device
"cpu").
"""

import importlib
import itertools
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from deep.jobs.gpu_process import ProcWorker
from deep.jobs.worker_spec import (
    LOADER,
    TRAINER,
    WorkerOptions,
    WorkerSpec,
    resolve,
    run_one,
)

__all__ = ["LOADER", "TRAINER", "Pool", "WorkerOptions", "default_loader", "local_pool"]
DEFAULT_SETS = ("train", "val_fit", "val_score", "val_heldout")


def set_counts(view: Any, sets: tuple[str, ...]) -> dict[str, int]:  # noqa: ANN401 - PackedView
    """Return the number of episodes of each set in a packed view."""
    return {
        set_name: sum(
            1 for episode_index in view.episode_indices if view.set_of(episode_index) == set_name
        )
        for set_name in sets
    }


def default_loader(
    data: str | Path, device: str, sets: tuple[str, ...] = DEFAULT_SETS
) -> tuple[Any, dict[str, Any]]:
    """Open the pack once (SHA-256 of every mapped file checked); return (view, info).

    The view is trainer.resident(view, device) when the trainer module has it.
    """
    from deep.data import pack  # noqa: PLC0415 - loaded in the worker process

    view = pack.open_packed(data, sets=sets, verify_hashes=True)
    info = {
        "ok": True,
        "rows": int(view.row_count),
        "episodes": int(len(view)),
        "hashes": "verified",
        "views": set_counts(view, sets),
    }
    try:
        trainer_module = importlib.import_module(TRAINER.split(":")[0])
        if hasattr(trainer_module, "resident"):
            view = trainer_module.resident(view, device)
            info["resident"] = "trainer.resident"
            info.update(getattr(view, "sizes", {}) or {})
    except ImportError:
        info["resident"] = "memmap (no trainer module)"
    return view, info


class LocalWorker:
    """One worker in this process (CPU tests, the dry run): data loaded once, runs in threads."""

    def __init__(self, spec: WorkerSpec) -> None:
        self.gpu, self.data = spec.gpu, spec.data
        self.device = spec.options.device or "cpu"
        self.trainer, self.loader = spec.options.trainer, spec.options.loader
        self.view, self.info = None, None
        self._lock = threading.Lock()

    def load(self) -> dict[str, Any]:
        """Load the data once; return the loader's info."""
        with self._lock:
            if self.view is None:
                self.view, self.info = resolve(self.loader)(self.data, self.device)
        return dict(self.info)

    def submit(self, config: dict, out_dir: str | Path) -> Future:
        """Start one run in a thread; return its Future."""
        if self.view is None:
            self.load()
        future = Future()

        def run() -> None:
            try:
                trainer = resolve(self.trainer)
                future.set_result(run_one(trainer, config, self.view, str(out_dir), self.device))
            except Exception as error:  # the error reaches the caller through the Future
                future.set_exception(error)

        threading.Thread(target=run, daemon=True).start()
        return future

    def close(self) -> None:
        """Nothing to close in this process."""


class Pool:
    """Workers per card (procs_per_gpu > 1 = MPS clients, runs spread round robin).

    run() blocks one scheduler thread until its run ends; on the stop flag it stops waiting (the run
    keeps its checkpoint).
    """

    def __init__(
        self,
        gpus: list[int] | tuple[int, ...],
        data: Any,  # noqa: ANN401 - a pack folder (workers load it) or None in the dry run
        *,
        procs_per_gpu: int = 1,
        is_local: bool = False,
        options: WorkerOptions | None = None,
    ) -> None:
        options = options or WorkerOptions()
        worker_class = LocalWorker if is_local else ProcWorker
        self.workers = {
            gpu: [worker_class(WorkerSpec(gpu, data, options)) for _ in range(procs_per_gpu)]
            for gpu in gpus
        }
        self._rr = {gpu: itertools.cycle(workers) for gpu, workers in self.workers.items()}

    def load(self, gpu: int) -> dict[str, Any]:
        """Load the data on every worker of one card; return the first info with counts."""
        start_s = time.time()
        infos = [worker.load() for worker in self.workers[gpu]]
        info = dict(infos[0])
        info.update(processes=len(infos), load_s=round(time.time() - start_s, 2))
        return info

    def run(
        self,
        gpu: int,
        config: dict,
        out_dir: str | Path,
        stop: threading.Event | None = None,
        poll_s: float = 0.2,
    ) -> Any:  # noqa: ANN401 - the trainer's run dir
        """Run one training on the next worker of this card; wait for it unless stop is set."""
        future = next(self._rr[gpu]).submit(config, out_dir)
        while True:
            try:
                return future.result(timeout=poll_s)
            except TimeoutError:
                pass
            if stop is not None and stop.is_set():
                name = Path(out_dir).name
                raise RuntimeError(f"stopped while {name} was running (checkpoint kept)")

    def close(self) -> None:
        """Close every worker."""
        for workers in self.workers.values():
            for worker in workers:
                worker.close()


def local_pool(
    gpus: list[int] | tuple[int, ...],
    data: Any,  # noqa: ANN401 - as Pool
    *,
    options: WorkerOptions | None = None,
    procs_per_gpu: int = 1,
) -> Pool:
    """Return a Pool whose workers run in this process (device "cpu" unless options say)."""
    return Pool(gpus, data, procs_per_gpu=procs_per_gpu, is_local=True, options=options)

===== FILE deep/jobs/worker_spec.py =====
"""What a GPU worker runs: its options and spec, "module:function" resolution, one run."""

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

TRAINER = os.environ.get("S2_TRAINER", "deep.training.trainer:train_run")
LOADER = os.environ.get("S2_LOADER", "deep.jobs.gpu_worker:default_loader")


@dataclass(frozen=True)
class WorkerOptions:
    """What every worker of a pool runs: device (None: the card as cuda:0), trainer, loader.

    trainer and loader are "module:function" specs (picklable for spawned workers) or callables.
    """

    device: str | None = None
    trainer: str | Callable = TRAINER
    loader: str | Callable = LOADER


@dataclass(frozen=True)
class WorkerSpec:
    """One worker: its card, the data it loads once, its options and extra environment."""

    gpu: int
    data: Any
    options: WorkerOptions
    env: dict[str, str] = field(default_factory=dict)


def resolve(spec: str | Callable) -> Callable:
    """Return the function of a "module:function" spec (callables pass through)."""
    if callable(spec):
        return spec
    module_name, function_name = spec.split(":")
    return getattr(importlib.import_module(module_name), function_name)


def cuda_stream(device: str) -> Any:  # noqa: ANN401 - torch.cuda.Stream or None
    """Return a new CUDA stream on device (None on CPU)."""
    if not str(device).startswith("cuda"):
        return None
    import torch  # noqa: PLC0415 - CPU runs never load torch.cuda

    return torch.cuda.Stream(device=device)


def run_one(
    trainer: Callable, config: dict, view: Any, out_dir: str, device: str  # noqa: ANN401
) -> Any:  # noqa: ANN401 - the trainer's run dir
    """Run one training on its own stream (CUDA) or plainly (CPU); return the trainer's result."""
    stream = cuda_stream(device)
    if stream is None:
        return trainer(config, view, out_dir, device, stream=None)
    import torch  # noqa: PLC0415 - only on CUDA

    with torch.cuda.stream(stream):
        result = trainer(config, view, out_dir, device, stream=stream)
    stream.synchronize()
    return result

===== FILE deep/jobs/telemetry.py =====
"""Telemetry for S2 job 1 (contract E): cards, node and scheduler progress -> telemetry.csv.

Every 5 s, per card, utilisation, memory and power from nvidia-smi (a stub row with source "stub"
when there is no nvidia-smi), plus the node (load, RAM) and the scheduler's progress (updates/s of
the live runs, GPU work left, projected finish), appended to telemetry.csv in the job folder.

The judge of the job is updates/s and the finish time, not % memory (test plan 20.2); the report
draws both.
"""

import contextlib
import csv
import os
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FIELDS = [
    "time", "t_s", "gpu", "source", "util_pct", "mem_used_mib", "mem_total_mib", "power_w",
    "load1", "ram_used_gb", "running", "pending", "gpu_runs", "ups", "gpu_work_left_s",
    "projected_finish_s",
]  # fmt: skip
PROGRESS_FIELDS = (
    "running", "pending", "gpu_runs", "ups", "gpu_work_left_s", "projected_finish_s"
)  # fmt: skip
QUERY = "index,utilization.gpu,memory.used,memory.total,power.draw"
QUERY_FIELD_COUNT = 5
KIB_PER_GIB = 2**20
TEXT_COLUMNS = ("time", "source")
JOIN_EXTRA_S = 5


def nvidia_smi(timeout_s: float = 10) -> list[dict[str, float]] | None:
    """Return one row per card {gpu, util_pct, mem_used_mib, mem_total_mib, power_w}.

    None when nvidia-smi is missing or fails.
    """
    try:
        process = subprocess.run(
            ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if process.returncode != 0:
        return None
    return parse_nvidia_smi(process.stdout)


def number_or_nan(text: str) -> float:
    """Return text as a float, nan when it is not a number (e.g. "[N/A]")."""
    try:
        return float(text)
    except ValueError:
        return float("nan")


def parse_nvidia_smi(text: str) -> list[dict[str, float]]:
    """Return one dict per card of `nvidia-smi --query-gpu=QUERY --format=csv,noheader,nounits`.

    A line with fewer than 5 fields is skipped; a field that is not a number is nan.
    """
    rows = []
    for line in text.strip().splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < QUERY_FIELD_COUNT:
            continue
        rows.append(
            {
                "gpu": int(number_or_nan(fields[0])),
                "util_pct": number_or_nan(fields[1]),
                "mem_used_mib": number_or_nan(fields[2]),
                "mem_total_mib": number_or_nan(fields[3]),
                "power_w": number_or_nan(fields[4]),
            }
        )
    return rows


def node_info() -> dict[str, float]:
    """Return the node load (1 min) and RAM in use (GiB), nan where /proc is unreadable."""
    info = {"load1": float("nan"), "ram_used_gb": float("nan")}
    try:
        info["load1"] = os.getloadavg()[0]
        memory_kib = {}
        with open("/proc/meminfo") as file:
            for line in file:
                name, value = line.split(":", 1)
                memory_kib[name] = int(value.split()[0])
        used_kib = memory_kib["MemTotal"] - memory_kib["MemAvailable"]
        info["ram_used_gb"] = round(used_kib / KIB_PER_GIB, 2)
    except (OSError, KeyError, ValueError):
        pass
    return info


def stub_rows(gpus: list[int]) -> list[dict[str, float]]:
    """Return one row per card with every measured value nan (no nvidia-smi)."""
    nan = float("nan")
    return [
        {"gpu": gpu, "util_pct": nan, "mem_used_mib": nan, "mem_total_mib": nan, "power_w": nan}
        for gpu in gpus
    ]


@dataclass(frozen=True)
class TelemetrySettings:
    """How the sampler samples: every_s period, smi source of card rows, t0 time base (s)."""

    every_s: float = 5.0
    smi: Callable[[], list[dict] | None] = nvidia_smi
    t0: float | None = None


class Telemetry:
    """Background sampler of the cards, the node and the scheduler's progress -> telemetry.csv.

    progress: fn() -> dict (Scheduler.progress); gpus: cards to write stub rows for.
    """

    def __init__(
        self,
        out: str | Path,
        gpus: tuple[int, ...] | list[int] = (0,),
        progress: Callable[[], dict] | None = None,
        settings: TelemetrySettings | None = None,
    ) -> None:
        settings = settings or TelemetrySettings()
        self.path = Path(out) / "telemetry.csv"
        self.gpus, self.every, self.progress = list(gpus), float(settings.every_s), progress
        self.smi = settings.smi
        self.t0 = settings.t0 or time.time()
        self._stop = threading.Event()
        self._th = None
        self.samples = 0

    def progress_now(self) -> dict[str, Any]:
        """Return the scheduler's progress ({} without one, or when it fails)."""
        if self.progress is None:
            return {}
        try:
            return self.progress() or {}
        except Exception:  # telemetry never stops the job
            return {}

    def sample(self) -> list[dict[str, Any]]:
        """Append one row per card to telemetry.csv; return the rows."""
        now = time.time()
        card_rows = self.smi()
        node = node_info()
        progress = self.progress_now()
        progress_values = {name: progress.get(name) for name in PROGRESS_FIELDS}
        rows = [
            {
                "time": time.strftime("%H:%M:%S", time.localtime(now)),
                "t_s": round(now - self.t0, 2),
                "source": "nvidia-smi" if card_rows else "stub",
                **card,
                **node,
                **progress_values,
            }
            for card in (card_rows or stub_rows(self.gpus))
        ]
        is_new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
            if is_new:
                writer.writeheader()
            writer.writerows(rows)
        self.samples += 1
        return rows

    def _loop(self) -> None:
        while not self._stop.is_set():
            started_s = time.time()
            with contextlib.suppress(Exception):  # a failed sample is skipped, the next one runs
                self.sample()
            self._stop.wait(max(0.0, self.every - (time.time() - started_s)))

    def start(self) -> "Telemetry":
        """Start the sampler thread (once); return self."""
        if self._th is None:
            self._th = threading.Thread(target=self._loop, daemon=True, name="s2telemetry")
            self._th.start()
        return self

    def stop(self) -> None:
        """Stop the sampler and wait for its thread (at most one period + 5 s)."""
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=self.every + JOIN_EXTRA_S)


def read(path: str | Path) -> list[dict[str, Any]]:
    """Return telemetry.csv rows with numbers as floats (blank or "None" -> nan)."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with open(path) as file:
        for raw_row in csv.DictReader(file):
            row = {}
            for name, value in raw_row.items():
                if name in TEXT_COLUMNS:
                    row[name] = value
                    continue
                try:
                    row[name] = float(value) if value not in ("", "None") else float("nan")
                except ValueError:
                    row[name] = float("nan")
            rows.append(row)
    return rows

===== FILE deep/jobs/scheduling/__init__.py =====
"""The dependency scheduler of a job: Scheduler (scheduler.py) and its parts."""

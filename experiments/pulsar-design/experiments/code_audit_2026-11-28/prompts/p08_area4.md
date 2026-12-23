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

## YOUR AREA 4: files below

===== FILE deep/training/__init__.py =====
"""Training: one trainer for every S2 arm, the single-run CLI and the run plans.

trainer (RunTrainer, fit) with run_outputs (run, train_run), accumulation, trainer_logging,
checkpoint_io, preparation / raw_sets / store, sources, prediction, sampler, schedule, hashing,
run_config; train (the train.py CLI) with legacy/ (the Phase 1 feature path); experiments (CLI)
with round1_plan, prediction_files, run_comparison. The job lives in deep.jobs (entries in job/).
"""

===== FILE deep/training/accumulation.py =====
"""Exact gradient accumulation of one logical batch, the loss sums, the fixed val_fit subset."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from deep.training.prediction import autocast_context, episode_forward
from deep.training.store import Store

if TYPE_CHECKING:
    import torch

# The val_fit subset for the per-head gain: the same episodes for every arm and seed.
FIT_SUBSET_SEED = 12345


@dataclass(frozen=True)
class AccumulateOptions:
    """How one logical batch is accumulated: micro-batch episodes, precision, device indices.

    device_members: the batch's episode indices already on the device (fit passes its row of the
    batch table, so no host copy per batch).
    """

    micro: int = 8
    precision: str = "fp32"
    device_members: "torch.Tensor | None" = None


def loss_sums(
    model: "torch.nn.Module", outputs: dict, labels: "torch.Tensor", pos_weight: "torch.Tensor"
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Return (sum of amount NLL entries, sum of weighted yes/no CE entries), float32.

    NaN labels are left out. The caller divides by the logical batch's counts, so micro-batches add
    up to the full-batch loss.
    """
    import torch  # noqa: PLC0415 - torch loads with the trainer

    from deep.s2 import losses  # noqa: PLC0415 - the networks load with torch

    zero = torch.zeros((), device=labels.device)
    nll_sum = ce_sum = zero
    if model.gauss_indices:
        nll, _ = losses.gaussian_nll(model, outputs, labels)
        nll_sum = nll.float().sum()
    if model.bern_indices:
        ce, _ = losses.masked_bce(
            outputs["logit"].float(), labels[..., model.bern_indices], positive_weight=pos_weight
        )
        ce_sum = ce.sum()
    return nll_sum, ce_sum


def accumulate(
    model: "torch.nn.Module",
    store: Store,
    members: np.ndarray,
    pos_weight: "torch.Tensor",
    options: AccumulateOptions | None = None,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Backward of one logical batch (store episodes members, a host array) in micro-batches.

    Each micro-batch is padded to the batch's longest episode and divided by the batch's label
    counts (host numbers): the summed gradient is the full-batch gradient. Returns the (amount,
    yes/no) loss parts as device tensors (no host read).
    """
    options = options or AccumulateOptions()
    length = int(store.lens[members].max())
    gauss_count = max(float(store.cnt_g[members].sum()), 1.0)
    bern_count = max(float(store.cnt_b[members].sum()), 1.0)
    source = members if options.device_members is None else options.device_members
    total_nll = total_ce = 0.0
    for start in range(0, len(members), options.micro):
        micro_batch = slice(start, start + options.micro)
        inputs, labels = store.gather(source[micro_batch], length)
        with autocast_context(store.x.device, options.precision):
            outputs = episode_forward(model, inputs, store, members[micro_batch])
        nll_sum, ce_sum = loss_sums(model, outputs, labels, pos_weight)
        nll_part, ce_part = nll_sum / gauss_count, ce_sum / bern_count
        objective = nll_part + ce_part
        if "driver_logits" in outputs:
            from deep.training.driver_targets import driver_loss, padded_targets  # noqa: PLC0415

            batch = source[micro_batch]
            targets = padded_targets(store.driver_ids[batch], store.lens_t[batch], length)
            objective = objective + driver_loss(
                outputs["driver_logits"], targets, int(store.lens[members].sum())
            )
        objective.backward()
        total_nll, total_ce = total_nll + nll_part.detach(), total_ce + ce_part.detach()
    return total_nll, total_ce


def fit_subset(fit_store: Store, subset_size: int) -> np.ndarray:
    """Return the val_fit episodes the per-head gain is measured on (a fixed random subset)."""
    members = np.arange(len(fit_store))
    if len(members) > subset_size:
        generator = np.random.default_rng(FIT_SUBSET_SEED)
        members = np.sort(generator.choice(len(members), subset_size, replace=False))
    return members

===== FILE deep/training/checkpoint_io.py =====
"""Atomic writes, two-generation checkpoints, RNG state and the resume trim of metrics.jsonl."""

import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from deep.training.hashing import sha_file

LOG = logging.getLogger("s2.trainer")
SLOTS = ("slot0", "slot1")


# The test hook's exception; tests catch it by this name.
class Killed(RuntimeError):  # noqa: N818
    """Raised by the `_kill_at` test hook: the run stops as if killed (no final checkpoint)."""


def atomic_torch(payload: object, path: str | Path) -> None:
    """Write payload with torch.save through a temporary file, flushed to disk."""
    import torch  # noqa: PLC0415 - torch loads when a checkpoint is written

    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")
    with open(temporary_path, "wb") as file:
        torch.save(payload, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_path, path)


def atomic_json(path: str | Path, payload: object) -> None:
    """Write payload as sorted, indented JSON through a temporary file, flushed to disk."""
    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")
    with open(temporary_path, "w") as file:
        json.dump(payload, file, indent=1, sort_keys=True, default=float)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_path, path)


def save_checkpoint(ck_dir: str | Path, slot: str, state: dict[str, Any], key: str) -> None:
    """Write state to ck_dir/<slot>.pt (atomic), then its sidecar <slot>.json (SHA-256, resume key).

    A kill between the two leaves a sidecar that no longer matches: that generation is skipped and
    the other one is used.
    """
    ck_dir = Path(ck_dir)
    ck_dir.mkdir(parents=True, exist_ok=True)
    path = ck_dir / f"{slot}.pt"
    atomic_torch(state, path)
    sidecar = dict(
        file=path.name,
        sha256=sha_file(path),
        update=int(state["update"]),
        resume_key=key,
        time=time.time(),
    )
    atomic_json(ck_dir / f"{slot}.json", sidecar)


def generation_problem(sidecar_path: Path, path: Path) -> tuple[dict | None, str | None]:
    """Return (sidecar, None) for an intact generation, or (None, the reason it is corrupt)."""
    try:
        with open(sidecar_path) as file:
            sidecar = json.load(file)
    except (OSError, ValueError) as error:
        return None, f"sidecar unreadable: {error}"
    if not path.exists():
        return None, "checkpoint file missing"
    digest = sha_file(path)
    if digest != sidecar.get("sha256"):
        return None, f"SHA-256 {digest[:12]} != sidecar {str(sidecar.get('sha256'))[:12]}"
    return sidecar, None


def load_checkpoint(ck_dir: str | Path, key: str) -> tuple[dict | None, str | None, list]:
    """Return the newest valid generation as (state, slot, rejected), or (None, None, rejected).

    rejected: [(slot, reason)] for generations skipped as corrupt. Raises if a valid generation has
    another resume key (this folder belongs to another config) or if every generation present is
    corrupt.
    """
    import torch  # noqa: PLC0415 - torch loads when a checkpoint is read

    ck_dir = Path(ck_dir)
    found, rejected = [], []
    for slot in SLOTS:
        sidecar_path, path = ck_dir / f"{slot}.json", ck_dir / f"{slot}.pt"
        if not sidecar_path.exists() and not path.exists():
            continue
        sidecar, problem = generation_problem(sidecar_path, path)
        if problem is not None:
            rejected.append((slot, problem))
            continue
        if sidecar.get("resume_key") != key:
            raise ValueError(
                f"{path}: resume key {str(sidecar.get('resume_key'))[:12]} != "
                f"this run's {key[:12]} "
                f"(another config, code, data, split, seed or precision): use a fresh --out"
            )
        found.append((int(sidecar["update"]), slot, path))
    if rejected:
        LOG.warning("checkpoint generations rejected: %s", rejected)
    if not found:
        if rejected:
            raise RuntimeError(f"{ck_dir}: every checkpoint generation is corrupt: {rejected}")
        return None, None, rejected
    update, slot, path = max(found)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("resume_key") != key or int(state["update"]) != update:
        raise RuntimeError(f"{path}: content does not match its sidecar")
    return state, slot, rejected


def rng_state() -> dict[str, Any]:
    """Return the torch, numpy, python (and CUDA) RNG states."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    state = dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    """Restore the RNG states rng_state() returned."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def trim_metrics(path: Path, upto: int) -> None:
    """Keep only the metrics lines of updates <= upto (a resumed run rewrites the rest)."""
    if not path.exists():
        return
    records = path.read_text()
    lines = records.splitlines(keepends=True)
    keep = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not line.endswith("\n"):
                break  # only an unterminated final write can be torn
            raise
        if record["update"] <= upto:
            keep.append(line if line.endswith("\n") else line + "\n")
    clean = "".join(keep)
    if clean != records:
        temporary_path = path.with_name(path.name + ".tmp")
        temporary_path.write_text(clean)
        os.replace(temporary_path, path)

===== FILE deep/training/experiments.py =====
"""The Stage 2 run plan (D20, D21, s2-h1v): write the configs, run one, compare two runs.

The plan is in deep.training.round1_plan, the prediction contract check in prediction_files and the
win rule in run_comparison; this module is their command line and keeps their names for callers.
Deleted 25 Nov (test plan 15.4 / 20.1 #11): fade method A (theory T*), fade method C and the H3
switch (both on the legacy SequenceGuesser GRU / EMA path). train.py refuses those configs.

usage: python -m deep.training.experiments write --out <dir> [--switches factorial|oneoff]
           [--base-fades 1.0,3.0]
       python -m deep.training.experiments write --out <dir> --only nets|fades [--seeds 3]
           [--updates N | --passes 10]
       python -m deep.training.experiments run --data <collect dir> --plan <dir> --index i
           [--device cpu]
       python -m deep.training.experiments run --pack <pack dir> --split <split.json> --plan <dir>
           --index i [--device cuda]
       python -m deep.training.experiments compare --runs <run dir A> <run dir B>
           [--split val|test]   (JSON + a chart)
       python -m deep.training.experiments study --plan <dir>   (one chart per study)
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from deep.experiments.e1_arms import H1_NET, NETS, ROLE
from deep.experiments.legacy_round1 import FADE_PAIRS, H1, SWITCH_OFF, SWITCH_ON
from deep.training.prediction_files import PRED_KEYS, load_pred
from deep.training.round1_plan import (
    RoundBudget,
    fade_round,
    merge,
    net_screen,
    plan,
    trainer_run,
    write,
)
from deep.training.run_comparison import compare

# The round-1 constants are kept here too: callers read them as experiments.NETS and so on.
__all__ = [
    "FADE_PAIRS",
    "H1",
    "H1_NET",
    "NETS",
    "PRED_KEYS",
    "ROLE",
    "SWITCH_OFF",
    "SWITCH_ON",
    "RoundBudget",
    "compare",
    "fade_round",
    "load_pred",
    "merge",
    "net_screen",
    "plan",
    "run",
    "trainer_run",
    "write",
]


def run(
    data: str | None, plan_dir: str | Path, index: int, device: str, sources: tuple = (None, None)
) -> None:
    """Train the plan's index-th config with train.py (from --data, or from (pack, split))."""
    pack, split = sources
    configs = sorted(Path(plan_dir).glob("*.json"))
    config = configs[index]
    out = Path(plan_dir) / "runs" / config.stem
    source = ["--data", data]
    if pack:
        source = ["--pack", pack] + (["--split", split] if split else [])
    command = [sys.executable, "-m", "deep.training.train", *source, "--config", str(config)]
    command += ["--out", str(out), "--device", device]
    subprocess.run(command, check=True)


def parser() -> argparse.ArgumentParser:
    """Return the command-line parser: write, run, compare, study."""
    main_parser = argparse.ArgumentParser()
    commands = main_parser.add_subparsers(dest="cmd", required=True)
    write_parser = commands.add_parser("write")
    write_parser.add_argument("--out", required=True)
    write_parser.add_argument("--switches", default="factorial", choices=["factorial", "oneoff"])
    write_parser.add_argument("--base-fades", default="1.0,3.0")
    # fades: fade runs x seeds + learning curve
    write_parser.add_argument("--only", default="all", choices=["all", "fades", "nets"])
    write_parser.add_argument("--seeds", type=int, default=3)
    write_parser.add_argument("--curve", default="0.25,0.5")
    write_parser.add_argument(
        "--updates", type=int, default=None, help="fixed updates per run (nets, fades)"
    )
    write_parser.add_argument(
        "--passes", type=float, default=10, help="else: passes over the train episodes"
    )
    write_parser.add_argument(
        "--features", default=None, help="Stage 2 feature config as JSON (the same for every arm)"
    )
    run_parser = commands.add_parser("run")
    run_sources = run_parser.add_mutually_exclusive_group(required=True)
    run_sources.add_argument("--data")
    run_sources.add_argument("--pack")
    run_parser.add_argument("--split")
    run_parser.add_argument("--plan", required=True)
    run_parser.add_argument("--index", type=int, required=True)
    run_parser.add_argument("--device", default="cpu")
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("--runs", nargs=2, required=True)
    # test: --final
    compare_parser.add_argument(
        "--split", default="val", choices=["val", "test", "val_score", "val_heldout"]
    )
    study_parser = commands.add_parser("study")
    study_parser.add_argument("--plan", required=True)
    return main_parser


def write_command(arguments: argparse.Namespace) -> None:
    """Write the plan configs the arguments ask for."""
    curve = tuple(float(share) for share in arguments.curve.split(",")) if arguments.curve else ()
    features = json.loads(arguments.features) if arguments.features else None
    budget = RoundBudget(arguments.seeds, curve, arguments.updates, arguments.passes, features)
    plan_options = {}
    if arguments.only == "all":
        base_fades = tuple(float(value) for value in arguments.base_fades.split(","))
        plan_options = dict(base_fades=base_fades, switches=arguments.switches)
    write(arguments.out, only=arguments.only, budget=budget, **plan_options)


def compare_command(arguments: argparse.Namespace) -> None:
    """Compare two runs; write compare.json and its chart next to them."""
    from deep.s2 import plots  # noqa: PLC0415 - matplotlib loads for the chart only

    result = compare(*arguments.runs, split=arguments.split)
    name_a, name_b = Path(arguments.runs[0]).name, Path(arguments.runs[1]).name
    out = Path(arguments.runs[0]).parent / f"compare_{arguments.split}_{name_a}__vs__{name_b}"
    out.mkdir(exist_ok=True)
    with open(out / "compare.json", "w") as file:
        json.dump(result, file, indent=1, default=float)
    plots.plot_compare(result, name_a, name_b, out / "compare.png")


def main() -> None:
    """Run the command line."""
    arguments = parser().parse_args()
    if arguments.cmd == "write":
        write_command(arguments)
    elif arguments.cmd == "run":
        sources = (arguments.pack, arguments.split)
        run(arguments.data, arguments.plan, arguments.index, arguments.device, sources)
    elif arguments.cmd == "compare":
        compare_command(arguments)
    else:
        from deep.s2 import plots  # noqa: PLC0415 - matplotlib loads for the chart only

        print(plots.plot_study(arguments.plan))


if __name__ == "__main__":
    main()

===== FILE deep/training/hashing.py =====
"""SHA-256 helpers, the code snapshot hashed into every run, and the resume key."""

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deep.training.run_config import NOT_IN_KEY, config_for_hash

if TYPE_CHECKING:
    from deep.training.preparation import Prepared

HERE = Path(__file__).resolve().parent
READ_BLOCK_BYTES = 1 << 22

# The code that shapes a run: its file names and bytes go into every resume key.
CODE = [
    "training/trainer.py",
    "training/run_config.py",
    "training/hashing.py",
    "training/sources.py",
    "training/preparation.py",
    "training/store.py",
    "training/raw_sets.py",
    "training/label_controls.py",
    "training/driver_targets.py",
    "training/tick_periods.py",
    "training/trainer_logging.py",
    "training/accumulation.py",
    "training/run_outputs.py",
    "training/sampler.py",
    "training/schedule.py",
    "training/stitched_sampler.py",
    "training/stitched_sequence.py",
    "training/stitched_training.py",
    "training/stitched_prediction.py",
    "training/checkpoint_io.py",
    "training/prediction.py",
    "s2/losses.py",
    "s2/networks/__init__.py",
    "s2/networks/age.py",
    "s2/networks/attention.py",
    "s2/networks/base.py",
    "s2/networks/blocks.py",
    "s2/networks/chunk.py",
    "s2/networks/driver_judge.py",
    "s2/networks/evidence.py",
    "s2/networks/config.py",
    "s2/networks/fades.py",
    "s2/networks/gru.py",
    "s2/networks/h1.py",
    "s2/networks/h1_attention.py",
    "s2/networks/h1_legacy.py",
    "s2/networks/h1_parts.py",
    "s2/networks/h1_sequence.py",
    "s2/networks/lru.py",
    "s2/networks/mlp.py",
    "s2/networks/registry.py",
    "s2/networks/store_updates.py",
    "s2/networks/tcn.py",
    "s2/networks/tokens.py",
    "s2/features/__init__.py",
    "s2/features/array_backend.py",
    "s2/features/backends.py",
    "s2/features/batch.py",
    "s2/features/calibration.py",
    "s2/features/config.py",
    "s2/features/delay_lags.py",
    "s2/features/events.py",
    "s2/features/evidence_stores.py",
    "s2/features/kinematics.py",
    "s2/features/physics.py",
    "s2/features/running_means.py",
    "s2/features/streaming.py",
    "s2/features/thin_filter.py",
    "s2/baselines.py",
    "data/episodes.py",
    "data/labels.py",
    "data/bundles.py",
    "data/sequence_bundles.py",
    "s2/targets/__init__.py",
    "s2/targets/groups.py",
    "s2/targets/heads.py",
    "s1/__init__.py",
    "s1/frame_layout.py",
    "s1/physics_channels.py",
    "s1/fills.py",
    "s1/history.py",
    "s0/__init__.py",
    "s0/parameters.py",
    "s0/physics.py",
    "s0/sampler.py",
    "s0/commands.py",
    "data/split/__init__.py",
    "data/split/builder.py",
    "data/split/groups.py",
    "data/split/heldout.py",
    "data/split/keys.py",
    "data/pack/__init__.py",
    "data/pack/format.py",
    "data/pack/shard.py",
    "data/pack/verify.py",
    "data/pack/view.py",
    "data/pack/writer.py",
    "data/cleaning/__init__.py",
    "data/cleaning/checks.py",
    "data/cleaning/filters.py",
    "data/cleaning/masks.py",
    "data/cleaning/measurements.py",
    "data/cleaning/raw.py",
    "data/cleaning/report.py",
    "data/cleaning/rules.py",
    "data/analysis/__init__.py",
    "data/analysis/coverage.py",
    "data/analysis/information.py",
    "data/analysis/statistics.py",
    "data/analysis/summary.py",
    "data/collection/sensor_wrapper.py",
]


def sha_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha_file(path: str | Path, chunk: int = READ_BLOCK_BYTES) -> str:
    """Return the SHA-256 hex digest of one file, read in blocks of chunk bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def canon(value: Any) -> str:  # noqa: ANN401 - any JSON value
    """Return the canonical JSON text of a value (sorted keys, no spaces)."""
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


def code_hash(files: list[str] = CODE) -> str:
    """Return the SHA-256 over the code that shapes a run (file names and bytes)."""
    digest = hashlib.sha256()
    for relative_path in files:
        path = HERE.parent / relative_path
        digest.update(relative_path.encode())
        digest.update(path.read_bytes() if path.exists() else b"<missing>")
    return digest.hexdigest()


def resume_key(cfg: dict[str, Any], prep: "Prepared", train_settings: dict[str, Any]) -> str:
    """Return the SHA-256 of (config, code snapshot, data manifest, split, seed, precision).

    Test hooks and the checkpoint timing are left out: they change no weight.
    """
    config = config_for_hash(cfg)
    config["train"] = {
        name: value for name, value in train_settings.items() if name not in NOT_IN_KEY
    }
    record = dict(
        config=config,
        code=code_hash(),
        data=prep.src.data_id,
        split=prep.src.split_id,
        prep=prep.key,
        seed=train_settings["seed"],
        precision=train_settings["precision"],
    )
    return sha_bytes(canon(record).encode())

===== FILE deep/training/prediction.py =====
"""Head evaluation, predictions per scored set, calibration and the prediction files.

Predictions are host arrays with one row per supervised tick, in store order: "mu", "sigma"
(rows, Gaussian heads) and "p" (rows, Bernoulli heads) in real units, "Y" (rows, guesses) the
labels, "epi" / "tick" (rows,) int64, "t" (rows,) s, "events" (rows, event names), "key" the
episode key.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from deep.data import labels
from deep.training.tick_periods import batch_periods_s

if TYPE_CHECKING:
    import torch

    from deep.training.preparation import Prepared
    from deep.training.store import Store

PRED_SETS = ("val_score", "val_heldout")
OUTPUT_HEADS = ("mu", "sigma", "p")
PREDICTION_FIELDS = ("mu", "sigma", "p", "Y", "epi", "tick", "t", "events", "key")
SIGMA_FLOOR = 1e-12
CALIBRATION_FLOOR = 1e-6
Z_95 = 1.959964


@dataclass(frozen=True)
class PredictionOptions:
    """How predict runs: precision, episodes per forward (chunk), every stride-th tick kept.

    is_calibrated False gives sigma without c_k (to fit it).
    """

    precision: str = "fp32"
    chunk: int = 32
    stride: int = 1
    is_calibrated: bool = True


def autocast_context(device: object, precision: str) -> "torch.autocast":
    """Return the autocast context of a forward: bfloat16 when precision is "bf16", else off."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    return torch.autocast(
        device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=precision == "bf16"
    )


def head_eval(
    model: "torch.nn.Module", store: "Store", members: np.ndarray, precision: str, chunk: int = 8
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Return per-head loss sums and counts over the episodes members, kept on the device."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    from deep.s2 import losses  # noqa: PLC0415 - loads the networks with torch

    loss_sum = count = None
    model.eval()
    with torch.no_grad():
        for start in range(0, len(members), chunk):
            batch = np.asarray(members[start : start + chunk], np.int64)
            inputs, targets = store.gather(batch, int(store.lens[batch].max()))
            assert targets is not None
            with autocast_context(store.x.device, precision):
                outputs = episode_forward(model, inputs, store, batch)
            batch_sum, batch_count = losses.head_losses(model, outputs, targets)
            if loss_sum is None:
                loss_sum, count = batch_sum, batch_count
            else:
                loss_sum, count = loss_sum + batch_sum, count + batch_count
    model.train()
    return loss_sum, count


def episode_forward(
    model: "torch.nn.Module", inputs: "torch.Tensor", store: "Store", members: np.ndarray
) -> dict:
    """Forward a padded episode batch with recorded intervals when the trunk uses them."""
    if getattr(model, "needs_tick_periods", False):
        return model(None, inputs, periods_s=batch_periods_s(store, members, inputs.shape[1]))
    return model(None, inputs)


def prediction_mask(store: "Store", episode: int, stride: int) -> np.ndarray:
    """Return the (tick,) bool mask of supervised rows at the prediction stride."""
    return np.asarray(store.sup[episode], bool) & (
        np.asarray(store.meta[episode]["tick"]) % stride == 0
    )


def add_episode_rows(
    rows: dict[str, list], store: "Store", episode: int, outputs: dict, stride: int
) -> None:
    """Append the supervised rows of one episode (every stride-th tick) to the prediction rows.

    outputs holds this episode's row of each head output, (ticks, heads) host arrays.
    """
    meta = store.meta[episode]
    tick_count = int(store.lens[episode])
    keep = prediction_mask(store, episode, stride)
    for name in OUTPUT_HEADS:
        rows[name].append(outputs[name][:tick_count][keep])
    rows["Y"].append(store.Y_host[store.off[episode] : store.off[episode + 1]][keep])
    rows["epi"].append(np.full(int(keep.sum()), meta["epi"], np.int64))
    rows["tick"].append(np.asarray(meta["tick"], np.int64)[keep])
    rows["t"].append(np.asarray(meta["t"], np.float64)[keep])
    rows["events"].append(np.asarray(meta["events"], np.float32)[keep])
    rows["key"].append(np.full(int(keep.sum()), meta["key"], dtype=object))


def joined_rows(rows: dict[str, list], model: "torch.nn.Module", label_count: int) -> dict:
    """Return the prediction arrays: rows joined, or empty arrays of the right width and dtype."""
    widths = dict(
        mu=len(model.gauss_indices),
        sigma=len(model.gauss_indices),
        p=len(model.bern_indices),
        Y=label_count,
        events=len(labels.EVENT_NAMES),
    )
    joined = {}
    for name, parts in rows.items():
        if parts:
            joined[name] = np.concatenate(parts)
            continue
        dtype = np.int64 if name in ("epi", "tick") else (object if name == "key" else np.float32)
        joined[name] = np.zeros((0, widths[name]) if name in widths else (0,), dtype)
    return joined


def predict(
    model: "torch.nn.Module", store: "Store", options: PredictionOptions | None = None
) -> dict[str, np.ndarray]:
    """Return per-episode outputs in real units on the supervised rows, rows in store order."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    from deep.s2.networks import to_units  # noqa: PLC0415 - loads the networks with torch

    options = options or PredictionOptions()
    saved_calibration = None
    if not options.is_calibrated:
        saved_calibration = model.sc.calib.clone()
        model.sc.calib.fill_(1.0)
    rows = {name: [] for name in PREDICTION_FIELDS}
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(store), options.chunk):
                batch = np.arange(start, min(start + options.chunk, len(store)))
                inputs, _ = store.gather(batch, int(store.lens[batch].max()))
                with autocast_context(store.x.device, options.precision):
                    outputs = episode_forward(model, inputs, store, batch)
                outputs = to_units(
                    model,
                    {
                        name: (value.float() if torch.is_tensor(value) else value)
                        for name, value in outputs.items()
                    },
                )
                # One host read per chunk, not per episode.
                host = {name: outputs[name].cpu().numpy() for name in OUTPUT_HEADS}
                for index, episode in enumerate(batch):
                    episode_outputs = {name: host[name][index] for name in OUTPUT_HEADS}
                    add_episode_rows(rows, store, episode, episode_outputs, options.stride)
    finally:
        if saved_calibration is not None:
            model.sc.calib.copy_(saved_calibration)
    return joined_rows(rows, model, store.Y_host.shape[1])


def z_scores(predictions: dict, column: int, label_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (finite-label mask, z = (y - mu) / sigma on those rows) of one Gaussian head."""
    truth = predictions["Y"][:, label_index].astype(np.float64)
    is_finite = np.isfinite(truth)
    sigma = np.maximum(predictions["sigma"][is_finite, column], SIGMA_FLOOR)
    return is_finite, (truth[is_finite] - predictions["mu"][is_finite, column]) / sigma


def calib_stats(
    truth: np.ndarray, mean: np.ndarray, sigma: np.ndarray, gauss_indices: list[int]
) -> list[dict[str, Any]]:
    """Return per amount head: rows, mean z^2, share with |z| <= 1 and <= 1.96."""
    stats = []
    for column, label_index in enumerate(gauss_indices):
        values = truth[:, label_index].astype(np.float64)
        is_finite = np.isfinite(values)
        z = (values[is_finite] - mean[is_finite, column]) / np.maximum(
            sigma[is_finite, column], SIGMA_FLOOR
        )
        has_rows = is_finite.any()
        stats.append(
            dict(
                rows=int(is_finite.sum()),
                mean_z2=float(np.mean(z**2)) if has_rows else None,
                cover_1s=float(np.mean(np.abs(z) <= 1)) if has_rows else None,
                cover_95=float(np.mean(np.abs(z) <= Z_95)) if has_rows else None,
            )
        )
    return stats


def bernoulli_rates(
    predictions: dict, model: "torch.nn.Module", guesses: list[str]
) -> dict[str, dict]:
    """Return per yes/no head: rows, mean predicted probability and the base rate."""
    rates = {}
    for column, label_index in enumerate(model.bern_indices):
        truth = predictions["Y"][:, label_index]
        is_finite = np.isfinite(truth)
        has_rows = is_finite.any()
        rates[guesses[label_index]] = dict(
            rows=int(is_finite.sum()),
            mean_p=float(predictions["p"][is_finite, column].mean()) if has_rows else None,
            rate=float(truth[is_finite].mean()) if has_rows else None,
        )
    return rates


def calibrate(
    model: "torch.nn.Module", prep: "Prepared", precision: str = "fp32", chunk: int = 32
) -> dict[str, Any]:
    """Fit each amount head's scale c_k = sqrt(mean z^2) on val_fit and set it in the model.

    Floor at 1e-6 and use 1 for NaN. Score val_score and val_heldout before and after calibration;
    for yes/no heads, compare the mean probability with the base rate.
    """
    import torch  # noqa: PLC0415 - torch loads with the trainer

    raw = PredictionOptions(precision, chunk, 1, is_calibrated=False)
    calibrated = PredictionOptions(precision, chunk, 1, is_calibrated=True)
    fit_predictions = predict(model, prep.stores[prep.fit_set], raw)
    gauss_indices = model.gauss_indices
    scales = []
    for column, label_index in enumerate(gauss_indices):
        is_finite, z = z_scores(fit_predictions, column, label_index)
        scales.append(float(np.sqrt(np.mean(z**2))) if is_finite.any() else 1.0)
    scales = np.maximum(np.nan_to_num(np.asarray(scales, np.float64), nan=1.0), CALIBRATION_FLOOR)
    calibration = np.ones(len(prep.kinds))
    calibration[gauss_indices] = scales
    model.sc.calib.copy_(torch.as_tensor(calibration, dtype=torch.float32))
    gauss_heads = [prep.guesses[index] for index in gauss_indices]
    report: dict[str, Any] = dict(
        fit_set=prep.fit_set, c_k=dict(zip(gauss_heads, scales.tolist(), strict=True)), sets={}
    )
    for set_name in prep.score_sets:
        store = prep.stores.get(set_name)
        if store is None or not len(store):
            continue
        before = predict(model, store, raw)
        after = predict(model, store, calibrated)
        before_stats = calib_stats(before["Y"], before["mu"], before["sigma"], gauss_indices)
        after_stats = calib_stats(after["Y"], after["mu"], after["sigma"], gauss_indices)
        report["sets"][set_name] = dict(
            before=dict(zip(gauss_heads, before_stats, strict=True)),
            after=dict(zip(gauss_heads, after_stats, strict=True)),
            bern=bernoulli_rates(after, model, prep.guesses),
        )
    return report


def write_pred(
    path: str | Path,
    predictions: dict,
    guesses: list[str],
    kinds: list[str],
    *,
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> None:
    """Write one prediction file in contract (a), plus epi_key (the episode keys of the rows).

    Keys: epi, tick, t, guesses, kinds, Y, mu, sigma, p, events, event_names, epi_key.
    """
    arrays: dict[str, Any] = dict(
        epi=predictions["epi"].astype(np.int64),
        tick=predictions["tick"].astype(np.int64),
        t=predictions["t"].astype(np.float64),
        guesses=np.array(guesses, dtype=str),
        kinds=np.array(kinds, dtype=str),
        Y=predictions["Y"].astype(np.float32),
        mu=predictions["mu"].astype(np.float32),
        sigma=predictions["sigma"].astype(np.float32),
        p=predictions["p"].astype(np.float32),
        events=predictions["events"].astype(np.float32),
        event_names=np.array(labels.EVENT_NAMES, dtype=str),
        epi_key=np.array([str(key) for key in predictions["key"]], dtype=str),
    )
    if extra_arrays:
        arrays.update(extra_arrays)
    np.savez_compressed(path, **arrays)

===== FILE deep/training/prediction_files.py =====
"""Read one run's prediction file and check it against contract (a)."""

from pathlib import Path
from typing import Any

import numpy as np

# Contract (a): the keys every {split}_pred.npz holds.
PRED_KEYS = (
    "epi", "tick", "t", "guesses", "kinds", "Y", "mu", "sigma", "p", "events", "event_names",
)  # fmt: skip
INTEGER_KEYS = ("epi", "tick")
FLOAT_KEYS = ("t", "Y", "mu", "sigma", "p", "events")
PREDICTION_HEADS = ("mu", "sigma", "p")


def check_shapes(path: Path, predictions: dict[str, Any]) -> None:
    """Raise unless every array has its contract shape and integer / float kind."""
    row_count, guesses, kinds = (
        len(predictions["epi"]),
        predictions["guesses"],
        predictions["kinds"],
    )
    gauss_count, bern_count = kinds.count("gauss"), kinds.count("bern")
    event_count = len(predictions["event_names"])
    shapes = (
        ("epi", (row_count,)),
        ("tick", (row_count,)),
        ("t", (row_count,)),
        ("Y", (row_count, len(guesses))),
        ("mu", (row_count, gauss_count)),
        ("sigma", (row_count, gauss_count)),
        ("p", (row_count, bern_count)),
        ("events", (row_count, event_count)),
    )
    for name, shape in shapes:
        if predictions[name].shape != shape:
            raise ValueError(
                f"{path}: {name} has shape {predictions[name].shape}, expected {shape}"
            )
    for name in INTEGER_KEYS:  # whole numbers as stored: no float round trip (2^53)
        if predictions[name].dtype.kind not in "iu":
            raise ValueError(
                f"{path}: {name} must be an integer array, got {predictions[name].dtype}"
            )
    for name in FLOAT_KEYS:
        if predictions[name].dtype.kind != "f":
            raise ValueError(f"{path}: {name} must be a float array, got {predictions[name].dtype}")


def check_values(path: Path, predictions: dict[str, Any], *, has_sequences: bool = False) -> None:
    """Raise on infinite truths, negative ticks, duplicate (epi, tick) keys, bad predictions."""
    if np.isinf(predictions["Y"]).any():  # NaN = no label; an infinite truth is corrupt
        raise ValueError(f"{path}: {int(np.isinf(predictions['Y']).sum())} infinite truths in Y")
    if (predictions["tick"] < 0).any():
        raise ValueError(f"{path}: negative tick")
    key_fields = INTEGER_KEYS
    if has_sequences:
        sequence_ids = predictions.get("sequence_id")
        if (
            sequence_ids is None
            or sequence_ids.shape != predictions["epi"].shape
            or sequence_ids.dtype != np.int64
        ):
            raise ValueError(f"{path}: sequence_id must be an int64 vector of row identifiers")
        key_fields = ("sequence_id", *INTEGER_KEYS)
    keys = np.stack([predictions[name] for name in key_fields], 1)
    unique_keys, counts = np.unique(keys, axis=0, return_counts=True)
    if (counts > 1).any():
        key_label = ", ".join(key_fields)
        raise ValueError(
            f"{path}: {int((counts > 1).sum())} duplicate ({key_label}) keys, "
            f"e.g. {unique_keys[counts > 1][0].tolist()}"
        )
    for name in PREDICTION_HEADS:
        is_bad = ~np.isfinite(predictions[name])
        if is_bad.any():
            row, column = np.argwhere(is_bad)[0]
            raise ValueError(
                f"{path}: {int(is_bad.sum())} non-finite {name} values, "
                f"e.g. row {row} head column {column}"
            )
    is_bad_probability = (predictions["p"] < 0) | (predictions["p"] > 1)
    if (predictions["sigma"] <= 0).any() or is_bad_probability.any():
        raise ValueError(f"{path}: sigma <= 0 or p outside [0, 1]")


def load_pred(
    run_dir: str | Path, split: str = "val", *, has_sequences: bool = False
) -> dict[str, Any]:
    """Return one run's {split}_pred.npz, checked: keys, shapes, unique (epi, tick), finite values.

    guesses, kinds and event_names come back as lists of str, epi and tick as int64, and "path" is
    the file read. Stitched archives use (sequence_id, epi, tick) as the unique key.
    """
    path = Path(run_dir) / f"{split}_pred.npz"
    with np.load(path, allow_pickle=False) as archive:
        missing = [name for name in PRED_KEYS if name not in archive.files]
        if missing:
            raise ValueError(f"{path}: missing keys {missing}")
        predictions = {name: archive[name] for name in archive.files}
    predictions["guesses"] = [str(guess) for guess in predictions["guesses"]]
    predictions["kinds"] = [str(kind) for kind in predictions["kinds"]]
    guesses, kinds = predictions["guesses"], predictions["kinds"]
    if (
        len(set(guesses)) != len(guesses)
        or len(kinds) != len(guesses)
        or set(kinds) - {"gauss", "bern"}
    ):
        raise ValueError(f"{path}: guesses not unique, or kinds do not match guesses")
    predictions["event_names"] = [str(name) for name in predictions["event_names"]]
    check_shapes(path, predictions)
    for name in INTEGER_KEYS:
        predictions[name] = predictions[name].astype(np.int64)
    check_values(path, predictions, has_sequences=has_sequences)
    predictions["path"] = str(path)
    return predictions

===== FILE deep/training/preparation.py =====
"""Data on the device (Prepared, prepare) and the model built for each arm.

prepare reads the source once: inputs per episode, labels, supervised rows. It fits the channel
and label scalers on the supervised train rows (fill entries left out), sets fill entries to the
channel mean, and sets labels off the supervised mask to NaN (and inputs after the cut to the
channel mean, so a blow-up frame never reaches the net).
"""

import logging
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from deep.s2 import targets
from deep.training.hashing import canon, sha_bytes
from deep.training.raw_sets import (
    LabelSpec,
    StoreLayout,
    build_set_store,
    fit_scalers,
    labelled_guesses,
    read_sets,
)
from deep.training.run_config import ROUND2_NET_DEFAULTS, config_for_hash, train_cfg
from deep.training.sources import LegacySource, PackedSource, packed_inputs

if TYPE_CHECKING:
    import torch

    from deep.s2.networks import GuesserConfig
    from deep.s2.networks.base import Base
    from deep.training.store import Store

LOG = logging.getLogger("s2.trainer")
BASE_RATE_FLOOR = 1e-3
POS_WEIGHT_RANGE = (1, 50)
LEGACY_NET_OPTIONS = ("h2_filters", "h5_summary", "temporal")


class Prepared:
    """Everything a run needs from the data, shared by every arm with the same inputs and labels.

    gpu_worker can keep one per device. Attributes: stores, scalers (ch_m, ch_s, y_m, y_s), base
    rates, guesses and kinds with their gauss (g) / bern (b) indices, input names; key = what it
    depends on. The attribute names are read by the trainer and the tests.
    """

    guesses: list[str]
    kinds: list[str]
    names: list[str]
    modes: dict | None
    g: list[int]
    b: list[int]
    ch_m: np.ndarray
    ch_s: np.ndarray
    y_m: np.ndarray
    y_s: np.ndarray
    base: np.ndarray
    stores: dict[str, "Store"]
    src: PackedSource | LegacySource
    stride: int
    device: "torch.device | str"
    fit_set: str
    score_sets: tuple[str, ...]
    dropped_blowup: int
    key: str


def preparation_key(
    src: PackedSource | LegacySource, cfg: dict, raw: dict, label_spec: LabelSpec, names: list[str]
) -> str:
    """Return the SHA-256 of what a Prepared depends on: data, split, inputs, labels, episodes."""
    record = dict(
        data=src.data_id,
        split=src.split_id,
        features=config_for_hash(cfg).get("features"),
        frame=cfg.get("frame", True),
        guesses=label_spec.guesses,
        modes=label_spec.modes,
        max_len=train_cfg(cfg)["max_len"],
        sets={set_name: [row[0]["key"] for row in rows] for set_name, rows in raw.items()},
        inputs=names,
    )
    shuffle = train_cfg(cfg).get("shuffled_labels")
    if shuffle is not None:
        record["shuffled_labels"] = shuffle
    return sha_bytes(canon(record).encode())


def prepare(
    src: "PackedSource | LegacySource",
    cfg: dict[str, Any],
    device: "torch.device | str" = "cpu",
    sets: tuple[str, ...] | None = None,
    inputs: tuple[Callable, list[str]] | None = None,
) -> Prepared:
    """Read the source once and return the Prepared data of every set (see the module docstring)."""
    train_settings = train_cfg(cfg)
    build, names = inputs if inputs is not None else packed_inputs(cfg)
    is_default = cfg.get("guesses", "default") == "default"
    guesses = targets.DEFAULT_GUESSES if is_default else list(cfg["guesses"])
    modes = cfg.get("modes")
    other_sets = tuple(name for name in src.score_sets if name != src.fit_set)
    sets = sets or (("train", src.fit_set) + other_sets)
    raw = read_sets(src, sets, build, LabelSpec(guesses, modes), train_settings["max_len"])
    keep = labelled_guesses(raw["train"], guesses)
    guesses = [guesses[index] for index in keep]
    kinds = [targets.HEAD_BY_NAME[guess].kind for guess in guesses]
    gauss_indices = [index for index, kind in enumerate(kinds) if kind == "gauss"]
    bern_indices = [index for index, kind in enumerate(kinds) if kind == "bern"]
    scalers = fit_scalers(raw["train"], keep, len(names), (gauss_indices, bern_indices))
    oracle_scaler = None
    channel_mean, channel_sd = scalers.channel_mean, scalers.channel_sd
    if train_settings.get("oracle_inputs"):
        oracle_scaler = (scalers.label_mean, scalers.label_sd)
        names = (
            names
            + [f"oracle_{guess}" for guess in guesses]
            + [f"oracle_missing_{guess}" for guess in guesses]
        )
        channel_mean = np.r_[channel_mean, np.zeros(2 * len(guesses))]
        channel_sd = np.r_[channel_sd, np.ones(2 * len(guesses))]
    prepared = Prepared()
    prepared.guesses, prepared.kinds, prepared.names, prepared.modes = guesses, kinds, names, modes
    prepared.g, prepared.b = gauss_indices, bern_indices
    prepared.ch_m = channel_mean.astype(np.float32)
    prepared.ch_s = channel_sd.astype(np.float32)
    prepared.y_m, prepared.y_s, prepared.base = (
        scalers.label_mean,
        scalers.label_sd,
        scalers.base_rate,
    )
    prepared.stores, prepared.src, prepared.stride, prepared.device = {}, src, src.stride, device
    prepared.fit_set, prepared.score_sets = src.fit_set, tuple(src.score_sets)
    prepared.dropped_blowup = src.dropped_blowup
    prepared.key = preparation_key(src, cfg, raw, LabelSpec(guesses, modes), names)
    layout = StoreLayout(keep, channel_mean, gauss_indices, bern_indices, oracle_scaler)
    shuffle = train_settings.get("shuffled_labels")
    for set_name in sets:
        is_resident = set_name in ("train", src.fit_set)
        set_layout = (
            replace(layout, shuffle_seed=shuffle["seed"])
            if shuffle and set_name == "train"
            else layout
        )
        prepared.stores[set_name] = build_set_store(raw[set_name], set_layout, device, is_resident)
    LOG.info(
        "prepared %s: %d channels, %d guesses; %s",
        prepared.key[:12],
        len(names),
        len(guesses),
        {name: (len(store), int(store.lens.sum())) for name, store in prepared.stores.items()},
    )
    return prepared


def arms() -> list[str]:
    """Return every arm the trainer builds: ARCHS and the reference arm h1."""
    from deep.s2.networks import ARCHS  # noqa: PLC0415 - the networks load with torch

    return list(ARCHS) + ["h1"]


def network_options(cfg: dict[str, Any]) -> tuple[str, dict, dict]:
    """Return (arch, GuesserConfig options, extra) from the run config's arch and net block."""
    net = dict(cfg.get("net", {}))
    arch = cfg.get("arch") or net.pop("seq_arch", None)
    net.pop("seq_arch", None)
    if arch not in arms():
        raise ValueError(f"arch {arch!r}: one of {arms()}")
    extra = {**net.pop("extra", {}), "arch": arch, "thin_every": net.pop("thin_every", 5)}
    if "age_mode" in net:
        age_mode = net.pop("age_mode")
        if age_mode == "default":
            extra.pop("age_mode", None)
        else:
            extra["age_mode"] = age_mode
    for name, default in ROUND2_NET_DEFAULTS.items():
        if name in net:
            value = net.pop(name)
            if value != default:
                extra[name] = value
    if "fades_s" in net:
        extra["fades_s"] = list(net.pop("fades_s"))
    for name in LEGACY_NET_OPTIONS:
        if net.get(name):
            raise ValueError(
                f"net.{name} = {net[name]}: not an arm option in the trainer "
                "(H2 / H5 / legacy GRU path)"
            )
        net.pop(name, None)
    return arch, net, extra


def build_model(
    prep: Prepared, cfg: dict[str, Any]
) -> tuple["Base[Any]", "GuesserConfig", "torch.Tensor"]:
    """Return (model on the device with its scalers, its config, the yes/no positive weights)."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    from deep.s2 import networks  # noqa: PLC0415 - the networks load with torch

    arch, net, extra = network_options(cfg)
    age_names = ("age_t", "age_log1p_t")
    has_age_override = extra.get("age_mode", "default") != "default" or "stitch" in train_cfg(cfg)
    if has_age_override and all(name in prep.names for name in age_names):
        extra["age_columns"] = [prep.names.index(name) for name in age_names]
    sigma_floor = resolved_sigma_floors(prep.guesses, extra.pop("sigma_floor_overrides", None))
    if extra.get("store_per_constant"):
        extra["head_names"] = prep.guesses
    judge = train_cfg(cfg).get("driver_adversary")
    if judge is not None:
        from deep.training.driver_targets import driver_classes  # noqa: PLC0415

        if arch == "h1":
            raise ValueError("train.driver_adversary requires a registry arm")
        classes = driver_classes(prep.stores["train"].meta)
        extra["driver_adversary"] = {
            **judge,
            "hidden": judge.get("hidden"),
            "classes": len(classes),
        }
    model_config = networks.GuesserConfig(
        n_in=0,
        n_ch=len(prep.names),
        kinds=list(prep.kinds),
        slices={},
        sigma_floor=sigma_floor,
        extra=extra,
        **net,
    )
    model = (
        networks.H1Sequence(model_config, 0) if arch == "h1" else networks.build(model_config, 0)
    )
    model = model.to(prep.device)
    model.ch_m.copy_(torch.as_tensor(prep.ch_m))
    model.ch_s.copy_(torch.as_tensor(prep.ch_s))
    model.sc.y_m.copy_(torch.as_tensor(prep.y_m, dtype=torch.float32))
    model.sc.y_s.copy_(torch.as_tensor(prep.y_s, dtype=torch.float32))
    model.base_rate = prep.base
    positive_ratio = (1 - prep.base) / np.maximum(prep.base, BASE_RATE_FLOOR)
    pos_weight = torch.tensor(np.clip(positive_ratio, *POS_WEIGHT_RANGE), dtype=torch.float32)
    # Weighted BCE learns logit(p) + log w, so the logit is shifted back by -log w.
    networks.set_logit_shift(model, -torch.log(pos_weight))
    return model, model_config, pos_weight.to(prep.device)


def resolved_sigma_floors(guesses: list[str], overrides: dict | None) -> list[float]:
    """Return positive sigma floors in the original units of each Gaussian head."""
    overrides = {} if overrides is None else overrides
    if not isinstance(overrides, dict) or overrides.keys() - targets.SIGMA_FLOOR.keys():
        raise ValueError("net.sigma_floor_overrides must map Gaussian head names to floors")
    if any(
        type(value) not in (int, float) or not np.isfinite(value) or value <= 0
        for value in overrides.values()
    ):
        raise ValueError("net.sigma_floor_overrides requires positive finite floors")
    return [
        overrides.get(guess, targets.SIGMA_FLOOR[guess])
        for guess in guesses
        if targets.HEAD_BY_NAME[guess].kind == "gauss"
    ]

===== FILE deep/training/raw_sets.py =====
"""Reading a source's sets for prepare: raw episodes, labelled guesses, scalers, a Store per set."""

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from deep.data import labels
from deep.s2 import features
from deep.training.label_controls import donor_indices, donor_labels, oracle_columns
from deep.training.sources import LegacySource, PackedSource
from deep.training.store import Store, StoreRows

LOG = logging.getLogger("s2.trainer")
LABEL_SD_FLOOR = 1e-6

# One read episode: (episode dict, inputs (ticks, C) float32, fill (ticks, C) bool,
# labels (ticks, K) float32, supervised (ticks,) bool).
RawEpisode = tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class LabelSpec:
    """Which labels a run reads: the guesses and their label modes."""

    guesses: list[str]
    modes: dict | None


@dataclass(frozen=True)
class Scalers:
    """Channel mean / sd (float64) and label mean / sd, base rates of the yes/no heads."""

    channel_mean: np.ndarray
    channel_sd: np.ndarray
    label_mean: np.ndarray
    label_sd: np.ndarray
    base_rate: np.ndarray


@dataclass(frozen=True)
class StoreLayout:
    """How raw episodes become a store: kept guess columns, fill value, gauss / bern columns."""

    keep: np.ndarray
    channel_mean: np.ndarray
    gauss_indices: list[int]
    bern_indices: list[int]
    oracle_scaler: tuple[np.ndarray, np.ndarray] | None = None
    shuffle_seed: int | None = None


def read_sets(
    src: PackedSource | LegacySource,
    sets: tuple[str, ...],
    build: Callable,
    label_spec: "LabelSpec",
    max_len: int | None,
) -> dict[str, list[RawEpisode]]:
    """Return the raw episodes of every set (train cut to max_len ticks when set)."""
    raw = {}
    for set_name in sets:
        rows = []
        for episode_index in src.sets.get(set_name, []):
            episode = src.episode(set_name, episode_index)
            inputs, fill = build(episode)
            episode_labels = labels.labels(
                episode["truth"],
                label_spec.guesses,
                label_spec.modes,
                episode["t"],
                episode["world"],
            ).astype(np.float32)
            supervised = episode["ok"]
            if set_name == "train" and max_len:
                tick_count = int(max_len)
                inputs, fill = inputs[:tick_count], fill[:tick_count]
                episode_labels, supervised = episode_labels[:tick_count], supervised[:tick_count]
                cut_fields = {name: episode[name][:tick_count] for name in ("tick", "t", "events")}
                episode = {**episode, **cut_fields}
            rows.append(
                (
                    episode,
                    np.asarray(inputs, np.float32),
                    np.asarray(fill, bool),
                    episode_labels,
                    np.asarray(supervised, bool),
                )
            )
        raw[set_name] = rows
    return raw


def labelled_guesses(train_rows: list[RawEpisode], guesses: list[str]) -> np.ndarray:
    """Return the indices of the guesses with a label on the supervised train rows.

    Guesses without one (older data) are dropped, as train.resolve does.
    """
    has_label = np.zeros(len(guesses), bool)
    for _, _, _, episode_labels, supervised in train_rows:
        has_label |= np.isfinite(episode_labels[supervised]).any(0)
    if not has_label.all():
        LOG.warning(
            "guesses without labels in the training episodes, dropped: %s",
            [guess for guess, has in zip(guesses, has_label, strict=True) if not has],
        )
    return np.flatnonzero(has_label)


def fit_scalers(
    train_rows: list[RawEpisode], keep: np.ndarray, channel_count: int, layout_indices: tuple
) -> Scalers:
    """Fit the scalers with float64 sums over the supervised train rows (chunked by episode).

    layout_indices: (gauss indices, bern indices) of the kept guesses. A bern head's mean is its
    base rate on the train rows.
    """
    gauss_indices, bern_indices = layout_indices
    label_count = len(keep)
    sum_x, sum_xx, count_x = (
        np.zeros(channel_count),
        np.zeros(channel_count),
        np.zeros(channel_count),
    )
    sum_y, sum_yy, count_y = np.zeros(label_count), np.zeros(label_count), np.zeros(label_count)
    for _, inputs, fill, episode_labels, supervised in train_rows:
        is_used = supervised[:, None] & ~fill & np.isfinite(inputs)
        used_inputs = np.where(is_used, inputs.astype(np.float64), 0.0)
        sum_x += used_inputs.sum(0)
        sum_xx += (used_inputs**2).sum(0)
        count_x += is_used.sum(0)
        kept_labels = episode_labels[:, keep][supervised]
        is_finite = np.isfinite(kept_labels)
        finite_labels = np.where(is_finite, kept_labels, 0.0).astype(np.float64)
        sum_y += finite_labels.sum(0)
        sum_yy += (finite_labels**2).sum(0)
        count_y += is_finite.sum(0)
    with np.errstate(all="ignore"):
        channel_mean = np.nan_to_num(sum_x / count_x)
        channel_sd = np.maximum(
            np.nan_to_num(np.sqrt(np.maximum(sum_xx / count_x - channel_mean**2, 0)), nan=1.0),
            features.MINIMUM_FEATURE_STD,
        )
        label_mean_all = np.nan_to_num(sum_y / count_y)
        label_sd_all = np.nan_to_num(
            np.sqrt(np.maximum(sum_yy / count_y - label_mean_all**2, 0)), nan=1.0
        )
    channel_sd = np.where(count_x > 0, channel_sd, 1.0)
    label_mean, label_sd = np.zeros(label_count), np.ones(label_count)
    label_mean[gauss_indices] = label_mean_all[gauss_indices]
    label_sd[gauss_indices] = np.maximum(label_sd_all[gauss_indices], LABEL_SD_FLOOR)
    if bern_indices:
        base_rate = np.nan_to_num(label_mean_all[bern_indices], nan=0.5)
    else:
        base_rate = np.zeros(0)
    return Scalers(channel_mean, channel_sd, label_mean, label_sd, base_rate)


def build_set_store(
    raw_rows: list[RawEpisode], layout: StoreLayout, device: object, is_resident: bool
) -> Store:
    """Return one set's Store: fill entries and the rows after the cut set to the channel mean.

    The store also gets per-episode label counts (cnt_g, cnt_b) and supervised ticks (n_sup).
    """
    inputs_list, labels_list, lengths, supervised_list, meta = [], [], [], [], []
    channel_mean = layout.channel_mean
    donors = (
        None if layout.shuffle_seed is None else donor_indices(len(raw_rows), layout.shuffle_seed)
    )
    for row_index, (episode, raw_inputs, fill, recipient_truth, recipient_mask) in enumerate(
        raw_rows
    ):
        sensor_mean = channel_mean[: raw_inputs.shape[1]]
        inputs = np.where(fill | ~np.isfinite(raw_inputs), sensor_mean[None], raw_inputs)
        cut = episode.get("cut", -1)
        if cut >= 0:
            inputs[cut:] = sensor_mean  # 0 after scaling from the known cut onward
        if layout.oracle_scaler is not None:
            truths = oracle_columns(recipient_truth[:, layout.keep], layout.oracle_scaler)
            inputs = np.concatenate((inputs, truths), axis=-1)
        episode_labels, supervised = recipient_truth, recipient_mask
        if donors is not None:
            _, _, _, donor_truth, donor_mask = raw_rows[donors[row_index]]
            episode_labels, supervised = donor_labels(donor_truth, donor_mask, len(inputs))
        kept_labels = episode_labels[:, layout.keep]
        kept_labels = np.where(supervised[:, None], kept_labels, np.nan).astype(np.float32)
        inputs_list.append(inputs.astype(np.float32))
        labels_list.append(kept_labels)
        lengths.append(len(inputs))
        supervised_list.append(supervised)
        meta.append(
            dict(
                key=episode["key"],
                epi=int(episode["epi"]),
                tick=episode["tick"],
                t=episode["t"],
                events=episode["events"],
                period_s=episode.get("period_s", np.nan),
                epi_driver=episode.get("epi_driver"),
            )
        )
    padding = channel_mean.astype(np.float32)
    if layout.oracle_scaler is not None and len(layout.keep):
        padding[-len(layout.keep) :] = 1.0
    inputs_list.append(padding[None])
    labels_list.append(np.full((1, len(layout.keep)), np.nan, np.float32))
    rows = StoreRows(
        [record["epi"] for record in meta],
        np.concatenate(inputs_list),
        np.concatenate(labels_list),
        supervised_list,
        lengths,
        meta,
    )
    store = Store(rows, device, is_resident=is_resident)
    host_labels = store.Y_host[:-1]
    gauss_count, bern_count = layout.gauss_indices, layout.bern_indices
    finite_gauss = (
        np.isfinite(host_labels[:, gauss_count]).sum(1)
        if gauss_count
        else np.zeros(len(host_labels))
    )
    finite_bern = (
        np.isfinite(host_labels[:, bern_count]).sum(1) if bern_count else np.zeros(len(host_labels))
    )
    store.cnt_g = np.add.reduceat(finite_gauss, store.off[:-1]) if len(store) else np.zeros(0)
    store.cnt_b = np.add.reduceat(finite_bern, store.off[:-1]) if len(store) else np.zeros(0)
    store.n_sup = np.array([int(rows_on.sum()) for rows_on in supervised_list], np.int64)
    return store

===== FILE deep/training/round1_plan.py =====
"""The Stage 2 round-1 run plan as configs (D20, D21, s2-h1v) and the job-1 trainer configs.

Studies (each a list of runs on the SAME data and split):
  fades      D21: 4 fixed pairs + B (bank)                                             5 runs
  switches   D20: H2, H4, H5 on/off on the H1 core: "factorial" 8 or "oneoff" 4        (choice open)
  layers     s2-h1v test 1: keep each non-empty subset of {F1, F2, F3}                 7 runs
  rivals     s2-h1v: ridge, trees, MLP act/width/depth one at a time, attention        11 runs
  fill       code choice 1: copies, zeros+count, random+count, random+mask (D23),
             zeros+mask, learned+mask                                                  6 runs
  command    code choice 2: use_cmd on / off                                           2 runs
  labels     M1 / M2 / M3 for grip and motor                                           3 runs
The fades study runs first; its winner goes into the others ("base" below), unless told otherwise.

Job 1 (build contract C, graph v2): net_screen() and fade_round() write trainer configs (train.py
--pack): every arm on the same sampler, the same fixed number of updates, the same batch of 8 whole
episodes, seeds 0..S-1. The configs are written as they are built: key order is part of the files.
"""

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deep.experiments.e1_arms import H1_NET, NETS, ROLE
from deep.experiments.legacy_round1 import FADE_PAIRS, H1, SWITCH_OFF, SWITCH_ON
from deep.s1.frame_layout import FADE_BANK_S

SWITCH_NAMES = ("H2", "H4", "H5")
FILLS = {
    "copies": {"fill": "copies"},
    "zeros_count": {"fill": "zeros", "use_count": True},
    "random_count": {"fill": "random", "use_count": True},
    "random_mask": {"fill": "random", "use_mask": True},
    "zeros_mask": {"fill": "zeros", "use_mask": True},
    "learned_mask": {"fill": "zeros", "use_mask": True},
}
NO_LEGACY_SWITCHES = {"arch": "attention", "h2_filters": 0, "h5_summary": 0}


@dataclass(frozen=True)
class RoundBudget:
    """How many runs and how long: seeds 0..seeds-1, learning-curve shares, the fixed budget.

    updates: fixed updates per run, else passes over the train episodes. features: the Stage 2
    feature config, the same for every arm.
    """

    seeds: int = 3
    curve: tuple[float, ...] = (0.25, 0.5)
    updates: int | None = None
    passes: float = 10
    features: dict | None = None


@dataclass(frozen=True)
class RunInputs:
    """A trainer config's inputs besides name, arch, seed and budget; top: extra top-level keys."""

    features: dict | None = None
    net: dict | None = None
    train: dict | None = None
    role: str = "candidate"
    top: dict = field(default_factory=dict)


def merge(*configs: dict) -> dict:
    """Return the configs merged left to right; nested dicts merge, other values replace."""
    merged = {}
    for config in configs:
        for name, value in config.items():
            merged[name] = merge(merged.get(name, {}), value) if isinstance(value, dict) else value
    return merged


def switch_runs(base: dict, switches: str) -> list[dict]:
    """Return the D20 switch runs: "factorial" (8) or "oneoff" (all on, then each one off)."""
    if switches == "factorial":
        combos = itertools.product([0, 1], repeat=3)
    else:
        combos = [(1, 1, 1)] + [tuple(int(j != i) for j in range(3)) for i in range(3)]
    runs = []
    for is_on in combos:
        flags = dict(zip(SWITCH_NAMES, is_on, strict=True))
        parts = [SWITCH_ON[name] if on else SWITCH_OFF[name] for name, on in flags.items()]
        tag = "_".join(f"{name}{'on' if on else 'off'}" for name, on in flags.items())
        runs.append(merge(base, *parts, {"name": f"switch_{tag}"}))
    return runs


def rival_runs(base: dict) -> list[dict]:
    """Return the s2-h1v rival runs: ridge, trees, MLP act / width / depth, attention."""
    runs = [
        merge(base, {"name": "rival_ridge", "model": "ridge"}),
        merge(base, {"name": "rival_trees", "model": "trees"}),
    ]
    for activation in ("relu", "silu", "tanh"):
        runs.append(merge(base, {"name": f"rival_mlp_{activation}", "net": {"act": activation}}))
    for width in ((128, 64), (512, 256)):
        runs.append(merge(base, {"name": f"rival_mlp_w{width[0]}", "net": {"hidden": list(width)}}))
    for depth in ((256,), (256, 128, 64)):
        runs.append(
            merge(base, {"name": f"rival_mlp_d{len(depth)}", "net": {"hidden": list(depth)}})
        )
    runs.append(merge(base, {"name": "rival_attention_layered", "net": NO_LEGACY_SWITCHES}))
    raw_inputs = {"n_raw": 50, "n_thin": 0, "thin_every": 1}
    runs.append(
        merge(
            base,
            {"name": "rival_attention_raw50", "net": NO_LEGACY_SWITCHES, "features": raw_inputs},
        )
    )
    return runs


def plan(base_fades: tuple[float, ...] = (1.0, 3.0), switches: str = "factorial") -> list[dict]:
    """Return every round-1 run config, study by study (see the module docstring)."""
    base = merge(H1, {"features": {"fades_s": list(base_fades)}})
    runs = [
        merge(H1, {"name": f"fades_pair_{pair[0]}_{pair[1]}", "features": {"fades_s": list(pair)}})
        for pair in FADE_PAIRS
    ]
    runs.append(merge(H1, {"name": "fades_B_bank", "fade_method": "B"}))
    runs += switch_runs(base, switches)
    for count in range(1, 4):
        for kept in itertools.combinations(("F1", "F2", "F3"), count):
            layers = {"name": f"layers_{'_'.join(kept)}", "features": {"layers": list(kept)}}
            runs.append(merge(base, layers))
    runs += rival_runs(base)
    # Start fill (code choice 1, s2-code thread 23 Nov): judged on the "first_second" slice.
    for name, fill in FILLS.items():
        extra = {"net": {"learned_fill": True}} if name == "learned_mask" else {}
        runs.append(merge(base, {"name": f"fill_{name}", "features": fill}, extra))
    for use in (True, False):
        command = {"name": f"cmd_{'in' if use else 'out'}", "features": {"use_cmd": use}}
        runs.append(merge(base, command))
    # Label modes for the often-invisible guesses.
    for mode in ("M1", "M2", "M3"):
        runs.append(merge(base, {"name": f"labels_{mode}", "modes": {"grip": mode, "motor": mode}}))
    return runs


def trainer_run(name: str, arch: str, seed: int, budget: dict, inputs: RunInputs) -> dict:
    """Return a packed trainer config with architecture, inputs, budget and seed."""
    train = {
        "seed": seed,
        "batch_episodes": 8,
        "micro": 8,
        "precision": "fp32",
        **budget,
        **(inputs.train or {}),
    }
    return {
        "name": name,
        "arch": arch,
        "role": inputs.role,
        "frame": True,
        "features": dict(inputs.features or {}),
        "guesses": "default",
        "net": dict(inputs.net or {}),
        "train": train,
        **inputs.top,
    }


def run_budget(budget: RoundBudget, share: float = 1.0) -> dict[str, float]:
    """Return the same number of updates for every run: `updates`, or `passes` over the train set.

    A curve point at share f gets passes / f, so it makes the same number of updates on fewer
    episodes, up to one update of rounding.
    """
    if budget.updates:
        return {"updates": int(budget.updates)}
    return {"passes": float(budget.passes) / share}


def fade_round(budget: RoundBudget | None = None) -> list[dict]:
    """Return the fade study on the reference arm (H1 core as an episode model, trainer h1).

    The 4 fixed pairs and the bank (method B), each x seeds, plus the learning curve on the base
    pair (1.0, 3.0); its 100 % point is fades_pair_1.0_3.0. Methods A and C are deleted.
    """
    budget = budget or RoundBudget()
    runs = []
    for seed in range(budget.seeds):
        for pair in FADE_PAIRS:
            inputs = RunInputs(budget.features, {**H1_NET, "fades_s": list(pair)}, role="reference")
            name = f"fades_pair_{pair[0]}_{pair[1]}_s{seed}"
            runs.append(trainer_run(name, "h1", seed, run_budget(budget), inputs))
        bank = RunInputs(
            budget.features, {**H1_NET, "fades_s": list(FADE_BANK_S)}, role="reference"
        )
        runs.append(trainer_run(f"fades_B_bank_s{seed}", "h1", seed, run_budget(budget), bank))
    for share in budget.curve:
        for seed in range(budget.seeds):
            inputs = RunInputs(budget.features, H1_NET, role="reference", top={"train_frac": share})
            name = f"curve_{int(share * 100)}_s{seed}"
            runs.append(trainer_run(name, "h1", seed, run_budget(budget, share), inputs))
    return runs


def net_screen(budget: RoundBudget | None = None, arms: list[str] | None = None) -> list[dict]:
    """Return job 1 screen E1 (graph v2): every arm in NETS x seeds, plus curve points (seed 0).

    All on the trainer's shared sampler and budget (M34: 3 complete rounds). The inputs are the same
    for every arm; Stage 2 feature groups are off by default.
    """
    budget = budget or RoundBudget()
    arms = arms or list(NETS)

    def inputs_of(arm: str, top: dict | None = None) -> RunInputs:
        net = H1_NET if NETS[arm] == "h1" else {}
        return RunInputs(budget.features, net, role=ROLE.get(arm, "candidate"), top=top or {})

    runs = [
        trainer_run(f"{arm}_s{seed}", NETS[arm], seed, run_budget(budget), inputs_of(arm))
        for seed in range(budget.seeds)
        for arm in arms
    ]
    runs += [
        trainer_run(
            f"{arm}_curve{int(share * 100)}_s0",
            NETS[arm],
            0,
            run_budget(budget, share),
            inputs_of(arm, {"train_frac": share}),
        )
        for arm in arms
        for share in budget.curve
    ]
    return runs


def write(
    out: str | Path,
    only: str = "all",
    budget: RoundBudget | None = None,
    **plan_options: Any,  # noqa: ANN401
) -> list[dict]:
    """Write one JSON per run (NNN_<name>.json) for the plan, the fades or the nets; return them."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if only == "all":
        runs = plan(**plan_options)
    elif only == "fades":
        runs = fade_round(budget)
    else:
        runs = net_screen(budget)
    for index, config in enumerate(runs):
        with open(out / f"{index:03d}_{config['name']}.json", "w") as file:
            json.dump(config, file, indent=1)
    names = [config["name"] for config in runs]
    if len(set(names)) != len(names):
        raise ValueError("duplicate run names")
    print(f"{len(runs)} runs written to {out}")
    return runs

===== FILE deep/training/run_comparison.py =====
"""The win rule between two finished runs (contract g): rows by (epi, tick), heads by name."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from deep.training.prediction_files import load_pred

KEY_SPACE_LIMIT = 2**62
TRUTH_TOLERANCE = 1e-6
EXAMPLES_SHOWN = 3


def head_column(predictions: dict[str, Any], guess: str) -> int:
    """Return the column of a head in mu / sigma (gauss) or p (bern): its rank within its kind."""
    index = predictions["guesses"].index(guess)
    return predictions["kinds"][:index].count(predictions["kinds"][index])


def joined_rows(run_a: dict, run_b: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (A's packed row keys, B's row index in A's row order); both must hold the same rows.

    Episode ids go to a dense index first, so the packed key (index * span + tick) cannot overflow
    int64 and alias two different rows.
    """
    episode_ids, dense = np.unique(np.r_[run_a["epi"], run_b["epi"]], return_inverse=True)
    span = int(max(run_a["tick"].max(initial=0), run_b["tick"].max(initial=0))) + 1
    if len(episode_ids) * span >= KEY_SPACE_LIMIT:
        raise ValueError(
            f"(epi, tick) key space too large: {len(episode_ids)} episodes x {span} ticks"
        )
    row_count_a = len(run_a["epi"])
    keys_a = dense[:row_count_a] * span + run_a["tick"]
    keys_b = dense[row_count_a:] * span + run_b["tick"]
    only_a, only_b = np.setdiff1d(keys_a, keys_b), np.setdiff1d(keys_b, keys_a)
    if len(only_a) or len(only_b):
        examples = [
            (int(episode_ids[key // span]), int(key % span))
            for key in np.r_[only_a[:EXAMPLES_SHOWN], only_b[:EXAMPLES_SHOWN]]
        ]
        raise ValueError(
            f"rows differ: {len(only_a)} only in A, {len(only_b)} only in B, "
            f"e.g. (epi, tick) {examples}"
        )
    order = np.argsort(keys_b)
    rows_b = order[np.searchsorted(keys_b, keys_a, sorter=order)]
    assert (keys_b[rows_b] == keys_a).all()
    return keys_a, rows_b


def check_truths(run_a: dict, run_b: dict, rows_b: np.ndarray, common: list[str]) -> None:
    """Raise when a shared head has two kinds, or its truths differ (> 1e-6) on a shared row."""
    for guess in common:
        index_a, index_b = run_a["guesses"].index(guess), run_b["guesses"].index(guess)
        if run_a["kinds"][index_a] != run_b["kinds"][index_b]:
            raise ValueError(
                f"{guess}: kind {run_a['kinds'][index_a]} in A, {run_b['kinds'][index_b]} in B"
            )
        truth_a = run_a["Y"][:, index_a].astype(float)
        truth_b = run_b["Y"][rows_b, index_b].astype(float)
        finite_a, finite_b = np.isfinite(truth_a), np.isfinite(truth_b)
        both = finite_a & finite_b
        is_close = np.abs(np.where(both, truth_a - truth_b, 0)) <= TRUTH_TOLERANCE
        is_bad = (finite_a != finite_b) | (both & ~is_close)
        if is_bad.any():
            row = int(np.flatnonzero(is_bad)[0])
            raise ValueError(
                f"{guess}: truth differs on {int(is_bad.sum())} rows, e.g. (epi, tick) "
                f"({int(run_a['epi'][row])}, {int(run_a['tick'][row])}): "
                f"A {truth_a[row]} vs B {truth_b[row]}"
            )


def head_predictions(run: dict, rows: np.ndarray, gauss: list[str], bern: list[str]) -> dict:
    """Return mu / sigma (gauss heads) and p (bern heads) of a run on the given rows, head order."""

    def columns(name: str, heads: list[str]) -> np.ndarray:
        return run[name][rows][:, [head_column(run, head) for head in heads]]

    return {"mu": columns("mu", gauss), "sigma": columns("sigma", gauss), "p": columns("p", bern)}


def parameter_count(run_dir: str | Path) -> int | None:
    """Return the run's parameter count from report.json (None without one)."""
    report_path = Path(run_dir) / "report.json"
    if not report_path.exists():
        return None
    with open(report_path) as file:
        return json.load(file).get("run", {}).get("n_params")


def compare(
    run_a: str | Path,
    run_b: str | Path,
    split: str = "val",
    bootstrap_count: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Return the win rule between two finished runs (contract g), positive = A better.

    Hard error: missing keys, duplicate keys, rows in one file only, truths that differ (> 1e-6)
    for a shared row and head, a head with two kinds, non-finite predictions. Heads in one run only
    are listed, not scored.
    """
    from deep.s2 import evaluation  # noqa: PLC0415 - the evaluation code loads with a comparison

    predictions_a, predictions_b = load_pred(run_a, split), load_pred(run_b, split)
    keys_a, rows_b = joined_rows(predictions_a, predictions_b)
    common = [guess for guess in predictions_a["guesses"] if guess in predictions_b["guesses"]]
    if not common:
        raise ValueError("no head in common")
    check_truths(predictions_a, predictions_b, rows_b, common)
    kinds = [predictions_a["kinds"][predictions_a["guesses"].index(guess)] for guess in common]
    gauss = [guess for guess, kind in zip(common, kinds, strict=True) if kind == "gauss"]
    bern = [guess for guess, kind in zip(common, kinds, strict=True) if kind == "bern"]
    rows_a = np.arange(len(keys_a))
    bundle = SimpleNamespace(
        Y=predictions_a["Y"][:, [predictions_a["guesses"].index(guess) for guess in common]],
        guesses=common,
        kinds=kinds,
        epi=predictions_a["epi"],
    )
    result = evaluation.compare_predictions(
        head_predictions(predictions_a, rows_a, gauss, bern),
        head_predictions(predictions_b, rows_b, gauss, bern),
        bundle,
        draw_count=bootstrap_count,
        seed=seed,
    )
    result.update(
        split=split,
        samples=int(len(keys_a)),
        episodes=int(len(np.unique(predictions_a["epi"]))),
        params=[parameter_count(run_a), parameter_count(run_b)],
        runs=[str(run_a), str(run_b)],
        heads_only_a=[guess for guess in predictions_a["guesses"] if guess not in common],
        heads_only_b=[guess for guess in predictions_b["guesses"] if guess not in common],
        note="positive = A better; verdict at 2 SE (episode-block paired bootstrap); "
        "ties go to the smaller model (win rule, proposal)",
    )
    print(json.dumps(result["tallies"]), result["params"])
    return result

===== FILE deep/training/run_config.py =====
"""Training settings: the TRAIN defaults, the keys left out of the resume key, and validation."""

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class StitchSettings:
    """Enabled stitching settings, with sequence and chunk lengths in seconds."""

    enabled: bool = False
    min_length_s: float = 24.0
    max_length_s: float = 60.0
    chunk_s: float = 12.0
    batch_sequences: int = 8
    validation_seed: int = 0
    is_batched: bool = True  # all sequences of a micro-batch in one padded forward per chunk
    micro_sequences: int = 0  # sequences per forward (0 = the whole logical batch)


# The key names are the run config format (config.json "train" block), so they stay short.
TRAIN = dict(
    updates=None,
    passes=None,
    batch_episodes=8,
    micro=8,
    lr=1e-3,
    wd=1e-4,
    warmup=0.05,
    lr_end=0.05,
    clip=1.0,
    seed=0,
    precision="fp32",
    log_every=50,
    fit_subset=64,
    ckpt_every_s=300.0,
    ckpt_every=0,
    pred_batch=32,
    max_len=None,
    select_heads="default",
)
# These change no weight, so they are left out of the resume key.
ROUND2_NET_DEFAULTS = {
    "store_leak_s": None,
    "store_leak_scope": "all",
    "store_surprise_k": None,
    "store_fast_s": None,
    "store_per_constant": False,
    "lru_keep_cap_s": None,
    "sigma_floor_overrides": None,
    "trunk_dropout": 0.0,
    "attn_efficient_chunks": False,
}
ROUND2_TRAIN_DEFAULTS = {
    "driver_adversary": None,
    "oracle_inputs": False,
    "shuffled_labels": None,
}

NOT_IN_KEY = ("ckpt_every_s", "ckpt_every", "pred_batch", "_kill_at")


def stitch_settings(train_settings: dict[str, Any]) -> StitchSettings | None:
    """Return validated stitching settings or None for the episode path."""
    options = train_settings.get("stitch", {})
    if not isinstance(options, dict) or type(options.get("enabled", False)) is not bool:
        raise ValueError("train.stitch must be an object with a boolean enabled field")
    if not options.get("enabled"):
        return None
    unknown = options.keys() - StitchSettings.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(f"unknown train.stitch keys: {sorted(unknown)}")
    settings = StitchSettings(**{"batch_sequences": train_settings["batch_episodes"], **options})
    lengths_s = (settings.min_length_s, settings.max_length_s, settings.chunk_s)
    if any(
        type(length_s) not in (float, int) or not math.isfinite(length_s) or length_s <= 0
        for length_s in lengths_s
    ):
        raise ValueError("train.stitch lengths and chunk_s must be positive finite seconds")
    if settings.min_length_s > settings.max_length_s:
        raise ValueError("train.stitch.min_length_s must be <= max_length_s")
    if type(settings.batch_sequences) is not int or settings.batch_sequences < 1:
        raise ValueError("train.stitch.batch_sequences must be a positive integer")
    if type(settings.validation_seed) is not int or settings.validation_seed < 0:
        raise ValueError("train.stitch.validation_seed must be a nonnegative integer")
    if type(settings.micro_sequences) is not int or settings.micro_sequences < 0:
        raise ValueError("train.stitch.micro_sequences must be a nonnegative integer")
    return settings


def train_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the run's train settings: TRAIN with the config's "train" block on top, checked."""
    settings = {**TRAIN, **cfg.get("train", {})}
    unknown = settings.keys() - TRAIN.keys() - ROUND2_TRAIN_DEFAULTS.keys() - {"_kill_at", "stitch"}
    if unknown:
        raise ValueError(f"unknown train keys: {sorted(unknown)}")
    validate_round2_train(settings)
    for name, default in ROUND2_TRAIN_DEFAULTS.items():
        if settings.get(name) == default:
            settings.pop(name, None)
    if settings["precision"] not in ("fp32", "bf16"):
        raise ValueError(f"precision {settings['precision']!r}: fp32 or bf16")
    stitching = stitch_settings(settings)
    if stitching is not None:
        settings["stitch"] = asdict(stitching)
        # The episode cap belongs to the episode path. Stitching needs whole episodes.
        settings["max_len"] = None
    else:
        settings.pop("stitch", None)
    if stitching is None and settings["batch_episodes"] % settings["micro"]:
        raise ValueError(
            f"micro {settings['micro']} must divide batch_episodes {settings['batch_episodes']}"
        )
    return settings


def config_for_hash(config: dict[str, Any]) -> dict[str, Any]:
    """Omit explicit default switches from an existing run's config identity."""
    result = dict(config)
    train = config.get("train", {})
    stitch = train.get("stitch")
    if isinstance(stitch, dict) and not stitch.get("enabled"):
        result["train"] = {name: value for name, value in train.items() if name != "stitch"}
        if not result["train"]:
            result.pop("train")
    net = config.get("net", {})
    if net.get("age_mode") == "default" and net.get("extra", {}).get("age_mode") is None:
        result["net"] = {name: value for name, value in net.items() if name != "age_mode"}
        if not result["net"]:
            result.pop("net")
    for group, defaults in (
        ("net", ROUND2_NET_DEFAULTS),
        ("train", ROUND2_TRAIN_DEFAULTS),
        ("features", {"physics_inputs": False}),
    ):
        fields = result.get(group)
        if fields is not None and any(
            fields.get(name, ...) == default for name, default in defaults.items()
        ):
            kept = {
                name: value for name, value in fields.items() if value != defaults.get(name, ...)
            }
            if kept:
                result[group] = kept
            else:
                result.pop(group)
    return result


def validate_round2_train(settings: dict[str, Any]) -> None:
    """Check the oracle switch, shuffle seed, and driver-judge parameters."""
    if type(settings.get("oracle_inputs", False)) is not bool:
        raise ValueError("train.oracle_inputs must be boolean")
    shuffle = settings.get("shuffled_labels")
    if shuffle is not None and (
        not isinstance(shuffle, dict)
        or shuffle.keys() != {"seed"}
        or type(shuffle["seed"]) is not int
        or shuffle["seed"] < 0
    ):
        raise ValueError("train.shuffled_labels must select a nonnegative integer seed")
    judge = settings.get("driver_adversary")
    if judge is None:
        return
    if not isinstance(judge, dict) or judge.keys() - {"lambda", "hidden"} or "lambda" not in judge:
        raise ValueError("train.driver_adversary must specify lambda and optional hidden")
    strength, width = judge["lambda"], judge.get("hidden")
    if type(strength) not in (int, float) or not math.isfinite(strength) or strength < 0:
        raise ValueError("train.driver_adversary.lambda must be finite and nonnegative")
    if width is not None and (type(width) is not int or width <= 0):
        raise ValueError("train.driver_adversary.hidden must be null or a positive integer")

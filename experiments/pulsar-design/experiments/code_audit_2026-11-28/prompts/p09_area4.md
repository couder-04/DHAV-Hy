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

===== FILE deep/training/run_outputs.py =====
"""One run end to end: prepare -> fit -> calibration -> prediction files -> DONE.json (last).

The run folder: metrics.jsonl, checkpoint/ (slot0 / slot1, best.pt, final.pt), calibration.json,
{set}_pred.npz per scored set, and DONE.json, whose "files" list every file with its SHA-256.
"""

import contextlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deep.training.checkpoint_io import atomic_json, atomic_torch
from deep.training.hashing import resume_key, sha_file
from deep.training.prediction import PRED_SETS, PredictionOptions, predict, write_pred
from deep.training.preparation import Prepared, prepare
from deep.training.run_config import stitch_settings, train_cfg
from deep.training.sources import PackedSource
from deep.training.stitched_prediction import predict_stitched

if TYPE_CHECKING:
    import torch

    from deep.s2.networks import GuesserConfig
    from deep.s2.networks.base import Base

LOG = logging.getLogger("s2.trainer")


def model_record(
    model: "torch.nn.Module",
    model_config: "GuesserConfig",
    prep: Prepared,
    cfg: dict[str, Any],
    info: dict[str, Any],
) -> dict[str, Any]:
    """Return the reusable model file: weights (scalers, c_k, logit_shift inside), cfg, inputs."""
    from deep.s2 import losses  # noqa: PLC0415 - the networks load with torch

    return dict(
        state_dict=model.state_dict(),
        cfg=model_config.to_dict(),
        arch=model_config.extra["arch"],
        inputs=prep.names,
        features=cfg.get("features"),
        frame=cfg.get("frame", True),
        guesses=prep.guesses,
        kinds=prep.kinds,
        modes=prep.modes,
        head_order=info["heads"],
        select_heads=info["select_heads"],
        calib=info["calibration"]["c_k"],
        n_params=losses.parameter_count(model),
        update=info["updates"],
        resume_key=info["resume_key"],
    )


def done_ok(out: str | Path, key: str | None = None) -> dict[str, Any] | None:
    """Return the DONE record when every file it lists is there with its SHA-256 (else None).

    Raises when the run finished with another resume key than the given one.
    """
    path = Path(out) / "DONE.json"
    if not path.exists():
        return None
    with open(path) as file:
        done = json.load(file)
    if key is not None and done.get("resume_key") != key:
        raise ValueError(
            f"{path}: finished with resume key {str(done.get('resume_key'))[:12]}, "
            f"this run is {key[:12]}: use a fresh --out"
        )
    for name, digest in done.get("files", {}).items():
        file_path = Path(out) / name
        if not file_path.exists() or sha_file(file_path) != digest:
            return None
    return done


def write_predictions(
    model: "Base[Any]", prep: Prepared, out: Path, settings: dict, files: dict
) -> dict[str, dict]:
    """Write {set}_pred.npz per scored set (checked by the comparator before DONE); return sets."""
    # deep.training.experiments imports deep.experiments, which reads the job graph (import cycle).
    from deep.training import experiments  # noqa: PLC0415

    sets = {}
    options = PredictionOptions(settings["precision"], settings["pred_batch"], prep.stride)
    stitching = stitch_settings(settings)
    for set_name in prep.score_sets:
        store = prep.stores.get(set_name)
        if store is None or not len(store):
            sets[set_name] = dict(episodes=0, rows=0, file=None)
            continue
        predictions = predict(model, store, options)
        name = f"{set_name}_pred.npz"
        write_pred(out / name, predictions, prep.guesses, prep.kinds)
        experiments.load_pred(out, set_name)  # the comparator's own checks, before DONE
        files[name] = sha_file(out / name)
        sets[set_name] = dict(episodes=len(store), rows=int(len(predictions["epi"])), file=name)
        if stitching is not None and set_name in PRED_SETS:
            sequence_predictions, metadata = predict_stitched(model, store, stitching, options)
            stitched_name = f"{set_name}_stitched_pred.npz"
            write_pred(
                out / stitched_name,
                sequence_predictions,
                prep.guesses,
                prep.kinds,
                extra_arrays=metadata,
            )
            experiments.load_pred(out, f"{set_name}_stitched")
            files[stitched_name] = sha_file(out / stitched_name)
    return sets


def done_record(cfg: dict, prep: Prepared, info: dict, extra: dict) -> dict[str, Any]:
    """Return DONE.json; extra holds key, n_params, sets and files."""
    return dict(
        status="DONE",
        name=cfg.get("name"),
        arch=info["cfg"].extra["arch"],
        resume_key=extra["key"],
        updates=info["updates"],
        batch_episodes=info["batch_episodes"],
        micro=info["micro"],
        ticks=info["ticks"],
        label_entries=info["label_entries"],
        sampler=info["sampler"],
        n_train=info["n_train"],
        n_params=extra["n_params"],
        seed=info["seed"],
        precision=info["precision"],
        best_val_fit=info["best_val_fit"],
        c_k=info["calibration"]["c_k"],
        resumed=info["resumed"],
        rejected_checkpoints=info["rejected_checkpoints"],
        sets=extra["sets"],
        files=extra["files"],
        inputs=len(prep.names),
        guesses=prep.guesses,
        select_heads=info["select_heads"],
        dropped_blowup_train=info["dropped_blowup_train"],
        elapsed_s=info["elapsed_s"],
        data=prep.src.data_id,
        split=prep.src.split_id,
    )


def run(
    src: Any,  # noqa: ANN401 - PackedSource, LegacySource, or None with prep
    cfg: dict[str, Any],
    out: str | Path,
    device: "torch.device | str" = "cpu",
    prep: Prepared | None = None,
) -> dict[str, Any]:
    """Prepare (unless given), fit, calibrate, write the prediction files, then DONE.json.

    A run already DONE with the same resume key and intact files is skipped (its DONE record is
    returned).
    """
    # fit lives in deep.training.trainer, which re-exports this module's names.
    from deep.training import trainer  # noqa: PLC0415

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = train_cfg(cfg)
    prep = prep or prepare(src, cfg, device)
    key = resume_key(cfg, prep, settings)
    done = done_ok(out, key)
    if done is not None:
        LOG.info("%s already DONE (%s): skipped", out, key[:12])
        return done
    model, info = trainer.fit(prep, cfg, out)
    files = {}
    atomic_json(out / "calibration.json", info["calibration"])
    files["calibration.json"] = sha_file(out / "calibration.json")
    record = model_record(model, info["cfg"], prep, cfg, info)
    atomic_torch(record, out / "checkpoint" / "final.pt")
    files["checkpoint/final.pt"] = sha_file(out / "checkpoint" / "final.pt")
    sets = write_predictions(model, prep, out, settings, files)
    files["metrics.jsonl"] = sha_file(out / "metrics.jsonl")
    extra = dict(key=key, n_params=record["n_params"], sets=sets, files=files)
    done = done_record(cfg, prep, info, extra)
    atomic_json(out / "DONE.json", done)
    return done


def train_run(
    config: dict[str, Any],
    data_view: Any,  # noqa: ANN401 - a PackedView, a trainer source or a Prepared dataset
    out_dir: str | Path,
    device: "torch.device | str" = "cpu",
    stream: "torch.cuda.Stream | None" = None,
) -> Path:
    """Run a scheduled job from a PackedView, trainer source or Prepared dataset (contract C).

    Return the run directory and write the job status as "done" in DONE.json.
    """
    import torch  # noqa: PLC0415 - torch loads with the trainer

    prep = data_view if isinstance(data_view, Prepared) else None
    src = None if prep is not None else data_view
    if src is not None and not hasattr(src, "fit_set") and hasattr(src, "directory"):
        src = PackedSource(src.directory)
    stream_context = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
    with stream_context:
        run(src, config, out_dir, device, prep=prep)
    done_path = Path(out_dir) / "DONE.json"
    if done_path.exists():
        with open(done_path) as file:
            done = json.load(file)
        done["status"] = "done"
        atomic_json(done_path, done)
    return Path(out_dir)

===== FILE deep/training/sampler.py =====
"""The episode sampler: a pure function of (train keys, seed, update)."""

import hashlib

import numpy as np

CACHED_EPOCHS = 4


class EpisodeSampler:
    """Batches of `batch` positions into the train episode list.

    Epoch k is permutation k (seeded by (seed, k)) of the list sorted by key; batches run on across
    epochs. Stateless apart from the update counter.
    """

    def __init__(self, n: int, seed: int, batch: int) -> None:
        if n < 1:
            raise ValueError("no train episodes")
        self.n, self.seed, self.batch = n, int(seed), int(batch)
        self._orders = {}

    def order(self, epoch: int) -> np.ndarray:
        """Return the episode order of one epoch, int64 (n,)."""
        if epoch not in self._orders:
            if len(self._orders) > CACHED_EPOCHS:
                self._orders.clear()
            self._orders[epoch] = np.random.default_rng([self.seed, epoch]).permutation(self.n)
        return self._orders[epoch]

    def batch_at(self, update: int) -> np.ndarray:
        """Return the train episode indices of one update, int64 (batch,)."""
        positions = np.arange(update * self.batch, (update + 1) * self.batch)
        return np.array(
            [self.order(int(position // self.n))[position % self.n] for position in positions],
            np.int64,
        )

    def receipt(self, updates: int, keys: list[str]) -> str:
        """Return the SHA-256 of the ordered episode keys of every update.

        Equal across arms means the same training stream.
        """
        digest = hashlib.sha256()
        for update in range(updates):
            batch_keys = "|".join(keys[index] for index in self.batch_at(update))
            digest.update((batch_keys + "\n").encode())
        return digest.hexdigest()

===== FILE deep/training/schedule.py =====
"""Learning-rate schedule and the number of updates of a run."""

import math
from typing import Any


def lr_at(
    update: int, update_count: int, lr: float, warmup: float = 0.05, end: float = 0.05
) -> float:
    """Return the learning rate of one update.

    Linear warm-up over round(warmup x update_count) updates (at least 1), then a cosine from lr
    down to end x lr.
    """
    warmup_updates = max(1, int(round(warmup * update_count)))
    if update < warmup_updates:
        return lr * (update + 1) / warmup_updates
    progress = (update - warmup_updates) / max(1, update_count - warmup_updates)
    return lr * (end + (1 - end) * 0.5 * (1 + math.cos(math.pi * progress)))


def n_updates(train_settings: dict[str, Any], train_episode_count: int) -> int:
    """Return the fixed update budget: `updates`, or `passes` over the train episodes."""
    if train_settings["updates"]:
        return int(train_settings["updates"])
    if train_settings["passes"]:
        episodes_seen = train_settings["passes"] * train_episode_count
        return int(math.ceil(episodes_seen / train_settings["batch_episodes"]))
    raise ValueError(
        "train needs `updates` (or `passes`): the budget is fixed, the same for every arm"
    )

===== FILE deep/training/sources.py =====
"""Training data sources: a verified pack with its split, or train.py's collect folders.

A source gives the trainer episodes as dicts: frames (ticks, channels), truth, t (s), tick, events,
world, phys (driver calibration), key, epi, cut (first unsupervised tick, -1 for none) and ok
(ticks,) bool, the supervised rows. The attribute names are read by the trainer and the tests.
"""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from deep.data import episodes, labels, split
from deep.s1.physics_channels import PhysicsCalibration, frame_channels
from deep.s2 import features, targets
from deep.training.hashing import canon, sha_bytes
from deep.training.prediction import PRED_SETS

LOG = logging.getLogger("s2.trainer")
TRAIN_FRACTION_SEED = 1000  # the fixed shuffle of train keys a fraction takes a prefix of
EPISODE_ARRAYS = ("seen", "truth", "act", "t", "tick", "events")


def select_set(spec: str | list[str] | None, guesses: list[str]) -> list[str]:
    """Return the heads averaged in the per-guess selection score.

    The default uses heads read by a later stage. Motor is deferred until N4 measures the
    driver-cap leak (test plan 20.1 #9).
    """
    if spec in (None, "default"):
        return [
            name
            for name in guesses
            if name in targets.HEAD_BY_NAME
            and targets.HEAD_BY_NAME[name].read_by
            and name != "motor"
        ]
    missing = [guess for guess in spec if guess not in guesses]
    if missing:
        LOG.warning("select_heads not among this run's guesses, left out: %s", missing)
    return [guess for guess in guesses if guess in spec]


class PackedSource:
    """Read the training and validation sets of a data pack.

    Supervise finite frames before the episode cut. Count blow-up episodes in training accounting
    and omit them from the training set. A training fraction below one selects a prefix of a fixed
    shuffle of training keys.
    """

    def __init__(
        self,
        pack_dir: str | Path,
        split_json: str | Path | None = None,
        verify_hashes: bool = True,
        train_frac: float = 1.0,
        filters: dict | None = None,
    ) -> None:
        from deep.data import cleaning, pack  # noqa: PLC0415 - the pack code loads with a pack

        self.view = pack.open_packed(pack_dir, split.SETS, verify_hashes=verify_hashes)
        manifest = self.view.manifest
        if split_json is not None:
            split_record = split.load_split(split_json)
            if manifest.get("split_hash") not in (None, split_record["split_hash"]):
                raise ValueError(
                    f"pack {pack_dir} was built from split {manifest.get('split_hash')}, not "
                    f"{split_record['split_hash']} ({split_json})"
                )
        self.split_id = manifest.get("split_hash")
        file_hashes = {name: entry["sha256"] for name, entry in manifest["files"].items()}
        self.data_id = sha_bytes(canon(file_hashes).encode())
        row_filters = filters if filters is not None else cleaning.filters(self.view)
        self.row_ok = np.asarray(row_filters["row_ok"])
        self.train_rows = np.asarray(row_filters["train_rows"])
        self.blow = np.asarray(row_filters["episode_blowup"])
        self.cut = np.asarray(row_filters["episode_cut"])
        self.sets = {set_name: self._set_episodes(set_name) for set_name in split.SETS}
        self.dropped_blowup = int(
            sum(
                self.blow[episode]
                for episode in self.view.episode_indices
                if self.view.set_of(episode) == "train"
            )
        )
        if train_frac < 1.0:
            self.sets["train"] = self._train_prefix(train_frac)
        self.fit_set = "val_fit"
        self.score_sets = PRED_SETS
        self.stride = 1

    def _set_episodes(self, set_name: str) -> list[int]:
        """Return the episodes of one set sorted by key (train without the blow-up episodes)."""
        set_code = split.SETS.index(set_name)
        episode_indices = [
            int(episode)
            for episode in self.view.episode_indices
            if int(self.view.arrays["epi_set"][episode]) == set_code
        ]
        if set_name == "train":
            episode_indices = [episode for episode in episode_indices if not self.blow[episode]]
        return sorted(episode_indices, key=lambda episode: self.view.keys[episode])

    def _train_prefix(self, train_frac: float) -> list[int]:
        """Return the train episodes in a prefix of the fixed shuffle (at least 1), key order."""
        shuffled = list(self.sets["train"])
        np.random.default_rng(TRAIN_FRACTION_SEED).shuffle(shuffled)
        keep = set(shuffled[: max(1, int(train_frac * len(shuffled)))])
        return [episode for episode in self.sets["train"] if episode in keep]

    def episode(self, set_name: str, episode_index: int) -> dict[str, Any]:
        """Return one episode of a set (train rows use the train filter, others row_ok)."""
        record = self.view.episode(episode_index, names=EPISODE_ARRAYS)
        first_row, end_row = record["rows"]
        rows = self.train_rows if set_name == "train" else self.row_ok
        return dict(
            frames=np.asarray(record["seen"]),
            truth=np.asarray(record["truth"]),
            t=np.asarray(record["t"], np.float64),
            tick=np.asarray(record["tick"], np.int64),
            events=np.asarray(record["events"], np.float32),
            world=record["world"],
            phys=self.view.manifest["phys"].get(record["driver"], {}),
            key=record["key"],
            epi=episode_index,
            epi_driver=int(self.view.arrays["epi_driver"][episode_index]),
            period_s=record["period"],
            cut=int(self.cut[episode_index]),
            ok=rows[first_row:end_row].copy(),
        )


class LegacySource:
    """Read Phase 1 collect folders using the training and validation split.

    The final run includes the test set. Training follows the Phase 1 sequence cutoff. Validation
    and test score every stride ticks so comparison can join their results with the feature model's
    results.
    """

    def __init__(self, data: object, sp: dict, fc: object, final: bool = False) -> None:
        self.data, self.fc = data, fc
        set_names = ("train", "val") + (("test",) if final else ())
        self.sets = {name: sorted(int(index) for index in sp[name]) for name in set_names}
        self.slices = {
            int(data.epi[first]): (first, end) for first, end in episodes.episode_slices(data.epi)
        }
        self.data_id = data.digest
        sets_without_test = {name: ids for name, ids in self.sets.items() if name != "test"}
        self.split_id = sha_bytes(canon(sets_without_test).encode())
        self.fit_set = "val"
        self.score_sets = ("val",) + (("test",) if final else ())
        self.stride = fc.stride
        self.dropped_blowup = 0

    def episode(self, set_name: str, episode_index: int) -> dict[str, Any]:
        """Return one episode; with drop_after_fall the rows from the first bad tick on are off."""
        data, (first, end) = self.data, self.slices[episode_index]
        truth, time_s = data.truth[first:end], data.t[first:end]
        ok = np.ones(end - first, bool)
        fall_tick, _ = episodes.first_bad(truth)
        is_cut = self.fc.drop_after_fall and fall_tick is not None
        if is_cut:
            ok[fall_tick:] = False
        return dict(
            frames=(data.seen if self.fc.seen == "seen" else data.clean)[first:end],
            truth=truth,
            t=np.asarray(time_s, np.float64),
            tick=np.arange(end - first, dtype=np.int64),
            events=labels.event_tags(truth, time_s)[0].astype(np.float32),
            world=episodes.world_of(data, episode_index),
            phys=data.phys.get(episodes.driver_of(data, episode_index), {}),
            key=str(episode_index),
            epi=episode_index,
            cut=fall_tick if is_cut else -1,
            ok=ok,
        )

    def inputs(self, episode: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Return (frame channels (ticks, channels), fill mask of the same shape, all False)."""
        channels = frame_channels(
            episode["frames"],
            include_commands=self.fc.use_cmd,
            include_physics=self.fc.physics,
            calibration=PhysicsCalibration.from_dict(episode["phys"]),
        )
        return channels, np.zeros(channels.shape, bool)


def packed_inputs(cfg: dict[str, Any]) -> tuple[Callable, list[str]]:
    """Return (build(episode) -> (inputs, fill mask), input names): frame and Stage 2 groups."""
    feature_config = features.FeatureConfig.from_dict(cfg.get("features"))
    feature_builder = features.FeatureBuilder(feature_config)
    include_frame = bool(cfg.get("frame", True))
    include_features = feature_config.size() > 0
    if not include_frame and not include_features:
        raise ValueError("no inputs: frame is off and no features group is on")

    def build(episode: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        frames = features.hold_last(episode["frames"])
        parts, fills = [], []
        if include_frame:
            parts.append(frames)
            fills.append(np.zeros(frames.shape, bool))
        if include_features:
            # Use nominal robot calibration, independent of the collection driver.
            values, fill = feature_builder.batch(frames)
            parts.append(values)
            fills.append(np.asarray(fill, bool))
        return np.concatenate(parts, 1), np.concatenate(fills, 1)

    names = (features.frame_channel_names() if include_frame else []) + feature_config.names()
    return build, names

===== FILE deep/training/stitched_batch.py =====
"""Pad several stitched sequences into one (sequence, tick) batch for the GPU.

Padding sits only at the END of each sequence and points at the store's pad row (channel-mean
inputs, NaN labels): padded ticks add nothing to the loss and come after every real tick, so they
cannot change any state a real tick reads. Chunks are fixed tick windows shared by the whole batch.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.training.stitched_sequence import SequenceRows
from deep.training.store import Store

if TYPE_CHECKING:
    import torch

NO_EPISODE = -1


@dataclass(frozen=True)
class PaddedSequences:
    """Device tensors of one padded batch.

    row_index (sequence, tick) int64 store rows (pad row after the end); elapsed_s (sequence, tick)
    float32 seconds since the sequence start (continued past the end at the nominal period);
    episode_index (sequence, tick) int64 store episode, NO_EPISODE on padding; lengths (sequence,).
    """

    row_index: "torch.Tensor"
    elapsed_s: "torch.Tensor"
    episode_index: "torch.Tensor"
    lengths: np.ndarray

    @property
    def tick_count(self) -> int:
        """Return the padded length in ticks."""
        return int(self.row_index.shape[1])


def pad_sequences(sequences: list[SequenceRows], store: Store) -> PaddedSequences:
    """Return the padded batch of the given sequences on the store's row device."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    lengths = np.array([len(rows.row_indices) for rows in sequences], np.int64)
    tick_count = int(lengths.max())
    row_index = np.full((len(sequences), tick_count), store.pad_row, np.int64)
    elapsed_s = np.zeros((len(sequences), tick_count), np.float64)
    episode_index = np.full((len(sequences), tick_count), NO_EPISODE, np.int64)
    for position, rows in enumerate(sequences):
        length = lengths[position]
        row_index[position, :length] = rows.row_indices
        elapsed_s[position, :length] = rows.sequence_time_s
        episode_index[position, :length] = rows.episode_indices
        extra_ticks = np.arange(1, tick_count - length + 1)
        elapsed_s[position, length:] = rows.sequence_time_s[-1] + extra_ticks * FRAME_PERIOD_S
    device = store.x.device
    return PaddedSequences(
        torch.as_tensor(row_index, device=device),
        torch.as_tensor(elapsed_s, dtype=torch.float32, device=device),
        torch.as_tensor(episode_index, device=device),
        lengths,
    )


def chunk_slices(tick_count: int, chunk_s: float) -> list[slice]:
    """Return consecutive tick windows of chunk_s seconds at the nominal 50 Hz period."""
    chunk_ticks = max(1, round(chunk_s / FRAME_PERIOD_S))
    return [
        slice(start, min(start + chunk_ticks, tick_count))
        for start in range(0, tick_count, chunk_ticks)
    ]

===== FILE deep/training/stitched_prediction.py =====
"""Run fixed stitched validation sequences and retain original episode row keys."""

from typing import TYPE_CHECKING

import numpy as np

from deep.training.prediction import (
    OUTPUT_HEADS,
    PREDICTION_FIELDS,
    PredictionOptions,
    add_episode_rows,
    autocast_context,
    joined_rows,
    prediction_mask,
)
from deep.training.run_config import StitchSettings
from deep.training.stitched_sampler import StitchedSampler
from deep.training.stitched_sequence import SequenceRows, episode_durations_s, sequence_rows
from deep.training.store import Store

if TYPE_CHECKING:
    from deep.s2.networks.base import Base

STITCHED_FIELDS = ("sequence_id", "seam_age_s", "sequence_time_s", "trunk_norm")


def _batch_outputs(
    model: "Base", store: Store, rows: list[SequenceRows], chunk_s: float, precision: str
) -> list[dict[str, np.ndarray]]:
    """Return per sequence the physical head outputs and trunk norms, (tick, ...) host arrays."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    from deep.s2.networks.chunk import ChunkClock  # noqa: PLC0415
    from deep.s2.networks.h1_parts import to_units  # noqa: PLC0415
    from deep.training.stitched_batch import chunk_slices, pad_sequences  # noqa: PLC0415

    batch = pad_sequences(rows, store)
    outputs = {name: [] for name in (*OUTPUT_HEADS, "trunk_norm")}
    state = model.zero_state(len(rows), store.x.new_zeros((), device=store.device))
    with torch.no_grad():
        for chunk in chunk_slices(batch.tick_count, chunk_s):
            chunk_rows = batch.row_index[:, chunk]
            inputs = store.x[chunk_rows].to(store.device, non_blocking=True)
            periods_s = (
                store.tick_periods_s[chunk_rows].to(store.device, non_blocking=True)
                if getattr(model, "needs_tick_periods", False)
                else None
            )
            elapsed_s = batch.elapsed_s[:, chunk].to(store.device, non_blocking=True)
            with autocast_context(store.device, precision):
                heads, features, state = model.forward_chunk(
                    inputs, state, ChunkClock(chunk.start, elapsed_s, periods_s)
                )
            physical = to_units(model, heads)
            for name in OUTPUT_HEADS:
                values = physical[name]
                assert values is not None
                outputs[name].append(values)
            outputs["trunk_norm"].append(torch.linalg.vector_norm(features.float(), dim=-1))
        joined = {name: torch.cat(parts, 1).cpu().numpy() for name, parts in outputs.items()}
    return [
        {name: values[position, :length] for name, values in joined.items()}
        for position, length in enumerate(batch.lengths)
    ]


def predict_stitched(
    model: "Base", store: Store, stitching: StitchSettings, options: PredictionOptions
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return supervised calibrated predictions and per-tick stitched metadata.

    The extra columns are (tick,) int64 sequence id, and float32 seam age
    (s), sequence time (s), and trunk L2 norm.
    """
    durations_s = episode_durations_s(store)
    sampler = StitchedSampler(durations_s, stitching.validation_seed, stitching)
    rows = {name: [] for name in PREDICTION_FIELDS}
    metadata = {name: [] for name in STITCHED_FIELDS}
    model.eval()
    sequences = list(sampler.validation_sequences())
    for start in range(0, len(sequences), options.chunk):
        group = sequences[start : start + options.chunk]
        group_rows = [sequence_rows(sequence, store, durations_s) for sequence in group]
        group_outputs = _batch_outputs(
            model, store, group_rows, stitching.chunk_s, options.precision
        )
        for sequence, ticks, outputs in zip(group, group_rows, group_outputs, strict=True):
            extra = dict(
                sequence_id=ticks.sequence_id,
                seam_age_s=ticks.seam_age_s.astype(np.float32),
                sequence_time_s=ticks.sequence_time_s.astype(np.float32),
                trunk_norm=outputs["trunk_norm"],
            )
            first = 0
            for episode in sequence.episode_indices:
                end = first + int(store.lens[episode])
                episode_outputs = {name: outputs[name][first:end] for name in OUTPUT_HEADS}
                add_episode_rows(rows, store, episode, episode_outputs, options.stride)
                keep = prediction_mask(store, episode, options.stride)
                for name in STITCHED_FIELDS:
                    metadata[name].append(extra[name][first:end][keep])
                first = end
    return joined_rows(rows, model, store.Y_host.shape[1]), {
        name: np.concatenate(parts) for name, parts in metadata.items()
    }

===== FILE deep/training/stitched_sampler.py =====
"""Group one set's seeded episode stream into deterministic sequences."""

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from deep.training.run_config import StitchSettings
from deep.training.sampler import EpisodeSampler


@dataclass(frozen=True)
class StitchedSequence:
    """Sequence id and the ordered indices in its episode store."""

    sequence_id: int
    episode_indices: tuple[int, ...]


class StitchedSampler:
    """Partition the EpisodeSampler stream at independently sampled lengths.

    The cached cursor only avoids replay: generating up to any sequence id
    gives the same partition regardless of the order of calls.
    """

    def __init__(self, durations_s: np.ndarray, seed: int, settings: StitchSettings) -> None:
        if durations_s.ndim != 1 or not (np.isfinite(durations_s) & (durations_s > 0)).all():
            raise ValueError("stitching requires positive finite episode durations in seconds")
        self.durations_s = durations_s.copy()
        self.episodes = EpisodeSampler(len(durations_s), seed, 1)
        self.settings = settings
        self._sequence_ends = [0]

    def _episode_at(self, position: int) -> int:
        epoch, offset = divmod(position, self.episodes.n)
        return int(self.episodes.order(epoch)[offset])

    def _sequence_end(self, sequence_id: int, start: int, *, stop: int | None = None) -> int:
        rng = np.random.default_rng([self.episodes.seed, sequence_id])
        target_s = rng.uniform(self.settings.min_length_s, self.settings.max_length_s)
        duration_s = 0.0
        position = start
        while duration_s < target_s and (stop is None or position < stop):
            duration_s += self.durations_s[self._episode_at(position)]
            position += 1
        return position

    def _ensure_sequences(self, count: int) -> None:
        while len(self._sequence_ends) <= count:
            sequence_id = len(self._sequence_ends) - 1
            self._sequence_ends.append(self._sequence_end(sequence_id, self._sequence_ends[-1]))

    def _sequence(self, sequence_id: int, start: int, stop: int) -> StitchedSequence:
        return StitchedSequence(
            sequence_id, tuple(self._episode_at(position) for position in range(start, stop))
        )

    def batch_at(self, update: int) -> tuple[StitchedSequence, ...]:
        """Return the logical batch of sequences at a zero-based update."""
        first = update * self.settings.batch_sequences
        end = first + self.settings.batch_sequences
        self._ensure_sequences(end)
        return tuple(
            self._sequence(
                sequence_id, self._sequence_ends[sequence_id], self._sequence_ends[sequence_id + 1]
            )
            for sequence_id in range(first, end)
        )

    def validation_sequences(self) -> Iterator[StitchedSequence]:
        """Use the first permutation once, including any final sequence below target."""
        start = sequence_id = 0
        while start < self.episodes.n:
            end = self._sequence_end(sequence_id, start, stop=self.episodes.n)
            yield self._sequence(sequence_id, start, end)
            start, sequence_id = end, sequence_id + 1

    def updates_for_passes(self, passes: float) -> int:
        """Count updates through the first batch that covers the episode budget."""
        episodes_needed = passes * self.episodes.n
        update_count = 0
        while self._sequence_ends[update_count * self.settings.batch_sequences] < episodes_needed:
            update_count += 1
            self._ensure_sequences(update_count * self.settings.batch_sequences)
        return update_count

    def episode_count_at(self, update: int) -> int:
        """Count episode occurrences in all batches before the given update."""
        count = update * self.settings.batch_sequences
        self._ensure_sequences(count)
        return self._sequence_ends[count]

    def receipt(self, updates: int, keys: list[str]) -> str:
        """Hash the ordered episode keys per update using the episode receipt format."""
        digest = hashlib.sha256()
        for update in range(updates):
            batch_keys = "|".join(
                keys[episode_index]
                for sequence in self.batch_at(update)
                for episode_index in sequence.episode_indices
            )
            digest.update((batch_keys + "\n").encode())
        return digest.hexdigest()

===== FILE deep/training/stitched_sequence.py =====
"""Map a stitched sequence to its source rows, elapsed times and chunk boundaries."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.training.stitched_sampler import StitchedSequence
from deep.training.store import Store

ROBOT_VALUE_HEADS = (
    "payload",
    "payload_z",
    "motor",
    "battery_r",
    "bus_sag",
    "cmd_delay_ms",
    "obs_delay_ms",
    "tick_s",
)


def robot_segment_keys(sequence_id: np.ndarray, episode: np.ndarray) -> np.ndarray:
    """Return per-tick int64 (tick, 2) keys for scoring robot-value heads.

    Both inputs are (tick,) int64 arrays from a stitched validation file.
    Columns in the result are sequence id and the original episode id.
    """
    return np.stack([sequence_id, episode], axis=1).astype(np.int64, copy=False)


def episode_durations_s(store: Store) -> np.ndarray:
    """Return float64 seconds (episode,), including one tick interval after the last row."""
    durations_s = []
    for metadata in store.meta:
        time_s = np.asarray(metadata["t"], dtype=np.float64)
        span_s = time_s[-1] - time_s[0]
        period_s = span_s / (len(time_s) - 1) if len(time_s) > 1 else FRAME_PERIOD_S
        durations_s.append(span_s + period_s)
    return np.asarray(durations_s, dtype=np.float64)


@dataclass(frozen=True)
class SequenceRows:
    """Flat store row indices and per-tick stitched metadata.

    The row, sequence and episode indices are (tick,) int64. Seam age
    and sequence time are (tick,) float64 seconds on the host.
    """

    row_indices: np.ndarray
    sequence_id: np.ndarray
    episode_indices: np.ndarray
    seam_age_s: np.ndarray
    sequence_time_s: np.ndarray

    def chunks(self, chunk_s: float) -> Iterator[slice]:
        """Yield nonempty row slices in consecutive windows of chunk_s seconds."""
        windows = np.floor(self.sequence_time_s / chunk_s)
        boundaries = np.flatnonzero(windows[1:] != windows[:-1]) + 1
        starts = np.r_[0, boundaries]
        stops = np.r_[boundaries, len(windows)]
        for start, stop in zip(starts, stops, strict=True):
            yield slice(int(start), int(stop))


def sequence_rows(
    sequence: StitchedSequence, store: Store, durations_s: np.ndarray
) -> SequenceRows:
    """Index concatenated episodes without copying the store's channels or labels."""
    row_indices, seam_ages_s, sequence_times_s = [], [], []
    elapsed_s = 0.0
    for episode_index in sequence.episode_indices:
        times_s = np.asarray(store.meta[episode_index]["t"], dtype=np.float64)
        seam_age_s = times_s - times_s[0]
        seam_ages_s.append(seam_age_s)
        sequence_times_s.append(elapsed_s + seam_age_s)
        elapsed_s += durations_s[episode_index]
        row_indices.append(np.arange(store.off[episode_index], store.off[episode_index + 1]))
    episode_indices = np.asarray(sequence.episode_indices, dtype=np.int64)
    flat_rows = np.concatenate(row_indices)
    return SequenceRows(
        flat_rows,
        np.full(len(flat_rows), sequence.sequence_id, dtype=np.int64),
        np.repeat(episode_indices, store.lens[episode_indices]),
        np.concatenate(seam_ages_s),
        np.concatenate(sequence_times_s),
    )

===== FILE deep/training/stitched_training.py =====
"""Accumulate one stitched batch with detached state between time chunks."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from deep.training.accumulation import loss_sums
from deep.training.prediction import autocast_context
from deep.training.run_config import StitchSettings
from deep.training.stitched_batch import NO_EPISODE, chunk_slices, pad_sequences
from deep.training.stitched_sampler import StitchedSampler
from deep.training.stitched_sequence import SequenceRows, episode_durations_s, sequence_rows
from deep.training.store import Store

if TYPE_CHECKING:
    import torch

    from deep.s2.networks.base import Base


@dataclass(frozen=True)
class StitchedUpdate:
    """Detached float32 scalar losses and host counts for a logical batch."""

    nll: "torch.Tensor"
    ce: "torch.Tensor"
    supervised_ticks: int
    label_entries: int


@dataclass(frozen=True)
class _ChunkObjective:
    """Logical batch denominators and precision for sequence micro-batches."""

    gauss_count: int
    bern_count: int
    tick_count: int
    precision: str
    pos_weight: "torch.Tensor"


class StitchedTraining:
    """Read sequences from one prepared store and accumulate their loss gradients."""

    def __init__(self, store: Store, seed: int, settings: StitchSettings) -> None:
        self.store = store
        self.durations_s = episode_durations_s(store)
        self.sampler = StitchedSampler(self.durations_s, seed, settings)
        self.settings = settings

    def accumulate(
        self, model: "Base", update: int, pos_weight: "torch.Tensor", precision: str
    ) -> StitchedUpdate:
        """Backpropagate each time chunk using the entire logical batch's label counts."""
        store = self.store
        sequences = self.sampler.batch_at(update)
        members = [episode for sequence in sequences for episode in sequence.episode_indices]
        gauss_count = int(store.cnt_g[members].sum())
        bern_count = int(store.cnt_b[members].sum())
        objective = _ChunkObjective(
            gauss_count, bern_count, int(store.lens[members].sum()), precision, pos_weight
        )
        nll_total = ce_total = store.x.new_zeros(())
        rows = [sequence_rows(sequence, store, self.durations_s) for sequence in sequences]
        if self.settings.is_batched:
            micro = self.settings.micro_sequences or len(rows)
            parts = (
                part
                for start in range(0, len(rows), micro)
                for part in self._batch_losses(model, rows[start : start + micro], objective)
            )
        else:  # the one-sequence-at-a-time reference path
            parts = (part for one in rows for part in self._sequence_losses(model, one, objective))
        for nll_part, ce_part in parts:
            nll_total, ce_total = nll_total + nll_part, ce_total + ce_part
        return StitchedUpdate(
            nll_total, ce_total, int(store.n_sup[members].sum()), gauss_count + bern_count
        )

    def _batch_losses(
        self, model: "Base", rows: list[SequenceRows], objective: _ChunkObjective
    ) -> Iterator[tuple["torch.Tensor", "torch.Tensor"]]:
        """Backpropagate a padded (sequence, tick) batch chunk by chunk, state carried detached."""
        from deep.s2.networks.chunk import ChunkClock  # noqa: PLC0415

        store = self.store
        assert store.y is not None
        batch = pad_sequences(rows, store)
        drivers = None
        if model.driver_judge is not None:
            real = batch.episode_index != NO_EPISODE
            drivers = store.driver_ids[batch.episode_index.clamp_min(0)].where(real, -1)
        state = model.zero_state(len(rows), store.x)
        mask = model.dropout_mask(len(rows), store.x)
        for chunk in chunk_slices(batch.tick_count, self.settings.chunk_s):
            chunk_rows = batch.row_index[:, chunk]
            periods_s = store.tick_periods_s[chunk_rows] if model.needs_tick_periods else None
            clock = ChunkClock(chunk.start, batch.elapsed_s[:, chunk], periods_s, mask)
            with autocast_context(store.x.device, objective.precision):
                outputs, _, state = model.forward_chunk(store.x[chunk_rows], state, clock)
            nll_sum, ce_sum = loss_sums(model, outputs, store.y[chunk_rows], objective.pos_weight)
            nll_part = nll_sum / max(objective.gauss_count, 1)
            ce_part = ce_sum / max(objective.bern_count, 1)
            loss = nll_part + ce_part
            if drivers is not None:
                from deep.training.driver_targets import driver_loss  # noqa: PLC0415

                loss = loss + driver_loss(
                    outputs["driver_logits"], drivers[:, chunk], objective.tick_count
                )
            loss.backward()
            yield nll_part.detach(), ce_part.detach()

    def _sequence_losses(
        self, model: "Base", rows: SequenceRows, objective: _ChunkObjective
    ) -> Iterator[tuple["torch.Tensor", "torch.Tensor"]]:
        import torch  # noqa: PLC0415 - torch loads with the trainer

        from deep.s2.networks.chunk import ChunkClock  # noqa: PLC0415
        from deep.training.driver_targets import driver_loss  # noqa: PLC0415

        store = self.store
        assert store.y is not None
        indices = torch.as_tensor(rows.row_indices, device=store.x.device)
        times_s = torch.as_tensor(rows.sequence_time_s, dtype=torch.float32, device=store.x.device)
        periods_s = store.tick_periods_s[indices] if model.needs_tick_periods else None
        drivers = (
            store.driver_ids[rows.episode_indices].unsqueeze(0)
            if model.driver_judge is not None
            else None
        )
        state = model.zero_state(1, store.x)
        mask = model.dropout_mask(1, store.x)
        for chunk in rows.chunks(self.settings.chunk_s):
            chunk_indices = indices[chunk]
            inputs = store.x[chunk_indices].unsqueeze(0)
            labels = store.y[chunk_indices].unsqueeze(0)
            clock = ChunkClock(
                chunk.start, times_s[chunk], None if periods_s is None else periods_s[chunk], mask
            )
            with autocast_context(store.x.device, objective.precision):
                outputs, _, state = model.forward_chunk(inputs, state, clock)
            nll_sum, ce_sum = loss_sums(model, outputs, labels, objective.pos_weight)
            nll_part = nll_sum / max(objective.gauss_count, 1)
            ce_part = ce_sum / max(objective.bern_count, 1)
            loss = nll_part + ce_part
            if drivers is not None:
                loss = loss + driver_loss(
                    outputs["driver_logits"], drivers[:, chunk], objective.tick_count
                )
            loss.backward()
            yield nll_part.detach(), ce_part.detach()

===== FILE deep/training/store.py =====
"""One set's episodes as flat rows plus an index, on the compute device or in host RAM."""

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class StoreRows:
    """The host data of one set.

    episodes: episode ids; inputs (rows + 1, channels) and labels (rows + 1, guesses) float32,
    the last row the pad row; supervised: per episode (ticks,) bool; lengths: ticks per episode;
    meta: per episode key, epi, tick, t, events.
    """

    episodes: list[int]
    inputs: np.ndarray
    labels: np.ndarray
    supervised: list[np.ndarray]
    lengths: list[int]
    meta: list[dict[str, Any]]


class Store:
    """One set's episodes as flat rows plus an index.

    x (N + 1, C) and y (N + 1, K) float32; the last row is the pad row (x = channel mean, so 0 after
    normalisation; y = NaN, so never a label). resident: the rows live on the compute device
    (train, val_fit: what training reads); else in host RAM, moved chunk by chunk when scored (test
    plan 20.1 #4); a non-resident store keeps no device labels. The attribute names are read by the
    trainer and the tests.
    """

    cnt_g: np.ndarray
    cnt_b: np.ndarray
    n_sup: np.ndarray

    def __init__(self, rows: StoreRows, device: object, *, is_resident: bool = True) -> None:
        import torch  # noqa: PLC0415 - torch loads with the trainer

        self.eps, self.lens = list(rows.episodes), np.asarray(rows.lengths, np.int64)
        self.off = np.r_[0, np.cumsum(self.lens)].astype(np.int64)
        self.pad_row = int(self.off[-1])
        self.meta = rows.meta  # per episode: key, epi, tick, t, events
        self.Y_host, self.sup = rows.labels, rows.supervised  # NaN off the supervised rows
        self.device = torch.device(device)
        home = self.device if is_resident else torch.device("cpu")
        self.x = torch.as_tensor(rows.inputs).to(home)
        self.y = torch.as_tensor(rows.labels).to(home) if is_resident else None
        self.off_t = torch.as_tensor(self.off).to(home)  # the index lives where the rows live
        self.lens_t = torch.as_tensor(self.lens).to(home)

    def __len__(self) -> int:
        """Return the number of episodes."""
        return len(self.eps)

    @cached_property
    def tick_periods_s(self) -> "torch.Tensor":
        """Return float32 recorded intervals (rows + 1,) in seconds, with zero padding."""
        import torch  # noqa: PLC0415 - torch loads with the trainer

        from deep.training.tick_periods import episode_periods_s  # noqa: PLC0415

        periods_s = np.concatenate(
            [*(episode_periods_s(record) for record in self.meta), np.zeros(1, np.float32)]
        )
        return torch.as_tensor(periods_s, device=self.x.device)

    @cached_property
    def driver_ids(self) -> "torch.Tensor":
        """Return dense int64 training driver indices (episode,) on the store device."""
        import torch  # noqa: PLC0415 - torch loads with the trainer

        from deep.training.driver_targets import driver_classes, driver_targets  # noqa: PLC0415

        classes = driver_classes(self.meta)
        values = driver_targets(self.meta, np.arange(len(self)), classes)
        return torch.as_tensor(values, device=self.x.device)

    def gather(
        self, members: "np.ndarray | torch.Tensor", length: int
    ) -> tuple["torch.Tensor", "torch.Tensor | None"]:
        """Return the rows of episodes members, padded to length with the pad row, on the device.

        x (episodes, length, C), y (episodes, length, K) or None. members is a host array, or an
        index tensor where the rows live: with a resident store and an index tensor on the device
        nothing is copied from the host.
        """
        import torch  # noqa: PLC0415 - torch loads with the trainer

        index = (
            members if torch.is_tensor(members) else torch.as_tensor(np.asarray(members, np.int64))
        )
        index = index.to(self.x.device)
        positions = torch.arange(length, device=self.x.device)
        row_index = torch.where(
            positions.view(1, -1) < self.lens_t[index].view(-1, 1),
            self.off_t[index].view(-1, 1) + positions.view(1, -1),
            self.pad_row,
        )
        inputs, labels = self.x[row_index], (None if self.y is None else self.y[row_index])
        if self.x.device != self.device:
            inputs = inputs.to(self.device)
            labels = None if labels is None else labels.to(self.device)
        return inputs, labels

===== FILE deep/training/tick_periods.py =====
"""Read each recurrent update's tick interval from the recorded episode clock."""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor

    from deep.training.store import Store


def episode_periods_s(metadata: dict) -> np.ndarray:
    """Return float32 (tick,) seconds with a recorded first interval at each seam."""
    times_s = np.asarray(metadata["t"], dtype=np.float64)
    intervals_s = np.diff(times_s)
    first_period_s = metadata.get("period_s", np.nan)
    if not np.isfinite(first_period_s) or first_period_s <= 0:
        first_period_s = intervals_s[0] if len(intervals_s) else np.nan
    periods_s = np.r_[first_period_s, intervals_s]
    if np.any(~np.isfinite(periods_s) | (periods_s <= 0)):
        raise ValueError(f"positive recorded tick periods required for episode {metadata['key']}")
    return periods_s.astype(np.float32)


def batch_periods_s(store: "Store", members: np.ndarray, tick_count: int) -> "Tensor":
    """Return float32 (episode, tick) seconds with a zero period on padded rows."""
    positions = np.arange(tick_count)
    rows = np.where(
        positions < store.lens[members, None],
        store.off[members, None] + positions,
        store.pad_row,
    )
    return store.tick_periods_s[rows].to(store.device, non_blocking=True)

===== FILE deep/training/train.py =====
"""Phase 2 of Stage 2: one run = one config -> a checkpoint, validation predictions, the report.

Never run on the laptop: training runs where the user has OK'd it (Kaggle / PARAM).

usage: python -m deep.training.train --data <collect dir>[,<dir>...] --config <run.json>
           --out <run dir> [--device cpu] [--final]
       python -m deep.training.train --pack <pack dir> --split <split.json> --config <run.json>
           --out <run dir> [--device cuda]

--pack (job 1, build contract C): the run goes to trainer.run on the data pack (same sampler, fixed
updates, checkpoints with a resume key, val_score / val_heldout predictions at 50 Hz, DONE.json).
The test shard is never opened; --final is refused there (the final training is job 2).
--data (Phase 1 collect folders): the H1 and rival feature path; episode arms train through
trainer.fit on the same folders (LegacySource), scored on the feature path's rows.

The test split stays shut unless --final (test plan 15.1 L0): without it no test bundle is built and
no test label is read (guard included); the run writes val_pred.npz and report.json (validation).
--final (frozen picks only) adds test_pred.npz and report_test.json. Prediction files (contract
a): epi, tick, t, guesses, kinds (config order), Y (N, K), mu, sigma (N, Kg), p (N, Kb, honest),
events (N, E) and event_names.

The checkpoint holds everything needed to reuse it (s2-h1c): weights, input and target scalers,
c_k, logit_shift (state dict), feature config, guesses, label modes, sigma floors, selection heads.
The names guard, resolve, train_prior and write_pred are read from this module by the tests.
"""

import argparse
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from deep.data import episodes, split
from deep.s2 import evaluation
from deep.training import sources, trainer
from deep.training.legacy.net_training import train_nn
from deep.training.legacy.outputs import guard, write_pred
from deep.training.legacy.rivals import train_rival
from deep.training.legacy.rows import train_prior
from deep.training.legacy.run_inputs import LegacyRun
from deep.training.legacy.settings import SPLITS, resolve

__all__ = ["SPLITS", "guard", "main", "resolve", "train_prior", "write_pred"]
LOG = logging.getLogger("s2.train")
TRAIN_FRACTION_SEED_OFFSET = 1000
FINAL_FILES = ("test_pred.npz", "report_test.json")


def parse(argv: list[str] | None) -> argparse.Namespace:
    """Return the parsed command line."""
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="Phase 1 collect folders, comma separated")
    source.add_argument("--pack", help="data pack folder (job 1): the run goes to trainer.run")
    parser.add_argument(
        "--split", help="split.json the pack was built from (checked against the pack manifest)"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--final", action="store_true", help="open the test split: test_pred.npz + report_test.json"
    )
    parser.add_argument("--no-plots", action="store_true", help="skip the figures (tests)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run one config: --pack through the trainer, --data through the legacy feature path."""
    arguments = parse(argv)
    with open(arguments.config) as file:
        cfg = json.load(file)
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    stale = [name for name in FINAL_FILES if (out / name).exists()]
    if stale and not arguments.final:  # a non-final rerun must not sit next to old test files
        raise SystemExit(f"{out} holds {stale} from an earlier --final run: use a fresh --out")
    root = logging.getLogger()  # per call (not basicConfig), so tests can run main() twice
    handlers = [logging.FileHandler(out / "run.log"), logging.StreamHandler()]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(message)s"))
        root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        if arguments.pack:
            run_pack(arguments, cfg, out)
        else:
            run_folders(arguments, cfg, out)
    finally:
        for handler in handlers:
            root.removeHandler(handler)
            handler.close()


def run_pack(arguments: argparse.Namespace, cfg: dict[str, Any], out: Path) -> None:
    """Job 1: one trainer run on the pack. The test shard is not opened; --final is job 2's."""
    if arguments.final:
        raise SystemExit(
            "--final with --pack: the sealed test shard is for the final training (job 2), "
            "not job 1"
        )
    LOG.info("run %s (trainer) config %s", cfg.get("name"), json.dumps(cfg))
    source = sources.PackedSource(
        arguments.pack, arguments.split, train_frac=cfg.get("train_frac", 1.0)
    )
    done = trainer.run(source, cfg, out, arguments.device)
    summary = {
        "run": cfg.get("name"),
        "out": str(out),
        "updates": done["updates"],
        "ticks": done["ticks"],
        "sets": done["sets"],
    }
    print(json.dumps(summary))


def episode_split(data: Any, cfg: dict[str, Any]) -> dict[str, set]:  # noqa: ANN401
    """Return {split: episode ids}; a train_frac below 1 keeps a nested subset of train."""
    split_ids = split.split_episode_ids(data.epi, seed=cfg.get("split_seed", 0))
    if cfg.get("train_frac", 1.0) < 1.0:  # learning curve: nested subsets (25 % in 50 %)
        train_ids = np.array(sorted(split_ids["train"]))
        seed = cfg.get("split_seed", 0) + TRAIN_FRACTION_SEED_OFFSET
        np.random.default_rng(seed).shuffle(train_ids)
        kept_count = max(1, int(cfg["train_frac"] * len(train_ids)))
        split_ids["train"] = set(train_ids[:kept_count].tolist())
    return split_ids


def git_commit() -> str:
    """Return the code's commit: git HEAD, else the COMMIT stamp of a copy without .git."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent,
            check=False,
        ).stdout.strip()
    except OSError:
        commit = ""
    stamp = Path(__file__).resolve().parents[2] / "COMMIT"  # code copied with git archive
    if not commit and stamp.exists():
        commit = stamp.read_text().strip()
    return commit


def write_reports(
    results: dict, run_record: dict, data: Any, prior: dict, out: Path  # noqa: ANN401
) -> dict[str, dict]:
    """Write the prediction files first (a failing diagnostic cannot lose them), then reports."""
    from deep.training import experiments  # noqa: PLC0415 - imports deep.experiments (job graph)

    for split_name, (predictions, bundle, _) in results.items():
        write_pred(out / f"{split_name}_pred.npz", predictions, bundle)
        experiments.load_pred(out, split_name)  # the comparator's checks: a bad file fails here
    reports = {}
    for split_name, (predictions, bundle, extra) in results.items():
        report = evaluation.build_report(predictions, bundle, data, prior)
        report["split"], report["run"], report["layer_tests"] = split_name, run_record, extra
        report_name = "report.json" if split_name == "val" else f"report_{split_name}.json"
        evaluation.save_report(report, out / report_name)
        reports[split_name] = report
    return reports


def run_folders(arguments: argparse.Namespace, cfg: dict[str, Any], out: Path) -> None:
    """Run the legacy feature path (or an episode arm) on Phase 1 collect folders."""
    LOG.info("run %s config %s final %s", cfg.get("name"), json.dumps(cfg), arguments.final)
    dirs = arguments.data.split(",")
    data = episodes.load(dirs)
    split_ids = episode_split(data, cfg)
    LOG.info(
        "data %s: %d steps, %d episodes (train %d / val %d / test %d)",
        data.digest, len(data.epi), len(np.unique(data.epi)),
        len(split_ids["train"]), len(split_ids["val"]), len(split_ids["test"]),
    )  # fmt: skip
    # tests/test_mutations.py edits the next line by text.
    guard(data, split_ids, cfg, splits=SPLITS + (("test",) if arguments.final else ()))
    fc, guesses, info = resolve(cfg, data, split_ids)
    fades = info.get("fades_s", fc.fades_s)
    LOG.info("features %s; %d guesses; fades %s", fc.to_dict(), len(guesses), fades)
    start_s = time.time()
    run = LegacyRun(cfg, fc, guesses, data, split_ids, dirs, arguments.final)
    if cfg.get("model", "nn") == "nn":
        results, n_params, history = train_nn(run, out, arguments.device)
    else:
        results, n_params, history = train_rival(run)
    prior = train_prior(data, split_ids, guesses, cfg.get("modes"), fc.drop_after_fall)
    run_record = {
        "name": cfg.get("name"),
        "config": cfg,
        "features": fc.to_dict(),
        "fades": info,
        "n_params": n_params,
        "data_digest": data.digest,
        "git_commit": git_commit(),
        "split_seed": cfg.get("split_seed", 0),
        "train_s": time.time() - start_s,
        "final": arguments.final,
    }
    reports = write_reports(results, run_record, data, prior, out)
    figures = []
    if not arguments.no_plots:
        from deep.s2 import plots  # noqa: PLC0415 - matplotlib loads for the figures only

        figures = plots.plot_run(reports["val"], history, out)
    report_path = out / "report.json"
    LOG.info("report %s; %d figures; %.0f s", report_path, len(figures), time.time() - start_s)
    summary = {
        "run": cfg.get("name"),
        "n_params": n_params,
        "out": str(out),
        "splits": list(results),
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

===== FILE deep/training/trainer.py =====
"""One trainer for every Stage 2 arm (build contract C, 25 Nov; test plan 20.1 #1, #2, #6; N6).

The same for every arm, so the screen compares designs and nothing else:
  sampler     one logical batch = `batch_episodes` (8) whole train episodes. The episode order is
              a pure function of (train keys, seed, update): epoch k is permutation k of the train
              episodes sorted by key, and the batches run on across epochs. Every arm with the
              same seed sees the same episodes in the same order.
  updates     a fixed number per run (`updates`, or `passes` over the train episodes). No early
              stopping. The best val_fit score is kept as checkpoint/best.pt for the report only;
              every output uses the last weights.
  micro       micro-batches of 1/2/4/8 episodes with exact accumulation: each micro-batch adds
              sum(loss) / N, where N is the label count of the whole logical batch (known on the
              host before the update), and every micro-batch is padded to the logical batch's
              longest episode. So the gradient does not depend on the micro size.
  schedule    AdamW; lr warms up linearly over the first `warmup` (5 %) of the updates, then a
              cosine down to `lr_end` (0.05) x lr; the gradient is clipped once per update, after
              the accumulation.
  precision   fp32 by default, TF32 off. "bf16" autocasts the forward; network blocks keep
              recurrences, averages, log sigma and the heads in float32, and the losses and
              reductions here are float32.
  host sync   none per batch: loss parts and grad norms are summed on the device and read once
              per log step.
  checkpoint  atomic, two generations (slot0 / slot1, written in turn), SHA-256 in a sidecar json,
              full RNG and sampler state (the update counter), every `ckpt_every_s` (300 s) and at
              the end. Resume key = SHA-256 of (config, code snapshot, data manifest, split, seed,
              precision): a checkpoint with another key is refused, a corrupt one is skipped for
              the older generation.
  outputs     metrics.jsonl (per log step: loss parts, per-head gain over the prior on a fixed
              val_fit subset, lr, grad norm, updates/s, GPU memory, supervised ticks),
              checkpoint/, calibration.json, one prediction file per scored set at full 50 Hz
              ({set}_pred.npz, Phase 1 contract (a) keys plus epi_key), DONE.json last.
  calibration c_k = sqrt(mean z^2) per amount head, fitted on val_fit, scored on val_score (and
              val_heldout).

With train.stitch enabled the episode stream is grouped into sequences. Each time chunk adds its
loss over the same logical-batch counts and carries detached state to the next chunk. Validation
also writes stitched score sets, with calibration still fitted on unstitched val_fit.

Data comes from PackedSource for jobs that read a pack, split.json and cleaning filters, or
LegacySource for train.py's collect folders. Each step can use the 60-channel seen frame (`frame`)
and Stage 2 groups (`features: {...}`). Fill entries are set to the training mean so the net's
normalisation makes them exactly 0 (zero_after_norm). The test set is never opened: PackedSource
opens the pack through open_packed, which refuses it.

Arms include ARCHS and "h1", the H1_noH5 reference on the episode sampler. The reference builds F1
and F2 rows, their history mask, and F3 fades on the device from the channel stream.

This module holds the run loop (RunTrainer, fit); tests patch its build_model and accumulate, so
the loop reads both through this module. usage (through train.py):
python -m deep.training.train --pack <pack dir> --split <split.json> --config <run.json> --out <dir>
"""

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from deep.training.accumulation import AccumulateOptions, accumulate, fit_subset, loss_sums
from deep.training.checkpoint_io import (
    SLOTS,
    Killed,
    load_checkpoint,
    rng_state,
    save_checkpoint,
    set_rng_state,
    trim_metrics,
)
from deep.training.hashing import resume_key
from deep.training.prediction import (
    calibrate,
)
from deep.training.preparation import Prepared, build_model
from deep.training.run_config import stitch_settings, train_cfg
from deep.training.run_outputs import done_ok, model_record, run, train_run
from deep.training.sampler import EpisodeSampler
from deep.training.schedule import lr_at, n_updates
from deep.training.sources import select_set
from deep.training.stitched_training import StitchedTraining
from deep.training.trainer_logging import TrainerLogging

if TYPE_CHECKING:
    import torch

    from deep.s2.networks.base import Base


# The run entry points live in run_outputs; callers reach them as trainer.run / trainer.train_run.
__all__ = [
    "AccumulateOptions",
    "RunTrainer",
    "accumulate",
    "done_ok",
    "fit",
    "loss_sums",
    "model_record",
    "run",
    "train_run",
]
LOG = logging.getLogger("s2.trainer")
HERE = Path(__file__).resolve().parent


class RunTrainer(TrainerLogging):
    """One run's training state: model, optimiser, counters; resumable from checkpoint/.

    The setup order (seed, model, optimiser, then the checkpoint's RNG state) is part of the run's
    numbers and stays as it is.
    """

    def __init__(self, prep: Prepared, cfg: dict[str, Any], out: str | Path) -> None:
        import torch  # noqa: PLC0415 - torch loads with the trainer

        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.prep, self.cfg = prep, cfg
        self.settings = settings = train_cfg(cfg)
        self.device = prep.device
        if torch.device(self.device).type == "cuda":  # the fp32 reference: no TF32 anywhere
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(settings["seed"])
        self.model, self.model_config, self.pos_weight = build_model(prep, cfg)
        self.train_store = prep.stores["train"]
        self._set_sampler()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=settings["lr"], weight_decay=settings["wd"]
        )
        self.key = resume_key(cfg, prep, settings)
        self._set_heads()
        self.checkpoint_dir = self.out / "checkpoint"
        self.acc = self._zero_sums()
        self.update, self.ticks, self.entries = 0, 0, 0
        self.best, self.resumed = dict(update=None, score=None), []
        self.state, slot, self.rejected = load_checkpoint(self.checkpoint_dir, self.key)
        if self.state is not None:
            self._restore(self.state, slot)
        trim_metrics(self.out / "metrics.jsonl", self.update)
        self.n_saves = 0 if self.state is None else int(self.state.get("n_saves", 0))
        self.time_at_checkpoint = self.time_at_log = time.time()
        self.update_at_log = self.update
        elapsed_s = float(self.state["elapsed"]) if self.state is not None else 0.0
        self.start_time = time.time() - elapsed_s

    def _set_sampler(self) -> None:
        """Resolve the fixed update count and the sampler for this run."""
        settings = self.settings
        stitching = stitch_settings(settings)
        self.stitched_training = None
        if stitching is None:
            self.sampler = EpisodeSampler(
                len(self.train_store), settings["seed"], settings["batch_episodes"]
            )
        else:
            if not self.model.supports_chunks:
                raise NotImplementedError(
                    f"{self.model_config.extra['arch']} does not support causal stitched training"
                )
            self.stitched_training = StitchedTraining(self.train_store, settings["seed"], stitching)
            self.sampler = self.stitched_training.sampler
            if not settings["updates"] and settings["passes"]:
                self.update_count = self.sampler.updates_for_passes(settings["passes"])
                return
        self.update_count = n_updates(settings, len(self.train_store))

    def _set_heads(self) -> None:
        """Set the head order, the selection heads and the val_fit subset with its prior losses."""
        from deep.s2 import losses  # noqa: PLC0415 - the networks load with torch

        prep, model = self.prep, self.model
        self.heads = [prep.guesses[index] for index in model.gauss_indices] + [
            prep.guesses[index] for index in model.bern_indices
        ]
        self.selected = select_set(self.settings["select_heads"], prep.guesses)
        self.in_sel = np.array([head in self.selected for head in self.heads], bool)
        self.fit_store = prep.stores[prep.fit_set]
        self.fit_members = fit_subset(self.fit_store, self.settings["fit_subset"])
        store = self.fit_store
        fit_labels = (
            np.concatenate(
                [
                    store.Y_host[store.off[index] : store.off[index + 1]]
                    for index in self.fit_members
                ]
            )
            if len(self.fit_members)
            else np.zeros((0, len(prep.guesses)), np.float32)
        )
        with np.errstate(all="ignore"):
            self.prior = (
                losses.prior_losses(model, fit_labels)
                if len(fit_labels)
                else np.full(len(self.heads), np.nan)
            )

    def _zero_sums(self) -> dict[str, "torch.Tensor"]:
        """Return zeroed device sums of the NLL, CE and gradient-norm parts of one log interval."""
        import torch  # noqa: PLC0415 - torch loads with the trainer

        return {name: torch.zeros((), device=self.device) for name in ("nll", "ce", "gn")}

    def _restore(self, state: dict[str, Any], slot: str) -> None:
        """Continue from a checkpoint: weights, optimiser, RNG, counters, interval sums."""
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["opt"])
        set_rng_state(state["rng"])
        self.update, self.ticks = int(state["update"]), int(state["ticks"])
        self.entries, self.best = int(state["entries"]), state["best"]
        self.acc = {name: value.to(self.device) for name, value in state["acc"].items()}
        self.resumed = list(state.get("resumed", [])) + [self.update]
        LOG.info("resumed from %s at update %d of %d", slot, self.update, self.update_count)

    def _snapshot(self) -> dict[str, Any]:
        """Return the checkpoint state of the current update."""
        settings = self.settings
        sampler = dict(
            seed=settings["seed"],
            n=len(self.train_store),
            batch=settings.get("stitch", {}).get("batch_sequences", settings["batch_episodes"]),
            update=self.update,
        )
        return dict(
            update=self.update,
            model=self.model.state_dict(),
            opt=self.optimizer.state_dict(),
            rng=rng_state(),
            sampler=sampler,
            ticks=self.ticks,
            entries=self.entries,
            best=self.best,
            acc={name: value.detach().cpu() for name, value in self.acc.items()},
            resumed=self.resumed,
            n_saves=self.n_saves + 1,
            elapsed=time.time() - self.start_time,
            resume_key=self.key,
        )

    def _backward(
        self, batch_table: "torch.Tensor | None"
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        """Backpropagate the current logical batch and count its supervised entries."""
        settings, update = self.settings, self.update
        if self.stitched_training is not None:
            result = self.stitched_training.accumulate(
                self.model, update, self.pos_weight, settings["precision"]
            )
            self.ticks += result.supervised_ticks
            self.entries += result.label_entries
            return result.nll, result.ce
        assert batch_table is not None and isinstance(self.sampler, EpisodeSampler)
        members = self.sampler.batch_at(update)
        options = AccumulateOptions(settings["micro"], settings["precision"], batch_table[update])
        nll_part, ce_part = accumulate(
            self.model, self.train_store, members, self.pos_weight, options
        )
        self.ticks += int(self.train_store.n_sup[members].sum())
        self.entries += int(
            self.train_store.cnt_g[members].sum() + self.train_store.cnt_b[members].sum()
        )
        return nll_part, ce_part

    def _step(self, batch_table: "torch.Tensor | None") -> None:
        """Run one update: lr, accumulated backward, clip, finite check, AdamW, counters."""
        import torch  # noqa: PLC0415 - torch loads with the trainer

        settings, update = self.settings, self.update
        for group in self.optimizer.param_groups:
            group["lr"] = lr_at(
                update, self.update_count, settings["lr"], settings["warmup"], settings["lr_end"]
            )
        self.optimizer.zero_grad(set_to_none=True)
        nll_part, ce_part = self._backward(batch_table)
        self.acc["nll"] = self.acc["nll"] + nll_part
        self.acc["ce"] = self.acc["ce"] + ce_part
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), settings["clip"])
        # On CUDA this checks on the training stream before AdamW, without a host read. A failing
        # device assertion invalidates the CUDA context. Screen runs each have their own process.
        torch._assert_async(
            torch.isfinite(nll_part + ce_part) & torch.isfinite(grad_norm),
            f"nonfinite loss or gradient at update {update + 1}",
        )
        self.optimizer.step()
        self.acc["gn"] = self.acc["gn"] + grad_norm.detach()
        self.update += 1

    def _log(self) -> None:
        """Write one metrics.jsonl record (and best.pt); a non-finite loss ends the run."""
        record = self._log_record()
        if self.stitched_training is not None:
            stitching = self.stitched_training
            record["sequences"] = self.update * stitching.settings.batch_sequences
            record["seams"] = stitching.sampler.episode_count_at(self.update) - record["sequences"]
        self._keep_best(record)
        with open(self.out / "metrics.jsonl", "a") as file:
            file.write(json.dumps(record) + "\n")
        if not np.isfinite(record["loss"]):
            raise FloatingPointError(f"loss not finite at update {self.update}: a dead run")
        self.acc = self._zero_sums()
        self.time_at_log, self.update_at_log = time.time(), self.update

    def _checkpoint_if_due(self) -> None:
        """Save a checkpoint generation every ckpt_every updates or ckpt_every_s, and at the end."""
        settings = self.settings
        is_due = (
            settings["ckpt_every"] and self.update % settings["ckpt_every"] == 0
        ) or time.time() - self.time_at_checkpoint >= settings["ckpt_every_s"]
        if is_due or self.update == self.update_count:
            slot = SLOTS[self.n_saves % 2]
            save_checkpoint(self.checkpoint_dir, slot, self._snapshot(), self.key)
            self.n_saves += 1
            self.time_at_checkpoint = time.time()

    def train(self) -> tuple["Base[Any]", dict[str, Any]]:
        """Train to the fixed budget; return (model with the LAST weights, calibrated, info)."""
        import torch  # noqa: PLC0415 - torch loads with the trainer

        kill_at = self.cfg.get("train", {}).get("_kill_at")
        # The whole batch table (updates x batch episode indices) goes to the device once.
        batch_table = None
        if isinstance(self.sampler, EpisodeSampler):
            batches = np.stack(
                [self.sampler.batch_at(update) for update in range(self.update_count)]
            )
            batch_table = torch.as_tensor(batches).to(self.train_store.x.device)
        self.model.train()
        while self.update < self.update_count:
            if kill_at is not None and self.update == int(kill_at):
                raise Killed(f"test hook: killed before update {self.update}")
            self._step(batch_table)
            is_log_step = self.update % self.settings["log_every"] == 0
            if is_log_step or self.update == self.update_count:
                self._log()
            self._checkpoint_if_due()
        self.model.eval()
        info = self._info()
        info["calibration"] = calibrate(
            self.model, self.prep, self.settings["precision"], self.settings["pred_batch"]
        )
        return self.model, info

    def _info(self) -> dict[str, Any]:
        """Return the run's info (counts, receipt, resume record) for DONE.json."""
        keys = [meta["key"] for meta in self.train_store.meta]
        return dict(
            updates=self.update_count,
            ticks=self.ticks,
            label_entries=self.entries,
            batch_episodes=self.settings["batch_episodes"],
            micro=self.settings["micro"],
            best_val_fit=self.best,
            resumed=self.resumed,
            rejected_checkpoints=self.rejected,
            resume_key=self.key,
            heads=self.heads,
            select_heads=self.selected,
            sampler=self.sampler.receipt(self.update_count, keys),
            n_train=len(self.train_store),
            cfg=self.model_config,
            elapsed_s=time.time() - self.start_time,
            precision=self.settings["precision"],
            seed=self.settings["seed"],
            dropped_blowup_train=self.prep.dropped_blowup,
        )


def fit(prep: Prepared, cfg: dict[str, Any], out: str | Path) -> tuple["Base[Any]", dict]:
    """Train one run to its fixed budget, resuming from a valid generation in out/checkpoint.

    Returns (model, info). The model holds the LAST weights, calibrated (c_k fitted on the fit set).
    """
    return RunTrainer(prep, cfg, out).train()

===== FILE deep/training/trainer_logging.py =====
"""Trainer part: one metrics.jsonl record per log step, and the best val_fit checkpoint."""

import time
from typing import Any

import numpy as np

from deep.training.checkpoint_io import atomic_torch
from deep.training.prediction import head_eval
from deep.training.schedule import lr_at

MIB = 2**20


class TrainerLogging:
    """RunTrainer part: the log-step record (the interval's one host read) and best.pt."""

    def _head_gain(self, values: np.ndarray) -> tuple[dict, float | None]:
        """Return ({head: gain over the prior}, val_fit score) from the read head sums and counts.

        The score is the mean gain over the selected heads with a finite prior (inf when any of
        them is not finite).
        """
        head_count = len(self.heads)
        per_head = values[3 : 3 + head_count] / np.maximum(
            values[3 + head_count : 3 + 2 * head_count], 1
        )
        gains = per_head - self.prior
        gain_by_head = {
            head: (None if not np.isfinite(gain) else round(float(gain), 5))
            for head, gain in zip(self.heads, gains, strict=True)
        }
        is_scored = np.isfinite(self.prior) & self.in_sel
        score = None
        if is_scored.any():
            is_all_finite = np.isfinite(gains[is_scored]).all()
            score = float(np.mean(gains[is_scored])) if is_all_finite else float("inf")
        return gain_by_head, score

    def _log_record(self) -> dict[str, Any]:
        """Return one metrics.jsonl record of the interval since the last log step."""
        import torch  # noqa: PLC0415 - torch loads with the trainer

        settings = self.settings
        parts = [self.acc["nll"], self.acc["ce"], self.acc["gn"]]
        if len(self.fit_members):
            loss_sum, count = head_eval(
                self.model, self.fit_store, self.fit_members, settings["precision"]
            )
            parts += [loss_sum.float(), count.float()]
        values = torch.cat([part.reshape(-1).float() for part in parts]).cpu().numpy()
        interval_updates = max(self.update - self.update_at_log, 1)
        nll, ce, grad_norm = (
            values[0] / interval_updates,
            values[1] / interval_updates,
            values[2] / interval_updates,
        )
        gain_by_head, score = ({}, None)
        if len(self.fit_members):
            gain_by_head, score = self._head_gain(values)
        interval_s = max(time.time() - self.time_at_log, 1e-9)
        gpu_memory_mb = None
        if torch.device(self.device).type == "cuda":
            gpu_memory_mb = round(torch.cuda.max_memory_allocated(self.device) / MIB, 1)
        lr = lr_at(
            self.update - 1,
            self.update_count,
            settings["lr"],
            settings["warmup"],
            settings["lr_end"],
        )
        return dict(
            update=self.update,
            of=self.update_count,
            lr=lr,
            loss=float(nll + ce),
            nll=float(nll),
            ce=float(ce),
            grad_norm=float(grad_norm),
            head_gain=gain_by_head,
            val_fit_score=(None if score is None or not np.isfinite(score) else score),
            updates_per_s=round(interval_updates / interval_s, 3),
            gpu_mem_mb=gpu_memory_mb,
            ticks=self.ticks,
            label_entries=self.entries,
            elapsed_s=round(time.time() - self.start_time, 3),
        )

    def _keep_best(self, record: dict[str, Any]) -> None:
        """Save checkpoint/best.pt when the val_fit score is the best so far (report only)."""
        score = record["val_fit_score"]
        if score is None or (self.best["score"] is not None and score >= self.best["score"]):
            return
        self.best = dict(update=self.update, score=score)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best = dict(
            update=self.update,
            score=score,
            model=self.model.state_dict(),
            cfg=self.model_config.to_dict(),
        )
        atomic_torch(best, self.checkpoint_dir / "best.pt")

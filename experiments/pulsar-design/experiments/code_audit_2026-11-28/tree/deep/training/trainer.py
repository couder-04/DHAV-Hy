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

"""Train Stage 2 arms on logical episode or stitched batches.

Validation evaluates a fixed subset and retains the best weights in
checkpoint/best.pt. The returned model uses the last weights, calibrated
on the fit set. Atomic checkpoint generations preserve optimiser, RNG
and sampler state so a run can resume at the same update.
"""

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from deep.training.accumulation import AccumulateOptions, accumulate, loss_sums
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
from deep.training.prediction import calibrate
from deep.training.preparation import Prepared, build_model
from deep.training.round3_summary import finish_fields, is_round3_enabled
from deep.training.run_config import stitch_settings, train_cfg
from deep.training.run_outputs import done_ok, model_record, run, train_run
from deep.training.sampler import EpisodeSampler
from deep.training.schedule import cosine_over_cap, lr_at, n_updates, reached_plateau
from deep.training.speed_options import compile_forward, set_matmul_precision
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
        # The fp32 reference: no TF32 anywhere, unless train.matmul_precision is "tf32".
        set_matmul_precision(self.device, settings.get("matmul_precision", "highest"))
        torch.manual_seed(settings["seed"])
        self.model, self.model_config, self.pos_weight = build_model(prep, cfg)
        if settings.get("compile"):
            compile_forward(self.model)
        self.train_store = prep.stores["train"]
        self._set_sampler()
        self.round3_enabled = is_round3_enabled(self.model, settings)
        fraction = settings.get("early_stop_fraction")
        if "plateau_stop_fraction" in settings:
            fraction = settings["plateau_stop_fraction"]
        self.patience_updates = None if fraction is None else round(fraction * self.update_count)
        self.stopped_early_at: int | None = None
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
            self.stitched_training = StitchedTraining(
                self.train_store,
                settings["seed"],
                stitching,
                is_async_copies=settings.get("async_index_copies", False),
            )
            self.sampler = self.stitched_training.sampler
            if not settings["updates"] and settings["passes"]:
                self.update_count = self.sampler.updates_for_passes(settings["passes"])
                return
        self.update_count = n_updates(settings, len(self.train_store))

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
        self.stopped_early_at = state.get("stopped_early_at")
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
        snapshot = dict(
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
        if self.patience_updates is not None:
            snapshot["stopped_early_at"] = self.stopped_early_at
        return snapshot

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
            if settings.get("cosine_over_cap"):
                group["lr"] = cosine_over_cap(
                    update, self.update_count, settings["lr"], settings["lr_end"]
                )
            else:
                group["lr"] = lr_at(
                    update,
                    self.update_count,
                    settings["lr"],
                    settings["warmup"],
                    settings["lr_end"],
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
        self._check_early_stop()
        if self.round3_enabled and (self.stopped_early_at or self.update == self.update_count):
            record.update(
                finish_fields(self.best["update"], self.update_count, self.stopped_early_at)
            )
        with (self.out / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
        if not np.isfinite(record["loss"]):
            raise FloatingPointError(f"loss not finite at update {self.update}: a dead run")
        self.acc = self._zero_sums()
        self.time_at_log, self.update_at_log = time.time(), self.update

    def _check_early_stop(self) -> None:
        if self.patience_updates is None or not len(self.fit_members):
            return
        best_update = self.best["update"] or 0
        if reached_plateau(self.update, best_update, self.update_count, self.patience_updates):
            self.stopped_early_at = self.update

    def _checkpoint_if_due(self) -> None:
        """Save a checkpoint generation every ckpt_every updates or ckpt_every_s, and at the end."""
        settings = self.settings
        is_due = (
            settings["ckpt_every"] and self.update % settings["ckpt_every"] == 0
        ) or time.time() - self.time_at_checkpoint >= settings["ckpt_every_s"]
        if is_due or self.stopped_early_at or self.update == self.update_count:
            slot = SLOTS[self.n_saves % 2]
            save_checkpoint(self.checkpoint_dir, slot, self._snapshot(), self.key)
            self.n_saves += 1
            self.time_at_checkpoint = time.time()

    def train(self) -> tuple["Base[Any]", dict[str, Any]]:
        """Train to the cap or early stop and return the last calibrated model and info."""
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
        while self.update < self.update_count and self.stopped_early_at is None:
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


def fit(prep: Prepared, cfg: dict[str, Any], out: str | Path) -> tuple["Base[Any]", dict]:
    """Train one run, resuming from a valid generation in out/checkpoint.

    Returns (model, info). The model holds the LAST weights, calibrated (c_k fitted on the fit set).
    """
    return RunTrainer(prep, cfg, out).train()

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

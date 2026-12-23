"""Re-predict a saved checkpoint in bounded episode batches on CPU or CUDA."""

import json
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from deep.s2 import losses, networks
from deep.s2.networks.store_updates import collect_surprise_masks
from deep.standard_report.best_checkpoint import best_state
from deep.standard_report.episode_source import Episode, head_indices
from deep.standard_report.prediction_rows import HeadRows, ScoreHeads, set_tick_losses
from deep.standard_report.prior_model import Prior
from deep.standard_report.run_tables import last_update_line
from deep.standard_report.spike_scoring import checkpoint_spike_layout
from deep.standard_report.tables_io import read_json
from deep.training.hashing import sha_file
from deep.training.prediction import PredictionOptions, autocast_context, episode_forward, predict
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
    best_checkpoint: str | None = None
    is_delay_diagnostic: bool = False


class CheckpointRun:
    """One verified model and the trainer's input filling and prediction conventions."""

    def __init__(self, directory: Path, prior: Prior, options: CheckpointOptions) -> None:
        self.name = directory.name
        self.options = options
        self.done = read_json(directory / "DONE.json")
        self.calibration = read_json(directory / "calibration.json")
        checkpoint = self._read_checkpoint(directory)
        self.checkpoint_update = checkpoint["update"]
        metrics_path = directory / "metrics.jsonl"
        self.last_metrics = (
            metrics_at_update(metrics_path, self.checkpoint_update)
            if options.best_checkpoint
            else last_update_line(metrics_path)
        )
        self.guesses = checkpoint["guesses"]
        self.modes = checkpoint["modes"]
        self.prior = prior
        self.model = self._load_model(checkpoint)
        spike = checkpoint_spike_layout(checkpoint, head_indices(self.guesses, "gauss"))
        quantile = self.model.config.extra.get("grip_quantile")
        self.heads = ScoreHeads(self.guesses, prior, spike, quantile)
        self.gauss, self.bern = self.heads.gauss, self.heads.bern
        self.gaussian_heads = self.heads.gaussian_heads
        self.bernoulli_heads = self.heads.bernoulli_heads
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
        if self.options.best_checkpoint is not None:
            checkpoint = best_state(directory / self.options.best_checkpoint, checkpoint, self.done)
            self.calibration = read_json(directory / "best" / "calibration.json")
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
        members = np.arange(len(store))
        inputs, _ = store.gather(members, int(store.lens.max()))
        with (
            (
                collect_surprise_masks() if self.options.is_delay_diagnostic else nullcontext([])
            ) as resets,
            autocast_context(self.options.device, self.done["precision"]),
        ):
            output = episode_forward(self.model, inputs, store, members)
        if self.options.is_delay_diagnostic and len(resets) != 1:
            raise ValueError(f"{self.name}: expected one fused W2 reset mask per forward")
        reset_mask = resets[0].cpu().numpy() if resets else None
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
                surprise_mask=(
                    reset_mask[index, : int(store.lens[index])] if reset_mask is not None else None
                ),
                spike_p=(
                    calibrated["spike_p"][index, ticks].cpu().numpy() if self.heads.spike else None
                ),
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


def metrics_at_update(path: Path, update: int) -> dict:
    """Read the trainer-prior gain logged for the selected checkpoint update."""
    with path.open(encoding="utf-8") as metrics:
        for line in metrics:
            record = json.loads(line)
            if record.get("update") == update:
                return record
    return {}


def batches(episodes: Iterator[Episode], size: int) -> Iterator[list[Episode]]:
    """Yield at most size episodes per inference batch."""
    while batch := list(islice(episodes, size)):
        yield batch

"""Stream CPU predictions from the screen checkpoints into the Step 4 scorers."""

import argparse
import csv
import json
import shlex
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import islice, product
from pathlib import Path
from typing import Any

import numpy as np
import torch
from deep.data.labels import labels
from deep.s2 import losses, networks
from deep.training.hashing import sha_file
from deep.training.prediction import PredictionOptions, autocast_context, predict
from deep.training.preparation import BASE_RATE_FLOOR, POS_WEIGHT_RANGE
from deep.training.raw_sets import Scalers, StoreLayout, build_set_store
from deep.training.run_config import TRAIN
from deep.training.sources import packed_inputs
from threadpoolctl import threadpool_limits

from priors import NORMAL_LOG_CONSTANT, Prior, gaussian_nll
from reference_data import PYTHON, Episode, Source

HERE = Path(__file__).resolve().parent
RUNS_ROOT = Path("${PULSAR_LOCAL}/data_s2/screen_812102/runs")
ARMS = (
    "mlp5",
    "h1",
    "tcn",
    "tok",
    "mtgru",
    "mtgru_spread",
    "lru",
    "lru_wide",
    "tcn_store",
    "attn_full",
)
SCREEN_RUNS = tuple(f"{arm}_s{seed}" for arm, seed in product(ARMS, range(3)))
FIT_SET = "val_fit"
CPU_BATCH_LIMITS = {"tok": 4, "attn_full": 8}


@dataclass
class HeadRows:
    """One episode's predictions and losses on its supervised ticks.

    Gaussian and Bernoulli arrays have shape (scored ticks, heads of that
    kind). Labels and losses use checkpoint guess order. Predictions are
    in physical units and losses in nats.
    """

    episode: Episode
    ticks: np.ndarray
    values: np.ndarray
    mean: np.ndarray
    sigma: np.ndarray
    raw_sigma: np.ndarray
    probability: np.ndarray
    model_loss: np.ndarray
    prior_loss: np.ndarray


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_prior(path: Path, split_hash: str, guesses: list[str]) -> Prior:
    """Recover the train prior fitted by priors.py for the full screen split."""
    summary = _read_json(path.with_name("priors_summary.json"))
    if summary["split_hash"] != split_hash or not summary["full_screen_counts_checked"]:
        raise ValueError(f"{path}: expected a full-screen prior for split {split_hash}")
    with path.open(encoding="utf-8", newline="") as file:
        rows = {row["head"]: row for row in csv.DictReader(file) if row["split"] == "val_score"}
    ordered = [rows[guess] for guess in guesses]
    gauss = [row for row in ordered if row["kind"] == "gauss"]
    mean = np.array([float(row["mu_0"]) if row["kind"] == "gauss" else 0.0 for row in ordered])
    sd = np.array(
        [float(row["trainer_sigma_0"]) if row["kind"] == "gauss" else 1.0 for row in ordered]
    )
    base = np.array([float(row["p_0"]) for row in ordered if row["kind"] == "bern"])
    if not gauss or not np.isfinite(base).all() or not ((0 <= base) & (base <= 1)).all():
        raise ValueError(f"{path}: invalid prior")
    return Prior(guesses, Scalers(np.empty(0), np.empty(0), mean, sd, base))


class Run:
    """One SHA-256-verified checkpoint and its streaming inference configuration."""

    def __init__(self, directory: Path, source: Source, prior_path: Path) -> None:
        self.name = directory.name
        self.arm = self.name.rsplit("_s", 1)[0]
        self.done = _read_json(directory / "DONE.json")
        if (
            self.done["status"].lower() != "done"
            or self.done["split"] != source.manifest["split_hash"]
        ):
            raise ValueError(f"{directory}: DONE.json does not describe this finished screen split")
        for name in ("checkpoint/final.pt", "calibration.json", "metrics.jsonl"):
            if sha_file(directory / name) != self.done["files"][name]:
                raise ValueError(f"{directory / name}: SHA-256 differs from DONE.json")
        self.calibration = _read_json(directory / "calibration.json")
        with (directory / "metrics.jsonl").open(encoding="utf-8") as file:
            self.last_metrics = json.loads(list(file)[-1])
        record = networks.migrate_checkpoint(
            torch.load(directory / "checkpoint/final.pt", map_location="cpu", weights_only=True)
        )
        self._load_model(record)
        self.prior = load_prior(prior_path, self.done["split"], self.guesses)
        self._verify_parameters(record)
        self.layout = StoreLayout(
            np.arange(len(self.guesses)),
            self.model.ch_m.numpy(),
            self.gauss,
            self.bern,
        )
        self.prior_probability = np.clip(self.prior.scalers.base_rate, 1e-4, 1 - 1e-4)

    def _load_model(self, record: dict) -> None:
        self.guesses = record["guesses"]
        self.modes = record["modes"]
        config = networks.GuesserConfig.from_dict(record["cfg"])
        self.model = (
            networks.H1Sequence(config, 0) if record["arch"] == "h1" else networks.build(config, 0)
        )
        self.model.load_state_dict(record["state_dict"], strict=True)
        self.model.eval()
        self.gauss, self.bern = self.model.gauss_indices, self.model.bern_indices
        self.gaussian_heads = [self.guesses[index] for index in self.gauss]
        self.bernoulli_heads = [self.guesses[index] for index in self.bern]
        self.build_inputs, input_names = packed_inputs(record)
        if input_names != record["inputs"] or config.mdn:
            raise ValueError(f"{self.name}: unexpected checkpoint input layout or mixture head")

    def _verify_parameters(self, record: dict) -> None:
        if (
            record["resume_key"] != self.done["resume_key"]
            or record["update"] != self.done["updates"]
            or record["guesses"] != self.done["guesses"]
            or record["arch"] != self.done["arch"]
        ):
            raise ValueError(f"{self.name}: checkpoint metadata differs from DONE.json")
        if self.calibration["fit_set"] != FIT_SET or not (
            record["calib"] == self.calibration["c_k"] == self.done["c_k"]
        ):
            raise ValueError(f"{self.name}: calibration metadata disagrees")
        scalers = self.model.sc
        scales = [self.calibration["c_k"][head] for head in self.gaussian_heads]
        np.testing.assert_array_equal(scalers.calib[self.gauss].numpy(), np.float32(scales))
        np.testing.assert_array_equal(
            scalers.y_m.numpy(), np.float32(self.prior.scalers.label_mean)
        )
        np.testing.assert_array_equal(scalers.y_s.numpy(), np.float32(self.prior.scalers.label_sd))
        base = self.prior.scalers.base_rate
        weight = np.clip((1 - base) / np.maximum(base, BASE_RATE_FLOOR), *POS_WEIGHT_RANGE)
        np.testing.assert_allclose(
            scalers.logit_shift[self.bern].numpy(),
            -np.log(weight.astype(np.float32)),
            atol=1e-6,
        )

    def batch_size(self, requested: int) -> int:
        """Cap the forward size for attention trunks with large CPU activations."""
        return min(requested, CPU_BATCH_LIMITS.get(self.arm, requested))

    def store(self, episodes: Sequence[Episode]) -> Any:
        """Use the trainer's filling, cut, padding and finite-label conventions."""
        rows = []
        for episode in episodes:
            record = episode.trainer_record()
            inputs, fill = self.build_inputs(record)
            values = labels(
                episode.raw["truth"], self.guesses, self.modes, episode.time_s, episode.raw["world"]
            ).astype(np.float32)
            rows.append((record, inputs, fill, values, episode.mask))
        return build_set_store(rows, self.layout, "cpu", is_resident=True)

    def _tick_losses(
        self, values: np.ndarray, mean: np.ndarray, sigma: np.ndarray, logits: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray]:
        model_loss = np.full(values.shape, np.nan)
        prior_loss = np.full(values.shape, np.nan)
        scaler = self.prior.scalers
        gauss_values = values[:, self.gauss]
        label_sd = np.float32(scaler.label_sd[self.gauss])
        centered = (gauss_values - np.float32(scaler.label_mean[self.gauss])) / label_sd
        error = (gauss_values.astype(np.float64) - mean) / label_sd
        model_loss[:, self.gauss] = gaussian_nll(error**2, sigma.astype(np.float64) / label_sd)
        prior_loss[:, self.gauss] = 0.5 * centered**2 + NORMAL_LOG_CONSTANT
        targets = values[:, self.bern]
        corrected_logits = logits + self.model.sc.logit_shift[self.bern]
        target_tensor = torch.from_numpy(targets)  # pyright: ignore[reportAttributeAccessIssue]
        bern_loss, _ = losses.masked_bce(corrected_logits, target_tensor)
        model_loss[:, self.bern] = bern_loss.numpy()
        probability = self.prior_probability
        prior_loss[:, self.bern] = -(
            targets * np.log(probability) + (1 - targets) * np.log1p(-probability)
        )
        is_missing = ~np.isfinite(values)
        model_loss[is_missing] = np.nan
        prior_loss[is_missing] = np.nan
        return model_loss, prior_loss

    @torch.no_grad()
    def predict(self, episodes: Sequence[Episode], *, score: bool) -> Iterator[HeadRows]:
        """Run the trainer's padded forward and emit one supervised episode at a time."""
        store = self.store(episodes)
        inputs, _ = store.gather(np.arange(len(store)), int(store.lens.max()))
        with autocast_context("cpu", self.done["precision"]):
            output = self.model(None, inputs)
        output = {
            name: value.float() if torch.is_tensor(value) else value
            for name, value in output.items()
        }
        calibrated = networks.to_units(self.model, output)
        saved_calibration = self.model.sc.calib.clone()
        self.model.sc.calib.fill_(1.0)
        try:
            raw_sigma = networks.to_units(self.model, output)["sigma"].numpy()
        finally:
            self.model.sc.calib.copy_(saved_calibration)
        for index, episode in enumerate(episodes):
            ticks = np.flatnonzero(store.sup[index])
            values = store.Y_host[store.off[index] + ticks]
            mean, sigma, probability = (
                calibrated[name][index, ticks].numpy() for name in ("mu", "sigma", "p")
            )
            if score:
                model_loss, prior_loss = self._tick_losses(
                    values,
                    mean,
                    sigma,
                    output["logit"][index, ticks],
                )
            else:
                model_loss = prior_loss = np.empty((len(ticks), 0))
            yield HeadRows(
                episode,
                ticks,
                values,
                mean,
                sigma,
                raw_sigma[index, ticks],
                probability,
                model_loss,
                prior_loss,
            )

    def verify_forward(self, episodes: Sequence[Episode]) -> float:
        """Cross-check both sigma paths and tick selection against deep.predict."""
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
        local = list(self.predict(episodes, score=False))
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
        return 0.0


def batches(
    episodes: Iterator[Episode],
    size: int,
) -> Iterator[list[Episode]]:
    """Yield bounded episode batches and release completed part arrays."""
    while episodes_in_batch := list(islice(episodes, size)):
        yield episodes_in_batch


def arguments() -> argparse.Namespace:
    """Read CPU and screen-subset options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dirs", nargs="+", help="Collect folder names or paths")
    parser.add_argument("--split", type=Path, default=HERE / "split.json")
    parser.add_argument("--out", type=Path, default=HERE / "out/step4")
    parser.add_argument("--prior", type=Path, default=HERE / "out/priors.csv")
    parser.add_argument("--runs", nargs="+", choices=SCREEN_RUNS, default=SCREEN_RUNS)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--batch", type=int, choices=range(1, 33), default=TRAIN["pred_batch"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-only", action="store_true", help="Rebuild only calibration and fit gain"
    )
    mode.add_argument(
        "--merge-check", type=Path, nargs="+", help="Merge disjoint --check-only summaries"
    )
    mode.add_argument(
        "--estimate", action="store_true", help="Time one short forward per architecture"
    )
    mode.add_argument(
        "--pairwise-only", action="store_true", help="Compare already scored --runs in --out"
    )
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(HERE / "out/step4"):
        parser.error("--out must be under out/step4")
    print("Full run", shlex.join([PYTHON, "-B", str(HERE / "repredict.py")]), flush=True)
    return args


def main() -> None:
    """Run the selected screen checkpoints in sequence."""
    args = arguments()
    torch.set_num_threads(args.threads)  # pyright: ignore[reportAttributeAccessIssue]
    torch.set_num_interop_threads(1)  # pyright: ignore[reportAttributeAccessIssue]
    with threadpool_limits(limits=args.threads):
        from step4_pairwise import write_pairwise
        from step4_run import estimate, merge_checks, score_runs

        if args.pairwise_only:
            write_pairwise(args.out, args.runs)
            return
        source = Source(args)
        if args.merge_check:
            merge_checks(source, args)
        elif args.estimate:
            estimate(source, args)
        else:
            score_runs(source, args)


if __name__ == "__main__":
    main()

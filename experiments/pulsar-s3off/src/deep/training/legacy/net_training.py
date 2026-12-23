"""Train the H1 feature network on the legacy collect folders (episode arms go to train_seq).

Rows are feature rows of the bundles: X (rows, inputs), Y (rows, guesses), act (rows, actions).
Model selection is per guess (DECIDED 23 Nov): the mean over the selection heads of the validation
loss minus the train-mean prior's loss; the best epoch's weights are kept (early stopping).
"""

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from deep.s2 import evaluation, targets
from deep.training.legacy.rows import select_set
from deep.training.legacy.run_inputs import LegacyRun, run_bundles
from deep.training.legacy.sequence_training import predict_rows, train_seq
from deep.training.legacy.settings import DEFAULT_TRAIN

LOG = logging.getLogger("s2.train")
BASE_RATE_FLOOR = 1e-3
POS_WEIGHT_RANGE = (1, 50)
SCORE_IMPROVEMENT = 1e-4
NO_SCORE = 1e9  # what the LR scheduler sees for an epoch without a finite score
SIGMA_GUARD = 1e-9
CALIBRATION_FLOOR = 1e-6


class FeatureNetTraining:
    """One H1 feature-path run: the model on the train bundle, early stopping on val, c_k."""

    def __init__(self, run: LegacyRun, out: Path, device: str) -> None:
        import torch  # noqa: PLC0415 - torch loads for a network run only

        from deep.s2 import losses, networks  # noqa: PLC0415 - the networks load with torch

        self.run, self.out, self.device = run, out, device
        self.settings = {**DEFAULT_TRAIN, **run.cfg.get("train", {})}
        torch.manual_seed(self.settings["seed"])
        guesses, fc = run.guesses, run.fc
        self.kinds = [targets.HEAD_BY_NAME[guess].kind for guess in guesses]
        sigma_floor = [
            targets.SIGMA_FLOOR[guess]
            for guess, kind in zip(guesses, self.kinds, strict=True)
            if kind == "gauss"
        ]  # physical units (contract e)
        self.stats, self.bundles = run_bundles(run)
        train, val = self.bundles["train"], self.bundles["val"]
        self.model_config = networks.GuesserConfig(
            n_in=train.X.shape[1],
            n_ch=fc.n_ch(),
            kinds=self.kinds,
            slices={
                name: (int(cols[0]), int(cols[-1]) + 1) for name, cols in train.layer_cols.items()
            },
            n_raw=fc.n_raw,
            n_thin=fc.n_thin,
            sigma_floor=sigma_floor,
            **run.cfg.get("net", {}),
        )
        self.model = networks.Guesser(self.model_config).to(device)
        samples = networks.ScalerSamples(train.X, train.Y, train.nxt, train.act, train.has_nxt)
        self.model.sc.fit(samples, self.kinds)
        self.train_tensors, self.val_tensors = self._tensors(train), self._tensors(val)
        self.pos_weight = self._set_base_rates(train)
        self.head_names = [guesses[index] for index in self.model.gauss_indices] + [
            guesses[index] for index in self.model.bern_indices
        ]  # head_losses order: gauss then bern
        self.selected = select_set(self.settings["select_heads"], guesses)
        self.in_sel = np.array([head in self.selected for head in self.head_names], bool)
        LOG.info("selection heads (%d of %d): %s", len(self.selected), len(guesses), self.selected)
        # The train-mean predictor provides the per-head validation baseline.
        self.prior = losses.prior_losses(self.model, val.Y)
        has_scored_head = (np.isfinite(self.prior) & self.in_sel).any()
        if self.settings["select"] == "per_guess" and not has_scored_head:
            raise ValueError(f"no selection head with validation labels: {self.selected}")
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.settings["lr"], weight_decay=self.settings["wd"]
        )
        # Absolute threshold: the per-guess score is negative once heads beat the prior.
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, factor=0.5, patience=4, threshold=1e-4, threshold_mode="abs"
        )

    def _tensors(self, bundle: Any) -> list:  # noqa: ANN401 - a feature bundle
        """Return the bundle's X, Y, next frame, has-next and act arrays as device tensors."""
        import torch  # noqa: PLC0415 - torch loads for a network run only

        arrays = (bundle.X, bundle.Y, bundle.nxt, bundle.has_nxt, bundle.act)
        return [torch.tensor(array).to(self.device) for array in arrays]

    def _set_base_rates(self, train: Any) -> Any:  # noqa: ANN401 - bundle in, tensor out
        """Set the yes/no base rates and logit shift; return the positive weights of the BCE."""
        import torch  # noqa: PLC0415 - torch loads for a network run only

        from deep.s2 import networks  # noqa: PLC0415 - the networks load with torch

        bern_labels = train.Y[:, [index for index, kind in enumerate(self.kinds) if kind == "bern"]]
        # A head without train labels gets the base rate 0.5.
        base = (
            np.nan_to_num(np.nanmean(bern_labels, 0), nan=0.5) if bern_labels.size else np.zeros(0)
        )
        ratio = (1 - base) / np.maximum(base, BASE_RATE_FLOOR)
        pos_weight = torch.tensor(np.clip(ratio, *POS_WEIGHT_RANGE), dtype=torch.float32).to(
            self.device
        )
        self.model.base_rate = base
        # Weighted BCE learns logit(p) + log w: p = sigmoid(logit - log w).
        networks.set_logit_shift(self.model, -torch.log(pos_weight))
        return pos_weight

    def run_batches(self, is_train: bool) -> tuple[float, np.ndarray | None]:
        """Run one pass (train: shuffled, with updates); return (mean loss, per-head val loss)."""
        import torch  # noqa: PLC0415 - torch loads for a network run only

        from deep.s2 import losses  # noqa: PLC0415 - the networks load with torch

        model, device, batch_rows = self.model, self.device, self.settings["batch"]
        model.train(is_train)
        count = 0
        head_sum = head_count = None  # per-head loss sums and counts (validation only)
        inputs, labels, next_frames, has_next, actions = (
            self.train_tensors if is_train else self.val_tensors
        )
        order = (
            torch.randperm(len(inputs), device=device)
            if is_train
            else torch.arange(len(inputs), device=device)
        )
        total = torch.zeros((), device=device)  # summed on the GPU: a float per batch would stall
        for start in range(0, len(inputs), batch_rows):
            rows = order[start : start + batch_rows]
            with torch.set_grad_enabled(is_train):
                outputs = model(inputs[rows], actions[rows])
                loss, _ = losses.loss(
                    model,
                    outputs,
                    labels[rows],
                    next_targets=losses.NextFrameTargets(next_frames[rows], has_next[rows]),
                    positive_weight=self.pos_weight,
                )
                if not is_train:
                    # The logit shift restores probabilities after weighted BCE.
                    batch_sum, batch_count = losses.head_losses(model, outputs, labels[rows])
                    if head_sum is None:
                        head_sum, head_count = batch_sum, batch_count
                    else:
                        head_sum, head_count = head_sum + batch_sum, head_count + batch_count
            if is_train:
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                self.optimizer.step()
            total, count = total + loss.detach() * len(rows), count + len(rows)
        per_head = None if head_sum is None else (head_sum / head_count.clamp_min(1)).cpu().numpy()
        return float(total) / max(count, 1), per_head

    def epoch_score(self, val_loss: float, gain: np.ndarray) -> float:
        """Return the selection score of one epoch (inf when a selection head failed)."""
        is_used = np.isfinite(self.prior) & self.in_sel
        if self.settings["select"] != "per_guess":
            return val_loss
        if not np.isfinite(gain[is_used]).all():
            return np.inf  # a head failed this epoch: never keep it
        return float(np.mean(gain[is_used]))

    def fit_epochs(self) -> list[dict[str, Any]]:
        """Train until patience runs out; keep the best epoch's weights; return the history."""
        settings, history = self.settings, []
        best_score, best_state, wait = np.inf, None, 0
        open(self.out / "train_log.jsonl", "w").close()  # this run's epochs only, not old lines
        start_s = time.time()
        for epoch in range(settings["epochs"]):
            train_loss, _ = self.run_batches(True)
            val_loss, per_head = self.run_batches(False)
            gain = per_head - self.prior  # < 0: the head beats the train mean on validation
            score = self.epoch_score(val_loss, gain)
            self.scheduler.step(score if np.isfinite(score) else NO_SCORE)
            lr = self.optimizer.param_groups[0]["lr"]
            history.append(
                {
                    "epoch": epoch,
                    "train": train_loss,
                    "val": val_loss,
                    "score": score,
                    "lr": lr,
                    "s": time.time() - start_s,
                    "head_gain": [round(float(value), 4) for value in gain],
                }
            )
            with open(self.out / "train_log.jsonl", "a") as file:
                file.write(json.dumps(history[-1]) + "\n")
            LOG.info(
                "epoch %d train %.4f val %.4f score %.4f lr %.2e",
                epoch, train_loss, val_loss, score, lr,
            )  # fmt: skip
            if np.isfinite(score) and score < best_score - SCORE_IMPROVEMENT:
                best_score, wait = score, 0
                best_state = {
                    name: value.detach().clone() for name, value in self.model.state_dict().items()
                }
            else:
                wait += 1
                if wait >= settings["patience"]:
                    break
        if best_state is None:
            raise RuntimeError("no finite validation score in any epoch: nothing to keep")
        self.model.load_state_dict(best_state)
        self.model.eval()
        return history

    def calibrate_sigma(self) -> np.ndarray:
        """Set c_k = sqrt(mean z^2) on the validation rows (s2-h1m step 4); return c_k."""
        import torch  # noqa: PLC0415 - torch loads for a network run only

        val = self.bundles["val"]
        predictions = predict_rows(self.model, val.X, val.act, self.device)
        gauss_columns = [index for index, kind in enumerate(self.kinds) if kind == "gauss"]
        z = (val.Y[:, gauss_columns] - predictions["mu"]) / np.maximum(
            predictions["sigma"], SIGMA_GUARD
        )
        with np.errstate(all="ignore"):
            # No finite validation residual: leave sigma.
            scales = np.nan_to_num(np.sqrt(np.nanmean(z**2, 0)), nan=1.0)
        # A perfect fit gives 0; to_units then holds sigma at the floor.
        scales = np.maximum(scales, CALIBRATION_FLOOR)
        calibration = np.ones(len(self.kinds))
        calibration[gauss_columns] = scales
        self.model.sc.calib.copy_(torch.tensor(calibration, dtype=torch.float32))
        return scales

    def save_checkpoint(self, scales: np.ndarray, history: list) -> None:
        """Write checkpoint.pt: weights, cfg, features, guesses, fill stats, c_k, selection."""
        import torch  # noqa: PLC0415 - torch loads for a network run only

        from deep.s2 import losses  # noqa: PLC0415 - the networks load with torch

        checkpoint = {
            "state_dict": self.model.state_dict(),
            "cfg": self.model_config.to_dict(),
            "features": self.run.fc.to_dict(),
            "guesses": self.run.guesses,
            "fill_stats": None if self.stats is None else self.stats.to_dict(),
            "modes": self.run.cfg.get("modes"),
            "n_params": losses.parameter_count(self.model),
            "history": history,
            "calib": scales.tolist(),
            "head_order": self.head_names,
            "select": self.settings["select"],
            "select_heads": self.selected,
        }  # p shift: sc.logit_shift
        torch.save(checkpoint, self.out / "checkpoint.pt")

    def split_results(self) -> dict[str, tuple]:
        """Return {split: (predictions after c_k, bundle, layer tests)} for the scored splits."""
        from deep.s2 import networks  # noqa: PLC0415 - the networks load with torch

        fc, model, results = self.run.fc, self.model, {}
        for split in self.run.score_splits:  # p honest inside to_units
            bundle = self.bundles[split]
            predictions = predict_rows(model, bundle.X, bundle.act, self.device)
            extra = {}
            model.cpu()
            extra["permutation"] = evaluation.layer_permutation(
                lambda features, actions=bundle.act: predict_rows(model, features, actions, "cpu"),
                bundle,
            )
            if self.model_config.arch == "mlp":
                options = evaluation.MemoryProfileOptions(
                    fc.n_ch(), fc.n_raw, fc.n_thin, fc.fades_s
                )
                extra["memory"] = evaluation.memory_profile(model, bundle, options)
                if self.run.cfg.get("fade_method") == "B":
                    first_weights = model.core.trunk[0].weight.detach().numpy()
                    extra["t_eff"] = networks.t_eff_from_bank(
                        first_weights, fc.n_ch(), fc.n_raw, fc.n_thin
                    )
            model.to(self.device)
            results[split] = (predictions, bundle, extra)
        return results


def train_nn(run: LegacyRun, out: Path, device: str) -> tuple[dict, int, list]:
    """Return ({split: (pred, bundle, layer tests)} for val (+ test with final), n_params, history).

    Episode arms (net.seq_arch) go to train_seq (the shared trainer); the rest is the H1 feature
    path.
    """
    from deep.s2 import losses  # noqa: PLC0415 - the networks load with torch

    if run.cfg.get("net", {}).get("seq_arch"):
        return train_seq(run, out, device)
    training = FeatureNetTraining(run, out, device)
    history = training.fit_epochs()
    scales = training.calibrate_sigma()
    training.save_checkpoint(scales, history)
    results = training.split_results()
    return results, losses.parameter_count(training.model), history

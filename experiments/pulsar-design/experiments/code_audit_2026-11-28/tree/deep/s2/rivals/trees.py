"""Histogram-boosted rivals with per-episode cross-fitted validation spreads."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from deep.s2.rivals.common import (
    CROSS_FOLDS,
    ConstantSpread,
    RivalDataset,
    RivalFitOptions,
    balance_log_w,
    head_indices,
    honest,
    sample_training_rows,
)

if TYPE_CHECKING:
    from sklearn.ensemble import HistGradientBoostingRegressor


@dataclass(frozen=True)
class _ValidationRows:
    features: np.ndarray
    truths: np.ndarray
    episode_ids: np.ndarray


class Trees:
    """Fit histogram-boosted means, spreads and class-balanced probabilities."""

    def fit(
        self, data: RivalDataset, kinds: Sequence[str], options: RivalFitOptions | None = None
    ) -> "Trees":
        """Fit on floating feature and label matrices in training and validation order."""
        # sklearn is imported only when trees are fitted: it is slow and most runs skip it.
        from sklearn.ensemble import (  # noqa: PLC0415
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
        )

        options = options if options is not None else RivalFitOptions()

        features, labels = sample_training_rows(data, options, 200000)
        self.kinds = kinds
        self.mean_models: dict[int, HistGradientBoostingRegressor] = {}
        self.spread_models: dict[int, HistGradientBoostingRegressor | ConstantSpread] = {}
        self.classifiers: dict[int, HistGradientBoostingClassifier] = {}
        self.log_weights: dict[int, float] = {}
        self.validation_features = data.validation_features
        self.validation_spreads: dict[int, np.ndarray] = {}
        episode_ids = (
            np.zeros(len(data.validation_features), np.int64)
            if data.validation_episode_ids is None
            else np.asarray(data.validation_episode_ids)
        )
        for head_index, kind in enumerate(kinds):
            truths = labels[:, head_index]
            has_truth = np.isfinite(truths)
            if kind == "bern":
                classifier = HistGradientBoostingClassifier(
                    max_iter=300,
                    early_stopping=True,  # pyright: ignore[reportArgumentType] (sklearn stub says str)
                    class_weight="balanced",
                    random_state=options.seed,
                )
                classifier.fit(features[has_truth], truths[has_truth] > 0.5)
                self.classifiers[head_index] = classifier
                self.log_weights[head_index] = balance_log_w(
                    float(np.mean(truths[has_truth] > 0.5))
                )
                continue
            mean_model = HistGradientBoostingRegressor(
                max_iter=300,
                early_stopping=True,  # pyright: ignore[reportArgumentType]
                random_state=options.seed,
            ).fit(features[has_truth], truths[has_truth])
            validation = _ValidationRows(
                data.validation_features, data.validation_labels[:, head_index], episode_ids
            )
            spread_model, validation_spread = _fit_spread(
                mean_model, features[has_truth], truths[has_truth], validation, options.seed
            )
            self.mean_models[head_index] = mean_model
            self.spread_models[head_index] = spread_model
            self.validation_spreads[head_index] = validation_spread
        return self

    def predict(
        self, features: np.ndarray, *, is_validation: bool = False
    ) -> dict[str, np.ndarray]:
        """Return floating means, sigmas and probabilities in head order.

        Pass the original floating (row_count, feature_count) validation
        matrix with is_validation to obtain its out-of-fold spreads.
        """
        continuous_heads = head_indices(self.kinds, "gauss")
        binary_heads = head_indices(self.kinds, "bern")
        if is_validation and not (
            features.shape == self.validation_features.shape
            and np.array_equal(features, self.validation_features)
        ):
            raise ValueError(
                "predict(is_validation=True) needs the validation rows the trees were fitted with"
            )
        means = (
            np.stack([self.mean_models[index].predict(features) for index in continuous_heads], 1)
            if continuous_heads
            else np.zeros((len(features), 0))
        )
        spreads = (
            [self.validation_spreads[index] for index in continuous_heads]
            if is_validation
            else [self.spread_models[index].predict(features) for index in continuous_heads]
        )
        sigmas = (
            np.stack([np.sqrt(np.pi / 2) * np.maximum(spread, 1e-6) for spread in spreads], 1)
            if continuous_heads
            else np.zeros((len(features), 0))
        )
        probabilities = (
            np.stack(
                [
                    honest(
                        self.classifiers[index].predict_proba(features)[:, 1],
                        self.log_weights[index],
                    )
                    for index in binary_heads
                ],
                1,
            )
            if binary_heads
            else np.zeros((len(features), 0))
        )
        return {"mu": means, "sigma": sigmas, "p": probabilities}

    def n_params(self) -> None:
        """Return no weight count because the fitted size is expressed in nodes."""
        return None


def _fit_spread(
    mean_model: "HistGradientBoostingRegressor",
    features: np.ndarray,
    truths: np.ndarray,
    validation: _ValidationRows,
    seed: int,
) -> tuple["HistGradientBoostingRegressor | ConstantSpread", np.ndarray]:
    has_truth = np.isfinite(validation.truths)
    if not has_truth.any():
        spread = ConstantSpread(float(np.mean(np.abs(mean_model.predict(features) - truths))))
        return spread, spread.predict(validation.features)
    residuals = np.abs(
        mean_model.predict(validation.features[has_truth]) - validation.truths[has_truth]
    )
    spread_model = _spread_tree(validation.features[has_truth], residuals, seed)
    validation_spreads = spread_model.predict(validation.features)
    unique_episodes = np.unique(validation.episode_ids[has_truth])
    if len(unique_episodes) >= 2:
        fold_count = min(CROSS_FOLDS, len(unique_episodes))
        episode_folds = {
            episode_id: index % fold_count
            for index, episode_id in enumerate(
                np.random.default_rng(seed).permutation(unique_episodes)
            )
        }
        folds = np.array(
            [episode_folds.get(episode_id, -1) for episode_id in validation.episode_ids]
        )
        for fold_index in range(fold_count):
            fit_rows = has_truth & (folds != fold_index) & (folds >= 0)
            fold_residuals = np.abs(
                mean_model.predict(validation.features[fit_rows]) - validation.truths[fit_rows]
            )
            validation_spreads[folds == fold_index] = _spread_tree(
                validation.features[fit_rows], fold_residuals, seed
            ).predict(validation.features[folds == fold_index])
    return spread_model, validation_spreads


def _spread_tree(
    features: np.ndarray, residuals: np.ndarray, seed: int
) -> "HistGradientBoostingRegressor":
    from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: PLC0415

    return HistGradientBoostingRegressor(
        max_iter=200,
        early_stopping=True,  # pyright: ignore[reportArgumentType]
        random_state=seed,
    ).fit(features, residuals)

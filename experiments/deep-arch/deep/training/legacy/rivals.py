"""Classical rivals (ridge, trees, logistic) on the legacy feature rows."""

from typing import Any

import numpy as np

from deep.s2 import evaluation, targets
from deep.training.legacy.run_inputs import LegacyRun, run_bundles


def train_rival(run: LegacyRun) -> tuple[dict, int, list]:
    """Return ({split: (predictions, bundle, layer tests)}, parameter count, history []).

    The rival gets the same physical sigma floor as the NN (contract e). On val the trees' spread
    is cross-fitted by validation episode (never scored on rows it was fitted on).
    """
    from deep.s2 import rivals  # noqa: PLC0415 - sklearn loads for a rival run only

    _, feature_bundles = run_bundles(run)
    guesses = run.guesses
    kinds = [targets.HEAD_BY_NAME[guess].kind for guess in guesses]
    train, val = feature_bundles["train"], feature_bundles["val"]
    rival_data = rivals.RivalDataset(train.X, train.Y, val.X, val.Y, val.epi)
    model = (rivals.Ridge() if run.cfg["model"] == "ridge" else rivals.Trees()).fit(
        rival_data, kinds
    )
    floor = np.array(
        [
            targets.SIGMA_FLOOR[guess]
            for guess, kind in zip(guesses, kinds, strict=True)
            if kind == "gauss"
        ]
    )

    def predict(features: np.ndarray, is_validation: bool = False) -> dict[str, Any]:
        outputs = model.predict(features, is_validation=is_validation)
        outputs["sigma"] = np.maximum(outputs["sigma"], floor)
        return outputs

    results = {
        split: (
            predict(feature_bundles[split].X, is_validation=split == "val"),
            feature_bundles[split],
            {"permutation": evaluation.layer_permutation(predict, feature_bundles[split])},
        )
        for split in run.score_splits
    }
    return results, model.n_params(), []

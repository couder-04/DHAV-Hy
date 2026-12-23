"""Fit classical rivals on the guesser's training and validation feature rows.

Ridge and Trees consume a RivalDataset and return means, sigmas and
probabilities. LogisticRegression supplies a standalone binary model.

    from deep.s2.rivals import Ridge, RivalDataset
    model = Ridge().fit(RivalDataset(train_x, train_y, val_x, val_y), kinds)
    predictions = model.predict(val_x, is_validation=True)
"""

from deep.s2.rivals.common import (
    CROSS_FOLDS,
    LAMBDAS,
    SIGMA_MIN,
    RivalDataset,
    RivalFitOptions,
    balance_log_w,
    honest,
)
from deep.s2.rivals.logistic import LogisticFitOptions, LogisticRegression
from deep.s2.rivals.ridge import Ridge
from deep.s2.rivals.trees import Trees

__all__ = [
    "CROSS_FOLDS",
    "LAMBDAS",
    "SIGMA_MIN",
    "LogisticFitOptions",
    "LogisticRegression",
    "Ridge",
    "RivalDataset",
    "RivalFitOptions",
    "Trees",
    "balance_log_w",
    "honest",
]

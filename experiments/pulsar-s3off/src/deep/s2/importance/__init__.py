"""Measure what feature groups tell each guess using episode cross-fitting.

ImportanceDataset supplies the inputs. ImportanceSelection and ImportanceOptions
control row selection and fitting. Outputs are per-group scores and JSON/CSV.

    from deep.s2.importance import ImportanceDataset, score_importance
    data = ImportanceDataset(features, labels, kinds, episode_ids)
    scores = score_importance(data, groups)
"""

from deep.s2.importance.output import save_importance, to_rows
from deep.s2.importance.scoring import (
    ImportanceDataset,
    ImportanceOptions,
    ImportanceSelection,
    folds_of,
    score_importance,
)

__all__ = [
    "ImportanceDataset",
    "ImportanceOptions",
    "ImportanceSelection",
    "folds_of",
    "save_importance",
    "score_importance",
    "to_rows",
]

"""Score aligned prediction arrays and bundle labels by head and episode.

Outputs include report JSON, paired score differences and layer diagnostics.
MemoryProfileOptions controls the gradient profile's feature layout and sampling.

    from deep.s2.evaluation import build_report, save_report
    report = build_report(predictions, bundle, data, priors)
    save_report(report, "report.json")
"""

from deep.s2.evaluation.calibration import calibration_curve, kl_hist_vs_normal
from deep.s2.evaluation.compare import SCORES, compare_predictions
from deep.s2.evaluation.metrics_binary import average_precision_score, binary, roc_auc_score
from deep.s2.evaluation.metrics_continuous import (
    SettlingThresholds,
    continuous,
    crps_gauss,
    detection_delay,
    lag,
    r2,
    r2_se_formula,
    settle_time,
)
from deep.s2.evaluation.mixing import (
    MixingColumns,
    bootstrap,
    mahalanobis,
    mutual_info,
    partial_corr,
    shift,
)
from deep.s2.evaluation.report import (
    MemoryProfileOptions,
    build_report,
    layer_permutation,
    memory_profile,
    nll_per_guess,
    save_report,
)
from deep.s2.evaluation.slices import slice_masks

__all__ = [
    "SCORES",
    "MemoryProfileOptions",
    "MixingColumns",
    "SettlingThresholds",
    "average_precision_score",
    "binary",
    "bootstrap",
    "build_report",
    "calibration_curve",
    "compare_predictions",
    "continuous",
    "crps_gauss",
    "detection_delay",
    "kl_hist_vs_normal",
    "lag",
    "layer_permutation",
    "mahalanobis",
    "memory_profile",
    "mutual_info",
    "nll_per_guess",
    "partial_corr",
    "r2",
    "r2_se_formula",
    "roc_auc_score",
    "save_report",
    "settle_time",
    "shift",
    "slice_masks",
]

"""Stage 2 Privileged State Guesser Module.

Provides:
- Observation layout and target definitions (constants)
- Multi-scale and single-scale history encoders (models)
- Heteroscedastic Gaussian heads with clamped log-variance (models)
- Differential wheel odometry and FIR notch filtering (guesser_v2)
- Gaussian Negative Log-Likelihood loss function (loss)
- Dataset and dataloaders for sliding history windows (dataset)
- Training and evaluation routines (train, evaluate)
"""

from stage2.constants import (
    ONE_STEP_OBS_DIM,
    TARGET_NAMES,
    NUM_TARGETS,
    TARGET_GROUPS,
    SUPPORTED_HISTORY_DEPTHS,
    DEFAULT_MAX_HISTORY,
)
from stage2.models import (
    Stage2Guesser,
    SingleScaleHistoryEncoder,
    MultiScaleHistoryEncoder,
    HeteroscedasticGaussianHead,
    convert_history_layout,
)
from stage2.guesser_v2 import (
    DifferentialWheelOdometry,
    Stage2GuesserV2,
)
from stage2.loss import (
    GaussianNLLLoss,
    gaussian_nll_loss,
    compute_metrics,
)
from stage2.dataset import (
    GuesserDataset,
    create_dataloaders,
)
from stage2.train import run_training
from stage2.evaluate import (
    evaluate_checkpoint,
    compare_history_ablations,
)

__all__ = [
    "ONE_STEP_OBS_DIM",
    "TARGET_NAMES",
    "NUM_TARGETS",
    "TARGET_GROUPS",
    "SUPPORTED_HISTORY_DEPTHS",
    "DEFAULT_MAX_HISTORY",
    "Stage2Guesser",
    "Stage2GuesserV2",
    "SingleScaleHistoryEncoder",
    "MultiScaleHistoryEncoder",
    "HeteroscedasticGaussianHead",
    "DifferentialWheelOdometry",
    "convert_history_layout",
    "GaussianNLLLoss",
    "gaussian_nll_loss",
    "compute_metrics",
    "GuesserDataset",
    "create_dataloaders",
    "run_training",
    "evaluate_checkpoint",
    "compare_history_ablations",
]

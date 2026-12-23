"""S4 arm 4-3: privileged teacher -> DAgger student -> PPO fine-tune (D97, D62 C)."""

from deep.s4.distill.config import BetaSchedule, DaggerConfig, LossSpace, MixingMode
from deep.s4.distill.dagger import DaggerParts, DaggerRoundRecord, DaggerTrainer
from deep.s4.distill.dataset import AggregatedDataset, EpisodeFilterBuffer
from deep.s4.distill.regime import (
    REGIME_NAMES,
    RegimeName,
    RegimeRouterConfig,
    RegimeTeacherRouter,
)
from deep.s4.distill.teacher import (
    PrivilegedTeacherEnvironment,
    TeacherInput,
    privileged_teacher_spec,
    teacher_columns,
)
from deep.s4.distill.team import rescale_wheel_velocity_targets
from deep.s4.training_only import (
    ShimmedTeacher,
    TrainingOnlyExportError,
    mark_training_only,
    script_for_export,
    training_only_parts,
)

__all__ = [
    "REGIME_NAMES",
    "AggregatedDataset",
    "BetaSchedule",
    "DaggerConfig",
    "DaggerParts",
    "DaggerRoundRecord",
    "DaggerTrainer",
    "EpisodeFilterBuffer",
    "LossSpace",
    "MixingMode",
    "PrivilegedTeacherEnvironment",
    "RegimeName",
    "RegimeRouterConfig",
    "RegimeTeacherRouter",
    "ShimmedTeacher",
    "TeacherInput",
    "TrainingOnlyExportError",
    "mark_training_only",
    "privileged_teacher_spec",
    "rescale_wheel_velocity_targets",
    "script_for_export",
    "teacher_columns",
    "training_only_parts",
]

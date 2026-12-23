"""Build causal Stage 2 features from 60-channel evaluator frames.

FeatureConfig controls the groups and column layout. FeatureBuilder and
FeatureStream produce floating feature values and Boolean fill masks.
FeatureNormaliser scales values and zeros filled entries.

>>> from deep.s2.features import FeatureBuilder, FeatureConfig
>>> builder = FeatureBuilder(FeatureConfig(age=True))
>>> values, fill = builder.batch([[0.0] * 60])
"""

from deep.s2.features.array_backend import ArrayBackend
from deep.s2.features.backends import NumpyBackend, TorchBackend
from deep.s2.features.batch import MINIMUM_FEATURE_STD, FeatureBuilder, FeatureNormaliser
from deep.s2.features.calibration import FeatureCalibration
from deep.s2.features.config import FEATURE_GROUPS, FeatureConfig, frame_channel_names
from deep.s2.features.physics import hold_last
from deep.s2.features.streaming import FeatureStream

__all__ = [
    "FEATURE_GROUPS",
    "MINIMUM_FEATURE_STD",
    "ArrayBackend",
    "FeatureBuilder",
    "FeatureCalibration",
    "FeatureConfig",
    "FeatureNormaliser",
    "FeatureStream",
    "NumpyBackend",
    "TorchBackend",
    "frame_channel_names",
    "hold_last",
]

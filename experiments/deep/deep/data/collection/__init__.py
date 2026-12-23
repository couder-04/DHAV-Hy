r"""Record MuJoCo episodes from sampled worlds and organiser driver policies.

EpisodeParts writes ordered frame, action and truth arrays with episode
metadata. CollectionConfig carries worker settings, EpisodeRunner wraps
the organiser rollout, and Sensors, Delays and PolicyHistoryLayout
implement the driver's observation and action path.

Example
-------
python -m deep.data.collect --scripts scripts --drivers driver \
    --out collect --episodes 8 \
    --workers 1
"""

from deep.data.collection.actuators import (
    ActuatorBaseline,
    install_measured_legs,
    leg_curve,
    measured_limits,
)
from deep.data.collection.config import CollectionConfig
from deep.data.collection.episode_parts import EpisodeParts
from deep.data.collection.episode_runner import DriverRuntime, EpisodeRunner, EpisodeTimeout
from deep.data.collection.episode_world import SimulationStack
from deep.data.collection.scene import apply_joints, apply_model, compile_model, scene_xml
from deep.data.collection.sensor_wrapper import Delays, PolicyHistoryLayout, Sensors, timing_on
from deep.data.collection.terrain import rotation_quaternion, terrain_rotation, terrain_xml

__all__ = [
    "ActuatorBaseline",
    "CollectionConfig",
    "Delays",
    "DriverRuntime",
    "EpisodeParts",
    "EpisodeRunner",
    "EpisodeTimeout",
    "PolicyHistoryLayout",
    "Sensors",
    "SimulationStack",
    "apply_joints",
    "apply_model",
    "compile_model",
    "install_measured_legs",
    "leg_curve",
    "measured_limits",
    "rotation_quaternion",
    "scene_xml",
    "terrain_rotation",
    "terrain_xml",
    "timing_on",
]

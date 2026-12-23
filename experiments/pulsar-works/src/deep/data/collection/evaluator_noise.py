"""Apply the envsuite v1.2 observation noise and initial joint jitter."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.episode_world import EpisodeScene
from deep.s1.frame_layout import BODY_RATE_SCALE, FRAME_SLICES, JOINT_SPEED_SCALE, WHEEL_JOINTS

_ENVSUITE_RNG_TAG = 0x454E5653
_WHEEL_INDICES = list(WHEEL_JOINTS)
_LEG_INDICES = [joint_index for joint_index in range(16) if joint_index not in WHEEL_JOINTS]
_LEG_POSITION_COLUMNS = FRAME_SLICES["joint_positions"].start + np.array(_LEG_INDICES)


@dataclass(frozen=True)
class EvaluatorNoiseProfile:
    """Raw standard deviations and reset jitter for envsuite v1.2.

    Source: InterIIT26/org/environments/envsuite at commit 042099b,
    suites.py:157–162 and sim.py:396–466.
    """

    angular_velocity_std_rad_s: float = 0.02
    projected_gravity_std: float = 0.01
    joint_position_std_rad: float = 0.003
    joint_velocity_std_rad_s: float = 0.05
    init_jitter_rad: float = 0.02


class _ResetPoseApi:
    """Apply jitter before the first forward of this episode's scene."""

    def __init__(
        self, api: ModuleType, scene: EpisodeScene, joint_offset_rad: NDArray[np.float64]
    ) -> None:
        self._api, self._scene, self._joint_offset_rad = api, scene, joint_offset_rad
        self.applied = False

    def __getattr__(self, name: str) -> object:
        return getattr(self._api, name)

    def mj_forward(self, model: object, data: object) -> None:
        """Offset the configured start pose before propagating its state."""
        scene = self._scene
        if not self.applied and model is scene.model and data is scene.data:
            joint_addresses = np.asarray(scene.index.qpos_idx)
            scene.data.qpos[joint_addresses] += self._joint_offset_rad
            self.applied = True
        self._api.mj_forward(model, data)


class EvaluatorNoise:
    """Draw one episode's reset and sensor noise on a dedicated RNG stream."""

    def __init__(
        self,
        episode_seed: int,
        *,
        angular_velocity_scale: float = BODY_RATE_SCALE,
        joint_velocity_scale: float = JOINT_SPEED_SCALE,
    ) -> None:
        self._profile = EvaluatorNoiseProfile()
        self._rng = np.random.default_rng([episode_seed, _ENVSUITE_RNG_TAG])
        self._angular_velocity_scale = angular_velocity_scale
        self._joint_velocity_scale = joint_velocity_scale
        jitter_rad = self._profile.init_jitter_rad
        self._init_joint_offset_rad = self._rng.uniform(-jitter_rad, jitter_rad, size=16)
        self._init_joint_offset_rad[_WHEEL_INDICES] = 0.0

    def __call__(self, frame: NDArray[np.floating]) -> NDArray[np.floating]:
        """Add Gaussian noise to a single encoded observation.

        Parameters
        ----------
        frame : ndarray of floating, shape (60,)
            Observation in policy channel order and scaled units.

        Returns
        -------
        ndarray of floating, shape (60,)
            Noisy observation in the input dtype, with wheel positions preserved.
        """
        profile, rng = self._profile, self._rng
        noisy_frame = frame.copy()
        noisy_frame[FRAME_SLICES["body_rate"]] += self._angular_velocity_scale * rng.normal(
            0, profile.angular_velocity_std_rad_s, size=3
        )
        noisy_frame[FRAME_SLICES["gravity_body_frame"]] += rng.normal(
            0, profile.projected_gravity_std, size=3
        )
        joint_position_noise_rad = rng.normal(0, profile.joint_position_std_rad, size=16)
        noisy_frame[_LEG_POSITION_COLUMNS] += joint_position_noise_rad[_LEG_INDICES]
        noisy_frame[FRAME_SLICES["joint_speeds"]] += self._joint_velocity_scale * rng.normal(
            0, profile.joint_velocity_std_rad_s, size=16
        )
        return noisy_frame

    @contextmanager
    def jitter_at_reset(self, evaluator: ModuleType, scene: EpisodeScene) -> Iterator[None]:
        """Apply the offset after the organiser writes the nominal pose."""
        # The organiser rollout has no reset hook. S3 runs one rollout at a
        # time per process, so only its evaluator's MuJoCo binding is scoped.
        evaluator_bindings = vars(evaluator)
        mujoco_api = evaluator_bindings["mujoco"]
        reset_api = _ResetPoseApi(mujoco_api, scene, self._init_joint_offset_rad)
        try:
            evaluator_bindings["mujoco"] = reset_api
            yield
        finally:
            evaluator_bindings["mujoco"] = mujoco_api
        if not reset_api.applied:
            raise RuntimeError("evaluator did not forward the initial scene pose")

    def randomised(self) -> dict[str, list[float] | dict[str, float]]:
        """Return the applied joint offsets and the raw sensor standard deviations."""
        profile = self._profile
        return {
            "init_joint_offset_rad": self._init_joint_offset_rad.tolist(),
            "sensor_noise_std": {
                "ang_vel": profile.angular_velocity_std_rad_s,
                "proj_grav": profile.projected_gravity_std,
                "joint_pos": profile.joint_position_std_rad,
                "joint_vel": profile.joint_velocity_std_rad_s,
            },
        }

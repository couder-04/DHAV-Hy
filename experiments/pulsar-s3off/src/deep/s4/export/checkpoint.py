"""Rebuild the CPU policy parts for a saved S4 robot training actor."""

from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn

from deep.leg_actuators import DEFAULT_LEG_ACTUATOR_LAW, require_matching_leg_actuator_law
from deep.s1.frame_layout import FRAME_SIZE
from deep.s3.limiter.belief_layout import GAUSS_HEAD_COUNT
from deep.s4.env.config import WheelSpeedCapModel
from deep.s4.env.mjlab_backend import MjlabBackendConfig
from deep.s4.env.sensor_batch import belief_channels
from deep.s4.observations.belief import StreamingBelief, load_belief_network
from deep.s4.observations.layout import ActorObservationLayout
from deep.s4.robot_config import RobotTrainConfig
from deep.s4.robot_train import build_constraint, robot_learner_spec
from deep.s4.wiring import build_robot_learner_parts


class _BeliefChannels(nn.Module):
    wheel_cap_rad_s: Tensor | None

    def __init__(
        self,
        backend: MjlabBackendConfig,
        wheel_cap: tuple[float, WheelSpeedCapModel] | None,
    ) -> None:
        super().__init__()
        self.backend = backend
        cap_rad_s, self.wheel_cap_model = (None, "clip") if wheel_cap is None else wheel_cap
        self.register_buffer(
            "wheel_cap_rad_s", None if cap_rad_s is None else torch.tensor(cap_rad_s)
        )

    def forward(self, frame: Tensor) -> Tensor:
        return belief_channels(
            frame,
            include_commands=self.backend.belief_include_commands,
            include_physics=self.backend.belief_include_physics,
            calibration=self.backend.physics_calibration,
            wheel_cap_rad_s=self.wheel_cap_rad_s,
            wheel_cap_model=self.wheel_cap_model,
        )


class StreamingExportBelief(nn.Module):
    """Adapt S4's single-network streaming belief to evaluator history calls."""

    reset_mask: Tensor

    def __init__(
        self,
        belief_path: Path,
        backend: MjlabBackendConfig,
        spike_values: tuple[float, ...],
        *,
        wheel_cap: tuple[float, WheelSpeedCapModel] | None = None,
    ) -> None:
        super().__init__()
        network = load_belief_network(belief_path)
        if not hasattr(network, "reset_envs"):
            raise ValueError(f"{belief_path}: S2 export must expose reset_envs(mask)")
        self.network = cast(StreamingBelief, network)

        # Trace the stateless frame projection alone. The belief's memory stays scripted.
        self.project = cast(
            nn.Module,
            torch.jit.trace(_BeliefChannels(backend, wheel_cap), torch.zeros(1, FRAME_SIZE)),
        )
        self.register_buffer("spike_values", torch.tensor(spike_values))
        self.register_buffer("reset_mask", torch.ones(1, dtype=torch.bool))
        self.gauss_head_count = GAUSS_HEAD_COUNT

    @torch.jit.export
    def reset(self) -> None:
        """Clear the streaming belief for the single evaluator robot."""
        self.network.reset_envs(self.reset_mask)

    def forward(self, frames: Tensor) -> tuple[Tensor, Tensor]:
        """Map float32 (1, history_ticks, 60) history to S2 belief and zero spread."""
        belief = self.network(self.project(frames[:, -1])).float()
        return belief, belief.new_zeros((belief.shape[0], self.gauss_head_count))


def rebuild_actor(checkpoint_path: Path, config: RobotTrainConfig) -> tuple[nn.Module, int]:
    """Return the rebuilt CPU actor and the number of completed PPO updates."""
    spec = robot_learner_spec(config, ActorObservationLayout().size)
    parts = build_robot_learner_parts(spec, constraint=build_constraint(config.constraint, "cpu"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    require_matching_leg_actuator_law(
        checkpoint.get("leg_actuator_law", DEFAULT_LEG_ACTUATOR_LAW),
        config.robot.leg_actuator_law,
        str(checkpoint_path),
    )
    parts.actor.load_state_dict(checkpoint["actor"])
    return parts.actor.eval(), int(checkpoint["next_update"])

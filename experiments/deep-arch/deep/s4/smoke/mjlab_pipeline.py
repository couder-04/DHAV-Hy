"""Build the smoke pipeline on an mjlab scene (needs mjlab and, for speed, a GPU).

mjlab is imported inside `build_mjlab_pipeline`, so importing this module never needs it.
"""

from importlib import import_module

import torch

from deep.s4.costs import CostConfig
from deep.s4.env.config import S4EnvConfig
from deep.s4.env.mjlab_reader import ContactSensors, MjlabReader
from deep.s4.env.state_builder import S4StateBuilder
from deep.s4.rewards import RewardConfig
from deep.s4.smoke.loop import ACTION_COUNT, SmokePipeline
from deep.s4.terms import TermSpec, build_terms

OVERLOAD_FRACTION = 0.8  # s4-st-spec C3 overload line (as `S4StateBuilder` documents)

# Throughput only: kernel widths and weights change the term values, not the work per tick.
# They are NOT design values and never reach a training run.
TIMING_ONLY_REWARDS = RewardConfig(
    heading_sigma_rad=1.0,
    pose_height_sigma_m=1.0,
    pose_pitch_sigma_rad=1.0,
    pose_roll_sigma_rad=1.0,
)
TIMING_ONLY_COSTS = CostConfig(torque_shaping_weight=1.0, body_jerk_weight_s=1.0)


def timing_terms() -> tuple[TermSpec, ...]:
    """Return every S4 reward and cost term with the timing-only widths."""
    return build_terms(TIMING_ONLY_REWARDS, TIMING_ONLY_COSTS)


def build_mjlab_pipeline(config: S4EnvConfig, env_count: int, device: str) -> SmokePipeline:
    """Build the mjlab env for ``env_count`` robots and wrap step / read / build / terms.

    The robot and sensors come from `deep.s4.env.mjlab_config.env_cfg` (flat plane, official
    gains, the configured integrator); motor scales are nominal (1).
    """
    mjlab_envs = import_module("mjlab.envs")
    mjlab_config = import_module("deep.s4.env.mjlab_config")  # imports mjlab at module level
    environment = mjlab_envs.ManagerBasedRlEnv(
        cfg=mjlab_config.env_cfg(config, env_count), device=device
    )
    environment.reset()
    scene = environment.scene
    sensors = ContactSensors(
        wheel_ground=scene["wheel_ground"],
        leg_ground=scene["leg_ground"],
        self_contact=scene["self_contact"],
    )
    reader = MjlabReader(scene["robot"], sensors, config.self_clearance_margin_m)
    nominal_scale = torch.ones(env_count, ACTION_COUNT, device=device)

    def step_simulator(actions: torch.Tensor) -> None:
        environment.step(actions)

    return SmokePipeline(
        step_simulator=step_simulator,
        read=lambda: reader.read(nominal_scale, nominal_scale),
        builder=S4StateBuilder(env_count, config.policy_period_s, OVERLOAD_FRACTION, device=device),
        terms=timing_terms(),
    )

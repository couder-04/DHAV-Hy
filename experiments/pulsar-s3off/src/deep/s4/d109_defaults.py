"""D109 Q33 working-assumption settings of the S4 arms, built in one place.

The config records keep their required fields (the design gives the method, an
arm gives the numbers); these factories fill them with the D109 answers so every
arm starts from the same values. Values not in D109 stay arguments.

- fade: linear 1 -> 0 between 35 % and 75 % of training (Ajitesh 350-750 of ~1,000 it.);
- gait prior: kernel sigma 0.25 rad, active from 6 m/s forward commands;
- stepping gate: |vx| < 1 m/s and (|vy| > 0.2 m/s or |wz| > 0.5 rad/s);
- DAgger beta = max(0.15, 0.5 - 0.12 round) (team), data capped at 2 M samples (Q35);
- auxiliary targets: body velocity (3), grip, payload, slope, terrain height under the
  wheels, weight 1 each after per-target standardisation;
- anchor: KL, weight 1 -> 0 over the first 50 % of training, no advantage gate.

Switches whose config default keeps the older behaviour (Q8, Q24, Q28, Q29, Q31,
Q35) are listed at the end; ``battery_values`` applies the battery ones.
"""

from deep.s4.auxiliary.anchor import AnchorConfig, AnchorInput
from deep.s4.auxiliary.heads import AuxiliaryConfig
from deep.s4.auxiliary.targets import (
    AuxiliaryTarget,
    privileged_field_columns,
    world_value_columns,
)
from deep.s4.battery.config import OrganiserFallRule
from deep.s4.distill.config import BetaSchedule
from deep.s4.distill.dataset import DAGGER_SAMPLE_CAP
from deep.s4.fading import FadeSchedule
from deep.s4.observations.terrain import WHEEL_TERRAIN_HEIGHT_SIZE
from deep.s4.references.priors import GaitPriorConfig, SteppingHardGate, SteppingPriorConfig

PRIOR_FADE = FadeSchedule(
    start_weight=1.0, fade_start_fraction=0.35, fade_end_fraction=0.75, shape="linear"
)
ANCHOR_FADE = FadeSchedule(
    start_weight=1.0, fade_start_fraction=0.0, fade_end_fraction=0.5, shape="linear"
)
PRIOR_KERNEL_WIDTH_RAD = 0.25
GAIT_PRIOR_MIN_FORWARD_M_S = 6.0
DAGGER_BETA = BetaSchedule(start_beta=0.5, decay_per_round=0.12, floor_beta=0.15)


def gait_prior_config() -> GaitPriorConfig:
    """Return the D109 gait prior (kernel 0.25 rad, from 6 m/s, fading 35-75 %)."""
    return GaitPriorConfig(
        kernel_width_rad=PRIOR_KERNEL_WIDTH_RAD,
        minimum_forward_command_m_s=GAIT_PRIOR_MIN_FORWARD_M_S,
        fade=PRIOR_FADE,
    )


def stepping_prior_config() -> SteppingPriorConfig:
    """Return the D109 stepping prior with the hard gate (Q33).

    The ramp-gate fields are required by the record but unused under the hard
    gate; they are set to the hard gate's own thresholds.
    """
    gate = SteppingHardGate()
    return SteppingPriorConfig(
        kernel_width_rad=PRIOR_KERNEL_WIDTH_RAD,
        full_lateral_command_m_s=gate.min_lateral_m_s,
        full_yaw_command_rad_s=gate.min_yaw_rad_s,
        forward_gate_full_m_s=0.0,
        forward_gate_zero_m_s=gate.max_forward_m_s,
        fade=PRIOR_FADE,
        hard_gate=gate,
    )


def auxiliary_targets(
    actor_observation_size: int, wheel_terrain_height_columns: tuple[int, ...]
) -> tuple[AuxiliaryTarget, ...]:
    """Return the D109 auxiliary targets, each standardised, weight 1.

    ``wheel_terrain_height_columns`` are the critic columns of the Q34 block (the last 4
    when `RobotEnvironmentParts.wheel_terrain_height` is set).
    """
    if len(wheel_terrain_height_columns) != WHEEL_TERRAIN_HEIGHT_SIZE:
        raise ValueError("terrain height under the wheels needs one column per wheel")
    columns = {
        "body_velocity": privileged_field_columns(
            actor_observation_size, "base_linear_velocity_body_m_s"
        ),
        "grip": world_value_columns(actor_observation_size, ("mu",)),
        "payload": world_value_columns(actor_observation_size, ("payload_kg",)),
        "slope": world_value_columns(actor_observation_size, ("slope_deg",)),
        "wheel_terrain_height": wheel_terrain_height_columns,
    }
    return tuple(
        AuxiliaryTarget(
            name=name,
            critic_columns=target_columns,
            loss_kind="mse",
            scale=1.0,
            weight=1.0,
            is_standardised=True,
        )
        for name, target_columns in columns.items()
    )


def auxiliary_config(
    actor_observation_size: int, wheel_terrain_height_columns: tuple[int, ...], loss_weight: float
) -> AuxiliaryConfig:
    """Return the arm 4-1 config; ``loss_weight`` (lambda_aux) is not in D109."""
    return AuxiliaryConfig(
        targets=auxiliary_targets(actor_observation_size, wheel_terrain_height_columns),
        loss_weight=loss_weight,
    )


def anchor_config(anchor_input: AnchorInput) -> AnchorConfig:
    """Return the D109 anchor: KL, 1 -> 0 over the first 50 %, no gate (input is the arm's)."""
    return AnchorConfig(
        distance="kl", fade=ANCHOR_FADE, advantage_gate=None, anchor_input=anchor_input
    )


# D109 switches whose config default keeps the older behaviour; D109 arms set these.
DAGGER_MAX_SAMPLE_COUNT = DAGGER_SAMPLE_CAP  # Q35: newest 2 M samples (FIFO)
EXPORT_RESET_ON_FIRST_CALL = True  # Q31: reset on the first call after loading
EXPORT_LATENCY = {"latency_limit_ms": 10.0, "latency_statistic": "p99_ms"}  # Q31
INTEGRATOR = "implicitfast"  # Q24 (RK4 gap measured in the organisers' evaluator)


def battery_values(values: dict) -> dict:
    """Return a battery config dict (`battery_config_from_dict` input) with the D109 switches.

    Q8: per-seed bootstrap win rule; Q28: the both-pushes run (2 s apart) and the public
    evaluator's fall rule; Q29: mean speed over 6 ... vx_max scores, top speed breaks ties.
    Every other value is kept.
    """
    organiser = dict(values["organiser"]) | {
        "add_both_pushes_run": True,
        "both_pushes_gap_s": 2.0,
        "fall_rule": OrganiserFallRule(),
    }
    score = dict(values["score"]) | {"score_order": "mean_speed_then_top_speed"}
    compare = dict(values["compare"]) | {"win_rule": "per_seed_bootstrap"}
    return values | {"organiser": organiser, "score": score, "compare": compare}

"""JSON configuration for the S4 robot training entry point."""

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

from deep.s0.sampler import WorldSamplerConfig
from deep.s1.physics_channels import PhysicsCalibration
from deep.s3.limiter.values_from_data import read_values
from deep.s4.actor import ActorConfig
from deep.s4.actor.schedules import EntropySchedule, SpreadCapSchedule
from deep.s4.arms import S4ArmConfig
from deep.s4.commands.config import CommandConfig
from deep.s4.costs.config import CostConfig
from deep.s4.critic import CriticConfig
from deep.s4.curriculum import CurriculumConfig, load_curriculum
from deep.s4.distill.config import BetaSchedule, DaggerConfig, DaggerGateConfig
from deep.s4.distill.dataset import DAGGER_SAMPLE_CAP
from deep.s4.distill.regime import REGIME_NAMES, RegimeRouterConfig
from deep.s4.env.config import S4EnvConfig, WheelSpeedCapConfig
from deep.s4.env.mjlab_backend import MjlabBackendConfig
from deep.s4.env.robot_environment import RobotEnvironmentConfig
from deep.s4.ppo.config import ActorWarmup, PpoConfig
from deep.s4.references.priors import GAIT_PRIOR_TERM_NAME
from deep.s4.rewards.config import RewardConfig
from deep.s4.rewards.extra import ExtraRewardConfig, load_extra_rewards
from deep.s4.rewards.extra_deepak_mk9 import DEEPAK_MK9_TERM_NAME
from deep.s4.robot_anchor import load_robot_arms
from deep.s4.terms import COST_TERM_NAMES, REWARD_TERM_NAMES
from deep.s4.worlds.sampler import S4WorldConfig


@dataclass(frozen=True, kw_only=True)
class StageConfig:
    """Frozen S2 and S3 exports, and S2 spike values in two-part head order."""

    belief_path: Path | None
    limiter_path: Path | None = None
    spike_values: tuple[float, ...]
    values_path: Path | None = None


@dataclass(frozen=True, kw_only=True)
class ConstraintConfig:
    """Constraint method name, per-cost limits, and method-specific constructor values."""

    method: str
    budgets: dict[str, float]
    parameters: dict


@dataclass(frozen=True, kw_only=True)
class DistillationConfig:
    """Optional privileged teacher PPO or a set of scripted team teachers."""

    dagger: DaggerConfig
    teacher_columns: str | None
    teacher_updates: int | None
    team_teachers: tuple[dict, ...]
    teacher_selection: str | None
    gate: DaggerGateConfig | None = None
    # teacher_selection 'regime': each robot's command and S0 world pick one specialist.
    regime_router: RegimeRouterConfig | None = None
    regime_to_teacher: dict[str, str] | None = None
    # A robot checkpoint (e.g. an earlier DAgger student) whose actor weights, input scale
    # included, start the student; None keeps the fresh actor (6 Dec 2026).
    initial_student_checkpoint: Path | None = None

    def __post_init__(self) -> None:
        """Require a complete configuration for exactly one kind of teacher."""
        if (
            self.gate is not None
            and max(self.gate.min_round_count, self.gate.imitation_plateau_rounds + 1)
            > self.dagger.round_count
        ):
            raise ValueError("DAgger round_count must cover the gate minimum and plateau window")
        privileged = self.teacher_columns in ("critic", "s1_and_truth")
        if privileged:
            if self.teacher_updates is None or self.teacher_updates < 1:
                raise ValueError("privileged distillation requires positive teacher_updates")
            if self.team_teachers or self.teacher_selection is not None:
                raise ValueError("privileged distillation requires empty team teacher settings")
        elif self.team_teachers and self.teacher_columns is None and self.teacher_updates is None:
            if self.teacher_selection not in ("per_episode", "speed_range", "regime"):
                raise ValueError(
                    "team teachers require per_episode, speed_range or regime selection"
                )
            if self.teacher_selection == "regime":
                self._check_regime_mapping()
        else:
            raise ValueError("configure either a privileged teacher or team teachers")

    def _check_regime_mapping(self) -> None:
        """Every regime needs one listed team teacher, and the router settings must be given."""
        if self.regime_router is None or not self.regime_to_teacher:
            raise ValueError("regime selection needs regime_router and regime_to_teacher")
        missing = set(REGIME_NAMES) - set(self.regime_to_teacher)
        unknown = set(self.regime_to_teacher.values()) - {t["name"] for t in self.team_teachers}
        if missing or unknown:
            raise ValueError(
                f"regime_to_teacher: missing {sorted(missing)}, unknown {sorted(unknown)}"
            )


@dataclass(frozen=True, kw_only=True)
class RobotTrainConfig:
    """Complete settings for one independent process. PPO counts are per GPU."""

    seed: int
    device: str
    updates: int
    checkpoint_every: int
    output_dir: Path
    world_pool_size: int
    mirror: bool
    wheel_terrain_height: bool
    robot: S4EnvConfig
    backend: MjlabBackendConfig
    environment: RobotEnvironmentConfig
    world: S4WorldConfig
    commands: CommandConfig
    stages: StageConfig
    rewards: RewardConfig
    costs: CostConfig
    actor: ActorConfig
    critic: CriticConfig
    constraint: ConstraintConfig
    ppo: PpoConfig
    distillation: DistillationConfig | None
    arms: S4ArmConfig = S4ArmConfig()
    extra_rewards: ExtraRewardConfig = ExtraRewardConfig()
    curriculum: CurriculumConfig | None = None
    gait_reference_path: Path | None = None

    def __post_init__(self) -> None:
        """Validate counts, registry coverage and tick timing."""
        if (
            min(
                self.updates,
                self.checkpoint_every,
                self.ppo.env_count,
                self.ppo.steps_per_update,
                self.ppo.epoch_count,
                self.world_pool_size,
            )
            < 1
        ):
            raise ValueError("update, checkpoint, rollout, robot and pool counts must be positive")
        if self.arms.gait_prior is not None and self.gait_reference_path is None:
            raise ValueError("arms.gait_prior requires gait_reference_path")
        expected = set(self.reward_term_names)
        if (
            self.extra_rewards.deepak_mk9
            and not self.extra_rewards.deepak_mk9_combine_weights
            and DEEPAK_MK9_TERM_NAME not in self.ppo.reward_weights
        ):
            expected.remove(DEEPAK_MK9_TERM_NAME)
        if set(self.ppo.reward_weights) != expected:
            raise ValueError("ppo.reward_weights must cover exactly the S4 and extra reward terms")
        if set(self.constraint.budgets) != set(COST_TERM_NAMES):
            raise ValueError("constraint.budgets must cover exactly the S4 cost terms")
        if self.robot.decimation != 40 or self.robot.physics_timestep_s != 0.0005:
            raise ValueError("robot training requires 40 substeps of 0.5 ms")
        if self.costs.tick_period_s != self.robot.policy_period_s:
            raise ValueError("cost tick period must match the robot policy period")

    @property
    def reward_term_names(self) -> tuple[str, ...]:
        """Reward head names in head order: the registry rewards, then extra & prior rewards."""
        prior_names = (GAIT_PRIOR_TERM_NAME,) if self.arms.gait_prior is not None else ()
        return REWARD_TERM_NAMES + self.extra_rewards.ordered_term_names(prior_names)

    @property
    def training_ppo(self) -> PpoConfig:
        """Use the MK9 composite at unit weight unless combined weights are enabled."""
        if not self.extra_rewards.deepak_mk9 or self.extra_rewards.deepak_mk9_combine_weights:
            return self.ppo
        weights = {name: float(name == DEEPAK_MK9_TERM_NAME) for name in self.reward_term_names}
        return replace(self.ppo, reward_weights=weights)


def _distillation(values: dict | None) -> DistillationConfig | None:
    if values is None:
        return None
    dagger = dict(values["dagger"])
    count = dagger.pop("max_sample_count", DAGGER_SAMPLE_CAP)
    if count is None or not 1 <= count <= DAGGER_SAMPLE_CAP:
        raise ValueError(f"DAgger max_sample_count must be in [1, {DAGGER_SAMPLE_CAP}]")
    if not values.get("enabled", True):
        return None
    dagger["beta"] = BetaSchedule(**dagger["beta"])
    settings = {key: value for key, value in values.items() if key != "enabled"}
    gate = settings.get("gate")
    router = settings.get("regime_router")
    return DistillationConfig(
        **(
            settings
            | {
                "dagger": DaggerConfig(**dagger, max_sample_count=count),
                "team_teachers": tuple(values["team_teachers"]),
                "gate": None if gate is None else DaggerGateConfig(**gate),
                "regime_router": None if router is None else RegimeRouterConfig(**router),
            }
        )
    )


def _prepare_optional_sections(values: dict) -> tuple[dict, dict, dict]:
    """Validate fall-height consistency and drop explicit None on defaulted optional fields."""
    robot, costs, commands = dict(values["robot"]), dict(values["costs"]), dict(values["commands"])
    robot_fall_height_m = robot.get("fall_height_m")
    cost_fall_height_m = costs.get("fall_height_m")
    if (
        robot_fall_height_m is not None
        and cost_fall_height_m is not None
        and not math.isclose(
            float(robot_fall_height_m), float(cost_fall_height_m), rel_tol=0.0, abs_tol=1e-9
        )
    ):
        raise ValueError(
            f"robot.fall_height_m ({robot_fall_height_m}) must match "
            f"costs.fall_height_m ({cost_fall_height_m})"
        )
    for section, keys in (
        (robot, ("fall_height_m", "is_leg_floor_terminal")),
        (costs, ("clearance_penalty_weight", "clearance_penalty_scale_m")),
        (commands, ("is_ramp_enabled", "initial_standstill_share", "initial_standstill_s")),
    ):
        for key in keys:
            if section.get(key) is None:
                section.pop(key, None)
    if "initial_standstill_s" in commands:
        commands["initial_standstill_s"] = tuple(commands["initial_standstill_s"])
    return robot, costs, commands


def load_robot_config(
    path: Path, *, values_path: Path | None = None, teachers_path: Path | None = None
) -> RobotTrainConfig:
    """Read JSON. Relative asset and output paths resolve against the config directory."""
    root = path.resolve().parent

    def resolve(value: str) -> Path:
        return root / value

    with path.open(encoding="utf-8") as source:
        values = json.load(source)
    optional = {
        "robot.contact_sensor_max_matches",
        "robot.has_wheel_guards",
        "robot.is_self_contact_terminal",
        "robot.fall_height_m",
        "robot.knee_floor_m",
        "robot.ipsilateral_floor_m",
        "robot.is_leg_floor_terminal",
        "robot.calf_action_min",
        "robot.calf_action_max",
        "robot.contacts_per_robot",
        "robot.constraints_per_robot",
        "robot.wheel_speed_cap",
        "robot.wheel_speed_cap.anneal_start_update",
        "environment.governor_rate_deadband_m_s2",
        "environment.max_abs_term_value",
        "environment.actor_observation_clip",
        "environment.is_s3_off",
        "backend.continuous_obs_delay",
        "backend.imu_tilt_bias_deg",
        "backend.offcenter_push_share",
        "backend.wind_max_m_s",
        "backend.slip_friction_drop_max",
        "backend.per_joint_motor_jitter",
        "backend.thermal_derate_max",
        "commands.is_ramp_enabled",
        "commands.initial_standstill_share",
        "commands.initial_standstill_s",
        "costs.clearance_penalty_weight",
        "costs.clearance_penalty_scale_m",
        "world.base.patch_changes",
        "world.base.guaranteed_axis_shares",
        "world.world_top_speed_m_s",
        "stages.belief_path",
        "stages.limiter_path",
        "stages.values_path",
        "ppo.desired_kl",
        "actor.mean_head_in_action_units",
        "actor.mean_head_init_scale",
        "ppo.reset_action_std",
        "ppo.fit_input_scale_ticks",
        "ppo.fit_input_scale_before_distill",
        "ppo.actor_learning_rate",
        "ppo.critic_learning_rate",
        "ppo.actor_warmup",
        "ppo.kl_early_stop",
        "distillation",
        "distillation.teacher_columns",
        "distillation.teacher_updates",
        "distillation.teacher_selection",
        "distillation.gate",
        "arms",
        "arms.anchor",
        "arms.anchor.advantage_gate",
        "arms.gait_prior",
        "gait_reference_path",
        "extra_rewards",
        "extra_rewards.alive_bonus_per_tick",
        "extra_rewards.skating",
        "extra_rewards.deepak_mk9_combine_weights",
        "extra_rewards.deepak_mk9_high_speed_relax_m_s",
        "extra_rewards.deepak_mk9_only_positive",
        "curriculum",
        "curriculum.max_hard_cap",
        "curriculum.final_band_weights",
        "curriculum.full_pool_share",
        "curriculum.min_episode_length_ticks",
        "curriculum.leg_hit_rate_limit",
        "curriculum.min_achieved_speed_ratio",
        "curriculum.demote_after_failures",
        "distillation.regime_router",
        "distillation.regime_to_teacher",
        "distillation.initial_student_checkpoint",
        "distillation.gate.max_student_falls",
        "distillation.gate.max_student_self_contacts",
    }

    def missing_values(section: dict, prefix: str = "") -> list[str]:
        names = []
        for key, value in section.items():
            name = prefix + key
            if isinstance(value, dict):
                names.extend(missing_values(value, name + "."))
            elif value is None and name not in optional:
                names.append(name)
        return names

    if missing := missing_values(values):
        raise ValueError("fill the required robot config values: " + ", ".join(missing))
    robot, costs, commands = _prepare_optional_sections(values)
    backend, stages = values["backend"], values["stages"]
    if (wheel_speed_cap := robot.get("wheel_speed_cap")) is not None:
        robot["wheel_speed_cap"] = WheelSpeedCapConfig(**wheel_speed_cap)
    world, ppo = values["world"], values["ppo"]
    if (actor_warmup := ppo.get("actor_warmup")) is not None:
        ppo["actor_warmup"] = ActorWarmup(**actor_warmup)
    teachers = values["distillation"]
    stages = dict(stages)
    configured_values_path = stages.get("values_path")
    if values_path is None and configured_values_path is not None:
        values_path = resolve(configured_values_path)
    stages["values_path"] = values_path
    if values_path is not None:
        deadband = read_values(values_path)["governor_rate_deadband_m_s2"]
        if deadband is not None:
            values["environment"]["governor_rate_deadband_m_s2"] = deadband
    if teachers is not None and teachers.get("enabled", True):
        if teachers_path is not None:
            overrides = json.loads(teachers_path.read_text())
            expected = {teacher["name"] for teacher in teachers["team_teachers"]}
            if set(overrides) != expected:
                raise ValueError("teacher manifest keys must match the configured teacher names")
            teacher_root = teachers_path.resolve().parent
            teachers = teachers | {
                "team_teachers": [
                    teacher
                    | {
                        key: str(teacher_root / overrides[teacher["name"]][key])
                        for key in ("policy_path", "deploy_path", "scripts_dir")
                    }
                    for teacher in teachers["team_teachers"]
                ],
            }
        teachers = teachers | {
            "team_teachers": [
                teacher
                | {
                    "policy_path": resolve(teacher["policy_path"]),
                    "deploy_path": resolve(teacher["deploy_path"]),
                    "scripts_dir": resolve(teacher["scripts_dir"]),
                }
                for teacher in teachers["team_teachers"]
            ],
        }
        if teachers.get("initial_student_checkpoint"):
            teachers = teachers | {
                "initial_student_checkpoint": resolve(teachers["initial_student_checkpoint"])
            }
    return RobotTrainConfig(
        **(
            values
            | {
                "output_dir": resolve(values["output_dir"]),
                "robot": S4EnvConfig(
                    **(
                        robot
                        | {
                            "robot_xml_path": resolve(robot["robot_xml_path"]),
                            "default_joint_positions_rad": tuple(
                                robot["default_joint_positions_rad"]
                            ),
                        }
                    )
                ),
                "backend": MjlabBackendConfig(
                    **(
                        backend
                        | {
                            "physics_calibration": PhysicsCalibration(
                                **backend["physics_calibration"]
                            ),
                        }
                    )
                ),
                "environment": RobotEnvironmentConfig(**values["environment"]),
                "world": S4WorldConfig(**(world | {"base": WorldSamplerConfig(**world["base"])})),
                "commands": CommandConfig(**commands),
                "stages": StageConfig(
                    **(
                        stages
                        | {
                            "belief_path": (
                                resolve(stages["belief_path"]) if stages["belief_path"] else None
                            ),
                            "limiter_path": (
                                resolve(stages["limiter_path"])
                                if stages.get("limiter_path")
                                else None
                            ),
                            "spike_values": tuple(stages["spike_values"]),
                        }
                    )
                ),
                "rewards": RewardConfig(**values["rewards"]),
                "costs": CostConfig(**costs),
                "actor": ActorConfig(**values["actor"]),
                "critic": CriticConfig(**values["critic"]),
                "constraint": ConstraintConfig(**values["constraint"]),
                "ppo": PpoConfig(
                    **(
                        ppo
                        | {
                            "entropy": EntropySchedule(**ppo["entropy"]),
                            "spread_caps": SpreadCapSchedule(**ppo["spread_caps"]),
                        }
                    )
                ),
                "distillation": _distillation(teachers),
                "arms": load_robot_arms(values.get("arms")),
                "extra_rewards": load_extra_rewards(values.get("extra_rewards")),
                "curriculum": load_curriculum(values.get("curriculum")),
                "gait_reference_path": (
                    resolve(values["gait_reference_path"])
                    if values.get("gait_reference_path") is not None
                    else None
                ),
            }
        )
    )

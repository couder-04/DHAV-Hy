"""Assemble and run one S4 robot training arm per process."""

import json
import math
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import Tensor, nn

from deep.leg_actuators import DEFAULT_LEG_ACTUATOR_LAW, require_matching_leg_actuator_law
from deep.s2.targets import JOINT_NAMES
from deep.s3.limiter.belief_layout import LimiterBeliefView
from deep.s3.limiter.caps import WHEEL_NO_LOAD_RAD_S, require_matching_wheel_max_speed
from deep.s3.limiter.export import apply_measured_margin, has_torque_speed_cap, load_limiter
from deep.s3.limiter.values_from_data import read_values
from deep.s4.actor.input_scale import fit_input_scale
from deep.s4.arms import ArmInputs, S4ArmConfig, build_arm_parts
from deep.s4.commands.bands import SPEED_BAND_NAMES
from deep.s4.commands.sampler import JoystickCommandSampler
from deep.s4.constraints.base import ConstraintMethod
from deep.s4.constraints.methods import BarrierCatConstraint, CatConstraint
from deep.s4.curriculum import TrainingCurriculum
from deep.s4.distill.dagger import DaggerParts, DaggerTrainer
from deep.s4.distill.gate_checkpoint import run_dagger_gate
from deep.s4.distill.regime import RegimeTeacherRouter
from deep.s4.distill.teacher import (
    PrivilegedTeacherEnvironment,
    TeacherInput,
    privileged_teacher_spec,
    teacher_columns,
)
from deep.s4.distill.team import TeamTeachers
from deep.s4.env.action_bound import mjcf_leg_joint_ranges
from deep.s4.env.mjlab_backend import MjlabBackend
from deep.s4.env.robot_environment import RobotEnvironment, RobotEnvironmentParts
from deep.s4.env.state_builder import S4StateBuilder
from deep.s4.observations.belief import BeliefStage, load_belief_network
from deep.s4.observations.layout import ActorObservationLayout
from deep.s4.ppo.learner import PpoLearner
from deep.s4.ppo.runner import IterationRecord, PpoRunner
from deep.s4.references.joint_reference import GaitReference
from deep.s4.rewards.extra_deepak_mk9 import DeepakMk9Pose
from deep.s4.robot_anchor import RobotAnchor, attach_robot_anchor
from deep.s4.robot_checkpoint import resume_robot_checkpoint
from deep.s4.robot_checkpoint import save_robot_checkpoint as _save
from deep.s4.robot_config import RobotTrainConfig
from deep.s4.robot_learner import _learner, build_constraint, robot_learner_spec
from deep.s4.state import LEG_JOINT_INDICES
from deep.s4.terms import (
    COST_TERM_NAMES,
    TermSpec,
    build_terms,
    extra_reward_terms,
    with_extra_reward_terms,
)
from deep.s4.wiring import RobotLearnerSpec
from deep.s4.worlds.planner import FeasibleEpisodePlanner
from deep.s4.worlds.sampler import S4WorldSampler


class ZeroBelief(nn.Module):
    """Test-only streaming stand-in mapping (robots, S1 channels) to zero belief."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.size = size

    def reset_envs(self, env_mask: Tensor) -> None:
        """Accept the (robots,) reset mask."""

    def forward(self, channels: Tensor) -> Tensor:
        """Return (robots, belief width) on the input device."""
        return channels.new_zeros((channels.shape[0], self.size))


def _build_gait_prior(
    config: RobotTrainConfig,
) -> tuple[tuple[TermSpec, ...], Callable[[float], None] | None]:
    if config.arms.gait_prior is None:
        return (), None
    assert config.gait_reference_path is not None
    extracted = json.loads(config.gait_reference_path.read_text(encoding="utf-8"))
    parts = build_arm_parts(
        S4ArmConfig(gait_prior=config.arms.gait_prior),
        ArmInputs(actor_latent_width=1, gait_reference=GaitReference(extracted)),
    )
    return parts.extra_reward_terms, parts.schedule_hooks[0]


def _deepak_mk9_pose(config: RobotTrainConfig) -> DeepakMk9Pose:
    ranges_rad = mjcf_leg_joint_ranges(config.robot.robot_xml_path)
    limits_rad = torch.tensor(
        [ranges_rad[JOINT_NAMES[index]] for index in LEG_JOINT_INDICES], device=config.device
    )
    lower_rad, upper_rad = limits_rad.unbind(dim=1)
    margin_rad = 0.05 * (upper_rad - lower_rad)
    default_rad = torch.tensor(
        [config.robot.default_joint_positions_rad[index] for index in LEG_JOINT_INDICES],
        device=config.device,
    )
    return DeepakMk9Pose(default_rad, lower_rad + margin_rad, upper_rad - margin_rad)


def _environment(
    config: RobotTrainConfig,
    constraint: ConstraintMethod,
    zero_belief: bool,
    gait_prior_terms: tuple[TermSpec, ...] = (),
) -> RobotEnvironment:
    count, device = config.ppo.env_count, config.device
    layout = ActorObservationLayout()
    if zero_belief:
        network = ZeroBelief(layout.belief_size)
    else:
        if config.stages.belief_path is None:
            raise ValueError("stages.belief_path is required outside --zero-belief tests")
        network = load_belief_network(config.stages.belief_path)
        if not hasattr(network, "reset_envs"):
            raise ValueError("S2 export must expose reset_envs(mask)")
    if config.environment.is_s3_off:
        limiter: nn.Module | None = None
        belief_view: nn.Module | None = None
    else:
        if config.stages.limiter_path is None:
            raise ValueError("stages.limiter_path is required when environment.is_s3_off is False")
        limiter = load_limiter(config.stages.limiter_path).to(device).eval()
        require_matching_leg_actuator_law(
            getattr(limiter, "leg_actuator_law", DEFAULT_LEG_ACTUATOR_LAW),
            config.robot.leg_actuator_law,
            str(config.stages.limiter_path),
        )
        cap = config.robot.wheel_speed_cap
        require_matching_wheel_max_speed(
            getattr(limiter, "wheel_max_speed_rad_s", WHEEL_NO_LOAD_RAD_S),
            WHEEL_NO_LOAD_RAD_S if cap is None else cap.range_rad_s[0],
            str(config.stages.limiter_path),
        )
        # A limiter built with the A6 torque-speed cap switched off has no margin to tune.
        if config.stages.values_path is not None and has_torque_speed_cap(limiter):
            apply_measured_margin(
                limiter, read_values(config.stages.values_path)["torque_headroom_margin"]
            )
        if limiter.last_risk_upper.shape != (count,):
            raise ValueError("S3 export batch size must match ppo.env_count")
        belief_view = LimiterBeliefView(torch.tensor(config.stages.spike_values)).to(device)
    planner = FeasibleEpisodePlanner(
        S4WorldSampler(config.world),
        config.world_pool_size,
        config.seed,
        device,
    )
    deepak_mk9 = config.extra_rewards.deepak_mk9
    backend = MjlabBackend(
        config.robot,
        config.backend.with_terrain(planner.terrain),
        count,
        device,
        config.seed,
        **({"deepak_mk9": True} if deepak_mk9 else {}),
    )
    planner.robot_mass_kg = backend.robot_mass_kg
    policy_period_s = getattr(backend, "policy_period_s", config.robot.policy_period_s)
    planner.terrain = None  # The backend has uploaded the collision pool.
    parts = RobotEnvironmentParts(
        backend=backend,
        planner=planner,
        command_sampler=JoystickCommandSampler(config.commands, seed=config.seed, device=device),
        belief_stage=BeliefStage(network, layout.belief_size).to(device),
        belief_view=belief_view,
        limiter=limiter,
        terms=with_extra_reward_terms(
            build_terms(config.rewards, config.costs),
            extra_reward_terms(
                config.extra_rewards,
                gait_prior_terms,
                deepak_pose=_deepak_mk9_pose(config) if deepak_mk9 else None,
            ),
        ),
        builder=S4StateBuilder(
            count,
            policy_period_s,
            config.costs.torque_overload_fraction,
            device=device,
            deepak_mk9=deepak_mk9,
        ),
        layout=layout,
        policy_period_s=policy_period_s,
        wheel_terrain_height=backend.wheel_terrain_height if config.wheel_terrain_height else None,
        device=device,
        fixed_batch=True,
        constraint=(
            constraint if isinstance(constraint, (CatConstraint, BarrierCatConstraint)) else None
        ),
        seed=config.seed,
    )
    return RobotEnvironment(parts, config.environment)


def _curriculum_slice_metrics(raw: dict | None, robot_steps: int) -> dict | None:
    if not isinstance(raw, dict):
        return None
    curr_ticks, falls, hits, *rates = raw["metrics"]
    if curr_ticks <= 0:
        return None
    costs = rates[: len(COST_TERM_NAMES)]
    bands = rates[len(COST_TERM_NAMES) :]
    band_count = len(SPEED_BAND_NAMES)
    return {
        "share": curr_ticks / robot_steps,
        "fall_rate": falls / curr_ticks,
        "self_contact_rate": hits / curr_ticks,
        "cost_rates": dict(
            zip(COST_TERM_NAMES, (rate / curr_ticks for rate in costs), strict=False)
        ),
        "speed_tracking_mae_m_s": {
            name: error / count if count else None
            for name, count, error in zip(
                SPEED_BAND_NAMES, bands[:band_count], bands[band_count:], strict=False
            )
        },
        "mean_episode_length_ticks": raw.get("mean_episode_length_ticks"),
        **raw.get("speed", {}),
    }


def _metrics(record: IterationRecord, config: RobotTrainConfig) -> dict:
    robot_steps = config.ppo.env_count * config.ppo.steps_per_update
    falls, hits, *rates = record.environment_metrics
    costs = rates[: len(COST_TERM_NAMES)]
    bands = rates[len(COST_TERM_NAMES) :]
    band_count = len(SPEED_BAND_NAMES)
    diagnostics = dict(record.diagnostics)
    curriculum_slice = _curriculum_slice_metrics(
        diagnostics.pop("_curriculum_raw", None), robot_steps
    )
    metrics = {
        "update": record.iteration_index + 1,
        "losses": record.losses,
        **diagnostics,
        "term_means": dict(
            zip(config.reward_term_names + COST_TERM_NAMES, record.mean_term_values, strict=False)
        ),
        "cost_rates": dict(
            zip(COST_TERM_NAMES, (rate / robot_steps for rate in costs), strict=False)
        ),
        "fall_rate": falls / robot_steps,
        "self_contact_rate": hits / robot_steps,
        "speed_tracking_mae_m_s": {
            name: error / count if count else None
            for name, count, error in zip(
                SPEED_BAND_NAMES, bands[:band_count], bands[band_count:], strict=False
            )
        },
        "updates_per_s": 1 / record.elapsed_s,
        "robot_steps_per_s": robot_steps / record.elapsed_s,
    }
    if curriculum_slice is not None:
        metrics["curriculum_slice"] = curriculum_slice
    return metrics


def _distill(
    config: RobotTrainConfig,
    environment: RobotEnvironment,
    spec: RobotLearnerSpec,
    learner: PpoLearner,
) -> None:
    cfg = config.distillation
    assert cfg is not None
    if cfg.teacher_columns is not None:
        columns = teacher_columns(
            TeacherInput(columns=cfg.teacher_columns),
            environment.parts.layout,
            spec.critic_observation_size,
        )
        teacher_env = PrivilegedTeacherEnvironment(environment, columns, device=config.device)
        teacher_spec = privileged_teacher_spec(spec, len(columns))
        teacher_ppo = replace(
            config.ppo,
            actor_learning_rate=None,
            critic_learning_rate=None,
            actor_warmup=None,
            kl_adaptation="minibatch",
            kl_early_stop=None,
        )
        teacher_learner = _learner(
            replace(config, ppo=teacher_ppo),
            teacher_spec,
            build_constraint(config.constraint, config.device),
            columns,
        )
        teacher_runner = PpoRunner(teacher_env, teacher_learner)
        for index in range(cfg.teacher_updates):
            (record,) = teacher_runner.train(1, start=index, total=cfg.teacher_updates)
            _log(config, {"phase": "teacher_ppo", **_metrics(record, config)})
        teacher = teacher_learner.parts.actor
        _save(
            config.output_dir / "teacher.pt",
            teacher_learner,
            cfg.teacher_updates,
            leg_actuator_law=config.robot.leg_actuator_law,
        )
    else:
        columns = ()
        teacher = TeamTeachers(
            cfg.team_teachers,
            cfg.teacher_selection,
            environment,
            config.robot,
            learner.parts.actor.action_bounds,
            config.seed,
            labelled_robot_count=cfg.dagger.labelled_robot_count,
            regime_router=(
                None if cfg.regime_router is None else RegimeTeacherRouter(cfg.regime_router)
            ),
            regime_to_teacher=cfg.regime_to_teacher,
        )
    dagger = DaggerTrainer(
        environment,
        DaggerParts(teacher, columns, learner.parts.actor),
        cfg.dagger,
        seed=config.seed,
    )
    if cfg.gate is None:
        for record in dagger.train_rounds():
            _log(config, {"phase": "dagger", **asdict(record)})
    else:
        run_dagger_gate(
            config, environment, learner, dagger, log=lambda values: _log(config, values)
        )


def _finite_or_none(value: object) -> object:
    """Return the value with every non-finite float replaced by None (JSON null)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_or_none(item) for item in value]
    return value


def _log(config: RobotTrainConfig, values: dict) -> None:
    # A rare non-finite metric (e.g. a KL percentile from a skipped minibatch) is written as
    # null instead of ending a multi-hour run; strict JSON still rejects everything else.
    line = json.dumps(_finite_or_none(values), allow_nan=False)
    with (config.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as output:
        output.write(line + "\n")
    print(line, flush=True)


def _fit_actor_input_scale(config: RobotTrainConfig, environment, learner) -> None:  # noqa: ANN001
    """Fit and apply the actor input scale, restart Adam moments, and record the factors."""
    actor = learner.parts.actor
    scale = fit_input_scale(environment, actor, config.ppo.fit_input_scale_ticks)
    # The first layer's weights were rescaled, so their stored Adam moments no longer match.
    learner.optimizer.state.clear()
    record = {
        "ticks": config.ppo.fit_input_scale_ticks,
        "scaled_inputs": {str(i): float(f) for i, f in enumerate(scale.tolist()) if f < 1.0},
        "input_scale": actor.input_scale.detach().cpu().tolist(),
    }
    (config.output_dir / "actor_input_scale.json").write_text(json.dumps(record, indent=1))


def _load_initial_student(config: RobotTrainConfig, learner: PpoLearner) -> bool:
    """Start the DAgger student from a saved actor; return True when one was loaded.

    Only the actor (weights and its input-scale buffer) is taken: the critic, optimizer and
    update counter start fresh, as for any distillation. The actor does not depend on the leg
    torque law, so a checkpoint trained under another law is accepted and the change is logged.
    """
    distillation = config.distillation
    path = None if distillation is None else distillation.initial_student_checkpoint
    if path is None:
        return False
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    learner.parts.actor.load_state_dict(checkpoint["actor"])
    record = {
        "phase": "initial_student",
        "checkpoint": str(path),
        "checkpoint_leg_actuator_law": checkpoint.get("leg_actuator_law"),
        "leg_actuator_law": config.robot.leg_actuator_law,
    }
    _log(config, record)
    return True


def run_robot(
    config: RobotTrainConfig,
    *,
    steps: int | None,
    resume: Path | None,
    zero_belief: bool,
) -> None:
    """Run up to steps PPO updates (all configured updates when omitted)."""
    if steps is not None and steps < 1:
        raise ValueError("--steps must be positive")
    did_distill = resume is None and config.distillation is not None
    uses_gate = (
        did_distill and config.distillation is not None and config.distillation.gate is not None
    )
    if uses_gate and config.output_dir.exists() and any(config.output_dir.iterdir()):
        raise FileExistsError(f"{config.output_dir} must be fresh for gated distillation")
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    if device.type == "cuda":
        # CUDA graphs (Warp's constants graph, the captured policy tick) cannot be captured on the
        # legacy default stream ("Warp error: unknown stream", PARAM A100, 2 Dec): run on our own.
        torch.cuda.set_stream(torch.cuda.Stream(device=device))
    gait_prior_terms, gait_prior_hook = _build_gait_prior(config)
    constraint = build_constraint(config.constraint, config.device)
    environment = _environment(config, constraint, zero_belief, gait_prior_terms)
    spec = robot_learner_spec(config, environment.actor_observation_size)
    learner = _learner(config, spec, constraint)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    law = config.robot.leg_actuator_law
    start, anchor_checkpoint = (
        resume_robot_checkpoint(
            resume, learner, leg_actuator_law=law, reward_count=len(config.reward_term_names)
        )
        if resume is not None
        else (0, None)
    )
    has_initial_student = did_distill and _load_initial_student(config, learner)
    fit_before_distill = (
        did_distill
        and not has_initial_student
        and config.ppo.fit_input_scale_ticks is not None
        and config.ppo.fit_input_scale_before_distill
    )
    if fit_before_distill:
        _fit_actor_input_scale(config, environment, learner)
    if did_distill:
        _distill(config, environment, spec, learner)
        if uses_gate:
            return
    reset_action_std = config.ppo.reset_action_std
    if reset_action_std is not None and (resume is not None or did_distill):
        actor = learner.parts.actor
        actor.set_spread_caps(*config.ppo.spread_caps.caps_at(start / max(config.updates - 1, 1)))
        actor.reset_action_std(reset_action_std)
    # A loaded student keeps the input scale it was trained with (fit once, before distillation).
    has_fitted_scale = fit_before_distill or has_initial_student
    if config.ppo.fit_input_scale_ticks is not None and not has_fitted_scale:
        _fit_actor_input_scale(config, environment, learner)
    anchor = attach_robot_anchor(config.arms, learner, start, config.updates, anchor_checkpoint)
    if did_distill:
        _save(config.output_dir / "latest.pt", learner, 0, leg_actuator_law=law, anchor=anchor)
    curriculum = _attach_curriculum(config, environment, resume)
    runner, schedule_start = _student_runner(config, environment, learner, start)
    if runner.critic_observations.shape[1] != spec.critic_observation_size:
        raise ValueError("robot critic observation width does not match its specification")
    stop = config.updates if steps is None else min(config.updates, start + steps)
    if gait_prior_hook is not None:
        gait_prior_hook(start / max(config.updates - 1, 1))
    _train_student(
        config, runner, range(start, stop), schedule_start, (anchor, curriculum, gait_prior_hook)
    )


def _attach_curriculum(
    config: RobotTrainConfig, environment: RobotEnvironment, resume: Path | None
) -> TrainingCurriculum | None:
    """Build the optional curriculum, continue a resumed level and apply it to the env."""
    if config.curriculum is None:
        return None
    curriculum = TrainingCurriculum(
        config.curriculum,
        config.environment.region_top_m_s,
        environment.parts.planner.pool_max_hard,
    )
    if resume is not None:
        curriculum.restore(
            torch.load(resume, map_location="cpu", weights_only=True).get("curriculum")
        )
    curriculum.apply(environment)
    return curriculum


def _student_runner(
    config: RobotTrainConfig, environment: RobotEnvironment, learner: PpoLearner, start: int
) -> tuple[PpoRunner, int]:
    schedule_hooks = ()
    schedule_start = 0
    if config.robot.wheel_speed_cap is not None:
        backend = environment.parts.backend
        assert isinstance(backend, MjlabBackend) and backend.wheel_speed_caps is not None
        caps = backend.wheel_speed_caps
        schedule_hooks = (caps.schedule,)
        origin = config.robot.wheel_speed_cap.anneal_start_update
        schedule_start = start if origin is None else origin
        if schedule_start > start:
            raise ValueError("wheel cap anneal_start_update must be at or before the resume update")
        caps.schedule((start - schedule_start) / max(config.updates - schedule_start - 1, 1))
    return PpoRunner(environment, learner, schedule_hooks=schedule_hooks), schedule_start


def _train_student(
    config: RobotTrainConfig,
    runner: PpoRunner,
    updates: range,
    schedule_start: int,
    guides: tuple[RobotAnchor | None, TrainingCurriculum | None, Callable[[float], None] | None],
) -> None:
    law = config.robot.leg_actuator_law
    anchor, curriculum, gait_prior_hook = guides
    for index in updates:
        if anchor is not None:
            anchor.schedule(index, config.updates)
        if gait_prior_hook is not None:
            gait_prior_hook(index / max(config.updates - 1, 1))
        (record,) = runner.train(
            1, start=index, total=config.updates, schedule_start=schedule_start
        )
        if anchor is not None:
            anchor.log_update(record)
        metrics = _metrics(record, config)
        completed = index + 1
        if curriculum is not None:
            curriculum.observe(completed, metrics)
            curriculum.apply(runner.environment)
            metrics.update(curriculum.log_values())
        _log(config, {"phase": "ppo", **metrics})
        if completed % config.checkpoint_every == 0:
            _save(
                config.output_dir / f"update-{completed:06d}.pt",
                runner.learner,
                completed,
                leg_actuator_law=law,
                anchor=anchor,
                curriculum_state=None if curriculum is None else curriculum.checkpoint(),
            )
        if completed % config.checkpoint_every == 0 or completed == updates.stop:
            _save(
                config.output_dir / "latest.pt",
                runner.learner,
                completed,
                leg_actuator_law=law,
                anchor=anchor,
                curriculum_state=None if curriculum is None else curriculum.checkpoint(),
            )

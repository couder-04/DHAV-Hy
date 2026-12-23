"""MUJICA multi-skill conditioned equivariant DAgger trainer and single-file exporter.

Trains one skill-conditioned actor + tiny proprioceptive skill selector using L/R mirror
augmentation, equivariance regularization, and disturbance-safe gating across five
specialists, supporting both:
  - ``s2free_h6``: S2-free stacked 6-frame equivariant policy (~0.18 ms CPU).
  - ``s2sym``: Symmetrized-S2 (``SymmetrizedBelief``) conditioned policy (~0.55 ms CPU).
"""

import argparse
import json
import math
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s1.frame_layout import FRAME_SIZE
from deep.s3.harness.run_options import OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
from deep.s4.commands.sampler import JoystickCommandSampler
from deep.s4.critic.network import build_mlp
from deep.s4.distill.regime import RegimeRouterConfig, RegimeTeacherRouter
from deep.s4.distill.team import TeamTeachers
from deep.s4.env.config import (
    HIP_ACTION_SCALE_RAD,
    THIGH_CALF_ACTION_SCALE_RAD,
    WHEEL_ACTION_SCALE_RAD_S,
)
from deep.s4.env.mjlab_backend import MjlabBackend
from deep.s4.env.robot_environment import RobotEnvironment, RobotEnvironmentParts
from deep.s4.env.state_builder import S4StateBuilder
from deep.s4.export.checks import (
    assert_scripted_equals_eager,
    measure_latency_ms,
    observation_sequence,
)
from deep.s4.export.deploy import (
    DeclaredCommands,
    DeployHistory,
    build_deploy,
    read_yaml,
    write_yaml,
)
from deep.s4.export.guards import (
    DEFAULT_JOINT_POSITIONS_RAD,
    RuntimeGuards,
    planar_fk_clearance_loss,
)
from deep.s4.export.pipeline import (
    FRAME_TERM_WIDTHS,
    STEP_MAJOR_LAYOUT,
    TERM_MAJOR_LAYOUT,
    history_frames,
)
from deep.s4.mirror_table import action_entries, belief_entries, build_table, frame_entries
from deep.s4.observations.belief import BeliefStage
from deep.s4.observations.layout import ActorObservationLayout
from deep.s4.observations.symmetrized_belief import SymmetrizedBelief
from deep.s4.robot_config import RobotTrainConfig, load_robot_config
from deep.s4.robot_train import ZeroBelief
from deep.s4.terms import build_terms, extra_reward_terms, with_extra_reward_terms
from deep.s4.wiring import robot_action_layout
from deep.s4.worlds.planner import FeasibleEpisodePlanner
from deep.s4.worlds.sampler import S4WorldSampler

MujicaMode = Literal["s2free_h6", "s2sym"]
SKILL_COUNT = 5
HISTORY_TICKS = 6


class _EmptyBelief(nn.Module):
    """No-op S2 stand-in so MujicaPolicy avoids Optional[Module] in TorchScript."""

    @torch.jit.export
    def reset(self) -> None:
        return None

    def forward(self, channels: Tensor) -> Tensor:
        return channels.new_zeros((channels.shape[0], 0))


def _mirror_obs_table(mode: MujicaMode) -> tuple[list[int], list[float]]:
    frame_table = build_table(frame_entries())
    if mode == "s2free_h6":
        perm = [p + FRAME_SIZE * k for k in range(HISTORY_TICKS) for p in frame_table.permutation]
        signs = list(frame_table.signs) * HISTORY_TICKS
        return perm, signs
    belief_table = build_table(belief_entries())
    perm = list(frame_table.permutation) + [p + FRAME_SIZE for p in belief_table.permutation]
    signs = list(frame_table.signs) + list(belief_table.signs)
    return perm, signs


class SkillSelector(nn.Module):
    """Lightweight proprioceptive skill classifier outputting (batch, 5) logits."""

    def __init__(self, input_dim: int, skill_count: int = SKILL_COUNT) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
            nn.Linear(64, skill_count),
        )

    def forward(self, base_obs: Tensor) -> Tensor:
        """Return skill logits, float32 ``(batch, 5)``."""
        return self.net(base_obs)


class MujicaActor(nn.Module):
    """Single deterministic skill-conditioned ELU MLP actor bounded by ``[-B, B]``."""

    action_bounds: Tensor

    def __init__(
        self,
        base_dim: int,
        hidden_sizes: tuple[int, ...],
        action_bounds: Tensor,
        skill_count: int = SKILL_COUNT,
    ) -> None:
        super().__init__()
        self.trunk = build_mlp(base_dim + skill_count, hidden_sizes)
        self.mean_head = nn.Linear(hidden_sizes[-1], int(action_bounds.numel()))
        self.register_buffer("action_bounds", action_bounds.detach().clone().float())

    def forward(self, obs_with_skill: Tensor) -> Tensor:
        """Return bounded deterministic actions ``B * tanh(mean)``."""
        return self.action_bounds * torch.tanh(self.mean_head(self.trunk(obs_with_skill)))


class MujicaPolicy(nn.Module):
    """Single TorchScript export combining optional RuntimeGuards + SkillSelector + Actor."""

    has_run: Tensor
    previous_frame: Tensor
    term_widths: list[int]

    def __init__(  # noqa: PLR0913
        self,
        selector: SkillSelector,
        actor: MujicaActor,
        *,
        mode: MujicaMode,
        belief_sym: SymmetrizedBelief | None = None,
        guards: RuntimeGuards | None = None,
        history_ticks: int = HISTORY_TICKS,
        history_layout: str = TERM_MAJOR_LAYOUT,
        is_reset_on_backfilled_history: bool = True,
        is_reset_on_first_call: bool = True,
    ) -> None:
        super().__init__()
        if history_layout not in (TERM_MAJOR_LAYOUT, STEP_MAJOR_LAYOUT):
            raise ValueError(f"unknown history layout {history_layout!r}")
        if mode == "s2sym" and belief_sym is None:
            raise ValueError("s2sym mode requires belief_sym")
        self.selector = selector.eval()
        self.actor = actor.eval()
        self.use_s2 = mode == "s2sym"
        self.belief_sym: nn.Module = _EmptyBelief() if belief_sym is None else belief_sym
        self.guards = (
            RuntimeGuards(
                history_ticks,
                enable_imu_cal=False,
                enable_command_slew=False,
                enable_yaw_keeper=False,
                enable_fk_barrier=False,
            )
            if guards is None
            else guards
        )
        self.history_ticks = int(history_ticks)
        self.is_term_major = history_layout == TERM_MAJOR_LAYOUT
        self.is_reset_on_backfilled_history = bool(is_reset_on_backfilled_history)
        self.is_reset_on_first_call = bool(is_reset_on_first_call)
        self.term_widths = list(FRAME_TERM_WIDTHS)
        self.register_buffer("has_run", torch.zeros((), dtype=torch.bool))
        self.register_buffer("previous_frame", torch.zeros((1, FRAME_SIZE), dtype=torch.float32))

    @torch.jit.export
    def reset(self) -> None:
        """Reset runtime guards and optional symmetrized S2 belief state."""
        self.guards.reset()
        self.belief_sym.reset()

    def forward(self, observation: Tensor) -> Tensor:
        """Map evaluator ``(batch, H*60)`` history to ``(batch, 16)`` actions."""
        frames = history_frames(
            observation, self.history_ticks, self.is_term_major, self.term_widths
        )
        first_call = not bool(self.has_run)
        newest_frame = frames[:, -1]
        is_backfilled = (
            self.is_reset_on_backfilled_history
            and (first_call or not torch.equal(newest_frame, self.previous_frame))
            and bool((frames == frames[:, :1]).all())
        )
        if (self.is_reset_on_first_call and first_call) or is_backfilled:
            self.reset()
        if self.is_reset_on_backfilled_history:
            self.previous_frame.copy_(newest_frame.detach())
        self.has_run.fill_(True)

        frames_c = self.guards.condition_frames(frames)
        if self.use_s2:
            belief = self.belief_sym(frames_c[:, -1])
            base_obs = torch.cat((frames_c[:, -1], belief), dim=1)
        else:
            base_obs = frames_c.reshape(frames_c.shape[0], -1)
        skill_weights = torch.softmax(self.selector(base_obs), dim=-1)
        actions = self.actor(torch.cat((base_obs, skill_weights), dim=1))
        actions = self.guards.filter_actions(actions)
        return self.guards.apply_hill_hold(frames, actions)


@dataclass
class _ReplayBuffer:
    obs: list[Tensor]
    act: list[Tensor]
    skill: list[Tensor]
    weight: list[Tensor]
    max_samples: int
    total_samples: int = 0

    def add(self, obs: Tensor, act: Tensor, skill: Tensor, weight: Tensor) -> None:
        self.obs.append(obs.cpu())
        self.act.append(act.cpu())
        self.skill.append(skill.cpu())
        self.weight.append(weight.cpu())
        self.total_samples += int(obs.shape[0])
        while self.total_samples > self.max_samples and self.obs:
            removed = self.obs.pop(0)
            self.act.pop(0)
            self.skill.pop(0)
            self.weight.pop(0)
            self.total_samples -= int(removed.shape[0])

    def packed(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return (
            torch.cat(self.obs, dim=0),
            torch.cat(self.act, dim=0),
            torch.cat(self.skill, dim=0),
            torch.cat(self.weight, dim=0),
        )


def _build_env(config: RobotTrainConfig, belief_network: nn.Module, count: int) -> RobotEnvironment:
    layout = ActorObservationLayout()
    planner = FeasibleEpisodePlanner(
        S4WorldSampler(config.world), config.world_pool_size, config.seed, config.device
    )
    backend = MjlabBackend(
        config.robot,
        config.backend.with_terrain(planner.terrain),
        count,
        config.device,
        config.seed,
    )
    planner.robot_mass_kg = backend.robot_mass_kg
    policy_period_s = getattr(backend, "policy_period_s", config.robot.policy_period_s)
    planner.terrain = None

    parts = RobotEnvironmentParts(
        backend=backend,
        planner=planner,
        command_sampler=JoystickCommandSampler(
            config.commands, seed=config.seed, device=config.device
        ),
        belief_stage=BeliefStage(belief_network, layout.belief_size).to(config.device),
        belief_view=None,
        limiter=None,
        terms=with_extra_reward_terms(
            build_terms(config.rewards, config.costs), extra_reward_terms(config.extra_rewards)
        ),
        builder=S4StateBuilder(
            count, policy_period_s, config.costs.torque_overload_fraction, device=config.device
        ),
        layout=layout,
        policy_period_s=policy_period_s,
        wheel_terrain_height=backend.wheel_terrain_height if config.wheel_terrain_height else None,
        device=config.device,
        fixed_batch=True,
        constraint=None,
        seed=config.seed,
    )
    return RobotEnvironment(parts, config.environment)


def _collect_labels_and_skills(
    team_teachers: TeamTeachers,
    actor_obs: Tensor,
    low_robust_idx: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Query all 5 teachers and apply disturbance gating."""
    env = team_teachers.environment
    count = len(team_teachers.rows)
    backend, starts = env.parts.backend, env.last_reset_mask[:count]
    frame = actor_obs[:count, :FRAME_SIZE]
    speed = backend.reading.joint_velocities_rad_s[:count]
    team_teachers._select(frame, starts, backend.worlds[:count])
    for index, teacher in enumerate(team_teachers.teachers):
        teacher.submit(
            frame,
            speed,
            team_teachers.previous_speed,
            backend.last_actions[:count],
            backend.worlds[:count],
            starts,
            team_teachers._active(index),
        )
    all_labels = torch.stack([teacher.collect() for teacher in team_teachers.teachers], dim=1)
    team_teachers.previous_speed.copy_(speed)

    is_disturbed = (frame[:, 7].abs() > 0.16) | ((frame[:, 3] * 4.0).abs() > 0.80)
    skill_idx = torch.where(is_disturbed, low_robust_idx, team_teachers.selected)
    actions = all_labels[team_teachers.rows, skill_idx].clamp(
        -team_teachers.bounds, team_teachers.bounds
    )
    weights = 1.0 + 1.5 * is_disturbed.float()
    return actions, skill_idx, weights


def export_mujica_variant(  # noqa: PLR0913
    selector: SkillSelector,
    actor: MujicaActor,
    *,
    mode: MujicaMode,
    belief_path: Path | None,
    template_deploy_path: Path,
    out_dir: Path,
    enable_guards: bool,
    enable_hill_hold: bool = False,
    calf_action_min: float = 0.0,
    calf_action_max: float = 0.0,
    fk_min_ipsi_m: float = 0.190,
    gx_mute: float = 0.30,
    gy_mute: float = 0.22,
) -> dict:
    """Export one TorchScript ``final.pt`` + official ``deploy.yaml`` + latency report."""
    sel_cpu = deepcopy(selector).cpu().eval()
    act_cpu = deepcopy(actor).cpu().eval()
    belief_sym = (
        SymmetrizedBelief.from_path(belief_path) if mode == "s2sym" and belief_path else None
    )
    guards = RuntimeGuards(
        HISTORY_TICKS,
        enable_imu_cal=enable_guards,
        enable_command_slew=False,
        enable_yaw_keeper=enable_guards,
        enable_fk_barrier=enable_guards,
        enable_hill_hold=bool(enable_hill_hold and enable_guards),
        fk_min_ipsi_m=fk_min_ipsi_m,
        gx_mute=gx_mute,
        gy_mute=gy_mute,
        calf_action_min=calf_action_min if enable_guards else 0.0,
        calf_action_max=calf_action_max if enable_guards else 0.0,
    )
    policy = MujicaPolicy(
        sel_cpu,
        act_cpu,
        mode=mode,
        belief_sym=belief_sym,
        guards=guards,
        history_ticks=HISTORY_TICKS,
    ).eval()
    policy.reset()
    policy.has_run.fill_(False)

    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / "final.pt"
    scripted = torch.jit.script(policy)
    scripted.save(str(pt_path))
    loaded = torch.jit.load(str(pt_path), map_location="cpu").eval()
    observations = observation_sequence(60, HISTORY_TICKS * FRAME_SIZE, seed=0)
    max_gap = assert_scripted_equals_eager(policy, loaded, observations)
    latency = measure_latency_ms(loaded, observations[0], 1000)

    template = read_yaml(template_deploy_path)
    deploy = build_deploy(
        template,
        DeployHistory(
            history_ticks=HISTORY_TICKS,
            history_layout=TERM_MAJOR_LAYOUT,
            is_backfilled=True,
        ),
        DeclaredCommands(
            lin_vel_x=(-2.0, 11.0),
            lin_vel_y=(-1.5, 1.5),
            ang_vel_z=(-2.0, 2.0),
            vx_max_m_s=11.0,
        ),
        enforce_wheel_deploy_contract=True,
        wheel_target_clip_rad_s=OFFICIAL_WHEEL_TARGET_CLIP_RAD_S,
    )
    write_yaml(deploy, out_dir / "deploy.yaml")
    report = {
        "mode": mode,
        "enable_guards": enable_guards,
        "actor_params": sum(p.numel() for p in act_cpu.parameters()),
        "selector_params": sum(p.numel() for p in sel_cpu.parameters()),
        "max_abs_gap_loaded_vs_eager": max_gap,
        "latency": latency,
    }
    (out_dir / "export_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(
        f"EXPORT [{mode} guards={enable_guards}] actor={report['actor_params']:,} "
        f"sel={report['selector_params']:,} med={latency['median_ms']:.3f}ms "
        f"p99={latency['p99_ms']:.3f}ms gap={max_gap:.2e}",
        flush=True,
    )
    return report


def train_mujica(  # noqa: PLR0912, PLR0913, PLR0915, PLR0917
    config_path: Path,
    teachers_path: Path,
    robot_xml: Path,
    belief_path: Path,
    s3_values_path: Path,
    template_deploy_path: Path,
    output_dir: Path,
    *,
    mode: MujicaMode,
    round_count: int = 8,
    ticks_per_round: int = 300,
    epochs_per_round: int = 12,
    minibatch_size: int = 4096,
    resume_ckpt: Path | None = None,
    fk_loss_weight: float | None = None,
    sym_weight: float | None = None,
    low_max_vx: float | None = None,
    sprint_min_vx: float | None = None,
    calf_action_min: float = 0.0,
    calf_action_max: float = 0.0,
    enable_hill_hold: bool = False,
    fk_min_ipsi_m: float = 0.190,
    gx_mute: float = 0.30,
    gy_mute: float = 0.22,
) -> None:
    """Run MUJICA multi-skill conditioned equivariant DAgger and export raw+guarded policies."""
    is_resumed = resume_ckpt is not None
    fk_w = (2.0 if is_resumed else 0.0) if fk_loss_weight is None else float(fk_loss_weight)
    sym_w = (0.12 if is_resumed else 0.06) if sym_weight is None else float(sym_weight)
    low_vx = (1.8 if is_resumed else 2.2) if low_max_vx is None else float(low_max_vx)
    sprint_vx = (6.0 if is_resumed else 5.5) if sprint_min_vx is None else float(sprint_min_vx)
    raw_cfg = load_robot_config(config_path, values_path=s3_values_path)
    cfg_dict = json.loads(config_path.read_text(encoding="utf-8"))
    del cfg_dict
    robot_cfg = type(raw_cfg.robot)(**{**raw_cfg.robot.__dict__, "robot_xml_path": robot_xml})
    cfg = RobotTrainConfig(
        **{
            **raw_cfg.__dict__,
            "robot": robot_cfg,
            "output_dir": output_dir,
        }
    )
    if mode == "s2sym" and (
        not cfg.backend.belief_include_commands or cfg.backend.belief_include_physics
    ):
        raise ValueError(
            "s2sym expects belief_include_commands=True and belief_include_physics=False"
        )

    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.set_stream(torch.cuda.Stream(device=device))

    teacher_specs = json.loads(teachers_path.read_text(encoding="utf-8"))
    belief_net: nn.Module = (
        SymmetrizedBelief.from_path(belief_path)
        if mode == "s2sym"
        else ZeroBelief(ActorObservationLayout().belief_size)
    )
    env = _build_env(cfg, belief_net, cfg.ppo.env_count)
    action_bounds = torch.tensor(
        robot_action_layout(cfg.robot.leg_action_bound).action_bounds,
        dtype=torch.float32,
        device=device,
    )

    router = RegimeTeacherRouter(
        RegimeRouterConfig(
            low_max_vx_m_s=low_vx,
            sprint_min_vx_m_s=sprint_vx,
            sprint_max_wz_rad_s=0.3,
            steep_slope_deg=14.0,
            low_grip_mu=0.22,
            sprint_min_grip_mu=0.55,
            steep_slope_routes_to_stair=True,
        )
    )
    team_specs = [
        {"name": name, **spec, "wheel_shim": "none"} for name, spec in teacher_specs.items()
    ]
    team_teachers = TeamTeachers(
        tuple(team_specs),
        "regime",
        env,
        cfg.robot,
        action_bounds,
        cfg.seed,
        labelled_robot_count=256,
        regime_router=router,
        regime_to_teacher={
            "low_robust": "dark_53e0e011",
            "stair": "sf28_stair_s8",
            "lateral": "sf28_lateral_lowb8",
            "mid": "mid_L23",
            "sprint": "sprint_H15b",
        },
    )
    low_robust_idx = [t.name for t in team_teachers.teachers].index("dark_53e0e011")

    base_dim = HISTORY_TICKS * FRAME_SIZE if mode == "s2free_h6" else 173
    hidden_sizes = (768, 512, 256) if mode == "s2free_h6" else (512, 256, 128)
    selector = SkillSelector(base_dim).to(device)
    actor = MujicaActor(base_dim, hidden_sizes, action_bounds).to(device)
    if resume_ckpt is not None:
        ckpt = torch.load(str(resume_ckpt), map_location=device, weights_only=False)
        if (
            ckpt["mode"] != mode
            or int(ckpt["base_dim"]) != base_dim
            or tuple(ckpt["hidden_sizes"]) != hidden_sizes
        ):
            raise ValueError(f"resume checkpoint {resume_ckpt} shape/mode mismatch for {mode}")
        selector.load_state_dict(ckpt["selector"])
        actor.load_state_dict(ckpt["actor"])
        print(
            f"RESUMED from {resume_ckpt} (fk_w={fk_w}, sym_w={sym_w}, "
            f"low_vx={low_vx}, sprint_vx={sprint_vx})",
            flush=True,
        )

    default_joint_pos = torch.tensor(
        DEFAULT_JOINT_POSITIONS_RAD, dtype=torch.float32, device=device
    )
    leg_block = (
        HIP_ACTION_SCALE_RAD,
        THIGH_CALF_ACTION_SCALE_RAD,
        THIGH_CALF_ACTION_SCALE_RAD,
        WHEEL_ACTION_SCALE_RAD_S,
    )
    action_scales = torch.tensor(leg_block * 4, dtype=torch.float32, device=device)

    obs_perm_l, obs_signs_l = _mirror_obs_table(mode)
    act_table = build_table(action_entries())
    obs_perm = torch.tensor(obs_perm_l, dtype=torch.long, device=device)
    obs_signs = torch.tensor(obs_signs_l, dtype=torch.float32, device=device)
    act_perm = torch.tensor(act_table.permutation, dtype=torch.long, device=device)
    act_signs = torch.tensor(act_table.signs, dtype=torch.float32, device=device)

    optimizer = torch.optim.Adam([*selector.parameters(), *actor.parameters()], lr=8e-4)
    replay = _ReplayBuffer([], [], [], [], max_samples=600_000)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "mujica.log"

    actor_obs, _ = env.reset()
    labelled = len(team_teachers.rows)
    frame_ring = actor_obs[:, :FRAME_SIZE].unsqueeze(1).repeat(1, HISTORY_TICKS, 1)
    drives = torch.zeros(labelled, dtype=torch.bool, device=device)
    rollout_gen = torch.Generator(device=device).manual_seed(cfg.seed)

    for round_idx in range(round_count):
        t0 = time.perf_counter()
        if is_resumed:
            beta = max(0.05, 0.45 - 0.055 * round_idx)
            lr_hi, lr_lo = 4e-4, 6e-5
        else:
            beta = max(0.15, 0.85 - 0.10 * round_idx)
            lr_hi, lr_lo = 8e-4, 2e-4
        lr = lr_lo + 0.5 * (lr_hi - lr_lo) * (
            1.0 + math.cos(math.pi * round_idx / max(round_count - 1, 1))
        )
        for g in optimizer.param_groups:
            g["lr"] = lr

        sel_correct = 0
        sel_total = 0
        added = 0
        selector.eval()
        actor.eval()
        for _tick in range(ticks_per_round):
            starts = env.last_reset_mask
            new_frames = actor_obs[:, :FRAME_SIZE]
            frame_ring = torch.where(
                starts[:, None, None],
                new_frames[:, None, :].expand(-1, HISTORY_TICKS, -1),
                torch.cat((frame_ring[:, 1:], new_frames[:, None, :]), dim=1),
            )
            base_obs_all = (
                frame_ring.reshape(env.parts.backend.env_count, base_dim)
                if mode == "s2free_h6"
                else actor_obs[:, :173]
            )
            base_lbl = base_obs_all[:labelled]

            with torch.no_grad():
                t_actions, skill_idx, weights = _collect_labels_and_skills(
                    team_teachers, actor_obs, low_robust_idx
                )
                if calf_action_min < 0.0 or calf_action_max > 0.0:
                    t_actions = t_actions.clone()
                    c_lo = calf_action_min if calf_action_min < 0.0 else None
                    c_hi = calf_action_max if calf_action_max > 0.0 else None
                    t_actions[:, [2, 6, 10, 14]] = t_actions[:, [2, 6, 10, 14]].clamp(
                        min=c_lo, max=c_hi
                    )
                sel_logits = selector(base_obs_all)
                sel_probs = torch.softmax(sel_logits, dim=-1)
                s_actions = actor(torch.cat((base_obs_all, sel_probs), dim=1))
                sel_correct += int((sel_logits[:labelled].argmax(dim=1) == skill_idx).sum().item())
                sel_total += labelled

                finite = torch.isfinite(base_lbl).all(dim=1) & torch.isfinite(t_actions).all(dim=1)
                if bool(finite.any()):
                    replay.add(
                        base_lbl[finite], t_actions[finite], skill_idx[finite], weights[finite]
                    )
                    added += int(finite.sum().item())

                start_lbl = starts[:labelled]
                if bool(start_lbl.any()):
                    drawn = torch.rand((labelled,), generator=rollout_gen, device=device) < beta
                    drives = torch.where(start_lbl, drawn, drives)
                exec_act = s_actions.clone()
                exec_act[:labelled] = torch.where(drives[:, None], t_actions, s_actions[:labelled])
                if calf_action_min < 0.0 or calf_action_max > 0.0:
                    c_lo = calf_action_min if calf_action_min < 0.0 else None
                    c_hi = calf_action_max if calf_action_max > 0.0 else None
                    exec_act[:, [2, 6, 10, 14]] = exec_act[:, [2, 6, 10, 14]].clamp(
                        min=c_lo, max=c_hi
                    )

            step = env.step(exec_act, torch.zeros_like(exec_act))
            actor_obs = step.actor_observations

        # Fit selector and skill-conditioned actor with 2x mirror augmentation and symmetry loss.
        all_obs, all_act, all_skill, all_w = replay.packed()
        n = all_obs.shape[0]
        selector.train()
        actor.train()
        last_act_loss = 0.0
        last_sel_loss = 0.0
        if is_resumed:
            use_pred_skill_frac = 0.0 if round_idx < 2 else (0.5 if round_idx < 5 else 1.0)
        else:
            use_pred_skill_frac = 0.5 if round_idx >= round_count - 2 else 0.0
        for _epoch in range(epochs_per_round):
            perm_idx = torch.randperm(n)
            a_sum = 0.0
            s_sum = 0.0
            batches = 0
            for start in range(0, n, minibatch_size):
                idx = perm_idx[start : start + minibatch_size]
                ob = all_obs[idx].to(device)
                ac = all_act[idx].to(device)
                sk = all_skill[idx].to(device)
                wt = all_w[idx].to(device)

                ob_m = ob.index_select(1, obs_perm) * obs_signs
                ac_m = ac.index_select(1, act_perm) * act_signs
                ob_aug = torch.cat((ob, ob_m), dim=0)
                ac_aug = torch.cat((ac, ac_m), dim=0)
                sk_aug = torch.cat((sk, sk), dim=0)
                wt_aug = torch.cat((wt, wt), dim=0)

                logits_aug = selector(ob_aug)
                logits_orig, logits_mir = logits_aug[: ob.shape[0]], logits_aug[ob.shape[0] :]
                sel_ce = functional.cross_entropy(logits_aug, sk_aug)
                sel_sym = functional.mse_loss(logits_orig, logits_mir)
                loss_sel = sel_ce + 0.1 * sel_sym

                gt_onehot = functional.one_hot(sk_aug, SKILL_COUNT).float()
                if use_pred_skill_frac > 0.0:
                    pred_probs = torch.softmax(logits_aug.detach(), dim=-1)
                    mix_mask = torch.rand(ob_aug.shape[0], 1, device=device) < use_pred_skill_frac
                    zeta = torch.where(mix_mask, pred_probs, gt_onehot)
                else:
                    zeta = gt_onehot

                pred_aug = actor(torch.cat((ob_aug, zeta), dim=1))
                pred_orig, pred_mir = pred_aug[: ob.shape[0]], pred_aug[ob.shape[0] :]
                huber = functional.huber_loss(pred_aug, ac_aug, reduction="none", delta=0.5).mean(
                    dim=1
                )
                loss_act = (huber * wt_aug).mean()
                pred_mir_unmir = pred_mir.index_select(1, act_perm) * act_signs
                loss_sym = sym_w * functional.mse_loss(pred_orig, pred_mir_unmir)
                loss_fk = (
                    fk_w
                    * planar_fk_clearance_loss(pred_aug, default_joint_pos, action_scales, 0.22)
                    if fk_w > 0.0
                    else pred_aug.new_zeros(())
                )
                loss_calf = (
                    2.0
                    * torch.relu(pred_aug[:, [2, 6, 10, 14]] - (calf_action_max - 0.08))
                    .square()
                    .mean()
                    if calf_action_max > 0.0
                    else pred_aug.new_zeros(())
                )

                loss = loss_sel + loss_act + loss_sym + loss_fk + loss_calf
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([*selector.parameters(), *actor.parameters()], 2.0)
                optimizer.step()
                a_sum += float(
                    loss_act.item() + loss_sym.item() + loss_fk.item() + loss_calf.item()
                )
                s_sum += float(loss_sel.item())
                batches += 1
            last_act_loss = a_sum / max(batches, 1)
            last_sel_loss = s_sum / max(batches, 1)

        msg = {
            "round": round_idx,
            "beta": round(beta, 3),
            "added": added,
            "buffer": n,
            "sel_acc": round(sel_correct / max(sel_total, 1), 4),
            "loss_act": round(last_act_loss, 5),
            "loss_sel": round(last_sel_loss, 5),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        line = json.dumps(msg)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    torch.save(
        {
            "mode": mode,
            "base_dim": base_dim,
            "hidden_sizes": hidden_sizes,
            "action_bounds": action_bounds.cpu(),
            "selector": selector.cpu().state_dict(),
            "actor": actor.cpu().state_dict(),
        },
        output_dir / "mujica_ckpt.pt",
    )
    export_mujica_variant(
        selector,
        actor,
        mode=mode,
        belief_path=belief_path,
        template_deploy_path=template_deploy_path,
        out_dir=output_dir / "exported_policy",
        enable_guards=True,
        enable_hill_hold=enable_hill_hold,
        calf_action_min=calf_action_min,
        calf_action_max=calf_action_max,
        fk_min_ipsi_m=fk_min_ipsi_m,
        gx_mute=gx_mute,
        gy_mute=gy_mute,
    )
    export_mujica_variant(
        selector,
        actor,
        mode=mode,
        belief_path=belief_path,
        template_deploy_path=template_deploy_path,
        out_dir=output_dir / "exported_policy_raw",
        enable_guards=False,
    )


def main() -> None:
    """Parse CLI arguments and launch MUJICA DAgger training plus export."""
    parser = argparse.ArgumentParser(description="Train MUJICA equivariant DAgger policy")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--teachers", type=Path, required=True)
    parser.add_argument("--robot-xml", type=Path, required=True)
    parser.add_argument("--belief-path", type=Path, required=True)
    parser.add_argument("--s3-values", type=Path, required=True)
    parser.add_argument("--template-deploy", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("s2free_h6", "s2sym"), required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--fk-loss-weight", type=float, default=None)
    parser.add_argument("--sym-weight", type=float, default=None)
    parser.add_argument("--low-max-vx", type=float, default=None)
    parser.add_argument("--sprint-min-vx", type=float, default=None)
    parser.add_argument("--calf-action-min", type=float, default=0.0)
    parser.add_argument("--calf-action-max", type=float, default=0.0)
    parser.add_argument("--enable-hill-hold", action="store_true")
    parser.add_argument("--fk-min-ipsi", type=float, default=0.190)
    parser.add_argument("--gx-mute", type=float, default=0.30)
    parser.add_argument("--gy-mute", type=float, default=0.22)
    args = parser.parse_args()
    train_mujica(
        args.config,
        args.teachers,
        args.robot_xml,
        args.belief_path,
        args.s3_values,
        args.template_deploy,
        args.output_dir,
        mode=args.mode,
        round_count=args.rounds,
        resume_ckpt=args.resume_ckpt,
        fk_loss_weight=args.fk_loss_weight,
        sym_weight=args.sym_weight,
        low_max_vx=args.low_max_vx,
        sprint_min_vx=args.sprint_min_vx,
        calf_action_min=args.calf_action_min,
        calf_action_max=args.calf_action_max,
        enable_hill_hold=args.enable_hill_hold,
        fk_min_ipsi_m=args.fk_min_ipsi,
        gx_mute=args.gx_mute,
        gy_mute=args.gy_mute,
    )


if __name__ == "__main__":
    main()

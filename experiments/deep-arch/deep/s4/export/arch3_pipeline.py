"""Arch 3 hybrid export: TinyS3Governor + stateless HistoryMlpActor -> TorchScript.

Packs ``TinyS3Governor`` and ``DeterministicHistoryActor`` behind the
evaluator's ``policy(obs)`` interface (batch 1, ``H * 60`` inputs -> 16
actions), verifies exact ``0.0`` eager/scripted/reloaded and episode-reset
parity, writes ``final.pt``, ``agent.yaml``, optional ``deploy.yaml``, and
``export_report.json``, and benchmarks single-thread x86 latency.
"""

import json
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn

from deep.s1.frame_layout import FRAME_SIZE
from deep.s3.harness.run_options import OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
from deep.s3.limiter.tiny_governor import TinyS3Governor
from deep.s4.actor.history_mlp import (
    DEFAULT_HISTORY_TICKS,
    HISTORY_ACTOR_PARAMETER_LIMIT,
    DeterministicHistoryActor,
    HistoryMlpActor,
)
from deep.s4.export.checks import observation_sequence, run_sequence
from deep.s4.export.deploy import (
    DeclaredCommands,
    DeployContractError,
    DeployHistory,
    build_deploy,
    check_evaluator_leg_limits,
    read_yaml,
    write_yaml,
)
from deep.s4.export.export import POLICY_FILE, ExportCheckError
from deep.s4.export.pipeline import (
    FRAME_TERM_WIDTHS,
    STEP_MAJOR_LAYOUT,
    TERM_MAJOR_LAYOUT,
    history_frames,
)
from deep.s4.export.protocol import (
    ACTION_COUNT,
    TrainingOnlyModuleError,
    parameter_count,
    training_only_paths,
)

DEFAULT_LATENCY_WARMUP_CALLS = 50
DEFAULT_LATENCY_CALL_COUNT = 500
DEFAULT_LATENCY_LIMIT_MS = 0.5


@dataclass(frozen=True, kw_only=True)
class Arch3PolicyConfig:
    """Runtime layout and reset settings for ``Arch3Policy``."""

    history_ticks: int = DEFAULT_HISTORY_TICKS
    history_layout: str = TERM_MAJOR_LAYOUT
    is_reset_on_backfilled_history: bool = True
    is_reset_on_first_call: bool = True
    govern_all_history_frames: bool = True


@dataclass(frozen=True, kw_only=True)
class Arch3ExportConfig:
    """Export, contract verification, and latency benchmark settings for Arch 3."""

    history: DeployHistory = field(
        default_factory=lambda: DeployHistory(
            history_ticks=DEFAULT_HISTORY_TICKS,
            history_layout=TERM_MAJOR_LAYOUT,
            is_backfilled=True,
        )
    )
    commands: DeclaredCommands | None = None
    template_deploy_path: Path | None = None
    govern_all_history_frames: bool = True
    is_reset_on_backfilled_history: bool = True
    is_reset_on_first_call: bool = True
    reset_export_state: bool = True
    enforce_wheel_deploy_contract: bool = True
    enforce_evaluator_leg_limits: bool = False
    wheel_target_clip_rad_s: float = OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
    actor_parameter_limit: int = HISTORY_ACTOR_PARAMETER_LIMIT
    equality_tick_count: int = 100
    max_parity_gap: float = 0.0
    latency_warmup_calls: int = DEFAULT_LATENCY_WARMUP_CALLS
    latency_call_count: int = DEFAULT_LATENCY_CALL_COUNT
    latency_limit_ms: float = DEFAULT_LATENCY_LIMIT_MS
    latency_statistic: Literal["median_ms", "p99_ms"] = "p99_ms"


class Arch3Policy(nn.Module):
    """TinyS3Governor + deterministic HistoryMlpActor behind ``policy(obs)``."""

    has_run: Tensor
    previous_frame: Tensor
    term_widths: list[int]

    def __init__(
        self,
        governor: TinyS3Governor,
        actor: HistoryMlpActor | DeterministicHistoryActor,
        config: Arch3PolicyConfig | None = None,
    ) -> None:
        super().__init__()
        resolved = Arch3PolicyConfig() if config is None else config
        if sum(FRAME_TERM_WIDTHS) != FRAME_SIZE:
            raise ValueError("frame term widths must cover the 60-d frame")
        if resolved.history_layout not in (TERM_MAJOR_LAYOUT, STEP_MAJOR_LAYOUT):
            raise ValueError(f"unknown history layout {resolved.history_layout!r}")
        if resolved.is_reset_on_backfilled_history and resolved.history_ticks < 2:
            raise ValueError("backfill detection needs at least 2 history ticks")
        export_actor = actor.export_deterministic() if isinstance(actor, HistoryMlpActor) else actor
        if export_actor.history_ticks != resolved.history_ticks:
            raise ValueError(
                f"actor expects {export_actor.history_ticks} history ticks, "
                f"got {resolved.history_ticks}"
            )
        self.governor = governor
        self.actor = export_actor
        self.history_ticks = resolved.history_ticks
        self.is_term_major = resolved.history_layout == TERM_MAJOR_LAYOUT
        self.is_actor_term_major = bool(export_actor.is_term_major_input)
        self.is_reset_on_backfilled_history = resolved.is_reset_on_backfilled_history
        self.is_reset_on_first_call = resolved.is_reset_on_first_call
        self.govern_all_history_frames = resolved.govern_all_history_frames
        self.term_widths = list(FRAME_TERM_WIDTHS)
        batch_size = int(governor.governed_command.shape[0])
        self.register_buffer("has_run", torch.zeros((), dtype=torch.bool))
        self.register_buffer(
            "previous_frame",
            governor.governed_command.new_zeros((batch_size, FRAME_SIZE)),
        )

    @torch.jit.export
    def reset(self) -> None:
        """Clear governor command state and episode-tracking buffers."""
        self.governor.reset(None)
        self.has_run.fill_(False)
        self.previous_frame.zero_()

    def forward(self, observation: Tensor) -> Tensor:
        """Return float32 ``(batch, 16)`` actions for ``(batch, history_ticks * 60)`` input."""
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
        governed = self.governor(newest_frame)
        if self.govern_all_history_frames:
            frames[:, :, 0:3] = governed.unsqueeze(1)
        else:
            frames[:, -1, 0:3] = governed
        if self.is_actor_term_major:
            blocks: list[Tensor] = []
            start = 0
            for width in self.term_widths:
                blocks.append(frames[:, :, start : start + width].reshape(frames.shape[0], -1))
                start += width
            actor_input = torch.cat(blocks, dim=1)
        else:
            actor_input = frames.reshape(frames.shape[0], -1)
        return self.actor(actor_input)


def _linear_dimensions(actor: nn.Module) -> tuple[int, list[int], int]:
    """Return ``(input_dim, hidden_dims, output_dim)`` from the actor's ``nn.Linear`` layers."""
    linears = [module for module in actor.modules() if isinstance(module, nn.Linear)]
    if len(linears) < 2:
        raise DeployContractError("actor must contain at least one hidden layer and an output head")
    input_dim = int(linears[0].in_features)
    hidden_dims = [int(layer.out_features) for layer in linears[:-1]]
    output_dim = int(linears[-1].out_features)
    return input_dim, hidden_dims, output_dim


def build_arch3_agent_metadata(
    actor: DeterministicHistoryActor, config: Arch3ExportConfig
) -> dict[str, object]:
    """Build ``agent.yaml`` metadata reflecting the exact exported weight shapes."""
    input_dim, hidden_dims, output_dim = _linear_dimensions(actor)
    return {
        "policy_architecture": "arch3_hybrid_history_mlp",
        "actor_hidden_dims": hidden_dims,
        "activation": "elu",
        "input_dim": input_dim,
        "output_dim": output_dim,
        "history_ticks": config.history.history_ticks,
        "history_layout": config.history.history_layout,
        "governor": "tiny_s3_governor",
        "govern_all_history_frames": config.govern_all_history_frames,
        "mask_pose_slots": bool(actor.mask_pose_slots),
        "actor_parameter_count": parameter_count(actor),
        "governor_parameter_count": 0,
    }


def verify_arch3_agent_metadata(
    metadata: dict[str, object],
    actor: nn.Module,
    *,
    history_ticks: int,
    actor_parameter_limit: int = HISTORY_ACTOR_PARAMETER_LIMIT,
) -> None:
    """Verify ``agent.yaml`` metadata matches actual actor weights and D98 size cap."""
    input_dim, hidden_dims, output_dim = _linear_dimensions(actor)
    expected_input = history_ticks * FRAME_SIZE
    if input_dim != expected_input or metadata.get("input_dim") != expected_input:
        raise DeployContractError(
            f"agent.yaml input_dim {metadata.get('input_dim')} does not match "
            f"actor/history width {expected_input}"
        )
    if output_dim != ACTION_COUNT or metadata.get("output_dim") != ACTION_COUNT:
        raise DeployContractError(
            f"agent.yaml output_dim {metadata.get('output_dim')} must equal {ACTION_COUNT}"
        )
    if metadata.get("actor_hidden_dims") != hidden_dims:
        raise DeployContractError(
            f"agent.yaml actor_hidden_dims {metadata.get('actor_hidden_dims')} "
            f"does not match weight shapes {hidden_dims}"
        )
    actual_params = parameter_count(actor)
    if metadata.get("actor_parameter_count") != actual_params:
        raise DeployContractError(
            f"agent.yaml actor_parameter_count {metadata.get('actor_parameter_count')} "
            f"does not match actual {actual_params}"
        )
    if actual_params >= actor_parameter_limit:
        raise DeployContractError(
            f"actor parameter count {actual_params:,} must be strictly below "
            f"{actor_parameter_limit:,}"
        )


def benchmark_arch3_latency_ms(
    policy: nn.Module,
    observation: Tensor,
    *,
    warmup_calls: int = DEFAULT_LATENCY_WARMUP_CALLS,
    measured_calls: int = DEFAULT_LATENCY_CALL_COUNT,
) -> dict[str, float]:
    """Measure median and p99 CPU latency (ms) on 1 thread, batch 1, after warmup."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        reset_fn = getattr(policy, "reset", None)
        if callable(reset_fn):
            reset_fn()
        with torch.no_grad():
            for _ in range(warmup_calls):
                policy(observation)
            durations_ms: list[float] = []
            for _ in range(measured_calls):
                started_s = time.perf_counter()
                policy(observation)
                durations_ms.append((time.perf_counter() - started_s) * 1000.0)
    finally:
        torch.set_num_threads(previous_threads)
    return {
        "median_ms": float(np.median(durations_ms)),
        "p99_ms": float(np.percentile(durations_ms, 99)),
        "warmup_calls": warmup_calls,
        "call_count": measured_calls,
    }


def _pack_observation(frames_oldest_first: Tensor, *, is_term_major: bool) -> Tensor:
    """Pack ``(1, history_ticks, 60)`` oldest-first frames into evaluator input layout."""
    if not is_term_major:
        return frames_oldest_first.flip(1).reshape(1, -1)
    blocks: list[Tensor] = []
    start = 0
    for width in FRAME_TERM_WIDTHS:
        blocks.append(frames_oldest_first[:, :, start : start + width].reshape(1, -1))
        start += width
    return torch.cat(blocks, dim=1)


def _episode_reset_observations(history_ticks: int, *, is_term_major: bool) -> list[Tensor]:
    """Return a backfilled 2-episode + repeated-episode-1 sequence for reset parity."""
    generator = torch.Generator().manual_seed(17)
    ep1_frames = [torch.randn(1, 1, FRAME_SIZE, generator=generator) * 0.5 for _ in range(4)]
    ep2_frames = [torch.randn(1, 1, FRAME_SIZE, generator=generator) * 0.5 for _ in range(3)]
    # Give episode 1 a strong non-zero forward command so governor state diverges clearly.
    ep1_frames[0][:, :, 0] = 6.0
    ep2_frames[0][:, :, 0] = -2.0
    sequence: list[Tensor] = []
    for episode_frames in (ep1_frames, ep2_frames, ep1_frames):
        window = episode_frames[0].repeat(1, history_ticks, 1)
        sequence.append(_pack_observation(window, is_term_major=is_term_major))
        for frame in episode_frames[1:]:
            window = torch.cat((window[:, 1:, :], frame), dim=1)
            sequence.append(_pack_observation(window, is_term_major=is_term_major))
    return sequence


def _copy_to_cpu(
    governor: TinyS3Governor, actor: HistoryMlpActor | DeterministicHistoryActor
) -> tuple[TinyS3Governor, HistoryMlpActor | DeterministicHistoryActor]:
    memo = {
        id(buffer): buffer.detach().clone()
        for part in (governor, actor)
        for buffer in part.buffers()
        if not buffer.is_leaf
    }
    copied_governor, copied_actor = deepcopy((governor, actor), memo)
    return copied_governor.cpu(), copied_actor.cpu()


def _check_export_parity(
    policy: Arch3Policy,
    scripted: torch.jit.ScriptModule,
    loaded: torch.jit.ScriptModule,
    config: Arch3ExportConfig,
) -> dict[str, float]:
    """Check eager vs scripted vs reloaded and backfilled episode-reset parity."""
    width = config.history.history_ticks * FRAME_SIZE
    observations = observation_sequence(config.equality_tick_count, width, seed=0)
    eager_actions = run_sequence(policy, observations)
    scripted_actions = run_sequence(scripted, observations)
    loaded_actions = run_sequence(loaded, observations)
    gap_scripted = float((scripted_actions - eager_actions).abs().max())
    gap_loaded = float((loaded_actions - eager_actions).abs().max())
    gap_reset_loaded = 0.0
    gap_reset_repeat = 0.0
    if config.is_reset_on_backfilled_history:
        is_term_major = config.history.history_layout == TERM_MAJOR_LAYOUT
        reset_obs = _episode_reset_observations(
            config.history.history_ticks, is_term_major=is_term_major
        )
        eager_reset = run_sequence(policy, reset_obs)
        loaded_reset = run_sequence(loaded, reset_obs)
        gap_reset_loaded = float((loaded_reset - eager_reset).abs().max())
        gap_reset_repeat = float((loaded_reset[:4] - loaded_reset[7:11]).abs().max())
    gaps = {
        "max_abs_gap_scripted_vs_eager": gap_scripted,
        "max_abs_gap_loaded_vs_eager": gap_loaded,
        "max_abs_gap_reset_loaded_vs_eager": gap_reset_loaded,
        "max_abs_gap_reset_repeat": gap_reset_repeat,
    }
    worst_gap = max(gaps.values())
    if worst_gap > config.max_parity_gap:
        raise ExportCheckError(
            f"parity gap {worst_gap:.3e} exceeds max_parity_gap {config.max_parity_gap:.3e}: {gaps}"
        )
    return gaps


def _refuse_invalid_parts(governor: TinyS3Governor, actor: nn.Module, limit: int) -> dict[str, int]:
    for name, part in (("governor", governor), ("actor", actor)):
        marked = training_only_paths(part)
        if marked:
            paths = [f"{name}.{path}" if path else name for path in marked]
            raise TrainingOnlyModuleError(f"training-only modules cannot be exported: {paths}")
    governor_params = parameter_count(governor)
    if governor_params != 0:
        raise ExportCheckError(f"TinyS3Governor must have 0 parameters, got {governor_params}")
    actor_params = parameter_count(actor)
    if actor_params >= limit:
        raise ExportCheckError(f"actor has {actor_params:,} parameters >= {limit:,} (D98)")
    return {"governor": governor_params, "actor": actor_params}


def export_arch3(
    governor: TinyS3Governor,
    actor: HistoryMlpActor | DeterministicHistoryActor,
    config: Arch3ExportConfig,
    out_folder: Path,
) -> dict[str, object]:
    """Script, save, reload, verify parity and contract, and benchmark an Arch 3 policy."""
    if config.is_reset_on_backfilled_history and not config.history.is_backfilled:
        raise ValueError("backfill reset needs history_backfill_first_frame: true")
    deploy_payload: dict | None = None
    if config.template_deploy_path is not None:
        if config.commands is None:
            raise ValueError("commands must be provided when template_deploy_path is set")
        template = read_yaml(config.template_deploy_path)
        if config.enforce_evaluator_leg_limits:
            check_evaluator_leg_limits(template)
        deploy_payload = build_deploy(
            template,
            config.history,
            config.commands,
            enforce_wheel_deploy_contract=config.enforce_wheel_deploy_contract,
            wheel_target_clip_rad_s=config.wheel_target_clip_rad_s,
        )
    copied_governor, copied_actor = _copy_to_cpu(governor, actor)
    policy_config = Arch3PolicyConfig(
        history_ticks=config.history.history_ticks,
        history_layout=config.history.history_layout,
        is_reset_on_backfilled_history=config.is_reset_on_backfilled_history,
        is_reset_on_first_call=config.is_reset_on_first_call,
        govern_all_history_frames=config.govern_all_history_frames,
    )
    policy = Arch3Policy(copied_governor, copied_actor, policy_config).eval()
    if config.reset_export_state:
        policy.reset()
    counts = _refuse_invalid_parts(policy.governor, policy.actor, config.actor_parameter_limit)
    agent_metadata = build_arch3_agent_metadata(policy.actor, config)
    verify_arch3_agent_metadata(
        agent_metadata,
        policy.actor,
        history_ticks=config.history.history_ticks,
        actor_parameter_limit=config.actor_parameter_limit,
    )
    out_folder.mkdir(parents=True, exist_ok=False)
    policy_path = out_folder / POLICY_FILE
    scripted = torch.jit.script(policy)
    scripted.save(str(policy_path))
    loaded = torch.jit.load(str(policy_path), map_location="cpu")
    parity = _check_export_parity(policy, scripted, loaded, config)
    bench_obs = observation_sequence(1, config.history.history_ticks * FRAME_SIZE, seed=0)[0]
    latency = benchmark_arch3_latency_ms(
        loaded,
        bench_obs,
        warmup_calls=config.latency_warmup_calls,
        measured_calls=config.latency_call_count,
    )
    is_latency_pass = latency[config.latency_statistic] <= config.latency_limit_ms
    write_yaml(agent_metadata, out_folder / "agent.yaml")
    if deploy_payload is not None:
        write_yaml(deploy_payload, out_folder / "deploy.yaml")
    report: dict[str, object] = {
        "policy_file": POLICY_FILE,
        "parameters": counts,
        "agent_metadata": agent_metadata,
        "parity": parity,
        "latency": latency,
        "latency_limit_ms": config.latency_limit_ms,
        "latency_statistic": config.latency_statistic,
        "latency_pass": is_latency_pass,
        "config": json.loads(json.dumps(asdict(config), default=str)),
    }
    with (out_folder / "export_report.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=1)
    if not is_latency_pass:
        raise ExportCheckError(
            f"latency {config.latency_statistic} {latency[config.latency_statistic]:.4f} ms "
            f"exceeds limit {config.latency_limit_ms} ms"
        )
    return report

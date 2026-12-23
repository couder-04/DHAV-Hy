"""Export S2 + S3 limiter + actor as one TorchScript file plus deploy.yaml (D56, D86, D98, G13).

Writes ``final.pt`` (the name of a team submission's policy file),
``deploy.yaml`` and ``export_report.json`` into a new folder.
"""

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import nn

from deep.s3.harness.run_options import OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
from deep.s4.actor import exportable_actor
from deep.s4.export.checks import (
    assert_scripted_equals_eager,
    measure_latency_ms,
    observation_sequence,
)
from deep.s4.export.deploy import (
    DeclaredCommands,
    DeployHistory,
    build_deploy,
    check_evaluator_leg_limits,
    read_yaml,
    write_yaml,
)
from deep.s4.export.pipeline import PipelinePolicy, S3OffPipelinePolicy
from deep.s4.export.protocol import (
    TrainingOnlyModuleError,
    parameter_count,
    training_only_paths,
)

ACTOR_PARAMETER_LIMIT = 1_000_000  # D98: the actor alone, about 1 M parameters
LATENCY_CALL_COUNT = 1000  # M1-C brief (G13): median and p99 over 1000 calls
POLICY_FILE = "final.pt"


class ExportCheckError(RuntimeError):
    """An export check failed (size or latency)."""


@dataclass(frozen=True, kw_only=True)
class ExportConfig:
    """Export settings (D109 Q31: p99 <= 10 ms on one CPU core, reset on first call and back-fill).

    The median latency is reported beside the statistic that decides.
    """

    history: DeployHistory
    commands: DeclaredCommands
    template_deploy_path: Path
    latency_limit_ms: float = 10.0  # D109 Q31: half the 20 ms tick
    latency_statistic: Literal["median_ms", "p99_ms"] = "p99_ms"  # D109 Q31
    is_reset_on_backfilled_history: bool = True  # D109 Q31
    is_reset_on_first_call: bool = False  # D109 Q31 sets True (old default kept)
    latency_call_count: int = LATENCY_CALL_COUNT
    equality_tick_count: int = 100
    actor_parameter_limit: int = ACTOR_PARAMETER_LIMIT
    reset_export_state: bool = True
    enforce_wheel_deploy_contract: bool = True
    wheel_target_clip_rad_s: float = OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
    actor_observation_clip: float | None = None
    is_s3_off: bool = False  # S3 removal arm (4 Dec): S3 contract inputs fed as zeros
    enable_yaw_keeper: bool = False
    calf_action_min: float | None = None
    calf_action_max: float | None = None


def _parameter_report(parts: tuple[nn.Module, nn.Module | None, nn.Module], limit: int) -> dict:
    counts = {
        name: 0 if part is None else parameter_count(part)
        for name, part in zip(("s2", "s3", "actor"), parts, strict=True)
    }
    print(
        f"parameters: actor {counts['actor']:,} (limit {limit:,}, D98); "
        f"S2 {counts['s2']:,}; S3 {counts['s3']:,} (counted separately)"
    )
    if counts["actor"] > limit:
        raise ExportCheckError(f"actor has {counts['actor']:,} parameters > {limit:,} (D98)")
    return counts


def _refuse_training_only(parts: tuple[nn.Module, nn.Module | None, nn.Module]) -> None:
    for part_name, part in zip(("s2", "s3", "actor"), parts, strict=True):
        if part is None:
            continue
        marked = training_only_paths(part)
        if marked:
            names = [f"{part_name}.{name}" if name else part_name for name in marked]
            raise TrainingOnlyModuleError(f"training-only modules cannot be exported: {names}")


def build_policy(
    parts: tuple[nn.Module, nn.Module | None, nn.Module], config: ExportConfig
) -> PipelinePolicy | S3OffPipelinePolicy:
    """Return the eager exported policy in eval mode after the training-only check.

    A `SquashedGaussianActor` is replaced by its deterministic wrapper (B tanh(mean)).
    When ``config.is_s3_off`` is True, no S3 limiter module is built or attached.
    """
    s2_network, limiter, actor = parts
    if config.is_s3_off:
        _refuse_training_only((s2_network, None, actor))
        policy: PipelinePolicy | S3OffPipelinePolicy = S3OffPipelinePolicy(
            (s2_network, exportable_actor(actor)),
            config.history.history_ticks,
            config.history.history_layout,
            is_reset_on_backfilled_history=config.is_reset_on_backfilled_history,
            is_reset_on_first_call=config.is_reset_on_first_call,
            actor_observation_clip=config.actor_observation_clip,
            enable_yaw_keeper=config.enable_yaw_keeper,
            calf_action_min=config.calf_action_min,
            calf_action_max=config.calf_action_max,
        )
        return policy.eval()
    if limiter is None:
        raise ValueError("S3 limiter is required when is_s3_off is False")
    _refuse_training_only((s2_network, limiter, actor))
    policy = PipelinePolicy(
        (s2_network, limiter, exportable_actor(actor)),
        config.history.history_ticks,
        config.history.history_layout,
        is_reset_on_backfilled_history=config.is_reset_on_backfilled_history,
        is_reset_on_first_call=config.is_reset_on_first_call,
        actor_observation_clip=config.actor_observation_clip,
        is_s3_off=False,
    )
    return policy.eval()


def _copy_parts_to_cpu(
    parts: tuple[nn.Module, nn.Module | None, nn.Module],
) -> tuple[nn.Module, nn.Module | None, nn.Module]:
    # Stateful forward calls can leave non-leaf buffers, which Tensor.__deepcopy__ rejects.
    memo = {
        id(buffer): buffer.detach().clone()
        for part in parts
        if part is not None
        for buffer in part.buffers()
        if not buffer.is_leaf
    }
    s2_network, limiter, actor = deepcopy(parts, memo)
    return s2_network.cpu(), None if limiter is None else limiter.cpu(), actor.cpu()


def export_policy(
    parts: tuple[nn.Module, nn.Module | None, nn.Module], config: ExportConfig, out_folder: Path
) -> dict:
    """Script, save, reload and check the policy; write deploy.yaml and the report.

    ``parts`` is (S2 network, S3 limiter for batch 1 or None when is_s3_off, actor). Raises on
    a training-only module, an actor over the size limit, a reloaded file that differs from
    eager, or latency over the limit.
    """
    if config.is_reset_on_backfilled_history and not config.history.is_backfilled:
        raise ValueError("backfill reset needs history_backfill_first_frame: true")
    if config.is_s3_off:
        parts = (parts[0], None, parts[2])
    template = read_yaml(config.template_deploy_path)
    if parts[1] is not None and getattr(parts[1], "leg_actuator_law", None) == "evaluator_dc":
        check_evaluator_leg_limits(template)
    has_non_cpu_state = any(
        tensor.device.type != "cpu"
        for part in parts
        if part is not None
        for tensor in (*part.parameters(), *part.buffers())
    )
    if has_non_cpu_state or config.reset_export_state:
        parts = _copy_parts_to_cpu(parts)
    policy = build_policy(parts, config)
    if config.reset_export_state:
        policy.reset()
    policy.has_run.fill_(False)  # the saved file must reset on its first call
    counts = _parameter_report(
        (policy.s2_network, getattr(policy, "limiter", None), policy.actor),
        config.actor_parameter_limit,
    )
    out_folder.mkdir(parents=True, exist_ok=False)
    policy_path = out_folder / POLICY_FILE
    torch.jit.script(policy).save(str(policy_path))
    loaded = torch.jit.load(str(policy_path), map_location="cpu")
    width = config.history.history_ticks * 60
    observations = observation_sequence(config.equality_tick_count, width, seed=0)
    max_gap = assert_scripted_equals_eager(policy, loaded, observations)
    latency = measure_latency_ms(loaded, observations[0], config.latency_call_count)
    print(
        f"latency (1 thread, batch 1): median {latency['median_ms']:.3f} ms, "
        f"p99 {latency['p99_ms']:.3f} ms over {latency['call_count']} calls"
    )
    is_latency_pass = latency[config.latency_statistic] <= config.latency_limit_ms
    deploy = build_deploy(
        template,
        config.history,
        config.commands,
        enforce_wheel_deploy_contract=config.enforce_wheel_deploy_contract,
        wheel_target_clip_rad_s=config.wheel_target_clip_rad_s,
    )
    write_yaml(deploy, out_folder / "deploy.yaml")
    report = {
        "policy_file": POLICY_FILE,
        "parameters": counts,
        "max_abs_gap_loaded_vs_eager": max_gap,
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
            f"latency {config.latency_statistic} over {config.latency_limit_ms} ms"
        )
    return report

"""Export S2 + S3 limiter + actor as one TorchScript file plus deploy.yaml (D56, D86, D98, G13).

Writes ``final.pt`` (the name of a team submission's policy file),
``deploy.yaml`` and ``export_report.json`` into a new folder.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import nn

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
    read_yaml,
    write_yaml,
)
from deep.s4.export.pipeline import PipelinePolicy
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
    """Export settings; the design leaves the latency threshold open, so it is required."""

    history: DeployHistory
    commands: DeclaredCommands
    template_deploy_path: Path
    latency_limit_ms: float
    latency_statistic: Literal["median_ms", "p99_ms"]
    is_reset_on_backfilled_history: bool
    latency_call_count: int = LATENCY_CALL_COUNT
    equality_tick_count: int = 100
    actor_parameter_limit: int = ACTOR_PARAMETER_LIMIT


def _parameter_report(parts: tuple[nn.Module, nn.Module, nn.Module], limit: int) -> dict:
    counts = dict(zip(("s2", "s3", "actor"), map(parameter_count, parts), strict=True))
    print(
        f"parameters: actor {counts['actor']:,} (limit {limit:,}, D98); "
        f"S2 {counts['s2']:,}; S3 {counts['s3']:,} (counted separately)"
    )
    if counts["actor"] > limit:
        raise ExportCheckError(f"actor has {counts['actor']:,} parameters > {limit:,} (D98)")
    return counts


def _refuse_training_only(parts: tuple[nn.Module, nn.Module, nn.Module]) -> None:
    for part_name, part in zip(("s2", "s3", "actor"), parts, strict=True):
        marked = training_only_paths(part)
        if marked:
            names = [f"{part_name}.{name}" if name else part_name for name in marked]
            raise TrainingOnlyModuleError(f"training-only modules cannot be exported: {names}")


def build_policy(
    parts: tuple[nn.Module, nn.Module, nn.Module], config: ExportConfig
) -> PipelinePolicy:
    """Return the eager ``PipelinePolicy`` in eval mode after the training-only check.

    A `SquashedGaussianActor` is replaced by its deterministic wrapper (B tanh(mean)).
    """
    _refuse_training_only(parts)
    s2_network, limiter, actor = parts
    policy = PipelinePolicy(
        (s2_network, limiter, exportable_actor(actor)),
        config.history.history_ticks,
        config.history.history_layout,
        is_reset_on_backfilled_history=config.is_reset_on_backfilled_history,
    )
    return policy.eval()


def export_policy(
    parts: tuple[nn.Module, nn.Module, nn.Module], config: ExportConfig, out_folder: Path
) -> dict:
    """Script, save, reload and check the policy; write deploy.yaml and the report.

    ``parts`` is (S2 network, S3 limiter for batch 1, actor). Raises on a
    training-only module, an actor over the size limit, a reloaded file
    that differs from eager, or latency over the limit.
    """
    if config.is_reset_on_backfilled_history and not config.history.is_backfilled:
        raise ValueError("backfill reset needs history_backfill_first_frame: true")
    policy = build_policy(parts, config)
    counts = _parameter_report(
        (policy.s2_network, policy.limiter, policy.actor), config.actor_parameter_limit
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
    deploy = build_deploy(read_yaml(config.template_deploy_path), config.history, config.commands)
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

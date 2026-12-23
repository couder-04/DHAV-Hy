"""Export and evaluate one S4 checkpoint, or watch a training directory on CPU."""

import argparse
import csv
import fcntl
import json
import math
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from deep.leg_actuators import DEFAULT_LEG_ACTUATOR_LAW, require_matching_leg_actuator_law
from deep.s3.harness.run_options import OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
from deep.s3.limiter.build import build_limiter
from deep.s3.limiter.caps import WHEEL_NO_LOAD_RAD_S, require_matching_wheel_max_speed
from deep.s3.limiter.export import script_limiter
from deep.s4.battery.config import BAND_LABELS, BatteryConfig
from deep.s4.battery.config_io import load_battery_config
from deep.s4.battery.evaluate import evaluate_policy
from deep.s4.battery.organiser_table import organiser_text
from deep.s4.battery.report import read_policy_result, write_csv, write_policy_result
from deep.s4.battery.runner import PolicyLabel
from deep.s4.battery.runtime import EVALUATOR_DC_MODELS, RuntimeOptions
from deep.s4.d109_defaults import EXPORT_LATENCY, EXPORT_RESET_ON_FIRST_CALL
from deep.s4.distill.per_robot_policy import usable_cpu_count
from deep.s4.export.checkpoint import StreamingExportBelief, rebuild_actor
from deep.s4.export.deploy import (
    DeclaredCommands,
    DeployHistory,
    check_evaluator_leg_limits,
    read_yaml,
)
from deep.s4.export.export import ExportConfig, export_policy
from deep.s4.robot_config import RobotTrainConfig, load_robot_config


@dataclass(frozen=True, kw_only=True)
class CheckpointSetup:
    """Frozen training inputs and evaluation settings from a setup file."""

    training: RobotTrainConfig
    belief_path: Path
    limiter_values: Path | None
    conformal_k: Path | None
    measured_values: Path | None
    export: ExportConfig
    battery: BatteryConfig
    scripts_dir: Path
    actuator_model: str
    episode_timeout_s: float
    arm: str
    training_seed: str


def _load_setup(path: Path) -> CheckpointSetup:
    with path.open(encoding="utf-8") as source:
        values = json.load(source)

    def setup_path(key: str) -> Path:
        return (path.parent / values[key]).resolve()

    def optional_setup_path(key: str) -> Path | None:
        raw = values.get(key)
        return None if raw is None else (path.parent / raw).resolve()

    if values["gains"] != "official":
        raise ValueError(f"{path}: gains must be official")
    timeout_s = float(values["episode_timeout_s"])
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"{path}: episode_timeout_s must be finite and positive")
    history = DeployHistory(**values["history"])
    commands = values["commands"]
    measured = optional_setup_path("measured_values")
    training = load_robot_config(setup_path("training_config"), values_path=measured)
    if not training.environment.is_s3_off and measured is None:
        raise ValueError(f"{path}: measured_values is required when environment.is_s3_off is False")
    template_path = setup_path("template_deploy_path")
    check_template_pose(template_path, training)
    actuator = values.get("actuator", values.get("actuator_model"))
    if actuator is None:
        raise ValueError(f"{path}: setup requires actuator")
    if "actuator_model" in values and values["actuator_model"] != actuator:
        raise ValueError(f"{path}: actuator and actuator_model disagree")
    if training.robot.leg_actuator_law == "evaluator_dc":
        if values.get("actuator") not in EVALUATOR_DC_MODELS:
            raise ValueError(f"{path}: evaluator_dc requires actuator dcmotor or auto")
        check_evaluator_leg_limits(read_yaml(template_path))
    battery = load_battery_config(setup_path("battery_config"))
    wheel_target_clip_rad_s = values.get("wheel_target_clip_rad_s")
    if wheel_target_clip_rad_s is not None and battery.wheel_target_clip_rad_s is None:
        battery = replace(battery, wheel_target_clip_rad_s=wheel_target_clip_rad_s)
    limiter_values = optional_setup_path("limiter_values")
    conformal_k = optional_setup_path("conformal_k")
    if not training.environment.is_s3_off and (limiter_values is None or conformal_k is None):
        raise ValueError(
            f"{path}: limiter_values and conformal_k are required when is_s3_off is False"
        )
    return CheckpointSetup(
        training=training,
        belief_path=setup_path("belief_path"),
        limiter_values=limiter_values,
        conformal_k=conformal_k,
        measured_values=measured,
        export=ExportConfig(
            history=history,
            commands=DeclaredCommands(
                lin_vel_x=tuple(commands["lin_vel_x"]),
                lin_vel_y=tuple(commands["lin_vel_y"]),
                ang_vel_z=tuple(commands["ang_vel_z"]),
                vx_max_m_s=commands["vx_max_m_s"],
            ),
            template_deploy_path=template_path,
            is_reset_on_backfilled_history=history.is_backfilled,
            is_reset_on_first_call=EXPORT_RESET_ON_FIRST_CALL,
            wheel_target_clip_rad_s=(
                OFFICIAL_WHEEL_TARGET_CLIP_RAD_S
                if wheel_target_clip_rad_s is None
                else wheel_target_clip_rad_s
            ),
            actor_observation_clip=training.environment.actor_observation_clip,
            enable_yaw_keeper=bool(values.get("enable_yaw_keeper", False)),
            calf_action_min=training.robot.calf_action_min,
            calf_action_max=training.robot.calf_action_max,
            **EXPORT_LATENCY,
        ),
        battery=battery,
        scripts_dir=setup_path("scripts_dir"),
        actuator_model=actuator,
        episode_timeout_s=timeout_s,
        arm=values["arm"],
        training_seed=str(values["training_seed"]),
    )


def check_template_pose(template_path: Path, training: RobotTrainConfig) -> None:
    """Refuse a deploy template whose default pose is not the training pose.

    The evaluator adds ``default_joint_pos`` to every action and subtracts it from every joint
    position input; a team template (dark c787840: hips 0.0, calves -1.44 / -1.375 rad) under a
    policy trained at b0's pose (hips +-0.1, calves -1.33 rad) flipped it on flat ground at
    1 m/s (vast 5090, 3 Dec 2026).
    """
    template_pose = read_yaml(template_path)["default_joint_pos"]
    training_pose = training.robot.default_joint_positions_rad
    if len(template_pose) != len(training_pose) or any(
        not math.isclose(float(left), float(right), abs_tol=1e-6)
        for left, right in zip(template_pose, training_pose, strict=True)
    ):
        raise ValueError(
            f"{template_path}: default_joint_pos {template_pose} is not the training pose "
            f"{list(training_pose)}"
        )


def _export_checkpoint(checkpoint: Path, setup: CheckpointSetup, policy_dir: Path) -> int:
    actor, update = rebuild_actor(checkpoint, setup.training)
    cap = setup.training.robot.wheel_speed_cap
    belief = StreamingExportBelief(
        setup.belief_path,
        setup.training.backend,
        setup.training.stages.spike_values,
        wheel_cap=None if cap is None else (setup.export.wheel_target_clip_rad_s, cap.model),
    )
    # The exported policy must see S3 the way training did.
    export = replace(setup.export, is_s3_off=setup.training.environment.is_s3_off)
    if export.is_s3_off:
        export_policy((belief, None, actor), export, policy_dir)
    else:
        assert setup.limiter_values is not None and setup.conformal_k is not None
        assert setup.measured_values is not None
        limiter = build_limiter(
            setup.limiter_values, setup.conformal_k, setup.measured_values, robots=1
        )
        require_matching_leg_actuator_law(
            getattr(limiter, "leg_actuator_law", DEFAULT_LEG_ACTUATOR_LAW),
            setup.training.robot.leg_actuator_law,
            str(setup.limiter_values),
        )
        require_matching_wheel_max_speed(
            getattr(limiter, "wheel_max_speed_rad_s", WHEEL_NO_LOAD_RAD_S),
            WHEEL_NO_LOAD_RAD_S if cap is None else cap.range_rad_s[0],
            str(setup.limiter_values),
        )
        export_policy((belief, script_limiter(limiter), actor), export, policy_dir)
    return update


def _append_summary(out: Path, result: dict) -> None:
    """Add one summary row, including after a restart between publish and summary."""
    summary = out / "summary.csv"
    rows = []
    if summary.is_file():
        with summary.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
    if any(row["checkpoint"] == result["checkpoint"] for row in rows):
        return

    records, d77 = result["runs"], result["d77"]
    organiser = result["organiser_2026_11_30"]
    rows.append(
        {
            "checkpoint": result["checkpoint"],
            "update": result["update"],
            "falls": sum(bool(row["fell"] or row["harness_fall_events"]) for row in records),
            "self_contact_ticks": sum(row["self_contact_ticks"] for row in records),
            "leg_hit_events": sum(row["leg_hit_events"] for row in records),
            "mean_speed_m_s": d77["mean_speed_m_s"],
            "top_speed_m_s": d77["top_speed_m_s"],
            **{
                f"vx_error_rms_{band}_m_s": d77["band_vx_error_rms_m_s"][band]
                for band in BAND_LABELS
            },
            **{f"organiser_{key}": value for key, value in organiser.items()},
        }
    )
    temporary = out / ".summary.csv.tmp"
    write_csv(temporary, rows)
    temporary.replace(summary)


def _evaluate_checkpoint(
    checkpoint: Path, setup: CheckpointSetup, out: Path, *, workers: int
) -> dict:
    destination = out / checkpoint.stem
    if destination.exists():
        raise FileExistsError(f"{destination} exists without a battery.json completion marker")
    print(f"Testing {checkpoint}", flush=True)
    with TemporaryDirectory(prefix=".checkpoint-", dir=out) as directory:
        scratch = Path(directory)
        policy_dir = scratch / "policy"
        update = _export_checkpoint(checkpoint, setup, policy_dir)
        options = RuntimeOptions(
            scripts_dir=setup.scripts_dir,
            output_dir=scratch,
            scene_tag=f"{checkpoint.stem}_{os.getpid()}",
            episode_timeout_s=setup.episode_timeout_s,
            actuator_model=setup.actuator_model,
            gains="official",
        )
        label = PolicyLabel(
            policy=checkpoint.stem, arm=setup.arm, training_seed=setup.training_seed
        )
        result = evaluate_policy(policy_dir, options, label, setup.battery, workers=workers)
        result.update(
            checkpoint=checkpoint.name,
            checkpoint_path=str(checkpoint.resolve()),
            update=update,
            actuator=setup.actuator_model,
            leg_actuator_law=setup.training.robot.leg_actuator_law,
        )
        staged_result = scratch / "result"
        write_policy_result(result, staged_result)
        policy_dir.rename(staged_result / "policy")
        staged_result.rename(destination)
    return result


def run_one(checkpoint: Path, setup: CheckpointSetup, out: Path, *, workers: int) -> bool:
    """Evaluate one checkpoint if needed and return whether a new result was published."""
    out.mkdir(parents=True, exist_ok=True)
    marker = out / checkpoint.stem / "battery.json"
    with (out / ".checkpoint_test.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.is_file():
            result = read_policy_result(marker)
            law = setup.training.robot.leg_actuator_law
            require_matching_leg_actuator_law(
                result.get("leg_actuator_law", DEFAULT_LEG_ACTUATOR_LAW), law, str(marker)
            )
            if law == "evaluator_dc" and result.get("actuator") != setup.actuator_model:
                raise ValueError(f"{marker}: actuator does not match {setup.actuator_model!r}")
            if "checkpoint_path" in result:
                if result["checkpoint_path"] != str(checkpoint.resolve()):
                    raise ValueError(f"{marker} belongs to {result['checkpoint_path']}")
                _append_summary(out, result)
            return False
        result = _evaluate_checkpoint(checkpoint, setup, out, workers=workers)
        _append_summary(out, result)
    print(organiser_text(checkpoint.stem, result["organiser_2026_11_30"]), flush=True)
    print(json.dumps({"battery_json": str(marker), "d77": result["d77"]}), flush=True)
    return True


def _training_ended(status: Path) -> bool:
    try:
        return "TRAIN_END" in status.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False


def watch(  # noqa: PLR0913
    run_dir: Path,
    setup: CheckpointSetup,
    out: Path,
    *,
    poll_s: float,
    workers: int,
    extra_checkpoints: tuple[Path, ...] = (),
) -> None:
    """Poll for completed checkpoint files and drain the queue after TRAIN_END."""
    status = run_dir.parent / "status.txt"
    seen: set[Path] = set()
    while True:
        # Read the end marker before listing so the last write is included.
        has_ended = _training_ended(status)
        candidates = set(run_dir.glob("update-*.pt")) | set(extra_checkpoints)
        pending = [path for path in candidates - seen if path.is_file()]
        for checkpoint in sorted(pending, key=lambda path: (path.stat().st_mtime_ns, str(path))):
            run_one(checkpoint, setup, out, workers=workers)
            seen.add(checkpoint)
        if has_ended:
            missing = set(extra_checkpoints) - seen
            if missing:
                raise FileNotFoundError(
                    f"TRAIN_END with missing extra checkpoints: {sorted(missing)}"
                )
            return
        if not pending:
            time.sleep(poll_s)


def main() -> None:
    """Run the requested checkpoint evaluation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("one")
    one.add_argument("checkpoint", type=Path)
    monitor = commands.add_parser("watch")
    monitor.add_argument("run_dir", type=Path)
    monitor.add_argument("--poll-s", type=float, default=60)
    monitor.add_argument(
        "--extra-checkpoint",
        type=Path,
        action="append",
        default=[],
        help="additional checkpoint path, absolute or relative to run_dir (repeatable)",
    )
    for command in (one, monitor):
        command.add_argument("--setup", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--workers", type=int, default=max(1, usable_cpu_count() - 2))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.command == "watch" and (not math.isfinite(args.poll_s) or args.poll_s < 0):
        parser.error("--poll-s must be finite and nonnegative")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    setup = _load_setup(args.setup)
    if args.command == "one":
        run_one(args.checkpoint, setup, args.out, workers=args.workers)
    else:
        watch(
            args.run_dir,
            setup,
            args.out,
            poll_s=args.poll_s,
            workers=args.workers,
            extra_checkpoints=tuple(args.run_dir / path for path in args.extra_checkpoint),
        )


if __name__ == "__main__":
    main()

"""Run the opt-in robot distillation gate and publish its selected checkpoint."""

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile

from deep.s4.distill.dagger import DaggerTrainer
from deep.s4.distill.gate_metrics import ImitationPlateau
from deep.s4.distill.robot_gate import RobotDaggerGate
from deep.s4.env.robot_environment import RobotEnvironment
from deep.s4.ppo.learner import PpoLearner
from deep.s4.robot_checkpoint import save_robot_checkpoint
from deep.s4.robot_config import RobotTrainConfig


def _checkpoint_rank(report: dict) -> tuple:
    """Prefer fewer failed slices, then fewer falls plus self contacts per tick, then safer play.

    Invalid episodes come after the hard failures: an early round whose robots self-collide
    within a few ticks ends every episode before anything can go invalid (multi-teacher run,
    4 Dec 2026: round 1 had 0 invalid episodes but 3452 self contacts and was picked as best).
    """
    slices = report["slices"]
    student = slices["overall"]["student"]
    ticks = max(student["ticks"], 1)
    tracking_mae = student["tracking_mae_m_s"]
    return (
        sum(bool(row["failed_metrics"]) for row in slices.values()),
        (student["falls"] + student["self_contacts"]) / ticks,
        student["leg_hits"] / ticks,
        student["invalid_episodes"] + slices["overall"]["teacher"]["invalid_episodes"],
        tracking_mae if tracking_mae is not None else float("inf"),
        -student["mean_episode_length_ticks"],
    )


def run_dagger_gate(
    config: RobotTrainConfig,
    environment: RobotEnvironment,
    learner: PpoLearner,
    trainer: DaggerTrainer,
    *,
    log: Callable[[dict], None],
) -> None:
    """Fit and evaluate each round, preserving every checkpoint for a separate battery."""
    distillation = config.distillation
    assert distillation is not None and distillation.gate is not None
    gate_config = distillation.gate
    checkpoint_dir = config.output_dir / "dagger_rounds"
    latest = config.output_dir / "latest.pt"
    if latest.exists():
        raise FileExistsError(f"{latest} already exists; use a fresh gated distillation directory")
    checkpoint_dir.mkdir()
    gate = RobotDaggerGate(environment, trainer, gate_config)
    plateau = ImitationPlateau(gate_config)
    selected: Path | None = None
    best_rank = None
    passed = False
    log(
        {
            "phase": "dagger_gate_config",
            **asdict(gate_config),
            "round_count": trainer.config.round_count,
            "labelled_robot_count": gate.labelled,
        }
    )
    for record in trainer.train_rounds():
        log({"phase": "dagger", **asdict(record)})
        report = gate.evaluate()
        plateau_reached = plateau.update(report["imitation_mse"])
        round_number = record.round_index + 1
        passed = (
            round_number >= gate_config.min_round_count
            and bool(report["behavior_passed"])
            and plateau_reached
        )
        checkpoint = checkpoint_dir / f"round-{round_number:03d}.pt"
        save_robot_checkpoint(
            checkpoint, learner, 0, leg_actuator_law=config.robot.leg_actuator_law
        )
        rank = _checkpoint_rank(report)
        if passed or best_rank is None or rank < best_rank:
            selected, best_rank = checkpoint, rank
        log(
            {
                "phase": "dagger_gate",
                "round_index": record.round_index,
                "checkpoint": checkpoint.name,
                "plateau_reached": plateau_reached,
                "passed": passed,
                **report,
            }
        )
        if passed:
            break
        if round_number < trainer.config.round_count:
            gate.reset_training()

    assert selected is not None
    temporary = latest.with_suffix(".tmp")
    copyfile(selected, temporary)
    temporary.replace(latest)
    log(
        {
            "phase": "dagger_gate_end",
            "state": "passed" if passed else "round_limit",
            "selected_checkpoint": str(selected.relative_to(config.output_dir)),
            "battery_pending": True,
        }
    )

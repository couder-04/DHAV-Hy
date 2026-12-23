"""CPU tests for starting DAgger from a saved student actor (6 Dec 2026)."""

import json
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch

from deep.s4.actor.network import ActionLayout, ActorConfig, SquashedGaussianActor
from deep.s4.robot_config import DistillationConfig
from deep.s4.robot_train import _load_initial_student

OBSERVATION_SIZE = 6
LAYOUT = ActionLayout(action_bounds=(0.5, 0.5, 20.0), is_wheel=(False, False, True))


def _actor(seed: int) -> SquashedGaussianActor:
    torch.manual_seed(seed)
    return SquashedGaussianActor(
        OBSERVATION_SIZE,
        LAYOUT,
        ActorConfig(initial_action_std=0.3, action_std_floor=0.05, hidden_sizes=(16, 8)),
    )


def _config(output_dir: Path, checkpoint: Path | None) -> SimpleNamespace:
    return SimpleNamespace(
        output_dir=output_dir,
        distillation=SimpleNamespace(initial_student_checkpoint=checkpoint),
        robot=SimpleNamespace(leg_actuator_law="evaluator_dc"),
    )


def test_default_keeps_fresh_actor():
    assert DistillationConfig.__dataclass_fields__["initial_student_checkpoint"].default is None
    with tempfile.TemporaryDirectory() as directory:
        learner = SimpleNamespace(parts=SimpleNamespace(actor=_actor(seed=1)))
        before = {key: value.clone() for key, value in learner.parts.actor.state_dict().items()}
        assert not _load_initial_student(_config(Path(directory), None), learner)
        for key, value in learner.parts.actor.state_dict().items():
            torch.testing.assert_close(value, before[key])


def test_loads_saved_actor_with_input_scale_and_logs_laws():
    saved_actor = _actor(seed=0)
    saved_actor.rescale_inputs(torch.tensor([1.0, 1.0, 0.025, 1.0, 0.125, 1.0]))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        checkpoint = root / "student.pt"
        torch.save({"actor": saved_actor.state_dict(), "leg_actuator_law": "dyno_p50"}, checkpoint)
        learner = SimpleNamespace(parts=SimpleNamespace(actor=_actor(seed=7)))
        assert _load_initial_student(_config(root, checkpoint), learner)
        inputs = torch.randn(32, OBSERVATION_SIZE) * 10.0
        torch.testing.assert_close(
            learner.parts.actor.act_deterministic(inputs), saved_actor.act_deterministic(inputs)
        )
        torch.testing.assert_close(learner.parts.actor.input_scale, saved_actor.input_scale)
        (row,) = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
        assert row["phase"] == "initial_student"
        assert row["checkpoint_leg_actuator_law"] == "dyno_p50"
        assert row["leg_actuator_law"] == "evaluator_dc"


def run() -> list[tuple[str, str, str]]:
    """Run all initial-student tests."""
    results = []
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                check()
                results.append((name, "pass", ""))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    for name, status, note in run():
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))

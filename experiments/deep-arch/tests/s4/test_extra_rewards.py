"""Optional extra rewards (alive bonus, skating) in S4 robot training: order, slicing, resume."""

import json
import sys
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from deep.s3.limiter.limiter import S3Limiter
from deep.s4 import robot_train
from deep.s4.critic import CriticConfig, PerTermCritic
from deep.s4.rewards.extra import SKATING_TERM_NAMES, ExtraRewardConfig, load_extra_rewards
from deep.s4.rewards.skating import ALIVE_BONUS_TERM_NAME
from deep.s4.robot_checkpoint import _load_critic
from deep.s4.robot_config import load_robot_config
from deep.s4.robot_learner import _episode_cost_estimator
from deep.s4.terms import (
    COST_TERM_NAMES,
    REWARD_TERM_NAMES,
    TERM_NAMES,
    build_terms,
    extra_reward_terms,
    with_extra_reward_terms,
)
from deep.s4.train import main
from tests.s3.limiter_fixtures import make_config
from tests.s4.test_robot_environment import ENV_COUNT
from tests.s4.test_robot_train import FixedBackend, _test_config

ALIVE_PER_TICK = 1.5


def test_absent_section_keeps_the_registry():
    with TemporaryDirectory() as scratch:
        config = load_robot_config(_test_config(Path(scratch)))
    assert config.extra_rewards == ExtraRewardConfig()
    assert config.reward_term_names == REWARD_TERM_NAMES
    assert extra_reward_terms(config.extra_rewards) == ()
    terms = build_terms(config.rewards, config.costs)
    assert with_extra_reward_terms(terms, ()) == terms


def test_extra_terms_sit_between_rewards_and_costs():
    extra = load_extra_rewards({"alive_bonus_per_tick": ALIVE_PER_TICK, "skating": {}})
    assert extra.term_names == (*SKATING_TERM_NAMES, ALIVE_BONUS_TERM_NAME)
    with TemporaryDirectory() as scratch:
        config = load_robot_config(_test_config(Path(scratch)))
    terms = with_extra_reward_terms(
        build_terms(config.rewards, config.costs), extra_reward_terms(extra)
    )
    names = tuple(term.name for term in terms)
    assert names == REWARD_TERM_NAMES + extra.term_names + COST_TERM_NAMES
    assert [term.kind for term in terms] == ["reward"] * (
        len(REWARD_TERM_NAMES) + len(extra.term_names)
    ) + ["cost"] * len(COST_TERM_NAMES)


def test_cost_estimate_starts_after_every_reward_head():
    reward_count = len(REWARD_TERM_NAMES) + 1
    head_count = reward_count + len(COST_TERM_NAMES)
    returns = torch.arange(head_count, dtype=torch.float32).expand(2, 3, head_count)
    rollout = SimpleNamespace(episode_starts=torch.ones(2, 3, dtype=torch.bool))
    costs = _episode_cost_estimator(reward_count)(rollout, returns)
    expected = torch.arange(reward_count, head_count, dtype=torch.float32)
    torch.testing.assert_close(costs, expected, rtol=0, atol=0)


def test_resume_inserts_new_heads_at_the_reward_cost_boundary():
    critic_config = CriticConfig(
        hidden_sizes=(4,), popart_statistics_step=0.01, popart_std_floor=0.001
    )
    torch.manual_seed(0)
    old = PerTermCritic(5, len(TERM_NAMES), critic_config)
    old.heads.return_mean.copy_(torch.arange(len(TERM_NAMES), dtype=torch.float32))
    new = PerTermCritic(5, len(TERM_NAMES) + 1, critic_config)
    reward_count = len(REWARD_TERM_NAMES) + 1
    assert _load_critic(new, old.state_dict(), reward_count)
    split = len(REWARD_TERM_NAMES)
    for key in ("heads.linear.weight", "heads.linear.bias", "heads.return_mean"):
        saved, loaded = old.state_dict()[key], new.state_dict()[key]
        torch.testing.assert_close(loaded[:split], saved[:split], rtol=0, atol=0)
        torch.testing.assert_close(loaded[split + 1 :], saved[split:], rtol=0, atol=0)
    assert float(new.heads.return_mean[split]) == 0.0
    assert not _load_critic(old, old.state_dict(), None)


def test_cli_resumes_a_student_without_the_alive_head():
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        path = _test_config(root)
        limiter = S3Limiter(make_config(), ENV_COUNT)
        argv = ["deep.s4.train", "--config", str(path), "--zero-belief", "--steps", "1"]
        with (
            patch.object(robot_train, "MjlabBackend", FixedBackend),
            patch.object(robot_train, "load_limiter", return_value=limiter),
            patch.object(sys, "argv", argv),
        ):
            assert main() == 0
            values = json.loads(path.read_text())
            values["extra_rewards"] = {"alive_bonus_per_tick": ALIVE_PER_TICK, "skating": None}
            values["ppo"]["reward_weights"][ALIVE_BONUS_TERM_NAME] = 1.0
            path.write_text(json.dumps(values))
            argv.extend(("--resume", str(root / "out/latest.pt")))
            assert main() == 0
        rows = [json.loads(line) for line in (root / "out/metrics.jsonl").read_text().splitlines()]
        saved = torch.load(root / "out/update-000002.pt", weights_only=True)
    assert ALIVE_BONUS_TERM_NAME not in rows[0]["term_means"]
    assert abs(rows[1]["term_means"][ALIVE_BONUS_TERM_NAME] - ALIVE_PER_TICK) < 1e-6
    assert list(rows[1]["term_means"])[len(REWARD_TERM_NAMES)] == ALIVE_BONUS_TERM_NAME
    assert set(rows[1]["cost_rates"]) == set(COST_TERM_NAMES)
    assert saved["critic"]["heads.linear.bias"].shape[0] == len(TERM_NAMES) + 1


def run():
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
        print(f"{status} {name}")
        if note:
            print(note)

"""Performance-gated S4 curriculum: gating, alternation, planner filter, checkpoint resume."""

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
from deep.s4.commands.sampler import JoystickCommandSampler
from deep.s4.curriculum import CurriculumConfig, TrainingCurriculum, band_holding
from deep.s4.robot_config import load_robot_config
from deep.s4.train import main
from deep.s4.worlds.planner import FeasibleEpisodePlanner
from tests.s3.limiter_fixtures import make_config
from tests.s4.test_robot_environment import ENV_COUNT
from tests.s4.test_robot_train import FixedBackend, _test_config

CONFIG = CurriculumConfig(
    initial_top_m_s=3.0,
    step_m_s=0.5,
    tracking_error_limit_m_s=0.4,
    fall_rate_limit=0.01,
    self_contact_rate_limit=0.01,
    patience_updates=2,
    initial_max_hard=0,
    max_hard_cap=2,
)


def _metrics(error_m_s: float | None, *, band: str = "3-5", fall_rate: float = 0.0) -> dict:
    return {
        "speed_tracking_mae_m_s": {band: error_m_s},
        "fall_rate": fall_rate,
        "self_contact_rate": 0.0,
    }


def test_band_holding_matches_the_d77_bands():
    assert [band_holding(speed) for speed in (0.5, 1.0, 2.9, 3.0, 5.5, 8.5, 9.0, 10.0)] == [
        "0-1",
        "0-1",
        "1-3",
        "1-3",
        "5-8",
        "8-9",
        "8-9",
        "9+",
    ]


def test_growth_waits_for_patience_and_passing_checks():
    curriculum = TrainingCurriculum(CONFIG, top_speed_m_s=4.0, pool_max_hard=5)
    assert curriculum.state.top_m_s == 3.0 and curriculum.state.max_hard == 0
    assert not curriculum.observe(1, _metrics(0.1, band="1-3"))  # inside the patience window
    assert not curriculum.observe(2, _metrics(0.9, band="1-3"))  # tracking too poor
    assert not curriculum.observe(2, _metrics(0.1, band="1-3", fall_rate=0.5))  # too many falls
    assert not curriculum.observe(2, _metrics(None, band="1-3"))  # band not seen this update
    assert curriculum.observe(2, _metrics(0.1, band="1-3"))  # top 3.0 sits in band "1-3"
    assert curriculum.state.top_m_s == 3.5 and curriculum.state.next_axis == "hard"
    assert not curriculum.observe(3, _metrics(0.1))  # patience restarts after a step
    assert curriculum.observe(4, _metrics(0.1)) and curriculum.state.max_hard == 1
    assert curriculum.observe(6, _metrics(0.1)) and curriculum.state.top_m_s == 4.0  # top cap
    assert curriculum.observe(8, _metrics(0.1))  # speed is capped, so hardness grows (1 -> 2)
    assert curriculum.state.max_hard == 2
    assert not curriculum.observe(10, _metrics(0.1))  # both axes capped


def test_restore_continues_and_apply_sets_env_and_planner():
    curriculum = TrainingCurriculum(CONFIG, top_speed_m_s=10.0, pool_max_hard=1)
    assert curriculum.max_hard_cap == 1  # the pool's hardest world limits the cap
    curriculum.restore({"top_m_s": 6.0, "max_hard": 1, "last_step_update": 40, "next_axis": "hard"})
    environment = SimpleNamespace(
        region_top_m_s=10.0, parts=SimpleNamespace(planner=SimpleNamespace())
    )
    curriculum.apply(environment)
    assert environment.region_top_m_s == 6.0
    assert environment.parts.planner.max_hard_settings == 1
    curriculum.restore(None)  # a checkpoint without a curriculum keeps the current level
    assert curriculum.state.top_m_s == 6.0


def test_planner_draws_only_opened_worlds():
    planner = object.__new__(FeasibleEpisodePlanner)
    planner.pool = torch.zeros(6, 2)
    planner.hard_settings = torch.tensor([0.0, 3.0, 1.0, 0.0, 2.0, 5.0])
    planner.generator = torch.Generator().manual_seed(0)
    planner.max_hard_settings = None
    planner.full_pool_share = 0.0
    assert set(planner._draw_indices(400).tolist()) == set(range(6))
    planner.max_hard_settings = 1
    assert set(planner._draw_indices(400).tolist()) == {0, 2, 3}
    planner.full_pool_share = 0.25  # a quarter still draws from the whole pool
    drawn = planner._draw_indices(4000)
    hard_share = float(torch.isin(drawn, torch.tensor([1, 4, 5])).float().mean())
    assert 0.08 < hard_share < 0.17  # 0.25 x 3/6 of the pool is hard
    planner.full_pool_share = 0.0
    planner.hard_settings = torch.full((6,), 4.0)  # nothing that easy: fall back to all
    assert set(planner._draw_indices(400).tolist()) == set(range(6))
    assert planner.pool_max_hard == 4


def test_cli_logs_saves_and_resumes_the_curriculum():
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        path = _test_config(root)
        values = json.loads(path.read_text())
        values["curriculum"] = {
            "initial_top_m_s": 2.0,
            "step_m_s": 1.0,
            "tracking_error_limit_m_s": 100.0,
            "fall_rate_limit": 1.0,
            "self_contact_rate_limit": 1.0,
            "patience_updates": 1,
            "initial_max_hard": 0,
            "max_hard_cap": None,
        }
        path.write_text(json.dumps(values))
        limiter = S3Limiter(make_config(), ENV_COUNT)
        argv = ["deep.s4.train", "--config", str(path), "--zero-belief", "--steps", "1"]
        with (
            patch.object(robot_train, "MjlabBackend", FixedBackend),
            patch.object(robot_train, "load_limiter", return_value=limiter),
            patch.object(sys, "argv", argv),
        ):
            assert main() == 0
            first = torch.load(root / "out/latest.pt", weights_only=True)["curriculum"]
            argv.extend(("--resume", str(root / "out/latest.pt")))
            assert main() == 0
        rows = [json.loads(line) for line in (root / "out/metrics.jsonl").read_text().splitlines()]
        final = torch.load(root / "out/latest.pt", weights_only=True)["curriculum"]
    tracked = rows[0]["speed_tracking_mae_m_s"].get(band_holding(2.0))
    assert rows[0]["curriculum_top_m_s"] == (3.0 if tracked is not None else 2.0)
    assert first["top_m_s"] == rows[0]["curriculum_top_m_s"]
    assert final["last_step_update"] >= first["last_step_update"]  # resumed, not restarted
    assert rows[1]["curriculum_top_m_s"] >= rows[0]["curriculum_top_m_s"]


def test_dash_stage_switches_band_weights_only_at_full_speed():
    dash = (0.0, 0.0, 0.0, 0.1, 0.2, 0.7)
    config = CurriculumConfig(**{**CONFIG.__dict__, "final_band_weights": dash})
    curriculum = TrainingCurriculum(config, top_speed_m_s=10.0, pool_max_hard=0)
    sampler = JoystickCommandSampler(
        _command_config(),
        seed=0,
    )
    environment = SimpleNamespace(
        region_top_m_s=10.0,
        parts=SimpleNamespace(planner=SimpleNamespace(), command_sampler=sampler),
    )
    default_weights = sampler.band_weights
    curriculum.apply(environment)
    assert sampler.band_weights == default_weights  # top 3 m/s: not yet the dash stage
    curriculum.state.top_m_s = 10.0
    curriculum.apply(environment)
    assert sampler.band_weights == dash
    speeds = sampler._forward_speeds(4000, 10.0)
    assert float((speeds >= 8.0).float().mean()) > 0.8  # 90 % of draws in bands 8-9 and 9+


def test_strict_gates_consecutive_demote_and_axis_order():
    strict = CurriculumConfig(
        initial_top_m_s=3.0,
        step_m_s=0.5,
        tracking_error_limit_m_s=0.4,
        fall_rate_limit=0.01,
        self_contact_rate_limit=0.01,
        patience_updates=2,
        initial_max_hard=0,
        max_hard_cap=2,
        consecutive_passes=3,
        min_episode_length_ticks=120.0,
        leg_hit_rate_limit=0.002,
        min_achieved_speed_ratio=0.75,
        check_all_lower_bands=True,
        use_raw_speed_mae=True,
        demote_after_failures=2,
        axis_order="hardness_first",
    )

    def good_metrics(**overrides):
        base = {
            "speed_tracking_mae_m_s": {"0-1": 0.9, "1-3": 0.9},  # governed ignored when raw=True
            "raw_stick_speed_tracking_mae_m_s": {"0-1": 0.1, "1-3": 0.2},
            "fall_rate": 0.0,
            "self_contact_rate": 0.0,
            "mean_episode_length_ticks": 180.0,
            "cost_rates": {"C2_leg_hit": 0.001},
            "achieved_vx_p95_m_s": 2.4,  # >= 0.75 * 3.0 = 2.25
        }
        return base | overrides

    curriculum = TrainingCurriculum(strict, top_speed_m_s=6.0, pool_max_hard=5)
    assert not curriculum.passes(good_metrics(mean_episode_length_ticks=20.0))
    assert not curriculum.passes(good_metrics(cost_rates={"C2_leg_hit": 0.005}))
    assert not curriculum.passes(good_metrics(achieved_vx_p95_m_s=2.0))
    assert not curriculum.passes(
        good_metrics(raw_stick_speed_tracking_mae_m_s={"0-1": 0.6, "1-3": 0.1})
    )
    assert curriculum.passes(good_metrics())

    # Patience=2 ignores updates 0..1, then requires 3 consecutive passes (updates 2, 3, 4).
    assert not curriculum.observe(1, good_metrics())
    assert curriculum.state.pass_streak == 0
    assert not curriculum.observe(2, good_metrics())
    assert curriculum.state.pass_streak == 1
    assert not curriculum.observe(3, good_metrics(mean_episode_length_ticks=19.0))
    assert curriculum.state.pass_streak == 0 and curriculum.state.fail_streak == 1
    assert not curriculum.observe(4, good_metrics())
    assert not curriculum.observe(5, good_metrics())
    # Third consecutive pass promotes hardness first (0 -> 1).
    assert curriculum.observe(6, good_metrics())
    assert curriculum.state.max_hard == 1 and curriculum.state.top_m_s == 3.0
    assert curriculum.state.last_step_update == 6

    # Two failures after patience (updates 8, 9) demote hardness back (1 -> 0).
    assert not curriculum.observe(7, good_metrics(fall_rate=0.5))
    assert not curriculum.observe(8, good_metrics(fall_rate=0.5))
    assert curriculum.observe(9, good_metrics(fall_rate=0.5))
    assert curriculum.state.max_hard == 0 and curriculum.state.top_m_s == 3.0
    # Floor clamp: cannot demote below initial level.
    assert not curriculum.observe(11, good_metrics(fall_rate=0.5))
    assert not curriculum.observe(12, good_metrics(fall_rate=0.5))
    assert curriculum.state.max_hard == 0 and curriculum.state.top_m_s == 3.0
    values = curriculum.log_values()
    assert {
        "curriculum_top_m_s",
        "curriculum_max_hard",
        "curriculum_pass_streak",
        "curriculum_fail_streak",
        "curriculum_passed",
    }.issubset(values)

    # speed_first order raises speed before hardness when not at cap.
    speed_first = TrainingCurriculum(
        CurriculumConfig(
            **{**strict.__dict__, "axis_order": "speed_first", "consecutive_passes": 1}
        ),
        top_speed_m_s=6.0,
        pool_max_hard=5,
    )
    assert speed_first.observe(2, good_metrics())
    assert speed_first.state.top_m_s == 3.5 and speed_first.state.max_hard == 0


def test_full_pool_full_speed_and_curriculum_slice_gating():
    # 1) full_speed_mask opens 0..top_speed_m_s to full-pool robots while capping curriculum ones.
    sampler = JoystickCommandSampler(_command_config(), seed=0)
    full_mask = torch.arange(400) < 100
    max_world_speed = torch.full((400,), 11.0)
    for _ in range(2):  # exercise cached band tables on both tops
        draw = sampler.draw(max_world_speed, 3.0, full_speed_mask=full_mask)
        forward_curr = draw.velocity_commands[~full_mask, 0]
        forward_full = draw.velocity_commands[full_mask, 0]
        assert float(forward_curr.max()) <= 3.0 + 1e-5
        assert float(forward_full.max()) > 3.0

    # 2) gate_on_curriculum_slice checks curriculum_slice instead of overall batch metrics,
    #    and demotion from full speed restores base band weights.
    dash = (0.0, 0.0, 0.0, 0.1, 0.2, 0.7)
    cfg = CurriculumConfig(
        initial_top_m_s=9.0,
        step_m_s=1.0,
        tracking_error_limit_m_s=0.4,
        fall_rate_limit=0.01,
        self_contact_rate_limit=0.01,
        patience_updates=1,
        initial_max_hard=0,
        max_hard_cap=0,
        final_band_weights=dash,
        full_pool_share=0.25,
        full_pool_includes_full_speed=True,
        gate_on_curriculum_slice=True,
        demote_after_failures=2,
    )
    curriculum = TrainingCurriculum(cfg, top_speed_m_s=10.0, pool_max_hard=0)
    environment = SimpleNamespace(
        region_top_m_s=9.0,
        full_pool_includes_full_speed=False,
        parts=SimpleNamespace(planner=SimpleNamespace(), command_sampler=sampler),
    )
    base_weights = sampler.band_weights
    curriculum.apply(environment)
    assert environment.full_pool_includes_full_speed is True
    assert sampler.band_weights == base_weights

    # Overall batch fails (hard slice fell/errored), but curriculum_slice passes -> promote.
    slice_good = {
        "speed_tracking_mae_m_s": {"9+": 0.9, "8-9": 0.9},
        "fall_rate": 0.5,
        "self_contact_rate": 0.5,
        "curriculum_slice": {
            "speed_tracking_mae_m_s": {"8-9": 0.1, "9+": 0.1},
            "fall_rate": 0.0,
            "self_contact_rate": 0.0,
        },
    }
    assert curriculum.observe(1, slice_good)
    assert curriculum.state.top_m_s == 10.0
    curriculum.apply(environment)
    assert sampler.band_weights == dash

    # Curriculum slice fails -> demote back below full speed -> restores base band weights.
    slice_bad = {
        **slice_good,
        "curriculum_slice": {
            "speed_tracking_mae_m_s": {"8-9": 0.1, "9+": 0.9},
            "fall_rate": 0.5,
            "self_contact_rate": 0.0,
        },
    }
    assert not curriculum.observe(2, slice_bad)  # patience=1 -> update 2 fails streak=1
    assert curriculum.observe(3, slice_bad)  # streak=2 -> demotes 10 -> 9
    assert curriculum.state.top_m_s == 9.0
    curriculum.apply(environment)
    assert sampler.band_weights == base_weights


def test_cli_logs_curriculum_slice_when_planner_tracks_full_pool():
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        path = _test_config(root)
        values = json.loads(path.read_text())
        values["curriculum"] = {
            "initial_top_m_s": 2.0,
            "step_m_s": 1.0,
            "tracking_error_limit_m_s": 100.0,
            "fall_rate_limit": 1.0,
            "self_contact_rate_limit": 1.0,
            "patience_updates": 1,
            "initial_max_hard": 0,
            "max_hard_cap": None,
            "full_pool_share": 0.25,
            "full_pool_includes_full_speed": True,
            "gate_on_curriculum_slice": True,
        }
        path.write_text(json.dumps(values))
        limiter = S3Limiter(make_config(), ENV_COUNT)

        class SliceBackend(FixedBackend):
            pass

        orig_planner = robot_train.FeasibleEpisodePlanner

        def planner_with_full_pool(*args, **kwargs):
            p = orig_planner(*args, **kwargs)
            p.hard_settings = torch.tensor([0.0] * max(1, p.pool.shape[0] - 1) + [2.0])
            return p

        argv = ["deep.s4.train", "--config", str(path), "--zero-belief", "--steps", "1"]
        with (
            patch.object(robot_train, "MjlabBackend", SliceBackend),
            patch.object(robot_train, "FeasibleEpisodePlanner", planner_with_full_pool),
            patch.object(robot_train, "load_limiter", return_value=limiter),
            patch.object(sys, "argv", argv),
        ):
            assert main() == 0
        row = json.loads((root / "out/metrics.jsonl").read_text().splitlines()[0])
        assert "_curriculum_raw" not in row
        assert "curriculum_slice" in row and 0.0 < row["curriculum_slice"]["share"] <= 1.0


def _command_config():
    with TemporaryDirectory() as scratch:
        return load_robot_config(_test_config(Path(scratch))).commands


def test_raw_tracking_metric_grades_against_the_stick_command():
    config = CurriculumConfig(**{**CONFIG.__dict__, "use_raw_speed_mae": True})
    curriculum = TrainingCurriculum(config, top_speed_m_s=10.0, pool_max_hard=0)
    governed_only = {**_metrics(0.1, band="1-3"), "raw_stick_speed_tracking_mae_m_s": {"1-3": 2.0}}
    assert not curriculum.observe(2, governed_only)  # tracks the capped command, not the stick
    governed_only["raw_stick_speed_tracking_mae_m_s"]["1-3"] = 0.2
    assert curriculum.observe(2, governed_only)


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

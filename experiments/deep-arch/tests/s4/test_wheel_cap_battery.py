"""CPU unit tests for the 33-35 rad/s wheel speed cap battery extensions."""

import unittest
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from deep.s1.frame_layout import WHEEL_JOINTS
from deep.s3.harness.run_options import (
    OFFICIAL_WHEEL_TARGET_CLIP_RAD_S,
    WHEEL_SLICE,
    EpisodeRecordingOptions,
    apply_official_gains,
    read_wheel_target_clip_rad_s,
)
from deep.s3.harness.timeline import Phase
from deep.s3.harness.world_setup import WorldOptions
from deep.s4.battery.config import (
    WHEEL_CAP_SET,
    CommandSegment,
    WheelCapScenarios,
    WorldSettings,
)
from deep.s4.battery.config_io import load_battery_config
from deep.s4.battery.episode import (
    BatteryEpisode,
    BatteryEpisodeSettings,
    WheelSpeedPeak,
    resolve_episode_wheel_cap,
    run_battery_episode,
)
from deep.s4.battery.run_metrics import RunRules, run_record
from deep.s4.battery.runner import PolicyLabel, policy_result, run_scenarios
from deep.s4.battery.runtime import resolve_official_wheel_clip_rad_s
from deep.s4.battery.scenarios import Scenario, battery_scenarios
from deep.s4.battery.score import gate_failures
from deep.s4.battery.timeline import ScheduledTimeline
from deep.s4.battery.wheel_cap_score import wheel_cap_result
from tests.s4.battery_fixtures import SyntheticPolicy, make_config, timing_of
from tests.unittest_adapter import run_test_case


def _make_runtime(wheel_clip_rad_s: float = 45.0) -> SimpleNamespace:
    target_lo = np.full(16, -np.inf, dtype=np.float64)
    target_hi = np.full(16, np.inf, dtype=np.float64)
    target_lo[WHEEL_SLICE] = -wheel_clip_rad_s
    target_hi[WHEEL_SLICE] = wheel_clip_rad_s
    return SimpleNamespace(
        kp=np.zeros(16, dtype=np.float64),
        kd=np.zeros(16, dtype=np.float64),
        target_lo=target_lo,
        target_hi=target_hi,
        default_joint_pos=np.zeros(16, dtype=np.float64),
        ang_vel_scale=0.0,
        joint_vel_scale=0.0,
    )


def _hand_trace(
    wheel_vel_rad_s: np.ndarray,
    wheel_torque_nm: np.ndarray,
    *,
    vx_m_s: float = 3.0,
    dt_s: float = 0.1,
) -> tuple[dict, dict]:
    tick_count = len(wheel_vel_rad_s)
    time_s = np.arange(tick_count, dtype=np.float64) * dt_s
    phase = np.full(tick_count, int(Phase.TEST), dtype=int)
    phase[:2] = int(Phase.STAND)
    phase[-2:] = int(Phase.STOP_RAMP)
    joint_speed = np.zeros((tick_count, 16), dtype=np.float64)
    joint_torque = np.zeros((tick_count, 16), dtype=np.float64)
    joint_speed[:, WHEEL_JOINTS] = wheel_vel_rad_s
    joint_torque[:, WHEEL_JOINTS] = wheel_torque_nm
    trace = {
        "time_s": time_s,
        "phase": phase,
        "motion": np.column_stack(
            [np.full(tick_count, vx_m_s), np.zeros(tick_count), np.zeros(tick_count)]
        ),
        "stick": np.column_stack(
            [np.full(tick_count, vx_m_s), np.zeros(tick_count), np.zeros(tick_count)]
        ),
        "position_m": np.column_stack(
            [time_s * vx_m_s, np.zeros(tick_count), np.full(tick_count, 0.35)]
        ),
        "rpy_rad": np.zeros((tick_count, 3), dtype=np.float64),
        "leg_hit": np.zeros(tick_count, dtype=bool),
        "joint_speed_rad_s": joint_speed,
        "joint_torque_nm": joint_torque,
        "nominal_torque_ratio": np.zeros((tick_count, 16), dtype=np.float64),
    }
    row = {
        "seed": 1,
        "events": [],
        "self_contact_metrics": {
            "self_contact_ticks": 0,
            "max_normal_force_n": 0.0,
            "pair_ticks": {},
            "min_clearance_m": 0.1,
            "min_clearance_pair": None,
        },
        "phases": {"test": {}},
    }
    return row, trace


@dataclass(frozen=True)
class _EpisodeConfig:
    """Stand-in for the collection config: the episode replaces only its duration."""

    duration_s: float


class TestWheelCapBattery(unittest.TestCase):
    """Verify wheel-cap scenarios, runtime restore, dual peaks, gating and backward compat."""

    def test_cap_resolution_and_restore_across_two_scenarios(self) -> None:
        """Scenario cap overrides world cap and restores cleanly on the same worker."""
        runtime = _make_runtime(45.0)
        driver = SimpleNamespace(runtime=runtime, command_range=([-1, -1, -1], [11, 2, 2]))
        world = WorldSettings(wheel_speed_cap_rad_s=35.0, wheel_cap_model="clip")
        scenario_33 = Scenario(
            name="wheel_cap/cap33_band",
            scenario_set=WHEEL_CAP_SET,
            kind="cap_band",
            segments=(CommandSegment(duration_s=1.0, vx_m_s=3.0),),
            wheel_speed_cap_rad_s=33.0,
        )
        scenario_world = Scenario(
            name="wheel_cap/world_default",
            scenario_set=WHEEL_CAP_SET,
            kind="cap_band",
            segments=(CommandSegment(duration_s=1.0, vx_m_s=3.0),),
        )
        self.assertEqual(resolve_episode_wheel_cap(scenario_33, world), (33.0, "clip"))
        self.assertEqual(resolve_episode_wheel_cap(scenario_world, world), (35.0, "clip"))
        observed_clips: list[float | None] = []

        class _FakeRunner:
            def __init__(self, _stack, _drivers, _cfg, _rec, *, hooks, physics_probe_factory):
                self.hooks = hooks
                self.restored = False

            def run(self, *_args, **_kwargs):
                observed_clips.append(read_wheel_target_clip_rad_s(driver.runtime))
                self.hooks.samples.append({"dummy": True})
                return {"mj_warnings": {}}

            def restore(self) -> None:
                self.restored = True

        config = make_config(world=world)
        env = SimpleNamespace(
            stack=None,
            driver=driver,
            config=_EpisodeConfig(duration_s=0.0),
            scene_tag="flat",
            timing=timing_of(config),
            world_options=WorldOptions(sensor_noise="off"),
            recording=EpisodeRecordingOptions(),
        )
        settings = BatteryEpisodeSettings(
            world=world, command_ramp_m_s2=None, stance_clearance_m=0.3
        )
        with (
            patch("deep.s4.battery.episode.EpisodeRunner", _FakeRunner),
            patch("deep.s4.battery.episode.parameters", return_value={}),
            patch("deep.s4.battery.episode.run_result", side_effect=lambda _h, rec, _w, _c: rec),
        ):
            rec_a = run_battery_episode(env, scenario_33, 1, settings)
            self.assertEqual(read_wheel_target_clip_rad_s(driver.runtime), 45.0)
            rec_b = run_battery_episode(env, scenario_world, 2, settings)
            self.assertEqual(read_wheel_target_clip_rad_s(driver.runtime), 45.0)
        self.assertEqual(observed_clips, [33.0, 35.0])
        self.assertEqual(rec_a["wheel_speed_cap_rad_s"], 33.0)
        self.assertEqual(rec_b["wheel_speed_cap_rad_s"], 35.0)

    def test_official_gains_does_not_reset_tighter_deploy_clip(self) -> None:
        """A 33 rad/s deploy clip stays 33 under official gains; uncapped still clamps to 45."""
        self.assertEqual(resolve_official_wheel_clip_rad_s(33.0, None), 33.0)
        self.assertEqual(resolve_official_wheel_clip_rad_s(45.0, None), 45.0)
        self.assertEqual(resolve_official_wheel_clip_rad_s(None, None), 45.0)
        self.assertEqual(resolve_official_wheel_clip_rad_s(33.0, 35.0), 35.0)
        runtime = _make_runtime(33.0)
        deploy_clip = read_wheel_target_clip_rad_s(runtime)
        apply_official_gains(runtime, resolve_official_wheel_clip_rad_s(deploy_clip, None))
        self.assertEqual(read_wheel_target_clip_rad_s(runtime), 33.0)
        self.assertLess(read_wheel_target_clip_rad_s(runtime), OFFICIAL_WHEEL_TARGET_CLIP_RAD_S)

    def test_dual_wheel_peaks_whole_run_and_backdriven_downhill(self) -> None:
        """Both actual and motor-driven peaks are recorded over all phases and diverge downhill."""
        tick_count = 12
        wheel_vel = np.full((tick_count, 4), 25.0, dtype=np.float64)
        wheel_torque = np.full((tick_count, 4), 2.0, dtype=np.float64)
        # Launch spike outside settled speed window (motor driving at 32.0 rad/s).
        wheel_vel[2, 0] = 32.0
        wheel_torque[2, 0] = 3.0
        # Downhill backdrive (speed +41.0 rad/s, braking torque -4.0 N*m -> opposite sign).
        wheel_vel[10, 1] = 41.0
        wheel_torque[10, 1] = -4.0
        row, trace = _hand_trace(wheel_vel, wheel_torque)
        scenario = Scenario(
            name="wheel_cap/cap33_slope_+25deg_vx_-6",
            scenario_set=WHEEL_CAP_SET,
            kind="cap_slope",
            segments=(CommandSegment(duration_s=0.8, vx_m_s=3.0),),
            wheel_speed_cap_rad_s=33.0,
        )
        rules = RunRules(tilt_limit_rad=1.0, speed_window_skip_s=0.5, near_miss_clearance_m=0.03)
        record = run_record(row, trace, scenario, rules)
        self.assertAlmostEqual(record["peak_wheel_speed_rad_s"], 41.0)
        self.assertAlmostEqual(record["peak_motor_driven_wheel_speed_rad_s"], 32.0)
        self.assertEqual(record["peak_wheel_speed_phase"], "STOP_RAMP")
        self.assertAlmostEqual(record["wheel_over_cap_margin_rad_s"], 8.0)
        self.assertAlmostEqual(record["wheel_motor_driven_over_cap_margin_rad_s"], -1.0)
        # Verify physics-step probe computes both peaks identically.
        probe = WheelSpeedPeak()
        probe.bind(SimpleNamespace(index=SimpleNamespace(dof_idx=list(range(16)))))
        qvel = np.zeros(16)
        qfrc = np.zeros(16)
        qvel[list(WHEEL_JOINTS)] = [32.0, 20.0, 20.0, 20.0]
        qfrc[list(WHEEL_JOINTS)] = [3.0, 1.0, 1.0, 1.0]
        probe.read(None, SimpleNamespace(qvel=qvel, qfrc_actuator=qfrc))
        qvel[list(WHEEL_JOINTS)] = [20.0, 41.0, 20.0, 20.0]
        qfrc[list(WHEEL_JOINTS)] = [1.0, -4.0, 1.0, 1.0]
        probe.read(None, SimpleNamespace(qvel=qvel, qfrc_actuator=qfrc))
        self.assertAlmostEqual(probe.peak_rad_s, 41.0)
        self.assertAlmostEqual(probe.peak_motor_driven_rad_s, 32.0)

    def test_wheel_speed_gate_on_off_and_metric_choice(self) -> None:
        """Gate respects off default, actual vs motor_driven choice, tolerance and 45 ref skip."""
        base_score = make_config().score
        cap33_backdriven = {
            "scenario": "wheel_cap/cap33_downhill",
            "scenario_set": WHEEL_CAP_SET,
            "seed": 1,
            "fell": False,
            "harness_fall_events": 0,
            "leg_hit_events": 0,
            "leg_hit_ticks": 0,
            "self_contact_ticks": 0,
            "wheel_speed_cap_rad_s": 33.0,
            "peak_wheel_speed_rad_s": 37.0,
            "peak_motor_driven_wheel_speed_rad_s": 32.5,
        }
        ref45_run = {
            **cap33_backdriven,
            "scenario": "wheel_cap/cap45_band",
            "wheel_speed_cap_rad_s": 45.0,
            "peak_wheel_speed_rad_s": 43.0,
            "peak_motor_driven_wheel_speed_rad_s": 42.0,
        }
        # Default gate is off.
        self.assertEqual(gate_failures([cap33_backdriven, ref45_run], [], base_score), [])
        # Per-scenario gate on actual fails 37 > 33, passes on motor_driven (32.5 <= 33).
        actual_rules = replace(
            base_score, is_wheel_speed_gated=True, wheel_speed_gate_metric="actual"
        )
        driven_rules = replace(
            base_score, is_wheel_speed_gated=True, wheel_speed_gate_metric="motor_driven"
        )
        self.assertEqual(len(gate_failures([cap33_backdriven, ref45_run], [], actual_rules)), 1)
        self.assertEqual(gate_failures([cap33_backdriven, ref45_run], [], driven_rules), [])
        # Global gate 33 skips the 45 rad/s reference run and honours tolerance.
        global_rules = replace(
            base_score, wheel_speed_gate_rad_s=33.0, wheel_speed_gate_metric="actual"
        )
        self.assertEqual(len(gate_failures([cap33_backdriven, ref45_run], [], global_rules)), 1)
        tol_rules = replace(global_rules, wheel_speed_gate_tolerance_rad_s=4.0)
        self.assertEqual(gate_failures([cap33_backdriven, ref45_run], [], tol_rules), [])

    def test_lateral_vy_command_propagates(self) -> None:
        """Non-zero CommandSegment.vy_m_s reaches BatteryEpisode.command()."""
        config = make_config()
        scenario = Scenario(
            name="wheel_cap/cap33_lateral",
            scenario_set=WHEEL_CAP_SET,
            kind="cap_lateral",
            segments=(CommandSegment(duration_s=2.0, vx_m_s=3.0, vy_m_s=1.5),),
        )
        timeline = ScheduledTimeline(
            scenario.cell(config.world),
            scenario.segments,
            timing_of(config),
            command_ramp_m_s2=None,
        )
        driver = SimpleNamespace(runtime=_make_runtime(), command_range=([-1, -2, -2], [11, 2, 2]))
        episode = BatteryEpisode(
            timeline, driver, WorldOptions(), EpisodeRecordingOptions(), (None, False)
        )
        command = episode.command(timeline.test_start_s + 0.1)
        np.testing.assert_allclose(command, [3.0, 1.5, 0.0])

    def test_wheel_cap_scenario_expansion_counts_match_design(self) -> None:
        """Expansion counts match design section 1.2 for both downhill modes and long_run."""
        expected_short = {
            "cap_band": 28,
            "cap_dash": 4,
            "cap_launch_brake": 4,
            "cap_slope": 14,
            "cap_payload": 4,
            "cap_turn": 3,
            "cap_lateral": 2,
            "cap_push": 3,
        }
        for include_forward in (False, True):
            cfg = make_config(
                scenario_sets=(WHEEL_CAP_SET,),
                wheel_cap=WheelCapScenarios(include_downhill_forward=include_forward),
            )
            scenarios = battery_scenarios(cfg, vx_max_m_s=11.0)
            self.assertEqual(len(scenarios), 62)
            self.assertEqual(dict(Counter(s.kind for s in scenarios)), expected_short)
            if not include_forward:
                self.assertTrue(all(s.slope_deg >= 0.0 for s in scenarios))
        cfg_long = make_config(
            scenario_sets=(WHEEL_CAP_SET,), wheel_cap=WheelCapScenarios(include_long_run=True)
        )
        self.assertEqual(len(battery_scenarios(cfg_long, vx_max_m_s=11.0)), 63)
        loaded = load_battery_config(
            Path(__file__).resolve().parents[2] / "deep/s4/battery/battery_wheel_cap.json"
        )
        self.assertEqual(len(battery_scenarios(loaded, vx_max_m_s=11.0)), 62)

    def test_default_config_unchanged_and_wheel_cap_speed_loss(self) -> None:
        """Default config keeps old results; wheel_cap computes the paired speed loss."""
        config = make_config()
        policy = SyntheticPolicy(gain=0.9, top_m_s=8.0)
        scenarios = battery_scenarios(config, vx_max_m_s=8.0)
        records = run_scenarios(scenarios, lambda sc, sd: policy(sc, sd, config), config)
        result = policy_result(
            PolicyLabel(policy="p", arm="a", training_seed="0"), records, [], config
        )
        self.assertNotIn("wheel_cap", result)
        self.assertTrue(result["d77"]["gate_pass"])
        # 7.22 m/s: the same fixture run through the battery code before this change.
        self.assertAlmostEqual(result["d77"]["top_speed_m_s"], 7.22, places=2)
        # Paired speed loss on synthetic cap 33 vs 45 records.
        cap_cfg = make_config(scenario_sets=(WHEEL_CAP_SET,), wheel_cap=WheelCapScenarios())
        cap_records = []
        for cap, vx in ((33.0, 5.0), (45.0, 6.0)):
            for seed_idx in (0, 1):
                cap_records.append(
                    {
                        "scenario": f"wheel_cap/cap{cap:g}_dash",
                        "scenario_set": WHEEL_CAP_SET,
                        "kind": "cap_dash",
                        "command_m_s": 11.0,
                        "band": "9+",
                        "seed": seed_idx,
                        "seed_index": seed_idx,
                        "fell": False,
                        "harness_fall_events": 0,
                        "leg_hit_events": 0,
                        "leg_hit_ticks": 0,
                        "self_contact_ticks": 0,
                        "wheel_speed_cap_rad_s": cap,
                        "peak_wheel_speed_rad_s": cap - 0.5,
                        "peak_motor_driven_wheel_speed_rad_s": cap - 1.0,
                        "mean_vx_m_s": vx + 0.1 * seed_idx,
                        "peak_vx_m_s": vx + 0.5,
                        "sustained_peak_vx_m_s": vx + 0.3,
                        "vx_error_rms_m_s": 1.0,
                        "time_to_100m_s": 100.0 / vx,
                        "projected_100m_time_s": 100.0 / vx,
                    }
                )
        summary = wheel_cap_result(cap_records, cap_cfg.score)
        self.assertAlmostEqual(summary["loss_vs_45"]["33"]["delta_mean_speed_m_s"], -1.0)
        self.assertAlmostEqual(summary["loss_vs_45"]["33"]["delta_100m_time_s"], 20.0 - 100.0 / 6.0)


def run(_output_dir: Path | None = None) -> list[tuple[str, str, str]]:
    """Run the checks under the repo runner (tests/run_all.py)."""
    return run_test_case(TestWheelCapBattery)


if __name__ == "__main__":
    unittest.main()

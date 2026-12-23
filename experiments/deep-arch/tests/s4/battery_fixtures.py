"""Synthetic battery configs and episodes (test values, not design numbers)."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from deep.s3.harness.episode import EpisodeResult
from deep.s3.harness.run_options import EpisodeRecordingOptions
from deep.s3.harness.timeline import Phase, Timing
from deep.s3.harness.world_setup import WorldOptions
from deep.s4.battery.config import BatteryConfig
from deep.s4.battery.config_io import battery_config_from_dict
from deep.s4.battery.episode import BatteryEpisode
from deep.s4.battery.scenarios import Scenario
from deep.s4.battery.timeline import ScheduledTimeline

CONFIG_VALUES = {
    "timing": {
        "stand_s": 0.5,
        "stop_ramp_m_s2": 4.0,
        "standstill_s": 0.4,
        "command_ramp_m_s2": None,
        "speed_window_skip_s": 0.5,
    },
    "world": {
        "grip": 0.8,
        "delay_level": "zero",
        "sensor_noise": "off",
        "is_command_clipped": False,
    },
    "d77": {
        "band_commands_m_s": [0.5, 2.0, 4.0],
        "high_command_step_m_s": 1.0,
        "command_duration_s": 2.0,
        "long_run_pattern": [
            {"duration_s": 20.0, "vx_m_s": 3.0},
            {"duration_s": 10.0, "vx_m_s": 0.0},
        ],
    },
    "organiser": {
        "command_duration_s": 2.0,
        "pushes": [
            {
                "force_n": 150.0,
                "direction": "forward",
                "start_after_command_s": 1.0,
                "duration_s": 0.2,
            },
            {
                "force_n": 150.0,
                "direction": "sideways",
                "start_after_command_s": 1.0,
                "duration_s": 0.2,
            },
        ],
    },
    "score": {
        "tilt_limit_rad": 1.0,
        "is_self_contact_gated": False,
        "are_lines_gated": False,
        "band_vx_error_max_m_s": {"0-1": 0.5, "1-3": 0.5},
        "metric_max": {},
        "score_order": "weighted",
        "top_speed_weight": 0.5,
        "mean_speed_weight": 0.5,
    },
    "compare": {"bootstrap_count": 200, "bootstrap_seed": 7},
    "episode_seed_count": 2,
    "line_seed_count": 0,
    "scenario_sets": ["d77", "long_run", "organiser_2026_11_30"],
}


def make_config(**changes: object) -> BatteryConfig:
    """Return the synthetic config, with top-level fields replaced by ``changes``."""
    return replace(battery_config_from_dict(CONFIG_VALUES), **changes)


def timing_of(config: BatteryConfig) -> Timing:
    """Return the S3 timing a battery runtime builds from the config."""
    return Timing(
        stand_s=config.timing.stand_s,
        ramp_m_s2=config.timing.stop_ramp_m_s2,
        standstill_s=config.timing.standstill_s,
    )


def _sample(time_s: float, stick, speed_m_s: float, tilt_rad: float) -> dict:
    return {
        "time_s": time_s,
        "phase": int(stick.phase),
        "stick": np.array([stick.speed_m_s, 0.0, stick.yaw_rad_s]),
        "position_m": np.array([time_s * speed_m_s, 0.0, 0.0]),
        "sent_action": np.zeros(16),
        "motion": np.array([speed_m_s, 0.0, 0.0]),
        "base_clearance_m": 0.35,
        "rpy_rad": np.array([0.0, tilt_rad, 0.0]),
        "body_rate_rad_s": np.zeros(3),
        "front_clearance_m": 0.2,
        "joint_position_rad": np.zeros(16),
        "front_wheel_minus_com_m": 0.25,
        "pair_distance_m": 0.215,
        "joint_speed_rad_s": np.zeros(16),
        "joint_torque_nm": np.zeros(16),
        "nominal_torque_ratio": np.zeros(16),
        "lower_torque_ratio": np.zeros(16),
        "slip_m_s": np.zeros(4, np.float32),
        "fall": False,
        "fall_tilt": False,
        "fall_low_height": False,
        "leg_hit": False,
        "off_terrain": False,
        "contact_force_n": 0.0,
        "self_contact_count": 0,
        "self_contact_force_n": 0.0,
        "self_clearance_m": 0.1,
    }


class SyntheticPolicy:
    """Speed = ``gain`` x command, capped at ``top_m_s``; tips over on slopes >= ``tip_slope_deg``.

    Flat runs at a command of ``contact_command_m_s`` touch a calf on a hip.
    """

    def __init__(self, gain: float, top_m_s: float, *, tip_slope_deg: float = 90.0) -> None:
        self.gain, self.top_m_s, self.tip_slope_deg = gain, top_m_s, tip_slope_deg
        self.contact_command_m_s = 11.0

    def __call__(self, scenario: Scenario, seed: int, config: BatteryConfig) -> EpisodeResult:
        """Return a synthetic S3 episode result for one scenario and seed."""
        timeline = ScheduledTimeline(
            scenario.cell(config.world),
            scenario.segments,
            timing_of(config),
            command_ramp_m_s2=config.timing.command_ramp_m_s2,
        )
        driver = SimpleNamespace(runtime=SimpleNamespace(default_joint_pos=np.zeros(16)))
        hooks = BatteryEpisode(
            timeline, driver, WorldOptions(), EpisodeRecordingOptions(), (None, True)
        )
        hooks.script = SimpleNamespace(seam_x_m=None)
        noise = (seed % 7) * 0.01
        for tick_index in range(100_000):
            time_s = tick_index * 0.02
            stick = timeline.tick(time_s, 0)
            if stick is None:
                break
            speed_m_s = min(self.gain * stick.speed_m_s, self.top_m_s) + noise
            is_tipping = scenario.slope_deg >= self.tip_slope_deg and stick.phase == Phase.TEST
            sample = _sample(time_s, stick, speed_m_s, 2.6 if is_tipping else 0.0)
            touches = stick.phase == Phase.TEST and stick.speed_m_s == self.contact_command_m_s
            if touches and scenario.kind == "flat":
                sample |= {"self_contact_count": 1, "self_contact_force_n": 20.0}
                sample["self_clearance_m"] = -0.001
            hooks.samples.append(sample)
            hooks.pairs.append([])
            hooks.self_contact_pairs.append(["RR_calf | RR_hip"] if touches else [])
            hooks.self_clearance_pairs.append("RR_calf | RR_hip")
        result = hooks.result({"period_s": 0.02, "mass_kg": 20.0}, 0.35)
        return EpisodeResult(result.row | {"seed": seed}, result.trace)

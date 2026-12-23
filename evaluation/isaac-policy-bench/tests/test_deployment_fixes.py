"""Pure-Python unit tests for deployment-readiness fixes in isaac-policy-bench (no simulator/GPU required)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from core import actuator, deploy_wrapper, environment, episode, metrics, obs, perturb, scenarios  # noqa: E402
import bench_report  # noqa: E402
import factor_sweep  # noqa: E402

FIELD = yaml.safe_load((ROOT / "configs/field.yaml").read_text())
RUN = yaml.safe_load((ROOT / "configs/run.yaml").read_text())
ENV_YAML = ROOT / "configs/environment.yaml"


def _mock_robot_cfg() -> dict:
    names = [f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
    kinds = ["hip", "thigh", "calf", "wheel"] * 4
    return {
        "observation": {
            "order": ["velocity_commands", "base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel", "last_action", "pose_commands"],
            "dims": {"velocity_commands": 3, "base_ang_vel": 3, "projected_gravity": 3, "joint_pos_rel": 16, "joint_vel_rel": 16, "last_action": 16, "pose_commands": 3},
            "history_size": 6,
            "scales": {"base_ang_vel": 0.25, "joint_vel_rel": 0.05},
            "clip": 100.0,
            "backfill_first_frame": True,
        },
        "joints": {
            "names": names,
            "kind": kinds,
            "default_pos": [0.0, 0.65, -1.44, 0.0] * 4,
            "kp": [40.0, 40.0, 40.0, 0.0] * 4,
            "kd": [1.0, 1.0, 1.0, 0.5] * 4,
            "effort": [40.0, 40.0, 80.0, 14.0] * 4,
            "saturation": [40.0, 40.0, 80.0, 14.0] * 4,
            "velocity_limit": [19.0, 19.0, 9.5, 45.0] * 4,
            "position_limits": {n: ([-0.5, 0.5] if "hip" in n else [-1.0, 2.0] if "thigh" in n else [-2.6, -0.86] if "calf" in n else None) for n in names},
            "mjcf_damping": {n: 0.0 for n in names},
            "mjcf_frictionloss": {n: 0.0 for n in names},
        },
        "action": {
            "scale": [0.125, 0.25, 0.25, 5.0] * 4,
            "raw_clip": 100.0,
            "wheel_target_clip": [-45.0, 45.0],
        },
    }


class MockBackend:
    """Minimal pure-Python Backend recording torques, wrenches, and advancing time at dt = 1 ms."""

    explicit_passive = False
    native_rolling_friction = False

    def __init__(self, dt=0.001, wheel_z=0.086, loads=None, vx=0.0, y_drift_rate=0.0, finish_speed=5.0, fall_after_finish=False):
        self.dt = dt
        self.t = 0.0
        self.mass = 22.914
        self._wheel_z = wheel_z
        self._loads = loads
        self._vx = vx
        self._y_drift_rate = y_drift_rate
        self._finish_speed = finish_speed
        self._fall_after_finish = fall_after_finish
        self.x = 0.0
        self.y = 0.0
        self.z = 0.45
        self.tilt_rad = 0.0
        self.dq = np.zeros(16)
        self.torques: list[np.ndarray] = []
        self.wheel_forces: list[np.ndarray] = []
        self.wheel_torques: list[np.ndarray] = []
        self.reset_args = None

    @property
    def time(self) -> float:
        return self.t

    def reset(self, spawn_xy, slope_deg, static_friction, dynamic_friction, restitution, mass_err_kg, com_err_m, ground_z=0.0):
        self.t = 0.0
        self.x, self.y = float(spawn_xy[0]), float(spawn_xy[1])
        self.z = 0.45 + ground_z
        self.tilt_rad = 0.0
        self.mass = 22.914 + float(mass_err_kg)
        self.reset_args = {"mass_err_kg": float(mass_err_kg), "com_err_m": np.asarray(com_err_m).copy()}

    def state(self):
        # Encode exact simulation time in q[0] so obs delay tests can verify sub-policy-step timing
        q = np.zeros(16)
        q[0] = self.t
        quat = np.array([np.cos(self.tilt_rad / 2.0), np.sin(self.tilt_rad / 2.0), 0.0, 0.0])
        wp = np.array([[self.x, self.y, self._wheel_z]] * 4)
        wv = np.array([[self._vx, 0.0, 0.0]] * 4)
        ww = np.array([[0.0, 20.0, 0.0]] * 4)
        return {
            "q": q, "dq": self.dq.copy(), "quat_wxyz": quat,
            "ang_vel_world": np.zeros(3), "lin_vel_world": np.array([self._vx, self._y_drift_rate, 0.0]),
            "pos": np.array([self.x, self.y, self.z]),
            "wheel_pos": wp, "wheel_vel": wv, "wheel_angvel": ww,
        }

    def wheel_normal_loads(self):
        return None if self._loads is None else np.asarray(self._loads, dtype=np.float64)

    def apply_torque(self, tau16):
        self.torques.append(np.asarray(tau16, dtype=np.float64).copy())

    def apply_wheel_wrench(self, f43, t43):
        self.wheel_forces.append(np.asarray(f43, dtype=np.float64).copy())
        self.wheel_torques.append(np.asarray(t43, dtype=np.float64).copy())

    def step(self):
        self.t += self.dt
        self.x += self._vx * self.dt
        self.y += self._y_drift_rate * self.dt
        if self._fall_after_finish and self.x >= 50.5:
            self.tilt_rad = np.deg2rad(75.0)
        elif self.x >= 50.0 and self._finish_speed == 0.0:
            self._vx = 0.0

    def add_base_velocity(self, dv3):
        pass


class RecordingPolicy:
    def __init__(self, out_action=None):
        self.obs_seen = []
        self.out_action = np.zeros(16) if out_action is None else np.asarray(out_action, dtype=np.float64)

    def reset(self):
        self.obs_seen.clear()

    def act(self, obs_vec):
        self.obs_seen.append(np.asarray(obs_vec, dtype=np.float64).copy())
        return self.out_action.copy()


def _ep(dur=0.2, dash=False, payload_kg=0.0, material="mud", ground_models=None):
    tl = scenarios.compile_schedule([{"cmd": [2.0, 0.0, 0.0], "dur": dur, "until_finish": dash}])
    return {
        "scenario": "dash_100m" if dash else "test", "label": "t", "vars": {},
        "material": material, "overrides": {}, "slope_deg": 0.0,
        "payload_kg": payload_kg, "payload_com_z_m": 0.05,
        "ground_models": ground_models or {k: False for k in scenarios.GROUND_MODEL_KEYS},
        "dash": dash, "timeline": tl,
    }


def test_obs_delay_is_exact_1ms_not_20x_policy_steps():
    """Regression test for the 20x state_ring bug: 10 ms obs_delay must delay by 10 ms (0.010 s), not 200 ms."""
    rob = _mock_robot_cfg()
    c = obs.Contract(rob)
    lim = actuator.ActuatorLimits(c.kind, c.effort, rob["joints"]["saturation"], rob["joints"]["velocity_limit"])
    run_cfg = {**RUN, "physics": {"dt": 0.001, "decimation": 20}, "brake_after_finish": False}
    # q[0] encodes backend.t; in term-major 6-frame history, newest joint_pos_rel[0] is at offset 9*6 + 5*16 = 134
    q0_idx = (3 + 3 + 3) * 6 + 5 * 16
    for delay_ms in (0, 5, 10, 20):
        be = MockBackend(dt=0.001)
        pol = RecordingPolicy()
        prof = "ideal" if delay_ms == 0 else f"one:obs_delay_ms={delay_ms}"
        episode.run_episode(be, pol, c, lim, _ep(dur=0.12), prof, 0, run_cfg, FIELD)
        # Check step k=4 (t = 80 ms): observed q[0] should be t - delay_ms/1000
        t_step = 4 * 0.020
        obs_t = float(pol.obs_seen[4][q0_idx])
        assert abs((t_step - obs_t) - delay_ms / 1000.0) < 1e-6, (delay_ms, t_step, obs_t)


def test_airborne_wheels_get_zero_ground_forces_even_when_loads_none():
    """In Isaac Sim (loads=None fallback) or with N=0, airborne wheels must NOT receive rolling, mud, suction, or sinkage forces."""
    rob = _mock_robot_cfg()
    c = obs.Contract(rob)
    lim = actuator.ActuatorLimits(c.kind, c.effort, rob["joints"]["saturation"], rob["joints"]["velocity_limit"])
    run_cfg = {**RUN, "physics": {"dt": 0.001, "decimation": 20}, "brake_after_finish": False}
    gm = {k: True for k in scenarios.GROUND_MODEL_KEYS}

    be_air = MockBackend(dt=0.001, wheel_z=0.30, loads=None, vx=5.0)       # 0.30 - 0.086 = 0.214 m airborne
    be_air.dq[c.is_wheel] = 20.0
    episode.run_episode(be_air, RecordingPolicy(), c, lim, _ep(dur=0.06, material="mud", ground_models=gm), "ideal", 0, run_cfg, FIELD)
    assert np.allclose(be_air.wheel_forces, 0.0) and np.allclose(be_air.wheel_torques, 0.0)

    be_gnd = MockBackend(dt=0.001, wheel_z=0.086, loads=None, vx=5.0)      # on the ground
    be_gnd.dq[c.is_wheel] = 20.0
    episode.run_episode(be_gnd, RecordingPolicy(), c, lim, _ep(dur=0.06, material="mud", ground_models=gm), "ideal", 0, run_cfg, FIELD)
    rr_diff = np.max(np.abs(np.asarray(be_gnd.torques)[:, c.is_wheel] - np.asarray(be_air.torques)[:, c.is_wheel]))
    assert np.max(np.abs(be_gnd.wheel_forces)) > 1.0 and rr_diff > 0.1


def test_battery_sag_not_double_counted_with_env_battery():
    rob = _mock_robot_cfg()
    c = obs.Contract(rob)
    lim = actuator.ActuatorLimits(c.kind, c.effort, rob["joints"]["saturation"], rob["joints"]["velocity_limit"])
    run_cfg = {**RUN, "physics": {"dt": 0.001, "decimation": 20}, "brake_after_finish": False}
    env_bat = environment.Environment(environment.load_config(ENV_YAML, None, {"battery.enabled": True}), FIELD)
    # Large target on hip joint to saturate torque at limit; compare battery_sag=0 vs battery_sag=0.5 when env.battery is ON
    pol_a, pol_b = RecordingPolicy(np.full(16, 10.0)), RecordingPolicy(np.full(16, 10.0))
    be_a, be_b = MockBackend(dt=0.001), MockBackend(dt=0.001)
    episode.run_episode(be_a, pol_a, c, lim, _ep(dur=0.04, material="baseline"), "one:battery_sag=0.0", 0, run_cfg, FIELD, env=env_bat)
    episode.run_episode(be_b, pol_b, c, lim, _ep(dur=0.04, material="baseline"), "one:battery_sag=0.5", 0, run_cfg, FIELD, env=env_bat)
    assert np.allclose(be_a.torques[-1], be_b.torques[-1])


def test_brake_after_finish_catches_braking_falls_and_lane_drift():
    rob = _mock_robot_cfg()
    c = obs.Contract(rob)
    lim = actuator.ActuatorLimits(c.kind, c.effort, rob["joints"]["saturation"], rob["joints"]["velocity_limit"])
    run_cfg = {**RUN, "physics": {"dt": 0.001, "decimation": 20}, "brake_after_finish": True,
               "record": {**RUN["record"], "after_fall_s": 0.06, "stop_timeout_s": 0.2}}
    # Robot crosses x=50 in ~1 s, drifts y > 1.0 m, then falls during braking at x >= 50.5
    be = MockBackend(dt=0.001, vx=105.0, y_drift_rate=1.5, fall_after_finish=True)
    res = episode.run_episode(be, RecordingPolicy(), c, lim, _ep(dur=1.5, dash=True, material="baseline"), "ideal", 0, run_cfg, FIELD, post_roll=None)
    m = res["metrics"]
    assert m["finished_course"] is True
    assert m["fell"] is False
    assert m["fell_after_finish"] is True
    assert m["lane_violation"] is True and m["max_abs_y_m"] > 0.61


def test_deploy_wrapper_guards_nan_soft_limits_slew_arming_and_estop():
    rob = _mock_robot_cfg()
    c = obs.Contract(rob)
    w = deploy_wrapper.DeployWrapper(c, rob["joints"]["position_limits"], {
        "enabled": True, "arming_lockout_s": 2.0, "max_action_delta": 1.0,
        "soft_limit_margin_rad": 0.05, "estop_tilt_deg": 65.0,
    })
    assert np.allclose(w.filter_command(0.5, np.array([5.0, 0.0, 0.0])), 0.0)
    assert w.arming_locked_steps == 1
    assert np.allclose(w.filter_command(2.5, np.array([5.0, 0.0, 0.0])), [5.0, 0.0, 0.0])

    # Slew limit
    a0 = w.filter_raw_action(np.zeros(16))
    a1 = w.filter_raw_action(np.full(16, 5.0))
    assert np.allclose(a0, 0.0) and np.allclose(a1, 1.0) and w.slew_clips == 1

    # Soft limits on legs, wheels untouched
    tgt = np.full(16, 10.0)
    cl = w.filter_targets(tgt)
    assert cl[0] == pytest.approx(0.45) and cl[3] == 10.0 and w.soft_limit_clips == 1

    # NaN trips safe damping
    bad = np.zeros(16); bad[2] = np.nan
    assert np.allclose(w.filter_raw_action(bad), 0.0) and w.tripped and w.nan_trips == 1
    assert np.allclose(w.safe_torque(np.ones(16))[:4], [-2.0, -2.0, -2.0, -1.0])


def test_new_perturb_knobs_and_sensor_corruption():
    W = np.array([0, 0, 0, 1] * 4, bool)
    nom = perturb.make_profile("nominal", 7, W)
    assert nom.proj_grav_noise > 0.0 and nom.imu_accel_leak > 0.0
    assert np.any(nom.joint_pos_bias[~W] != 0.0) and np.all(nom.joint_pos_bias[W] == 0.0)
    assert nom.torque_lag_s >= 0.0 and nom.pd_vel_lpf_hz >= 80.0 and nom.backlash_rad >= 0.0
    sc = perturb.SensorCorruptor(nom, 7, is_wheel=W)
    _, g_corrupt, _, _ = sc(np.zeros(3), np.array([0.0, 0.0, -1.0]), np.zeros(16), np.zeros(16), lin_accel_b=np.array([8.0, 0.0, 0.0]))
    assert abs(np.linalg.norm(g_corrupt) - 1.0) < 1e-6
    assert not np.allclose(g_corrupt, nom.tilt_rot @ np.array([0.0, 0.0, -1.0]))
    # Backlash deadband suppresses tiny leg errors
    tau = actuator.torque_law(np.zeros(16), np.zeros(16), np.full(16, 0.005), np.full(16, 40.0), np.zeros(16), W, backlash_rad=0.01)
    assert np.allclose(tau[~W], 0.0)
    # Every factor_sweep key stays synced
    for k in factor_sweep.FACTORS:
        assert k in perturb.ONE_KEYS and k in factor_sweep.NEUTRAL and k in factor_sweep.NOMINAL_DELTA


def test_field_yaml_materials_parse_as_floats():
    from core import ground
    for name, d in FIELD["materials"].items():
        m = ground.material_from_dict(name, dict(d))
        assert isinstance(m.sinkage_k, float) and isinstance(m.compliant_stiffness, float)





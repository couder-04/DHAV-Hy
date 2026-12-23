import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from sensors import Accelerometer, HardwareIO, SensorModel, vib_from_speed

XT = Path(__file__).resolve().parents[3]
CFG = yaml.safe_load((XT / "dark" / "submission" / "deploy.yaml").read_text())
UP = np.array([1.0, 0.0, 0.0, 0.0])
STILL_ACC = np.array([0.0, 0.0, 9.81])         # level and stationary: the accelerometer reads 1 g straight up


def _true():
    rng = np.random.default_rng(0)
    return rng.normal(size=16).astype(np.float32), rng.normal(size=16).astype(np.float32), UP.copy(), \
        np.array([0.1, -0.2, 0.3], np.float32)


def _grav(quat_wxyz):
    w, x, y, z = quat_wxyz
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R.T @ np.array([0.0, 0.0, -1.0])


def test_clean_is_identity():
    m = SensorModel("clean", CFG, seed=1)
    t = _true()
    for a, b in zip(m.apply(*t), t):
        np.testing.assert_array_equal(a, b)


UNIFORM_GYRO = {**CFG, "observations": [
    {**o, "noise": {"type": "UniformNoiseCfg", "n_min": -0.2, "n_max": 0.2}} if o["name"] == "base_ang_vel" else o
    for o in CFG["observations"]]}


def test_train_noise_within_deploy_ranges():
    m = SensorModel("train", UNIFORM_GYRO, seed=2)
    q0, dq0, quat0, g0 = _true()
    eq, edq, eg = [], [], []
    for _ in range(5000):
        q, dq, quat, g = m.apply(q0, dq0, quat0, g0)
        eq.append(q - q0); edq.append(dq - dq0); eg.append(g - g0)
    eq, edq, eg = map(np.array, (eq, edq, eg))
    assert np.abs(eg).max() <= 0.2 + 1e-5 and np.abs(eg).max() > 0.15
    assert np.abs(edq).max() <= 0.5 + 1e-5 and np.abs(edq).max() > 0.4
    assert np.abs(eq).max() <= 0.01 + 1e-6 and np.abs(eq).max() > 0.008
    assert abs(eg.mean()) < 0.01 and abs(edq.mean()) < 0.02


def test_train_tilt_changes_gravity_within_0p05():
    m = SensorModel("train", CFG, seed=3)
    q0, dq0, quat0, g0 = _true()
    d = np.array([_grav(m.apply(q0, dq0, quat0, g0)[2]) - _grav(quat0) for _ in range(3000)])
    assert np.abs(d).max() <= 0.05 + 1e-6 and np.abs(d[:, :2]).max() > 0.04


def test_encoder_bias_constant_within_run_and_redrawn_on_new_run():
    cfg = {**CFG, "observations": [o for o in CFG["observations"] if o["name"] != "joint_pos_rel"]
           + [{"name": "joint_pos_rel", "params": {"biased": True}}]}            # bias only, no white noise
    m = SensorModel("train", cfg, seed=4, encoder_bias=0.02)
    q0, dq0, quat0, g0 = _true()
    a = m.apply(q0, dq0, quat0, g0)[0] - q0
    b = m.apply(q0, dq0, quat0, g0)[0] - q0
    np.testing.assert_allclose(a, b, atol=1e-7)
    assert np.abs(a).max() <= 0.02 + 1e-6 and np.abs(a).max() > 0
    m.new_run()
    assert not np.allclose(m.apply(q0, dq0, quat0, g0)[0] - q0, a)


def test_nominal_dropout_repeats_frame():
    m = SensorModel("nominal", CFG, seed=5)
    m.P["obs_dropout"] = 1.0
    t = _true()
    # Policy step 0 (4 x 5 ms packets) produces live readings; policy step 1 drops and holds across all 4 packets.
    for _ in range(4):
        live = m.apply(*t)
    for k in range(4):
        again = m.apply(t[0] + (k + 1.0), *t[1:])
        for x, y in zip(live, again):
            np.testing.assert_array_equal(x, y)


def test_standard_profile_supported_and_holds_burst():
    m = SensorModel("standard", CFG, seed=7)
    assert m.P["obs_drop_burst"] == 2
    m.P["obs_dropout"] = 1.0
    m.P["obs_drop_burst"] = 2
    t = _true()
    for _ in range(4):
        live = m.apply(*t)
    # With burst=1..2 and dropout=1.0, at least 4 consecutive 5 ms packets (one full 20 ms tick) hold `live`.
    for k in range(4):
        held = m.apply(t[0] + 10.0 + k, *t[1:])
        np.testing.assert_array_equal(held[0], live[0])


def test_imu_lowpass_filter_adds_phase_lag_on_step_gyro():
    m = SensorModel("clean", CFG, seed=8, imu_cutoff_hz=30.0)
    q0, dq0, quat0, _ = _true()
    # Settle at zero angular velocity
    m.apply(q0, dq0, quat0, np.zeros(3, np.float32))
    # Step input to 10 rad/s: filtered IMU must lag behind instantaneous 10 rad/s on first packet, then converge
    g1 = m.apply(q0, dq0, quat0, np.array([10.0, 0.0, 0.0], np.float32))[3][0]
    assert 2.0 < g1 < 8.5
    for _ in range(30):
        g_end = m.apply(q0, dq0, quat0, np.array([10.0, 0.0, 0.0], np.float32))[3][0]
    np.testing.assert_allclose(g_end, 10.0, atol=0.05)


def _tilt_deg(quat):
    g = _grav(quat)
    return math.degrees(math.acos(max(-1.0, min(1.0, -float(g[2])))))


def test_accelerometer_reads_one_g_up_when_parked_and_leans_under_acceleration():
    acc = Accelerometer(cutoff_hz=100.0)
    R = np.eye(3)
    for k in range(200):                                 # parked
        a = acc.frame(k * 0.005, np.zeros(3), R)
    np.testing.assert_allclose(a, STILL_ACC, atol=1e-6)  # 1 g straight up through the chassis

    for k in range(200, 600):                            # accelerating at 5 m/s^2 down the course
        a = acc.frame(k * 0.005, np.array([5.0 * (k - 200) * 0.005, 0.0, 0.0]), R)
    np.testing.assert_allclose(a, [5.0, 0.0, 9.81], atol=0.05)
    assert math.degrees(math.atan2(a[0], a[2])) == pytest.approx(27.0, abs=1.0)   # apparent "down" is 27 deg off

    rolled = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])       # body pitched 90 deg
    acc.reset()
    a = acc.frame(0.0, np.zeros(3), rolled)
    np.testing.assert_allclose(a, rolled.T @ STILL_ACC, atol=1e-9)                # reported in body axes


def test_vibration_scale_tracks_speed():
    assert vib_from_speed(np.zeros(3)) == 0.0
    assert vib_from_speed([2.5, 0, 0]) == pytest.approx(0.5)
    assert vib_from_speed([8.0, 0, 0]) == 1.0            # saturates: it does not get rougher than flat out


def test_hardware_io_is_a_no_op_until_something_is_switched_on():
    hw = HardwareIO()
    assert hw.active is False
    t = _true()
    for a, b in zip(hw.apply(*t), t):
        np.testing.assert_array_equal(a, b)


def test_power_on_homing_offsets_are_fixed_per_run_and_redrawn_on_the_next():
    hw = HardwareIO(seed=1, encoder_zero_bias=0.015)
    q0 = np.zeros(16)
    a = hw.apply(q0, np.zeros(16), UP, np.zeros(3))[0]
    b = hw.apply(q0, np.zeros(16), UP, np.zeros(3))[0]
    np.testing.assert_allclose(a, b, atol=1e-12)         # the robot's idea of stance does not drift mid-run
    assert 0 < np.abs(a).max() <= 0.015
    hw.reset()
    assert not np.allclose(hw.apply(q0, np.zeros(16), UP, np.zeros(3))[0], a)


def test_can_bus_skew_smears_the_snapshot_across_bus_groups():
    hw = HardwareIO(seed=2, can_skew_ms=2.5, can_groups=4)
    assert hw.skew_frac.min() >= 0.0 and hw.skew_frac.max() <= 0.5    # 2.5 ms of a 5 ms frame at most
    assert len(set(np.round(hw.skew_frac, 9))) > 1                    # the four buses do not agree
    np.testing.assert_array_equal(hw.skew_frac[:4], np.full(4, hw.skew_frac[0]))   # one skew per bus group
    hw.apply(np.zeros(16), np.zeros(16), UP, np.zeros(3))
    q = hw.apply(np.ones(16), np.ones(16), UP, np.zeros(3))[0]        # joints step 0 -> 1 in one frame
    assert q.min() < 1.0 - 1e-9                                       # a lagging bus still reports part of the past
    np.testing.assert_allclose(q, 1.0 - hw.skew_frac, atol=1e-9)


def test_a_missing_motor_reply_repeats_that_joint_alone():
    hw = HardwareIO(seed=3, can_drop_prob=1.0)           # every joint misses, every frame
    hw.apply(np.full(16, 0.5), np.full(16, 2.0), UP, np.zeros(3))
    q, dq, _, _ = hw.apply(np.full(16, 0.9), np.full(16, 7.0), UP, np.zeros(3))
    np.testing.assert_allclose(q, 0.5, atol=1e-12)       # held, not the fresh 0.9
    np.testing.assert_allclose(dq, 2.0, atol=1e-12)
    assert hw.drops == 16

    partial = HardwareIO(seed=4, can_drop_prob=0.05)
    for _ in range(400):
        partial.apply(np.zeros(16), np.zeros(16), UP, np.zeros(3))
    assert 0 < partial.drops < 400 * 16                  # some joints, not all


def test_joint_velocity_is_differenced_from_encoder_counts_so_it_lags_and_is_noisy():
    hw = HardwareIO(seed=5, dq_from_encoder=True, dq_filter_hz=40.0)
    q = np.zeros(16)
    hw.apply(q, np.full(16, 4.0), UP, np.zeros(3))       # first frame: nothing to difference yet
    # joints now really move at 4 rad/s; the differenced + filtered estimate has to catch up
    first = hw.apply(q + 4.0 * 0.005, np.full(16, 4.0), UP, np.zeros(3))[1]
    assert first.max() < 3.0                             # well short of the true 4 rad/s
    for k in range(2, 400):
        out = hw.apply(q + 4.0 * 0.005 * k, np.full(16, 4.0), UP, np.zeros(3))[1]
    np.testing.assert_allclose(out, 4.0, atol=0.05)      # converges to the truth once it has settled

    # encoder quantisation is what makes the estimate noisy: 0.0002 rad steps at 200 Hz are 0.04 rad/s jumps
    quant = HardwareIO(seed=6, dq_from_encoder=True, dq_filter_hz=0.0)
    vals = []
    for k in range(200):
        qk = np.round(np.full(16, 0.3 * k * 0.005) / 0.0002) * 0.0002
        vals.append(quant.apply(qk, np.full(16, 0.3), UP, np.zeros(3))[1][0])
    assert np.std(vals[10:]) > 0.01                      # visible ripple the true qvel never has


def test_ahrs_holds_level_when_still_but_its_idea_of_down_tilts_under_launch_acceleration():
    hw = HardwareIO(seed=7, ahrs_kp=1.0, ahrs_ki=0.1)
    out = None
    for _ in range(400):                                 # 2 s standing: the filter sits on the truth
        out = hw.apply(np.zeros(16), np.zeros(16), UP, np.zeros(3), accel_b=STILL_ACC)
    assert _tilt_deg(out[2]) < 0.3

    launch = np.array([5.0, 0.0, 9.81])                  # 5 m/s^2 off the start line, body still level
    for _ in range(200):                                 # 1 s of it
        out = hw.apply(np.zeros(16), np.zeros(16), UP, np.zeros(3), accel_b=launch)
    drift = _tilt_deg(out[2])
    assert 3.0 < drift < 25.0                            # several degrees of attitude error the bench never shows
    assert abs(_tilt_deg(UP)) < 1e-9                     # the body itself never tilted

    for _ in range(600):                                 # the pilot stops accelerating: the filter recovers
        out = hw.apply(np.zeros(16), np.zeros(16), UP, np.zeros(3), accel_b=STILL_ACC)
    assert _tilt_deg(out[2]) < drift / 2


def test_impact_vibration_only_shakes_the_imu_when_the_robot_is_moving():
    hw = HardwareIO(seed=8, gyro_vib=0.25, ahrs_kp=0.5, accel_vib=2.0)
    still = np.array([hw.apply(np.zeros(16), np.zeros(16), UP, np.zeros(3),
                               accel_b=STILL_ACC, vib=0.0)[3] for _ in range(200)])
    assert np.abs(still).max() == 0.0
    fast = np.array([hw.apply(np.zeros(16), np.zeros(16), UP, np.zeros(3),
                              accel_b=STILL_ACC, vib=1.0)[3] for _ in range(2000)])
    assert 0.2 < fast.std() < 0.3


def test_sensor_model_runs_the_hardware_path_for_every_profile():
    for profile in ("clean", "train", "standard"):
        m = SensorModel(profile, CFG, seed=9, encoder_zero_bias=0.01, dq_from_encoder=True,
                        can_skew_ms=2.0, ahrs_kp=0.5, ahrs_ki=0.05)
        assert m.hw.active is True
        q0, dq0, quat0, g0 = _true()
        out = m.apply(q0, dq0, quat0, g0, accel_b=STILL_ACC, vib=0.5)
        assert out[0].dtype == np.float32 and out[1].dtype == np.float32
        assert np.all(np.isfinite(out[0])) and np.all(np.isfinite(out[2]))
        assert abs(np.linalg.norm(out[2]) - 1.0) < 1e-6
        zero_bias = m.hw.q_zero.copy()
        m.new_run()                                      # power-cycle redraws the homing offsets
        assert not np.allclose(m.hw.q_zero, zero_bias)


def test_sensor_model_without_hardware_flags_is_unchanged():
    m = SensorModel("clean", CFG, seed=10)
    assert m.hw.active is False
    t = _true()
    for a, b in zip(m.apply(*t), t):
        np.testing.assert_array_equal(a, b)


def test_train_gyro_model_bias_constant_white_and_walk_bounded():
    gyro_cfg = {**CFG, "observations": [
        {**o, "noise": {"type": "GyroNoiseModelCfg"}} if o["name"] == "base_ang_vel" else o
        for o in CFG["observations"]]}
    m = SensorModel("train", gyro_cfg, seed=6)
    q0, dq0, quat0, g0 = _true()
    e = np.array([m.apply(q0, dq0, quat0, g0)[3] - g0 for _ in range(20000)])
    assert np.abs(m.gyro_bias).max() <= 0.01 and np.abs(m.gyro_bias).max() > 0
    assert np.abs(m.walk).max() <= 0.02 + 1e-9
    resid = e - m.gyro_bias                      # white + walk
    assert 0.012 < resid[-2000:].std() < 0.03    # sigma 0.015 white dominates
    assert np.abs(e.mean(axis=0) - m.gyro_bias).max() < 0.02
    m.new_run()
    assert np.abs(m.walk).max() == 0


# ---------------------------------------------------------------- a slope is a tilted gravity: the IMU must see it
def _slope_gravity(deg):
    th = math.radians(deg)
    return np.array([-9.81 * math.sin(th), 0.0, -9.81 * math.cos(th)])


def test_imu_on_a_slope_reports_the_slope():
    """The floor is the slope and the robot stands on it: its IMU reads the slope angle, as on the real ramp.
    The Pi turns the quaternion it is sent into "down in body axes" (controller.py); that must be the tilted g."""
    from sensors import imu_quat, imu_tilt_deg

    g = _slope_gravity(25.0)
    q = imu_quat(UP, g)
    assert _grav(q) == pytest.approx(g / 9.81, abs=1e-12)        # not (0, 0, -1): the robot is on a 25 deg ramp
    assert imu_tilt_deg(UP, g) == pytest.approx(25.0)
    assert float(np.linalg.norm(q)) == pytest.approx(1.0)


def test_imu_on_flat_ground_is_untouched():
    from sensors import imu_quat, imu_tilt_deg

    q = np.array([0.9, 0.1, -0.3, 0.2]) / np.linalg.norm([0.9, 0.1, -0.3, 0.2])
    assert imu_quat(q, [0.0, 0.0, -9.81]) is q or np.array_equal(imu_quat(q, [0.0, 0.0, -9.81]), q)
    assert imu_tilt_deg(UP, [0.0, 0.0, -9.81]) == pytest.approx(0.0)


def test_accelerometer_on_a_slope_reads_the_tilted_gravity():
    g = _slope_gravity(25.0)
    acc = Accelerometer(gravity=g)
    out = acc.frame(0.0, np.zeros(3), np.eye(3))
    assert out == pytest.approx(-g)                               # at rest: 1 g, along the slope's "up"
    assert Accelerometer().frame(0.0, np.zeros(3), np.eye(3)) == pytest.approx(STILL_ACC)

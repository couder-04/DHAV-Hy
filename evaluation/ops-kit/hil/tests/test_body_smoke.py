import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
HIL = Path(__file__).resolve().parents[1]
XT = HIL.parents[1]
POLICY = str(XT / "dark" / "submission" / "final.pt")


def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_headless_loopback_walks(tmp_path):
    sp, tp = _free_port(), _free_port()
    pi = subprocess.Popen([sys.executable, str(HIL / "onboard.py"), "--policy", POLICY, "--listen", "127.0.0.1",
                           "--sensor-port", str(sp), "--target-port", str(tp), "--js", "none", "--log", "",
                           "--duration", "40"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        r = subprocess.run([sys.executable, str(HIL / "body.py"), "--policy", POLICY, "--scenario", "flat_cruise",
                            "--pi", "127.0.0.1", "--sensor-port", str(sp), "--target-port", str(tp),
                            "--duration", "6", "--headless", "--report", str(tmp_path / "rep")],
                           capture_output=True, text=True, timeout=120)
    finally:
        pi.terminate()
        pi_out = pi.communicate(timeout=10)[0]
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:] + pi_out[-1500:]
    rep = json.loads((tmp_path / "rep" / "report.json").read_text())
    assert rep["world"]["fell"] is False, rep
    assert rep["world"]["distance_x_m"] > 1.0, rep
    assert rep["pi"]["targets_received"] >= 200, rep          # ~6 s at 50 Hz
    assert rep["pi"]["compute_ms"]["median"] < 20, rep
    assert rep["pi"]["valid"] is True, rep
    assert rep["pi"]["clock_mode"] == "sim", rep
    assert rep["pi"]["sim_ticks"] == 300, rep
    assert rep["pi"]["dropped_ticks"] == 0, rep
    assert rep["pi"]["targets_received"] == 300, rep
    assert rep["pi"]["expected_source"] == "radio", rep
    assert rep["noise"]["profile"] == "standard" and rep["noise"]["seed"] == 0, rep
    assert "reanchor_count" in rep["realtime"] and "reanchor_threshold_ms" in rep["realtime"], rep
    assert (tmp_path / "rep" / "timing.csv").exists()
    lat = rep["pi"]["latency"]
    assert lat["ticks"] == 300 and lat["delay_from"] == "pi" and lat["rig_free"] is True, lat
    m = lat["mean_ms"]
    assert m["pi_compute"] + m["pi_io"] + m["model"] + m["rig"] == pytest.approx(lat["applied_mean_ms"], abs=0.02)
    assert (tmp_path / "rep" / "latency.csv").exists()
    assert "no rig latency reached the simulated robot" in r.stdout


def test_eval_day_realism_stack_is_applied_end_to_end(tmp_path):
    """--realism eval: grass, a settled stance, encoder-differenced velocity, a fused IMU and the pilot's link."""
    sp, tp = _free_port(), _free_port()
    pi = subprocess.Popen([sys.executable, str(HIL / "onboard.py"), "--policy", POLICY, "--listen", "127.0.0.1",
                           "--sensor-port", str(sp), "--target-port", str(tp), "--js", "none", "--log", "",
                           "--load-sim", "off", "--duration", "60"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        r = subprocess.run([sys.executable, str(HIL / "body.py"), "--policy", POLICY, "--scenario", "flat_cruise",
                            "--pi", "127.0.0.1", "--sensor-port", str(sp), "--target-port", str(tp),
                            "--realism", "eval", "--duration", "6", "--headless",
                            "--report", str(tmp_path / "rep_e")],
                           capture_output=True, text=True, timeout=240)
    finally:
        pi.terminate()
        pi_out = pi.communicate(timeout=10)[0]
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:] + pi_out[-1500:]
    rep = json.loads((tmp_path / "rep_e" / "report.json").read_text())
    hw = rep["hardware"]
    assert hw["realism"] == "eval"
    assert hw["surface"]["surface"] == "grass" and hw["surface"]["mu"] > 0
    assert hw["surface"]["wheel_mu_spread"] > 0                  # patchy grip across the wheels
    # long enough for the policy's own standstill gyro-bias / tilt calibration to latch, not just for the legs to sag
    assert hw["settle"]["settle_s"] >= 2.0 and hw["settle"]["sag_rad"] > 1e-4
    assert hw["dq_from_encoder"] is True and hw["ahrs_kp"] > 0 and hw["encoder_zero_bias"] > 0
    assert hw["can_skew_ms"] > 0 and hw["imu_cutoff_hz"] > 0
    # the controller pipeline the round trip cannot see; body.py cannot select a braking envelope, it reports
    # the plant envsuite steps: the measured P50 legs and the 34 rad/s wheel (suite v1.2.3)
    assert hw["act_lag_ms"] > 0 and hw["brake_model"].startswith("mirror")
    assert hw["plant"] == "p50" and hw["wheel_vnl"] == 34.0 and hw["suite"] == "v1.2.3"
    assert hw["drive_model"] == "p50" and hw["wheel_model"] == "official"
    assert rep["world"]["plant"] == "p50"
    # self-collision needs only the MuJoCo contacts, so it is scored here too (the organisers fail a run on one)
    assert hw["self_collision"]["self_collided"] is False and hw["self_collision"]["contacts"] == 0
    rc = hw["rc_link"]
    assert rc["enabled"] is True and rc["levels"] == 2047 and rc["frames"] > 100
    assert rep["pi"]["targets_received"] > 100, rep                # the robot still ran the whole episode
    assert rep["pi"]["clock_mode"] == "sim", rep
    # a dropout putting the robot into its stance pose is modelled behaviour, not a broken harness
    assert rep["pi"]["src_mismatch_packets"] == 0, rep
    assert rep["pi"]["valid"] is True, rep


def test_headless_wall_clock_mode_also_walks(tmp_path):
    sp, tp = _free_port(), _free_port()
    pi = subprocess.Popen([sys.executable, str(HIL / "onboard.py"), "--policy", POLICY, "--listen", "127.0.0.1",
                           "--sensor-port", str(sp), "--target-port", str(tp), "--js", "none", "--log", "",
                           "--duration", "30"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        r = subprocess.run([sys.executable, str(HIL / "body.py"), "--policy", POLICY, "--scenario", "flat_cruise",
                            "--pi", "127.0.0.1", "--sensor-port", str(sp), "--target-port", str(tp),
                            "--clock", "wall", "--duration", "3", "--headless", "--report", str(tmp_path / "rep_w")],
                           capture_output=True, text=True, timeout=120)
    finally:
        pi.terminate()
        pi_out = pi.communicate(timeout=10)[0]
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:] + pi_out[-1500:]
    rep = json.loads((tmp_path / "rep_w" / "report.json").read_text())
    assert rep["pi"]["valid"] is True, rep
    assert rep["pi"]["clock_mode"] == "wall", rep
    assert rep["pi"]["targets_received"] >= 100, rep
    assert rep["pi"]["latency"]["rig_free"] is False and "IN the applied delay" in rep["pi"]["latency"]["note"]

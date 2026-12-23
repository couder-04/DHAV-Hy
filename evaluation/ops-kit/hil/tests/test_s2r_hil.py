import json
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
HIL = Path(__file__).resolve().parents[1]
XT = HIL.parents[1]
POLICY = str(XT / "dark" / "submission" / "final.pt")


def _P(**kw):
    P = dict(gyro_bias=np.array([0.01, -0.02, 0.03]), gyro_noise=0.0, gyro_walk=0.0, tilt_bias_deg=np.array([0.0, 0.0]),
             jpos_noise=0.0, jpos_quant=0.0, jvel_noise=0.0, obs_dropout=0.0)
    P.update(kw)
    return P


def test_s2r_sensor_errors_use_the_episode_sample():
    from s2r_hil import S2RSensors
    s = S2RSensors(_P(jpos_quant=0.01), seed=0)
    q = np.linspace(-1, 1, 16).astype(np.float32)
    q2, dq2, quat2, g2 = s.apply(q, np.zeros(16), np.array([1.0, 0, 0, 0]), np.zeros(3))
    np.testing.assert_allclose(g2, [0.01, -0.02, 0.03], atol=1e-7)              # the sampled constant bias
    np.testing.assert_allclose(q2, np.round(q / 0.01) * 0.01, atol=1e-6)        # encoder quantisation
    np.testing.assert_allclose(quat2, [1, 0, 0, 0], atol=1e-9)                   # no tilt bias sampled


def test_s2r_sensor_dropout_holds_full_policy_steps_and_bursts():
    from s2r_hil import S2RSensors
    # Single-step drops (burst=1) at 4 % per 20 ms policy step -> ~4 % of 5 ms packets & 50 Hz ticks are frozen
    s1 = S2RSensors(_P(obs_dropout=0.04, obs_drop_burst=1), seed=1)
    pol_reps, prev_pol = 0, None
    for i in range(40000):
        out = s1.apply(np.full(16, float(i)), np.zeros(16), np.array([1.0, 0, 0, 0]), np.zeros(3))
        if i % 4 == 3:                               # 50 Hz consumer sampling every 4th 5 ms packet
            pol_reps += prev_pol is not None and out[0][0] == prev_pol
            prev_pol = out[0][0]
    assert 0.028 < pol_reps / 10000 < 0.052

    # Multi-step bursts (burst=3) hold the frozen frame across 1..3 consecutive 20 ms policy ticks
    sb = S2RSensors(_P(obs_dropout=0.05, obs_drop_burst=3), seed=2)
    streak = max_streak = 0
    prev_pol = None
    for i in range(40000):
        out = sb.apply(np.full(16, float(i)), np.zeros(16), np.array([1.0, 0, 0, 0]), np.zeros(3))
        if i % 4 == 3:
            if prev_pol is not None and out[0][0] == prev_pol:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0
            prev_pol = out[0][0]
    assert max_streak >= 2


def test_cmd_source_check_and_rx_gap_watchdog():
    import wire
    from s2r_hil import _new_stats, record_target_meta, timing_summary
    st = _new_stats(expected_src="radio")
    t_ok = wire.Targets(1, 1, 1, 5.0, 10.0, np.zeros(16), np.array([5.0, 0.0, 0.0]), wire.SRC_RADIO)
    t_bad = wire.Targets(1, 2, 5, 5.0, 10.02, np.zeros(16), np.array([0.0, 0.0, 0.0]), wire.SRC_STICK)
    record_target_meta(st, t_ok, now_mono=100.00)
    assert timing_summary(st)["valid"] is True
    record_target_meta(st, t_bad, now_mono=100.62)           # 620 ms gap AND wrong source ('stick' != 'radio')
    summ = timing_summary(st)
    assert summ["valid"] is False
    assert summ["src_mismatch_packets"] == 1
    assert "stick" in summ["observed_sources"]
    assert summ["max_rx_gap_ms"] >= 600.0
    assert summ["rx_timeouts"] == 1


def test_modelled_rc_dropouts_do_not_invalidate_a_run_but_a_wrong_source_still_does():
    import wire
    from s2r_hil import _new_stats, record_target_meta, timing_summary
    lost = wire.Targets(1, 1, 1, 5.0, 10.0, np.zeros(16), np.zeros(3), wire.SRC_NONE)

    # with the pilot's link modelled, a dropout putting the robot in its stance pose is the correct answer
    st = _new_stats(expected_src="radio", rc_loss_expected=True)
    record_target_meta(st, lost, now_mono=100.0)
    summ = timing_summary(st)
    assert summ["valid"] is True and summ["rc_loss_packets"] == 1 and summ["src_mismatch_packets"] == 0

    # without it, a command that never arrived means the harness is misconfigured, and the run is not usable
    st2 = _new_stats(expected_src="radio")
    record_target_meta(st2, lost, now_mono=100.0)
    assert timing_summary(st2)["valid"] is False

    # a joystick hijacking a scripted benchmark is still a mismatch either way
    st3 = _new_stats(expected_src="radio", rc_loss_expected=True)
    record_target_meta(st3, wire.Targets(1, 1, 1, 5.0, 10.0, np.zeros(16), np.zeros(3), wire.SRC_STICK),
                       now_mono=100.0)
    assert timing_summary(st3)["valid"] is False


def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_bench_case_runs_against_onboard_loop(tmp_path):
    sp, tp = _free_port(), _free_port()
    pi = subprocess.Popen([sys.executable, str(HIL / "onboard.py"), "--policy", POLICY, "--listen", "127.0.0.1",
                           "--sensor-port", str(sp), "--target-port", str(tp), "--js", "none", "--log", "",
                           "--duration", "90"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        r = subprocess.run([sys.executable, str(HIL / "s2r_hil.py"), "run", "--policy", POLICY, "--case", "hold_5",
                            "--secs", "6", "--profile", "standard", "--seed", "0", "--clock", "sim",
                            "--pi", "127.0.0.1", "--sensor-port", str(sp), "--target-port", str(tp),
                            "--log", str(tmp_path / "l.npz"), "--timing", str(tmp_path / "t.json")],
                           capture_output=True, text=True, timeout=240)
    finally:
        pi.terminate()
        pi_out = pi.communicate(timeout=10)[0]
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:] + pi_out[-1500:]
    t = json.loads((tmp_path / "t.json").read_text())
    assert t["valid"] is True, t
    assert t["clock_mode"] == "sim", t
    assert 285 <= t["sim_ticks"] <= 315 and t["dropped_ticks"] == 0, t    # ~300 ticks with standard ±2 ms loop jitter
    assert t["targets_received"] == t["sim_ticks"], t
    assert t["obs_delay_active"] is True and t["loop_jitter_ms"] == 2.0 and t["motor_loop_hz"] == 200, t
    lat = t["latency"]
    assert lat["ticks"] == t["sim_ticks"] and lat["rig_free"] is True and lat["mean_ms"]["rig"] == 0.0, lat
    m = lat["mean_ms"]
    assert m["pi_compute"] + m["pi_io"] + m["model"] == pytest.approx(lat["applied_mean_ms"], abs=0.02)
    assert lat["assumed"]["sensor_age_ms"] is not None                  # the profile's obs delay, reported too
    assert Path(t["latency_csv"]).exists() and Path(t["latency_csv"]).name == "l_latency.csv"
    assert "REAL   Pi compute" in r.stdout and "measured, NOT applied" in r.stdout
    z = np.load(tmp_path / "l.npz")
    L = z["log"]
    assert len(L) >= 250 and L[:, 1].max() == 0            # column 1 = fell
    assert L[-1, 2] > 3.0                                   # base x: moved forward under hold_5 (cmd 5 m/s from t = 2 s)
    assert z["selfcol"].shape == (len(L), 2)                # the bench's self-collision record, one row per log row
    json.loads(str(z["selfcol_pairs"]))


def test_bench_self_collision_fails_a_run_only_inside_the_scored_window():
    from s2r_hil import bench_mod
    B = bench_mod()
    track = next(iter(B.TRACK_Y))
    n = 100
    L = np.zeros((n, 8))
    L[:, 0] = np.arange(n) * 0.02
    L[:, 3] = B.TRACK_Y[track]
    L[60:, 1] = 1.0                                         # falls at row 60: the scored window is rows 0..59

    def scored(sc, pairs=""):
        return B.check_self_collision({"pass": True, "checks": [("falls", True, "")]}, L, track, sc, pairs)

    clean = scored(np.zeros((n, 2)))
    assert clean["self_collided"] is False and clean["pass"] is True and clean["checks"][-1][1] is True

    sc = np.zeros((n, 2))
    sc[30] = [3, 12.5]
    sc[31] = [1, 40.0]
    sc[80] = [10, 900.0]                                    # after the fall: reported, not scored
    hit = scored(sc, json.dumps({"wheel_fl / wheel_rl": [14, 900.0]}))
    assert hit["self_collided"] is True and hit["pass"] is False
    assert hit["selfcol_steps"] == 4 and hit["selfcol_peak_n"] == 40.0 and hit["selfcol_after_cut"] == 1
    assert hit["selfcol_first_t"] == pytest.approx(0.6) and "wheel_fl / wheel_rl" in hit["checks"][-1][2]

    only_after = np.zeros((n, 2))
    only_after[80] = [10, 900.0]
    late = scored(only_after)
    assert late["self_collided"] is False and late["pass"] is True and late["selfcol_after_cut"] == 1

    old = scored(None)                                      # a log from before the record existed: unknown, unscored
    assert old["self_collided"] is None and old["pass"] is True and len(old["checks"]) == 1


def test_bench_case_runs_with_the_eval_day_realism_stack(tmp_path):
    sp, tp = _free_port(), _free_port()
    pi = subprocess.Popen([sys.executable, str(HIL / "onboard.py"), "--policy", POLICY, "--listen", "127.0.0.1",
                           "--sensor-port", str(sp), "--target-port", str(tp), "--js", "none", "--log", "",
                           "--load-sim", "off", "--duration", "90"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        r = subprocess.run([sys.executable, str(HIL / "s2r_hil.py"), "run", "--policy", POLICY, "--case", "hold_5",
                            "--secs", "4", "--profile", "standard", "--seed", "0", "--clock", "sim",
                            "--realism", "eval", "--surface", "wet_marble",
                            "--pi", "127.0.0.1", "--sensor-port", str(sp), "--target-port", str(tp),
                            "--log", str(tmp_path / "l.npz"), "--timing", str(tmp_path / "t.json")],
                           capture_output=True, text=True, timeout=240)
    finally:
        pi.terminate()
        pi_out = pi.communicate(timeout=10)[0]
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:] + pi_out[-1500:]
    t = json.loads((tmp_path / "t.json").read_text())
    assert t["hardware"]["realism"] == "eval"
    assert t["surface"]["surface"] == "wet_marble"                 # --surface overrides the preset's grass
    assert t["surface"]["mu"] < 0.3 and t["surface"]["wheel_mu_spread"] > 0
    # long enough for the policy's own standstill gyro-bias / tilt calibration to latch, not just for the legs to sag
    assert t["settle"]["settle_s"] >= 2.0 and t["settle"]["sag_rad"] > 1e-4
    assert t["rc_link"]["enabled"] is True and t["rc_link"]["frames"] > 50
    assert t["obs_delay_active"] is True and t["motor_loop_hz"] == 200
    # the compulsory 20 ms command-to-motor: CAN 2 + motor frame 2.5 + 15.5 ms controller lag
    assert t["act_lag_ms"] == pytest.approx(15.5) and t["brake_model"] == "mirror"
    # the two behaviours the organisers confirm their own evaluator leaves out
    assert t["kp_derate"]["applied"] is True and t["kp_derate"]["soft_limit_factor"] == 0.9
    assert t["thermal_derate"]["cont_frac"] == 0.6 and t["thermal_derate"]["tau_s"] > 0
    # joint-limit excursions are recorded on every run, derate or not, so the measurement stays independent
    assert "steps_at_hard_stop" in t["kp_derate"]
    # organiser_material parity stack
    assert t["fall_deg"] == 70.0
    assert t["crr"] == pytest.approx(0.116)
    assert t["act_jitter_ms"] == pytest.approx(2.0)
    assert t["drive_model"] == "p50" and t["wheel_model"] == "official"
    # the report names the plant the run was scored on: the measured legs and the 34 rad/s wheel
    assert t["plant"] == "p50" and t["wheel_vnl"] == 34.0 and t["wheel_stall"] == 14.0
    assert t["supply"]["torque_scale"] == 1.0
    assert "ok" in t["constants"] and t["brief"]["payload_kg"] == 10.0
    # the monitor is wired and self-consistent. Not whether THIS policy stays clean: wet_marble under the full
    # stack is a knife edge that falls or self-collides depending on how loaded the machine is, and pinning the
    # outcome here would make the rig's own test suite flaky on a policy result it is not meant to judge.
    sc = t["self_collision"]
    assert set(sc) >= {"self_collided", "contacts", "steps", "peak_force_n", "first_t", "pairs"}
    assert sc["self_collided"] == (sc["contacts"] > 0)
    assert (sc["peak_force_n"] > 0) == (sc["contacts"] > 0)
    assert (sc["first_t"] is not None) == (sc["contacts"] > 0)
    assert t["targets_received"] > 50, t


def test_latency_check_evaluates_both_1_and_4_threads_and_stock_pi4_scaling(capsys):
    sys.path.insert(0, str(XT / "ops_kit" / "rpi4"))
    import latency_check
    assert latency_check._stock_scale("2.15.0+cu132", 1800.0, "aarch64") == pytest.approx(1.17 * (1800.0 / 1500.0))
    assert latency_check._stock_scale("2.15.0+cpu", 1500.0, "aarch64") == pytest.approx(1.0)
    rc = latency_check.main([POLICY, "--iters", "20", "--budget-ms", "200.0"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "1 thread(s)" in out and "4 thread(s)" in out


def _emu_cards(tmp_path):
    """A compute card and an I/O card shaped like a Pi 4's, in the schema a real recording writes."""
    import emulate as EMU
    import gates
    h = gates.hashes(POLICY)
    rng = np.random.default_rng(0)
    comp = {"schema": EMU.SCHEMA, "kind": EMU.KIND_COMPUTE, "policy": POLICY,
            "policy_sha256": h["final_pt"], "deploy_sha": h["deploy_yaml"], "threads": 1, "iters": 500,
            "board": {"host": "pi-a", "machine": "Linux/aarch64", "python": "3.11.2", "torch": "2.15.0+cpu",
                      "mhz": 1500.0, "load_sim": "hw"},
            "compute_ms": EMU.quantile_grid(rng.normal(5.0, 0.3, 500)), "compute_source": "ticks",
            "p50_ms": 5.0, "p99_ms": 5.7, "max_ms": 6.0, "verdict": "safe", "stock_scale": 1.0,
            "created_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z")}
    io = {"schema": EMU.SCHEMA, "kind": EMU.KIND_IO, "ticks": 500, "board": comp["board"],
          "pi_wake_ms": EMU.quantile_grid(rng.uniform(0.4, 0.8, 500)),
          "pi_prep_ms": EMU.quantile_grid(rng.uniform(0.1, 0.3, 500)),
          "health": {"elapsed_s": [0.0, 10.0], "temp_c": [52.0, 61.0], "freq_mhz": [1500.0, 1500.0],
                     "undervolt_rate": 0.0},
          "created_at": comp["created_at"]}
    cp, ip = tmp_path / "c.json", tmp_path / "i.json"
    cp.write_text(json.dumps(comp)), ip.write_text(json.dumps(io))
    return str(cp), str(ip)


def _emu_brain(tmp_path, card, io, extra=()):
    """onboard.py replaying a card on this machine, as a lane on the other laptop would."""
    import time as _t
    sp, tp = _free_port(), _free_port()
    log = tmp_path / "ob.log"
    with open(log, "w") as fh:
        p = subprocess.Popen([sys.executable, str(HIL / "onboard.py"), "--policy", POLICY, "--listen",
                              "127.0.0.1", "--sensor-port", str(sp), "--target-port", str(tp), "--js", "none",
                              "--log", str(tmp_path / "ticks.csv"), "--duration", "300", "--emulate", card,
                              "--io-card", io, *extra], stdout=fh, stderr=subprocess.STDOUT)
    t0 = _t.monotonic()
    while "listening" not in log.read_text() and p.poll() is None and _t.monotonic() - t0 < 90:
        _t.sleep(0.1)
    if "listening" not in log.read_text():
        p.kill()
        pytest.fail(f"emulated onboard.py did not start:\n{log.read_text()[-2000:]}")
    return p, sp, tp


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_host(tmp_path, sp, tp, extra=()):
    return subprocess.run([sys.executable, str(HIL / "s2r_hil.py"), "run", "--policy", POLICY, "--case",
                           "hold_5", "--secs", "3", "--clock", "sim", "--pi", "127.0.0.1", "--sensor-port",
                           str(sp), "--target-port", str(tp), "--timing", str(tmp_path / "t.json"), *extra],
                          capture_output=True, text=True, timeout=300)


def test_the_host_refuses_an_emulated_brain_unless_it_is_asked_to_allow_one(tmp_path):
    """An emulator's compute is a board's past measurement replayed on a laptop, so a run against one screens
    policies and cannot be a readiness verdict. Opt-in, for the same reason --inject-delay-ms is."""
    card, io = _emu_cards(tmp_path)
    p, sp, tp = _emu_brain(tmp_path, card, io)
    try:
        r = _run_host(tmp_path, sp, tp)
        assert r.returncode != 0
        assert "REFUSING" in r.stdout + r.stderr and "EMULATOR" in r.stdout + r.stderr
        # The timing file is written from atexit, so a refusal leaves one. It must not claim to be a result.
        t = json.loads((tmp_path / "t.json").read_text())
        assert t["valid"] is False and "run_never_started" in t["invalid_reasons"]
    finally:
        p.terminate()
        p.wait(10)


def test_an_allowed_emulated_brain_applies_the_cards_timing_and_is_marked_as_screening(tmp_path):
    """The whole point: the delay the simulated robot feels is the board's 5 ms compute plus its ~0.8 ms I/O,
    even though the laptop did the inference in well under 1 ms."""
    card, io = _emu_cards(tmp_path)
    p, sp, tp = _emu_brain(tmp_path, card, io)
    try:
        r = _run_host(tmp_path, sp, tp, ["--allow-emu"])
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        assert "SCREENING ONLY" in r.stdout
        t = json.loads((tmp_path / "t.json").read_text())
        assert t["valid"] is True and t["rig"] == "emu" and t["brain_card_sha"]
        assert t["handshake"]["brain_machine"] == "Linux/aarch64"         # the card's board, not this laptop
        real = t["latency"]["real"]
        assert real["pi_compute_ms"]["median"] == pytest.approx(5.0, abs=0.4)  # the board's, not the Mac's
        assert real["pi_io_ms"]["median"] > 0.3                          # and its I/O, not clamped to our rtt
        assert t["latency"]["rig_free"] is True                          # no rig delay reached the robot
        assert t["compute_ms"]["median"] == pytest.approx(5.0, abs=0.4)
    finally:
        p.terminate()
        p.wait(10)


def test_job_file_applies_flags_overrides_and_events(local_pi, tmp_path):
    import hil_factors as HF
    sp, tp = local_pi
    fs = HF.resolve("drive", "organiser", "off", with_=["act_lag_ms=12", "obs_delay_ms=6", "payload=5/0/0/14", "backlash"])
    job = {"case": {"id": "hold_5", "backend": "drive", "scorer": "bench_std",
                    "spec": dict(track=6, secs=4, cmd="0:0,0", steer=True, kind="hold", v=0.0, t_cmd=0.0)},
           "profile": "organiser", "seed": 0, "organiser_payload": True, "factors": fs.as_json(),
           "plan": HF.plan_for(fs), "draw": None}
    (tmp_path / "job.json").write_text(json.dumps(job))
    r = subprocess.run([sys.executable, str(HIL / "s2r_hil.py"), "run", "--policy", POLICY, "--job", str(tmp_path / "job.json"),
                        "--clock", "sim", "--pi", "127.0.0.1", "--sensor-port", str(sp), "--target-port", str(tp),
                        "--log", str(tmp_path / "l.npz"), "--timing", str(tmp_path / "t.json")],
                       capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    t = json.loads((tmp_path / "t.json").read_text())
    assert t["job"]["factors"]["digest"] == fs.digest()
    assert t["payload"] == {"kg": 5.0, "com_cm": [0.0, 0.0, 14.0]}
    # act_lag_ms 12 is raised to 15.5: the command still reaches the motor no sooner than 20 ms after it is sent
    assert t["s2r_applied"]["obs_delay_ms"] == 6.0 and t["realism"]["act_lag_ms"] == pytest.approx(15.5)
    assert t["rz"]["backlash_rad"] == 0.005
    assert t["latency"]["rig_free"] is True

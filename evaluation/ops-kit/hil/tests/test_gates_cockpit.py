import json

import numpy as np
import pytest


def test_gates_refuse_bad_obs_and_warn_on_action_std(tmp_path):
    import gates
    pt = tmp_path / "final.pt"
    yml = tmp_path / "deploy.yaml"
    pt.write_bytes(b"fake")
    yml.write_text("num_one_step_obs: 48\ndecimation: 20\nsim_dt: 0.001\nmean_action_std: 0.4\n")
    import yaml
    cfg = yaml.safe_load(yml.read_text())
    g = gates.refuse_or_warn(pt, cfg)
    assert any("num_one_step_obs" in e for e in g["errors"])
    assert any("mean_action_std" in w for w in g["warnings"])


def test_session_log_roundtrip(tmp_path):
    from session_log import SessionLog, load_session
    log = SessionLog(tmp_path / "s", {"profile": "organiser"})
    log.tick({"t_sim": 0.1, "tick_id": 1, "track": 0, "cmd_vx": 1.0, "body_vx": 0.9,
              "roll_deg": 1.0, "pitch_deg": 2.0, "yaw_deg": 0.0, "applied_ms": 10, "compute_ms": 5,
              "dwell_ms": 6, "overrun": 0, "event": ""})
    log.event("pause", n=1)
    log.close()
    s = load_session(tmp_path / "s")
    assert s["meta"]["profile"] == "organiser" and len(s["ticks"]) == 1 and s["events"][0]["kind"] == "pause"


def test_numeric_delay_only_check_passes_near_identical():
    from cockpit import numeric_delay_only_check
    traj = [{"vx": 1.0 + 0.01 * i, "roll": 0.01, "pitch": 0.02} for i in range(50)]
    r = numeric_delay_only_check(traj, traj)
    assert r["pass"] is True


def test_organiser_profile_exists():
    import s2r
    assert "organiser" in s2r.PROFILES
    assert "friction_scale" in s2r.RANGES["organiser"]


def test_cockpit_tracks_follow_flags_and_presets_cycle():
    import cockpit
    from types import SimpleNamespace
    assert len(cockpit.track_names(extra=False, terra=False)) == 13
    assert cockpit.track_names(extra=True, terra=True)[27] == "dry sand"
    L = SimpleNamespace(cycle=["organiser", "neutral", "hard"], cycle_i=0, pending_preset=None, stats={})
    cockpit.next_preset(L)
    assert L.pending_preset == "neutral" and "F7 -> neutral (at next restart)" in L.stats["hud_warnings"][0]


# Pinned to values no --realism preset carries, so a test can tell the factor plan apart from the preset.
SENSING = ["ahrs_kp=0.9", "gyro_vib=0.25", "encoder_offset=0.017", "can_skew_ms=3.5"]
SENSING_VALUES = {"ahrs_kp": 0.9, "gyro_vib": 0.25, "encoder_zero_bias": 0.017, "can_skew_ms": 3.5}


def test_the_cockpit_arms_the_sensor_factors_before_the_session_starts():
    """Encoder bias, AHRS, vibration and CAN skew used to reach only body.py: the cockpit never has a --job,
    so the factor plan's `flag` bucket was never read and the eval sensing stack was silently absent."""
    import cockpit
    from types import SimpleNamespace
    a = SimpleNamespace(profile="organiser", realism="eval", with_=SENSING, without=[],
                        ahrs_kp=None, ahrs_ki=None, gyro_vib=None, accel_vib=None,
                        encoder_zero_bias=None, can_skew_ms=None, can_drop_prob=None,
                        dq_from_encoder=None, dq_filter_hz=None, surface=None)
    plan = cockpit.session_plan(a)
    assert plan["flag"], "the pinned sensing factors resolve to no flags at all"
    cockpit.apply_flag_plan(plan, args=a)
    assert {k: getattr(a, k) for k in SENSING_VALUES} == SENSING_VALUES


def test_a_cockpit_session_without_pinned_sensor_factors_is_left_alone():
    import cockpit
    from types import SimpleNamespace
    a = SimpleNamespace(profile="organiser", realism="off", with_=[], without=[],
                        ahrs_kp=None, gyro_vib=None, encoder_zero_bias=None, can_skew_ms=None)
    cockpit.apply_flag_plan(cockpit.session_plan(a), args=a)
    assert a.ahrs_kp is None and a.encoder_zero_bias is None      # realism.resolve still fills these


def test_a_whole_cockpit_session_carries_the_sensor_factors_into_the_live_rig(tmp_path):
    """The contract end to end: `hil.py cockpit` -> cmd_cockpit -> cmd_run -> LINK.hw_kw, the kwargs the
    rollout builds S2RSensors from. Only cmd_run's body is stubbed (it needs a Pi and a viewer)."""
    import cockpit
    import realism
    import s2r_hil
    from pathlib import Path

    POLICY = Path(__file__).resolve().parents[3] / "dark" / "submission" / "final.pt"
    if not POLICY.exists():
        pytest.skip("submission policy not in this checkout")

    a = s2r_hil.run_parser().parse_args(["--policy", str(POLICY)])
    a.profile, a.realism, a.js = "organiser", "eval", "none"
    a.with_, a.without = list(SENSING), []
    a.session_dir, a.track, a.extra_tracks, a.terra, a.cycle = str(tmp_path), None, False, False, "organiser"

    a.with_ += ["gyro_noise=0.05"]                             # an s2r-bucket pin, not a flag
    seen = {}

    def fake_run(args):
        realism.resolve(args)                                  # what cmd_run does before reading the flags
        seen["hw_kw"] = {k: getattr(args, k) for k in realism.HW_KEYS}
        seen["plan"] = getattr(args, "session_plan", None)
        return 0

    real_run, s2r_hil.cmd_run = s2r_hil.cmd_run, fake_run
    try:
        assert cockpit.cmd_cockpit(a, s2r_hil) == 0
    finally:
        s2r_hil.cmd_run = real_run
    assert {k: seen["hw_kw"][k] for k in SENSING_VALUES} == SENSING_VALUES
    # the rest of the plan reaches cmd_run too, so --with pins do not wait for the first F7 to mean anything
    assert (seen["plan"] or {}).get("s2r") == {"gyro_noise": 0.05}


def test_f7_pushes_the_sensing_flags_into_the_live_rig_and_names_what_it_cannot():
    """A preset change mid-session can rebuild the sensor stack; it cannot re-pour the ground under the robot."""
    import cockpit
    from types import SimpleNamespace
    L = SimpleNamespace(pending_preset="hard", profile="organiser", realism="eval", stats={},
                        session_with=SENSING + ["surface=grass"], session_without=[],
                        hw_kw={"ahrs_kp": 0.0, "gyro_vib": 0.0, "encoder_zero_bias": 0.0, "can_skew_ms": 0.0},
                        imu_cutoff_hz=0.0, surface="none", organiser_grass=False)
    assert cockpit.apply_preset_at_restart(L) is True
    assert {k: L.hw_kw[k] for k in SENSING_VALUES} == SENSING_VALUES
    assert L.hw_rebuild is True                                   # the rollout must rebuild its sensor stack
    assert L.surface == "none", "the ground is built once; F7 must not pretend otherwise"
    assert any("surface" in w for w in L.stats["hud_warnings"]), L.stats["hud_warnings"]

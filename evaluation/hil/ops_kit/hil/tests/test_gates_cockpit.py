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

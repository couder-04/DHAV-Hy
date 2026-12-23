import json
import numpy as np
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from core import benchmark as B, perturb as P  # noqa: E402
import factor_sweep as FS  # noqa: E402

W = np.array([0, 0, 0, 1] * 4, bool)


def test_one_factor_profile_sets_only_that_knob():
    p = P.make_profile("one:action_delay_ms=30", 0, W)
    assert p.action_delay_s == 0.03 and p.strength.min() == 1.0 and p.obs_delay_s == 0 and not p.is_ideal
    p = P.make_profile("one:mass_err_kg=-3", 0, W)
    assert p.mass_err_kg == -3 and p.action_delay_s == 0
    p = P.make_profile("one:wheel_friction=0.3", 0, W)
    assert np.allclose(p.extra_friction[W], 0.3) and np.allclose(p.extra_friction[~W], 0)


def test_unknown_knob_rejected():
    import pytest
    with pytest.raises(ValueError):
        P.make_profile("one:warp_speed=9", 0, W)
    with pytest.raises(ValueError):
        P.make_profile("nomdrop:warp", 0, W)


def test_every_factor_key_is_a_valid_profile_knob():
    for k, (levels, _) in FS.FACTORS.items():
        assert k in P.ONE_KEYS and k in FS.NEUTRAL and k in FS.NOMINAL_DELTA
        for v in levels:
            P.make_profile(f"one:{k}={v}", 0, W)


def test_nominal_split_consistency():
    nom = P.make_profile("nominal", 5, W)
    none_dropped = P.make_profile("nomdrop:", 5, W)
    assert none_dropped.action_delay_s == nom.action_delay_s and np.array_equal(none_dropped.strength, nom.strength)
    all_dropped = P.make_profile("nomdrop:" + ",".join(P.GROUPS), 5, W)
    ideal = P.make_profile("ideal", 5, W)
    for f in ("action_delay_s", "obs_delay_s", "mass_err_kg", "ground_friction_scale", "rolling_scale", "battery_sag", "gyro_noise_std"):
        assert getattr(all_dropped, f) == getattr(ideal, f)
    assert np.array_equal(all_dropped.strength, ideal.strength) and np.array_equal(all_dropped.com_err_m, ideal.com_err_m)
    only = P.make_profile("nomonly:action_delay", 5, W)
    assert only.action_delay_s == nom.action_delay_s and only.obs_delay_s == 0 and only.strength.min() == 1.0
    # every group name maps to real Perturbation fields
    for g, fs in P.GROUPS.items():
        for f in fs:
            assert hasattr(ideal, f), (g, f)


def _row(profile, fell, t=5.0, label="vx=9", seed=0, scenario="factor_probe"):
    return {"profile": profile, "fell": fell, "fall_time_s": t, "label": label, "seed": seed, "scenario": scenario, "_job": "x"}


def test_attribution_finds_necessary_and_sufficient_group():
    rows = [_row("nomdrop:", True)]
    for g in P.GROUPS:
        rows.append(_row(f"nomdrop:{g}", g != "obs_delay"))            # dropping obs_delay removes the fall
        rows.append(_row(f"nomonly:{g}", g == "obs_delay"))            # obs_delay alone reproduces it
    a = B.attribution(rows)[0]
    assert a["removing_this_group_alone_prevents_the_fall"] == ["obs_delay"] and a["this_group_alone_causes_a_fall"] == ["obs_delay"]
    assert a["verdict"] == "caused by obs_delay"


def test_attribution_interaction_and_not_reproduced():
    rows = [_row("nomdrop:", True)] + [_row(f"nomdrop:{g}", True) for g in P.GROUPS] + [_row(f"nomonly:{g}", False) for g in P.GROUPS]
    assert "interaction" in B.attribution(rows)[0]["verdict"]
    assert B.attribution([_row("nomdrop:", False)])[0]["verdict"] == "not reproduced"


def test_sweep_threshold_and_margin():
    rows = []
    for v in FS.FACTORS["action_delay_ms"][0]:
        rows.append(_row(f"one:action_delay_ms={v}", v >= 60, label="vx=9"))
    for v in FS.FACTORS["strength"][0]:
        rows.append(_row(f"one:strength={v}", v <= 0.55, label="vx=5"))
    r = B.sweep_thresholds(rows, FS.FACTORS, FS.NEUTRAL, FS.NOMINAL_DELTA)
    assert r["action_delay_ms"]["first_fall_value"] == 60 and abs(r["action_delay_ms"]["margin_x_nominal"] - 3.0) < 1e-9
    assert r["strength"]["first_fall_value"] == 0.55 and abs(r["strength"]["margin_x_nominal"] - 0.45 / 0.15) < 1e-9
    assert r["strength"]["first_fall_speeds"] == ["vx=5"]


def test_verdict_directions():
    assert B.verdict(0.0, 0.05, 0.2, False) == "PASS" and B.verdict(0.1, 0.05, 0.2, False) == "WARN" and B.verdict(0.5, 0.05, 0.2, False) == "FAIL"
    assert B.verdict(2.0, 1.5, 1.0) == "PASS" and B.verdict(0.5, 1.5, 1.0) == "FAIL" and B.verdict(None, 1, 1) == "N/A"


def test_policy_flag_uses_given_file(tmp_path):
    import subprocess
    import pytest
    if not (ROOT / "assets/policies/new/final.pt").exists():
        pytest.skip("no policy registered under assets/policies/new")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/bench.py"), "--policy", str(ROOT / "assets/policies/new/final.pt"), "--name", "_pytest",
                        "--backend", "mujoco", "--plan", "--stages", "realistic"], capture_output=True, text=True)
    assert r.returncode == 0 and "[realistic]" in r.stdout
    import shutil; shutil.rmtree(ROOT / "results/bench/_pytest", ignore_errors=True)

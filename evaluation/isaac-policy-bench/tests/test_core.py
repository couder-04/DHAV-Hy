from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import actuator, ground, metrics, obs, perturb, scenarios  # noqa: E402

FIELD = yaml.safe_load((ROOT / "configs/field.yaml").read_text())
RUN = yaml.safe_load((ROOT / "configs/run.yaml").read_text())
ROBOT = yaml.safe_load((ROOT / "configs/robot.yaml").read_text())


def test_robot_yaml_is_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/gen_robot_yaml.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_validate_configs_passes():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/validate_configs.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_p50_curve_values():
    assert actuator.p50_motoring(0) == pytest.approx(38.71)
    assert actuator.p50_motoring(5) == pytest.approx(38.71)               # plateau below the corner
    assert actuator.p50_motoring(20) == pytest.approx(53.34 - 0.9759 * 20 - 0.04997 * 400)
    assert actuator.p50_motoring(25) == 0.0
    assert actuator.p50_knee(6) == pytest.approx(2 * actuator.p50_motoring(12))
    assert actuator.p50_knee(13) == 0.0


def test_limits_scale_and_effort_cap():
    j = ROBOT["joints"]
    lim = actuator.ActuatorLimits(j["kind"], j["effort"], j["saturation"], j["velocity_limit"])
    lo, hi = lim.bounds(np.zeros(16))
    assert np.allclose(hi, np.tile([38.71, 38.71, 77.42, 14.0], 4)) and np.allclose(lo, -hi)
    lo2, hi2 = lim.bounds(np.zeros(16), scale=0.5)
    assert np.allclose(hi2, hi * 0.5)


def test_history_is_term_major_oldest_first():
    c = obs.Contract(ROBOT)
    h = obs.History(c)
    for k in range(8):
        f = obs.build_frame(c, [k, 0, 0], [0, 0, 0], [0, 0, -1], c.default, np.zeros(16), np.zeros(16))
        v = h.push(f)
    cmd_block = v[:18].reshape(6, 3)[:, 0]                                  # velocity_commands over 6 frames
    assert list(cmd_block) == [2, 3, 4, 5, 6, 7]                            # oldest first, newest last
    assert v.shape == (360,)


def test_wheel_columns_zero_in_joint_pos():
    c = obs.Contract(ROBOT)
    f = obs.build_frame(c, [0, 0, 0], [0, 0, 0], [0, 0, -1], c.default + 1.0, np.zeros(16), np.zeros(16))
    assert np.all(f["joint_pos_rel"][[3, 7, 11, 15]] == 0.0)
    assert np.all(f["joint_pos_rel"][[0, 1, 2]] == 1.0)


def test_zone_rects_cover_raster_exactly():
    zm = ground.build_zone_map(FIELD, "baseline", seed=0)
    area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1, _ in zm.rects())
    assert area == pytest.approx(zm.grid.size * zm.cell ** 2)
    cfg = {**FIELD, "zones": {**FIELD["zones"], "fixed": [{"rect": [-10, -5, 10, 5], "material": "mud"}]}}
    zm2 = ground.build_zone_map(cfg, "baseline")
    assert zm2.material_at(0, 0).name == "mud" and zm2.material_at(30, 20).name == "baseline"
    area2 = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1, _ in zm2.rects())
    assert area2 == pytest.approx(zm2.grid.size * zm2.cell ** 2)


def test_random_patches_are_seeded():
    cfg = {**FIELD, "zones": {**FIELD["zones"], "random_patches": {**FIELD["zones"]["random_patches"], "enabled": True}}}
    a, b, c = (ground.build_zone_map(cfg, "baseline", seed=s) for s in (1, 1, 2))
    assert np.array_equal(a.grid, b.grid) and not np.array_equal(a.grid, c.grid)


def test_overrides_change_only_the_base_material():
    zm = ground.build_zone_map(FIELD, "baseline", overrides={"static_friction": 0.2})
    assert zm.material_at(0, 0).static_friction == 0.2 and zm.material_at(0, 0).dyn == 0.2
    with pytest.raises(KeyError):
        ground.build_zone_map(FIELD, "baseline", overrides={"nope": 1})


def test_soft_ground_models_off_means_zero():
    assert ground.bekker_sinkage(50, 0.054, 0.06, 0.0, 1.0, 0.03) == 0.0
    assert ground.compaction_resistance(50, 0.054, 0.06, 0.0, 1.0, 0.03) == 0.0
    assert ground.rolling_resistance_torque(0.0, 50, 10) == 0.0
    assert np.all(ground.viscous_drag_force(0.0, [1, 2, 3]) == 0.0)


def test_soft_ground_models_directions_and_monotonicity():
    assert ground.rolling_resistance_torque(0.01, 50, 10) < 0 < ground.rolling_resistance_torque(0.01, 50, -10)
    assert ground.rolling_resistance_torque(0.02, 50, 10) < ground.rolling_resistance_torque(0.01, 50, 10)
    assert ground.rolling_resistance_torque(0.01, 56.2, 10) == pytest.approx(-0.01 * 56.2, rel=1e-6)   # torque = m x N
    f = ground.viscous_drag_force(20.0, [2.0, 0, 0])
    assert f[0] == pytest.approx(-40.0)
    s0, s1, s5 = (ground.suction_scale(t, 1.5) for t in (0, 1.5, 15))
    assert s0 == 0.0 < s1 < s5 <= 1.0
    z1 = ground.bekker_sinkage(25, 0.054, 0.06, 8.0e5, 1.0, 0.03)
    z2 = ground.bekker_sinkage(50, 0.054, 0.06, 8.0e5, 1.0, 0.03)
    assert 0 < z1 < z2 <= 0.03


def test_perturbation_ideal_is_identity_and_nominal_is_seeded():
    c = obs.Contract(ROBOT)
    ideal = perturb.make_profile("ideal", 0, c.is_wheel)
    sc = perturb.SensorCorruptor(ideal, 0)
    w, g, q, dq = sc([1, 2, 3], [0, 0, -1], np.zeros(16), np.ones(16))
    assert w == [1, 2, 3] and np.all(dq == 1)
    a, b = (perturb.make_profile("nominal", 5, c.is_wheel) for _ in range(2))
    d = perturb.make_profile("nominal", 6, c.is_wheel)
    assert a.action_delay_s == b.action_delay_s != d.action_delay_s
    assert 0.0 <= a.action_delay_s <= 0.02 and 0.0 <= a.obs_delay_s <= 0.01
    assert np.all((a.strength >= 0.85) & (a.strength <= 1.05)) and np.all(np.abs(a.kp_scale - 1) <= 0.1)
    assert np.allclose(a.tilt_rot @ a.tilt_rot.T, np.eye(3))
    assert a.torque_scale(60.0).max() <= 1.05 and a.torque_scale(0.0).min() >= 0.85


def test_delay_line():
    dl = perturb.DelayLine(3, 1)
    outs = []
    for k in range(8):
        dl.push([float(k)])
        outs.append(float(dl.get(3)[0]))
    assert outs[:3] == [0.0, 0.0, 0.0] and outs[3:] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert float(dl.get(0)[0]) == 7.0 and float(dl.get(99)[0]) == 4.0


def test_scenario_expansion_counts_and_sweeps():
    eps = scenarios.expand(RUN, FIELD)
    by = {}
    for e in eps:
        by.setdefault(e["scenario"], []).append(e)
    assert len(by["flat_speed_sweep"]) == 9
    mus = sorted({e["overrides"]["static_friction"] for e in by["friction_sweep"]})
    assert mus == [0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]
    rr = sorted({e["overrides"]["rolling_resistance_m"] for e in by["rolling_resistance_sweep"]})
    assert rr == [0.0, 0.00172, 0.0043, 0.0086, 0.0172]                      # metres
    assert [round(ground.rr_to_coeff(x), 3) for x in rr] == [0.0, 0.02, 0.05, 0.1, 0.2]    # the requested unitless values
    assert {e["material"] for e in by["rolling_presets"]} == {"training_conditions", "bench_assumption"}
    assert {e["material"] for e in by["surface_presets"]} == set(FIELD["presets"])
    assert all(not any(e["ground_models"].values()) for e in by["flat_speed_sweep"])      # OFF in baseline
    mud = {e["vars"]["model"]: e["ground_models"] for e in by["mud_ablation"]}
    assert not any(mud["none"].values()) and all(mud["all"].values()) and mud["suction"]["suction"] and not mud["suction"]["sinkage"]
    assert {e["slope_deg"] for e in by["slopes"]} == {5.0, 10.0, 15.0, 20.0, 25.0}
    assert by["dash_100m"][0]["dash"] and by["dash_100m"][0]["timeline"]["finish_gated"] is not None


def test_command_timeline():
    tl = scenarios.compile_schedule([{"stand": 3.0}, {"cmd": [2, 0, 0], "dur": 5.0}, {"push": [0, 1, 0], "at": 1.0}])
    assert scenarios.command_at(tl, 1.0) == (0.0, 0.0, 0.0) and scenarios.command_at(tl, 4.0) == (2.0, 0.0, 0.0)
    assert tl["pushes"] == [(9.0, (0.0, 1.0, 0.0))] and tl["total_s"] == 8.0


def test_metrics_and_fall_detection():
    assert metrics.is_fall(70, 0.4) and metrics.is_fall(10, 0.1) and not metrics.is_fall(10, 0.4)
    assert metrics.tilt_deg_from_gravity([0, 0, -1]) == pytest.approx(0.0)
    assert metrics.tilt_deg_from_gravity([1, 0, 0]) == pytest.approx(90.0)
    n = 300
    t = np.arange(n) * 0.02
    log = {"t": t, "cmd": np.tile([2.0, 0, 0], (n, 1)), "v_body": np.tile([1.8, 0, 0], (n, 1)), "tilt": np.full(n, 5.0),
           "height": np.full(n, 0.44), "power": np.full(n, 50.0), "fell": False, "dist": np.cumsum(np.full(n, 0.036))}
    m = metrics.episode_metrics(log, 22.9)
    assert m["rmse_vx"] == pytest.approx(0.2) and m["cost_of_transport"] > 0 and not m["fell"]
    agg = metrics.aggregate([m, {**m, "fell": True}])
    assert agg["success_rate"] == 0.5 and agg["fall_rate"] == 0.5


def test_parity_script_runs_and_passes():
    bench = ROOT.parent / "sim2real-bench"
    if not bench.exists():
        pytest.skip("sim2real-bench not next to isaac_eval")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/obs_parity_test.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]


def test_rolling_units_roundtrip_and_validation():
    assert ground.rr_to_coeff(0.01) == pytest.approx(0.1163, abs=1e-4)
    assert ground.rr_to_metres(ground.rr_to_coeff(0.0123)) == pytest.approx(0.0123)
    with pytest.raises(ValueError):
        ground.material_from_dict("x", {"rolling_resistance_m": 0.01, "rolling_resistance_coeff": 0.5})
    assert FIELD["materials"]["baseline"]["rolling_resistance_m"] == FIELD["materials"]["training_conditions"]["rolling_resistance_m"] == 0.0
    assert FIELD["materials"]["bench_assumption"]["rolling_resistance_m"] == 0.01
    assert all("rolling_resistance" not in m for m in FIELD["materials"].values())        # no unitless-only key left


def test_summarize_reports_both_rolling_units(tmp_path):
    import json
    sys.path.insert(0, str(ROOT / "scripts"))
    import summarize
    base = {"fell": False, "rmse_vx": 0.3, "rmse_vy": 0.1, "rmse_wz": 0.05, "peak_vx": 5.0, "cost_of_transport": 0.4,
            "energy_j": 1.0, "peak_tilt_deg": 5.0, "scenario": "rolling_presets", "profile": "ideal", "seed": 0,
            "slope_deg": 0.0, "ground_models": {}}
    rows = [{**base, "label": "preset=bench_assumption_vx=5", "material": "bench_assumption", "overrides": {}},
            {**base, "label": "preset=training_conditions_vx=5", "material": "training_conditions", "overrides": {}, "fell": True},
            {**base, "scenario": "rolling_resistance_sweep", "label": "rr_m=0.0086_vx=2", "material": "baseline",
             "overrides": {"rolling_resistance_m": 0.0086}}]
    s = summarize.summarize(rows)
    rr = {c["label"]: (c["rolling_resistance_m"], c["rolling_resistance_coeff"]) for c in s["cells"]}
    assert rr["preset=bench_assumption_vx=5"][0] == 0.01 and rr["preset=bench_assumption_vx=5"][1] == pytest.approx(0.1163, abs=1e-4)
    assert rr["preset=training_conditions_vx=5"] == (0.0, 0.0)
    assert rr["rr_m=0.0086_vx=2"][1] == pytest.approx(0.1, abs=1e-3)
    md = summarize.markdown(s)
    assert "rr [m]" in md and "Crr [unitless]" in md and "0.1163" in md
    assert s["totals"]["rolling_presets|ideal"] == {"episodes": 2, "falls": 1}


def test_deploy_actuator_law_matches_dc_formula():
    lim = actuator.ActuatorLimits(["hip", "thigh", "calf", "wheel"], [40, 40, 80, 14], [40, 40, 80, 14], [19.0315, 19.0315, 9.51575, 45.0], law="deploy")
    for v in (0.0, 5.0, 19.0315, 30.0, -10.0, -30.0):
        lo, hi = lim.bounds(np.full(4, v))
        vc = np.clip(v, -19.0315 * 2, 19.0315 * 2)
        assert abs(hi[0] - min(40 * (1 - vc / 19.0315), 40)) < 1e-9 and abs(lo[0] - max(40 * (-1 - vc / 19.0315), -40)) < 1e-9
    lo, hi = lim.bounds(np.array([25.0, 25.0, 12.0, 50.0]))
    assert hi[0] == 0.0 or hi[0] < 0 and lo[0] == -40.0 and lo[3] < 0          # past no-load: no drive, full braking
    p50 = actuator.ActuatorLimits(["hip", "thigh", "calf", "wheel"], [40, 40, 80, 14], [40, 40, 80, 14], [19.0315, 19.0315, 9.51575, 45.0])
    assert p50.bounds(np.full(4, 25.0))[0][0] == 0.0                              # P50 mirrored: no torque at all above 24.3 rad/s


def test_backlash_and_joint_compliance_affect_only_leg_encoders():
    c = obs.Contract(ROBOT)
    p = perturb.make_profile("one:backlash_rad=0.02;joint_compliance=0.001", 0, c.is_wheel)
    sc = perturb.SensorCorruptor(p, 0, is_wheel=c.is_wheel)
    q0 = np.zeros(16)
    tau = np.full(16, 10.0)
    _, _, q_enc0, _ = sc(np.zeros(3), [0, 0, -1], q0, np.zeros(16), tau=tau)
    assert np.allclose(q_enc0[~c.is_wheel], 0.01) and np.allclose(q_enc0[c.is_wheel], 0.0)
    # Moving within half the backlash (0.005 < 0.01) leaves leg backlash encoder latched at 0
    _, _, q_enc1, _ = sc(np.zeros(3), [0, 0, -1], np.full(16, 0.005), np.zeros(16), tau=np.zeros(16))
    assert np.allclose(q_enc1[~c.is_wheel], 0.0) and np.allclose(q_enc1[c.is_wheel], 0.005)


def test_rpi4_profile_models_compute_latency_and_jitter():
    c = obs.Contract(ROBOT)
    p = perturb.make_profile("rpi4", 0, c.is_wheel)
    assert p.name == "rpi4"
    assert 0.0055 <= p.action_delay_s <= 0.0085
    assert p.action_jitter_s == pytest.approx(0.0015)
    assert p.frame_dropout == pytest.approx(0.0)
    assert p.mass_err_kg == 0.0 and np.all(p.strength == 1.0)


def test_episode_metrics_logs_hil_benchmark_fields():
    t = np.linspace(0.0, 3.0, 151)
    cmd = np.tile([2.0, 0.0, 0.0], (len(t), 1))
    v = np.tile([1.8, 0.0, 0.0], (len(t), 1))
    q = np.zeros((len(t), 16))
    q[:, 0] = 0.25
    log = {
        "t": t, "cmd": cmd, "v_body": v, "tilt": np.full(len(t), 5.0),
        "roll_deg": np.full(len(t), 3.0), "pitch_deg": np.full(len(t), -4.0),
        "height": np.full(len(t), 0.44), "power": np.full(len(t), 50.0),
        "dist": t * 1.8, "y": np.linspace(0.0, 0.5, len(t)), "q": q,
        "compute_ms": np.full(len(t), 1.2), "grf_bw": np.full(len(t), 1.15), "fell": False,
    }
    m = metrics.episode_metrics(log, 22.914)
    for k in ("peak_1s_m_s", "vx_ratio", "track_lin_exp", "track_yaw_exp", "roll_maxabs_deg",
              "pitch_maxabs_deg", "hip_abs_max", "hip_abs_max_rolling", "lane_max_m", "grf_foot_peak_bw", "compute_ms"):
        assert k in m, k
    assert m["roll_maxabs_deg"] == pytest.approx(3.0) and m["pitch_maxabs_deg"] == pytest.approx(4.0)
    assert m["hip_abs_max"] == pytest.approx(0.25) and m["lane_max_m"] == pytest.approx(0.5)
    assert m["grf_foot_peak_bw"] == pytest.approx(1.15) and m["compute_ms"]["p50"] == pytest.approx(1.2)

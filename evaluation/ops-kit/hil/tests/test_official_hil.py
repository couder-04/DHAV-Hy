"""Task 6b: official package helpers (strip timing, B1 collapse, hardware filter)."""
from __future__ import annotations

import sys
from pathlib import Path

HIL = Path(__file__).resolve().parents[1]
OPS = HIL.parent
XT = OPS.parent
for p in (HIL, OPS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from official_hil import TIMING_KEYS, drop_b1_keep_pi_nominal, strip_timing  # noqa: E402


def test_strip_timing_leaves_motor_and_ground_keys():
    w = {
        "cmd_delay_ms": 40.0,
        "obs_delay_ms": 10.0,
        "leg_kt": 0.85,
        "mu": 0.5,
        "payload_kg": 7.0,
        "seed": 1,
    }
    out, notes = strip_timing(w)
    assert all(k not in out for k in TIMING_KEYS)
    assert out["leg_kt"] == 0.85 and out["mu"] == 0.5 and out["payload_kg"] == 7.0
    assert notes["cmd_delay_ms"] == 40.0 and notes["obs_delay_ms"] == 10.0


def test_hardware_filter_partition_matches_package():
    # Assert non-B1 realistic count separately from B1 quirks (#20) — do NOT assert kept==26 on raw 42
    from official_bench_package.scenarios import build_edge_scenarios
    from official_bench_package.hardware_filter import check

    edges = build_edge_scenarios("/p.pt", "/d.yaml", 8.0, include_uneven=True)
    assert len(edges) == 42
    non_b1 = [j for j in edges if not str(j.get("tag", "")).startswith("B1_")]
    realistic_non_b1 = [j for j in non_b1 if check(j)[0]]
    assert len(realistic_non_b1) == 24
    # After drop_b1_keep_pi_nominal: 24 + pi_nominal = 25 realistic (#lock ob-realistic)


def test_job_plan_reaches_the_official_world():
    """A factor set is only real if it lands in the world the physics is built from."""
    from official_hil import job_world

    raw = {"world": {"leg_kt": 0.85, "cmd_delay_ms": 20.0, "seed": 3}, "pushes": []}
    job = {"seed": 1, "plan": {"world": {"wheel_wmax": 33.0, "voltage": 0.9, "mu": "mu:0.4"},
                               "flag": {"act_lag_ms": 12.0, "bus_delay_ms": 3.0},
                               "event": {"payload": [10.0, 5.0, -3.0, 14.0], "push": [250.0, 0.1]}}}
    jw = job_world(job, raw, 16.5)
    w = jw["world"]
    assert w["leg_kt"] == 0.85 and w["wheel_wmax"] == 33.0 and w["voltage"] == 0.9 and w["mu"] == 0.4
    assert "cmd_delay_ms" not in w and jw["timing_notes"] == {"cmd_delay_ms": 20.0}
    assert (w["payload_kg"], w["payload_x"], w["payload_y"], w["payload_z"]) == (10.0, 0.05, -0.03, 0.14)
    (p,) = jw["pushes"]
    assert abs(p["fy"]) == 250.0 and p["dur"] == 0.1 and p["site"] == "com" and 1.0 <= p["t"] <= 14.5
    assert jw["flags"] == {"act_lag_ms": 12.0, "act_jitter_ms": None, "bus_delay_ms": 3.0, "obs_delay_ms": None}
    # a named surface draws inside its own mu range; a name the package cannot set is reported, not silently used
    mu = job_world({"seed": 2, "plan": {"world": {"mu": "marble"}}}, {"world": {}}, 10.0)["world"]["mu"]
    assert 0.30 <= mu <= 0.45
    bad = job_world({"plan": {"world": {"mu": "organiser"}}}, {"world": {}}, 10.0)
    assert "mu" not in bad["world"] and bad["notes"]


def test_slope_reaches_the_imu():
    """The package tilts gravity over a flat floor and feeds the policy gravity in body axes. The Pi derives
    gravity from the quaternion with a fixed (0, 0, -1), so the quaternion sent must already carry the slope."""
    import math

    import numpy as np

    from sensors import _quat_to_R, imu_quat, imu_tilt_deg

    def pkg_gravity(slope, side):
        s, d = math.radians(slope), math.radians(side)
        ry = np.array([[math.cos(s), 0, math.sin(s)], [0, 1, 0], [-math.sin(s), 0, math.cos(s)]])
        rx = np.array([[1, 0, 0], [0, math.cos(d), -math.sin(d)], [0, math.sin(d), math.cos(d)]])
        return ry @ rx @ np.array([0.0, 0.0, -9.81])

    rng = np.random.default_rng(0)
    for slope, side in ((25, 0), (-25, 0), (0, 8), (-15, 8)):
        g = pkg_gravity(slope, side)
        for _ in range(20):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            want = _quat_to_R(q).T @ (g / np.linalg.norm(g))                 # what the package gives the policy
            got = _quat_to_R(imu_quat(q, g)).T @ np.array([0.0, 0.0, -1.0])  # what the Pi computes
            assert np.allclose(want, got, atol=1e-9)
    assert abs(imu_tilt_deg([1, 0, 0, 0], pkg_gravity(25, 0)) - 25.0) < 1e-6
    q = np.array([0.9, 0.1, -0.2, 0.3])
    assert imu_quat(q, [0.0, 0.0, -9.81]) is not None and np.array_equal(imu_quat(q, [0.0, 0.0, -9.81]), q)


def test_gravity_bias_is_a_mounting_tilt():
    import numpy as np

    from official_hil import gravity_bias_rotation

    g0 = np.array([0.0, 0.0, -1.0])
    assert np.array_equal(gravity_bias_rotation(np.zeros(3)), np.eye(3))
    for b in ([0.03, -0.02, 0.01], [-0.05, 0.05, 0.0]):
        want = (g0 + np.asarray(b)) / np.linalg.norm(g0 + np.asarray(b))
        assert np.allclose(gravity_bias_rotation(b) @ g0, want, atol=1e-12)


def test_summary_is_the_packages():
    """Same windows as rollout_engine: braking is not creep, hip splay only while rolling straight, ratios only
    where a command is asked for."""
    import numpy as np

    from official_hil import summarise

    dt, n = 0.02, 500
    t = np.arange(n) * dt
    cmd_vx = np.where((t >= 1.0) & (t < 6.0), 2.0, 0.0)
    vx = np.where((t >= 1.0) & (t < 6.0), 1.6, 0.0)
    vx[(t >= 6.0) & (t < 7.0)] = 0.5            # still stopping inside the 1 s + |v|/2 allowance
    vx[t >= 9.0] = 0.01                         # real creep afterwards: 1 s * 0.01 m/s
    T = {"t": t.tolist(), "vx": vx.tolist(), "vy": [0.0] * n, "wz": [0.0] * n, "cmd_vx": cmd_vx.tolist(),
         "cmd_vy": [0.0] * n, "cmd_wz": [0.0] * n, "gz": [-1.0] * n, "roll": [1.0] * n, "pitch": [-2.0] * n,
         "py": [0.1] * n, "knee": [0.2] * n, "hip": [0.05] * n, "same_wheel": [0.4] * n, "grf_all": [True] * n}
    s = summarise(T, tag="x", raw={"checks": {}}, world={}, pushes=[], policy_dt=dt, x_end=8.0, mass=22.9,
                  energy_j=100.0, fell=False, fell_at_s=None, t_100m=None, self_steps=0, self_pairs={},
                  min_clearance=float("inf"), grf_win_max=[100.0])
    assert s["vx_ratio"] == 0.8 and s["yaw_ratio"] == 1.0
    assert abs(s["standstill_creep_m"] - 0.01) < 2e-3
    assert s["hip_abs_max_rolling"] == 0.05 and s["min_clearance_m"] == 0.1 and s["contact_all_frac"] == 1.0
    # every field the package's grader reads is there
    from official_hil import _ensure_pkg

    _OC, RE = _ensure_pkg()
    safety, passed, reasons = RE._grade_rollout(s, {"max_creep_m": 0.25, "min_vx_ratio": 0.5})
    assert safety and passed and reasons == []


def test_wall_clock_is_refused(tmp_path):
    """Unpaced wall-clock time would turn the Mac's speed into the robot's delay: refused, not scored."""
    import json

    import pytest

    from official_hil import run_job

    jp = tmp_path / "j.json"
    jp.write_text(json.dumps({"case": {"spec": {"world": {}}}, "policy": "/p.pt", "link": {"clock": "wall"}}))
    with pytest.raises(ValueError, match="sim clock only"):
        run_job(jp)


def test_rig_reproduces_the_package_with_no_delay(local_pi, capsys):
    """Zero MODEL delay, zero noise: the rig (policy over UDP) and the package (policy in process) are the same
    closed loop, on the flat and on a slope. A difference is a rig bug, never the policy."""
    sys.path.insert(0, str(HIL / "scripts"))
    import official_parity as OP

    POLICY = str(XT / "dark" / "submission" / "final.pt")
    sp, tp = local_pi
    for world in ("{}", '{"slope_deg": 10, "side_deg": 5}'):
        rc = OP.main(["--policy", POLICY, "--sensor-port", str(sp), "--target-port", str(tp), "--secs", "5",
                      "--world", world])
        assert rc == 0, capsys.readouterr().out[-1500:]


def test_b1_collapsed_to_pi_nominal():
    from official_bench_package.scenarios import build_edge_scenarios

    edges = build_edge_scenarios("/p.pt", "/d.yaml", 8.0, include_uneven=True)
    quick = build_edge_scenarios("/p.pt", "/d.yaml", 8.0, include_uneven=True, quick=True)
    assert len(edges) == 42 and len(quick) == 28  # 27 without uneven — never use 27 when uneven is on
    rig = drop_b1_keep_pi_nominal(edges)
    qrig = drop_b1_keep_pi_nominal(quick)
    assert len(rig) == 34 and len(qrig) == 26
    assert {j["tag"] for j in rig if j["tag"].startswith("B1_")} == set()
    assert sum(1 for j in rig if j["tag"] == "pi_nominal") == 1

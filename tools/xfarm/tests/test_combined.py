"""xfarm 2.0: combined robust table (envsuite E + starter-kit sweep O + sprint stress R).

Synthetic inputs only (no MuJoCo): every formula is checked against a hand calculation."""

import csv
import json

import pytest

from xfarm import combined as C


def _envsuite(tmp, *, gate=True, mrs_table=None, dash_t=40.0, stress=None, terrain=(1, 1)):
    mrs_table = mrs_table or {"1": {"survival": True, "mean_vx_mps": 1.0, "rel_err": 0.0},
                              "2": {"survival": True, "mean_vx_mps": 1.95, "rel_err": 0.025},
                              "3": {"survival": True, "mean_vx_mps": 2.8, "rel_err": 0.0667}}
    pts = {k: v for k, v in mrs_table.items()}
    mrs = C.mrs_chain({float(k): (v["survival"], v["mean_vx_mps"]) for k, v in pts.items()})
    stress = stress if stress is not None else [(1, 2.0, True), (1, 1.0, True), (0, 0.0, False)]
    res = {"suite_version": "v1.2.2", "selection": {
        "gate": {"pass": gate, "reasons": [] if gate else ["torque>80% of available for >0.1 s at x"],
                 "n_reasons": 0 if gate else 1},
        "max_reliable_speed_mps": mrs, "mrs_table": mrs_table, "robust_speed_mps": 1.0,
        "dash": {"time_100m_s": dash_t, "crossed_all": dash_t is not None},
        "degradation": 0.1, "hardware_load_index": 1.0, "nominal_top_speed_mps": 2.9, "nominal_cot": 0.3},
        "scenarios": {
            "stress_voltage": {"points": [[{"cmd": [2.0, 0, 0], "survival": s, "mean_vx_mps": v,
                                            "meta": {"inside_training_range": inside}} for s, v, inside in stress]]},
            "terrain_sweep_flat": {"points": [[{"survival": s} for s in terrain]]}}}
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "results.json").write_text(json.dumps(res))
    return tmp


def _org(tmp, *, falls=0, fwd=((0.5, 0.5), (1.0, 1.0), (1.5, 1.5), (2.0, 1.9), (2.5, 2.1)), head=None):
    (tmp / "flat").mkdir(parents=True, exist_ok=True)
    (tmp / "terrain").mkdir(parents=True, exist_ok=True)
    cols = ["terrain", "axis", "cmd_vx", "vx_mean", "track_lin_exp", "cot", "alive_frac", "fell"]
    rows = [{"terrain": "flat", "axis": "forward", "cmd_vx": c, "vx_mean": v, "track_lin_exp": 0.8, "cot": 1.0,
             "alive_frac": 1.0, "fell": False} for c, v in fwd]
    rows += [{"terrain": "flat", "axis": "yaw", "cmd_vx": 0.0, "vx_mean": 0.0, "track_lin_exp": 0.8, "cot": 1.0,
              "alive_frac": 0.5 if i < falls else 1.0, "fell": i < falls} for i in range(2)]
    for sub, rs in (("flat", rows), ("terrain", [{**rows[0], "terrain": "rough"}])):
        with (tmp / sub / "runs.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rs)
    o = C.org_block(tmp)
    h = {"org_falls": o["falls"], "org_runs": len(o["flat"]), "org_vx_max_achieved": o["vx_max_achieved"],
         "org_cot": o["cot"], "org_track_lin_exp": o["track_lin_exp"]}
    (tmp / "orgcheck.json").write_text(json.dumps({**h, **(head or {})}))
    return tmp


def _sprint(tmp, *, worst_falls=True, nominal_sat_ok=True):
    rows = []
    for name, (kind, val, gated) in C.SPRINT_POINTS.items():
        for seed in (0, 1):
            fell = name == "combined_worst" and worst_falls
            rows.append({"point": name, "seed": seed, "gated": gated, "vx_cmd": 3.0,
                         "survival": 0 if fell else 1, "mean_vx_mps": 1.5 if fell else 3.0,
                         "sat80_gate_ok": nominal_sat_ok or name != "nominal", "yaw_drift_deg": 1.0,
                         "self_collision_s": 0.0, "trunk_contact": False})
    p = tmp / "sprint.json"
    p.write_text(json.dumps({"vx_cmd": 3.0, "rows": rows}))
    return p


def test_mrs_chain_command_vs_reached():
    pts = {1.0: (True, 1.0), 2.0: (True, 1.95), 3.0: (True, 2.8), 3.4: (True, 3.06), 3.5: (True, 3.06)}
    # 3.06 / 3.4 is inside the 10 % band (plateau passes), 3.06 / 3.5 is not
    assert C.mrs_chain(pts) == 3.4
    assert C.mrs_chain(pts, reached=True) == 3.06
    assert C.mrs_chain({1.0: (False, 1.0), 2.0: (True, 2.0)}) == 0.0
    assert C.mrs_chain({1.0: (True, 1.0), 2.0: (True, 1.7), 3.0: (True, 3.0)}) == 1.0  # chain stops at first fail


def test_full_pass_and_hand_computed_score(tmp_path):
    e = C.envsuite_block(_envsuite(tmp_path / "e"))
    o = C.org_block(_org(tmp_path / "o"))
    r = C.sprint_block(_sprint(tmp_path, worst_falls=False))
    row = C.combine("p", e, o, r)
    assert row["gate"] == "pass" and row["missing"] == "" and row["checks"] == "ok"
    # E chain: 1, 2, 3 all pass -> MRS 3, reached 2.8; O chain 0.5..2.5: 2.1/2.5 = 16 % fails -> 2.0, reached 1.9
    assert e["mrs"] == 3.0 and e["mrs_reached"] == 2.8 and o["mrs"] == 2.0 and o["mrs_reached"] == 1.9
    assert row["reliable_speed"] == 1.9
    speed = 0.5 * (1.9 / C.CEIL) + 0.5 * ((100 / 40) / C.CEIL)
    ret = [1.0, 0.5] + [1.0] * len(C.SPRINT_POINTS)            # out-of-range E stress point excluded
    robust = 0.5 * sum(ret) / len(ret) + 0.5 * 0.5
    e_err = (0.0 + 0.025 + 0.0667) / 3
    tracking = 0.5 * 0.8 + 0.5 * (1 - e_err / 0.10)
    terrain = 0.5 * 1.0 + 0.5 * 1.0
    eff = 0.5 * (1 / (1 + 1.0)) + 0.5 * (1 / (1 + 1.0))
    want = 100 * (0.40 * speed + 0.25 * robust + 0.15 * tracking + 0.10 * terrain + 0.10 * eff)
    assert row["score"] == pytest.approx(want, abs=0.06)
    assert row["t_speed"] == pytest.approx(speed, abs=1e-3) and row["t_robust"] == pytest.approx(robust, abs=1e-3)


def test_gate_reasons_and_incomplete(tmp_path):
    e = C.envsuite_block(_envsuite(tmp_path / "e", gate=False))
    o = C.org_block(_org(tmp_path / "o", falls=1))
    r = C.sprint_block(_sprint(tmp_path, nominal_sat_ok=False))
    row = C.combine("p", e, o, r)
    assert row["gate"] == "FAIL"
    for bit in ("E gate: torque>80%", "O flat sweep: 1 fall", "R sprint nominal: torque"):
        assert bit in row["gate_reasons"]
    assert "combined_worst" not in row["gate_reasons"]          # reported, never gated
    assert row["R_combined_worst_survives"] is False
    # a missing source is never a pass
    row2 = C.combine("q", None, C.org_block(_org(tmp_path / "o2")), None)
    assert row2["gate"] == "incomplete" and row2["missing"] == "E,R"


def test_checks_catch_wrong_headline_and_impossible_speed(tmp_path):
    o = C.org_block(_org(tmp_path / "o", head={"org_falls": 5}))
    assert any("org_falls 5 != recomputed 0" in c for c in C.check_org(o))
    fast = {"1": {"survival": True, "mean_vx_mps": 1.0, "rel_err": 0.0},
            "4": {"survival": True, "mean_vx_mps": 4.0, "rel_err": 0.0}}
    e = C.envsuite_block(_envsuite(tmp_path / "e", mrs_table=fast))
    row = C.combine("p", e, None, None)
    assert "free-wheel speed" in row["checks"]
    # a results.json whose MRS disagrees with its own table is flagged
    e["mrs"] = 1.0
    assert any("E MRS 1.0 != recomputed 4.0" in c for c in C.check_envsuite(e))


def test_table_orders_pass_incomplete_fail(tmp_path):
    (tmp_path / "r1").mkdir()
    good = (str(_envsuite(tmp_path / "e1")), str(_org(tmp_path / "o1")), str(_sprint(tmp_path / "r1", worst_falls=False)))
    bad = (str(_envsuite(tmp_path / "e2", gate=False)), "-", "-")
    part = ("-", str(_org(tmp_path / "o3")), "-")
    rows = C.table([("bad", *bad), ("part", *part), ("good", *good)])
    assert [r["policy"] for r in rows] == ["good", "part", "bad"] and [r["rank"] for r in rows] == [1, 2, 3]
    assert "| 1 | good | pass |" in C.render(rows)


def test_low_speed_overshoot_does_not_zero_reliable_speed(tmp_path):
    # overshoot of 18 % at 0.25 m/s breaks the envsuite chain, but the reliable-speed chain starts at 2.0
    table = {"0.25": {"survival": True, "mean_vx_mps": 0.295, "rel_err": 0.18},
             "2": {"survival": True, "mean_vx_mps": 2.1, "rel_err": 0.05},
             "2.5": {"survival": True, "mean_vx_mps": 2.6, "rel_err": 0.04},
             "3": {"survival": True, "mean_vx_mps": 2.6, "rel_err": 0.1333}}
    e = C.envsuite_block(_envsuite(tmp_path / "e", mrs_table=table))
    assert e["mrs"] == 0.0 and e["mrs_reached"] == 2.6            # envsuite's own MRS vs ours
    assert e["track_rel_err"] == pytest.approx((0.18 + 0.05 + 0.04) / 3)  # overshoot still costs tracking


def test_dash_at_fallback_speed_does_not_count(tmp_path):
    d = _envsuite(tmp_path / "e")
    res = json.loads((d / "results.json").read_text())
    res["selection"]["mrs_used_for_dash_and_turn"] = {"mrs_mps": 5.0, "fallback": True}
    (d / "results.json").write_text(json.dumps(res))
    e = C.envsuite_block(d)
    assert e["dash_fallback"] and e["dash_speed"] == 0.0 and e["dash_time_s"] == 40.0

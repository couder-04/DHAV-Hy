"""`envsuite judge`: reading results, the verdict, the written judgement. Synthetic data, no robot assets needed."""

from __future__ import annotations

import json

from envsuite import judge


def _pt(trial, axis, value, *, fell=False, end="timeout", t=10.0, tilt=5.0, cmd=(2.0, 0, 0), peak=2.0, col=0.0,
        nominal=False, inside=True):
    return {"trial": trial, "termination_reason": end, "survival": 0 if fell else 1,
            "meta": {"axis": axis, "value": value, "unit": "m/s", "nominal": nominal, "inside_training_range": inside},
            "peak_tilt_deg": tilt, "episode_length_s": t, "cmd": list(cmd), "mean_vx_mps": peak * 0.8,
            "peak_vx_mps": peak, "self_collision_s": col, "trunk_contact": False}


def _results(points):
    return {"scenarios": {"cmd_sweep_flat": {"points": [points]}}, "aggregate": {"score": 0.5}}


def _bench(passed=(4, 1), gates_ok=True):
    fac = {}
    for (n, k) in zip(("a_factor", "b_factor"), passed):
        fac[n] = {"group": "timing", "unit": "s", "source": "assumed",
                  "margin": {"passed_levels": k, "of": 4, "max_value": 0.01 if k else None, "beyond_range": k == 4},
                  "levels": [{"level": i, "value": 0.01 * (i + 1), "success_rate": 1.0 if i < k else 0.0,
                              "per_scenario": {"flat_cruise": "timeout" if i < k else "tilt (fail)"}}
                             for i in range(4)]}
    gate = {"baseline": {"pass": gates_ok}, "margin": {"pass": gates_ok}, "overall": gates_ok}
    return {"sweep": {"factors": fac, "nominal_rate": 1.0}, "gates": gate,
            "combined": {"severity_level": 1, "runs": 10, "success": 8, "success_rate": 0.8, "falls": 2},
            "adversarial": {"worst_case_fell": True, "strongest_factors": ["b_factor"]}, "scenarios": ["flat_cruise"]}


def test_fall_is_found_with_where_and_when():
    res = _results([_pt("v2", "vx", 2, peak=2.1), _pt("v6", "vx", 6, fell=True, end="tilt", t=2.1, tilt=152, peak=1.0)])
    an = judge.analyse(res, None)
    p = an["performance"]
    assert len(p["falls"]) == 1 and p["falls"][0]["t_end"] == 2.1
    assert p["fastest_clean"]["peak_vx"] == 2.1
    md = judge.write_markdown(an, "x.pt", "quick", {})
    assert "Fell in **1** of 2" in md and "tilt" in md and "2.1 s" in md


def test_speed_collapse_is_flagged():
    pts = [_pt(f"v{c}", "vx", c, cmd=(c, 0, 0), peak=pk) for c, pk in ((5, 6.4), (8, 9.2), (9, 6.8), (10, 6.7))]
    an = judge.analyse(_results(pts), None)
    c = an["performance"]["collapse"]
    assert c and c["from_cmd"] == 9 and c["peak_before"] == 9.2


def test_worst_episode_wins_when_trials_repeat():
    ok, bad = _pt("t", "vx", 3), _pt("t", "vx", 3, fell=True, end="tilt")
    res = {"scenarios": {"s": {"points": [[ok], [bad]]}}}
    assert judge.collect_trials(res)[0]["fell"] is True


def test_verdict_levels():
    clean = judge.analyse(_results([_pt("a", "vx", 1)]), _bench())
    assert judge.verdict(clean)[0] == "PASS"
    nominal_fall = judge.analyse(_results([_pt("n", None, None, fell=True, end="tilt", nominal=True)]), None)
    assert judge.verdict(nominal_fall)[0] == "NOT READY"
    ordinary = judge.analyse(_results([_pt("c", None, None, fell=True, end="tilt")]), None)
    assert judge.verdict(ordinary)[0] == "NOT READY"           # an ordinary command-sweep fall is not 'soft'
    outside = judge.analyse(_results([_pt("o", "vx", 9, fell=True, end="tilt", inside=False)]), None)
    assert judge.verdict(outside)[0] == "CONDITIONAL"
    gate_fail = judge.analyse(_results([_pt("a", "vx", 1)]), _bench(gates_ok=False))
    assert judge.verdict(gate_fail)[0] in ("CONDITIONAL", "NOT READY")
    col = judge.analyse(_results([_pt("a", "vx", 1, col=0.4)]), None)
    lab, why = judge.verdict(col)
    assert lab == "CONDITIONAL" and any("touch" in w for w in why)


def test_weak_factors_listed_and_assumption_banner_present():
    an = judge.analyse(_results([_pt("a", "vx", 1)]), _bench())
    assert [n for n, _ in an["robustness"]["weak"]] == ["b_factor"]
    md = judge.write_markdown(an, "x.pt", "quick", {})
    assert "assumed" in md and "b_factor" in md and "1/4" in md


def test_graphs_and_html_are_written(tmp_path):
    import pytest
    pytest.importorskip("matplotlib")
    pts = [_pt("v1", "vx", 1), _pt("v6", "vx", 6, fell=True, end="tilt", t=2.0, tilt=150, col=0.2, cmd=(6, 0, 0))]
    an = judge.analyse(_results(pts), _bench())
    g = judge.draw_graphs(an, tmp_path)
    assert {"where_it_fell", "speed_response", "self_collision", "factor_margin"} <= set(g)
    for rel in g.values():
        assert (tmp_path / rel).stat().st_size > 1000
    md = judge.write_markdown(an, "x.pt", "quick", g)
    html = judge.write_html(md, tmp_path, g).read_text()
    assert "data:image/png;base64" in html and "<table>" in html


def test_cli_registers_judge():
    from envsuite import cli
    import argparse
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
        cli.main(["judge", "--help"])
    out = buf.getvalue()
    assert "--profile" in out and "quick" in out
    assert json.loads(json.dumps(sorted(judge.PROFILES))) == ["full", "quick", "standard"]


def test_vector_valued_trial_meta_does_not_crash():
    r = _pt("c", "cmd", [1.0, 0.5, 0.0], fell=True, end="tilt")
    an = judge.analyse(_results([r]), None)
    md = judge.write_markdown(an, "x.pt", "quick", {})
    assert "(1, 0.5, 0)" in md

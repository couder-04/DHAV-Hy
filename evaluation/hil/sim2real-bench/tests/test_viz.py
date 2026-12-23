"""Ideal-vs-real graphs: the parts that need no robot assets (selection logic, report injection, failure isolation)."""
import sys

import pytest

pytest.importorskip("matplotlib")

from envsuite import factors as F  # noqa: E402
from envsuite import real_bench as rb  # noqa: E402
from envsuite import viz  # noqa: E402


def _bench(rates, per_scenario):
    return {"sweep": {"scored_scenarios": ["flat_cruise", "ripples", "push"],
                      "factors": {"cmd_delay_leg": {"levels": [
                          {"value": 0.01 * (i + 1), "success_rate": r, "per_scenario": per_scenario[i]}
                          for i, r in enumerate(rates)]}}}}


def _fac():
    return next(f for f in F.load_factors() if f.name == "cmd_delay_leg")


def test_choose_picks_first_failing_level_and_a_scenario_where_it_failed():
    ok = {"flat_cruise": "timeout", "ripples": "timeout", "push": "timeout"}
    bad = {"flat_cruise": "timeout", "ripples": "timeout", "push": "tilt (fail)"}
    b = _bench([1, 1, 0.5, 0.5], [ok, ok, bad, bad])
    li, val, scen, out = viz.choose(_fac(), b, "auto", "ripples")
    assert (li, scen, out) == (2, "push", "tilt (fail)") and val == pytest.approx(0.03)


def test_choose_uses_strongest_level_and_default_scenario_when_nothing_failed():
    ok = {"flat_cruise": "timeout", "ripples": "timeout", "push": "timeout"}
    li, val, scen, out = viz.choose(_fac(), _bench([1, 1, 1, 1], [ok] * 4), "auto", "ripples")
    assert (li, scen, out) == (3, "ripples", "timeout") and val == pytest.approx(0.04)


def test_choose_without_bench_data_and_with_explicit_level():
    f = _fac()
    assert viz.choose(f, None, "auto", "ripples")[:3] == (len(f.levels) - 1, f.levels[-1], "ripples")
    assert viz.choose(f, None, "2", "ripples")[0] == 1


def test_inject_is_idempotent_keeps_the_original_and_adds_a_jump_link(tmp_path):
    rep = tmp_path / "report.html"
    original = "<html><body><h1>Hardware-readiness report</h1></body></html>"
    rep.write_text(original, encoding="utf-8")
    viz.inject(rep, viz.block(dict(policy="p.pt", scenario="s", nav=""), ["<h2>one</h2>"]))
    first = rep.read_text(encoding="utf-8")
    viz.inject(rep, viz.block(dict(policy="p.pt", scenario="s", nav=""), ["<h2>one</h2>"]))
    again = rep.read_text(encoding="utf-8")
    assert first == again                                   # running twice does not stack copies
    assert again.count("id=s2r-graphs") == 1 and "#s2r-graphs" in again
    assert again.index("Hardware-readiness report") < again.index("id=s2r-graphs") < again.index("</body>")
    assert (tmp_path / "report.orig.html").read_text(encoding="utf-8") == original


def test_delay_note_states_the_configured_delay_exactly():
    f = _fac()
    assert "60 ms" in viz.delay_note(f, 0.06) and "3.0 policy steps" in viz.delay_note(f, 0.06)
    assert viz.delay_note(next(x for x in F.load_factors() if x.name == "leg_kp"), 0.9) is None


def test_every_modelled_factor_has_a_graph_spec_and_a_caption():
    names = {f.name for f in F.modelled()}
    assert names <= set(viz.FACTOR_SPEC) and names <= set(viz.CAPTIONS)
    assert set(viz.FACTOR_SPEC.values()) <= set(viz.SPECS)


def test_a_graph_failure_never_fails_the_benchmark(monkeypatch):
    msgs = []

    def boom(*a, **k):
        raise RuntimeError("no display")

    monkeypatch.setattr(viz, "generate", boom)
    rb._add_graphs({}, "p.pt", "out", None, None, None, {}, None, msgs.append)
    assert msgs and "graphs failed" in msgs[0] and "without them" in msgs[0]


def test_missing_matplotlib_only_skips_the_graphs(monkeypatch):
    msgs = []
    import envsuite
    monkeypatch.delattr(envsuite, "viz", raising=False)         # the package attribute would otherwise still resolve
    monkeypatch.setitem(sys.modules, "envsuite.viz", None)      # `from . import viz` -> ImportError
    rb._add_graphs({}, "p.pt", "out", None, None, None, {}, None, msgs.append)
    assert msgs and "graphs skipped" in msgs[0]

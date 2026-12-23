import pytest

import randomize as R


def test_wilson_gate_requires_n16():
    assert R.wilson_gates(8) is False and R.wilson_gates(16) is True
    lo, hi = R.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)


def test_draws_are_reproducible_and_respect_case_and_without():
    cases = {"a": "drive", "b": "envsuite"}
    d1 = R.draws(12, 7, ["a", "b"], None, world_of=cases.get, without=["payload"])
    d2 = R.draws(12, 7, ["a", "b"], None, world_of=cases.get, without=["payload"])
    assert d1 == d2 and {d["case"] for d in d1} == {"a", "b"}
    assert [d["i"] for d in d1] == list(range(1, 13))
    for d in d1:
        names = {w.split("=")[0] for w in d["with"]}
        assert "payload" not in names


def test_sensitivity_no_flag_when_underpowered():
    rows = [{"pass": v < 0.5, "draw": {"act_lag_ms": v * 20}} for v in [i / 40 for i in range(40)]]
    s = R.sensitivity(rows)  # N=40 < 100
    assert s and all(not r["flag"] for r in s)


def test_pack_budget_is_reproducible_and_fits():
    cases = {f"c{i}": type("C", (), {"spec": {"secs": 10 + i}})() for i in range(20)}
    a = R.pack_budget(list(cases), cases, budget_min=1.0, master_seed=3)
    b = R.pack_budget(list(cases), cases, budget_min=1.0, master_seed=3)
    assert a == b and 1 <= len(a) <= 20

"""The emulator: cards, the replay, and the refusals that keep a replayed board from passing for a real one."""
import json
import time

import numpy as np
import pytest

import emulate as EMU


def _grid(samples):
    return EMU.quantile_grid(samples)


def _compute_card(**kw):
    """A card shaped like one a Pi 4 would record: ~5 ms typical, a tail that reaches 12 ms."""
    rng = np.random.default_rng(0)
    ms = np.concatenate([rng.normal(5.0, 0.3, 1900), rng.uniform(8.0, 12.0, 100)])
    card = {"schema": EMU.SCHEMA, "kind": EMU.KIND_COMPUTE, "policy": "final.pt", "policy_sha256": "a" * 64,
            "deploy_sha": "b" * 64, "threads": 1, "iters": 2000, "stock_scale": 1.0,
            "board": {"host": "pi-a", "machine": "Linux/aarch64", "python": "3.11.2", "torch": "2.15.0+cpu",
                      "mhz": 1500.0, "load_sim": "hw"},
            "compute_ms": _grid(ms), "compute_source": "ticks", "p50_ms": 5.0, "p99_ms": 11.5, "max_ms": 12.0,
            "verdict": "safe", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    card.update(kw)
    return card


def _io_card(**kw):
    rng = np.random.default_rng(1)
    card = {"schema": EMU.SCHEMA, "kind": EMU.KIND_IO, "ticks": 500,
            "board": {"host": "pi-a", "machine": "Linux/aarch64"},
            "pi_wake_ms": _grid(rng.uniform(0.2, 0.9, 500)),
            "pi_prep_ms": _grid(rng.uniform(0.05, 0.4, 500)),
            "health": {"elapsed_s": [0.0, 1.0], "temp_c": [52.0, 58.0], "freq_mhz": [1500.0, 1200.0],
                       "undervolt_rate": 0.0},
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    card.update(kw)
    return card


def _write(tmp_path, card, name="card.json"):
    p = tmp_path / name
    p.write_text(json.dumps(card))
    return p


# ------------------------------------------------------------------------------------------------- the grid

def test_the_grid_keeps_the_tail_that_a_mean_would_lose():
    """The tail is what overruns the 20 ms period, so the grid is dense there: a mean of 1.5 ms would say this
    policy is comfortable, when one tick in a hundred is not."""
    ms = [1.0] * 990 + [50.0] * 10
    g = _grid(ms)
    assert np.mean(ms) == pytest.approx(1.49)                    # what a single summary number would report
    assert g["ms"][0] == pytest.approx(1.0) and g["ms"][-1] == pytest.approx(50.0)
    assert np.interp(0.995, g["q"], g["ms"]) > 20.0              # the grid still has the overrun in it
    assert sorted(g["q"]) == g["q"] and sorted(g["ms"]) == g["ms"]
    assert g["q"].count(0.99) == 1 and 0.999 in g["q"]
    d = EMU.Draw(g, np.random.default_rng(0))
    drawn = [d() for _ in range(20000)]
    assert 0.002 < sum(x > 20.0 for x in drawn) / len(drawn) < 0.02   # the overruns survive the replay


def test_the_replay_reproduces_a_real_computes_percentiles():
    """On a shape a policy actually has, the numbers a run is judged on come back within noise. (The grid
    interpolates, so a deliberately bimodal distribution is smoothed; a compute distribution is not bimodal.)"""
    rng = np.random.default_rng(4)
    true = np.concatenate([rng.normal(5.0, 0.4, 19000), rng.lognormal(2.0, 0.35, 1000)])
    d = EMU.Draw(_grid(true), np.random.default_rng(11))
    got = np.array([d() for _ in range(20000)])
    for p in (0.5, 0.9, 0.99, 0.999):
        assert np.quantile(got, p) == pytest.approx(float(np.quantile(true, p)), rel=0.06)


def test_a_draw_reproduces_the_card_distribution_and_the_same_seed_twice():
    card = _compute_card()
    d1, d2 = EMU.Draw(card["compute_ms"], np.random.default_rng(7)), EMU.Draw(card["compute_ms"], np.random.default_rng(7))
    a = [d1() for _ in range(4000)]
    assert [d2() for _ in range(4000)] == a          # a rerun of the same lane is the same timing
    assert np.median(a) == pytest.approx(5.0, abs=0.2)
    assert np.quantile(a, 0.99) == pytest.approx(card["p99_ms"], abs=1.5)
    assert min(a) >= card["compute_ms"]["ms"][0] and max(a) <= card["max_ms"]
    assert [EMU.Draw(card["compute_ms"], np.random.default_rng(8))() for _ in range(50)] != a[:50]


# ----------------------------------------------------------------------------------------------- the refusals

def test_a_card_for_another_policy_is_refused(tmp_path):
    """The whole value of a card is that it is this policy's compute. Replaying another policy's would be
    making numbers up."""
    card = _compute_card()
    assert EMU.check_compute_card(card, policy_sha="a" * 64, deploy_sha="b" * 64) == []
    bad = EMU.check_compute_card(card, policy_sha="c" * 64, deploy_sha="b" * 64)
    assert len(bad) == 1 and "policy" in bad[0]
    dep = EMU.check_compute_card(card, policy_sha="a" * 64, deploy_sha="d" * 64)
    assert len(dep) == 1 and "deploy" in dep[0]


def test_a_stale_card_is_refused_because_a_board_drifts():
    old = _compute_card(created_at="2020-01-01T00:00:00+0000")
    bad = EMU.check_compute_card(old, policy_sha="a" * 64, deploy_sha="b" * 64)
    assert len(bad) == 1 and "old" in bad[0].lower()
    assert EMU.card_age_h(old) > 24.0
    # 0 waives the limit, for deliberately reproducing a past run.
    assert EMU.check_compute_card(old, policy_sha="a" * 64, deploy_sha="b" * 64, max_age_h=0.0) == []
    missing = EMU.check_compute_card(_compute_card(created_at=None), policy_sha="a" * 64, deploy_sha="b" * 64)
    assert len(missing) == 1 and "when" in missing[0]


def test_a_card_measured_without_the_boards_other_daemons_is_refused():
    """A scored run has the 200 Hz onboard daemons contending for the Pi's 1 MB L2. A card recorded with
    load_sim off is a quieter board than the one being emulated."""
    for ls in ("off", ""):
        card = _compute_card(board={**_compute_card()["board"], "load_sim": ls})
        bad = EMU.check_compute_card(card, policy_sha="a" * 64, deploy_sha="b" * 64)
        assert len(bad) == 1 and "load_sim" in bad[0]


def test_an_over_budget_card_is_refused():
    card = _compute_card(verdict="over", p99_ms=24.0)
    bad = EMU.check_compute_card(card, policy_sha="a" * 64, deploy_sha="b" * 64)
    assert any("over" in m for m in bad)


def test_the_wrong_kind_of_card_is_refused(tmp_path):
    p = _write(tmp_path, _io_card())
    with pytest.raises(ValueError, match="compute"):
        EMU.load_card(p, kind=EMU.KIND_COMPUTE)
    assert EMU.load_card(p, kind=EMU.KIND_IO)["kind"] == EMU.KIND_IO


def test_a_future_schema_is_refused_rather_than_guessed(tmp_path):
    p = _write(tmp_path, _compute_card(schema=EMU.SCHEMA + 1))
    with pytest.raises(ValueError, match="schema"):
        EMU.load_card(p, kind=EMU.KIND_COMPUTE)


# -------------------------------------------------------------------------------------------- the emu brain

def _brain(tmp_path, *, mode="declare", **kw):
    return EMU.EmuBrain(compute=_compute_card(), io=_io_card(), mode=mode, seed=5, **kw)


def test_the_brain_reports_the_cards_timing_not_the_laptops(tmp_path):
    """The point of the exercise: the host applies a Pi's compute even though a laptop did the inference."""
    b = _brain(tmp_path)
    ms = [b.target_compute_ms() for _ in range(2000)]
    assert np.median(ms) == pytest.approx(5.0, abs=0.3)   # a Pi's 5 ms, not this laptop's 0.1 ms
    wake, prep = b.io_ms()
    assert 0.2 <= wake <= 0.9 and 0.05 <= prep <= 0.4
    h = b.health()
    assert 52.0 <= h["temp_c"] <= 58.0 and 1200.0 <= h["freq_mhz"] <= 1500.0 and h["undervolt"] == 0


def test_declare_mode_reports_the_card_and_does_not_mix_in_this_machines_samples(tmp_path):
    """The replay's value is that it reproduces the board's distribution. Reporting max(local, target) would
    look like a safeguard and instead replace that distribution with the elementwise maximum of two draws,
    whose median sits near the board's 70th percentile. In declare mode this machine's own time is RIG: the
    host measures it as round trip and keeps it out of the applied delay."""
    b = _brain(tmp_path, mode="declare")
    assert b.note(0.1, 5.0) == 5.0                        # faster machine: the card's time
    assert b.note(9.0, 5.0) == 5.0                        # slower machine: still the card's time
    assert b.too_slow_ticks == 0                          # and 9 ms is not late: the tick is 20 ms long

    # Same distribution for machine and card: an honest replay still reproduces the card, not a mixture.
    rng = np.random.default_rng(3)
    c = _compute_card()
    live = EMU.Draw(c["compute_ms"], np.random.default_rng(99))
    rep = [b.note(live(), b.target_compute_ms()) for _ in range(4000)]
    assert np.median(rep) == pytest.approx(5.0, abs=0.2)  # the board's median, not max-of-two's ~5.3
    assert np.quantile(rep, 0.99) == pytest.approx(c["p99_ms"], abs=1.5)
    assert rng is not None


def test_declare_mode_stops_when_this_machine_cannot_answer_inside_a_tick(tmp_path):
    """Declare does not need a faster machine, only one that replies before the next tick is due."""
    b = _brain(tmp_path, mode="declare", max_too_slow=0.02)
    for _ in range(EMU.MIN_TICKS + 10):
        b.note(99.0, 5.0)                                 # 99 ms on a 20 ms tick: late however it is labelled
    assert b.too_slow_ticks == EMU.MIN_TICKS + 10
    assert b.worst_overshoot_ms == pytest.approx(79.0)    # over the period, not over the card
    assert b.stop_reason and "period" in b.stop_reason


def test_sleep_mode_needs_a_machine_faster_than_the_board_tick_by_tick(tmp_path):
    """Sleep spends the board's time for real, so it cannot spend 5 ms after already using 9."""
    s = _brain(tmp_path, mode="sleep", max_too_slow=0.02)
    assert s.note(0.1, 5.0) == 5.0                        # room to sleep the difference
    assert s.note(9.0, 5.0) == 9.0                        # no room: the time really was spent, so report it
    assert s.too_slow_ticks == 1 and s.worst_overshoot_ms == pytest.approx(4.0)

    ok = _brain(tmp_path, mode="sleep")
    for _ in range(EMU.MIN_TICKS + 50):
        ok.note(0.1, 5.0)
    assert ok.too_slow_ticks == 0 and not ok.stop_reason


def test_a_few_slow_ticks_are_tolerated_the_way_a_pi_has_a_few(tmp_path):
    b = _brain(tmp_path, mode="sleep", max_too_slow=0.02)
    for i in range(1000):
        b.note(99.0 if i % 200 == 0 else 0.1, 5.0)        # 0.5%, under the 2% allowance
    assert b.too_slow_ticks == 5 and not b.stop_reason


def test_a_short_case_cannot_trip_the_check_on_too_few_ticks(tmp_path):
    b = _brain(tmp_path, mode="sleep", max_too_slow=0.02)
    for _ in range(EMU.MIN_TICKS - 1):
        b.note(99.0, 5.0)
    assert b.too_slow_ticks == EMU.MIN_TICKS - 1 and not b.stop_reason
    b.note(99.0, 5.0)
    assert b.stop_reason


def test_both_modes_replay_the_same_sequence_so_a_lane_can_switch(tmp_path):
    d, s = _brain(tmp_path, mode="declare"), _brain(tmp_path, mode="sleep")
    assert d.mode == "declare" and s.mode == "sleep"
    assert [d.target_compute_ms() for _ in range(99)] == [s.target_compute_ms() for _ in range(99)]


def test_a_bad_mode_is_refused():
    with pytest.raises(ValueError, match="mode"):
        EMU.EmuBrain(compute=_compute_card(), io=None, mode="pretend", seed=1)


def test_no_io_card_means_health_is_unmeasured_rather_than_invented(tmp_path):
    b = EMU.EmuBrain(compute=_compute_card(), io=None, mode="declare", seed=5)
    assert b.io_ms() == (0.0, 0.0)
    assert b.health() == {"temp_c": None, "freq_mhz": None, "undervolt": None}


def test_the_summary_says_what_was_replayed_and_how_honest_it_was(tmp_path):
    b = _brain(tmp_path)
    for _ in range(100):
        b.note(0.1, b.target_compute_ms())
    s = b.summary()
    assert s["rig"] == "emu" and s["mode"] == "declare" and s["ticks"] == 100
    assert s["board"]["machine"] == "Linux/aarch64" and s["board"]["host"] == "pi-a"
    assert s["too_slow_ticks"] == 0 and s["compute_p50_ms"] == pytest.approx(5.0, abs=0.2)
    assert b.card_machine == "Linux/aarch64" and b.card_load_sim == "hw"
    lines = " ".join(b.report_lines()).lower()
    assert "emulated board" in lines and "screening" in lines     # a reader cannot miss what this run was


# ---------------------------------------------------------------------------------------------- the io card

def test_an_io_card_comes_out_of_a_real_tick_csv(tmp_path):
    csv = tmp_path / "onboard_ticks.csv"
    rows = ["t_sim,pi_wake_ms,pi_prep_ms,temp_c,freq_mhz,undervolt"]
    for i in range(300):
        rows.append(f"{i * 0.02:.3f},{0.3 + 0.001 * (i % 5)},{0.1},{50 + i / 50:.1f},"
                    f"{1500 if i < 150 else 1200},{1 if i > 290 else 0}")
    csv.write_text("\n".join(rows) + "\n")
    card = EMU.io_card_from_ticks(csv, bin_s=1.0)
    assert card["kind"] == EMU.KIND_IO and card["ticks"] == 300
    assert np.interp(0.5, card["pi_wake_ms"]["q"], card["pi_wake_ms"]["ms"]) == pytest.approx(0.302, abs=0.01)
    h = card["health"]
    assert h["temp_c"][0] < h["temp_c"][-1]                       # a board heats up over a run
    assert h["freq_mhz"][0] > h["freq_mhz"][-1]                   # and its clock comes down with it
    assert h["undervolt_rate"] == pytest.approx(9 / 300, abs=0.01)
    assert EMU.EmuBrain(compute=_compute_card(), io=card, mode="declare", seed=2).io_ms()[0] > 0


def test_a_tick_csv_from_a_laptop_leaves_health_empty_rather_than_faked(tmp_path):
    csv = tmp_path / "t.csv"
    csv.write_text("t_sim,pi_wake_ms,pi_prep_ms,temp_c,freq_mhz,undervolt\n"
                   + "".join(f"{i * 0.02},0.4,0.2,,,0\n" for i in range(50)))
    card = EMU.io_card_from_ticks(csv)
    assert card["health"]["temp_c"] == [] and card["health"]["freq_mhz"] == []
    b = EMU.EmuBrain(compute=_compute_card(), io=card, mode="declare", seed=2)
    assert b.health()["temp_c"] is None and b.health()["freq_mhz"] is None


def test_a_tick_csv_without_the_io_columns_is_refused(tmp_path):
    csv = tmp_path / "t.csv"
    csv.write_text("t_sim,compute_ms\n0.0,5.0\n0.02,5.1\n")
    with pytest.raises(ValueError, match="pi_wake_ms"):
        EMU.io_card_from_ticks(csv)


# ------------------------------------------------------------------------------------- compute card plumbing

def test_a_compute_card_carries_the_whole_measured_shape(tmp_path):
    row = {"policy_sha256": "a" * 64, "deploy_sha": "b" * 64, "obs_dim": 600, "threads": 1, "iters": 2000,
           "p50_ms": 5.0, "p99_ms": 11.0, "max_ms": 12.0, "scaled_p99_ms": 11.0, "verdict": "safe",
           "stock_scale": 1.0, "board": EMU.board_stamp(mhz=1500.0, load_sim="hw"),
           "compute_ms": _grid(np.random.default_rng(3).normal(5.0, 0.3, 2000))}
    card = EMU.compute_card(row, policy="final.pt")
    p = EMU.write_card(card, tmp_path / "c.json")
    back = EMU.load_card(p, kind=EMU.KIND_COMPUTE)
    assert back["compute_ms"] == card["compute_ms"] and back["policy_sha256"] == "a" * 64
    assert EMU.sha256_file(p) == EMU.sha256_file(p) and len(EMU.sha256_file(p)) == 64
    assert EMU.card_age_h(back) < 0.1


def test_a_row_measured_without_a_grid_is_refused_rather_than_padded():
    with pytest.raises(ValueError, match="compute_ms"):
        EMU.compute_card({"policy_sha256": "a", "p99_ms": 11.0}, policy="final.pt")


# ------------------------------------------------------------------------------ where a card's compute comes from

def _ticks_csv(tmp_path, n=400, ms=0.6, *, rec=True, **reckw):
    csv = tmp_path / "onboard_ticks.csv"
    rng = np.random.default_rng(6)
    rows = ["t_sim,compute_ms,over_budget,pi_wake_ms,pi_prep_ms,temp_c,freq_mhz,undervolt"]
    for i in range(n):
        c = max(0.05, ms + rng.normal(0, 0.1))
        rows.append(f"{i * 0.02:.3f},{c:.4f},{1 if c > 20 else 0},0.3,0.1,55,1500,0")
    csv.write_text("\n".join(rows) + "\n")
    if rec:
        r = {"policy": "final.pt", "policy_sha256": "a" * 64, "deploy_sha": "b" * 64, "threads": 1,
             "load_sim": "hw", "machine": "Linux/aarch64", "python": "3.11.2", "torch": "2.15.0+cpu",
             "rig": "pi", "inject_delay_ms": 0.0}
        r.update(reckw)
        (tmp_path / "onboard_ticks_run.json").write_text(json.dumps(r))
    return csv


def test_a_card_measured_on_a_laptop_is_refused():
    """The one substitution this whole thing exists to prevent. The same policy measured 0.57 ms at the median
    on an M4 Mac and about 5 ms on a Pi 4: replaying the Mac's card gives the policy its compute back."""
    bad = EMU.check_compute_card(_compute_card(board={"machine": "Darwin/arm64", "load_sim": "hw"}),
                                 policy_sha="a" * 64, max_age_h=0.0)
    assert len(bad) == 1 and "not an ARM Linux board" in bad[0]
    # overridable on purpose: replaying a laptop's own card back at it is how the replay itself is checked
    assert EMU.check_compute_card(_compute_card(board={"machine": "Darwin/arm64", "load_sim": "hw"}),
                                  policy_sha="a" * 64, max_age_h=0.0, any_board=True) == []
    for m in ("Linux/aarch64", "Linux/arm64", "Linux/armv7l"):
        assert EMU.check_compute_card(_compute_card(board={"machine": m, "load_sim": "hw"}),
                                      policy_sha="a" * 64, max_age_h=0.0) == []


def test_a_tight_loop_card_is_refused_because_it_measures_a_different_thing():
    """Benchmarking back-to-back keeps the policy's weights in cache; a run calls it once per 20 ms period and
    does not. On this hardware the gap is about 3x at the median, in the policy's favour, so a tight-loop card
    would let a policy through on compute it will not have."""
    bad = EMU.check_compute_card(_compute_card(compute_source="tight-loop"),
                                 policy_sha="a" * 64, deploy_sha="b" * 64)
    assert len(bad) == 1 and "cache" in bad[0]
    assert EMU.check_compute_card(_compute_card(compute_source="cadence"),
                                  policy_sha="a" * 64, deploy_sha="b" * 64) == []
    silent = EMU.check_compute_card(_compute_card(compute_source=None),
                                    policy_sha="a" * 64, deploy_sha="b" * 64)
    assert len(silent) == 1 and "how its compute was measured" in silent[0]


def test_a_card_from_a_runs_ticks_reproduces_that_runs_compute(tmp_path):
    csv = _ticks_csv(tmp_path, n=400, ms=5.0)
    card = EMU.compute_card_from_ticks(csv, policy="final.pt")
    assert card["compute_source"] == "ticks" and card["iters"] == 400
    assert EMU.check_compute_card(card, policy_sha="a" * 64, deploy_sha="b" * 64) == []
    assert card["p50_ms"] == pytest.approx(5.0, abs=0.1)
    assert card["board"]["machine"] == "Linux/aarch64"     # the board that ran it, not whatever reads the CSV
    assert card["board"]["load_sim"] == "hw" and card["policy_sha256"] == "a" * 64
    d = EMU.Draw(card["compute_ms"], np.random.default_rng(0))
    assert np.median([d() for _ in range(4000)]) == pytest.approx(card["p50_ms"], abs=0.1)


def test_a_card_will_not_be_built_from_a_run_whose_conditions_are_unknown(tmp_path):
    """Which policy ran, and whether the board's other daemons ran with it, are not in the CSV. Taking them
    from a flag would let a card be mislabelled, and a mislabelled card is worse than no card."""
    with pytest.raises(ValueError, match="run record"):
        EMU.compute_card_from_ticks(_ticks_csv(tmp_path, rec=False), policy="final.pt")


def test_a_card_will_not_be_built_from_an_emulated_run_or_an_injected_one(tmp_path):
    with pytest.raises(ValueError, match="replay a replay"):
        EMU.compute_card_from_ticks(_ticks_csv(tmp_path, rig="emu"), policy="final.pt")
    with pytest.raises(ValueError, match="inject"):
        EMU.compute_card_from_ticks(_ticks_csv(tmp_path, inject_delay_ms=5.0), policy="final.pt")


def test_a_card_needs_enough_ticks_for_its_tail_to_mean_anything(tmp_path):
    with pytest.raises(ValueError, match=f"{EMU.MIN_TICKS}"):
        EMU.compute_card_from_ticks(_ticks_csv(tmp_path, n=EMU.MIN_TICKS - 1), policy="final.pt")


def test_a_card_from_a_run_that_overran_the_period_says_so(tmp_path):
    csv = _ticks_csv(tmp_path, n=300, ms=25.0)
    card = EMU.compute_card_from_ticks(csv, policy="final.pt")
    assert card["verdict"] == "over" and card["over_budget_ticks"] > 0
    assert any("over" in m for m in EMU.check_compute_card(card, policy_sha="a" * 64, deploy_sha="b" * 64))


def test_the_run_record_and_the_policy_given_have_to_agree(tmp_path):
    with pytest.raises(ValueError, match="run record says"):
        EMU.compute_card_from_ticks(_ticks_csv(tmp_path), policy="other.pt", policy_sha="c" * 64)

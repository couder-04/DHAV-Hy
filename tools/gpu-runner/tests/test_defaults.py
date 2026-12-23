import pytest

from gpu_runner import jobs as J, plan as P, slots as S
from gpu_runner.defaults import auto_bots, bots_memory_gib, fit_vram, load_defaults, predict_gib, safe_bots, safe_iterations


def test_fit_finds_base_and_per_bot():
    base, per = fit_vram([(256, 2.5), (1024, 4.0)])
    assert base == pytest.approx(2.0) and per == pytest.approx(2.0)


def test_fit_uses_all_the_points():
    base, per = fit_vram([(256, 2.5), (1024, 4.0), (4096, 10.0)])
    assert base == pytest.approx(2.0, abs=0.01) and per == pytest.approx(2.0, abs=0.01)


def test_fit_needs_two_different_sizes():
    with pytest.raises(ValueError):
        fit_vram([(256, 2.5)])
    with pytest.raises(ValueError):
        fit_vram([(256, 2.5), (256, 2.6)])


def test_memory_never_shrinks_per_bot_when_measurements_are_noisy():
    assert fit_vram([(256, 4.0), (1024, 3.9)])[1] == 0.0


def test_safe_bots_rounds_down_and_keeps_the_margin():
    assert safe_bots(2.0, 2.0, 40.0, 3.0) == 16384


def test_safe_bots_is_zero_when_nothing_fits():
    assert safe_bots(5.0, 2.0, 6.0, 3.0) == 0


def test_safe_bots_with_no_per_bot_cost_has_no_memory_limit_to_report():
    assert safe_bots(2.0, 0.0, 40.0, 3.0) is None


def test_safe_iterations_leaves_a_buffer():
    assert safe_iterations(36.0, 36, buffer=3.0) == 1200


def test_safe_iterations_with_no_time_limit():
    assert safe_iterations(36.0, None) is None


def test_prediction_from_one_point_assumes_the_worst_case():
    assert predict_gib([(256, 2.0)], 1280, worst_mib_per_bot=6.0) == pytest.approx(8.0)


def test_prediction_from_two_points_uses_the_fit():
    assert predict_gib([(256, 2.5), (1024, 4.0)], 4096) == pytest.approx(10.0)


D = {"memory": {"base_gib": 1.04, "per_bot_mib": 1.22}, "bots": {"min": 256, "max": 16384}, "iterations": 2000}
SRV = {"name": "a100", "kind": "direct", "speed": 1.0, "margin_gib": 3.0}


def test_the_shipped_defaults_load():
    d = load_defaults()
    assert d["iterations"] == 2000 and d["bots"]["min"] == 256


def test_bots_depend_on_free_memory():
    assert auto_bots(13.5, 3.0, D) == 4096
    assert auto_bots(40.0, 3.0, D) == 16384     # the cap
    assert auto_bots(80.0, 2.0, D) == 16384
    assert auto_bots(2.8, 2.0, D) == 0          # less room than the minimum


def test_auto_is_valid_memory_information(tmp_path):
    (tmp_path / "code").mkdir()
    card = {"goal": "g", "submitter": "w", "code": "code", "command": "c", "est_hours": 1, "bots": "auto"}
    assert J.check_card(card, tmp_path) == []


def test_each_server_row_gets_its_own_bot_count():
    srv2 = {**SRV, "name": "rudra", "kind": "slurm", "margin_gib": 2.0}
    scan = {"a100": S.parse_nvidia("0, A100, 40960, 13824, 0\n", SRV), "rudra": [S.Slot("rudra", "n1", "A100", 80, 80, 1)]}
    table = {r.server: r for r in P.rows({"bots": "auto", "est_hours": 1}, scan, {"a100": SRV, "rudra": srv2}, None, D)}
    assert table["a100"].bots == 4096 and table["rudra"].bots == 16384


def test_a_gpu_with_too_little_room_is_refused_and_says_why():
    scan = {"a100": S.parse_nvidia("0, A100, 40960, 3000, 0\n", SRV)}
    row = P.rows({"bots": "auto", "est_hours": 1}, scan, {"a100": SRV}, None, D)[0]
    assert not row.ok and "256 bots" in row.why


def test_memory_for_a_bot_count():
    assert bots_memory_gib(4096, D) == 1.04 + 4096 * 1.22 / 1024

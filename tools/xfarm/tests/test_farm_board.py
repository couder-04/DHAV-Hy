"""Every leaderboard row says which farm, release and scoring produced it."""
import csv
import io

from xfarm.results import board_of, leaderboard_csv, ranked, render_leaderboard, scoring_of


def v122(score, rmse_vy=0.4):
    return {"suite_version": "v1.2.2", "scenarios": {"cmd_sweep_flat": {"score": score, "rmse_vy": rmse_vy}},
            "aggregate": {"score": score, "falls": 0, "complete_suite": True},
            "selection": {"rank_key": [1, score], "gate": {"pass": True}}}


def speed(time_s, note=""):
    return {"suite_version": "v1.2.2", "scenarios": {}, "aggregate": {"score": 50.0, "falls": 0, "complete_suite": True},
            "farm": {"name": "farm_speed", "release": 1, "scoring": "scoring_v1.md", "score": time_s, "note": note,
                     "lower_is_better": True}}


def entry(name, res):
    return {"experiment": name, "run_id": f"{name}-run", "results": res, "meta": {}}


def rows(entries):
    return list(csv.DictReader(io.StringIO(leaderboard_csv(entries))))


def test_old_v1_2_2_runs_are_farm_base_release_1():
    assert board_of(v122(70.0)) == "farm_base@1" and scoring_of(v122(70.0)) == "scoring_v1.md"


def test_other_old_suites_stay_as_they_were():
    assert board_of({"suite_version": "v1.1"}) == "v1.1" and scoring_of({"suite_version": "v1.1"}) is None


def test_farm_runs_name_their_own_release_and_scoring():
    res = speed(30.0)
    assert board_of(res) == "farm_speed@1" and scoring_of(res) == "scoring_v1.md"


def test_csv_shows_farm_and_scoring_and_keeps_the_score():
    r = rows([entry("a", v122(73.238))])[0]
    assert r["farm"] == "farm_base@1" and r["scoring"] == "scoring_v1.md" and float(r["score"]) == 73.238


def test_csv_shows_real_lateral_error_from_the_command_sweep():
    assert float(rows([entry("a", v122(70.0, rmse_vy=0.3012))])[0]["cmd_rmse_vy"]) == 0.3012


def real(score):
    return {"suite_version": "v1.2.2", "scenarios": {}, "aggregate": {"score": 50.0, "falls": 0, "complete_suite": True},
            "farm": {"name": "farm_real", "release": 2, "scoring": "scoring_v2.md", "score": score, "note": "", "lower_is_better": False}}


def test_farm_speed_has_its_own_board_and_is_not_on_this_one():
    es = [entry("base", v122(70.0)), entry("speedy", speed(30.0))]
    assert "speedy" not in render_leaderboard(es) and "LEADERBOARD_SPEED.md" in render_leaderboard(es)
    assert [r["experiment"] for r in rows(es)] == ["base"]


def test_other_farms_are_ranked_apart_from_farm_base():
    r = rows([entry("base", v122(70.0)), entry("realistic", real(60.0))])
    assert {x["experiment"]: x["rank"] for x in r} == {"base": "1", "realistic": "1"}


def test_markdown_names_the_farm_and_scoring():
    text = render_leaderboard([entry("base", v122(70.0)), entry("realistic", real(60.0))])
    assert "farm_real@2" in text and "scoring_v2.md" in text and "farm_base@1" in text

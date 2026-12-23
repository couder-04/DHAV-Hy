"""The speed leaderboard: points from the farm's newest scoring, complete runs first, no cap, falls cost only their run."""
import csv
import io
import json

import pytest

pytest.importorskip("envsuite.farms", reason="the speed board needs a dhav-envsuite with farm_speed")

from xfarm import publish as pub  # noqa: E402
from xfarm.speedboard import COURSES, render_speed, speed_csv, speed_rows  # noqa: E402

REF = 100 / 5.54


def course(times):
    seeds = [{"crossed": t is not None, "time_to_distance_s": t} for t in times]
    done = [t for t in times if t is not None]
    ok = len(done) == len(times)
    return {"falls": sum(t is None for t in times), "fell": not ok, "trials": len(times), "episodes": len(times),
            "dash": {"crossed": ok, "time_to_distance_s": sum(done) / len(done) if ok else None, "seeds": seeds}}


def speed_run(name, per_course, release=1):
    """per_course: one list of seed times (None = fell) per course, or a single list used for every course."""
    if per_course and not isinstance(per_course[0], list):
        per_course = [per_course] * len(COURSES)
    res = {"suite_version": "v1.2.2", "envsuite_version": "1.2.2", "aggregate": {"score": 50.0, "falls": 0, "complete_suite": True},
           "scenarios": {c: course(t) for c, t in zip(COURSES, per_course)},
           "farm": {"name": "farm_speed", "release": release, "scoring": "scoring_v1.md", "score": 33.0, "lower_is_better": True}}
    return {"experiment": name, "run_id": f"{name}-run", "results": res, "meta": {"published": "2026-11-08T10:00"}}


def test_complete_runs_rank_by_score_and_incomplete_ones_follow():
    es = [speed_run("slow", [REF * 2] * 3), speed_run("fast", [REF / 2] * 3), speed_run("fell_once", [REF / 4, REF / 4, None]),
          speed_run("fell_more", [REF / 4, None, None])]
    got = [(r["experiment"], r["rank"], r["complete"]) for r in speed_rows(es)]
    assert got == [("fast", 1, True), ("slow", 2, True), ("fell_once", 3, False), ("fell_more", 4, False)]


def test_points_follow_the_policy_with_no_cap():
    rows = {r["experiment"]: r for r in speed_rows([speed_run("ref", [REF] * 3), speed_run("fast", [REF / 2] * 3), speed_run("slow", [REF * 2] * 3)])}
    assert rows["ref"]["score"] == pytest.approx(100.0) and rows["fast"]["score"] == pytest.approx(200.0) and rows["slow"]["score"] == pytest.approx(50.0)


def test_a_fall_keeps_the_runs_that_finished_in_the_score():
    r = speed_rows([speed_run("a", [REF, REF, None])])[0]
    assert (r["finished"], r["of"]) == (10, 15)          # one fall on each of the five courses
    assert r["score"] == pytest.approx(200 / 3)


def test_old_release_runs_are_scored_on_the_new_scale():
    r = speed_rows([speed_run("old", [REF] * 3, release=1)])[0]
    assert r["release"] == 2 and r["scoring"] == "scoring_v2.md" and r["score"] == pytest.approx(100.0)


def test_other_farms_and_suite_runs_are_left_out():
    other = speed_run("x", [REF] * 3)
    other["results"]["farm"]["name"] = "farm_real"
    assert speed_rows([other]) == []


def test_a_run_missing_a_course_is_listed_with_why():
    run = speed_run("partial", [REF] * 3)
    del run["results"]["scenarios"]["course_marble"]
    text = render_speed([run])
    assert "No score" in text and "needs rerun: course_marble" in text and speed_rows([run])[0]["score"] is None


def test_the_page_explains_the_rule_and_shows_times_and_points():
    text = render_speed([speed_run("fast", [18.0] * 3)])
    for word in ("Speed leaderboard", "5.54 m/s is 100 points", "Finished all 15 runs", "15/15", "18.0 (", "Flat s (pts)"):
        assert word in text


def test_an_empty_board_says_so():
    assert "None yet" in render_speed([])


def test_csv_has_one_row_per_run_with_times_and_points():
    rows = list(csv.DictReader(io.StringIO(speed_csv([speed_run("a", [20.0] * 3), speed_run("b", [20.0, 20.0, None])]))))
    assert [r["experiment"] for r in rows] == ["a", "b"] and [r["complete"] for r in rows] == ["True", "False"]
    assert float(rows[0]["course_flat_s"]) == 20.0 and float(rows[0]["course_flat_points"]) == pytest.approx(100 * 5 / 5.54)
    assert rows[1]["runs_finished"] == "10" and rows[1]["runs_total"] == "15"


def test_publish_writes_the_speed_files_too(tmp_path):
    bench = tmp_path / "bench"
    run = speed_run("a", [20.0] * 3)
    dest = bench / "runs" / "a" / "a-run"
    pub._write_and_commit(bench, dest, run["results"], run["meta"], "msg")
    assert (bench / "LEADERBOARD_SPEED.md").is_file() and (bench / "LEADERBOARD_SPEED.csv").is_file()
    assert "a-run" in (bench / "LEADERBOARD_SPEED.md").read_text() and "a-run" not in (bench / "LEADERBOARD.md").read_text()
    assert "LEADERBOARD_SPEED.md" in pub.GENERATED and json.loads((dest / "results.json").read_text())["farm"]["name"] == "farm_speed"


def test_publishing_still_works_when_envsuite_is_too_old_for_the_speed_board(tmp_path, monkeypatch, capsys):
    import xfarm.speedboard as sb

    def too_old():
        raise RuntimeError("the speed board needs farm_speed@2 or newer, this dhav-envsuite has @1: update it")
    monkeypatch.setattr(sb, "_scoring", too_old)
    bench = tmp_path / "bench"
    run = speed_run("a", [20.0] * 3)
    pub._write_and_commit(bench, bench / "runs" / "a" / "a-run", run["results"], run["meta"], "msg")
    assert (bench / "LEADERBOARD.md").is_file() and not (bench / "LEADERBOARD_SPEED.md").exists()
    assert "speed leaderboard not updated" in capsys.readouterr().out

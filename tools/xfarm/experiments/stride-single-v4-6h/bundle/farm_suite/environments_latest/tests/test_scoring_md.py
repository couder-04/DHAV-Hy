"""Scoring files: the formula block in the .md is what runs, and it can only do arithmetic."""
import json
import math
from pathlib import Path

import pytest

from envsuite import farms as F
from envsuite.scoring_md import ScoringError, parse_scoring, score_text

COURSES = ("course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")
BLOCK = "# Title\n\nText.\n\n```formula\n{}\n```\n"
RUNS = Path(__file__).resolve().parents[2] / "benchmarks" / "runs"


def dash(t, fell=False, crossed=True):
    return {"falls": 1 if fell else 0, "fell": fell, "score": 10.0, "dash": {"crossed": crossed, "time_to_distance_s": t}}


def run(**scenarios):
    return {"scenarios": scenarios}


def test_a_formula_computes():
    assert score_text(BLOCK.format("a = 2 + 3\nscore = a * 2"), run()).value == 10


def test_text_outside_the_block_is_ignored():
    assert score_text("```formula\nscore = 1\n```\nscore = 2\n", run()).value == 1


def test_parts_are_kept_for_the_report():
    assert score_text(BLOCK.format("a = 4\nscore = a / 2"), run()).parts == {"a": 4, "score": 2.0}


@pytest.mark.parametrize("bad", ["score = __import__('os')", "score = (1).real", "score = open('x')",
                                 "score = [x for x in [1]]", "score = lambda: 1", "import os\nscore = 1",
                                 "score = metric.__class__"])
def test_anything_but_arithmetic_is_refused(bad):
    with pytest.raises(ScoringError):
        score_text(BLOCK.format(bad), run())


def test_a_block_without_a_score_is_refused():
    with pytest.raises(ScoringError, match="score"):
        score_text(BLOCK.format("a = 1"), run())


def test_a_file_without_a_block_is_refused():
    with pytest.raises(ScoringError, match="formula"):
        score_text("just words", run())


def test_a_missing_metric_means_needs_rerun_not_a_wrong_number():
    got = score_text(BLOCK.format('score = metric("a.dash.time_to_distance_s") + 1'), run())
    assert got.value is None and got.missing == ["a.dash.time_to_distance_s"]


def test_divide_by_zero_gives_no_score():
    got = score_text(BLOCK.format("score = 1 / 0"), run())
    assert got.value is None and "zero" in got.note


def test_infinite_results_give_no_score():
    assert score_text(BLOCK.format("score = exp(100000)"), run()).value is None


def speed(**over):
    envs = {n: dash(30.0 + i) for i, n in enumerate(COURSES)}
    envs.update(over)
    path = Path(F.__file__).parent / "farms" / "farm_speed" / "scoring" / "scoring_v1.md"
    return parse_scoring(path).score(run(**envs))


def test_farm_speed_is_the_mean_time_across_the_five_courses():
    assert speed().value == pytest.approx(32.0)


def test_a_fall_on_any_course_means_no_farm_speed_score():
    got = speed(course_bumps_10cm=dash(40.0, fell=True))
    assert got.value is None and "course_bumps_10cm" in got.note


def test_an_unfinished_course_means_no_farm_speed_score():
    got = speed(course_grass=dash(None, crossed=False))
    assert got.value is None and "course_grass" in got.note


def test_a_course_that_has_not_run_means_needs_rerun():
    envs = {n: dash(30.0) for n in COURSES[:4]}
    got = parse_scoring(Path(F.__file__).parent / "farms" / "farm_speed" / "scoring" / "scoring_v1.md").score(run(**envs))
    assert got.value is None and got.missing == ["course_bumps_10cm"]


def test_other_environments_do_not_change_the_farm_speed_score():
    assert speed(cmd_sweep_flat={"score": 1.0, "falls": 9, "fell": True}).value == pytest.approx(32.0)


def base_scoring():
    return parse_scoring(Path(F.__file__).parent / "farms" / "farm_base" / "scoring" / "scoring_v1.md")


def test_farm_base_leaves_out_the_unscored_stress_scenarios():
    got = base_scoring().score(run(cmd_sweep_flat={"score": 10.0}, top_speed_fine={"score": 20.0}, stress_stairs={"score": 99.0}))
    assert got.value == pytest.approx(15.0)


@pytest.mark.skipif(not RUNS.is_dir(), reason="needs the benchmarks repo next to this one")
def test_farm_base_reproduces_the_scores_on_the_leaderboard():
    files = sorted(RUNS.glob("eval-v122/*/results.json"))
    assert files
    for f in files:
        res = json.loads(f.read_text())
        assert base_scoring().score(res).value == pytest.approx(res["aggregate"]["score"], abs=0.01), f.parent.name
        assert not math.isnan(res["aggregate"]["score"])

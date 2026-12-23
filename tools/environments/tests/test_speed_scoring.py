"""farm_speed scoring_v2: points for 100 m speed. 5.54 m/s is 100 points, there is no cap, and a fall costs only that run."""
import pytest

from envsuite.farms import load_farm
from envsuite.scoring_md import Scoring, ScoringError, parse_scoring

COURSES = ("course_flat", "course_grass", "course_marble", "course_bumps_5cm", "course_bumps_10cm")
REF = 100 / 5.54            # seconds for 100 m at the reference speed


def course(times, falls=0):
    """A course result with one entry per seed: a time, or None for a seed that fell or did not finish."""
    seeds = [{"crossed": t is not None, "time_to_distance_s": t} for t in times]
    done = [t for t in times if t is not None]
    return {"falls": falls or sum(t is None for t in times), "fell": any(t is None for t in times), "trials": len(times), "episodes": len(times),
            "dash": {"crossed": len(done) == len(times), "time_to_distance_s": sum(done) / len(done) if len(done) == len(times) else None, "seeds": seeds}}


def run(per_course):
    return {"scenarios": {name: course(t) for name, t in zip(COURSES, per_course)}}


@pytest.fixture(scope="module")
def scoring():
    return parse_scoring(load_farm("farm_speed").scoring_path)


def test_the_farm_uses_the_points_policy_higher_is_better():
    farm = load_farm("farm_speed")
    assert farm.scoring_path.name == "scoring_v2.md" and farm.release == 3 and farm.lower_is_better is False


def test_the_reference_speed_is_100_points(scoring):
    got = scoring.score(run([[REF] * 3] * 5))
    assert got.value == pytest.approx(100.0) and got.parts["finished"] == 15 and got.parts["of"] == 15


def test_faster_than_the_reference_scores_above_100_and_slower_below(scoring):
    assert scoring.score(run([[REF / 2] * 3] * 5)).value == pytest.approx(200.0)       # twice the speed: no cap
    assert scoring.score(run([[REF * 2] * 3] * 5)).value == pytest.approx(50.0)


def test_faster_is_always_a_higher_score(scoring):
    assert scoring.score(run([[30.0] * 3] * 5)).value > scoring.score(run([[31.0] * 3] * 5)).value


def test_a_course_is_the_mean_of_its_seeds_and_the_score_the_mean_of_courses(scoring):
    got = scoring.score(run([[REF, REF * 2, REF], [REF] * 3, [REF] * 3, [REF] * 3, [REF] * 3]))
    assert got.parts["points"][0] == pytest.approx((100 + 50 + 100) / 3) and got.value == pytest.approx((250 / 3 + 400) / 5)


def test_a_fall_costs_only_that_run(scoring):
    got = scoring.score(run([[REF, REF, None]] + [[REF] * 3] * 4))
    assert got.parts["finished"] == 14 and got.parts["of"] == 15
    assert got.parts["points"][0] == pytest.approx(200 / 3) and got.value == pytest.approx((200 / 3 + 400) / 5)


def test_a_policy_that_never_finishes_scores_zero_not_nothing(scoring):
    got = scoring.score(run([[None] * 3] * 5))
    assert got.value == 0 and got.parts["finished"] == 0 and got.note == ""


def test_a_missing_course_needs_a_rerun(scoring):
    res = run([[REF] * 3] * 5)
    del res["scenarios"]["course_marble"]
    got = scoring.score(res)
    assert got.value is None and got.missing == ["course_marble"]


def test_results_stored_before_per_seed_outcomes_still_score(scoring):
    old = {"scenarios": {n: {"falls": 0, "fell": False, "trials": 3, "episodes": 3,
                             "dash": {"crossed": True, "time_to_distance_s": REF}} for n in COURSES}}
    assert scoring.score(old).value == pytest.approx(100.0)
    old["scenarios"]["course_flat"] = {"falls": 1, "fell": True, "trials": 3, "episodes": 3,
                                       "dash": {"crossed": False, "time_to_distance_s": None}}
    got = scoring.score(old)
    assert got.parts["finished"] == 14 and got.parts["points"][0] == 0 and got.value == pytest.approx(80.0)


def test_the_reference_speed_must_be_above_zero():
    with pytest.raises(ScoringError):
        Scoring("```formula\nscore = mean(course_points(0, \"course_flat\"))\n```\n").score(run([[REF] * 3] * 5))


def test_the_old_policy_file_is_kept_so_old_results_still_read():
    farm = load_farm("farm_speed")
    assert (farm.scoring_path.parent / "scoring_v1.md").is_file()

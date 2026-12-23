"""evaluate(): video_scenarios, deadline_s (partial results) and worker/serial score parity."""

import pytest

import envsuite


def _cfg():
    from envsuite.config import load_config
    try:
        return load_config()
    except FileNotFoundError as e:
        pytest.skip(f"robot assets not found: {e}")


def test_unknown_video_scenario_rejected(tmp_path):
    _cfg()
    with pytest.raises(ValueError, match="video scenario"):
        envsuite.evaluate("zero", scenarios=["stress_kp"], out_dir=tmp_path, video=True, episodes=1,
                          plots="none", video_scenarios=["no_such_scenario"])


def test_video_scenarios_empty_films_nothing(tmp_path):
    _cfg()
    res = envsuite.evaluate("zero", scenarios=["stress_kp"], out_dir=tmp_path, video=True, episodes=1,
                            plots="none", step_logs=False, video_scenarios=[])
    assert res["videos"] == {}
    assert not (tmp_path / "videos" / "stress_kp.mp4").exists()
    assert "incomplete" not in res


def test_deadline_zero_gives_marked_partial_result(tmp_path):
    _cfg()
    with pytest.warns(RuntimeWarning, match="incomplete"):
        res = envsuite.evaluate("zero", scenarios=["stress_kp", "stress_obs_delay"], out_dir=tmp_path,
                                video=False, episodes=1, plots="none", step_logs=False, deadline_s=0)
    assert res["aggregate"]["complete_suite"] is False
    assert res["scenarios"] == {}
    assert set(res["incomplete"]["skipped_scenarios"]) == {"stress_kp", "stress_obs_delay"}
    assert (tmp_path / "results.json").is_file()


def test_workers_match_serial_scores(tmp_path):
    _cfg()
    kw = dict(scenarios=["stress_kp", "stress_obs_delay"], video=False, episodes=2, plots="none",
              step_logs=False)
    a = envsuite.evaluate("zero", out_dir=tmp_path / "serial", workers=1, **kw)
    b = envsuite.evaluate("zero", out_dir=tmp_path / "pool", workers=2, **kw)
    assert {n: m["score"] for n, m in a["scenarios"].items()} == {n: m["score"] for n, m in b["scenarios"].items()}
    assert a["aggregate"]["score"] == b["aggregate"]["score"]
    assert b["timing"]["workers"] == 2

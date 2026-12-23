"""train_card.yaml, saturation flags and graphs. No GPU, no simulator."""
import json
import sys
from types import SimpleNamespace

import pytest
import yaml

from xfarm import intake as I
from xfarm.saturation import Watcher, analyse, attach


def _card(**kw):
    return {"policy_name": "p", "summary": "s", "architecture": "MLP", "rewards": "r", "losses": "l",
            "hyperparameters": {"lr": 1}, "papers": "none", "simulator": "mjlab", "bots": 16, **kw}


def _write(d, card):
    (d / I.CARD).write_text(yaml.safe_dump(card))
    return d


def test_missing_card_and_every_missing_field_are_reported(tmp_path):
    assert "missing" in I.validate_card(tmp_path)[0]
    errors = I.validate_card(_write(tmp_path, {"simulator": "mjlab"}))
    for word in ("policy_name", "architecture", "rewards", "losses", "papers", "bots"):
        assert any(e.startswith(word) for e in errors), word


def test_complete_card_passes_and_a_bad_link_does_not(tmp_path):
    assert I.validate_card(_write(tmp_path, _card())) == []
    assert any("not a link" in e for e in I.validate_card(_write(tmp_path, _card(papers=["some paper"]))))


def test_isaac_and_mujoco_need_their_own_script(tmp_path):
    assert any("no built-in trainer" in e for e in I.validate_card(_write(tmp_path, _card(simulator="isaac"))))
    (tmp_path / "t.py").write_text("")
    assert I.validate_card(_write(tmp_path, _card(simulator="isaac", entry="t.py"))) == []


def test_distribution_takes_shares_or_counts_that_add_up(tmp_path):
    assert I.validate_card(_write(tmp_path, _card(bot_distribution={"flat": 0.25, "rough": 0.75}))) == []
    assert I.validate_card(_write(tmp_path, _card(bot_distribution={"flat": 4, "rough": 12}))) == []
    assert any("add up" in e for e in I.validate_card(_write(tmp_path, _card(bot_distribution={"flat": 0.5}))))
    assert any("add up" in e for e in I.validate_card(_write(tmp_path, _card(bot_distribution={"flat": 7}))))
    assert any("a number" in e for e in I.validate_card(_write(tmp_path, _card(bot_distribution={"flat": "many"}))))


def _env(n=1000, curriculum=True):
    sub = {k: SimpleNamespace(proportion=p) for k, p in (("flat", 0.2), ("rough", 0.3), ("drop", 0.5))}
    gen = SimpleNamespace(sub_terrains=sub, curriculum=curriculum)
    return SimpleNamespace(scene=SimpleNamespace(num_envs=n, terrain=SimpleNamespace(terrain_generator=gen)))


def test_default_split_stays_when_nothing_is_chosen():
    env = _env()
    assert I.apply_bot_distribution(env, {}) == []
    assert I.terrain_table(env) == [("flat", 200), ("rough", 300), ("drop", 500)]


def test_user_counts_set_the_bots_per_terrain_and_a_left_out_terrain_gets_none():
    env = _env()
    assert I.apply_bot_distribution(env, {"bot_distribution": {"flat": 750, "rough": 250}}) == []
    assert I.terrain_table(env) == [("flat", 750), ("rough", 250)]


def test_shares_work_too_and_a_zero_removes_the_terrain():
    env = _env()
    I.apply_bot_distribution(env, {"bot_distribution": {"flat": 0.5, "rough": 0.5, "drop": 0}})
    assert I.terrain_table(env) == [("flat", 500), ("rough", 500)]


def test_unknown_terrain_is_refused_and_names_the_real_ones():
    with pytest.raises(ValueError, match="this task has .*drop"):
        I.apply_bot_distribution(_env(), {"bot_distribution": {"moon": 1.0}})


def test_card_carries_the_distribution_into_the_experiment():
    exp = I.apply_card({"task": {"num_envs": 4096}}, {"bot_distribution": {"flat": 1.0}})
    assert exp["bot_distribution"] == {"flat": 1.0}


def test_card_sets_bots_and_checkpoints_but_smoke_keeps_its_small_count():
    exp = I.apply_card({"task": {"num_envs": 4096}}, {"bots": 1024, "checkpoints": {"every_iterations": 50}})
    assert exp["task"]["num_envs"] == 1024 and exp["overrides"]["agent"]["save_interval"] == 50
    assert I.apply_card({"task": {"num_envs": 16}}, {"bots": 1024})["task"]["num_envs"] == 16


def test_auto_bots_come_from_the_gpu_runner(monkeypatch, tmp_path):
    assert I.validate_card(_write(tmp_path, _card(bots="auto"))) == []
    monkeypatch.setenv("XTERRA_BOTS", "8192")
    assert I.apply_card({"task": {"num_envs": 4096}}, {"bots": "auto"})["task"]["num_envs"] == 8192
    monkeypatch.delenv("XTERRA_BOTS")
    assert I.apply_card({"task": {"num_envs": 4096}}, {"bots": "auto"})["task"]["num_envs"] == 4096


def test_auto_bots_with_a_split_must_use_shares(tmp_path):
    errors = I.validate_card(_write(tmp_path, _card(bots="auto", bot_distribution={"flat": 7, "rough": 9})))
    assert any("shares" in e for e in errors)
    assert I.validate_card(_write(tmp_path, _card(bots="auto", bot_distribution={"flat": 0.5, "rough": 0.5}))) == []


def test_card_sets_iterations_but_a_smoke_run_keeps_its_own():
    assert I.apply_card({"task": {"num_envs": 4096}, "algo": {}}, {"iterations": 500})["algo"]["max_iterations"] == 500
    assert "max_iterations" not in I.apply_card({"task": {"num_envs": 16}, "algo": {}}, {"iterations": 500})["algo"]


def test_a_course_can_be_named_as_a_training_terrain():
    env = _env()
    env.scene.terrain.terrain_generator.sub_terrains = {"flat": SimpleNamespace(proportion=0.5), "rough": SimpleNamespace(proportion=0.5)}
    warn = I.apply_bot_distribution(env, {"bot_distribution": {"course_flat": 0.5, "course_marble": 0.5}})
    assert I.terrain_table(env) == [("course_flat", 500), ("course_marble", 500)]
    assert any("course_marble" in w for w in warn)


def test_docs_take_text_or_a_file(tmp_path):
    (tmp_path / "rewards.md").write_text("track_vx weight 1.0")
    _write(tmp_path, _card(rewards="rewards.md", losses="ppo surrogate", papers=["https://a.org/1"]))
    docs = I.write_docs(tmp_path, tmp_path / "out")
    text = (docs / "LOSSES_AND_REWARDS.md").read_text()
    assert "track_vx weight 1.0" in text and "ppo surrogate" in text
    assert "https://a.org/1" in (docs / "ARCHITECTURE.md").read_text()


def _rows(n, value):
    return [{"iteration": i, "loss/value": value(i)} for i in range(n)]


def test_flat_curve_is_flagged_once_and_a_falling_one_is_not():
    w = Watcher(window=10, tol=0.01, min_iterations=20)
    assert not [f for r in _rows(40, lambda i: 10.0 / (1 + i)) for f in w.update(r)]
    w = Watcher(window=10, tol=0.01, min_iterations=20)
    flags = [f for r in _rows(60, lambda i: 1.0) for f in w.update(r)]
    assert [f["metric"] for f in flags] == ["loss/value"] and flags[0]["iteration"] == 19


def test_flags_again_after_the_curve_moves_and_settles():
    w = Watcher(window=10, tol=0.01, min_iterations=20)
    vals = [1.0] * 40 + [5.0] * 60
    flags = [f for i, v in enumerate(vals) for f in w.update({"iteration": i, "loss/x": v})]
    assert len(flags) == 2


def test_total_reward_is_summed_from_the_terms():
    w = Watcher(window=5, tol=0.01, min_iterations=10)
    flags = [f for i in range(20) for f in w.update({"iteration": i, "reward/a": 1.0, "reward/b": 2.0})]
    assert flags[0]["metric"] == "reward_total" and flags[0]["value"] == 3.0


def test_saturation_saves_a_checkpoint_up_to_the_cap_and_survives_a_failed_save(tmp_path):
    saved = []
    on_row = attach({"window": 5, "min_iterations": 10, "max_saved": 1}, tmp_path, saved.append)
    for i in range(30):
        on_row({"iteration": i, "loss/a": 1.0, "loss/b": 1.0})
    assert len(saved) == 1 and saved[0].endswith("saturated_9.pt")
    assert json.loads((tmp_path / "saturation.json").read_text())["flags"]

    def boom(path):
        raise OSError("disk full")

    on_row = attach({"window": 5, "min_iterations": 10}, tmp_path, boom)
    for i in range(30):
        on_row({"iteration": i, "loss/a": 1.0})


def test_finish_run_writes_graphs_and_a_report(tmp_path):
    (tmp_path / "train").mkdir()
    rows = [{"iteration": i, "loss/value": 1.0, "reward/track": 2.0, "steps_per_s": 100.0} for i in range(500)]
    (tmp_path / "train" / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    r = I.finish_run(tmp_path)
    assert {"losses.png", "rewards.png", "throughput.png"} <= set(r["plots"])
    assert (tmp_path / "plots" / "losses.png").stat().st_size > 1000 and r["flags"]
    assert analyse(tmp_path / "train" / "metrics.jsonl")["rows"] == 500


def test_own_training_script_runs_with_its_settings_and_gets_graphs(tmp_path):
    (tmp_path / "mine.py").write_text(
        "import json, os\n"
        "out = os.environ['XFARM_OUT']\n"
        "assert os.environ['XFARM_BOTS'] == '16' and json.loads(os.environ['XFARM_BOT_DISTRIBUTION']) == {'flat': 1.0}\n"
        "open(out + '/metrics.jsonl', 'w').write(json.dumps({'iteration': 1, 'loss/a': 0.5}))\n")
    card = _card(entry="mine.py", bot_distribution={"flat": 1.0})
    assert I.run_entry(tmp_path, tmp_path / "out", card) == 0
    assert "losses.png" in I.finish_run(tmp_path / "out")["plots"]
    assert sys.executable

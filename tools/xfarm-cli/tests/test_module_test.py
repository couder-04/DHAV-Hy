import json

import pytest
import yaml

from xfarm_cli.modules import common as C, test as T


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "xfarm-cli"
    root.mkdir()
    for f, envs in (("farm_base", ["cmd_sweep_flat", "dash_standing"]), ("farm_speed", ["course_flat", "course_grass"])):
        for e in envs:
            d = tmp_path / "environments" / "envsuite" / "farms" / f / "environments" / e
            d.mkdir(parents=True)
            (d / "env.yaml").write_text("uses: x\n")
        (tmp_path / "environments" / "envsuite" / "farms" / f / "farm.yaml").write_text("name: x\n")
    (tmp_path / "GPU_Runner" / "jobs").mkdir(parents=True)
    (tmp_path / "GPU_Runner" / "templates").mkdir()
    (tmp_path / "GPU_Runner" / "templates" / "defaults.yaml").write_text("memory: {base_gib: 1.0, per_bot_mib: 1.2}\n")
    (tmp_path / "pol").mkdir()
    (tmp_path / "pol" / "final.pt").write_bytes(b"x")
    (tmp_path / "pol" / "deploy.yaml").write_text("x: 1\n")
    return root


def args(tree, **kw):
    base = dict(policy=str(tree.parent / "pol" / "final.pt"), deploy=None, farm="farm_speed", envs="course_flat", bots=None, split=None,
                server=None, no_screen=False, plan_only=True, yes=True, now=False)
    return type("A", (), {**base, **kw})


def test_farms_and_environments_come_from_the_folders(tree):
    assert C.farm_names(tree) == ["farm_base", "farm_speed"]
    assert C.env_names("farm_speed", tree) == ["course_flat", "course_grass"]


def test_screen_comes_first_and_the_score_follows_it(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    assert T.cmd_run(args(tree), tree) == 0
    jobs = sorted((tree.parent / "GPU_Runner" / "jobs").glob("*.yaml"))
    assert [p.stem.split("-")[-1] for p in jobs] == ["score", "screen"]
    score, screen = yaml.safe_load(jobs[0].read_text()), yaml.safe_load(jobs[1].read_text())
    assert screen["gpus"] == 1 and screen["bots"] == "auto" and "envsuite screen" in screen["command"]
    assert score["gpus"] == 0 and "envsuite run" in score["command"] and score["after"] == f"jobs/{jobs[1].name}"
    assert "--workers 16" in score["command"] and score["cpus"] == 16
    assert (tree.parent / "GPU_Runner" / score["code"] / "final.pt").is_file()


def test_no_screen_means_one_job(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    T.cmd_run(args(tree, no_screen=True), tree)
    job = list((tree.parent / "GPU_Runner" / "jobs").glob("*.yaml"))
    assert len(job) == 1 and "after" not in yaml.safe_load(job[0].read_text())


def test_split_and_a_fixed_bot_count_reach_the_screen(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    T.cmd_run(args(tree, bots="2048", split='{"course_flat": 1.0}'), tree)
    screen = yaml.safe_load(next((tree.parent / "GPU_Runner" / "jobs").glob("*screen.yaml")).read_text())
    assert screen["bots"] == 2048 and '{"course_flat": 1.0}' in screen["command"]
    assert screen["vram_per_bot_mib"] == 1.2


@pytest.mark.parametrize("kw,word", [(dict(policy="/no/such.pt"), "No such policy"), (dict(farm="farm_moon"), "Unknown farm"),
                                     (dict(envs="moon"), "no ['moon']")])
def test_bad_input_is_refused_before_any_job_exists(tree, kw, word, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    with pytest.raises(SystemExit, match=word.replace("[", r"\[").replace("]", r"\]")):
        T.cmd_run(args(tree, **kw), tree)
    assert not list((tree.parent / "GPU_Runner" / "jobs").glob("*.yaml"))


def test_missing_deploy_yaml_is_refused(tree, monkeypatch):
    (tree.parent / "pol" / "deploy.yaml").unlink()
    with pytest.raises(SystemExit, match="deploy.yaml"):
        T.cmd_run(args(tree), tree)


def test_declining_removes_what_was_prepared(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert T.cmd_run(args(tree, plan_only=False, yes=False), tree) == 0
    assert not list((tree.parent / "GPU_Runner" / "jobs").glob("*.yaml"))
    assert not list((tree.parent / "GPU_Runner" / "release-src").iterdir())


def test_oversized_bundle_is_refused(tree, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "MAX_BUNDLE_BYTES", 1)
    with pytest.raises(SystemExit, match="50 MB"):
        T.cmd_run(args(tree), tree)


def test_questions_are_asked_for_what_flags_leave_out(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    answers = iter(["2", "course_grass"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    T.cmd_run(args(tree, farm=None, envs=None), tree)
    screen = yaml.safe_load(next((tree.parent / "GPU_Runner" / "jobs").glob("*screen.yaml")).read_text())
    assert "--farm farm_speed --scenarios course_grass" in screen["command"]


def test_ask_repeats_until_valid(monkeypatch, capsys):
    answers = iter(["9", "1"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert C.ask("Pick", None, ["a", "b"]) == "a"


def test_publish_without_results_says_what_to_do(tree):
    a = type("A", (), dict(job="xterra_1", experiment="e"))
    with pytest.raises(SystemExit, match="git -C"):
        T.cmd_publish(a, tree)


def test_video_needs_the_policy_and_makes_a_gpu_job(tree, monkeypatch):
    bundle = tree.parent / "GPU_Runner" / "release-src" / "test-x"
    bundle.mkdir(parents=True)
    (bundle / "final.pt").write_bytes(b"x")
    seen = {}
    monkeypatch.setattr(C, "submit_cards", lambda p, now, root=None: seen.update(p=p) or 0)
    a = type("A", (), dict(code="test-x", farm="farm_speed", envs="course_flat", server=None, now=False))
    assert T.cmd_video(a, tree) == 0
    card = yaml.safe_load(seen["p"][0].read_text())
    assert card["gpus"] == 1 and "--video-scenarios course_flat" in card["command"]


def test_bad_numbers_and_servers_stop_with_a_message_and_make_nothing(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    for kw, text in ((dict(bots="abc"), "--bots"), (dict(bots="0"), "--bots"), (dict(bots="-5"), "--bots"), (dict(server="nope"), "--server"),
                     (dict(split="{bad"), "valid JSON"), (dict(split='{"course_grass": 1}'), "aren't in the chosen"),
                     (dict(split='{"course_flat": -1}'), "above 0"), (dict(split="[1]"), "JSON object")):
        with pytest.raises(SystemExit, match=text):
            T.cmd_run(args(tree, **kw), tree)
    assert not list((tree.parent / "GPU_Runner").glob("release-src/*")) and not list((tree.parent / "GPU_Runner" / "jobs").glob("*"))


def test_a_name_typed_twice_runs_once_and_numbers_pick_by_position(tree):
    assert T._pick_envs("farm_speed", "course_flat,course_flat,2", tree) == ["course_flat", "course_grass"]


def test_the_prompt_asks_again_after_a_mistyped_environment(tree, monkeypatch, capsys):
    answers = iter(["nope", "99", "course_grass"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert T._pick_envs("farm_speed", None, tree) == ["course_grass"]
    out = capsys.readouterr().out
    assert "Available environments in farm_speed (2)" in out and out.count("has no") == 2


def test_a_plan_that_cannot_run_stops_and_removes_what_it_made(tree, monkeypatch, capsys):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 2)
    assert T.cmd_run(args(tree), tree) == 2
    assert "Not starting" in capsys.readouterr().out
    assert not list((tree.parent / "GPU_Runner").glob("release-src/*")) and not list((tree.parent / "GPU_Runner" / "jobs").glob("*"))


def test_video_checks_its_farm_environments_and_server(tree):
    (tree.parent / "GPU_Runner" / "release-src" / "b").mkdir(parents=True)
    (tree.parent / "GPU_Runner" / "release-src" / "b" / "final.pt").write_bytes(b"x")
    base = dict(code="b", farm="farm_speed", envs="course_flat", server=None, now=False)
    for kw, text in ((dict(farm="nope"), "Unknown farm"), (dict(envs="nope"), "has no"), (dict(server="nope"), "--server")):
        with pytest.raises(SystemExit, match=text):
            T.cmd_video(type("A", (), {**base, **kw}), tree)


def test_video_says_where_the_films_stay(tree, monkeypatch, capsys):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    (tree.parent / "GPU_Runner" / "release-src" / "b").mkdir(parents=True)
    (tree.parent / "GPU_Runner" / "release-src" / "b" / "final.pt").write_bytes(b"x")
    a = type("A", (), dict(code="b", farm="farm_speed", envs="course_flat", server=None, now=False))
    assert T.cmd_video(a, tree) == 0
    assert "stay on the server" in capsys.readouterr().out

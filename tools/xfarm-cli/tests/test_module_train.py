import json
import time

import pytest
import yaml

from xfarm_cli.modules import common as C, train as T


def test_time_comes_from_the_measured_points():
    assert T.seconds_per_iteration(4096) == 1.86 and T.seconds_per_iteration(100) == 1.3
    assert 1.3 < T.seconds_per_iteration(512) < 1.4
    assert T.seconds_per_iteration(8192) == pytest.approx(3.72)


def test_estimate_for_2000_iterations_at_auto():
    assert T.estimate_hours("auto", 2000) == pytest.approx(1.03, abs=0.01)


def test_no_queue_means_no_wait():
    assert T.queue_wait_hours({"jobs": []}, 0) == 0 and T.queue_wait_hours(None, 0) == 0


def test_running_jobs_alone_do_not_add_a_wait():
    assert T.queue_wait_hours({"jobs": [{"state": "running", "started": 0, "est_hours": 5}]}, 3600) == 0


def test_queue_wait_counts_what_is_ahead():
    board = {"jobs": [{"state": "running", "started": 0, "est_hours": 3}, {"state": "queued", "est_hours": 2}]}
    assert T.queue_wait_hours(board, 3600) == pytest.approx(4.0)     # 2 h left, then 2 h queued


def test_finish_text_gives_a_time_and_mentions_the_queue():
    now = time.time()
    assert "Final checkpoint and logs by about" in T.finish_text(0, 4.6, now) and "4.6 h" in T.finish_text(0, 4.6, now)
    assert "2 h in the queue" in T.finish_text(2, 1, now)


GOOD = dict(policy_name="p", summary="s", architecture="mlp", rewards="r", losses="l", hyperparameters="config.yaml", papers="none",
            simulator="mjlab", bots="auto", iterations=2000)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "xfarm-cli"
    root.mkdir()
    (tmp_path / "GPU_Runner" / "jobs").mkdir(parents=True)
    (tmp_path / "GPU_Runner" / "templates").mkdir()
    (tmp_path / "GPU_Runner" / "templates" / "defaults.yaml").write_text("memory: {base_gib: 1.0, per_bot_mib: 1.2}\n")
    x = tmp_path / "xfarm" / "experiments" / "e1"
    x.mkdir(parents=True)
    (x / "config.yaml").write_text("name: e1\n")
    (x / "train_card.yaml").write_text(yaml.safe_dump(GOOD))
    (tmp_path / "xfarm" / "xfarm").mkdir()
    from pathlib import Path
    real = Path(__file__).resolve().parents[2] / "xfarm" / "xfarm" / "intake.py"
    (tmp_path / "xfarm" / "xfarm" / "intake.py").write_text(real.read_text().replace("from .saturation", "from xfarm.saturation"))
    return root


def run_args(**kw):
    return type("A", (), {**dict(exp="e1", bots=None, iterations=None, server=None, plan_only=True, yes=True, now=False), **kw})


def card_of(tree):
    return yaml.safe_load(next((tree.parent / "GPU_Runner" / "jobs").glob("*.yaml")).read_text())


def test_a_run_makes_a_bundle_and_a_job(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    assert T.cmd_run(run_args(), tree) == 0
    c = card_of(tree)
    folder = tree.parent / "GPU_Runner" / c["code"]
    assert c["bots"] == "auto" and c["gpus"] == 1 and c["est_hours"] == pytest.approx(1.03, abs=0.01)
    assert (folder / "experiments" / "e1" / "train_card.yaml").is_file() and (folder / "train_job.py").is_file()
    assert yaml.safe_load((folder / "config" / "xfarm.yaml").read_text())["train"]["task_id"] == T.TASK


def second_experiment(tree, name="e2"):
    import shutil
    shutil.copytree(tree.parent / "xfarm" / "experiments" / "e1", tree.parent / "xfarm" / "experiments" / name)
    return name


def test_the_persons_numbers_override_the_card(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    T.cmd_run(run_args(bots="512", iterations="100", server="rudra", gpu_mode="pair", pair=second_experiment(tree)), tree)
    c = card_of(tree)
    assert c["bots"] == 512 and c["server"] == "rudra"
    assert c["vram_base_gib"] == 1.0 and c["vram_per_bot_mib"] == 1.2      # or the runner refuses the card
    used = yaml.safe_load((tree.parent / "GPU_Runner" / c["code"] / "experiments" / "e1" / "train_card.yaml").read_text())
    assert used["bots"] == 512 and used["iterations"] == 100


def test_an_incomplete_card_is_refused_before_a_job_exists(tree, monkeypatch):
    (tree.parent / "xfarm" / "experiments" / "e1" / "train_card.yaml").write_text("simulator: mjlab\n")
    with pytest.raises(SystemExit, match="policy_name"):
        T.cmd_run(run_args(), tree)
    assert not list((tree.parent / "GPU_Runner" / "jobs").glob("*.yaml"))


def test_a_missing_resume_file_is_refused(tree):
    (tree.parent / "xfarm" / "experiments" / "e1" / "train_card.yaml").write_text(yaml.safe_dump({**GOOD, "resume": "gone.pt"}))
    with pytest.raises(SystemExit, match="gone.pt"):
        T.cmd_run(run_args(), tree)


def test_unknown_experiment_says_how_to_create_it(tree):
    with pytest.raises(SystemExit, match="xterra train new"):
        T.cmd_run(run_args(exp="nope"), tree)


def test_declining_removes_what_was_prepared(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    T.cmd_run(run_args(plan_only=False, yes=False), tree)
    assert not list((tree.parent / "GPU_Runner" / "jobs").glob("*.yaml"))
    assert not list((tree.parent / "GPU_Runner" / "release-src").iterdir())


def test_compare_shows_the_runs_and_names_one_with_no_metrics(tree, capsys):
    run = tree.parent / "GPU_Runner" / "results" / "xterra_1" / "out"
    run.mkdir(parents=True)
    (run / "metrics.jsonl").write_text(json.dumps({"reward/a": 1.0, "reward/b": 2.0, "achieved/speed_mps": 3.1}) + "\n")
    a = type("A", (), dict(jobs=["xterra_1", "xterra_2"]))
    assert T.cmd_compare(a, tree) == 0
    out = capsys.readouterr().out
    assert "3.1" in out and "3.0" in out and "xterra_2: no metrics" in out


def test_bad_bots_iterations_and_server_stop_before_anything_is_made(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    for kw, text in ((dict(bots="abc"), "--bots"), (dict(bots="0"), "--bots"), (dict(iterations=0), "--iterations"),
                     (dict(iterations=-3), "--iterations"), (dict(server="nope"), "--server")):
        with pytest.raises(SystemExit, match=text):
            T.cmd_run(run_args(**kw), tree)
    assert not list((tree.parent / "GPU_Runner").glob("release-src/*")) and not list((tree.parent / "GPU_Runner" / "jobs").glob("*"))


def test_a_tiny_run_still_gets_an_estimate_above_zero():
    assert T.estimate_hours(64, 10) == 0.01


def test_a_path_is_not_an_experiment_name(tree):
    with pytest.raises(SystemExit, match="bad experiment name"):
        T.cmd_run(run_args(exp="../e1"), tree)


def test_a_plan_that_cannot_run_removes_the_bundle_and_card(tree, monkeypatch, capsys):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 2)
    assert T.cmd_run(run_args(), tree) == 2
    assert "Not starting" in capsys.readouterr().out
    assert not list((tree.parent / "GPU_Runner").glob("release-src/*")) and not list((tree.parent / "GPU_Runner" / "jobs").glob("*"))


def test_terrains_without_mjlab_says_how_to_install_it(tree, monkeypatch):
    import importlib.util
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(T, "_exp_dir", lambda name, root=None: tree.parent / "xfarm" / "experiments" / name)
    with pytest.raises(SystemExit, match="mjlab==1.5.3"):
        T.main(["terrains", "e1"])


# ---- Rudra: reserve one GPU of a node, or both ---------------------------------------------------------------------

def no_terminal(monkeypatch):
    monkeypatch.setattr(T.sys.stdin, "isatty", lambda: False, raising=False)


def test_a_rudra_job_with_no_choice_is_refused_when_there_is_nobody_to_ask(tree, monkeypatch):
    no_terminal(monkeypatch)
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    with pytest.raises(SystemExit, match="--gpus 1.*--gpus 2"):
        T.cmd_run(run_args(server="rudra"), tree)
    assert not list((tree.parent / "GPU_Runner").glob("release-src/*"))


def test_one_gpu_is_fine_and_the_card_says_so_and_what_happens_to_the_other_gpu(tree, monkeypatch, capsys):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    T.cmd_run(run_args(server="rudra", gpus=1), tree)
    c = card_of(tree)
    assert c["gpus"] == 1 and "gpu_mode" not in c and "command2" not in c
    assert "other GPU stays idle" in capsys.readouterr().out


def test_other_servers_need_no_choice_and_get_one_gpu(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    T.cmd_run(run_args(server="a100"), tree)
    assert card_of(tree)["gpus"] == 1 and "gpu_mode" not in card_of(tree)


def test_a_mode_with_one_gpu_is_refused(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    with pytest.raises(SystemExit, match="only apply with --gpus 2"):
        T.cmd_run(run_args(server="rudra", gpus=1, gpu_mode="pair", pair="e2"), tree)


def test_both_gpus_need_rudra(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    with pytest.raises(SystemExit, match="needs Rudra"):
        T.cmd_run(run_args(server="a100", gpus=2, gpu_mode="pair", pair="e2"), tree)


def test_both_gpus_without_a_mode_are_refused_when_there_is_nobody_to_ask(tree, monkeypatch):
    no_terminal(monkeypatch)
    with pytest.raises(SystemExit, match="say how they are used"):
        T.cmd_run(run_args(server="rudra", gpus=2), tree)


def test_pair_reserves_both_gpus_bundles_both_experiments_and_puts_the_second_on_the_card(tree, monkeypatch, capsys):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    other = second_experiment(tree)
    T.cmd_run(run_args(server="rudra", gpu_mode="pair", pair=other), tree)      # a partner implies both GPUs
    c = card_of(tree)
    assert c["gpus"] == 2 and c["gpu_mode"] == "pair" and c["command"] == "python train_job.py e1" and c["command2"] == "python train_job.py e2"
    assert c["goal"].count(" + ") == 1 and c["goal"].startswith("Train ")
    bundle = tree.parent / "GPU_Runner" / c["code"] / "experiments"
    assert (bundle / "e1" / "train_card.yaml").is_file() and (bundle / "e2" / "train_card.yaml").is_file()
    assert "reserves both GPUs" in capsys.readouterr().out


def test_pair_needs_a_real_different_complete_partner(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    with pytest.raises(SystemExit, match="needs --pair"):
        T.cmd_run(run_args(server="rudra", gpus=2, gpu_mode="pair"), tree)
    with pytest.raises(SystemExit, match="different experiment"):
        T.cmd_run(run_args(server="rudra", gpu_mode="pair", pair="e1"), tree)
    with pytest.raises(SystemExit, match="No experiment called nope"):
        T.cmd_run(run_args(server="rudra", gpu_mode="pair", pair="nope"), tree)
    broken = second_experiment(tree, "e3")
    (tree.parent / "xfarm" / "experiments" / broken / "train_card.yaml").unlink()
    with pytest.raises(SystemExit, match="isn't ready"):
        T.cmd_run(run_args(server="rudra", gpu_mode="pair", pair=broken), tree)
    assert not list((tree.parent / "GPU_Runner").glob("release-src/*"))


def test_parallel_is_refused_for_the_built_in_trainer_and_allowed_with_an_entry_script(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    with pytest.raises(SystemExit, match="built-in trainer runs on one GPU"):
        T.cmd_run(run_args(server="rudra", gpus=2, gpu_mode="parallel"), tree)
    exp = tree.parent / "xfarm" / "experiments" / "e1"
    (exp / "run.py").write_text("print('own trainer')\n")
    card = yaml.safe_load((exp / "train_card.yaml").read_text())
    (exp / "train_card.yaml").write_text(yaml.safe_dump({**card, "entry": "run.py"}))
    T.cmd_run(run_args(server="rudra", gpus=2, gpu_mode="parallel"), tree)
    assert card_of(tree)["gpus"] == 2 and card_of(tree)["gpu_mode"] == "parallel" and "command2" not in card_of(tree)


def test_with_a_terminal_it_asks_how_many_gpus_and_then_how(tree, monkeypatch, capsys):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    monkeypatch.setattr(T.sys.stdin, "isatty", lambda: True, raising=False)
    other = second_experiment(tree)
    answers = iter(["2", "pair", other])
    asked = []
    monkeypatch.setattr(C, "ask", lambda prompt, default=None, choices=None: asked.append(prompt) or next(answers))
    T.cmd_run(run_args(server="rudra"), tree)
    c = card_of(tree)
    assert c["gpus"] == 2 and c["gpu_mode"] == "pair" and c["command2"] == "python train_job.py e2"
    assert asked[0] == "How many GPUs" and "side by side" in asked[1] and "A Rudra node has 2 GPUs" in capsys.readouterr().out


def test_with_a_terminal_answering_one_asks_nothing_more(tree, monkeypatch):
    monkeypatch.setattr(C, "gpu_runner", lambda a, root=None: 0)
    monkeypatch.setattr(T.sys.stdin, "isatty", lambda: True, raising=False)
    asked = []
    monkeypatch.setattr(C, "ask", lambda prompt, default=None, choices=None: asked.append(prompt) or "1")
    T.cmd_run(run_args(server="rudra"), tree)
    assert asked == ["How many GPUs"] and card_of(tree)["gpus"] == 1


def test_a_bad_gpu_count_is_refused():
    with pytest.raises(SystemExit, match="1 or 2"):
        T.choose_gpus(type("A", (), dict(gpus=3)), {}, "rudra")


def test_compare_shows_each_pipeline_of_a_pair_job(tree):
    for tag, reward in (("a", 1.0), ("b", 2.0)):
        d = tree.parent / "GPU_Runner" / "results" / "xterra_77" / "out" / f"pipe_{tag}" / "runs" / "x" / "train"
        d.mkdir(parents=True)
        (d / "metrics.jsonl").write_text(json.dumps({"iteration": 1, "reward/track": reward}) + "\n")
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert T.cmd_compare(type("A", (), dict(jobs=["xterra_77"])), tree) == 0
    out = buf.getvalue()
    assert "xterra_77/a" in out and "xterra_77/b" in out

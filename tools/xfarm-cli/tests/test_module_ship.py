from pathlib import Path
import hashlib
import csv
import json
import subprocess
import zipfile

import pytest

from xfarm_cli.modules import common as C, ship as S
from xfarm_cli.modules.ship_check import FILES, summarise


def _git(path, *args):
    return subprocess.run(["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.com", *args], check=True, capture_output=True, text=True).stdout.strip()


def _csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def test_no_falls_passes_and_top_speed_is_from_standing_runs(tmp_path):
    a = _csv(tmp_path / "a.csv", [{"fell": "False", "vx_mean": "3.1", "terrain": "flat", "axis": "forward", "cmd_vx": 3}, {"fell": "False", "vx_mean": "2.0", "terrain": "flat", "axis": "forward", "cmd_vx": 2}])
    r = summarise({"flat": a})
    assert r["pass"] and r["runs"] == 2 and r["max_vx"] == 3.1


def test_any_fall_fails_and_names_it(tmp_path):
    a = _csv(tmp_path / "a.csv", [{"fell": "True", "vx_mean": "9.0", "terrain": "stairs", "axis": "forward", "cmd_vx": 2, "cmd_vy": 0, "cmd_wz": 0}, {"fell": "False", "vx_mean": "2.0", "terrain": "flat", "axis": "forward", "cmd_vx": 2, "cmd_vy": 0, "cmd_wz": 0}])
    r = summarise({"terrain": a})
    assert not r["pass"] and r["falls"] == 1 and "stairs" in r["fell"][0] and r["max_vx"] == 2.0


def test_a_missing_pass_fails(tmp_path):
    a = _csv(tmp_path / "a.csv", [{"fell": "False", "vx_mean": "2", "terrain": "flat", "axis": "forward"}])
    assert not summarise({"flat": a, "payload": tmp_path / "none.csv"})["pass"]


def test_it_says_self_collision_is_not_judged(tmp_path):
    assert "does not report" in summarise({})["self_collision"]


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "xfarm-cli"
    root.mkdir()
    remote = tmp_path / "dark.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    dark = tmp_path / "dark"
    subprocess.run(["git", "clone", "-q", str(remote), str(dark)], check=True, capture_output=True)
    _git(dark, "checkout", "-q", "-b", "main")
    (dark / "submission").mkdir()
    for n in FILES:
        (dark / "submission" / n).write_text("old")
    _git(dark, "add", ".")
    _git(dark, "commit", "-q", "-m", "start")
    _git(dark, "push", "-q", "-u", "origin", "main")
    _git(dark, "config", "user.name", "t")
    _git(dark, "config", "user.email", "t@example.com")
    pol = tmp_path / "pol"
    pol.mkdir()
    with zipfile.ZipFile(pol / "final.pt", "w") as z:
        z.writestr("model/code/__torch__.py", "x")
    for n in ("final_weights.pt", "deploy.yaml", "agent.yaml"):
        (pol / n).write_text("new")
    (tmp_path / "GPU_Runner" / "jobs").mkdir(parents=True)
    return root


def report(tree, ok=True):
    r = tree.parent / "GPU_Runner" / "results" / "xterra_9" / "out"
    r.mkdir(parents=True)
    (r / "ship_report.json").write_text(json.dumps({"policy_sha256": hashlib.sha256((tree.parent / "pol" / "final.pt").read_bytes()).hexdigest(), "pass": ok, "runs": 5, "falls": 0 if ok else 1, "fell": [] if ok else ["flat: x"], "max_vx": 3.2, "self_collision": "not judged"}))


def gen(tree, **kw):
    return type("A", (), {**dict(check="xterra_9", job=None, policy=str(tree.parent / "pol"), message="m", yes=True, no_verify=True), **kw})


def head(tree):
    return _git(tree.parent / "dark", "rev-parse", "HEAD"), _git(tree.parent / "dark", "rev-parse", "origin/main")


def test_a_policy_with_a_missing_file_is_refused(tree):
    (tree.parent / "pol" / "agent.yaml").unlink()
    with pytest.raises(SystemExit, match="agent.yaml"):
        S.policy_folder(type("A", (), dict(job=None, policy=str(tree.parent / "pol"))), tree)


def test_check_is_refused_when_dark_has_uncommitted_changes(tree):
    (tree.parent / "dark" / "extra.txt").write_text("x")
    with pytest.raises(SystemExit, match="uncommitted"):
        S.cmd_check(type("A", (), dict(job=None, policy=str(tree.parent / "pol"), server=None, now=False)), tree)


def test_check_makes_a_cpu_job_with_only_dark_tools(tree, monkeypatch):
    import yaml
    seen = {}
    monkeypatch.setattr(C, "submit_cards", lambda p, now, root=None: seen.update(p=p) or 0)
    assert S.cmd_check(type("A", (), dict(job=None, policy=str(tree.parent / "pol"), server=None, now=False)), tree) == 0
    card = yaml.safe_load(seen["p"][0].read_text())
    assert card["gpus"] == 0 and card["command"] == "python ship_check.py"
    assert (tree.parent / "GPU_Runner" / card["code"] / "final.pt").is_file()


def test_generate_replaces_the_files_commits_and_never_pushes_when_told_no(tree, monkeypatch):
    report(tree)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert S.cmd_generate(gen(tree), tree) == 0
    dark = tree.parent / "dark"
    assert (dark / "submission" / "final_weights.pt").read_text() == "new" and (dark / "submission" / "MODEL_CARD.md").is_file()
    local, remote = head(tree)
    assert local != remote and _git(dark, "log", "-1", "--format=%s") == "m"


def test_pressing_enter_at_the_push_question_does_not_push(tree, monkeypatch):
    report(tree)
    monkeypatch.setattr("builtins.input", lambda _: "")
    S.cmd_generate(gen(tree), tree)
    local, remote = head(tree)
    assert local != remote


def test_push_happens_only_after_a_yes(tree, monkeypatch, capsys):
    report(tree)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    S.cmd_generate(gen(tree), tree)
    local, remote = head(tree)
    assert local == remote and "Dry run" in capsys.readouterr().out


def test_a_failed_check_generates_nothing(tree):
    report(tree, ok=False)
    with pytest.raises(SystemExit, match="did not pass"):
        S.cmd_generate(gen(tree), tree)
    assert (tree.parent / "dark" / "submission" / "final.pt").read_text() == "old"


def test_no_check_results_says_what_to_do(tree):
    with pytest.raises(SystemExit, match="xterra ship check"):
        S.cmd_generate(gen(tree), tree)


def test_a_raw_checkpoint_is_refused_as_final_pt(tree):
    report(tree)
    (tree.parent / "pol" / "final.pt").write_bytes(b"not a zip")
    with pytest.raises(SystemExit, match="TorchScript"):
        S.cmd_generate(gen(tree), tree)
    assert (tree.parent / "dark" / "submission" / "final.pt").read_text() == "old"


def test_declining_changes_nothing(tree, monkeypatch):
    report(tree)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    S.cmd_generate(gen(tree, yes=False), tree)
    assert (tree.parent / "dark" / "submission" / "final.pt").read_text() == "old"


def test_a_pass_for_another_policy_ships_nothing(tree):
    report(tree)
    with zipfile.ZipFile(tree.parent / "pol" / "final.pt", "w") as z:
        z.writestr("model/code/__torch__.py", "a different policy")
    before = head(tree)
    with pytest.raises(SystemExit, match="different final.pt"):
        S.cmd_generate(gen(tree), tree)
    assert head(tree) == before


def test_the_check_records_which_policy_it_checked():
    source = (Path(__file__).parent.parent / "xfarm_cli" / "modules" / "ship_check.py").read_text()
    assert 'report["policy_sha256"]' in source


def test_check_refuses_a_policy_that_is_not_torchscript_before_submitting(tree):
    (tree.parent / "pol" / "final.pt").write_bytes(b"raw checkpoint")
    with pytest.raises(SystemExit, match="not submitted"):
        S.cmd_check(type("A", (), dict(job=None, policy=str(tree.parent / "pol"), server=None, now=False)), tree)
    assert not list((tree.parent / "GPU_Runner" / "jobs").glob("*"))


def test_check_refuses_an_unknown_server(tree):
    with pytest.raises(SystemExit, match="--server"):
        S.cmd_check(type("A", (), dict(job=None, policy=str(tree.parent / "pol"), server="nope", now=False)), tree)


def test_generate_flags_self_collision_but_still_goes_ahead(tree, monkeypatch, capsys):
    from xfarm_cli.modules import collisions
    report(tree)
    summary = {"scenarios": {"terrain_sweep_flat": {"self_s": 0.3, "leg_s": 0.3, "leg_steps": 15, "fell": False}}, "self_s": 0.3, "leg_s": 0.3}
    monkeypatch.setattr(collisions, "measure", lambda *a, **k: summary)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert S.cmd_generate(gen(tree, no_collisions=False), tree) == 0
    assert "FLAG:" in capsys.readouterr().out
    assert _git(tree.parent / "dark", "log", "-1", "--format=%s") == "m"      # the commit was still made


def test_a_failed_collision_report_never_stops_generate(tree, monkeypatch, capsys):
    from xfarm_cli.modules import collisions

    def broken(*a, **k):
        raise SystemExit("the simulation didn't finish")

    report(tree)
    monkeypatch.setattr(collisions, "measure", broken)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert S.cmd_generate(gen(tree, no_collisions=False), tree) == 0
    assert "Collision report skipped" in capsys.readouterr().out


def test_generate_on_the_submission_folder_itself_changes_nothing_and_does_not_crash(tree, capsys):
    """Checking what is already submitted: the folder to copy from is the folder to copy onto."""
    sub = tree.parent / "dark" / "submission"
    r = tree.parent / "GPU_Runner" / "results" / "xterra_9" / "out"
    r.mkdir(parents=True)
    import zipfile
    with zipfile.ZipFile(sub / "final.pt", "w") as z:
        z.writestr("model/code/__torch__.py", "x")
    _git(tree.parent / "dark", "add", ".")
    _git(tree.parent / "dark", "commit", "-q", "-m", "torchscript")
    (r / "ship_report.json").write_text(json.dumps({"policy_sha256": hashlib.sha256((sub / "final.pt").read_bytes()).hexdigest(), "pass": True, "runs": 5,
                                                    "falls": 0, "fell": [], "max_vx": 3.2, "self_collision": "not judged"}))
    before = _git(tree.parent / "dark", "rev-parse", "HEAD")
    assert S.cmd_generate(gen(tree, policy=str(sub)), tree) == 0
    assert "nothing to replace" in capsys.readouterr().out
    assert _git(tree.parent / "dark", "rev-parse", "HEAD") == before

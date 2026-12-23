"""Teammates submit a card by pushing it, racing the bridge's own board pushes."""
import subprocess

import pytest

from gpu_runner import cli, service as V


def setup(tmp_path, monkeypatch, push_codes):
    (tmp_path / "jobs").mkdir()
    card = tmp_path / "jobs" / "c.yaml"
    card.write_text("x")
    calls = []

    def git(repo, *args, check=False):
        calls.append(args[0])
        code = push_codes.pop(0) if args[0] == "push" else 0
        return subprocess.CompletedProcess(args, code, "", "rejected" if code else "")

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "_load", lambda path: {})
    monkeypatch.setattr(cli.J, "load_card", lambda path: {"code": "code"})
    monkeypatch.setattr(V, "git", git)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    return type("A", (), {"card": str(card)}), calls


def test_a_push_that_loses_the_race_pulls_and_retries(tmp_path, monkeypatch, capsys):
    a, calls = setup(tmp_path, monkeypatch, [1, 1, 0])
    cli.cmd_submit(a)
    assert calls == ["add", "commit", "pull", "push", "pull", "push", "pull", "push"]
    assert "Pushed." in capsys.readouterr().out


def test_a_teammate_planning_a_cpu_card_is_told_the_bridge_plans_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_load", lambda path: {"gpus": 0, "cpus": 8})
    monkeypatch.setattr(cli, "_service", lambda: V.Service(servers={}, ledger=object()))
    cli.cmd_plan(type("A", (), {"card": "jobs/c.yaml"}))
    assert "the bridge picks the server" in capsys.readouterr().out


def test_cancelling_a_job_the_bridge_owns_asks_the_bridge_through_git(tmp_path, monkeypatch, capsys):
    _, calls = setup(tmp_path, monkeypatch, [0])
    ledger = type("L", (), {"jobs": {}})()
    monkeypatch.setattr(cli, "_service", lambda: V.Service(servers={"a100": {}}, ledger=ledger))
    cli.cmd_cancel(type("A", (), {"job": "xterra_7"}))
    assert (tmp_path / "control" / "cancel-xterra_7.txt").is_file()
    assert calls == ["add", "commit", "pull", "push"]
    assert "Cancel request pushed" in capsys.readouterr().out


def test_gives_up_after_the_allowed_number_of_rejected_pushes(tmp_path, monkeypatch):
    a, calls = setup(tmp_path, monkeypatch, [1] * cli.PUSH_TRIES)
    with pytest.raises(SystemExit, match="git push failed"):
        cli.cmd_submit(a)
    assert calls.count("push") == cli.PUSH_TRIES

import pytest

from xfarm_cli import cli
from xfarm_cli.doctor import Check


def test_doctor_reports_each_check_and_its_fix(monkeypatch, capsys):
    monkeypatch.setattr(cli, "run_doctor", lambda root: [Check("git", True, ""), Check("repo xfarm", False, "git clone u")])
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "ok" in out and "FAIL" in out and "git clone u" in out


def test_doctor_passes_when_all_checks_pass(monkeypatch):
    monkeypatch.setattr(cli, "run_doctor", lambda root: [Check("git", True, "")])
    assert cli.main(["doctor"]) == 0


def test_a_warning_does_not_fail_doctor(monkeypatch, capsys):
    monkeypatch.setattr(cli, "run_doctor", lambda root: [Check("repo dark", True, "git checkout x", warning="on commit y")])
    assert cli.main(["doctor"]) == 0
    assert "on commit y" in capsys.readouterr().out


def test_no_arguments_opens_the_menu_and_runs_the_choice(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "4")
    monkeypatch.setattr("xfarm_cli.modules.ship.main", lambda args: 7)
    assert cli.main([]) == 7
    assert "gpu_bench" in capsys.readouterr().out


def test_gpu_bench_passes_its_flags_to_gpu_runner(monkeypatch, tmp_path):
    (tmp_path / "GPU_Runner" / "gpu_runner").mkdir(parents=True)
    monkeypatch.setattr(cli, "ROOT", tmp_path / "xfarm-cli")
    seen = {}

    def call(args, env, cwd):
        seen.update(args=args, path=env["PYTHONPATH"])
        return 0

    monkeypatch.setattr(cli.subprocess, "call", call)
    assert cli.main(["gpu_bench", "--watch"]) == 0
    assert seen["args"][1:] == ["-m", "gpu_runner.cli", "gpu_bench", "--watch"] and seen["path"].endswith("GPU_Runner")


def test_cpu_bench_passes_its_flags_to_gpu_runner(monkeypatch, tmp_path):
    (tmp_path / "GPU_Runner" / "gpu_runner").mkdir(parents=True)
    monkeypatch.setattr(cli, "ROOT", tmp_path / "xfarm-cli")
    seen = {}
    monkeypatch.setattr(cli.subprocess, "call", lambda args, env, cwd: seen.update(args=args) or 0)
    assert cli.main(["cpu_bench", "--watch", "--every", "5"]) == 0
    assert seen["args"][1:] == ["-m", "gpu_runner.cli", "cpu_bench", "--watch", "--every", "5"]


def test_menu_lists_cpu_bench_as_six(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "q")
    cli.main([])
    assert "6. cpu_bench" in capsys.readouterr().out


def test_gpu_bench_without_the_repo_says_how_to_fix_it(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "ROOT", tmp_path / "xfarm-cli")
    assert cli.main(["gpu_bench"]) == 1
    assert "bootstrap.py" in capsys.readouterr().out


def test_farm_passes_its_action_to_envsuite(monkeypatch, tmp_path):
    (tmp_path / "environments" / "envsuite").mkdir(parents=True)
    (tmp_path / "environments" / "envsuite" / "farms.py").write_text("")
    monkeypatch.setattr(cli, "ROOT", tmp_path / "xfarm-cli")
    seen = {}

    def call(args, env, cwd):
        seen.update(args=args)
        return 0

    monkeypatch.setattr(cli.subprocess, "call", call)
    assert cli.main(["farm", "check", "farm_speed"]) == 0
    assert seen["args"][1:] == ["-m", "envsuite", "farm", "check", "farm_speed"]


def test_doctor_rejects_unknown_flags():
    with pytest.raises(SystemExit):
        cli.main(["doctor", "--watch"])


def test_menu_can_quit(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "q")
    assert cli.main([]) == 0


def test_menu_handles_a_closed_input(monkeypatch):
    def closed(_):
        raise EOFError
    monkeypatch.setattr("builtins.input", closed)
    assert cli.main([]) == 0


def test_menu_rejects_a_bad_choice(monkeypatch, capsys):
    answers = iter(["9", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert cli.main([]) == 0
    assert "Choose" in capsys.readouterr().out


def test_a_prompt_with_no_terminal_says_what_it_needs_instead_of_a_traceback(monkeypatch):
    from xfarm_cli.modules import common

    def eof(_):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    with pytest.raises(SystemExit, match="Needs an answer"):
        common.ask("Policy file (final.pt)")

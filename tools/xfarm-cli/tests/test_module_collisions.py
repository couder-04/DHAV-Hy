import json

import pytest

from xfarm_cli.modules import collisions as K, common as C

RESULTS = {"scenarios": {
    "terrain_sweep_flat": {"leg_collision_s": 0.32, "leg_collision_steps": 16, "fell": False,
                           "points": [[{"self_collision_s": 0.2}, {"self_collision_s": 0.12}], [{"self_collision_s": 0.0}]]},
    "turn_at_speed": {"leg_collision_s": 0.0, "leg_collision_steps": 0, "fell": False, "points": [[{"self_collision_s": 0.0}]]}}}


def test_self_collision_is_summed_over_every_command_point():
    s = K.summarise(RESULTS)
    assert s["scenarios"]["terrain_sweep_flat"]["self_s"] == 0.32 and s["self_s"] == 0.32 and s["leg_s"] == 0.32


def test_the_report_names_each_scenario_and_says_it_does_not_block():
    out = K.render(K.summarise(RESULTS))
    assert "terrain_sweep_flat" in out and "total" in out and "does not block" in out and "\\n" not in out


def test_no_contacts_says_so():
    quiet = {"scenarios": {"a": {"leg_collision_s": 0, "points": [[{"self_collision_s": 0}]]}}}
    assert "No part of the robot touched another" in K.render(K.summarise(quiet))


def test_a_collision_never_changes_the_exit_code(tmp_path, monkeypatch, capsys):
    pol = tmp_path / "pol"
    pol.mkdir()
    (pol / "final.pt").write_bytes(b"x")
    (pol / "deploy.yaml").write_text("x: 1\n")
    monkeypatch.setattr(C, "farm_names", lambda root=None: ["farm_base"])
    monkeypatch.setattr(C, "env_names", lambda farm, root=None: ["terrain_sweep_flat", "turn_at_speed"])

    def fake_run(repos, args, root=None, **kw):
        (__import__("pathlib").Path(args[args.index("--out") + 1]) / "results.json").write_text(json.dumps(RESULTS))
        return 0

    monkeypatch.setattr(C, "run_tool", fake_run)
    a = type("A", (), dict(policy=str(pol), farm="farm_base", envs="terrain_sweep_flat,turn_at_speed"))
    assert K.cmd_collisions(a) == 0
    assert "0.320" in capsys.readouterr().out


def test_bad_inputs_stop_with_a_message(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "farm_names", lambda root=None: ["farm_base"])
    monkeypatch.setattr(C, "env_names", lambda farm, root=None: ["a"])
    with pytest.raises(SystemExit, match="final.pt"):
        K.cmd_collisions(type("A", (), dict(policy=str(tmp_path), farm="farm_base", envs="a")))
    (tmp_path / "final.pt").write_bytes(b"x")
    (tmp_path / "deploy.yaml").write_text("x: 1\n")
    with pytest.raises(SystemExit, match="Unknown farm"):
        K.cmd_collisions(type("A", (), dict(policy=str(tmp_path), farm="nope", envs="a")))
    with pytest.raises(SystemExit, match="has no"):
        K.cmd_collisions(type("A", (), dict(policy=str(tmp_path), farm="farm_base", envs="zzz")))


def test_a_simulation_that_does_not_finish_is_not_reported_as_a_verdict(tmp_path, monkeypatch):
    (tmp_path / "final.pt").write_bytes(b"x")
    (tmp_path / "deploy.yaml").write_text("x: 1\n")
    monkeypatch.setattr(C, "farm_names", lambda root=None: ["farm_base"])
    monkeypatch.setattr(C, "env_names", lambda farm, root=None: ["a"])
    monkeypatch.setattr(C, "run_tool", lambda *a, **k: 1)
    with pytest.raises(SystemExit, match="not a verdict"):
        K.cmd_collisions(type("A", (), dict(policy=str(tmp_path), farm="farm_base", envs="a")))


def test_the_flag_names_the_worst_scenario_and_says_nothing_is_blocked():
    flag = K.flag_text(K.summarise(RESULTS))
    assert flag.startswith("FLAG:") and "terrain_sweep_flat" in flag and "Nothing is blocked" in flag


def test_no_contact_gives_no_flag():
    assert K.flag_text(K.summarise({"scenarios": {"a": {"leg_collision_s": 0, "points": [[{"self_collision_s": 0}]]}}})) is None

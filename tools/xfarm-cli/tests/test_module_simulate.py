import json
import socket
import struct
import subprocess
import threading

import pytest
import yaml

from xfarm_cli.modules import common as C, pi_agent as A, pi_client as P, simulate as S

torch = pytest.importorskip("torch")


class Net(torch.nn.Module):
    def __init__(self, value=0.5):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full((x.shape[0], 16), self.value)


def agent_thread(net=None, sticks=(1.0, 0.0, 0.0), history=6):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    box = {}

    def go():
        conn, _ = srv.accept()
        with conn:
            box["stats"] = A.serve(conn, net or Net(), A.FixedSticks(sticks), history, torch)
        srv.close()

    t = threading.Thread(target=go, daemon=True)
    t.start()
    return port, t, box


def connect(port):
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.settimeout(5)
    return s


def test_one_exchange_returns_the_action_sticks_and_a_summary():
    port, t, box = agent_thread()
    with connect(port) as s:
        r = P.RemotePolicy(s, (3.5, 0.5, 1.0))
        action = r.act([0.0] * 360)
        assert action.shape == (16,) and action[0] == 0.5 and r.sticks[0] == 1.0
        summary = r.finish()
    assert summary["steps"] == 1 and summary["bad_output"] == 0


def test_gamepad_commands_replace_the_observations_commands_in_real_units():
    seen = {}

    class Spy(torch.nn.Module):
        def forward(self, x):
            seen["obs"] = x.clone()
            return torch.zeros(x.shape[0], 16)

    port, t, _ = agent_thread(Spy(), sticks=(0.5, -1.0, 0.0), history=2)
    with connect(port) as s:
        r = P.RemotePolicy(s, (4.0, 0.5, 1.0))
        r.act([9.0] * 120)
        r.finish()
    assert seen["obs"][0, :6].tolist() == [0.0, 0.0, 0.0, 2.0, -0.5, 0.0]       # oldest frame first
    assert seen["obs"][0, 6].item() == 9.0                                      # the rest is untouched


def test_a_controlled_delay_applies_each_action_later():
    class Count(torch.nn.Module):
        def forward(self, x):
            return torch.full((x.shape[0], 16), x[0, 180].item())

    port, t, _ = agent_thread(Count())
    with connect(port) as s:
        r = P.RemotePolicy(s, (1, 1, 1), delay_steps=2)
        got = [r.act([float(i)] * 360)[0] for i in (1, 2, 3, 4)]
        r.finish()
    assert got == [0.0, 0.0, 1.0, 2.0]


def test_nan_actions_are_counted_and_fail():
    port, t, _ = agent_thread(Net(float("nan")))
    with connect(port) as s:
        r = P.RemotePolicy(s, (1, 1, 1))
        r.act([0.0] * 360)
        summary = r.finish()
    v = P.verdict(summary, None, 1)
    assert not v["pass"] and "NaN" in v["reasons"][0]


def test_a_pi_too_slow_for_50_hz_fails():
    v = P.verdict({"steps": 100, "over_budget": 50, "worst_ms": 40.0, "bad_output": 0}, None, 100)
    assert not v["pass"] and "budget" in v["reasons"][0]


def test_a_rare_hiccup_passes():
    assert P.verdict({"steps": 1000, "over_budget": 5, "worst_ms": 25.0, "bad_output": 0}, None, 1000)["pass"]


def test_a_short_run_or_a_lost_connection_fails():
    assert not P.verdict({"steps": 5, "over_budget": 0, "worst_ms": 1.0, "bad_output": 0}, None, 100)["pass"]
    assert "lost" in P.verdict(None, "lost the Pi: closed", 100)["reasons"][0]


def test_a_fall_is_reported_but_is_not_a_link_failure():
    v = P.verdict({"steps": 10, "over_budget": 0, "worst_ms": 1.0, "bad_output": 0}, None, 10, falls_seen=2)
    assert v["pass"] and v["falls"] == 2


def test_the_laptop_notices_when_the_pi_goes_away():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def go():
        conn, _ = srv.accept()
        A.recv_message(conn)
        conn.close()

    threading.Thread(target=go, daemon=True).start()
    with connect(srv.getsockname()[1]) as s:
        r = P.RemotePolicy(s, (1, 1, 1))
        with pytest.raises((ConnectionError, OSError)):
            r.act([0.0] * 360)


def test_no_gamepad_is_a_clear_error_on_the_pi():
    pygame = pytest.importorskip("pygame")
    if pygame.joystick.get_init() and pygame.joystick.get_count():
        pytest.skip("a gamepad is plugged in")
    with pytest.raises(RuntimeError, match="no USB gamepad"):
        A.Pad()


def _files(tmp_path):
    pol, dep = tmp_path / "final.pt", tmp_path / "deploy.yaml"
    pol.write_bytes(b"p")
    dep.write_text(yaml.safe_dump({"history_length": 10}))
    return pol, dep


def test_history_comes_from_deploy_yaml(tmp_path):
    assert S.history_of(_files(tmp_path)[1]) == 10
    bad = tmp_path / "x.yaml"
    bad.write_text("a: 1\n")
    with pytest.raises(SystemExit, match="history"):
        S.history_of(bad)


def test_history_is_the_frame_count_in_dark_s_real_file():
    from pathlib import Path
    real = Path(__file__).resolve().parents[2] / "dark" / "submission" / "deploy.yaml"
    if not real.is_file():
        pytest.skip("needs dark next to this repo")
    assert S.history_of(real) * 60 == 600


def test_a_failed_smoke_test_sends_nothing_to_the_pi(tmp_path, monkeypatch):
    pol, dep = _files(tmp_path)
    monkeypatch.setattr(S, "smoke", lambda *a, **k: 1)
    monkeypatch.setattr(C, "farm_names", lambda r=None: ["f"])
    monkeypatch.setattr(C, "env_names", lambda f, r=None: ["e"])
    monkeypatch.setattr(S, "copy_to_pi", lambda *a, **k: pytest.fail("copied"))
    a = type("A", (), dict(policy=str(pol), deploy=None, farm="f", env="e", smoke_only=False, pi="u@h", seconds=1))
    with pytest.raises(SystemExit, match="smoke test failed"):
        S.cmd_run(a)


def test_a_farm_with_no_environments_says_how_to_add_them(tmp_path, monkeypatch):
    pol, _ = _files(tmp_path)
    monkeypatch.setattr(C, "env_names", lambda f, r=None: [])
    a = type("A", (), dict(policy=str(pol), deploy=None, farm="farm_real", env=None, smoke_only=False, pi=None, seconds=1))
    with pytest.raises(SystemExit, match="new-env"):
        S.cmd_run(a)


def test_a_checksum_mismatch_fails(tmp_path):
    pol, dep = _files(tmp_path)

    class Done:
        stdout = f"deadbeef  final.pt\n{S.sha256(dep)}  deploy.yaml\n"

    with pytest.raises(SystemExit, match="final.pt changed"):
        S.copy_to_pi("u@h", pol, dep, run=lambda *a, **k: Done())


def test_matching_checksums_pass(tmp_path, capsys):
    pol, dep = _files(tmp_path)

    class Done:
        stdout = f"{S.sha256(pol)}  final.pt\n{S.sha256(dep)}  deploy.yaml\n"

    S.copy_to_pi("u@h", pol, dep, run=lambda *a, **k: Done())
    assert "checksums match" in capsys.readouterr().out


def test_no_pi_set_says_how(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(SystemExit, match="pi.yaml"):
        S.pi_settings(type("A", (), dict(pi=None)))


def test_the_robot_files_come_from_dark_unless_told_otherwise(tmp_path, monkeypatch):
    monkeypatch.delenv("DHAV_ASSETS_DIR", raising=False)
    assert C.assets_dir(tmp_path / "xfarm-cli").endswith("dark/xterra_loco/mjlab/assets/dhav1w".replace("/", __import__("os").sep))
    monkeypatch.setenv("DHAV_ASSETS_DIR", "/mine")
    assert C.assets_dir(tmp_path / "xfarm-cli") == "/mine"


def test_an_ssh_shortcut_is_turned_into_the_pi_s_address():
    out = type("D", (), {"stdout": "user xterra\nhostname xterra.local\nport 22\n"})
    assert S.host_of("rpi", run=lambda *a, **k: out) == "xterra.local"


def test_without_ssh_the_address_comes_from_user_at_host():
    def broken(*a, **k):
        raise OSError("no ssh")
    assert S.host_of("pi@10.0.0.5", run=broken) == "10.0.0.5"


def test_the_pi_s_own_python_is_used(monkeypatch):
    seen = {}

    class Fake:
        stdout = iter(["READY\n"])

    monkeypatch.setattr(S.subprocess, "Popen", lambda args, **k: seen.setdefault("args", args) and Fake())
    S.start_agent("rpi", "final.pt", 10, python="~/xterra_pi/venv/bin/python")
    assert "~/xterra_pi/venv/bin/python pi_agent.py" in seen["args"][-1]


def test_an_unknown_farm_is_named_not_called_empty(tmp_path, monkeypatch):
    pol, _ = _files(tmp_path)
    monkeypatch.setattr(C, "farm_names", lambda r=None: ["farm_base"])
    a = type("A", (), dict(policy=str(pol), deploy=None, farm="farm_nope", env=None, smoke_only=True, pi=None, seconds=1))
    with pytest.raises(SystemExit, match="Unknown farm farm_nope"):
        S.cmd_run(a)


def test_no_pi_is_reported_before_the_smoke_test_runs(tmp_path, monkeypatch):
    pol, _ = _files(tmp_path)
    monkeypatch.setattr(C, "farm_names", lambda r=None: ["f"])
    monkeypatch.setattr(C, "env_names", lambda f, r=None: ["e"])
    monkeypatch.setattr(S.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(S, "smoke", lambda *a, **k: pytest.fail("the smoke test ran before the Pi was checked"))
    a = type("A", (), dict(policy=str(pol), deploy=None, farm="f", env="e", smoke_only=False, pi=None, seconds=1))
    with pytest.raises(SystemExit, match="No Pi set"):
        S.cmd_run(a)


def test_a_bad_deploy_yaml_is_caught_before_anything_is_copied(tmp_path, monkeypatch):
    pol, dep = _files(tmp_path)
    dep.write_text("x: 1\n")
    monkeypatch.setattr(S, "smoke", lambda *a, **k: pytest.fail("ran"))
    a = type("A", (), dict(policy=str(pol), deploy=str(dep), farm="f", env="e", smoke_only=True, pi=None, seconds=1))
    with pytest.raises(SystemExit, match="history length"):
        S.cmd_run(a)


def test_seconds_and_delay_must_make_sense():
    with pytest.raises(SystemExit):
        S.main(["--seconds", "0"])
    with pytest.raises(SystemExit):
        S.main(["--delay-ms", "-1"])


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_history_size_that_does_not_match_is_refused_with_a_clear_message():
    port, t, box = agent_thread(history=3)       # the policy input is for a history of 6
    with connect(port) as s:
        r = P.RemotePolicy(s, (3.5, 0.5, 1.0))
        with pytest.raises(P.PiRefused, match="history of 3"):
            r.act([0.0] * 360)
    t.join(timeout=5)


def test_the_matching_history_size_still_runs():
    port, t, box = agent_thread(history=6)
    with connect(port) as s:
        r = P.RemotePolicy(s, (3.5, 0.5, 1.0))
        assert r.act([0.0] * 360).shape == (16,)
        r.finish()


def test_the_network_is_warmed_up_before_the_agent_reports_ready():
    calls = []

    class Counting(torch.nn.Module):
        def forward(self, x):
            calls.append(tuple(x.shape))
            return torch.zeros(x.shape[0], 16)

    A.warm_up(Counting(), 10, torch, rounds=4)
    assert calls == [(1, 600)] * 4


def test_a_wrong_sized_network_does_not_stop_the_warm_up():
    class Strict(torch.nn.Module):
        def forward(self, x):
            raise RuntimeError("wrong size")

    A.warm_up(Strict(), 10, torch)      # the proper message comes from the first real observation

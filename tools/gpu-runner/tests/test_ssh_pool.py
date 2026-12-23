"""The SSH pool against a fake `ssh` that behaves like Rudra: logins refused or timed out at random, and each master landing
on a different login node. Real subprocesses, real control-socket markers."""
import json
import os
import subprocess
import sys
import textwrap

import pytest

from gpu_runner import transport
from gpu_runner.transport import BACKOFF_FIRST, BACKOFF_MAX, CONNECT_ATTEMPTS, NotConnected, SSH, connection_failed, port_unreachable

FAKE_SSH = r'''#!__PY__
import json, os, random, subprocess, sys
state = os.environ["FAKE_SSH_STATE"]
args = sys.argv[1:]
def opt(name):
    for i, a in enumerate(args):
        if a == "-o" and args[i + 1].startswith(name + "="):
            return args[i + 1].split("=", 1)[1]
cfg = json.load(open(state + "/cfg.json"))
st_path = state + "/st.json"
st = json.load(open(st_path)) if os.path.exists(st_path) else {"n": 0, "node": 0, "calls": 0}
st["n"] += 1
rng = random.Random(cfg.get("seed", 1) * 100003 + st["n"])
def save(): json.dump(st, open(st_path, "w"))
def fail(msg):
    st["calls"] += 1; save(); sys.stderr.write(msg + "\n"); sys.exit(255)
sock = opt("ControlPath")
def forced(key):
    if cfg.get(key, 0) > 0:
        cfg[key] -= 1; json.dump(cfg, open(state + "/cfg.json", "w")); return True
    return False
if "-O" in args:
    op = args[args.index("-O") + 1]
    if op == "check": sys.exit(0 if sock and os.path.exists(sock) else 255)
    if op == "exit":
        if sock and os.path.exists(sock): os.remove(sock)
        sys.exit(0)
if "ControlMaster=yes" in args:             # open a master
    if cfg.get("silent"):
        fail("ssh: connect to host h port 4422: Connection timed out")
    if forced("login_fail") or rng.random() < cfg.get("login_fail_rate", 0):
        fail(rng.choice(["Permission denied (publickey,password).", "Connection timed out during banner exchange"]))
    st["node"] += 1; save()
    open(sock, "w").write("login%02d" % (st["node"] % cfg.get("nodes", 10) + 1))
    sys.exit(0)
# a command on an open master
if not (sock and os.path.exists(sock)): fail("Connection refused")
if forced("cmd_fail") or rng.random() < cfg.get("cmd_fail_rate", 0):
    os.remove(sock); fail("Connection reset by peer")
cmd = args[-1]; node = open(sock).read()
if cmd == "hostname": print(node); sys.exit(0)
data = sys.stdin.buffer.read()
if cmd == "bash -ls":
    p = subprocess.run(["bash"], input=data, capture_output=True)
else:
    p = subprocess.run(["sh", "-c", cmd], input=data, capture_output=True)
sys.stdout.buffer.write(p.stdout); sys.stderr.buffer.write(p.stderr); sys.exit(p.returncode)
'''
SERVER = {"name": "rudra", "ssh": {"host": "h", "user": "u", "port": 4422, "auth": "key", "identity_file": "~/k"}}


@pytest.fixture
def fake(tmp_path, monkeypatch):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "ssh").write_text(FAKE_SSH.replace("__PY__", sys.executable))
    (bin_ / "ssh").chmod(0o755)
    state = tmp_path / "state"
    state.mkdir()
    home = tmp_path / "home"
    (home / ".xterra").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("FAKE_SSH_STATE", str(state))
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    monkeypatch.setattr("gpu_runner.transport.time.sleep", lambda s: None)

    def configure(**kw):
        (state / "cfg.json").write_text(json.dumps(kw))

    def calls():
        p = state / "st.json"
        return json.loads(p.read_text()) if p.exists() else {}

    configure()
    return type("F", (), {"configure": staticmethod(configure), "calls": staticmethod(calls), "state": state})


@pytest.fixture
def clock(monkeypatch):
    """Move the clock the back-off reads, without touching the real one."""
    now = [1_000_000.0]
    monkeypatch.setattr(transport, "_now", lambda: now[0])

    def advance(seconds):
        now[0] += seconds
    advance.now = lambda: now[0]
    return advance


def test_connection_failures_are_recognised_but_a_failing_command_is_not_one():
    assert connection_failed(255, "Connection reset by peer") and connection_failed(255, "Permission denied (publickey)")
    assert not connection_failed(1, "Permission denied") and not connection_failed(255, "my script exited with 255")


def test_login_keeps_trying_through_refusals_and_timeouts(fake):
    fake.configure(login_fail=3)
    t = SSH(SERVER)
    t.connect()
    assert t.alive() and [ok for _, ok, _ in t.log].count(False) == 3


def test_login_gives_up_after_the_set_number_of_tries_and_says_why(fake):
    fake.configure(login_fail=100)
    with pytest.raises(NotConnected, match=rf"after {CONNECT_ATTEMPTS} tries.*(Permission denied|banner)"):
        SSH(SERVER).connect()


def test_the_pool_holds_masters_on_different_login_nodes(fake):
    t = SSH(SERVER)
    t.connect()
    assert t._check(t.sockets[0]) and t._check(t.sockets[1])
    assert len(set(t.nodes.values())) == 2


def test_a_connection_dropped_mid_command_moves_to_the_next_master_and_the_command_still_succeeds(fake):
    t = SSH(SERVER)
    t.connect()
    fake.configure(cmd_fail=1)
    rc, out, _ = t.sh("echo from-the-other-master")
    assert rc == 0 and out.strip() == "from-the-other-master"
    log = [ok for _, ok, _ in t.log]
    assert False in log and log[-1] is True


def test_a_lost_master_is_opened_again_later(fake):
    t = SSH(SERVER)
    t.connect()
    fake.configure(cmd_fail=1)
    t.sh("echo x")
    t._topped = 0
    t.sh("echo y")
    assert t._check(t.sockets[0]) and t._check(t.sockets[1])


def test_every_master_gone_still_recovers_by_logging_in_again(fake):
    t = SSH(SERVER)
    t.connect()
    for s in t.sockets:
        os.remove(s)
    t._checked.clear()
    rc, out, _ = t.sh("echo back")
    assert rc == 0 and out.strip() == "back"


def test_a_network_outage_is_survived_once_it_ends(fake, clock):
    t = SSH(SERVER)
    t.connect()
    for s in t.sockets:
        os.remove(s)
    t._checked.clear()
    fake.configure(login_fail=CONNECT_ATTEMPTS)           # every try of the first call fails: the outage
    with pytest.raises(NotConnected):
        t.sh("echo during")
    clock(BACKOFF_MAX * 2)                                # the wait after the failed round is over
    rc, out, _ = t.sh("echo after")                       # the next call, with the network back
    assert rc == 0 and out.strip() == "after"


def test_a_script_that_must_not_run_twice_is_not_repeated(fake):
    t = SSH(SERVER)
    t.connect()
    fake.configure(cmd_fail=1)
    before = fake.calls().get("calls", 0)
    rc, out, err = t.sh("echo once", retry=False)
    assert rc == 255 and "reset" in err.lower()           # reported to the caller, who decides (and checks) what to do


def test_100_status_queries_in_a_row_all_succeed_with_bad_logins_and_drops(fake):
    """About 6 logins in 10 are refused or time out, and 4 % of commands lose their connection."""
    fake.configure(seed=7, login_fail_rate=0.6, cmd_fail_rate=0.04)
    t = SSH(SERVER)
    t.connect()
    results = [t.sh("echo status-ok") for _ in range(100)]
    assert all(rc == 0 and out.strip() == "status-ok" for rc, out, _ in results)
    info = t.health_info()
    assert info["failing_streak"] == 0 and info["last_ok"] is not None


# ---- back-off: a login service that stops answering must not be hammered -----------------------------------------------

def test_a_silent_port_is_recognised_but_a_flaky_login_node_is_not():
    assert port_unreachable("ssh: connect to host paramrudra.iuac.res.in port 4422: Connection timed out")
    assert port_unreachable("ssh: connect to host x port 22: No route to host")
    assert not port_unreachable("Connection timed out during banner exchange")
    assert not port_unreachable("Permission denied (publickey,password).") and not port_unreachable("Connection closed by remote host")


def test_a_silent_port_gets_two_tries_not_six(fake, clock):
    fake.configure(silent=True)
    with pytest.raises(NotConnected, match=r"after 2 tries.*next try in \d+ s"):
        SSH(SERVER).connect()
    assert fake.calls()["calls"] == 2


def test_banner_timeouts_and_refusals_still_get_every_try(fake, clock):
    fake.configure(login_fail=100)
    with pytest.raises(NotConnected, match=f"after {CONNECT_ATTEMPTS} tries"):
        SSH(SERVER).connect()


def test_after_a_failed_round_nothing_is_tried_until_the_wait_is_over(fake, clock):
    fake.configure(silent=True)
    t = SSH(SERVER)
    with pytest.raises(NotConnected):
        t.sh("echo 1")
    used = fake.calls()["n"]
    for _ in range(5):                                    # five more status checks while it is cooling down
        with pytest.raises(NotConnected, match="not trying to log in again for"):
            t.sh("echo 1")
    assert fake.calls()["n"] == used                      # not one more ssh was started
    assert 0 < t.health_info()["retry_in"] <= BACKOFF_FIRST * 1.2


def test_the_wait_doubles_each_failed_round_up_to_the_limit_and_clears_on_success(fake, clock):
    fake.configure(silent=True)
    t = SSH(SERVER)
    waits = []
    for _ in range(9):
        with pytest.raises(NotConnected):
            t.connect()                                   # connect() itself always tries
        waits.append(t.cooling())
        clock(t.cooling() + 1)
    assert all(a * 0.8 <= b / 2 * 1.0001 * 1.5 for a, b in zip(waits, waits[1:]) if b < BACKOFF_MAX * 0.8)     # roughly doubling
    assert waits[0] <= BACKOFF_FIRST * 1.2 and max(waits) <= BACKOFF_MAX * 1.2 and waits[-1] >= BACKOFF_MAX * 0.8
    fake.configure()                                      # the port answers again
    t.connect()
    assert t.cooling() == 0 and t.alive() and t._fails == 0


def test_a_person_running_connect_is_not_made_to_wait(fake, clock):
    fake.configure(silent=True)
    t = SSH(SERVER)
    with pytest.raises(NotConnected):
        t.connect()
    fake.configure()
    t.connect()                                           # no clock moved: the wait does not apply to an explicit connect
    assert t.alive()


def test_a_working_master_is_used_even_while_cooling_down(fake, clock):
    t = SSH(SERVER)
    t.connect()
    t._fails, t._retry_at = 3, clock.now() + 600           # a spare failed to open earlier
    rc, out, _ = t.sh("echo fine")
    assert rc == 0 and out.strip() == "fine"


def test_a_spare_connection_that_cannot_open_is_tried_less_and_less_often(fake, clock):
    t = SSH(SERVER)
    t.connect()
    os.remove(t.sockets[1])
    t._checked.clear()
    fake.configure(silent=True)
    gaps = []
    for _ in range(4):
        t._top_up(force=True)
        gaps.append(t._top_gap)
    assert gaps == sorted(gaps) and gaps[-1] > gaps[0] and max(gaps) <= BACKOFF_MAX
    fake.configure()
    t._top_up(force=True)
    assert t._top_gap == 60.0

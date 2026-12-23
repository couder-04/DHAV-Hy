"""The bridge runs on the A100, so that server is reached without SSH. Also: bridge restarts and rejected pushes."""
import os
import shutil
import signal
import subprocess
import time

import pytest
import yaml

from gpu_runner import jobs as J, runner as R, service as V, slots as S
from gpu_runner.bridge import Bridge
from gpu_runner.transport import Local, NotConnected, SSH, make_transport

A100 = {"name": "a100", "kind": "direct", "root": "IITM15/xterra", "speed": 1.0, "margin_gib": 3.0, "min_disk_gib": 50,
        "ssh": {"local": True}}
RUDRA = {"name": "rudra", "kind": "slurm", "root": "IITM15/xterra", "partition": "gpu", "vram_gib": 80, "speed": 1.0,
         "margin_gib": 2.0, "min_disk_gib": 50, "ssh": {"alias": "rudra", "auth": "agent"}}
CARD = {"goal": "g", "submitter": "w", "code": "code", "command": "true", "est_hours": 0.1, "est_vram_gib": 1}


def _home(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    return home


def test_the_right_transport_is_chosen():
    assert isinstance(make_transport(A100), Local)
    assert isinstance(make_transport(RUDRA), SSH)


def test_local_runs_scripts_from_the_home_folder_like_ssh_does(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path)
    t = Local(A100)
    assert t.alive()
    rc, out, _ = t.sh("pwd; echo hi")
    assert rc == 0 and out.split() == [str(home.resolve()), "hi"] or out.split() == [str(home), "hi"]


def test_local_reports_a_failing_script(monkeypatch, tmp_path):
    _home(monkeypatch, tmp_path)
    assert Local(A100).sh("exit 3")[0] == 3


def test_local_writes_copies_and_skips_what_ssh_skips(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path)
    t = Local(A100)
    (home / "a").mkdir()
    t.put("a/run.sh", b"x")
    assert (home / "a/run.sh").read_bytes() == b"x" and not (home / "a/run.sh.part").exists()
    src = tmp_path / "src"
    (src / ".git").mkdir(parents=True)
    (src / "run.py").write_text("y")
    t.upload(src, "a/code")
    assert (home / "a/code/run.py").exists() and not (home / "a/code/.git").exists()
    (home / "a/code/big.bin").write_bytes(b"0" * 51_000_000)
    t.download("a", tmp_path / "back")
    assert (tmp_path / "back/run.sh").exists() and not (tmp_path / "back/code").exists()


def test_download_leaves_out_files_over_50_mb(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path)
    (home / "a").mkdir()
    (home / "a/big.bin").write_bytes(b"0" * 53_000_000)     # just over 50 MiB
    (home / "a/small.txt").write_text("ok")
    Local(A100).download("a", tmp_path / "back")
    assert (tmp_path / "back/small.txt").exists() and not (tmp_path / "back/big.bin").exists()


class FakeServer:
    def __init__(self, gpu_out="0, A100, 40960, 30000, 0\n"):
        self.gpu_out, self.launches, self.polls = gpu_out, 0, 0

    def sh(self, script, timeout=120):
        if script.startswith("nvidia-smi"):
            return 0, self.gpu_out, ""
        if "df -BG" in script:
            return 0, "500G\n", ""
        if "flock" in script:
            self.launches += 1
            return 0, "4242\n", ""
        if "result.json" in script:
            self.polls += 1
            return 0, "", ""
        return 0, "", ""

    def put(self, path, data):
        pass

    def upload(self, local, remote):
        pass

    def download(self, remote, local, excludes=None, max_size=None):
        pass


class DownServer:
    def sh(self, script, timeout=120):
        raise NotConnected("rudra: not connected")


def _repo(tmp_path):
    (tmp_path / "jobs").mkdir()
    (tmp_path / "control").mkdir()
    (tmp_path / "code").mkdir()
    (tmp_path / "jobs" / "one.yaml").write_text(yaml.safe_dump(CARD))
    return tmp_path


def test_a_restarted_bridge_follows_running_jobs_and_starts_no_duplicates(tmp_path):
    repo = _repo(tmp_path)
    server = FakeServer()
    first = V.Service(servers={"a100": A100}, ledger=J.Ledger(tmp_path / "j.json"), transports={"a100": server}, repo=repo)
    Bridge(first, use_git=False).step()
    assert server.launches == 1 and len(first.ledger.jobs) == 1
    again = V.Service(servers={"a100": A100}, ledger=J.Ledger(tmp_path / "j.json"), transports={"a100": server}, repo=repo)
    Bridge(again, use_git=False).step()
    assert server.launches == 1 and len(again.ledger.jobs) == 1 and server.polls >= 1
    assert again.ledger.jobs["xterra_1001"]["state"] == "running"


def test_one_unreachable_server_does_not_stop_the_others(tmp_path):
    repo = _repo(tmp_path)
    srv_rudra = {**RUDRA}
    server = FakeServer()
    svc = V.Service(servers={"rudra": srv_rudra, "a100": A100}, ledger=J.Ledger(tmp_path / "j.json"),
                    transports={"rudra": DownServer(), "a100": server}, repo=repo)
    Bridge(svc, use_git=False).step()
    job = svc.ledger.jobs["xterra_1001"]
    assert job["state"] == "running" and job["server"] == "a100"
    assert "unreachable" in (repo / "BOARD.md").read_text()


def test_a_job_on_a_server_that_went_down_stays_running_and_says_so(tmp_path):
    repo = _repo(tmp_path)
    (repo / "jobs" / "one.yaml").unlink()
    svc = V.Service(servers={"rudra": RUDRA}, ledger=J.Ledger(tmp_path / "j.json"), transports={"rudra": DownServer()}, repo=repo)
    job = svc.ledger.add(CARD)
    svc.ledger.set(job, state="running", server="rudra", slot="n1", slurm_id="5")
    Bridge(svc, use_git=False).step()
    assert job["state"] == "running" and "cannot reach rudra" in job["note"]


def _git(path, *args):
    return subprocess.run(["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def test_results_reach_github_even_if_a_teammate_pushed_first(tmp_path):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    bridge_clone, teammate = tmp_path / "bridge", tmp_path / "teammate"
    subprocess.run(["git", "clone", "-q", str(remote), str(bridge_clone)], check=True, capture_output=True)
    _git(bridge_clone, "checkout", "-q", "-b", "main")
    _git(bridge_clone, "config", "user.name", "bridge")
    _git(bridge_clone, "config", "user.email", "bridge@example.com")
    (bridge_clone / "jobs").mkdir()
    (bridge_clone / "control").mkdir()
    (bridge_clone / "results").mkdir()
    (bridge_clone / "jobs" / "README.md").write_text("x")
    (bridge_clone / "control" / ".gitkeep").write_text("")
    (bridge_clone / "results" / ".gitkeep").write_text("")
    _git(bridge_clone, "add", ".")
    _git(bridge_clone, "commit", "-q", "-m", "start")
    _git(bridge_clone, "push", "-q", "-u", "origin", "main")
    subprocess.run(["git", "clone", "-q", "-b", "main", str(remote), str(teammate)], check=True, capture_output=True)

    svc = V.Service(servers={"a100": A100}, ledger=J.Ledger(tmp_path / "j.json"), transports={"a100": FakeServer()}, repo=bridge_clone)
    bridge = Bridge(svc, use_git=True)
    (bridge_clone / "results" / "r.txt").write_text("result")

    # A teammate's push lands after the bridge's pull, so the bridge's first push is rejected.
    (teammate / "jobs" / "new.yaml").write_text("x: 1\n")
    _git(teammate, "add", ".")
    _git(teammate, "commit", "-q", "-m", "job")
    _git(teammate, "push", "-q")
    bridge.publish()

    _git(teammate, "pull", "-q", "--rebase")
    assert (teammate / "results" / "r.txt").read_text() == "result" and (teammate / "jobs" / "new.yaml").exists()


needs_linux_tools = pytest.mark.skipif(not (shutil.which("flock") and shutil.which("setsid")), reason="needs flock and setsid")


@needs_linux_tools
def test_launch_returns_at_once_frees_the_lock_and_records_the_job_itself(monkeypatch, tmp_path):
    home = _home(monkeypatch, tmp_path)
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "nvidia-smi").write_text("#!/bin/sh\necho 30000\n")
    (tools / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    srv, t = dict(A100), Local(A100)
    slot = S.Slot("a100", "0", "A100", 40, 30)
    procs = []
    for job_id in ("xterra_1", "xterra_2"):
        ws = home / "IITM15/xterra" / job_id
        ws.mkdir(parents=True)
        (ws / "run.sh").write_text("sleep 20\n")
        began = time.time()
        got = R.launch({"id": job_id, "card": CARD}, srv, t, slot, 1.0)
        assert got["state"] == "running" and time.time() - began < 5    # the second proves the lock was freed
        procs.append(int(got["pid"]))
    for pid in procs:
        assert os.getsid(pid) == pid                                    # the job leads its session, so cancel reaches it
        assert "sleep" in subprocess.run(["pgrep", "-s", str(pid), "-a"], capture_output=True, text=True).stdout
        os.killpg(pid, signal.SIGTERM)


def test_a_failed_connection_after_the_job_started_is_not_a_failed_job(tmp_path):
    (tmp_path / "code").mkdir()
    server = FakeServer()
    inner = server.sh

    def sh(script, timeout=120):
        if "flock" in script:
            return 255, "", "timed out"
        if "kill -0" in script:
            return 0, "777\n", ""
        return inner(script, timeout)

    server.sh = sh
    svc = V.Service(servers={"a100": A100}, ledger=J.Ledger(tmp_path / "j.json"), transports={"a100": server}, repo=tmp_path)
    job = svc.ledger.add(CARD)
    assert svc.start(job) and job["state"] == "running" and job["pid"] == "777" and job["server"] == "a100"


def test_auto_job_is_told_its_bot_count(tmp_path):
    (tmp_path / "code").mkdir()
    server = FakeServer(gpu_out="0, A100, 40960, 13824, 0\n")
    written = {}
    server.put = lambda path, data: written.update({path: data.decode()})
    svc = V.Service(servers={"a100": A100}, ledger=J.Ledger(tmp_path / "j.json"), transports={"a100": server}, repo=tmp_path)
    job = svc.ledger.add({**{k: v for k, v in CARD.items() if k != "est_vram_gib"}, "bots": "auto"})
    assert svc.start(job) and job["bots"] == 4096
    assert "export XTERRA_BOTS=4096" in written[f"IITM15/xterra/{job['id']}/run.sh"]


def test_memory_sampling_finds_a_job_s_child_processes(tmp_path):
    """The real shell pipeline from run.sh, on the fake nvidia-smi output of two of this job's processes."""
    text = R.render_run({"id": "x", "card": {"command": "true"}}, {"root": "r", "name": "a"})
    line = next(x for x in text.splitlines() if "query-compute-apps" in x)
    pipeline = line[line.index("| awk"):].rstrip(")").rstrip()
    out = subprocess.run(["bash", "-c", f"kids='11\n22\n33'; printf '11, 100\n22, 200\n99, 400\n' {pipeline}"],
                         capture_output=True, text=True)
    assert out.stdout.strip() == "300", out


def test_the_bridge_still_hides_its_own_account_on_the_a100():
    from gpu_runner.deploy import bridge_servers
    got = bridge_servers({"a100": {"name": "a100", "ssh": {"user": "someone", "host": "10.0.0.9"}}}, "/home/x", {})["servers"]["a100"]
    assert got["ssh"] == {"local": True} and got["private_words"] == ["10.0.0.9", "someone"]
    svc = V.Service(servers={"a100": {"name": "a100", **got}}, ledger=object())
    svc.names = []
    assert svc.redact("/DATA/someone/run on 10.0.0.9") == "~/run on <a100>"


def test_slots_still_work_through_a_fake_transport():
    assert S.discover(A100, FakeServer())[0].free_gib == 29.3


def test_private_names_are_redacted_as_whole_names_only(tmp_path):
    svc = V.Service(servers={}, ledger=J.Ledger(tmp_path / "j.json"), transports={}, repo=tmp_path)
    svc.names = ["Max", "Some Institute"]
    text = svc.redact("run max_ppo by MAX at some institute, Maxim it, climax")
    assert text == "run <redacted>_ppo by <redacted> at <redacted>, Maxim it, climax"


def test_bridge_settings_use_local_and_the_bridge_key():
    from gpu_runner.deploy import authorized_line, bridge_servers
    servers = {"a100": {"name": "a100", "kind": "direct", "ssh": {"host": "h", "user": "u", "auth": "password"}},
               "h100": {"name": "h100", "kind": "slurm", "ssh": {"host": "h2", "user": "u2", "auth": "password", "password_file": "/Users/x/h.pw"}},
               "rudra": {"name": "rudra", "kind": "slurm", "ssh": {"alias": "rudra", "auth": "agent"}}}
    got = bridge_servers(servers, "/home/u", {"host": "r", "port": 4422, "user": "me"})["servers"]
    assert got["a100"]["ssh"] == {"local": True}
    assert got["h100"]["ssh"]["password_file"] == "~/.xterra/h100.pw"
    assert got["rudra"]["ssh"]["auth"] == "key" and got["rudra"]["ssh"]["port"] == 4422 and "name" not in got["rudra"]
    assert authorized_line("ssh-ed25519 AAA", "1.2.3.4").startswith('from="1.2.3.4",')


def test_key_login_needs_no_person():
    t = SSH({"name": "rudra", "ssh": {"host": "r", "user": "me", "port": 4422, "auth": "key", "identity_file": "~/k"}})
    args = t._base()
    assert "-p" in args and "4422" in args and "-i" in args and "IdentitiesOnly=yes" in args
    assert "BatchMode=yes" in args      # a captcha or any other prompt must fail, not hang the bridge


def test_a_login_that_hangs_counts_as_not_connected(monkeypatch):
    t = SSH({"name": "rudra", "ssh": {"host": "r", "user": "me", "auth": "key", "identity_file": "~/k"}})
    monkeypatch.setattr(t, "alive", lambda: False)

    tries = []

    def hang(*a, **k):
        assert k["stdin"] == subprocess.DEVNULL
        tries.append(1)
        raise subprocess.TimeoutExpired("ssh", 180)

    monkeypatch.setattr(subprocess, "run", hang)
    monkeypatch.setattr("gpu_runner.transport.time.sleep", lambda s: None)
    monkeypatch.setattr(t, "_check", lambda sock, fresh=False: False)
    with pytest.raises(NotConnected, match="timed out"):
        t.connect()
    assert len(tries) == 6      # each try may land on another login node, so it tries again before giving up


def test_a_job_refused_for_low_disk_says_so(tmp_path):
    (tmp_path / "code").mkdir()
    server = FakeServer()
    inner = server.sh
    server.sh = lambda s, timeout=120: (0, "30G\n", "") if "df -BG" in s else inner(s, timeout)
    svc = V.Service(servers={"a100": A100}, ledger=J.Ledger(tmp_path / "j.json"), transports={"a100": server}, repo=tmp_path)
    job = svc.ledger.add(CARD)
    assert not svc.start(job) and "30 GiB" in job["note"] and server.launches == 0

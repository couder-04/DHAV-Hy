from pathlib import Path
"""CPU jobs for reference scoring, jobs that follow another job, and Drive upload."""
import yaml

from gpu_runner import drive, jobs as J, plan as P, runner as R, service as V, slots as S
from gpu_runner.bridge import Bridge

A100 = {"name": "a100", "kind": "direct", "root": "IITM15/xterra", "speed": 1.0, "margin_gib": 3.0, "min_disk_gib": 50, "ssh": {"local": True}}
RUDRA = {"name": "rudra", "kind": "slurm", "root": "IITM15/xterra", "partition": "gpu", "cpu_partition": "cpu", "vram_gib": 80, "speed": 1.0,
         "margin_gib": 2.0, "min_disk_gib": 50, "max_hours": 96, "mem": "0", "ssh": {"alias": "rudra"}}
CPU = {"goal": "g", "submitter": "w", "code": "code", "command": "true", "est_hours": 0.1, "gpus": 0, "cpus": 8}
GPU = {"goal": "g", "submitter": "w", "code": "code", "command": "true", "est_hours": 0.1, "est_vram_gib": 1}


class Server:
    def __init__(self, load="4.0"):
        self.load, self.scripts = load, []

    def sh(self, script, timeout=120):
        self.scripts.append(script)
        if "nproc" in script:
            return 0, f"16\n{self.load}\n", ""
        if script.startswith("nvidia-smi"):
            return 0, "0, A100, 40960, 30000, 0\n", ""
        if "df -BG" in script:
            return 0, "500G\n", ""
        if "setsid" in script:
            return 0, "99\n", ""
        return 0, "", ""

    def put(self, path, data):
        pass

    def upload(self, local, remote):
        pass

    def download(self, remote, local, excludes=None, max_size=None):
        pass


def svc(tmp_path, server, servers=None):
    (tmp_path / "code").mkdir(exist_ok=True)
    return V.Service(servers=servers or {"a100": A100}, ledger=J.Ledger(tmp_path / "j.json"), transports={"a100": server}, repo=tmp_path)


def test_a_cpu_card_needs_no_memory_figure(tmp_path):
    (tmp_path / "code").mkdir()
    assert J.check_card(CPU, tmp_path) == []


def test_free_cores_come_from_the_load():
    assert S.discover_cpu(A100, Server("4.5"))[0].units == 12


def test_a_cpu_job_starts_without_touching_gpu_locks(tmp_path):
    server = Server()
    s = svc(tmp_path, server)
    job = s.ledger.add(CPU)
    assert s.start(job) and job["slot"] == "cpu" and job["pid"] == "99"
    assert not any("flock" in x for x in server.scripts)


def test_a_cpu_job_waits_when_cores_are_busy(tmp_path):
    s = svc(tmp_path, Server(load="15.0"))
    job = s.ledger.add(CPU)
    assert not s.start(job) and job["state"] == "queued" and "CPU cores" in job["note"]


def test_a_cpu_slurm_job_uses_the_cpu_partition_and_no_gpu():
    text = R.render_sbatch({"id": "xterra_1", "card": CPU}, RUDRA, S.Slot("rudra", "cpu", "CPU", 0, 0, 40))
    assert "--partition=cpu" in text and "--cpus-per-task=8" in text and "gres" not in text and "nodelist" not in text


def test_kaggle_is_not_offered_for_cpu_jobs():
    table = P.rows(CPU, {"a100": S.discover_cpu(A100, Server())}, {"a100": A100, "kaggle": {"name": "kaggle", "kind": "estimate", "speed": 0.2}}, None)
    assert [r.server for r in table] == ["a100"]


def test_a_job_waits_for_the_one_it_follows_then_runs(tmp_path):
    s = svc(tmp_path, Server())
    first = s.ledger.add(GPU, source="jobs/screen.yaml")
    second = s.ledger.add({**CPU, "after": "jobs/screen.yaml"}, source="jobs/score.yaml")
    assert not s.start(second) and second["state"] == "queued" and first["id"] in second["note"]
    s.ledger.set(first, state="done")
    assert s.start(second) and second["state"] == "running"


def test_a_job_can_follow_one_started_directly(tmp_path):
    s = svc(tmp_path, Server())
    first = s.ledger.add(GPU, source="run:jobs/screen.yaml")
    s.ledger.set(first, state="done")
    second = s.ledger.add({**CPU, "after": "jobs/screen.yaml"}, source="run:jobs/score.yaml")
    assert s.start(second)


def test_a_job_is_refused_if_the_one_it_follows_failed(tmp_path):
    s = svc(tmp_path, Server())
    first = s.ledger.add(GPU, source="jobs/screen.yaml")
    second = s.ledger.add({**CPU, "after": "jobs/screen.yaml"}, source="jobs/score.yaml")
    s.ledger.set(first, state="failed")
    assert not s.start(second) and second["state"] == "refused" and "failed" in second["note"]


def test_bridge_runs_a_chain_in_order(tmp_path):
    (tmp_path / "jobs").mkdir()
    (tmp_path / "control").mkdir()
    (tmp_path / "jobs" / "a_screen.yaml").write_text(yaml.safe_dump(GPU))
    (tmp_path / "jobs" / "b_score.yaml").write_text(yaml.safe_dump({**CPU, "after": "jobs/a_screen.yaml"}))
    server = Server()
    s = svc(tmp_path, server)
    Bridge(s, use_git=False).step()
    assert s.ledger.jobs["xterra_1001"]["state"] == "running" and s.ledger.jobs["xterra_1002"]["state"] == "queued"


def test_without_drive_set_up_a_job_still_finishes(tmp_path, monkeypatch):
    monkeypatch.setenv("XTERRA_HOME", str(tmp_path))
    s = svc(tmp_path, Server())
    job = s.ledger.add(CPU)
    s.ledger.set(job, server="a100")
    assert drive.upload_job(s, job, A100) is False and job["drive"] == "not connected"


def test_drive_upload_goes_to_the_team_folder_and_a_failure_is_only_noted(tmp_path, monkeypatch):
    monkeypatch.setenv("XTERRA_HOME", str(tmp_path))
    monkeypatch.setattr(drive.shutil, "which", lambda name: "/bin/rclone")
    (tmp_path / "rclone.conf").write_text("x")
    s = svc(tmp_path, Server())
    job = s.ledger.add(CPU)
    s.ledger.set(job, server="a100")
    calls = []

    class Done:
        returncode = 0
        stderr = ""

    def run(args, **kw):
        calls.append(args)
        return Done()

    assert drive.upload_job(s, job, A100, run=run) and job["drive"] == "uploaded"
    assert drive.FOLDER_ID in calls[0] and f"xterra-drive:{job['id']}" in calls[0]
    Done.returncode, Done.stderr = 1, "quota"
    assert not drive.upload_job(s, job, A100, run=run) and "failed" in job["drive"]


def test_nothing_private_reaches_drive_even_in_a_big_log(tmp_path, monkeypatch):
    from gpu_runner import config, drive, service as V
    monkeypatch.setattr(config, "home", lambda: tmp_path)
    (tmp_path / "rclone.conf").write_text("x")
    monkeypatch.setattr(drive.shutil, "which", lambda n: "/x/rclone")
    srv = {"name": "a100", "root": "r", "ssh": {"user": "someone"}}

    class T:
        def download(self, ws, dest, excludes=(), max_size=None):
            (Path(dest) / "train.log").write_text("/DATA/someone/run\n" * 300_000)
            (Path(dest) / "final.pt").write_bytes(b"someone")

    seen = {}

    def run(args, **kw):
        folder = Path(args[2])
        seen["log"], seen["pt"] = (folder / "train.log").read_text(), (folder / "final.pt").read_bytes()
        return type("D", (), {"returncode": 0, "stderr": ""})

    job = {"id": "xterra_1", "server": "a100", "card": {}}
    svc = V.Service(servers={"a100": srv}, ledger=type("L", (), {"set": lambda self, j, **k: j.update(k)})(), transports={"a100": T()})
    svc.names = []
    assert drive.upload_job(svc, job, srv, run=run)
    assert "someone" not in seen["log"] and seen["pt"] == b"someone"    # a checkpoint's bytes are left alone

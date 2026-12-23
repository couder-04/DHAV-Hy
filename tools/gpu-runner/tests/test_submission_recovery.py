"""Lost connections must never lose a job or submit it twice. Fake sbatch/squeue/sacct keep real state and run in real bash;
the transport can drop the connection before a command runs, or after it ran but before the answer came back."""
import json
import os
import shutil
from pathlib import Path

import pytest

from gpu_runner import jobs as J, runner as R, service as V, slots as S
from gpu_runner.transport import Local, NotConnected

SBATCH = r"""#!/bin/sh
D="$HOME/.fakeslurm"; mkdir -p "$D"; echo "sbatch $*" >> "$D/calls.log"
[ -f "$D/sbatch_fail" ] && { echo "sbatch: error: QOSMaxSubmitJobPerUserLimit" >&2; exit 1; }
f="$2"; comment=$(grep -o -- '--comment=[^ ]*' "$f" | head -1 | cut -d= -f2); name=$(grep -o -- '--job-name=[^ ]*' "$f" | head -1 | cut -d= -f2)
n=$(( $(cat "$D/next" 2>/dev/null || echo 1000) + 1 )); echo $n > "$D/next"
echo "$n|$name|$comment|PENDING" >> "$D/jobs"; echo $n
"""
SQUEUE = r"""#!/bin/sh
D="$HOME/.fakeslurm"; [ -f "$D/squeue_fail" ] && { echo "squeue: error: Unable to contact slurm controller" >&2; exit 1; }
[ -f "$D/jobs" ] && awk -F'|' '{print $1"|"$3}' "$D/jobs"; exit 0
"""
SACCT = r"""#!/bin/sh
D="$HOME/.fakeslurm"; [ -f "$D/sacct_fail" ] && { echo "sacct: error: slurm accounting down" >&2; exit 1; }
[ -f "$D/jobs" ] && awk -F'|' '{print $1"|"$3}' "$D/jobs"; exit 0
"""
RUDRA = {"name": "rudra", "kind": "slurm", "root": "r", "partition": "gpu", "vram_gib": 80, "speed": 1.0, "margin_gib": 2.0,
         "min_disk_gib": 0.001, "max_hours": 96, "ssh": {"local": True}}
CARD = {"goal": "g", "submitter": "w", "code": "code", "command": "true", "est_hours": 0.1, "est_vram_gib": 1, "bots": 8, "gpus": 1}


class Flaky(Local):
    """Local, with scripted faults. A rule is (text the script contains, "before" | "after", times)."""

    def __init__(self, server):
        super().__init__(server)
        self.rules = []

    def sh(self, script, timeout=120, retry=True):
        for rule in self.rules:
            if rule[0] in script and rule[2] > 0:
                rule[2] -= 1
                if rule[1] == "before":
                    raise NotConnected("connection lost before the command ran")
                super().sh(script, timeout, retry)
                raise RuntimeError("connection lost after the command ran")
        return super().sh(script, timeout, retry)


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "r").mkdir(parents=True)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, text in (("sbatch", SBATCH), ("squeue", SQUEUE), ("sacct", SACCT)):
        (bin_ / name).write_text(text)
        (bin_ / name).chmod(0o755)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USER", "tester")
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    repo = tmp_path / "repo"
    (repo / "code").mkdir(parents=True)
    (repo / "code" / "x.py").write_text("print(1)\n")
    return type("E", (), {"home": home, "repo": repo, "tmp": tmp_path, "slurm": home / ".fakeslurm"})


def service(env, transport=None, ledger=None):
    t = transport or Flaky(RUDRA)
    svc = V.Service(servers={"rudra": RUDRA}, ledger=ledger or J.Ledger(env.tmp / "jobs.json"), transports={"rudra": t}, repo=env.repo)
    return svc, t


SCAN = {"rudra": [S.Slot("rudra", "rpgpu014", "A100", 80.0, 80.0, 2, idle=True)]}


def submissions(env):
    log = env.slurm / "calls.log"
    return len([l for l in log.read_text().splitlines() if l.startswith("sbatch")]) if log.exists() else 0


def slurm_jobs(env):
    f = env.slurm / "jobs"
    return f.read_text().splitlines() if f.exists() else []


def test_a_clean_submission_makes_one_slurm_job_tagged_with_its_token(env):
    svc, _ = service(env)
    job = svc.ledger.add(CARD)
    assert svc.start(job, SCAN) is True
    assert job["state"] == "running" and job["slurm_id"] == "1001"
    assert len(slurm_jobs(env)) == 1 and job["submit_token"] in slurm_jobs(env)[0]


def test_the_answer_is_lost_after_sbatch_ran_and_no_second_job_is_made(env):
    svc, t = service(env)
    t.rules = [["sbatch --parsable", "after", 1]]
    job = svc.ledger.add(CARD)
    assert svc.start(job, SCAN) is True              # the job was found in SLURM by its token
    assert job["state"] == "running" and job["slurm_id"] == "1001"
    assert len(slurm_jobs(env)) == 1


def test_the_connection_stays_down_so_the_job_waits_as_submitting_and_is_not_resubmitted(env):
    svc, t = service(env)
    t.rules = [["sbatch --parsable", "after", 1], ["FOUND:", "before", 3]]
    job = svc.ledger.add(CARD)
    assert svc.start(job, SCAN) is False
    assert job["state"] == "submitting" and "not sure" in job["note"]
    for _ in range(2):                               # the next cycles cannot check either, and must not try again
        assert svc.start(job, SCAN) is False
    assert job["state"] == "submitting" and submissions(env) == 1
    assert svc.start(job, SCAN) is True              # the connection is back: the job is found, not made again
    assert job["state"] == "running" and job["slurm_id"] == "1001" and submissions(env) == 1 and len(slurm_jobs(env)) == 1


def test_a_connection_that_failed_before_sbatch_ran_is_submitted_exactly_once_later(env):
    svc, t = service(env)
    t.rules = [["sbatch --parsable", "before", 1], ["FOUND:", "before", 1]]
    job = svc.ledger.add(CARD)
    assert svc.start(job, SCAN) is False and job["state"] == "submitting" and submissions(env) == 0
    assert svc.start(job, SCAN) is True              # next cycle: SLURM confirms nothing was submitted, so it is submitted now, once
    assert submissions(env) == 1 and len(slurm_jobs(env)) == 1 and job["state"] == "running"


def test_a_bridge_restart_in_the_middle_loses_nothing_and_duplicates_nothing(env):
    svc, t = service(env)
    t.rules = [["sbatch --parsable", "after", 1], ["FOUND:", "before", 1]]
    job = svc.ledger.add(CARD)
    assert svc.start(job, SCAN) is False and job["state"] == "submitting"
    del svc, t, job                                   # the bridge process dies here
    svc2, _ = service(env, ledger=J.Ledger(env.tmp / "jobs.json"))
    again = svc2.ledger.jobs["xterra_%04d" % J.FIRST_NUMBER]
    assert again["state"] == "submitting" and again["submit_token"]
    assert svc2.start(again, SCAN) is True
    assert again["state"] == "running" and again["slurm_id"] == "1001" and len(slurm_jobs(env)) == 1


def test_a_broken_squeue_is_never_read_as_no_such_job(env):
    svc, t = service(env)
    t.rules = [["sbatch --parsable", "after", 1], ["FOUND:", "before", 1]]
    job = svc.ledger.add(CARD)
    assert svc.start(job, SCAN) is False and job["state"] == "submitting" and submissions(env) == 1
    (env.slurm / "squeue_fail").write_text("x")      # SLURM stops answering: an empty reply would look like 'not submitted'
    for _ in range(3):
        assert svc.start(job, SCAN) is False
    assert job["state"] == "submitting" and submissions(env) == 1
    (env.slurm / "squeue_fail").unlink()
    assert svc.start(job, SCAN) is True and job["slurm_id"] == "1001" and len(slurm_jobs(env)) == 1


def test_with_squeue_broken_from_the_start_nothing_is_submitted_until_it_can_check(env):
    svc, _ = service(env)
    env.slurm.mkdir(exist_ok=True)
    (env.slurm / "squeue_fail").write_text("x")
    job = svc.ledger.add(CARD)
    assert svc.start(job, SCAN) is False and submissions(env) == 0 and job["state"] == "submitting"
    (env.slurm / "squeue_fail").unlink()
    assert svc.start(job, SCAN) is True and submissions(env) == 1 and len(slurm_jobs(env)) == 1


def test_a_refused_submission_goes_back_to_queued_with_the_reason(env):
    svc, t = service(env)
    env.slurm.mkdir(exist_ok=True)
    (env.slurm / "sbatch_fail").write_text("x")
    job = svc.ledger.add(CARD)
    assert svc.start(job, SCAN) is False
    assert job["state"] == "queued" and "QOSMaxSubmit" in job["note"] and not slurm_jobs(env)


def test_the_ledger_comes_back_from_its_backup_when_the_file_is_damaged(env):
    ledger = J.Ledger(env.tmp / "jobs.json")
    job = ledger.add(CARD)
    ledger.set(job, state="submitting", submit_token="xt-1")
    (env.tmp / "jobs.json").write_text('{"next": 7, "jobs": {"half written')
    back = J.Ledger(env.tmp / "jobs.json")
    assert back.jobs[job["id"]]["submit_token"] == "xt-1"


def test_a_ledger_whose_main_file_is_missing_reads_from_its_backup(env):
    ledger = J.Ledger(env.tmp / "jobs.json")
    job = ledger.add(CARD)
    ledger.set(job, note="kept")
    (env.tmp / "jobs.json").unlink()
    assert J.Ledger(env.tmp / "jobs.json").jobs[job["id"]]["note"] == "kept"


def test_results_that_failed_to_download_are_fetched_on_a_later_cycle(env):
    svc, t = service(env)
    job = svc.ledger.add(CARD)
    ws = env.home / "r" / job["id"]
    ws.mkdir(parents=True)
    (ws / "result.json").write_text('{"exit": 0, "reason": "ok"}')
    (ws / "train.log").write_text("hello\n")
    svc.ledger.set(job, state="done", server="rudra", slot="rpgpu014")
    calls = {"n": 0}
    real = t.download

    def flaky_download(remote, local, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("connection reset")
        return real(remote, local, **kw)

    t.download = flaky_download
    svc.collect(job)
    assert job["collected"] is False and "will retry" in job["note"]
    assert [j["id"] for j in svc.uncollected()] == [job["id"]]
    svc.collect(job)
    assert job["collected"] is True and "results not fetched" not in job["note"] and not svc.uncollected()
    assert (env.repo / "results" / job["id"] / "result.json").exists()

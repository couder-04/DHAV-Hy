import json

import pytest

from xfarm import cli
from xfarm.config import load_config
from xfarm.experiment import scaffold
from xfarm.jobs import submit
from xfarm.queue import QueueStore, week_key
from xfarm.worker import tick

from .conftest import make_results


class FakeRunner:
    """Pretends to be Kaggle: 'runs' instantly and leaves outputs on disk."""

    def __init__(self, tmp):
        self.tmp, self.submitted, self.state = tmp, [], "running"

    def submit(self, job, dry_run=False):
        self.submitted.append(job)
        return {"kernel": f"u/{job['id']}", "account": job["kaggle"]["account"]}

    def poll(self, job):
        return self.state

    def fetch(self, job, dest):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "eval").mkdir(exist_ok=True)
        res = make_results(55.0)
        (dest / "eval" / "results.json").write_text(json.dumps(res), encoding="utf-8")
        (dest / "job_result.json").write_text(json.dumps({"status": "done", "experiment": job["experiment"],
                                                          "aggregate": res["aggregate"], "wall_s": 3600}), encoding="utf-8")
        return dest

    def used_hours(self, job):
        return 0.0


def test_worker_end_to_end(repo, bare_remote, tmp_path):
    cfg = load_config(root=repo.root, env={"XFARM_PATHS__RUNS_DIR": str(tmp_path / "runs"),
                                           "XFARM_WORKER__AUTO_PUBLISH": "false"})
    scaffold(cfg, "demo")
    store = QueueStore(bare_remote, workdir=tmp_path / "q")
    j = submit(cfg, "demo", "kaggle", store=store)
    assert "Secret" not in json.dumps(j) and j["budget_h"] == 6.0
    fake = FakeRunner(tmp_path)
    accts = [{"name": "k1", "weekly_gpu_hours": 30}]
    s = tick(cfg, store, ["kaggle"], "me", accounts=accts, runners={"kaggle": fake})
    assert s["claimed"] == [j["id"]] and s["submitted"] == [j["id"]]
    assert store.get(j["id"])["state"] == "running"
    assert store.ledger()["weeks"][week_key()]["k1"]["reserved"][j["id"]] == 6.0
    fake.state = "done"
    s = tick(cfg, store, ["kaggle"], "me", accounts=accts, runners={"kaggle": fake})
    done = store.get(j["id"])
    assert s["finished"] == [j["id"]] and done["state"] == "done" and done["result"]["aggregate"]["score"] == 55.0
    k1 = store.ledger()["weeks"][week_key()]["k1"]
    assert k1["used_h"] == 1.1 and not k1["reserved"]
    assert (cfg.runs_dir / "demo" / j["id"] / "eval" / "results.json").is_file()


def test_cli_submit_status_cancel(repo, bare_remote, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("XFARM_QUEUE__REMOTE", bare_remote)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    assert cli.main(["new", "demo"]) == 0
    with pytest.raises(SystemExit, match="train_card.yaml is not ready"):  # an unfilled card is refused
        cli.main(["submit", "demo", "--target", "colab"])
    monkeypatch.setattr("xfarm.intake.validate_card", lambda d: [])
    assert cli.main(["submit", "demo", "--target", "colab"]) == 0
    jid = capsys.readouterr().out.split("queued ")[1].split()[0]
    assert cli.main(["status"]) == 0
    assert jid in capsys.readouterr().out
    assert cli.main(["cancel", jid[:12]]) == 0
    monkeypatch.setenv("XFARM_REMOTE__CODE_SOURCE", "git")  # not a git checkout here: no code pack
    assert cli.main(["submit", "demo", "--target", "param", "--dry-run"]) == 0
    assert "sbatch" in capsys.readouterr().out


def _busy_setup(repo, bare_remote, tmp_path, n_jobs=1):
    cfg = load_config(root=repo.root, env={"XFARM_PATHS__RUNS_DIR": str(tmp_path / "runs"),
                                           "XFARM_WORKER__AUTO_PUBLISH": "false"})
    scaffold(cfg, "demo")
    store = QueueStore(bare_remote, workdir=tmp_path / "q")
    jobs = [submit(cfg, "demo", "kaggle", store=store) for _ in range(n_jobs)]
    accts = [{"name": "acc01", "weekly_gpu_hours": 30}, {"name": "acc02", "weekly_gpu_hours": 30},
             {"name": "acc03", "weekly_gpu_hours": 30}]
    return cfg, store, jobs, accts


def test_worker_skips_accounts_at_session_limit(repo, bare_remote, tmp_path):
    cfg, store, _jobs, accts = _busy_setup(repo, bare_remote, tmp_path, n_jobs=2)
    fake = FakeRunner(tmp_path)
    fake.busy_accounts = lambda accounts: {"acc01": 0, "acc02": 2, "acc03": 1}  # acc02 is full
    s = tick(cfg, store, ["kaggle"], "me", accounts=accts, runners={"kaggle": fake})
    used = [j["kaggle"]["account"] for j in fake.submitted]
    assert len(s["submitted"]) == 2 and "acc02" not in used
    assert sorted(used) == ["acc01", "acc03"]  # acc03 had 1 session, now at the limit too
    assert "notes" not in s


def test_worker_all_accounts_busy_leaves_jobs_queued(repo, bare_remote, tmp_path, capsys):
    cfg, store, jobs, accts = _busy_setup(repo, bare_remote, tmp_path)
    fake = FakeRunner(tmp_path)
    s = tick(cfg, store, ["kaggle"], "me", accounts=accts, runners={"kaggle": fake},
             running={"acc01": 2, "acc02": 2, "acc03": 3})
    assert s["claimed"] == [] and fake.submitted == []
    assert store.get(jobs[0]["id"])["state"] == "queued"
    out = capsys.readouterr().out
    assert "all 3 kaggle pool accounts are busy" in out and "acc02 (2 running)" in out
    assert not store.ledger().get("weeks", {}).get(week_key(), {}).get("acc01", {}).get("reserved")


def test_worker_push_refused_falls_through(repo, bare_remote, tmp_path):
    from xfarm.runners.base import AccountBusy
    cfg, store, jobs, accts = _busy_setup(repo, bare_remote, tmp_path)
    fake = FakeRunner(tmp_path)
    orig = fake.submit

    def submit_(job, dry_run=False):
        if job["kaggle"]["account"] == "acc01":  # UI session the API can't see
            raise AccountBusy("acc01", "kaggle account acc01 is at its session limit")
        return orig(job)
    fake.submit = submit_
    s = tick(cfg, store, ["kaggle"], "me", accounts=accts, runners={"kaggle": fake},
             running={"acc01": 0, "acc02": 2, "acc03": 0})
    j = store.get(jobs[0]["id"])
    assert s["submitted"] == [jobs[0]["id"]] and j["state"] == "running" and j["kaggle"]["account"] == "acc03"
    led = store.ledger()["weeks"][week_key()]
    assert not led.get("acc01", {}).get("reserved") and jobs[0]["id"] in led["acc03"]["reserved"]

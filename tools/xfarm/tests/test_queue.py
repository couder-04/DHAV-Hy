import threading

import pytest

from xfarm.queue import Conflict, QueueStore, week_key
from xfarm.worker import kaggle_prepare


def job(i, target="kaggle", budget=5.0):
    return {"id": f"2026-j{i:02d}", "experiment": "demo", "target": target, "profile": "default",
            "commit": "abc", "files": {}, "budget_h": budget}


def stores(remote, tmp_path, n):
    return [QueueStore(remote, workdir=tmp_path / f"w{i}") for i in range(n)]


def test_submit_claim_transitions(bare_remote, tmp_path):
    a, b = stores(bare_remote, tmp_path, 2)
    a.submit(job(1), by="alice")
    a.submit(job(2, target="colab"), by="alice")
    assert [j["state"] for j in b.list_jobs()] == ["queued", "queued"]
    got = b.claim("bob", ["kaggle"])
    assert got["id"] == "2026-j01" and got["claimed_by"] == "bob"
    assert a.claim("alice", ["kaggle"]) is None           # only kaggle job already taken
    with pytest.raises(Conflict):
        a.update("2026-j01", "alice", state="running")     # not the owner
    b.update("2026-j01", "bob", state="running", remote={"kernel": "k"})
    with pytest.raises(Conflict):
        b.update("2026-j01", "bob", state="claimed")       # illegal transition
    b.update("2026-j01", "bob", state="done", result={"aggregate": {"score": 1}})
    j = a.get("2026-j01")
    assert j["state"] == "done" and [h["state"] for h in j["history"]] == ["queued", "claimed", "running", "done"]


def test_no_double_claim_under_race(bare_remote, tmp_path):
    seed = QueueStore(bare_remote, workdir=tmp_path / "seed")
    for i in range(6):
        seed.submit(job(i), by="x")
    workers = stores(bare_remote, tmp_path, 3)
    got, errs = [], []

    def run(s, name):
        try:
            while True:
                j = s.claim(name, ["kaggle"])
                if not j:
                    return
                got.append((name, j["id"]))
        except Exception as e:  # pragma: no cover
            errs.append(e)
    ts = [threading.Thread(target=run, args=(s, f"w{i}")) for i, s in enumerate(workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs
    ids = [j for _, j in got]
    assert sorted(ids) == sorted({*ids}) and len(ids) == 6
    final = {j["id"]: j["claimed_by"] for j in seed.list_jobs()}
    assert all(final[j] == w for w, j in got)


def test_stale_push_is_retried(bare_remote, tmp_path):
    a, b = stores(bare_remote, tmp_path, 2)
    a.submit(job(1), by="x")
    a.submit(job(2), by="x")
    a.sync()                                    # a's checkout is now behind after b claims
    b.claim("b", ["kaggle"])
    j = a.claim("a", ["kaggle"])                # must re-read and take the next one
    assert j["id"] == "2026-j02"


def test_kaggle_reservation_is_atomic_with_claim(bare_remote, tmp_path, repo):
    a = QueueStore(bare_remote, workdir=tmp_path / "a")
    a.submit(job(1, budget=8), by="x")
    a.submit(job(2, budget=8), by="x")
    a.submit(job(3, budget=8), by="x")
    accts = [{"name": "k1", "weekly_gpu_hours": 10}, {"name": "k2", "weekly_gpu_hours": 20}]
    prep = kaggle_prepare(repo, accts)
    j1 = a.claim("a", ["kaggle"], prepare=prep)
    j2 = a.claim("a", ["kaggle"], prepare=prep)
    j3 = a.claim("a", ["kaggle"], prepare=prep)
    assert j1["kaggle"]["account"] == "k2" and j2["kaggle"]["account"] == "k2" and j3["kaggle"]["account"] == "k1"
    assert a.claim("a", ["kaggle"], prepare=prep) is None
    a.submit(job(4, budget=8), by="x")
    assert a.claim("a", ["kaggle"], prepare=prep) is None    # no quota left: stays queued
    assert a.get("2026-j04")["state"] == "queued"
    led = a.ledger()["weeks"][week_key()]
    assert sum(led["k2"]["reserved"].values()) == 16


def test_requeue_stale(bare_remote, tmp_path):
    a = QueueStore(bare_remote, workdir=tmp_path / "a")
    a.submit(job(1), by="x")
    a.claim("dead-laptop", ["kaggle"])
    assert a.requeue_stale("me", minutes=60) == []
    assert a.requeue_stale("me", minutes=-1) == ["2026-j01"]
    j = a.get("2026-j01")
    assert j["state"] == "queued" and j["claimed_by"] is None

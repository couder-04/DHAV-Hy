import json

import pytest

from xfarm import pool as P
from xfarm.scheduler import choose_account, release, remaining, reserve, settle, usage_table


@pytest.fixture(autouse=True)
def fast_kdf(monkeypatch):
    monkeypatch.setattr(P, "SCRYPT_N", 2**10)


def test_roundtrip_and_wrong_password(tmp_path):
    p = P.Pool(tmp_path / "pool.enc", "correct horse battery")
    p.init()
    p.add("acct01", "fakeuser1", "FAKEKEY111")
    p.add("acct02", "fakeuser2", "FAKEKEY222", weekly_gpu_hours=20)
    raw = (tmp_path / "pool.enc").read_text(encoding="utf-8")
    assert "FAKEKEY" not in raw and "fakeuser" not in raw
    q = P.Pool(tmp_path / "pool.enc", "correct horse battery")
    assert [a["name"] for a in q.accounts()] == ["acct01", "acct02"]
    assert q.get("acct02")["weekly_gpu_hours"] == 20
    with pytest.raises(P.PoolError):
        P.Pool(tmp_path / "pool.enc", "wrong password!!").load()
    q.set_enabled("acct01", False)
    assert [a["name"] for a in q.accounts()] == ["acct02"]
    assert q.remove("acct02") and not q.remove("nope")


def test_import_skips_placeholders(tmp_path):
    src = tmp_path / "plain.json"
    src.write_text(json.dumps({"accounts": [
        {"name": "a1", "username": "<FILL_ME>", "key": "x"},
        {"name": "a2", "username": "u2", "key": "EXAMPLE000"},
        {"name": "a3", "username": "u3", "key": "k3"}]}), encoding="utf-8")
    p = P.Pool(tmp_path / "pool.enc", "pw-1234567890")
    p.init()
    assert p.import_json(src) == 1 and p.accounts()[0]["name"] == "a3"


def test_unlock_accepts_short_password(monkeypatch):
    monkeypatch.delenv("XFARM_POOL_PASSWORD", raising=False)
    monkeypatch.setattr(P.getpass, "getpass", lambda *_a, **_k: "shortpw")
    assert P.get_password() == "shortpw"


def test_new_password_rejects_short(monkeypatch):
    monkeypatch.delenv("XFARM_POOL_PASSWORD", raising=False)
    monkeypatch.setattr(P.getpass, "getpass", lambda *_a, **_k: "shortpw")
    with pytest.raises(P.PoolError, match="at least 10"):
        P.get_password(confirm=True)


def test_example_file_is_fake():
    from pathlib import Path
    ex = json.loads((Path(__file__).parents[1] / "secrets" / "pool.example.json").read_text(encoding="utf-8"))
    for a in ex["accounts"]:
        assert a["username"] == "<FILL_ME>" and a["key"].startswith("EXAMPLE")


def test_scheduler_picks_most_remaining():
    accts = [{"name": "a"}, {"name": "b"}, {"name": "c", "weekly_gpu_hours": 10}, {"name": "d", "enabled": False}]
    led, wk = {"weeks": {}}, "2026-W45"
    settle(led, wk, "a", "j0", 12.0)       # a: 18 left
    reserve(led, wk, "b", "j1", 5.0)       # b: 25 left
    assert choose_account(accts, led, wk, 6) == "b"
    reserve(led, wk, "b", "j2", 10.0)      # b: 15 left -> a wins
    assert choose_account(accts, led, wk, 6) == "a"
    assert choose_account(accts, led, wk, 19) is None   # nobody fits
    settle(led, wk, "b", "j1", 2.0)        # reservation replaced by actual use
    assert remaining(led, wk, "b", 30) == 30 - 2 - 10
    settle(led, wk, "b", "j1", 3.0)        # idempotent per job
    assert led["weeks"][wk]["b"]["used_h"] == 3.0
    release(led, wk, "b", "j2")
    assert remaining(led, wk, "b", 30) == 27
    assert choose_account(accts, led, "2026-W46", 30) == "a"   # new week, full quota, name tiebreak
    rows = usage_table(accts, led, wk)
    assert {r["account"]: r["remaining_h"] for r in rows}["c"] == 10


def test_pool_cli(repo, monkeypatch, capsys):
    from xfarm import cli
    monkeypatch.setenv("XFARM_POOL_PASSWORD", "test-password-123")
    answers = iter(["fakeuser", "FAKEKEY"])
    import xfarm.cli as c
    monkeypatch.setattr(c.getpass, "getpass", lambda *_: next(answers))
    assert cli.main(["pool", "init"]) == 0
    assert cli.main(["pool", "add", "acct01"]) == 0
    capsys.readouterr()
    assert cli.main(["pool", "list"]) == 0
    out = capsys.readouterr().out
    assert "acct01" in out and "fakeuser" not in out      # masked
    monkeypatch.setenv("XFARM_POOL_PASSWORD", "wrong-password-999")
    assert cli.main(["pool", "list"]) == 2

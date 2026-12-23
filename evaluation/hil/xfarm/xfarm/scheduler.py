"""Kaggle quota bookkeeping. Ledger lives on the queue branch (ledger/usage.json)::

    {"weeks": {"2026-W45": {"acct01": {"used_h": 3.2, "reserved": {"<job>": 6.0}, "jobs": {"<job>": 3.2}}}}}

The scheduler picks the enabled account with the most remaining weekly hours
(quota - used - reserved) that still fits the job's budget. Kaggle's own counter
is authoritative; this ledger is what the team has spent through xfarm.
"""

from __future__ import annotations


def _acct(ledger: dict, week: str, name: str) -> dict:
    return ledger.setdefault("weeks", {}).setdefault(week, {}).setdefault(
        name, {"used_h": 0.0, "reserved": {}, "jobs": {}})


def remaining(ledger: dict, week: str, name: str, quota: float) -> float:
    a = ledger.get("weeks", {}).get(week, {}).get(name)
    if not a:
        return float(quota)
    return float(quota) - float(a.get("used_h", 0.0)) - sum(float(v) for v in a.get("reserved", {}).values())


def choose_account(accounts: list[dict], ledger: dict, week: str, need_h: float,
                   default_quota: float = 30.0) -> str | None:
    best, best_rem = None, None
    for a in sorted(accounts, key=lambda x: x["name"]):
        if not a.get("enabled", True):
            continue
        rem = remaining(ledger, week, a["name"], a.get("weekly_gpu_hours", default_quota))
        if rem + 1e-9 < need_h:
            continue
        if best_rem is None or rem > best_rem + 1e-9:
            best, best_rem = a["name"], rem
    return best


def reserve(ledger: dict, week: str, name: str, job_id: str, hours: float) -> None:
    _acct(ledger, week, name)["reserved"][job_id] = round(float(hours), 3)


def settle(ledger: dict, week: str, name: str, job_id: str, used_h: float) -> None:
    a = _acct(ledger, week, name)
    a["reserved"].pop(job_id, None)
    prev = float(a["jobs"].get(job_id, 0.0))
    a["jobs"][job_id] = round(float(used_h), 3)
    a["used_h"] = round(float(a["used_h"]) - prev + float(used_h), 3)


def release(ledger: dict, week: str, name: str, job_id: str) -> None:
    _acct(ledger, week, name)["reserved"].pop(job_id, None)


def usage_table(accounts: list[dict], ledger: dict, week: str, default_quota: float = 30.0) -> list[dict]:
    rows = []
    for a in sorted(accounts, key=lambda x: x["name"]):
        q = float(a.get("weekly_gpu_hours", default_quota))
        w = ledger.get("weeks", {}).get(week, {}).get(a["name"], {})
        rows.append({"account": a["name"], "quota_h": q, "used_h": round(float(w.get("used_h", 0.0)), 2),
                     "reserved_h": round(sum(float(v) for v in w.get("reserved", {}).values()), 2),
                     "remaining_h": round(remaining(ledger, week, a["name"], q), 2),
                     "enabled": a.get("enabled", True)})
    return rows

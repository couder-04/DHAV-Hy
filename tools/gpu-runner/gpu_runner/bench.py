"""gpu_bench and cpu_bench: one view of what is free and of running, queued and finished jobs."""
import json
import time
from pathlib import Path

from .jobs import FINAL
from .slots import AtJobLimit, Slot

RECENT = 10


def public_jobs(ledger) -> list[dict]:
    keep = ("id", "state", "note", "server", "slot", "bots", "created", "started", "ended", "result")
    out = []
    for j in ledger.jobs.values():
        row = {k: j.get(k) for k in keep}
        card = j.get("card") or {}
        row.update(goal=card.get("goal"), submitter=card.get("submitter"), est_hours=card.get("est_hours"),
                   wanted=card.get("server") or "auto", gpus=card.get("gpus", 1), cpus=card.get("cpus"))
        out.append(row)
    return out


def load_live(svc) -> dict:
    for job in svc.ledger.open_jobs():      # refresh, so a job that ended is not shown as running
        if job["state"] in ("running", "pending"):
            svc.follow(job)
    scan = svc.scan()
    servers = {n: ([s.row() for s in v] if not isinstance(v, Exception) else {"error": str(v), "limit": isinstance(v, AtJobLimit)})
               for n, v in scan.items()}
    data = {"time": time.time(), "servers": servers, "jobs": public_jobs(svc.ledger), "live": True, "health": svc.health_report()}
    try:
        data["nodes"] = svc.scan_nodes()
    except Exception:
        pass
    return data


def is_cpu_job(j) -> bool:
    return j.get("gpus") == 0 or j.get("slot") == "cpu"


def load_live_cpu(svc) -> dict:
    data = load_live(svc)
    data["cpu"] = {n: ([s.row() for s in v] if not isinstance(v, Exception) else {"error": str(v), "limit": isinstance(v, AtJobLimit)})
                   for n, v in svc.scan_cpu().items()}
    return data


def load_published(root) -> dict | None:
    p = Path(root) / "gpus.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _span(seconds) -> str:
    if seconds is None:
        return "-"
    minutes = int(seconds // 60)
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"


def _table(title, header, rows) -> list[str]:
    lines = [title]
    if not rows:
        return lines + ["  none", ""]
    cells = [[("" if c is None else str(c)) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) for i, h in enumerate(header)]
    lines.append("  " + "  ".join(h.ljust(w) for h, w in zip(header, widths)).rstrip())
    lines += ["  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in cells]
    return lines + [""]


def _ago(seconds) -> str:
    if seconds is None:
        return "never"
    return f"{seconds} s ago" if seconds < 60 else f"{seconds // 60} min ago"


def render_health(health) -> list[str]:
    """One line per server: Healthy, Degraded (flaky, or one recent miss), Stale (old data shown), or Unreachable."""
    if not health:
        return []
    rows = [[name, h["state"], f"{h['ok']}/{h['of']} worked", _ago(h.get("last_ok_s")), (h.get("error") or "")[:60] if h["state"] != "Healthy" else ""]
            for name, h in sorted(health.items())]
    return _table("SERVERS", ["server", "health", "recent checks", "last answer", "last problem"], rows)


def render_nodes(nodes) -> list[str]:
    """Every node of each per-node Slurm server, so nothing hides behind the 'free' list."""
    out = []
    for server, rows in (nodes or {}).items():
        counts = {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        summary = ", ".join(f"{n} {k}" for k, n in sorted(counts.items(), key=lambda kv: -kv[1]))
        usable = sum(1 for r in rows if r["usable"])
        out += [f"{server.upper()} NODES ({len(rows)}): {usable} usable now. {summary}"]
        out += _table("", ["node", "status", "free GPUs", "note"], [[r["node"], r["status"], r["gpus"], r["note"][:78]] for r in rows])[1:]
    return out


def render(data: dict, now=None) -> str:
    now = time.time() if now is None else now
    age = now - data["time"]
    head = "gpu_bench, live" if data.get("live") else f"gpu_bench, published {_span(age)} ago"
    gpus = []
    for name, slots in data["servers"].items():
        if isinstance(slots, dict):
            gpus.append([name, "-", "at its job limit" if slots.get("limit") else "unreachable", None, None, None, slots.get("error", "")[:60]])
            continue
        old_data = (data.get("health") or {}).get(name, {}).get("state") in ("Degraded", "Stale")
        for s in slots:
            s = Slot(**s)
            gpus.append([name, s.slot, s.gpu, s.free_gib, s.total_gib, None if s.util is None else f"{s.util:.0f}%",
                         f"{s.units} free" + (" (last known)" if old_data else "")])
    jobs = sorted(data.get("jobs") or [], key=lambda j: j["id"])
    running = [j for j in jobs if j["state"] in ("running", "pending")]
    queued = [j for j in jobs if j["state"] in ("queued", "submitting")]
    done = [j for j in jobs if j["state"] in FINAL][-RECENT:]
    out = [head, ""]
    out += render_health(data.get("health"))
    out += _table("FREE GPUS", ["server", "slot", "gpu", "free GiB", "total", "busy", "note"], gpus)
    out += render_nodes(data.get("nodes"))
    out += _table("RUNNING", ["job", "state", "server", "slot", "bots", "submitter", "goal", "elapsed", "est left"], [
        [j["id"], j["state"], j.get("server"), j.get("slot"), j.get("bots"), j.get("submitter"), (j.get("goal") or "")[:32],
         _span(now - j["started"]) if j.get("started") else "-",
         _span(max(0.0, (j.get("est_hours") or 0) * 3600 - (now - j["started"]))) if j.get("started") and j.get("est_hours") else "-"]
        for j in running])
    out += _table("QUEUED", ["job", "position", "wanted", "submitter", "waiting because"], [
        [j["id"], i, j.get("wanted"), j.get("submitter"), (j.get("note") or "first check pending").split("\n")[0][:70]]
        for i, j in enumerate(queued, 1)])
    out += _table("FINISHED RECENTLY", ["job", "state", "server", "peak VRAM", "wall time", "note"], [
        [j["id"], j["state"], j.get("server"), (j.get("result") or {}).get("peak_vram_gib"),
         _span((j.get("result") or {}).get("wall_s")), (j.get("note") or "").split("\n")[0][:60]]
        for j in done])
    return "\n".join(out).rstrip() + "\n"


def render_cpu(data: dict, now=None) -> str:
    """Same sections as render, for CPU cores and CPU jobs (gpus: 0)."""
    now = time.time() if now is None else now
    age = now - data["time"]
    cpu = data.get("cpu")
    head = "cpu_bench, live" if data.get("live") else f"cpu_bench, published {_span(age)} ago"
    cores = []
    for name, slots in (cpu or {}).items():
        if isinstance(slots, dict):
            cores.append([name, "at its job limit" if slots.get("limit") else "unreachable", None, slots.get("error", "")[:60]])
            continue
        for s in slots:
            s = Slot(**s)
            cores.append([name, "CPU", s.units, f"{s.units} cores free"])
    jobs = sorted((j for j in data.get("jobs") or [] if is_cpu_job(j)), key=lambda j: j["id"])
    running = [j for j in jobs if j["state"] in ("running", "pending")]
    queued = [j for j in jobs if j["state"] in ("queued", "submitting")]
    done = [j for j in jobs if j["state"] in FINAL][-RECENT:]
    out = [head, ""]
    if cpu is None:
        out += ["FREE CPU CORES", "  not published yet (the bridge adds it on its next update)", ""]
    else:
        out += _table("FREE CPU CORES", ["server", "kind", "free cores", "note"], cores)
    out += _table("RUNNING", ["job", "state", "server", "cores", "submitter", "goal", "elapsed", "est left"], [
        [j["id"], j["state"], j.get("server"), j.get("cpus"), j.get("submitter"), (j.get("goal") or "")[:32],
         _span(now - j["started"]) if j.get("started") else "-",
         _span(max(0.0, (j.get("est_hours") or 0) * 3600 - (now - j["started"]))) if j.get("started") and j.get("est_hours") else "-"]
        for j in running])
    out += _table("QUEUED", ["job", "position", "wanted", "cores", "submitter", "waiting because"], [
        [j["id"], i, j.get("wanted"), j.get("cpus"), j.get("submitter"), (j.get("note") or "first check pending").split("\n")[0][:70]]
        for i, j in enumerate(queued, 1)])
    out += _table("FINISHED RECENTLY", ["job", "state", "server", "cores", "wall time", "note"], [
        [j["id"], j["state"], j.get("server"), j.get("cpus"),
         _span((j.get("result") or {}).get("wall_s")), (j.get("note") or "").split("\n")[0][:60]]
        for j in done])
    return "\n".join(out).rstrip() + "\n"

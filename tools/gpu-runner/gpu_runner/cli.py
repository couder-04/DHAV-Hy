"""gpu-runner: turn train and test code into named GPU jobs on the team's servers."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import yaml

from . import config, jobs as J, plan as P, runner as R, service as V, slots as S
from .bridge import Bridge, loop
from .transport import NotConnected, SSH

ROOT = V.ROOT


def _table(rows, header):
    rows = [[("" if c is None else str(c)) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(header)]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))


def _service():
    return V.Service()


def _published_scan():
    """A teammate has no server access: read what the bridge last published."""
    p = ROOT / "gpus.json"
    if not p.exists():
        return None, None
    data = json.loads(p.read_text(encoding="utf-8"))
    scan = {}
    for name, v in data["servers"].items():
        if isinstance(v, dict):
            scan[name] = (S.AtJobLimit if v.get("limit") else RuntimeError)(v["error"])
        else:
            scan[name] = [S.Slot(**row) for row in v]
    return scan, data.get("time")


def cmd_connect(a):
    servers = config.load_servers()
    names = [a.server] if a.server else list(config.runnable(servers))
    for name in names:
        print(f"{name}: connecting{' (approve the fingerprint prompt)' if servers[name]['ssh'].get('auth') != 'password' else ''}...", flush=True)
        try:
            SSH(servers[name]).connect()
            print(f"{name}: connected")
        except NotConnected as e:
            print(e)


def cmd_gpus(a):
    svc = _service()
    if svc.servers:
        scan = svc.scan()
    else:
        scan, when = _published_scan()
        if scan is None:
            sys.exit("No server settings and no gpus.json yet. Run git pull, or ask the bridge owner.")
        print(f"(as published by the bridge {int((time.time() - when) / 60)} min ago)")
    rows = []
    for name, slots in scan.items():
        if isinstance(slots, Exception):
            rows.append([name, "-", f"unreachable: {str(slots)[:60]}", "", "", "", ""])
        for s in slots if not isinstance(slots, Exception) else []:
            rows.append([name, s.slot, s.gpu, s.free_gib, s.total_gib, s.units, "" if s.util is None else f"{s.util:.0f}%"])
    _table(rows, ["server", "slot", "gpu", "free GiB", "total GiB", "free units", "busy"])


def cmd_new(a):
    out = ROOT / "jobs" / f"{a.name}.yaml"
    if out.exists():
        sys.exit(f"{out} already exists")
    out.parent.mkdir(exist_ok=True)
    out.write_text((ROOT / "templates" / "job.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}. Fill it in, then: gpu-runner plan {out.relative_to(ROOT)}")


def _load(path):
    card = J.load_card(path)
    errors = J.check_card(card, ROOT)
    if errors:
        sys.exit(f"{path} needs fixing:\n  " + "\n  ".join(errors))
    return card


def _show_plan(card, svc, scan):
    need, table, best = svc.plan(card, scan)
    if card.get("bots") == P.AUTO:
        print("Bots: auto, the most that fit in each GPU's free memory when the job starts.")
    else:
        print(f"Needs {need:.1f} GiB per GPU." if need is not None else "Memory need unknown.")
    _table([[r.server, r.slot, r.free_gib, r.bots, r.hours, "yes" if r.ok else "no", r.why] for r in table],
           ["server", "slot", "free GiB", "bots", "est hours", "can run", "why not"])
    asked = P.requested_row(card, table)
    if asked is not None:
        # The bridge keeps a job on the server it asked for, so judge that one, not the best of the others.
        if asked.ok and asked.runnable:
            print(f"\nThis card asks for {asked.server}, so it runs there ({asked.slot}), about {asked.hours} h. Estimates are rough until a run has been measured.")
            return asked
        if asked.why.startswith("unreachable"):
            print(f"\nWarning: this card asks for {asked.server}, and it can't be reached from this machine ({asked.why.removeprefix('unreachable: ')}).")
            print(f"The bridge may still reach it, so the job can wait there. It will not move to another server. Set `server: auto` to let it use "
                  + (f"{best.server} ({best.slot}), about {best.hours} h." if best else "any server that has room."))
            return asked
        print(f"\n{asked.server} can't take this job: {asked.why}")
        print("The job would wait there and never move to another server. Set `server: auto` to let any server with room take it.")
        return None
    if best:
        print(f"\nRecommended: {best.server} ({best.slot}), about {best.hours} h. Estimates are rough until a run has been measured.")
    else:
        print("\n" + P.explain_refusal(card, table, need))
    return best


def cmd_plan(a):
    card = _load(a.card)
    svc = _service()
    if svc.servers:
        scan = svc.scan()
    elif card.get("gpus", 1) == 0:
        print("CPU jobs can't be planned without server access: gpus.json only lists GPUs. "
              "Submit it, and the bridge picks the server with free cores.")
        return
    else:
        scan, _ = _published_scan()
        if scan is None:
            sys.exit("No server settings and no gpus.json yet.")
        svc.servers = {n: {"name": n, "kind": "slurm", "speed": 1.0, "margin_gib": 2.0} for n in scan}
    if not _show_plan(card, svc, scan):
        sys.exit(2)


def cmd_submit(a):
    """Teammate path: check the card and push it; the bridge does the rest."""
    _load(a.card)
    rel = Path(a.card).resolve().relative_to(ROOT).as_posix()
    if not rel.startswith("jobs/"):
        sys.exit("Put the card in jobs/ first.")
    code = J.load_card(a.card)["code"]
    _commit_and_push([rel, code], f"job: {Path(rel).stem}")
    print("Pushed. The bridge will pick it up within a minute or two. Follow it with: git pull && gpu-runner status")


PUSH_TRIES = 8


def _commit_and_push(paths, message):
    with V.clone_lock(ROOT):      # one git write at a time in this clone: a second submit, or the bridge, waits its turn
        _commit_and_push_locked(paths, message)


def _commit_and_push_locked(paths, message):
    p = V.git(ROOT, "add", *paths)
    if p.returncode != 0:
        sys.exit(f"git add failed: {p.stderr.strip()}")
    p = V.git(ROOT, "commit", "-q", "-m", message, "--", *paths)
    if p.returncode != 0:
        sys.exit(f"git commit failed: {(p.stderr or p.stdout).strip()}")
    # The bridge pushes the board every minute, so a push can lose the race to it; pull again and retry.
    step = "pull"
    for attempt in range(PUSH_TRIES):
        step = "pull"
        p = V.git(ROOT, "pull", "--rebase", "--autostash", "-q")    # --autostash: local edits must not block a submit
        if p.returncode == 0:
            step = "push"
            p = V.git(ROOT, "push", "-q")
            if p.returncode == 0:
                return
        time.sleep(0.5 * (attempt + 1) + random.random())      # jitter, so clones that lost the same race don't retry in step
    sys.exit(f"git {step} failed: {p.stderr.strip()}")


def cmd_run(a):
    """Bridge owner path: start one card right now and optionally watch it."""
    card = _load(a.card)
    if a.server:
        card["server"] = a.server
    if a.dry_run:
        svc = _service()
        _show_plan(card, svc, svc.scan())
        return
    svc = _service()
    job = svc.ledger.add(card, source=f"run:{a.card}")
    print(f"Job {job['id']}")
    if not svc.start(job):
        svc.ledger.set(job, state="refused")
        sys.exit(job.get("note") or "could not start")
    print(f"Started on {job['server']} ({job['slot']}).")
    if a.follow:
        _follow(svc, job)


def _job(svc, job_id):
    job = svc.ledger.jobs.get(job_id)
    if not job:
        sys.exit(f"No job {job_id}")
    return job


def cmd_status(a):
    svc = _service()
    if not svc.servers:
        board = ROOT / "BOARD.md"
        print(board.read_text(encoding="utf-8") if board.exists() else "No board yet.")
        return
    for j in svc.ledger.open_jobs():
        if j["state"] in ("running", "pending"):
            svc.follow(j)
    rows = [[j["id"], j["state"], j.get("server"), j.get("slot"), (j.get("note") or "").split("\n")[0][:70]]
            for j in sorted(svc.ledger.jobs.values(), key=lambda x: x["id"])[-30:]]
    _table(rows, ["job", "state", "server", "slot", "note"])


def _follow(svc, job, every=15):
    """Print the log as it grows, until the job ends. Ctrl+C leaves the job running."""
    srv, t = svc.servers[job["server"]], svc.t(job["server"])
    seen = 0
    path = f'"$HOME/{R.workspace(srv, job["id"])}/train.log"'
    try:
        while True:
            svc.follow(job)
            try:
                rc, out, _ = t.sh(f"tail -c +{seen + 1} {path} 2>/dev/null")
            except NotConnected as e:   # the job keeps running on the server
                print(f"\n[{job['id']}] still running, but the connection dropped. {e}", flush=True)
                print(f"Reconnect, then watch again with: gpu-runner logs {job['id']} -f", flush=True)
                return
            if rc == 0 and out:
                sys.stdout.write(out)
                sys.stdout.flush()
                seen += len(out.encode())
            if job["state"] in J.FINAL:
                print(f"\n[{job['id']}] {job['state']} {job.get('note', '')}")
                return
            time.sleep(every)
    except KeyboardInterrupt:
        print(f"\nStopped watching. {job['id']} keeps running.")


def cmd_logs(a):
    svc = _service()
    job = _job(svc, a.job)
    if a.follow:
        _follow(svc, job)
        return
    _, out, _ = svc.t(job["server"]).sh(R.tail_command(job, svc.servers[job["server"]], a.lines))
    print(out, end="")


def cmd_cancel(a):
    svc = _service()
    if a.job not in svc.ledger.jobs:
        # Jobs live in the bridge's ledger; anyone else asks the bridge through git.
        (ROOT / "control").mkdir(exist_ok=True)
        path = ROOT / "control" / f"cancel-{a.job}.txt"
        path.write_text("cancel\n", encoding="utf-8")
        _commit_and_push([str(path)], f"cancel {a.job}")
        print("Cancel request pushed. The bridge cancels it within a minute or two.")
        return
    svc.cancel(_job(svc, a.job))
    print(f"{a.job} cancelled.")


def cmd_bridge(a):
    b = Bridge(_service(), use_git=not a.no_git)
    if a.once:
        b.step()
        print((ROOT / "BOARD.md").read_text(encoding="utf-8"))
        return
    loop(b, a.interval)


def cmd_install(a):
    from .install import install
    svc = _service()
    for name in [a.server] if a.server else list(config.runnable(svc.servers)):
        print(f"{name}: installing (several minutes)...", flush=True)
        rc, out, err = install(svc.servers[name], svc.t(name), ROOT, code_only=a.code_only)
        print(f"{name}: {'ok' if rc == 0 else 'FAILED'}\n{out.strip()}\n{err.strip()[-1500:] if rc else ''}", flush=True)


def cmd_bench(a, cpu=False):
    from .bench import load_published, load_live, load_live_cpu, render, render_cpu
    svc = None
    while True:
        svc = svc or _service()           # kept between refreshes, so its record of recent checks builds up
        data = (load_live_cpu if cpu else load_live)(svc) if svc.servers else load_published(ROOT)
        if data is None:
            sys.exit("No server settings and no bench data yet. Run git pull, or ask the bridge owner.")
        if a.watch:
            print("\033[2J\033[H", end="")
        print((render_cpu if cpu else render)(data))
        if not a.watch:
            return
        time.sleep(a.every)


def cmd_probe(a):
    """Ask a server the same small question again and again and count the answers: how steady is the connection?"""
    svc = _service()
    if a.server not in svc.servers:
        sys.exit(f"No server called {a.server}. Known: {', '.join(svc.servers)}")
    t, srv = svc.t(a.server), svc.servers[a.server]
    script = 'echo ok; squeue -u "$USER" -h | wc -l' if srv.get("kind") == "slurm" else "echo ok"
    good, streak, best, latency, bad = 0, 0, 0, [], []
    for i in range(a.count):
        if a.churn and i and i % a.churn == 0 and hasattr(t, "reset"):
            t.reset()                      # close every connection: the next query has to log in again, and logins are the flaky part
        t0 = time.time()
        try:
            rc, out, err = t.sh(script)
            ok = rc == 0 and out.strip().startswith("ok")
            why = "" if ok else (err.strip() or out.strip() or f"exit {rc}")[:80]
        except (NotConnected, RuntimeError, OSError) as e:
            ok, why = False, str(e)[:80]
        latency.append(time.time() - t0)
        good += ok
        streak = streak + 1 if ok else 0
        best = max(best, streak)
        if not ok:
            bad.append((i + 1, why))
        if a.every and i + 1 < a.count:
            time.sleep(a.every)
    latency.sort()
    info = t.health_info() if hasattr(t, "health_info") else {}
    print(f"{a.server}: {good}/{a.count} queries answered, longest run in a row {best}, "
          f"median {latency[len(latency) // 2]:.2f} s, slowest {latency[-1]:.2f} s")
    log = getattr(t, "log", [])
    print(f"  login nodes used: {', '.join(info.get('nodes') or ['-'])}; masters alive: {info.get('masters_alive', '-')}; "
          f"connection attempts that failed and were retried: {sum(1 for _, ok, _ in log if not ok)}")
    for n, why in bad[:5]:
        print(f"  query {n} failed: {why}")
    sys.exit(0 if good == a.count else 1)


def cmd_cpu_bench(a):
    cmd_bench(a, cpu=True)


def cmd_deploy(a):
    from . import deploy
    deploy.deploy_bridge(_service(), ROOT)


def cmd_rudra_key(a):
    from . import deploy
    deploy.setup_rudra_key(_service(), a.source_ip)


def _seconds(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpu-runner", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("gpu_bench", help="free GPUs and running, queued and finished jobs")
    s.add_argument("--watch", action="store_true")
    s.add_argument("--every", type=_seconds, default=30, help="seconds between refreshes (1 or more)")
    s.set_defaults(fn=cmd_bench)
    s = sub.add_parser("probe", help="ask a server the same question many times and count the answers")
    s.add_argument("server")
    s.add_argument("--count", type=int, default=100)
    s.add_argument("--every", type=float, default=0.0, help="seconds between questions")
    s.add_argument("--churn", type=int, default=0, help="close every connection after this many questions, forcing fresh logins")
    s.set_defaults(fn=cmd_probe)
    s = sub.add_parser("cpu_bench", help="free CPU cores and running, queued and finished CPU jobs")
    s.add_argument("--watch", action="store_true")
    s.add_argument("--every", type=_seconds, default=30, help="seconds between refreshes (1 or more)")
    s.set_defaults(fn=cmd_cpu_bench)
    s = sub.add_parser("deploy-bridge", help="run the bridge on the A100")
    s.set_defaults(fn=cmd_deploy)
    s = sub.add_parser("rudra-key", help="give the bridge its own Rudra key")
    s.add_argument("--source-ip", required=True)
    s.set_defaults(fn=cmd_rudra_key)
    s = sub.add_parser("install-server", help="put the training stack on a server (bridge machine only)")
    s.add_argument("server", nargs="?")
    s.add_argument("--code-only", action="store_true", help="only the team's code, with no package downloads")
    s.set_defaults(fn=cmd_install)
    s = sub.add_parser("connect", help="log in to the servers once (Rudra asks for the fingerprint)")
    s.add_argument("server", nargs="?")
    s.set_defaults(fn=cmd_connect)
    s = sub.add_parser("gpus", help="free VRAM and busy share of every GPU")
    s.set_defaults(fn=cmd_gpus)
    s = sub.add_parser("new", help="start a job card from the template")
    s.add_argument("name")
    s.set_defaults(fn=cmd_new)
    s = sub.add_parser("plan", help="will it fit, how long, which server")
    s.add_argument("card")
    s.set_defaults(fn=cmd_plan)
    s = sub.add_parser("submit", help="check a card and push it for the bridge")
    s.add_argument("card")
    s.set_defaults(fn=cmd_submit)
    s = sub.add_parser("run", help="start a card now from the bridge machine")
    s.add_argument("card")
    s.add_argument("--server")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--follow", action="store_true")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("status", help="all jobs")
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("logs", help="a job's log")
    s.add_argument("job")
    s.add_argument("-n", "--lines", type=int, default=40)
    s.add_argument("-f", "--follow", action="store_true")
    s.set_defaults(fn=cmd_logs)
    s = sub.add_parser("cancel", help="stop a job")
    s.add_argument("job")
    s.set_defaults(fn=cmd_cancel)
    s = sub.add_parser("bridge", help="run the bridge")
    s.add_argument("--once", action="store_true")
    s.add_argument("--no-git", action="store_true")
    s.add_argument("--interval", type=int, default=60)
    s.set_defaults(fn=cmd_bridge)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()

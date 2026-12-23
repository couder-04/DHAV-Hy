"""The steps the CLI and the bridge share: look at the servers, start what fits, follow what runs."""
import contextlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from . import config, jobs as J, plan as P, runner as R, slots as S
from .defaults import auto_bots, bots_memory_gib, load_defaults
from .transport import NotConnected, make_transport

ROOT = Path(__file__).resolve().parent.parent
TAIL = 200
BINARY = {".pt", ".pth", ".mp4", ".npz", ".npy", ".png", ".onnx", ".zip", ".gz"}


HEALTH_WINDOW = 10          # recent checks that count
HEALTHY_RATIO = 0.8         # share of them that must have worked for 'Healthy'
STALE_AFTER_S = 180         # no answer for this long: show what we knew, marked as old
UNREACHABLE_AFTER_S = 900   # no answer for this long: offline


class ServerHealth:
    """What the last few checks of one server say, so one failed check never turns a server 'offline'.

    Healthy      the last check worked and at least 80 % of the recent ones did
    Degraded     it answers, but flakily; or the last check failed but an answer came in the last 3 minutes
    Stale        no answer for 3 to 15 minutes: the board shows the last known state, marked old
    Unreachable  no answer for more than 15 minutes
    """

    def __init__(self):
        self.checks = []              # (time, ok) of the last HEALTH_WINDOW checks
        self.last_ok = None
        self.last_error = ""
        self.last_good = None         # (time, slots) from the last check that listed them

    def record(self, ok, error="", slots=None, now=None):
        now = time.time() if now is None else now
        self.checks = (self.checks + [(now, bool(ok))])[-HEALTH_WINDOW:]
        if ok:
            self.last_ok = now
            if slots is not None:
                self.last_good = (now, slots)
        else:
            self.last_error = str(error)[:160]

    def state(self, now=None):
        now = time.time() if now is None else now
        if not self.checks:
            return "Unknown"
        ratio = sum(1 for _, ok in self.checks if ok) / len(self.checks)
        if self.checks[-1][1]:
            return "Healthy" if ratio >= HEALTHY_RATIO else "Degraded"
        age = now - self.last_ok if self.last_ok else float("inf")
        return "Degraded" if age <= STALE_AFTER_S else "Stale" if age <= UNREACHABLE_AFTER_S else "Unreachable"

    def info(self, now=None):
        now = time.time() if now is None else now
        return {"state": self.state(now), "ok": sum(1 for _, ok in self.checks if ok), "of": len(self.checks),
                "last_ok_s": None if self.last_ok is None else round(now - self.last_ok), "error": self.last_error}


class Service:
    def __init__(self, servers=None, ledger=None, transports=None, repo=ROOT):
        self.servers = config.load_servers() if servers is None else servers
        self.ledger = ledger or J.Ledger()
        self.transports = transports or {}
        self.repo = Path(repo)
        self.names = config.load_names()
        self.health = {}              # server -> ServerHealth, kept for as long as this process runs

    def t(self, name):
        if name not in self.transports:
            self.transports[name] = make_transport(self.servers[name])
        return self.transports[name]

    def scan(self):
        """{server: [Slot] or the Exception that stopped us reading it}."""
        out = {}
        for name, srv in config.runnable(self.servers).items():
            h = self.health.setdefault(name, ServerHealth())
            try:
                out[name] = S.discover(srv, self.t(name))
                h.record(True, slots=out[name])
            except S.AtJobLimit as e:
                out[name] = e
                h.record(True)                  # the server answered; it just will not take more jobs
            except (NotConnected, RuntimeError, OSError) as e:
                out[name] = e
                h.record(False, error=e)
        return out

    def effective_scan(self, scan):
        """What to show people. A server whose last check failed keeps showing its last known slots while it is Degraded or Stale;
        only a server that has been silent for 15 minutes shows as unreachable. Never use this to decide where to start a job."""
        shown = {}
        for name, value in scan.items():
            h = self.health.get(name)
            if isinstance(value, Exception) and h is not None and h.last_good and not isinstance(value, S.AtJobLimit) \
                    and h.state() in ("Degraded", "Stale"):
                shown[name] = h.last_good[1]
            else:
                shown[name] = value
        return shown

    def health_report(self):
        return {name: h.info() for name, h in self.health.items()}

    def scan_nodes(self):
        """{server: [node rows]} for the Slurm servers that have one GPU node per slot."""
        out = {}
        for name, srv in config.runnable(self.servers).items():
            if srv.get("kind") != "slurm" or srv.get("slices"):
                continue
            try:
                out[name] = S.discover_nodes(srv, self.t(name))
            except (NotConnected, RuntimeError, OSError):
                pass        # the free-GPU table already says this server is unreachable
        return out

    def scan_cpu(self):
        out = {}
        for name, srv in config.runnable(self.servers).items():
            try:
                out[name] = S.discover_cpu(srv, self.t(name))
            except (NotConnected, RuntimeError, OSError) as e:
                out[name] = e
        return out

    def waiting_for(self, card):
        """Why a card that follows another job can't start yet. 'refuse: ...' means it never will."""
        source = card.get("after")
        if not source:
            return None
        first = self.ledger.by_source(source) or self.ledger.by_source(f"run:{source}")
        if first is None:
            return f"waiting for {source}"
        if first["state"] == "done":
            return None
        if first["state"] in J.FINAL:
            return f"refuse: {first['id']} ({source}) ended as {first['state']}"
        return f"waiting for {first['id']}"

    def plan(self, card, scan=None):
        if card.get("gpus", 1) == 0:
            scan = self.scan_cpu()
        scan = self.scan() if scan is None else scan
        need = P.vram_need(card, self.ledger.prior_peak(card))
        table = P.rows(card, scan, self.servers, need)
        return need, table, P.recommend(table)

    def start(self, job, scan=None):
        """Start one queued job if it fits somewhere. Tries the next-best place if a GPU fills up meanwhile."""
        card = job["card"]
        wait = self.waiting_for(card)
        if wait:
            refused = wait.startswith("refuse: ")
            self.ledger.set(job, state="refused" if refused else job["state"], note=wait.removeprefix("refuse: "))
            return False
        if job["state"] == "submitting":       # an earlier try may or may not have reached the server: find out before any new try
            settled = self.confirm_submission(job)
            if settled is not False:
                return bool(settled)
        cpu_job = card.get("gpus", 1) == 0
        scan = self.scan_cpu() if cpu_job else (self.scan() if scan is None else scan)
        need, table, _ = self.plan(card, scan)
        wanted = card.get("server") or "auto"
        order = sorted((r for r in table if r.ok and r.runnable and wanted in ("auto", r.server)), key=lambda r: r.hours or 0)
        if not order:
            self.ledger.set(job, note=P.explain_refusal(card, table, need))
            return False
        for row in order:
            srv = self.servers[row.server]
            transport = self.t(row.server)
            free = S.disk_free_gib(srv, transport)
            if free is not None and free < float(srv["min_disk_gib"]):
                self.ledger.set(job, note=f"{row.server}: only {free:.0f} GiB of disk or quota left, "
                                          f"and {srv['min_disk_gib']} GiB is the minimum")
                continue
            auto = card.get("bots") == P.AUTO
            defaults = load_defaults() if auto else None
            margin = float(srv["margin_gib"])
            units = int(card.get("gpus", 1) or 1) if srv.get("kind") == "slurm" else 1
            candidates = scan[row.server] if cpu_job else [s for s in scan[row.server] if s.units >= units
                          and (auto_bots(s.free_gib, margin, defaults) > 0 if auto else s.free_gib - margin >= (need or 0))]
            candidates.sort(key=lambda s: (-s.speed, not s.idle, -s.free_gib))
            for slot in candidates[:4 if srv["kind"] == "direct" else 1]:
                cuda = f"export CUDA_VISIBLE_DEVICES={slot.slot}" if srv["kind"] == "direct" else ""
                if cpu_job:
                    cuda = 'export CUDA_VISIBLE_DEVICES=""'
                bots = auto_bots(slot.free_gib, margin, defaults) if auto else None
                use = bots_memory_gib(bots, defaults) if auto else need
                if auto:
                    job["bots"] = bots
                # Written down before anything is sent: if the bridge dies or the connection drops from here on, the
                # ledger still says a submission with this token may exist, and it is looked up and never repeated blindly.
                self.ledger.set(job, state="submitting", submit_token=f"xt-{job['id']}-{int(time.time())}", server=row.server,
                                slot=slot.slot, need_gib=need, note="")
                try:
                    R.prepare(job, srv, transport, self.repo / card["code"], cuda)
                    got = R.launch(job, srv, transport, slot, use)
                except (RuntimeError, NotConnected, OSError) as e:
                    return self._after_failed_submission(job, srv, transport, row.server, e)
                if got["state"] == "conflict":
                    self.ledger.set(job, state="queued", submit_token=None, note=got["note"])
                    continue
                self.ledger.set(job, **got, note="", need_gib=need, started=time.time())
                return True
        return False

    def _after_failed_submission(self, job, srv, transport, server, error):
        """A submission raised. Ask the server whether it happened anyway. Only a clear 'no' puts the job back to queued."""
        try:
            found = R.reconcile(job, srv, transport)
        except (RuntimeError, NotConnected, OSError):
            self.ledger.set(job, note=f"{server}: not sure the job was submitted ({str(error)[:200]}); checking again before any new try")
            return False
        if found:
            self.ledger.set(job, state="running", note="", started=time.time(), **found)
            return True
        self.ledger.set(job, state="queued", submit_token=None, note=f"{server}: {str(error)[:300]}")
        return False

    def confirm_submission(self, job):
        """Settle a job left in 'submitting' (a lost connection, or a bridge restart). True: it is running. None: cannot tell
        yet, so do nothing. False: it never reached the server, and it is queued again."""
        srv = self.servers.get(job.get("server"))
        if not srv:
            self.ledger.set(job, state="queued", submit_token=None)
            return False
        try:
            found = R.reconcile(job, srv, self.t(job["server"]))
        except (RuntimeError, NotConnected, OSError) as e:
            self.ledger.set(job, note=f"checking {job['server']} for a job already submitted: {str(e)[:200]}")
            return None
        if found:
            self.ledger.set(job, state="running", note="", started=job.get("started") or time.time(), **found)
            return True
        self.ledger.set(job, state="queued", submit_token=None, note="")
        return False

    def follow(self, job):
        """Refresh one running job; collect its files when it ends."""
        srv = self.servers.get(job.get("server"))
        if not srv:
            return
        try:
            got = R.poll(job, srv, self.t(job["server"]))
        except (NotConnected, RuntimeError, OSError) as e:
            self.ledger.set(job, note=f"cannot reach {job['server']}: {e}")
            return
        self.ledger.set(job, **got)
        if got["state"] in J.FINAL:
            self.collect(job)
            R.release_gpu_hold(job, srv, self.t(job["server"]))
            from .drive import upload_job
            upload_job(self, job, srv)

    def collect(self, job):
        """Bring results to results/<job>. Files over 50 MB stay on the server: they do not belong in git."""
        srv = self.servers[job["server"]]
        dest = self.repo / "results" / job["id"]
        try:
            self.t(job["server"]).download(R.workspace(srv, job["id"]), dest)
        except (RuntimeError, NotConnected, OSError) as e:
            note = job.get("note", "")
            self.ledger.set(job, collected=False, note=note if "(results not fetched" in note else f"{note} (results not fetched: {str(e)[:150]}; will retry)".strip())
            return
        log = dest / "train.log"
        if log.exists():
            lines = log.read_text(errors="replace").splitlines()[-TAIL:]
            (dest / "train.log.tail.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            log.unlink()
        (dest / "job.json").write_text(json.dumps(self.public(job), indent=1), encoding="utf-8")
        self.redact_tree(dest)
        self.ledger.set(job, collected=True, note=re.sub(r"\s*\(results not fetched[^)]*\)", "", job.get("note") or "").strip())

    def uncollected(self):
        """Finished jobs whose results never came back (the connection failed during the download)."""
        return [j for j in self.ledger.jobs.values() if j["state"] in J.FINAL and j.get("collected") is False and j.get("server")]

    def redact(self, text):
        """No account, host or home folder in anything that gets pushed."""
        for srv in self.servers.values():
            s = srv.get("ssh") or {}
            for word in [s.get("user"), s.get("host"), *(srv.get("private_words") or [])]:
                if word:
                    text = text.replace(str(word), f"<{srv['name']}>")
        text = re.sub(r"/(home|data|DATA|scratch)/<[^/>]+>", "~", text)
        for name in self.names:     # whole names, so "Sai" leaves "Said" alone but catches "sai_run"
            text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", "<redacted>", text, flags=re.I)
        return text

    def redact_tree(self, folder, limit=2_000_000):
        """Every text file up to `limit` bytes that a job left behind goes through redact before it can be published."""
        for path in Path(folder).rglob("*"):
            if not path.is_file() or path.stat().st_size > limit or path.suffix in BINARY:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            clean = self.redact(text)
            if clean != text:
                path.write_text(clean, encoding="utf-8")

    def public(self, job):
        keep = ("id", "state", "note", "server", "slot", "need_gib", "bots", "created", "started", "result", "card")
        return {k: job.get(k) for k in keep}

    def cancel(self, job):
        if job.get("server"):
            R.cancel(job, self.servers[job["server"]], self.t(job["server"]))
        self.ledger.set(job, state="cancelled", note="cancelled by request")


def board(ledger, scan, health=None):
    """BOARD.md: what teammates see, with no server details."""
    lines = ["# GPU board", "", f"_Updated {time.strftime('%Y-%m-%d %H:%M %Z')}_", ""]
    if health:
        lines += ["## Servers", "", "| Server | Health | Recent checks | Last answer |", "|---|---|---|---|"]
        for name, h in health.items():
            age = "-" if h.get("last_ok_s") is None else f"{h['last_ok_s'] // 60} min ago" if h["last_ok_s"] >= 60 else f"{h['last_ok_s']} s ago"
            lines.append(f"| {name} | {h['state']} | {h['ok']}/{h['of']} worked | {age} |")
        lines.append("")
    lines += ["## Free GPUs", "",
             "| Server | GPU | Slot | Free VRAM (GiB) | Total (GiB) | Free units | Busy % |", "|---|---|---|--:|--:|--:|--:|"]
    for name, slots in scan.items():
        if isinstance(slots, Exception):
            lines.append(f"| {name} | unreachable: {str(slots)[:60]} | | | | | |")
            continue
        for s in slots:
            lines.append(f"| {name} | {s.gpu} | {s.slot} | {s.free_gib} | {s.total_gib} | {s.units} | {'' if s.util is None else int(s.util)} |")
    lines += ["", "## Jobs", "", "| Job | State | Server | Slot | Goal | Submitter | Note |", "|---|---|---|---|---|---|---|"]
    for j in sorted(ledger.jobs.values(), key=lambda x: x["id"], reverse=True)[:60]:
        note = (j.get("note") or "").replace("\n", " ").replace("|", "/")[:160]
        c = j["card"]
        lines.append(f"| {j['id']} | {j['state']} | {j.get('server', '')} | {j.get('slot', '')} | {c.get('goal', '')[:60]} | {c.get('submitter', '')} | {note} |")
    return "\n".join(lines) + "\n"


def snapshot(scan):
    return {n: ([s.row() for s in v] if not isinstance(v, Exception) else {"error": str(v), "limit": isinstance(v, S.AtJobLimit)})
            for n, v in scan.items()}


@contextlib.contextmanager
def clone_lock(repo, timeout=180):
    """One git write at a time in this clone. Several `pull --rebase` runs in one working tree leave it half-rebased,
    so a second submit (or the bridge) waits its turn instead."""
    gitdir = Path(repo) / ".git"
    path = (gitdir if gitdir.is_dir() else Path(repo)) / "xterra-submit.lock"
    handle = open(path, "a+")
    deadline = time.time() + timeout
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.time() > deadline:
                    raise SystemExit(f"Another submit in {repo} has held the git lock for {timeout} s. Try again in a minute.")
                time.sleep(0.2)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        handle.close()


def git(repo, *args, check=False):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=check)

"""One machine runs this. It carries job cards from GitHub to the servers and results back.
Teammates only ever talk to GitHub, so they need no passwords and can use any OS."""
import json
import time

from . import jobs as J
from .bench import public_jobs
from .service import board, git, snapshot


class Bridge:
    def __init__(self, service, use_git=True):
        self.s = service
        self.repo = service.repo
        self.use_git = use_git

    def ingest(self):
        """Every card in jobs/ becomes a job once. Editing a card makes a new job. A bad card is refused with reasons."""
        for path in sorted((self.repo / "jobs").glob("*.yaml")):
            rel = path.relative_to(self.repo).as_posix()
            try:
                card = J.load_card(path)
                errors = J.check_card(card, self.repo)
            except ValueError as e:
                card, errors = {"goal": rel}, [str(e)]
            if self.s.ledger.seen(rel, J.card_sha(card)):
                continue
            job = self.s.ledger.add(card, source=rel)
            if errors:
                self.s.ledger.set(job, state="refused", note="; ".join(errors))

    def controls(self):
        """A file control/cancel-<job>.txt cancels that job. The bridge removes the file."""
        for path in sorted((self.repo / "control").glob("cancel-*.txt")):
            job = self.s.ledger.jobs.get(path.stem.removeprefix("cancel-"))
            if job and job["state"] not in J.FINAL:
                self.s.cancel(job)
            path.unlink()

    def step(self):
        if self.use_git:
            with self.s_lock():
                git(self.repo, "pull", "--rebase", "--autostash", "-q")
        self.ingest()
        self.controls()
        for job in [j for j in self.s.ledger.open_jobs() if j["state"] in ("running", "pending")]:
            self.s.follow(job)
        scan = self.s.scan()
        for job in self.s.uncollected():        # results that did not come back last time
            self.s.collect(job)
        for job in [j for j in self.s.ledger.open_jobs() if j["state"] in ("queued", "submitting")]:
            if self.s.start(job, scan):
                scan = self.s.scan()    # what just started changes what is free
        shown = self.s.effective_scan(scan)            # starting jobs used the real scan above; people see the steadier view
        (self.repo / "BOARD.md").write_text(self.s.redact(board(self.s.ledger, shown, self.s.health_report())), encoding="utf-8")
        published = {"time": time.time(), "servers": snapshot(shown), "health": self.s.health_report(), "jobs": public_jobs(self.s.ledger)}
        try:
            published["cpu"] = snapshot(self.s.scan_cpu())
        except Exception:       # cpu_bench is extra: a bad CPU read must never stop the board from publishing
            pass
        try:
            published["nodes"] = self.s.scan_nodes()
        except Exception:       # the node table is extra too
            pass
        (self.repo / "gpus.json").write_text(self.s.redact(json.dumps(published, indent=1)), encoding="utf-8")
        if self.use_git:
            self.publish()

    def publish(self):
        with self.s_lock():
            self._publish()

    def s_lock(self):
        from .service import clone_lock
        return clone_lock(self.repo)

    def _publish(self):
        for path in ("BOARD.md", "gpus.json", "results", "control"):    # one missing path must not block the rest
            if (self.repo / path).exists():
                git(self.repo, "add", path)
        if git(self.repo, "diff", "--cached", "--quiet").returncode == 0:
            return
        git(self.repo, "commit", "-q", "-m", "bridge: board and results")
        for _ in range(3):
            if git(self.repo, "push", "-q").returncode == 0:
                return
            git(self.repo, "pull", "--rebase", "--autostash", "-q")


def loop(bridge, interval=60):
    while True:
        try:
            bridge.step()
        except Exception as e:  # noqa: BLE001 - one bad pass must not stop the bridge
            print(f"[bridge] {type(e).__name__}: {e}", flush=True)
        time.sleep(interval)

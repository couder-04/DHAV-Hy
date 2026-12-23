"""Dependency scheduler for S2 job 1 (contract E, test plan section 21): a task starts as soon as the tasks it needs
have passed; independent tasks run at the same time; a failure blocks only its scope; R runs last, always.

Resources
  CPU pool   cores from os.sched_getaffinity, minus cpu_reserve_per_gpu per card (GPU worker threads, loaders)
  GPU queue  one queue over N cards; each card holds 1.0 of work, a run takes 1 / packing number (PK0, then PK);
             the slowest task first (cost from measured updates/s once S1A has run); EX only on idle capacity and
             only as complete seed rounds, and only if the round still fits before the walltime
States: PENDING -> RUNNING -> PASS | FAIL; PENDING -> BLOCKED (a need failed in a scope that reaches this task, or an
ALL stop) | MASKED (its arm is masked) | CANCELLED (stop, or no time left). Each terminal task writes
tasks/<key>/DONE.json; a resumed job takes PASS records whose fingerprint matches and runs the rest.
Files: state.json, masks.json, events.jsonl, gpu_use.json (busy intervals, idle seconds by cause), status.html.
"""
import hashlib
import json
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

from deep.training.job import tasks as TK

TERMINAL = ("PASS", "FAIL", "BLOCKED", "MASKED", "CANCELLED")
EPS = 1e-9


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)


def cpu_pool(rules, n_gpus):
    """Cores this process may use, minus the reserve for the GPU workers (at least 1)."""
    n = len(os.sched_getaffinity(0))
    return max(1, n - int(rules.get("cpu_reserve_per_gpu", 0)) * n_gpus)


class Call:
    """What one running task sees: the shared context, its card, its folder, the stop flag."""

    def __init__(self, sched, task, gpu, cpus):
        self.ctx, self.task, self.gpu, self.cpus = sched.ctx, task, gpu, cpus
        self.dir = sched.task_dir(task.key)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stop = sched.stop_event
        self._sched = sched

    def device(self):
        if self.ctx.rules.get("device") == "cpu" or self.gpu is None:
            return "cpu"
        return f"cuda:{self.gpu}"

    def note_run(self, run_dir):
        self._sched.run_dirs[self.task.key] = str(run_dir)

    def log(self, msg):
        self._sched.event("log", self.task.key, msg=str(msg))


class Scheduler:
    def __init__(self, tasks, ctx, cpus=None, poll=0.05, resume=True, status_every=None, clock=time.time):
        self.ctx = ctx
        ctx.sched = self
        self.tasks = {}
        self.order = []
        self.clock = clock
        self.poll = poll
        self.stop_event = threading.Event()
        self.stop_reason = None
        self.lock = threading.RLock()
        self.cpus = int(cpus or cpu_pool(ctx.rules, len(ctx.gpus)))
        self.cpu_used = 0
        self.gpu_used = {g: 0.0 for g in ctx.gpus}
        self.running = {}                       # future -> (task, gpu, weight, cpus, start)
        self.retries = {}
        self.run_dirs = {}
        self.intervals = []                     # (gpu, key, start, end, weight)
        self.idle = {}                          # cause -> card-seconds of free capacity
        self.used_s = 0.0
        self.t_last = None
        self.status_every = status_every if status_every is not None else float(ctx.rules.get("status_every_s", 30))
        self.t_status = 0.0
        self.resumed = []
        self.dirty, self.t_saved = True, 0.0
        self.save_every = float(ctx.rules.get("save_every_s", 1.0))
        (ctx.out / "tasks").mkdir(parents=True, exist_ok=True)
        for t in tasks:
            self.add(t)
        if resume:
            self._resume()

    # ------------------------------------------------------------------ bookkeeping
    def add(self, t):
        if t.key in self.tasks:
            return False
        self.tasks[t.key] = t
        self.order.append(t.key)
        self.ctx.state[t.key] = "PENDING"
        self.retries[t.key] = int(t.retries)
        return True

    def task_dir(self, k):
        return self.ctx.out / "tasks" / TK.safe(k)

    def fingerprint(self, t):
        body = json.dumps([t.key, t.id, self.ctx.rules.get("_sha256"), t.params], sort_keys=True, default=str)
        return hashlib.sha256(body.encode()).hexdigest()[:20]

    def event(self, kind, k=None, **kw):
        rec = {"t": round(self.clock() - self.ctx.t0, 3), "kind": kind, "task": k, **kw}
        with self.lock, open(self.ctx.out / "events.jsonl", "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def _save(self):
        atomic_json(self.ctx.out / "state.json", {"state": self.ctx.state, "stop": self.stop_reason,
                                                  "resumed": self.resumed, "cpus": self.cpus, "gpus": self.ctx.gpus})
        atomic_json(self.ctx.out / "masks.json", self.ctx.masks)
        atomic_json(self.ctx.out / "gpu_use.json", self.gpu_use())

    def gpu_use(self):
        now = self.clock()
        iv = [list(x) for x in self.intervals]
        for fut, (t, g, w, c, st) in list(self.running.items()):
            if t.resource == "gpu":
                iv.append([g, t.key, st, None, w])
        wall = (now - self.ctx.t0) * len(self.ctx.gpus)
        idle = dict(self.idle)
        rest = wall - self.used_s - sum(idle.values())
        if rest > 1e-3:                                # before the first tick and after the loop (R, shutdown)
            idle["outside the scheduler loop (start, R)"] = rest
        return {"intervals": [[g, k, round(a - self.ctx.t0, 3), None if b is None else round(b - self.ctx.t0, 3), w]
                              for g, k, a, b, w in iv],
                "used_card_s": round(self.used_s, 3), "idle_card_s": {k: round(v, 3) for k, v in idle.items()},
                "wall_card_s": round(wall, 3), "n_gpus": len(self.ctx.gpus)}

    def _resume(self):
        """Take PASS records with a matching fingerprint; re-apply their masks and packing; spawn what they spawn."""
        changed = True
        while changed:
            changed = False
            for k in list(self.order):
                t = self.tasks[k]
                if t.finally_ or self.ctx.state[k] != "PENDING":
                    continue
                p = self.task_dir(k) / "DONE.json"
                if not p.exists():
                    continue
                try:
                    rec = json.load(open(p))
                except (OSError, json.JSONDecodeError):
                    continue
                if rec.get("status") != "PASS" or rec.get("fp") != self.fingerprint(t):
                    continue
                self.ctx.state[k] = "PASS"
                self.ctx.results[k] = rec.get("result", {})
                self._absorb(t, self.ctx.results[k])
                self.resumed.append(k)
                if t.spawn:
                    for nt in t.spawn(self.ctx):
                        changed |= self.add(nt)
        if self.resumed:
            self.event("resume", n=len(self.resumed))

    def _absorb(self, t, res):
        """Side effects of a result: head masks it reports, packing number, measured speed."""
        for scope, d in (res.get("masks") or {}).items():
            if scope in self.ctx.masks and isinstance(d, dict):
                self.ctx.masks[scope].update(d)
        if isinstance(res.get("pack"), dict):
            self.ctx.pack.update({k: v for k, v in res["pack"].items() if k in ("per_gpu", "per_arm", "slowdown")})
        if t.id == "S1A" and res.get("ups"):
            self.ctx.measured_ups[t.arm] = float(res["ups"])

    # ------------------------------------------------------------------ dependency logic
    def live_gpus(self):
        return [g for g in self.ctx.gpus if str(g) not in self.ctx.masks["devices"]]

    def cause(self, dep):
        """Why a finished need did not pass, as {scope, gpu, arms}: its own failure, or the root cause it was
        BLOCKED or MASKED by. None for a pass."""
        st = self.ctx.state.get(dep)
        d, r = self.tasks.get(dep), self.ctx.results.get(dep, {})
        if st == "FAIL":
            scope = r.get("_scope", d.scope)
            return {"scope": scope, "gpu": d.gpu if d.gpu is not None else r.get("_gpu"),
                    "arms": [a for a in (r.get("arms") or [d.arm]) if a is not None]}
        if st == "MASKED":
            return {"scope": "ARM", "arms": [d.arm]}
        if st in ("BLOCKED", "CANCELLED"):
            return r.get("_cause") or {"scope": "ALL"}
        return None

    def satisfied(self, dep, t):
        """True: this need lets t run; False: it never will; None: not finished yet. A failure (or a block that
        comes from one) reaches t only inside its scope: ARM -> the same arm, DEVICE -> a task pinned to that card,
        HEAD / FALLBACK / NONE -> never, ALL / PROCESS -> always."""
        st = self.ctx.state.get(dep)
        if st is None:
            return False
        if st == "PASS":
            return True
        if st in ("PENDING", "RUNNING"):
            return None
        c = self.cause(dep)
        scope = c.get("scope")
        if scope in ("HEAD", "FALLBACK", "NONE"):
            return True
        if scope == "ARM":
            return bool(c.get("arms")) and (t.arm is None or t.arm not in c["arms"])
        if scope == "DEVICE":
            return t.gpu is None or t.gpu != c.get("gpu")
        return False

    def _resolve(self, t):
        """'ready', 'wait', or ('BLOCKED' | 'MASKED' | 'CANCELLED', reason)."""
        m = self.ctx.masks
        if t.real_data and m["all"] and not t.finally_:
            return ("BLOCKED", f"ALL stop: {', '.join(m['all'])}", {"scope": "ALL"})
        if t.arm is not None and t.arm in m["arms"]:
            return ("MASKED", f"arm {t.arm}: {m['arms'][t.arm]}", {"scope": "ARM", "arms": [t.arm]})
        for dep in t.needs:
            s = self.satisfied(dep, t)
            if s is False:
                return ("BLOCKED", f"need {dep} {self.ctx.state.get(dep, 'missing')}",
                        self.cause(dep) if dep in self.tasks else {"scope": "ALL"})
            if s is None:
                return "wait"
        for dep in t.after:
            if dep in self.ctx.state and self.ctx.state[dep] not in TERMINAL:
                return "wait"
        if t.resource == "gpu":
            live = self.live_gpus()
            if not live or (t.gpu is not None and t.gpu not in live):
                return ("BLOCKED", "no live GPU" if not live else f"GPU {t.gpu} out",
                        {"scope": "ALL"} if not live else {"scope": "DEVICE", "gpu": t.gpu})
        if t.priority < 0 and not self._ex_open(t):
            return "wait"
        return "ready"

    def _ex_scan(self):
        """Once per tick: is any E1 still pending, and the lowest EX round still pending."""
        e1, low = False, None
        for k in self.order:
            if self.ctx.state[k] != "PENDING":
                continue
            o = self.tasks[k]
            if o.id == "E1":
                e1 = True
            elif o.id == "EX" and o.params.get("variant") == "ex" and o.seed is not None:
                low = o.seed if low is None else min(low, o.seed)
        self._ex = (e1, low)

    def _ex_open(self, t):
        """EX: only after every E1 has started, round r only after every task of round r-1 started, and only if the
        task still fits before the walltime minus the margin."""
        e1, low = getattr(self, "_ex", (False, None))
        if e1:
            return False
        if t.params.get("variant") == "ex" and low is not None and t.seed is not None and t.seed > low:
            return False
        return self.time_left() - t.cost_s(self.ctx) * self.slowdown() >= 0

    def time_left(self):
        r = self.ctx.rules
        return self.ctx.t0 + float(r["walltime_s"]) - float(r.get("ex_margin_s", 0)) - self.clock()

    def slowdown(self):
        return float(self.ctx.pack.get("slowdown", 1.0))

    def weight(self, t):
        if t.exclusive:
            return 1.0
        return float(t.weight) if t.weight is not None else 1.0 / self.ctx.pack_n(t.arm)

    def _cpus_for(self, t):
        if t.resource == "none" or t.cpus == 0:
            return 0
        if t.cpus == "spare":
            share = float(self.ctx.rules.get("spare_share", 0.5))
            return max(1, min(self.cpus - self.cpu_used, int(self.cpus * share)))
        return max(1, min(int(t.cpus), self.cpus))

    def _pick_gpu(self, t, w):
        live = self.live_gpus()
        cand = [t.gpu] if t.gpu is not None else live
        free = [(1.0 - self.gpu_used[g], g) for g in cand if g in live and 1.0 - self.gpu_used[g] >= w - EPS]
        if t.exclusive:
            free = [(f, g) for f, g in free if f >= 1.0 - EPS]
        if not free:
            return None
        return max(free, key=lambda x: (x[0], -x[1]))[1]

    # ------------------------------------------------------------------ running
    def stop(self, reason="stop"):
        """Called from the SIGTERM handler: no new task starts; running tasks get the stop flag; R still runs."""
        if not self.stop_event.is_set():
            self.stop_reason = reason
            self.stop_event.set()

    def _launch(self, pool, t, gpu, w, c):
        call = Call(self, t, gpu, c)
        st = self.clock()
        self.ctx.state[t.key] = "RUNNING"
        self.cpu_used += c
        if t.resource == "gpu":
            self.gpu_used[gpu] += w
        self.event("start", t.key, gpu=gpu, weight=w, cpus=c)
        fut = pool.submit(self._call, t, call)
        self.running[fut] = (t, gpu, w, c, st)

    @staticmethod
    def _call(t, call):
        if t.fn is None:
            raise TK.NotWired(f"{t.id}: no callable")
        res = t.fn(call, t)
        return res if isinstance(res, dict) else {"ok": bool(res) if res is not None else True}

    def _finish(self, fut):
        t, gpu, w, c, st = self.running.pop(fut)
        en = self.clock()
        self.cpu_used -= c
        if t.resource == "gpu":
            self.gpu_used[gpu] = max(0.0, self.gpu_used[gpu] - w)
            self.intervals.append((gpu, t.key, st, en, w))
        try:
            res = fut.result()
            err = None
        except Exception as e:                        # noqa: BLE001 - every failure is a task result
            res, err = None, e
        if err is not None and self.stop_event.is_set():
            self._mark(t, "CANCELLED", f"stopped while running ({self.stop_reason}): {type(err).__name__}: {err}")
            self.ctx.results[t.key]["_s"] = round(en - st, 3)
            return
        if err is not None:
            transient = not isinstance(err, TK.NotWired)
            if transient and self.retries.get(t.key, 0) > 0 and not self.stop_event.is_set():
                self.retries[t.key] -= 1
                self.ctx.state[t.key] = "PENDING"
                self.event("retry", t.key, error=repr(err))
                return
            res = {"ok": False, "error": f"{type(err).__name__}: {err}",
                   "trace": traceback.format_exception(type(err), err, err.__traceback__)[-3:],
                   "not_wired": isinstance(err, TK.NotWired)}
        res["_s"] = round(en - st, 3)
        if gpu is not None:
            res["_gpu"] = gpu
        self._absorb(t, res)
        if res.get("ok", True):
            self.ctx.state[t.key] = "PASS"
        else:
            self.ctx.state[t.key] = "FAIL"
            res["_scope"] = res.get("scope", t.scope)
            self._apply_scope(t, res)
        self.ctx.results[t.key] = res
        self._done_record(t, res)
        self.event("end", t.key, status=self.ctx.state[t.key], scope=res.get("_scope"), s=res["_s"],
                   error=res.get("error"))
        if t.spawn:
            try:
                for nt in t.spawn(self.ctx):
                    if self.add(nt):
                        self.event("spawn", nt.key, by=t.key)
            except Exception as e:                    # noqa: BLE001
                self.event("spawn_error", t.key, error=repr(e))

    def _apply_scope(self, t, res):
        m, why = self.ctx.masks, f"{t.key}: {res.get('error') or 'failed its pass rule'}"[:300]
        scope = res["_scope"]
        if scope == "ALL":
            m["all"][t.key] = why
        elif scope == "DEVICE":
            g = t.gpu if t.gpu is not None else res.get("_gpu")
            m["devices"][str(g)] = why
        elif scope == "ARM":
            for a in res.get("arms") or [t.arm]:
                if a is not None:
                    m["arms"][a] = why
        elif scope == "HEAD":
            for h in res.get("heads") or t.params.get("heads", []):
                m["heads"][h] = why
        elif scope == "FALLBACK":
            m["fallbacks"][t.key] = res.get("fallback", {})
            if t.id in ("PK0", "PK"):
                self.ctx.pack["per_gpu"] = 1

    def _done_record(self, t, res):
        atomic_json(self.task_dir(t.key) / "DONE.json",
                    {"key": t.key, "id": t.id, "status": self.ctx.state[t.key], "fp": self.fingerprint(t),
                     "result": res})

    def _mark(self, t, state, why, cause=None):
        self.ctx.state[t.key] = state
        self.ctx.results[t.key] = {"ok": False, "reason": why, "_cause": cause or {"scope": "ALL"}}
        self.event(state.lower(), t.key, reason=why)

    def _account(self):
        """Card-seconds since the last tick: busy share, and free share by cause."""
        now = self.clock()
        if self.t_last is None:
            self.t_last = now
            return
        dt, self.t_last = now - self.t_last, now
        pend = [self.tasks[k] for k in self.order if self.ctx.state[k] == "PENDING" and self.tasks[k].resource == "gpu"]
        ready = {t.key for t in getattr(self, "_ready", [])}
        for g in self.ctx.gpus:
            used = min(1.0, self.gpu_used[g])
            self.used_s += used * dt
            free = (1.0 - used) * dt
            if free <= 0:
                continue
            if str(g) in self.ctx.masks["devices"]:
                cause = "device failed"
            elif self.stop_event.is_set():
                cause = "stopping"
            elif not pend:
                cause = "no GPU work left"
            elif any(t.key in ready for t in pend):
                cause = "packing or exclusive wait"
            elif all(t.priority < 0 for t in pend):
                cause = "EX held (round or walltime)"
            else:
                cause = "waiting on dependencies"
            self.idle[cause] = self.idle.get(cause, 0.0) + free

    def progress(self):
        """For telemetry: GPU work left (s at solo speed), projected finish (s from now), live updates/s."""
        left = sum(self.tasks[k].cost_s(self.ctx) for k in self.order
                   if self.ctx.state[k] in ("PENDING", "RUNNING") and self.tasks[k].resource == "gpu")
        cap = max(1, len(self.live_gpus())) * max(1, self.ctx.pack_n())
        ups, n_run = 0.0, 0
        for fut, (t, g, w, c, st) in list(self.running.items()):
            if t.resource == "gpu" and t.key in self.run_dirs:
                rows = TK.metrics(self.run_dirs[t.key])
                if rows:
                    ups += float(rows[-1].get("ups") or 0.0)
                    n_run += 1
        return {"gpu_work_left_s": round(left, 1), "projected_finish_s": round(left * self.slowdown() / cap, 1),
                "ups": round(ups, 2), "gpu_runs": n_run,
                "running": sum(1 for s in self.ctx.state.values() if s == "RUNNING"),
                "pending": sum(1 for s in self.ctx.state.values() if s == "PENDING")}

    def _status(self, force=False):
        """The live page, drawn in its own thread (never holds up a launch); force = now, in this thread."""
        now = self.clock()
        if self.status_every <= 0 or (not force and now - self.t_status < self.status_every):
            return
        th = getattr(self, "_status_th", None)
        if th is not None and th.is_alive():
            if not force:
                return
            th.join()
        self.t_status = now

        def draw():
            try:
                from deep.training.job import report
                report.write_status(self.ctx)
            except Exception as e:                    # noqa: BLE001 - a broken page never stops the job
                self.event("status_error", error=repr(e))
        if force:
            draw()
        else:
            self._status_th = threading.Thread(target=draw, daemon=True, name="s2status")
            self._status_th.start()

    def run(self):
        """Run until every task is terminal (or the stop flag), then the finally tasks (R). Returns the states."""
        n_threads = self.cpus + len(self.ctx.gpus) * int(self.ctx.rules["pack"].get("max_per_gpu", 8)) + 8
        self.event("job_start", cpus=self.cpus, gpus=self.ctx.gpus)
        pool = ThreadPoolExecutor(n_threads, thread_name_prefix="s2task")
        try:
            self._loop(pool)
        finally:
            self._final(pool)
            pool.shutdown(wait=False, cancel_futures=True)
        return dict(self.ctx.state)

    def _loop(self, pool):
        while True:
            if self.stop_event.is_set():
                return
            with self.lock:
                self._account()
                progressed = self._tick(pool)
                self.dirty |= progressed
                if self.dirty and self.clock() - self.t_saved >= self.save_every:
                    self._save()
                    self.dirty, self.t_saved = False, self.clock()
            self._status()
            normal = [k for k in self.order if not self.tasks[k].finally_]
            if self.stop_event.is_set():
                return
            if all(self.ctx.state[k] in TERMINAL for k in normal):
                return
            if not self.running and not progressed:
                self._deadlock(normal)
                continue
            if self.running:
                done, _ = wait(list(self.running), timeout=self.poll, return_when=FIRST_COMPLETED)
                with self.lock:
                    for f in done:
                        self._finish(f)
                    self.dirty |= bool(done)
            else:
                time.sleep(self.poll)

    def _tick(self, pool):
        """Resolve pending tasks; launch what fits. Returns True if any state changed."""
        changed = False
        ready = []
        self._ex_scan()
        for k in list(self.order):
            t = self.tasks[k]
            if self.ctx.state[k] != "PENDING" or t.finally_:
                continue
            r = self._resolve(t)
            if r == "ready":
                ready.append(t)
            elif r != "wait":
                self._mark(t, *r)
                changed = True
        self._ready = ready
        if self.stop_event.is_set():                  # stopping: resolve states, start nothing new
            return changed
        cpu_ready = [t for t in ready if t.resource != "gpu"]
        gpu_ready = sorted((t for t in ready if t.resource == "gpu"),
                           key=lambda t: (-t.priority, -t.cost_s(self.ctx), t.key))
        for t in cpu_ready:
            c = self._cpus_for(t)
            if c == 0 or self.cpu_used + c <= self.cpus:
                self._launch(pool, t, None, 0.0, c)
                changed = True
        for t in gpu_ready:
            if t.priority < 0 and any(o.priority >= 0 for o in gpu_ready if self.ctx.state[o.key] == "PENDING"):
                continue
            w = self.weight(t)
            g = self._pick_gpu(t, w)
            if g is not None:
                self._launch(pool, t, g, w, 0)
                changed = True
        return changed

    def _deadlock(self, normal):
        """Nothing runs and nothing can start: EX that cannot fit are CANCELLED, anything else BLOCKED."""
        left = [k for k in normal if self.ctx.state[k] == "PENDING"]
        for k in left:
            t = self.tasks[k]
            self._mark(t, "CANCELLED" if t.priority < 0 else "BLOCKED",
                       "no time left before the walltime" if t.priority < 0 else "deadlock: needs never finish")

    def _final(self, pool):
        """After the loop (normal end, stop flag, or an error): wait up to stop_grace_s for running tasks, cancel the
        rest, then run the finally tasks (R) on their own."""
        grace = float(self.ctx.rules.get("stop_grace_s", 60))
        t_end = self.clock() + grace
        while self.running and self.clock() < t_end:
            done, _ = wait(list(self.running), timeout=min(1.0, max(0.01, t_end - self.clock())),
                           return_when=FIRST_COMPLETED)
            with self.lock:
                for f in done:
                    self._finish(f)
                self._account()
        with self.lock:
            for fut, (t, g, w, c, st) in list(self.running.items()):
                self.running.pop(fut)
                if t.resource == "gpu":
                    self.gpu_used[g] = max(0.0, self.gpu_used[g] - w)
                    self.intervals.append((g, t.key, st, self.clock(), w))
                self._mark(t, "CANCELLED", f"still running at stop ({self.stop_reason})")
            for k in self.order:
                if self.ctx.state[k] == "PENDING" and not self.tasks[k].finally_:
                    self._mark(self.tasks[k], "CANCELLED", f"not started before stop ({self.stop_reason})"
                               if self.stop_reason else "not started")
            self.ctx.partial = bool(self.stop_reason)
            self._save()
        for k in self.order:
            t = self.tasks[k]
            if not t.finally_:
                continue
            call = Call(self, t, None, 1)
            self.ctx.state[k] = "RUNNING"
            st = self.clock()
            try:
                res = self._call(t, call)
            except Exception as e:                    # noqa: BLE001
                res = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=4)}
            res["_s"] = round(self.clock() - st, 3)
            self.ctx.state[k] = "PASS" if res.get("ok", True) else "FAIL"
            self.ctx.results[k] = res
            self._done_record(t, res)
            self.event("end", k, status=self.ctx.state[k], error=res.get("error"))
        with self.lock:
            self._save()
        self._status(force=True)
        self.event("job_end", stop=self.stop_reason)

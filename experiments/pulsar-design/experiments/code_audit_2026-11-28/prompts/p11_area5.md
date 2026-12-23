Do not use any tools or run any commands. Everything you need is in this message. Answer directly.

# Read-only code audit of the S2 round 2 job (28 Nov 2026)

You are auditing Python code that is running RIGHT NOW on a GPU cluster (job 812964, 2 x A100, 99 training runs
plus data collection on 32 CPU cores). The files below are an exact copy of that code (`COMMIT`:
`4b2aa6e+round2-batched-uncommitted diff:ea4295132ac7 + mps/probe 0600`). Only the pasted files are available; say
when a finding depends on code you cannot see.

## What the code is meant to do (brief text follows below)
- Stage 2 ("S2") is a guesser: from the robot's 60-number frames at 50 Hz it predicts 53 hidden world quantities
  (42 continuous as Gaussian mu, sigma; 11 yes/no as Bernoulli), trained with Gaussian NLL / cross-entropy.
- Round 2: bases tcn_store, tcn, lru; switches W1-W9, one per run, 3 seeds; controls K1 (oracle input), K2
  (shuffled labels), K5 (attn_full ceiling). 12 s episodes STITCHED into sequences of random length 24-60 s with the
  network state carried across seams; truncated backprop in 12 s chunks (D29). Robot values (payload, payload_z,
  motor, battery_r, bus_sag, cmd_delay_ms, obs_delay_ms, tick_s) scored only within one episode, never across a seam
  (D30). An update = 8 stitched sequences, batched on the GPU. Up to 3 runs per GPU with NVIDIA MPS. Collection of
  new data on spare CPUs.
- Known and already handled (do not report again): W2 surprise-reset threshold 3/sqrt(P) is mis-scaled and W2 is
  removed from round 2; one-at-a-time sequences were replaced by batching; collection `--episodes` divisibility and
  missing PyYAML were fixed.

## What to look for (in order of importance)
1. Bugs that silently change the numbers: wrong maths vs the brief, sign or unit errors, off-by-one in time or ticks,
   state not carried / wrongly carried across seams or chunks, padding or masks that let padded ticks into the loss or
   the score, label leaks (future or truth information reaching the inputs), train/val/test leaks between splits,
   batching that mixes sequences, RNG/seed reuse that makes "3 seeds" not independent, scaler fitted on the wrong set.
2. Silent failures: exceptions swallowed, exit code 0 on failure, endless retries, NaN/inf not caught, a run reported
   DONE when it is not, files overwritten by parallel processes, non-atomic writes.
3. Resource waste on the cluster: idle GPU, CPU oversubscription (BLAS threads x processes), memory growth.
Do NOT report style, naming, docstrings or formatting.

## Output format (Markdown, nothing else)
For each finding:
### F<n> [HIGH|MEDIUM|LOW] <one-line claim>
- Where: `path:line` (exact)
- What happens: the concrete failure, with a worked example (inputs -> wrong output)
- Evidence: the code lines quoted (short)
- How to confirm: one command or test that would show it
- Confidence: high / medium / low
End with "Checked and fine": the main things you verified as correct, one line each.
If nothing is real in your files, say so. Precision matters more than count: a false alarm costs a GPU day.

## Brief text
# Brief: S2 round 2 — switches on three bases, in parallel, plus new data on spare CPUs (design, 26 Nov 2026)

Decisions behind it: D24-D32 in design/LEDGER.md; design record design/stages/02-s2-final-design.md (steps 1-6).
For the implementer in `deep`: pipeline code, tests, then one job. Follow deep/STYLE.md; golden tests stay equal
for the old paths; every new thing behind a flag. Ask the user before submitting.

## A. Code (each with a test)
1. Stitched training and validation (brief_s2_stitching.md, D29, D30).
2. Switches (each a config flag, off by default):
   - W1 store leak `P <- lam P + w`, `b <- lam b + w z`, `lam = e^(-dt / 12 s)` on stores feeding ground heads (grip,
     rolling, resistance, sinkage, slope, side_slope, stickiness); for lru: gate floor `a_t <= e^(-dt / 12 s)` on units
     feeding those heads (design note: proposed mapping).
   - W2 surprise reset: per store, if `abs(z - b/P) > 3 / sqrt(P)` then `P <- P / 4`, `b <- b / 4`. **Changed by D34 (27 Nov): not run in round 2; in round 3 the test is `abs(z - b/P) > 3 sqrt(1/w + 1/P)`; see question_w2_2026-11-27.md.**
   - W3 fast + slow store per constant (fast lam = e^(-dt / 2 s)); the head reads both.
   - W4 one store per named constant (store k feeds head k only).
   - W5 `age_mode`: `capped_12s` (log(1 + min(t, 12))) and `none`; the screen's mode stays the default.
   - W6 physics inputs: leg-FK speed (fix the step 2 formula: joint angles relative to the default pose, signs),
     slip `r w - v` per wheel, step probe d_fr / d_lr; all from the 60 numbers only.
   - W7 driver adversary: a 2-layer judge on the trunk features predicts the driver id; gradient reversal with
     lambda 0.1; training drivers only.
   - W8 tick_s floor 0.0001 s.
   - W9 dropout 0.1 on trunk features, one mask per sequence.
3. Collector changes for round 3 data (flags): matched worlds (each world seed driven by K drivers, K = 3), exciting
   segments (hard brake, wheel spin, action steps, 1.5 s standstills) mixed into commands, OU noise on actions
   (sigma 0.1 of the action scale, tau 0.2 s), more mid-run patch changes, and robot values carried across stitched
   seams where a world is reused. Defaults unchanged.

## B. The job (one node, rpgpu009 or as the user says; 48 CPUs, 2 x A100 80 GB; see B3)
- Matrix: tcn_store {base, W1..W9}, tcn {base, W5..W9}, lru {base, W1(gate floor), W5..W9}; 3 seeds = 69 runs;
  69,660 updates each (3x, D31); same sampler order per seed for every config.
- Pack as many runs per GPU as fit without slowing each below ~70 % of its alone speed (measure in a smoke stage);
  slowest first.
- Reserve cores for the data loaders; run the round 3 collection on the remaining cores (~32) in the same job, into a
  new folder; it must not slow the training below the same 70 % line.
- After each run: the standard tables (D26: prior, baselines, K2, per-head gains, c_k) and the step 4 scorer with the
  seam and long-run slices; the 2-SE rule per switch vs its base on 3 seeds.

## B2. Controls in the same job (user, 26 Nov 22:45)
K1 (true values as extra inputs) and K2 (labels from another episode) once per base x 3 seeds, K5 (attn_full,
3x updates) x 3 seeds: 21 runs, scored like the others (brief_s2_ceilings.md task 3; formulas in
design/stages/02-s2-final-design.md, step 2 appendix).

## B3. Both GPUs full, CPUs collecting, spare room filled (user, 26 Nov 23:00; one node, corrected 23:10)
The user: max both GPUs of the one node, collect data on its CPUs at the same time, and add more useful
experiments **only if** VRAM / RAM / cores are left over. We have one node with two GPUs, not two nodes.
- **Split of the 90 runs** (69 + 21 controls) over the two GPUs by GPU time, not by count: one shared queue,
  slowest runs first, both GPUs busy from the start; rebalance after the smoke stage if one GPU would finish much
  later.
- **Packing** as in B (each run >= ~70 % of its alone speed); measure GPU memory, GPU use and step speed per GPU in
  the smoke stage and write them to the log.
- **CPUs:** loaders first, then round 3 collection on the rest (~32 cores), same 70 % line; RAM kept under ~85 %.
- **Fill queue** — starts only after every main run is placed and room is measured; any item that would push a main
  run below the 70 % line, or RAM above 85 %, waits; stop starting new fill items when the main runs are within
  ~1 h of the job's end. In this order (the user may strike or reorder any item before the job):
  1. Seeds 3 and 4 for every config whose 3-seed result is within 2 SE of its base (turns "unclear" into a verdict).
  2. The other arms the user named, base only on the stitched data, 3 seeds: tok, lru_wide, mtgru.
  3. lru base at 6x updates (it was still improving at the end of the screen).
  4. Long-run stress check: every finished checkpoint streamed over 60 s stitched val_score sequences; log the
     state norm per 1 s and the gain per 12 s block (D29 risk check).
  5. CPU only: the report module and the step 4 scorer on each finished run, as soon as it finishes.
  Fill results go into the same report, marked "fill", and never replace a main run.

## C. Report (REPORTS.md)
Per base and switch: gains on val_score and on the held-out driver, the seam / grip-change / long-run slices, wins by
the 2-SE rule; runs done / failed; GPU memory, GPU use and packing per GPU; fill items run or skipped (and why); collection: episodes per hour, total, checks. No verdicts.

# Brief: S2 training on stitched 24-60 s sequences (design session, 26 Nov 2026, decision D29)

For the implementer in `deep` (pipeline code); follow deep/STYLE.md; golden tests stay equal for the unstitched
path; ask the user before any job. Design choices below are decided (D29) unless marked open.

1. **Sampler**: build training sequences by concatenating whole train episodes (same split, same cleaning) to a
   random total length U[24, 60] s; never mix train with validation episodes; record per tick the sequence id, the
   episode id and `seam_age_s` (time since the last seam). Keep the 12 s path as the default (flag `--stitch`).
2. **State**: carry the recurrent / store / fade state across seams (no reset at a seam; reset only at a sequence
   start). Truncated backprop in chunks of 12 s with the state carried (detached) between chunks.
3. **Age input**: keep the current behaviour as a flag; add `age_mode` with `capped_12s` and `none` (open: which
   one the screen uses; the design session decides after seeing both cost nothing).
4. **Validation**: stitch val_score and val_heldout the same way with a fixed seed, so scores are comparable across
   arms; keep the unstitched sets too.
5. **Scoring**: extend the step 4 scorer (design session scripts `experiments/s2_reference_2026-11-26/`) or the
   standard report module with slices by `seam_age_s` (0-1, 1-3, 3-6, > 6 s) and by sequence time (0-12, 12-24,
   24-48, 48-60 s), and a state-norm-over-time table per arm.
6. **Tests**: a synthetic test that a stitched sequence equals its episodes concatenated; that state is carried at a
   seam and reset at a sequence start; that chunked backprop gives the same loss as one chunk for short sequences.
7. **Robot values scored inside one episode (D30)**: payload, payload_z, motor, battery_r, bus_sag, cmd_delay_ms,
   obs_delay_ms, tick_s are scored only from a seam to the next seam; ground values everywhere.
Report in REPORTS.md (tests, golden, a dry run); no training job until the user and the design session agree the
shortlist and the budget.

## YOUR AREA 5: files below

===== FILE deep/jobs/scheduling/call.py =====
"""What a running task sees (Call), the terminal states, the CPU pool size, atomic JSON writes."""

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from deep.jobs.graph.task_model import Task
    from deep.jobs.scheduling.scheduler import Scheduler

TERMINAL = ("PASS", "FAIL", "BLOCKED", "MASKED", "CANCELLED")
EPS = 1e-9


class RunningTask(NamedTuple):
    """One launched task: its card and share, its cores, its start time (scheduler clock, s)."""

    task: "Task"
    gpu: int | None
    weight: float
    cpus: int
    start_s: float


class GpuInterval(NamedTuple):
    """One busy interval of a card (scheduler clock, s; end None while running).

    gpu_use.json lists it as [gpu, key, start, end, weight].
    """

    gpu: int
    key: str
    start_s: float
    end_s: float | None
    weight: float


def atomic_json(path: str | Path, payload: Any) -> None:  # noqa: ANN401 - any JSON value
    """Write payload as sorted, indented JSON through a temporary file (no half-written file)."""
    path = Path(path)
    temporary_path = path.with_name(path.name + ".tmp")
    with open(temporary_path, "w") as file:
        json.dump(payload, file, indent=1, sort_keys=True, default=str)
    os.replace(temporary_path, path)


def cpu_pool(rules: dict[str, Any], gpu_count: int) -> int:
    """Return the cores this process may use, minus the reserve for the GPU workers (at least 1)."""
    core_count = len(os.sched_getaffinity(0))
    return max(1, core_count - int(rules.get("cpu_reserve_per_gpu", 0)) * gpu_count)


class Call:
    """What one running task sees: the shared context, its card, its folder, the stop flag."""

    def __init__(self, sched: "Scheduler", task: "Task", gpu: int | None, cpus: int) -> None:
        self.ctx, self.task, self.gpu, self.cpus = sched.ctx, task, gpu, cpus
        self.dir = sched.task_dir(task.key)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stop = sched.stop_event
        self._sched = sched

    def device(self) -> str:
        """Return the torch device: "cpu" (rules device cpu, or no card), else cuda:<card>."""
        if self.ctx.rules.get("device") == "cpu" or self.gpu is None:
            return "cpu"
        return f"cuda:{self.gpu}"

    def note_run(self, run_dir: str | Path) -> None:
        """Record the run folder of this task (telemetry reads its metrics, R draws its curves)."""
        self._sched.run_dirs[self.task.key] = str(run_dir)

    def log(self, message: object) -> None:
        """Append a log event of this task to events.jsonl."""
        self._sched.event("log", self.task.key, msg=str(message))

===== FILE deep/jobs/scheduling/dependency_rules.py =====
"""When a pending task may start: needs and their failure scopes, EX rounds, GPU and CPU shares."""

from typing import Any

from deep.jobs.graph.task_model import Task
from deep.jobs.scheduling.call import EPS, TERMINAL

# A resolve result: "ready", "wait", or (state, reason, cause) with state BLOCKED / MASKED.
Resolution = str | tuple[str, str, dict[str, Any]]


class DependencyRules:
    """Scheduler part: resolve a pending task to ready, wait, BLOCKED, MASKED or CANCELLED."""

    def live_gpus(self) -> list[int]:
        """Return the cards that no DEVICE failure took out."""
        return [gpu for gpu in self.ctx.gpus if str(gpu) not in self.ctx.masks["devices"]]

    def cause(self, need_key: str) -> dict[str, Any] | None:
        """Return why a finished need did not pass, as {scope, gpu, arms} (None for a pass).

        The cause is the need's own failure, or the root cause it was BLOCKED or MASKED by.
        """
        state = self.ctx.state.get(need_key)
        need, result = self.tasks.get(need_key), self.ctx.results.get(need_key, {})
        if state == "FAIL":
            return {
                "scope": result.get("_scope", need.scope),
                "gpu": need.gpu if need.gpu is not None else result.get("_gpu"),
                "arms": [arm for arm in (result.get("arms") or [need.arm]) if arm is not None],
            }
        if state == "MASKED":
            return {"scope": "ARM", "arms": [need.arm]}
        if state in ("BLOCKED", "CANCELLED"):
            return result.get("_cause") or {"scope": "ALL"}
        return None

    def satisfied(self, need_key: str, task: Task) -> bool | None:
        """Return True when this need lets task run, False when it never will, None before it ends.

        A failure (or a block that comes from one) reaches the task only inside its scope:
        ARM -> the same arm, DEVICE -> a task pinned to that card, HEAD / FALLBACK / NONE -> never,
        ALL / PROCESS -> always.
        """
        state = self.ctx.state.get(need_key)
        if state in ("PENDING", "RUNNING"):
            return None
        if state is None or state == "PASS":
            return state == "PASS"
        cause = self.cause(need_key)
        scope = cause.get("scope")
        if scope in ("HEAD", "FALLBACK", "NONE"):
            return True
        if scope == "ARM":
            return bool(cause.get("arms")) and (task.arm is None or task.arm not in cause["arms"])
        if scope == "DEVICE":
            return task.gpu is None or task.gpu != cause.get("gpu")
        return False

    def _resolve_needs(self, task: Task) -> Resolution:
        """Return "ready" when every need is satisfied and every after-need finished."""
        for need_key in task.needs:
            is_satisfied = self.satisfied(need_key, task)
            if is_satisfied is False:
                cause = self.cause(need_key) if need_key in self.tasks else {"scope": "ALL"}
                return (
                    "BLOCKED",
                    f"need {need_key} {self.ctx.state.get(need_key, 'missing')}",
                    cause,
                )
            if is_satisfied is None:
                return "wait"
        for need_key in task.after:
            if need_key in self.ctx.state and self.ctx.state[need_key] not in TERMINAL:
                return "wait"
        return "ready"

    def _resolve(self, task: Task) -> Resolution:
        """Return "ready", "wait", or (BLOCKED | MASKED, reason, cause) for one pending task."""
        masks = self.ctx.masks
        if task.real_data and masks["all"] and not task.finally_:
            return ("BLOCKED", f"ALL stop: {', '.join(masks['all'])}", {"scope": "ALL"})
        if task.arm is not None and task.arm in masks["arms"]:
            reason = f"arm {task.arm}: {masks['arms'][task.arm]}"
            return ("MASKED", reason, {"scope": "ARM", "arms": [task.arm]})
        resolution = self._resolve_needs(task)
        if resolution == "ready" and task.resource == "gpu":
            resolution = self._resolve_card(task)
        if resolution != "ready":
            return resolution
        if task.priority < 0 and not self._ex_open(task):
            return "wait"
        return "ready"

    def _resolve_card(self, task: Task) -> Resolution:
        """Return "ready" when a GPU task still has a live card (its pinned one, if pinned)."""
        live = self.live_gpus()
        if not live:
            return ("BLOCKED", "no live GPU", {"scope": "ALL"})
        if task.gpu is not None and task.gpu not in live:
            return ("BLOCKED", f"GPU {task.gpu} out", {"scope": "DEVICE", "gpu": task.gpu})
        return "ready"

    def _ex_scan(self) -> None:
        """Once per tick: is any E1 still pending, and the lowest EX round still pending."""
        is_e1_pending, lowest_ex_round = False, None
        for task_key in self.order:
            if self.ctx.state[task_key] != "PENDING":
                continue
            other = self.tasks[task_key]
            if other.id == "E1":
                is_e1_pending = True
            elif (
                other.id == "EX" and other.params.get("variant") == "ex" and other.seed is not None
            ):
                lowest_ex_round = (
                    other.seed if lowest_ex_round is None else min(lowest_ex_round, other.seed)
                )
        self._ex = (is_e1_pending, lowest_ex_round)

    def _ex_open(self, task: Task) -> bool:
        """Return whether an EX task may start now.

        Only after every E1 has started, round r only after every task of round r-1 started, and
        only if the task still fits before the walltime minus the margin.
        """
        is_e1_pending, lowest_ex_round = getattr(self, "_ex", (False, None))
        if is_e1_pending:
            return False
        is_later_round = (
            task.params.get("variant") == "ex"
            and lowest_ex_round is not None
            and task.seed is not None
            and task.seed > lowest_ex_round
        )
        if is_later_round:
            return False
        return self.time_left() - task.cost_s(self.ctx) * self.slowdown() >= 0

    def time_left(self) -> float:
        """Return the seconds left before the walltime minus ex_margin_s."""
        rules = self.ctx.rules
        walltime_end = self.ctx.t0 + float(rules["walltime_s"]) - float(rules.get("ex_margin_s", 0))
        return walltime_end - self.clock()

    def slowdown(self) -> float:
        """Return the packing slowdown factor (PK measures it; 1 before)."""
        return float(self.ctx.pack.get("slowdown", 1.0))

    def weight(self, task: Task) -> float:
        """Return the card share of one GPU task: 1 if exclusive, its weight, else 1 / packing."""
        if task.exclusive:
            return 1.0
        return float(task.weight) if task.weight is not None else 1.0 / self.ctx.pack_n(task.arm)

    def _cpus_for(self, task: Task) -> int:
        """Return the cores a CPU task takes (0 for gates; "spare": spare_share of the pool)."""
        if task.resource == "none" or task.cpus == 0:
            return 0
        if task.cpus == "spare":
            share = float(self.ctx.rules.get("spare_share", 0.5))
            return max(1, min(self.cpus - self.cpu_used, int(self.cpus * share)))
        return max(1, min(int(task.cpus), self.cpus))

    def _pick_gpu(self, task: Task, weight: float) -> int | None:
        """Return the live card with the most free share that fits weight (None when none fits)."""
        live = self.live_gpus()
        candidates = [task.gpu] if task.gpu is not None else live
        free = [
            (1.0 - self.gpu_used[gpu], gpu)
            for gpu in candidates
            if gpu in live and 1.0 - self.gpu_used[gpu] >= weight - EPS
        ]
        if task.exclusive:
            free = [(share, gpu) for share, gpu in free if share >= 1.0 - EPS]
        if not free:
            return None
        return max(free, key=lambda entry: (entry[0], -entry[1]))[1]

===== FILE deep/jobs/scheduling/gpu_accounting.py =====
"""GPU use: busy intervals and idle card-seconds by cause, telemetry progress, the status page."""

import threading
from typing import Any

from deep.jobs.graph.training_runs import metrics
from deep.jobs.scheduling.call import GpuInterval

OUTSIDE_LOOP = "outside the scheduler loop (start, R)"
OUTSIDE_LOOP_MIN_S = 1e-3


class GpuAccounting:
    """Scheduler part: card-seconds used and idle (by cause), progress, the live status page."""

    def gpu_use(self) -> dict[str, Any]:
        """Return gpu_use.json: busy intervals, used / idle / wall card-seconds, card count."""
        now = self.clock()
        intervals = list(self.intervals)
        for running in list(self.running.values()):
            if running.task.resource == "gpu":
                intervals.append(
                    GpuInterval(
                        running.gpu, running.task.key, running.start_s, None, running.weight
                    )
                )
        wall_card_s = (now - self.ctx.t0) * len(self.ctx.gpus)
        idle = dict(self.idle)
        rest_s = wall_card_s - self.used_s - sum(idle.values())
        if rest_s > OUTSIDE_LOOP_MIN_S:  # before the first tick and after the loop (R, shutdown)
            idle[OUTSIDE_LOOP] = rest_s
        return {
            "intervals": [self._interval_row(interval) for interval in intervals],
            "used_card_s": round(self.used_s, 3),
            "idle_card_s": {cause: round(seconds, 3) for cause, seconds in idle.items()},
            "wall_card_s": round(wall_card_s, 3),
            "n_gpus": len(self.ctx.gpus),
        }

    def _interval_row(self, interval: GpuInterval) -> list:
        """Return one interval as [gpu, key, start, end, weight] in seconds since the job start."""
        end_s = None if interval.end_s is None else round(interval.end_s - self.ctx.t0, 3)
        start_s = round(interval.start_s - self.ctx.t0, 3)
        return [interval.gpu, interval.key, start_s, end_s, interval.weight]

    def _idle_cause(self, gpu: int, pending_gpu_tasks: list, ready_keys: set[str]) -> str:
        """Return why a card has free share now."""
        if str(gpu) in self.ctx.masks["devices"]:
            return "device failed"
        if self.stop_event.is_set():
            return "stopping"
        if not pending_gpu_tasks:
            return "no GPU work left"
        if any(task.key in ready_keys for task in pending_gpu_tasks):
            return "packing or exclusive wait"
        if all(task.priority < 0 for task in pending_gpu_tasks):
            return "EX held (round or walltime)"
        return "waiting on dependencies"

    def _account(self) -> None:
        """Add the card-seconds since the last tick: busy share, and free share by cause."""
        now = self.clock()
        if self.t_last is None:
            self.t_last = now
            return
        elapsed_s, self.t_last = now - self.t_last, now
        pending_gpu_tasks = [
            self.tasks[task_key]
            for task_key in self.order
            if self.ctx.state[task_key] == "PENDING" and self.tasks[task_key].resource == "gpu"
        ]
        ready_keys = {task.key for task in getattr(self, "_ready", [])}
        for gpu in self.ctx.gpus:
            used_share = min(1.0, self.gpu_used[gpu])
            self.used_s += used_share * elapsed_s
            free_card_s = (1.0 - used_share) * elapsed_s
            if free_card_s <= 0:
                continue
            cause = self._idle_cause(gpu, pending_gpu_tasks, ready_keys)
            self.idle[cause] = self.idle.get(cause, 0.0) + free_card_s

    def progress(self) -> dict[str, Any]:
        """Return for telemetry: GPU work left (s at solo speed), projected finish (s), live ups."""
        work_left_s = sum(
            self.tasks[task_key].cost_s(self.ctx)
            for task_key in self.order
            if self.ctx.state[task_key] in ("PENDING", "RUNNING")
            and self.tasks[task_key].resource == "gpu"
        )
        capacity = max(1, len(self.live_gpus())) * max(1, self.ctx.pack_n())
        live_ups, run_count = 0.0, 0
        for running in list(self.running.values()):
            task = running.task
            if task.resource == "gpu" and task.key in self.run_dirs:
                rows = metrics(self.run_dirs[task.key])
                if rows:
                    live_ups += float(rows[-1].get("ups") or 0.0)
                    run_count += 1
        states = list(self.ctx.state.values())
        return {
            "gpu_work_left_s": round(work_left_s, 1),
            "projected_finish_s": round(work_left_s * self.slowdown() / capacity, 1),
            "ups": round(live_ups, 2),
            "gpu_runs": run_count,
            "running": states.count("RUNNING"),
            "pending": states.count("PENDING"),
        }

    def _draw_status(self) -> None:
        """Write the status page; a broken page is an event, it never stops the job."""
        try:
            # Imported when drawn, so a broken page module cannot stop the job either.
            from deep.jobs.report import status_page  # noqa: PLC0415

            status_page.write_status(self.ctx)
        except Exception as error:  # a broken page never stops the job
            self.event("status_error", error=repr(error))

    def _status(self, *, force: bool = False) -> None:
        """Draw the live page in its own thread (never holds up a launch); force = now, here."""
        now = self.clock()
        if self.status_every <= 0 or (not force and now - self.t_status < self.status_every):
            return
        status_thread = getattr(self, "_status_th", None)
        if status_thread is not None and status_thread.is_alive():
            if not force:
                return
            status_thread.join()
        self.t_status = now
        if force:
            self._draw_status()
        else:
            self._status_th = threading.Thread(
                target=self._draw_status, daemon=True, name="s2status"
            )
            self._status_th.start()

===== FILE deep/jobs/scheduling/job_end.py =====
"""End of a job: drain the running tasks, cancel the rest, run the finally tasks (R) alone."""

import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from deep.jobs.graph.task_model import Task
from deep.jobs.scheduling.call import Call, GpuInterval

FINAL_TRACE_FRAMES = 4


class JobEnd:
    """Scheduler part: what happens after the loop (normal end, stop flag, or an error)."""

    def _drain(self) -> None:
        """Wait up to stop_grace_s for running tasks to end."""
        end_s = self.clock() + float(self.ctx.rules.get("stop_grace_s", 60))
        while self.running and self.clock() < end_s:
            timeout_s = min(1.0, max(0.01, end_s - self.clock()))
            done, _ = wait(list(self.running), timeout=timeout_s, return_when=FIRST_COMPLETED)
            with self.lock:
                for future in done:
                    self._finish(future)
                self._account()

    def _cancel_left(self) -> None:
        """Cancel the tasks still running (their card share back, no core count) and not started."""
        with self.lock:
            for future, running in list(self.running.items()):
                self.running.pop(future)
                task = running.task
                if task.resource == "gpu":
                    self.gpu_used[running.gpu] = max(
                        0.0, self.gpu_used[running.gpu] - running.weight
                    )
                    self.intervals.append(
                        GpuInterval(
                            running.gpu, task.key, running.start_s, self.clock(), running.weight
                        )
                    )
                self._mark(task, "CANCELLED", f"still running at stop ({self.stop_reason})")
            not_started = f"not started before stop ({self.stop_reason})"
            for task_key in self.order:
                if self.ctx.state[task_key] == "PENDING" and not self.tasks[task_key].finally_:
                    reason = not_started if self.stop_reason else "not started"
                    self._mark(self.tasks[task_key], "CANCELLED", reason)
            self.ctx.partial = bool(self.stop_reason)
            self._save()

    def _run_finally(self, task: Task) -> None:
        """Run one finally task (R) in this thread; record its result like any other."""
        call = Call(self, task, None, 1)
        self.ctx.state[task.key] = "RUNNING"
        start_s = self.clock()
        try:
            result = self._call(task, call)
        except Exception as error:  # a failed R is recorded; the job still ends
            result = {
                "ok": False,
                "error": f"{type(error).__name__}: {error}",
                "trace": traceback.format_exc(limit=FINAL_TRACE_FRAMES),
            }
        result["_s"] = round(self.clock() - start_s, 3)
        self.ctx.state[task.key] = "PASS" if result.get("ok", True) else "FAIL"
        self.ctx.results[task.key] = result
        self._done_record(task, result)
        self.event("end", task.key, status=self.ctx.state[task.key], error=result.get("error"))

    def _final(self, pool: ThreadPoolExecutor) -> None:
        """After the loop (end, stop flag or error): drain, cancel the rest, then run R alone."""
        self._drain()
        self._cancel_left()
        for task_key in self.order:
            if self.tasks[task_key].finally_:
                self._run_finally(self.tasks[task_key])
        with self.lock:
            self._save()
        self._status(force=True)
        self.event("job_end", stop=self.stop_reason)

===== FILE deep/jobs/scheduling/scheduler.py =====
"""Dependency scheduler for S2 job 1 (contract E, test plan section 21).

A task starts as soon as the tasks it needs have passed; independent tasks run at the same time; a
failure blocks only its scope; R runs last, always.

Resources
  CPU pool   cores from os.sched_getaffinity, minus cpu_reserve_per_gpu per card (GPU worker
             threads, loaders)
  GPU queue  one queue over N cards; each card holds 1.0 of work, a run takes 1 / packing number
             (PK0, then PK); the slowest task first (cost from measured updates/s once S1A has
             run); EX only on idle capacity and only as complete seed rounds, and only if the round
             still fits before the walltime
States: PENDING -> RUNNING -> PASS | FAIL; PENDING -> BLOCKED (a need failed in a scope that reaches
this task, or an ALL stop) | MASKED (its arm is masked) | CANCELLED (stop, or no time left). Each
terminal task writes tasks/<key>/DONE.json; a resumed job takes PASS records whose fingerprint
matches and runs the rest.
Files: state.json, masks.json, events.jsonl, gpu_use.json (busy intervals, idle seconds by cause),
status.html.
"""

import hashlib
import json
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.task_model import NotWired, Task, safe
from deep.jobs.scheduling.call import (
    TERMINAL,
    Call,
    RunningTask,
    atomic_json,
    cpu_pool,
)
from deep.jobs.scheduling.dependency_rules import DependencyRules
from deep.jobs.scheduling.gpu_accounting import GpuAccounting
from deep.jobs.scheduling.job_end import JobEnd
from deep.jobs.scheduling.task_results import TaskResults

FINGERPRINT_CHARS = 20
SPARE_THREADS = 8


@dataclass(frozen=True)
class SchedulerOptions:
    """How one scheduler runs.

    cpus: CPU pool size (None: affinity minus the GPU reserve); poll_s: wait between ticks;
    should_resume: take matching PASS records; status_every_s: live page period (None: rules
    status_every_s); clock: time source in s (tests pass a fake one).
    """

    cpus: int | None = None
    poll_s: float = 0.05
    should_resume: bool = True
    status_every_s: float | None = None
    clock: Callable[[], float] = time.time


class Scheduler(DependencyRules, GpuAccounting, TaskResults, JobEnd):
    """Dependency scheduler of one job: CPU pool, one GPU queue over the cards, scopes, R."""

    def __init__(
        self, tasks: Iterable[Task], ctx: GraphContext, options: SchedulerOptions | None = None
    ) -> None:
        options = options or SchedulerOptions()
        self.ctx = ctx
        ctx.sched = self
        self.tasks = {}
        self.order = []
        self.clock = options.clock
        self.poll = options.poll_s
        self.stop_event = threading.Event()
        self.stop_reason = None
        self.lock = threading.RLock()
        self.cpus = int(options.cpus or cpu_pool(ctx.rules, len(ctx.gpus)))
        self.cpu_used = 0
        self.gpu_used = {gpu: 0.0 for gpu in ctx.gpus}
        self.running = {}  # future -> RunningTask
        self.retries = {}
        self.run_dirs = {}
        self.intervals = []  # GpuInterval of every ended GPU task
        self.idle = {}  # cause -> card-seconds of free capacity
        self.used_s = 0.0
        self.t_last = None
        rules_status_s = float(ctx.rules.get("status_every_s", 30))
        is_given = options.status_every_s is not None
        self.status_every = options.status_every_s if is_given else rules_status_s
        self.t_status = 0.0
        self.resumed = []
        self.dirty, self.t_saved = True, 0.0
        self.save_every = float(ctx.rules.get("save_every_s", 1.0))
        (ctx.out / "tasks").mkdir(parents=True, exist_ok=True)
        for task in tasks:
            self.add(task)
        if options.should_resume:
            self._resume()

    def add(self, task: Task) -> bool:
        """Add a task as PENDING; return False when its key is already in the job."""
        if task.key in self.tasks:
            return False
        self.tasks[task.key] = task
        self.order.append(task.key)
        self.ctx.state[task.key] = "PENDING"
        self.retries[task.key] = int(task.retries)
        return True

    def task_dir(self, task_key: str) -> Path:
        """Return the folder of one task: <out>/tasks/<safe key>."""
        return self.ctx.out / "tasks" / safe(task_key)

    def fingerprint(self, task: Task) -> str:
        """Return what resume matches: key, ID, rules hash and params, hashed (20 hex chars)."""
        body = json.dumps(
            [task.key, task.id, self.ctx.rules.get("_sha256"), task.params],
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(body.encode()).hexdigest()[:FINGERPRINT_CHARS]

    def event(self, kind: str, task_key: str | None = None, **fields: object) -> None:
        """Append one event (time since the job start, kind, task, fields) to events.jsonl."""
        record = {
            "t": round(self.clock() - self.ctx.t0, 3), "kind": kind, "task": task_key, **fields
        }  # fmt: skip
        with self.lock, open(self.ctx.out / "events.jsonl", "a") as file:
            file.write(json.dumps(record, default=str) + "\n")

    def _save(self) -> None:
        """Write state.json, masks.json and gpu_use.json."""
        state = {
            "state": self.ctx.state,
            "stop": self.stop_reason,
            "resumed": self.resumed,
            "cpus": self.cpus,
            "gpus": self.ctx.gpus,
        }
        atomic_json(self.ctx.out / "state.json", state)
        atomic_json(self.ctx.out / "masks.json", self.ctx.masks)
        atomic_json(self.ctx.out / "gpu_use.json", self.gpu_use())

    def stop(self, reason: str = "stop") -> None:
        """Stop from the SIGTERM handler: no new task starts, running ones get the flag, R runs."""
        if not self.stop_event.is_set():
            self.stop_reason = reason
            self.stop_event.set()

    def _launch(
        self, pool: ThreadPoolExecutor, task: Task, gpu: int | None, weight: float, cpus: int
    ) -> None:
        """Start one task in the thread pool with its card share and cores."""
        call = Call(self, task, gpu, cpus)
        start_s = self.clock()
        self.ctx.state[task.key] = "RUNNING"
        self.cpu_used += cpus
        if task.resource == "gpu":
            self.gpu_used[gpu] += weight
        self.event("start", task.key, gpu=gpu, weight=weight, cpus=cpus)
        future = pool.submit(self._call, task, call)
        self.running[future] = RunningTask(task, gpu, weight, cpus, start_s)

    @staticmethod
    def _call(task: Task, call: Call) -> dict[str, Any]:
        """Run a task's callable; a non-dict result becomes {"ok": bool(result)} (None is ok)."""
        if task.fn is None:
            raise NotWired(f"{task.id}: no callable")
        result = task.fn(call, task)
        if isinstance(result, dict):
            return result
        return {"ok": bool(result) if result is not None else True}

    def run(self) -> dict[str, str]:
        """Run until every task is terminal (or the stop flag), then R; return the states."""
        max_per_gpu = int(self.ctx.rules["pack"].get("max_per_gpu", 8))
        thread_count = self.cpus + len(self.ctx.gpus) * max_per_gpu + SPARE_THREADS
        self.event("job_start", cpus=self.cpus, gpus=self.ctx.gpus)
        pool = ThreadPoolExecutor(thread_count, thread_name_prefix="s2task")
        try:
            self._loop(pool)
        finally:
            self._final(pool)
            pool.shutdown(wait=False, cancel_futures=True)
        return dict(self.ctx.state)

    def _tick_and_save(self, pool: ThreadPoolExecutor) -> bool:
        """Account the cards, launch what fits, save the files when due; return progress."""
        with self.lock:
            self._account()
            is_progressed = self._tick(pool)
            self.dirty |= is_progressed
            if self.dirty and self.clock() - self.t_saved >= self.save_every:
                self._save()
                self.dirty, self.t_saved = False, self.clock()
        return is_progressed

    def _wait_for_ends(self) -> None:
        """Wait up to one poll for running tasks; finish those that ended."""
        done, _ = wait(list(self.running), timeout=self.poll, return_when=FIRST_COMPLETED)
        with self.lock:
            for future in done:
                self._finish(future)
            self.dirty |= bool(done)

    def _loop(self, pool: ThreadPoolExecutor) -> None:
        """Tick until every normal task is terminal, the stop flag is set, or nothing can run."""
        while not self.stop_event.is_set():
            is_progressed = self._tick_and_save(pool)
            self._status()
            normal_keys = [task_key for task_key in self.order if not self.tasks[task_key].finally_]
            if self.stop_event.is_set():
                return
            if all(self.ctx.state[task_key] in TERMINAL for task_key in normal_keys):
                return
            if not self.running and not is_progressed:
                self._deadlock(normal_keys)
                continue
            if self.running:
                self._wait_for_ends()
            else:
                time.sleep(self.poll)

    def _resolve_pending(self) -> tuple[list[Task], bool]:
        """Resolve every pending normal task; return (ready tasks, any state changed)."""
        is_changed = False
        ready = []
        self._ex_scan()
        for task_key in list(self.order):
            task = self.tasks[task_key]
            if self.ctx.state[task_key] != "PENDING" or task.finally_:
                continue
            resolution = self._resolve(task)
            if resolution == "ready":
                ready.append(task)
            elif resolution != "wait":
                self._mark(task, *resolution)
                is_changed = True
        self._ready = ready
        return ready, is_changed

    def _tick(self, pool: ThreadPoolExecutor) -> bool:
        """Resolve pending tasks; launch what fits (CPU first, then GPU slowest first)."""
        ready, is_changed = self._resolve_pending()
        if self.stop_event.is_set():  # stopping: resolve states, start nothing new
            return is_changed
        cpu_ready = [task for task in ready if task.resource != "gpu"]
        gpu_ready = sorted(
            (task for task in ready if task.resource == "gpu"),
            key=lambda task: (-task.priority, -task.cost_s(self.ctx), task.key),
        )
        for task in cpu_ready:
            cpus = self._cpus_for(task)
            if cpus == 0 or self.cpu_used + cpus <= self.cpus:
                self._launch(pool, task, None, 0.0, cpus)
                is_changed = True
        for task in gpu_ready:
            is_normal_waiting = any(
                other.priority >= 0 for other in gpu_ready if self.ctx.state[other.key] == "PENDING"
            )
            if task.priority < 0 and is_normal_waiting:
                continue
            weight = self.weight(task)
            gpu = self._pick_gpu(task, weight)
            if gpu is not None:
                self._launch(pool, task, gpu, weight, 0)
                is_changed = True
        return is_changed

    def _deadlock(self, normal_keys: list[str]) -> None:
        """Nothing runs and nothing can start: EX that cannot fit CANCELLED, the rest BLOCKED."""
        for task_key in [key for key in normal_keys if self.ctx.state[key] == "PENDING"]:
            task = self.tasks[task_key]
            if task.priority < 0:
                self._mark(task, "CANCELLED", "no time left before the walltime")
            else:
                self._mark(task, "BLOCKED", "deadlock: needs never finish")

===== FILE deep/jobs/scheduling/task_results.py =====
"""Task results: finish a run (retry, scope masks, DONE.json), resume PASS records, mark states."""

import json
import traceback
from concurrent.futures import Future
from typing import Any

from deep.jobs.graph.task_model import NotWired, Task
from deep.jobs.scheduling.call import GpuInterval, RunningTask, atomic_json

PACK_KEYS = ("per_gpu", "per_arm", "slowdown")
REASON_CHARS = 300
TRACE_FRAMES = 3


class TaskResults:
    """Scheduler part: what a finished, resumed or marked task changes in the job context."""

    def _resume_record(self, task: Task) -> dict[str, Any] | None:
        """Return the PASS record of a pending task whose fingerprint matches (None otherwise)."""
        done_path = self.task_dir(task.key) / "DONE.json"
        if not done_path.exists():
            return None
        try:
            with open(done_path) as file:
                record = json.load(file)
        except (OSError, json.JSONDecodeError):
            return None
        is_match = record.get("status") == "PASS" and record.get("fp") == self.fingerprint(task)
        return record if is_match else None

    def _resume(self) -> None:
        """Take PASS records with a matching fingerprint; re-apply masks and packing; spawn."""
        is_changed = True
        while is_changed:
            is_changed = False
            for task_key in list(self.order):
                task = self.tasks[task_key]
                if task.finally_ or self.ctx.state[task_key] != "PENDING":
                    continue
                record = self._resume_record(task)
                if record is None:
                    continue
                self.ctx.state[task_key] = "PASS"
                self.ctx.results[task_key] = record.get("result", {})
                self._absorb(task, self.ctx.results[task_key])
                self.resumed.append(task_key)
                if task.spawn:
                    for new_task in task.spawn(self.ctx):
                        is_changed |= self.add(new_task)
        if self.resumed:
            self.event("resume", n=len(self.resumed))

    def _absorb(self, task: Task, result: dict[str, Any]) -> None:
        """Apply the side effects of a result: masks it reports, packing number, measured speed."""
        for scope, masked in (result.get("masks") or {}).items():
            if scope in self.ctx.masks and isinstance(masked, dict):
                self.ctx.masks[scope].update(masked)
        if isinstance(result.get("pack"), dict):
            packing = {name: value for name, value in result["pack"].items() if name in PACK_KEYS}
            self.ctx.pack.update(packing)
        if task.id == "S1A" and result.get("ups"):
            self.ctx.measured_ups[task.arm] = float(result["ups"])

    def _release(self, running: RunningTask, end_s: float) -> None:
        """Give back the cores and the card share of a task that ended; log its busy interval."""
        self.cpu_used -= running.cpus
        if running.task.resource == "gpu":
            used = self.gpu_used[running.gpu] - running.weight
            self.gpu_used[running.gpu] = max(0.0, used)
            interval = GpuInterval(
                running.gpu, running.task.key, running.start_s, end_s, running.weight
            )
            self.intervals.append(interval)

    def _error_result(self, task: Task, error: Exception) -> dict[str, Any] | None:
        """Return the FAIL result of a raised task, or None when it goes back to PENDING (retry).

        A transient error (anything but NotWired) is retried while the task has retries left.
        """
        is_transient = not isinstance(error, NotWired)
        has_retry = self.retries.get(task.key, 0) > 0
        if is_transient and has_retry and not self.stop_event.is_set():
            self.retries[task.key] -= 1
            self.ctx.state[task.key] = "PENDING"
            self.event("retry", task.key, error=repr(error))
            return None
        trace = traceback.format_exception(type(error), error, error.__traceback__)
        return {
            "ok": False,
            "error": f"{type(error).__name__}: {error}",
            "trace": trace[-TRACE_FRAMES:],
            "not_wired": isinstance(error, NotWired),
        }

    def _finish(self, future: Future) -> None:
        """Turn one ended future into the task's state, masks, DONE.json and spawned tasks."""
        running = self.running.pop(future)
        task = running.task
        end_s = self.clock()
        self._release(running, end_s)
        try:
            result, error = future.result(), None
        except Exception as raised:  # every failure is a task result
            result, error = None, raised
        if error is not None and self.stop_event.is_set():
            reason = f"stopped while running ({self.stop_reason}): {type(error).__name__}: {error}"
            self._mark(task, "CANCELLED", reason)
            self.ctx.results[task.key]["_s"] = round(end_s - running.start_s, 3)
            return
        if error is not None:
            result = self._error_result(task, error)
            if result is None:
                return
        result["_s"] = round(end_s - running.start_s, 3)
        if running.gpu is not None:
            result["_gpu"] = running.gpu
        self._record(task, result)
        self._spawn_after(task)

    def _record(self, task: Task, result: dict[str, Any]) -> None:
        """Store a finished result: PASS or FAIL (with its scope masks), DONE.json, end event."""
        self._absorb(task, result)
        if result.get("ok", True):
            self.ctx.state[task.key] = "PASS"
        else:
            self.ctx.state[task.key] = "FAIL"
            result["_scope"] = result.get("scope", task.scope)
            self._apply_scope(task, result)
        self.ctx.results[task.key] = result
        self._done_record(task, result)
        self.event(
            "end",
            task.key,
            status=self.ctx.state[task.key],
            scope=result.get("_scope"),
            s=result["_s"],
            error=result.get("error"),
        )

    def _spawn_after(self, task: Task) -> None:
        """Add the tasks an ended task spawns (P6); a spawn error is an event, not a failure."""
        if not task.spawn:
            return
        try:
            for new_task in task.spawn(self.ctx):
                if self.add(new_task):
                    self.event("spawn", new_task.key, by=task.key)
        except Exception as error:  # a broken spawn is reported; the job goes on
            self.event("spawn_error", task.key, error=repr(error))

    def _apply_scope(self, task: Task, result: dict[str, Any]) -> None:
        """Mask what a failure reaches: everything, a card, arms, heads, or a fallback."""
        masks = self.ctx.masks
        reason = f"{task.key}: {result.get('error') or 'failed its pass rule'}"[:REASON_CHARS]
        scope = result["_scope"]
        if scope == "ALL":
            masks["all"][task.key] = reason
        elif scope == "DEVICE":
            gpu = task.gpu if task.gpu is not None else result.get("_gpu")
            masks["devices"][str(gpu)] = reason
        elif scope == "ARM":
            for arm in result.get("arms") or [task.arm]:
                if arm is not None:
                    masks["arms"][arm] = reason
        elif scope == "HEAD":
            for head in result.get("heads") or task.params.get("heads", []):
                masks["heads"][head] = reason
        elif scope == "FALLBACK":
            masks["fallbacks"][task.key] = result.get("fallback", {})
            if task.id in ("PK0", "PK"):
                self.ctx.pack["per_gpu"] = 1

    def _done_record(self, task: Task, result: dict[str, Any]) -> None:
        """Write tasks/<key>/DONE.json: key, id, status, fingerprint, result."""
        record = {
            "key": task.key,
            "id": task.id,
            "status": self.ctx.state[task.key],
            "fp": self.fingerprint(task),
            "result": result,
        }
        atomic_json(self.task_dir(task.key) / "DONE.json", record)

    def _mark(self, task: Task, state: str, reason: str, cause: dict | None = None) -> None:
        """Set a task that did not run to BLOCKED, MASKED or CANCELLED, with its reason."""
        self.ctx.state[task.key] = state
        self.ctx.results[task.key] = {
            "ok": False,
            "reason": reason,
            "_cause": cause or {"scope": "ALL"},
        }
        self.event(state.lower(), task.key, reason=reason)

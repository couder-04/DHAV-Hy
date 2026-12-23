"""Shared pacing and sim-clock scheduling for body.py and s2r_hil.py.

- PaceClock: wall-clock real-time pacer for live driving; sleeps when ahead, never bursts physics to erase old lag,
  and re-anchors when lag exceeds `reanchor_ms` while recording spikes and cumulative lag forgiven.
- SimClockDriver: simulation-clock HIL scheduler for trustworthy benchmarks even when Mac physics is slower than
  real time; triggers one Pi policy step per scheduled 20 ms sim interval, applies targets after the Pi's measured
  latency (or a fixed delay, or, from an onboard.py that does not report it, the Mac's round trip) converted to
  physics steps, and advances past missed 20 ms slots on Pi overruns instead of bursting. Every tick's applied
  delay is kept split into REAL parts (measured on the Pi), MODEL parts (assumed robot hardware) and RIG parts
  (the Mac and the cable, which the robot does not have): latency_summary() / format_latency().
- DropLedger: why a sim-clock tick went unanswered (the rig held a reply the Pi sent on time, the Pi was late,
  or no reply ever came).
- LinkMonitor: opt-in (--link-ping) 1 Hz ping log from one long-lived `ping` child. Off by default during runs: the
  handshake and the rx-gap check already catch a dead link, and any extra process is one more thing next to the loop.
"""
from __future__ import annotations

import collections
import csv
import math
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

import wire

_PING_TIME_RE = re.compile(r"time[=<]([0-9]+(?:\.[0-9]+)?)\s*ms")
_PING_SEQ_RE = re.compile(r"icmp_seq[= ](\d+)")
_PING_LOST_RE = re.compile(r"Request timeout|no answer yet")       # macOS | Linux iputils with -O
DELAY_FROM = ("pi", "fixed", "rtt")
OVERRUN_MODES = ("late", "drop")  # late = apply + shift next sensor (default); drop = stress-test discard
RIGS = ("pi", "emu")              # pi = a board answered; emu = a laptop replaying a board's timing card
# One pause interval while waiting for a reply. The sim clock does not advance; the Mac resends the same tick.
# Network silence must never become robot delay.
PAUSE_WAIT_S = 0.2
# How long the Mac waits for a tick's reply before counting the tick as dropped. The sim clock is paused while it
# waits, so with the delay taken from the Pi (or fixed) a slow reply costs the simulated robot nothing; only with
# the round trip as the delay does waiting longer mean a longer delay.
REPLY_WAIT_S = {"pi": 0.3, "fixed": 0.3, "rtt": 0.1}
MAX_CONSEC_DROPS = 5
# Bench/body pause budget: retries × PAUSE_WAIT_S ≈ 30 s of silence, then abort as link_dead (rig fault).
# Cockpit passes max_retries=None and waits forever (viewer kept alive in on_pause).
MAX_PAUSE_RETRIES = 150
# One row per answered tick, seconds. compute .. hold sum to `applied`; the meas_* columns are what was measured,
# whether or not it entered the applied delay.
TRACE_COLS = ("step", "t_sim", "sensor_seq", "compute", "pi_io", "can", "fixed", "rig", "controller", "frame",
              "hold", "applied", "meas_compute", "meas_dwell", "meas_rtt")
_TI = {c: i for i, c in enumerate(TRACE_COLS)}


class PaceClock:
    def __init__(self, sim0: float, reanchor_ms: float = 50.0, now_fn=time.perf_counter, sleep_fn=time.sleep):
        self.sim0 = float(sim0)
        self.reanchor_s = max(0.001, float(reanchor_ms) * 1e-3)
        self._now = now_fn
        self._sleep = sleep_fn
        t0 = self._now()
        self.wall_start = t0
        self.wall0 = t0
        self.max_behind_ms = 0.0
        self.final_lag_ms = 0.0
        self.reanchor_count = 0
        self.reanchor_total_ms = 0.0

    def step(self, sim_t: float) -> None:
        now = self._now()
        ahead = self.wall0 + (sim_t - self.sim0) - now
        if ahead > 0.0005:
            self._sleep(ahead)
            self.final_lag_ms = 0.0
        elif ahead < 0.0:
            behind = -ahead
            self.final_lag_ms = behind * 1e3
            self.max_behind_ms = max(self.max_behind_ms, behind * 1e3)
            if behind > self.reanchor_s:
                self.reanchor_count += 1
                self.reanchor_total_ms += behind * 1e3
                self.wall0 = now - (sim_t - self.sim0)
                self.final_lag_ms = 0.0
        else:
            self.final_lag_ms = 0.0

    def summary(self, sim_t: float) -> dict:
        wall_s = max(1e-9, self._now() - self.wall_start)
        sim_s = max(0.0, sim_t - self.sim0)
        return {
            "sim_s": round(sim_s, 3),
            "wall_s": round(wall_s, 3),
            "realtime_factor": round(sim_s / wall_s, 3),
            "reanchor_threshold_ms": round(self.reanchor_s * 1e3, 1),
            "reanchor_count": self.reanchor_count,
            "reanchor_total_ms": round(self.reanchor_total_ms, 1),
            "physics_lag_ms_final": round(self.final_lag_ms, 2),
            "physics_max_behind_ms": round(self.max_behind_ms, 2),
        }


class SimClockDriver:
    def __init__(self, sim_dt: float, policy_dt: float, sim0: float = 0.0, motor_dt: float = 0.005,
                 bus_delay_ms: float = 2.0, loop_jitter_ms: float = 0.0, seed: int = 0,
                 pipeline_ms: float = 0.0, act_jitter_ms: float = 0.0, delay_from: str = "pi",
                 fixed_delay_ms: float = 10.0, overrun: str = "late", rig: str = "pi"):
        if delay_from not in DELAY_FROM:
            raise ValueError(f"delay_from must be one of {DELAY_FROM}, got {delay_from!r}")
        if overrun not in OVERRUN_MODES:
            raise ValueError(f"overrun must be one of {OVERRUN_MODES}, got {overrun!r}")
        self.sim_dt = float(sim_dt)
        self.policy_dt = float(policy_dt)
        self.sim0 = float(sim0)
        self.decim = max(1, int(round(self.policy_dt / self.sim_dt)))
        self.motor_every = max(1, int(round(float(motor_dt) / self.sim_dt))) if motor_dt and motor_dt > 0 else 1
        self.bus_delay_s = max(0.0, float(bus_delay_ms) * 1e-3)
        # The round trip measures this rig's transport, not the robot's command-to-torque path: on hardware the
        # command still waits for the motor controller's next cycle. Additive, because that wait happens after
        # the command has arrived. See realism.LAG_PROBS for where the default comes from.
        self.pipeline_s = max(0.0, float(pipeline_ms) * 1e-3)
        # "pi": the Pi's own sensor-arrival-to-reply time (Targets.dwell_ms) + bus delay, rounded up to the next
        #   200 Hz motor frame. The Mac's round trip also carries its own scheduling stalls and the Ethernet hop,
        #   neither of which exists on the robot.
        # "fixed": every command lands fixed_delay_ms after its sensor frame (the motor frame included), unless the
        #   Pi's compute + bus delay is longer: the robot could not beat its own compute either.
        # "rtt": the Mac's round trip (or compute + bus, if larger). Used for any reply without dwell_ms.
        self.delay_from = delay_from
        self.fixed_s = max(0.0, float(fixed_delay_ms) * 1e-3)
        self.overrun = overrun
        # "emu": the brain is a laptop replaying a board's timing card, so its dwell_ms is a board's measurement
        #   rather than something this rig spent. The round trip is then no bound on it, and clamping to the
        #   round trip would quietly throw the board's I/O away and leave only its compute. s2r_hil.py will not
        #   set this without --allow-emu, and such a run is screening, never a readiness verdict.
        if rig not in RIGS:
            raise ValueError(f"rig must be one of {RIGS}, got {rig!r}")
        self.rig = rig
        self.pi_timed_ticks = 0
        self.trace: list[tuple] = []
        # s2r.py act_jitter_ms: per-policy-step wobble on the actuation delay itself (±), distinct from loop_jitter
        self.act_jitter_s = max(0.0, float(act_jitter_ms) * 1e-3)
        self.jit_steps = max(0, int(round(float(loop_jitter_ms) * 1e-3 / self.sim_dt)))
        self.rng = np.random.default_rng([int(seed), 501])
        self.next_tick_step = 0
        self.last_apply_step = 0
        self.queue: collections.deque[tuple[int, np.ndarray, wire.Targets]] = collections.deque()
        self.sim_ticks = 0
        self.missed_sim_slots = 0
        self.dropped_ticks = 0
        self.dropped_late = 0  # --overrun drop: late Pi answers discarded
        self.pause_events = 0
        self.link_dead = False  # True after request_tick_fn returns None; caller must not mj_step

    def clear_queue(self) -> None:
        """Race-free track reset: drop pending applies and held schedule."""
        self.queue.clear()
        self.last_apply_step = 0

    def _next_nominal_period(self) -> int:
        if self.jit_steps <= 0:
            return self.decim
        return max(1, self.decim + int(self.rng.integers(-self.jit_steps, self.jit_steps + 1)))

    def before_physics_step(self, step: int, sim_t: float, request_tick_fn):
        # Once link_dead, never request another tick / advance the schedule. Still drain a queue entry that
        # was already latched for this step (caller aborts before mj_step either way).
        if not self.link_dead and step >= self.next_tick_step:
            self.sim_ticks += 1
            nom = self._next_nominal_period()
            res = request_tick_fn(step, sim_t)
            if res is None:
                # Caller exhausted the pause budget (or quit). Do NOT advance next_tick_step.
                # Outer loop must abort/block before mj_step so the robot never walks on.
                self.dropped_ticks += 1
                self.link_dead = True
            else:
                rtt_s, msg = res
                rtt_s = float(rtt_s)
                comp_s = max(0.0, float(msg.compute_ms)) * 1e-3
                pipe = self.pipeline_s
                if self.act_jitter_s > 0.0:
                    pipe = max(0.0, pipe + float(self.rng.uniform(-self.act_jitter_s, self.act_jitter_s)))
                dwell_ms = float(getattr(msg, "dwell_ms", -1.0))
                dwell_s = dwell_ms * 1e-3 if dwell_ms >= 0.0 else None
                # the round trip bounds the dwell; above it only a stepped Pi wall clock. A replayed brain is the
                # exception: its dwell is a board's measurement, which this rig's round trip cannot bound.
                if dwell_s is None:
                    pi_s = comp_s
                elif self.rig == "emu":
                    pi_s = max(dwell_s, comp_s)
                else:
                    pi_s = max(min(dwell_s, rtt_s), comp_s)
                cpart = comp_s
                io_s = can_s = fixed_s = rig_s = 0.0
                if self.delay_from == "fixed":
                    if comp_s + self.bus_delay_s > self.fixed_s:
                        can_s = self.bus_delay_s
                    else:
                        cpart, fixed_s = 0.0, self.fixed_s
                elif self.delay_from == "pi":
                    # Never apply Mac RTT here. Missing dwell (old onboard) -> compute + CAN only; the run
                    # warns via pi_timed_ticks == 0. Mac / Ethernet stay out of the simulated robot.
                    if dwell_s is not None:
                        io_s, can_s = pi_s - comp_s, self.bus_delay_s
                        self.pi_timed_ticks += 1
                    else:
                        can_s = self.bus_delay_s
                elif rtt_s >= comp_s + self.bus_delay_s:
                    io_s, rig_s = pi_s - comp_s, rtt_s - pi_s     # only --delay-from rtt: RIG inside applied
                else:
                    can_s = self.bus_delay_s
                eff_s = cpart + io_s + can_s + fixed_s + rig_s + pipe
                raw_step = step + eff_s / self.sim_dt
                if self.motor_every > 1 and self.delay_from != "fixed":
                    latched = int(math.ceil((raw_step - 1e-9) / self.motor_every)) * self.motor_every
                    latched = max(step + 1, latched)
                else:
                    latched = max(step, int(round(raw_step)))
                apply_step = max(latched, self.last_apply_step)
                self.last_apply_step = apply_step
                self.trace.append((step, float(sim_t), int(getattr(msg, "sensor_seq", -1)), cpart, io_s, can_s, fixed_s, rig_s, pipe,
                                   (latched - raw_step) * self.sim_dt, (apply_step - latched) * self.sim_dt,
                                   (apply_step - step) * self.sim_dt, comp_s,
                                   math.nan if dwell_s is None else dwell_s, rtt_s))
                # measured Pi interval for the next sensor (real robot: schedule slips; never snap to a fixed grid)
                meas_s = pi_s if dwell_s is not None else comp_s
                late = meas_s > self.policy_dt + 1e-9
                if self.overrun == "drop" and late:
                    self.dropped_late += 1
                else:
                    self.queue.append((apply_step, np.asarray(msg.targets, dtype=np.float64), msg))
                sched_steps = max(nom, int(round(max(self.policy_dt, meas_s) / self.sim_dt)))
                if sched_steps > self.decim:
                    self.missed_sim_slots += (sched_steps - 1) // self.decim
                self.next_tick_step = step + sched_steps
        applied = None
        while self.queue and self.queue[0][0] <= step:
            _, tgts, msg = self.queue.popleft()
            applied = (tgts, msg)
        return applied

    def summary(self) -> dict:
        return {
            "sim_ticks": self.sim_ticks,
            "missed_sim_slots": self.missed_sim_slots,
            "dropped_ticks": self.dropped_ticks,
            "dropped_late": self.dropped_late,
            "pause_events": self.pause_events,
            "link_dead": bool(self.link_dead),
            "overrun": self.overrun,
            "pipeline_ms": round(self.pipeline_s * 1e3, 2),
            "act_jitter_ms": round(self.act_jitter_s * 1e3, 2),
            "delay_from": self.delay_from,
            "fixed_delay_ms": round(self.fixed_s * 1e3, 2) if self.delay_from == "fixed" else None,
            "pi_timed_ticks": self.pi_timed_ticks,
        }

    def latency_summary(self, drops: dict | None = None, obs_ms: tuple[float, float] | None = None,
                        card_sha: str = "") -> dict:
        return latency_breakdown(self.trace, self.delay_from, self.policy_dt, self.motor_every * self.sim_dt,
                                 can_ms=self.bus_delay_s * 1e3, fixed_ms=self.fixed_s * 1e3,
                                 drops=drops or {"total": self.dropped_ticks}, obs_ms=obs_ms,
                                 rig=self.rig, card_sha=card_sha)


# ------------------------------------------------------------------------------------- latency breakdown
# Which parts of a tick's applied delay belong to which kind. REAL: measured on the Pi, and the robot has it too.
# MODEL: robot hardware the rig cannot measure (assumed values). RIG: the Mac and the cable, which the robot does
# not have; a result that carries any of it understates the policy.
_GROUPS = {"pi_compute": ("compute",), "pi_io": ("pi_io",),
           "model": ("can", "fixed", "controller", "frame", "hold"), "rig": ("rig",)}
GROUP_KIND = {"pi_compute": "REAL", "pi_io": "REAL", "model": "MODEL", "rig": "RIG"}
# EMU: a board measured this, but not on this run. A replayed brain reads its compute and I/O back from a
# timing card, so the numbers are a board's and the robot has them, yet nothing here measured them. They are
# not RIG, because the Mac and the cable are not in them; they are not REAL either, because this run did not
# measure them. A run with any EMU in it screens policies and can never be a readiness verdict.
EMU_GROUP_KIND = {**GROUP_KIND, "pi_compute": "EMU", "pi_io": "EMU"}
KINDS = ("REAL", "EMU", "MODEL", "RIG")


def group_kind(rig: str = "pi") -> dict[str, str]:
    return EMU_GROUP_KIND if rig == "emu" else GROUP_KIND


def _st(x) -> dict | None:
    a = np.asarray(x, float)
    a = a[np.isfinite(a)]
    if not a.size:
        return None
    return {"median": round(float(np.median(a)), 2), "p99": round(float(np.percentile(a, 99)), 2),
            "max": round(float(a.max()), 2)}


def _groups_ms(A: np.ndarray) -> dict[str, np.ndarray]:
    return {k: sum(A[:, _TI[c]] for c in cs) * 1e3 for k, cs in _GROUPS.items()}


def _causes(g: dict[str, np.ndarray]) -> np.ndarray:
    """Per tick, the part furthest above its own median: what made that tick slower than usual."""
    names = list(_GROUPS)
    exc = np.stack([g[k] - float(np.median(g[k])) for k in names], axis=1)
    return np.asarray(names)[np.argmax(exc, axis=1)]


def latency_breakdown(trace, delay_from: str, policy_dt: float, motor_dt: float, can_ms: float = 2.0,
                      fixed_ms: float = 10.0, drops: dict | None = None,
                      obs_ms: tuple[float, float] | None = None, rig: str = "pi",
                      card_sha: str = "") -> dict:
    """The applied delay over a run, split into REAL / EMU / MODEL / RIG parts, with every tick that came out at
    least one motor frame slower than usual, or over the policy period, put down to the part that made it so."""
    drops = dict(drops or {"total": 0})
    kinds = group_kind(rig)
    out = {"delay_from": delay_from, "ticks": len(trace), "policy_dt_ms": round(policy_dt * 1e3, 2),
           "motor_frame_ms": round(motor_dt * 1e3, 2), "brain": rig, "card_sha": card_sha,
           "assumed": {"can_write_ms": round(can_ms, 2), "fixed_ms": round(fixed_ms, 2) if delay_from == "fixed" else None,
                       "sensor_age_ms": list(obs_ms) if obs_ms else None},
           "dropped": drops}
    rig_drops = int(drops.get("rig", 0)) + int(drops.get("no_reply", 0))
    if not trace:
        out["rig_free"] = rig_drops == 0
        return out
    A = np.asarray(trace, float)
    col = lambda c: A[:, _TI[c]] * 1e3          # noqa: E731
    applied, comp, dwell, rtt = col("applied"), col("meas_compute"), col("meas_dwell"), col("meas_rtt")
    g = _groups_ms(A)
    cause = _causes(g)
    slow = applied >= float(np.median(applied)) + motor_dt * 1e3 - 1e-6
    over = applied > policy_dt * 1e3 + 1e-6
    tot = max(float(applied.sum()), 1e-9)
    out.update({
        "applied_ms": _st(applied), "applied_mean_ms": round(float(applied.mean()), 2),
        "mean_ms": {k: round(float(v.mean()), 2) for k, v in g.items()},
        "share": {kind: round(float(sum(g[k].sum() for k in g if kinds[k] == kind)) / tot, 3)
                  for kind in KINDS},
        "real": {"pi_compute_ms": _st(comp), "pi_io_ms": _st(dwell - comp)},
        "model": {"controller_ms": _st(col("controller")), "motor_frame_wait_ms": _st(col("frame")),
                  "order_hold_ms": _st(col("hold"))},
        "rig": {"ethernet_mac_ms": _st(rtt - dwell), "in_applied_ms": _st(g["rig"]), "round_trip_ms": _st(rtt)},
        "slow_ticks": int(slow.sum()), "slow_by": {k: int((cause[slow] == k).sum()) for k in _GROUPS},
        "over_budget_ticks": int(over.sum()), "over_by": {k: int((cause[over] == k).sum()) for k in _GROUPS},
        "worst": [{"t_sim": round(float(A[i, _TI["t_sim"]]), 3), "applied_ms": round(float(applied[i]), 2),
                   **{f"{k}_ms": round(float(g[k][i]), 2) for k in _GROUPS}, "cause": str(cause[i])}
                  for i in np.argsort(-applied, kind="stable")[:3]],
    })
    out["rig_free"] = bool(float(g["rig"].max()) == 0.0 and rig_drops == 0)
    return out


def _s(st) -> str:
    return "-" if not st else f"{st['median']:.2f} / {st['p99']:.2f} / {st['max']:.2f}"


def _by(d: dict) -> str:
    lbl = {"pi_compute": "Pi compute", "pi_io": "Pi I/O", "model": "robot model", "rig": "RIG"}
    return ", ".join(f"{lbl[k]} {v}" for k, v in d.items() if v) or "-"


def format_latency(b: dict) -> list[str]:
    """Lines for a run report: each part of the applied delay with its kind, then what made ticks late."""
    if "note" in b and "assumed" not in b:
        return [b["note"]]
    if "assumed" not in b:
        return [f"latency (delay from '{b.get('delay_from', '?')}'): no answered ticks / no breakdown yet"]
    a, fixed = b["assumed"], b["delay_from"] == "fixed"
    head = (f"latency, sensor frame -> command at the motor, ms (median / p99 / max over {b['ticks']} ticks, "
            f"delay from '{b['delay_from']}'):")
    if not b["ticks"]:
        return [head, "  no answered ticks"]
    rig_in = (b["rig"]["in_applied_ms"] or {}).get("max", 0.0) > 0.0
    # A replayed brain's compute and I/O are a board's numbers read back from a card, not measurements of this
    # run, so they are labelled EMU and the reader is told the run cannot be a readiness verdict.
    emu = b.get("brain") == "emu"
    k = "EMU " if emu else "REAL"
    L = [head]
    if emu:
        L.append(f"  (EMULATED BRAIN, card {str(b.get('card_sha') or '')[:12]}…: the Pi parts below were "
                 f"measured on a board earlier and replayed here, not measured on this run. SCREENING ONLY.)")
    L += [f"  {k}   Pi compute (policy inference)          {_s(b['real']['pi_compute_ms'])}"
          + ("   measured; applied only where compute + CAN > the fixed delay" if fixed else
             ("   replayed from the card" if emu else "")),
          f"  {k}   Pi wake-up + I/O (packet in -> reply)   {_s(b['real']['pi_io_ms'])}"
          + ("   measured, not applied" if fixed else ("   replayed from the card" if emu else ""))]
    if fixed:
        L.append(f"  MODEL  fixed delay (--fixed-delay-ms)          {a['fixed_ms']:.2f}   assumed, motor frame included")
    L.append(f"  MODEL  CAN command write (--bus-delay-ms)      {a['can_write_ms']:.2f}   assumed"
             + (", only on compute overruns" if fixed else ""))
    L.append(f"  MODEL  motor-controller cycle (--act-lag-ms)   {_s(b['model']['controller_ms'])}   assumed")
    if not fixed:
        L.append(f"  MODEL  wait for the next 200 Hz motor frame    {_s(b['model']['motor_frame_wait_ms'])}")
    if (b["model"]["order_hold_ms"] or {}).get("max", 0.0) > 0.0:
        L.append(f"  MODEL  held behind the previous command        {_s(b['model']['order_hold_ms'])}")
    if rig_in:
        L.append(f"  RIG    Ethernet + Mac, IN the applied delay    {_s(b['rig']['in_applied_ms'])}")
    m = b["mean_ms"]
    L.append(f"  =      applied to the simulated robot          {_s(b['applied_ms'])}   mean {b['applied_mean_ms']:.2f} = "
             f"{'EMU' if emu else 'REAL'} {m['pi_compute'] + m['pi_io']:.2f} + MODEL {m['model']:.2f} + "
             f"RIG {m['rig']:.2f}")
    L.append(f"  RIG    Ethernet + Mac (round trip - Pi time)   {_s(b['rig']['ethernet_mac_ms'])}   "
             + ("APPLIED (delay from the round trip)" if rig_in else "measured, NOT applied"))
    if a.get("sensor_age_ms"):
        d, j = a["sensor_age_ms"]
        L.append(f"  MODEL  sensor age when sent to the Pi          {d:.1f} +-{j:.1f}   profile obs delay, before the Pi")
    L.append(f"  slower than usual (>= {b['motor_frame_ms']:g} ms over the median): {b['slow_ticks']} ticks, "
             f"by {_by(b['slow_by'])}")
    L.append(f"  over the {b['policy_dt_ms']:g} ms policy period: {b['over_budget_ticks']} ticks, by {_by(b['over_by'])}")
    d = b["dropped"]
    L.append(f"  dropped ticks (old command held a tick longer): {d.get('total', 0)}"
             + (f" (rig held an on-time reply {d.get('rig', 0)}, Pi late {d.get('pi', 0)}, never answered "
                f"{d.get('no_reply', 0)})" if d.get("total", 0) else ""))
    if b["rig_free"] and emu:
        L.append("  -> no rig latency reached the simulated robot, but the Pi parts were REPLAYED, not measured "
                 "here: this run screens the policy and is not a readiness verdict. Re-run it on a board "
                 "before judging it.")
    elif b["rig_free"]:
        L.append("  -> no rig latency reached the simulated robot: every applied part was measured on the Pi or is "
                 "the robot model above")
    else:
        why = []
        if rig_in:
            why.append(f"{100 * b['share']['RIG']:.0f} % of the applied delay")
        if d.get("rig", 0) or d.get("no_reply", 0):
            why.append(f"{d.get('rig', 0) + d.get('no_reply', 0)} dropped ticks")
        L.append(f"  -> RIG LATENCY REACHED THE SIMULATED ROBOT ({', '.join(why)}): this run understates the policy")
    return L


def latency_line(b: dict) -> str:
    """One line for a benchmark row."""
    if not b or not b.get("ticks"):
        return "latency: no answered ticks"
    m, ap, d = b["mean_ms"], b["applied_ms"], b["dropped"]
    rig_in = m["rig"] > 0.0
    em = b["rig"]["ethernet_mac_ms"] or {}
    return (f"applied mean {b['applied_mean_ms']:.1f} ms = REAL {m['pi_compute'] + m['pi_io']:.1f} + MODEL "
            f"{m['model']:.1f} + RIG {m['rig']:.1f} (p99 {ap['p99']:.1f}, max {ap['max']:.1f}); Ethernet+Mac p99 "
            f"{em.get('p99', float('nan')):.1f} {'APPLIED' if rig_in else 'not applied'}; slow {b['slow_ticks']} "
            f"(rig {b['slow_by']['rig']}), over {b['policy_dt_ms']:g} ms {b['over_budget_ticks']} "
            f"(rig {b['over_by']['rig']}), dropped {d.get('total', 0)} (rig {d.get('rig', 0) + d.get('no_reply', 0)})")


LATENCY_CSV_COLS = ("t_sim", "sensor_seq", "applied_ms", "real_pi_compute_ms", "real_pi_io_ms", "model_can_ms",
                    "model_fixed_ms", "model_controller_ms", "model_frame_wait_ms", "model_order_hold_ms",
                    "rig_in_applied_ms", "meas_compute_ms", "meas_dwell_ms", "meas_round_trip_ms",
                    "rig_ethernet_mac_ms", "slowest_part")


def write_latency_csv(path, trace, drop_rows=()) -> None:
    """Per-tick trace of the breakdown (ms), for comparing the rig with timings measured on the robot."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(LATENCY_CSV_COLS)
        if trace:
            A = np.asarray(trace, float)
            cause = _causes(_groups_ms(A))
            for r, c in zip(A, cause):
                ms = {k: r[_TI[k]] * 1e3 for k in TRACE_COLS[3:]}
                w.writerow([f"{r[_TI['t_sim']]:.3f}", int(r[_TI["sensor_seq"]]), f"{ms['applied']:.3f}",
                            *(f"{ms[k]:.3f}" for k in ("compute", "pi_io", "can", "fixed", "controller", "frame",
                                                       "hold", "rig", "meas_compute")),
                            "" if math.isnan(ms["meas_dwell"]) else f"{ms['meas_dwell']:.3f}",
                            f"{ms['meas_rtt']:.3f}",
                            "" if math.isnan(ms["meas_dwell"]) else f"{ms['meas_rtt'] - ms['meas_dwell']:.3f}", c])
        for seq, t_sim, why in drop_rows:
            w.writerow([f"{t_sim:.3f}", seq, *[""] * 13, f"dropped:{why}"])


class DropLedger:
    """Why sim-clock ticks went unanswered. A reply that turns up after the wait still carries the Pi's own
    sensor-to-reply time: under the wait, the Pi answered on time and the rig (Mac, cable) held the reply; over it,
    the Pi itself was late. A tick that never gets a reply was lost on the cable or met a stalled Pi."""

    def __init__(self, wait_s: float):
        self.wait_ms = float(wait_s) * 1e3
        self.pending: dict[int, float] = {}
        self.causes: dict[int, str] = {}

    def dropped(self, sensor_seq: int, t_sim: float) -> None:
        self.pending[int(sensor_seq)] = float(t_sim)

    def late_reply(self, msg) -> None:
        seq = int(msg.sensor_seq)
        if seq in self.pending and seq not in self.causes:
            d = float(getattr(msg, "dwell_ms", -1.0))
            self.causes[seq] = "unknown" if d < 0.0 else ("pi" if d >= self.wait_ms else "rig")

    def rows(self) -> list[tuple[int, float, str]]:
        return [(s, t, self.causes.get(s, "no_reply")) for s, t in sorted(self.pending.items())]

    def summary(self) -> dict:
        return summarize_drops(self.rows(), self.wait_ms)


def summarize_drops(rows, wait_ms: float) -> dict:
    c = [why for _, _, why in rows]
    return {"total": len(c), "rig": c.count("rig"), "pi": c.count("pi"), "no_reply": c.count("no_reply"),
            "unknown": c.count("unknown"), "wait_ms": round(float(wait_ms), 1)}


def wait_target_reply(sock, run_id: int, expected_sensor_seq: int, newest: wire.Newest,
                      timeout_s: float = 0.1, on_stale=None) -> tuple[float, wire.Targets] | None:
    """Wait up to `timeout_s` for the Pi's Targets packet matching `expected_sensor_seq` (or newer). Replies to
    earlier ticks that turn up meanwhile go to `on_stale(msg)`."""
    deadline = time.perf_counter() + timeout_s
    while True:
        while True:
            try:
                b = sock.recv(2048)
            except (BlockingIOError, InterruptedError):
                break
            msg = wire.unpack(b)
            if isinstance(msg, wire.Targets) and msg.run_id == run_id and newest.accept(msg):
                if msg.sensor_seq >= expected_sensor_seq:
                    return max(0.0, time.perf_counter() - msg.t_echo), msg
                if on_stale is not None:
                    on_stale(msg)
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            return None
        select.select([sock], [], [], min(rem, 0.005))


def wait_reply_resend(sock, run_id: int, expected_sensor_seq: int, newest: wire.Newest, packet: bytes, peer,
                      pause_s: float = PAUSE_WAIT_S, max_retries: int | None = MAX_PAUSE_RETRIES,
                      on_stale=None, on_pause=None, should_abort=None) -> tuple[float, wire.Targets] | None:
    """Wait for the reply to `expected_sensor_seq`, resending the same sensor `packet` every `pause_s`.

    The sim must stay paused across retries so network silence never becomes robot delay. Returns None after
    `max_retries` pauses with no answer, or immediately if `should_abort()` is true (e.g. viewer quit).
    Pass `max_retries=None` for an infinite wait (cockpit: keep the viewer alive inside `on_pause`).
    """
    attempt = 0
    while True:
        got = wait_target_reply(sock, run_id, expected_sensor_seq, newest, timeout_s=pause_s, on_stale=on_stale)
        if got is not None:
            return got
        if should_abort is not None and should_abort():
            return None
        if max_retries is not None and attempt >= max_retries:
            return None
        attempt += 1
        if on_pause is not None:
            on_pause(attempt)
            if should_abort is not None and should_abort():
                return None
        try:
            sock.sendto(packet, peer)
        except OSError:
            pass


def _default_ping_probe(ip: str) -> tuple[int, str]:
    cmd = ["ping", "-n", "-c", "1", "-t" if sys.platform == "darwin" else "-W", "1", ip]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=2.0)
        return r.returncode, r.stdout
    except Exception as e:  # noqa: BLE001
        return 1, str(e)


def _ping_stream_cmds(ip: str, interval_s: float) -> list[list[str]]:
    """Continuous ping command lines to try in order."""
    base = [shutil.which("ping") or "ping", "-n", "-i", f"{interval_s:g}"]
    if sys.platform == "darwin":
        return [base + [ip]]                       # prints "Request timeout for icmp_seq N" for misses
    return [base + ["-O", ip], base + [ip]]        # -O (report misses) is iputils-only


class LinkMonitor:
    """1 Hz background ICMP ping logger so network dropouts leave evidence on both Mac and Pi.

    With the default probe, one long-lived `ping` child per peer is read line by line. Forking a big Python
    process once a second (subprocess.run per sample) stalled the control thread next to it by several ms each
    time; that path is kept only for an injected probe_fn.
    """

    def __init__(self, peer_ip: str = "", csv_path: Path | str | None = None, interval_s: float = 1.0,
                 probe_fn=_default_ping_probe, enabled: bool = True):
        self.enabled = bool(enabled)
        self.peer_ip = str(peer_ip)
        self.interval_s = float(interval_s)
        self._probe = probe_fn
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._seen: set[int] = set()
        self._lost_seqs: set[int] = set()
        self.sent = 0
        self.lost = 0
        self.max_ms = 0.0
        self._f = None
        self._w = None
        if csv_path and self.enabled:
            p = Path(csv_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(p, "w", newline="")
            self._w = csv.writer(self._f)
            self._w.writerow(["wall_time", "peer_ip", "ok", "rtt_ms"])

    def set_peer(self, ip: str) -> None:
        if ip and ip != self.peer_ip:
            self.peer_ip = ip

    def sample_once(self) -> None:
        ip = self.peer_ip
        if not ip or ip in ("127.0.0.1", "localhost"):
            if self._probe is _default_ping_probe:
                return
        rc, out = self._probe(ip)
        m = _PING_TIME_RE.search(out or "")
        ok = int(rc == 0 and m is not None)
        rtt = float(m.group(1)) if m else None
        with self._lock:
            self.sent += 1
            if not ok:
                self.lost += 1
            elif rtt is not None:
                self.max_ms = max(self.max_ms, rtt)
            self._write_row(ip, ok, rtt)

    def _write_row(self, ip: str, ok: int, rtt: float | None) -> None:
        if self._w is not None:
            self._w.writerow([f"{time.time():.3f}", ip, ok, f"{rtt:.3f}" if rtt is not None else ""])
            self._f.flush()

    def parse_line(self, ip: str, line: str) -> None:
        """One line of continuous `ping` output. Each icmp_seq counts once; a late reply undoes its miss."""
        m_seq = _PING_SEQ_RE.search(line)
        if m_seq is None:
            return
        seq = int(m_seq.group(1))
        m_t = _PING_TIME_RE.search(line)
        with self._lock:
            new = seq not in self._seen
            self._seen.add(seq)
            if m_t is not None:
                if seq in self._lost_seqs:
                    self._lost_seqs.discard(seq)
                    self.lost -= 1
                elif not new:
                    return                         # duplicate reply
                if new:
                    self.sent += 1
                rtt = float(m_t.group(1))
                self.max_ms = max(self.max_ms, rtt)
                self._write_row(ip, 1, rtt)
            elif new and _PING_LOST_RE.search(line):
                self.sent += 1
                self.lost += 1
                self._lost_seqs.add(seq)
                self._write_row(ip, 0, None)

    def _stream(self) -> None:
        while not self._stop.is_set():
            ip = self.peer_ip
            if not ip or ip in ("127.0.0.1", "localhost"):
                self._stop.wait(self.interval_s)
                continue
            for cmd in _ping_stream_cmds(ip, self.interval_s):
                try:
                    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                         bufsize=1)
                except OSError:
                    return                         # no ping binary: no link evidence, nothing to retry
                with self._lock:
                    self._proc = p
                    self._seen.clear()
                    self._lost_seqs.clear()
                parsed = 0
                for line in p.stdout:
                    if self._stop.is_set() or self.peer_ip != ip:
                        break
                    if _PING_SEQ_RE.search(line):
                        parsed += 1
                        self.parse_line(ip, line)
                p.terminate()
                try:
                    p.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    p.kill()
                with self._lock:
                    self._proc = None
                if parsed or self._stop.is_set() or self.peer_ip != ip:
                    break                          # it worked (or we were told to stop): no fallback variant
            if not self._stop.is_set():
                self._stop.wait(5.0 * self.interval_s)

    def start(self) -> None:
        if not self.enabled:
            return

        def _loop():
            while not self._stop.is_set():
                if self.peer_ip:
                    self.sample_once()
                self._stop.wait(self.interval_s)
        target = self._stream if self._probe is _default_ping_probe else _loop
        threading.Thread(target=target, daemon=True, name="link-ping").start()

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
            if self._f is not None:
                self._f.close()
                self._f = None
                self._w = None

    def summary(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "pings_sent": self.sent,
                "pings_lost": self.lost,
                "ping_max_ms": round(self.max_ms, 3) if self.max_ms > 0 else None,
            }

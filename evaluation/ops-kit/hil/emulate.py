"""Replay a board's measured timing on a laptop, so the three boards only spend time on candidates worth it.

Measuring a policy's compute on a Pi is cheap: `hil.py runtime pi` is a few thousand inference iterations with
no physics and no cases, about a minute per policy. Running the bench is what costs hours, and nothing about
physics needs ARM. So the boards keep measuring every policy's compute, the laptops run the physics, and the
brain on the laptop reports the *card's* numbers rather than its own.

Two cards, because the two quantities have different scope:

- a **compute card** per policy (`policy_sha256` + `deploy_sha`), the distribution of `compute_ms` on the board;
- an **I/O card** per board, which is policy-independent: `pi_wake_ms`, `pi_prep_ms`, and the temperature,
  clock and undervoltage trajectory that `HealthMonitor` would have sampled.

Both are drawn by inverse-CDF from a stored quantile grid, so the tail is reproduced and not just two
percentiles. The draws come off a seeded generator, so a lane replays the same timing on any machine.

What this does NOT reproduce, and why an emulator run is never a readiness verdict: a real board's slow ticks
cluster (cache eviction, thermal, the scheduler), and independent draws do not. For a policy that sits close to
the 20 ms period that flatters it. `too_slow_ticks` is the other half of the honesty: when this machine cannot
even keep inside the board's own compute time, the number reported is this machine's, and the lane stops rather
than quietly scoring a policy against a laptop.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = 1
KIND_COMPUTE = "compute"
KIND_IO = "io"
MODES = ("declare", "sleep")
# A card older than this is refused: a board's compute moves with its clock, its thermal state and its wheel.
MAX_CARD_AGE_H = 24.0
MIN_TICKS = 200                      # below this a quantile grid's tail is one or two samples, not a shape
POLICY_PERIOD_MS = 20.0              # how often a run calls the policy, and so how often a card should
# Fraction of ticks where this machine was slower than the board before the lane is not worth continuing.
DEFAULT_MAX_TOO_SLOW = 0.02
# The probability grid every card stores. Dense in the tail: the p99 and the max are what overrun the period.
QUANTILES: tuple[float, ...] = (
    0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70,
    0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 1.0,
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quantile_grid(samples) -> dict[str, list[float]]:
    """The stored shape of a measured distribution: a probability grid and the value at each point."""
    a = np.asarray(list(samples), dtype=float)
    a = a[np.isfinite(a)]
    if not a.size:
        raise ValueError("no finite samples to build a quantile grid from")
    return {"q": [float(q) for q in QUANTILES],
            "ms": [float(v) for v in np.quantile(a, QUANTILES, method="linear")]}


def board_stamp(*, mhz: float | None = None, load_sim: str = "", host: str = "") -> dict[str, Any]:
    """Who measured a card. Recorded on the board, compared on the Mac."""
    out = {"host": host or platform.node(), "machine": f"{platform.system()}/{platform.machine()}",
           "python": platform.python_version(), "load_sim": str(load_sim or "")}
    try:
        import torch
        out["torch"] = str(torch.__version__)
    except Exception:
        out["torch"] = ""
    if mhz is not None:
        out["mhz"] = float(mhz)
    return out


def card_age_h(card: dict) -> float | None:
    """Hours since the card was recorded, or None when it does not say."""
    from datetime import datetime, timezone
    created = card.get("created_at")
    if not created:
        return None
    try:
        ts = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - ts).total_seconds() / 3600.0


def load_card(path: str | Path, *, kind: str) -> dict:
    """Read a card, or raise ValueError. A malformed card must stop a lane, not be silently half-used."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise ValueError(f"no {kind} card at {p}")
    try:
        card = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"{p}: unreadable as a card ({e})") from e
    if not isinstance(card, dict):
        raise ValueError(f"{p}: a card is a JSON object")
    if int(card.get("schema") or 0) != SCHEMA:
        raise ValueError(f"{p}: card schema {card.get('schema')!r}, this build reads {SCHEMA}")
    if str(card.get("kind") or "") != kind:
        raise ValueError(f"{p}: this is a {card.get('kind')!r} card, a {kind!r} card was wanted")
    card["path"] = str(p)
    card["sha256"] = sha256_file(p)
    return card


class Draw:
    """Inverse-CDF sampling of a stored quantile grid, off a seeded generator."""

    def __init__(self, grid: dict, rng: np.random.Generator):
        self.q = np.asarray(grid["q"], dtype=float)
        self.ms = np.asarray(grid["ms"], dtype=float)
        if self.q.size != self.ms.size or self.q.size < 2:
            raise ValueError("a quantile grid needs matching q / ms arrays of at least two points")
        self.rng = rng

    def __call__(self) -> float:
        return float(np.interp(self.rng.random(), self.q, self.ms))

    @property
    def median(self) -> float:
        return float(np.interp(0.5, self.q, self.ms))


@dataclass
class EmuBrain:
    """The replayed board. Owns the draws, the synthesized health, and the reason a lane should stop."""

    compute: dict
    io: dict | None
    seed: int
    mode: str
    max_too_slow: float = DEFAULT_MAX_TOO_SLOW
    ticks: int = 0
    too_slow_ticks: int = 0
    worst_overshoot_ms: float = 0.0
    stop_reason: str = ""
    _t0: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"emu mode must be one of {MODES}, got {self.mode!r}")
        rng = np.random.default_rng([int(self.seed), 909])
        self._compute_draw = Draw(self.compute["compute_ms"], rng)
        self._wake_draw = Draw(self.io["pi_wake_ms"], rng) if self.io else None
        self._prep_draw = Draw(self.io["pi_prep_ms"], rng) if self.io else None
        h = (self.io or {}).get("health") or {}
        self._h_elapsed = np.asarray(h.get("elapsed_s") or [], dtype=float)
        self._h_temp = np.asarray(h.get("temp_c") or [], dtype=float)
        self._h_freq = np.asarray(h.get("freq_mhz") or [], dtype=float)
        self._h_undervolt = float(h.get("undervolt_rate") or 0.0)
        self._h_rng = np.random.default_rng([int(self.seed), 910])

    # ------------------------------------------------------------------ identity, for the handshake and resume

    @property
    def card_sha(self) -> str:
        return str(self.compute.get("sha256") or "")

    @property
    def card_machine(self) -> str:
        return str((self.compute.get("board") or {}).get("machine") or "")

    @property
    def card_load_sim(self) -> str:
        """What the board's onboard load was while the card was measured: that is what the timing represents."""
        return str((self.compute.get("board") or {}).get("load_sim") or "")

    # ------------------------------------------------------------------------------------------- per tick

    def target_compute_ms(self) -> float:
        return max(0.0, self._compute_draw())

    def io_ms(self) -> tuple[float, float]:
        """(wake, prep) in ms. Zeroes without an I/O card: unreported, never invented."""
        if self._wake_draw is None or self._prep_draw is None:
            return 0.0, 0.0
        return max(0.0, self._wake_draw()), max(0.0, self._prep_draw())

    def health(self) -> dict:
        """What HealthMonitor would have read on the board at this point of the run."""
        if not self._h_elapsed.size:
            return {"temp_c": None, "freq_mhz": None, "undervolt": None}
        t = time.monotonic() - self._t0
        temp = float(np.interp(t, self._h_elapsed, self._h_temp)) if self._h_temp.size else None
        freq = float(np.interp(t, self._h_elapsed, self._h_freq)) if self._h_freq.size else None
        uv = int(self._h_rng.random() < self._h_undervolt) if self._h_undervolt > 0.0 else 0
        return {"temp_c": temp, "freq_mhz": freq, "undervolt": uv}

    def note(self, local_ms: float, target_ms: float) -> float:
        """The compute_ms to report, and the running check that this machine can stand in for that board.

        What the machine has to manage differs by mode, so the check does too.

        In `declare` the card's time is reported whatever this machine spent, and the machine's own time is
        RIG: the host measures it as round trip and keeps it out of the applied delay. So the machine is not
        required to be faster than the board at all, only to answer before the next tick is due. Reporting
        `max(local, target)` here would be the mistake it looks like a safeguard: the elementwise maximum of
        two draws is not either distribution, so the replay would stop reproducing the card.

        In `sleep` the reply is backed by real elapsed time, so the machine genuinely has to fit inside the
        board's time, tick by tick. When it does not, the time really was spent and is reported."""
        self.ticks += 1
        if self.mode == "sleep":
            limit, out = target_ms, max(local_ms, target_ms)
        else:
            limit, out = POLICY_PERIOD_MS, target_ms
        if local_ms <= limit:
            return out
        self.too_slow_ticks += 1
        self.worst_overshoot_ms = max(self.worst_overshoot_ms, local_ms - limit)
        if not self.stop_reason and self.ticks >= MIN_TICKS and self.too_slow_ticks > self.max_too_slow * self.ticks:
            what = (f"slower than the card's board, so it could not spend the board's time without overrunning it"
                    if self.mode == "sleep" else
                    f"over the {POLICY_PERIOD_MS:g} ms policy period, so its reply was late however it was labelled")
            self.stop_reason = (
                f"this machine was {what} on {self.too_slow_ticks} of {self.ticks} ticks "
                f"({self.too_slow_ticks / self.ticks:.1%} > the {self.max_too_slow:.1%} budget), worst by "
                f"{self.worst_overshoot_ms:.1f} ms. Run fewer lanes on this machine, or run this policy on a "
                f"board.")
        return out

    # -------------------------------------------------------------------------------------------- reporting

    def summary(self) -> dict:
        return {
            "rig": "emu",
            "mode": self.mode,
            "seed": int(self.seed),
            "card": str(self.compute.get("path") or ""),
            "card_sha256": self.card_sha,
            "card_age_h": card_age_h(self.compute),
            "io_card": str((self.io or {}).get("path") or ""),
            "io_card_sha256": str((self.io or {}).get("sha256") or ""),
            "board": dict(self.compute.get("board") or {}),
            "compute_p50_ms": round(self._compute_draw.median, 3),
            "ticks": int(self.ticks),
            "too_slow_ticks": int(self.too_slow_ticks),
            "worst_overshoot_ms": round(self.worst_overshoot_ms, 3),
            "max_too_slow": float(self.max_too_slow),
            "stop_reason": self.stop_reason,
        }

    def report_lines(self) -> list[str]:
        s = self.summary()
        age = s["card_age_h"]
        board = s["board"]
        out = [f"[onboard] EMULATED BOARD: compute replayed from {Path(s['card']).name} "
               f"(sha {s['card_sha256'][:12]}…, {board.get('machine') or '?'}, "
               f"{'age %.1f h' % age if age is not None else 'age unknown'}, mode {s['mode']}, seed {s['seed']})",
               f"[onboard] this run is SCREENING, not a readiness verdict: the compute time is a replay of a "
               f"board's measurement of this policy, not a measurement of this run"]
        if s["ticks"]:
            why = ("slower than the card's board, so those ticks reported the time this machine really spent"
                   if s["mode"] == "sleep" else
                   f"over the {POLICY_PERIOD_MS:g} ms period, so those replies were late whatever they said")
            out.append(f"[onboard] this machine was {why}: {s['too_slow_ticks']} of {s['ticks']} ticks "
                       f"({s['too_slow_ticks'] / s['ticks']:.2%}, worst by {s['worst_overshoot_ms']:.1f} ms)")
        if s["stop_reason"]:
            out.append(f"[onboard] STOPPED: {s['stop_reason']}")
        return out


# --------------------------------------------------------------------------------------------- construction

def check_compute_card(card: dict, *, policy_sha: str, deploy_sha: str = "",
                       max_age_h: float = MAX_CARD_AGE_H, any_board: bool = False) -> list[str]:
    """Everything that stops this card standing in for this policy. Empty means it may be replayed."""
    bad: list[str] = []
    # The point of a card is to replay the robot's computer. A card recorded on a laptop replays the laptop:
    # on this Mac the same policy's median was 0.57 ms against a Pi 4's 5 ms, so a screening run off such a
    # card would give the policy nine tenths of its compute budget back. `any_board` is for testing the
    # emulator against itself, where a laptop card is the point.
    mach = str((card.get("board") or {}).get("machine") or "")
    if not any_board and mach.lower() not in ("linux/aarch64", "linux/armv7l", "linux/arm64"):
        bad.append(f"the card was measured on {mach or 'an unrecorded machine'!r}, which is not an ARM Linux "
                   f"board: replaying it would stand a laptop in for the robot's computer, which is the one "
                   f"substitution this is meant to prevent (--emu-any-board overrides, for testing the "
                   f"emulator itself)")
    got = str(card.get("policy_sha256") or "")
    if got != str(policy_sha):
        bad.append(f"the card was measured on policy {got[:12]}…, this brain loaded {str(policy_sha)[:12]}… "
                   f"(a card replays one checkpoint's compute, not another's)")
    want_dep = str(card.get("deploy_sha") or "")
    if deploy_sha and want_dep and want_dep != str(deploy_sha):
        bad.append(f"the card was measured against deploy.yaml {want_dep[:12]}…, this brain has "
                   f"{str(deploy_sha)[:12]}… (the observation size sets the compute time)")
    age = card_age_h(card)
    if age is None:
        bad.append("the card does not say when it was recorded")
    elif float(max_age_h) > 0.0 and age >= float(max_age_h):     # <=0 waives the limit, as --threads 0 does
        bad.append(f"the card is {age:.1f} h old, past the {max_age_h:.0f} h limit (re-measure on the board)")
    if str(card.get("verdict") or "") == "over":
        bad.append("the board's own runtime verdict on this policy was 'over' the 20 ms period: it cannot be "
                   "scored, emulated or not")
    # A scored run has the board's other 200 Hz daemons contending for its 1 MB L2. A card measured without
    # them is a quieter board than the one being stood in for, and it is quieter by more than the noise.
    ls = str((card.get("board") or {}).get("load_sim") or "")
    if ls != "hw":
        bad.append(f"the card was measured with load_sim {ls or 'unrecorded'!r}, not 'hw': without the board's "
                   f"other onboard daemons it is a quieter board than a scored run has "
                   f"(re-measure with --load-sim hw)")
    # A tight-loop card is a different quantity from what a run applies: see compute_card_from_ticks. It is
    # measured ~3x low at the median, in the policy's favour, so it cannot be replayed as if it were a run's.
    src = str(card.get("compute_source") or "")
    if src == "tight-loop":
        bad.append("the card was benchmarked back-to-back, not once per policy period: that keeps the weights "
                   "in cache and measures the median about 3x low, in the policy's favour (record it from a "
                   "run's tick CSV with --from-ticks, or at the policy cadence with --cadence-ms 20)")
    elif src not in ("ticks", "cadence"):
        bad.append(f"the card does not say how its compute was measured (compute_source {src!r}); a card from "
                   f"before this check cannot be told apart from a tight-loop one, so re-record it")
    try:
        Draw(card["compute_ms"], np.random.default_rng(0))
    except (KeyError, TypeError, ValueError) as e:
        bad.append(f"the card has no usable compute_ms grid ({e})")
    return bad


def from_args(a, *, policy: str | Path) -> EmuBrain | None:
    """Build the emulated brain from CLI args, or None on a board. Refuses before a single tick."""
    path = getattr(a, "emulate", None)
    if not path:
        return None
    try:
        card = load_card(path, kind=KIND_COMPUTE)
    except ValueError as e:
        raise SystemExit(f"[onboard] REFUSING --emulate: {e}")
    io = None
    io_path = getattr(a, "io_card", None)
    if io_path:
        try:
            io = load_card(io_path, kind=KIND_IO)
        except ValueError as e:
            raise SystemExit(f"[onboard] REFUSING --io-card: {e}")

    import gates as _gates
    hashes = _gates.hashes(policy)
    pol_sha = str(hashes.get("final_pt") or "")
    dep_sha = str(hashes.get("deploy_yaml") or "")
    bad = check_compute_card(card, policy_sha=pol_sha, deploy_sha=dep_sha,
                             max_age_h=float(getattr(a, "emu_max_card_age_h", MAX_CARD_AGE_H)),
                             any_board=bool(getattr(a, "emu_any_board", False)))
    if bad:
        for b in bad:
            print(f"[onboard] REFUSING --emulate: {b}", file=sys.stderr, flush=True)
        raise SystemExit(2)

    return EmuBrain(compute=card, io=io, seed=int(getattr(a, "emu_seed", 0) or 0),
                    mode=str(getattr(a, "emu_mode", "declare") or "declare"),
                    max_too_slow=float(getattr(a, "emu_max_too_slow", DEFAULT_MAX_TOO_SLOW)))


# ------------------------------------------------------------------------------------------- writing cards

def compute_card(row: dict, *, policy: str | Path) -> dict:
    """A compute card from one `runtime.pi_check` row. Recorded ON THE BOARD: the numbers are its own."""
    if "compute_ms" not in row:
        raise ValueError("this row has no compute_ms grid: re-measure with a build that records one")
    return {
        "schema": SCHEMA,
        "kind": KIND_COMPUTE,
        "policy": str(policy),
        "policy_sha256": str(row.get("policy_sha256") or ""),
        "deploy_sha": str(row.get("deploy_sha") or ""),
        "obs_dim": int(row.get("obs_dim") or 0),
        "threads": int(row.get("threads") or 1),
        "iters": int(row.get("iters") or 0),
        "board": dict(row.get("board") or {}),
        "stock_scale": float(row.get("stock_scale") or 1.0),
        "compute_ms": dict(row["compute_ms"]),
        "p50_ms": row.get("p50_ms"),
        "p99_ms": row.get("p99_ms"),
        "max_ms": row.get("max_ms"),
        "scaled_p99_ms": row.get("scaled_p99_ms"),
        "verdict": str(row.get("verdict") or ""),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def run_record(csv_path: str | Path) -> dict:
    """The `<stem>_run.json` onboard.py writes beside a tick CSV, or {} when there is none."""
    p = Path(csv_path).expanduser()
    p = p.with_name(f"{p.stem}_run.json")
    if not p.is_file():
        return {}
    try:
        rec = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return rec if isinstance(rec, dict) else {}


def compute_card_from_ticks(csv_path: str | Path, *, policy: str | Path = "", policy_sha: str = "",
                            deploy_sha: str = "") -> dict:
    """A compute card from one short HIL run's `onboard_ticks.csv`, recorded on the board.

    This is the faithful source, and the default. The alternative, benchmarking the policy in a loop, measures a
    different quantity: back-to-back calls keep the weights in cache, so the median comes out about 3x low,
    while the loop concentrates the contention bursts and the tail comes out high. The `compute_ms` column is
    the number the host actually applies, measured the way a run measures it.

    Which policy ran and whether the board's other daemons were running are read from the run record beside the
    CSV, not from arguments: a mislabelled card is worse than no card."""
    import csv as _csv

    path = Path(csv_path).expanduser()
    if not path.is_file():
        raise ValueError(f"no tick CSV at {path}")
    rec = run_record(path)
    if not rec:
        raise ValueError(f"no run record beside {path} (expected {path.stem}_run.json): without it the policy "
                         f"and the board's load while it ran would be taken on trust. Re-record the run with a "
                         f"build that writes one")
    if str(rec.get("rig") or "") == "emu":
        raise ValueError(f"{path} is itself an emulated run: a card built from it would replay a replay")
    if float(rec.get("inject_delay_ms") or 0.0) > 0.0:
        raise ValueError(f"{path} ran with --inject-delay-ms {rec['inject_delay_ms']:g}: that is a diagnostic "
                         f"delay, not this policy's compute")
    ms: list[float] = []
    over = 0
    with open(path, newline="") as f:
        for r in _csv.DictReader(f):
            try:
                v = float(r.get("compute_ms") or "nan")
            except (TypeError, ValueError):
                continue
            if np.isfinite(v) and v >= 0.0:
                ms.append(v)
                over += 1 if str(r.get("over_budget") or "0").strip() in ("1", "True", "true") else 0
    if len(ms) < MIN_TICKS:
        raise ValueError(f"{path} has {len(ms)} usable compute_ms rows, fewer than the {MIN_TICKS} a card needs "
                         f"(run a longer case, or several and concatenate)")
    pol_sha = str(rec.get("policy_sha256") or policy_sha)
    if policy_sha and pol_sha != policy_sha:
        raise ValueError(f"the run record says policy {pol_sha[:12]}…, the policy given is {policy_sha[:12]}…")
    grid = quantile_grid(ms)
    p99 = float(np.interp(0.99, grid["q"], grid["ms"]))
    board = board_stamp(load_sim=str(rec.get("load_sim") or ""))
    for k, v in (("machine", rec.get("machine")), ("python", rec.get("python")), ("torch", rec.get("torch"))):
        if v:                                   # the board that ran it, not whatever machine reads the CSV
            board[k] = str(v)
    return {
        "schema": SCHEMA,
        "kind": KIND_COMPUTE,
        "policy": str(rec.get("policy") or policy),
        "policy_sha256": pol_sha,
        "deploy_sha": str(rec.get("deploy_sha") or deploy_sha),
        "threads": int(rec.get("threads") or 1),
        "iters": len(ms),
        "board": board,
        "stock_scale": 1.0,
        "compute_ms": grid,
        "compute_source": "ticks",
        "source": str(path),
        "p50_ms": float(np.interp(0.5, grid["q"], grid["ms"])),
        "p99_ms": p99,
        "max_ms": float(grid["ms"][-1]),
        "scaled_p99_ms": p99,
        "over_budget_ticks": over,
        "verdict": "over" if over else ("safe" if p99 < 0.8 * POLICY_PERIOD_MS else "tight"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def io_card_from_ticks(csv_path: str | Path, *, bin_s: float = 1.0) -> dict:
    """A per-board I/O and health card from one short HIL run's `onboard_ticks.csv`.

    Policy-independent, so one card per board serves every policy: the socket wake-up, the loop getting round
    to the packet, and the temperature and clock the board actually reached while it ran. The health part is a
    trajectory binned by elapsed time, because a board heats up over a run and its clock comes down with it."""
    import csv as _csv

    path = Path(csv_path).expanduser()
    if not path.is_file():
        raise ValueError(f"no tick CSV at {path}")
    wake: list[float] = []
    prep: list[float] = []
    health: list[tuple[float, float | None, float | None, int]] = []
    with open(path, newline="") as f:
        for r in _csv.DictReader(f):
            for key, dst in (("pi_wake_ms", wake), ("pi_prep_ms", prep)):
                try:
                    v = float(r.get(key) or "nan")
                except (TypeError, ValueError):
                    continue
                if np.isfinite(v) and v >= 0.0:
                    dst.append(v)
            try:
                t = float(r.get("t_sim") or "nan")
            except (TypeError, ValueError):
                continue
            if not np.isfinite(t):
                continue
            num = lambda k: (float(r[k]) if (r.get(k) or "").strip() not in ("", "None") else None)  # noqa: E731
            try:
                health.append((t, num("temp_c"), num("freq_mhz"), int(float(r.get("undervolt") or 0) or 0)))
            except (TypeError, ValueError):
                continue
    if not wake or not prep:
        raise ValueError(f"{path} has no pi_wake_ms / pi_prep_ms rows: record it with a build that logs them")

    rec = run_record(path)
    board = board_stamp(load_sim=str(rec.get("load_sim") or ""))
    for k, v in (("host", rec.get("host")), ("machine", rec.get("machine")), ("python", rec.get("python")),
                 ("torch", rec.get("torch"))):
        if v:
            board[k] = str(v)
    card = {
        "schema": SCHEMA,
        "kind": KIND_IO,
        "source": str(path),
        "ticks": len(wake),
        "board": board,
        "pi_wake_ms": quantile_grid(wake),
        "pi_prep_ms": quantile_grid(prep),
        "health": _health_trajectory(health, bin_s=bin_s),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    return card


def _health_trajectory(rows: list[tuple[float, float | None, float | None, int]], *,
                       bin_s: float = 1.0) -> dict[str, Any]:
    """Temperature and clock against elapsed seconds, averaged per bin, plus the undervoltage rate."""
    if not rows:
        return {"elapsed_s": [], "temp_c": [], "freq_mhz": [], "undervolt_rate": 0.0}
    t0 = min(r[0] for r in rows)
    bins: dict[int, list[tuple[float | None, float | None]]] = {}
    uv = 0
    for t, temp, freq, u in rows:
        bins.setdefault(int((t - t0) // max(1e-6, bin_s)), []).append((temp, freq))
        uv += 1 if u == 1 else 0
    elapsed, temps, freqs = [], [], []
    for b in sorted(bins):
        tv = [x for x, _ in bins[b] if x is not None]
        fv = [y for _, y in bins[b] if y is not None]
        elapsed.append(round(b * bin_s, 3))
        temps.append(round(float(np.mean(tv)), 3) if tv else None)
        freqs.append(round(float(np.mean(fv)), 1) if fv else None)
    # A board with no sysfs (a Mac rehearsal) logs no temperature: keep the arrays empty rather than invent one.
    if all(x is None for x in temps):
        temps = []
    if all(x is None for x in freqs):
        freqs = []
    return {"elapsed_s": elapsed, "temp_c": temps, "freq_mhz": freqs,
            "undervolt_rate": round(uv / max(1, len(rows)), 6)}


def write_card(card: dict, path: str | Path) -> Path:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(card, indent=2, default=str) + "\n")
    return p


def add_cli(ap) -> None:
    """The emulator flags, shared by onboard.py and anything else that starts a brain."""
    ap.add_argument("--emulate", default=None, metavar="CARD",
                    help="replay a board's compute from a timing card (hil.py card compute) instead of "
                         "reporting this machine's own. Screening only, never a readiness verdict")
    ap.add_argument("--io-card", default=None, metavar="CARD",
                    help="per-board I/O and health card (hil.py card io) for pi_wake_ms / pi_prep_ms / "
                         "temperature; without it those are reported as unmeasured")
    ap.add_argument("--emu-seed", type=int, default=0,
                    help="seed for the replayed draws, so a lane repeats on any machine")
    ap.add_argument("--emu-mode", choices=MODES, default="declare",
                    help="declare: report the card's time without spending it (fast; the Mac needs "
                         "--allow-emu). sleep: spend it inside the timed window, so the reply is backed by "
                         "real elapsed time")
    ap.add_argument("--emu-max-too-slow", type=float, default=DEFAULT_MAX_TOO_SLOW,
                    help="fraction of ticks this machine may be slower than the board before the lane stops")
    ap.add_argument("--emu-max-card-age-h", type=float, default=MAX_CARD_AGE_H,
                    help="refuse a compute card older than this; 0 waives the check (for replaying an old "
                         "card deliberately, e.g. to reproduce a past run)")
    ap.add_argument("--emu-any-board", action="store_true",
                    help="allow a card that was not measured on an ARM Linux board. For testing the emulator "
                         "against the machine that recorded the card; a laptop's card is not the robot's "
                         "computer, so a screening run must not use one")


def cmd_card(argv: list[str] | None = None) -> int:
    """CLI: hil.py card compute|io … — record a timing card. Run these ON A BOARD."""
    import argparse

    argv = list(sys.argv[2:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="hil.py card",
                                 description="Record a board's timing so a laptop can replay it. Run on the "
                                             "board: a card measured on a laptop describes a laptop.")
    sub = ap.add_subparsers(dest="sub", required=True)

    pc = sub.add_parser("compute", help="per-policy compute card")
    pc.add_argument("policy")
    pc.add_argument("--from-ticks", default=None, metavar="CSV",
                    help="PREFERRED: take the compute from one short HIL run's onboard_ticks.csv on this "
                         "board. That column is the number the host applies, measured as a run measures it")
    pc.add_argument("--deploy", default=None)
    pc.add_argument("--iters", type=int, default=2000)
    pc.add_argument("--threads", type=int, default=1)
    pc.add_argument("--cadence-ms", type=float, default=POLICY_PERIOD_MS,
                    help="without --from-ticks, how long to wait between inferences. The default is the policy "
                         "period; 0 is a back-to-back loop, which measures the median ~3x low")
    pc.add_argument("--load-sim", choices=("auto", "hw", "off"), default="hw",
                    help="the board's other 200 Hz daemons. 'hw' is what a scored run has, so it is what a "
                         "card must be measured under")
    pc.add_argument("--out", default=None, help="card path (default: runs/hil_cards/<stem>_compute.json)")

    pi = sub.add_parser("io", help="per-board I/O and health card from one short HIL run's tick CSV")
    pi.add_argument("ticks_csv")
    pi.add_argument("--bin-s", type=float, default=1.0, help="seconds per bin of the health trajectory")
    pi.add_argument("--out", default=None, help="card path (default: runs/hil_cards/<host>_io.json)")

    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[2] / "runs" / "hil_cards"

    if a.sub == "compute":
        import gates as _gates
        h = _gates.hashes(a.policy)
        if a.from_ticks:
            card = compute_card_from_ticks(a.from_ticks, policy=a.policy,
                                           policy_sha=str(h.get("final_pt") or ""),
                                           deploy_sha=str(h.get("deploy_yaml") or ""))
            how = f"{card['iters']} ticks of {Path(a.from_ticks).name}"
        else:
            import runtime as RT
            row = RT.pi_check([a.policy], iters=a.iters, load_sim=a.load_sim, deploy=a.deploy,
                              threads=a.threads, cadence_ms=a.cadence_ms)[0]
            card = compute_card(row, policy=a.policy)
            how = (f"{card['iters']} inferences {a.cadence_ms:g} ms apart" if a.cadence_ms > 0.0
                   else f"{card['iters']} inferences back-to-back")
        out = write_card(card, a.out or (root / f"{Path(a.policy).stem}_compute.json"))
        board = card["board"]
        print(f"[card] compute card for {Path(a.policy).name} -> {out}", flush=True)
        print(f"[card]   measured on {board.get('host')} ({board.get('machine')}, py {board.get('python')}, "
              f"torch {board.get('torch')}, {board.get('mhz') or '?'} MHz, load_sim {board.get('load_sim')})",
              flush=True)
        print(f"[card]   p50 {card['p50_ms']:.2f} / p99 {card['p99_ms']:.2f} / max {card['max_ms']:.2f} ms "
              f"from {how}, verdict {card['verdict']}", flush=True)
        print(f"[card]   sha256 {sha256_file(out)[:16]}…  policy {card['policy_sha256'][:12]}…", flush=True)
        if card.get("compute_source") != "ticks":
            print("[card]   NOTE: a benchmarked card still reads lower at the median than a run does, because "
                  "a run's loop evicts more cache between inferences. --from-ticks has no such gap.", flush=True)
        if str(card["verdict"]) == "over":
            print("[card] WARNING: this policy is over the 20 ms period on this board. A card will not make "
                  "it pass: emulated or not, it cannot be scored.", file=sys.stderr, flush=True)
        return 0 if card["verdict"] != "over" else 1

    card = io_card_from_ticks(a.ticks_csv, bin_s=a.bin_s)
    host = str((card.get("board") or {}).get("host") or "board").replace("/", "_")
    out = write_card(card, a.out or (root / f"{host}_io.json"))
    h = card["health"]
    wake, prep = card["pi_wake_ms"]["ms"], card["pi_prep_ms"]["ms"]
    print(f"[card] I/O card for {host} -> {out}  ({card['ticks']} ticks)", flush=True)
    print(f"[card]   socket wake-up p50 {np.interp(0.5, card['pi_wake_ms']['q'], wake):.2f} ms, loop prep p50 "
          f"{np.interp(0.5, card['pi_prep_ms']['q'], prep):.2f} ms", flush=True)
    if h["temp_c"]:
        print(f"[card]   temperature {min(x for x in h['temp_c'] if x is not None):.0f} -> "
              f"{max(x for x in h['temp_c'] if x is not None):.0f} C over {h['elapsed_s'][-1]:.0f} s, "
              f"undervolt rate {h['undervolt_rate']:.4f}", flush=True)
    else:
        print("[card]   no temperature or clock in that CSV: this run was not on a board, so an emulator using "
              "this card reports health as unmeasured", flush=True)
    print(f"[card]   sha256 {sha256_file(out)[:16]}…", flush=True)
    return 0


__all__ = ["SCHEMA", "KIND_COMPUTE", "KIND_IO", "MODES", "QUANTILES", "MAX_CARD_AGE_H", "DEFAULT_MAX_TOO_SLOW",
           "MIN_TICKS", "POLICY_PERIOD_MS", "Draw", "EmuBrain", "add_cli", "board_stamp", "card_age_h",
           "check_compute_card", "cmd_card", "compute_card", "compute_card_from_ticks", "from_args",
           "io_card_from_ticks", "load_card", "quantile_grid", "run_record", "sha256_file", "write_card"]

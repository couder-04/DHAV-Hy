"""Paired board-versus-emulator A/B: is a screening run close enough to a board's run to screen with?

A card reproduces the board's *distribution* of compute times. It does not reproduce the way a real board's
slow ticks cluster, from cache eviction, thermal throttling and the scheduler. This is what measures the
difference instead of assuming it: the same policy, the same case, the same seed, once against a board and
once against a brain replaying that board's card, then the three things that decide whether screening is
usable —

  1. **pass/fail agreement.** The only thing screening is actually used for. A disagreement is named, with
     which side passed, because a policy the emulator failed and the board passed is a policy thrown away.
  2. **the metric gap.** How far apart the two runs ended up. These will never be zero: a different compute
     time is a different action at a different moment in a closed loop, and the trajectories diverge. The
     question is whether they diverge enough to change the verdict.
  3. **the applied delay.** What each run actually charged the simulated robot. This one *should* match
     closely — it is the card's distribution either way — and if it does not, the replay is not faithful and
     nothing above it means anything.

It also runs `declare` against `sleep` on the same seed. They draw the same sequence from the card, so they
should agree; that is what justifies `declare` skipping the round-trip clamp on dwell.

Usage (`hil.py ab …`):

    hil.py ab run --policy P --card C --io-card I --pi <board ip> --cases std/hold_5,std/dash100 \
        --seeds 0,1 --out runs/ab/<name>
    hil.py ab report runs/ab/<name>              # re-read an existing directory
    hil.py ab compare <board_dir> <emu_dir>      # two directories that already hold runs
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# A disagreement on more than this fraction of pairs means the emulator is not screening the same thing. One
# in twenty is already generous for a bench whose point is to pick finalists.
MAX_DISAGREE = 0.05
# The applied delay comes from the card on both sides, so these should be close. 15 % at the median is slack
# for the board's own run-to-run variation, not for a replay that drifts.
MAX_DELAY_GAP = 0.15
# Below this, a disagreement rate is not a measurement: with two pairs one marginal case is 50 %. The report
# says so instead of calling the emulator unusable on a sample that cannot show it either way.
MIN_PAIRS = 20
# Not a fixed metric list: each case family reports its own (`hold_5` has `speed` and `stuck_dwell_s`,
# `dash100` has `t100`, `cot`, `stop_dist`), so whatever both sides reported as a number is compared. These
# are the ones where a gap would mean nothing — a JSON blob, the check list, and the pass flag the pass/fail
# section already covers.
SKIP_METRICS: frozenset[str] = frozenset({"s2r", "checks", "pass"})


def job_key(row: dict) -> str:
    """What makes two runs the same job. Not the file name: the lanes number jobs by their place in a bench."""
    return f"{row.get('id')}|set{row.get('set_id')}|s{row.get('seed')}"


def load_runs(path: str | Path) -> tuple[dict[str, dict], dict]:
    """Rows by job key, and the report's meta, from a lane directory or a report.json."""
    p = Path(path)
    p = p / "report.json" if p.is_dir() else p
    if not p.is_file():
        raise ValueError(f"no report at {p}")
    rep = json.loads(p.read_text())
    out: dict[str, dict] = {}
    for name, r in (rep.get("runs") or {}).items():
        r = dict(r or {})
        r.setdefault("job", name)
        r.setdefault("rig", str((rep.get("meta") or {}).get("rig") or "pi"))
        r.setdefault("card_sha", str((rep.get("meta") or {}).get("card_sha") or ""))
        r["_dir"] = str(p.parent)
        out[job_key(r)] = r
    return out, dict(rep.get("meta") or {})


def timing_of(row: dict) -> dict:
    """The run's timing JSON, where the applied delay lives. {} when the file is gone."""
    d, job = Path(str(row.get("_dir") or ".")), str(row.get("job") or "")
    for cand in (*d.glob(f"*_jobs/{job}.timing.json"), *d.glob(f"{job}.timing.json")):
        try:
            return json.loads(cand.read_text())
        except (OSError, ValueError):
            return {}
    return {}


def _applied(row: dict) -> dict[str, float | None]:
    lat = (timing_of(row).get("latency") or {}).get("applied_ms") or {}
    return {k: (float(lat[k]) if lat.get(k) is not None else None) for k in ("median", "p99", "max")}


def _number(v: Any) -> float | None:
    """`v` as a float, or None if it is not a number. A bool counts: `fell` differing is worth seeing, and as
    0/1 it reads as a 100 % gap, which is what it is."""
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return None


def _gap(a: float | None, b: float | None) -> float | None:
    """Relative gap, on the larger of the two, so it is symmetric and 0/0 is 0 rather than undefined."""
    if a is None or b is None:
        return None
    big = max(abs(a), abs(b))
    return 0.0 if big == 0.0 else abs(a - b) / big


def pair(board: dict[str, dict], emu: dict[str, dict]) -> dict[str, Any]:
    """Compare two sets of runs job by job.

    Only jobs both sides ran are compared. Jobs one side has and the other does not are reported as missing
    rather than dropped: an A/B over the subset that happened to work on both is the easy half of the bench.
    """
    both = sorted(set(board) & set(emu))
    rows: list[dict[str, Any]] = []
    for k in both:
        b, e = board[k], emu[k]
        ba, ea = _applied(b), _applied(e)
        row: dict[str, Any] = {
            "job": k,
            "board_pass": bool(b.get("pass")), "emu_pass": bool(e.get("pass")),
            "agree": bool(b.get("pass")) == bool(e.get("pass")),
            "board_status": str(b.get("status") or ""), "emu_status": str(e.get("status") or ""),
            "board_reason": str(b.get("reason") or ""), "emu_reason": str(e.get("reason") or ""),
            "applied": {"board": ba, "emu": ea,
                        "gap": {q: _gap(ba[q], ea[q]) for q in ("median", "p99", "max")}},
            "metrics": {},
        }
        bm, em = (b.get("metrics") or {}), (e.get("metrics") or {})
        for m in sorted(set(bm) & set(em) - SKIP_METRICS):
            x, y = _number(bm[m]), _number(em[m])
            if x is None or y is None:
                continue
            row["metrics"][m] = {"board": x, "emu": y, "gap": _gap(x, y)}
        rows.append(row)

    n = len(rows)
    disagree = [r for r in rows if not r["agree"]]
    # Which way a disagreement went is the part that matters. "emu stricter" is a policy the screening threw
    # away that a board would have kept: wasted, but the result is still sound. "emu laxer" is a policy that
    # reached a board on a screening pass it did not deserve, which is the one that costs board time.
    emu_stricter = [r["job"] for r in disagree if r["board_pass"] and not r["emu_pass"]]
    emu_laxer = [r["job"] for r in disagree if r["emu_pass"] and not r["board_pass"]]
    out: dict[str, Any] = {
        "n_pairs": n,
        "only_board": sorted(set(board) - set(emu)),
        "only_emu": sorted(set(emu) - set(board)),
        "agree": n - len(disagree),
        "disagree": len(disagree),
        "disagree_rate": (len(disagree) / n) if n else None,
        "emu_stricter": emu_stricter,
        "emu_laxer": emu_laxer,
        "rows": rows,
    }
    for q in ("median", "p99", "max"):
        gaps = [r["applied"]["gap"][q] for r in rows if r["applied"]["gap"][q] is not None]
        out[f"applied_{q}_gap"] = (sum(gaps) / len(gaps)) if gaps else None
        out[f"applied_{q}_gap_worst"] = max(gaps) if gaps else None
    out["metric_gaps"] = {}
    for m in sorted({m for r in rows for m in r["metrics"]}):
        gs = [r["metrics"][m]["gap"] for r in rows if m in r["metrics"] and r["metrics"][m]["gap"] is not None]
        if gs:
            out["metric_gaps"][m] = {"n": len(gs), "mean": sum(gs) / len(gs), "worst": max(gs)}

    # The verdict on the emulator, not on the policy. Nothing here says a policy is ready.
    bad: list[str] = []
    if not n:
        bad.append("no job ran on both sides, so nothing was compared")
    # The applied delay first: it comes from the card on both sides, so it is the one thing that must match
    # whatever the trajectories do. A sample too small to judge pass/fail is still big enough to show this.
    g = out["applied_median_gap"]
    if g is not None and g > MAX_DELAY_GAP:
        bad.append(f"the applied delay's median differed by {g:.0%} on average (over {MAX_DELAY_GAP:.0%}): "
                   f"the replay is not reproducing the card, so nothing above it can be trusted")
    # A disagreement rate needs a sample. With two pairs one marginal case is 50 %, and a closed loop puts
    # some case near a threshold in any bench: calling the emulator unusable on that would be noise.
    out["enough_pairs"] = n >= MIN_PAIRS
    if not out["enough_pairs"]:
        out["usable"] = None if not bad else False
        out["problems"] = bad
        out["note"] = (f"{n} pair(s) is too few to judge pass/fail agreement (needs {MIN_PAIRS}); the "
                       f"applied-delay check above does not need a large sample and still applies")
        return out
    if out["disagree_rate"] is not None and out["disagree_rate"] > MAX_DISAGREE:
        bad.append(f"pass/fail disagreed on {out['disagree']}/{n} pairs "
                   f"({out['disagree_rate']:.0%}, over the {MAX_DISAGREE:.0%} limit)")
    if emu_laxer:
        bad.append(f"{len(emu_laxer)} job(s) passed on the emulator and failed on the board: screening let "
                   f"through what the board rejected ({', '.join(emu_laxer[:3])})")
    out["usable"] = not bad
    out["problems"] = bad
    return out


def modes_agree(declare: dict[str, dict], sleep: dict[str, dict]) -> dict[str, Any]:
    """`declare` against `sleep` on the same seeds.

    Both draw the same sequence from the card, so the delay they apply should be the same; `sleep` spends it
    and `declare` only reports it. That they agree is what justifies `declare` skipping the round-trip clamp
    on dwell — without it, the clamp would hold the applied delay down to the loopback's round trip and the
    board's compute would never reach the simulated robot at all."""
    out = pair(declare, sleep)
    out["what"] = "declare vs sleep"
    return out


def markdown(res: dict[str, Any], *, title: str, board_meta: dict, emu_meta: dict) -> str:
    L: list[str] = [f"# {title}", ""]
    card = str(emu_meta.get("card_sha") or "")
    pol = str(board_meta.get("policy_sha256") or "")[:12]
    if res.get("what") == "declare vs sleep":
        L.append(f"Both sides replay card `{card[:12] or '?'}` on policy `{pol}`, one reporting the card's "
                 f"time and one spending it. They draw the same sequence, so they should agree.")
    else:
        L.append(f"Board lane `{board_meta.get('rig') or 'pi'}` against emulated lane replaying card "
                 f"`{card[:12] or '?'}`, policy `{pol}`.")
    L.append("")
    verdict = {True: "USABLE FOR SCREENING", False: "NOT USABLE FOR SCREENING",
               None: "NOT ENOUGH PAIRS TO JUDGE"}[res["usable"]]
    L.append(f"**{verdict}** — {res['agree']}/{res['n_pairs']} pairs agreed on pass/fail.")
    for p in res["problems"]:
        L.append(f"- {p}")
    if res.get("note"):
        L.append(f"- {res['note']}")
    if res["only_board"] or res["only_emu"]:
        L.append(f"- not compared: {len(res['only_board'])} job(s) only the board ran, "
                 f"{len(res['only_emu'])} only the emulator")
    L += ["", "## Applied delay (what each run charged the simulated robot)", "",
          "Both sides take this from the same card, so these are the check on the replay itself.", "",
          "| quantile | mean gap | worst gap |", "|---|---|---|"]
    for q in ("median", "p99", "max"):
        g, w = res.get(f"applied_{q}_gap"), res.get(f"applied_{q}_gap_worst")
        L.append(f"| {q} | {'-' if g is None else f'{g:.1%}'} | {'-' if w is None else f'{w:.1%}'} |")
    if res["metric_gaps"]:
        L += ["", "## Metric gap", "",
              "Never zero: a different compute time is a different action at a different moment, and a closed "
              "loop pulls the two trajectories apart. The question is whether it changed the verdict, which "
              "is the pass/fail line above.", "",
              "Read the small ones with care. The gap is relative, so a metric that sits near zero — a "
              "heading error of a couple of degrees, a drift of a few centimetres — shows a large percentage "
              "for an absolute difference that does not matter. A metric that is an *input* rather than an "
              "outcome (`mass_kg`) must read 0.0 %: the same seed draws the same robot, and anything else "
              "means the two sides were not the same job.", "",
              "| metric | pairs | mean gap | worst gap |", "|---|---|---|---|"]
        for m, s in res["metric_gaps"].items():
            L.append(f"| `{m}` | {s['n']} | {s['mean']:.1%} | {s['worst']:.1%} |")
    if res["disagree"]:
        L += ["", "## Where they disagreed", "", "| job | board | emulator | board reason | emulator reason |",
              "|---|---|---|---|---|"]
        for r in res["rows"]:
            if r["agree"]:
                continue
            L.append(f"| `{r['job']}` | {'PASS' if r['board_pass'] else 'FAIL'} | "
                     f"{'PASS' if r['emu_pass'] else 'FAIL'} | {r['board_reason'] or '-'} | "
                     f"{r['emu_reason'] or '-'} |")
        if res["emu_laxer"]:
            L += ["", f"{len(res['emu_laxer'])} of these passed on the emulator and failed on the board. That "
                      f"is the costly direction: the policy reached a board on a screening pass it had not "
                      f"earned."]
        if res["emu_stricter"]:
            L += ["", f"{len(res['emu_stricter'])} failed on the emulator and passed on the board — a policy "
                      f"screening would have thrown away. Wasteful, not unsound."]
    L += ["", "---", "", "This compares the *emulator* with a board. It is not a verdict on the policy: every "
               "run on the emulated side is still screening."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------- running the pair

def _run_side(*, py: str, policy: str, select: list[str], out: Path, pi: str, sensor_port: int,
              target_port: int, extra: list[str], label: str) -> int:
    """One side of the A/B.

    `select` is forwarded verbatim to `hil.py bench`, so both sides run the identical selection — which is
    the whole requirement — without this file re-deriving the suite machinery and drifting from it."""
    cmd = [py, str(HERE / "hil.py"), "bench", "--policy", policy, *select,
           "--pi", pi, "--sensor-port", str(sensor_port), "--target-port", str(target_port),
           "--gate", "off", "--out", str(out), *extra]
    print(f"[ab] {label}: {' '.join(cmd[2:])}", flush=True)
    return subprocess.run(cmd).returncode


def cmd_ab(argv: list[str] | None = None) -> int:
    """CLI: hil.py ab run|report|compare …"""
    argv = list(sys.argv[2:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="hil.py ab", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the same jobs on a board and on an emulator, then compare")
    r.add_argument("--policy", required=True)
    r.add_argument("--pi", required=True, help="the board, for the board side")
    r.add_argument("--emu-pi", default="127.0.0.1", help="where the emulated brain already listens")
    r.add_argument("--suite", default="quick", help="passed to hil.py bench, both sides")
    r.add_argument("--only", default=None, help="case id filter, passed to hil.py bench")
    r.add_argument("--seeds", default=None)
    r.add_argument("--limit", default=None)
    r.add_argument("--sensor-port", type=int, default=47010)
    r.add_argument("--target-port", type=int, default=47031)
    r.add_argument("--emu-sensor-port", type=int, default=47050)
    r.add_argument("--emu-target-port", type=int, default=47071)
    r.add_argument("--out", required=True)

    p2 = sub.add_parser("compare", help="compare two directories that already hold runs")
    p2.add_argument("board")
    p2.add_argument("emu")
    p2.add_argument("--out", default=None)
    p2.add_argument("--title", default="Board versus emulator")

    # Starting a brain is the package scripts' job (emu/run_emu_rig.sh), so switching the mode is theirs too:
    # this takes the two directories that came out of it rather than trying to own the brain's lifetime.
    p4 = sub.add_parser("modes", help="compare a declare-mode emulated lane with a sleep-mode one")
    p4.add_argument("declare")
    p4.add_argument("sleep")
    p4.add_argument("--out", default=None)

    p3 = sub.add_parser("report", help="re-read an `ab run` directory")
    p3.add_argument("dir")

    a = ap.parse_args(argv)

    if a.cmd == "run":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        py = sys.executable
        select = ["--suite", str(a.suite)]
        for flag, val in (("--only", a.only), ("--seeds", a.seeds), ("--limit", a.limit)):
            if val is not None:
                select += [flag, str(val)]
        # The board first: if it cannot run these jobs there is nothing to compare against, and finding that
        # out after the emulated half has run wastes the half that was free.
        rc = _run_side(py=py, policy=a.policy, select=select, out=out / "board", pi=a.pi,
                       sensor_port=a.sensor_port, target_port=a.target_port, extra=[], label="board")
        if not (out / "board" / "report.json").is_file():
            print(f"[ab] the board side produced no report (exit {rc}); nothing to compare", file=sys.stderr)
            return 2
        rc = _run_side(py=py, policy=a.policy, select=select, out=out / "emu", pi=a.emu_pi,
                       sensor_port=a.emu_sensor_port, target_port=a.emu_target_port,
                       extra=["--allow-emu"], label="emulator (declare)")
        if not (out / "emu" / "report.json").is_file():
            print(f"[ab] the emulated side produced no report (exit {rc})", file=sys.stderr)
            return 2
        return _report(out, title="Board versus emulator")

    if a.cmd in ("compare", "modes"):
        if a.cmd == "modes":
            board, bm = load_runs(a.declare)
            emu, em = load_runs(a.sleep)
            res, title = modes_agree(board, emu), "declare versus sleep"
        else:
            board, bm = load_runs(a.board)
            emu, em = load_runs(a.emu)
            res, title = pair(board, emu), a.title
        md = markdown(res, title=title, board_meta=bm, emu_meta=em)
        print(md)
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / "ab.md").write_text(md)
            (Path(a.out) / "ab.json").write_text(json.dumps(res, indent=2) + "\n")
            print(f"[ab] -> {Path(a.out) / 'ab.md'}")
        return _exit(res)

    return _report(Path(a.dir), title="Board versus emulator")


def _exit(res: dict[str, Any]) -> int:
    """0 the emulator may screen, 1 it may not, 3 the sample could not say. Not a verdict on the policy."""
    return {True: 0, False: 1, None: 3}[res["usable"]]


def _report(out: Path, *, title: str) -> int:
    board, bm = load_runs(out / "board")
    emu, em = load_runs(out / "emu")
    res = pair(board, emu)
    md = markdown(res, title=title, board_meta=bm, emu_meta=em)
    if (out / "emu_sleep" / "report.json").is_file():
        slp, _ = load_runs(out / "emu_sleep")
        m = modes_agree(emu, slp)
        res["modes"] = m
        g = m["applied_median_gap"]
        md += ("\n## declare versus sleep\n\n"
               f"{m['agree']}/{m['n_pairs']} pairs agreed on pass/fail; the applied delay's median differed "
               f"by {'-' if g is None else format(g, '.1%')} on average. Both modes draw the same sequence "
               f"from the card, so agreement here is what justifies `declare` skipping the round-trip clamp "
               f"on dwell: without that, the clamp would hold the applied delay down to the loopback's round "
               f"trip and the board's compute would never reach the simulated robot.\n")
    (out / "ab.md").write_text(md)
    (out / "ab.json").write_text(json.dumps(res, indent=2) + "\n")
    print(md)
    print(f"[ab] -> {out / 'ab.md'}")
    return _exit(res)


if __name__ == "__main__":
    raise SystemExit(cmd_ab(sys.argv[1:]))

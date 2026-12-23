"""Preflight for a three-board bench: prove a lane can be scored before it spends the time.

One lane is one laptop, one Pi and one cable. Three lanes are one bench only when the boards answer, run the
same policy on the same kind of brain, and the laptops run the same code. This asks the board directly (the v4
handshake already carries `policy_sha256`, `threads` and `load_sim`) and writes `preflight_ok.json`, which the
run scripts require and `hil.py merge` compares.

What it refuses, and why each one would otherwise be found hours later:

- No answer from the Pi: the lane would score every job ERROR against a board that is not there.
- A different policy on the board: the lanes would be three policies merged into one pass rate.
- `threads > 1`: `torch 2.15.0+cu132` SIGILLs at two threads on the Pi 4, and a board that survives it is not
  the robot's timing anyway.
- No fresh `*_threads.json`, or one whose chosen thread count is `over`: the same P0-06 check the bench gate
  does, kept here so a timed bench can run with `--gate off` and still not be scored on an unsafe board.
"""
from __future__ import annotations

import json
import platform
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import wire

HERE = Path(__file__).resolve().parent
XT = HERE.parents[1]
OK_NAME = "preflight_ok.json"
NUM_JOINTS = 16
# What the lanes must agree on. `load_sim` is the board's onboard load, which changes its compute time.
# `brain_machine`, `brain_python` and `brain_torch` come off the handshake tail and describe the BOARD, not the
# laptop: lane C's physics runs on someone else's machine, so comparing the laptops would refuse three
# identical boards for a difference the robot never sees. `rig` keeps a replayed board apart from a real one.
MATCH_KEYS: tuple[str, ...] = ("policy_sha256", "threads", "load_sim", "brain_machine", "brain_python",
                               "brain_torch", "rig", "code_sha")
# When every lane replays a card, the brain is the laptop running it, and these three describe that laptop
# instead of a board. Then the card is what the lanes must agree on: it, not the laptop, is where the compute
# time comes from, so two laptops replaying one card are the same brain however much their torch differs.
_EMU_MATCH_KEYS: tuple[str, ...] = ("policy_sha256", "threads", "load_sim", "card_sha256", "rig", "code_sha")
# The subset read out of the Pi handshake rather than off the top level of the stamp.
_HANDSHAKE_KEYS: frozenset[str] = frozenset({"policy_sha256", "threads", "load_sim", "brain_machine",
                                             "brain_python", "brain_torch", "rig", "card_sha256"})


def probe_pi(pi: str, target_port: int, sensor_port: int, *, timeout_s: float = 20.0) -> dict[str, Any]:
    """Handshake with onboard.py: run_id 0 never steps the policy or the sensor RNG, so it cannot bias a run."""
    out: dict[str, Any] = {"pi": pi, "sensor_port": int(sensor_port), "target_port": int(target_port)}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("0.0.0.0", int(target_port)))
    except OSError as e:
        sock.close()
        out["error"] = (f"cannot listen on :{target_port} ({e}). Another lane or an old bench is still "
                        f"holding this port")
        return out
    sock.setblocking(False)
    addr = (pi, int(sensor_port))
    q = np.zeros(NUM_JOINTS, np.float32)
    quat = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
    flags = wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ | wire.FLAG_WANT_BRAIN
    t0, seq = time.monotonic(), 0
    try:
        while time.monotonic() - t0 < timeout_s:
            seq += 1
            sock.sendto(wire.pack(wire.Sensors(0, seq, time.perf_counter(), q, q, quat,
                                               np.zeros(3, np.float32), flags=flags)), addr)
            deadline = time.monotonic() + 0.2
            while time.monotonic() < deadline:
                try:
                    msg = wire.unpack(sock.recv(2048))
                except (BlockingIOError, InterruptedError):
                    time.sleep(0.005)
                    continue
                except OSError as e:
                    out["error"] = f"{type(e).__name__}: {e}"
                    return out
                if isinstance(msg, wire.Handshake):
                    out.update({
                        "answered_s": round(time.monotonic() - t0, 2),
                        "policy_sha256": msg.policy_sha256,
                        "threads": int(msg.threads),
                        "load_sim": str(msg.load_sim),
                        # The brain tail (FLAG_WANT_BRAIN). Empty on an older onboard.py, which is a brain to
                        # redeploy, not a board that failed a check.
                        "brain_machine": str(msg.machine),
                        "brain_python": str(msg.python),
                        "brain_torch": str(msg.torch_version),
                        "rig": str(msg.rig),
                        "card_sha256": str(msg.card_sha),
                    })
                    return out
        out["error"] = (f"no handshake from {pi}:{sensor_port} in {timeout_s:.0f} s (is onboard.py running "
                        f"there, and is this machine allowed on the local network?)")
        return out
    finally:
        sock.close()


def threads_report(policy: str | Path, policy_sha: str, deploy_sha: str, lane: str = "") -> dict[str, Any]:
    """The board's own runtime verdict (P0-06), read the way `hil.py bench --gate` reads it.

    This lane's own report first: `hil_farm.sh bringup` sweeps every board and brings back one report per
    lane. Two boards are never quite the same board, and lane A's p99 is not a measurement of lane B."""
    import runtime as RT
    stem = Path(policy).expanduser().stem
    lane = str(lane or "").upper()
    for p in (XT / "runs" / "hil_runtime" / f"{stem}_threads_lane{lane}.json",
              XT / "runs" / "hil_runtime" / f"{stem}_threads.json",
              XT / "runs" / "hil_runtime" / "threads.json"):
        if RT.report_is_fresh(p, policy_sha, deploy_sha):
            rep = json.loads(p.read_text())
            chosen = int(rep.get("chosen") or 1)
            row = next((r for r in (rep.get("rows") or []) if int(r.get("threads", -1)) == chosen), {})
            return {"path": str(p), "fresh": True, "chosen": chosen, "verdict": str(row.get("verdict") or ""),
                    "p50_ms": row.get("p50_ms"), "p99_ms": row.get("p99_ms")}
    return {"path": "", "fresh": False}


def check(stamp: dict[str, Any], *, want_policy_sha: str, require_threads: int = 1,
          want_code_sha: str = "") -> list[str]:
    """Everything wrong with this lane. Empty means it may run."""
    bad: list[str] = []
    pi = stamp.get("pi_handshake") or {}
    if pi.get("error"):
        bad.append(str(pi["error"]))
        return bad
    if str(pi.get("policy_sha256") or "") != str(want_policy_sha):
        bad.append(f"the Pi runs policy {str(pi.get('policy_sha256'))[:12]}…, this bench is "
                   f"{want_policy_sha[:12]}… (push the policy and restart the brain)")
    if int(pi.get("threads") or 0) != int(require_threads):
        bad.append(f"the Pi runs {pi.get('threads')} torch thread(s); this bench needs {require_threads} "
                   f"(torch +cu* SIGILLs at 2 on a Pi 4, and the robot's board is one thread)")
    emu = stamp.get("emu_card") or {}
    if str(pi.get("rig") or "") == "emu":
        # A replayed board carries its own evidence: the card is built from the board's own runtime report, so
        # it stands in for threads.json, but only once it is shown to be this policy's and still fresh.
        bad += _check_emu(pi, emu)
    else:
        tr = stamp.get("threads_report") or {}
        if not tr.get("fresh"):
            bad.append("no fresh threads.json for this policy (run: hil.py runtime pi … --threads-sweep 1 on "
                       "the board, and copy its report back)")
        elif str(tr.get("verdict")) == "over":
            bad.append(f"the board's runtime verdict is 'over' at {tr.get('chosen')} thread(s) "
                       f"(p99 {tr.get('p99_ms')} ms past the 20 ms policy period): it cannot be scored")
        if emu:
            bad.append("an --emu-card was given but the brain says it is a real board: one of the two is "
                       "wrong, and guessing which would mislabel the run")
    if want_code_sha and str(stamp.get("code_sha") or "") != str(want_code_sha):
        bad.append(f"this tree is at {str(stamp.get('code_sha'))[:12]}…, the bench was packaged for "
                   f"{want_code_sha[:12]}… (git checkout that commit)")
    return bad


def _check_emu(pi: dict[str, Any], emu: dict[str, Any]) -> list[str]:
    """An emulator lane's extra proof: the operator named a card, and it is the one the brain is replaying."""
    bad: list[str] = []
    if not emu:
        bad.append("the brain is an emulator but no --emu-card was given: without the card this lane cannot "
                   "be shown to replay the right board, and its runs would be unlabelled")
        return bad
    if emu.get("problems"):
        bad += [str(p) for p in emu["problems"]]
    brain_card, want_card = str(pi.get("card_sha256") or ""), str(emu.get("sha256") or "")
    if brain_card and want_card and brain_card != want_card:
        bad.append(f"the brain replays card {brain_card[:12]}…, this lane was given {want_card[:12]}… "
                   f"(restart the brain with --emulate pointing at the same card)")
    return bad


def emu_card_report(card_path: str | Path | None, policy_sha: str, deploy_sha: str,
                    any_board: bool = False) -> dict[str, Any]:
    """The card this lane is meant to replay, and everything wrong with it. {} when the lane is a real board."""
    if not card_path:
        return {}
    import emulate as EMU
    try:
        card = EMU.load_card(card_path, kind=EMU.KIND_COMPUTE)
    except ValueError as e:
        return {"path": str(card_path), "problems": [str(e)]}
    return {
        "path": str(card.get("path") or card_path),
        "sha256": str(card.get("sha256") or ""),
        "board": dict(card.get("board") or {}),
        "age_h": EMU.card_age_h(card),
        # the grid carries full precision; these two are for a human reading the preflight line
        "p50_ms": round(float(card["p50_ms"]), 3) if card.get("p50_ms") is not None else None,
        "p99_ms": round(float(card["p99_ms"]), 3) if card.get("p99_ms") is not None else None,
        "verdict": card.get("verdict"),
        "problems": EMU.check_compute_card(card, policy_sha=policy_sha, deploy_sha=deploy_sha,
                                           any_board=bool(any_board)),
    }


def build_stamp(*, lane: str, policy: str, pi: str, target_port: int, sensor_port: int,
                timeout_s: float = 20.0, emu_card: str | Path | None = None,
                emu_any_board: bool = False) -> dict[str, Any]:
    import lanes as LN
    from hil import _deploy_sha, _policy_sha

    pol_sha, dep_sha = _policy_sha(policy), _deploy_sha(policy)
    return {
        "lane": str(lane).upper(),
        "policy": str(policy),
        "policy_sha256": pol_sha,
        "deploy_sha": dep_sha,
        "code_sha": LN.git_sha(XT),
        "code_dirty": LN.git_dirty(XT),
        "tree_sha": LN.tree_sha(XT),
        "host": platform.node(),
        # This laptop. Recorded, but NOT in MATCH_KEYS: lane C runs its physics on another machine by design.
        "machine": f"{platform.system()}/{platform.machine()}",
        "python": platform.python_version(),
        "pi_handshake": probe_pi(pi, target_port, sensor_port, timeout_s=timeout_s),
        "threads_report": threads_report(policy, pol_sha, dep_sha, lane),
        "emu_card": emu_card_report(emu_card, pol_sha, dep_sha, emu_any_board),
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def compare(stamps: list[dict[str, Any]]) -> list[str]:
    """Differences between lanes that stop them being one bench (P1-5/6/7).

    The laptop's own `machine` is deliberately not compared: lane C runs its physics on another machine, and a
    Darwin/arm64 lane beside a Linux/x86_64 lane is the intended arrangement. What must match is the brain —
    the board's arch, Python and torch, off the handshake tail — and whether it is a board at all.

    Lanes that all replay a card are compared on the card instead (see _EMU_MATCH_KEYS). A board lane beside a
    replayed one still differs on `rig`, which is in both sets, so that mix is still refused."""
    rigs = {str((s.get("pi_handshake") or {}).get("rig") or "pi") for s in stamps}
    keys = _EMU_MATCH_KEYS if rigs == {"emu"} else MATCH_KEYS
    out: list[str] = []
    for key in keys:
        vals: dict[str, list[str]] = {}
        for s in stamps:
            v = (s.get("pi_handshake") or {}).get(key) if key in _HANDSHAKE_KEYS else s.get(key)
            vals.setdefault(str(v if v is not None else ""), []).append(str(s.get("lane")))
        if len(vals) > 1:
            out.append(f"{key}: " + "; ".join(f"{v or '(not reported)'} on lane(s) {','.join(ls)}"
                                              for v, ls in vals.items()))
    return out


def cmd_preflight(a) -> int:
    """CLI: hil.py preflight --policy P --lane A --pi … [--expect-code-sha S] [--compare d1 d2 …]"""
    if getattr(a, "compare", None):
        stamps = []
        for d in a.compare:
            p = Path(d)
            p = p / OK_NAME if p.is_dir() else p
            if not p.is_file():
                print(f"[preflight] no {OK_NAME} at {p}: that lane has not passed preflight", file=sys.stderr)
                return 2
            stamps.append(json.loads(p.read_text()))
        diff = compare(stamps)
        for line in diff:
            print(f"[preflight] lanes differ — {line}", file=sys.stderr)
        if diff:
            print("[preflight] REFUSING: the lanes are not the same bench", file=sys.stderr)
            return 2
        rigs = {str((s.get("pi_handshake") or {}).get("rig") or "pi") for s in stamps}
        keys = _EMU_MATCH_KEYS if rigs == {"emu"} else MATCH_KEYS
        print(f"[preflight] {len(stamps)} lane(s) match on {', '.join(keys)}"
              + ("  (EMULATED brains: screening only)" if rigs == {"emu"} else ""), flush=True)
        return 0

    stamp = build_stamp(lane=a.lane, policy=a.policy, pi=a.pi, target_port=a.target_port,
                        sensor_port=a.sensor_port, timeout_s=float(a.timeout_s),
                        emu_card=getattr(a, "emu_card", None),
                        emu_any_board=bool(getattr(a, "emu_any_board", False)))
    bad = check(stamp, want_policy_sha=stamp["policy_sha256"], require_threads=int(a.threads),
                want_code_sha=str(getattr(a, "expect_code_sha", "") or ""))
    stamp["ok"] = not bad
    stamp["problems"] = bad
    out = Path(a.out) if a.out else (XT / "runs" / "rpi3" / f"preflight_lane{str(a.lane).upper()}")
    out.mkdir(parents=True, exist_ok=True)
    (out / OK_NAME).write_text(json.dumps(stamp, indent=2) + "\n")

    hs = stamp["pi_handshake"]
    print(f"[preflight] lane {stamp['lane']}  {stamp['host']} ({stamp['machine']}, py {stamp['python']})",
          flush=True)
    if hs.get("error"):
        print(f"[preflight] Pi {a.pi}: {hs['error']}", flush=True)
    else:
        print(f"[preflight] Pi {a.pi} answered in {hs.get('answered_s')} s: policy "
              f"{str(hs.get('policy_sha256'))[:12]}…, {hs.get('threads')} thread(s), load_sim "
              f"{hs.get('load_sim')}", flush=True)
        brain = " ".join(x for x in (hs.get("brain_machine"), f"py {hs['brain_python']}" if hs.get("brain_python")
                                     else "", f"torch {hs['brain_torch']}" if hs.get("brain_torch") else "") if x)
        print(f"[preflight] brain: {brain or 'does not report itself (older onboard.py; redeploy it)'}"
              + (f"  [{hs['rig'].upper()}]" if hs.get("rig") else ""), flush=True)
    emu = stamp.get("emu_card") or {}
    if emu:
        board = emu.get("board") or {}
        age = emu.get("age_h")
        print(f"[preflight] EMULATOR lane: replaying {Path(emu.get('path') or '?').name} "
              f"(sha {str(emu.get('sha256'))[:12]}…, measured on {board.get('host') or '?'} "
              f"{board.get('machine') or ''}, {'%.1f h old' % age if age is not None else 'age unknown'}, "
              f"p50 {emu.get('p50_ms')} / p99 {emu.get('p99_ms')} ms) — SCREENING, not a readiness verdict",
              flush=True)
    tr = stamp["threads_report"]
    if tr.get("fresh"):
        print(f"[preflight] runtime report: {tr.get('chosen')} thread(s) {tr.get('verdict')} "
              f"(p50 {tr.get('p50_ms')} / p99 {tr.get('p99_ms')} ms)", flush=True)
    print(f"[preflight] code {(stamp['code_sha'] or 'not a checkout')[:12]}"
          + ("  (UNCOMMITTED CHANGES)" if stamp["code_dirty"] else ""), flush=True)
    if bad:
        for b in bad:
            print(f"[preflight] REFUSING: {b}", file=sys.stderr)
        print(f"[preflight] lane {stamp['lane']} is NOT ready → {out / OK_NAME}", file=sys.stderr)
        return 2
    print(f"[preflight] lane {stamp['lane']} is ready → {out / OK_NAME}", flush=True)
    return 0

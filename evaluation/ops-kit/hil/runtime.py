"""Run-time calculation: Pi latency check, threads sweep, estimate, report aggregation (Task 11)."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
OPS = HERE.parent
XT = HERE.parents[1]
RPI4 = OPS / "rpi4"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(RPI4) not in sys.path:
    sys.path.insert(0, str(RPI4))

SAFE_P99_FRAC = 0.60          # strict: p99 < 0.60 * 20 ms
BUDGET_MS = 20.0
STOCK_PI4_MHZ = 1500.0


def _policy_sha(policy: str | Path) -> str:
    h = hashlib.sha256()
    with open(policy, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _deploy_path(policy: str | Path, deploy: str | Path | None = None) -> Path:
    if deploy:
        return Path(deploy).expanduser().resolve()
    return Path(policy).expanduser().resolve().with_name("deploy.yaml")


def _deploy_sha(policy: str | Path, deploy: str | Path | None = None) -> str:
    yml = _deploy_path(policy, deploy)
    if not yml.is_file():
        return ""
    return hashlib.sha256(yml.read_bytes()).hexdigest()


def load_deploy(policy: str | Path, deploy: str | Path | None = None) -> dict:
    import yaml
    yml = _deploy_path(policy, deploy)
    if not yml.is_file():
        return {}
    return yaml.safe_load(yml.read_text()) or {}


def obs_dim_from_deploy(dep: dict) -> int:
    n1 = int(dep["num_one_step_obs"])
    hist = int(dep.get("history_size", int(dep.get("history_length", 9)) + 1))
    return n1 * hist


def xterra_live_active() -> bool:
    """True iff systemctl reports xterra-live active; False when systemctl is missing."""
    try:
        r = subprocess.run(
            ["systemctl", "is-active", "xterra-live"],
            capture_output=True, text=True, timeout=3,
        )
        return r.stdout.strip() == "active"
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


def _model_ms_parts(model_parts: dict[str, float] | None = None) -> dict[str, float]:
    """Applied MODEL parts for predicted latency (never a single hard-coded 4.5)."""
    if model_parts:
        return {k: float(v) for k, v in model_parts.items()}
    # Defaults matching typical organiser MODEL assumptions until a job supplies parts
    return {
        "can_write_ms": 2.0,
        "act_lag_ms": 0.0,
        "act_jitter_ms": 0.0,
        "obs_delay_ms": 0.0,
        "motor_frame_wait_ms": 2.5,
    }


def _verdict(scaled_p99: float, budget_ms: float = BUDGET_MS) -> str:
    safe_lim = SAFE_P99_FRAC * budget_ms
    if scaled_p99 < safe_lim:          # strict <
        return "safe"
    if scaled_p99 <= budget_ms:
        return "fits"
    return "over"


def pi_check(
    policies: Iterable[str | Path],
    iters: int = 2000,
    load_sim: str = "auto",
    deploy: str | Path | None = None,
    threads: int = 1,
    model_parts: dict[str, float] | None = None,
    budget_ms: float = BUDGET_MS,
    cadence_ms: float = 0.0,
) -> list[dict]:
    """Bench each policy on THIS machine (run on the Pi for REAL numbers).

    cadence_ms=0 is the tight loop this gate has always used: the question it answers is whether the policy can
    fit in 20 ms at all. Pass 20 to call it once per policy period instead, which is what a run does and what a
    timing card needs."""
    import statistics

    import torch
    import yaml
    import emulate as EMU
    from controller import check_torch_threads
    from hwload import LoadSim, resolve_load_sim
    from latency_check import _bench_threads, _read_cpu_freq_mhz, _stock_scale

    # Refuse before set_num_threads: aarch64 +cu* wheels SIGILL at threads>=2 (Cortex-A72).
    check_torch_threads(int(threads))

    live = xterra_live_active()
    if live:
        print(
            "WARNING: xterra-live is running on this Pi; it adds Pi load the robot will not have (RIG). "
            "Stop it before scoring: sudo systemctl stop xterra-live",
            flush=True,
        )

    mach = platform.machine()
    freq = _read_cpu_freq_mhz()
    scale = _stock_scale(torch.__version__, freq, mach)
    parts = _model_ms_parts(model_parts)
    model_ms = float(sum(parts.values()))

    rows: list[dict] = []
    for pol_path in policies:
        pol_path = str(Path(pol_path).expanduser())
        dep = load_deploy(pol_path, deploy)
        if "num_one_step_obs" not in dep:
            raise SystemExit(f"deploy.yaml next to {pol_path} missing num_one_step_obs")
        n1 = int(dep["num_one_step_obs"])
        hist = int(dep.get("history_size", int(dep.get("history_length", 9)) + 1))
        obs_dim = n1 * hist

        pol = torch.jit.load(pol_path, map_location="cpu")
        pol.eval()
        # Refuse history mismatch (rpi_bench merge)
        hist_attr = getattr(pol, "history", None)
        if hist_attr is not None:
            try:
                hlen = int(hist_attr.shape[0]) if hasattr(hist_attr, "shape") else int(hist_attr)
                if hlen != hist:
                    raise SystemExit(
                        f"policy history {hlen} != deploy history_size {hist}"
                    )
            except (TypeError, ValueError, AttributeError):
                pass

        g = torch.Generator().manual_seed(0)
        xs = [0.3 * torch.randn(1, obs_dim, generator=g) for _ in range(64)]
        ls = resolve_load_sim(load_sim, mach)
        load = LoadSim(enabled=ls, buf_kb=256)
        load.start()
        try:
            shape, ts = _bench_threads(pol, xs, int(iters), int(threads), gap_ms=float(cadence_ms))
        finally:
            load.close()
        p50 = float(ts[len(ts) // 2])
        p99 = float(ts[int(0.99 * len(ts))])
        scaled = p99 * scale
        verd = _verdict(scaled, budget_ms)
        rows.append({
            "policy": pol_path,
            "policy_sha256": _policy_sha(pol_path),
            "deploy_sha": _deploy_sha(pol_path, deploy),
            "obs_dim": obs_dim,
            "threads": int(threads),
            "p50_ms": p50,
            "p99_ms": p99,
            "max_ms": float(ts[-1]),
            "mhz": freq,
            # The whole measured shape, not two percentiles: an emulator replays this grid, and it is the tail
            # that overruns the 20 ms period. `ts` comes back sorted from _bench_threads.
            "compute_ms": EMU.quantile_grid(ts),
            "compute_source": "cadence" if float(cadence_ms) > 0.0 else "tight-loop",
            "cadence_ms": float(cadence_ms),
            "iters": int(iters),
            "stock_scale": float(scale),
            "board": EMU.board_stamp(mhz=freq, load_sim="hw" if ls else "off"),
            "scaled_p99_ms": scaled,
            "verdict": verd,
            "predicted": {
                "real_ms": p99,
                "model_ms": model_ms,
                "rig_ms": 0.0,
                "note": "RIG 0.0 (not part of this check); Pi I/O not measured here",
            },
            "xterra_live": live,
            "action_shape": list(shape),
            "load_sim": "hw" if ls else "off",
            "model_parts_ms": parts,
        })
    return rows


def _choose_threads(rows: list[dict]) -> dict:
    """Pick fastest safe setting; prefer threads=1 when tied."""
    usable = [r for r in rows if not r.get("error")] or list(rows)   # a refused setting is never chosen
    safe = [r for r in usable if r.get("verdict") == "safe"]
    prefix = "fastest safe"
    if not safe:
        # Say so plainly: calling an over-budget setting "safe" hides a failing policy.
        safe = [r for r in usable if r.get("verdict") == "fits"]
        prefix = "NO safe setting; fastest that fits the 20 ms budget"
    if not safe:
        safe = usable
        prefix = "NO setting fits the 20 ms budget; fastest measured"
    safe_sorted = sorted(safe, key=lambda r: (float(r["p99_ms"]), int(r["threads"])))
    chosen = int(safe_sorted[0]["threads"])
    # Prefer 1 when tied on p99
    best_p99 = float(safe_sorted[0]["p99_ms"])
    ones = [r for r in safe if float(r["p99_ms"]) == best_p99 and int(r["threads"]) == 1]
    if ones:
        chosen = 1
        note = f"{prefix} (prefer threads=1 when tied)"
    else:
        note = f"{prefix} (threads={chosen})"
    return {"chosen": chosen, "note": note, "rows": rows}


def threads_sweep(
    policies: list[str | Path],
    thread_list: tuple[int, ...] = (1,),
    iters: int = 2000,
    load_sim: str = "auto",
    deploy: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> dict:
    """Run pi_check for each thread count; write <stem>_threads.json (P0-06).

    Default is threads=1 only: on this Pi's aarch64 +cu* wheel, threads>=2 SIGILLs,
    and 1 thread is also the fastest safe setting we want for scored HIL.
    """
    if not policies:
        raise SystemExit("threads_sweep needs at least one policy")
    from controller import check_torch_threads

    primary = str(Path(policies[0]).expanduser())
    all_rows: list[dict] = []
    for th in thread_list:
        try:
            check_torch_threads(int(th))
            rows = pi_check([primary], iters=iters, load_sim=load_sim, deploy=deploy, threads=int(th))
            all_rows.extend(rows)
        except (SystemExit, ValueError) as e:
            # aarch64 +cu refuses threads>=2 before set_num_threads (avoids SIGILL)
            all_rows.append({
                "policy": primary,
                "threads": int(th),
                "p50_ms": float("inf"),
                "p99_ms": float("inf"),
                "verdict": "over",
                "error": str(e),
            })
    choice = _choose_threads(all_rows)
    sha = _policy_sha(primary)
    dsha = _deploy_sha(primary, deploy)
    created = datetime.now(timezone.utc).isoformat()
    out = {
        "policy": primary,
        "policy_sha256": sha,
        "deploy_sha": dsha,
        "created_at": created,
        "chosen": choice["chosen"],
        "note": choice["note"],
        "rows": all_rows,
        "thread_list": list(thread_list),
        "load_sim": load_sim,
    }
    stem = Path(primary).stem
    root = Path(out_dir) if out_dir else (XT / "runs" / "hil_runtime")
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{stem}_threads.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    out["path"] = str(path)
    # The same measurement an emulator lane replays, written next to the report so a bringup produces both.
    chosen_row = next((r for r in all_rows if int(r.get("threads", -1)) == choice["chosen"] and "compute_ms" in r),
                      None)
    if chosen_row is not None:
        import emulate as EMU
        card_path = XT / "runs" / "hil_cards" / f"{stem}_compute.json"
        EMU.write_card(EMU.compute_card(chosen_row, policy=primary), card_path)
        out["card"] = str(card_path)
        print(f"[runtime] compute card for an emulator lane: {card_path}", flush=True)
    if choice["chosen"] != 1:
        print(
            f"[runtime] WARNING: chosen threads={choice['chosen']} ≠ 1; "
            "prefer +cpu aarch64 wheels and threads=1 on the robot",
            flush=True,
        )
    return out


def report_is_fresh(
    path: str | Path,
    policy_sha256: str,
    deploy_sha: str,
    max_age_h: float = 24.0,
) -> bool:
    """P0-06: same policy sha + same deploy sha + created_at within max_age_h."""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        data = json.loads(p.read_text())
    except Exception:
        return False
    if str(data.get("policy_sha256") or "") != str(policy_sha256):
        return False
    if str(data.get("deploy_sha") or "") != str(deploy_sha):
        return False
    created = data.get("created_at")
    if created is None:
        return False
    try:
        # ISO-8601 or epoch seconds
        if isinstance(created, (int, float)):
            age_h = (time.time() - float(created)) / 3600.0
        else:
            ts = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age_h = (datetime.now(timezone.utc) - ts).total_seconds() / 3600.0
    except (TypeError, ValueError):
        return False
    return age_h < float(max_age_h)   # strict < 24h


def from_reports(paths: Iterable[str | Path]) -> dict:
    """Average REAL / MODEL / RIG parts across timing or bench JSONs."""
    real_sum = model_sum = rig_sum = 0.0
    n = 0
    rig_applied = 0
    for path in paths:
        data = json.loads(Path(path).read_text())
        blocks = []
        if isinstance(data.get("latency"), dict):
            blocks.append(data["latency"])
        for run in (data.get("runs") or {}).values() if isinstance(data.get("runs"), dict) else []:
            if isinstance(run, dict) and isinstance(run.get("latency"), dict):
                blocks.append(run["latency"])
        for lat in blocks:
            m = dict(lat.get("mean_ms") or {})
            pi_c = float(m.get("pi_compute", 0.0))
            pi_io = float(m.get("pi_io", 0.0))
            model = float(m.get("model", 0.0))
            if lat.get("model_parts_ms"):
                model = float(sum(float(v) for v in lat["model_parts_ms"].values()))
            rig = float(m.get("rig", 0.0))
            real_sum += pi_c + pi_io
            model_sum += model
            rig_sum += rig
            n += 1
            if lat.get("rig_free") is False or rig > 0:
                rig_applied += 1
    if n == 0:
        return {"runs": 0, "real_ms": 0.0, "model_ms": 0.0, "rig_ms": 0.0, "rig_applied_runs": 0}
    return {
        "runs": n,
        "real_ms": real_sum / n,
        "model_ms": model_sum / n,
        "rig_ms": rig_sum / n,
        "rig_applied_runs": rig_applied,
        "applied_mean_ms": (real_sum + model_sum + rig_sum) / n,
    }


def estimate(n_runs: int = 0, sim_s: float = 0.0, factor: float = 1.6, **_kw) -> dict:
    """Wall = factor × simulated seconds (finalists measurement)."""
    wall_s = float(factor) * float(sim_s)
    total_min = int(round(wall_s / 60.0))
    h, m = divmod(total_min, 60)
    if h > 0:
        wall_text = f"{h} h {m} min"
    else:
        wall_text = f"{m} min"
    return {
        "n_runs": int(n_runs),
        "sim_s": float(sim_s),
        "factor": float(factor),
        "wall_s": wall_s,
        "wall_text": wall_text,
    }


def estimate_suite(case_ids: list[str], cases: dict, factor: float = 1.6) -> dict:
    sim = 0.0
    for cid in case_ids:
        c = cases.get(cid)
        spec = getattr(c, "spec", None) if c is not None else None
        if isinstance(c, dict):
            spec = c.get("spec") or spec
        secs = 12.0
        if isinstance(spec, dict):
            secs = float(spec.get("secs") or spec.get("duration_s") or 12.0)
        sim += secs
    return estimate(n_runs=len(case_ids), sim_s=sim, factor=factor)


def format_pi_row(r: dict) -> str:
    pred = r.get("predicted") or {}
    return (
        f"threads {r['threads']}: p50 {r['p50_ms']:.1f} / p99 {r['p99_ms']:.1f} ms -> {r['verdict']}\n"
        f"  predicted applied ≈ REAL {pred.get('real_ms', 0):.1f} + MODEL {pred.get('model_ms', 0):.1f} "
        f"+ RIG 0.0 (not part of this check)"
    )


def cmd_runtime(argv: list[str] | None = None) -> int:
    """CLI: hil.py runtime pi|run|estimate …"""
    import argparse

    argv = list(sys.argv[2:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="hil.py runtime")
    sub = ap.add_subparsers(dest="sub", required=True)

    pp = sub.add_parser("pi", help="measure policy compute on this machine")
    pp.add_argument("policies", nargs="+")
    pp.add_argument("--iters", type=int, default=2000)
    pp.add_argument("--with", dest="with_", action="append", default=[])
    pp.add_argument("--threads", type=int, default=1)
    pp.add_argument("--threads-sweep", default=None,
                    help="comma list of thread counts (default path: 1; avoid 2,4 on aarch64 +cu*)")
    pp.add_argument("--deploy", default=None)
    pp.add_argument("--out", default=None)

    pr = sub.add_parser("run", help="aggregate latency from finished reports")
    pr.add_argument("--from", dest="from_", required=True, nargs="+")

    pe = sub.add_parser("estimate", help="wall-clock estimate for a suite")
    pe.add_argument("--suite", default="stage1_smoke")
    pe.add_argument("--seeds", default="0")
    pe.add_argument("--batch", type=int, default=None)
    pe.add_argument("--budget-min", type=float, default=None)
    pe.add_argument("--n-runs", type=int, default=None)
    pe.add_argument("--sim-s", type=float, default=None)

    a = ap.parse_args(argv)

    if a.sub == "pi":
        load_sim = "off"
        for tok in (a.with_ or []):
            if tok == "load_sim" or tok.startswith("load_sim="):
                load_sim = tok.split("=", 1)[1] if "=" in tok else "hw"
        if a.threads_sweep:
            tl = tuple(int(x) for x in a.threads_sweep.split(",") if x.strip())
            out = threads_sweep(
                a.policies, thread_list=tl, iters=a.iters, load_sim=load_sim,
                deploy=a.deploy, out_dir=a.out,
            )
            for r in out["rows"]:
                if "p50_ms" in r and r["p50_ms"] != float("inf"):
                    print(format_pi_row(r))
            print(f"chosen threads={out['chosen']}  ({out['note']})")
            print(f"wrote {out['path']}  policy_sha={out['policy_sha256'][:12]}… "
                  f"deploy_sha={out['deploy_sha'][:12]}…  created_at={out['created_at']}")
            return 0
        rows = pi_check(a.policies, iters=a.iters, load_sim=load_sim, deploy=a.deploy, threads=a.threads)
        for r in rows:
            print(format_pi_row(r))
            print(f"  obs_dim={r['obs_dim']}  sha={r['policy_sha256'][:12]}…")
        return 0 if all(r["verdict"] != "over" for r in rows) else 1

    if a.sub == "run":
        agg = from_reports(a.from_)
        applied = agg.get("applied_mean_ms", agg["real_ms"] + agg["model_ms"] + agg["rig_ms"])
        print(
            f"applied mean {applied:.1f} ms = REAL {agg['real_ms']:.1f} + MODEL {agg['model_ms']:.1f} "
            f"+ RIG {agg['rig_ms']:.1f}  (over {agg['runs']} runs; "
            f"rig_applied_runs={agg['rig_applied_runs']})"
        )
        return 0

    if a.sub == "estimate":
        if a.sim_s is not None:
            e = estimate(n_runs=a.n_runs or 0, sim_s=a.sim_s)
        else:
            import catalog as CAT
            C = CAT.load(11.0, 4.0)
            S = CAT.suites(C)
            ids = list(S.get(a.suite, []))
            seeds = [x for x in (a.seeds or "0").split(",") if x != ""]
            n = len(ids) * max(1, len(seeds))
            e0 = estimate_suite(ids, C)
            e = estimate(n_runs=n, sim_s=e0["sim_s"] * max(1, len(seeds)))
            if a.budget_min is not None:
                import randomize as R
                packed = R.pack_budget(ids, C, budget_min=a.budget_min, master_seed=0)
                e = estimate_suite(packed, C)
                e["packed"] = len(packed)
        print(f"estimate: {e['n_runs']} runs, sim {e['sim_s']:.0f} s → wall {e['wall_text']} "
              f"({e['wall_s']:.0f} s @ ×{e['factor']})")
        return 0
    return 2


__all__ = [
    "pi_check",
    "threads_sweep",
    "report_is_fresh",
    "from_reports",
    "estimate",
    "estimate_suite",
    "xterra_live_active",
    "_choose_threads",
    "SAFE_P99_FRAC",
    "cmd_runtime",
    "load_deploy",
    "obs_dim_from_deploy",
]

"""Single-command benchmark pipeline following dark-main's official organiser contract.

Example:
    python run_benchmark.py --policy /path/to/policy.pt --deploy /path/to/deploy.yaml --out /tmp/bench_out
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from official_contract import (  # noqa: E402
    build_official_runtime,
    infer_vmax,
    load_deploy_yaml,
)
from report import write_outputs  # noqa: E402
from rollout_engine import run_scenario  # noqa: E402
from scenarios import build_edge_scenarios, build_random_scenarios  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark any policy.pt + deploy.yaml under official dark-main physics and medium-to-harsh perturbations."
    )
    parser.add_argument("--policy", required=True, help="Path to policy.pt (TorchScript or rsl-rl checkpoint)")
    parser.add_argument("--deploy", required=True, help="Path to deploy.yaml contract")
    parser.add_argument("--out", required=True, help="Output directory for results.json, summary.csv, REPORT.md")
    parser.add_argument(
        "--mode",
        choices=("quick", "edges", "random", "all"),
        default="all",
        help="quick: fast edge subset (~18 runs); edges: full B1-B9; random: Monte-Carlo; all: edges + random",
    )
    parser.add_argument("--n-random", type=int, default=60, help="Number of Monte-Carlo medium+harsh worlds")
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker processes")
    parser.add_argument("--vmax", type=float, default=None, help="Override max forward command (m/s)")
    parser.add_argument("--seed", type=int, default=2026, help="Base RNG seed for Monte-Carlo sweep")
    parser.add_argument("--include-uneven", action="store_true", help="Also include dark-main scene_uneven.xml")
    parser.add_argument("--realistic", action="store_true",
                        help="Hardware-readiness mode: keep only in-spec / hardware-realistic scenarios (hardware_filter.py); "
                             "Monte-Carlo worlds are resampled until n-random realistic ones are found")
    parser.add_argument("--stress-only", action="store_true", help="The opposite: keep only the cases --realistic removes")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    policy_path = str(Path(args.policy).resolve())
    deploy_path = str(Path(args.deploy).resolve())
    out_dir = Path(args.out).resolve()

    # Validate the policy + deploy contract upfront before spawning workers.
    deploy_cfg = load_deploy_yaml(deploy_path)
    vmax = infer_vmax(deploy_cfg, args.vmax)
    rt = build_official_runtime(policy_path, deploy_path, label="preflight")
    print(
        f"[preflight] ok: kind={rt.kind}, obs={rt.num_one_step_obs}x{rt.num_obs_history // rt.num_one_step_obs}, "
        f"layout={rt.history_layout}, vmax={vmax} m/s",
        flush=True,
    )

    jobs = []
    if args.mode in ("quick", "edges", "all"):
        jobs.extend(
            build_edge_scenarios(
                policy_path,
                deploy_path,
                vmax,
                include_uneven=args.include_uneven,
                quick=(args.mode == "quick"),
            )
        )
    if args.mode in ("random", "all"):
        n_build = args.n_random * 25 if args.realistic else args.n_random
        rnd = build_random_scenarios(
            policy_path,
            deploy_path,
            vmax,
            n_random=n_build,
            seed=args.seed,
        )
        if args.realistic:
            from hardware_filter import check
            rnd = [j for j in rnd if check(j)[0]][: args.n_random]
            print(f"[filter] realistic Monte-Carlo worlds: {len(rnd)} (asked {args.n_random})", flush=True)
        jobs.extend(rnd)
    if args.realistic or args.stress_only:
        from hardware_filter import check
        kept, dropped = [], []
        for j in jobs:
            ok, why = check(j)
            (kept if ok != args.stress_only else dropped).append((j, why))
        for j, why in dropped:
            print(f"[filter] {'removed' if args.realistic else 'kept-out'} {j['tag']}: {', '.join(why) if why else 'in spec'}", flush=True)
        jobs = [j for j, _ in kept]
        print(f"[filter] {'realistic' if args.realistic else 'stress-only'} mode: {len(jobs)} scenarios kept, {len(dropped)} removed", flush=True)

    print(f"[bench] running {len(jobs)} scenarios with {min(args.workers, len(jobs))} workers...", flush=True)
    with get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        results = pool.map(run_scenario, jobs, chunksize=1)

    write_outputs(
        results,
        out_dir,
        policy_path=policy_path,
        deploy_path=deploy_path,
        vmax=vmax,
    )

    passed = sum(bool(r["passed"]) for r in results)
    falls = sum(bool(r["fell"]) for r in results)
    print(f"[done] {passed}/{len(results)} passed, {falls} falls -> {out_dir / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()


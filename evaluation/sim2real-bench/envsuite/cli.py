"""``envsuite`` command line.

    envsuite list [--suite v1.2.3|v1.2.2|v1.2.1|v1.2|v1.1|v1] [--json]
    envsuite run --policy P --out DIR [--suite v1.2.3|v1.2.2|v1.2.1|v1.2|v1.1|v1] [--scenarios a,b] [--no-video]
                 [--seed N] [--episodes K] [--history-init standing|current|zeros|deploy]
                 [--deploy deploy.yaml] [--vx-max V] [--vy-max V] [--wz-max W]
    envsuite run ... [--workers N] [--no-step-logs] [--plots first|all|none]     (v1.2)
    envsuite plot logs/<scenario>_s<seed>.npz [--out DIR]
    envsuite real --policy P.pt --out DIR [--scenarios quick|full] [--workers N]   (hardware-readiness)
    envsuite check
"""

from __future__ import annotations

import argparse
import json
import sys

from . import SUITE_VERSION, SUITES, __version__, suite_env_ids


def _cmd_list(a) -> int:
    from .scenarios import get_env
    ids = suite_env_ids(a.suite)
    if a.json:
        print(json.dumps(list(ids)))
        return 0
    for e in ids:
        env = get_env(e)
        tag = "  (new in v1.1)" if env.since != "v1" else ""
        if env.group == "stress_unscored":
            tag = f"  (unscored, new in {env.since})"
        print(f"{e:<18s} {env.title}{tag}")
    return 0


def _cmd_run(a) -> int:
    from .api import evaluate
    res = evaluate(a.policy, scenarios=a.scenarios, out_dir=a.out, seed=a.seed, video=not a.no_video,
                   episodes=a.episodes, assets_dir=a.assets_dir, quiet=False, suite=a.suite,
                   history_init=a.history_init, deploy=a.deploy, vx_max=a.vx_max,
                   vy_max=a.vy_max, wz_max=a.wz_max, workers=a.workers,
                   step_logs=not a.no_step_logs, plots=a.plots)
    agg = res["aggregate"]
    print(f"suite={res['suite_version']} score={agg['score']} falls={agg['falls']} "
          f"mean_rmse_vx={agg['mean_rmse_vx']} mean_cot={agg['mean_cot']} -> {a.out}/results.json")
    sel = res.get("selection")
    if sel:
        print(f"gate={'pass' if sel['gate']['pass'] else 'FAIL'} robust_speed={sel['robust_speed_mps']} "
              f"mrs={sel['max_reliable_speed_mps']} degradation={sel['degradation']} "
              f"dash_100m={(sel.get('dash') or {}).get('time_100m_s')} hw={sel['hardware_load_index']} "
              f"simple_sum={sel['simple_sum']} domains={sel['domains']['scores']}")
    return 0


def _cmd_real(a) -> int:
    from . import real_bench as rb
    doc = rb.run_benchmark(a.policy, a.out, scenarios=a.scenarios,
                           factor_names=(a.factors.split(",") if a.factors else None),
                           seeds=a.seeds, workers=a.workers, n_combined=a.combined, n_adversarial=a.adversarial,
                           ranges=a.ranges, reference=a.reference, deploy=a.deploy, assets_dir=a.assets_dir,
                           suite=a.suite, max_trials=a.max_trials, include_dash=a.include_dash,
                           vx_max=a.vx_max, vy_max=a.vy_max, wz_max=a.wz_max, mrs=a.mrs, dry_run=a.dry_run,
                           graphs=not a.no_graphs)
    if a.dry_run:
        return 0
    return 0 if doc["gates"]["overall"] else 1


def _cmd_judge(a) -> int:
    from . import judge
    res = judge.run_judge(a.policy, a.out, profile=a.profile, workers=a.workers, assets_dir=a.assets_dir,
                          deploy=a.deploy, suite=a.suite, seed=a.seed, combined=a.combined,
                          adversarial=a.adversarial, skip_performance=a.skip_performance,
                          skip_robustness=a.skip_robustness, vx_max=a.vx_max, vy_max=a.vy_max, wz_max=a.wz_max)
    return 0 if res["verdict"] == "PASS" else 1


def _cmd_plot(a) -> int:
    from .plots import plot_log
    for p in a.logs:
        for f in plot_log(p, a.out):
            print(f)
    return 0


def _cmd_check(a) -> int:
    from .render import ensure_gl_backend, probe_rendering
    ensure_gl_backend()
    ok_all = True

    def line(ok, what, msg=""):
        print(f"[{'ok' if ok else 'FAIL'}] {what}{(': ' + msg) if msg else ''}")

    line(True, "envsuite", f"{__version__} (suite {SUITE_VERSION})")
    try:
        import mujoco
        line(True, "mujoco", mujoco.__version__)
    except Exception as e:  # noqa: BLE001
        line(False, "mujoco", str(e))
        return 1
    try:
        from .config import load_config
        cfg = load_config(a.assets_dir)
        line(True, "robot assets", f"{cfg.robot_xml} (from {cfg.source})")
        from .scenarios import get_env
        from .sim import build_model
        env = get_env("flat_tracking")
        m = build_model(cfg, env, None, offscreen=(64, 48))
        line(True, "model compiles", f"nq={m.nq} nu={m.nu} dt={m.opt.timestep}")
    except Exception as e:  # noqa: BLE001
        line(False, "robot assets", str(e))
        ok_all = False
    ok, msg = probe_rendering()
    line(ok, "offscreen rendering", msg)
    ok_all &= ok
    for mod, extra in (("torch", "torch"), ("onnxruntime", "onnx"), ("mjlab", "mjlab")):
        try:
            __import__(mod)
            print(f"[ok] optional {mod}")
        except Exception:  # noqa: BLE001
            print(f"[--] optional {mod} not installed (extra '{extra}')")
    return 0 if ok_all else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="envsuite", description="DHAV-Hy evaluation suite")
    ap.add_argument("--version", action="version", version=f"envsuite {__version__} (suite {SUITE_VERSION})")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="print the scenario names")
    p.add_argument("--suite", default=SUITE_VERSION, help=f"suite version {SUITES} (default {SUITE_VERSION})")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_cmd_list)

    p = sub.add_parser("run", help="evaluate a policy and write results.json")
    p.add_argument("--policy", required=True,
                   help="policy.py | module:attr | .pt | .onnx | zero | random")
    p.add_argument("--out", default="results", help="output folder (default: results)")
    p.add_argument("--scenarios", default=None, help="comma-separated subset (default: all)")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=None,
                   help="seeds per scenario (default: the suite's, 3 for v1.2, else 1)")
    p.add_argument("--workers", type=int, default=1, help="parallel processes (v1.2 runs; policy path/spec)")
    p.add_argument("--no-step-logs", action="store_true", help="v1.2: skip logs/<scenario>_s<seed>.npz")
    p.add_argument("--plots", default="first", choices=("first", "all", "none"),
                   help="v1.2 standard plots: first seed per scenario (default), all, none")
    p.add_argument("--assets-dir", default=None, help="robot asset folder (overrides DHAV_ASSETS_DIR)")
    p.add_argument("--suite", default=SUITE_VERSION, help=f"suite version {SUITES} (default {SUITE_VERSION})")
    p.add_argument("--history-init", default=None, choices=("standing", "current", "zeros", "deploy"),
                   help="observation history at reset (default: the suite's; v1.2.1 standing, "
                        "v1.1 / v1.2 current)")
    p.add_argument("--deploy", default=None, help="deploy.yaml for the policy (default: found next to it)")
    p.add_argument("--vx-max", type=float, default=None, help="RC full-stick forward speed, m/s")
    p.add_argument("--vy-max", type=float, default=None, help="RC full-stick lateral speed, m/s")
    p.add_argument("--wz-max", type=float, default=None, help="RC full-stick yaw rate, rad/s")
    p.set_defaults(fn=_cmd_run)

    p = sub.add_parser("real", help="hardware-readiness benchmark: factor sweeps, combined stress, worst case")
    p.add_argument("--policy", required=True, help="exported policy file (.pt / .onnx) or any spec `run` accepts")
    p.add_argument("--out", default="real_report")
    p.add_argument("--scenarios", default="default",
                   help="preset (quick | default | core | bench | full), built-in scenario (flat_cruise, ripples, curbs, push), "
                        "any original environment id (see `envsuite list`), or env_id:trial_name; comma-separated. "
                        "Default: 'default' (6 scenarios). 'full' = every original environment (very long).")
    p.add_argument("--factors", default=None, help="comma-separated subset of factor names (default: all modelled)")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--combined", type=int, default=24, help="number of combined-stress points (0 = skip)")
    p.add_argument("--adversarial", type=int, default=24, help="worst-case search budget (0 = skip)")
    p.add_argument("--max-trials", type=int, default=3,
                   help="environments made of many trials are sampled (first, middle, last, ...); <= 0 runs all (default 3)")
    p.add_argument("--include-dash", action="store_true", help="include the ~107 s dash environments in presets")
    p.add_argument("--no-graphs", action="store_true",
                   help="skip the ideal-vs-real graphs that are otherwise drawn into report.html (needs matplotlib)")
    p.add_argument("--vx-max", type=float, default=None, help="RC full-stick forward speed for rc-mode environments, m/s")
    p.add_argument("--vy-max", type=float, default=None, help="RC full-stick lateral speed, m/s")
    p.add_argument("--wz-max", type=float, default=None, help="RC full-stick yaw rate, rad/s")
    p.add_argument("--mrs", type=float, default=None, help="top speed for dash / turn environments, m/s (default: vx_max)")
    p.add_argument("--dry-run", action="store_true", help="print the scenarios, cases and a rough time estimate; run nothing")
    p.add_argument("--ranges", default=None, help="YAML overriding factor levels (see factors.load_factors)")
    p.add_argument("--reference", default=None, help="reference policy (e.g. the training checkpoint) for the parity check")
    p.add_argument("--deploy", default=None)
    p.add_argument("--assets-dir", default=None)
    p.add_argument("--suite", default=None)
    p.set_defaults(fn=_cmd_real)

    p = sub.add_parser("judge", help="one command: performance + robustness stages, then a judgement with graphs")
    p.add_argument("--policy", required=True, help="exported policy file (.pt / .onnx) or any spec `run` accepts")
    p.add_argument("--out", default="judgement")
    p.add_argument("--profile", default="standard", choices=("quick", "standard", "full"),
                   help="quick (minutes), standard (default), full (whole suite; hours)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--combined", type=int, default=None, help="combined-stress points (default by profile)")
    p.add_argument("--adversarial", type=int, default=None, help="worst-case search budget (default by profile)")
    p.add_argument("--skip-performance", action="store_true", help="reuse OUT/performance/results.json")
    p.add_argument("--skip-robustness", action="store_true", help="reuse OUT/robustness/bench.json")
    p.add_argument("--vx-max", type=float, default=None)
    p.add_argument("--vy-max", type=float, default=None)
    p.add_argument("--wz-max", type=float, default=None)
    p.add_argument("--deploy", default=None)
    p.add_argument("--assets-dir", default=None)
    p.add_argument("--suite", default=None)
    p.set_defaults(fn=_cmd_judge)

    p = sub.add_parser("plot", help="draw the ten standard plots from v1.2 step logs (.npz)")
    p.add_argument("logs", nargs="+")
    p.add_argument("--out", default="plots")
    p.set_defaults(fn=_cmd_plot)

    p = sub.add_parser("check", help="verify robot assets, MuJoCo and rendering")
    p.add_argument("--assets-dir", default=None)
    p.set_defaults(fn=_cmd_check)

    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except (FileNotFoundError, ValueError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

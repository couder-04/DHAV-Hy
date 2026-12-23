"""``envsuite`` command line.

    envsuite list [--suite v1.2.2|v1.2.1|v1.2|v1.1|v1] [--json]
    envsuite run --policy P --out DIR [--suite v1.2.2|v1.2.1|v1.2|v1.1|v1] [--scenarios a,b] [--no-video]
                 [--seed N] [--episodes K] [--history-init standing|current|zeros|deploy]
                 [--deploy deploy.yaml] [--vx-max V] [--vy-max V] [--wz-max W]
    envsuite run ... [--workers N] [--no-step-logs] [--plots first|all|none]     (v1.2)
    envsuite plot logs/<scenario>_s<seed>.npz [--out DIR]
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


def _cmd_farm(a) -> int:
    from . import farm_tools as T
    from .farms import list_farms, load_farm
    try:
        if a.action == "list":
            for name in list_farms():
                f = load_farm(name)
                print(f"{name:12s} @{f.release}  {len(f.envs):3d} environments  {f.scoring_path.name}")
        elif a.action == "new-env":
            print(f"Created {T.new_env(a.farm, a.name)}. Edit it, then: xterra farm check {a.farm}")
        elif a.action == "new-scoring":
            print(f"Created {T.new_scoring(a.farm)}. Edit it, then: xterra farm release {a.farm}")
        elif a.action == "check":
            problems = T.check(a.farm)
            for p in problems:
                print(f"PROBLEM  {p.problem}")
            print(f"{a.farm}: {'no problems' if not problems else str(len(problems)) + ' to fix'}")
            return 1 if problems else 0
        elif a.action == "release":
            print(f"Locked {a.farm}@{T.release(a.farm)}")
        elif a.action == "rescore":
            rows = T.rescore(a.farm, a.results)
            if not rows:
                print(f"No results.json found under {a.results}")
                return 1
            for r in rows:
                print(f"{r['run']:40s} {r['score'] if r['score'] is not None else ('needs rerun' if r['needs_rerun'] else r['note'])}")
    except ValueError as e:
        print(e)
        return 1
    return 0


def _cmd_run(a) -> int:
    from .api import evaluate
    res = evaluate(a.policy, scenarios=a.scenarios, out_dir=a.out, seed=a.seed, video=not a.no_video,
                   episodes=a.episodes, assets_dir=a.assets_dir, quiet=False, suite=a.suite,
                   history_init=a.history_init, deploy=a.deploy, vx_max=a.vx_max,
                   vy_max=a.vy_max, wz_max=a.wz_max, workers=a.workers,
                   step_logs=not a.no_step_logs, plots=a.plots, farm=a.farm,
                   video_scenarios=a.video_scenarios)
    agg = res["aggregate"]
    if res.get("farm"):
        f = res["farm"]
        print(f"farm={f['name']}@{f['release']} scoring={f['scoring']} score={f['score']} {f['note']}".rstrip())
    print(f"suite={res['suite_version']} score={agg['score']} falls={agg['falls']} "
          f"mean_rmse_vx={agg['mean_rmse_vx']} mean_cot={agg['mean_cot']} -> {a.out}/results.json")
    sel = res.get("selection")
    if sel:
        print(f"gate={'pass' if sel['gate']['pass'] else 'FAIL'} robust_speed={sel['robust_speed_mps']} "
              f"mrs={sel['max_reliable_speed_mps']} degradation={sel['degradation']} "
              f"dash_100m={(sel.get('dash') or {}).get('time_100m_s')} hw={sel['hardware_load_index']} "
              f"simple_sum={sel['simple_sum']} domains={sel['domains']['scores']}")
    return 0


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
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == ["screen"]:      # a fast many-robot GPU check, with its own flags
        from .gpu_screen import main as screen_main
        return screen_main(args[1:])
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
    p.add_argument("--farm", default=None, help="run a farm's environments, such as farm_speed; replaces --suite")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--video-scenarios", default=None, help="comma-separated: film only these")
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

    p = sub.add_parser("plot", help="draw the ten standard plots from v1.2 step logs (.npz)")
    p.add_argument("logs", nargs="+")
    p.add_argument("--out", default="plots")
    p.set_defaults(fn=_cmd_plot)

    p = sub.add_parser("farm", help="add environments and scoring, check them, make releases, re-score runs")
    farm = p.add_subparsers(dest="action", required=True)
    farm.add_parser("list", help="the farms and their current releases")
    q = farm.add_parser("new-env", help="create an environment from the template")
    q.add_argument("farm")
    q.add_argument("name")
    for action, about in (("new-scoring", "copy the newest scoring file to the next version"),
                          ("check", "find problems before a release"),
                          ("release", "lock the environments and newest scoring as farm@N+1")):
        farm.add_parser(action, help=about).add_argument("farm")
    q = farm.add_parser("rescore", help="score stored runs with the farm's current scoring")
    q.add_argument("farm")
    q.add_argument("results", help="folder holding results.json files")
    p.set_defaults(fn=_cmd_farm)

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

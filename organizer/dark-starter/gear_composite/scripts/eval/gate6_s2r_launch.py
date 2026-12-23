#!/usr/bin/env python3
"""Gate 6: S2R (`hard` & `delay_x`) + Launch-Symmetry Benchmark Suite.

Built on the calibrated MuJoCo evaluator stack (`drive_cal_world.py`,
`drive_cal_tracks.py`, `accel.py`, `run_matrix.py`, `evalcore/`).

Groups (32 runs total):
  L (8 runs): Launch symmetry & front-right lean on `flat` across
              {ideal, realistic} x cmd {4, 6, 9, 11} (6 s). Measures signed
              roll/pitch peak & mean during launch (t in [0.2, 4.0] s),
              lateral y-drift, peak_vx, falls, and pre-fall self-contacts.
  S (24 runs): `--s2r hard` and `--s2r delay_x` (preset='organiser': 1.5 s
               cmd ramp, base delay 0 so CalS2R owns exact delay) across
               6 grounds {flat, rough, ramp15_up, ramp25_up, soft_ground,
               small_bumps} x 2 (cmd, seed) pairs (10 s).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import csv
import io
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import yaml

WORK_DIR = Path(__file__).resolve().parents[2]
ORGBAT_DIR = WORK_DIR / "sf28" / "orgbat"
EVALCORE_DIR = ORGBAT_DIR / "evalcore"
STRESS_DIR = Path(__file__).resolve().parent

if str(ORGBAT_DIR) not in sys.path:
    sys.path.insert(0, str(ORGBAT_DIR))
if str(EVALCORE_DIR) not in sys.path:
    sys.path.insert(0, str(EVALCORE_DIR))
if str(STRESS_DIR) not in sys.path:
    sys.path.insert(0, str(STRESS_DIR))

os.environ["ORGBAT_DRIVE_HOOKS"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import _scene_builder as sb  # noqa: E402
import accel  # noqa: E402
import drive_cal_tracks as dt  # noqa: E402
import drive_cal_world as dcw  # noqa: E402
import run_matrix as rm  # noqa: E402

WORLD_TRACK_MAP = {
    "rough": 2,
}

CSV_FIELDS = [
    "policy",
    "group",
    "case_id",
    "s2r",
    "seed",
    "preset",
    "ground",
    "cmd_vx",
    "act_delay_steps",
    "obs_delay_steps",
    "fell",
    "fell_at_s",
    "fell_reason",
    "max_tilt_deg",
    "pre_fall_max_tilt_deg",
    "pre_fall_self_steps",
    "peak_vx",
    "mean_vx_steady",
    "launch_roll_mean_deg",
    "launch_roll_max_deg",
    "launch_roll_min_deg",
    "launch_roll_abs_max_deg",
    "launch_pitch_mean_deg",
    "launch_pitch_max_deg",
    "launch_y_end_m",
    "end_x",
    "gears_seq",
    "elapsed_s",
]


def build_all_cases() -> list[dict]:
    cases: list[dict] = []

    # Group L: Launch symmetry & front-right lean (8 runs)
    for preset in ("ideal", "realistic"):
        for cmd_vx in (4.0, 6.0, 9.0, 11.0):
            cases.append({
                "group": "L",
                "case_id": f"L_{preset}_flat_cmd{int(cmd_vx)}",
                "s2r": "off",
                "seed": 0,
                "preset": preset,
                "ground": "flat",
                "cmd_vx": cmd_vx,
                "duration_s": 6.0,
            })

    # Group S: S2R hard & delay_x across 6 grounds (24 runs)
    ground_cmds = [
        ("flat", [(5.0, 101), (9.0, 202)]),
        ("rough", [(4.0, 101), (8.0, 202)]),
        ("ramp15_up", [(4.0, 101), (8.0, 202)]),
        ("ramp25_up", [(3.0, 101), (6.0, 202)]),
        ("soft_ground", [(5.0, 101), (9.0, 202)]),
        ("small_bumps", [(5.0, 101), (9.0, 202)]),
    ]
    for s2r_prof in ("hard", "delay_x"):
        for ground, pairs in ground_cmds:
            for cmd_vx, seed in pairs:
                cases.append({
                    "group": "S",
                    "case_id": f"S_{s2r_prof}_{ground}_cmd{int(cmd_vx)}_s{seed}",
                    "s2r": s2r_prof,
                    "seed": seed,
                    "preset": "organiser",
                    "ground": ground,
                    "cmd_vx": cmd_vx,
                    "duration_s": 10.0,
                })

    return cases


def _summarize(pol_tag: str, item: dict, hook: rm.StressHook, elapsed_s: float) -> dict:
    tr = hook.test_trace
    pt = np.array([r["t"] for r in tr], dtype=np.float64)
    px = np.array([r["x"] for r in tr], dtype=np.float64)
    py = np.array([r["y"] for r in tr], dtype=np.float64)
    pvx = np.array([r["vx"] for r in tr], dtype=np.float64)
    ptilt = np.array([r["tilt_deg"] for r in tr], dtype=np.float64)
    proll = np.array([r["roll_deg"] for r in tr], dtype=np.float64)
    ppitch = np.array([r["pitch_deg"] for r in tr], dtype=np.float64)
    gears = [r["gear"] for r in tr]

    fell = bool(hook.fell)
    fell_at = hook.fell_at_s
    pre_fall = (pt <= fell_at) if fell_at is not None else np.ones_like(pt, dtype=bool)
    if not pre_fall.any():
        pre_fall = np.ones_like(pt, dtype=bool)

    ss = (pt >= 2.5) & pre_fall
    mean_vx_steady = float(np.mean(pvx[ss])) if ss.sum() >= 2 else (float(np.mean(pvx[pre_fall])) if pvx.size else 0.0)
    peak_vx = float(np.max(pvx[pre_fall])) if pvx.size else 0.0

    # Launch window: t in [0.2, 4.0] s (pre-fall)
    lwin = (pt >= 0.2) & (pt <= 4.0) & pre_fall
    if lwin.any():
        l_roll_mean = float(np.mean(proll[lwin]))
        l_roll_max = float(np.max(proll[lwin]))
        l_roll_min = float(np.min(proll[lwin]))
        l_roll_abs = float(np.max(np.abs(proll[lwin])))
        l_pitch_mean = float(np.mean(ppitch[lwin]))
        l_pitch_max = float(np.max(ppitch[lwin]))
        l_idx = int(np.flatnonzero(lwin)[-1])
        lane_y = dt.TRACKS[WORLD_TRACK_MAP[item["ground"]]][1] if item["ground"] in WORLD_TRACK_MAP else 0.0
        l_y_end = float(py[l_idx] - lane_y)
    else:
        l_roll_mean = l_roll_max = l_roll_min = l_roll_abs = l_pitch_mean = l_pitch_max = l_y_end = 0.0

    gears_seq: list[str] = []
    for g, ok in zip(gears, pre_fall):
        if ok and (not gears_seq or gears_seq[-1] != g):
            gears_seq.append(g)

    return {
        "policy": pol_tag,
        "group": item["group"],
        "case_id": item["case_id"],
        "s2r": item["s2r"],
        "seed": str(item["seed"]),
        "preset": item["preset"],
        "ground": item["ground"],
        "cmd_vx": f"{item['cmd_vx']:g}",
        "act_delay_steps": str(hook.action_delay_steps),
        "obs_delay_steps": str(hook.obs_delay_steps),
        "fell": str(fell),
        "fell_at_s": f"{fell_at:.2f}" if fell_at is not None else "",
        "fell_reason": hook.fell_reason,
        "max_tilt_deg": f"{hook.max_tilt_deg:.2f}",
        "pre_fall_max_tilt_deg": f"{float(np.max(ptilt[pre_fall])):.2f}" if ptilt.size else "0.00",
        "pre_fall_self_steps": str(hook.pre_fall_sc_steps),
        "peak_vx": f"{peak_vx:.3f}",
        "mean_vx_steady": f"{mean_vx_steady:.3f}",
        "launch_roll_mean_deg": f"{l_roll_mean:+.2f}",
        "launch_roll_max_deg": f"{l_roll_max:+.2f}",
        "launch_roll_min_deg": f"{l_roll_min:+.2f}",
        "launch_roll_abs_max_deg": f"{l_roll_abs:.2f}",
        "launch_pitch_mean_deg": f"{l_pitch_mean:+.2f}",
        "launch_pitch_max_deg": f"{l_pitch_max:+.2f}",
        "launch_y_end_m": f"{l_y_end:+.3f}",
        "end_x": f"{px[-1]:.2f}" if px.size else "0.00",
        "gears_seq": " | ".join(gears_seq[:12]),
        "elapsed_s": f"{elapsed_s:.2f}",
    }


def _worker_group(task_group: dict) -> list[dict]:
    pol_path = Path(task_group["policy_path"]).resolve()
    dep_path = pol_path.parent / "deploy.yaml"
    pol_tag = task_group["policy_tag"]
    ground = task_group["ground"]
    items = task_group["items"]

    pid_tag = f"g6p{os.getpid()}"
    drv = dcw._load_driver()
    tw = (yaml.safe_load(dep_path.read_text()) or {}).get("twist_command", {}) if dep_path.is_file() else {}
    lo_cmd = np.array([
        float(tw.get("lin_vel_x", [-1.5, 11.0])[0]),
        float(tw.get("lin_vel_y", [-0.5, 0.5])[0]),
        float(tw.get("ang_vel_z", [-0.5, 0.5])[0]),
    ], dtype=np.float32)
    hi_cmd = np.array([
        11.0,
        float(tw.get("lin_vel_y", [-0.5, 0.5])[1]),
        float(tw.get("ang_vel_z", [-0.5, 0.5])[1]),
    ], dtype=np.float32)

    is_world = ground in WORLD_TRACK_MAP
    track_idx = WORLD_TRACK_MAP.get(ground, 0)
    ramp_deg = 0.0
    ramp_dir = 0
    rects: list = []
    cleanup_files: list[Path] = []
    hf_dir: Path | None = None

    try:
        if is_world:
            hf_dir = STRESS_DIR / f"_tmp_g6_hf_{pid_tag}"
            _, rects, scene_xml, hf_files = rm._build_single_track_xml(track_idx, pid_tag, hf_dir)
            scene_path = str(scene_xml)
            cleanup_files = [scene_xml] + hf_files
        elif ground == "ramp15_up":
            ramp_deg, ramp_dir = 15.0, +1
            scene_path = str(sb.resolve_scene("ramp:15", ramp_friction=0.6))
        elif ground == "ramp25_up":
            ramp_deg, ramp_dir = 25.0, +1
            scene_path = str(sb.resolve_scene("ramp:25", ramp_friction=0.6))
        elif ground in ("soft_ground", "small_bumps"):
            custom = accel._prepare_custom_scenes()
            scene_path = str(custom[ground])
            cleanup_files = list(custom.values())
        elif ground == "flat":
            scene_path = str(sb.resolve_scene("flat"))
        else:
            raise ValueError(f"Unknown ground {ground!r}")

        argv = [
            "--model", scene_path,
            "--policy", str(pol_path),
            "--cmd-vel", "0.0", "0.0", "0.0",
            "--duration", "10.0",
            "--cmd-ramp-s", "1.5",
            "--action-delay-steps", "0",
            "--obs-delay-steps", "0",
            "--settle-s", "0.0",
            "--payload-kg", "0.0",
        ]
        if dep_path.is_file():
            argv += ["--deploy-cfg", str(dep_path)]
        if is_world:
            argv += ["--spawn-x", "-1.5", "--spawn-y", str(dt.TRACKS[track_idx][1])]
        if ramp_deg > 0.0:
            argv += ["--spawn-pitch", str(-ramp_dir * math.radians(ramp_deg))]

        drv_args = drv._build_parser().parse_args(argv)
        with contextlib.redirect_stdout(io.StringIO()):
            ctx = drv.build_context(drv_args)

        if ground == "small_bumps":
            _, _, h_norm = accel._make_bumps_heightfield()
            ctx.model.hfield_data[:] = h_norm.ravel()

        # Wrap actuator so CalS2R motor-strength & battery-sag scaling works identically to drive_cal_world.py
        ctx.actuator = dt.ScaledActuatorWrapper(ctx.actuator)

        scene_meta = {
            "token": ground,
            "is_world": is_world,
            "ramp_deg": ramp_deg,
            "spawn_surface_z": 0.0,
            "rects": rects,
        }
        cli_args = dcw._build_cli().parse_args([
            "--policy", str(pol_path),
            "--scene", "world" if is_world else ("flat" if ground == "flat" else ground),
            "--preset", "organiser",
            "--test",
        ])

        hook = rm.StressHook(
            ramp_dir=ramp_dir,
            args=cli_args,
            drv=drv,
            ctx=ctx,
            scene_meta=scene_meta,
            lo_cmd=lo_cmd,
            hi_cmd=hi_cmd,
            pad=dcw.Pad("none"),
            preset_cfg=dict(dcw.PRESETS["organiser"]),
            s2r=dt.CalS2R("off", 0),
            start_track=track_idx,
        )
        ctx.drive_hook = hook
        ctx.contact_probe = None
        ctx.self_probe = None

        results: list[dict] = []
        for item in items:
            preset_cfg = dcw.PRESETS[item["preset"]]
            dur_s = float(item["duration_s"])
            cli_args.preset = item["preset"]
            cli_args.test_s = dur_s
            cli_args.test_steer = is_world
            cli_args.test_noclip = False
            hook.x0 = 0.0
            hook.preset_name = item["preset"]
            hook.base_cmd_ramp_s = float(preset_cfg["cmd_ramp_s"])
            hook.base_action_delay_steps = int(preset_cfg["action_delay_steps"])
            hook.base_obs_delay_steps = 0
            hook.cmd_ramp_s = hook.base_cmd_ramp_s
            hook.action_delay_steps = hook.base_action_delay_steps
            hook.obs_delay_steps = 0
            hook.pending_config = None
            hook._sched_template = []
            hook.cmds_sched = [(0.0, (float(item["cmd_vx"]), 0.0, None if is_world else 0.0))]
            hook.fell_reason = ""
            hook.hold_trace = []
            hook.pre_fall_sc_steps = 0
            hook.pre_fall_sc_max_N = 0.0
            hook.s2r.set_profile(item["s2r"], int(item["seed"]))

            if hasattr(ctx.torch_policy, "reset"):
                ctx.torch_policy.reset()
            with contextlib.redirect_stdout(io.StringIO()):
                hook.reset_for_test_track(track_idx)

            ctx.cmd_ramp_s = hook.cmd_ramp_s
            ctx.action_delay_steps = hook.action_delay_steps
            ctx.obs_delay_steps = hook.obs_delay_steps
            ctx.targets = ctx.default_joint_pos.copy()
            for j in range(drv.NUM_JOINTS):
                if ctx.per_joint_kind[j] == "velocity":
                    ctx.targets[j] = 0.0
            ctx.obs_history = np.zeros(ctx.num_obs_history, dtype=np.float32)
            ctx.history_primed = False
            ctx.last_action = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
            ctx.cmd_vel_target = np.zeros(3, dtype=np.float32)
            ctx.cmd_vel = np.zeros(3, dtype=np.float32)
            ctx.max_steps = int(round(dur_s / ctx.model.opt.timestep))
            ctx._target_delay_q = deque(
                [ctx.targets.copy() for _ in range(ctx.action_delay_steps + 1)],
                maxlen=ctx.action_delay_steps + 1,
            )
            ctx._obs_sensor_delay_q = deque(maxlen=ctx.obs_delay_steps + 1)
            ctx._act_hist = deque([np.zeros(drv.NUM_JOINTS, dtype=np.float32)] * 2, maxlen=2)
            ctx.data.time = 0.0
            ctx.sim_anchor = 0.0
            ctx.last_sim_time = 0.0
            ctx.wall_start = time.perf_counter()

            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                drv._rollout(**vars(ctx))
            elapsed = time.perf_counter() - t0
            results.append(_summarize(pol_tag, item, hook, elapsed))
        return results
    finally:
        for p in cleanup_files:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        if hf_dir is not None and hf_dir.exists():
            try:
                hf_dir.rmdir()
            except OSError:
                pass


def _write_markdown(rows: list[dict], md_path: Path, tag: str) -> None:
    lines = [f"# Gate 6 S2R & Launch-Symmetry Report: `{tag}`", ""]
    grp_l = [r for r in rows if r["group"] == "L"]
    if grp_l:
        mean_abs_r = float(np.mean([float(r["launch_roll_abs_max_deg"]) for r in grp_l]))
        mean_sgn_r = float(np.mean([float(r["launch_roll_mean_deg"]) for r in grp_l]))
        lines.append(f"## Group L: Launch Symmetry ({len(grp_l)} runs: avg |roll|_max={mean_abs_r:.2f} deg, avg signed roll={mean_sgn_r:+.2f} deg)")
        lines.append("")
        lines.append("| Case | Preset | Cmd | Fell | PeakVx | RollMean | RollMin/Max | |Roll|Max | PitchMax | Y@4s | SC(pre) |")
        lines.append("|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in grp_l:
            lines.append(
                f"| {r['case_id']} | {r['preset']} | {r['cmd_vx']} | {'YES' if r['fell']=='True' else 'no'} | "
                f"{r['peak_vx']} | {r['launch_roll_mean_deg']} | {r['launch_roll_min_deg']}/{r['launch_roll_max_deg']} | "
                f"{r['launch_roll_abs_max_deg']} | {r['launch_pitch_max_deg']} | {r['launch_y_end_m']} | {r['pre_fall_self_steps']} |"
            )
        lines.append("")
    for prof in ("hard", "delay_x"):
        sub = [r for r in rows if r["group"] == "S" and r["s2r"] == prof]
        if not sub:
            continue
        falls = sum(1 for r in sub if r["fell"] == "True")
        sc = sum(1 for r in sub if int(r["pre_fall_self_steps"]) > 0)
        avg_v = float(np.mean([float(r["mean_vx_steady"]) for r in sub]))
        lines.append(f"## Group S (`--s2r {prof}`: {len(sub)} runs, falls={falls}, pre_sc={sc}, avg_steady_vx={avg_v:.2f} m/s)")
        lines.append("")
        lines.append("| Case | Ground | Cmd | dAct/dObs | Fell | Fell@s | MaxTilt | PeakVx | SteadyVx | SC(pre) |")
        lines.append("|---|---|---:|:---:|:---:|---:|---:|---:|---:|---:|")
        for r in sub:
            lines.append(
                f"| {r['case_id']} | {r['ground']} | {r['cmd_vx']} | {r['act_delay_steps']}/{r['obs_delay_steps']} | "
                f"{'YES' if r['fell']=='True' else 'no'} | {r['fell_at_s']} | {r['pre_fall_max_tilt_deg']} | "
                f"{r['peak_vx']} | {r['mean_vx_steady']} | {r['pre_fall_self_steps']} |"
            )
        lines.append("")
    md_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 6 S2R (hard & delay_x) + Launch-Symmetry Runner.")
    ap.add_argument("--policy", required=True, help="Path to TorchScript final.pt")
    ap.add_argument("--tag", required=True, help="Output label")
    ap.add_argument("--workers", type=int, default=2, help="Parallel workers (2 local, 32 on box)")
    ap.add_argument("--out-dir", default="sf28/stress/gate6_results", help="Output directory")
    ap.add_argument("--group", choices=("L", "S"), default=None, help="Run only one group")
    ap.add_argument("--smoke", action="store_true", help="Run 2-case smoke test (flat 0->9 launch + delay_x)")
    args = ap.parse_args()

    pol_path = (WORK_DIR / args.policy).resolve() if not Path(args.policy).is_absolute() else Path(args.policy)
    out_dir = (WORK_DIR / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = build_all_cases()
    if args.smoke:
        cases = [
            next(c for c in cases if c["case_id"] == "L_realistic_flat_cmd9"),
            next(c for c in cases if c["case_id"] == "S_delay_x_flat_cmd9_s202"),
        ]
    elif args.group:
        cases = [c for c in cases if c["group"] == args.group]

    sb.resolve_scene("flat")
    sb.resolve_scene("ramp:15", ramp_friction=0.6)
    sb.resolve_scene("ramp:25", ramp_friction=0.6)

    groups_map: dict[str, list[dict]] = {}
    for c in cases:
        groups_map.setdefault(c["ground"], []).append(c)

    workers = max(1, int(args.workers))
    task_groups: list[dict] = []
    for g, items in groups_map.items():
        chunk = 2 if (workers >= 8 and len(items) > 2) else len(items)
        for i in range(0, len(items), chunk):
            task_groups.append({
                "policy_path": str(pol_path),
                "policy_tag": args.tag,
                "ground": g,
                "items": items[i : i + chunk],
            })

    t0 = time.perf_counter()
    rows: list[dict] = []
    if workers == 1 or len(task_groups) == 1:
        for tg in task_groups:
            rows.extend(_worker_group(tg))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(task_groups))) as ex:
            for res in ex.map(_worker_group, task_groups):
                rows.extend(res)

    order = {c["case_id"]: idx for idx, c in enumerate(cases)}
    rows.sort(key=lambda r: order.get(r["case_id"], 9999))

    suffix = "_smoke" if args.smoke else (f"_{args.group}" if args.group else "")
    csv_path = out_dir / f"gate6_{args.tag}{suffix}.csv"
    md_path = out_dir / f"gate6_{args.tag}{suffix}.md"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    _write_markdown(rows, md_path, f"{args.tag}{suffix}")

    falls = sum(1 for r in rows if r["fell"] == "True")
    sc = sum(1 for r in rows if int(r["pre_fall_self_steps"]) > 0)
    print(f"[gate6] tag={args.tag}{suffix} n={len(rows)} falls={falls} pre_sc={sc} wall={time.perf_counter()-t0:.1f}s -> {csv_path}")


if __name__ == "__main__":
    main()

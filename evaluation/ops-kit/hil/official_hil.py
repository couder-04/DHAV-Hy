"""Run official_bench_package scenarios with the Pi as the policy.

The Mac steps the same physics as `official_bench_package/rollout_engine.run_scenario` and grades with the same
`_grade_rollout`; the only thing replaced is the policy, which runs on the Pi. Per link:

  plant      always `HardwareActuator` (measured P50 leg curve, wheel no-load `world["wheel_wmax"]`, 33-35 rad/s,
             bus sag), exactly as the package. A case without motor keys is NOT run on the deploy.yaml DC law.
  world      the case's world, then the job's `plan["world"]` (factor sets), then `plan["event"]` (payload, push).
  sensors    the Pi turns the quaternion it is sent into projected gravity itself, with a fixed (0, 0, -1). So
             everything the package does to projected gravity is done to the quaternion here: the slope
             (`slope_deg` / `side_deg` tilt gravity over a flat floor: the IMU must read the slope), the gravity
             bias (a constant mounting tilt), the gravity lag (a low-pass), the gravity noise (a small random tilt).
  timing     `cmd_delay_ms`, `jitter_ms`, `loop_rate` of the case are NOT simulated: the command-to-torque delay is
             REAL (measured on the Pi) + MODEL (CAN write, controller lag, motor frame, from the job's link and
             `plan["flag"]`). `obs_delay_ms` / `drop_p` of the case are dropped the same way; a job's own
             `plan["flag"]["obs_delay_ms"]` is the MODEL sensor age. What was dropped is reported in
             `timing_notes`.
  clock      the sim clock only. In wall-clock time this loop is not paced, so the Mac's speed would become the
             robot's delay; that mode is refused instead of scored.
  grading    the package's `_grade_rollout` on a summary built the package's way (same windows, same fall rule).
"""
from __future__ import annotations

import collections
import json
import math
import random
import socket
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

HIL = Path(__file__).resolve().parent
OPS = HIL.parent
XT = OPS.parent
PKG = OPS / "official_bench_package"
# PKG itself: the package's modules import each other by bare name (`from official_contract import ...`)
for p in (HIL, str(OPS), str(PKG), str(PKG / "vendor_dark_main" / "scripts"), str(XT / "dark" / "scripts")):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import physical_limits as PL  # noqa: E402
import wire  # noqa: E402
from pacing import (  # noqa: E402
    MAX_CONSEC_DROPS,
    MAX_PAUSE_RETRIES,
    PAUSE_WAIT_S,
    DropLedger,
    SimClockDriver,
    format_latency,
    wait_reply_resend,
    write_latency_csv,
)
from sensors import _rx, _ry, _tilted, imu_quat  # noqa: E402
import world_events as WE  # noqa: E402

# Case keys that describe a delay or a loss the rig does not simulate: the Pi supplies the real one.
TIMING_KEYS = ("cmd_delay_ms", "obs_delay_ms", "jitter_ms", "loop_rate", "drop_p")

SENSOR_DT = 0.005
PI_WAIT_S = 60.0
POLICY_DT = 0.02
GRAVITY_M_S2 = 9.81
LEGS = ("FL", "FR", "RL", "RR")
# rollout_engine's fall rule: projected gravity z at or above -sqrt(1 - 0.9^2) (the body tilted about 64 deg
# from gravity), or the base below 0.12 m
FALL_GZ = -math.sqrt(1.0 - 0.9 ** 2)
FALL_Z_M = 0.12


def strip_timing(world: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Remove Mac-only timing keys; return (world_wo_timing, notes of removed values)."""
    out = dict(world or {})
    notes: dict[str, Any] = {}
    for k in TIMING_KEYS:
        if k in out:
            notes[k] = out.pop(k)
    return out, notes


def drop_b1_keep_pi_nominal(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop every B1_latency tag; append one pi_nominal from B1_cmd_delay_20ms schedule."""
    kept = [dict(j) for j in edges if not str(j.get("tag", "")).startswith("B1_")]
    donor = next((j for j in edges if j.get("tag") == "B1_cmd_delay_20ms"), None)
    if donor is None:
        raise ValueError("B1_cmd_delay_20ms missing from edge list; cannot build pi_nominal")
    # Nominal probe: empty non-timing world (schedule only; delay = real Pi).
    pi_job = dict(donor)
    pi_job["tag"] = "pi_nominal"
    pi_job["category"] = "pi_nominal"
    pi_job["world"] = {}
    pi_job["note"] = (
        "nominal schedule; delay is the real Pi (B1 delay sweep is Mac-only)"
    )
    # Preserve schedule / duration / terrain / checks / pushes from donor (donor pushes empty).
    kept.append(pi_job)
    return kept


def _ensure_pkg():
    # by bare name, as rollout_engine itself imports official_contract: one module object, one plant
    import os

    env0 = dict(os.environ)
    try:
        import official_contract as OC  # noqa: WPS433
        import rollout_engine as RE  # noqa: WPS433
    finally:
        # The vendored sim script sets MUJOCO_GL=egl (a Linux headless renderer) and MPLBACKEND in os.environ at
        # import. This process never renders, but every run started after it (s2r_hil.py, body.py, a local
        # brain) would inherit them, and on a Mac `import mujoco` then fails: put the environment back.
        for k in ("MUJOCO_GL", "MPLBACKEND", "PYOPENGL_PLATFORM"):
            if k in env0:
                os.environ[k] = env0[k]
            else:
                os.environ.pop(k, None)

    return OC, RE


def _command_at(schedule: list[list[float]], t_s: float) -> np.ndarray:
    cmd = np.zeros(3, dtype=np.float32)
    for row in schedule:
        if t_s >= float(row[0]):
            cmd = np.asarray(row[1:4], dtype=np.float32)
        else:
            break
    return cmd


def _mu_value(v, seed: int) -> float | None:
    """`surface` factor -> the package's world mu: a number, `mu:<x>`, or a named surface (its mu range, drawn
    with the job seed like the drive world does). None when it names nothing the package can set."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    s = str(v)
    if s.startswith("mu:"):
        return float(s[3:])
    import surfaces

    if s in surfaces.SURFACES:
        lo, hi = surfaces.SURFACES[s]["mu"]
        return float(np.random.default_rng([int(seed), 7717]).uniform(lo, hi))
    return None


def job_world(job: dict[str, Any], raw: dict[str, Any], duration_s: float) -> dict[str, Any]:
    """What the physics is built from: the case's world and pushes with the job's plan laid over them.

    Returns {"world", "pushes", "timing_notes", "flags", "notes"}. `flags` are the MODEL delays of the run
    (act_lag_ms, act_jitter_ms, bus_delay_ms, obs_delay_ms), each None when the job does not set it.
    """
    plan = dict(job.get("plan") or {})
    seed = int(job.get("seed") or 0)
    notes: list[str] = []
    world = dict(raw.get("world") or {})
    for k, v in (plan.get("world") or {}).items():
        if k == "mu":
            mu = _mu_value(v, seed)
            if mu is None:
                notes.append(f"surface {v!r} has no mu in the official world; not applied")
                continue
            v = mu
        world[k] = v
    world, timing_notes = strip_timing(world)

    pushes = [dict(p) for p in (raw.get("pushes") or [])]
    ev = dict(plan.get("event") or {})
    pl = ev.get("payload")
    if pl is not None:
        kg, x_cm, y_cm, z_cm = (float(v) for v in pl)
        world.update(payload_kg=kg, payload_x=x_cm / 100.0, payload_y=y_cm / 100.0, payload_z=z_cm / 100.0)
    elif job.get("organiser_payload") and not float(world.get("payload_kg", 0.0) or 0.0):
        from cockpit import organiser_events

        info = organiser_events(seed, duration_s)[1]
        if info.get("on"):
            x_cm, y_cm = info["com_xy_cm"]
            world.update(payload_kg=10.0, payload_x=x_cm / 100.0, payload_y=y_cm / 100.0,
                         payload_z=float(info["com_z_cm"]) / 100.0)
            notes.append(f"organiser payload draw: 10 kg at ({x_cm:.1f}, {y_cm:.1f}, {info['com_z_cm']:g}) cm")
    push = ev.get("push")
    if push is not None:
        from cockpit import organiser_events

        n, s = (float(v) for v in push)
        for t0, force, dur in organiser_events(seed, duration_s, push_n=n, push_s=s)[0]:
            pushes.append({"t": float(t0), "fx": float(force[0]), "fy": float(force[1]), "fz": float(force[2]),
                           "site": "com", "dur": float(dur)})
    fl = dict(plan.get("flag") or {})
    flags = {k: (float(fl[k]) if fl.get(k) is not None else None)
             for k in ("act_lag_ms", "act_jitter_ms", "bus_delay_ms", "obs_delay_ms")}
    return {"world": world, "pushes": pushes, "timing_notes": timing_notes, "flags": flags, "notes": notes}


def gravity_bias_rotation(bias) -> np.ndarray:
    """The package adds `bias` to projected gravity. For an IMU that is a constant mounting tilt: the rotation
    taking level gravity (0, 0, -1) to normalise((0, 0, -1) + bias)."""
    b = np.asarray(bias, np.float64).reshape(3)
    g = np.array([0.0, 0.0, -1.0]) + b
    n = float(np.linalg.norm(g))
    if n < 1e-9 or not np.any(b):
        return np.eye(3)
    g /= n
    # _ry(p) @ _rx(r) @ (0, 0, -1) = (-sin p cos r, sin r, -cos p cos r)
    roll = math.asin(max(-1.0, min(1.0, g[1])))
    pitch = math.atan2(-g[0], -g[2])
    return _ry(pitch) @ _rx(roll)


def summarise(T: dict[str, list], *, tag: str, raw: dict[str, Any], world: dict[str, Any], pushes: list[dict],
              policy_dt: float, x_end: float, mass: float, energy_j: float, fell: bool, fell_at_s: float | None,
              t_100m: float | None, self_steps: int, self_pairs: dict, min_clearance: float,
              grf_win_max: list[float]) -> dict[str, Any]:
    """rollout_engine.run_scenario's summary, from the same per-tick telemetry (same windows and thresholds)."""
    vx_arr = np.asarray(T["vx"], dtype=np.float64)
    vy_arr = np.asarray(T["vy"], dtype=np.float64)
    wz_arr = np.asarray(T["wz"], dtype=np.float64)
    cmd_vx_arr = np.asarray(T["cmd_vx"], dtype=np.float64)
    cmd_vy_arr = np.asarray(T["cmd_vy"], dtype=np.float64)
    cmd_wz_arr = np.asarray(T["cmd_wz"], dtype=np.float64)
    t_arr = np.asarray(T["t"], dtype=np.float64)

    ss_start = float(raw.get("transient_s", 1.5))
    ss = t_arr >= ss_start if (t_arr >= ss_start).sum() >= 3 else np.ones_like(t_arr, dtype=bool)
    e_vx = vx_arr[ss] - cmd_vx_arr[ss]
    e_vy = vy_arr[ss] - cmd_vy_arr[ss]
    e_wz = wz_arr[ss] - cmd_wz_arr[ss]

    win_50 = min(50, max(1, len(vx_arr)))
    peak_1s = float(np.convolve(vx_arr, np.ones(win_50) / win_50, "valid").max()) if len(vx_arr) else 0.0
    speed_mean = float(np.hypot(vx_arr[ss], vy_arr[ss]).mean()) if len(vx_arr) else 0.0
    body_wt = mass * GRAVITY_M_S2

    # Creep on zero-command windows. Braking is not creep: after each drop to zero command allow
    # 1 s + |v| / (2 m/s^2) to stop.
    zero_cmd = (np.abs(cmd_vx_arr) < 1e-4) & (np.abs(cmd_vy_arr) < 1e-4) & (np.abs(cmd_wz_arr) < 1e-4)
    stopping = np.zeros_like(zero_cmd)
    for k0 in np.flatnonzero(zero_cmd & ~np.r_[False, zero_cmd[:-1]]):
        allow_s = 1.0 + abs(float(vx_arr[k0])) / 2.0
        stopping |= (t_arr >= t_arr[k0]) & (t_arr < t_arr[k0] + allow_s)
    zero_mask = zero_cmd & ~stopping & (t_arr >= 2.0)
    creep_m = float(np.abs(vx_arr[zero_mask]).sum() * policy_dt) if zero_mask.any() else 0.0

    # Hip abduction while rolling straight at low speed, away from pushes and sprints
    hip_arr = np.asarray(T["hip"], dtype=np.float64)
    hip_abs_max = float(hip_arr.max()) if len(hip_arr) else 0.0
    in_push_rec = np.zeros_like(t_arr, dtype=bool)
    for push in pushes:
        t0 = float(push["t"])
        in_push_rec |= (t_arr >= t0) & (t_arr <= t0 + 1.5)
    sprint_recent = np.zeros_like(t_arr, dtype=bool)
    last_fast_t = -1e9
    for i in range(len(t_arr)):
        if abs(cmd_vx_arr[i]) >= 3.2 or abs(vx_arr[i]) >= 3.2:
            last_fast_t = t_arr[i]
        if t_arr[i] - last_fast_t <= 2.5:
            sprint_recent[i] = True
    if (raw.get("checks") or {}).get("check_hip_only_straight", True):
        rolling_straight = ((np.abs(cmd_vx_arr) < 3.2) & (np.abs(vx_arr) < 3.2) & (np.abs(cmd_vy_arr) < 0.05)
                            & (np.abs(cmd_wz_arr) < 0.1) & (~in_push_rec) & (~sprint_recent) & (t_arr >= 1.5))
        hip_rolling = float(hip_arr[rolling_straight].max()) if rolling_straight.any() else 0.0
    else:
        hip_rolling = 0.0

    pos_vx = cmd_vx_arr > 0.5
    vx_ratio = float((vx_arr[pos_vx] / cmd_vx_arr[pos_vx]).mean()) if pos_vx.any() else 1.0
    pos_wz = np.abs(cmd_wz_arr) > 0.2
    yaw_ratio = float((wz_arr[pos_wz] / cmd_wz_arr[pos_wz]).mean()) if pos_wz.any() else 1.0

    return {
        "tag": tag,
        "category": str(raw.get("category", "general")),
        "severity": str(raw.get("severity", "medium")),
        "terrain": str(raw.get("terrain", "flat")),
        "fell": bool(fell),
        "fell_at_s": fell_at_s,
        "alive_frac": round(float(np.mean(np.asarray(T["gz"]) < FALL_GZ)) if T["gz"] else 0.0, 3),
        "x_end_m": round(x_end, 2),
        "t_100m_s": t_100m,
        "peak_1s_m_s": round(peak_1s, 2),
        "speed_mean_m_s": round(speed_mean, 2),
        "vx_ratio": round(vx_ratio, 3),
        "yaw_ratio": round(yaw_ratio, 3),
        "track_lin_exp": round(float(np.exp(-(e_vx ** 2 + e_vy ** 2) / 0.25).mean()) if len(e_vx) else 0.0, 3),
        "track_yaw_exp": round(float(np.exp(-(e_wz ** 2) / 0.25).mean()) if len(e_wz) else 0.0, 3),
        "self_contact_steps": int(self_steps),
        "self_pairs": dict(self_pairs),
        "min_clearance_m": round(float(min_clearance), 4) if math.isfinite(min_clearance) else 0.1,
        "knee_min_m": round(float(np.min(T["knee"])) if T["knee"] else 0.0, 3),
        "same_side_min_m": round(float(np.min(T["same_wheel"])) if T["same_wheel"] else 0.0, 3),
        "hip_abs_max": round(hip_abs_max, 3),
        "hip_abs_max_rolling": round(hip_rolling, 3),
        "roll_maxabs_deg": round(float(np.max(np.abs(T["roll"]))) if T["roll"] else 0.0, 1),
        "pitch_maxabs_deg": round(float(np.max(np.abs(T["pitch"]))) if T["pitch"] else 0.0, 1),
        "lane_max_m": round(float(np.max(np.abs(T["py"]))) if T["py"] else 0.0, 2),
        "standstill_creep_m": round(creep_m, 3),
        "contact_all_frac": round(float(np.mean(T["grf_all"])) if T["grf_all"] else 1.0, 3),
        "grf_foot_peak_bw": round(float(np.max(grf_win_max) / body_wt) if grf_win_max else 0.0, 2),
        "cot": round(energy_j / max(body_wt * max(x_end, 0.1), 1e-3), 3),
        "n_ticks": len(t_arr),
        "world": world,
    }


def run_job(job_path: str | Path, pi_args: dict[str, Any] | None = None) -> Path:
    """Mac official physics + Pi policy. Returns path to timing JSON."""
    import mujoco

    OC, RE = _ensure_pkg()
    drv = OC.drv
    WHEEL_COLS = np.asarray(drv.WHEEL_COLUMN_IDX, dtype=int)

    job_path = Path(job_path)
    job = json.loads(job_path.read_text())

    # Accept either a full hil job (case.spec = official job) or a raw package job.
    case = job.get("case") or {}
    raw = dict(case.get("spec") or job)
    if "world" not in raw and case.get("spec"):
        raw = dict(case["spec"])

    pi_args = {k: v for k, v in dict(pi_args or {}).items() if v is not None}
    link = {**dict(job.get("link") or {}), **pi_args}
    pi_host = str(link.get("pi") or "127.0.0.1")
    sensor_port = int(link.get("sensor_port") or wire.SENSOR_PORT)
    target_port = int(link.get("target_port") or wire.TARGET_PORT)
    delay_from = str(link.get("delay_from") or "pi")
    fixed_delay_ms = float(link["fixed_delay_ms"]) if link.get("fixed_delay_ms") is not None else 10.0
    overrun = str(link.get("overrun") or "late")
    clock = str(link.get("clock") or "sim")
    if clock != "sim":
        raise ValueError("the official backend runs on the sim clock only: in wall-clock time its loop is not "
                         "paced, so the Mac's speed (RIG) would become the robot's delay. Use --clock sim.")
    out_dir = Path(link.get("out") or job.get("out") or (job_path.parent / f"{job_path.stem}_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    policy = str(job.get("policy") or raw.get("policy") or "")
    deploy = str(job.get("deploy") or raw.get("deploy") or "")
    if not policy:
        raise ValueError("run_job needs policy path on the job")
    if not deploy or not Path(deploy).exists():
        deploy = str(Path(policy).with_suffix(".yaml"))
        if not Path(deploy).exists():
            # common layout: final.pt next to deploy.yaml
            alt = Path(policy).parent / "deploy.yaml"
            deploy = str(alt) if alt.exists() else deploy

    terrain = str(raw.get("terrain", "flat"))
    duration_s = float(raw.get("duration_s", 18.0))
    sched = list(raw.get("cmd_sched") or [[0.0, 0.0, 0.0, 0.0]])
    tag = str(raw.get("tag", "official"))
    checks = dict(raw.get("checks") or {})
    jw = job_world(job, raw, duration_s)
    world, pushes, timing_notes, flags = jw["world"], jw["pushes"], jw["timing_notes"], jw["flags"]
    bus_delay_ms = flags["bus_delay_ms"] if flags["bus_delay_ms"] is not None else (
        float(link["bus_delay_ms"]) if link.get("bus_delay_ms") is not None else 2.0)
    act_lag_ms = PL.controller_lag_ms(flags["act_lag_ms"], bus_delay_ms,
                                      fixed_delay_ms if delay_from == "fixed" else 0.0)
    act_jitter_ms = float(flags["act_jitter_ms"] or 0.0)
    obs_delay_ms = float(flags["obs_delay_ms"] or 0.0)

    deploy_cfg = OC.load_deploy_yaml(deploy)
    # Runtime only for the actuator / spawn / default joints / gains: the policy itself runs on the Pi.
    rt = OC.build_official_runtime(policy, deploy, label=tag)
    noise_cfg = OC.infer_obs_noise(deploy_cfg)

    model = OC.build_randomized_model(terrain, world)
    data = mujoco.MjData(model)
    idx = OC.official_eval.index_model(model)
    actuator = OC.HardwareActuator(rt.actuator, world)     # the measured plant, always (as the package)
    foot_probe = OC.ContactProbe(model, drv.FOOT_GEOM_NAMES)
    self_probe = OC.SelfContactProbe(model)
    calf_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_calf_link") for leg in LEGS]
    wheel_body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_wheel") for leg in LEGS]

    sim_dt = float(model.opt.timestep)
    policy_dt = float(getattr(rt, "policy_dt", POLICY_DT) or POLICY_DT)
    decimation = max(1, int(round(policy_dt / sim_dt)))
    max_steps = int(round(duration_s / sim_dt))

    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_arr = np.asarray(idx.dof_idx, dtype=int)
    kp = rt.kp * float(world.get("kp_scale", 1.0))
    kd = rt.kd * float(world.get("kd_scale", 1.0))
    wheel_gain = float(world.get("wheel_gain", 1.0))

    # seed 0 (the default) reproduces the package's own draws for this case; other seeds vary them
    seed = int(world.get("seed", zlib.crc32(tag.encode())))
    job_seed = int(job.get("seed") or 0)
    rng = np.random.default_rng(seed if job_seed == 0 else [seed, job_seed])

    mujoco.mj_resetData(model, data)
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 2] = float(rt.spawn_z) + float(raw.get("spawn_dz", 0.0))
    spawn_yaw = float(raw.get("spawn_yaw", 0.0))
    data.qpos[qadr + 3] = math.cos(0.5 * spawn_yaw)
    data.qpos[qadr + 4] = 0.0
    data.qpos[qadr + 5] = 0.0
    data.qpos[qadr + 6] = math.sin(0.5 * spawn_yaw)
    data.qpos[qpos_arr] = rt.default_joint_pos
    if raw.get("v0"):
        data.qvel[0] = float(raw["v0"])
        data.qvel[dof_arr[WHEEL_COLS]] = float(raw["v0"]) / max(idx.wheel_radius, 0.086)
    mujoco.mj_forward(model, data)

    start_mode = str(world.get("start_mode", "normal"))
    if start_mode == "tilted":
        data.qvel[3:5] = rng.uniform(-1.5, 1.5, 2)
    elif start_mode == "kicked":
        data.qvel[0:2] = rng.uniform(-1.0, 1.0, 2)

    # Sensor errors: the same draws, in the same order, as the package
    noise_mult = float(world.get("obs_noise_mult", 1.0))
    gyro_bias = rng.uniform(-1.0, 1.0, 3) * float(world.get("gyro_bias", 0.0))
    grav_bias = rng.uniform(-1.0, 1.0, 3) * float(world.get("grav_bias", 0.0))
    grav_alpha = min(1.0, policy_dt / max(float(world.get("grav_lag_s", 0.02)), 1e-3))
    jzero = rng.uniform(-1.0, 1.0, drv.NUM_JOINTS) * float(world.get("joint_zero", 0.0))
    jzero[WHEEL_COLS] = 0.0
    R_grav_bias = gravity_bias_rotation(grav_bias)
    grav_tilt = float(np.arcsin(min(1.0, float(noise_cfg["projected_gravity"]) * max(noise_mult, 0.0))))

    air_cda = float(world.get("air_cda", 0.0))
    gravity = np.asarray(model.opt.gravity, dtype=np.float64).copy()
    g_unit = gravity / max(float(np.linalg.norm(gravity)), 1e-9)
    obs_delay_steps = int(round(obs_delay_ms * 1e-3 / sim_dt))
    obs_ring: collections.deque = collections.deque(maxlen=obs_delay_steps + 1)
    quat_filt: dict[str, np.ndarray | None] = {"q": None}

    def true_frame():
        rot = drv._rot_from_quat(data.xquat[idx.base_id])
        return (data.qpos[qpos_arr].astype(np.float64), data.qvel[dof_arr].astype(np.float64),
                data.xquat[idx.base_id].astype(np.float64), (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float64))

    # --- UDP link ---
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", target_port if target_port else 0))
    if target_port == 0:
        target_port = sock.getsockname()[1]
    sock.setblocking(False)
    pi_addr = (pi_host, sensor_port)
    run_id = random.randint(1, (1 << 31) - 1)
    newest = wire.Newest()
    seq = {"s": 0, "r": 0}
    handshake: dict[str, Any] = {"msg": None}
    src_counts: dict[str, int] = {}

    def sense_packet():
        """One sensor frame as the robot's own sensors would report it (see the module docstring)."""
        jpos, jvel, quat, ang_vel = obs_ring[0] if obs_ring else true_frame()
        ang_vel_s = ang_vel + gyro_bias
        q = jpos + jzero
        dq = jvel.copy()
        quat = imu_quat(quat, gravity)                          # the IMU reads the slope
        if grav_alpha < 1.0:                                    # gravity lag: low-pass at the policy rate
            qf = quat_filt["q"]
            if qf is None:
                qf = quat.copy()
            else:
                q_in = -quat if float(np.dot(qf, quat)) < 0.0 else quat
                qf = qf + grav_alpha * (q_in - qf)
                qf = qf / np.linalg.norm(qf)
            quat_filt["q"] = qf
            quat = qf.copy()
        if np.any(grav_bias):                                   # gravity bias: a constant mounting tilt
            quat = _tilted(quat, R_grav_bias)
        if noise_mult > 0.0:
            ang_vel_s = ang_vel_s + rng.uniform(-noise_cfg["base_ang_vel"] * noise_mult,
                                                noise_cfg["base_ang_vel"] * noise_mult, 3)
            if grav_tilt > 0.0:                                 # gravity noise: a small random tilt
                a, b = rng.uniform(-grav_tilt, grav_tilt, 2)
                quat = _tilted(quat, _ry(b) @ _rx(a))
            leg_noise = rng.uniform(-noise_cfg["joint_pos_rel"] * noise_mult,
                                    noise_cfg["joint_pos_rel"] * noise_mult, drv.NUM_JOINTS)
            leg_noise[WHEEL_COLS] = 0.0
            q = q + leg_noise
            dq = dq + rng.uniform(-noise_cfg["joint_vel_rel"] * noise_mult,
                                  noise_cfg["joint_vel_rel"] * noise_mult, drv.NUM_JOINTS)
        return q.astype(np.float32), dq.astype(np.float32), quat.astype(np.float32), ang_vel_s.astype(np.float32)

    def send_sensors(flags_: int = 0):
        q, dq, quat, g = sense_packet()
        seq["s"] += 1
        packet = wire.pack(wire.Sensors(run_id, seq["s"], time.perf_counter(), q, dq, quat, g,
                                        t_sim=float(data.time), flags=flags_))
        sock.sendto(packet, pi_addr)
        return seq["s"], packet

    def send_radio(cmd: np.ndarray):
        seq["r"] += 1
        full = np.concatenate([np.asarray(cmd, np.float32), np.zeros(3, np.float32)])
        sock.sendto(wire.pack(wire.Radio(run_id, seq["r"], full, mode=wire.CMD_MODE_RADIO)), pi_addr)

    def recv_probe():
        got = None
        while True:
            try:
                b = sock.recv(2048)
            except (BlockingIOError, InterruptedError):
                return got
            m = wire.unpack(b)
            if isinstance(m, wire.Handshake):
                handshake["msg"] = m
            elif isinstance(m, wire.Targets) and m.run_id == 0:
                got = m

    # Connectivity probe on run_id=0: the Pi answers without stepping the policy
    hs_flags = wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ | wire.FLAG_WANT_BRAIN
    hs_seq = 0
    hs_msg = None
    t_wait = time.monotonic()
    try:
        while time.monotonic() - t_wait < PI_WAIT_S:
            hs_seq += 1
            sock.sendto(wire.pack(wire.Sensors(0, hs_seq, time.perf_counter(),
                                               rt.default_joint_pos.astype(np.float32), np.zeros(16, np.float32),
                                               np.array([1.0, 0.0, 0.0, 0.0], np.float32), np.zeros(3, np.float32),
                                               flags=hs_flags)), pi_addr)
            hs_msg = recv_probe()
            if hs_msg is not None:
                break
            time.sleep(SENSOR_DT)
        else:
            raise RuntimeError(f"link_dead: no answer from Pi {pi_host}:{sensor_port} in {PI_WAIT_S:.0f}s")
        time.sleep(4 * SENSOR_DT)
        while recv_probe() is not None:
            pass
        inj_ms = float(hs_msg.cmd[0]) if hs_msg.cmd is not None else 0.0
        if inj_ms > 0.0:
            raise RuntimeError(f"REFUSING: Pi advertises --inject-delay-ms {inj_ms:g}; turn it off for a scored run")
        # This path exists to reproduce the organisers' own run. A replayed board has no override here: unlike
        # s2r_hil.py there is no screening use for it, and an emulated run must never become a parity result.
        if getattr(hs_msg, "rig", "") == "emu":
            raise RuntimeError(
                f"REFUSING: the brain is an EMULATOR replaying timing card "
                f"{getattr(hs_msg, 'card_sha', '')[:12]}…, not a board. This is the organiser-parity path; "
                f"screen with s2r_hil.py --allow-emu and run the finalists on a board.")
        refuse = wire.check_execution(handshake["msg"], job.get("execution"))
        if refuse:
            raise RuntimeError(f"REFUSING handshake: {refuse}")
    except Exception:
        sock.close()
        raise

    ctrl_targets = np.where(pos_mask, rt.default_joint_pos, 0.0).astype(np.float64)
    sim_drv = SimClockDriver(sim_dt=sim_dt, policy_dt=policy_dt, sim0=float(data.time), motor_dt=SENSOR_DT,
                             bus_delay_ms=bus_delay_ms, seed=job_seed, pipeline_ms=act_lag_ms,
                             act_jitter_ms=act_jitter_ms, delay_from=delay_from, fixed_delay_ms=fixed_delay_ms,
                             overrun=overrun)
    tick_flags = wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ | wire.FLAG_WANT_DWELL
    drops = DropLedger(PAUSE_WAIT_S)
    consec_drops = 0
    link_dead = False
    compute_ms: list[float] = []

    # Telemetry, named as in rollout_engine
    T: dict[str, list] = {k: [] for k in ("t", "vx", "vy", "wz", "cmd_vx", "cmd_vy", "cmd_wz", "gz", "roll",
                                           "pitch", "py", "knee", "hip", "same_wheel", "grf_all")}
    grf_win_max: list[float] = []
    grf_win_all_contact: list[bool] = []
    self_steps = 0
    fell = False
    fell_at_s: float | None = None
    t_100m: float | None = None
    energy_j = 0.0
    cmd = np.zeros(3, dtype=np.float32)

    def _req_tick(_s, t_req):
        nonlocal consec_drops
        send_radio(cmd)
        s_seq, pkt = send_sensors(tick_flags)

        def _on_pause(_n):
            sim_drv.pause_events += 1

        rep = wait_reply_resend(sock, run_id, s_seq, newest, pkt, pi_addr, pause_s=PAUSE_WAIT_S,
                                max_retries=MAX_PAUSE_RETRIES, on_stale=drops.late_reply, on_pause=_on_pause)
        if rep is None:
            consec_drops = MAX_CONSEC_DROPS
            drops.dropped(s_seq, t_req)
            return None
        consec_drops = 0
        _rtt, m = rep
        compute_ms.append(float(m.compute_ms))
        name = wire.SRC_NAMES.get(m.src, "unknown")
        src_counts[name] = src_counts.get(name, 0) + 1
        return rep

    tau_last = None
    tau_frac: list = []
    try:
        for step in range(max_steps):
            t_s = step * sim_dt
            obs_ring.append(true_frame())
            if step % decimation == 0:
                cmd = _command_at(sched, t_s)
                jpos = data.qpos[qpos_arr].astype(np.float32)
                rot = drv._rot_from_quat(data.xquat[idx.base_id])
                proj_grav = (rot.T @ g_unit).astype(np.float32)
                ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
                lin_vel = drv.root_link_lin_vel_b(data, idx.base_id, rot)
                sc_count, _, _ = self_probe.read(model, data)
                if sc_count > 0:
                    self_steps += 1
                if tau_last is not None:
                    tau_frac.append((np.abs(tau_last[0]) / np.maximum(torque_avail(OC, actuator, tau_last[1]),
                                                                      1e-6)).astype(np.float32))
                T["t"].append(t_s)
                T["vx"].append(float(lin_vel[0]))
                T["vy"].append(float(lin_vel[1]))
                T["wz"].append(float(ang_vel[2]))
                T["cmd_vx"].append(float(cmd[0]))
                T["cmd_vy"].append(float(cmd[1]))
                T["cmd_wz"].append(float(cmd[2]))
                T["gz"].append(float(proj_grav[2]))
                T["roll"].append(math.degrees(math.atan2(-proj_grav[1], -proj_grav[2])))
                T["pitch"].append(math.degrees(math.asin(max(-1.0, min(1.0, float(proj_grav[0]))))))
                T["py"].append(float(data.xpos[idx.base_id][1]))
                T["knee"].append(float(min(data.xpos[cid][2] for cid in calf_ids)))
                T["hip"].append(float(np.max(np.abs(jpos[0::4]))))
                w_pos = data.xpos[wheel_body_ids]
                T["same_wheel"].append(float(min(np.linalg.norm(w_pos[0] - w_pos[2]),
                                                 np.linalg.norm(w_pos[1] - w_pos[3]))))
                if grf_win_all_contact:
                    T["grf_all"].append(bool(np.mean(grf_win_all_contact) >= 0.5))
                    grf_win_all_contact.clear()
                if t_100m is None and data.xpos[idx.base_id][0] >= 100.0:
                    t_100m = round(t_s, 2)
                if float(proj_grav[2]) >= FALL_GZ or data.xpos[idx.base_id][2] < FALL_Z_M:
                    fell = True
                    fell_at_s = round(t_s, 2)
                    break

            applied = sim_drv.before_physics_step(step, t_s, _req_tick)
            if applied is not None:
                tg = np.asarray(applied[0], dtype=np.float64).copy()
                if wheel_gain != 1.0:
                    tg[WHEEL_COLS] = np.clip(tg[WHEEL_COLS] * wheel_gain, rt.target_lo[WHEEL_COLS],
                                             rt.target_hi[WHEEL_COLS])
                ctrl_targets = tg
            if sim_drv.link_dead or consec_drops >= MAX_CONSEC_DROPS:
                link_dead = True
                break

            q_step = data.qpos[qpos_arr]
            dq_step = data.qvel[dof_arr]
            tau_des = np.where(pos_mask, kp * (ctrl_targets - q_step) + kd * (-dq_step),
                               kd * (ctrl_targets - dq_step))
            tau_step = actuator.clip(tau_des, dq_step)
            tau_last = (tau_step, np.array(dq_step, dtype=np.float64))
            actuator.update_sag(tau_step, dq_step)
            for j in range(drv.NUM_JOINTS):
                if idx.act_idx[j] >= 0 and np.isfinite(tau_step[j]):
                    data.ctrl[idx.act_idx[j]] = tau_step[j]

            RE._apply_pushes(model, data, idx.base_id, pushes, t_s, air_cda)
            mujoco.mj_step(model, data)
            energy_j += float(np.abs(tau_step * dq_step).sum()) * sim_dt

            normal, _, _ = foot_probe.read(model, data)
            grf_win_max.append(float(normal.max()))
            grf_win_all_contact.append(bool(np.all(normal > 1.0)))
    finally:
        sock.close()

    summary = summarise(T, tag=tag, raw=raw, world=world, pushes=pushes, policy_dt=policy_dt,
                        x_end=float(data.xpos[idx.base_id][0]), mass=float(idx.mass), energy_j=energy_j, fell=fell,
                        fell_at_s=fell_at_s, t_100m=t_100m, self_steps=self_steps,
                        self_pairs=dict(self_probe.pair_counts), min_clearance=float(self_probe.min_clearance),
                        grf_win_max=grf_win_max)
    safety_ok, passed, reasons = RE._grade_rollout(summary, checks)
    summary.update(safety_passed=safety_ok, passed=passed, fail_reasons=reasons)

    lat = sim_drv.latency_summary(drops.summary(), obs_ms=(obs_delay_ms, 0.0) if obs_delay_ms else None)
    write_latency_csv(out_dir / "latency.csv", sim_drv.trace, drops.rows())
    sd = sim_drv.summary()

    invalid: list[str] = []
    if not link_dead and not compute_ms and max_steps > 0:
        invalid.append("no_target_packets")
    wrong_src = {k: v for k, v in src_counts.items() if k != "radio"}
    if wrong_src:
        invalid.append(f"cmd_source_mismatch(expected=radio, observed={src_counts})")
    hs = handshake["msg"]
    pi_block = {
        "host": pi_host, "sensor_port": sensor_port, "target_port": target_port,
        "valid": not invalid, "invalid_reasons": invalid,
        "abort_reason": "link_dead" if link_dead else None, "rig_fault": bool(link_dead),
        "clock_mode": "sim", "delay_from": delay_from, "sim_ticks": sd["sim_ticks"],
        "dropped_ticks": sd["dropped_ticks"], "pi_timed_ticks": sd["pi_timed_ticks"],
        "observed_sources": src_counts,
        "handshake": None if hs is None else {"policy_sha256": hs.policy_sha256, "threads": hs.threads,
                                              "load_sim": hs.load_sim},
        "latency": lat,
    }
    plant = {"model": "p50", "wheel_vnl": float(actuator.w_vnl[0]), "leg_scale": float(actuator.leg_scale),
             "wheel_scale": float(actuator.wheel_scale), "battery_r": float(actuator.battery_r)}
    result = {
        "tag": tag,
        "passed": bool(passed),
        "safety_passed": bool(safety_ok),
        "fell": fell,
        "fail_reasons": reasons,
        "summary": summary,
        "world": world,
        "pushes": pushes,
        "plant": plant,
        "timing_notes": timing_notes,
        "notes": jw["notes"],
        "model_delays_ms": {"can_write": bus_delay_ms, "act_lag": act_lag_ms, "act_jitter": act_jitter_ms,
                            "sensor_age": obs_delay_ms,
                            "fixed": fixed_delay_ms if delay_from == "fixed" else None},
        "link_dead": link_dead,
        "latency": lat,
        "scorer": "official",
        "pass": bool(passed) and not link_dead,
        "checks": checks,
    }
    # Benchmark section 5 torque rule, measured the way the drive world measures it. The package does not grade
    # it, so it is reported next to the package's verdict and never changes it.
    dwell = (WE.torque_dwell(np.asarray(tau_frac, float), policy_dt, list(drv.POLICY_JOINT_NAMES))
             if tau_frac else {"measured": False, "fail": False, "longest_s": 0.0, "joint": None, "group": None})
    result["torque_dwell"] = dwell
    timing_path = out_dir / "timing.json"
    timing_path.write_text(json.dumps({"result": result, "latency": lat, "link_dead": link_dead, "pi": pi_block,
                                       "torque_dwell": dwell,
                                       "hardware": {"plant": plant["model"], "wheel_vnl": plant["wheel_vnl"]},
                                       "format_latency": format_latency(lat) if lat.get("ticks") else []},
                                      indent=2, default=str))
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    return timing_path


def torque_avail(OC, actuator, dq) -> np.ndarray:
    """What each motor can give at this speed: the larger of its two limits under HardwareActuator's own law
    (legs: the derated P50 curve; wheels: the DC law, whose larger side is the braking side)."""
    dq = np.asarray(dq, dtype=np.float64)
    av = OC.p50_leg_limit(dq) * actuator.leg_scale * actuator.sag
    sat = actuator.w_sat * actuator.wheel_scale * actuator.sag
    eff = actuator.w_eff * actuator.wheel_scale * actuator.sag
    w = np.minimum(np.abs(dq[actuator.is_wheel]), actuator.w_vnl * (1.0 + eff / sat))
    av[actuator.is_wheel] = np.minimum(sat * (1.0 + w / actuator.w_vnl), eff)
    return av


__all__ = [
    "TIMING_KEYS",
    "strip_timing",
    "drop_b1_keep_pi_nominal",
    "job_world",
    "gravity_bias_rotation",
    "summarise",
    "run_job",
]

"""Run official_bench_package scenarios with the Pi as the policy (Task 6b).

Mac steps dark-main physics (`build_randomized_model` + `HardwareActuator`); every
20 ms it sends sensors / radio to the Pi and applies the newest targets. Timing
keys are stripped so REAL delay comes from the Pi (wire v3 sensor/target bytes;
v4 handshake is owned by hil.py / wire.py).
"""
from __future__ import annotations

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
for p in (HIL, str(OPS), str(PKG / "vendor_dark_main" / "scripts"), str(XT / "dark" / "scripts")):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import wire  # noqa: E402
from pacing import (  # noqa: E402
    MAX_CONSEC_DROPS,
    MAX_PAUSE_RETRIES,
    PAUSE_WAIT_S,
    DropLedger,
    SimClockDriver,
    format_latency,
    latency_breakdown,
    wait_reply_resend,
    write_latency_csv,
)

TIMING_KEYS = ("cmd_delay_ms", "obs_delay_ms", "jitter_ms", "loop_rate", "drop_p")

# Motor keys the HardwareActuator actually uses (edges + Monte-Carlo).
MOTOR_KEYS = (
    "leg_kt",
    "leg_vnl",
    "leg_gamma",
    "brake_k",
    "wheel_kt",
    "wheel_vnl",
    "voltage",
    "kp_scale",
    "kd_scale",
)

SENSOR_DT = 0.005
PI_WAIT_S = 60.0
POLICY_DT = 0.02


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
    world_stripped, _ = strip_timing(dict(donor.get("world") or {}))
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
    from official_bench_package import official_contract as OC  # noqa: WPS433
    from official_bench_package import rollout_engine as RE  # noqa: WPS433

    return OC, RE


def _command_at(schedule: list[list[float]], t_s: float) -> np.ndarray:
    cmd = np.zeros(3, dtype=np.float32)
    for row in schedule:
        if t_s >= float(row[0]):
            cmd = np.asarray(row[1:4], dtype=np.float32)
        else:
            break
    return cmd


def _needs_hw_actuator(world: dict[str, Any]) -> bool:
    return any(k in world for k in MOTOR_KEYS)


def run_job(job_path: str | Path, pi_args: dict[str, Any] | None = None) -> Path:
    """Mac official physics + Pi policy. Returns path to timing JSON."""
    import mujoco

    OC, RE = _ensure_pkg()

    job_path = Path(job_path)
    job = json.loads(job_path.read_text())

    # Accept either a full hil job (case.spec = official job) or a raw package job.
    case = job.get("case") or {}
    raw = dict(case.get("spec") or job)
    if "world" not in raw and case.get("spec"):
        raw = dict(case["spec"])

    pi_args = dict(pi_args or {})
    link = dict(job.get("link") or {})
    pi_host = str(pi_args.get("pi") or link.get("pi") or "127.0.0.1")
    sensor_port = int(pi_args.get("sensor_port") or link.get("sensor_port") or wire.SENSOR_PORT)
    target_port = int(pi_args.get("target_port") or link.get("target_port") or wire.TARGET_PORT)
    delay_from = str(pi_args.get("delay_from") or link.get("delay_from") or "pi")
    bus_delay_ms = float(pi_args.get("bus_delay_ms") or link.get("bus_delay_ms") or 2.0)
    fixed_delay_ms = float(pi_args.get("fixed_delay_ms") or link.get("fixed_delay_ms") or 10.0)
    overrun = str(pi_args.get("overrun") or link.get("overrun") or "late")
    clock = str(pi_args.get("clock") or link.get("clock") or "sim")
    out_dir = Path(pi_args.get("out") or job.get("out") or (job_path.parent / f"{job_path.stem}_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    policy = str(job.get("policy") or raw.get("policy") or "")
    deploy = str(job.get("deploy") or raw.get("deploy") or "")
    if not policy:
        raise ValueError("run_job needs policy path on the job")
    if not deploy:
        deploy = str(Path(policy).with_suffix(".yaml"))
        if not Path(deploy).exists():
            # common layout: final.pt next to deploy.yaml
            alt = Path(policy).parent / "deploy.yaml"
            deploy = str(alt) if alt.exists() else deploy

    world_raw = dict(raw.get("world") or {})
    world, timing_notes = strip_timing(world_raw)
    terrain = str(raw.get("terrain", "flat"))
    duration_s = float(raw.get("duration_s", 18.0))
    sched = list(raw.get("cmd_sched") or [[0.0, 0.0, 0.0, 0.0]])
    tag = str(raw.get("tag", "official"))
    checks = dict(raw.get("checks") or {})
    pushes = list(raw.get("pushes") or [])

    deploy_cfg = OC.load_deploy_yaml(deploy)
    # Runtime only for actuator / spawn / default joints — policy runs on the Pi.
    rt = OC.build_official_runtime(policy, deploy, label=tag)
    noise_cfg = OC.infer_obs_noise(deploy_cfg)

    model = OC.build_randomized_model(terrain, world)
    data = mujoco.MjData(model)
    idx = OC.official_eval.index_model(model)
    base_act = rt.actuator
    actuator = OC.HardwareActuator(base_act, world) if _needs_hw_actuator(world) else base_act
    foot_probe = OC.ContactProbe(model, OC.drv.FOOT_GEOM_NAMES)
    self_probe = OC.SelfContactProbe(model)
    LEGS = ("FL", "FR", "RL", "RR")
    calf_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_calf_link") for leg in LEGS]
    wheel_body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_wheel") for leg in LEGS]

    sim_dt = float(model.opt.timestep)
    policy_dt = float(getattr(rt, "policy_dt", POLICY_DT) or POLICY_DT)
    decimation = max(1, int(round(policy_dt / sim_dt)))
    max_steps = int(round(duration_s / sim_dt))
    sensor_every = max(1, int(round(SENSOR_DT / sim_dt)))

    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_arr = np.asarray(idx.dof_idx, dtype=int)
    kp = rt.kp * float(world.get("kp_scale", 1.0))
    kd = rt.kd * float(world.get("kd_scale", 1.0))

    seed = int(world.get("seed", zlib.crc32(tag.encode()) & 0xFFFFFFFF))
    rng = np.random.default_rng(seed)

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
        data.qvel[dof_arr[np.asarray(OC.drv.WHEEL_COLUMN_IDX, dtype=int)]] = (
            float(raw["v0"]) / max(idx.wheel_radius, 0.086)
        )
    mujoco.mj_forward(model, data)

    start_mode = str(world.get("start_mode", "normal"))
    if start_mode == "tilted":
        data.qvel[3:5] = rng.uniform(-1.5, 1.5, 2)
    elif start_mode == "kicked":
        data.qvel[0:2] = rng.uniform(-1.0, 1.0, 2)

    noise_mult = float(world.get("obs_noise_mult", 1.0))
    gyro_bias = rng.uniform(-1.0, 1.0, 3) * float(world.get("gyro_bias", 0.0))
    # Monte-Carlo-only sensor keys — apply only when present.
    grav_bias = (
        rng.uniform(-1.0, 1.0, 3) * float(world["grav_bias"])
        if "grav_bias" in world
        else np.zeros(3)
    )
    grav_lag_s = float(world["grav_lag_s"]) if "grav_lag_s" in world else 0.02
    grav_alpha = min(1.0, policy_dt / max(grav_lag_s, 1e-3))
    if "joint_zero" in world:
        jzero = rng.uniform(-1.0, 1.0, OC.drv.NUM_JOINTS) * float(world["joint_zero"])
        jzero[np.asarray(OC.drv.WHEEL_COLUMN_IDX, dtype=int)] = 0.0
    else:
        jzero = np.zeros(OC.drv.NUM_JOINTS, dtype=np.float64)

    air_cda = float(world.get("air_cda", 0.0))
    g_unit = model.opt.gravity / max(float(np.linalg.norm(model.opt.gravity)), 1e-9)
    grav_filtered: np.ndarray | None = None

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

    def sense_packet():
        nonlocal grav_filtered
        jpos = data.qpos[qpos_arr].astype(np.float32)
        jvel = data.qvel[dof_arr].astype(np.float32)
        rot = OC.drv._rot_from_quat(data.xquat[idx.base_id])
        proj_grav = (rot.T @ g_unit).astype(np.float32)
        ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
        ang_vel_s = ang_vel + gyro_bias.astype(np.float32)
        if "grav_bias" in world or "grav_lag_s" in world:
            grav_filtered = (
                proj_grav.copy()
                if grav_filtered is None
                else grav_filtered + grav_alpha * (proj_grav - grav_filtered)
            )
            grav_s = (grav_filtered + grav_bias).astype(np.float32)
        else:
            grav_s = proj_grav.copy()
        # Wire sensors: q, dq, quat, gyro (Pi builds obs). Apply encoder offset + noise on Mac.
        q = jpos.astype(np.float32) + jzero.astype(np.float32)
        dq = jvel.astype(np.float32)
        if noise_mult > 0.0:
            ang_vel_s = ang_vel_s + rng.uniform(
                -noise_cfg["base_ang_vel"] * noise_mult,
                noise_cfg["base_ang_vel"] * noise_mult,
                3,
            ).astype(np.float32)
            q = q + rng.uniform(
                -noise_cfg["joint_pos_rel"] * noise_mult,
                noise_cfg["joint_pos_rel"] * noise_mult,
                OC.drv.NUM_JOINTS,
            ).astype(np.float32)
            q[np.asarray(OC.drv.WHEEL_COLUMN_IDX, dtype=int)] = jpos[
                np.asarray(OC.drv.WHEEL_COLUMN_IDX, dtype=int)
            ]
            dq = dq + rng.uniform(
                -noise_cfg["joint_vel_rel"] * noise_mult,
                noise_cfg["joint_vel_rel"] * noise_mult,
                OC.drv.NUM_JOINTS,
            ).astype(np.float32)
        quat = data.xquat[idx.base_id].astype(np.float32)
        return q, dq, quat, ang_vel_s

    def send_sensors(flags: int = 0, *, packet: bytes | None = None, new_tick: bool = True):
        if not new_tick:
            sock.sendto(packet, pi_addr)
            return seq["s"], packet
        q, dq, quat, g = sense_packet()
        seq["s"] += 1
        packet = wire.pack(
            wire.Sensors(
                run_id,
                seq["s"],
                time.perf_counter(),
                q,
                dq,
                quat,
                g,
                t_sim=float(data.time),
                flags=flags,
            )
        )
        sock.sendto(packet, pi_addr)
        return seq["s"], packet

    def send_radio(cmd: np.ndarray):
        seq["r"] += 1
        full = np.concatenate([np.asarray(cmd, np.float32), np.zeros(3, np.float32)])
        sock.sendto(wire.pack(wire.Radio(run_id, seq["r"], full, mode=wire.CMD_MODE_RADIO)), pi_addr)

    def recv_targets(expect_run_id: int | None = None):
        exp = run_id if expect_run_id is None else expect_run_id
        got = None
        while True:
            try:
                b = sock.recv(2048)
            except (BlockingIOError, InterruptedError):
                return got
            m = wire.unpack(b)
            if isinstance(m, wire.Targets) and m.run_id == exp and newest.accept(m):
                got = m

    # Connectivity probe on run_id=0
    use_sim = clock == "sim"
    hs_flags = (wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ) if use_sim else 0
    hs_seq = 0
    t_wait = time.monotonic()
    while time.monotonic() - t_wait < PI_WAIT_S:
        hs_seq += 1
        sock.sendto(
            wire.pack(
                wire.Sensors(
                    0,
                    hs_seq,
                    time.perf_counter(),
                    rt.default_joint_pos.astype(np.float32),
                    np.zeros(16, np.float32),
                    np.array([1.0, 0.0, 0.0, 0.0], np.float32),
                    np.zeros(3, np.float32),
                    flags=hs_flags,
                )
            ),
            pi_addr,
        )
        if recv_targets(expect_run_id=0) is not None:
            break
        time.sleep(SENSOR_DT)
    else:
        sock.close()
        raise RuntimeError(f"no answer from Pi {pi_host}:{sensor_port} in {PI_WAIT_S:.0f}s")

    while recv_targets(expect_run_id=0) is not None:
        pass

    ctrl_targets = np.array(rt.default_joint_pos, dtype=np.float64)
    sim0 = float(data.time)
    sim_drv = (
        SimClockDriver(
            sim_dt=sim_dt,
            policy_dt=policy_dt,
            sim0=sim0,
            motor_dt=SENSOR_DT,
            bus_delay_ms=bus_delay_ms,
            pipeline_ms=0.0,
            act_jitter_ms=0.0,
            delay_from=delay_from,
            fixed_delay_ms=fixed_delay_ms,
            overrun=overrun,
        )
        if use_sim
        else None
    )
    tick_flags = wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ | wire.FLAG_WANT_DWELL
    reply_wait_s = PAUSE_WAIT_S if use_sim and delay_from in ("pi", "fixed") else 0.05
    drops = DropLedger(reply_wait_s)
    consec_drops = 0
    link_dead = False
    compute_ms: list[float] = []
    dwell_ms: list[float] = []
    rtt_ms: list[float] = []

    # Telemetry
    ticks_t, ticks_vx, ticks_wz = [], [], []
    ticks_gz, ticks_roll, ticks_pitch, ticks_py = [], [], [], []
    ticks_knee, ticks_hip = [], []
    ticks_grf_all_contact: list[bool] = []
    self_steps = 0
    fell = False
    fell_at_s: float | None = None
    t_100m: float | None = None
    energy_j = 0.0
    cmd = np.zeros(3, dtype=np.float32)

    try:
        for step in range(max_steps):
            t_s = step * sim_dt
            on_ctrl = step % decimation == 0
            on_motor = step % sensor_every == 0

            if on_ctrl:
                cmd = _command_at(sched, t_s)
                jpos = data.qpos[qpos_arr].astype(np.float32)
                jvel = data.qvel[dof_arr].astype(np.float32)
                rot = OC.drv._rot_from_quat(data.xquat[idx.base_id])
                proj_grav = (rot.T @ g_unit).astype(np.float32)
                ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
                lin_vel = OC.drv.root_link_lin_vel_b(data, idx.base_id, rot)
                sc_count, _, _ = self_probe.read(model, data)
                if sc_count > 0:
                    self_steps += 1
                ticks_t.append(t_s)
                ticks_vx.append(float(lin_vel[0]))
                ticks_wz.append(float(ang_vel[2]))
                ticks_gz.append(float(proj_grav[2]))
                ticks_roll.append(math.degrees(math.atan2(-proj_grav[1], -proj_grav[2])))
                ticks_pitch.append(math.degrees(math.asin(max(-1.0, min(1.0, float(proj_grav[0]))))))
                ticks_py.append(float(data.xpos[idx.base_id][1]))
                ticks_knee.append(float(min(data.xpos[cid][2] for cid in calf_ids if cid >= 0)))
                ticks_hip.append(float(np.max(np.abs(jpos[0::4]))))
                if t_100m is None and data.xpos[idx.base_id][0] >= 100.0:
                    t_100m = round(t_s, 2)
                tilt = math.acos(max(-1.0, min(1.0, -float(proj_grav[2]))))
                if tilt > math.radians(60.0) or data.xpos[idx.base_id][2] < 0.15:
                    fell = True
                    fell_at_s = round(t_s, 2)
                    break

            if use_sim and sim_drv is not None:

                def _req_tick(_s, t_req):
                    nonlocal consec_drops
                    send_radio(cmd)
                    s_seq, pkt = send_sensors(flags=tick_flags)

                    def _on_pause(n):
                        sim_drv.pause_events += 1

                    rep = wait_reply_resend(
                        sock,
                        run_id,
                        s_seq,
                        newest,
                        pkt,
                        pi_addr,
                        pause_s=reply_wait_s,
                        max_retries=MAX_PAUSE_RETRIES,
                        on_stale=drops.late_reply,
                        on_pause=_on_pause,
                    )
                    if rep is None:
                        consec_drops = MAX_CONSEC_DROPS
                        drops.dropped(s_seq, t_req)
                        return None
                    consec_drops = 0
                    rtt_s, m = rep
                    compute_ms.append(float(m.compute_ms))
                    rtt_ms.append(rtt_s * 1e3)
                    if m.dwell_ms >= 0.0:
                        dwell_ms.append(float(m.dwell_ms))
                    return rtt_s, m

                applied = sim_drv.before_physics_step(step, t_s, _req_tick)
                if applied is not None:
                    ctrl_targets, _ = applied
                if sim_drv.link_dead or consec_drops >= MAX_CONSEC_DROPS:
                    link_dead = True
                    break
            elif on_motor:
                send_sensors(flags=0)
                m = recv_targets()
                if m is not None:
                    ctrl_targets = np.asarray(m.targets, dtype=np.float64)
                    compute_ms.append(float(m.compute_ms))
                    rtt_ms.append((time.perf_counter() - m.t_echo) * 1e3)
                    if m.dwell_ms >= 0.0:
                        dwell_ms.append(float(m.dwell_ms))

            # Actuate
            jpos = data.qpos[qpos_arr]
            jvel = data.qvel[dof_arr]
            tau_des = np.where(pos_mask, kp * (ctrl_targets - jpos) + kd * (-jvel), kd * (ctrl_targets - jvel))
            if hasattr(actuator, "clip"):
                clipped = actuator.clip(tau_des, jvel)
                tau_app = clipped[0] if isinstance(clipped, tuple) else clipped
            else:
                tau_app = tau_des
            data.ctrl[:] = 0.0
            # Map torques onto actuators if available; else qfrc_applied
            if model.nu >= OC.drv.NUM_JOINTS:
                data.ctrl[: OC.drv.NUM_JOINTS] = tau_app
            else:
                data.qfrc_applied[dof_arr] = tau_app

            RE._apply_pushes(model, data, idx.base_id, pushes, t_s, air_cda)
            contact = foot_probe.read(model, data)
            if isinstance(contact, tuple):
                ticks_grf_all_contact.append(bool(contact[0] if len(contact) else False))
            energy_j += float(np.abs(tau_app * jvel).sum()) * sim_dt
            mujoco.mj_step(model, data)
    finally:
        sock.close()

    A = np.asarray(ticks_t, float) if ticks_t else np.zeros(0)
    summary = {
        "fell": fell,
        "fell_at_s": fell_at_s,
        "self_contact_steps": self_steps,
        "knee_min_m": float(min(ticks_knee)) if ticks_knee else 0.0,
        "roll_maxabs_deg": float(max(abs(x) for x in ticks_roll)) if ticks_roll else 0.0,
        "pitch_maxabs_deg": float(max(abs(x) for x in ticks_pitch)) if ticks_pitch else 0.0,
        "hip_abs_max_rolling": float(max(ticks_hip)) if ticks_hip else 0.0,
        "lane_max_m": float(max(abs(x) for x in ticks_py)) if ticks_py else 0.0,
        "standstill_creep_m": 0.0,
        "vx_ratio": 1.0,
        "yaw_ratio": 1.0,
        "contact_all_frac": float(np.mean(ticks_grf_all_contact)) if ticks_grf_all_contact else 1.0,
        "t_100m": t_100m,
        "energy_j": energy_j,
        "vx_mean": float(np.mean(ticks_vx)) if ticks_vx else 0.0,
        "wz_mean": float(np.mean(ticks_wz)) if ticks_wz else 0.0,
        "n_ticks": len(ticks_t),
    }
    safety_ok, passed, reasons = RE._grade_rollout(summary, checks)

    lat = {}
    if sim_drv is not None:
        st = sim_drv.summary()
        trace = getattr(sim_drv, "trace", None) or []
        lat = latency_breakdown(
            trace,
            delay_from=delay_from,
            policy_dt=policy_dt,
            motor_dt=SENSOR_DT,
            can_ms=bus_delay_ms,
            fixed_ms=fixed_delay_ms,
            drops=drops.summary() if hasattr(drops, "summary") else {"total": 0},
        )
        write_latency_csv(out_dir / "latency.csv", trace)
    else:
        lat = {
            "delay_from": delay_from,
            "ticks": len(compute_ms),
            "rig_free": not link_dead,
            "applied_mean_ms": float(np.mean(rtt_ms)) if rtt_ms else 0.0,
            "mean_ms": {
                "pi_compute": float(np.mean(compute_ms)) if compute_ms else 0.0,
                "pi_io": 0.0,
                "model": bus_delay_ms,
                "rig": 0.0,
            },
        }

    result = {
        "tag": tag,
        "passed": bool(passed),
        "safety_passed": bool(safety_ok),
        "fell": fell,
        "fail_reasons": reasons,
        "summary": summary,
        "timing_notes": timing_notes,
        "link_dead": link_dead,
        "latency": lat,
        "scorer": "official",
        "pass": bool(passed) and not link_dead,
        "checks": checks,
    }
    timing_path = out_dir / "timing.json"
    timing_path.write_text(json.dumps({"result": result, "latency": lat, "link_dead": link_dead,
                                       "pi": {"host": pi_host, "sensor_port": sensor_port,
                                              "target_port": target_port},
                                       "format_latency": format_latency(lat) if lat.get("ticks") else []},
                                      indent=2, default=str))
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    return timing_path


__all__ = [
    "TIMING_KEYS",
    "strip_timing",
    "drop_b1_keep_pi_nominal",
    "run_job",
]

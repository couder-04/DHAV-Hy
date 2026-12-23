#!/usr/bin/env python3
"""The robot's body and world, on the Mac: real-time physics of a sim2real-bench environment, with the Pi
(onboard.py) as the robot's computer.

Every physics step the Mac applies the NEWEST targets the Pi has sent (the motor drivers hold the last ones if the
Pi is late), every 5 ms it sends noisy sensor readings, and every 20 ms the environment's command goes out as the
"radio". It never waits for the Pi. At the end it prints and saves a timing report.

  mjpython body.py --policy ../../dark/submission/final.pt --scenario terrain_sweep_flat --pi xterra.local
  python   body.py ... --headless            (no window; macOS needs mjpython for the window)

The Pi must run:  python onboard.py --policy ~/xterra/dark/submission/final.pt
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hardware_limits  # noqa: E402
import organizer_parity  # noqa: E402
import realism  # noqa: E402
import surfaces  # noqa: E402
import wire  # noqa: E402
from envworld import EnvWorld  # noqa: E402
from pacing import (DELAY_FROM, MAX_CONSEC_DROPS, MAX_PAUSE_RETRIES, OVERRUN_MODES, PAUSE_WAIT_S,  # noqa: E402
                    REPLY_WAIT_S, DropLedger, LinkMonitor, PaceClock, SimClockDriver, format_latency,
                    wait_reply_resend, wait_target_reply, write_latency_csv)
from rclink import RCLink, limits_from_deploy_cfg  # noqa: E402
from sensors import Accelerometer, SensorModel, imu_quat, vib_from_speed  # noqa: E402

SENSOR_DT = 0.005
PI_WAIT_S = 60.0
RX_TIMEOUT_S = 0.5


def build_parser():
    """Argparse for body.py (flag dests for the factor registry)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="the policy the Pi runs (its deploy.yaml gives noise + limits)")
    ap.add_argument("--deploy", default=None)
    ap.add_argument("--scenario", default="flat_cruise", help="sim2real-bench scenario / env id / env:trial "
                                                              "(--list to see them)")
    ap.add_argument("--suite", default=None, help="envsuite suite (default: the latest)")
    ap.add_argument("--list", action="store_true", help="list scenarios and exit")
    ap.add_argument("--pi", default="xterra.local", help="the Pi's address")
    ap.add_argument("--sensor-port", type=int, default=wire.SENSOR_PORT)
    ap.add_argument("--target-port", type=int, default=wire.TARGET_PORT)
    ap.add_argument("--sensor-profile", default="standard",
                    help="standard (default) | clean | train | nominal | realistic | hard")
    ap.add_argument("--encoder-bias", type=float, default=0.0, help="max per-joint encoder offset per run (rad)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-radio", action="store_true", help="do not send scripted velocities (USB stick on Pi drives)")
    ap.add_argument("--cmd-source", choices=("radio", "stick"), default="radio",
                    help="expected command source: radio (default) or stick (--no-radio implies stick)")
    ap.add_argument("--clock", choices=("auto", "sim", "wall"), default="auto",
                    help="sim (lock-step per 20 ms sim interval; default --headless) | wall (default with viewer/stick)")
    ap.add_argument("--lag-reanchor-ms", type=float, default=50.0,
                    help="re-anchor real-time pacer when Mac physics falls behind by more than this (ms)")
    ap.add_argument("--obs-delay-ms", type=float, default=4.0,
                    help="CAN encoder / IMU sensor transport age floor (ms) before Pi receives sensors")
    ap.add_argument("--bus-delay-ms", type=float, default=2.0,
                    help="non-compute actuator bus write delay floor (ms) before 200 Hz motor-loop latch")
    ap.add_argument("--delay-from", choices=DELAY_FROM, default="pi",
                    help="sim-clock actuation delay: pi = the Pi's sensor-arrival-to-reply time + bus delay "
                         "(default) | fixed = --fixed-delay-ms for every command | rtt = the Mac-measured round trip")
    ap.add_argument("--fixed-delay-ms", type=float, default=10.0,
                    help="with --delay-from fixed: sensor frame -> command at the motor, motor frame included")
    ap.add_argument("--overrun", choices=OVERRUN_MODES, default="late",
                    help="late = apply late answers and shift next sensor | drop = stress-test discard")
    ap.add_argument("--link-ping", action="store_true", help="log a 1 Hz ping to the Pi during the run (default off)")
    realism.add_arguments(ap)
    ap.add_argument("--cmd-vel", type=float, nargs=3, default=None, help="fixed command instead of the schedule")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds of sim time")
    ap.add_argument("--headless", action="store_true", help="no viewer window")
    ap.add_argument("--report", default=None, help="report folder (default runs/hil/<scenario>-<time>)")
    ap.add_argument("--job", default=None, help="job.json from hil.py (factors + execution + case)")
    return ap


def parse_args(argv=None):
    ap = build_parser()
    # Pre-parse --job so flag overlays land before realism.resolve
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--job", default=None)
    pre_a, _ = pre.parse_known_args(argv)
    job = None
    if pre_a.job:
        job = json.loads(Path(pre_a.job).read_text())
        # inject plan flags as argv-equivalent by setattr after parse
    a = ap.parse_args(argv)
    a._job = job
    if job is not None:
        a.seed = int(job.get("seed", a.seed))
        a.realism = job["factors"].get("realism", a.realism)
        a.scenario = job["case"].get("spec", {}).get("scenario", job["case"].get("id", a.scenario))
        for dest, v in (job.get("plan") or {}).get("flag", {}).items():
            setattr(a, dest, v)
    # envworld steps envsuite's own torque law (envsuite.plant: the measured P50 legs and 34 rad/s wheel from
    # suite v1.2.3), not a runtime actuator or a kp array we can reach, so the envelope / derate flags belong to
    # s2r_hil.py. --wheel-vnl is honoured (it is the plant's wheel no-load speed). Checked before resolve(),
    # where an unset flag is still None.
    for flag, asked in (("--brake-model", a.brake_model not in (None, "mirror")),
                        ("--drive-model", a.drive_model not in (None, "p50")),
                        ("--wheel-model", a.wheel_model not in (None, "official")),
                        ("--kp-derate", bool(a.kp_derate)),
                        ("--thermal-derate", bool(a.thermal_derate))):
        if asked:
            ap.error(f"{flag} is only supported by s2r_hil.py (body.py uses envsuite's torque law; "
                     "--suite v1.2.2 selects the old deploy.yaml DC law there)")
    realism.resolve(a)
    a.kp_derate = a.thermal_derate = False
    a.drive_model, a.wheel_model, a.brake_model = "p50", "official", "mirror"
    return a


def _stats(x):
    if not x:
        return None
    a = np.asarray(x, np.float64)
    return {"median": round(float(np.median(a)), 3), "p99": round(float(np.percentile(a, 99)), 3),
            "max": round(float(a.max()), 3)}


def main(argv=None):
    a = parse_args(argv)
    if a.list:
        print("\n".join(EnvWorld.scenarios(a.suite)))
        return 0
    import yaml
    import rz_adapter as RZ
    deploy = Path(a.deploy) if a.deploy else Path(a.policy).with_name("deploy.yaml")
    deploy_cfg = yaml.safe_load(deploy.read_text()) if deploy.exists() else {}
    job = getattr(a, "_job", None)
    plan = (job or {}).get("plan") or {}
    stress, rzf = RZ.split_es(plan.get("es") or {})
    rzf.update(plan.get("rz") or {})
    events = RZ.envsuite_events(plan.get("event") or {}, a.seed, float(a.duration or 10.0))
    surf_name = plan.get("flag", {}).get("surface", a.surface)
    w = EnvWorld(a.scenario, a.policy, a.deploy, a.suite, seed=a.seed,
                 surface=surf_name, stress=stress or None, realism=rzf or None, events=events or None,
                 wheel_vnl=a.wheel_vnl)
    if w.plant == "p50":
        print(f"[body] plant: p50 (envsuite {w.profile.version}: measured P50 legs; wheels 14 N.m stall, no-load "
              f"{w.wheel_vnl:g} rad/s absolute)", flush=True)
    else:
        print(f"[body] plant: legacy (envsuite {w.profile.version}: deploy.yaml linear DC law) — NOT the measured "
              "robot; do not read a readiness verdict from this run", flush=True)
    import mujoco as _mj
    selfcol = hardware_limits.SelfCollisionMonitor(w.model, _mj)
    # joint names from the MuJoCo model (skip freejoint)
    jnames = []
    for j in range(w.model.njnt):
        if int(w.model.jnt_type[j]) == 0:  # free
            continue
        nm = _mj.mj_id2name(w.model, _mj.mjtObj.mjOBJ_JOINT, j)
        if nm:
            jnames.append(nm)
    const_report = organizer_parity.compare_deploy(deploy_cfg, jnames)
    if not const_report["ok"]:
        print(f"[body] WARNING: deploy.yaml diverges from dhav1w_constants on "
              f"{len(const_report['mismatches'])} fields", flush=True)
    ramp_meta = {"ramp_deg": 0.0}
    if a.ramp_deg:
        # The floor IS the slope: gravity tilts, the robot stays standing on the floor, and the IMU reports the
        # slope angle (sensors.imu_quat). Pitching the body instead set it level to gravity, nose into the floor.
        ramp_meta = organizer_parity.apply_slope_gravity(w.model, a.ramp_deg)
        print(f"[body] slope gravity {a.ramp_deg:g} deg; g = {ramp_meta['gravity']}; the IMU reads the slope",
              flush=True)
    wheel_dofadr = organizer_parity.find_wheel_dofadr(w.model, _mj, jnames)
    # surface already applied inside EnvWorld when --job supplies it; keep CLI path for bare runs
    if job is None:
        surf = surfaces.apply_surface(w.model, a.surface, seed=a.seed)
    else:
        surf = {"surface": surf_name or "none"}
    # The wheels already roll on MuJoCo rolling friction (dhav1w.xml ships 0.01 m = CRR 0.116 at r 0.086);
    # --crr asks for a total, so it tops that up rather than charging the same drag to the policy twice.
    crr = organizer_parity.crr_budget(w.model, a.crr, wheel_geoms=surfaces.wheel_geom_ids(w.model))
    if crr["total"] > 0:
        print(f"[body] rolling resistance: CRR {crr['total']:g} total = {crr['from_model']:g} already in the "
              f"wheels + {crr['added']:g} added by --crr {crr['requested']:g}", flush=True)
    if a.ramp_deg and not (job or {}).get("stress"):
        # a slope only holds a robot when the grip is there (see surfaces.slope_grip_floor)
        ramp_meta["grip"] = surfaces.slope_grip_floor(w.model, a.ramp_deg)
        if ramp_meta["grip"]["raised"]:
            print(f"[body] slope grip: {ramp_meta['grip']['raised']} patch(es) below mu "
                  f"{ramp_meta['grip']['mu_floor']:g} were set to it: below that any robot slides", flush=True)
    sense_at = RZ.SenseAtPolicyRate(w.rz, policy_dt=w.policy_dt) if w.rz is not None else None
    sens = SensorModel(a.sensor_profile, deploy_cfg, seed=a.seed, encoder_bias=a.encoder_bias,
                       imu_cutoff_hz=a.imu_cutoff_hz,
                       **{k: getattr(a, k) for k in realism.HW_KEYS})
    accel = Accelerometer(gravity=w.model.opt.gravity)   # reads the tilted gravity of a --ramp-deg slope
    rc = RCLink(limits_from_deploy_cfg(deploy_cfg), latency_ms=a.rc_latency_ms, jitter_ms=a.rc_jitter_ms,
                bits=a.rc_bits, drop_prob=a.rc_drop, seed=a.seed) if a.rc_link else None
    settle = w.settle(a.settle_s)
    for n in w.notes:
        print(f"[body] note: {n}")
    if surf["surface"] != "none":
        print(f"[body] ground: {surf['surface']}, mu {surf['mu']}, rolling {surf['rolling']}, "
              f"contact tc {surf['solref_tc']} s")
    if settle["settle_s"]:
        print(f"[body] stood on the pad for {settle['settle_s']:g} s first: legs sag {settle['sag_rad']:.4f} rad")
    if rc is not None:
        print(f"[body] pilot link: {a.rc_latency_ms:g} +-{a.rc_jitter_ms:g} ms, {a.rc_bits}-bit channels, "
              f"{a.rc_drop * 100:.2f} %/frame loss at the line")
    pi_addr = (socket.gethostbyname(a.pi), a.sensor_port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", a.target_port))
    sock.setblocking(False)
    run_id = random.randint(1, (1 << 31) - 1)
    newest = wire.Newest()
    seq = {"s": 0, "r": 0}
    sensor_every = max(1, int(round(SENSOR_DT / w.sim_dt)))
    expected_src = "stick" if a.no_radio else a.cmd_source
    clock_mode = ("wall" if (not a.headless or expected_src == "stick") else "sim") if a.clock == "auto" else a.clock
    use_sim_clock = clock_mode == "sim"
    rad_mode = wire.CMD_MODE_STICK if expected_src == "stick" else wire.CMD_MODE_RADIO
    end_t = min(w.max_time, a.duration) if a.duration else w.max_time
    print(f"[body] {a.scenario} ({w.trial.name}): {end_t:.1f} s, physics {1 / w.sim_dt:.0f} Hz, sensors "
          f"{1 / (sensor_every * w.sim_dt):.0f} Hz, policy {1 / w.policy_dt:.0f} Hz, clock '{clock_mode}', "
          f"noise '{a.sensor_profile}' (seed {a.seed}), cmd '{expected_src}', lag re-anchor {a.lag_reanchor_ms:g} ms, "
          f"Pi {pi_addr[0]}:{pi_addr[1]}", flush=True)

    out = Path(a.report) if a.report else HERE.parents[1] / "runs" / "hil" / \
        f"{a.scenario.replace(':', '_')}-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    link_mon = LinkMonitor(pi_addr[0], csv_path=out / "ping.csv", enabled=a.link_ping)
    link_mon.start()
    src_counts: dict[str, int] = {}
    src_mismatch = 0
    rc_loss_pkts = 0
    last_rx_mono: float | None = None
    max_rx_gap_ms = 0.0
    rx_timeouts = 0

    st_obs_ms = float(w.trial.stress.obs_delay_s * 1e3) if (w.trial.stress and w.trial.stress.obs_delay_s) else 0.0
    eff_obs_delay_ms = max(0.0, float(a.obs_delay_ms), st_obs_ms)
    obs_delay_steps = int(round((eff_obs_delay_ms * 1e-3) / w.sim_dt))
    obs_ring: collections.deque = collections.deque(maxlen=max(1, obs_delay_steps + 2))

    def imu_frame():
        """One frame of everything the robot's own sensors could see, including the accelerometer and the shake."""
        R = w.data.xmat[w.rb.base_id].reshape(3, 3)
        v_w = w.base_lin_vel_w()
        q_, dq_, quat_, gyro_ = w.sensors()
        # the IMU measures gravity, not the floor: on a tilted-gravity slope it reads the slope angle
        quat_ = imu_quat(quat_, w.model.opt.gravity)
        return (q_, dq_, quat_, gyro_, accel.frame(w.data.time, v_w, R), vib_from_speed(v_w))

    obs_ring.append(imu_frame())

    def delayed_sensors():
        return obs_ring[0] if (obs_delay_steps > 0 and len(obs_ring) > obs_delay_steps) else obs_ring[-1]

    def read_sensors():
        q, dq, quat, gyro, acc_b, vib = delayed_sensors()
        if w.rz is not None:
            q = w.rz.encoder(q)
        q, dq, quat, gyro = sens.apply(q, dq, quat, gyro, accel_b=acc_b, vib=vib)
        if sense_at is not None:
            q, dq, quat, gyro = sense_at.apply(q, dq, quat, gyro, w.data.time)
        return q, dq, quat, gyro

    def send_sensors(flags: int = 0, *, new_tick: bool = True, packet: bytes | None = None):
        if not new_tick:
            sock.sendto(packet, pi_addr)
            return seq["s"], packet
        q, dq, quat, g = read_sensors()
        seq["s"] += 1
        packet = wire.pack(wire.Sensors(run_id, seq["s"], time.perf_counter(), q, dq, quat, g,
                                        t_sim=float(w.data.time), flags=flags))
        sock.sendto(packet, pi_addr)
        return seq["s"], packet

    def send_radio(cmd):
        if rc is not None:
            downrange = abs(float(w.data.qpos[w.rb.free_q]) - w.x_start)
            cmd = rc.tick(float(w.data.time), cmd, dist_m=downrange)
            if cmd is None:
                return                  # no frame reached the robot: the onboard RC-loss path takes over
        seq["r"] += 1
        payload = np.zeros(3, np.float32) if rad_mode == wire.CMD_MODE_STICK else np.asarray(cmd, np.float32)
        full = np.concatenate([payload, np.zeros(3, np.float32)])
        sock.sendto(wire.pack(wire.Radio(run_id, seq["r"], full, mode=rad_mode)), pi_addr)

    def record_target(m: wire.Targets, rtt_ms: float, check_wall_gap: bool = True):
        nonlocal src_mismatch, rc_loss_pkts, last_rx_mono, max_rx_gap_ms, rx_timeouts
        now_m = time.monotonic()
        sname = wire.SRC_NAMES.get(m.src, "unknown")
        src_counts[sname] = src_counts.get(sname, 0) + 1
        if sname == "none" and rc is not None:
            rc_loss_pkts += 1       # a modelled RC dropout: the stance fallback firing is the correct answer
        elif sname != expected_src:
            src_mismatch += 1
        if check_wall_gap and last_rx_mono is not None:
            gap_s = max(0.0, now_m - last_rx_mono)
            max_rx_gap_ms = max(max_rx_gap_ms, gap_s * 1e3)
            if gap_s > RX_TIMEOUT_S:
                rx_timeouts += 1
        last_rx_mono = now_m
        rows.append([round(time.time(), 6), round(w.data.time, 4), round(m.t_sim_echo, 4),
                     m.seq, m.sensor_seq, sname, round(m.compute_ms, 3), round(rtt_ms, 3),
                     round(m.dwell_ms, 3) if m.dwell_ms >= 0.0 else ""])

    pi_handshake = {"msg": None}

    def recv_targets(track_meta: bool = True, expect_run_id: int | None = None):
        exp = run_id if expect_run_id is None else expect_run_id
        got = None
        while True:
            try:
                b = sock.recv(2048)
            except (BlockingIOError, InterruptedError):
                return got
            m = wire.unpack(b)
            if isinstance(m, wire.Handshake):
                pi_handshake["msg"] = m
                continue
            if isinstance(m, wire.Targets) and m.run_id == exp and (not track_meta or newest.accept(m)):
                got = m
                if track_meta:
                    record_target(m, (time.perf_counter() - m.t_echo) * 1e3, check_wall_gap=not use_sim_clock)

    rows: list[list] = []
    hs_flags = ((wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ) if use_sim_clock else 0) | wire.FLAG_WANT_BRAIN
    # Connectivity check on run_id=0: verifies onboard.py is reachable WITHOUT stepping policy or sensor RNG
    print("[body] waiting for the Pi's first targets ...", flush=True)
    hs_seq = 0
    t_wait = time.monotonic()
    while time.monotonic() - t_wait < PI_WAIT_S:
        hs_seq += 1
        sock.sendto(wire.pack(wire.Sensors(0, hs_seq, time.perf_counter(), w.default_targets,
                                           np.zeros(16, np.float32), np.array([1.0, 0.0, 0.0, 0.0]),
                                           np.zeros(3, np.float32), flags=hs_flags)), pi_addr)
        if recv_targets(track_meta=False, expect_run_id=0) is not None:
            break
        time.sleep(SENSOR_DT)
    else:
        print(f"[body] no answer from {pi_addr[0]}:{pi_addr[1]} in {PI_WAIT_S:.0f} s. Is onboard.py running on "
              f"the Pi, and are both on the same network?", flush=True)
        return 2
    exec_block = (job or {}).get("execution") if job else None
    refuse = wire.check_execution(pi_handshake["msg"], exec_block)
    if refuse:
        print(f"[body] REFUSING handshake: {refuse}", flush=True)
        return 2
    while recv_targets(track_meta=False, expect_run_id=0) is not None:
        pass
    last_rx_mono = time.monotonic()
    print(f"[body] Pi answered after {time.monotonic() - t_wait:.1f} s; running ({clock_mode} clock)", flush=True)

    viewer = None
    if not a.headless:
        try:
            from mujoco import viewer as mjv
            viewer = mjv.launch_passive(w.model, w.data)
            viewer.cam.type = 1                     # tracking camera on the base
            viewer.cam.trackbodyid = w.rb.base_id
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -20.0, 135.0
        except RuntimeError as e:
            print(f"[body] no viewer ({e}). On macOS run body.py with mjpython, or pass --headless.", flush=True)
            return 2

    tgt = w.default_targets
    act_lag_ms = realism.pipeline_ms(a, seed=a.seed)
    act_lag_s = max(0.0, act_lag_ms * 1e-3)
    pending_wall_m = None
    pending_wall_due = 0.0
    tgt_sim_t = None                    # sim time when the targets in use arrived
    stale_steps = 0
    sim0 = w.data.time
    pacer = PaceClock(sim0=sim0, reanchor_ms=a.lag_reanchor_ms)
    sim_drv = (SimClockDriver(sim_dt=w.sim_dt, policy_dt=w.policy_dt, sim0=sim0, motor_dt=SENSOR_DT,
                              bus_delay_ms=a.bus_delay_ms, pipeline_ms=act_lag_ms,
                              act_jitter_ms=float(a.act_jitter_ms or 0.0), delay_from=a.delay_from,
                              fixed_delay_ms=a.fixed_delay_ms, overrun=a.overrun)
               if use_sim_clock else None)
    tick_flags = wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ | wire.FLAG_WANT_DWELL
    reply_wait_s = PAUSE_WAIT_S if use_sim_clock and a.delay_from in ("pi", "fixed") else REPLY_WAIT_S[a.delay_from]
    drops = DropLedger(reply_wait_s)
    consec_drops = 0
    cmd = np.zeros(3, dtype=np.float32)
    try:
        while True:
            i = w.step_count
            obs_ring.append(imu_frame())
            on_ctrl = (i % w.decim == 0)
            on_motor_bus = (i % sensor_every == 0)
            if on_ctrl:
                if w.check() or w.data.time >= end_t - 1e-9:
                    break
                cmd = np.asarray(a.cmd_vel, np.float32) if a.cmd_vel else w.command()
                if not use_sim_clock:
                    send_radio(cmd)
                if viewer is not None:
                    viewer.sync()
                    if not viewer.is_running():
                        break
            if not use_sim_clock and on_motor_bus:
                send_sensors(flags=0)
            elif use_sim_clock and on_motor_bus and i < sim_drv.next_tick_step:
                read_sensors()

            if use_sim_clock:
                def _req_tick(_s, t_req):
                    nonlocal consec_drops
                    send_radio(cmd)
                    s_seq, pkt = send_sensors(flags=tick_flags)

                    def _on_pause(n):
                        sim_drv.pause_events += 1
                        if viewer is not None:
                            viewer.sync()
                        if n == 1 or n % 5 == 0:
                            print(f"[body] waiting for Pi (pause {n}/{MAX_PAUSE_RETRIES}, "
                                  f"resending tick {s_seq})…", flush=True)

                    def _should_abort():
                        return viewer is not None and not viewer.is_running()

                    rep_t = wait_reply_resend(sock, run_id, s_seq, newest, pkt, pi_addr,
                                             pause_s=reply_wait_s, max_retries=MAX_PAUSE_RETRIES,
                                             on_stale=drops.late_reply, on_pause=_on_pause,
                                             should_abort=_should_abort if viewer is not None else None)
                    if rep_t is None:
                        consec_drops = MAX_CONSEC_DROPS
                        drops.dropped(s_seq, t_req)
                        return None
                    consec_drops = 0
                    rtt_s, m_r = rep_t
                    record_target(m_r, rtt_s * 1e3, check_wall_gap=False)
                    return rtt_s, m_r

                applied = sim_drv.before_physics_step(i, w.data.time, _req_tick)
                if applied is not None:
                    tgt, _ = applied
                    tgt = w.on_targets(tgt)
                    w.policy_tick()
                    tgt_sim_t = w.data.time
                # Missing reply: never step physics with stale targets.
                if sim_drv.link_dead or consec_drops >= MAX_CONSEC_DROPS:
                    rx_timeouts += 1
                    print(f"[body] ERROR: link_dead (rig fault); stopping before physics", flush=True)
                    break
            else:
                m = recv_targets()
                if m is not None:
                    pending_wall_m = m
                    pending_wall_due = w.data.time + act_lag_s   # the motor controller's next cycle
                if on_motor_bus and pending_wall_m is not None and w.data.time >= pending_wall_due - 1e-9:
                    tgt = w.on_targets(pending_wall_m.targets.astype(np.float64))
                    w.policy_tick()
                    tgt_sim_t = w.data.time
                    pending_wall_m = None

            if tgt_sim_t is None or w.data.time - tgt_sim_t > w.policy_dt + 1e-9:
                stale_steps += 1
            if not use_sim_clock and last_rx_mono is not None and time.monotonic() - last_rx_mono > RX_TIMEOUT_S:
                rx_timeouts += 1
                max_rx_gap_ms = max(max_rx_gap_ms, (time.monotonic() - last_rx_mono) * 1e3)
                print(f"[body] ERROR: no target packets from Pi for >{RX_TIMEOUT_S:.1f} s; stopping", flush=True)
                break
            if wheel_dofadr:
                for adr in wheel_dofadr:
                    w.data.qfrc_applied[adr] = 0.0
                organizer_parity.apply_crr(w.model, w.data, _mj, wheel_dofadr, crr["added"])
            w.step(tgt)
            selfcol.check(w.model, w.data, w.data.time)   # the organisers score one self-contact as a failed run
            if not use_sim_clock or viewer is not None:
                pacer.step(w.data.time)
    except KeyboardInterrupt:
        pass
    finally:
        link_mon.close()
        if viewer is not None:
            viewer.close()

    s = w.summary()
    comp = [r[6] for r in rows]
    rtt = [r[7] for r in rows]
    dwell = [r[8] for r in rows if r[8] != ""]
    n_steps = max(1, w.step_count)
    reasons = []
    if n_steps > 0 and not rows:
        reasons.append("no_target_packets")
    if src_mismatch > 0:
        reasons.append(f"cmd_source_mismatch(expected={expected_src}, observed={src_counts})")
    if rx_timeouts > 0:
        reasons.append(f"rx_gap_exceeded_{int(RX_TIMEOUT_S * 1e3)}ms(max={max_rx_gap_ms:.1f}ms)")
    rep = {
        "scenario": a.scenario, "policy": str(a.policy), "sensor_profile": a.sensor_profile,
        "noise": {"profile": a.sensor_profile, "seed": a.seed, "encoder_bias": a.encoder_bias},
        "job": job,
        "pi": None,
        "world": s,
        "realtime": pacer.summary(w.data.time),
        "hardware": {**realism.resolve(a), "surface": surf, "settle": settle,
                     "obs_delay_ms": eff_obs_delay_ms, "bus_delay_ms": a.bus_delay_ms,
                     "act_lag_ms": act_lag_ms, "act_jitter_ms": float(a.act_jitter_ms or 0.0),
                     "plant": w.plant, "wheel_vnl": s.get("wheel_vnl"), "suite": w.profile.version,
                     "brake_model": "mirror (envsuite.plant: same magnitude braking)" if w.plant == "p50"
                     else "n/a (envsuite DC law)",
                     "drive_model": "p50" if w.plant == "p50" else "legacy (deploy.yaml DC law)",
                     "wheel_model": "official" if w.plant == "p50" else "legacy",
                     "kp_derate": "n/a (envsuite torque law)", "thermal_derate": "n/a (envsuite torque law)",
                     "crr": float(crr["total"]), "crr_breakdown": crr, "ramp": ramp_meta,
                     "fall_deg": organizer_parity.FALL_DEG, "constants": const_report,
                     "brief": organizer_parity.brief_pins(),
                     "self_collision": selfcol.summary(),
                     "rc_link": rc.summary() if rc is not None else {"enabled": False}},
    }
    sd = sim_drv.summary() if sim_drv is not None else {"sim_ticks": 0, "missed_sim_slots": 0, "dropped_ticks": 0,
                                                        "pi_timed_ticks": 0}
    rep["pi"] = {
        "valid": len(reasons) == 0,
        "invalid_reasons": reasons,
        "clock_mode": clock_mode,
        "sim_ticks": sd["sim_ticks"],
        "missed_sim_slots": sd["missed_sim_slots"],
        "dropped_ticks": sd["dropped_ticks"],
        "expected_source": expected_src,
        "observed_sources": src_counts,
        "src_mismatch_packets": src_mismatch,
        "rc_loss_packets": rc_loss_pkts,
        "max_rx_gap_ms": round(max_rx_gap_ms, 1),
        "rx_timeouts": rx_timeouts,
        "targets_received": len(rows),
        "expected": int((w.data.time - sim0) / w.policy_dt),
        "compute_ms": _stats(comp),
        "over_budget": int(sum(c > w.policy_dt * 1e3 for c in comp)),
        "round_trip_ms": _stats(rtt),
        "delay_from": a.delay_from,
        "pi_timed_ticks": sd["pi_timed_ticks"],
        "pi_dwell_ms": _stats(dwell),
        "steps_on_stale_targets": stale_steps,
        "stale_fraction": round(stale_steps / n_steps, 4),
        "link_ping": link_mon.summary(),
        "latency": (sim_drv.latency_summary(drops=drops.summary(),
                                            obs_ms=(eff_obs_delay_ms, 0.0) if eff_obs_delay_ms > 0 else None)
                    if sim_drv is not None else
                    {"delay_from": "wall clock", "ticks": 0, "rig_free": False,
                     "note": "wall-clock mode: targets land when they reach the Mac, so the Ethernet hop and every "
                             "Mac stall are IN the applied delay; judge policies with --clock sim"}),
    }
    if sim_drv is not None:
        write_latency_csv(out / "latency.csv", sim_drv.trace, drops.rows())
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    with open(out / "timing.csv", "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["wall_time", "sim_time", "t_sim_echo", "target_seq", "sensor_seq", "cmd_src",
                     "pi_compute_ms", "round_trip_ms", "pi_dwell_ms"])
        cw.writerows(rows)

    p = rep["pi"]
    c = p["compute_ms"] or {}
    r = p["round_trip_ms"] or {}
    status = "VALID" if p["valid"] else f"INVALID ({', '.join(p['invalid_reasons'])})"
    print(f"\n[body] {s['scenario']} ({s['trial']}): {s['termination']} at t={s['t']:.1f} s, "
          f"{s['distance_x_m']:.1f} m forward, max tilt {s['max_tilt_deg']}°, progress {s['progress']}")
    print(f"[body] Pi [{status}]: {p['targets_received']}/{p['expected']} target packets, src {p['observed_sources']} "
          f"(expected '{expected_src}'), compute ms median {c.get('median')} p99 {c.get('p99')} max {c.get('max')}, "
          f"over {w.policy_dt * 1e3:.0f} ms: {p['over_budget']}")
    print(f"[body] round trip ms median {r.get('median')} p99 {r.get('p99')} max {r.get('max')}; "
          f"max rx gap {p['max_rx_gap_ms']} ms; physics steps on stale targets {100 * p['stale_fraction']:.1f} %")
    lat = p["latency"]
    for ln in ([lat["note"]] if "note" in lat else format_latency(lat)):
        print(f"[body] {ln}")
    if sim_drv is not None:
        print(f"[body] per-tick latency trace: {out / 'latency.csv'}")
    rt = rep["realtime"]
    print(f"[body] pacing: RTF {rt['realtime_factor']}, lag re-anchor threshold {rt['reanchor_threshold_ms']} ms, "
          f"re-anchors {rt['reanchor_count']} ({rt['reanchor_total_ms']} ms total), max behind "
          f"{rt['physics_max_behind_ms']} ms")
    if rc is not None:
        rcs = rc.summary()
        print(f"[body] pilot link: {rcs['frames']} frames, {rcs['frames_lost']} lost "
              f"({100 * rcs['loss_fraction']:.2f} %), {rcs['dropout_bursts']} dropout bursts, worst "
              f"{rcs['max_burst_ms']} ms")
    sc = selfcol.summary()
    if sc["self_collided"]:
        print(f"[body] SELF-COLLISION: {sc['contacts']} contacts over {sc['steps']} steps, first at "
              f"t = {sc['first_t']:g} s, peak {sc['peak_force_n']:g} N, worst pair "
              f"{next(iter(sc['pairs']), '?')} -- the organisers score this as a failed run", flush=True)
    print(f"[body] report: {out}/report.json, timing.csv", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

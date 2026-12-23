"""One evaluation episode, independent of the simulator.

The simulator (MuJoCo for the laptop check, Isaac Sim on the instance) implements the small `Backend` interface; this
file owns everything else: command timeline, observation building and corruption, policy call, action delay, torque
law with the P50 envelope, ground-model forces, pushes, fall detection, dash finish, logging and metrics.

Backend interface (all vectors in POLICY joint order, 16 long):
    reset(spawn_xy, slope_deg, static_friction, dynamic_friction, restitution, mass_err_kg, com_err_m) -> None
    time -> float
    state() -> dict(q, dq, quat_wxyz, ang_vel_world, lin_vel_world, pos, wheel_pos (4,3), wheel_vel (4,3))
    wheel_normal_loads() -> (4,) newtons, or None when the backend cannot measure them
    apply_torque(tau16) -> None
    apply_wheel_wrench(f43, t43) -> None # world-frame forces and torques on the four wheel bodies for the next physics step
    step() -> None                       # one physics step of dt
    add_base_velocity(dv3) -> None       # velocity impulse (push)
    mass -> float
    native_rolling_friction -> bool      # True: the contact applies the rolling resistance (MuJoCo condim 6); the episode adds none
    set_rolling(rr_m) -> None            # (optional) called before reset() with the episode's rolling resistance in metres
    explicit_passive -> bool             # True: the backend has NO joint damping/friction of its own; the episode applies
                                         # the MJCF damping and frictionloss in the torque (Isaac). False: built in (MuJoCo).
"""

from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

from . import actuator, deploy_wrapper, environment, ground, metrics, obs, perturb, scenarios

WHEEL_R = 0.086
WHEEL_W = 0.054
PATCH_L = 0.06                      # assumed contact patch length for the sinkage approximation


def run_episode(backend, policy, c: obs.Contract, limits: actuator.ActuatorLimits, ep: dict, profile_name: str,
                seed: int, run_cfg: dict, field_cfg: dict, record_hook=None, log_hook=None, env=None, post_roll=None,
                wrapper: deploy_wrapper.DeployWrapper | None = None) -> dict:
    dt = float(run_cfg["physics"]["dt"])
    decim = int(run_cfg["physics"]["decimation"])
    policy_dt = dt * decim
    prof = perturb.make_profile(profile_name, seed, c.is_wheel)
    sens = perturb.SensorCorruptor(prof, seed, getattr(c, "deploy_noise", None), c.is_wheel)
    rng = np.random.default_rng(seed + 104729)
    flags = ep["ground_models"]
    env = env if (env is not None and env.any_enabled) else None      # core/environment.py: terrain, surface, air, mud, battery, thermal
    if env is not None:
        env.reset(seed)
        flags = {**flags, **{k: (flags.get(k, False) or v) for k, v in env.ground_models().items()}}
    zmap = ground.build_zone_map(field_cfg, ep["material"], ep["overrides"], seed=seed)
    base_mat = zmap.materials[zmap.mat_index[ep["material"]]]
    dash = field_cfg["dash_track"]
    x0 = dash["x_start_m"] - dash["spawn_back_m"]
    finish_x = dash["x_start_m"] + dash["length_m"]
    x_end = field_cfg["geometry"]["length_m"] / 2 + field_cfg["geometry"]["margin_m"] - 3.0
    omega0 = float(run_cfg.get("rolling_omega0", 0.05))      # rad/s: Coulomb-like smoothing of the rolling-friction torque
    tan_s = math.tan(math.radians(ep["slope_deg"]))

    def slope_z(x, y=0.0):                            # ground height for a field tilted about y through the spawn, or the real terrain
        return tan_s * (x - x0) if (env is None or env.terrain is None) else float(env.ground_z(x, y))

    g_normal = np.array([-tan_s, 0.0, 1.0]) / math.sqrt(1.0 + tan_s ** 2)     # ground normal of the tilted field
    ml_slip = lambda om, vf, sc: environment.slip_friction_scale(environment.slip_ratio(om, WHEEL_R, vf), sc["sliding_ratio"], sc["slip_scale"])  # noqa: E731
    if hasattr(backend, "configure"):
        backend.configure(flags, zmap)
    native_rr = bool(getattr(backend, "native_rolling_friction", False))
    if native_rr and hasattr(backend, "set_rolling"):
        backend.set_rolling(base_mat.rolling_resistance_m * prof.rolling_scale)      # the contact itself applies it
    y0 = dash["y_center_m"] if ep["dash"] else 0.0
    if env is not None and env.surface is not None:
        base_mat = env.material_at(x0, y0)
    mu = base_mat.static_friction * prof.ground_friction_scale
    kw = {} if env is None or env.terrain is None else {"ground_z": float(env.ground_z(x0, y0))}
    payload_kg = float(ep.get("payload_kg", 0.0)) + float(prof.payload_kg)
    total_mass_err = float(prof.mass_err_kg) + payload_kg
    com_err = np.asarray(prof.com_err_m, dtype=np.float64).copy()
    if payload_kg > 0.0:
        com_err[2] += float(ep.get("payload_com_z_m", prof.payload_com_z_m)) * (payload_kg / 10.0)
    backend.reset((x0, y0), ep["slope_deg"], mu,
                  mu * (base_mat.dyn / max(base_mat.static_friction, 1e-9)), base_mat.restitution,
                  total_mass_err, com_err, **kw)
    env_cfg = None if env is None else env.cfg
    wheel_contact = env is not None and (env.surface is not None or env.slip is not None) and hasattr(backend, "set_wheel_contact")
    env_log = {"mu_wheel": [], "mud_kg": [], "tau_scale": [], "wind": [], "ground_z": []}
    policy.reset()
    hist = obs.History(c)
    sens.reset()
    if wrapper is None and run_cfg.get("deploy_wrapper", {}).get("enabled"):
        wrapper = deploy_wrapper.DeployWrapper(c, run_cfg.get("_position_limits"), run_cfg.get("deploy_wrapper"))
    if wrapper is not None:
        wrapper.reset()
    tl = ep["timeline"]
    fell_cfg = run_cfg["fall"]
    max_delay = int(round((prof.action_delay_s + prof.action_jitter_s) / dt)) + 2
    tdelay = perturb.DelayLine(max_delay, 16)
    if run_cfg.get("obs_delay_quantisation", "none") == "policy_step":
        # sim2real-bench rounds the observation delay to whole policy steps (sim.py:397): 0-10 ms becomes 0 steps
        n_obs_delay = int(round(prof.obs_delay_s / policy_dt)) * decim
    else:
        n_obs_delay = int(round(prof.obs_delay_s / dt))              # physical: the real delay at physics resolution (dt)
    n_imu_delay = n_obs_delay + int(round(prof.imu_delay_extra_s / dt))
    state_ring: deque = deque(maxlen=max(n_obs_delay, n_imu_delay) + 1)
    last_action = np.zeros(16)
    targets = np.where(c.is_wheel, 0.0, c.default.copy())
    last_tau = np.zeros(16)
    tau_prev = np.zeros(16)
    dq_filt = np.zeros(16)
    prev_lin_vel = None
    step_overruns = 0
    pushes = sorted(tl["pushes"])
    pi = 0
    t_in_zone = np.zeros(4)
    logs = {k: [] for k in ("t", "cmd", "v_body", "tilt", "roll_deg", "pitch_deg", "height", "power", "regen_power", "dist", "x", "y",
                            "action_abs", "sat", "tau", "action", "slip", "wheel_speed", "wheel_z", "q", "compute_ms", "grf_bw")}
    rows = []
    fell, finished = False, False
    n_pol = int(math.ceil(tl["total_s"] / policy_dt))
    # Recording rule (user, 2026-12-02): never cut a video at the moment of the event. After a FALL keep going `after_fall_s` (5 s);
    # after the finish line command a stop and keep going until the robot is at rest. Only while a recording is active
    # (post_roll() is True), so unrecorded runs are unchanged. Metrics are taken at the event, the extra rows are only logged.
    rc = run_cfg.get("record", {})
    brake_after_finish = bool(run_cfg.get("brake_after_finish", False))
    after_fall_s, stop_timeout_s = float(rc.get("after_fall_s", 5.0)), float(rc.get("stop_timeout_s", 15.0))
    stop_speed, stop_hold_s = float(rc.get("stop_speed_mps", 0.15)), float(rc.get("stop_hold_s", 1.0))
    x_hard_end = float(rc.get("stop_x_limit_m", x_end + 2.0))   # the ground ends 3 m beyond x_end: never drive off it while stopping
    stop_cmd = np.asarray(rc.get("stop_cmd", [0.0, 0.0, 0.0]), dtype=np.float64)
    if post_roll is not None:
        n_pol += int(math.ceil(max(after_fall_s, stop_timeout_s) / policy_dt))
    elif ep["dash"] and brake_after_finish:
        n_pol += int(math.ceil(stop_timeout_s / policy_dt))
    post, n_event, fell_after_finish, post_reason = None, None, False, None
    x_start = None
    for k in range(n_pol):
        t = backend.time
        s = backend.state()
        if x_start is None:
            x_start = float(s["pos"][0])
        cmd = np.asarray(scenarios.command_at(tl, t))
        # fall / end conditions (checked on the true state)
        quat = s["quat_wxyz"]
        g_true = obs.projected_gravity(quat)
        tilt = metrics.tilt_deg_from_gravity(g_true)
        is_down = metrics.is_fall(tilt, float(s["pos"][2]) - slope_z(s["pos"][0], s["pos"][1]), fell_cfg["tilt_deg"], fell_cfg["min_height_m"])
        crossed = ep["dash"] and tl["finish_gated"] and tl["finish_gated"][0] <= t and s["pos"][0] >= finish_x
        if post is None:
            if is_down:
                fell = True
                if post_roll is not None and post_roll():
                    post, n_event = {"kind": "fall", "t_end": t + after_fall_s}, len(logs["t"])
                else:
                    break
            elif crossed:
                finished = True
                if brake_after_finish or (post_roll is not None and post_roll()):
                    post, n_event = {"kind": "finish", "t_end": t + stop_timeout_s, "still": 0.0}, len(logs["t"])
                else:
                    break
            elif s["pos"][0] > x_end:
                finished = True
                break
        elif post["kind"] == "finish":
            if is_down:                                    # fell while braking after the line: the dash still counts as finished
                post, fell_after_finish = {"kind": "fall", "t_end": t + after_fall_s}, True
            else:
                post["still"] = post["still"] + policy_dt if float(np.hypot(*s["lin_vel_world"][:2])) < stop_speed else 0.0
                if post["still"] >= stop_hold_s:
                    post_reason = "stopped"
                    break
                if t >= post["t_end"] or s["pos"][0] >= x_hard_end:
                    post_reason = "timeout" if t >= post["t_end"] else "end_of_ground"
                    break
        if post is not None and post["kind"] == "fall" and t >= post["t_end"]:
            post_reason = "after_fall"
            break
        if post is not None and post["kind"] == "finish":
            cmd = stop_cmd.copy()                          # stop: the stop command after the line (zero unless configured)
        if wrapper is not None:
            cmd = wrapper.filter_command(t, cmd)
            wrapper.check_tilt(tilt)
        while pi < len(pushes) and pushes[pi][0] <= t + 1e-9:
            backend.add_base_velocity(np.asarray(pushes[pi][1]))
            pi += 1
        # observation from the (possibly delayed) 1 kHz state ring, then sensor effects
        state_ring.append(s)
        idx_j = max(0, len(state_ring) - 1 - n_obs_delay)
        idx_i = max(0, len(state_ring) - 1 - n_imu_delay)
        so = state_ring[idx_j]
        si = state_ring[idx_i]
        w_b = obs.world_to_body(si["quat_wxyz"], si["ang_vel_world"])
        lin_accel_b = None
        if prev_lin_vel is not None and prof.imu_accel_leak > 0.0:
            a_world = (np.asarray(si["lin_vel_world"], dtype=np.float64) - prev_lin_vel) / policy_dt
            lin_accel_b = obs.world_to_body(si["quat_wxyz"], a_world)
        prev_lin_vel = np.asarray(si["lin_vel_world"], dtype=np.float64).copy()
        w_b, g_o, q_o, dq_o = sens(w_b, obs.projected_gravity(si["quat_wxyz"]), so["q"], so["dq"],
                                   lin_accel_b=lin_accel_b, tau=last_tau)
        frame = obs.build_frame(c, cmd, w_b, g_o, q_o, dq_o, last_action)
        ob_ = hist.push(frame)
        t_inf0 = time.perf_counter()
        overrun = prof.step_overrun_prob > 0.0 and k > 0 and rng.random() < prof.step_overrun_prob
        if overrun:
            step_overruns += 1
            raw = last_action.copy()
            comp_ms = (time.perf_counter() - t_inf0) * 1e3
        else:
            raw_act = policy.act(ob_)
            comp_ms = (time.perf_counter() - t_inf0) * 1e3
            if wrapper is not None:
                raw_act = wrapper.filter_raw_action(raw_act)
            raw = np.clip(raw_act, -c.raw_clip, c.raw_clip)
            if getattr(policy, "debug_all", False):
                logs.setdefault("obs", []).append(np.asarray(ob_, dtype=np.float32).copy())      # the policy input of this step (diagnostic)
            if hasattr(policy, "debug"):
                for k_, v_ in policy.debug().items():
                    logs.setdefault("pol_" + k_, []).append(v_)
            last_action = raw.copy()
            targets = obs.action_to_targets(c, raw)
            if wrapper is not None:
                targets = wrapper.filter_targets(targets)
        jit = rng.uniform(-prof.action_jitter_s, prof.action_jitter_s) if prof.action_jitter_s else 0.0
        n_delay = max(int(round((prof.action_delay_s + jit) / dt)), 0)
        power_acc, regen_acc, sat_acc = 0.0, 0.0, 0.0
        loads = backend.wheel_normal_loads()
        env_scale = 1.0                                  # battery / thermal scale of the environment, held for the policy step
        env_mats = [None] * 4
        dz_fresh = None
        if env is not None:
            Rb = obs.quat_to_rot_wxyz(quat)
            wxy = np.asarray(s["wheel_pos"])[:, :2]
            if env.surface is not None:
                env_mats = [env.material_at(*wxy[i]) for i in range(4)]
            if env.soil is not None:
                loads_soil = loads if loads is not None else np.full(4, backend.mass * 9.81 / 4.0)
                _, dz_fresh = env.soil.step(policy_dt, wxy, loads_soil, env_mats, WHEEL_W, PATCH_L)
            if env.mud is not None:
                wspd_w = np.array([np.hypot(*np.asarray(s["wheel_vel"][i])[:2]) for i in range(4)])
                env.mud.step(policy_dt, wspd_w, s["dq"][c.is_wheel], [env.surface.sample(*wxy[i])[1] for i in range(4)])
            if env.air is not None:
                env.air.step(policy_dt)
            env_scale = env.torque_scale()
            if wheel_contact:
                mus, ks, cs = np.zeros(4), np.zeros(4), np.zeros(4)
                for i in range(4):
                    m_i = env_mats[i] or base_mat
                    mus[i] = m_i.static_friction * prof.ground_friction_scale
                    if env.slip is not None:
                        v_f = float(Rb[:, 0] @ np.asarray(s["wheel_vel"][i]))
                        mus[i] *= ml_slip(float(s["dq"][c.is_wheel][i]), v_f, env.slip)
                    if flags.get("compliant_contact"):
                        ks[i], cs[i] = m_i.compliant_stiffness, m_i.compliant_damping
                backend.set_wheel_contact(mus, ks, cs)
                env_log["mu_wheel"].append(mus.copy())
            env_log["mud_kg"].append(env.mud.kg.copy() if env.mud is not None else np.zeros(4))
            env_log["tau_scale"].append(float(np.mean(env_scale)))
            env_log["wind"].append(env.air.wind.copy() if env.air is not None else np.zeros(3))
            env_log["ground_z"].append(float(env.ground_z(s["pos"][0], s["pos"][1])))
        mech_acc, loss_acc = 0.0, np.zeros(16)
        has_env_battery = env is not None and env.battery is not None
        lpf_alpha = (2.0 * math.pi * prof.pd_vel_lpf_hz * dt) / (1.0 + 2.0 * math.pi * prof.pd_vel_lpf_hz * dt) if prof.pd_vel_lpf_hz > 0.0 else 1.0
        lag_alpha = dt / (prof.torque_lag_s + dt) if prof.torque_lag_s > 0.0 else 1.0
        for sub in range(decim):
            tdelay.push(targets)
            tg = tdelay.get(n_delay)
            if sub:
                ss = backend.state()
                if state_ring.maxlen > 1:
                    state_ring.append(ss)
                if loads is not None:
                    loads = backend.wheel_normal_loads()
            else:
                ss = s
            q, dq = ss["q"], ss["dq"]
            q_pd = np.round(q / prof.joint_pos_quant) * prof.joint_pos_quant if prof.joint_pos_quant > 0.0 else q
            if lpf_alpha < 1.0:
                dq_filt = (1.0 - lpf_alpha) * dq_filt + lpf_alpha * dq
                dq_pd = dq_filt
            else:
                dq_pd = dq
            if wrapper is not None and wrapper.tripped:
                tau = wrapper.safe_torque(dq_pd)
            else:
                tau = actuator.torque_law(q_pd, dq_pd, tg, c.kp * prof.kp_scale, c.kd * prof.kd_scale, c.is_wheel,
                                          backlash_rad=prof.backlash_rad)
            if lag_alpha < 1.0:
                tau_prev = (1.0 - lag_alpha) * tau_prev + lag_alpha * tau
                tau = tau_prev
            if getattr(backend, "explicit_passive", False):
                # PhysX joint damping/friction are not MuJoCo's: apply the MJCF values (damping, frictionloss) here
                tau = tau - c.passive_damping * dq - c.passive_friction * np.tanh(dq / 0.05)
            tau = tau - prof.extra_damping * dq - prof.extra_friction * np.tanh(dq / 0.05)
            prof_scale = prof.strength if has_env_battery else prof.torque_scale(backend.time)
            tau = limits.clip(tau, dq, prof_scale * env_scale)
            f_w = np.zeros((4, 3))
            t_w = np.zeros((4, 3))
            for wi in range(4):
                jidx = 3 + 4 * wi
                wpos = ss["wheel_pos"][wi]
                mat = env_mats[wi] if env_mats[wi] is not None else zmap.material_at(*wpos[:2])
                rr_m = mat.rolling_resistance_m * prof.rolling_scale
                if env is not None and env.mud is not None:
                    rr_m += env_cfg["mud"]["rolling_m_per_kg"] * float(env.mud.kg[wi])
                    f_w[wi][2] -= float(env.mud.kg[wi]) * 9.81                 # the mud the wheel carries
                gn = g_normal if (env is None or env.terrain is None) else env.ground_normal(*wpos[:2])
                if loads is not None:
                    N = float(loads[wi])
                else:
                    clearance = float(wpos[2]) - slope_z(wpos[0], wpos[1]) - WHEEL_R
                    N = 0.0 if clearance > 0.015 else backend.mass * 9.81 / 4.0
                if not native_rr and N > 0.0:      # PhysX (and condim-3 MuJoCo): apply rolling resistance on wheel axle only when in contact
                    tau[jidx] += ground.rolling_resistance_torque(rr_m, N, dq[jidx], omega0)
                v = ss["wheel_vel"][wi]
                t_in_zone[wi] = t_in_zone[wi] + dt if (mat.viscous_drag or mat.suction) else 0.0
                if N > 0.0 and flags["viscous_drag"] and mat.viscous_drag:
                    cap = None if env_cfg is None else env_cfg["mud"]["viscous_max_load_fraction"] * N      # N = this wheel's normal load
                    f_w[wi] += ground.viscous_drag_force(mat.viscous_drag, v * np.array([1, 1, 0]), cap)
                if N > 0.0 and flags["suction"] and mat.suction:
                    f_w[wi] += ground.suction_force(mat.suction, t_in_zone[wi], mat.suction_tau_s, v * np.array([1, 1, 0]))
                if N > 0.0 and flags["sinkage"] and mat.sinkage_k:
                    if dz_fresh is not None:
                        z_s = float(dz_fresh[wi])
                        r = float(WHEEL_W * mat.sinkage_k * z_s ** (mat.sinkage_n + 1) / (mat.sinkage_n + 1)) if z_s > 0.0 else 0.0
                    else:
                        r = ground.compaction_resistance(N, WHEEL_W, PATCH_L, mat.sinkage_k, mat.sinkage_n, mat.sinkage_max_m)
                    sp = float(np.hypot(v[0], v[1]))
                    f_w[wi][:2] += -r * np.array(v[:2]) / max(sp, 0.1)
            last_tau = tau.copy()
            backend.apply_torque(tau)
            backend.apply_wheel_wrench(f_w, t_w)
            if env is not None and env.air is not None and hasattr(backend, "apply_base_force"):
                backend.apply_base_force(env.air.force(ss["lin_vel_world"]))
            backend.step()
            p_inst = tau * dq
            power_acc += float(np.sum(np.maximum(p_inst, 0.0)))
            regen_acc += float(np.sum(np.maximum(-p_inst, 0.0)))
            mech_acc += float(np.sum(np.maximum(p_inst, 0.0)))
            if env is not None and (env.thermal is not None or env.battery is not None):
                loss_acc += env_cfg["battery"]["copper_loss_W_per_Nm2"] * tau ** 2
            lo_, hi_ = limits.bounds(dq, prof_scale * env_scale)
            sat_acc += float(np.mean((tau >= hi_ - 1e-9) | (tau <= lo_ + 1e-9)))
        if env is not None:
            if env.battery is not None:
                env.battery.step(policy_dt, mech_acc / decim, float(np.sum(loss_acc)) / decim)
            if env.thermal is not None:
                env.thermal.step(policy_dt, loss_acc / decim)
        R = obs.quat_to_rot_wxyz(quat)
        v_lin_b = R.T @ s["lin_vel_world"]
        w_body_true = R.T @ s["ang_vel_world"]
        v_body = np.array([v_lin_b[0], v_lin_b[1], w_body_true[2]])           # (vx, vy, yaw rate), the command's frame
        roll_d, pitch_d, _ = metrics.rpy_deg_from_quat_wxyz(quat)
        logs["t"].append(t); logs["cmd"].append(cmd.copy()); logs["v_body"].append(v_body.copy())
        logs["tilt"].append(tilt); logs["roll_deg"].append(roll_d); logs["pitch_deg"].append(pitch_d)
        logs["height"].append(float(s["pos"][2])); logs["power"].append(power_acc / decim)
        logs["regen_power"].append(regen_acc / decim)
        logs["compute_ms"].append(comp_ms)
        logs["grf_bw"].append(float(np.sum(loads) / (backend.mass * 9.81)) if loads is not None else float("nan"))
        logs["dist"].append(float(s["pos"][0]) - x_start); logs["x"].append(float(s["pos"][0]))
        logs["y"].append(float(s["pos"][1])); logs["action_abs"].append(float(np.mean(np.abs(raw)))); logs["sat"].append(sat_acc / decim)
        wspd = s["dq"][c.is_wheel]                                          # rad/s, wheel joints
        v_fwd = float(v_body[0])
        ref = max(abs(float(np.mean(wspd)) * WHEEL_R), abs(v_fwd), 0.5)
        logs["slip"].append((float(np.mean(wspd)) * WHEEL_R - v_fwd) / ref)   # >0: wheels spin faster than the ground speed
        logs["wheel_speed"].append(wspd.copy()); logs["wheel_z"].append(np.asarray(s["wheel_pos"])[:, 2].copy()); logs["q"].append(np.asarray(s["q"]).copy()); logs["tau"].append(tau.copy()); logs["action"].append(raw.copy())
        if record_hook:
            record_hook(backend, t)
        if log_hook:
            log_hook(k, t, cmd, s, raw, tau)
    arr = {k: np.asarray(v) for k, v in logs.items()}
    for k in [k for k in arr if k.startswith("pol_")]:
        arr[k] = arr[k][: len(arr["t"])]                 # the policy is queried before the step is logged: drop a trailing extra sample
    if env is not None:
        for k, v in env_log.items():
            if len(v) == len(arr["t"]) and len(v):
                arr["env_" + k] = np.asarray(v)
    if len(arr["t"]) == 0:
        shape = {"cmd": 3, "v_body": 3, "tau": 16, "action": 16, "wheel_speed": 4}
        arr = {k: np.zeros((1, shape[k])) if k in shape else np.zeros(1) for k in logs}
    n_all = len(arr["t"])
    n_m = n_all if n_event is None else max(min(n_event, n_all), 1)
    arr["fell"] = fell
    arr["fell_flag"] = np.zeros(n_all, dtype=bool)
    if fell and n_all:
        arr["fell_flag"][n_m - 1] = True
    if n_event is not None:
        arr["post_start_idx"] = n_m
    arr_m = {k: (v[:n_m] if (isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n_all) else v) for k, v in arr.items()}
    m = metrics.episode_metrics(arr_m, backend.mass, lane_width_m=float(dash["lane_width_m"]) if ep["dash"] else None)
    m["mean_abs_wheel_slip"] = float(np.mean(np.abs(arr_m["slip"]))) if len(arr_m["slip"]) else 0.0
    if n_event is not None:
        m.update({"post_roll_s": float(arr["t"][-1] - arr["t"][n_m - 1]), "post_roll_reason": post_reason, "fell_after_finish": fell_after_finish})
    m.update({"finished_course": finished, "scenario": ep["scenario"], "label": ep["label"], "profile": profile_name,
              "seed": seed, "material": ep["material"], "overrides": ep["overrides"], "slope_deg": ep["slope_deg"],
              "ground_models": {k: v for k, v in flags.items() if v},
              "torque_saturation_frac": float(np.mean(arr_m["sat"])) if len(arr_m["sat"]) else 0.0})
    if env is not None:
        e = {"on": [k for k, v in env.describe().items() if v is True]}
        if "env_mu_wheel" in arr_m:
            e["mu_wheel_mean"], e["mu_wheel_min"] = float(arr_m["env_mu_wheel"].mean()), float(arr_m["env_mu_wheel"].min())
        if "env_mud_kg" in arr_m:
            e["mud_kg_max"] = float(arr_m["env_mud_kg"].max())
        if "env_tau_scale" in arr_m:
            e["torque_scale_min"] = float(arr_m["env_tau_scale"].min())
        m["environment"] = e
    m["perturbation"] = perturb.describe(prof)
    if fell and len(arr_m["t"]):
        i = len(arr_m["t"]) - 1
        w = slice(max(0, i - 50), i + 1)                                    # the last second before the fall
        fr = {"t_s": float(arr_m["t"][i]), "x_m": float(arr_m["x"][i]), "y_m": float(arr_m["y"][i]),
              "command_vx_vy_wz": [float(x) for x in arr_m["cmd"][i]], "body_vel_xyz_mps": [float(x) for x in arr_m["v_body"][i]],
              "tilt_deg": float(arr_m["tilt"][i]), "tilt_deg_1s_before": float(arr_m["tilt"][max(0, i - 50)]),
              "torque_saturation_last_1s": float(np.mean(arr_m["sat"][w])), "wheel_slip_last_1s": float(np.mean(arr_m["slip"][w])),
              "seconds_since_command_started": float(arr_m["t"][i] - next((a for a, b, cm in tl["cmds"] if any(cm) and a <= arr_m["t"][i] < b), 0.0))}
        if env is not None:
            x_, y_ = fr["x_m"], fr["y_m"]
            n_ = env.ground_normal(x_, y_)
            fr["ground"] = {"height_m": float(env.ground_z(x_, y_)), "slope_deg": float(np.degrees(np.arccos(np.clip(float(np.asarray(n_).ravel()[2]), -1, 1))))}
            if env.surface is not None:
                mo, mu_, nz = env.surface.sample(x_, y_)
                mat_ = env.surface.material_at(x_, y_, env_cfg["mud"] if env_cfg else None)
                fr["surface_at_fall"] = {"moisture": mo, "mud_amount": mu_, "mu_noise": nz, "mu": mat_.static_friction,
                                         "rolling_resistance_m": mat_.rolling_resistance_m, "contact_stiffness_N_per_m": mat_.compliant_stiffness,
                                         "sinkage_max_m": mat_.sinkage_max_m, "mud_drag_Ns_per_m": mat_.viscous_drag, "mud_suction_N": mat_.suction}
            for k_, nm in (("env_mu_wheel", "wheel_mu_now"), ("env_mud_kg", "mud_on_wheels_kg"), ("env_wind", "wind_mps_xyz"), ("env_tau_scale", "torque_scale_battery_thermal")):
                if k_ in arr_m:
                    v = np.asarray(arr_m[k_][i]); fr[nm] = [float(z) for z in v.ravel()] if v.ndim else float(v)
        m["fall_report"] = fr
    if ep["dash"]:
        m["dash_time_s"] = float(arr_m["t"][-1]) - float(tl["finish_gated"][0]) if finished else None
    return {"metrics": m, "log": arr}

"""The organisers' physics for our probes (rule R1-org): their starter-kit simulator, extended only with inputs.

Everything that decides the physics is THEIR code, imported from a read-only shadow of the starter kit (path in the
local setting ORG_STARTER, shadow built with the organisers' tool, setting ORG_TOOL_PKG): scene files (`_scene_builder`), model
loading and the payload mount (`_scene_load`), the policy runtime and deploy-file handling (`build_runtime`), the
DC-motor actuator law (`_actuator`), the observation build with history backfill, the physics-rate PD/damping torque
law and the reset. `rollout` below is their evaluation script's `rollout` loop (module named by the setting ORG_ROBOT_TAG) with four additions:
  1. the command can change over time (segments) or come from a driver (lane offset and heading -> yaw command);
  2. external pushes (force on the base for a duration, via xfrc_applied, as their sim2sim driver does);
  3. the payload can sit anywhere in the base frame (their loader mounts it at x = y = 0 only);
  4. extra ground: friction patches, grass-like heightfields and obstacle boxes, with the organisers' contact
     semantics (condim 6: rolling and torsional friction act, as with the robot file's wheel).
The loop stops on a fall (tilt > 70 deg, the competition rule) or a lane exit, and logs what the probes need.

Calibration against their own script: `python -m copykit.orgsim --calibrate <final.pt>`.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

_M = {}
TILT_FALL = math.radians(70.0)


def _tag() -> str:
    """Robot suffix of the organisers' script names (eval_policy_<tag>.py, sim2sim_mujoco_<tag>.py), from the setting ORG_ROBOT_TAG."""
    t = os.environ.get("ORG_ROBOT_TAG")
    if not t:
        raise SystemExit("set ORG_ROBOT_TAG (see sim/README.md)")
    return t


def shadow_dir() -> Path:
    d = Path(os.environ.get("ORG_SHADOW", Path(__file__).resolve().parents[1] / "runs" / "org_shadow"))
    if not (d / "scripts" / f"eval_policy_{_tag()}.py").exists():
        starter = os.environ.get("ORG_STARTER")
        if not starter:
            raise SystemExit("set ORG_STARTER (local.env) to the starter kit folder")
        import importlib
        shadow_starter = importlib.import_module(os.environ["ORG_TOOL_PKG"] + ".orgcheck").shadow_starter   # read-only view: scripts copied, assets symlinked
        shadow_starter(Path(starter), d)
    return d


def _mods():
    if not _M:
        d = shadow_dir()
        sys.path.insert(0, str(d / "scripts"))
        import mujoco
        import importlib
        E = importlib.import_module(f"eval_policy_{_tag()}")
        drv = importlib.import_module(f"sim2sim_mujoco_{_tag()}")
        import _scene_builder as SB
        _M.update(E=E, drv=drv, SB=SB, mujoco=mujoco)
    return _M


def load_policy(policy_path: str):
    import torch
    from copykit.actuator_curve import wrap_runtime_actuator
    torch.set_num_threads(1)        # one thread per worker: 14 workers x default threads overloaded 16 cores (load 100)
    torch.set_num_interop_threads(1) if torch.get_num_interop_threads() != 1 else None
    E = _mods()["E"]
    act = argparse.Namespace(actuator_model="auto", actuator_report=False)
    rt = E.build_runtime(Path(policy_path).stem, policy_path, None, False, None, actuator_args=act)
    return wrap_runtime_actuator(rt)


def build_model(payload=None, ground=None):
    """payload: (mass kg, (x, y, z) base frame) or None. ground: dict with 'patches' [(x0, x1, y0, y1, mu)],
    'hfields' [(x0, x1, y0, y1, heights (ny, nx) m, mu)], 'boxes' [(x0, x1, y0, y1, top, mu)] or None."""
    m = _mods()
    mj, E, SB = m["mujoco"], m["E"], m["SB"]
    import fcntl
    # their resolve_scene rewrites the scene file; parallel workers raced (one parsed an empty file): lock it
    with open(shadow_dir() / ".scene.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        path = SB.resolve_scene(E.terrain_to_token("flat", 0.08, 0.06))
        spec = mj.MjSpec.from_file(str(path))
        fcntl.flock(lk, fcntl.LOCK_UN)
    if payload:
        mass, pos = payload
        body = spec.body("base").add_body(name="eval_payload", pos=[float(v) for v in pos])
        g = body.add_geom(name="eval_payload_geom", type=mj.mjtGeom.mjGEOM_BOX, size=[0.10, 0.08, 0.05],
                          contype=0, conaffinity=0, rgba=[0.9, 0.4, 0.1, 1.0])
        g.mass = float(mass)
    if ground:
        wb = spec.worldbody
        def fr(mu):
            return [float(mu), 0.02, 0.01]          # the robot file's torsional / rolling values
        for i, (x0, x1, y0, y1, mu) in enumerate(ground.get("patches", [])):
            g = wb.add_geom(name=f"patch{i}", type=mj.mjtGeom.mjGEOM_BOX,
                            pos=[(x0 + x1) / 2, (y0 + y1) / 2, -0.0045], size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.005])
            g.friction = fr(mu); g.condim = 6; g.priority = 2
        for i, (x0, x1, y0, y1, H, mu) in enumerate(ground.get("hfields", [])):
            H = np.asarray(H, dtype=np.float64)
            top = max(float(H.max()), 1e-4)
            hf = spec.add_hfield(name=f"hf{i}", size=[(x1 - x0) / 2, (y1 - y0) / 2, top, 0.01],
                                 nrow=H.shape[0], ncol=H.shape[1], userdata=(H / top).ravel().tolist())
            g = wb.add_geom(name=f"hfield{i}", type=mj.mjtGeom.mjGEOM_HFIELD, hfieldname=hf.name,
                            pos=[(x0 + x1) / 2, (y0 + y1) / 2, 0.0005])
            g.friction = fr(mu); g.condim = 6; g.priority = 2
        for i, (x0, x1, y0, y1, top, mu) in enumerate(ground.get("boxes", [])):
            g = wb.add_geom(name=f"obstacle{i}", type=mj.mjtGeom.mjGEOM_BOX,
                            pos=[(x0 + x1) / 2, (y0 + y1) / 2, top / 2], size=[(x1 - x0) / 2, (y1 - y0) / 2, top / 2])
            g.friction = fr(mu); g.condim = 6; g.priority = 2
    model = spec.compile()
    return model


class Log:
    def __init__(self, steps, termination):
        self.steps, self.termination = steps, termination


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _rpy(R):
    roll = math.atan2(R[2, 1], R[2, 2])
    pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def rollout(model, data, rt, idx, segs, pushes=(), driver=None, dash=False, lane_half=2.5, stop_s=6.0,
            cmd_fn=None, on_step=None, log=True):
    """segs: [(duration s, vx, wz)]. driver(y, yaw) -> wz replaces the segment's wz while vx > 0.
    pushes: [(t s, (fx, fy, fz) N, duration s)]. dash: switch to a zero command for stop_s once x >= 100 m.
    cmd_fn(t, pos, yaw) -> (vx, vy, wz) replaces the command (live driving, copykit.drive); on_step(model, data) runs
    after every physics step and ends the rollout when it returns False; log=False keeps no log. Defaults: unchanged."""
    m = _mods()
    mj, E, drv = m["mujoco"], m["E"], m["drv"]
    NUM_JOINTS, WHEEL_COLS = E.NUM_JOINTS, E.WHEEL_COLS
    import torch
    sim_dt = model.opt.timestep
    decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    duration = float(sum(s[0] for s in segs))
    max_steps = int(duration / sim_dt)
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_idx_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_idx_arr = np.asarray(idx.dof_idx, dtype=int)
    pose_cmd = rt.cmd_pose
    # A stateful exported policy (generator phase, speed reference, launch latch, histories) keeps its state from
    # one rollout to the next: this loop, like the organisers' battery it copies, loads the policy once and never
    # resets it. DARK_ORG_RESET=1 resets it before every rollout (clean, order-independent numbers for diagnosis).
    # Default 0 = the organisers' behaviour; use it with one worker for a reproducible carry-over gate.
    if os.environ.get("DARK_ORG_RESET", "0") == "1" and rt.kind != "mlp" and hasattr(rt.policy, "reset"):
        rt.policy.reset()
    # --- their reset, verbatim
    mj.mj_resetData(model, data)
    data.qpos[idx.floating_base_qadr + 2] = rt.spawn_z
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 3] = 1.0; data.qpos[qadr + 4] = 0.0; data.qpos[qadr + 5] = 0.0; data.qpos[qadr + 6] = 0.0
    for i in range(NUM_JOINTS):
        data.qpos[idx.qpos_idx[i]] = rt.default_joint_pos[i]
    mj.mj_forward(model, data)
    obs_history = np.zeros(rt.num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    targets = rt.default_joint_pos.copy()
    for i in range(NUM_JOINTS):
        if rt.per_joint_kind[i] == "velocity":
            targets[i] = 0.0
    ctrl_targets = targets
    edges = np.cumsum([s[0] for s in segs])
    L = {k: [] for k in ("t", "base_pos", "true_lin_vel_b", "true_ang_vel_b", "true_rpy", "cmd", "action_raw", "obs_q",
                         "true_dq", "tau_ratio", "tau")}
    term = "completed" if dash else "timeout"
    stop_at = None
    cmd_vel = np.zeros(3, dtype=np.float32)
    step = 0
    while step < max_steps:
        t = data.time
        if step % decimation == 0:
            jpos = np.array([data.qpos[idx.qpos_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            jvel = np.array([data.qvel[idx.dof_idx[i]] for i in range(NUM_JOINTS)], dtype=np.float32)
            rot = drv._rot_from_quat(data.xquat[idx.base_id])
            proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
            lin_vel = drv.root_link_lin_vel_b(data, idx.base_id, rot)
            pos = data.xpos[idx.base_id].copy()
            roll, pitch, yaw = _rpy(rot)
            # --- command (addition 1)
            k = int(np.searchsorted(edges, t, side="right"))
            vx, wz = (0.0, 0.0) if k >= len(segs) else (float(segs[k][1]), float(segs[k][2]))
            vy = float(segs[k][3]) if k < len(segs) and len(segs[k]) > 3 else 0.0   # optional strafe command
            if dash and stop_at is None and pos[0] >= 100.0:
                stop_at = t
            if stop_at is not None:
                vx, wz, vy = 0.0, 0.0, 0.0
                if t - stop_at >= stop_s:
                    break
            elif driver is not None and vx > 0.0:
                wz = float(driver(float(pos[1]), yaw))
            if cmd_fn is not None:
                vx, vy, wz = (float(c) for c in cmd_fn(float(t), pos, yaw))
            cmd_vel = np.array([vx, vy, wz], dtype=np.float32)
            # --- their observation build, verbatim
            joint_pos_rel = jpos - rt.default_joint_pos
            for j in WHEEL_COLS:
                joint_pos_rel[j] = 0.0
            jvel_for_obs = jvel[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel
            def _term(name, raw, scale=1.0):
                clip = rt.term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale
            parts = [_term("velocity_commands", cmd_vel), _term("base_ang_vel", ang_vel, rt.ang_vel_scale),
                     _term("projected_gravity", proj_grav), _term("joint_pos_rel", joint_pos_rel),
                     _term("joint_vel_rel", jvel_for_obs, rt.joint_vel_scale), _term("last_action", last_action)]
            if rt.has_pose_cmd:
                parts.append(_term("pose_commands", pose_cmd))
            current_obs = np.concatenate(parts).astype(np.float32)
            if not history_primed and rt.backfill_history:
                obs_history = np.tile(current_obs, rt.num_obs_history // rt.num_one_step_obs)
            else:
                obs_history = np.concatenate([current_obs, obs_history[: rt.num_obs_history - rt.num_one_step_obs]])
            history_primed = True
            if not rt.is_v2:
                obs_history = np.clip(obs_history, -100.0, 100.0)
            obs_history = obs_history.astype(np.float32)
            net_in = drv._policy_input(obs_history, rt.history_layout, rt.num_one_step_obs, rt.has_pose_cmd)
            with torch.no_grad():
                obs_t = torch.from_numpy(net_in).unsqueeze(0)
                a = rt.policy.act_inference(obs_t) if rt.kind == "mlp" else rt.policy(obs_t)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)
            if not np.all(np.isfinite(actions)):
                actions = np.zeros(NUM_JOINTS, dtype=np.float32)
            if rt.raw_action_clip is not None:
                actions = np.clip(actions, -rt.raw_action_clip, rt.raw_action_clip)
            last_action = actions.copy()
            for a_ in range(NUM_JOINTS):
                j = int(rt.action_to_joint[a_])
                if rt.per_joint_kind[j] == "position":
                    raw_t = float(rt.default_joint_pos[j]) + float(actions[a_]) * float(rt.per_joint_scale[j])
                else:
                    raw_t = float(actions[a_]) * float(rt.per_joint_scale[j])
                targets[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))
            ctrl_targets = targets
            tau_des = np.where(pos_mask, rt.kp * (targets - jpos) + rt.kd * (-jvel), rt.kd * (targets - jvel))
            tau_app, lo, hi = rt.actuator.clip(tau_des, jvel)
            lim = np.where(tau_app >= 0, np.abs(hi), np.abs(lo))
            ratio = np.where(lim > 1e-9, np.abs(tau_app) / np.maximum(lim, 1e-9), 0.0)
            # --- log (addition)
            if log:
              L["t"].append(float(t)); L["base_pos"].append(pos); L["true_lin_vel_b"].append(np.asarray(lin_vel, float))
              L["true_ang_vel_b"].append(ang_vel.astype(float)); L["true_rpy"].append((roll, pitch, yaw))
              L["cmd"].append(cmd_vel.astype(float)); L["action_raw"].append(actions.astype(float)); L["obs_q"].append(jpos.astype(float))
              L["true_dq"].append(jvel.astype(float)); L["tau_ratio"].append(ratio.astype(float))
              L["tau"].append(np.asarray(tau_app, dtype=float))
            # --- stop conditions (addition): the competition's fall rule, a lane exit in a dash
            tilt = math.acos(max(-1.0, min(1.0, -float(proj_grav[2]))))
            if not np.isfinite(pos).all():
                term = "sim_unstable"; break
            if tilt > TILT_FALL:
                term = "tilt"; break
            if dash and abs(pos[1]) > lane_half:
                term = "lane_exit"; break
        # --- pushes (addition 2)
        data.xfrc_applied[idx.base_id, :] = 0.0
        for (tp, f, dur) in pushes:
            if tp <= t < tp + dur:
                data.xfrc_applied[idx.base_id, :3] += np.asarray(f, dtype=float)
        # --- their physics-rate torque law, verbatim
        q_step = data.qpos[qpos_idx_arr]
        dq_step = data.qvel[dof_idx_arr]
        tau_step_des = np.where(pos_mask, rt.kp * (ctrl_targets - q_step) + rt.kd * (-dq_step),
                                rt.kd * (ctrl_targets - dq_step))
        tau_step = rt.actuator.clip(tau_step_des, dq_step)[0]
        for i in range(NUM_JOINTS):
            if idx.act_idx[i] >= 0 and np.isfinite(tau_step[i]):
                data.ctrl[idx.act_idx[i]] = tau_step[i]
        mj.mj_step(model, data)
        step += 1
        if on_step is not None and on_step(model, data) is False:
            term = "user_stop"; break
    steps = {k: np.asarray(v, dtype=float) for k, v in L.items()}
    return Log(steps, term)


def run_job(rt, job: dict) -> Log:
    """One probe job (copykit.probes format) in the organisers' physics."""
    E, mj = _mods()["E"], _mods()["mujoco"]
    payload = (10.0, tuple(job.get("payload_pos", (0.0, 0.0, 0.07)))) if job.get("payload") else None
    ground = None
    if job.get("field_seed") is not None:
        from copykit.gate_course import field_ground
        ground = field_ground(int(job["field_seed"]))
    elif job.get("bump"):                                  # test C: random bumps up to `bump` m, x 3-75 m, +-6 m wide
        from copykit.gate_course import _bumps
        H = _bumps(np.random.default_rng(1000 + int(job["seed"])), 72.0, 12.0, float(job["bump"]), cell=0.2)
        ground = {"hfields": [(3.0, 75.0, -6.0, 6.0, H, 0.8)]}
    key = (payload, job.get("field_seed"), job.get("bump"), job.get("seed") if job.get("bump") else None)
    if _M.get("model_key") != key:
        model = build_model(payload, ground)
        _M.update(model_key=key, model=model, data=mj.MjData(model), idx=E.index_model(model))
    segs = [(float(d), float(vx), float(wz)) + ((float(x[0]),) if x else ()) for d, vx, wz, _, *x in job["segs"]]
    drv_fn = job.get("_driver_fn")
    return rollout(_M["model"], _M["data"], rt, _M["idx"], segs, pushes=job.get("pushes", []),
                   driver=drv_fn, dash=bool(job.get("dash")))


def suite_driver(y, yaw, wz_max=1.0, kp_lateral=0.3, kp_heading=1.5, max_correction=0.35):
    """The lane driver of the team suite (same law), for the 'suite' driver option."""
    want = float(np.clip(-kp_lateral * y, -max_correction, max_correction))
    err = (want - yaw + math.pi) % (2 * math.pi) - math.pi
    return float(np.clip(kp_heading * err, -wz_max, wz_max))


def calibrate(policy: str, out: str, speeds=(3.0, 5.0, 7.0)) -> None:
    """Same constant commands as the organisers' script (20 s, mean over 8-20 s): theirs vs this clone."""
    import csv, json, subprocess
    policy = os.path.abspath(policy)          # the organisers' script runs from inside the shadow folder
    out = os.path.abspath(out)
    d = shadow_dir()
    rows = []
    rt = load_policy(policy)
    E = _mods()["E"]; mj = _mods()["mujoco"]
    model = build_model(); data = mj.MjData(model); idx = E.index_model(model)
    for v in speeds:
        log = rollout(model, data, rt, idx, [(20.0, v, 0.0)])
        t, vx = log.steps["t"], log.steps["true_lin_vel_b"][:, 0]
        ours = float(vx[t >= 8.0].mean())
        o = Path(out) / f"org_{v:g}"
        subprocess.run([sys.executable, str(d / "scripts" / f"eval_policy_{_tag()}.py"), "--policy", policy, "--terrain",
                        "flat", "--axes", "forward", "--vx", f"{v:g}", "--duration", "20", "--transient", "8",
                        "--out", str(o)], cwd=str(d), check=True, capture_output=True,
                       env={**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")})
        theirs = float(next(csv.DictReader(open(o / "runs.csv")))["vx_mean"])
        rows.append({"cmd": v, "organisers_script": round(theirs, 3), "clone": round(ours, 3), "diff": round(ours - theirs, 3)})
        print(rows[-1], flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "calibration.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", required=True, help="exported final.pt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    calibrate(a.calibrate, a.out)

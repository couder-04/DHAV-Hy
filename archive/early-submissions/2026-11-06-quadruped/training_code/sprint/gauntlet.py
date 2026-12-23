"""Gauntlet: score a policy in the evaluator's own physics (CPU MuJoCo, 2 kHz RK4, cylinder wheels).

This is the ONLY number that counts. MJX training numbers are a hint, this is the verdict.

    python sprint/gauntlet.py --policy submission/final.pt --deploy submission/deploy.yaml \
        --stick 6.0 --tier screen --out /tmp/result.json

The control loop copies scripts/sim2sim_mujoco_dhav1w.py line for line: same observation (term-major,
oldest first, first frame back-filled), same raw clamp, same target clip, same DC-motor torque law
applied every physics step. Nothing here reads a policy's internals, so any TorchScript (B, 600) ->
(B, 16) module can be graded, as long as it keeps no state between calls.

Tiers:
    screen  dash_flat, dash_10kg, stand        (about 2-3 minutes on 3 cores)
    full    screen + friction, push, yaw at speed, low-speed tracking, curb
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import mujoco  # noqa: E402
import yaml  # noqa: E402

JOINTS = [f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
WHEEL = np.array([3, 7, 11, 15])
LEG = np.array([i for i in range(16) if i not in (3, 7, 11, 15)])
POLICY_DT = 0.02
ANG_SCALE = 0.25
JVEL_SCALE = 0.05


def scenarios(stick: float, tier: str) -> list[dict]:
    dash = dict(kind="dash", dist=100.0, cmd=(stick, 0.0, 0.0), t_max=60.0)
    out = [
        dict(name="dash_flat", **dash),
        dict(name="dash_10kg", payload=10.0, payload_z=0.14, **dash),
        dict(name="stand", kind="track", cmd=(0.0, 0.0, 0.0), t_max=5.0),
    ]
    if tier == "full":
        out += [
            dict(name="dash_mu05", mu=0.5, **dash),
            dict(name="dash_mu10", mu=1.0, **dash),
            dict(name="dash_10kg_com", payload=10.0, payload_z=0.14, payload_x=0.07, payload_y=0.07, **dash),
            dict(name="push_250N", push_at=6.0, push_n=250.0, **dash),
            dict(name="yaw_at_speed", kind="yaw", cmd=(stick, 0.0, 0.0), yaw_at=6.0, yaw_rate=0.5, t_max=11.0),
            dict(name="curb_10cm", curb=0.10, curb_at=20.0, **dash),
            dict(name="track_1", kind="track", cmd=(1.0, 0.0, 0.0), t_max=8.0),
            dict(name="track_2", kind="track", cmd=(2.0, 0.0, 0.0), t_max=8.0),
            dict(name="track_3", kind="track", cmd=(3.0, 0.0, 0.0), t_max=8.0),
            dict(name="track_rev", kind="track", cmd=(-0.5, 0.0, 0.0), t_max=6.0),
            dict(name="track_lat", kind="track", cmd=(0.5, 0.4, 0.0), t_max=6.0),
            dict(name="track_yaw", kind="track", cmd=(0.5, 0.0, 0.5), t_max=6.0),
        ]
    return out


SCENE = REPO / "xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml"


def build_model(sc: dict):
    spec = mujoco.MjSpec.from_file(str(SCENE))
    if sc.get("payload"):
        base = spec.body("base")
        body = base.add_body(name="eval_payload", pos=[sc.get("payload_x", 0.0), sc.get("payload_y", 0.0), sc["payload_z"]])
        g = body.add_geom(name="eval_payload_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.08, 0.05],
                          contype=0, conaffinity=0)
        g.mass = float(sc["payload"])
    if sc.get("curb"):
        g = spec.worldbody.add_geom(name="curb", type=mujoco.mjtGeom.mjGEOM_BOX,
                                    size=[0.15, 3.0, sc["curb"] / 2.0],
                                    pos=[sc["curb_at"], 0.0, sc["curb"] / 2.0])
        g.contype, g.conaffinity = 1, 1
    m = spec.compile()
    if sc.get("mu"):
        for leg in ("FL", "FR", "RL", "RR"):
            m.geom_friction[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_wheel_collision"), 0] = sc["mu"]
    return m


def rollout(args_tuple) -> dict:
    policy_path, deploy_path, sc = args_tuple
    import torch

    torch.set_num_threads(1)
    pol = torch.jit.load(policy_path, map_location="cpu").eval()
    with open(deploy_path) as f:
        dp = yaml.safe_load(f)
    hist_n = int(dp["history_size"])
    assert dp["history_layout"] == "term_major_oldest_first"

    m = build_model(sc)
    d = mujoco.MjData(m)
    dec = int(round(POLICY_DT / m.opt.timestep))
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
    qa = np.array([m.jnt_qposadr[i] for i in jid])
    va = np.array([m.jnt_dofadr[i] for i in jid])
    ac = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n.replace("_joint", "")) for n in JOINTS])
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    q0 = np.array(dp["default_joint_pos"], dtype=np.float64)
    kp = np.array(dp["stiffness"], dtype=np.float64)
    kd = np.array(dp["damping"], dtype=np.float64)
    eff = np.array(dp["effort_limit"], dtype=np.float64)
    sat = np.array(dp["actuator"]["saturation_effort"], dtype=np.float64)
    vnl = np.array(dp["actuator"]["velocity_limit"], dtype=np.float64)
    vc = vnl * (1.0 + eff / sat)
    raw_clip = float(dp.get("raw_action_clip") or 100.0)
    scale = np.zeros(16)
    lo = np.full(16, -1e9)
    hi = np.full(16, 1e9)
    for block in dp["actions"].values():
        for k, jn in enumerate(block["joint_names"]):
            i = JOINTS.index(jn)
            scale[i] = block["scale"][k]
            if block.get("clip") and jn in block["clip"]:
                lo[i], hi[i] = block["clip"][jn]
    is_wheel = np.zeros(16, bool)
    is_wheel[WHEEL] = True

    d.qpos[:3] = [0.0, 0.0, float(dp["init_pos_z"])]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[qa] = q0
    mujoco.mj_forward(m, d)

    from _contacts import SelfContactProbe

    probe = SelfContactProbe(m)
    last = np.zeros(16, dtype=np.float32)
    targets = q0.copy()
    targets[WHEEL] = 0.0
    hist = None
    cmd = np.array(sc["cmd"], dtype=np.float32)
    n_phys = int(sc["t_max"] / m.opt.timestep)
    push_on = False
    vx_log, wz_log, y_log = [], [], []
    energy = 0.0
    sat80_leg = sat80_wheel = 0
    self_steps = 0
    fell = None
    t_finish = None
    x_prev = 0.0
    dist_goal = sc.get("dist")
    min_z = 9.0
    max_tilt = 0.0
    q_log = []
    t0 = time.time()
    video = sc.get("video")
    if video:
        import imageio
        from PIL import Image, ImageDraw

        m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
        rend = mujoco.Renderer(m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = 2.6, 110.0, -14.0
        writer = imageio.get_writer(video, fps=30, codec="libx264", quality=8, macro_block_size=None)
        v_hist: list[float] = []
        peak_seen = 0.0
    vid_every = int(round((1.0 / 30.0) / m.opt.timestep))

    for k in range(n_phys):
        t = k * m.opt.timestep
        if video and k % vid_every == 0:
            cam.lookat[:] = d.xpos[base]
            rend.update_scene(d, camera=cam)
            img = Image.fromarray(rend.render())
            v_now = float(d.qvel[0])
            v_hist.append(v_now)
            if len(v_hist) >= 30:
                peak_seen = max(peak_seen, float(np.mean(v_hist[-30:])))
            dr = ImageDraw.Draw(img)
            dr.rectangle((10, 10, 470, 150), fill=(0, 0, 0))
            for i, s in enumerate((f"time {t:6.2f} s     distance {d.xpos[base][0]:6.1f} m",
                                   f"speed now {v_now:5.2f} m/s",
                                   f"mean so far {d.xpos[base][0] / max(t, 1e-3):5.2f} m/s",
                                   f"peak (1 s avg) {peak_seen:5.2f} m/s",
                                   f"stick {cmd[0]:.2f} m/s, evaluator physics 2 kHz")):
                dr.text((20, 18 + 25 * i), s, fill=(255, 255, 255), font_size=20)
            writer.append_data(np.asarray(img))
        if k % dec == 0:
            q = d.qpos[qa].astype(np.float32)
            dq = d.qvel[va].astype(np.float32)
            w, x, y, z = d.xquat[base]
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            grav = R.T @ np.array([0.0, 0.0, -1.0])
            gyro = R.T @ d.cvel[base][:3]
            qrel = q - q0.astype(np.float32)
            qrel[WHEEL] = 0.0
            if sc["kind"] == "yaw" and t >= sc["yaw_at"]:
                cmd[2] = sc["yaw_rate"]
            frame = [cmd, gyro.astype(np.float32) * ANG_SCALE, grav.astype(np.float32), qrel,
                     dq * JVEL_SCALE, last, np.zeros(3, np.float32)]
            if hist is None:
                hist = [[f.copy() for _ in range(hist_n)] for f in frame]
            else:
                hist = [h[1:] + [f.copy()] for h, f in zip(hist, frame)]
            net_in = np.concatenate([np.concatenate(h) for h in hist]).astype(np.float32)
            with torch.no_grad():
                a = pol(torch.from_numpy(net_in).unsqueeze(0)).squeeze(0).numpy().astype(np.float64)
            if not np.all(np.isfinite(a)):
                a = np.zeros(16)
            a = np.clip(a, -raw_clip, raw_clip)
            last = a.astype(np.float32)
            tgt = np.where(is_wheel, a * scale, q0 + a * scale)
            targets = np.clip(tgt, lo, hi)

            # bookkeeping at policy rate
            lin_w = d.cvel[base][3:6] - np.cross(d.cvel[base][:3], d.subtree_com[base] - d.xpos[base])
            vx = float((R.T @ lin_w)[0])
            vx_log.append(vx)
            wz_log.append(float(gyro[2]))
            y_log.append(float(d.xpos[base][1]))
            q_log.append(q.tolist())
            tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
            max_tilt = max(max_tilt, tilt)
            min_z = min(min_z, float(d.xpos[base][2]))
            if tilt > 70.0 or d.xpos[base][2] < 0.12:
                fell = dict(t=round(t, 2), x=round(float(d.xpos[base][0]), 1), tilt=round(tilt, 1))
                break
            if dist_goal is not None and d.xpos[base][0] >= dist_goal:
                t_finish = t
                break

        q_, dq_ = d.qpos[qa], d.qvel[va]
        tau = np.where(is_wheel, kd * (targets - dq_), kp * (targets - q_) - kd * dq_)
        v_c = np.clip(dq_, -vc, vc)
        top = np.minimum(sat * (1.0 - v_c / vnl), eff)
        bot = np.maximum(sat * (-1.0 - v_c / vnl), -eff)
        tau = np.clip(tau, bot, top)
        d.ctrl[ac] = tau
        d.xfrc_applied[base, :3] = 0.0
        if sc.get("push_at") is not None and sc["push_at"] <= t < sc["push_at"] + 0.1:
            d.xfrc_applied[base, 1] = sc["push_n"]
        mujoco.mj_step(m, d)
        energy += float(np.sum(np.abs(tau * dq_))) * m.opt.timestep
        avail = np.where(tau >= 0.0, np.maximum(top, 1e-3), np.maximum(-bot, 1e-3))
        ratio = np.abs(tau) / avail
        sat80_leg += int(np.any(ratio[LEG] > 0.8))
        sat80_wheel += int(np.any(ratio[WHEEL] > 0.8))
        if k % 4 == 0:
            hit = False
            for c in range(d.ncon):
                con = d.contact[c]
                if probe.robot_geom[con.geom1] and probe.robot_geom[con.geom2]:
                    hit = True
                    break
            self_steps += int(hit)

    if video:
        writer.close()
        rend.close()
    steps = max(1, k + 1)
    sim_t = steps * m.opt.timestep
    vx = np.array(vx_log) if vx_log else np.zeros(1)
    win = 50  # 1 s
    smooth = np.convolve(vx, np.ones(win) / win, mode="valid") if len(vx) >= win else vx
    x_end = float(d.xpos[base][0])
    mass = float(m.body_subtreemass[base])
    res = dict(
        name=sc["name"], fell=fell, finished=t_finish is not None,
        t_finish=None if t_finish is None else round(t_finish, 2),
        mean_speed=round(x_end / max(sim_t, 1e-6), 3),
        peak_1s=round(float(smooth.max()), 3),
        peak_inst=round(float(vx.max()), 3),
        steady_last_3s=round(float(vx[-150:].mean()), 3),
        x_end=round(x_end, 2),
        y_end=round(float(d.xpos[base][1]), 2),
        cot=round(energy / max(mass * 9.81 * max(abs(x_end), 1e-3), 1e-6), 3),
        sat80_leg=round(sat80_leg / steps, 4),
        sat80_wheel=round(sat80_wheel / steps, 4),
        self_contact_s=round(self_steps * 4 * m.opt.timestep, 3),
        max_tilt=round(max_tilt, 1), min_z=round(min_z, 3),
        wall_s=round(time.time() - t0, 1),
    )
    if sc["kind"] in ("track", "yaw"):
        tail = int(min(len(vx) * 0.6, 200))
        res["vx_tail"] = round(float(vx[-tail:].mean()), 3)
        res["wz_tail"] = round(float(np.mean(wz_log[-tail:])), 3)
        res["vx_rmse"] = round(float(np.sqrt(np.mean((vx[-tail:] - sc["cmd"][0]) ** 2))), 3)
    if sc["name"] == "stand":
        res["stance_err"] = round(float(np.abs(np.array(q_log[-1])[LEG] - q0[LEG]).max()), 3)
    return res


def _within(results: list[dict], flat: dict, falls: list) -> bool:
    """Mean above 4.5 with no falls, no self-contact, and sat80 inside the caps of plan section 2.2."""
    return bool(flat.get("mean_speed") and flat["mean_speed"] >= 4.5 and not falls
                and sum(r["self_contact_s"] for r in results) < 0.05
                and max(r["sat80_leg"] for r in results) <= 0.85 and max(r["sat80_wheel"] for r in results) <= 0.80)


def verdict(results: list[dict], stick: float) -> dict:
    by = {r["name"]: r for r in results}
    falls = [f'{r["name"]}: {r["fell"]}' for r in results if r["fell"]]
    flat = by.get("dash_flat", {})
    return dict(
        stick=stick,
        dash_time=flat.get("t_finish"),
        mean_speed=flat.get("mean_speed"),
        peak_speed=flat.get("peak_1s"),
        mean_10kg=by.get("dash_10kg", {}).get("mean_speed"),
        peak_10kg=by.get("dash_10kg", {}).get("peak_1s"),
        cot=flat.get("cot"),
        falls=falls,
        n_falls=len(falls),
        self_contact_s=round(sum(r["self_contact_s"] for r in results), 3),
        sat80_leg_max=max((r["sat80_leg"] for r in results), default=0.0),
        sat80_wheel_max=max((r["sat80_wheel"] for r in results), default=0.0),
        target_met=_within(results, flat, falls),
        stretch_met=_within(results, flat, falls) and flat.get("peak_1s", 0) >= 5.5,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy", required=True)
    ap.add_argument("--stick", type=float, default=6.0)
    ap.add_argument("--tier", choices=("screen", "full"), default="screen")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--video", default=None, help="record the only/first selected scenario to this mp4")
    a = ap.parse_args()
    t0 = time.time()
    import _scene_builder as sb

    assert Path(sb.resolve_scene("flat")) == SCENE   # written once here; workers only read it
    scs = scenarios(a.stick, a.tier)
    if a.only:
        scs = [s for s in scs if s["name"] in a.only]
    if a.video:
        scs[0]["video"] = a.video
    jobs = [(a.policy, a.deploy, s) for s in scs]
    with get_context("spawn").Pool(min(a.procs, len(jobs))) as p:
        results = p.map(rollout, jobs, chunksize=1)
    out = dict(verdict=verdict(results, a.stick), results=results, wall_s=round(time.time() - t0, 1), policy=a.policy)
    for r in results:
        print(json.dumps(r))
    print("VERDICT", json.dumps(out["verdict"]))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

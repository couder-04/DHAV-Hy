#!/usr/bin/env python3
"""Record showcase videos of the full release policy under ideal physics (s2r=off) across multiple tracks.

Wraps work/sf28/terra/drive_world_s2r.py (which includes tracks 0-12 plus deformable soft-terrain tracks 13-17)
with an offscreen MuJoCo EGL renderer and telemetry HUD overlay.
"""
from __future__ import annotations

import argparse
import math
import os
import runpy
import sys
from pathlib import Path

import numpy as np


def _font(sz: int):
    from PIL import ImageFont
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def record_one(
    policy: str,
    out_mp4: str,
    title: str,
    track: int,
    secs: float,
    cmd: str,
    events: str = "",
    payload: bool = False,
    steer: bool = True,
    vx_max: float = 11.0,
    fps: int = 30,
    size: str = "1280x720",
    cam_dist: float = 3.5,
    cam_az: float = 135.0,
    cam_el: float = -16.0,
    stop_after_100m: bool = False,
) -> None:
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["DARK_ORG_RESET"] = "1"
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw
    import s2r_rollout

    W, H = (int(v) for v in size.split("x"))
    f_title, f_big, f_sm = _font(28), _font(32), _font(21)

    orig_rollout = s2r_rollout.rollout
    stats = {"frames": 0, "vmax": 0.0, "x_max": 0.0, "t100": None, "fell": False}

    def wrapped_rollout(model, data, rt, idx, segs, cmd_fn=None, on_step=None, log=False, s2r=None, **kw):
        model.vis.global_.offwidth = max(W, int(model.vis.global_.offwidth))
        model.vis.global_.offheight = max(H, int(model.vis.global_.offheight))
        ren = mujoco.Renderer(model, H, W)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = cam_dist, cam_az, cam_el
        opt = mujoco.MjvOption()
        writer = imageio.get_writer(
            out_mp4, fps=fps, codec="libx264", quality=8, macro_block_size=8,
            ffmpeg_params=["-pix_fmt", "yuv420p"],
        )
        base_id = idx.base_id
        qa = idx.floating_base_qadr
        qd = int(model.jnt_dofadr[[j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]])
        dt_frame = 1.0 / fps
        st = {"next_t": 0.0, "look": None, "t_brake": None}

        def wrapped_cmd(t, pos, yaw):
            vx, vy, wz = cmd_fn(t, pos, yaw) if cmd_fn is not None else (0.0, 0.0, 0.0)
            if stop_after_100m and st["t_brake"] is not None:
                return 0.0, 0.0, 0.0
            return vx, vy, wz

        def wrapped_on_step(m, d):
            ok = True if on_step is None else on_step(m, d)
            pos = d.xpos[base_id].copy()
            if stop_after_100m and st["t_brake"] is None and pos[0] >= 100.0:
                st["t_brake"] = d.time
                stats["t100"] = d.time
            if d.time + 1e-9 >= st["next_t"]:
                st["next_t"] += dt_frame
                q = d.qpos[qa + 3:qa + 7]
                Rm = np.zeros(9)
                mujoco.mju_quat2Mat(Rm, q)
                Rm = Rm.reshape(3, 3)
                vb = Rm.T @ d.qvel[qd:qd + 3]
                vx = float(vb[0])
                roll = math.degrees(math.atan2(Rm[2, 1], Rm[2, 2]))
                pitch = math.degrees(-math.asin(max(-1.0, min(1.0, Rm[2, 0]))))
                if abs(roll) > 60.0 or abs(pitch) > 60.0:
                    stats["fell"] = True
                stats["vmax"] = max(stats["vmax"], vx)
                stats["x_max"] = max(stats["x_max"], float(pos[0]))

                look = np.array([pos[0], pos[1], max(0.35, pos[2] - 0.05)])
                st["look"] = look if st["look"] is None else 0.85 * st["look"] + 0.15 * look
                st["look"][0] = pos[0]
                cam.lookat[:] = st["look"]
                ren.update_scene(d, camera=cam, scene_option=opt)
                img = Image.fromarray(ren.render())
                dr = ImageDraw.Draw(img, "RGBA")
                dr.rectangle((16, 16, 540, 232), fill=(10, 14, 22, 175))
                dr.text((30, 24), title, font=f_title, fill=(110, 215, 255))
                dr.text((30, 62), f"time {d.time:5.2f} s   dist {max(0.0, pos[0]):5.1f} m", font=f_big, fill=(255, 255, 255))
                dr.text((30, 106), f"speed {vx:5.2f} m/s   peak {stats['vmax']:5.2f} m/s", font=f_sm, fill=(235, 235, 235))
                dr.text((30, 136), f"roll {roll:+5.1f} deg   pitch {pitch:+5.1f} deg   z {pos[2]:.2f} m", font=f_sm, fill=(220, 220, 220))
                tag = "10 kg payload" if payload else "unloaded"
                dr.text((30, 166), f"profile: ideal (s2r off) | {tag}", font=f_sm, fill=(180, 220, 190))
                pf = float(np.linalg.norm(d.qfrc_applied[qd:qd + 2]))
                if pf > 20.0:
                    dr.rectangle((W - 350, 16, W - 16, 82), fill=(210, 50, 30, 215))
                    dr.text((W - 332, 30), f"SIDE PUSH {pf:.0f} N!", font=f_big, fill=(255, 255, 255))
                elif stats["t100"] is not None:
                    dr.rectangle((W - 380, 16, W - 16, 82), fill=(30, 130, 70, 205))
                    dr.text((W - 360, 30), f"100 m @ t={stats['t100']:.2f} s", font=f_big, fill=(255, 255, 255))
                writer.append_data(np.asarray(img))
                stats["frames"] += 1
            if stop_after_100m and st["t_brake"] is not None and d.time - st["t_brake"] >= 3.5:
                return False
            return ok

        try:
            return orig_rollout(model, data, rt, idx, segs, cmd_fn=wrapped_cmd, on_step=wrapped_on_step, log=log, s2r=s2r, **kw)
        finally:
            writer.close()
            ren.close()

    s2r_rollout.rollout = wrapped_rollout
    terra_script = Path(__file__).resolve().parents[3] / "work" / "sf28" / "terra" / "drive_world_s2r.py"
    argv = [
        str(terra_script), "--js", "none", "--test",
        "--policy", str(Path(policy).resolve()),
        "--vx-max", str(vx_max),
        "--track", str(track),
        "--test-s", str(secs),
        "--test-vx", "0",
        "--test-cmd", cmd,
        "--s2r", "off",
        "--s2r-seed", "0",
    ]
    if steer:
        argv.append("--test-steer")
    if payload:
        argv.append("--payload")
    if events:
        argv += ["--test-events", events]
    sys.argv = argv
    try:
        runpy.run_path(str(terra_script), run_name="__main__")
    except SystemExit:
        pass
    finally:
        s2r_rollout.rollout = orig_rollout
    sz_mb = os.path.getsize(out_mp4) / (1024 * 1024) if os.path.exists(out_mp4) else 0.0
    print(f"[video] {out_mp4}: {stats['frames']} frames ({sz_mb:.1f} MB) | x_max={stats['x_max']:.1f} m | vmax={stats['vmax']:.2f} m/s | t100={stats['t100']} | fell={stats['fell']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--track", type=int, required=True)
    ap.add_argument("--secs", type=float, required=True)
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--events", default="")
    ap.add_argument("--payload", action="store_true")
    ap.add_argument("--no-steer", action="store_true")
    ap.add_argument("--cam-dist", type=float, default=3.5)
    ap.add_argument("--cam-az", type=float, default=135.0)
    ap.add_argument("--cam-el", type=float, default=-16.0)
    ap.add_argument("--stop-after-100m", action="store_true")
    a = ap.parse_args()
    record_one(
        policy=a.policy, out_mp4=a.out, title=a.title, track=a.track, secs=a.secs,
        cmd=a.cmd, events=a.events, payload=a.payload, steer=not a.no_steer,
        cam_dist=a.cam_dist, cam_az=a.cam_az, cam_el=a.cam_el, stop_after_100m=a.stop_after_100m,
    )


if __name__ == "__main__":
    main()

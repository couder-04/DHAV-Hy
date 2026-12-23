#!/usr/bin/env python3
"""Record a video of a 100 m dash in the organisers' physics (copykit.orgsim, flat ground, 0.5 ms step).

From standing, full forward command, no driver (hands-off: no steering, no heading help from outside the policy).
At the 100 m line the command drops to zero and the robot brakes. The camera follows the robot from the side and
behind. The overlay shows race time, distance, true body speed, top speed, which network is driving (from the
switch's own state inside the policy) and the finish time.

    MUJOCO_GL=egl python scripts/record_dash.py --policy final/final.pt --out dash_100m.mp4
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sim"))


def find_router(pol):
    """The fast/sprint router inside the nested wrappers (its state tells which network drives)."""
    stack = [pol]
    while stack:
        m = stack.pop()
        if hasattr(m, "v_ema") and hasattr(m, "engaged"):
            return m
        for n in ("base", "sub", "inner"):
            if hasattr(m, n):
                try:
                    stack.append(getattr(m, n))
                except Exception:
                    pass
    return None


def add_box(scn, pos, size, rgba):
    import mujoco
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.asarray(size, float), np.asarray(pos, float),
                        np.eye(3).ravel(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def track_marks(scn):
    """Start and finish lines, a line every 10 m and the 4 m lane edges (drawn only, no physics)."""
    add_box(scn, (50.0, 2.0, 0.002), (52.0, 0.03, 0.002), (1, 1, 1, 0.9))
    add_box(scn, (50.0, -2.0, 0.002), (52.0, 0.03, 0.002), (1, 1, 1, 0.9))
    for x in range(10, 100, 10):
        add_box(scn, (float(x), 0.0, 0.002), (0.03, 2.0, 0.002), (1, 1, 1, 0.55))
    add_box(scn, (0.0, 0.0, 0.003), (0.06, 2.0, 0.003), (0.2, 0.9, 0.3, 1.0))
    add_box(scn, (100.0, 0.0, 0.003), (0.10, 2.0, 0.003), (0.95, 0.2, 0.2, 1.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=str(HERE.parent / "final" / "final.pt"))
    ap.add_argument("--out", default=str(HERE.parent / "dash_100m.mp4"))
    ap.add_argument("--vx", type=float, default=11.0, help="forward command (m/s)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--stop-s", type=float, default=3.5, help="seconds recorded after the 100 m line")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["DARK_ORG_RESET"] = "1"                 # start from a freshly reset policy
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    from copykit import orgsim

    W, H = (int(v) for v in a.size.split("x"))
    rt = orgsim.load_policy(a.policy)
    model = orgsim.build_model(None, None)
    model.vis.global_.offwidth = max(W, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(H, model.vis.global_.offheight)
    data = mujoco.MjData(model)
    idx = orgsim._mods()["E"].index_model(model)
    drv = orgsim._mods()["drv"]
    router = find_router(rt.policy)
    ren = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 3.6, 135.0, -14.0
    opt = mujoco.MjvOption()

    def font(sz):
        for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
            try:
                return ImageFont.truetype(f, sz)
            except OSError:
                pass
        return ImageFont.load_default()
    f_big, f_small = font(34), font(22)

    writer = imageio.get_writer(a.out, fps=a.fps, codec="libx264", quality=8, macro_block_size=8,
                                ffmpeg_params=["-pix_fmt", "yuv420p"])
    st = dict(next_t=0.0, t_fin=None, vmax=0.0, look=None, frames=0)
    dt_frame = 1.0 / a.fps
    base_id = idx.base_id

    def on_step(m, d):
        if d.time + 1e-9 < st["next_t"]:
            return True
        st["next_t"] += dt_frame
        pos = d.xpos[base_id].copy()
        R = drv._rot_from_quat(d.xquat[base_id])
        v = float(drv.root_link_lin_vel_b(d, base_id, R)[0])     # body forward speed, as in the eval log
        st["vmax"] = max(st["vmax"], v)
        if st["t_fin"] is None and pos[0] >= 100.0:
            st["t_fin"] = d.time
        look = np.array([pos[0], pos[1], 0.35])
        st["look"] = look if st["look"] is None else 0.85 * st["look"] + 0.15 * look
        st["look"][0] = pos[0]                          # follow along the track exactly, smooth sideways only
        cam.lookat[:] = st["look"]
        ren.update_scene(d, camera=cam, scene_option=opt)
        track_marks(ren.scene)
        img = Image.fromarray(ren.render())
        dr = ImageDraw.Draw(img, "RGBA")
        dr.rectangle((16, 16, 470, 214), fill=(0, 0, 0, 150))
        tt = d.time if st["t_fin"] is None else st["t_fin"]
        dr.text((32, 26), f"time   {tt:6.2f} s", font=f_big, fill=(255, 255, 255))
        dr.text((32, 70), f"distance {min(pos[0], 999):6.1f} m", font=f_small, fill=(230, 230, 230))
        dr.text((32, 100), f"speed  {v:5.2f} m/s   top {st['vmax']:5.2f}", font=f_small, fill=(230, 230, 230))
        w = float(router.w[0]) if router is not None else 0.0
        net = "sprint" if w > 0.5 else "fast"
        col = (255, 150, 40) if w > 0.5 else (120, 200, 255)
        dr.text((32, 130), f"network {net}", font=f_small, fill=col)
        cmd = a.vx if st["t_fin"] is None else 0.0
        dr.text((32, 160), f"command {cmd:4.1f} m/s (hands-off)", font=f_small, fill=(200, 200, 200))
        if st["t_fin"] is not None:
            dr.rectangle((W - 420, 16, W - 16, 86), fill=(150, 20, 20, 190))
            dr.text((W - 400, 30), f"100 m in {st['t_fin']:.2f} s", font=f_big, fill=(255, 255, 255))
        writer.append_data(np.asarray(img))
        st["frames"] += 1
        return True

    log = orgsim.rollout(model, data, rt, idx, [(30.0, a.vx, 0.0)], dash=True, stop_s=a.stop_s, on_step=on_step)
    writer.close()
    s = log.steps
    fell = log.termination == "tilt"
    print(f"[ok] {a.out}: {st['frames']} frames, 100 m in "
          f"{st['t_fin']:.2f} s, top body speed {st['vmax']:.2f} m/s, peak (log) {float(s['true_lin_vel_b'][:, 0].max()):.2f}, "
          f"lane offset at end {float(s['base_pos'][-1, 1]):+.2f} m, fell {fell}" if st["t_fin"] else
          f"[warn] did not reach 100 m ({log.termination})")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Showcase video in the organisers' eval harness (same physics and rollout as eval.sh), with a stats HUD.

Sprint from standing at full stick past 100 m, braking, a driven climb over 8 cm stairs and a 12 deg ramp, then a
sprint on the top landing with an attempted turn at speed (which the policy barely follows), and braking. A simple driver (on the stick, not in the policy) holds the heading outside
the turn segments. The obstacle course is placed where the robot comes to rest (found by a first pass on flat).

  showcase.py <policy.pt> <out.mp4> [--width 1280 --height 720]
"""
import argparse
import glob
import io
import math
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fast_aux.paths import SIM_REPO as D, eval_module_name  # noqa: E402

sys.path.insert(0, str(D / "scripts"))
import importlib  # noqa: E402

import numpy as np  # noqa: E402

# Phase table: (end time s, label, vx, wz or None = driver holds heading)
SPRINT = [(1.0, "READY", 0.0, 0.0), (18.5, "SPRINT - FULL STICK", 8.0, None),
          (23.0, "BRAKE - STICK RELEASED", 0.0, None)]
Y_REF = [0.0, 1e9]  # lane the driver holds after time Y_REF[1] (the rest line before the obstacles); 0 before
CLIMB_S, SPIN_S, REST_S = 15.0, 4.0, 1.5
SAT = np.array([40, 40, 80, 14] * 4, float)
VNL = np.array([19.03, 19.03, 9.52, 45.0] * 4)


def showcase_course(start_x: float, half_width: float, top_len: float):
    """Five 8 cm stairs (20 cm treads), a 1.5 m landing, a 12 deg ramp, then a long top landing (organisers' builder)."""
    import _scene_builder as sb
    g = []

    def box(tag, x0, x1, top):
        g.append(f'    <geom name="{tag}" type="box" material="stair" contype="1" conaffinity="1" '
                 f'size="{(x1 - x0) / 2:.4f} {half_width:.4f} {top / 2:.4f}" pos="{(x0 + x1) / 2:.4f} 0 {top / 2:.4f}"/>')

    x, z = start_x, 0.0
    for k in range(5):
        z += 0.08; box(f"a{k}", x, x + 0.20, z); x += 0.20
    box("landA", x, x + 1.5, z); x += 1.5
    th, L, h = math.radians(12.0), 1.5, 0.15
    rise = L * math.tan(th)
    box("rampbase", x, x + L, z)
    cx, cz = x + L / 2, z + rise / 2
    qw, qy = math.cos(-th / 2), math.sin(-th / 2)
    g.append(f'    <geom name="ramp" type="box" material="stair" contype="1" conaffinity="1" '
             f'size="{L / 2 / math.cos(th):.4f} {half_width:.4f} {h:.4f}" '
             f'pos="{cx + h * math.sin(th):.4f} 0 {cz - h * math.cos(th):.4f}" quat="{qw:.6f} 0 {qy:.6f} 0"/>')
    x += L; z += rise
    box("top", x, x + top_len, z)
    xml = (sb._scene_header("showcase_track") + "  <worldbody>\n" + sb._SCENE_LIGHT + sb._FLOOR_GEOM + "\n".join(g)
           + "\n  </worldbody>\n</mujoco>\n")
    out = sb.ROBOT_XML_DIR / "scene_showcase_track.xml"
    out.write_text(xml)
    return out, x  # x = start of the top landing


def driver_wz(yaw_deg: float, y: float) -> float:
    """A driver holding the lane: aim back at y = 0 and heading 0 (like the suite's simulated driver)."""
    want = float(np.clip(-0.3 * y, -0.35, 0.35))
    err = (want - math.radians(yaw_deg) + math.pi) % (2 * math.pi) - math.pi
    return float(np.clip(1.5 * err, -0.5, 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy"); ap.add_argument("out")
    ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--climb-vx", type=float, default=3.0)
    a = ap.parse_args()
    pol, out = str(Path(a.policy).resolve()), str(Path(a.out).resolve())
    name = Path(pol).parent.name
    os.chdir(D)
    E = importlib.import_module(eval_module_name())
    import mujoco
    import imageio
    from _actuator import add_actuator_args

    pa = argparse.ArgumentParser(); add_actuator_args(pa)

    def runtime():
        with redirect_stdout(io.StringIO()):
            rt = E.build_runtime("p", pol, None, False, None, height_min=E.HEIGHT_MIN, actuator_args=pa.parse_args([]))
        rt.spawn_yaw = 0.0
        return rt

    def run(scene, phases, secs, top_x=None):
        rt = runtime()
        m = E.load_model(scene, 0.0, 0.10); d = mujoco.MjData(m); idx = E.index_model(m)
        cmd = np.zeros(3, np.float32)
        rec = dict(q=[], dq=[], cmd=[], label=[])
        pol0 = rt.policy

        st = {"phase": None, "since": 0.0}
        # after the timed phases: climb until 1 m onto the top landing, then sprint / turn attempt / brake
        tail = [("SPRINT ON THE TOP LANDING", 8.0, None, 6.0),
                ("TRY TO TURN AT SPEED (STICK 0.4 RAD/S) - BARELY TURNS", 8.0, 0.4, 4.0),
                ("BRAKE - STICK RELEASED", 0.0, 0.0, 4.5)]

        class Driver:
            def __call__(self, o):
                t = d.time
                if top_x is not None and t >= phases[-1][0]:
                    if st["phase"] is None:
                        st["phase"], st["since"] = -1, t
                    if st["phase"] == -1 and (d.qpos[0] > top_x + 1.0 or t - st["since"] > 25.0):
                        st["phase"], st["since"] = 0, t
                    if st["phase"] >= 0 and st["phase"] < len(tail) and t - st["since"] > tail[st["phase"]][3]:
                        st["phase"], st["since"] = st["phase"] + 1, t
                    if st["phase"] == -1:
                        label, vx, wz = "OBSTACLES - 8 CM STAIRS AND 12 DEG RAMP (DRIVEN)", a.climb_vx, None
                    elif st["phase"] < len(tail):
                        label, vx, wz, _ = tail[st["phase"]]
                    else:
                        label, vx, wz = "DONE", 0.0, 0.0
                else:
                    ph = next((p for p in phases if t < p[0]), phases[-1])
                    _, label, vx, wz = ph
                yaw = math.degrees(math.atan2(2 * (d.qpos[3] * d.qpos[6] + d.qpos[4] * d.qpos[5]),
                                              1 - 2 * (d.qpos[5] ** 2 + d.qpos[6] ** 2)))
                cmd[0] = vx
                y_ref = Y_REF[0] if t >= Y_REF[1] else 0.0
                cmd[2] = driver_wz(yaw, d.qpos[1] - y_ref) if (wz is None and vx > 0.05) else (wz or 0.0)
                rec["q"].append(d.qpos.copy()); rec["dq"].append(d.qvel[idx.dof_idx].copy())
                rec["cmd"].append(cmd.copy()); rec["label"].append(label)
                return pol0(o)

        rt.policy = Driver()
        with redirect_stdout(io.StringIO()):
            log = E.rollout(m, d, rt, idx, cmd, secs)
        return m, log, rec

    # pass 1: sprint, turns and braking on flat, to find where the robot comes to rest
    flat = sorted(glob.glob(str(D / "**/xmls/scene_flat.xml"), recursive=True))[0]
    _, log1, _ = run(flat, SPRINT, SPRINT[-1][0])
    x_rest, y_rest = float(log1["px"][-1]), float(log1["py"][-1])
    start = x_rest + 2.5
    scene_p, top_x = showcase_course(start, 16.0, 70.0)
    scene = str(scene_p)
    t0 = SPRINT[-1][0]
    phases = SPRINT
    total = t0 + 25.0 + 15.0
    Y_REF[0], Y_REF[1] = y_rest, t0
    _run_y = run
    m, log, rec = _run_y(scene, phases, total, top_x=top_x)
    if "DONE" in rec["label"]:  # cut the video when the last brake ends
        cut = rec["label"].index("DONE")
        for k_ in ("q", "dq", "cmd", "label"):
            rec[k_] = rec[k_][:cut]

    n = min(len(log["t"]), len(rec["q"]))
    t = np.asarray(log["t"][:n]); vx = np.asarray(log["vx"][:n]); px = np.asarray(log["px"][:n])
    yaw = np.unwrap(np.radians(np.asarray(log["yaw"][:n])))
    wz = np.gradient(yaw, t)
    tau = np.abs(np.asarray(log["tau"][:n])); dq = np.asarray(rec["dq"][:n])
    avail = np.clip(SAT * (1 - np.sign(np.asarray(log["tau"][:n])) * np.clip(dq, -2 * VNL, 2 * VNL) / VNL), 1e-3, SAT)
    ratio = tau / avail
    fell = np.asarray(log["gz"][:n]) > -0.5
    k100 = int(np.argmax(px >= 100)) if (px >= 100).any() else None
    run_s = np.zeros(16); longest = np.zeros(n)
    for i in range(n):
        run_s = np.where(ratio[i] > 0.8, run_s + 0.02, 0.0); longest[i] = run_s.max()
    z = np.array([q[2] for q in rec["q"][:n]])
    print(f"rest after braking at x {x_rest:.1f} m, y {y_rest:+.2f} m; course starts at {start:.1f} m")
    print(f"100 m at {t[k100]:.2f} s" if k100 is not None else "did not reach 100 m",
          f"| top speed {np.percentile(vx[:int(10 / 0.02)], 99):.2f} m/s | fell {bool(fell.any())} | "
          f"height gained {z.max() - z[0]:.2f} m | longest torque run over 80 % {longest.max():.2f} s")

    # render at 25 fps with a chase camera that follows the heading
    from PIL import Image, ImageDraw, ImageFont
    font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 22)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 19)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), a.width)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), a.height)
    r = mujoco.Renderer(m, width=a.width, height=a.height)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 3.6, -16.0
    dd = mujoco.MjData(m); frames = []; look = None; az = None
    top = 0.0; peak_win = 0.0
    for i in range(0, n, 2):
        dd.qpos[:] = rec["q"][i]; mujoco.mj_forward(m, dd)
        target = dd.qpos[:3].copy()
        look = target if look is None else 0.85 * look + 0.15 * target
        head = math.degrees(yaw[i])
        az = head + 150.0 if az is None else az + 0.08 * ((head + 150.0) - az)
        cam.lookat[:] = look; cam.azimuth = az
        r.update_scene(dd, camera=cam)
        img = Image.fromarray(r.render()).convert("RGBA")
        hud = Image.new("RGBA", img.size, (0, 0, 0, 0)); g = ImageDraw.Draw(hud)
        g.rectangle([0, 0, a.width, 96], fill=(10, 14, 22, 190))
        top = max(top, float(vx[i]))
        peak_win = float(ratio[max(0, i - 25):i + 1].max())
        c = rec["cmd"][i]
        split = f"{t[k100]:5.2f} s" if (k100 is not None and i >= k100) else "  --  "
        g.text((16, 8), f"{rec['label'][i]}", font=font_b, fill=(255, 214, 90, 255))
        g.text((a.width - 330, 8), f"t {t[i]:5.1f} s   falls {int(fell[:i + 1].any())}", font=font_b, fill=(230, 235, 245, 255))
        g.text((16, 42), f"speed {vx[i]:5.2f} m/s   top {top:4.2f}   distance {px[i]:6.1f} m   100 m split {split}",
               font=font, fill=(230, 235, 245, 255))
        g.text((16, 68), f"stick vx {c[0]:3.1f} wz {c[2]:+4.2f} | yaw rate {wz[i]:+5.2f} rad/s | height {z[i] - z[0]:+4.2f} m"
               f" | torque peak {100 * peak_win:3.0f}% | longest >80% run {longest[i]:.2f} s",
               font=font, fill=(200, 210, 225, 255))
        g.text((a.width - 230, a.height - 32), f"policy: {name}", font=font, fill=(220, 220, 220, 200))
        frames.append(np.asarray(Image.alpha_composite(img, hud).convert("RGB")))
    imageio.mimwrite(out, frames, fps=25, quality=8)
    print("wrote", out, len(frames), "frames")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run ONE scenario through the organisers' own MuJoCo sim2sim (dark/scripts/sim2sim_mujoco_dhav1w.py).

Why a wrapper and not a new simulator: the organisers' script owns the observation contract, the DC-motor
torque-speed law, the fall detector and the self-contact probe. Reusing it keeps our numbers comparable with
the leaderboard. This wrapper only adds what its command line lacks:

  --scene ramp --ramp-deg D   a ramp rising along +x (run-up 2 m), robot spawned ON it, aligned to the surface
                              (use --spawn-yaw 3.1416 to face downhill, 1.5708 to stand across it)
  --friction MU               floor/ramp friction. The wheels carry priority=1 friction 0.8 condim 6, so the floor gets
                              priority=2 (MuJoCo then uses the floor's values, not max(mu)), keeping condim 6 and the
                              wheels' torsional/rolling coefficients (0.02, 0.01)
  --payload KG,X,Y,Z          payload with an x/y/z CoM offset in the base frame (public CLI only has z)
  --stream FILE.jpg           live frames for the browser viewer (rpi4/pi_live.py); paced to real time
  --live-cmd-port PORT        drive it: the velocity command is read live from UDP 127.0.0.1:PORT ("vx vy wz"
                              text, sent ~50 Hz by pi_live.py from a USB joystick or the browser). No packet for
                              --live-timeout s -> command 0 0 0 (failsafe, like a radio losing signal)

Every other argument goes straight to sim2sim. Example:

  python run_case.py --dark ~/xTerra/dark --scene ramp --ramp-deg 25 -- \
      --policy ~/xTerra/dark/submission/final.pt --cmd-vel 0 0 0 --duration 10 \
      --analyze --analyze-dir out/ramp25 --no-csv --plot-format none --no-analyze-rewards

Requires: mujoco, numpy, torch, pyyaml (+ imageio, pillow for video / streaming).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

RAMP_X0 = 2.0          # m: ramp starts here; the flat run-up is x < RAMP_X0
RAMP_LEN = 120.0       # m along the slope
RAMP_W = 30.0          # m
RAMP_SPAWN_DX = 15.0   # m up the ramp (keeps a -1 m/s reverse on the slope for 12 s)


def _ours():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dark", default=os.environ.get("DARK_REPO"), help="path to the dark repo (or $DARK_REPO)")
    ap.add_argument("--work", default=os.environ.get("ORGM_WORK", str(Path.home() / ".cache" / "xterra_orgm")),
                    help="scratch dir for the copied robot assets and generated scenes")
    ap.add_argument("--scene", default="flat", help="flat | ramp | uneven:<m> | stairs:<m> | path.xml")
    ap.add_argument("--ramp-deg", type=float, default=0.0)
    ap.add_argument("--friction", type=float, default=None)
    ap.add_argument("--payload", default=None, help="kg,x,y,z (base frame, metres)")
    ap.add_argument("--stream", default=None, help="write the latest frame here as JPEG (live viewer)")
    ap.add_argument("--stream-fps", type=float, default=25.0)
    ap.add_argument("--live-cmd-port", type=int, default=0)
    ap.add_argument("--live-timeout", type=float, default=0.5)
    ap.add_argument("--print-scene", action="store_true", help="only build the scene and print its path")
    return ap.parse_known_args()


# --------------------------------------------------------------------------- scenes
def _assets(dark: Path, work: Path) -> Path:
    """Copy the robot MJCF + meshes next to our generated scenes (meshdir is resolved from the scene file),
    so nothing is written inside the dark repo. Safe when many workers start at once: each copies into its own
    temp dir and renames it into place; whoever loses the race just uses the winner's copy."""
    src = dark / "xterra_loco" / "mjlab" / "assets" / "dhav1w"
    dst = work / "assets" / "dhav1w"
    want = str((src / "xmls" / "dhav1w.xml").stat().st_mtime)
    stamp = dst / ".src_mtime"
    if stamp.exists() and stamp.read_text() == want and (dst / "xmls" / "dhav1w.xml").exists():
        return dst / "xmls" / "dhav1w.xml"
    (work / "assets").mkdir(parents=True, exist_ok=True)
    tmp = work / "assets" / f".dhav1w.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "xmls").mkdir(parents=True)
    shutil.copy2(src / "xmls" / "dhav1w.xml", tmp / "xmls" / "dhav1w.xml")
    shutil.copytree(src / "meshes", tmp / "meshes")
    (tmp / ".src_mtime").write_text(want)
    if dst.exists():                                   # stale copy (robot model changed): move it aside first
        old = work / "assets" / f".dhav1w.old{os.getpid()}"
        try:
            os.replace(dst, old)
            shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass
    try:
        os.replace(tmp, dst)
    except OSError:                                    # another worker won the race: use its copy
        shutil.rmtree(tmp, ignore_errors=True)
    return dst / "xmls" / "dhav1w.xml"


def _floor(mu):
    fr = "" if mu is None else f' priority="2" condim="6" friction="{mu:g} 0.02 0.01"'
    return ('    <geom name="floor" type="plane" size="0 0 0.05" material="groundplane"'
            f' contype="1" conaffinity="1"{fr}/>\n')


def _ramp_geom(deg, mu):
    th = math.radians(deg)
    h = 0.1
    cx = RAMP_X0 + 0.5 * RAMP_LEN * math.cos(th) + h * math.sin(th)
    cz = 0.5 * RAMP_LEN * math.sin(th) - h * math.cos(th)
    fr = "" if mu is None else f' priority="2" condim="6" friction="{mu:g} 0.02 0.01"'
    return (f'    <geom name="ramp" type="box" size="{RAMP_LEN/2:g} {RAMP_W/2:g} {h:g}" pos="{cx:.4f} 0 {cz:.4f}"'
            f' euler="0 {-th:.6f} 0" material="groundplane" contype="1" conaffinity="1"{fr}/>\n')   # radians: the robot MJCF sets <compiler angle="radian">


def build_scene(dark: Path, work: Path, scene: str, ramp_deg: float, mu) -> Path:
    sys.path.insert(0, str(dark / "scripts"))
    import _scene_builder as SB
    xml = _assets(dark, work)
    SB.register_robot("orgm", xml)
    if scene.endswith(".xml"):
        return Path(scene)
    if scene in ("flat", "ramp"):
        name = f"orgm_{scene}" + (f"_{ramp_deg:g}deg" if scene == "ramp" else "") + (f"_mu{mu:g}" if mu else "")
        body = _floor(mu) + (_ramp_geom(ramp_deg, mu) if scene == "ramp" else "")
        txt = (SB._scene_header(name, "orgm") + "  <worldbody>\n" + SB._SCENE_LIGHT + body
               + "  </worldbody>\n</mujoco>\n")
        return SB.write_scene(txt, name + ".xml", robot="orgm")
    if mu is not None:
        print(f"[orgm] note: --friction ignored for scene {scene!r} (only flat and ramp support it)")
    return Path(SB.resolve_scene(scene, robot="orgm"))


# --------------------------------------------------------------------------- patches
def _patch_payload(S, SL, mujoco, spec_txt):
    kg, px, py, pz = (float(v) for v in spec_txt.split(","))

    def load_model(path, payload_kg=0.0, payload_com_z=0.10):
        spec = mujoco.MjSpec.from_file(str(path))
        base = spec.body("base")
        if base is None:
            raise RuntimeError("no body named 'base'")
        body = base.add_body(name=SL.PAYLOAD_BODY, pos=[px, py, pz])
        g = body.add_geom(name=f"{SL.PAYLOAD_BODY}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=list(SL.PAYLOAD_HALF_SIZE), contype=0, conaffinity=0, rgba=[0.9, 0.4, 0.1, 1.0])
        g.mass = kg
        print(f"[orgm] payload {kg:g} kg at base-frame ({px:+.3f}, {py:+.3f}, {pz:+.3f}) m")
        return spec.compile()

    S.load_model = load_model


def _patch_spawn(S, mujoco, np, ramp_deg):
    orig = S.set_spawn_yaw
    th = math.radians(ramp_deg)

    def set_spawn(model, data, yaw_rad, joint_name="floating_base"):
        if not ramp_deg:
            return orig(model, data, yaw_rad, joint_name)
        adr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)]
        xs, ys, h0 = float(data.qpos[adr]), float(data.qpos[adr + 1]), float(data.qpos[adr + 2])
        n = np.array([-math.sin(th), 0.0, math.cos(th)])                  # surface normal (rises along +x)
        zs = max(0.0, xs - RAMP_X0) * math.tan(th)
        hd = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0])
        hd = hd - hd.dot(n) * n
        hd /= np.linalg.norm(hd)
        yv = np.cross(n, hd)
        R = np.column_stack([hd, yv, n])                                    # body axes in world
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.reshape(-1))
        data.qpos[adr:adr + 3] = np.array([xs, ys, zs]) + (h0 + 0.01) * n
        data.qpos[adr + 3:adr + 7] = q
        print(f"[orgm] spawned on {ramp_deg:g} deg ramp at x={xs:.1f} (surface z={zs:.2f}), yaw={yaw_rad:.2f}")

    S.set_spawn_yaw = set_spawn


def _patch_stream(mujoco, np, path, fps):
    from PIL import Image
    Base = mujoco.Renderer
    st = {"n": 0, "t0": None}
    every = max(1, int(round(25.0 / max(fps, 1.0))))                      # sim2sim renders at 25 fps of sim time

    class StreamRenderer(Base):
        def render(self, *a, **k):
            img = super().render(*a, **k)
            if st["t0"] is None:
                st["t0"] = time.perf_counter()
            st["n"] += 1
            wait = st["t0"] + st["n"] * (2 * 0.02) - time.perf_counter()   # sim2sim renders every 0.04 s of sim time
            if wait > 0:
                time.sleep(wait)                                          # real-time pacing on fast machines
            if st["n"] % every == 0:
                tmp = path + ".tmp"
                Image.fromarray(img).save(tmp, format="JPEG", quality=72)
                os.replace(tmp, path)
            return np.zeros((16, 16, 3), np.uint8)                       # keep sim2sim's frame list tiny

    mujoco.Renderer = StreamRenderer


def _patch_live_cmd(S, port, timeout):
    """Wrap build_context: sim2sim reads its cmd_vel array in place every policy step, so a thread that writes
    into that same array changes the command the policy sees on its next step."""
    import socket
    import threading
    orig = S.build_context

    def build_context(args):
        ctx = orig(args)
        cv = ctx.cmd_vel
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", port))
        sock.settimeout(0.05)

        def listen():
            last, n = time.time(), 0
            while True:
                try:
                    msg, _ = sock.recvfrom(256)
                    v = [float(x) for x in msg.decode().split()[:3]]
                    if len(v) == 3:
                        cv[0], cv[1], cv[2] = v
                        last = time.time()
                        n += 1
                        if n % 250 == 0:
                            print(f"[orgm] live cmd vx={v[0]:+.2f} vy={v[1]:+.2f} wz={v[2]:+.2f}", flush=True)
                except (socket.timeout, ValueError, UnicodeDecodeError):
                    pass
                if time.time() - last > timeout and (cv[0] or cv[1] or cv[2]):
                    cv[0] = cv[1] = cv[2] = 0.0
                    print("[orgm] live cmd: no input -> 0 0 0 (failsafe)", flush=True)

        threading.Thread(target=listen, daemon=True).start()
        print(f"[orgm] driving: command from UDP 127.0.0.1:{port}, failsafe after {timeout:g} s", flush=True)
        return ctx

    S.build_context = build_context


def main():
    ours, rest = _ours()
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not ours.dark:
        raise SystemExit("--dark (or $DARK_REPO) is required")
    dark = Path(ours.dark).expanduser().resolve()
    work = Path(ours.work).expanduser().resolve()
    scene = build_scene(dark, work, ours.scene, ours.ramp_deg, ours.friction)
    if ours.print_scene:
        print(scene)
        return
    import mujoco
    import numpy as np
    import sim2sim_mujoco_dhav1w as S
    import _scene_load as SL

    if ours.payload:
        _patch_payload(S, SL, mujoco, ours.payload)
    _patch_spawn(S, mujoco, np, ours.ramp_deg if ours.scene == "ramp" else 0.0)
    argv = ["--model", str(scene)] + rest
    if ours.scene == "ramp" and "--spawn-x" not in rest:
        argv += ["--spawn-x", str(RAMP_X0 + RAMP_SPAWN_DX * math.cos(math.radians(ours.ramp_deg)))]
    if ours.scene == "ramp" and "--scenario-json" not in rest:
        argv += ["--scenario-json", json.dumps({"family": "ramp", "ramp_deg": ours.ramp_deg,
                                                "attitude_ref_pitch_abs_rad": math.radians(ours.ramp_deg)})]
    if ours.live_cmd_port:
        _patch_live_cmd(S, ours.live_cmd_port, ours.live_timeout)
    if ours.stream:
        _patch_stream(mujoco, np, ours.stream, ours.stream_fps)
        if "--video-out" not in argv:
            argv += ["--video-out", str(work / "stream_dummy.gif"), "--video-width", "640", "--video-height", "360"]
    sys.argv = ["sim2sim_mujoco_dhav1w.py"] + argv
    S.main()


if __name__ == "__main__":
    main()

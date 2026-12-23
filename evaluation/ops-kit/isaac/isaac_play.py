#!/usr/bin/env python3
"""Run an xTerra TorchScript policy (final.pt + deploy.yaml) on DHAV-1W in Isaac Sim / PhysX.

Purpose: a second, independent physics engine for the same policy and the same scenarios as the MuJoCo benchmark
(ops_kit/bench/cases.py). A policy that only works in one contact model is a sim2real risk; agreement between
MuJoCo and PhysX is evidence of transfer. Isaac also gives an RTX-rendered view of the robot when you want one.

Observation, action and actuator handling follow the organisers' sim2sim exactly as declared in deploy.yaml:
  obs  = [cmd(3), 0.25*gyro(3), projected gravity(3), q - q0 with wheels zeroed(16), 0.05*dq(16), last action(16),
          pose command(3) = 0], history_size frames, term-major oldest-first, first frame back-filled
  act  = legs: q0 + scale*a (position PD, kp/kd from deploy.yaml); wheels: clip(5*a, +-60) rad/s (velocity, kd)
  tau  = clipped every physics step by the DC-motor torque-speed law (mjlab dc_motor_clip, same as sim2sim)
Passive joint armature / damping / friction loss are read from the MJCF when --mjcf is given.

Viewing modes (pick per run; training and benchmarking stay headless):
  --headless                         numbers only (fastest)
  --headless --mjpeg-port 8081       follow-camera stream in the Mac's browser through an SSH tunnel (TCP only:
                                     the most reliable way to watch from a vast.ai box)
  --headless --video out.mp4         record the follow camera
  --livestream 2                     full Isaac Sim UI over WebRTC (needs the UDP/TCP ports reachable, see README)

Examples (from the IsaacLab folder, inside the env):
  ./isaaclab.sh -p ~/xterra/ops_kit/isaac/isaac_play.py --usd ~/xterra/usd/dhav1w.usd \
      --policy ~/xterra/dark/submission/final.pt --mjcf ~/xterra/dark/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml \
      --case om_ramp25_vx+0 --headless --out ~/xterra/isaac_runs/om_ramp25_vx+0.json
  ./isaaclab.sh -p .../isaac_play.py ... --cmd 6 0 0 --duration 30 --headless --mjpeg-port 8081 --realtime --loop

Scenes implemented here: flat and ramp (with friction, payload, pushes, spawn yaw). uneven/stairs cases are
skipped (they stay MuJoCo-only).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

from isaaclab.app import AppLauncher

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--usd", required=True, help="robot USD made by convert_robot.sh")
ap.add_argument("--policy", required=True)
ap.add_argument("--deploy", default=None, help="default: deploy.yaml next to the policy")
ap.add_argument("--mjcf", default=None, help="dhav1w.xml: passive armature/damping/frictionloss per joint")
ap.add_argument("--case", default=None, help="case name from ops_kit/bench/cases.py")
ap.add_argument("--cmd", type=float, nargs=3, default=[3.0, 0.0, 0.0])
ap.add_argument("--duration", type=float, default=12.0)
ap.add_argument("--scene", default="flat", choices=["flat", "ramp"])
ap.add_argument("--ramp-deg", type=float, default=0.0)
ap.add_argument("--spawn-yaw", type=float, default=0.0)
ap.add_argument("--friction", type=float, default=None, help="ground friction (default 0.8 = the MJCF wheel value)")
ap.add_argument("--payload", default=None, help="kg,x,y,z in the base frame")
ap.add_argument("--push", type=float, nargs=5, default=None, metavar=("N", "DX", "DY", "T0", "DUR"))
ap.add_argument("--physics-dt", type=float, default=0.001)
ap.add_argument("--out", default=None, help="write metrics JSON here")
ap.add_argument("--video", default=None, help="record the follow camera to this .mp4")
ap.add_argument("--mjpeg-port", type=int, default=0, help="serve the follow camera as MJPEG on localhost:PORT")
ap.add_argument("--realtime", action="store_true", help="pace to wall-clock time (for watching)")
ap.add_argument("--loop", action="store_true", help="restart the scenario when it ends (for watching)")
ap.add_argument("--cam-w", type=int, default=960)
ap.add_argument("--cam-h", type=int, default=540)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if args.video or args.mjpeg_port:
    args.enable_cameras = True
app = AppLauncher(args).app

# ----------------------------------------------------------------------------- after the app is up
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402

RAMP_X0, RAMP_LEN, RAMP_W, RAMP_SPAWN_DX = 2.0, 120.0, 30.0, 15.0     # same geometry as bench/run_case.py
WHEEL_MU = 0.8                                                         # MJCF wheel friction (priority 1)


def load_case():
    if not args.case:
        return
    sys.path.insert(0, str(HERE.parent / "bench"))
    import cases as CASES
    c = {x["name"]: x for x in CASES.build()}.get(args.case)
    if c is None:
        raise SystemExit(f"unknown case {args.case}")
    if c["scene"] not in ("flat", "ramp"):
        print(f"[isaac] case {args.case}: scene {c['scene']} is MuJoCo-only, skipping")
        if args.out:
            Path(args.out).write_text(json.dumps({"case": args.case, "skipped": c["scene"]}))
        app.close()
        sys.exit(0)
    args.cmd = list(c["cmd"])
    args.duration, args.scene, args.ramp_deg = c["duration"], c["scene"], c.get("ramp_deg", 0.0)
    args.spawn_yaw, args.friction = c.get("spawn_yaw", 0.0), c.get("friction")
    args.payload = ",".join(str(v) for v in c["payload"]) if c.get("payload") else None
    args.push = c.get("push")
    args._tags = c.get("tags", [])


load_case()
dep_path = Path(args.deploy) if args.deploy else Path(args.policy).with_name("deploy.yaml")
D = yaml.safe_load(dep_path.read_text())
if args.cmd[0] == "full":
    args.cmd[0] = float(D["twist_command"]["lin_vel_x"][1])
args.cmd = [float(v) for v in args.cmd]

JN = list(D["joint_names"])
assert list(D.get("action_joint_order", JN)) == JN, "action order differs from joint order: extend the mapping"
NJ = len(JN)
Q0 = np.array(D["default_joint_pos"], dtype=np.float64)
KP = np.array(D["stiffness"], dtype=np.float64)
KD = np.array(D["damping"], dtype=np.float64)
EFF = np.array(D["effort_limit"], dtype=np.float64)
ACT = D.get("actuator") or {}
SAT = np.array([s if k == "dc_motor" else np.nan for k, s in zip(ACT.get("kind", []), ACT.get("saturation_effort", []))]
               or [np.nan] * NJ, dtype=np.float64)
VNL = np.array(ACT.get("velocity_limit", [np.nan] * NJ), dtype=np.float64)
POLICY_DT = float(D.get("policy_dt", 0.02))
H = int(D.get("history_size", 10))
N1 = int(D.get("num_one_step_obs", 60))
RAW_CLIP = float(D.get("raw_action_clip", 100.0))
WHEEL = np.array(["wheel" in n for n in JN])
SCALE = np.zeros(NJ)
VCLIP = np.full((NJ, 2), np.inf) * np.array([-1, 1])
for grp in (D.get("actions") or {}).values():
    for i, n in enumerate(grp["joint_names"]):
        j = JN.index(n)
        SCALE[j] = grp["scale"][i]
        if grp.get("clip") and n in grp["clip"]:
            VCLIP[j] = grp["clip"][n]
TERMS = [3, 3, 3, NJ, NJ, NJ]
if N1 == sum(TERMS) + 3:
    TERMS.append(3)
assert sum(TERMS) == N1, f"deploy.yaml num_one_step_obs={N1} does not match the dhav1w layout {TERMS}"
V_CORNER = np.where(np.isfinite(SAT), VNL * (1.0 + EFF / SAT), np.inf)


def dc_clip(tau, dq):
    hi, lo = EFF.copy(), -EFF.copy()
    a = np.isfinite(SAT) & np.isfinite(VNL)
    vc = np.clip(dq[a], -V_CORNER[a], V_CORNER[a])
    hi[a] = np.minimum(SAT[a] * (1.0 - vc / VNL[a]), EFF[a])
    lo[a] = np.maximum(SAT[a] * (-1.0 - vc / VNL[a]), -EFF[a])
    return np.clip(tau, lo, hi)


def passive_from_mjcf():
    arm, damp, fric = {}, {}, {}
    if not args.mjcf:
        return arm, damp, fric
    try:
        import mujoco
        m = mujoco.MjModel.from_xml_path(args.mjcf)
        for n in JN:
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            dof = m.jnt_dofadr[j]
            arm[n], damp[n], fric[n] = float(m.dof_armature[dof]), float(m.dof_damping[dof]), float(m.dof_frictionloss[dof])
        print(f"[isaac] passive joint params from MJCF: armature {sorted(set(arm.values()))}, "
              f"damping {sorted(set(damp.values()))}, friction {sorted(set(fric.values()))}")
    except Exception as e:  # noqa: BLE001
        print(f"[isaac] WARN: could not read {args.mjcf} ({e}); PhysX defaults for armature/damping/friction")
    return arm, damp, fric


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def mat2quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return ((0.25 * s), (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s)
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s)


def spawn_pose():
    h0 = float(D.get("init_pos_z", 0.45))
    yaw = args.spawn_yaw
    if args.scene != "ramp" or not args.ramp_deg:
        return (0.0, 0.0, h0), (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    th = math.radians(args.ramp_deg)
    n = np.array([-math.sin(th), 0.0, math.cos(th)])
    xs = RAMP_X0 + RAMP_SPAWN_DX * math.cos(th)
    zs = (xs - RAMP_X0) * math.tan(th)
    hd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    hd = hd - hd.dot(n) * n
    hd /= np.linalg.norm(hd)
    R = np.column_stack([hd, np.cross(n, hd), n])
    p = np.array([xs, 0.0, zs]) + (h0 + 0.01) * n
    return tuple(float(v) for v in p), tuple(float(v) for v in mat2quat(R))


# ----------------------------------------------------------------------------- scene
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=args.physics_dt, device=args.device))
mu = WHEEL_MU if args.friction is None else float(args.friction)
gmat = sim_utils.RigidBodyMaterialCfg(static_friction=mu, dynamic_friction=mu, restitution=0.0,
                                      friction_combine_mode="min", restitution_combine_mode="min")
ground = sim_utils.GroundPlaneCfg(physics_material=gmat)
ground.func("/World/ground", ground)
light = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.85, 0.85, 0.85))
light.func("/World/light", light)
if args.scene == "ramp" and args.ramp_deg:
    th = math.radians(args.ramp_deg)
    hth = 0.1
    cx = RAMP_X0 + 0.5 * RAMP_LEN * math.cos(th) + hth * math.sin(th)
    cz = 0.5 * RAMP_LEN * math.sin(th) - hth * math.cos(th)
    ramp = sim_utils.CuboidCfg(size=(RAMP_LEN, RAMP_W, 2 * hth), collision_props=sim_utils.CollisionPropertiesCfg(),
                               physics_material=gmat,
                               visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.42, 0.5)))
    ramp.func("/World/ramp", ramp, translation=(cx, 0.0, cz), orientation=(math.cos(-th / 2), 0.0, math.sin(-th / 2), 0.0))

arm, damp, fric = passive_from_mjcf()
act = ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=damp or 0.0)
for k, v in (("armature", arm or None), ("friction", fric or None), ("effort_limit_sim", 1000.0), ("velocity_limit_sim", 200.0)):
    if v is not None and hasattr(act, k):
        setattr(act, k, v)
pos0, rot0 = spawn_pose()
robot = Articulation(ArticulationCfg(
    prim_path="/World/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(Path(args.usd).expanduser()),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=1)),
    init_state=ArticulationCfg.InitialStateCfg(pos=pos0, rot=rot0, joint_pos={n: float(Q0[i]) for i, n in enumerate(JN)},
                                               joint_vel={".*": 0.0}),
    actuators={"all": act}))
rmat = sim_utils.RigidBodyMaterialCfg(static_friction=WHEEL_MU, dynamic_friction=WHEEL_MU, restitution=0.0,
                                      friction_combine_mode="min")
rmat.func("/World/Materials/robot", rmat)
try:
    sim_utils.bind_physics_material("/World/Robot", "/World/Materials/robot")
except Exception as e:  # noqa: BLE001
    print(f"[isaac] WARN: robot material not bound ({e}); robot keeps the USD/PhysX default friction")

cam = None
if args.enable_cameras:
    from isaaclab.sensors import Camera, CameraCfg
    cam = Camera(CameraCfg(prim_path="/World/FollowCam", update_period=0.0, height=args.cam_h, width=args.cam_w,
                           data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=16.0, clipping_range=(0.05, 300.0))))

sim.reset()
names = list(robot.joint_names)
P2I = np.array([names.index(n) for n in JN])          # policy order -> isaac order
I2P = np.argsort(P2I)
policy = torch.jit.load(str(Path(args.policy).expanduser()), map_location="cpu").eval()
torch.set_num_threads(1)
dev = robot.device
DEC = max(1, int(round(POLICY_DT / args.physics_dt)))
print(f"[isaac] {len(names)} joints, policy dt {POLICY_DT} s, physics dt {args.physics_dt} s (x{DEC}), obs {N1}x{H}, "
      f"cmd {args.cmd}, scene {args.scene} {args.ramp_deg:g} deg, mu {mu:g}, payload {args.payload}, push {args.push}")

if args.payload:
    kg, px, py, pz = (float(v) for v in str(args.payload).split(","))
    view = robot.root_physx_view
    ids = torch.tensor([0], dtype=torch.int32)
    masses, coms = view.get_masses().clone(), view.get_coms().clone()
    m0 = float(masses[0, 0])
    c0 = coms[0, 0, :3].clone()
    masses[0, 0] = m0 + kg
    coms[0, 0, :3] = (m0 * c0 + kg * torch.tensor([px, py, pz])) / (m0 + kg)
    view.set_masses(masses, ids)
    view.set_coms(coms, ids)
    print(f"[isaac] payload {kg:g} kg: base mass {m0:.2f} -> {m0 + kg:.2f} kg, base CoM -> {coms[0, 0, :3].tolist()}")

# ----------------------------------------------------------------------------- viewing helpers
LATEST = {"jpg": None}


def mjpeg_server(port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Hd(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path != "/stream":
                b = (b"<html><body style='margin:0;background:#000'><img style='width:100%' src='/stream'>"
                     b"</body></html>")
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            last = None
            try:
                while True:
                    j = LATEST["jpg"]
                    if j is not None and j is not last:
                        last = j
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode()
                                         + b"\r\n\r\n" + j + b"\r\n")
                    time.sleep(0.02)
            except (BrokenPipeError, ConnectionResetError):
                return

    srv = ThreadingHTTPServer(("127.0.0.1", port), Hd)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[isaac] MJPEG on http://127.0.0.1:{port}  (Mac: ssh -L {port}:localhost:{port} vast, then open it)")


if args.mjpeg_port:
    mjpeg_server(args.mjpeg_port)
writer = None
if args.video:
    import imageio
    Path(args.video).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.video, fps=25, quality=7, macro_block_size=8)


def grab_frame(base_p, yaw):
    eye = base_p + np.array([-3.2 * math.cos(yaw) + 1.4 * math.sin(yaw), -3.2 * math.sin(yaw) - 1.4 * math.cos(yaw), 1.2])
    cam.set_world_poses_from_view(torch.tensor([eye], dtype=torch.float32, device=dev),
                                  torch.tensor([base_p + np.array([0, 0, 0.1])], dtype=torch.float32, device=dev))
    sim.render()
    cam.update(POLICY_DT)
    rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
    if writer is not None:
        writer.append_data(rgb)
    if args.mjpeg_port:
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=75)
        LATEST["jpg"] = buf.getvalue()


# ----------------------------------------------------------------------------- rollout
def rpy_from_quat(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def reset_robot():
    root = robot.data.default_root_state.clone()
    robot.write_root_pose_to_sim(root[:, :7])
    robot.write_root_velocity_to_sim(root[:, 7:])
    robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), robot.data.default_joint_vel.clone())
    robot.reset()
    sim.step(render=False)
    robot.update(args.physics_dt)


def rollout():
    reset_robot()
    cmd = np.array(args.cmd, dtype=np.float64)
    hist = np.zeros((H, N1), dtype=np.float32)
    last_a = np.zeros(NJ, dtype=np.float64)
    first = True
    nsteps = int(round(args.duration / POLICY_DT))
    ref = math.radians(args.ramp_deg) if args.scene == "ramp" else 0.0
    log = []
    tip_run, fell_at = 0, None
    wall0 = time.perf_counter()
    for k in range(nsteps):
        t = k * POLICY_DT
        q = robot.data.joint_pos[0].detach().cpu().numpy()[P2I].astype(np.float64)
        dq = robot.data.joint_vel[0].detach().cpu().numpy()[P2I].astype(np.float64)
        w_b = robot.data.root_ang_vel_b[0].detach().cpu().numpy()
        g_b = robot.data.projected_gravity_b[0].detach().cpu().numpy()
        qrel = q - Q0
        qrel[WHEEL] = 0.0
        parts = [cmd, 0.25 * w_b, g_b, qrel, 0.05 * dq, last_a] + ([np.zeros(3)] if len(TERMS) == 7 else [])
        frame = np.concatenate(parts).astype(np.float32)
        if first:
            hist[:] = frame
            first = False
        else:
            hist = np.roll(hist, -1, axis=0)
            hist[-1] = frame
        obs, off = [], 0
        for n in TERMS:                      # term-major, oldest frame first
            obs.append(hist[:, off:off + n].reshape(-1))
            off += n
        x = torch.from_numpy(np.concatenate(obs)[None])
        with torch.inference_mode():
            a = policy(x)[0].numpy().astype(np.float64)
        a = np.clip(a, -RAW_CLIP, RAW_CLIP)
        last_a = a
        q_t = Q0 + SCALE * a
        v_t = np.clip(SCALE * a, VCLIP[:, 0], VCLIP[:, 1])
        for _ in range(DEC):
            qn = robot.data.joint_pos[0].detach().cpu().numpy()[P2I]
            dqn = robot.data.joint_vel[0].detach().cpu().numpy()[P2I]
            tau = np.where(WHEEL, KD * (v_t - dqn), KP * (q_t - qn) - KD * dqn)
            tau = dc_clip(tau, dqn)
            robot.set_joint_effort_target(torch.tensor(tau[I2P], dtype=torch.float32, device=dev)[None])
            if args.push is not None:
                f, dx, dy, t0, dur = args.push
                on = t0 <= t < t0 + dur
                fw = np.array([dx, dy, 0.0]) / max(1e-9, math.hypot(dx, dy)) * (f if on else 0.0)
                qw = robot.data.root_quat_w[0].detach().cpu().numpy()
                Rw = np.array([[1 - 2 * (qw[2] ** 2 + qw[3] ** 2), 2 * (qw[1] * qw[2] - qw[0] * qw[3]), 2 * (qw[1] * qw[3] + qw[0] * qw[2])],
                               [2 * (qw[1] * qw[2] + qw[0] * qw[3]), 1 - 2 * (qw[1] ** 2 + qw[3] ** 2), 2 * (qw[2] * qw[3] - qw[0] * qw[1])],
                               [2 * (qw[1] * qw[3] - qw[0] * qw[2]), 2 * (qw[2] * qw[3] + qw[0] * qw[1]), 1 - 2 * (qw[1] ** 2 + qw[2] ** 2)]])
                fb = Rw.T @ fw                     # Isaac applies body-frame wrenches by default
                robot.set_external_force_and_torque(torch.tensor([[fb]], dtype=torch.float32, device=dev),
                                                    torch.zeros((1, 1, 3), device=dev), body_ids=[0])
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(args.physics_dt)
        pw = robot.data.root_pos_w[0].detach().cpu().numpy()
        qw = robot.data.root_quat_w[0].detach().cpu().numpy()
        vb = robot.data.root_lin_vel_b[0].detach().cpu().numpy()
        r, p, y = rpy_from_quat(qw)
        log.append((t + POLICY_DT, pw[0], pw[1], pw[2], r, p, y, vb[0], vb[1], float(robot.data.root_ang_vel_b[0, 2])))
        tip = abs(r) > 1.0 or abs(p) - ref > 1.0
        tip_run = tip_run + 1 if tip else 0
        if tip_run >= int(0.2 / POLICY_DT) and fell_at is None:
            fell_at = t + POLICY_DT - 0.2
        if cam is not None and (k % 2 == 0):
            grab_frame(pw, y)
        elif not args.headless:
            sim.render()
        if args.realtime:
            lag = wall0 + (k + 1) * POLICY_DT - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
        if not app.is_running():
            break
        if fell_at is not None and t > fell_at + 1.5 and not args.loop:
            break
    return np.array(log), fell_at


def metrics(L, fell_at):
    t = L[:, 0]
    steady = t >= 2.5
    vx = L[:, 7]
    m = {"case": args.case, "engine": "isaac-physx", "cmd": args.cmd, "scene": args.scene, "ramp_deg": args.ramp_deg,
         "friction": args.friction, "payload": args.payload, "push": args.push, "physics_dt": args.physics_dt,
         "fell": fell_at is not None, "fell_at_s": fell_at,
         "roll_max_deg": math.degrees(np.abs(L[:, 4]).max()), "pitch_max_deg": math.degrees(np.abs(L[:, 5]).max()),
         "heading_drift_deg": math.degrees(np.unwrap(L[:, 6])[-1] - L[0, 6]),
         "vx_mean": float(vx[steady].mean()) if steady.any() else None, "vx_peak": float(vx.max()),
         "wz_mean": float(L[steady, 9].mean()) if steady.any() else None,
         "dist_x": float(L[-1, 1] - L[0, 1]), "lateral_m": float(L[-1, 2] - L[0, 2]),
         "base_z_min": float(L[:, 3].min()), "duration_s": float(t[-1])}
    hit = np.flatnonzero(L[:, 1] - L[0, 1] >= 100.0)
    m["t100_s"] = float(t[hit[0]]) if hit.size else None
    return m


while True:
    L, fell_at = rollout()
    M = metrics(L, fell_at)
    print("[isaac] " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in M.items()}))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(M, indent=1))
    if not (args.loop and app.is_running()):
        break
if writer is not None:
    writer.close()
app.close()

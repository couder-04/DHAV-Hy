#!/usr/bin/env python3
"""Interactive Manual Keyboard Teleoperation Controller for DHAV-1W in MuJoCo.

Features:
- Dual Input Listening:
    * MuJoCo 3D Window: Click inside the 3D window to drive using keys and orbit with mouse.
    * Terminal Window: Keystrokes in the running terminal are also captured non-blockingly.
- Multi-Axis Teleoperation:
    * Forward / Reverse velocity [W/S] or [Up/Down] (up to 7.0 m/s sprint)
    * Yaw Steering [A/D] or [Left/Right] (+-0.25 rad/s)
    * Lateral Strafe [Q/E] (+-0.20 m/s)
    * Quick Speed Presets [1]-[7] (1.0 to 7.0 m/s) and [0] (Stop)
    * Emergency Stop / Brake [Space] or [X]
    * Perturbation Pushes: [P]/[O] (lateral +-250N), [I]/[K] (longitudinal +-250N)
    * Stance Height Adjust: [T]/[G] (+-0.02 m)
    * Camera Modes: [C] (Orbit Tracking, Chase Cam, Side Profile, Top-Down, Free Cam)
    * Simulation Reset: [R]
- Clean contract execution matching sim2sim_mujoco_dhav1w (deploy.yaml, term-major layout, DC motor curves).
"""

from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import time
import tty
from pathlib import Path

import numpy as np

# Ensure dark/scripts and project directories are in sys.path
_DARK_SCRIPTS = Path("/home/deepak/Inter_IIT/dark-main/scripts").resolve()
_DARK_ROOT = Path("/home/deepak/Inter_IIT/dark-main").resolve()
_DEEP_ROOT = Path("/home/deepak/Inter_IIT/deep-main").resolve()

for p in [_DARK_SCRIPTS, _DARK_ROOT, _DEEP_ROOT]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import mujoco
from mujoco import viewer as mj_viewer
import torch

import sim2sim_mujoco_dhav1w as drv
import _scene_builder as scenebuild
from _scene_load import load_model
from _actuator import add_actuator_args
from eval_policy_dhav1w import (
    build_runtime,
    index_model,
    ModelIndex,
    PolicyRuntime,
    NUM_JOINTS,
    WHEEL_COLS,
    LEG_COLS,
)


class NonBlockingTerminalInput:
    """Reads single keystrokes from stdin without blocking and without echoing."""

    def __init__(self):
        self.fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        self.old_settings = None
        if self.fd is not None:
            try:
                self.old_settings = termios.tcgetattr(self.fd)
                tty.setcbreak(self.fd)
            except Exception:
                self.old_settings = None

    def poll_key(self) -> str | None:
        if self.fd is None:
            return None
        try:
            rlist, _, _ = select.select([self.fd], [], [], 0.0)
            if rlist:
                ch = os.read(self.fd, 8)
                if not ch:
                    return None
                # Check arrow key escape sequences
                if ch in (b"\x1b[A", b"\x1bOA"):
                    return "UP"
                elif ch in (b"\x1b[B", b"\x1bOB"):
                    return "DOWN"
                elif ch in (b"\x1b[D", b"\x1bOD"):
                    return "LEFT"
                elif ch in (b"\x1b[C", b"\x1bOC"):
                    return "RIGHT"
                try:
                    return ch.decode("utf-8", errors="ignore").lower()
                except Exception:
                    return None
        except Exception:
            pass
        return None

    def close(self):
        if self.fd is not None and self.old_settings is not None:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)
            except Exception:
                pass


def setup_interactive_camera(viewer, base_id: int):
    """Set camera to dynamic tracking mode allowing mouse orbital rotation."""
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = base_id
    viewer.cam.distance = 3.2
    viewer.cam.elevation = -18.0
    viewer.cam.azimuth = 90.0


def parse_args():
    parser = argparse.ArgumentParser(description="Interactive Manual Teleop for DHAV-1W.")
    parser.add_argument(
        "--policy",
        "-p",
        type=str,
        default="/home/deepak/Inter_IIT/deep-main/submission/intercept_fast.pt",
        help="Path to .pt policy checkpoint",
    )
    parser.add_argument(
        "--deploy-cfg",
        type=str,
        default="/home/deepak/Inter_IIT/fast_aux-main/policy_fast/deploy.yaml",
        help="Path to deploy.yaml configuration file",
    )
    parser.add_argument(
        "--terrain",
        type=str,
        default="flat",
        help="Terrain type: flat, uneven, stairs, or path to scene .xml",
    )
    parser.add_argument(
        "--payload-kg",
        type=float,
        default=0.0,
        help="Mount payload mass in kg on base",
    )
    parser.add_argument(
        "--payload-com-z",
        type=float,
        default=0.10,
        help="Payload COM height above base origin in meters",
    )
    add_actuator_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve scene
    if args.terrain.endswith(".xml") and os.path.exists(args.terrain):
        scene_path = Path(args.terrain)
    else:
        scene_path = scenebuild.resolve_scene(args.terrain, robot="dhav1w")

    print("\n" + "=" * 68)
    print("      DHAV-1W WHEELED-QUADRUPED INTERACTIVE MANUAL TELEOPERATION")
    print("=" * 68)
    print(f" Policy Checkpoint : {args.policy}")
    print(f" Deploy Config     : {args.deploy_cfg}")
    print(f" Simulation Scene  : {scene_path} (Terrain: {args.terrain})")
    print("-" * 68)
    print(" KEYBOARD CONTROLS (Active in 3D Viewer Window AND in this Terminal):")
    print("   [W] / [Up Arrow]    : Forward  (+0.25 m/s, up to 7.0 m/s)")
    print("   [S] / [Down Arrow]  : Reverse / Decelerate (-0.25 m/s, down to -2.0 m/s)")
    print("   [A] / [Left Arrow]  : Turn Left   (+0.25 rad/s)")
    print("   [D] / [Right Arrow] : Turn Right  (-0.25 rad/s)")
    print("   [Q] / [E]           : Strafe Left / Right (+-0.20 m/s)")
    print("   [Space] or [X]      : Instant Stop / Brake (Zero Velocity Commands)")
    print("   [1] - [7]           : Speed Presets (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0 m/s)")
    print("   [0]                 : Stop Preset (0.0 m/s)")
    print("   [T] / [G]           : Stance Height Adjust (+-0.02 m)")
    print("   [P] / [O]           : Lateral Push +-250 N for 0.1s")
    print("   [I] / [K]           : Longitudinal Push +-250 N for 0.1s")
    print("   [C]                 : Cycle Camera (Orbit, Chase, Side, Top, Free)")
    print("   [R]                 : Reset Robot to Origin")
    print("   [Ctrl+C]            : Quit Simulation")
    print("-" * 68)
    print(" MOUSE CONTROLS (in 3D Viewer):")
    print("   Left Click + Drag   : 360-Degree Orbit Camera View")
    print("   Right Click / Wheel : Zoom Camera In / Out")
    print("   Middle Click + Drag : Pan Camera Position")
    print("=" * 68 + "\n")

    # Load model and initialize simulation
    model = load_model(str(scene_path), args.payload_kg, args.payload_com_z)
    data = mujoco.MjData(model)
    idx = index_model(model)

    # Load policy runtime
    rt = build_runtime(
        label="teleop",
        policy_path=str(args.policy),
        deploy_override=args.deploy_cfg,
        legacy=False,
        cmd_pose=None,
        actuator_args=args,
    )

    # State variables
    cmd_target_vel = np.zeros(3, dtype=np.float32)
    cmd_smoothed_vel = np.zeros(3, dtype=np.float32)
    cmd_vel = np.zeros(3, dtype=np.float32)
    cmd_pose = np.zeros(3, dtype=np.float32)

    cmd_height_dev = 0.0
    cmd_pitch = 0.0

    push_timer = 0.0
    push_force_world = np.zeros(3, dtype=np.float64)
    push_label = "OFF"
    should_reset = False

    camera_modes = [
        "Orbit Tracking",
        "Chase Cam",
        "Side Profile",
        "Top-Down",
        "Free Cam",
    ]
    cam_mode_idx = 0

    def apply_action_trigger(action_type: str):
        nonlocal cmd_target_vel, cmd_height_dev, push_timer, push_force_world, push_label, should_reset, cam_mode_idx
        if action_type == "FWD":
            cmd_target_vel[0] = float(np.clip(cmd_target_vel[0] + 0.25, -2.0, 7.5))
        elif action_type == "BACK":
            cmd_target_vel[0] = float(np.clip(cmd_target_vel[0] - 0.25, -2.0, 7.5))
        elif action_type == "LEFT":
            cmd_target_vel[2] = float(np.clip(cmd_target_vel[2] + 0.25, -2.5, 2.5))
        elif action_type == "RIGHT":
            cmd_target_vel[2] = float(np.clip(cmd_target_vel[2] - 0.25, -2.5, 2.5))
        elif action_type == "STRAFE_LEFT":
            cmd_target_vel[1] = float(np.clip(cmd_target_vel[1] + 0.20, -1.0, 1.0))
        elif action_type == "STRAFE_RIGHT":
            cmd_target_vel[1] = float(np.clip(cmd_target_vel[1] - 0.20, -1.0, 1.0))
        elif action_type == "STOP":
            cmd_target_vel[:] = 0.0
        elif action_type.startswith("PRESET_"):
            spd = float(action_type.split("_")[1])
            cmd_target_vel[0] = spd
            cmd_target_vel[1] = 0.0
            cmd_target_vel[2] = 0.0
        elif action_type == "HEIGHT_UP":
            cmd_height_dev = float(np.clip(cmd_height_dev + 0.02, -0.20, 0.08))
        elif action_type == "HEIGHT_DOWN":
            cmd_height_dev = float(np.clip(cmd_height_dev - 0.02, -0.20, 0.08))
        elif action_type == "CAM_CYCLE":
            cam_mode_idx = (cam_mode_idx + 1) % len(camera_modes)
        elif action_type == "RESET":
            should_reset = True
        elif action_type == "PUSH_LAT_P":
            push_force_world = np.array([0.0, 250.0, 0.0])
            push_timer = 0.1
            push_label = "+250N LAT"
        elif action_type == "PUSH_LAT_N":
            push_force_world = np.array([0.0, -250.0, 0.0])
            push_timer = 0.1
            push_label = "-250N LAT"
        elif action_type == "PUSH_LON_P":
            push_force_world = np.array([250.0, 0.0, 0.0])
            push_timer = 0.1
            push_label = "+250N FWD"
        elif action_type == "PUSH_LON_N":
            push_force_world = np.array([-250.0, 0.0, 0.0])
            push_timer = 0.1
            push_label = "-250N REV"

    def key_callback(keycode: int):
        # GLFW keycodes
        if keycode in (265, 87):  # Up Arrow / W
            apply_action_trigger("FWD")
        elif keycode in (264, 83):  # Down Arrow / S
            apply_action_trigger("BACK")
        elif keycode in (263, 65):  # Left Arrow / A
            apply_action_trigger("LEFT")
        elif keycode in (262, 68):  # Right Arrow / D
            apply_action_trigger("RIGHT")
        elif keycode == 81:  # Q
            apply_action_trigger("STRAFE_LEFT")
        elif keycode == 69:  # E
            apply_action_trigger("STRAFE_RIGHT")
        elif keycode in (32, 88):  # Space / X
            apply_action_trigger("STOP")
        elif 49 <= keycode <= 55:  # '1'..'7'
            apply_action_trigger(f"PRESET_{float(keycode - 48):.1f}")
        elif keycode == 48:  # '0'
            apply_action_trigger("PRESET_0.0")
        elif keycode == 84:  # T
            apply_action_trigger("HEIGHT_UP")
        elif keycode == 71:  # G
            apply_action_trigger("HEIGHT_DOWN")
        elif keycode == 67:  # C
            apply_action_trigger("CAM_CYCLE")
        elif keycode == 82:  # R
            apply_action_trigger("RESET")
        elif keycode == 80:  # P
            apply_action_trigger("PUSH_LAT_P")
        elif keycode == 79:  # O
            apply_action_trigger("PUSH_LAT_N")
        elif keycode == 73:  # I
            apply_action_trigger("PUSH_LON_P")
        elif keycode == 75:  # K
            apply_action_trigger("PUSH_LON_N")

    def handle_terminal_char(ch: str):
        if ch in ("w", "UP"):
            apply_action_trigger("FWD")
        elif ch in ("s", "DOWN"):
            apply_action_trigger("BACK")
        elif ch in ("a", "LEFT"):
            apply_action_trigger("LEFT")
        elif ch in ("d", "RIGHT"):
            apply_action_trigger("RIGHT")
        elif ch == "q":
            apply_action_trigger("STRAFE_LEFT")
        elif ch == "e":
            apply_action_trigger("STRAFE_RIGHT")
        elif ch in (" ", "x"):
            apply_action_trigger("STOP")
        elif ch in ("1", "2", "3", "4", "5", "6", "7"):
            apply_action_trigger(f"PRESET_{float(ch):.1f}")
        elif ch == "0":
            apply_action_trigger("PRESET_0.0")
        elif ch == "t":
            apply_action_trigger("HEIGHT_UP")
        elif ch == "g":
            apply_action_trigger("HEIGHT_DOWN")
        elif ch == "c":
            apply_action_trigger("CAM_CYCLE")
        elif ch == "r":
            apply_action_trigger("RESET")
        elif ch == "p":
            apply_action_trigger("PUSH_LAT_P")
        elif ch == "o":
            apply_action_trigger("PUSH_LAT_N")
        elif ch == "i":
            apply_action_trigger("PUSH_LON_P")
        elif ch == "k":
            apply_action_trigger("PUSH_LON_N")

    def do_reset():
        nonlocal history_primed, last_action, ctrl_targets, prev_pos_xy, total_distance
        nonlocal cmd_smoothed_vel, cmd_target_vel, cmd_vel, last_unstick_time, prev_target_high
        nonlocal is_trotting, target_yaw, ignite_timer
        mujoco.mj_resetData(model, data)
        qadr = idx.floating_base_qadr
        data.qpos[qadr + 2] = rt.spawn_z
        data.qpos[qadr + 3] = float(np.cos(0.5 * rt.spawn_yaw))
        data.qpos[qadr + 4] = 0.0
        data.qpos[qadr + 5] = 0.0
        data.qpos[qadr + 6] = float(np.sin(0.5 * rt.spawn_yaw))
        for i in range(NUM_JOINTS):
            data.qpos[idx.qpos_idx[i]] = rt.default_joint_pos[i]
        data.qvel[:] = 0.0
        data.ctrl[:] = 0.0
        data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(model, data)

        last_unstick_time = -10.0
        prev_target_high = False
        is_trotting = False
        ignite_timer = 0.0
        target_yaw = float(rt.spawn_yaw)

        # Clear policy recurrent memory on reset
        if hasattr(rt.policy, "base") and hasattr(rt.policy.base, "hx"):
            try:
                rt.policy.base.hx.zero_()
            except Exception:
                pass
        elif hasattr(rt.policy, "hx"):
            try:
                rt.policy.hx.zero_()
            except Exception:
                pass

        history_primed = False
        stuck_timer = 0.0
        last_action.fill(0.0)
        ctrl_targets = rt.default_joint_pos.copy()
        for i in range(NUM_JOINTS):
            if rt.per_joint_kind[i] == "velocity":
                ctrl_targets[i] = 0.0
        prev_pos_xy = np.copy(data.xpos[idx.base_id][:2])
        total_distance = 0.0
        cmd_smoothed_vel.fill(0.0)
        cmd_target_vel.fill(0.0)
        cmd_vel.fill(0.0)

    # Initialize terminal reader
    term_input = NonBlockingTerminalInput()

    # Pre-allocate stepping buffers
    qpos_idx_arr = np.array(idx.qpos_idx, dtype=np.int32)
    dof_idx_arr = np.array(idx.dof_idx, dtype=np.int32)
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)

    num_one_step_obs = rt.num_one_step_obs
    num_obs_history = rt.num_obs_history
    history_slots = num_obs_history // num_one_step_obs
    obs_history = np.zeros(num_obs_history, dtype=np.float32)
    history_primed = False
    last_action = np.zeros(NUM_JOINTS, dtype=np.float32)
    ctrl_targets = rt.default_joint_pos.copy()
    prev_pos_xy = np.zeros(2, dtype=np.float64)
    total_distance = 0.0

    sim_dt = float(model.opt.timestep)
    policy_dt = rt.policy_dt
    decimation = max(1, int(round(policy_dt / sim_dt)))
    robot_mass = (
        float(model.body_subtreemass[idx.base_id])
        if hasattr(model, "body_subtreemass")
        else 23.0
    )
    robot_weight_n = robot_mass * 9.81

    # Wheel sensor IDs for ground contact tracking
    wheel_sensor_adrs = []
    for leg in ["FL", "FR", "RL", "RR"]:
        sid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, f"{leg}_wheel_force_sensor"
        )
        wheel_sensor_adrs.append(model.sensor_adr[sid] if sid >= 0 else -1)

    do_reset()

    # Launch passive viewer
    viewer = mj_viewer.launch_passive(model, data, key_callback=key_callback)
    setup_interactive_camera(viewer, idx.base_id)

    print("[INFO] Simulation viewer active. Teleoperation started.\n")

    last_hud_time = time.time()
    last_overlay_time = 0.0
    last_unstick_time = -10.0
    prev_target_high = False
    is_trotting = False
    ignite_timer = 0.0
    target_yaw = float(rt.spawn_yaw)
    gov_status_str = "ROLL (Pure Wheeled)"

    # Joint group indices
    LEFT_WHEELS = [3, 11]
    RIGHT_WHEELS = [7, 15]
    THIGH_COLS = [1, 5, 9, 13]
    CALF_COLS = [2, 6, 10, 14]

    try:
        while viewer.is_running():
            wall_loop_start = time.perf_counter()

            # Check non-blocking terminal keystrokes
            term_key = term_input.poll_key()
            if term_key is not None:
                handle_terminal_char(term_key)

            if should_reset:
                do_reset()
                should_reset = False

            # Rate-limit commanded velocities:
            # Smooth acceleration and deceleration rate-limiting (3.5 m/s^2) prevents
            # nose-dives, pitch wheelies, and torque spikes across transitions.
            max_d_vx = 3.5 * policy_dt
            cmd_smoothed_vel[0] += float(
                np.clip(cmd_target_vel[0] - cmd_smoothed_vel[0], -max_d_vx, max_d_vx)
            )

            max_dvy = 2.0 * policy_dt
            max_dwz = 2.5 * policy_dt
            cmd_smoothed_vel[1] += float(
                np.clip(cmd_target_vel[1] - cmd_smoothed_vel[1], -max_dvy, max_dvy)
            )
            cmd_smoothed_vel[2] += float(
                np.clip(cmd_target_vel[2] - cmd_smoothed_vel[2], -max_dwz, max_dwz)
            )
            cmd_vel[:] = cmd_smoothed_vel[:]

            cmd_pose[0] = cmd_height_dev
            cmd_pose[1] = cmd_pitch
            cmd_pose[2] = 0.0

            # 1. State queries
            jpos = np.array(
                [data.qpos[idx.qpos_idx[i]] for i in range(NUM_JOINTS)],
                dtype=np.float32,
            )
            jvel = np.array(
                [data.qvel[idx.dof_idx[i]] for i in range(NUM_JOINTS)],
                dtype=np.float32,
            )
            rot = drv._rot_from_quat(data.xquat[idx.base_id])
            proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
            lin_vel = drv.root_link_lin_vel_b(data, idx.base_id, rot).astype(
                np.float32
            )
            actual_speed = float(np.linalg.norm(lin_vel[:2]))

            # Clean edge-triggered gait transition:
            # Speeds <= 3.05 m/s: robot rolls stably on wheels (up to motor limit ~2.95-3.00 m/s).
            # Crossing > 3.05 m/s: 0.35s ignition kick into the trotting limit cycle.
            # Once trotting is engaged, sustained mapping keeps the trot alive without stance collapse.
            if cmd_target_vel[0] > 3.05 and not is_trotting:
                is_trotting = True
                ignite_timer = 0.35
                if hasattr(rt.policy, "base") and hasattr(rt.policy.base, "hx"):
                    try:
                        rt.policy.base.hx.zero_()
                    except Exception:
                        pass
                elif hasattr(rt.policy, "hx"):
                    try:
                        rt.policy.hx.zero_()
                    except Exception:
                        pass
            elif cmd_target_vel[0] <= 3.05 and is_trotting:
                is_trotting = False
                ignite_timer = 0.0

            rpy = drv._rpy_from_rot(rot)
            roll_deg = float(np.degrees(rpy[0]))
            pitch_deg = float(np.degrees(rpy[1]))
            yaw_deg = float(np.degrees(rpy[2]))

            joint_pos_rel = jpos - rt.default_joint_pos
            for j in WHEEL_COLS:
                joint_pos_rel[j] = 0.0

            # Heading Lock & Steer Computation
            if abs(cmd_target_vel[2]) > 0.05:
                target_yaw = float(rpy[2])
                cmd_wz_net = float(cmd_target_vel[2])
                yaw_err = 0.0
            else:
                yaw_err = float((rpy[2] - target_yaw + np.pi) % (2 * np.pi) - np.pi)
                # Network yaw stabilization: coordinates leg placements and hip banking
                cmd_wz_net = float(np.clip(-1.6 * yaw_err - 0.10 * ang_vel[2], -0.25, 0.25))

            # 2. Assemble observation
            # Dynamic monotonic feedforward velocity mapping:
            # In rolling mode (<= 2.95 m/s): feeds cmd_vel[0] directly.
            # In trotting mode (> 2.95 m/s): maintains sustained limit-cycle feed (>= 3.7 m/s)
            # preventing gait extinction while accurately tracking commanded speed.
            obs_cmd_vel = cmd_vel.copy()
            obs_cmd_vel[2] = cmd_wz_net

            if is_trotting:
                if ignite_timer > 0.0:
                    obs_cmd_vel[0] = 5.0
                    ignite_timer -= policy_dt
                else:
                    obs_cmd_vel[0] = float(np.clip(4.1 + (cmd_target_vel[0] - 3.1) * 0.75, 4.1, 7.0))

            parts = [
                obs_cmd_vel,
                ang_vel * 0.25,
                proj_grav,
                joint_pos_rel,
                jvel * 0.05,
                last_action.copy(),
            ]
            if rt.has_pose_cmd:
                parts.append(cmd_pose.copy())

            current_obs = np.concatenate(parts).astype(np.float32)

            if not history_primed:
                obs_history = np.tile(current_obs, history_slots)
                history_primed = True
            else:
                obs_history = np.concatenate(
                    [
                        current_obs,
                        obs_history[: num_obs_history - num_one_step_obs],
                    ]
                ).astype(np.float32)

            net_in = drv._policy_input(
                obs_history,
                rt.history_layout,
                num_one_step_obs,
                rt.has_pose_cmd,
            )

            # 3. Policy forward pass
            with torch.no_grad():
                obs_t = torch.from_numpy(net_in).unsqueeze(0)
                if hasattr(rt.policy, "act_inference") and rt.kind in (
                    "mlp",
                    "hybrid",
                ):
                    a = rt.policy.act_inference(obs_t)
                else:
                    a = rt.policy(obs_t)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)

            if not np.all(np.isfinite(actions)):
                actions.fill(0.0)

            # --- 1. Mode Status ---
            if is_trotting:
                gov_status_str = f"TROT ({cmd_target_vel[0]:.2f} m/s | SAFE STANCE)"
            else:
                gov_status_str = f"ROLL ({cmd_target_vel[0]:.2f} m/s | NATURAL STANCE)"

            # --- 2. Active Zero-Drift Steering & Heading Lock ---
            if abs(cmd_target_vel[2]) <= 0.05:
                # Straight driving: zero-drift heading lock
                if not is_trotting:
                    # In rolling mode, 4 wheels firmly planted -> differential wheel drive locks yaw to zero
                    steer = float(np.clip(1.5 * yaw_err + 0.35 * ang_vel[2], -2.0, 2.0))
                    actions[LEFT_WHEELS] = np.clip(actions[LEFT_WHEELS] + steer, -rt.raw_action_clip, rt.raw_action_clip)
                    actions[RIGHT_WHEELS] = np.clip(actions[RIGHT_WHEELS] - steer, -rt.raw_action_clip, rt.raw_action_clip)
            else:
                # Active turning command from user
                turn_steer = float(np.clip(cmd_target_vel[2] * 2.0, -3.0, 3.0))
                actions[LEFT_WHEELS] = np.clip(actions[LEFT_WHEELS] - turn_steer, -rt.raw_action_clip, rt.raw_action_clip)
                actions[RIGHT_WHEELS] = np.clip(actions[RIGHT_WHEELS] + turn_steer, -rt.raw_action_clip, rt.raw_action_clip)

            if rt.raw_action_clip is not None:
                actions = np.clip(
                    actions, -rt.raw_action_clip, rt.raw_action_clip
                )

            last_action[:] = actions[:]

            # 4. Target joint computation (clean competition contract)
            for a_idx in range(NUM_JOINTS):
                j = int(rt.action_to_joint[a_idx])
                if rt.per_joint_kind[j] == "position":
                    raw = float(actions[a_idx])
                    raw_target = (
                        float(rt.default_joint_pos[j])
                        + raw * float(rt.per_joint_scale[j])
                    )
                    ctrl_targets[j] = float(
                        np.clip(raw_target, rt.target_lo[j], rt.target_hi[j])
                    )
                else:
                    raw = float(actions[a_idx])
                    raw_target = raw * float(rt.per_joint_scale[j])
                    ctrl_targets[j] = float(
                        np.clip(raw_target, rt.target_lo[j], rt.target_hi[j])
                    )

            # --- 5. Active Safe Stance Governor ---
            # In rolling/static mode: Clean natural posture (ZERO distortion when cmd_height_dev == 0.0)
            # completely eliminating any unnatural leg splaying in static standing.
            # In trotting mode: Gentle calf extension provides safe belly clearance (> 26 cm)
            # without modifying thigh angles, preserving level torso pitch (< 4 deg).
            if not is_trotting:
                stance_delta = float(np.clip(cmd_height_dev * 1.5, -0.20, 0.20))
                if abs(stance_delta) > 1e-4:
                    for c, t in zip(CALF_COLS, THIGH_COLS):
                        ctrl_targets[c] = float(np.clip(ctrl_targets[c] + stance_delta, rt.target_lo[c], rt.target_hi[c]))
                        ctrl_targets[t] = float(np.clip(ctrl_targets[t] - 0.5 * stance_delta, rt.target_lo[t], rt.target_hi[t]))
            else:
                # Safe stance calf extension is already baked into final.pt (+0.04 rad).
                # Manual T/G height adjustments are applied on top proportionally.
                trot_calf_lift = float(np.clip(cmd_height_dev * 0.8, -0.10, 0.10))
                if abs(trot_calf_lift) > 1e-4:
                    for c in CALF_COLS:
                        ctrl_targets[c] = float(np.clip(ctrl_targets[c] + trot_calf_lift, rt.target_lo[c], rt.target_hi[c]))

            # --- Physics Substepping Loop ---
            for _ in range(decimation):
                if push_timer > 0.0:
                    data.xfrc_applied[idx.base_id, :3] = push_force_world
                    push_timer -= sim_dt
                    if push_timer <= 0.0:
                        push_timer = 0.0
                        data.xfrc_applied[idx.base_id, :3] = 0.0
                        push_label = "OFF"
                else:
                    data.xfrc_applied[idx.base_id, :3] = 0.0

                q_step = data.qpos[qpos_idx_arr]
                dq_step = data.qvel[dof_idx_arr]
                tau_step_des = np.where(
                    pos_mask,
                    rt.kp * (ctrl_targets - q_step) + rt.kd * (-dq_step),
                    rt.kd * (ctrl_targets - dq_step),
                )
                tau_step = rt.actuator.clip(tau_step_des, dq_step)[0]
                for i in range(NUM_JOINTS):
                    act_adr = idx.act_idx[i]
                    if act_adr >= 0:
                        data.ctrl[act_adr] = float(tau_step[i])

                mujoco.mj_step(model, data)

            # Update odometry
            curr_pos_xy = data.xpos[idx.base_id][:2]
            d_dist = float(np.linalg.norm(curr_pos_xy - prev_pos_xy))
            if d_dist < 0.5:
                total_distance += d_dist
            prev_pos_xy = np.copy(curr_pos_xy)

            curr_z = float(data.xpos[idx.base_id][2])
            curr_vx = float(lin_vel[0])
            curr_vy = float(lin_vel[1])
            curr_wz = float(ang_vel[2])

            # Mechanical power & CoT
            qvel_act = data.qvel[dof_idx_arr]
            qfrc_act = data.qfrc_actuator[dof_idx_arr]
            curr_power = float(np.sum(np.abs(qvel_act * qfrc_act)))
            cot = float(curr_power / (robot_weight_n * max(abs(curr_vx), 0.15)))

            # Wheel contacts
            contacts = []
            for adr in wheel_sensor_adrs:
                if adr >= 0:
                    f_z = float(data.sensordata[adr + 2])
                    contacts.append("ON" if f_z > 5.0 else "--")
                else:
                    contacts.append("--")
            contact_str = f"FL:{contacts[0]} FR:{contacts[1]} RL:{contacts[2]} RR:{contacts[3]}"

            # Dynamic Camera Switching
            if cam_mode_idx == 1:  # Chase Cam
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = idx.base_id
                viewer.cam.distance = 2.8
                viewer.cam.elevation = -12.0
                viewer.cam.azimuth = float(yaw_deg + 90.0)
            elif cam_mode_idx == 2:  # Side Profile
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = idx.base_id
                viewer.cam.distance = 3.5
                viewer.cam.elevation = 0.0
                viewer.cam.azimuth = float(yaw_deg + 180.0)
            elif cam_mode_idx == 3:  # Top-Down
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = idx.base_id
                viewer.cam.elevation = -89.0
                viewer.cam.distance = 4.5
            elif cam_mode_idx == 4:  # Free Cam
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            else:  # Orbit Tracking
                if viewer.cam.type != mujoco.mjtCamera.mjCAMERA_TRACKING:
                    setup_interactive_camera(viewer, idx.base_id)

            now = time.time()

            # Update On-Screen 3D Overlay HUD in MuJoCo viewer
            if now - last_overlay_time >= 0.05:
                overlay_left = (
                    f"DHAV-1W TELEMETRY (50 Hz)\n"
                    f"CMD : vx={cmd_target_vel[0]:+.2f}  vy={cmd_target_vel[1]:+.2f}  wz={cmd_target_vel[2]:+.2f} m/s\n"
                    f"ACT : vx={curr_vx:+.2f}  vy={curr_vy:+.2f}  wz={curr_wz:+.2f} m/s\n"
                    f"SPD : {actual_speed:.2f} m/s ({actual_speed*3.6:.1f} km/h) | Dist: {total_distance:.1f} m\n"
                    f"MODE: {gov_status_str} | YAW LOCK: {np.degrees(target_yaw):+.1f}°\n"
                    f"BASE: z={curr_z:.3f} m  |  Roll={roll_deg:+.1f}° Pitch={pitch_deg:+.1f}°\n"
                    f"CLEARANCE: {max(0.0, curr_z - 0.057)*100.0:.1f} cm (Belly) | WHEELS: {contact_str}\n"
                    f"POWER : {curr_power:.0f} W  |  Cost of Transport: {cot:.2f}"
                )
                overlay_right = (
                    f"DRIVE CONTROLS\n"
                    f"W/S: Speed | A/D: Turn | Q/E: Strafe\n"
                    f"SPACE: Stop | 1-7: Speed Presets\n"
                    f"T/G: Stance Height Adjust (Dev: {cmd_height_dev:+.2f}m)\n"
                    f"P/O/I/K: Push Disturbances\n"
                    f"Camera: [{camera_modes[cam_mode_idx]}] (Press C)\n"
                    f"Push: {push_label}"
                )

                hud_texts = [
                    (
                        int(mujoco.mjtFontScale.mjFONTSCALE_100),
                        int(mujoco.mjtGridPos.mjGRID_TOPLEFT),
                        overlay_left,
                        None,
                    ),
                    (
                        int(mujoco.mjtFontScale.mjFONTSCALE_100),
                        int(mujoco.mjtGridPos.mjGRID_TOPRIGHT),
                        overlay_right,
                        None,
                    ),
                ]
                viewer.set_texts(hud_texts)
                last_overlay_time = now

            viewer.sync()

            # Terminal HUD
            if now - last_hud_time >= 0.15:
                sys.stdout.write(
                    f"\r[TELEOP] CMD: vx={cmd_target_vel[0]:+.2f} vy={cmd_target_vel[1]:+.2f} wz={cmd_target_vel[2]:+.2f} | "
                    f"ACT: vx={curr_vx:+.2f} vy={curr_vy:+.2f} wz={curr_wz:+.2f} ({actual_speed:.2f} m/s) | "
                    f"H={curr_z:.3f}m | R={roll_deg:+.1f}° P={pitch_deg:+.1f}° | "
                    f"CoT={cot:.2f} ({curr_power:.0f}W) | Dist={total_distance:.1f}m | "
                    f"Cam:{camera_modes[cam_mode_idx][:10]}   "
                )
                sys.stdout.flush()
                last_hud_time = now

            # Pacing
            elapsed = time.perf_counter() - wall_loop_start
            sleep_time = policy_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n\n[INFO] Manual teleoperation stopped by user.")
    finally:
        term_input.close()
        if viewer is not None:
            try:
                viewer.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()


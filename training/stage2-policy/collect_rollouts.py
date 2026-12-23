"""Rollout data collection pipeline for Stage 2 Guesser.

Generates realistic episodic rollouts across diverse terrains and dynamics conditions:
- Terrains: flat ground, stairs, sloped surfaces
- Varied velocity commands: vx [-1.0, 3.5] m/s, vy [-0.5, 0.5] m/s, wz [-1.5, 1.5] rad/s
- Pose commands: height, pitch, roll
- Physical variations:
    * grip (friction coefficient mu in [0.4, 1.2])
    * payload (added trunk mass in [0.0, 8.0] kg)
    * slope (inclination angle in [-0.2, 0.2] rad)
    * motor strength (actuator strength scale in [0.8, 1.2])
    * push perturbations (burst disturbance forces in [-40, 40] N)

Extracts:
1. 60-number observation frame:
   - [0:3]   cmd: (vx, vy, wz)
   - [3:6]   gyro: base angular velocity body frame * 0.25 (3)
   - [6:9]   gravity: projected gravity vector (3)
   - [9:25]  joint_pos: relative joint positions (16, wheels zeroed)
   - [25:41] joint_vel: joint velocities * 0.05 (16)
   - [41:57] last_action: last policy actions applied (16)
   - [57:60] pose_cmd: base pose deviation command (3)

2. 18 ground-truth targets (matching stage2.constants.TARGET_NAMES):
   - [0:3]   vx, vy, vz (base linear velocity in body frame, m/s)
   - [3]     height (base height relative to terrain surface, m)
   - [4:8]   contact_FL, contact_FR, contact_RL, contact_RR (0 or 1)
   - [8:12]  slip_FL, slip_FR, slip_RL, slip_RR (wheel slip ratio [0, 1])
   - [12]    grip (friction coefficient mu)
   - [13]    payload (added base mass, kg)
   - [14]    slope (terrain slope / inclination angle, rad)
   - [15]    motor_strength (actuator torque scale factor [0.8, 1.2])
   - [16:18] push_x, push_y (external disturbance force on base, N)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
import torch

# Ensure RL root and recurrent/scripts are importable
RL_ROOT = Path("/home/sai/Desktop/RL")
if str(RL_ROOT) not in sys.path:
    sys.path.insert(0, str(RL_ROOT))

RECURRENT_SCRIPTS = RL_ROOT / "recurrent" / "scripts"
if str(RECURRENT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RECURRENT_SCRIPTS))

import sim2sim_mujoco_dhav1w as drv
from _actuator import ActuatorModel, add_actuator_args
from _contacts import ContactProbe

from stage2.constants import (
    ONE_STEP_OBS_DIM,
    NUM_TARGETS,
    TARGET_NAMES,
    DEFAULT_MAX_HISTORY,
    TARGET_NAME_TO_IDX,
)

ap_act = argparse.ArgumentParser()
add_actuator_args(ap_act)
DEFAULT_ACTUATOR_ARGS = ap_act.parse_args([])

XML_DIR = RL_ROOT / "recurrent" / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "xmls"
FOOT_GEOM_NAMES = [
    "FL_wheel_collision",
    "FR_wheel_collision",
    "RL_wheel_collision",
    "RR_wheel_collision",
]
WHEEL_COLS = drv.WHEEL_COLUMN_IDX  # [3, 7, 11, 15]
WHEEL_RADIUS = drv.WHEEL_RADIUS    # 0.086 m


def get_scene_path_for_slope(slope_rad: float) -> str:
    """Creates/reuses a scene XML file with tilted floor geom in XML_DIR."""
    if abs(slope_rad) < 1e-4:
        return str(XML_DIR / "scene_flat.xml")

    slope_tag = int(round(slope_rad * 1000))
    slope_file = XML_DIR / f"scene_slope_{slope_tag}.xml"

    if not slope_file.exists():
        with open(XML_DIR / "scene_flat.xml", "r") as f:
            xml_content = f.read()

        half_th = slope_rad / 2.0
        qw, qy = float(np.cos(half_th)), float(np.sin(half_th))
        quat_str = f'quat="{qw:.6f} 0 {qy:.6f} 0"'

        old_geom = '<geom name="floor" type="plane" size="0 0 0.05" material="groundplane" contype="1" conaffinity="1"/>'
        new_geom = f'<geom name="floor" type="plane" size="0 0 0.05" material="groundplane" contype="1" conaffinity="1" {quat_str}/>'
        xml_content = xml_content.replace(old_geom, new_geom)
        with open(slope_file, "w") as f:
            f.write(xml_content)

    return str(slope_file)


def extract_ground_truth_targets(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_id: int,
    rot: np.ndarray,
    probe: ContactProbe,
    grip: float,
    payload_kg: float,
    slope_rad: float,
    motor_strength: float,
    push_x: float,
    push_y: float,
) -> np.ndarray:
    """Extracts the exact 18-d ground truth vector y_t."""
    targets = np.zeros(NUM_TARGETS, dtype=np.float32)

    # 1. Base linear velocity in body frame (vx, vy, vz)
    lin_vel_b = drv.root_link_lin_vel_b(data, base_id, rot)
    targets[0] = lin_vel_b[0]
    targets[1] = lin_vel_b[1]
    targets[2] = lin_vel_b[2]

    # 2. Base height relative to terrain surface (m)
    base_pos = data.xpos[base_id]
    if abs(slope_rad) > 1e-4:
        # Plane normal n = [-sin(theta), 0, cos(theta)]
        n = np.array([-np.sin(slope_rad), 0.0, np.cos(slope_rad)])
        plane_dist = np.dot(base_pos, n)
        targets[3] = float(plane_dist)
    else:
        targets[3] = float(base_pos[2])

    # 3. 4 Wheel Contacts (FL, FR, RL, RR)
    normal, tangent, world = probe.read(model, data)
    for i in range(4):
        targets[4 + i] = 1.0 if normal[i] > 1.0 else 0.0

    # 4. 4 Wheel Slips (slip ratio [0, 1])
    vx = abs(lin_vel_b[0])
    for i, widx in enumerate(WHEEL_COLS):
        wheel_dof = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, drv.POLICY_JOINT_NAMES[widx])]
        wheel_omega = abs(data.qvel[wheel_dof])
        wheel_surf = wheel_omega * WHEEL_RADIUS
        slip_diff = abs(wheel_surf - vx)
        denom = max(vx, wheel_surf, 0.1)
        slip_ratio = float(np.clip(slip_diff / denom, 0.0, 1.0))
        targets[8 + i] = slip_ratio

    # 5. Dynamics and Environmental parameters
    targets[12] = float(grip)
    targets[13] = float(payload_kg)
    targets[14] = float(slope_rad)
    targets[15] = float(motor_strength)
    targets[16] = float(push_x)
    targets[17] = float(push_y)

    return targets


class PolicyRunner:
    """Pre-loaded policy and actuator runtime to avoid repeatedly reading disk descriptors."""

    def __init__(self, policy_path: str, deploy_cfg_path: str):
        self.deploy_cfg = drv._resolve_deploy_cfg(policy_path, deploy_cfg_path)
        self.legacy_jvel_perm = drv._detect_legacy_jvel_split(policy_path, self.deploy_cfg)
        self.default_joint_pos = np.asarray(
            self.deploy_cfg.get("default_joint_pos", drv.DEFAULT_JOINT_POS), dtype=np.float32
        )

        self.layout = drv._resolve_action_layout(self.deploy_cfg)
        self.kp, self.kd, self.effort = drv._per_joint_gains_from_deploy(
            self.deploy_cfg, self.layout["per_joint_kind"], drv.NUM_JOINTS
        )
        self.actuator = ActuatorModel(drv.POLICY_JOINT_NAMES, self.effort, self.deploy_cfg, DEFAULT_ACTUATOR_ARGS)
        self.obs_scales, self.obs_order, self.term_clips = drv._parse_obs_terms(self.deploy_cfg)
        self.ang_vel_scale = float(self.obs_scales.get("base_ang_vel", drv.ANG_VEL_SCALE))
        self.joint_vel_scale = float(self.obs_scales.get("joint_vel_rel", drv.JOINT_VEL_SCALE))
        self.raw_action_clip = float(self.deploy_cfg.get("raw_action_clip", 100.0))

        self.kind, self.policy_mod, self.n1, self.hist = drv._build_torch_policy(
            policy_path, legacy=False, deploy_cfg=self.deploy_cfg
        )
        self.policy_dt = float(self.deploy_cfg.get("policy_dt", drv.POLICY_DT))


def run_episode_with_runner(
    runner: PolicyRunner,
    scene_xml_path: str,
    cmd_vel: np.ndarray,
    cmd_pose: np.ndarray,
    duration_s: float = 4.0,
    grip: float = 0.8,
    payload_kg: float = 0.0,
    slope_rad: float = 0.0,
    motor_strength: float = 1.0,
    push_events: list[dict] | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Runs a single episode rollout using pre-loaded runner."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = mujoco.MjModel.from_xml_path(str(scene_xml_path))
    data = mujoco.MjData(model)

    # Apply Domain Randomization parameters
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    nominal_mass = float(model.body_mass[base_id])
    model.body_mass[base_id] = nominal_mass + payload_kg

    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if floor_gid >= 0:
        model.geom_friction[floor_gid][0] = grip
    for gn in FOOT_GEOM_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn)
        if gid >= 0:
            model.geom_friction[gid][0] = grip

    decimation = int(round(runner.policy_dt / model.opt.timestep))
    probe = ContactProbe(model, FOOT_GEOM_NAMES)

    qpos_idx = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in drv.POLICY_JOINT_NAMES]
    dof_idx = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in drv.POLICY_JOINT_NAMES]

    floating_base_qadr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base")]
    data.qpos[floating_base_qadr + 0] = 0.0
    data.qpos[floating_base_qadr + 1] = 0.0
    data.qpos[floating_base_qadr + 2] = 0.42 + (0.05 if abs(slope_rad) > 1e-4 else 0.0)
    for i in range(drv.NUM_JOINTS):
        data.qpos[qpos_idx[i]] = runner.default_joint_pos[i]

    mujoco.mj_forward(model, data)

    num_steps = int(round(duration_s / runner.policy_dt))
    obs_list: list[np.ndarray] = []
    target_list: list[np.ndarray] = []

    last_action = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
    obs_history = np.zeros(runner.hist * runner.n1, dtype=np.float32)
    history_primed = False

    targets_joint = runner.default_joint_pos.copy()
    for i in range(drv.NUM_JOINTS):
        if runner.layout["per_joint_kind"][i] == "velocity":
            targets_joint[i] = 0.0

    pos_mask = np.array([k == "position" for k in runner.layout["per_joint_kind"]], dtype=bool)

    cur_push_x, cur_push_y = 0.0, 0.0
    push_events = push_events or []

    for step_idx in range(num_steps * decimation):
        t_sim = step_idx * model.opt.timestep

        # Push disturbance
        cur_push_x, cur_push_y = 0.0, 0.0
        for pe in push_events:
            if pe["start"] <= t_sim < pe["start"] + pe["duration"]:
                cur_push_x = pe["fx"]
                cur_push_y = pe["fy"]
                break

        if abs(cur_push_x) > 1e-4 or abs(cur_push_y) > 1e-4:
            rot_now = drv._rot_from_quat(data.xquat[base_id])
            push_w = rot_now @ np.array([cur_push_x, cur_push_y, 0.0])
            data.xfrc_applied[base_id, :3] = push_w
        else:
            data.xfrc_applied[base_id, :3] = 0.0

        if step_idx % decimation == 0:
            jpos = np.array([data.qpos[qpos_idx[i]] for i in range(drv.NUM_JOINTS)], dtype=np.float32)
            jvel = np.array([data.qvel[dof_idx[i]] for i in range(drv.NUM_JOINTS)], dtype=np.float32)
            rot = drv._rot_from_quat(data.xquat[base_id])
            proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
            ang_vel = (rot.T @ data.cvel[base_id][:3]).astype(np.float32)

            joint_pos_rel = jpos - runner.default_joint_pos
            for j in WHEEL_COLS:
                joint_pos_rel[j] = 0.0
            jvel_for_obs = jvel[runner.legacy_jvel_perm] if runner.legacy_jvel_perm is not None else jvel

            def _term(name: str, raw: np.ndarray, scale: float = 1.0) -> np.ndarray:
                clip = runner.term_clips.get(name)
                if clip is not None:
                    raw = np.clip(raw, clip[0], clip[1])
                return raw * scale

            parts = [
                _term("velocity_commands", cmd_vel),
                _term("base_ang_vel", ang_vel, runner.ang_vel_scale),
                _term("projected_gravity", proj_grav),
                _term("joint_pos_rel", joint_pos_rel),
                _term("joint_vel_rel", jvel_for_obs, runner.joint_vel_scale),
                _term("last_action", last_action),
                _term("pose_commands", cmd_pose),
            ]
            current_obs = np.concatenate(parts).astype(np.float32)

            current_targets = extract_ground_truth_targets(
                model=model,
                data=data,
                base_id=base_id,
                rot=rot,
                probe=probe,
                grip=grip,
                payload_kg=payload_kg,
                slope_rad=slope_rad,
                motor_strength=motor_strength,
                push_x=cur_push_x,
                push_y=cur_push_y,
            )

            obs_list.append(current_obs)
            target_list.append(current_targets)

            if not history_primed:
                obs_history = np.tile(current_obs, runner.hist)
                history_primed = True
            else:
                obs_history = np.concatenate([current_obs, obs_history[: (runner.hist - 1) * runner.n1]])

            net_in = drv._policy_input(obs_history, drv.LAYOUT_TERM_MAJOR, runner.n1, True)
            with torch.no_grad():
                obs_t = torch.from_numpy(net_in).unsqueeze(0)
                a = runner.policy_mod(obs_t) if runner.kind == "jit" else runner.policy_mod.act_inference(obs_t)
                actions = a.squeeze(0).cpu().numpy().astype(np.float32)

            if not np.all(np.isfinite(actions)):
                actions = np.zeros(drv.NUM_JOINTS, dtype=np.float32)
            actions = np.clip(actions, -runner.raw_action_clip, runner.raw_action_clip)
            last_action = actions.copy()

            for a_idx in range(drv.NUM_JOINTS):
                j = int(runner.layout["action_to_joint"][a_idx])
                if runner.layout["per_joint_kind"][j] == "position":
                    raw_t = float(runner.default_joint_pos[j]) + float(actions[a_idx]) * float(runner.layout["per_joint_scale"][j])
                else:
                    raw_t = float(actions[a_idx]) * float(runner.layout["per_joint_scale"][j])
                targets_joint[j] = float(np.clip(raw_t, runner.layout["per_joint_target_lo"][j], runner.layout["per_joint_target_hi"][j]))

            tau_des = np.where(
                pos_mask,
                runner.kp * (targets_joint - jpos) + runner.kd * (-jvel),
                runner.kd * (targets_joint - jvel),
            )
            tau = runner.actuator.clip(tau_des, jvel)[0].astype(np.float32)
            data.ctrl[:] = tau * motor_strength

        mujoco.mj_step(model, data)

    obs_arr = np.stack(obs_list, axis=0).astype(np.float32)
    target_arr = np.stack(target_list, axis=0).astype(np.float32)
    meta = {
        "cmd_vel": cmd_vel.tolist(),
        "cmd_pose": cmd_pose.tolist(),
        "grip": float(grip),
        "payload_kg": float(payload_kg),
        "slope_rad": float(slope_rad),
        "motor_strength": float(motor_strength),
        "push_events": push_events,
        "duration_s": float(duration_s),
        "num_steps": len(obs_arr),
        "terrain": Path(scene_xml_path).stem,
    }
    return obs_arr, target_arr, meta


def collect_diverse_dataset(
    output_dir: str | Path = "/home/sai/Desktop/RL/stage2/data",
    num_episodes: int = 40,
    history_len: int = DEFAULT_MAX_HISTORY,
    seed: int = 42,
) -> dict[str, str]:
    """Collects diverse trajectories and builds sliding history windows."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    policy_path = "/home/sai/Desktop/RL/SUBMISSION_READY/A_1106_FAST_cap3.5/final.pt"
    deploy_cfg_path = "/home/sai/Desktop/RL/SUBMISSION_READY/A_1106_FAST_cap3.5/deploy.yaml"
    scene_flat = str(XML_DIR / "scene_flat.xml")
    scene_stairs = str(XML_DIR / "scene_stairs.xml")

    print(f"=== Starting Rollout Collection ({num_episodes} diverse episodes) ===")
    runner = PolicyRunner(policy_path, deploy_cfg_path)
    print("Policy and actuator runtime initialized once.")

    episodes_obs: list[np.ndarray] = []
    episodes_targets: list[np.ndarray] = []
    episodes_meta: list[dict] = []

    start_time = time.time()

    for ep_i in range(num_episodes):
        ep_seed = seed + ep_i * 101

        cmd_profile = ep_i % 6
        if cmd_profile == 0:  # Pure forward
            vx = float(rng.uniform(0.5, 3.5))
            vy = 0.0
            wz = 0.0
        elif cmd_profile == 1:  # Medium speed + steering
            vx = float(rng.uniform(0.8, 2.5))
            vy = float(rng.uniform(-0.3, 0.3))
            wz = float(rng.uniform(-1.0, 1.0))
        elif cmd_profile == 2:  # High speed sprint
            vx = float(rng.uniform(2.5, 4.0))
            vy = float(rng.uniform(-0.1, 0.1))
            wz = float(rng.uniform(-0.3, 0.3))
        elif cmd_profile == 3:  # Low speed / precision
            vx = float(rng.uniform(-0.5, 1.0))
            vy = float(rng.uniform(-0.4, 0.4))
            wz = float(rng.uniform(-1.5, 1.5))
        elif cmd_profile == 4:  # Sloped terrain
            vx = float(rng.uniform(0.5, 2.0))
            vy = float(rng.uniform(-0.2, 0.2))
            wz = float(rng.uniform(-0.5, 0.5))
        else:  # Stairs / obstacle
            vx = float(rng.uniform(0.5, 1.5))
            vy = 0.0
            wz = float(rng.uniform(-0.3, 0.3))

        cmd_vel = np.array([vx, vy, wz], dtype=np.float32)

        pose_h = float(rng.uniform(-0.10, 0.04))
        pose_p = float(rng.uniform(-0.15, 0.15))
        pose_r = float(rng.uniform(-0.10, 0.10))
        cmd_pose = np.array([pose_h, pose_p, pose_r], dtype=np.float32)

        grip = float(rng.uniform(0.4, 1.2))
        payload_kg = float(rng.choice([0.0, 1.0, 3.0, 5.0, 8.0], p=[0.3, 0.2, 0.2, 0.15, 0.15]))
        motor_strength = float(rng.uniform(0.85, 1.15))

        if cmd_profile == 4:
            slope_rad = float(rng.uniform(-0.15, 0.15))
            scene_xml = get_scene_path_for_slope(slope_rad)
        elif cmd_profile == 5 and rng.random() < 0.5:
            slope_rad = 0.0
            scene_xml = scene_stairs
        else:
            slope_rad = 0.0
            scene_xml = scene_flat

        push_events = []
        if rng.random() < 0.4:
            push_time = float(rng.uniform(1.0, 2.5))
            push_dur = float(rng.uniform(0.1, 0.3))
            fx = float(rng.uniform(-35.0, 35.0))
            fy = float(rng.uniform(-35.0, 35.0))
            push_events.append({"start": push_time, "duration": push_dur, "fx": fx, "fy": fy})

        dur_s = 4.0 if scene_xml != scene_stairs else 3.0

        obs_arr, targ_arr, meta = run_episode_with_runner(
            runner=runner,
            scene_xml_path=scene_xml,
            cmd_vel=cmd_vel,
            cmd_pose=cmd_pose,
            duration_s=dur_s,
            grip=grip,
            payload_kg=payload_kg,
            slope_rad=slope_rad,
            motor_strength=motor_strength,
            push_events=push_events,
            seed=ep_seed,
        )

        episodes_obs.append(obs_arr)
        episodes_targets.append(targ_arr)
        episodes_meta.append(meta)

        if (ep_i + 1) % 10 == 0 or ep_i == num_episodes - 1:
            elapsed = time.time() - start_time
            print(f"  Collected {ep_i + 1}/{num_episodes} episodes ({sum(len(o) for o in episodes_obs)} steps total, {elapsed:.1f}s)...")

    print("Building sliding history windows...")
    all_histories: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for ep_obs, ep_targ in zip(episodes_obs, episodes_targets):
        n_steps = len(ep_obs)
        pad = np.repeat(ep_obs[:1], history_len - 1, axis=0)
        padded_obs = np.concatenate([pad, ep_obs], axis=0)

        for t in range(n_steps):
            window = padded_obs[t : t + history_len]
            all_histories.append(window)
            all_targets.append(ep_targ[t])

    histories_np = np.stack(all_histories, axis=0).astype(np.float32)
    targets_np = np.stack(all_targets, axis=0).astype(np.float32)

    total_samples = len(histories_np)
    print(f"Total dataset samples: {total_samples} from {len(episodes_obs)} episodes")
    print(f"Histories shape: {histories_np.shape}, Targets shape: {targets_np.shape}")

    dataset_50_path = out_dir / "dataset_50.npz"
    np.savez_compressed(dataset_50_path, obs=histories_np, targets=targets_np)
    print(f"Saved complete dataset to: {dataset_50_path}")

    indices = rng.permutation(total_samples)
    val_count = int(total_samples * 0.2)
    train_idx = indices[val_count:]
    val_idx = indices[:val_count]

    train_path = out_dir / "train.npz"
    val_path = out_dir / "val.npz"
    np.savez_compressed(train_path, obs=histories_np[train_idx], targets=targets_np[train_idx])
    np.savez_compressed(val_path, obs=histories_np[val_idx], targets=targets_np[val_idx])
    print(f"Saved train set ({len(train_idx)} samples) to: {train_path}")
    print(f"Saved val set ({len(val_idx)} samples) to: {val_path}")

    episodes_path = out_dir / "episodes.npz"
    np.savez_compressed(
        episodes_path,
        episodes_obs=np.array(episodes_obs, dtype=object),
        episodes_targets=np.array(episodes_targets, dtype=object),
        metadata=episodes_meta,
    )
    print(f"Saved raw episodes to: {episodes_path}")

    metadata = {
        "num_samples": total_samples,
        "num_episodes": len(episodes_obs),
        "history_len": history_len,
        "obs_dim": ONE_STEP_OBS_DIM,
        "num_targets": NUM_TARGETS,
        "target_names": TARGET_NAMES,
        "obs_layout": {
            "cmd": [0, 3],
            "gyro": [3, 6],
            "gravity": [6, 9],
            "joint_pos": [9, 25],
            "joint_vel": [25, 41],
            "last_action": [41, 57],
            "pose_cmd": [57, 60],
        },
        "target_ranges": {
            "vx": [float(targets_np[:, 0].min()), float(targets_np[:, 0].max())],
            "vy": [float(targets_np[:, 1].min()), float(targets_np[:, 1].max())],
            "vz": [float(targets_np[:, 2].min()), float(targets_np[:, 2].max())],
            "height": [float(targets_np[:, 3].min()), float(targets_np[:, 3].max())],
            "grip": [float(targets_np[:, 12].min()), float(targets_np[:, 12].max())],
            "payload": [float(targets_np[:, 13].min()), float(targets_np[:, 13].max())],
            "slope": [float(targets_np[:, 14].min()), float(targets_np[:, 14].max())],
            "motor_strength": [float(targets_np[:, 15].min()), float(targets_np[:, 15].max())],
        },
        "file_paths": {
            "dataset_50": str(dataset_50_path),
            "train": str(train_path),
            "val": str(val_path),
            "episodes": str(episodes_path),
        },
        "elapsed_sec": time.time() - start_time,
    }

    meta_path = out_dir / "dataset_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved dataset metadata to: {meta_path}")

    return {
        "dataset_50": str(dataset_50_path),
        "train": str(train_path),
        "val": str(val_path),
        "episodes": str(episodes_path),
        "metadata": str(meta_path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect Stage 2 Rollout Data")
    parser.add_argument("--output_dir", type=str, default="/home/sai/Desktop/RL/stage2/data")
    parser.add_argument("--num_episodes", type=int, default=40)
    parser.add_argument("--history_len", type=int, default=DEFAULT_MAX_HISTORY)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    collect_diverse_dataset(
        output_dir=args.output_dir,
        num_episodes=args.num_episodes,
        history_len=args.history_len,
        seed=args.seed,
    )

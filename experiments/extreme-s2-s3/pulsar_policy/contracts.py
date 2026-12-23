"""Fixed DHAV-1W Endterm I/O contracts, kinematics, actuator envelopes, and C2 symmetries.

All functions are pure PyTorch and TorchScript-compatible (no numpy at runtime).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import Tensor

DT: float = 0.02
SIM_DT: float = 0.005
DECIMATION: int = 4
FRAME_DIM: int = 60
ACT_DIM: int = 16
HISTORY_SIZE: int = 10

MASS: float = 22.914
GRAVITY: float = 9.81
R_WHEEL: float = 0.086
W_TRACK: float = 0.3952
H_COM: float = 0.3543
X_F: float = 0.2597
X_R: float = 0.2771

# DHAV-1W link offsets from dhav1w.xml (FL, FR, RL, RR)
HIP_OFFSET_X: Tuple[float, ...] = (0.2235, 0.2235, -0.2235, -0.2235)
HIP_OFFSET_Y: Tuple[float, ...] = (0.0535, -0.0535, 0.0535, -0.0535)
THIGH_OFFSET_Y: Tuple[float, ...] = (0.09815, -0.09815, 0.09815, -0.09815)
L_THIGH: float = 0.25
AXLE_OFFSET_Y: Tuple[float, ...] = (0.04596966, -0.04596966, 0.04596966, -0.04596966)
L_CALF: float = 0.22088353

LEGS: Tuple[str, ...] = ("FL", "FR", "RL", "RR")
PARTS: Tuple[str, ...] = ("hip", "thigh", "calf", "wheel")
JOINT_NAMES: Tuple[str, ...] = tuple(f"{leg}_{part}_joint" for leg in LEGS for part in PARTS)

DEFAULT_JOINT_POS_LIST: List[float] = [
    0.0, 0.65, -1.44, 0.0,
    0.0, 0.65, -1.44, 0.0,
    0.0, 0.87, -1.37528, 0.0,
    0.0, 0.87, -1.37528, 0.0,
]
ACTION_SCALE_LIST: List[float] = [0.125, 0.25, 0.25, 5.0] * 4
KP_LOCKED_LIST: List[float] = [40.0, 40.0, 40.0, 0.0] * 4
KD_LOCKED_LIST: List[float] = [1.0, 1.0, 1.0, 0.5] * 4
EFFORT_LIMIT_LIST: List[float] = [40.0, 40.0, 80.0, 14.0] * 4

DEFAULT_JOINT_POS: Tensor = torch.tensor(DEFAULT_JOINT_POS_LIST, dtype=torch.float32)
ACTION_SCALE: Tensor = torch.tensor(ACTION_SCALE_LIST, dtype=torch.float32)
KP_LOCKED: Tensor = torch.tensor(KP_LOCKED_LIST, dtype=torch.float32)
KD_LOCKED: Tensor = torch.tensor(KD_LOCKED_LIST, dtype=torch.float32)
EFFORT_LIMIT: Tensor = torch.tensor(EFFORT_LIMIT_LIST, dtype=torch.float32)

# Joint limits from dhav1w.xml
Q_MIN_LIST: List[float] = [-0.8378, -1.7169, -2.80, -1e9] * 4
Q_MAX_LIST: List[float] = [0.8378, 2.5758, -0.86, 1e9] * 4
Q_MIN: Tensor = torch.tensor(Q_MIN_LIST, dtype=torch.float32)
Q_MAX: Tensor = torch.tensor(Q_MAX_LIST, dtype=torch.float32)

# Soft 90% leg limits + knee-fold safety barrier (-2.60 rad)
Q_SOFT_MIN_LIST: List[float] = [-0.7540, -1.5452, -2.60, -1e9] * 4
Q_SOFT_MAX_LIST: List[float] = [0.7540, 2.3182, -0.95, 1e9] * 4
WHEEL_CLIP: float = 40.0
WHEEL_NOLOAD: float = 45.0
RAW_ACTION_CLIP: float = 100.0
SAT_GATE: float = 0.90

# Term sizes in one 60-dim frame: cmd(3), gyro*0.25(3), grav(3), q_rel(16), qdot*0.05(16), last_act(16), pose(3)
TERM_DIMS: Tuple[int, ...] = (3, 3, 3, 16, 16, 16, 3)

# C2 sagittal reflection indices for 16 joints (swap FL<->FR and RL<->RR)
JOINT_SWAP_LR: List[int] = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]
JOINT_SIGN_LR: List[float] = [-1.0, 1.0, 1.0, 1.0] * 4  # hip abduction flips sign under y -> -y


def _build_obs_c2_maps() -> Tuple[List[int], List[float]]:
    """Build exact permutation and sign vectors for 60-dim sagittal reflection (y -> -y)."""
    perm: List[int] = []
    sign: List[float] = []
    # cmd: [vx, vy, wz] -> [+vx, -vy, -wz]
    perm.extend([0, 1, 2])
    sign.extend([1.0, -1.0, -1.0])
    # gyro*0.25: [wx, wy, wz] -> [-wx, +wy, -wz]
    perm.extend([3, 4, 5])
    sign.extend([-1.0, 1.0, -1.0])
    # projected gravity: [gx, gy, gz] -> [+gx, -gy, +gz]
    perm.extend([6, 7, 8])
    sign.extend([1.0, -1.0, 1.0])
    # q_rel (9..25), qdot*0.05 (25..41), last_action (41..57)
    for base in (9, 25, 41):
        perm.extend([base + idx for idx in JOINT_SWAP_LR])
        sign.extend(JOINT_SIGN_LR)
    # pose_cmd: [height, pitch, roll] -> [+height, +pitch, -roll]
    perm.extend([57, 58, 59])
    sign.extend([1.0, 1.0, -1.0])
    return perm, sign


OBS_C2_PERM_LIST, OBS_C2_SIGN_LIST = _build_obs_c2_maps()


def unpack_term_major(obs_flat: Tensor, history_size: int = 10) -> Tensor:
    """Convert term-major oldest-first (B, H*60) or single-frame (B, 60) -> (B, H, 60)."""
    frame_dim = 60
    if obs_flat.shape[-1] == frame_dim:
        return obs_flat.unsqueeze(1)
    h = obs_flat.shape[-1] // frame_dim
    if h * frame_dim != obs_flat.shape[-1]:
        raise ValueError(f"Expected obs width multiple of {frame_dim}, got {obs_flat.shape[-1]}")
    b = obs_flat.shape[0]
    offset = 0
    chunks: List[Tensor] = []
    for d in (3, 3, 3, 16, 16, 16, 3):
        seg = obs_flat[:, offset : offset + h * d].reshape(b, h, d)
        chunks.append(seg)
        offset += h * d
    return torch.cat(chunks, dim=-1)


def extract_newest_frame(obs_flat: Tensor, history_size: int = 10) -> Tensor:
    """Extract the newest 60-dim frame (B, 60) from term-major (B, H*60) or (B, 60)."""
    if obs_flat.shape[-1] == 60:
        return obs_flat
    return unpack_term_major(obs_flat, history_size)[:, -1, :]


def detect_backfill_start(obs_hist: Tensor, tol: float = 1e-6) -> Tensor:
    """Detect declared episode-start backfill for both 'current' and 'standing' fill modes.

    - 'current' backfill: all H frames are identical on gyro/gravity/q_rel (cols 3..25).
    - 'standing' backfill (envsuite v1.2.2): prefix frames 0..H-2 are identical standing frames
      AND newest frame last_action (cols 41..57) is zero.
    Returns float mask (B, 1) equal to 1.0 at episode start, 0.0 otherwise.
    """
    h = obs_hist.shape[1]
    if h <= 1:
        return obs_hist.new_zeros((obs_hist.shape[0], 1))
    full_diff = (obs_hist[:, 1:, 3:25] - obs_hist[:, 0:1, 3:25]).abs().amax(dim=(1, 2)).unsqueeze(-1)
    is_current = full_diff <= tol
    if h >= 3:
        prefix_diff = (obs_hist[:, :-1, 3:25] - obs_hist[:, 0:1, 3:25]).abs().amax(dim=(1, 2)).unsqueeze(-1)
    else:
        prefix_diff = obs_hist.new_zeros((obs_hist.shape[0], 1))
    last_act_zero = obs_hist[:, -1, 41:57].abs().max(dim=-1, keepdim=True).values <= tol
    is_standing = (prefix_diff <= tol) & last_act_zero
    return ((full_diff <= tol) & last_act_zero | is_standing).to(obs_hist.dtype)


def reflect_obs_60(obs: Tensor) -> Tensor:
    """Apply exact C2 sagittal reflection (left <-> right) to (..., 60) single-frame obs."""
    perm_list = [
        0, 1, 2, 3, 4, 5, 6, 7, 8,
        13, 14, 15, 16, 9, 10, 11, 12, 21, 22, 23, 24, 17, 18, 19, 20,
        29, 30, 31, 32, 25, 26, 27, 28, 37, 38, 39, 40, 33, 34, 35, 36,
        45, 46, 47, 48, 41, 42, 43, 44, 53, 54, 55, 56, 49, 50, 51, 52,
        57, 58, 59,
    ]
    sign_list = [
        1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0,
        -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0,
        -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0,
        -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, -1.0,
    ]
    perm = torch.tensor(perm_list, device=obs.device, dtype=torch.long)
    sign = torch.tensor(sign_list, device=obs.device, dtype=obs.dtype)
    return obs.index_select(-1, perm) * sign


def reflect_act_16(act: Tensor) -> Tensor:
    """Apply exact C2 sagittal reflection (left <-> right) to (..., 16) actions."""
    perm = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11], device=act.device, dtype=torch.long)
    sign = torch.tensor([-1.0, 1.0, 1.0, 1.0] * 4, device=act.device, dtype=act.dtype)
    return act.index_select(-1, perm) * sign


def organiser_leg_torque_limit(qdot_leg: Tensor, is_knee: Tensor) -> Tensor:
    """Mirrored organisers' measured leg torque-speed curve (23 Nov 2026).

    Hip/thigh: min(38.71, 53.34 - 0.9759*|w| - 0.04997*w^2), clamped >= 0.
    Knee: 2x torque, 0.5x speed (so evaluate hip/thigh curve at 2*|w| and double).
    """
    w = qdot_leg.abs()
    w_eff = torch.where(is_knee, 2.0 * w, w)
    tau_ht = torch.clamp(53.34 - 0.9759 * w_eff - 0.04997 * w_eff * w_eff, min=0.0, max=38.71)
    return torch.where(is_knee, 2.0 * tau_ht, tau_ht)


def wheel_wa_torque_limit(qdot_wheel: Tensor) -> Tensor:
    """Mirrored W-A linear wheel motor curve: 14 * clamp(1 - |w|/45, 0, 1)."""
    return 14.0 * torch.clamp(1.0 - qdot_wheel.abs() / 45.0, min=0.0, max=1.0)


def mujica_torque_bounds(q: Tensor, qdot: Tensor, torque_scale: float = 1.0) -> Tensor:
    """Velocity- and knee-position-aware DC-motor torque limit per joint (..., 16).

    Incorporates mirrored measured leg curve, W-A wheel curve, and MUJICA knee-fold/extension
    leverage derating near joint range boundaries.
    """
    q_4 = q.unflatten(-1, (4, 4))
    qd_4 = qdot.unflatten(-1, (4, 4))

    w_hip_thigh = qd_4[..., :2]
    w_knee = qd_4[..., 2:3]
    w_wheel = qd_4[..., 3:4]

    tau_ht = torch.clamp(
        53.34 - 0.9759 * w_hip_thigh.abs() - 0.04997 * w_hip_thigh * w_hip_thigh,
        min=0.0,
        max=38.71,
    )
    w_k_eff = 2.0 * w_knee.abs()
    tau_k_raw = 2.0 * torch.clamp(
        53.34 - 0.9759 * w_k_eff - 0.04997 * w_k_eff * w_k_eff,
        min=0.0,
        max=38.71,
    )
    # MUJICA knee-cosine transmission factor: softens torque near mechanical stops (-2.80, -0.86)
    q_k = q_4[..., 2:3]
    knee_margin = torch.clamp(torch.minimum(q_k - (-2.80), (-0.86) - q_k) / 0.20, min=0.25, max=1.0)
    tau_k = tau_k_raw * knee_margin
    tau_w = wheel_wa_torque_limit(w_wheel)

    bounds = torch.cat([tau_ht, tau_k, tau_w], dim=-1).flatten(-2)
    return bounds * torque_scale


def leg_fk_wheels(q_full: Tensor) -> Tuple[Tensor, Tensor]:
    """Exact DHAV-1W forward kinematics from joint angles (..., 16) -> wheel axle pos & min clearance."""
    l_thigh = 0.25
    l_calf = 0.22088353
    q4 = q_full.unflatten(-1, (4, 4))
    q_hip = q4[..., 0]
    q_thigh = q4[..., 1]
    q_calf = q4[..., 2]

    th1 = q_thigh
    th12 = q_thigh + q_calf
    px = -l_thigh * torch.sin(th1) - l_calf * torch.sin(th12)
    pz_plane = -l_thigh * torch.cos(th1) - l_calf * torch.cos(th12)

    py_offset = torch.tensor(
        [0.09815 + 0.04596966, -(0.09815 + 0.04596966), 0.09815 + 0.04596966, -(0.09815 + 0.04596966)],
        device=q_full.device,
        dtype=q_full.dtype,
    )
    c_h = torch.cos(q_hip)
    s_h = torch.sin(q_hip)
    py = py_offset * c_h - pz_plane * s_h
    pz = py_offset * s_h + pz_plane * c_h

    hx = torch.tensor([0.2235, 0.2235, -0.2235, -0.2235], device=q_full.device, dtype=q_full.dtype)
    hy = torch.tensor([0.0535, -0.0535, 0.0535, -0.0535], device=q_full.device, dtype=q_full.dtype)
    wheel_pos = torch.stack([hx + px, hy + py, pz], dim=-1)  # (..., 4, 3)

    d_front = torch.linalg.vector_norm(wheel_pos[..., 0, :] - wheel_pos[..., 1, :], dim=-1)
    d_rear = torch.linalg.vector_norm(wheel_pos[..., 2, :] - wheel_pos[..., 3, :], dim=-1)
    d_left = torch.linalg.vector_norm(wheel_pos[..., 0, :] - wheel_pos[..., 2, :], dim=-1)
    d_right = torch.linalg.vector_norm(wheel_pos[..., 1, :] - wheel_pos[..., 3, :], dim=-1)
    min_clear = torch.minimum(torch.minimum(d_front, d_rear), torch.minimum(d_left, d_right)).unsqueeze(-1)
    return wheel_pos, min_clear


def build_deploy_yaml(
    vx_max: float = 6.5,
    vx_min: float = -1.5,
    vy_max: float = 1.2,
    wz_max: float = 2.0,
    history_size: int = HISTORY_SIZE,
) -> Dict[str, object]:
    """Build Endterm-compliant deploy.yaml dictionary with locked PD gains and standard contract."""
    actions: Dict[str, object] = {}
    for leg in LEGS:
        actions[f"Pos_{leg}"] = {
            "kind": "position",
            "joint_names": [f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint"],
            "scale": [0.125, 0.25, 0.25],
            "use_default_offset": True,
        }
        actions[f"Vel_{leg}"] = {
            "kind": "velocity",
            "joint_names": [f"{leg}_wheel_joint"],
            "scale": [5.0],
            "use_default_offset": True,
            "clip": {f"{leg}_wheel_joint": [-WHEEL_CLIP, WHEEL_CLIP]},
        }

    return {
        "schema_version": 2,
        "joint_names": list(JOINT_NAMES),
        "action_joint_order": list(JOINT_NAMES),
        "actions": actions,
        "default_joint_pos": list(DEFAULT_JOINT_POS_LIST),
        "init_pos_z": 0.45,
        "stiffness": list(KP_LOCKED_LIST),
        "damping": list(KD_LOCKED_LIST),
        "effort_limit": list(EFFORT_LIMIT_LIST),
        "actuator": {
            "kind": ["dc_motor"] * 16,
            "saturation_effort": list(EFFORT_LIMIT_LIST),
            "velocity_limit": [19.0315, 19.0315, 9.51575, 45.0] * 4,
        },
        "observations": [
            {"name": "velocity_commands", "func": "generated_commands", "clip": [-100.0, 100.0], "params": {"command_name": "twist"}},
            {"name": "base_ang_vel", "func": "builtin_sensor", "scale": 0.25, "clip": [-100.0, 100.0], "params": {"sensor_name": "robot/imu_ang_vel"}},
            {"name": "projected_gravity", "func": "projected_gravity", "clip": [-100.0, 100.0]},
            {"name": "joint_pos_rel", "func": "joint_pos_rel_without_wheel", "clip": [-100.0, 100.0], "params": {"biased": True}},
            {"name": "joint_vel_rel", "func": "joint_vel_rel", "scale": 0.05, "clip": [-100.0, 100.0]},
            {"name": "last_action", "func": "last_action", "clip": [-100.0, 100.0]},
            {"name": "pose_commands", "func": "generated_commands", "clip": [-100.0, 100.0], "params": {"command_name": "base_pose"}},
        ],
        "policy_dt": DT,
        "decimation": DECIMATION,
        "sim_dt": SIM_DT,
        "history_size": int(history_size),
        "history_init": "current",
        "history_layout": "term_major_oldest_first",
        "history_backfill_first_frame": True,
        "num_one_step_obs": FRAME_DIM,
        "raw_action_clip": RAW_ACTION_CLIP,
        "pose_command": {
            "nominal_height": 0.44049,
            "height_range": [0.0, 0.0],
            "pitch_range": [0.0, 0.0],
            "roll_range": [0.0, 0.0],
        },
        "twist_command": {
            "lin_vel_x": [float(vx_min), float(vx_max)],
            "lin_vel_y": [-float(vy_max), float(vy_max)],
            "ang_vel_z": [-float(wz_max), float(wz_max)],
        },
        "commands": {"vx_max": float(vx_max), "vy_max": float(vy_max), "wz_max": float(wz_max)},
    }

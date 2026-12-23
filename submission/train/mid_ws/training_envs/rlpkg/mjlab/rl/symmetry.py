"""Left-right mirror of the actor observation and the action, for rsl_rl's symmetry extension (mirror loss).

The robot is mirror-symmetric about its sagittal (x-z) plane (checked 15 Nov in the MJCF: hip axes +x with symmetric
limits +-0.838, thigh/calf/wheel axes +y, body positions and masses mirrored, whole-robot COM y = 0). Mirroring y -> -y:
  * legs swap FL <-> FR and RL <-> RR; hip joints (rotation about x) change sign; thigh, calf, wheel keep their sign;
  * command (vx, vy, wz) -> (vx, -vy, -wz); body rates (wx, wy, wz) -> (-wx, wy, -wz) (pseudo-vector);
    projected gravity (gx, gy, gz) -> (gx, -gy, gz); pose command (height, pitch, roll) -> (height, pitch, -roll);
  * generator state: sin / cos of each leg's phase follow their leg (swap), gait_on and gallop blend unchanged.
Only the ACTOR group is mirrored (the mirror loss only evaluates the actor); other groups are passed through unchanged,
so this function must NOT be used with data augmentation (critic inputs would be wrong). Unknown actor terms raise.

    train_cfg["algorithm"]["symmetry_cfg"] = dict(data_augmentation_func=mirror_obs_actions, use_data_augmentation=False,
                                                  use_mirror_loss=True, mirror_loss_coeff=c)
"""

from __future__ import annotations

import torch

LEG_SWAP = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]  # FL FR RL RR x (hip thigh calf wheel)
JOINT_SIGN = [-1.0 if i % 4 == 0 else 1.0 for i in range(16)]

_RULES = {  # per-frame (permutation, sign)
    "command": ([0, 1, 2], [1.0, -1.0, -1.0]),
    "base_ang_vel": ([0, 1, 2], [-1.0, 1.0, -1.0]),
    "projected_gravity": ([0, 1, 2], [1.0, -1.0, 1.0]),
    "joint_pos": (LEG_SWAP, [JOINT_SIGN[j] for j in LEG_SWAP]),
    "joint_vel": (LEG_SWAP, [JOINT_SIGN[j] for j in LEG_SWAP]),
    "actions": (LEG_SWAP, [JOINT_SIGN[j] for j in LEG_SWAP]),
    "pose_commands": ([0, 1, 2], [1.0, 1.0, -1.0]),
    "gait": ([1, 0, 3, 2, 5, 4, 7, 6, 8, 9], [1.0] * 10),
}
_CACHE: dict = {}


def _actor_map(env, device):
    key = (id(env), str(device))
    if key in _CACHE:
        return _CACHE[key]
    om = env.unwrapped.observation_manager
    perm, sign, off = [], [], 0
    for name, dim, tc in zip(
        om.active_terms["actor"], om.group_obs_term_dim["actor"], om._group_obs_term_cfgs["actor"]
    ):
        if name not in _RULES:
            raise KeyError(f"symmetry: no mirror rule for actor term '{name}'")
        p, s = _RULES[name]
        total = int(dim[0])
        hist = max(1, int(getattr(tc, "history_length", 0) or 1))
        per = total // hist
        if per != len(p) or per * hist != total:
            raise ValueError(
                f"symmetry: term '{name}' has {total} values = {hist} x {per}, rule expects {len(p)} per frame"
            )
        for h in range(hist):
            base = off + h * per
            perm += [base + i for i in p]
            sign += list(s)
        off += total
    P = torch.tensor(perm, dtype=torch.long, device=device)
    S = torch.tensor(sign, dtype=torch.float32, device=device)
    A = torch.tensor(LEG_SWAP, dtype=torch.long, device=device)
    AS = torch.tensor([JOINT_SIGN[j] for j in LEG_SWAP], dtype=torch.float32, device=device)
    _CACHE[key] = (P, S, A, AS, off)
    return _CACHE[key]


def mirror_actions(env, actions):
    _P, _S, A, AS, _n = _actor_map(env, actions.device)
    return actions[..., A] * AS


def mirror_obs_actions(env, obs=None, actions=None):
    """rsl_rl symmetry function: returns (cat[obs, mirror(obs)], cat[actions, mirror(actions)]) (None passes)."""
    out_obs = out_act = None
    if obs is not None:
        x = obs["actor"]
        P, S, _A, _AS, n = _actor_map(env, x.device)
        if x.shape[-1] != n:
            raise ValueError(f"symmetry: actor obs width {x.shape[-1]} != layout {n}")
        mirrored = obs.clone()
        mirrored["actor"] = x[..., P] * S
        out_obs = torch.cat([obs, mirrored], dim=0)
    if actions is not None:
        out_act = torch.cat([actions, mirror_actions(env, actions)], dim=0)
    return out_obs, out_act

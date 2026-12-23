"""Left/right mirror for the DHAV-Hy actor (rsl-rl Symmetry extension).

Reflection y -> -y about the sagittal plane. Derived from the MJCF:
  * abduction (hip) joints: axis (1,0,0) on both sides -> sign flips;
  * thigh / calf / wheel joints: axis (0,1,0) on both sides -> sign kept;
  * angular velocity is a pseudo-vector: (wx, wy, wz) -> (-wx, wy, -wz);
  * gravity (gx, gy, gz) -> (gx, -gy, gz); command (vx, vy, wz) -> (vx, -vy, -wz);
  * pose command (height, pitch, roll) -> (height, pitch, -roll);
  * legs swap FL<->FR and RL<->RR.

The layout is read from the observation manager (term names, dims, history),
so it stays right if the history length changes. Only the "actor" group is
mirrored; any other group is duplicated unchanged (rsl-rl evaluates only the
actor on the mirrored half when ``use_data_augmentation`` is False).
"""

from __future__ import annotations

import torch

_LEG_SWAP = {0: 1, 1: 0, 2: 3, 3: 2}  # FL FR RL RR
# per-joint sign inside a leg block (hip, thigh, calf, wheel)
_JOINT_SIGN = (-1.0, 1.0, 1.0, 1.0)

_TERM_SIGNS = {
    "command": (1.0, -1.0, -1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "pose_commands": (1.0, 1.0, -1.0),
}
_JOINT_TERMS = ("joint_pos", "joint_vel", "actions")


def joint16_perm_sign(device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Permutation/sign for a 16-slot interleaved joint vector."""
    perm, sign = [], []
    for leg in range(4):
        src = _LEG_SWAP[leg]
        for j in range(4):
            perm.append(src * 4 + j)
            sign.append(_JOINT_SIGN[j])
    return (torch.tensor(perm, device=device, dtype=torch.long),
            torch.tensor(sign, device=device, dtype=torch.float32))


_CACHE: dict = {}


def _actor_perm_sign(env, device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (id(env), str(device))
    if key in _CACHE:
        return _CACHE[key]
    uenv = getattr(env, "unwrapped", env)
    om = uenv.observation_manager
    names = list(om.active_terms["actor"])
    dims = om.group_obs_term_dim["actor"]
    gcfg = uenv.cfg.observations["actor"]
    hist = int(getattr(gcfg, "history_length", None) or 1)
    jp, js = joint16_perm_sign()
    perm, sign = [], []
    off = 0
    for name, d in zip(names, dims):
        total = 1
        for x in (d if isinstance(d, (tuple, list)) else (d,)):
            total *= int(x)
        one = total // hist
        if name in _TERM_SIGNS:
            p1 = list(range(one))
            s1 = list(_TERM_SIGNS[name])
        elif name in _JOINT_TERMS and one == 16:
            p1 = jp.tolist()
            s1 = js.tolist()
        else:
            raise KeyError(f"race_mirror: no mirror rule for actor term '{name}' ({one}-d)")
        assert len(s1) == one, (name, one)
        for h in range(hist):  # term-major, oldest -> newest
            base = off + h * one
            perm += [base + p for p in p1]
            sign += s1
        off += total
    P = torch.tensor(perm, device=device, dtype=torch.long)
    S = torch.tensor(sign, device=device, dtype=torch.float32)
    _CACHE[key] = (P, S)
    return P, S


def mirror_actor_obs(env, x: torch.Tensor) -> torch.Tensor:
    P, S = _actor_perm_sign(env, x.device)
    return x[..., P] * S


def mirror_actions(a: torch.Tensor) -> torch.Tensor:
    P, S = joint16_perm_sign(a.device)
    return a[..., P] * S


# Privileged "aux" group (v2 teacher input): lin_vel (vx, vy, vz), wheel friction
# (mu, rolling: wheel means are mirror-invariant), payload (dm, dx, dy, dz), wear (3).
_AUX_SIGN = (1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0)


def mirror_aux(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] != len(_AUX_SIGN):
        raise KeyError(f"race_mirror: aux group is {x.shape[-1]}-d, expected {len(_AUX_SIGN)}")
    return x * torch.tensor(_AUX_SIGN, device=x.device, dtype=x.dtype)


def race_mirror(env=None, obs=None, actions=None):
    """rsl-rl data_augmentation_func: returns ([x; mirror(x)], [a; mirror(a)])."""
    obs_aug = None
    if obs is not None:
        b = obs.batch_size[0]
        out = {}
        for k in obs.keys():
            v = obs[k]
            if k == "actor":
                m = mirror_actor_obs(env, v)
            elif k == "aux":
                m = mirror_aux(v)
            else:
                m = v
            out[k] = torch.cat([v, m], dim=0)
        from tensordict import TensorDict

        obs_aug = TensorDict(out, batch_size=[2 * b], device=obs.device)
    act_aug = None
    if actions is not None:
        act_aug = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs_aug, act_aug

"""Performance-gated forward-speed cap: raise only when the policy tracks the current cap."""
from __future__ import annotations
import torch


def speed_from_perf(env, env_ids, command_name: str, x_min: float, x_max: float,
                    up: float = 0.25, down: float = 0.1, hi: float = 0.75, lo: float = 0.5,
                    min_samples: int = 64, count_falls: bool = False):
    term = env.command_manager.get_term(command_name)
    cap = getattr(env, "_r6_cap", float(x_min))
    if env_ids is not None and len(env_ids) > 0:
        robot = env.scene["robot"]
        cmd = term.vel_command_b[env_ids, 0]
        v = robot.data.root_link_lin_vel_b[env_ids, 0]
        m = cmd > 0.85 * cap
        tm = getattr(env.termination_manager, "time_outs", None)
        if tm is not None:
            if count_falls:
                # fallen episodes count as zero tracking, so the cap cannot rise while the policy is falling
                fell = m & ~tm[env_ids]
                if fell.any():
                    env._r6_n = getattr(env, "_r6_n", 0) + int(fell.sum())
            m = m & tm[env_ids]  # only completed episodes: falls/pushes must not bias the ratio
        if m.any():
            env._r6_sum = getattr(env, "_r6_sum", 0.0) + float((v[m] / cmd[m]).clamp(0, 1.2).sum())
            env._r6_n = getattr(env, "_r6_n", 0) + int(m.sum())
    n = getattr(env, "_r6_n", 0)
    if n >= min_samples:
        r = getattr(env, "_r6_sum", 0.0) / n
        if r > hi: cap = min(x_max, cap + up)
        elif r < lo: cap = max(x_min, cap - down)
        env._r6_sum, env._r6_n, env._r6_ratio = 0.0, 0, r
    env._r6_cap = cap
    term.cfg.ranges.lin_vel_x = (-min(cap, 1.0), cap)
    return {"speed_cap_x": torch.tensor(cap, device=env.device),
            "speed_track_ratio": torch.tensor(float(getattr(env, "_r6_ratio", 0.0)), device=env.device)}

"""xfarm 3.0: the export governor's wheel slew limit and cap, applied during training.

``deploy_wrap`` adds these limits after training, so a policy first meets them at deploy. Here
the same rule runs on every environment step, on the action the robot executes, so the policy
learns with them and its ``last_action`` observation matches what the wrapper reads at deploy:

  straight commands only (|vy cmd| < 0.08 and |wz cmd| < 0.08), for each wheel action w
    w = clip(w, +-w_cap / scale)
    w = prev + clip(w - prev, +-a_max / (R scale) dt)

config.yaml: ``train_governor: {a_max: 1.6, w_cap: 38.5}`` (opt-in; absent or false is off).
"""

from __future__ import annotations

from .deploy_wrap import GOVERNOR, WHEEL_RADIUS_M

STRAIGHT = 0.08


def settings(exp: dict) -> dict | None:
    raw = exp.get("train_governor")
    if not raw:
        return None
    raw = raw if isinstance(raw, dict) else {}
    return {"a_max": float(raw.get("a_max", GOVERNOR["a_max"])), "w_cap": float(raw.get("w_cap", GOVERNOR["w_cap"])),
            "wheel_scale": float(raw.get("wheel_scale", 5.0)), "command": raw.get("command", "twist")}


def limit(action, prev, cmd, max_w: float, max_dw: float):
    """Limited copy of ``action`` [B, 16]; wheels are indices 3, 7, 11, 15."""
    import torch
    straight = (cmd[:, 1].abs() < STRAIGHT) & (cmd[:, 2].abs() < STRAIGHT)
    raw, last = action[:, 3::4], prev[:, 3::4]
    wheels = last + torch.clamp(torch.clamp(raw, -max_w, max_w) - last, -max_dw, max_dw)
    out = action.clone()
    out[:, 3::4] = torch.where(straight.unsqueeze(1), wheels, raw)
    return out


def install_slew(env, exp: dict) -> dict | None:
    """Wrap ``env.action_manager.process_action``; returns the settings, or None when off."""
    s = settings(exp)
    if s is None:
        return None
    names = env.scene["robot"].joint_names
    if env.action_manager.total_action_dim != 16 or any("wheel" not in names[i] for i in (3, 7, 11, 15)):
        raise ValueError("train_governor expects 16 actions in joint order with wheels at 3, 7, 11, 15")
    am = env.action_manager
    max_w = s["w_cap"] / s["wheel_scale"]
    max_dw = s["a_max"] / (WHEEL_RADIUS_M * s["wheel_scale"]) * env.step_dt
    process = am.process_action

    def limited(action):
        return process(limit(action, am.action, env.command_manager.get_command(s["command"]), max_w, max_dw))

    am.process_action = limited
    return {**s, "max_w": max_w, "max_dw": max_dw}

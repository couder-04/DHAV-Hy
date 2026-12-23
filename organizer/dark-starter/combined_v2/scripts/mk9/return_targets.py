"""Timeout bootstrap without evaluating terminal failures or reset states."""
import torch


def timeout_values(value_fn, final_critic, truncated, phase_fn=None, final_actor=None, closed=None):
    result = torch.zeros_like(truncated, dtype=final_critic.dtype)
    valid = truncated.bool() & torch.isfinite(final_critic).all(dim=-1)
    if phase_fn is not None:
        valid = valid & ((~closed) | torch.isfinite(final_actor).all(dim=-1))
    if bool(valid.any()):
        critic = final_critic[valid].clone()
        if phase_fn is not None:
            estimated = closed[valid]
            if bool(estimated.any()):
                critic[estimated,-3:-1] = phase_fn(final_actor[valid][estimated])
        result[valid] = value_fn(critic)
    return result

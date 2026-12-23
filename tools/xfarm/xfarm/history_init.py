"""Observation-history fill at episode reset during mjlab training (``obs.history_init``).

* ``standing`` (default since xfarm 0.3.1 / suite v1.2.1): after a reset the history
  holds H-1 copies of the nominal standing observation (every term 0, except
  ``projected_gravity`` = [0, 0, -1]; clipped and scaled like the live term), then the
  first real frame. The dash starts from a stand, and envsuite v1.2.1 evaluates the same way.
* ``zeros``: H-1 zero frames, then the first real frame.
* ``current``: mjlab's own behaviour, the first real frame repeated H times.

mjlab's ``CircularBuffer`` backfills every row whose push count is 0 with the first
appended frame. :func:`install_history_init` wraps ``append`` on the history buffers of
an env's ``ObservationManager``: before the append, rows that were just reset get the
fill value and a push count of 1, so the backfill never fires for them.
"""

from __future__ import annotations

from typing import Any

HISTORY_INIT_MODES = ("standing", "current", "zeros")
DEFAULT_HISTORY_INIT = "standing"
GRAVITY_TERMS = ("projected_gravity",)


def _term_fill(term_name: str, term_cfg: Any, dim: int, mode: str, device):
    import torch

    v = torch.zeros(dim, device=device)
    if mode == "standing" and (term_name in GRAVITY_TERMS
                               or getattr(getattr(term_cfg, "func", None), "__name__", "") in GRAVITY_TERMS):
        if dim == 3:
            v[2] = -1.0
    clip = getattr(term_cfg, "clip", None)
    if clip:
        v = v.clip(min=clip[0], max=clip[1])
    scale = getattr(term_cfg, "scale", None)
    if scale is not None:
        v = v * torch.as_tensor(scale, device=device, dtype=v.dtype)
    return v


def patch_buffer(buf: Any, fill_fn) -> None:
    """Wrap ``buf.append`` so that rows with no pushes start from ``fill_fn(data)``
    (shape ``data.shape[1:]``) in every history slot instead of the first frame."""
    import torch

    if getattr(buf, "_xfarm_history_fill", False):
        return
    orig = buf.append

    def append(data: torch.Tensor) -> None:
        fresh = buf._num_pushes == 0
        if bool(fresh.any()):
            fill = fill_fn(data).to(device=data.device, dtype=data.dtype)
            if buf._buffer is None:
                buf._buffer = fill.expand(buf._max_len, data.shape[0], *data.shape[1:]).clone()
                buf._pointer = -1
            else:
                idx = fresh.nonzero(as_tuple=True)[0].to(buf._buffer.device)
                buf._buffer[:, idx] = fill.to(buf._buffer.device)
            buf._num_pushes[fresh] = 1
        orig(data)

    buf.append = append
    buf._xfarm_history_fill = True


def install_history_init(env: Any, mode: str) -> int:
    """Apply ``mode`` to every observation history buffer of ``env`` (an mjlab
    ``ManagerBasedRlEnv``, or a wrapper with ``.unwrapped``). Returns the number of
    buffers patched (0 for ``current``, which is mjlab's default)."""
    if mode not in HISTORY_INIT_MODES:
        raise ValueError(f"history_init must be one of {HISTORY_INIT_MODES}, got {mode!r}")
    if mode == "current":
        return 0
    env = getattr(env, "unwrapped", env)
    om = env.observation_manager
    n = 0
    for group, bufs in getattr(om, "_group_obs_term_history_buffer", {}).items():
        names = om._group_obs_term_names[group]
        cfgs = dict(zip(names, om._group_obs_term_cfgs[group], strict=False))
        for term, buf in bufs.items():
            cfg = cfgs.get(term)

            def fill_fn(data, term=term, cfg=cfg):
                if data.ndim != 2:   # only flat (num_envs, dim) terms carry a standing value
                    import torch
                    return torch.zeros(data.shape[1:], device=data.device)
                return _term_fill(term, cfg, int(data.shape[1]), mode, data.device)

            patch_buffer(buf, fill_fn)
            n += 1
    return n

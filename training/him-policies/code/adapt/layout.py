"""Observation layout discovery.

The actor group is a TERM-MAJOR history: each term holds its own H frames
contiguously, oldest first. Methods need the newest frame and a few critic
slices (true base velocity), so the layout is read from the built env rather
than hard-coded — an obs-term edit then cannot silently shift a slice.
"""

from __future__ import annotations

import math


def _flat_dims(dims) -> list[int]:
    return [math.prod(d) if isinstance(d, (tuple, list)) else int(d) for d in dims]


def discover_layout(env) -> dict:
    """Return the actor/critic layout of a built mjlab env.

    Keys:
        history:        frames per actor term (H)
        actor_terms:    actor term names, in order
        term_dims:      per-frame width of each actor term
        frame_dim:      width of one frame (sum of term_dims)
        critic_slices:  {critic term name: [start, stop]}
    """
    uenv = getattr(env, "unwrapped", env)
    om = uenv.observation_manager
    group_cfg = uenv.cfg.observations["actor"]
    history = int(getattr(group_cfg, "history_length", None) or 1)

    actor_terms = list(om.active_terms["actor"])
    widths = _flat_dims(om.group_obs_term_dim["actor"])
    for name, w in zip(actor_terms, widths):
        if w % history:
            raise RuntimeError(f"actor term {name!r} width {w} not divisible by history {history}")
    term_dims = [w // history for w in widths]

    critic_slices = {}
    start = 0
    for name, w in zip(om.active_terms["critic"], _flat_dims(om.group_obs_term_dim["critic"])):
        critic_slices[name] = [start, start + w]
        start += w

    return {
        "history": history,
        "actor_terms": actor_terms,
        "term_dims": term_dims,
        "frame_dim": sum(term_dims),
        "critic_slices": critic_slices,
    }


def newest_frame_index(term_dims: list[int], history: int) -> list[int]:
    """Indices of the newest frame inside a term-major history vector."""
    idx = []
    block = 0
    for d in term_dims:
        newest = block + (history - 1) * d
        idx.extend(range(newest, newest + d))
        block += d * history
    return idx


def time_major_index(term_dims: list[int], history: int) -> list[int]:
    """Permutation turning a term-major history into frames, oldest first.

    ``x[..., idx].view(..., history, frame_dim)`` is the sequence of frames a
    temporal encoder reads.
    """
    starts = []
    block = 0
    for d in term_dims:
        starts.append(block)
        block += d * history
    idx = []
    for t in range(history):
        for start, d in zip(starts, term_dims):
            idx.extend(range(start + t * d, start + (t + 1) * d))
    return idx

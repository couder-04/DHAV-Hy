"""Grid-adaptive (vx, wz) command curriculum (Margolis et al. 2022, Sec. III-D).

The command space is a grid of cells (``dvx`` m/s x ``dwz`` rad/s). Commands
are drawn uniformly over the ACTIVE cells; a cell's 4-connected neighbours are
activated when a command drawn from it is tracked (Eq. 11). Cells never
deactivate. Sampling the joint (vx, wz) distribution is the point: fast
running and fast turning are each feasible, the combination often is not, and
a box curriculum keeps asking for it.

Success, scored per command SEGMENT (resample to resample; the base task
resamples twice per episode):

  * the first ``settle_s`` of a segment are skipped (acceleration transient);
  * at least ``min_scored_s`` must be scored, else the segment is ignored;
  * mean_t exp(-(e_vx / s_vx)^2) >= ``gamma`` and the same for wz, with
    s = max(``sigma_floor``, ``sigma_rel`` * |cmd|): a 0.8 threshold passes
    |e| <~ 0.47 s, i.e. 0.12 m/s at a slow command and 0.32 m/s (9.4%) at 3.4;
  * an episode that ends by termination (not time-out) fails its segment.

The term is a subclass of whatever twist command the base task uses, so its
own sampling lanes (standing, forward-only, at-cap ...) still run; this class
only overwrites vx / wz of the envs those lanes leave free, and reports the
current forward ceiling through ``_axis_caps`` so an at-cap lane pins to it.
"""

from __future__ import annotations

import dataclasses
import functools
import sys

import torch

GRID_DEFAULTS = {
    "vx_range": (-1.0, 3.5),     # grid extent; the ceiling is the top edge
    "dvx": 0.25,
    "dwz": 0.5,
    "init_vx": (-1.0, 1.0),      # Margolis initialises on [-1, 1] x [-1, 1]
    "init_wz": (-1.0, 1.0),
    "gamma": 0.8,
    "sigma_floor": 0.25,
    "sigma_rel": 0.2,
    "settle_s": 1.0,
    "min_scored_s": 1.0,
}


# --- TERM ---
class GridCommandMixin:
    def __init__(self, cfg, env) -> None:
        super().__init__(cfg, env)
        g = {**GRID_DEFAULTS, **cfg.grid}
        self._g = g
        dev = self.device
        wz_lo, wz_hi = cfg.ranges.ang_vel_z
        self._vx_edges = _edges(*g["vx_range"], g["dvx"], dev)
        self._wz_edges = _edges(wz_lo, wz_hi, g["dwz"], dev)
        vx_c = 0.5 * (self._vx_edges[:-1] + self._vx_edges[1:])
        wz_c = 0.5 * (self._wz_edges[:-1] + self._wz_edges[1:])
        in_vx = (vx_c > g["init_vx"][0]) & (vx_c < g["init_vx"][1])
        in_wz = (wz_c > g["init_wz"][0]) & (wz_c < g["init_wz"][1])
        self.grid_active = in_vx[:, None] & in_wz[None, :]
        steps = lambda s: int(round(s / env.step_dt))  # noqa: E731
        self._settle = steps(g["settle_s"])
        self._min_scored = steps(g["min_scored_s"])
        n = self.num_envs
        self._cell = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._seg_t = torch.zeros(n, dtype=torch.long, device=dev)
        self._sum_v = torch.zeros(n, device=dev)
        self._sum_w = torch.zeros(n, device=dev)
        self._scored = torch.zeros(n, device=dev)
        self._success_ema = 0.0
        for name in ("grid_vx_ceiling", "grid_active_frac", "grid_success_rate"):
            self.metrics[name] = torch.zeros(n, device=dev)

    # --- CEILING ---
    def grid_ceiling(self) -> float:
        cols = self.grid_active.any(dim=1).nonzero().flatten()
        return float(self._vx_edges[cols.max() + 1]) if cols.numel() else 0.0

    def _axis_caps(self):
        caps = super()._axis_caps() if hasattr(super(), "_axis_caps") else (None, None, None)
        cap_x = torch.full((self.num_envs,), self.grid_ceiling(), device=self.device)
        return (cap_x, *caps[1:])

    # --- SCORING ---
    def _update_metrics(self) -> None:
        super()._update_metrics()
        g = self._g
        data = self.robot.data
        cmd = self.vel_command_b
        self._seg_t += 1
        live = ((self._seg_t > self._settle) & (self._cell >= 0)).float()
        for err, mag, acc in (
            (cmd[:, 0] - data.root_link_lin_vel_b[:, 0], cmd[:, 0], self._sum_v),
            (cmd[:, 2] - data.root_link_ang_vel_b[:, 2], cmd[:, 2], self._sum_w),
        ):
            sigma = (g["sigma_rel"] * mag.abs()).clamp(min=g["sigma_floor"])
            acc += live * torch.exp(-((err / sigma) ** 2))
        self._scored += live
        self.metrics["grid_vx_ceiling"][:] = self.grid_ceiling()
        self.metrics["grid_active_frac"][:] = self.grid_active.float().mean()
        self.metrics["grid_success_rate"][:] = self._success_ema

    def _grid_update(self, env_ids: torch.Tensor) -> None:
        g = self._g
        cell = self._cell[env_ids]
        scored = self._scored[env_ids]
        valid = (cell >= 0) & (scored >= self._min_scored)
        denom = scored.clamp(min=1.0)
        ok = (self._sum_v[env_ids] / denom >= g["gamma"]) & (self._sum_w[env_ids] / denom >= g["gamma"])
        fell = getattr(self._env, "reset_terminated", None)
        if fell is not None:
            ok &= ~fell[env_ids]
        success = valid & ok
        if valid.any():
            rate = success[valid].float().mean().item()
            self._success_ema = 0.9 * self._success_ema + 0.1 * rate
        n_wz = self.grid_active.shape[1]
        flat = self.grid_active.flatten()
        hit = cell[success]
        hit = hit[flat[hit]]  # only cells drawn from the active set expand it
        if hit.numel():
            iv, iw = hit // n_wz, hit % n_wz
            for div, diw in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                jv, jw = iv + div, iw + diw
                keep = (jv >= 0) & (jv < self.grid_active.shape[0]) & (jw >= 0) & (jw < n_wz)
                self.grid_active[jv[keep], jw[keep]] = True
        self._seg_t[env_ids] = 0
        self._sum_v[env_ids] = 0.0
        self._sum_w[env_ids] = 0.0
        self._scored[env_ids] = 0.0

    # --- SAMPLING ---
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self._grid_update(env_ids)
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return
        cmd = self.vel_command_b
        pinned = torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        for lane in ("is_atcap_env", "is_lowspeed_env", "is_probe_env"):
            flags = getattr(self, lane, None)
            if flags is not None:
                pinned |= flags[env_ids]
        standing = self.is_standing_env[env_ids]
        free = env_ids[~standing & ~pinned]
        if free.numel():
            vx, wz = self._sample_cells(free.numel())
            fwd = self.is_forward_env[free]
            # Heading envs get wz from their heading controller every step, so
            # their segment is attributed to the wz = 0 column.
            no_wz = fwd | (self.is_heading_env[free] if self.cfg.heading_command else fwd)
            cmd[free, 0] = torch.where(fwd, vx.abs(), vx)
            cmd[free, 2] = torch.where(no_wz, torch.zeros_like(wz), wz)
        capped = env_ids[~standing & pinned]
        if capped.numel():
            cmd[capped, 2] = self._sample_wz_given_vx(cmd[capped, 0])
        self.vel_command_w[env_ids] = cmd[env_ids]
        cell = self._cell_of(cmd[env_ids, 0], cmd[env_ids, 2])
        self._cell[env_ids] = torch.where(standing, torch.full_like(cell, -1), cell)

    def _sample_cells(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        n_wz = self.grid_active.shape[1]
        idx = torch.multinomial(self.grid_active.flatten().float(), n, replacement=True)
        return (
            _in_cell(self._vx_edges, idx // n_wz),
            _in_cell(self._wz_edges, idx % n_wz),
        )

    def _sample_wz_given_vx(self, vx: torch.Tensor) -> torch.Tensor:
        iv = _bin(self._vx_edges, vx)
        rows = self.grid_active[iv].float()
        empty = rows.sum(dim=1) == 0
        rows[empty] = 1.0  # outside the active set: any wz bin, then zeroed
        iw = torch.multinomial(rows, 1).squeeze(1)
        wz = _in_cell(self._wz_edges, iw)
        return torch.where(empty, torch.zeros_like(wz), wz)

    def _cell_of(self, vx: torch.Tensor, wz: torch.Tensor) -> torch.Tensor:
        return _bin(self._vx_edges, vx) * self.grid_active.shape[1] + _bin(self._wz_edges, wz)


def _edges(lo: float, hi: float, step: float, device) -> torch.Tensor:
    n = max(int(round((hi - lo) / step)), 1)
    return torch.linspace(lo, lo + n * step, n + 1, device=device)


def _bin(edges: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.bucketize(x.contiguous(), edges[1:-1].contiguous(), right=True)


def _in_cell(edges: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    lo, hi = edges[i], edges[i + 1]
    return lo + torch.rand_like(lo) * (hi - lo)


# --- CONFIG ---
@functools.cache
def _grid_term_cls(base: type) -> type:
    return type(f"Grid{base.__name__}", (GridCommandMixin, base), {})


@functools.cache
def _grid_cfg_cls(base_cfg_cls: type) -> type:
    """``base_cfg_cls`` plus a ``grid`` dict, building the grid subclass of its term."""

    def build(self, env):
        # The term class is only known by building it; the probe is discarded.
        probe = base_cfg_cls.build(self, env)
        return _grid_term_cls(type(probe))(self, env)

    name = f"Grid{base_cfg_cls.__name__}"
    cls = dataclasses.make_dataclass(
        name,
        [("grid", dict, dataclasses.field(default_factory=dict))],
        bases=(base_cfg_cls,),
        namespace={"build": build},
        kw_only=True,
    )
    # Registered at module level so configs pickle by reference.
    cls.__module__ = __name__
    setattr(sys.modules[__name__], name, cls)
    return cls


def grid_command_cfg(base_cfg, **grid):
    """Copy of a velocity command cfg whose term samples from the adaptive grid."""
    cls = _grid_cfg_cls(type(base_cfg))
    fields = {f.name: getattr(base_cfg, f.name) for f in dataclasses.fields(base_cfg) if f.init}
    return cls(**fields, grid={**GRID_DEFAULTS, **grid})

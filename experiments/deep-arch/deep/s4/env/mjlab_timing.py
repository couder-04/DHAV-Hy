"""Advance each Warp world by its own episode's policy period."""

import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from deep.s0.parameters import WORLD_PARAMETERS_BY_NAME

if TYPE_CHECKING:
    from deep.s4.env.mjlab_backend import MjlabBackend

POLICY_PERIOD_S = 0.02
LOOP_RATE_MIN = WORLD_PARAMETERS_BY_NAME["loop_rate"].lower_bound
LOOP_RATE_MAX = WORLD_PARAMETERS_BY_NAME["loop_rate"].upper_bound
_CEIL_TOLERANCE = 1e-6


class MjlabTiming:
    """Keep the Warp launch shape fixed while masking padded integration steps."""

    def __init__(self, backend: "MjlabBackend") -> None:
        model, data, wp = backend.sim.wp_model, backend.sim.wp_data, backend.wp
        sleep = backend.mjwarp.EnableBit.SLEEP
        if model.opt.enableflags & sleep:
            raise ValueError("S0 loop timing requires sleep to be disabled")
        self.nominal_dt = float(backend.sim.mj_model.opt.timestep)
        self.max_steps = math.ceil(
            POLICY_PERIOD_S * (1 + LOOP_RATE_MAX) / self.nominal_dt - _CEIL_TOLERANCE
        )
        self.first_padding_step = max(
            1, math.ceil(POLICY_PERIOD_S * (1 + LOOP_RATE_MIN) / self.nominal_dt - _CEIL_TOLERANCE)
        )
        self.period_s = torch.full((data.nworld,), POLICY_PERIOD_S, device=backend.device)
        self.steps = torch.full_like(self.period_s, math.ceil(POLICY_PERIOD_S / self.nominal_dt))
        self.dt = torch.full_like(self.period_s, self.nominal_dt)
        self._padding = torch.empty(data.nworld, dtype=torch.bool, device=backend.device)
        model.opt.timestep = wp.from_torch(self.dt)
        self.states: list[tuple[Tensor, Tensor]] = []
        for name in ("qpos", "qvel", "qacc_warmstart", "time", "act", "history"):
            arr = getattr(data, name, None)
            if arr is None:
                continue
            live = wp.to_torch(arr)
            if live.numel():  # Empty fields (no actuator activations) have nothing to restore.
                self.states.append((live, torch.empty_like(live)))

    def apply(self, loop_rate: Tensor) -> None:
        """Set period and substep count using the merged episode rows."""
        self.period_s.copy_(POLICY_PERIOD_S * (1 + loop_rate))
        steps = (self.period_s.double() / self.nominal_dt - _CEIL_TOLERANCE).ceil()
        self.steps.copy_(steps.clamp(1, self.max_steps))
        self.dt.copy_(self.period_s / self.steps)

    def save(self) -> None:
        """Snapshot integration state before a potentially padded substep."""
        for live, snapshot in self.states:
            snapshot.copy_(live)

    def restore_padding(self, substep: int) -> None:
        """Discard this substep's updates for worlds whose policy period elapsed."""
        torch.le(self.steps, substep, out=self._padding)
        for live, snapshot in self.states:
            mask = self._padding.view(-1, *([1] * (live.ndim - 1)))
            torch.where(mask, snapshot, live, out=live)

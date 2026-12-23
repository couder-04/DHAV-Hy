"""Disjoint competence-mapped regime router for multi-specialist S4 distillation.

Maps each environment's command and world tuple
``(vx_cmd, vy_cmd, wz_cmd, slope_deg, is_stair, payload_kg, grip)`` to exactly one
specialist regime in ``REGIME_NAMES`` with zero overlap and complete coverage.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

RegimeName = Literal["low_robust", "lateral", "stair", "mid", "sprint"]
REGIME_NAMES: tuple[RegimeName, ...] = ("low_robust", "lateral", "stair", "mid", "sprint")


def _is_finite_number(value: float) -> bool:
    return math.isfinite(value)


@dataclass(frozen=True, kw_only=True)
class RegimeRouterConfig:
    """Thresholds defining the disjoint specialist competence partition.

    Attributes
    ----------
    low_max_vx_m_s : float
        Upper forward-speed bound (inclusive) for ``"low_robust"`` nominal driving (m/s).
    sprint_min_vx_m_s : float
        Lower forward-speed bound (strict) for ``"sprint"`` on flat calm ground (m/s).
    lateral_max_vx_m_s : float
        Upper |vx| bound (strict) where strafe/spin routes to ``"lateral"`` (m/s).
    lateral_min_vy_m_s : float
        Minimum |vy| magnitude (inclusive) to select ``"lateral"`` at low speed (m/s).
    lateral_min_wz_rad_s : float
        Minimum |wz| magnitude (inclusive) to select ``"lateral"`` at low speed (rad/s).
    steep_slope_deg : float
        Minimum |slope| angle (inclusive) that forces ``"low_robust"`` (deg).
    low_grip_mu : float
        Maximum ground friction coefficient (inclusive) that forces ``"low_robust"``.
    sprint_max_slope_deg : float
        Maximum |slope| angle (inclusive) allowed for ``"sprint"`` (deg).
    sprint_max_vy_m_s : float
        Maximum |vy| magnitude (inclusive) allowed for ``"sprint"`` (m/s).
    sprint_max_wz_rad_s : float
        Maximum |wz| magnitude (inclusive) allowed for ``"sprint"`` (rad/s).
    sprint_max_payload_kg : float
        Maximum added payload (inclusive) allowed for ``"sprint"`` (kg).
    sprint_min_grip_mu : float
        Minimum ground friction coefficient (inclusive) allowed for ``"sprint"``.
    steep_slope_routes_to_stair : bool
        When True, route non-stair steep slopes (``|slope| >= steep_slope_deg``) to ``"stair"``
        instead of ``"low_robust"`` so a terrain/stair specialist handles steep ramps too.
    """

    low_max_vx_m_s: float = 2.5
    sprint_min_vx_m_s: float = 6.5
    lateral_max_vx_m_s: float = 1.5
    lateral_min_vy_m_s: float = 0.15
    lateral_min_wz_rad_s: float = 0.15
    steep_slope_deg: float = 12.0
    low_grip_mu: float = 0.35
    sprint_max_slope_deg: float = 3.0
    sprint_max_vy_m_s: float = 0.15
    sprint_max_wz_rad_s: float = 0.15
    sprint_max_payload_kg: float = 2.0
    sprint_min_grip_mu: float = 0.7
    steep_slope_routes_to_stair: bool = False

    def __post_init__(self) -> None:
        """Validate ordering and finiteness of all regime thresholds."""
        values = (
            self.low_max_vx_m_s,
            self.sprint_min_vx_m_s,
            self.lateral_max_vx_m_s,
            self.lateral_min_vy_m_s,
            self.lateral_min_wz_rad_s,
            self.steep_slope_deg,
            self.low_grip_mu,
            self.sprint_max_slope_deg,
            self.sprint_max_vy_m_s,
            self.sprint_max_wz_rad_s,
            self.sprint_max_payload_kg,
            self.sprint_min_grip_mu,
        )
        if not all(_is_finite_number(value) for value in values):
            raise ValueError("all RegimeRouterConfig thresholds must be finite")
        if not 0.0 < self.lateral_max_vx_m_s <= self.low_max_vx_m_s < self.sprint_min_vx_m_s:
            raise ValueError("need 0 < lateral_max_vx_m_s <= low_max_vx_m_s < sprint_min_vx_m_s")
        if self.lateral_min_vy_m_s < 0.0 or self.lateral_min_wz_rad_s < 0.0:
            raise ValueError("lateral_min_vy_m_s and lateral_min_wz_rad_s must be non-negative")
        if not 0.0 <= self.sprint_max_slope_deg < self.steep_slope_deg:
            raise ValueError("need 0 <= sprint_max_slope_deg < steep_slope_deg")
        if (
            self.sprint_max_vy_m_s < 0.0
            or self.sprint_max_wz_rad_s < 0.0
            or self.sprint_max_payload_kg < 0.0
        ):
            raise ValueError("sprint velocity and payload limits must be non-negative")
        if not 0.0 <= self.low_grip_mu < self.sprint_min_grip_mu:
            raise ValueError("need 0 <= low_grip_mu < sprint_min_grip_mu")


class RegimeTeacherRouter:
    """Deterministic disjoint specialist router over command and world conditions.

    Priority order guarantees zero overlap and total coverage:
    1. ``"stair"``: any stair environment (``is_stair`` is True).
    2. ``"low_robust"`` (harsh override): non-stair steep slope or low grip.
    3. ``"lateral"``: remaining low-``|vx|`` strafe or spin commands.
    4. ``"low_robust"`` (low speed): remaining ``vx_cmd <= low_max_vx_m_s``.
    5. ``"sprint"``: remaining high-speed flat, straight, light-payload, good-grip envs.
    6. ``"mid"``: exact complement of regimes 1-5.
    """

    def __init__(self, config: RegimeRouterConfig | None = None) -> None:
        self.config = RegimeRouterConfig() if config is None else config

    # Keep the 7 regime features as explicit keyword-only tensors.
    def regime_masks(  # noqa: PLR0913
        self,
        *,
        vx_cmd: Tensor,
        vy_cmd: Tensor,
        wz_cmd: Tensor,
        slope_deg: Tensor,
        is_stair: Tensor,
        payload_kg: Tensor,
        grip: Tensor,
    ) -> dict[RegimeName, Tensor]:
        """Return mutually exclusive bool ``(env_count,)`` masks for every regime."""
        inputs = (vx_cmd, vy_cmd, wz_cmd, slope_deg, is_stair, payload_kg, grip)
        if any(tensor.ndim != 1 for tensor in inputs):
            raise ValueError("every regime router input must be a 1-D (env_count,) tensor")
        env_count = vx_cmd.shape[0]
        if any(tensor.shape[0] != env_count for tensor in inputs):
            raise ValueError("every regime router input must share the same env_count")

        device = vx_cmd.device
        vy = vy_cmd.to(device=device)
        wz = wz_cmd.to(device=device)
        slope = slope_deg.to(device=device)
        stair = is_stair.to(device=device, dtype=torch.bool)
        payload = payload_kg.to(device=device)
        mu = grip.to(device=device)
        cfg = self.config

        if cfg.steep_slope_routes_to_stair:
            is_stair_regime = stair | (slope.abs() >= cfg.steep_slope_deg)
            not_stair = ~is_stair_regime
            is_harsh_low = not_stair & (mu <= cfg.low_grip_mu)
        else:
            is_stair_regime = stair
            not_stair = ~is_stair_regime
            is_harsh_low = not_stair & (
                (slope.abs() >= cfg.steep_slope_deg) | (mu <= cfg.low_grip_mu)
            )
        not_harsh = not_stair & ~is_harsh_low
        is_lateral = (
            not_harsh
            & (vx_cmd.abs() < cfg.lateral_max_vx_m_s)
            & ((vy.abs() >= cfg.lateral_min_vy_m_s) | (wz.abs() >= cfg.lateral_min_wz_rad_s))
        )
        not_lateral = not_harsh & ~is_lateral
        is_low_speed = not_lateral & (vx_cmd <= cfg.low_max_vx_m_s)
        is_low_robust = is_harsh_low | is_low_speed
        is_above_low = not_lateral & ~is_low_speed
        is_sprint = (
            is_above_low
            & (vx_cmd > cfg.sprint_min_vx_m_s)
            & (slope.abs() <= cfg.sprint_max_slope_deg)
            & (vy.abs() <= cfg.sprint_max_vy_m_s)
            & (wz.abs() <= cfg.sprint_max_wz_rad_s)
            & (payload <= cfg.sprint_max_payload_kg)
            & (mu >= cfg.sprint_min_grip_mu)
        )
        is_mid = is_above_low & ~is_sprint
        return {
            "low_robust": is_low_robust,
            "lateral": is_lateral,
            "stair": is_stair_regime,
            "mid": is_mid,
            "sprint": is_sprint,
        }

    def route_indices(  # noqa: PLR0913
        self,
        *,
        vx_cmd: Tensor,
        vy_cmd: Tensor,
        wz_cmd: Tensor,
        slope_deg: Tensor,
        is_stair: Tensor,
        payload_kg: Tensor,
        grip: Tensor,
    ) -> Tensor:
        """Return int64 ``(env_count,)`` indices into ``REGIME_NAMES``."""
        masks = self.regime_masks(
            vx_cmd=vx_cmd,
            vy_cmd=vy_cmd,
            wz_cmd=wz_cmd,
            slope_deg=slope_deg,
            is_stair=is_stair,
            payload_kg=payload_kg,
            grip=grip,
        )
        indices = torch.zeros(vx_cmd.shape[0], dtype=torch.int64, device=vx_cmd.device)
        for regime_index, name in enumerate(REGIME_NAMES):
            indices = torch.where(masks[name], regime_index, indices)
        return indices

    def route_names(  # noqa: PLR0913
        self,
        *,
        vx_cmd: Tensor,
        vy_cmd: Tensor,
        wz_cmd: Tensor,
        slope_deg: Tensor,
        is_stair: Tensor,
        payload_kg: Tensor,
        grip: Tensor,
    ) -> tuple[RegimeName, ...]:
        """Return the specialist regime name for each environment."""
        indices = self.route_indices(
            vx_cmd=vx_cmd,
            vy_cmd=vy_cmd,
            wz_cmd=wz_cmd,
            slope_deg=slope_deg,
            is_stair=is_stair,
            payload_kg=payload_kg,
            grip=grip,
        )
        return tuple(REGIME_NAMES[int(index)] for index in indices.cpu().tolist())

    def route_one(  # noqa: PLR0913
        self,
        *,
        vx_cmd: float,
        vy_cmd: float = 0.0,
        wz_cmd: float = 0.0,
        slope_deg: float = 0.0,
        is_stair: bool = False,
        payload_kg: float = 0.0,
        grip: float = 1.0,
    ) -> RegimeName:
        """Route a single scalar environment condition to its disjoint specialist name."""
        return self.route_names(
            vx_cmd=torch.tensor([vx_cmd], dtype=torch.float32),
            vy_cmd=torch.tensor([vy_cmd], dtype=torch.float32),
            wz_cmd=torch.tensor([wz_cmd], dtype=torch.float32),
            slope_deg=torch.tensor([slope_deg], dtype=torch.float32),
            is_stair=torch.tensor([is_stair], dtype=torch.bool),
            payload_kg=torch.tensor([payload_kg], dtype=torch.float32),
            grip=torch.tensor([grip], dtype=torch.float32),
        )[0]

    def route_teacher_indices(  # noqa: PLR0913
        self,
        teacher_names: Sequence[str],
        *,
        regime_to_teacher: Mapping[RegimeName, str] | None = None,
        vx_cmd: Tensor,
        vy_cmd: Tensor,
        wz_cmd: Tensor,
        slope_deg: Tensor,
        is_stair: Tensor,
        payload_kg: Tensor,
        grip: Tensor,
    ) -> Tensor:
        """Map each environment's routed regime to an index in ``teacher_names``."""
        index_by_name = {name: index for index, name in enumerate(teacher_names)}
        mapping: Mapping[RegimeName, str] = (
            {name: name for name in REGIME_NAMES}
            if regime_to_teacher is None
            else regime_to_teacher
        )
        regime_indices = self.route_indices(
            vx_cmd=vx_cmd,
            vy_cmd=vy_cmd,
            wz_cmd=wz_cmd,
            slope_deg=slope_deg,
            is_stair=is_stair,
            payload_kg=payload_kg,
            grip=grip,
        )
        lookup = []
        for regime_name in REGIME_NAMES:
            target_teacher = mapping.get(regime_name)
            if target_teacher is None or target_teacher not in index_by_name:
                lookup.append(-1)
            else:
                lookup.append(index_by_name[target_teacher])
        lookup_tensor = torch.tensor(lookup, dtype=torch.int64, device=regime_indices.device)
        selected = lookup_tensor.index_select(0, regime_indices)
        if bool((selected < 0).any()):
            missing = sorted(
                {
                    REGIME_NAMES[int(idx)]
                    for idx in regime_indices[selected < 0].unique().cpu().tolist()
                }
            )
            raise ValueError(f"no teacher configured for routed regimes: {missing}")
        return selected

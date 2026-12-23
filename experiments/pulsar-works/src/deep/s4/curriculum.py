"""Performance-gated training curriculum for S4: forward-speed top and S0 world hardness.

The command top grows (Deepak's gated speed curriculum, extended to Ajitesh's speeds) and the
world pool opens harder S0 worlds (`k_hard`, the number of hard settings a world combines) only
while the robots track the current top band and stay upright. S0 stays the only world source:
the curriculum filters the seeded S0 pool, it never draws or edits worlds. Each passing check
raises one axis, alternating speed and hardness, so neither runs ahead of the other.
"""

import math
from dataclasses import asdict, dataclass
from typing import Literal

from deep.s4.commands.bands import SPEED_BAND_LOWER_EDGES_M_S, SPEED_BAND_NAMES

AXIS_ORDERS = ("alternate", "hardness_first", "speed_first")


@dataclass(frozen=True, kw_only=True)
class CurriculumConfig:
    """When and how far the curriculum grows.

    Attributes
    ----------
    initial_top_m_s : float
        Forward command top at the start (m/s).
    step_m_s : float
        Growth of the top per passing check (m/s).
    tracking_error_limit_m_s : float
        Largest mean speed error in the band holding the current top (m/s) that still passes.
    fall_rate_limit, self_contact_rate_limit : float
        Largest falls and self contacts per robot tick that still pass.
    patience_updates : int
        PPO updates to wait after a step before the next check.
    initial_max_hard : int
        Largest S0 `k_hard` open at the start.
    max_hard_cap : int or None
        Largest `k_hard` the curriculum opens; None opens the whole pool at the end.
    final_band_weights : tuple of float or None
        D77 band weights used once the top reaches the full speed (the dash stage, as Ajitesh's
        and Sai's high-speed training mixes); None keeps the command config's weights.
    full_pool_share : float
        Share of robots that draw from the whole S0 pool at every level, so skills the DAgger
        student already has on hard worlds are not forgotten (B0 v4, 4 Dec 2026: with 0, the
        battery falls rose 12 -> 20 by update 120 on 25 deg ramps, 10 kg payload and pushes).
    consecutive_passes : int
        Number of consecutive passing updates required after the patience window to promote.
    min_episode_length_ticks : float or None
        Minimum ``mean_episode_length_ticks`` required to pass; None disables the check.
    leg_hit_rate_limit : float or None
        Maximum ``C2_leg_hit`` cost rate per tick allowed to pass; None disables the check.
    min_achieved_speed_ratio : float or None
        Minimum ratio ``achieved_vx_p95_m_s / top_m_s`` required to pass; None disables the check.
    check_all_lower_bands : bool
        When True, require every speed band up to the current top band to satisfy the error limit.
    use_raw_speed_mae : bool
        When True, gate against ``raw_stick_speed_tracking_mae_m_s`` rather than governed MAE.
    demote_after_failures : int or None
        Consecutive failing updates after the patience window that trigger one step back toward
        the initial curriculum level; None disables demotion.
    axis_order : {"alternate", "hardness_first", "speed_first"}
        Order in which speed and world hardness grow on promotion.
    full_pool_includes_full_speed : bool
        When True, robots drawn from the full S0 pool (`full_pool_share`) also draw from the
        full forward speed range instead of being capped at `curriculum_top_m_s`.
    gate_on_curriculum_slice : bool
        When True, evaluate promotion/demotion gates on `metrics["curriculum_slice"]` (when
        present) so the full-mix anti-forgetting slice does not stall curriculum progression.
    """

    initial_top_m_s: float
    step_m_s: float
    tracking_error_limit_m_s: float
    fall_rate_limit: float
    self_contact_rate_limit: float
    patience_updates: int
    initial_max_hard: int
    max_hard_cap: int | None = None
    final_band_weights: tuple[float, ...] | None = None
    full_pool_share: float = 0.0
    consecutive_passes: int = 1
    min_episode_length_ticks: float | None = None
    leg_hit_rate_limit: float | None = None
    min_achieved_speed_ratio: float | None = None
    check_all_lower_bands: bool = False
    use_raw_speed_mae: bool = False
    demote_after_failures: int | None = None
    axis_order: Literal["alternate", "hardness_first", "speed_first"] = "alternate"
    full_pool_includes_full_speed: bool = False
    gate_on_curriculum_slice: bool = False

    def __post_init__(self) -> None:
        """Reject non-positive steps, limits or patience."""
        if min(self.initial_top_m_s, self.step_m_s, self.tracking_error_limit_m_s) <= 0:
            raise ValueError("curriculum top, step and tracking limit must be positive")
        if min(self.fall_rate_limit, self.self_contact_rate_limit) < 0:
            raise ValueError("curriculum fall and self-contact limits must be nonnegative")
        if self.patience_updates < 1 or self.initial_max_hard < 0:
            raise ValueError("patience must be positive and initial_max_hard nonnegative")
        if not 0.0 <= self.full_pool_share <= 1.0:
            raise ValueError("full_pool_share must be in [0, 1]")
        if self.consecutive_passes < 1:
            raise ValueError("consecutive_passes must be positive")
        if self.min_episode_length_ticks is not None and (
            not math.isfinite(self.min_episode_length_ticks) or self.min_episode_length_ticks <= 0
        ):
            raise ValueError("min_episode_length_ticks must be finite and positive")
        if self.leg_hit_rate_limit is not None and (
            not math.isfinite(self.leg_hit_rate_limit) or self.leg_hit_rate_limit < 0
        ):
            raise ValueError("leg_hit_rate_limit must be finite and nonnegative")
        if self.min_achieved_speed_ratio is not None and (
            not math.isfinite(self.min_achieved_speed_ratio)
            or not 0.0 < self.min_achieved_speed_ratio <= 1.0
        ):
            raise ValueError("min_achieved_speed_ratio must be in (0, 1]")
        if self.demote_after_failures is not None and self.demote_after_failures < 1:
            raise ValueError("demote_after_failures must be positive")
        if self.axis_order not in AXIS_ORDERS:
            raise ValueError(f"axis_order must be one of {AXIS_ORDERS}")


@dataclass(kw_only=True)
class CurriculumState:
    """Where the curriculum is; saved in checkpoints so a resume continues the same level."""

    top_m_s: float
    max_hard: int
    last_step_update: int
    next_axis: str = "speed"
    pass_streak: int = 0
    fail_streak: int = 0
    last_passed: bool = False
    last_raised_axis: str | None = None


def band_holding(speed_m_s: float) -> str:
    """Return the D77 band name whose range holds ``speed_m_s`` (the top band from 9 m/s)."""
    band_index = sum(speed_m_s > edge for edge in SPEED_BAND_LOWER_EDGES_M_S) - 1
    return SPEED_BAND_NAMES[max(band_index, 0)]


class TrainingCurriculum:
    """Grow the command top and the open world hardness from per-update training metrics."""

    def __init__(self, config: CurriculumConfig, top_speed_m_s: float, pool_max_hard: int) -> None:
        self.config = config
        self.top_speed_m_s = top_speed_m_s
        cap = pool_max_hard if config.max_hard_cap is None else config.max_hard_cap
        self.max_hard_cap = min(cap, pool_max_hard)
        self.state = CurriculumState(
            top_m_s=min(config.initial_top_m_s, top_speed_m_s),
            max_hard=min(config.initial_max_hard, self.max_hard_cap),
            last_step_update=0,
        )
        self._base_band_weights: tuple[float, ...] | None = None

    def _tracking_errors(self, metrics: dict) -> dict[str, float | None]:
        if self.config.use_raw_speed_mae:
            return (
                metrics.get("raw_stick_speed_tracking_mae_m_s")
                or metrics.get("raw_speed_tracking_mae_m_s")
                or {}
            )
        return metrics["speed_tracking_mae_m_s"]

    def _bands_to_check(self) -> tuple[str, ...]:
        top_band = band_holding(self.state.top_m_s)
        if not self.config.check_all_lower_bands:
            return (top_band,)
        return SPEED_BAND_NAMES[: SPEED_BAND_NAMES.index(top_band) + 1]

    def _tracks_speed(self, metrics: dict) -> bool:
        config = self.config
        errors = self._tracking_errors(metrics)
        top_band = band_holding(self.state.top_m_s)
        for band in self._bands_to_check():
            error_m_s = errors.get(band)
            if error_m_s is None:
                if band == top_band or not (
                    self.is_at_full_speed and config.final_band_weights is not None
                ):
                    return False
                continue
            if not error_m_s <= config.tracking_error_limit_m_s:
                return False
        return True

    def passes(self, metrics: dict) -> bool:
        """Return True when tracking, upright rates and optional sprint/length gates pass."""
        config = self.config
        target = (
            metrics["curriculum_slice"]
            if config.gate_on_curriculum_slice and isinstance(metrics.get("curriculum_slice"), dict)
            else metrics
        )
        if not self._tracks_speed(target):
            return False
        if not (
            target["fall_rate"] <= config.fall_rate_limit
            and target["self_contact_rate"] <= config.self_contact_rate_limit
        ):
            return False
        if config.min_episode_length_ticks is not None:
            ep_len = target.get("mean_episode_length_ticks")
            if ep_len is None or not ep_len >= config.min_episode_length_ticks:
                return False
        if config.leg_hit_rate_limit is not None:
            leg_hit = target.get("cost_rates", {}).get("C2_leg_hit")
            if leg_hit is None or not leg_hit <= config.leg_hit_rate_limit:
                return False
        if config.min_achieved_speed_ratio is not None:
            p95 = target.get("achieved_vx_p95_m_s")
            if p95 is None or not p95 >= config.min_achieved_speed_ratio * self.state.top_m_s:
                return False
        return True

    def _pick_raise_axis(self, can_speed: bool, can_hard: bool) -> str:
        order = self.config.axis_order
        if order == "hardness_first":
            return "hard" if can_hard else "speed"
        if order == "speed_first":
            return "speed" if can_speed else "hard"
        return (
            "speed" if can_speed and (self.state.next_axis == "speed" or not can_hard) else "hard"
        )

    def _promote(self, completed_update: int) -> bool:
        state = self.state
        can_speed = state.top_m_s < self.top_speed_m_s
        can_hard = state.max_hard < self.max_hard_cap
        if not (can_speed or can_hard):
            return False
        axis = self._pick_raise_axis(can_speed, can_hard)
        if axis == "speed":
            state.top_m_s = min(state.top_m_s + self.config.step_m_s, self.top_speed_m_s)
            state.next_axis = "hard"
        else:
            state.max_hard += 1
            state.next_axis = "speed"
        state.last_raised_axis = axis
        state.last_step_update = completed_update
        state.pass_streak = 0
        state.fail_streak = 0
        return True

    def _demote(self, completed_update: int) -> bool:
        state = self.state
        min_top = min(self.config.initial_top_m_s, self.top_speed_m_s)
        min_hard = min(self.config.initial_max_hard, self.max_hard_cap)
        can_speed = state.top_m_s > min_top
        can_hard = state.max_hard > min_hard
        if not (can_speed or can_hard):
            return False
        if state.last_raised_axis == "hard" and can_hard:
            axis = "hard"
        elif state.last_raised_axis == "speed" and can_speed:
            axis = "speed"
        elif can_hard and (self.config.axis_order != "hardness_first" or not can_speed):
            axis = "hard"
        else:
            axis = "speed"
        if axis == "hard":
            state.max_hard = max(min_hard, state.max_hard - 1)
            state.next_axis = "hard"
        else:
            state.top_m_s = max(min_top, state.top_m_s - self.config.step_m_s)
            state.next_axis = "speed"
        state.last_raised_axis = None
        state.last_step_update = completed_update
        state.pass_streak = 0
        state.fail_streak = 0
        return True

    def observe(self, completed_update: int, metrics: dict) -> bool:
        """Update streaks and step the curriculum up or down when thresholds trigger."""
        state = self.state
        passed = self.passes(metrics)
        state.last_passed = passed
        if completed_update - state.last_step_update < self.config.patience_updates:
            state.pass_streak = 0
            state.fail_streak = 0
            return False
        if passed:
            state.pass_streak += 1
            state.fail_streak = 0
            if state.pass_streak >= self.config.consecutive_passes:
                return self._promote(completed_update)
            return False
        state.pass_streak = 0
        state.fail_streak += 1
        limit = self.config.demote_after_failures
        if limit is not None and state.fail_streak >= limit:
            return self._demote(completed_update)
        return False

    def apply(self, environment) -> None:  # noqa: ANN001 (RobotEnvironment; avoids an import cycle)
        """Set the environment's command top and the planner's open hardness to the state."""
        environment.region_top_m_s = self.state.top_m_s
        environment.full_pool_includes_full_speed = self.config.full_pool_includes_full_speed
        environment.parts.planner.max_hard_settings = self.state.max_hard
        environment.parts.planner.full_pool_share = self.config.full_pool_share
        if self.config.final_band_weights is not None and hasattr(
            environment.parts, "command_sampler"
        ):
            sampler = environment.parts.command_sampler
            if self._base_band_weights is None:
                self._base_band_weights = tuple(sampler.band_weights)
            sampler.set_band_weights(
                self.config.final_band_weights if self.is_at_full_speed else self._base_band_weights
            )

    @property
    def is_at_full_speed(self) -> bool:
        """Return True once the command top has reached the full speed."""
        return self.state.top_m_s >= self.top_speed_m_s

    def log_values(self) -> dict:
        """Return the state for the per-update metrics line."""
        return {
            "curriculum_top_m_s": self.state.top_m_s,
            "curriculum_max_hard": self.state.max_hard,
            "curriculum_pass_streak": self.state.pass_streak,
            "curriculum_fail_streak": self.state.fail_streak,
            "curriculum_passed": self.state.last_passed,
        }

    def checkpoint(self) -> dict:
        """Return the state to save with a checkpoint."""
        return asdict(self.state)

    def restore(self, saved: dict | None) -> None:
        """Continue from a saved state (no-op for checkpoints written without a curriculum)."""
        if saved is not None:
            self.state = CurriculumState(**saved)


def load_curriculum(values: dict | None) -> CurriculumConfig | None:
    """Build the config from the JSON `curriculum` section; absent or null means off."""
    if not values:
        return None
    weights = values.get("final_band_weights")
    return CurriculumConfig(
        **(values | {"final_band_weights": tuple(weights) if weights is not None else None})
    )

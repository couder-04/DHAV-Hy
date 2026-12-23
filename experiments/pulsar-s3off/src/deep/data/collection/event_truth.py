"""Track opt-in drop, push, and grip-change labels at policy ticks."""

import math
from dataclasses import dataclass

from deep.data.collection.episode_world import EpisodeWorld
from deep.s2.targets.heads import DROP_HEADS, GRIP_CHANGE_HEADS, PUSH_HEADS, PUSH_OVERRIDE_HEADS

LEGACY_DROP_WINDOW_S = 1.0  # D91
GRIP_CHANGE_WINDOW_S = 0.5  # D67


@dataclass(frozen=True)
class EventTruthConfig:
    """Set physical event floors and opt into additional recorded targets."""

    drop_min_height_m: float | None = None
    push_min_impulse_n_s: float | None = None
    grip_change_heads: bool = False
    event_window_s: float | None = None

    def __post_init__(self) -> None:
        """Validate the enabled physical thresholds and label window."""
        for name in ("drop_min_height_m", "push_min_impulse_n_s", "event_window_s"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite")

    def extra_names(self) -> list[str]:
        """Return active optional columns in collection order."""
        return [
            head.name
            for enabled, heads in (
                (self.drop_min_height_m is not None or self.event_window_s is not None, DROP_HEADS),
                (self.push_min_impulse_n_s is not None, PUSH_HEADS),
                (self.grip_change_heads, GRIP_CHANGE_HEADS),
                (
                    self.push_min_impulse_n_s is not None or self.event_window_s is not None,
                    PUSH_OVERRIDE_HEADS,
                ),
            )
            if enabled
            for head in heads
        ]


class EventTruth:
    """Retain the previous grip and the time and size of the last change."""

    def __init__(self, config: EventTruthConfig, initial_grip: float) -> None:
        self.config = config
        self.grip = initial_grip
        self.last_grip_change_s = -math.inf
        self.grip_ratio_log = math.nan

    def drop(self, age_s: float, height_m: float) -> dict[str, float]:
        """Label the last deck edge in seconds with its height in metres."""
        floor = self.config.drop_min_height_m
        recent = age_s < (self.config.event_window_s or LEGACY_DROP_WINDOW_S)
        return {
            "drop_recent": float(recent and (floor is None or height_m >= floor)),
            "drop_recent_v3": float(age_s < LEGACY_DROP_WINDOW_S),
            "drop_height_log": math.log(height_m) if recent and height_m > 0 else math.nan,
        }

    def push(self, world: EpisodeWorld, elapsed_s: float, legacy_flag: bool) -> dict[str, float]:
        """Label the latest scheduled push using nominal impulse in N s."""
        window_s = self.config.event_window_s
        floor = self.config.push_min_impulse_n_s
        if window_s is None and floor is None:
            return {"push_recent": float(legacy_flag)}
        schedule = [(start, 0.1, delta) for start, delta, _ in world.pushes]
        if world.scripted_push is not None:
            schedule.append(world.scripted_push[:3])
        recent = [
            (start, world.scene.mass_kg * delta)
            for start, duration, delta in schedule
            if start <= elapsed_s < start + duration + (0.5 if window_s is None else window_s)
            and delta > 0
        ]
        last_impulse_n_s = max(recent, default=(0.0, 0.0))[1]
        is_recent = float(any(floor is None or impulse >= floor for _, impulse in recent))
        return {
            "push_recent": is_recent,
            "push_recent_configured": is_recent,
            "push_impulse_log": math.log(last_impulse_n_s) if last_impulse_n_s > 0 else math.nan,
        }

    def grip_change(self, elapsed_s: float, grip: float) -> dict[str, float]:
        """Return labels for the current coefficient and latest observed change."""
        if grip != self.grip:
            self.grip_ratio_log = (
                math.log(grip / self.grip) if grip > 0 and self.grip > 0 else math.nan
            )
            self.grip = grip
            self.last_grip_change_s = elapsed_s
        age_s = elapsed_s - self.last_grip_change_s
        return {
            "grip_changed_recent": float(age_s < GRIP_CHANGE_WINDOW_S),
            "grip_ratio_log": self.grip_ratio_log,
            "time_since_grip_change_s": age_s if math.isfinite(age_s) else math.nan,
            "grip_lower_bound": grip,
        }

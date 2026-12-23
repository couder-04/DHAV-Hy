"""Track completed attempts and decide when an unsafe run must halt."""

from collections import Counter, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class StopOptions:
    """Error counts and window size from the brief."""

    repeated_errors: int = 20
    window_episodes: int = 200
    max_error_fraction: float = 0.05


DEFAULT_STOP_OPTIONS = StopOptions()


class StopRules:
    """Account for errors across one node's completed episode attempts."""

    def __init__(self, options: StopOptions = DEFAULT_STOP_OPTIONS) -> None:
        self.options = options
        self.errors: Counter[str] = Counter()
        self.recent: deque[bool] = deque(maxlen=options.window_episodes)
        self.attempts = self.failures = 0
        self.reason: str | None = None

    def record(self, error: str | None = None) -> str | None:
        """Record one completion and latch any stop reason."""
        self.attempts += 1
        self.recent.append(error is not None)
        if error is not None:
            self.failures += 1
            self.errors[error] += 1
            if self.errors[error] >= self.options.repeated_errors:
                self.reason = self.reason or f"repeated exception ({self.errors[error]}): {error}"
        if len(self.recent) == self.options.window_episodes:
            fraction = sum(self.recent) / len(self.recent)
            if fraction > self.options.max_error_fraction:
                self.reason = (
                    self.reason or f"exception rate {fraction:.1%} over {len(self.recent)} attempts"
                )
        return self.reason

"""Schedule episode attempts and reuse completed cells across sweep lines."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import time
from traceback import format_exception

from deep.jobs.s3_tests.stop_rules import StopRules
from deep.jobs.s3_tests.storage import EpisodeStore, write_json
from deep.s3.edges import EpisodeOutcome
from deep.s3.harness.episode import EpisodeResult
from deep.s3.harness.grid import Cell, paired_seed

TRACE_TAIL_CHARACTERS = 2000  # end of the formatted trace kept per recorded error

EpisodeFunction = Callable[[str, Cell, int], EpisodeResult]
EPISODES = Path("episodes")


@dataclass(frozen=True)
class RunLimits:
    """Shared wall-clock cutoff and stable base for paired seeds."""

    deadline_s: float
    base_seed: int = 313
    reserve_s: float = 0
    sensor_noise: str = "off"


class Episodes:
    """Publish rows and apply one consistent stop condition across local workers."""

    def __init__(
        self,
        store: EpisodeStore,
        policies: dict,
        function: EpisodeFunction,
        limits: RunLimits,
        stop_file: Path,
    ) -> None:
        self.store, self.policies, self.function = store, policies, function
        self.limits, self.stop_file = limits, stop_file
        self.rules = StopRules()
        self.guard = Lock()
        self.failed_attempts: dict[tuple[str, str, int], int] = {}
        self.cell_locks = [Lock() for _ in range(127)]
        self.simulated_s = 0.0
        self.first_errors: list[dict] = []
        self.journal: list[dict] = []
        self.resumed = 0

    def can_start(self) -> bool:
        """Check global stop and budget before dispatching a new episode."""
        return (
            not self.stop_file.exists() and time() < self.limits.deadline_s - self.limits.reserve_s
        )

    def row(
        self,
        policy: str,
        cell: Cell,
        seed_index: int,
        *,
        audit: bool = False,
        max_attempts: int = 1,
    ) -> dict | None:
        """Read a verified row or retry a failed attempt within the budget."""
        seed = paired_seed(cell.test, seed_index, self.limits.base_seed)
        directory, key = EPISODES / policy / cell.identifier, f"{seed_index:03d}"
        attempt_key = (policy, cell.identifier, seed_index)
        # One lock per (cell, seed) keeps two lines from running the same episode twice while
        # still letting the seeds of one cell run side by side.
        cell_number = int(cell.identifier.rsplit("-", 1)[1], 16)
        lock = self.cell_locks[(cell_number + seed_index) % len(self.cell_locks)]
        with lock:
            cached = self.store.read(directory, key)
            if cached is not None:
                with self.guard:
                    self.resumed += 1
                return cached
            identity = {
                "test": cell.test,
                "cell_id": cell.identifier,
                "settings": cell.record(),
                "seed": seed,
                "seed_index": seed_index,
                "policy": policy,
                "policy_export": self.policies[policy],
                "sensor_noise": self.limits.sensor_noise,
                "delay_level": cell.delay_level,
                "audit": audit,
                "out_of_range": False,
                "pruned": False,
                "early_stopped": False,
            }
            attempts = self.failed_attempts.get(attempt_key, 0) if max_attempts > 1 else 0
            for attempt in range(attempts, max_attempts):
                if not self.can_start():
                    break
                row = self._attempt(cell, directory, key, identity)
                if row is not None:
                    self.failed_attempts.pop(attempt_key, None)
                    return row
                self.failed_attempts[attempt_key] = attempt + 1
        return None

    def _attempt(self, cell: Cell, directory: Path, key: str, identity: dict) -> dict | None:
        started_s = time()
        try:
            result = self.function(identity["policy"], cell, identity["seed"])
            row = identity | result.row
            outcome = episode_outcome(row)
            row["outcome"] = outcome
            row["early_stopped"] = outcome == "fail"
            self.store.publish(directory, key, row, result.trace)
        except Exception as error:
            # Keep the end of the trace (with a worker's remote trace): the message alone
            # ("IndexError: tuple index out of range") does not say where it was raised.
            trace_tail = "".join(format_exception(error))[-TRACE_TAIL_CHARACTERS:]
            self._record(
                identity, started_s, error=f"{type(error).__name__}: {error}", trace=trace_tail
            )
            return None
        self._record(identity, started_s, simulated_s=row["simulated_s"])
        return row

    def _record(
        self,
        identity: dict,
        started_s: float,
        *,
        error: str | None = None,
        simulated_s: float = 0,
        trace: str | None = None,
    ) -> None:
        with self.guard:
            self.journal.append({"time_s": time(), "started_s": started_s, "error": error})
            reason = self.rules.record(error)
            self.simulated_s += simulated_s
            if error and len(self.first_errors) < 20:
                self.first_errors.append(
                    {key: identity[key] for key in ("policy", "cell_id", "seed")}
                    | {"error": error, "trace": trace}
                )
            if reason and not self.stop_file.exists():
                write_json(self.stop_file, {"reason": reason, "errors": self.first_errors})

    def check(
        self, policy: str, cell: Cell, seed_index: int, audit: bool, *, max_attempts: int = 1
    ) -> EpisodeOutcome:
        """Translate a verified row into an edge outcome."""
        row = self.row(policy, cell, seed_index, audit=audit, max_attempts=max_attempts)
        return "unavailable" if row is None else episode_outcome(row)


def episode_outcome(row: dict) -> EpisodeOutcome:
    """Classify action timeouts before scoring any test events."""
    if row.get("stop_timeout") or row.get("patch_timeout"):
        return "not_reached"
    if row["off_terrain"]:
        return "unavailable"
    if row["fall"] or row["leg_hit"]:
        return "fail"
    return "pass"

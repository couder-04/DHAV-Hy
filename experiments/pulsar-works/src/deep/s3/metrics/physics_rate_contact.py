"""Self contact at every physics step (D109 Q20: physics rate, whole run, as the organisers count).

The organisers' evaluator steps MuJoCo several times per policy tick, so a
contact that opens and closes between two ticks is missed by a per-tick read.
MuJoCo's control callback runs inside every ``mj_step`` after collision
detection, so the contacts it sees are the ones of that step. The callback is
global to the process: ``close`` restores the previous one after the episode.
"""

from dataclasses import dataclass
from typing import Any

from deep.s3.metrics.self_contact import SelfContactProbe


@dataclass(frozen=True)
class PhysicsStepWindow:
    """Self contact over the physics steps since the previous policy tick.

    ``step_count`` callbacks were seen, ``contact_step_count`` of them had at
    least one self contact; ``max_normal_force_n`` (N) and ``pair_names``
    (sorted, unique) cover all of them.
    """

    step_count: int
    contact_step_count: int
    max_normal_force_n: float
    pair_names: list[str]


class PhysicsRateSelfContact:
    """Accumulate self contacts at every physics step through MuJoCo's control callback."""

    def __init__(self, probe: SelfContactProbe) -> None:
        self.probe = probe
        self.previous_callback: Any = None
        self.is_installed = False
        self._clear()

    def _clear(self) -> None:
        self.step_count = 0
        self.contact_step_count = 0
        self.max_normal_force_n = 0.0
        self.pair_names: set[str] = set()

    def install(self) -> None:
        """Chain this reader in front of any control callback already set."""
        api = self.probe.mujoco_api
        self.previous_callback = api.get_mjcb_control()
        api.set_mjcb_control(self._on_step)
        self.is_installed = True

    def close(self) -> None:
        """Put back the control callback found at ``install``."""
        if self.is_installed:
            self.probe.mujoco_api.set_mjcb_control(self.previous_callback)
            self.is_installed = False

    def _on_step(self, model: Any, data: Any) -> None:  # noqa: ANN401 (MjModel, MjData)
        pair_names, max_force_n = self.probe.read_contacts(data)
        self.step_count += 1
        if pair_names:
            self.contact_step_count += 1
            self.max_normal_force_n = max(self.max_normal_force_n, max_force_n)
            self.pair_names.update(pair_names)
        if self.previous_callback is not None:
            self.previous_callback(model, data)

    def take(self) -> PhysicsStepWindow:
        """Return the window since the last call and start a new one."""
        window = PhysicsStepWindow(
            self.step_count,
            self.contact_step_count,
            self.max_normal_force_n,
            sorted(self.pair_names),
        )
        self._clear()
        return window

"""S2 self-contact labels: robot-on-robot contacts at physics rate (Q10 / Q20, D109).

The organisers fail a run on one self collision, counted over the whole
run at physics rate (Q20 [WA]). The evaluator's rollout reads an optional
``probe`` after every ``mj_step`` (eval_policy_dhav1w.py, ``rollout``);
this tracker is passed as that probe, so a contact lasting a single
physics step is still seen. The minimum self clearance is measured at the
policy tick with the S3 probe (``deep/s3/metrics/self_contact.py``):
``mj_geomDistance`` over every clearance pair at physics rate would cost
more than the rest of the tick.
"""

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.s3.metrics.self_contact import SelfContactProbe

SELF_CONTACT_NAMES = ("self_contact_recent", "min_self_clearance_m")
# The evaluator sizes its per-wheel force window by ``probe.n``; one dummy
# column keeps its reductions (max, mean) defined.
_DUMMY_FORCE_COLUMNS = 1


class SelfContactTracker:
    """Remember the last self contact (s, simulation clock) and read the clearance.

    Parameters
    ----------
    probe
        The S3 self-contact probe built on this episode's compiled model.
    window_s
        Seconds after a self contact during which ``self_contact_recent``
        is 1 (1 s like push / drop, Q10 [WA]).
    """

    n = _DUMMY_FORCE_COLUMNS

    def __init__(self, probe: SelfContactProbe, window_s: float) -> None:
        if not math.isfinite(window_s) or window_s <= 0:
            raise ValueError("self-contact window_s must be positive and finite")
        self.probe = probe
        self.window_s = window_s
        self.last_contact_s = -math.inf
        self.physics_contact_steps = 0
        self.first_contact_s: float | None = None

    def has_self_contact(self, data: Any) -> bool:  # noqa: ANN401 (mujoco.MjData)
        """Return True when any contact joins two robot geoms."""
        robot_geoms = self.probe.robot_geoms
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            if int(contact.geom1) in robot_geoms and int(contact.geom2) in robot_geoms:
                return True
        return False

    def read(
        self,
        _model: Any,  # noqa: ANN401 (mujoco.MjModel)
        data: Any,  # noqa: ANN401 (mujoco.MjData)
    ) -> tuple[NDArray[np.float64], None, None]:
        """Record self contacts (the evaluator calls this after every physics step)."""
        if self.has_self_contact(data):
            time_s = float(data.time)
            self.last_contact_s = time_s
            self.physics_contact_steps += 1
            if self.first_contact_s is None:
                self.first_contact_s = time_s
        return np.zeros(self.n), None, None

    def columns(self, data: Any) -> dict[str, float]:  # noqa: ANN401 (mujoco.MjData)
        """Return the two label values at the current policy tick."""
        age_s = float(data.time) - self.last_contact_s
        clearance_m = self.probe.read(data).min_clearance_m
        return {
            "self_contact_recent": float(age_s < self.window_s),
            "min_self_clearance_m": float(clearance_m),
        }

    def metadata(self) -> dict[str, float | int | None]:
        """Episode summary: physics steps with self contact and the first contact time (s)."""
        return {
            "self_contact_physics_steps": self.physics_contact_steps,
            "first_self_contact_s": self.first_contact_s,
        }

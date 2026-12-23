"""Robot-robot (self) contact and minimum self clearance on the compiled MuJoCo model.

The organisers' evaluator also fails a run on self-contact (e.g. a calf
touching a hip), not only on a leg touching the terrain. This module
measures the same kind of event with our own code: a contact whose two
geoms both belong to the robot, its normal force, and the smallest
distance between robot parts that can collide but are not joined.
"""

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.s3.harness.timeline import Phase

LEG_PREFIXES = ("FL", "FR", "RL", "RR")
LOWER_LEG_WORDS = ("calf", "wheel", "foot")
# Distances are searched up to this range (m); farther pairs read as the cap.
# It also bounds the narrow-phase cost per tick.
CLEARANCE_SEARCH_M = 0.10


@dataclass(frozen=True)
class SelfContactSample:
    """Self contact at one policy tick.

    ``max_normal_force_n`` is the largest contact-frame normal force over
    the self contacts (N). ``min_clearance_m`` is the smallest signed
    distance over the clearance pairs (m; negative = penetration), capped
    at ``CLEARANCE_SEARCH_M``.
    """

    contact_count: int
    max_normal_force_n: float
    pair_names: list[str]
    min_clearance_m: float
    min_clearance_pair: str | None


class SelfContactProbe:
    """Find self contacts and the closest non-adjacent robot parts each tick."""

    def __init__(
        self,
        mujoco_api: ModuleType,
        model: Any,  # noqa: ANN401 (mujoco.MjModel, not imported at module load)
        robot_geom_ids: Collection[int],
        base_body_id: int,
    ) -> None:
        self.mujoco_api, self.model = mujoco_api, model
        # Geoms fixed to the world body (terrain, floor) are never robot parts.
        self.robot_geoms = {
            int(geom) for geom in robot_geom_ids if int(model.geom_bodyid[geom]) != 0
        }
        self.names = {geom: self._geom_name(geom) for geom in self.robot_geoms}
        self.clearance_pairs = self._clearance_pairs(base_body_id)
        self._force = np.zeros(6)
        self._from_to = np.zeros(6)

    def _geom_name(self, geom_id: int) -> str:
        api = self.mujoco_api
        name = api.mj_id2name(self.model, api.mjtObj.mjOBJ_GEOM, geom_id)
        return name or f"geom{geom_id}"

    def _body_name(self, geom_id: int) -> str:
        api = self.mujoco_api
        body_id = int(self.model.geom_bodyid[geom_id])
        return api.mj_id2name(self.model, api.mjtObj.mjOBJ_BODY, body_id) or ""

    def _clearance_pairs(self, base_body_id: int) -> list[tuple[int, int]]:
        """Pair geoms of different legs, and base geoms with lower-leg geoms.

        Neither kind is joined by a joint, so any small distance is a real
        near-collision.
        """
        by_leg: dict[str, list[int]] = {prefix: [] for prefix in LEG_PREFIXES}
        base, lower = [], []
        for geom in sorted(self.robot_geoms):
            body_name = self._body_name(geom)
            leg = body_name[:2].upper()
            if int(self.model.geom_bodyid[geom]) == base_body_id:
                base.append(geom)
            elif leg in by_leg:
                by_leg[leg].append(geom)
                if any(word in body_name.lower() for word in LOWER_LEG_WORDS):
                    lower.append(geom)
        pairs = []
        for index, first_leg in enumerate(LEG_PREFIXES):
            for second_leg in LEG_PREFIXES[index + 1 :]:
                pairs += [(a, b) for a in by_leg[first_leg] for b in by_leg[second_leg]]
        return pairs + [(a, b) for a in base for b in lower]

    def _pair_name(self, first: int, second: int) -> str:
        return " | ".join(sorted((self.names[first], self.names[second])))

    def read_contacts(self, data: Any) -> tuple[list[str], float]:  # noqa: ANN401 (MjData)
        """Return (self-contact pair names, largest normal force in N) in ``data`` now."""
        api, model = self.mujoco_api, self.model
        pair_names, max_force_n = [], 0.0
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            first, second = int(contact.geom1), int(contact.geom2)
            if first not in self.robot_geoms or second not in self.robot_geoms:
                continue
            api.mj_contactForce(model, data, contact_index, self._force)
            max_force_n = max(max_force_n, abs(float(self._force[0])))
            pair_names.append(self._pair_name(first, second))
        return pair_names, max_force_n

    def read(self, data: Any) -> SelfContactSample:  # noqa: ANN401 (mujoco.MjData)
        """Measure the current state of ``data`` (after a physics step)."""
        api, model = self.mujoco_api, self.model
        pair_names, max_force_n = self.read_contacts(data)
        min_clearance_m, min_pair = CLEARANCE_SEARCH_M, None
        for first, second in self.clearance_pairs:
            distance_m = float(
                api.mj_geomDistance(model, data, first, second, CLEARANCE_SEARCH_M, self._from_to)
            )
            if distance_m < min_clearance_m:
                min_clearance_m, min_pair = distance_m, self._pair_name(first, second)
        return SelfContactSample(
            len(pair_names), max_force_n, pair_names, min_clearance_m, min_pair
        )


def self_contact_metrics(
    trace: dict[str, NDArray], pair_names: list[list[str]], clearance_pairs: list[str | None]
) -> dict:
    """Reduce per-tick self-contact samples to episode values.

    Parameters
    ----------
    trace
        ``self_contact_count`` int (tick_count,), ``self_contact_force_n``
        float (tick_count,) in N, ``self_clearance_m`` float (tick_count,)
        in m, ``phase`` int (tick_count,) and ``time_s`` (tick_count,).
    pair_names
        Per tick, the geom-name pairs in contact.
    clearance_pairs
        Per tick, the closest clearance pair (None when beyond the cap).

    Returns
    -------
    dict
        Ticks with self contact (all phases and test phase), the peak
        normal force (N), contact ticks per named pair, the minimum
        clearance (m, None when never below ``CLEARANCE_SEARCH_M``) with its
        pair, and the first contact's time (s) and phase code.
    """
    in_contact = trace["self_contact_count"] > 0
    is_test = trace["phase"] == Phase.TEST
    pair_ticks = Counter(name for names in pair_names for name in set(names))
    clearance_m = trace["self_clearance_m"]
    closest = int(np.argmin(clearance_m)) if clearance_m.size else 0
    has_near_miss = bool(clearance_m.size) and clearance_m[closest] < CLEARANCE_SEARCH_M
    first = int(np.argmax(in_contact)) if in_contact.any() else None
    return {
        "self_contact_ticks": int(in_contact.sum()),
        "test_self_contact_ticks": int((in_contact & is_test).sum()),
        "max_normal_force_n": float(trace["self_contact_force_n"].max(initial=0.0)),
        "pair_ticks": dict(sorted(pair_ticks.items())),
        "min_clearance_m": float(clearance_m[closest]) if has_near_miss else None,
        "min_clearance_pair": clearance_pairs[closest] if has_near_miss else None,
        "first_time_s": float(trace["time_s"][first]) if first is not None else None,
        "first_phase": (
            Phase(int(trace["phase"][first])).name.lower() if first is not None else None
        ),
    }

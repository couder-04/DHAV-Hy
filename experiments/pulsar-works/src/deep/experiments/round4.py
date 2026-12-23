"""Round 4 run lists: the corrected reference 4-0 and the one-change arms on N1.

Source: design/handoff/brief_s2_round4.md (D64-D68, D89-D94). Step 4-0 runs the four round-3
designs N1-N4 with the corrections C2 (new drop label with size heads, push size head) and C3
(fraction-only sigma floors) switched on by config; C1 and C5 are report-side and C4 is data.
Each arm changes ONE thing against 4-0 on N1. Arms whose change is the data itself (S2-1, S2-6,
and S2-4c, whose 0.3 s label window is recorded by the collector) need their own pack and run
only when the job is given that data source.

Every value the design leaves open is a required entry of `Round4Values` with no default.
"""

from copy import deepcopy
from dataclasses import dataclass, fields
from typing import Any

from deep.experiments import round3
from deep.experiments.experiment import Experiment
from deep.experiments.round2 import CONTROL_SWITCHES
from deep.s2.targets.heads import GRIP_CHANGE_HEADS
from deep.training.run_config import TRAIN

SEEDS = (0, 1, 2)
PREFIX = "r4"
ARM_DESIGN = "N1"  # brief section 2: every arm runs on N1 only
C2_GUESSES = ("drop_height_log", "push_impulse_log")  # brief C2: drop and push size heads
C3_FRACTION_ONLY_HEADS = ("torque_headroom", "grip_margin")  # brief C3: 1 % of the label std (F2)
GUESSES = tuple(dict.fromkeys((*round3.GUESSES, *C2_GUESSES)))
GRIP_CHANGE_GUESSES = tuple(head.name for head in GRIP_CHANGE_HEADS)  # D67 + D68 lower bound
S2_3_TRAIN = {
    "plateau_stop_fraction": 0.10,  # D90: stop after 10 % of the updates with no val_fit gain
    "update_cap_multiplier": 8,  # D90: cap 8x the round-3 budget (8 x 69,660 = 557,280)
    "cosine_over_cap": True,  # D90: cosine over the cap
    "early_stop_fraction": None,  # replaced by the plateau stop (the trainer refuses both)
}
LEARNING_RATE_FACTORS = {"S2-5a": 0.5, "S2-5b": 2.0}  # D65: learning rate x0.5 and x2
DATA_SOURCE_ARMS = {
    "S2-1": "D68 guaranteed shares, mid-run grip and motor changes, matched grip-only worlds",
    "S2-6": "S2-1 data plus the c787840 episodes (G-shim, D107)",
    "S2-4c": "collected with a 0.3 s event label window (D91 M-d, collector --event-window-s)",
}
PARTS = ("all", "ref", "arms", "data")  # all = ref + arms (the runs that need no new pack)


@dataclass(frozen=True)
class Round4Values:
    """Design values left open in the brief; the job refuses to start without every one."""

    drop_min_height_m: float | None  # C2 h_min, measured per size bin (D91/D93 draft)
    push_min_impulse_n_s: float | None  # C2 push-impulse floor, measured like h_min
    event_tick_weight: float  # S2-4a M-b loss weight on event ticks (D91)
    heldout_driver_2: str  # C4 second held-out driver (fewest training episodes, D64)
    reference_updates: int = round3.UPDATES  # user-delegated working assumption
    grip_lower_bound_tau: float = 0.10  # user-delegated working assumption


# Old-data mode trains on the round-3 pack without the C2 labels, so their floors are unused.
OLD_DATA_UNUSED_VALUES = ("drop_min_height_m", "push_min_impulse_n_s")


def values_from(mapping: dict[str, Any], *, data_generation: str = "new") -> Round4Values:
    """Return the checked round 4 values or raise naming every missing or unknown key.

    With ``data_generation="old"`` the C2 floors may be absent (they stay None).
    """
    names = [field.name for field in fields(Round4Values)]
    optional = OLD_DATA_UNUSED_VALUES if data_generation == "old" else ()
    mapping = {
        "reference_updates": Round4Values.reference_updates,
        "grip_lower_bound_tau": Round4Values.grip_lower_bound_tau,
        **dict.fromkeys(optional),
        **mapping,
    }
    missing = [name for name in names if mapping.get(name) is None and name not in optional]
    unknown = sorted(set(mapping) - set(names))
    if missing or unknown:
        raise ValueError(f"round 4 values: missing {missing}, unknown {unknown}")
    values = Round4Values(**mapping)
    if type(values.reference_updates) is not int or values.reference_updates < 1:
        raise ValueError("reference_updates must be a positive integer")
    for name in ("drop_min_height_m", "push_min_impulse_n_s", "event_tick_weight"):
        if name in optional and getattr(values, name) is None:
            continue
        if type(getattr(values, name)) not in (int, float) or not getattr(values, name) > 0:
            raise ValueError(f"{name} must be a positive number")
    if type(values.grip_lower_bound_tau) not in (int, float) or not (
        0 < values.grip_lower_bound_tau < 1
    ):
        raise ValueError("grip_lower_bound_tau must be in (0, 1)")
    if not isinstance(values.heldout_driver_2, str) or not values.heldout_driver_2:
        raise ValueError("heldout_driver_2 must be a driver name")
    return values


def _design(name: str) -> tuple[str, dict]:
    return next((arch, net) for design, arch, net in round3.CANDIDATES if design == name)


def _config(
    run_name: str,
    design: str,
    run_seed: int,
    values: Round4Values,
    change: dict | None = None,
) -> dict[str, Any]:
    """Return the 4-0 config of one design and seed, with an optional one-change block."""
    architecture, net = _design(design)
    config = deepcopy(round3.ROUND3_COMMON)
    config["net"].update(net, sigma_floor_fraction_only_heads=list(C3_FRACTION_ONLY_HEADS))
    config["train"].update(
        seed=run_seed,
        updates=values.reference_updates,
        stitch={"enabled": True, "batch_sequences": 8},
    )
    config.update(name=run_name, arch=architecture, guesses=list(GUESSES))
    for group, settings in (change or {}).items():
        if isinstance(settings, dict):
            config.setdefault(group, {}).update(deepcopy(settings))
        else:
            config[group] = deepcopy(settings)
    return config


def _arm_changes(values: Round4Values, guesses: tuple[str, ...] = GUESSES) -> dict[str, dict]:
    changes = {
        "S2-2": {
            "guesses": [*guesses, *GRIP_CHANGE_GUESSES],
            "net": {"grip_lower_bound_tau": values.grip_lower_bound_tau},
        },
        "S2-3": {"train": {**S2_3_TRAIN, "updates": round3.UPDATES}},
        "S2-4a": {"train": {"event_tick_weight": values.event_tick_weight}},
        "S2-4b": {"features": {"fast_signals": True}},
    }
    for arm, factor in LEARNING_RATE_FACTORS.items():
        changes[arm] = {"train": {"lr": TRAIN["lr"] * factor}}
    return changes


def reference_configs(values: Round4Values) -> list[dict[str, Any]]:
    """Return step 4-0: N1-N4 x seeds 0-2, in seed-major order (gate rule of round 3)."""
    return [
        _config(f"{PREFIX}_{design}_s{seed}", design, seed, values)
        for seed in SEEDS
        for design, _, _ in round3.CANDIDATES
    ]


def control_configs(values: Round4Values) -> list[dict[str, Any]]:
    """Return the seed-zero K2 (shuffled labels) control of every design, as in round 3."""
    return [
        _config(f"{PREFIX}_{design}_K2_s0", design, 0, values, CONTROL_SWITCHES["K2"])
        for design, _, _ in round3.CANDIDATES
    ]


def arm_configs(values: Round4Values) -> list[dict[str, Any]]:
    """Return the one-change arms S2-2, S2-3, S2-4a/b, S2-5a/b on N1 x 3 seeds."""
    return [
        _config(f"{PREFIX}_{ARM_DESIGN}_{arm}_s{seed}", ARM_DESIGN, seed, values, change)
        for arm, change in _arm_changes(values).items()
        for seed in SEEDS
    ]


def data_arm_configs(values: Round4Values) -> dict[str, list[dict[str, Any]]]:
    """Return the N1 runs of each data-source arm; the change is the pack the job is given."""
    return {
        arm: [
            _config(f"{PREFIX}_{ARM_DESIGN}_{arm}_s{seed}", ARM_DESIGN, seed, values)
            for seed in SEEDS
        ]
        for arm in DATA_SOURCE_ARMS
    }


def part_configs(values: Round4Values, part: str, data_source: str | None) -> list[dict]:
    """Return the configs of one submission part (all, ref, arms, or data with its source)."""
    if part == "ref":
        return reference_configs(values) + control_configs(values)
    if part == "arms":
        return arm_configs(values)
    if part == "all":
        return reference_configs(values) + control_configs(values) + arm_configs(values)
    if part == "data" and data_source in DATA_SOURCE_ARMS:
        return data_arm_configs(values)[data_source]
    raise ValueError(f"unknown part {part!r} or data source {data_source!r}")


def entries() -> list[Experiment]:
    """Return the 4-0 reference, control, arm and data-source families."""
    families = [
        *(
            (f"{design}", architecture, "Step 4-0 (round 4)")
            for design, architecture, _ in round3.CANDIDATES
        ),
        *(
            (f"{design}_K2", architecture, "Step 4-0 control")
            for design, architecture, _ in round3.CANDIDATES
        ),
        *(
            (f"{ARM_DESIGN}_{arm}", "tcn_store", "Round 4 arms")
            for arm in (*_arm_changes_names(), *DATA_SOURCE_ARMS)
        ),
    ]
    return [
        Experiment(
            name=f"round4:{name}",
            arm=architecture,
            seeds=(0,) if name.endswith("_K2") else SEEDS,
            variant=name,
            budget=(
                "updates reference_updates (required)"
                if not name.endswith("S2-3")
                else f"updates {round3.UPDATES} x 8, plateau stop"
            ),
            stage="s2",
            plan_section=section,
            source="round4",
            is_wired=not any(name.endswith(arm) for arm in DATA_SOURCE_ARMS),
        )
        for name, architecture, section in families
    ]


def _arm_changes_names() -> tuple[str, ...]:
    return ("S2-2", "S2-3", "S2-4a", "S2-4b", *LEARNING_RATE_FACTORS)

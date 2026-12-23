"""The S2 belief vector the exported S2 hands to S3 and S4: names, order and units (one source).

Pipeline page s4-st-in: the belief is 32 amount heads x (mu, sigma) + 12 two-part (spike) heads
x (p, mu, sigma) + 13 yes / no heads x p = 113 numbers, in physical units (the S2 export undoes
its standardisation first). The heads come from `deep.s2.targets.heads` (recorded, then
derived, in table order); the 12 two-part heads are the ones round 3 fitted with
``spike_heads: "auto"`` (design/experiments/s2_round3_2026-11-29/analysis_design_2026-11-30.md,
section 1). Columns, in this order:

1. every amount head in table order: ``<head>.mu``, ``<head>.sigma`` (head units);
2. every two-part head in table order: ``<head>.p`` (probability of the point mass, unitless),
   ``<head>.mu``, ``<head>.sigma`` (the off-spike Gaussian, head units);
3. every yes / no head in table order: ``<head>.p`` (unitless).

The point-mass value of each two-part head is not in the vector: it is a training statistic
of the S2 checkpoint (``Scalers.spike_value``), handed over with the network.
"""

from deep.s2.targets.heads import DERIVED_HEADS, RECORDED_HEADS

_BELIEF_HEADS = (*RECORDED_HEADS, *DERIVED_HEADS)

# Round 3 (spike_heads "auto", share of labels at the point mass >= 0.5): 12 heads.
TWO_PART_HEAD_NAMES_ROUND3 = frozenset(
    {
        "tick_s",
        "payload_z",
        "payload",
        "air_drag",
        "battery_r",
        "stickiness",
        "slope",
        "side_slope",
        "grip",
        "motor",
        "rolling",
        "resistance",
    }
)

GAUSSIAN_HEAD_NAMES = tuple(head.name for head in _BELIEF_HEADS if head.kind == "gauss")
AMOUNT_HEAD_NAMES = tuple(
    name for name in GAUSSIAN_HEAD_NAMES if name not in TWO_PART_HEAD_NAMES_ROUND3
)
TWO_PART_HEAD_NAMES = tuple(
    name for name in GAUSSIAN_HEAD_NAMES if name in TWO_PART_HEAD_NAMES_ROUND3
)
PROBABILITY_HEAD_NAMES = tuple(head.name for head in _BELIEF_HEADS if head.kind == "bern")

# Units of each head's mu and sigma, as in the truth row written by collect
# (deep/data/collection/episode_truth.py); "1" = dimensionless.
HEAD_UNITS = {
    **dict.fromkeys(("vx", "vy", "vz", "vx_com", "vy_com"), "m/s"),
    **{f"slip_{wheel}": "m/s" for wheel in ("FL", "FR", "RL", "RR")},
    "height": "m",
    "grip": "1",  # friction coefficient mu
    "payload": "kg",
    "payload_z": "m",
    "slope": "deg",  # positive = ground rising ahead
    "side_slope": "deg",  # positive = ground rising to the left
    "motor": "1",  # kt x voltage factor x motor change factor
    "rolling": "1",  # rolling coefficient c_r
    "sinkage": "m",
    "stickiness": "N",
    "air_drag": "m^2",  # C_d A
    "resistance": "1",  # c_r + drag / weight
    "cmd_delay_ms": "ms",
    "obs_delay_ms": "ms",
    "tick_s": "s",
    "bus_sag": "1",
    "battery_r": "ohm",
    **{name: "1" for name in GAUSSIAN_HEAD_NAMES if name.startswith("use_")},  # tau / tau_avail
    "grip_margin": "1",
    "torque_headroom": "1",
    **dict.fromkeys(PROBABILITY_HEAD_NAMES, "1"),
}


def _column_names() -> tuple[str, ...]:
    columns: list[str] = []
    for name in AMOUNT_HEAD_NAMES:
        columns += [f"{name}.mu", f"{name}.sigma"]
    for name in TWO_PART_HEAD_NAMES:
        columns += [f"{name}.p", f"{name}.mu", f"{name}.sigma"]
    columns += [f"{name}.p" for name in PROBABILITY_HEAD_NAMES]
    return tuple(columns)


BELIEF_COLUMN_NAMES = _column_names()
S2_BELIEF_SIZE = len(BELIEF_COLUMN_NAMES)  # 113 = 32 x 2 + 12 x 3 + 13
BELIEF_COLUMN_BY_NAME = {name: index for index, name in enumerate(BELIEF_COLUMN_NAMES)}


def belief_column(head_name: str, part: str) -> int:
    """Return the column of ``part`` ("mu", "sigma" or "p") of a head in the belief vector."""
    key = f"{head_name}.{part}"
    if key not in BELIEF_COLUMN_BY_NAME:
        raise KeyError(f"{key} is not a column of the S2 belief vector")
    return BELIEF_COLUMN_BY_NAME[key]


def column_unit(column_name: str) -> str:
    """Return the unit of a belief column ("1" for probabilities)."""
    head_name, part = column_name.rsplit(".", 1)
    return "1" if part == "p" else HEAD_UNITS[head_name]


def check_two_part_heads(spike_head_names: list[str] | tuple[str, ...]) -> None:
    """Raise unless an S2 checkpoint's spike heads are exactly the belief's two-part heads."""
    if set(spike_head_names) != set(TWO_PART_HEAD_NAMES):
        missing = sorted(set(TWO_PART_HEAD_NAMES) - set(spike_head_names))
        extra = sorted(set(spike_head_names) - set(TWO_PART_HEAD_NAMES))
        raise ValueError(
            f"S2 spike heads differ from the belief layout: missing {missing}, extra {extra}"
        )

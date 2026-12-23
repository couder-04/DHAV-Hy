"""Head groups the design session gave the screen_812102 heads (head_gains.csv ``group``).

Copied from the design's screen table script (s2screen/make_csv.py); they
describe how each head's label behaves in that screen, so they are a label
set for that screen's report, not a rule for other jobs.
"""

FAST_HEADS = (
    ["vx", "vy", "vz", "height", "vx_com", "vy_com"]
    + [f"slip_{wheel}" for wheel in ("FL", "FR", "RL", "RR")]
    + [f"contact_{wheel}" for wheel in ("FL", "FR", "RL", "RR")]
    + [f"slip_flag_{wheel}" for wheel in ("FL", "FR", "RL", "RR")]
    + ["sinkage", "bus_sag", "saturated"]
)
CONSTANT_HEADS = [
    "grip",
    "slope",
    "side_slope",
    "rolling",
    "resistance",
    "motor",
    "cmd_delay_ms",
    "obs_delay_ms",
]
PILED_HEADS = ["payload", "stickiness", "payload_z"]
NO_SIGNAL_HEADS = ["air_drag", "battery_r", "push_recent", "drop_recent"]

SCREEN_812102_HEAD_GROUPS: dict[str, str] = {
    **{head: "fast" for head in FAST_HEADS},
    **{head: "constant" for head in CONSTANT_HEADS},
    **{head: "piled" for head in PILED_HEADS},
    **{head: "no signal" for head in NO_SIGNAL_HEADS},
    "tick_s": "broken",
    "*": "effort",
}

HEAD_GROUP_SETS = {"screen_812102": SCREEN_812102_HEAD_GROUPS}

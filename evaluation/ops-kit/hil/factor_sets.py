"""Named Part B factor batches (5 × 10). CLI tokens for hil_factors.resolve.

Every set is inside physical_limits.py (tests/test_physical_limits.py checks all 50): modelled delay at most
30 ms with the motor-frame wait counted, lost frames at most 3 %, push at most 250 N x 0.1 s, payload at most 10 kg within +-7 cm, motor strength x
voltage not below 0.72. Batch 5 sits ON those limits (the `edge_*` sets); nothing sits past them. There is no
ideal set: set 01 is the nominal robot with its normal modelled latency, without payload and push.

Every set, like every run, reaches the motor no sooner than 20 ms after the command is sent
(physical_limits.COMMAND_TO_MOTOR_MS): an `act_lag_ms` below 17.5 - can_write_ms runs at that value instead.
"""
from __future__ import annotations

from factor_registry import batch_wheel_pin


def _wheel(set_num: int) -> list[str]:
    w = batch_wheel_pin(set_num)
    return [] if w is None else [f"wheel_max_speed={w:g}"]


def _join(*parts: str, set_num: int) -> list[str]:
    toks = [p for p in parts if p]
    toks.extend(_wheel(set_num))
    return toks


# Each entry: (set_id, name, with_tokens, without_tokens, realism)
FactorSet = tuple[int, str, list[str], list[str], str]

BATCHES: dict[int, list[FactorSet]] = {
    1: [
        (1, "nominal_clean", [], ["payload", "push"], "off"),
        (2, "nominal_lpf", ["action_filter=0.1"], [], "off"),
        (3, "sense_whisper", ["gyro_noise=0.01", "gyro_bias=0.002"], [], "off"),
        (4, "sense_light", ["gyro_noise=0.02", "encoder_offset=0.002"], [], "off"),
        (5, "delay_tiny", ["can_write_ms=1", "act_lag_ms=2", "obs_delay_ms=2"], [], "off"),
        (6, "delay_small", ["can_write_ms=2", "act_lag_ms=4", "obs_delay_ms=3"], [], "off"),
        (7, "motor_nom", ["motor_strength_global=1.0", "kp_scale=1.0"], [], "off"),
        (8, "motor_slight", ["motor_strength_global=0.95", "kp_scale=0.95"], [], "off"),
        (9, "friction_light", ["joint_friction=0.1", "wheel_friction=0.02"], [], "off"),
        (10, "batch1_mix", ["can_write_ms=2", "act_lag_ms=3", "gyro_noise=0.015", "action_filter=0.15"], [], "off"),
    ],
    2: [
        (11, "hw_delay_base", ["can_write_ms=2", "act_lag_ms=6", "obs_delay_ms=4"], [], "off"),
        (12, "hw_delay_jit", ["can_write_ms=2", "act_lag_ms=6", "act_jitter_ms=1", "obs_delay_ms=4"], [], "off"),
        (13, "hw_backlash", ["can_write_ms=2", "act_lag_ms=6", "backlash", "joint_compliance"], [], "off"),
        (14, "hw_motor_085", ["motor_strength_global=0.85", "kp_scale=0.9", "act_lag_ms=6"], [], "off"),
        (15, "hw_friction", ["joint_friction=0.3", "wheel_friction=0.05", "act_lag_ms=6"], [], "off"),
        (16, "hw_sense", ["gyro_noise=0.04", "gyro_bias=0.008", "encoder_offset=0.005", "obs_delay_ms=4"], [], "off"),
        (17, "hw_drop", ["frame_drop=0.02", "action_filter=0.2", "act_lag_ms=6"], [], "off"),
        (18, "hw_payload_light", ["payload=4/0/0/14", "act_lag_ms=6", "can_write_ms=2"], [], "off"),
        (19, "hw_payload_side", ["payload=5/3/0/14", "act_lag_ms=6", "gyro_bias=0.005"], [], "off"),
        (20, "batch2_mix", ["can_write_ms=2", "act_lag_ms=8", "obs_delay_ms=4", "backlash", "motor_strength_global=0.9", "gyro_noise=0.03", "payload=5/0/0/14", "load_sim"], [], "off"),
    ],
    3: [
        (21, "eval_plain", _join("load_sim", set_num=21), [], "eval"),
        (22, "eval_no_radio", _join("load_sim", set_num=22), ["rc_link"], "eval"),
        (23, "eval_lag15", _join("act_lag_ms=15", "load_sim", set_num=23), [], "eval"),
        (24, "eval_obs8", _join("obs_delay_ms=8", "act_lag_ms=10", "load_sim", set_num=24), [], "eval"),
        (25, "eval_payload10", _join("payload=10/0/0/14", "load_sim", set_num=25), [], "eval"),
        (26, "eval_payload_com", _join("payload=8/4/-3/14", "load_sim", set_num=26), [], "eval"),
        (27, "eval_push250", _join("push=250/0.1", "load_sim", set_num=27), [], "eval"),
        (28, "eval_motor_drag", _join("motor_strength_global=0.85", "air_drag", "cable_drag", "load_sim", set_num=28), [], "eval"),
        (29, "eval_sense_mid", _join("gyro_noise=0.06", "gyro_bias=0.012", "frame_drop=0.03", "load_sim", set_num=29), [], "eval"),
        (30, "batch3_mix", _join("act_lag_ms=12", "obs_delay_ms=5", "payload=8/2/0/14", "push=200/0.1", "backlash", "motor_strength_global=0.85", "load_sim", set_num=30), [], "eval"),
    ],
    4: [
        (31, "harsh_delay", _join("act_lag_ms=17", "act_jitter_ms=3", "obs_delay_ms=7", "can_write_ms=3", "load_sim", set_num=31), [], "eval"),
        (32, "harsh_motor", _join("motor_strength_global=0.80", "kp_scale=0.80", "supply_voltage=0.90", "load_sim", set_num=32), [], "eval"),
        (33, "harsh_friction", _join("joint_friction=0.45", "wheel_friction=0.12", "backlash=0.008", "load_sim", set_num=33), [], "eval"),
        (34, "harsh_payload", _join("payload=10/5/5/14", "motor_strength_global=0.85", "load_sim", set_num=34), [], "eval"),
        (35, "harsh_push250", _join("push=250/0.1", "payload=6/0/0/14", "load_sim", set_num=35), [], "eval"),
        (36, "harsh_sense", _join("gyro_noise=0.08", "gyro_bias=0.018", "encoder_offset=0.015", "frame_drop=0.03", "load_sim", set_num=36), [], "eval"),
        (37, "harsh_cable", _join("cable_drag=5", "cable_tug=3", "air_drag=0.8", "load_sim", set_num=37), [], "eval"),
        (38, "harsh_lpf_drop", _join("action_filter=0.35", "frame_drop=0.03", "act_lag_ms=14", "load_sim", set_num=38), [], "eval"),
        (39, "harsh_ramp10", _join("ramp_deg=10", "payload=7/0/0/14", "act_lag_ms=12", "load_sim", set_num=39), [], "eval"),
        (40, "batch4_mix", _join("act_lag_ms=16", "obs_delay_ms=6", "motor_strength_global=0.80", "kp_scale=0.80", "payload=10/3/0/14", "push=250/0.1", "gyro_noise=0.07", "backlash=0.008", "load_sim", set_num=40), [], "eval"),
    ],
    5: [
        # the edge of what the robot can meet: every value ON a physical limit, none past it
        (41, "edge_delay_max", _join("act_lag_ms=15", "act_jitter_ms=4", "obs_delay_ms=8", "can_write_ms=4", "load_sim", set_num=41), [], "eval"),
        (42, "edge_motor_floor", _join("motor_strength_global=0.80", "kp_scale=0.80", "supply_voltage=0.90", "load_sim", set_num=42), [], "eval"),
        (43, "edge_friction_max", _join("joint_friction=0.45", "wheel_friction=0.12", "backlash=0.008", "joint_compliance=0.0008", "load_sim", set_num=43), [], "eval"),
        (44, "edge_payload", _join("payload=10/7/-7/14", "motor_strength_global=0.80", "load_sim", set_num=44), [], "eval"),
        (45, "edge_push", _join("push=250/0.1", "payload=10/0/0/14", "motor_strength_global=0.85", "load_sim", set_num=45), [], "eval"),
        (46, "edge_sense_max", _join("gyro_noise=0.1", "gyro_bias=0.02", "encoder_offset=0.02", "frame_drop=0.03", "obs_delay_ms=8", "load_sim", set_num=46), [], "eval"),
        (47, "edge_tether", _join("cable_drag=6", "cable_tug=4", "air_drag=1.0", "act_lag_ms=15", "load_sim", set_num=47), [], "eval"),
        (48, "edge_ramp25", _join("ramp_deg=25", "payload=5/0/0/14", "motor_strength_global=0.85", "act_lag_ms=15", "load_sim", set_num=48), [], "eval"),
        (49, "edge_all_plant", _join("motor_strength_global=0.80", "joint_friction=0.45", "backlash=0.01", "payload=10/5/0/14", "push=250/0.1", "load_sim", set_num=49), [], "eval"),
        (50, "batch5_edge_all", _join(
            "act_lag_ms=15", "obs_delay_ms=8", "can_write_ms=4", "act_jitter_ms=4",
            "motor_strength_global=0.80", "kp_scale=0.80", "supply_voltage=0.90",
            "payload=10/7/7/14", "push=250/0.1", "gyro_noise=0.1", "gyro_bias=0.02",
            "frame_drop=0.03", "action_filter=0.4", "backlash=0.008", "cable_drag=6", "load_sim",
            set_num=50,
        ), [], "eval"),
    ],
}


STAGE_BATCH = {
    "stage1_smoke": 1,
    "stage2_core": 2,
    "stage3_command": 3,
    "stage4_plant": 4,
    "stage5_tracks": 4,
    "stage6_gate6": 5,
    "stage7_organiser": 5,
}


def get_set(set_id: int) -> FactorSet:
    for sets in BATCHES.values():
        for row in sets:
            if row[0] == set_id:
                return row
    raise KeyError(f"unknown factor set {set_id}")


def batch_sets(batch: int) -> list[FactorSet]:
    if batch not in BATCHES:
        raise KeyError(f"unknown batch {batch}")
    return list(BATCHES[batch])


def all_sets() -> list[FactorSet]:
    out: list[FactorSet] = []
    for b in sorted(BATCHES):
        out.extend(BATCHES[b])
    return out

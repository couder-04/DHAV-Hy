#!/usr/bin/env python3
"""V4 supervisor: a four-state gait supervisor around the existing five networks.

Replaces the 13-stage V3 router (build_v3_composite.py). Same networks, same I/O contract
((1, 360) -> (1, 16), 50 Hz, auto-reset on zero last_action). No retraining needed to build it.

States
    ROLL   low expert   (roll_net)    wheels on the ground: 0 .. v_roll_max, reverse, strafe, spin, standstill
    MID    mid expert   (mid_net)     gallop  v_up_mid .. mid_cap
    HIGH   high expert  (high_net)    sprint  v_up_high .. 11
    CLIMB  stair expert (stair_net)   stairs, kerbs, steep slopes; entered only from ROLL below climb_v_max

Rules (each one replaces a named V3 stage; see docs in diag/REAUDIT_AND_PLAN.md)
  1. Speed source: wheel odometry in ROLL / CLIMB, the learned estimator (vest_net) only in MID / HIGH.
  2. Gears change on MEASURED speed, never on the command alone:
        HIGH -> MID  when the sprint expert has braked itself below vh_hand_mid
        MID  -> ROLL when the gallop expert has braked itself below v_hand_roll and the body is quiet
  3. Bumpless hand-off: the command given to the incoming expert starts at the measured speed and is
     slewed from there (a_dn_roll <= pitch-over limit). The outgoing expert keeps its own last command
     during the cross-fade.
  4. One command slew, in one place. No launch pulse, no guard caps, no heavy caps.
  5. No stage edits leg actions. The only output-side modules are
        - the parking brake: per-wheel position hold at standstill (flat or slope), wheels only
        - the sagittal self-collision barrier (unchanged from V3, optional)
  6. CLIMB is never entered at speed; slope is a slow estimate, not a 0.4 s EMA of raw pitch.
  7. Every expert reads its own action history while it runs and the applied action while it does not;
     the sprint TCN ring is fed every tick so it never holds stale frames.

Build:
    python build_v4_supervisor.py --src <existing composite final.pt> --out <dir> [--set key=value ...]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
from pathlib import Path

import build_stage2_composite as S2
import build_v3_composite as V3
import torch
import yaml
from torch import Tensor

ROLL, MID, HIGH, CLIMB = 0, 1, 2, 3

# Tunables. Every value here can be overridden at build time with --set key=value.
DEFAULTS = dict(
    # ROLL
    v_roll_max=2.4,  # m/s, command ceiling of the rolling expert (wheel no-load 33-35 rad/s -> 2.8-3.0 m/s)
    hh_fast_max=2.0,  # rad/s, heading-hold yaw-rate command cap at >= 2.6 m/s (2.0 = shipped)
    hh_rec_ticks=0.0,  # push-aware heading hold: ticks with NO heading correction after a push (0 = off)
    hh_rec_rate=2.0,  # rad/s, |bias-corrected yaw rate| that marks a push at >= 2.6 m/s
    hh_rec_ramp=50.0,  # ticks to ramp the correction cap back from 0 to hh_fast_max after the pause
    yk_kp=5.0,  # heading-hold proportional gain (rad/s per rad)
    yk_ki=2.0,  # heading-hold integral gain (rad/s per rad*s)
    rc_guard=0.0,  # 1 = enable smooth causal rear-calf soft-stop guard (0 = off)
    rc_soft_q=-0.98,  # rad, rear-calf soft-stop onset angle
    rc_hard_q=-0.90,  # rad, rear-calf hard target ceiling (below -0.86 rad end-stop)
    rc_kv=0.02,  # s, velocity lookahead for rear-calf soft-stop guard
    v_rev_max=1.5,  # m/s, reverse command ceiling
    a_up=0.12,  # m/s per tick, command slew away from zero (6 m/s^2)
    a_dn_roll=0.08,  # m/s per tick, command slew toward zero in ROLL / CLIMB (4 m/s^2 < pitch-over ~5.5)
    a_dn_gallop=0.12,  # m/s per tick, command slew toward zero in MID / HIGH (what the experts trained on)
    aw_margin=0.3,  # m/s, braking ramps start no higher than measured speed + this (-1 = off)
    dn_lead=2.0,  # m/s, MID braking: command stays within this of measured speed (-1 = off)
    slope_cap=0.14,  # rad, above this |slope| the ROLL command is capped at slope_v
    slope_v=1.3,  # m/s
    slope_steep=0.30,  # rad, CLIMB only: above this |slope| cap command at slope_steep_v (fixes 25deg pitch)
    slope_steep_v=0.6,  # m/s
    # MID
    v_up_mid=2.8,  # m/s commanded, request gallop
    v_dn_mid=2.3,  # m/s commanded, release gallop
    v_mid_entry=1.8,  # m/s wheel odometry needed before ROLL -> MID (0 = hand over on the command alone)
    v_hand_roll=2.4,  # m/s filtered estimator speed below which MID hands to ROLL (3 ticks)
    hand_quiet=5.0,  # ticks of quiet attitude needed for MID -> ROLL
    hand_timeout=200.0,  # ticks, MID -> ROLL fallback
    mid_cap=7.5,  # m/s, top command of the mid expert
    slope_gallop=0.14,  # rad, gallop permitted below this |slope|
    slope_gallop_dn=-1.0,  # rad, separate permit limit when the ground falls away ahead (-1 = use slope_gallop)
    slope_gallop_run=0.30,  # rad, |pitch low-pass| that revokes the permit once already galloping
    stall_v=3.2,  # m/s, gait-health check: MID is "stalled" below this measured speed ...
    stall_gap=2.0,  # m/s, ... while the command is at least this far above it ...
    stall_ticks=100.0,  # ticks, ... for this long (0 = check off). Then ROLL takes over until the command drops.
    launch_k=0.0,  # action rad per rad of nose-up/down pitch: MID-only pitch levelling (0 = off)
    launch_db=0.05,  # rad, dead band of the levelling term
    launch_max=0.6,  # action units, clamp of the levelling term
    launch_v=4.0,  # m/s, levelling fades out over the last 1 m/s below this speed and then stays off
    permit_heavy=1.0,  # 1 = gallop allowed with a detected payload, 0 = not
    pl_thr=0.21,  # rad, standstill calf sag that counts as a heavy payload
    pl_r_thr=0.0,  # ULTRA H13: rad, calf sag while ROLLING (quiet body) that counts as heavy (0 = off).
    # Measured (organiser engine, p50): no payload 0.231-0.238, 7 kg 0.318-0.329, 10 kg 0.354-0.369
    slow_lock=0.0,  # ULTRA H13: ticks HIGH stays locked out after a vh_exit_high hand-down (0 = off)
    xf_abort_r=0.0,  # ULTRA H13: reverse a MID->HIGH crossfade when ripple r_inst exceeds this mid-blend (0 = off).
    # Calibrated on 39 switches: normal <= 0.95 (flat cmd-11 medium world 0.95), push-hit 1.56-2.13
    xf_abort_lock=100.0,  # ULTRA H13: ticks HIGH stays locked out after such an abort
    use_high2=0.0,  # ULTRA H13: 1 = when a payload is detected, HIGH runs high_net2 (payload-trained sprint expert)
    high_cap_heavy=0.0,  # ULTRA H13: m/s cap on the HIGH command while a payload is detected (0 = off)
    roll_pb_on=0.0,  # ULTRA H14: ROLL braking fades out as nose-down gravity g_x rises from this (0 = off) ...
    roll_pb_full=0.25,
    esc_gain=0.0,
    esc_rate=2.5,
    hip_cap=0.0,
    down_gx_on=0.0,
    down_gx_alpha=0.08,
    sc_cbf_tau=0.0,
    sc_cbf_gate=0.0,
    sc_crit_cap=0.0,
    rc_damp=0.0,
    rc_damp_high=0.0,
    tau_frac=0.0,
    tau_dwell_ticks=0.0,
    sc_raw_dq=0.0,
    rc_fold_lim=0.0,
    tau_p50_dwell=0.0,
    sc_hi38=0.0,
    cmd_vx_cap=0.0,  # ULTRA H14: ... to this (no braking above it; the expert keeps rolling under the body)
    # HIGH
    v_up_high=7.5,  # m/s commanded
    v_dn_high=6.5,  # m/s commanded
    vh_up_high=4.6,  # m/s estimator speed needed before MID -> HIGH
    vh_hand_mid=6.3,  # m/s filtered estimator speed below which HIGH hands to MID (3 ticks)
    vh_exit_high=0.0,  # ULTRA H13: m/s filtered speed below which HIGH hands to MID even under a sprint command
    # (0 = off = #149 behaviour, where HIGH only leaves when the COMMAND drops below v_dn_high)
    high_floor=5.5,  # m/s, lowest command the sprint expert ever sees (its trained minimum)
    high_timeout=5.0,  # ticks, HIGH -> MID fallback
    high_timeout_fast=30.0,  # ticks, HIGH -> MID fallback when cmd_vx >= 6.0 (sprint protection)
    mh_tilt_max=0.22,  # rad/g, max |gx_c| or |gy_c| (~12.5 deg) to permit MID <-> HIGH transition
    pt_tilt=0.0,  # rad/g, posture-aware cmd_vx throttle onset (0.25 = ~14.5 deg; 0 = off)
    pt_gain=2.0,  # throttle slope above pt_tilt
    pt_min=0.35,  # minimum cmd_vx scale
    pt_vmin=3.5,  # m/s, only throttle forward cmd_vx above this
    r_on=0.95,  # ripple metric trip (filtered)
    r_emerg=1.60,  # ripple metric trip (instant)
    trip_hold=45.0,  # ticks without sprint permit after a trip
    dwell_min=25.0,  # ticks in a state before the next up-shift
    # CLIMB
    climb_v_max=1.0,  # m/s wheel odometry, CLIMB entry only below this
    slope_climb=0.21,  # rad, sustained |slope| that sends ROLL to CLIMB
    climb_d_fr=0.07,  # m, front-rear wheel height difference that marks a step
    # output-side modules
    use_hold=1.0,  # parking brake
    hold_v=0.2,  # m/s wheel odometry below which the parking brake may engage
    hold_ticks=1.0,  # consecutive ticks below hold_v before it engages (1 = on the first tick)
    hold_in_climb=0.0,  # 1 = parking brake also while the stair expert stands
    use_sc=1.0,  # self-collision barrier
    permit_heavy_high=1.0,  # 0 = heavy payload stays in MID (never enters payload-untrained HIGH)
    sc_d_hi=0.205,  # m, ipsilateral wheel-center clearance activation
    sc_d_lo=0.188,  # m, high-gain clearance threshold
    sc_k_lo=4.0,  # high-gain push slope
    sc_k_hi=0.8,  # early push slope
    sc_cap=2.5,  # max thigh action push (action units)
    blend_mode=0.0,  # 0=cubic smoothstep, 1=normalized softmax/sigmoid(beta), 2=C2 quintic smootherstep
    blend_beta=6.0,  # inverse temperature for softmax/sigmoid blend
    xf_roll_mid=10.0,  # ticks, ROLL <-> MID cross-fade
    xf_mid_high=20.0,  # ticks, MID <-> HIGH cross-fade
    xf_climb=10.0,  # ticks, ROLL <-> CLIMB cross-fade
)


class V4SupervisorPolicy(V3.V3LowComboPolicy):
    """Four-state supervisor (ROLL / MID / HIGH / CLIMB) in scalar-float TorchScript."""

    def __init__(
        self,
        roll_net: torch.nn.Module,
        mid_net: torch.nn.Module,
        high_net: torch.nn.Module,
        stair_net: torch.nn.Module,
        vest_net: torch.nn.Module,
        stair_g: Tensor,
        stair_r: Tensor,
        stair_leg: Tensor,
        *,
        low_wz_gain: float = 1.35,
        low_spin_v_thresh: float = 0.1,
        high_net2: torch.nn.Module | None = None,
    ) -> None:
        super().__init__(
            roll_net=roll_net,
            mid_net=mid_net,
            high_net=high_net,
            stair_net=stair_net,
            vest_net=vest_net,
            stair_g=stair_g,
            stair_r=stair_r,
            stair_leg=stair_leg,
            low_wz_gain=low_wz_gain,
            low_spin_v_thresh=low_spin_v_thresh,
        )
        # ULTRA H13: second sprint expert (payload-trained). Same architecture and input ring as high_net; only one runs.
        self.high_net2 = high_net2 if high_net2 is not None else copy.deepcopy(high_net)
        d = DEFAULTS
        self.v_roll_max: float = float(d["v_roll_max"])
        self.hh_fast_max: float = float(d["hh_fast_max"])
        self.hh_rec_ticks: float = float(d["hh_rec_ticks"])
        self.hh_rec_rate: float = float(d["hh_rec_rate"])
        self.hh_rec_ramp: float = float(d["hh_rec_ramp"])
        self.yk_kp: float = float(d["yk_kp"])
        self.yk_ki: float = float(d["yk_ki"])
        self.rc_guard: float = float(d["rc_guard"])
        self.rc_soft_q: float = float(d["rc_soft_q"])
        self.rc_hard_q: float = float(d["rc_hard_q"])
        self.rc_kv: float = float(d["rc_kv"])
        self.v_rev_max: float = float(d["v_rev_max"])
        self.a_up: float = float(d["a_up"])
        self.a_dn_roll: float = float(d["a_dn_roll"])
        self.a_dn_gallop: float = float(d["a_dn_gallop"])
        self.aw_margin: float = float(d["aw_margin"])
        self.dn_lead: float = float(d["dn_lead"])
        self.slope_cap: float = float(d["slope_cap"])
        self.slope_v: float = float(d["slope_v"])
        self.slope_steep: float = float(d["slope_steep"])
        self.slope_steep_v: float = float(d["slope_steep_v"])
        self.v_up_mid: float = float(d["v_up_mid"])
        self.v_dn_mid: float = float(d["v_dn_mid"])
        self.v_mid_entry: float = float(d["v_mid_entry"])
        self.v_hand_roll: float = float(d["v_hand_roll"])
        self.hand_quiet: float = float(d["hand_quiet"])
        self.hand_timeout: float = float(d["hand_timeout"])
        self.mid_cap: float = float(d["mid_cap"])
        self.slope_gallop: float = float(d["slope_gallop"])
        self.slope_gallop_dn: float = float(d["slope_gallop_dn"])
        self.slope_gallop_run: float = float(d["slope_gallop_run"])
        self.stall_v: float = float(d["stall_v"])
        self.stall_gap: float = float(d["stall_gap"])
        self.stall_ticks: float = float(d["stall_ticks"])
        self.launch_k: float = float(d["launch_k"])
        self.launch_db: float = float(d["launch_db"])
        self.launch_max: float = float(d["launch_max"])
        self.launch_v: float = float(d["launch_v"])
        self.permit_heavy: float = float(d["permit_heavy"])
        self.pl_thr: float = float(d["pl_thr"])
        self.pl_r_thr: float = float(d["pl_r_thr"])
        self.slow_lock: float = float(d["slow_lock"])
        self.xf_abort_r: float = float(d["xf_abort_r"])
        self.xf_abort_lock: float = float(d["xf_abort_lock"])
        self.use_high2: float = float(d["use_high2"])
        self.high_cap_heavy: float = float(d["high_cap_heavy"])
        self.roll_pb_on: float = float(d["roll_pb_on"])
        self.roll_pb_full: float = float(d["roll_pb_full"])
        self.esc_gain: float = float(d["esc_gain"])
        self.esc_rate: float = float(d["esc_rate"])
        self.hip_cap: float = float(d["hip_cap"])
        self.down_gx_on: float = float(d["down_gx_on"])
        self.down_gx_alpha: float = float(d["down_gx_alpha"])
        self.sc_cbf_tau: float = float(d["sc_cbf_tau"])
        self.sc_cbf_gate: float = float(d["sc_cbf_gate"])
        self.sc_crit_cap: float = float(d["sc_crit_cap"])
        self.rc_damp: float = float(d["rc_damp"])
        self.rc_damp_high: float = float(d["rc_damp_high"])
        self.tau_frac: float = float(d["tau_frac"])
        self.tau_dwell_ticks: float = float(d["tau_dwell_ticks"])
        self.sc_raw_dq: float = float(d["sc_raw_dq"])
        self.rc_fold_lim: float = float(d["rc_fold_lim"])
        self.tau_p50_dwell: float = float(d["tau_p50_dwell"])
        self.sc_hi38: float = float(d["sc_hi38"])
        self.cmd_vx_cap: float = float(d["cmd_vx_cap"])
        self.v_up_high: float = float(d["v_up_high"])
        self.v_dn_high: float = float(d["v_dn_high"])
        self.vh_up_high: float = float(d["vh_up_high"])
        self.vh_hand_mid: float = float(d["vh_hand_mid"])
        self.high_floor: float = float(d["high_floor"])
        self.high_timeout: float = float(d["high_timeout"])
        self.vh_exit_high: float = float(d["vh_exit_high"])
        self.high_timeout_fast: float = float(d["high_timeout_fast"])
        self.mh_tilt_max: float = float(d["mh_tilt_max"])
        self.pt_tilt: float = float(d["pt_tilt"])
        self.pt_gain: float = float(d["pt_gain"])
        self.pt_min: float = float(d["pt_min"])
        self.pt_vmin: float = float(d["pt_vmin"])
        self.r_on: float = float(d["r_on"])
        self.r_emerg: float = float(d["r_emerg"])
        self.trip_hold: float = float(d["trip_hold"])
        self.dwell_min: float = float(d["dwell_min"])
        self.climb_v_max: float = float(d["climb_v_max"])
        self.slope_climb: float = float(d["slope_climb"])
        self.climb_d_fr: float = float(d["climb_d_fr"])
        self.use_hold: float = float(d["use_hold"])
        self.hold_v: float = float(d["hold_v"])
        self.hold_ticks: float = float(d["hold_ticks"])
        self.hold_in_climb: float = float(d["hold_in_climb"])
        self.use_sc: float = float(d["use_sc"])
        self.permit_heavy_high: float = float(d["permit_heavy_high"])
        self.sc_d_hi: float = float(d["sc_d_hi"])
        self.sc_d_lo: float = float(d["sc_d_lo"])
        self.sc_k_lo: float = float(d["sc_k_lo"])
        self.sc_k_hi: float = float(d["sc_k_hi"])
        self.sc_cap: float = float(d["sc_cap"])
        self.blend_mode: float = float(d["blend_mode"])
        self.blend_beta: float = float(d["blend_beta"])
        self.xf_roll_mid: float = float(d["xf_roll_mid"])
        self.xf_mid_high: float = float(d["xf_mid_high"])
        self.xf_climb: float = float(d["xf_climb"])

        # per-expert rings: 0 roll, 1 mid, 2 high, 3 stair. Double-buffered, 6 frames.
        self.register_buffer(
            "xh", torch.zeros(4, 12, 16, dtype=torch.float32)
        )  # action history
        self.register_buffer(
            "xc", torch.zeros(4, 12, 3, dtype=torch.float32)
        )  # command history
        self.register_buffer("x_e", torch.zeros(1, 360, dtype=torch.float32))
        self.register_buffer(
            "a_e", torch.zeros(4, 16, dtype=torch.float32)
        )  # this tick's expert outputs
        self.register_buffer("hold_drift", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("hold_integ", torch.zeros(4, dtype=torch.float32))

        self.mode: int = 0
        self.prev: int = 0
        self.xf_w: float = 1.0
        self.xf_step: float = 0.1
        self.dwell: float = 0.0
        self.c_ref: float = 0.0
        self.c_out: float = 0.0
        self.v_w: float = 0.0
        self.v_hat: float = 0.0
        self.vh_f: float = 0.0
        self.hand_cnt: float = 0.0
        self.stall_cnt: float = 0.0
        self.slope_entry: float = 0.0
        self.launch_on: bool = False
        self.gallop_lock: bool = False
        self.slope_lp: float = 0.0
        self.sup_primed: bool = False
        self.q_cnt: float = 0.0
        self.up_mid_cnt: float = 0.0
        self.up_high_cnt: float = 0.0
        self.smooth_cnt: float = 0.0
        self.trip_cnt: float = 0.0
        self.brake_t: float = 0.0
        self.cl_up: float = 0.0
        self.cl_blk: float = 0.0
        self.cl_steep: float = 0.0
        self.cl_flat: float = 0.0
        self.cl_t: float = 0.0
        self.pl_still: float = 0.0
        self.pl_e: float = 0.0
        self.pl_n: float = 0.0
        self.pl_r: float = 0.0
        self.pl_rn: float = 0.0
        self.heavy: bool = False
        self.hold_on: bool = False
        self.hold_idle: float = 0.0
        self.hold_w: float = 0.0
        self.hold_cnt: float = 0.0
        self.ran_prev: list[bool] = [False, False, False, False]
        self.p_x: int = 0
        self.down_gx_ema: float = 0.0
        self.sc_prev_d: list[float] = [0.30, 0.30]
        self.sat_cnt: list[float] = [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
        self.hh_rec_cnt: float = 0.0
        self.hh_ramp_cnt: float = 0.0
        self.hh_rate: float = 0.0
        self.hh_rec_n: float = 0.0

    # ------------------------------------------------------------------ state
    def _reset_v4(self) -> None:
        self.mode = 0
        self.prev = 0
        self.xf_w = 1.0
        self.xf_step = 0.1
        self.dwell = 0.0
        self.c_ref = 0.0
        self.c_out = 0.0
        self.v_w = 0.0
        self.v_hat = 0.0
        self.vh_f = 0.0
        self.hand_cnt = 0.0
        self.stall_cnt = 0.0
        self.gallop_lock = False
        self.slope_entry = 0.0
        self.launch_on = False
        self.slope_lp = 0.0
        self.sup_primed = False
        self.q_cnt = 0.0
        self.up_mid_cnt = 0.0
        self.up_high_cnt = 0.0
        self.smooth_cnt = 0.0
        self.trip_cnt = 0.0
        self.brake_t = 0.0
        self.cl_up = 0.0
        self.cl_blk = 0.0
        self.cl_steep = 0.0
        self.cl_flat = 0.0
        self.cl_t = 0.0
        self.pl_still = 0.0
        self.pl_e = 0.0
        self.pl_n = 0.0
        self.pl_r = 0.0
        self.pl_rn = 0.0
        self.heavy = False
        self.hold_on = False
        self.hold_idle = 0.0
        self.hold_w = 0.0
        self.hold_cnt = 0.0
        for i in range(4):
            self.ran_prev[i] = False
        self.p_x = 0
        self.down_gx_ema = 0.0
        d0_sc = 0.447 if self.sc_raw_dq > 0.5 else 0.30
        self.sc_prev_d[0] = d0_sc
        self.sc_prev_d[1] = d0_sc
        for i_sc in range(16):
            self.sat_cnt[i_sc] = 0.0
        self.hh_rec_cnt = 0.0
        self.hh_ramp_cnt = 0.0
        self.hh_rate = 0.0
        self.hh_rec_n = 0.0
        self.xh.zero_()
        self.xc.zero_()
        self.a_e.zero_()
        self.hold_drift.zero_()
        self.hold_integ.zero_()
        self.tcn_valid = False

    @torch.jit.export
    def reset(self) -> None:
        self._reset_local()
        self._reset_v3_extras()
        self._reset_v4()
        self.is_reset = True

    def _start_xf(self, new_mode: int, ticks: float) -> None:
        self.prev = self.mode
        self.mode = new_mode
        self.xf_w = 0.0
        self.xf_step = 1.0 / max(1.0, ticks)
        self.c_out = self.c_ref
        self.dwell = 0.0
        self.brake_t = 0.0

    # ------------------------------------------------------------- kinematics
    def _fk(
        self, c60: list[float], gx: float, gy: float, gz: float
    ) -> tuple[float, float, float]:
        """Wheel odometry (m/s, the two lowest wheels) and wheel-plane height differences (m)."""
        z = [0.0, 0.0, 0.0, 0.0]
        e = [0.0, 0.0, 0.0, 0.0]
        for leg in range(4):
            b = leg * 4
            qh = c60[9 + b] + self.q0_list[b]
            qt = c60[10 + b] + self.q0_list[b + 1]
            qc = c60[11 + b] + self.q0_list[b + 2]
            dt_q = c60[26 + b] * 20.0
            dc_q = c60[27 + b] * 20.0
            dw_q = c60[28 + b] * 20.0
            a2 = qt + qc
            sa1 = math.sin(qt)
            ca1 = math.cos(qt)
            sa2 = math.sin(a2)
            ca2 = math.cos(a2)
            ch = math.cos(qh)
            sh = math.sin(qh)
            sgn_s = 1.0 if (leg == 0 or leg == 2) else -1.0
            hx = 0.2235 if leg < 2 else -0.2235
            hy = 0.0535 if (leg == 0 or leg == 2) else -0.0535
            yl = sgn_s * 0.1442
            xl = -0.25 * sa1 - 0.2209 * sa2
            zl = -0.25 * ca1 - 0.2209 * ca2
            px = hx + xl
            py = hy + ch * yl - sh * zl
            pz = sh * yl + ch * zl
            z[leg] = -(px * gx + py * gy + pz * gz)
            dpx = -0.25 * ca1 * dt_q - 0.2209 * ca2 * (dt_q + dc_q)
            e[leg] = 0.086 * dw_q - dpx
        if z[1] < z[0]:
            i0, i1 = 1, 0
        else:
            i0, i1 = 0, 1
        if z[2] < z[i0]:
            i0, i1 = 2, i0
        elif z[2] < z[i1]:
            i1 = 2
        if z[3] < z[i0]:
            i0, i1 = 3, i0
        elif z[3] < z[i1]:
            i1 = 3
        v_w = 0.5 * (e[i0] + e[i1])
        d_fr = min(z[0], z[1]) - min(z[2], z[3])
        d_lr = min(z[0], z[2]) - min(z[1], z[3])
        return v_w, d_fr, d_lr

    # --------------------------------------------- IMU calibration + heading hold
    def _imu_heading(
        self,
        c60: list[float],
        vx_base: float,
        vy_base: float,
        wz_base: float,
    ) -> float:
        """Standstill gyro-bias / mount-tilt calibration (rewrites x_work) and straight-line heading hold.

        Unchanged from V3 stage 6 (YawFast). Returns the yaw-rate command to give the experts.
        """
        wx_raw = c60[3] * 4.0
        wy_raw = c60[4] * 4.0
        wz_g_raw = c60[5] * 4.0
        gx_raw = c60[6]
        gy_raw = c60[7]
        gz_raw = c60[8]
        if (
            max(abs(vx_base), max(abs(vy_base), abs(wz_base))) < 0.02
            and max(abs(wx_raw), max(abs(wy_raw), abs(wz_g_raw))) < 0.3
        ):
            dq_m = 0.0
            for leg0 in range(4):
                b0 = 25 + leg0 * 4
                dq_m = dq_m + abs(c60[b0]) + abs(c60[b0 + 1]) + abs(c60[b0 + 2])
            still_yk = (dq_m * 20.0 / 12.0) < 0.35
        else:
            still_yk = False

        if still_yk:
            self.yk_still_steps = self.yk_still_steps + 1.0
            if self.yk_still_steps <= 45.0:
                if self.yk_still_steps > 20.0 and abs(wz_g_raw) < 0.08:
                    self.yk_bias_sum[0] = self.yk_bias_sum[0] + wx_raw
                    self.yk_bias_sum[1] = self.yk_bias_sum[1] + wy_raw
                    self.yk_bias_sum[2] = self.yk_bias_sum[2] + wz_g_raw
                    self.yk_grav_sum[0] = self.yk_grav_sum[0] + gx_raw
                    self.yk_grav_sum[1] = self.yk_grav_sum[1] + gy_raw
                    self.yk_grav_sum[2] = self.yk_grav_sum[2] + gz_raw
                if self.yk_still_steps >= 45.0:
                    if not self.yk_bias_primed:
                        self.yk_gyro_bias[0] = max(
                            -0.06, min(0.06, self.yk_bias_sum[0] / 25.0)
                        )
                        self.yk_gyro_bias[1] = max(
                            -0.06, min(0.06, self.yk_bias_sum[1] / 25.0)
                        )
                        self.yk_gyro_bias[2] = max(
                            -0.06, min(0.06, self.yk_bias_sum[2] / 25.0)
                        )
                        self.yk_bias_primed = True
                    if not self.yk_tilt_primed:
                        gm0 = self.yk_grav_sum[0] / 25.0
                        gm1 = self.yk_grav_sum[1] / 25.0
                        gm2 = self.yk_grav_sum[2] / 25.0
                        gn_ = math.sqrt(gm0 * gm0 + gm1 * gm1 + gm2 * gm2)
                        if gn_ > 1e-6:
                            gux = gm0 / gn_
                            guy = gm1 / gn_
                            guz = gm2 / gn_
                            if math.sqrt(gux * gux + guy * guy) < 0.08:
                                r_ang = max(
                                    -0.08726646259971647,
                                    min(
                                        0.08726646259971647,
                                        math.atan2(
                                            guy, math.sqrt(gux * gux + guz * guz)
                                        ),
                                    ),
                                )
                                p_ang = max(
                                    -0.08726646259971647,
                                    min(0.08726646259971647, math.atan2(-gux, -guz)),
                                )
                                cr = math.cos(-r_ang)
                                sr = math.sin(-r_ang)
                                cp = math.cos(-p_ang)
                                sp_r = math.sin(-p_ang)
                                self.yk_r00 = cp
                                self.yk_r01 = 0.0
                                self.yk_r02 = sp_r
                                self.yk_r10 = sr * sp_r
                                self.yk_r11 = cr
                                self.yk_r12 = -sr * cp
                                self.yk_r20 = -cr * sp_r
                                self.yk_r21 = sr
                                self.yk_r22 = cr * cp
                                self.yk_R_cal[0, 0].fill_(self.yk_r00)
                                self.yk_R_cal[0, 1].fill_(self.yk_r01)
                                self.yk_R_cal[0, 2].fill_(self.yk_r02)
                                self.yk_R_cal[1, 0].fill_(self.yk_r10)
                                self.yk_R_cal[1, 1].fill_(self.yk_r11)
                                self.yk_R_cal[1, 2].fill_(self.yk_r12)
                                self.yk_R_cal[2, 0].fill_(self.yk_r20)
                                self.yk_R_cal[2, 1].fill_(self.yk_r21)
                                self.yk_R_cal[2, 2].fill_(self.yk_r22)
                        self.yk_tilt_primed = True
        else:
            self.yk_still_steps = 0.0
            for i in range(3):
                self.yk_bias_sum[i] = 0.0
                self.yk_grav_sum[i] = 0.0

        if self.yk_bias_primed or self.yk_tilt_primed:
            g6 = self.x_work[0, 18:36].reshape(6, 3) * 4.0
            if self.yk_bias_primed:
                g6[:, 0].sub_(self.yk_gyro_bias[0])
                g6[:, 1].sub_(self.yk_gyro_bias[1])
                g6[:, 2].sub_(self.yk_gyro_bias[2])
            if self.yk_tilt_primed:
                g6 = torch.matmul(g6, self.yk_R_cal.t())
            self.x_work[0, 18:36].copy_((g6 * 0.25).reshape(-1))
        if self.yk_tilt_primed:
            p6 = torch.matmul(self.x_work[0, 36:54].reshape(6, 3), self.yk_R_cal.t())
            self.x_work[0, 36:54].copy_(p6.reshape(-1))

        self.yk_v_ref = self.yk_v_ref + max(-0.06, min(0.1, vx_base - self.yk_v_ref))
        quiet_yk = abs(wz_base) < 0.08
        on_h = quiet_yk and (self.yk_v_ref > 0.5 or abs(vy_base) > 0.15)
        if on_h or (quiet_yk and self.yk_bias_primed):
            w0_c = wx_raw - self.yk_gyro_bias[0]
            w1_c = wy_raw - self.yk_gyro_bias[1]
            w2_c = wz_g_raw - self.yk_gyro_bias[2]
            if self.yk_tilt_primed:
                wy_c = self.yk_r10 * w0_c + self.yk_r11 * w1_c + self.yk_r12 * w2_c
                wz_c = self.yk_r20 * w0_c + self.yk_r21 * w1_c + self.yk_r22 * w2_c
                gy_c = (
                    self.yk_r10 * gx_raw + self.yk_r11 * gy_raw + self.yk_r12 * gz_raw
                )
                gz_c = (
                    self.yk_r20 * gx_raw + self.yk_r21 * gy_raw + self.yk_r22 * gz_raw
                )
            else:
                wy_c, gy_c, wz_c, gz_c = w1_c, gy_raw, w2_c, gz_raw
            rate_yk = -(wy_c * gy_c + wz_c * gz_c) / max(
                0.25, gy_c * gy_c + gz_c * gz_c
            )
            self.hh_rate = rate_yk
            lk = 0.9 if (abs(vx_base) < 0.5 and self.yk_v_ref > 0.5) else 1.0
            self.yk_psi = max(-0.35, min(0.35, self.yk_psi * lk + rate_yk * 0.02))
        else:
            self.yk_psi = 0.0
            self.yk_psi_i = 0.0
            self.hh_rate = 0.0

        if on_h:
            if abs(vx_base) < 0.5 and self.yk_v_ref > 0.5:
                self.yk_psi_i = 0.0
            else:
                self.yk_psi_i = max(-1.0, min(1.0, self.yk_psi_i + self.yk_psi * 0.02))
            fast_h = min(abs(vx_base), self.yk_v_ref) >= 2.6
            eff_max = 0.14 if not fast_h else self.hh_fast_max
            if self.hh_rec_ticks > 0.0:
                if (
                    fast_h
                    and self.hh_rec_cnt <= 0.0
                    and self.hh_ramp_cnt <= 0.0
                    and abs(self.hh_rate) > self.hh_rec_rate
                ):
                    self.hh_rec_cnt = self.hh_rec_ticks
                    self.hh_rec_n = self.hh_rec_n + 1.0
                if self.hh_rec_cnt > 0.0:
                    self.hh_rec_cnt = self.hh_rec_cnt - 1.0
                    self.yk_psi_i = 0.0
                    eff_max = 0.0
                    self.hh_ramp_cnt = self.hh_rec_ramp
                elif self.hh_ramp_cnt > 0.0:
                    self.hh_ramp_cnt = self.hh_ramp_cnt - 1.0
                    eff_max = eff_max * (
                        1.0 - self.hh_ramp_cnt / max(1.0, self.hh_rec_ramp)
                    )
            wz_hold = max(
                -eff_max,
                min(eff_max, -(self.yk_kp * self.yk_psi + self.yk_ki * self.yk_psi_i)),
            )
            if self.esc_gain > 0.0 and abs(self.hh_rate) > self.esc_rate:
                wz_hold = max(-2.0, min(2.0, -self.esc_gain * self.hh_rate))
            self.yk_wz_prev = wz_hold
            return wz_hold
        self.yk_psi_i = 0.0
        self.yk_wz_prev = 0.0
        return wz_base

    # ------------------------------------------------------------------ experts
    def _prep(self, e: int, cx: float, cy: float, cz: float, p: int) -> None:
        """Write this expert's command into its ring and assemble its observation in x_e."""
        if not self.ran_prev[e]:
            for i in range(12):
                self.xc[e, i, 0].fill_(cx)
                self.xc[e, i, 1].fill_(cy)
                self.xc[e, i, 2].fill_(cz)
        else:
            self.xc[e, p, 0].fill_(cx)
            self.xc[e, p, 1].fill_(cy)
            self.xc[e, p, 2].fill_(cz)
            self.xc[e, p + 6, 0].fill_(cx)
            self.xc[e, p + 6, 1].fill_(cy)
            self.xc[e, p + 6, 2].fill_(cz)
        self.x_e.copy_(self.x_work)
        self.x_e[0, 0:18].copy_(self.xc[e, p + 1 : p + 7].reshape(-1))
        self.x_e[0, 246:342].copy_(self.xh[e, p : p + 6].reshape(-1))

    def _reset_roll_state(self) -> None:
        self.roll_net.reset()

    def _roll(self, cx: float, cy: float, cz: float, p: int) -> None:
        self._prep(0, cx, cy, cz, p)
        if not self.ran_prev[0]:
            # Re-entry: reset the rolling composite's internal phase / gate state (as V3 did).
            self._reset_roll_state()
            self.x_e[0, 326:342].zero_()
        if abs(cx) < self.low_spin_v_thresh and abs(cy) < self.low_spin_v_thresh:
            self.x_e[0, 2:18:3].mul_(self.low_wz_gain)
        self.a_e[0].copy_(self.roll_net(self.x_e).reshape(16))

    def _mid(self, cx: float, cy: float, cz: float, p: int) -> None:
        self._prep(1, min(cx, self.mid_cap), cy, cz, p)
        self.a_e[1].copy_(self.mid_net(self.x_e).reshape(16))

    def _tcn_push(self, cx: float, cy: float, cz: float, p: int) -> None:
        """Feed the sprint expert's 25-frame ring every tick, whether or not it runs."""
        curr = torch.index_select(self.x_work[0], 0, self.curr_idx)
        curr[0].fill_(cx)
        curr[1].fill_(cy)
        curr[2].fill_(cz)
        curr[41:57].copy_(
            self.xh[2, p + 5]
        )  # its own last output while it runs, the applied action otherwise
        if not self.tcn_valid:
            self.tcn_ring.copy_(curr.unsqueeze(0).expand(50, 60))
            self.p_tcn = 0
            self.tcn_valid = True
        else:
            pt = self.p_tcn
            self.tcn_ring[pt].copy_(curr)
            self.tcn_ring[pt + 25].copy_(curr)
            self.p_tcn = (pt + 1) % 25

    def _high(self, cx: float, cy: float, cz: float, p: int) -> None:
        self._prep(2, cx, cy, cz, p)
        p0 = self.p_tcn
        ring25 = self.tcn_ring[p0 : p0 + 25].unsqueeze(0)
        if self.use_high2 > 0.5 and self.heavy:
            self.a_e[2].copy_(self.high_net2(self.x_e, ring25).reshape(16))
        else:
            self.a_e[2].copy_(self.high_net(self.x_e, ring25).reshape(16))

    def _stair(self, cx: float, cy: float, cz: float, p: int) -> Tensor:
        """Stair expert + its affine action adapter. a_e[3] keeps the RAW net output (its own history)."""
        self._prep(3, cx, cy, cz, p)
        a = self.stair_net(self.x_e).reshape(-1)
        self.a_e[3].copy_(a)
        dq = self.x_e[0, 230:246] * 20.0
        vt = torch.clamp(a * 5.0, -45.0, 45.0)
        a_leg = a - self.stair_g * dq
        a_wh = (dq + self.stair_r * (vt - dq)) / 5.0
        return torch.where(self.stair_leg, a_leg, a_wh)

    # --------------------------------------------------- self-collision barrier
    def _pair_push(
        self,
        al_ft: float,
        al_fc: float,
        al_rt: float,
        al_rc: float,
        qt_f_p: float,
        qc_f_p: float,
        qt_r_p: float,
        qc_r_p: float,
        side_idx: int = 0,
        in_high: bool = False,
    ) -> tuple[float, float]:
        """Thigh-action corrections (front, rear) for one ipsilateral pair. Same law as V3 stage 13."""
        qt_f_t = 0.65 + 0.25 * al_ft
        qc_f_t = -1.44 + 0.25 * al_fc
        qt_r_t = 0.87 + 0.25 * al_rt
        qc_r_t = -1.37528 + 0.25 * al_rc
        safe = (
            qt_f_t < 0.85
            and qt_r_t > 0.6
            and (qt_f_t - qt_r_t) < 0.1
            and qt_f_p < 0.85
            and qt_r_p > 0.6
            and (qt_f_p - qt_r_p) < 0.1
        )
        xf_p = 0.2235 - 0.25 * math.sin(qt_f_p) - 0.22088 * math.sin(qt_f_p + qc_f_p)
        zf_p = -0.25 * math.cos(qt_f_p) - 0.22088 * math.cos(qt_f_p + qc_f_p)
        xr_p = -0.2235 - 0.25 * math.sin(qt_r_p) - 0.22088 * math.sin(qt_r_p + qc_r_p)
        zr_p = -0.25 * math.cos(qt_r_p) - 0.22088 * math.cos(qt_r_p + qc_r_p)
        dx_p = xf_p - xr_p
        dz_p = zf_p - zr_p
        d_p = math.sqrt(dx_p * dx_p + dz_p * dz_p + 1e-12)
        d_prev = self.sc_prev_d[side_idx]
        gate_eff = 0.38 if (self.sc_hi38 > 0.5 and in_high) else self.sc_cbf_gate
        tau_eff = 2.2 if (self.sc_hi38 > 0.5 and in_high) else self.sc_cbf_tau
        crit_eff = 4.5 if (self.sc_hi38 > 0.5 and in_high) else self.sc_crit_cap
        if gate_eff > 0.0:
            self.sc_prev_d[side_idx] = d_p
        if safe:
            return 0.0, 0.0
        xf_t = 0.2235 - 0.25 * math.sin(qt_f_t) - 0.22088 * math.sin(qt_f_t + qc_f_t)
        zf_t = -0.25 * math.cos(qt_f_t) - 0.22088 * math.cos(qt_f_t + qc_f_t)
        xr_t = -0.2235 - 0.25 * math.sin(qt_r_t) - 0.22088 * math.sin(qt_r_t + qc_r_t)
        zr_t = -0.25 * math.cos(qt_r_t) - 0.22088 * math.cos(qt_r_t + qc_r_t)
        dx_t = xf_t - xr_t
        dz_t = zf_t - zr_t
        d_t = math.sqrt(dx_t * dx_t + dz_t * dz_t + 1e-12)
        if gate_eff > 0.0:
            vel_term = tau_eff * min(0.0, d_p - d_prev) if d_p < gate_eff else 0.0
            d_p_eff = d_p + vel_term
            use_t = d_t <= d_p_eff
            d_min = d_t if use_t else d_p_eff
        else:
            d_raw = min(d_t, d_p)
            self.sc_prev_d[side_idx] = d_p
            d_min = d_raw + tau_eff * min(0.0, d_p - d_prev)
            use_t = d_t <= d_p
        if d_min >= self.sc_d_hi:
            return 0.0, 0.0
        if use_t:
            gf = (dx_t * zf_t + dz_t * (0.2235 - xf_t)) / d_t
            gr = (-dx_t * zr_t - dz_t * (-0.2235 - xr_t)) / d_t
        else:
            gf = (dx_p * zf_p + dz_p * (0.2235 - xf_p)) / d_p
            gr = (-dx_p * zr_p - dz_p * (-0.2235 - xr_p)) / d_p
        gn = math.sqrt(gf * gf + gr * gr + 1e-8)
        push = self.sc_k_lo * max(0.0, self.sc_d_lo - d_min) + self.sc_k_hi * (
            self.sc_d_hi - d_min
        )
        cap_eff = (
            crit_eff
            if (crit_eff > self.sc_cap and d_min < self.sc_d_lo)
            else self.sc_cap
        )
        push = min(push, cap_eff)
        return push * (gf / gn), push * (gr / gn)

    def _sc_barrier(self, c60: list[float], in_high: bool = False) -> None:
        a0 = self.act_out[0]
        al = torch.jit.annotate(list[float], a0.tolist())
        if al[2] < -5.28:
            a0[2].fill_(-5.28)
            al[2] = -5.28
        if al[6] < -5.28:
            a0[6].fill_(-5.28)
            al[6] = -5.28
        rc_lim = self.rc_fold_lim if self.rc_fold_lim < -0.5 else -5.53888
        if al[10] < rc_lim:
            a0[10].fill_(rc_lim)
            al[10] = rc_lim
        if al[14] < rc_lim:
            a0[14].fill_(rc_lim)
            al[14] = rc_lim
        q0 = self.q0_list
        kv_sc = 0.0 if self.sc_raw_dq > 0.5 else 0.6
        pf, pr = self._pair_push(
            al[1],
            al[2],
            al[9],
            al[10],
            q0[1] + c60[10] + kv_sc * c60[26],
            q0[2] + c60[11] + kv_sc * c60[27],
            q0[9] + c60[18] + kv_sc * c60[34],
            q0[10] + c60[19] + kv_sc * c60[35],
            0,
            in_high,
        )
        if pf != 0.0 or pr != 0.0:
            a0[1].fill_(al[1] + pf)
            a0[9].fill_(al[9] + pr)
        pf2, pr2 = self._pair_push(
            al[5],
            al[6],
            al[13],
            al[14],
            q0[5] + c60[14] + kv_sc * c60[30],
            q0[6] + c60[15] + kv_sc * c60[31],
            q0[13] + c60[22] + kv_sc * c60[38],
            q0[14] + c60[23] + kv_sc * c60[39],
            1,
            in_high,
        )
        if pf2 != 0.0 or pr2 != 0.0:
            a0[5].fill_(al[5] + pf2)
            a0[13].fill_(al[13] + pr2)

    # ------------------------------------------------------------------ forward
    def forward(self, obs: Tensor) -> Tensor:
        ROLL = 0  # TorchScript cannot read module-level ints, so the mode ids are locals here
        MID = 1
        HIGH = 2
        CLIMB = 3
        obs_1d = obs.dim() == 1
        x_in = obs.reshape(1, 360)
        curr_t = torch.index_select(x_in[0], 0, self.curr_idx)
        c60 = torch.jit.annotate(list[float], curr_t.tolist())

        la_max = 0.0
        for i in range(16):
            v_la = abs(c60[41 + i])
            la_max = max(la_max, v_la)
        if la_max < 1e-6:
            self._reset_local()
            self._reset_v3_extras()
            self._reset_v4()
        self.is_reset = False

        vx_raw = c60[0]
        if self.cmd_vx_cap > 0.0 and vx_raw > self.cmd_vx_cap:
            vx_raw = self.cmd_vx_cap
        vy_raw = c60[1]
        wz_raw = c60[2]
        wx_raw = c60[3] * 4.0
        wy_raw = c60[4] * 4.0
        wz_g_raw = c60[5] * 4.0
        gx_raw = c60[6]
        gy_raw = c60[7]
        gz_raw = c60[8]
        self.x_work.copy_(x_in)

        # ---- 1. estimators -------------------------------------------------
        # learned speed estimator: raw observation in, used only in MID / HIGH
        curr = curr_t.unsqueeze(0)
        if not self.vest_primed:
            self.vest_feat[:, 360:420].copy_(curr)
            self.vest_feat[:, 420:480].copy_(curr)
            self.vest_primed = True
        else:
            self.vest_feat[:, 360:420].mul_(0.9259259259259259).add_(
                curr, alpha=0.07407407407407407
            )
            self.vest_feat[:, 420:480].mul_(0.9803921568627451).add_(
                curr, alpha=0.0196078431372549
            )
        self.vest_feat[:, :360].copy_(x_in)
        vh = float(self.vest_net(self.vest_feat).reshape(-1)[0].item())
        self.lp_vh = vh
        if not self.sup_primed:
            self.vh_f = vh
        else:
            self.vh_f = self.vh_f + 0.25 * (vh - self.vh_f)  # tau ~ 70 ms
        vh_f = self.vh_f

        v_w, d_fr, d_lr = self._fk(c60, gx_raw, gy_raw, gz_raw)
        self.v_w = v_w
        wv_max = (
            max(max(abs(c60[28]), abs(c60[32])), max(abs(c60[36]), abs(c60[40]))) * 20.0
        )

        # IMU with the standstill calibration applied
        w0 = wx_raw - self.yk_gyro_bias[0]
        w1 = wy_raw - self.yk_gyro_bias[1]
        w2 = wz_g_raw - self.yk_gyro_bias[2]
        if self.yk_tilt_primed:
            wx_c = self.yk_r00 * w0 + self.yk_r01 * w1 + self.yk_r02 * w2
            wy_c = self.yk_r10 * w0 + self.yk_r11 * w1 + self.yk_r12 * w2
            gx_c = self.yk_r00 * gx_raw + self.yk_r01 * gy_raw + self.yk_r02 * gz_raw
            gy_c = self.yk_r10 * gx_raw + self.yk_r11 * gy_raw + self.yk_r12 * gz_raw
        else:
            wx_c, wy_c, gx_c, gy_c = w0, w1, gx_raw, gy_raw

        pitch_c = math.asin(max(-1.0, min(1.0, gx_c)))
        if self.down_gx_on > 0.0:
            self.down_gx_ema = self.down_gx_ema + self.down_gx_alpha * (
                gx_c - self.down_gx_ema
            )
            if self.down_gx_ema > self.down_gx_on and vx_raw > 0.0:
                vx_raw = min(
                    vx_raw, max(1.5, 4.5 - 8.0 * (self.down_gx_ema - self.down_gx_on))
                )
        if self.pt_tilt > 0.0 and vx_raw > self.pt_vmin:
            tilt_pt = max(abs(gx_c), abs(gy_c))
            if tilt_pt > self.pt_tilt:
                vx_raw = vx_raw * max(
                    self.pt_min, min(1.0, 1.0 - self.pt_gain * (tilt_pt - self.pt_tilt))
                )
        if not self.sup_primed:
            self.slope_lp = pitch_c
            self.gr_gx_ema = gx_c
            self.gr_gy_ema = gy_c
            self.sup_primed = True
        else:
            self.slope_lp = self.slope_lp + 0.02 * (
                pitch_c - self.slope_lp
            )  # tau = 1 s
            self.gr_gx_ema = self.gr_gx_ema + 0.038461538461538464 * (
                gx_c - self.gr_gx_ema
            )
            self.gr_gy_ema = self.gr_gy_ema + 0.038461538461538464 * (
                gy_c - self.gr_gy_ema
            )
        r_lat = max(abs(gy_c - self.gr_gy_ema) / 0.18, abs(wx_c) / 4.0)
        r_pitch = max(abs(gx_c - self.gr_gx_ema) / 0.15, abs(wy_c) / 4.0)
        r_inst = max(r_lat, r_pitch)
        self.gr_r_inst = r_inst
        self.gr_r_ema = self.gr_r_ema + 0.07407407407407407 * (r_inst - self.gr_r_ema)

        mode = self.mode
        done = self.xf_w >= 1.0
        in_gallop = (
            (mode == MID)
            or (mode == HIGH)
            or ((not done) and (self.prev == MID or self.prev == HIGH))
        )
        self.v_hat = vh_f if in_gallop else v_w

        cmd_small = max(abs(vx_raw), max(abs(vy_raw), abs(wz_raw))) < 0.05

        # payload: calf sag at standstill (commanded minus measured calf angle), ROLL only
        if (
            mode == ROLL
            and done
            and cmd_small
            and wv_max < 1.0
            and max(abs(wx_c), abs(wy_c)) < 0.3
        ):
            self.pl_still = self.pl_still + 1.0
            if self.pl_still >= 20.0:
                e_now = 0.25 * (
                    (0.25 * c60[43] - c60[11])
                    + (0.25 * c60[47] - c60[15])
                    + (0.25 * c60[51] - c60[19])
                    + (0.25 * c60[55] - c60[23])
                )
                if self.pl_n < 0.5:
                    self.pl_e = e_now
                else:
                    self.pl_e = self.pl_e + 0.15 * (e_now - self.pl_e)
                self.pl_n = self.pl_n + 1.0
                if self.pl_n >= 10.0:
                    self.heavy = self.pl_e > self.pl_thr
        else:
            self.pl_still = 0.0
        # ULTRA H13 rolling payload detector: same sag measure while ROLL drives (quiet body, not standing still).
        # Only ever SETS heavy (the standstill detector stays the one that can clear it). Fresh estimate per ROLL phase.
        if self.pl_r_thr > 0.0:
            if (
                mode == ROLL
                and done
                and (not cmd_small)
                and max(abs(wx_c), abs(wy_c)) < 0.3
            ):
                e_r = 0.25 * (
                    (0.25 * c60[43] - c60[11])
                    + (0.25 * c60[47] - c60[15])
                    + (0.25 * c60[51] - c60[19])
                    + (0.25 * c60[55] - c60[23])
                )
                if self.pl_rn < 0.5:
                    self.pl_r = e_r
                else:
                    self.pl_r = self.pl_r + 0.15 * (e_r - self.pl_r)
                self.pl_rn = self.pl_rn + 1.0
                if self.pl_rn >= 10.0 and self.pl_r > self.pl_r_thr:
                    self.heavy = True
            elif mode != ROLL:
                self.pl_rn = 0.0

        # ---- 2. supervisor ---------------------------------------------------
        quiet = (
            abs(wx_c) < 1.2
            and abs(wy_c) < 1.2
            and abs(gx_c) < 0.14
            and abs(gy_c) < 0.14
        )
        self.q_cnt = (self.q_cnt + 1.0) if quiet else 0.0
        self.smooth_cnt = (self.smooth_cnt + 1.0) if (self.gr_r_ema < 0.70) else 0.0
        if self.trip_cnt > 0.0:
            self.trip_cnt = self.trip_cnt - 1.0
        self.up_mid_cnt = (self.up_mid_cnt + 1.0) if (vx_raw >= self.v_up_mid) else 0.0
        self.up_high_cnt = (
            (self.up_high_cnt + 1.0) if (vx_raw >= self.v_up_high) else 0.0
        )

        slope_a = abs(self.slope_lp)
        # Slope is only observable from body pitch while rolling (wheels on the ground, body parallel
        # to it). A gallop pitches the body 5-10 deg by itself, so once galloping only a much larger
        # sustained pitch revokes the permit (measured: with one threshold the permit flapped on flat
        # ground, the command dropped to 0 mid-gallop and a push then tipped the robot).
        s_lim = (
            self.slope_gallop
            if (self.mode == ROLL or self.mode == CLIMB)
            else self.slope_gallop_run
        )
        # slope_lp > 0 is nose-down: the ground falls away ahead. The gallop experts run away and
        # self-contact there (measured on -8 deg), so the downhill permit can be set tighter.
        if (
            self.slope_gallop_dn >= 0.0
            and self.slope_lp > 0.0
            and (self.mode == ROLL or self.mode == CLIMB)
        ):
            s_lim = self.slope_gallop_dn
        # Gait-health latch: a gallop request that stalled (see MID below) is not retried until the
        # operator drops the command below the gallop band.
        if vx_raw < self.v_dn_mid:
            self.gallop_lock = False
        permit_mid = (
            (slope_a < s_lim)
            and ((self.permit_heavy > 0.5) or (not self.heavy))
            and (not self.gallop_lock)
        )
        permit_high = (
            permit_mid
            and (self.trip_cnt <= 0.0)
            and ((self.permit_heavy_high > 0.5) or (not self.heavy))
            and (self.down_gx_on <= 0.0 or self.down_gx_ema <= self.down_gx_on)
        )
        leaving = False
        mh_tilt_ok = (self.mh_tilt_max <= 0.0) or (
            abs(gx_c) <= self.mh_tilt_max and abs(gy_c) <= self.mh_tilt_max
        )

        if done:
            self.dwell = self.dwell + 1.0
            if mode == ROLL:
                slow = abs(v_w) < self.climb_v_max
                self.cl_up = (
                    (self.cl_up + 1.0)
                    if (slow and abs(d_fr) > self.climb_d_fr and self.c_ref > 0.3)
                    else 0.0
                )
                self.cl_blk = (
                    (self.cl_blk + 1.0)
                    if (self.c_ref > 0.3 and vx_raw > 0.3 and v_w < 0.25)
                    else 0.0
                )
                self.cl_steep = (
                    (self.cl_steep + 1.0)
                    if (slow and slope_a > self.slope_climb)
                    else 0.0
                )
                if self.cl_up >= 10.0 or self.cl_blk >= 60.0 or self.cl_steep >= 25.0:
                    self._start_xf(CLIMB, self.xf_climb)
                    self.cl_up = 0.0
                    self.cl_blk = 0.0
                    self.cl_steep = 0.0
                    self.cl_flat = 0.0
                    self.cl_t = 0.0
                elif (
                    self.up_mid_cnt >= 3.0
                    and permit_mid
                    and self.dwell >= self.dwell_min
                    and v_w >= self.v_mid_entry
                ):
                    self._start_xf(MID, self.xf_roll_mid)
                    self.slope_entry = self.slope_lp  # ground pitch, measured on wheels
                    self.launch_on = True
            elif mode == MID:
                leaving = (vx_raw < self.v_dn_mid) or (not permit_mid)
                if leaving:
                    self.brake_t = self.brake_t + 1.0
                    self.hand_cnt = (
                        (self.hand_cnt + 1.0) if (vh_f < self.v_hand_roll) else 0.0
                    )
                    if (
                        self.hand_cnt >= 3.0
                        and self.q_cnt >= self.hand_quiet
                        and self.brake_t >= 10.0
                    ) or self.brake_t >= self.hand_timeout:
                        self._start_xf(ROLL, self.xf_roll_mid)
                        self.c_ref = max(
                            0.0, min(self.v_roll_max, vh_f)
                        )  # bumpless: start at measured speed
                        self.hand_cnt = 0.0
                else:
                    self.brake_t = 0.0
                    self.hand_cnt = 0.0
                    # Gait health: the gallop expert has a failure mode where it settles into a
                    # nose-up 2.2 m/s crawl instead of galloping (measured with >= 7 kg payload,
                    # kp x0.85, 30 ms command delay). That is slower than rolling and falls when
                    # pushed, so hand back to ROLL, which starts at the measured speed.
                    stalled = (
                        (vh_f < self.stall_v)
                        and (self.c_ref - vh_f > self.stall_gap)
                        and (self.dwell >= 75.0)
                    )
                    self.stall_cnt = (self.stall_cnt + 1.0) if stalled else 0.0
                    if self.stall_ticks > 0.0 and self.stall_cnt >= self.stall_ticks:
                        self.gallop_lock = True
                        self.stall_cnt = 0.0
                        self._start_xf(ROLL, self.xf_roll_mid)
                        self.c_ref = max(0.0, min(self.v_roll_max, vh_f))
                    elif (
                        self.up_high_cnt >= 3.0
                        and permit_high
                        and mh_tilt_ok
                        and vh >= self.vh_up_high
                        and self.smooth_cnt >= 20.0
                        and self.dwell >= self.dwell_min
                    ):
                        self._start_xf(HIGH, self.xf_mid_high)
            elif mode == HIGH:
                if self.gr_r_ema > self.r_on or r_inst > self.r_emerg:
                    self.trip_cnt = self.trip_hold
                    permit_high = False
                slow_h = (self.vh_exit_high > 0.0) and (vh_f < self.vh_exit_high)
                leaving = (vx_raw < self.v_dn_high) or (not permit_high) or slow_h
                if leaving:
                    self.brake_t = self.brake_t + 1.0
                    self.hand_cnt = (
                        (self.hand_cnt + 1.0) if (vh_f < self.vh_hand_mid) else 0.0
                    )
                    ht_lim = (
                        self.high_timeout_fast if (vx_raw >= 6.0) else self.high_timeout
                    )
                    if (mh_tilt_ok or vx_raw < 5.5) and (
                        self.hand_cnt >= 3.0 or self.brake_t >= ht_lim
                    ):
                        self._start_xf(MID, self.xf_mid_high)
                        self.c_ref = max(1.8, min(self.mid_cap, vh_f))  # bumpless
                        self.hand_cnt = 0.0
                        if slow_h and self.slow_lock > 0.0:
                            self.trip_cnt = max(self.trip_cnt, self.slow_lock)
                else:
                    self.brake_t = 0.0
                    self.hand_cnt = 0.0
            else:
                self.cl_t = self.cl_t + 1.0
                tilt_cos = (-gz_raw) / max(
                    1e-6, math.sqrt(gx_raw * gx_raw + gy_raw * gy_raw + gz_raw * gz_raw)
                )
                flat = (
                    abs(d_fr) < 0.03
                    and abs(d_lr) < 0.03
                    and tilt_cos > 0.9945
                    and slope_a < self.slope_climb
                )
                self.cl_flat = (self.cl_flat + 1.0) if flat else 0.0
                if self.cl_flat >= 100.0 and self.cl_t >= 75.0:
                    self._start_xf(ROLL, self.xf_climb)
        else:
            # ULTRA H13: a push that lands while MID hands to HIGH used to run the whole 0.8 s blend into a fall
            # (no mode logic runs mid-blend). Reverse the blend instead: smoothstep is symmetric, so w -> 1-w with
            # the experts swapped keeps the blended action continuous; MID resumes at the measured speed.
            if (
                self.xf_abort_r > 0.0
                and mode == HIGH
                and self.prev == MID
                and r_inst > self.xf_abort_r
            ):
                old_c = self.c_ref
                self.mode = MID
                self.prev = HIGH
                self.xf_w = 1.0 - self.xf_w
                self.c_ref = max(1.8, min(self.mid_cap, vh_f))
                self.c_out = old_c
                self.trip_cnt = max(self.trip_cnt, self.xf_abort_lock)
                self.dwell = 0.0
            self.xf_w = min(1.0, self.xf_w + self.xf_step)

        # ---- 3. one command slew ----------------------------------------------
        mode = self.mode
        if mode == ROLL:
            tgt = max(-self.v_rev_max, min(self.v_roll_max, vx_raw))
            if slope_a > self.slope_cap:
                tgt = max(-self.slope_v, min(self.slope_v, tgt))
            a_dn = self.a_dn_roll
            if self.roll_pb_on > 0.0 and gx_c > self.roll_pb_on:
                w_pb = min(
                    1.0,
                    (gx_c - self.roll_pb_on)
                    / max(1e-3, self.roll_pb_full - self.roll_pb_on),
                )
                a_dn = a_dn * (1.0 - w_pb)
                if abs(vx_raw) < 0.2:
                    tgt = max(tgt, min(self.v_roll_max, 2.0 * w_pb))
        elif mode == MID:
            tgt = 0.0 if (not permit_mid) else max(0.0, min(self.mid_cap, vx_raw))
            a_dn = self.a_dn_gallop
        elif mode == HIGH:
            tgt = (
                self.high_floor if leaving else max(self.high_floor, min(11.0, vx_raw))
            )
            if self.heavy and self.high_cap_heavy > 0.0:
                tgt = min(tgt, max(self.high_floor, self.high_cap_heavy))
            a_dn = self.a_dn_gallop
        else:
            if slope_a > self.slope_steep:
                tgt = max(-self.slope_steep_v, min(self.slope_steep_v, vx_raw))
            elif slope_a > self.slope_cap:
                tgt = max(-self.slope_v, min(self.slope_v, vx_raw))
            else:
                tgt = max(-0.6, min(1.2, vx_raw))
            a_dn = self.a_dn_roll
        dc = tgt - self.c_ref
        away = (self.c_ref >= 0.0 and dc > 0.0) or (self.c_ref <= 0.0 and dc < 0.0)
        gallop = (mode == MID) or (mode == HIGH)
        if gallop and (not away) and self.c_ref > 0.0 and self.aw_margin >= 0.0:
            # Anti-windup: a braking ramp starts from what the robot is actually doing, not from an
            # unreachable command (11 m/s commanded, 8 achieved would waste 0.5 s of braking).
            self.c_ref = max(tgt, min(self.c_ref, vh_f + self.aw_margin))
            dc = tgt - self.c_ref
        lim = self.a_up if away else a_dn
        c_prev = self.c_ref
        self.c_ref = self.c_ref + max(-lim, min(lim, dc))
        if mode == MID and (not away) and self.dn_lead >= 0.0:
            # Braking lead limit: the command never runs more than dn_lead below the measured speed.
            # A gallop expert asked for 0 m/s while still moving at 4-5 m/s plants its front legs
            # and pitches over (measured: pitch 66 deg at 20 ms command delay).
            self.c_ref = max(self.c_ref, min(c_prev, vh_f - self.dn_lead))
        c_ref = self.c_ref

        # ---- 4. IMU calibration + heading hold (writes x_work) -----------------
        wz_eff = self._imu_heading(c60, c_ref, vy_raw, wz_raw)

        # ---- 5. experts --------------------------------------------------------
        p = self.p_x
        xf = self.xf_w < 1.0
        prev = self.prev
        self._tcn_push(max(self.high_floor, c_ref), vy_raw, wz_eff, p)

        run0 = (mode == ROLL) or (xf and prev == ROLL)
        run1 = (mode == MID) or (xf and prev == MID)
        run2 = (mode == HIGH) or (xf and prev == HIGH)
        run3 = (mode == CLIMB) or (xf and prev == CLIMB)

        self.act_out.zero_()
        w_raw = self.xf_w
        if self.blend_mode > 1.5:
            # C2 quintic smootherstep: zero 1st and 2nd derivatives at endpoints
            w_new = w_raw * w_raw * w_raw * (w_raw * (6.0 * w_raw - 15.0) + 10.0)
        elif self.blend_mode > 0.5:
            # Normalized 2-expert softmax / sigmoid: exp(b*w)/(exp(b*w)+exp(b*(1-w))) normalized to [0,1]
            b = self.blend_beta
            s_cur = 1.0 / (1.0 + math.exp(-b * (w_raw - 0.5)))
            s_lo = 1.0 / (1.0 + math.exp(0.5 * b))
            w_new = (s_cur - s_lo) / (1.0 - 2.0 * s_lo)
        else:
            w_new = w_raw * w_raw * (3.0 - 2.0 * w_raw)
        if run0:
            self._roll(c_ref if mode == ROLL else self.c_out, vy_raw, wz_eff, p)
            self.act_out[0].add_(
                self.a_e[0], alpha=(w_new if mode == ROLL else 1.0 - w_new)
            )
        if run1:
            self._mid(c_ref if mode == MID else self.c_out, vy_raw, wz_eff, p)
            self.act_out[0].add_(
                self.a_e[1], alpha=(w_new if mode == MID else 1.0 - w_new)
            )
        if run2:
            self._high(c_ref if mode == HIGH else self.c_out, vy_raw, wz_eff, p)
            self.act_out[0].add_(
                self.a_e[2], alpha=(w_new if mode == HIGH else 1.0 - w_new)
            )
        if run3:
            cs = c_ref if mode == CLIMB else self.c_out
            a_st = self._stair(
                cs, max(-0.3, min(0.3, vy_raw)), max(-0.8, min(0.8, wz_eff)), p
            )
            self.act_out[0].add_(a_st, alpha=(w_new if mode == CLIMB else 1.0 - w_new))

        # ---- 5b. gallop pitch levelling (MID only) --------------------------------
        # The gallop expert can settle nose-up (8-10 deg) and crawl at 2.2 m/s instead of galloping.
        # Levelling the body about the ground pitch measured before the hand-off breaks that state.
        # It is the one leg-action edit in this supervisor: MID only, from the ROLL -> MID hand-off
        # until the gallop first reaches launch_v, never during braking.
        # One launch per ROLL -> MID hand-off, never while braking. The speed estimate over-reads for
        # ~0.5 s right after the hand-off, so the speed exit only counts after 0.8 s in MID.
        if self.launch_on and (
            mode != MID or leaving or (self.dwell >= 40.0 and vh_f >= self.launch_v)
        ):
            self.launch_on = False
        if self.launch_k > 0.0 and self.launch_on:
            w_mid = w_new
            fade = max(0.0, min(1.0, self.launch_v - vh_f))
            e_l = pitch_c - self.slope_entry
            if e_l > self.launch_db:
                e_l = e_l - self.launch_db
            elif e_l < -self.launch_db:
                e_l = e_l + self.launch_db
            else:
                e_l = 0.0
            off_l = (
                max(-self.launch_max, min(self.launch_max, self.launch_k * e_l))
                * w_mid
                * fade
            )
            if off_l != 0.0:
                a0_l = self.act_out[0]
                a0_l[1].sub_(off_l)
                a0_l[5].sub_(off_l)
                a0_l[2].add_(off_l)
                a0_l[6].add_(off_l)
                a0_l[9].add_(off_l)
                a0_l[13].add_(off_l)
                a0_l[10].sub_(off_l)
                a0_l[14].sub_(off_l)

        # ---- 6. parking brake: per-wheel position hold at standstill, wheels only
        self.hold_idle = (self.hold_idle + 1.0) if cmd_small else 0.0
        # Wheel odometry reads near zero for single ticks while the robot is still moving right after
        # a gallop (wheels bouncing or unloaded). Locking the wheels then pitches the robot over the
        # front wheels (measured: brake engaged at 2.0 m/s true speed, fell 0.7 s later), so the
        # reading has to stay below hold_v for hold_ticks in a row.
        self.hold_cnt = (self.hold_cnt + 1.0) if (abs(v_w) < self.hold_v) else 0.0
        if (
            self.use_hold > 0.5
            and cmd_small
            and self.hold_idle >= 10.0
            and (not xf)
            and (mode == ROLL or (mode == CLIMB and self.hold_in_climb > 0.5))
            and (self.hold_on or self.hold_cnt >= self.hold_ticks)
        ):
            if not self.hold_on:
                self.hold_drift.zero_()
                self.hold_integ.zero_()
                self.hold_w = 0.0
                self.hold_on = True
            dq_w = torch.index_select(x_in[0, 230:246], 0, self.w_idx) * 20.0
            self.hold_drift.add_(dq_w, alpha=0.02)
            self.hold_integ.add_(self.hold_drift, alpha=0.02)
            a_w = torch.clamp(
                (-3.0 * self.hold_drift - 0.3 * self.hold_integ) / 5.0, -2.0, 2.0
            )
            self.hold_w = min(1.0, self.hold_w + 0.1)
            a_cur = torch.index_select(self.act_out[0], 0, self.w_idx)
            self.act_out[0].index_copy_(
                0, self.w_idx, a_cur * (1.0 - self.hold_w) + a_w * self.hold_w
            )
        else:
            self.hold_on = False
            self.hold_w = 0.0

        # ---- 7. self-collision barrier & rear-calf soft-stop guard -----------
        if self.use_sc > 0.5:
            self._sc_barrier(c60, mode == HIGH)
        if self.hip_cap > 0.0:
            a_hlim = self.hip_cap / 0.125
            a0_h = self.act_out[0]
            for idx_h in (0, 4, 8, 12):
                v_h = float(a0_h[idx_h].item())
                if v_h > a_hlim:
                    a0_h[idx_h].fill_(a_hlim)
                elif v_h < -a_hlim:
                    a0_h[idx_h].fill_(-a_hlim)
        if self.rc_damp > 0.0 and (self.rc_damp_high <= 0.5 or mode == HIGH):
            a0_d = self.act_out[0]
            q0_d = self.q0_list
            qc_th = -0.92 if self.rc_damp_high > 0.5 else -0.95
            qd_th = 2.5 if self.rc_damp_high > 0.5 else 2.0
            for idx_d, qp_d, qv_d in ((10, 19, 35), (14, 23, 39)):
                qc_d = q0_d[idx_d] + c60[qp_d]
                qd_d = c60[qv_d] * 20.0
                if qc_d > qc_th and qd_d > qd_th:
                    a0_d[idx_d].sub_(self.rc_damp * qd_d / 0.25)
        if self.rc_guard > 0.5:
            a0_rc = self.act_out[0]
            q0_rc = self.q0_list
            # RL_calf (idx 10, c60 pos 19, vel 35) and RR_calf (idx 14, c60 pos 23, vel 39)
            for idx_rc, qp_idx, qv_idx in ((10, 19, 35), (14, 23, 39)):
                q_pred = (
                    q0_rc[idx_rc]
                    + c60[qp_idx]
                    + self.rc_kv * max(0.0, c60[qv_idx] * 20.0)
                )
                q_ceil = self.rc_hard_q
                if q_pred > self.rc_soft_q:
                    # Smoothly tighten ceiling from rc_hard_q toward rc_soft_q as q_pred approaches -0.86 rad
                    t_rc = min(
                        1.0,
                        (q_pred - self.rc_soft_q) / max(1e-4, -0.86 - self.rc_soft_q),
                    )
                    q_ceil = self.rc_hard_q - t_rc * (self.rc_hard_q - self.rc_soft_q)
                a_ceil = (q_ceil - q0_rc[idx_rc]) / 0.25
                if float(a0_rc[idx_rc].item()) > a_ceil:
                    a0_rc[idx_rc].fill_(a_ceil)

        if self.tau_frac > 0.0:
            a0_t = self.act_out[0]
            q0_t = self.q0_list
            for leg_i in range(4):
                b_j = leg_i * 4
                for sub_j in (1,):
                    j = b_j + sub_j
                    sc_j = 0.125 if sub_j == 0 else 0.25
                    kd_j = 1.15 if sub_j == 0 else (0.2 if sub_j == 1 else 0.05)
                    tmax_j = 80.0 if sub_j == 2 else 40.0
                    tlim_j = self.tau_frac * tmax_j
                    q_j = q0_t[j] + c60[9 + j]
                    qd_j = c60[25 + j] * 20.0
                    q_tgt = q0_t[j] + sc_j * float(a0_t[j].item())
                    q_lo = q_j + (kd_j * qd_j - tlim_j) / 40.0
                    q_hi = q_j + (kd_j * qd_j + tlim_j) / 40.0
                    if q_tgt < q_lo:
                        a0_t[j].fill_((q_lo - q0_t[j]) / sc_j)
                    elif q_tgt > q_hi:
                        a0_t[j].fill_((q_hi - q0_t[j]) / sc_j)
        if self.tau_dwell_ticks > 0.0:
            a0_d = self.act_out[0]
            q0_d = self.q0_list
            for leg_i in range(4):
                b_j = leg_i * 4
                for sub_j in range(3):
                    j = b_j + sub_j
                    sc_j = 0.125 if sub_j == 0 else 0.25
                    kd_j = 1.15 if sub_j == 0 else (0.2 if sub_j == 1 else 0.05)
                    tmax_j = 80.0 if sub_j == 2 else 40.0
                    q_j = q0_d[j] + c60[9 + j]
                    qd_j = c60[25 + j] * 20.0
                    q_tgt = q0_d[j] + sc_j * float(a0_d[j].item())
                    tau_cmd = 40.0 * (q_tgt - q_j) - kd_j * qd_j
                    if abs(tau_cmd) >= 0.95 * tmax_j:
                        self.sat_cnt[j] = self.sat_cnt[j] + 1.0
                        if self.sat_cnt[j] >= self.tau_dwell_ticks:
                            tlim_j = 0.85 * tmax_j
                            q_lo = q_j + (kd_j * qd_j - tlim_j) / 40.0
                            q_hi = q_j + (kd_j * qd_j + tlim_j) / 40.0
                            if q_tgt < q_lo:
                                a0_d[j].fill_((q_lo - q0_d[j]) / sc_j)
                            elif q_tgt > q_hi:
                                a0_d[j].fill_((q_hi - q0_d[j]) / sc_j)
                            self.sat_cnt[j] = 0.0
                    else:
                        self.sat_cnt[j] = 0.0
        if self.tau_p50_dwell > 0.5:
            a0_p = self.act_out[0]
            q0_p = self.q0_list
            for leg_i in range(4):
                b_j = leg_i * 4
                for sub_j in range(4):
                    j = b_j + sub_j
                    qd_j = c60[25 + j] * 20.0
                    w_abs = abs(qd_j)
                    if sub_j == 3:
                        kd_w = 0.9
                        tau_cmd = kd_w * (5.0 * float(a0_p[j].item()) - qd_j)
                        t_p50 = (
                            max(0.5, 14.0 * max(0.0, 1.0 - w_abs / 34.0))
                            if (tau_cmd * qd_j > 0.0)
                            else 14.0
                        )
                        if abs(tau_cmd) >= 0.80 * t_p50:
                            self.sat_cnt[j] = self.sat_cnt[j] + 1.0
                            if self.sat_cnt[j] >= 6.0:
                                tlim_w = 0.72 * t_p50
                                if tau_cmd > tlim_w:
                                    a0_p[j].fill_((qd_j + tlim_w / kd_w) / 5.0)
                                elif tau_cmd < -tlim_w:
                                    a0_p[j].fill_((qd_j - tlim_w / kd_w) / 5.0)
                                if self.sat_cnt[j] >= 7.0:
                                    self.sat_cnt[j] = 0.0
                        else:
                            self.sat_cnt[j] = max(0.0, self.sat_cnt[j] - 1.0)
                    else:
                        sc_j = 0.125 if sub_j == 0 else 0.25
                        kd_j = 1.15 if sub_j == 0 else (0.2 if sub_j == 1 else 0.05)
                        if sub_j == 2:
                            w2 = 2.0 * w_abs
                            t_p50 = 2.0 * min(
                                38.71, max(1.0, 53.34 - 0.9759 * w2 - 0.04997 * w2 * w2)
                            )
                        else:
                            t_p50 = min(
                                38.71,
                                max(
                                    1.0,
                                    53.34 - 0.9759 * w_abs - 0.04997 * w_abs * w_abs,
                                ),
                            )
                        q_j = q0_p[j] + c60[9 + j]
                        q_tgt = q0_p[j] + sc_j * float(a0_p[j].item())
                        tau_cmd = 40.0 * (q_tgt - q_j) - kd_j * qd_j
                        if abs(tau_cmd) >= 0.80 * t_p50:
                            self.sat_cnt[j] = self.sat_cnt[j] + 1.0
                            if self.sat_cnt[j] >= 6.0:
                                tlim_j = 0.72 * t_p50
                                q_lo = q_j + (kd_j * qd_j - tlim_j) / 40.0
                                q_hi = q_j + (kd_j * qd_j + tlim_j) / 40.0
                                if q_tgt < q_lo:
                                    a0_p[j].fill_((q_lo - q0_p[j]) / sc_j)
                                elif q_tgt > q_hi:
                                    a0_p[j].fill_((q_hi - q0_p[j]) / sc_j)
                                if self.sat_cnt[j] >= 7.0:
                                    self.sat_cnt[j] = 0.0
                        else:
                            self.sat_cnt[j] = max(0.0, self.sat_cnt[j] - 1.0)
        # ---- 8. histories: own output while running, applied action otherwise ---
        out = self.act_out[0]
        for e in range(4):
            ran = run0 if e == 0 else (run1 if e == 1 else (run2 if e == 2 else run3))
            if ran:
                self.xh[e, p].copy_(self.a_e[e])
                self.xh[e, p + 6].copy_(self.a_e[e])
            else:
                self.xh[e, p].copy_(out)
                self.xh[e, p + 6].copy_(out)
            self.ran_prev[e] = ran
        self.p_x = (p + 1) % 6

        # V3-compatible telemetry (weights of mid / high / stair in the output)
        m_w = w_new if xf else 1.0
        if mode == CLIMB:
            self.sr_w_st = m_w
        elif xf and prev == CLIMB:
            self.sr_w_st = 1.0 - m_w
        else:
            self.sr_w_st = 0.0
        if mode == HIGH:
            self.gr_w = m_w
            self.gsw_w = 1.0
        elif mode == MID:
            self.gr_w = (1.0 - m_w) if (xf and prev == HIGH) else 0.0
            self.gsw_w = m_w if (xf and prev == ROLL) else 1.0
        else:
            self.gr_w = 0.0
            self.gsw_w = (1.0 - m_w) if (xf and prev == MID) else 0.0
        self.sd_vs = c_ref

        if obs_1d:
            return self.act_out.reshape(16)
        return self.act_out.clone()


def apply_overrides(pol: V4SupervisorPolicy, overrides: dict[str, float]) -> None:
    for k, v in overrides.items():
        if k not in DEFAULTS:
            raise KeyError(
                f"unknown supervisor parameter {k!r}; known: {sorted(DEFAULTS)}"
            )
        setattr(pol, k, float(v))


def from_composite(
    src: torch.nn.Module,
    overrides: dict[str, float] | None = None,
    src2: torch.nn.Module | None = None,
) -> V4SupervisorPolicy:
    """Wrap the five networks of an existing V3 composite (final.pt) in the V4 supervisor."""
    pol = V4SupervisorPolicy(
        roll_net=src.roll_net,
        mid_net=src.mid_net,
        high_net=src.high_net,
        stair_net=src.stair_net,
        vest_net=src.vest_net,
        stair_g=src.stair_g,
        stair_r=src.stair_r,
        stair_leg=src.stair_leg,
        low_wz_gain=float(src.low_wz_gain),
        low_spin_v_thresh=float(src.low_spin_v_thresh),
        high_net2=(src2.high_net if src2 is not None else None),
    ).eval()
    apply_overrides(pol, overrides or {})
    for prm in pol.parameters():
        prm.requires_grad_(False)
    return pol


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build the V4 supervisor composite from an existing V3 composite."
    )
    ap.add_argument(
        "--src",
        type=Path,
        required=True,
        help="existing composite final.pt (provides the five networks)",
    )
    ap.add_argument(
        "--deploy-template",
        type=Path,
        default=None,
        help="deploy.yaml to copy (default: next to --src)",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="supervisor parameter overrides",
    )
    args = ap.parse_args()

    src = torch.jit.load(str(args.src), map_location="cpu").eval()
    overrides = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in args.set}
    pol = from_composite(src, overrides)
    S2._verify_zero_std(pol)

    args.out.mkdir(parents=True, exist_ok=True)
    final_pt = args.out / "final.pt"
    scripted = torch.jit.script(pol)
    scripted.save(str(final_pt))
    ts_pol = torch.jit.load(str(final_pt), map_location="cpu").eval()
    S2._verify_zero_std(ts_pol)
    S2._verify_io_and_reset(ts_pol)
    torch.save(ts_pol.state_dict(), str(args.out / "final_weights.pt"))

    tmpl = args.deploy_template or (args.src.parent / "deploy.yaml")
    dep = yaml.safe_load(tmpl.read_text(encoding="utf-8")) or {}
    dep["policy_state"] = {
        "stateful": True,
        "kind": "v4_supervisor_4net_composite",
        "num_buffers": sum(1 for _ in ts_pol.buffers()),
        "state_size": sum(int(b.numel()) for b in ts_pol.buffers()),
        "reset_method": "reset",
        "supervisor": {k: float(getattr(pol, k)) for k in DEFAULTS},
    }
    (args.out / "deploy.yaml").write_text(
        yaml.safe_dump(dep, sort_keys=False), encoding="utf-8"
    )
    sha = hashlib.sha256(final_pt.read_bytes()).hexdigest()
    print(f"[v4] saved {final_pt} ({final_pt.stat().st_size} B, sha256={sha[:12]})")
    print("[v4] zero_std=OK | io=OK | auto_reset=OK")


if __name__ == "__main__":
    main()

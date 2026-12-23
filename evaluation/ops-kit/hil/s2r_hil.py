#!/usr/bin/env python3
"""sim2real_bench with the Pi as the robot's onboard computer (real-time hardware-in-the-loop).

Runs the merged drive world (sim2real_bench/drive_world_s2r.py: base + optional extra/terra tracks, bench cases, s2r
physics faults) with ONE swap: its rollout's policy block is replaced by the network link to the Pi (onboard.py). The
Mac sends sensor readings every 5 ms and the scheduled command every 20 ms, applies the newest targets the Pi has
sent and never waits. Everything else is the bench's: reset, tracks, driver model, pushes, payload, torque law, the
s2r profile's motor / kp / kd / friction / mass / battery. Not used on the rig: the profile's simulated action delay
(REAL Pi compute + I/O plus MODEL CAN / motor frame cover that). Sensor errors come from the s2r profile at 5 ms;
--sensor-noise train uses the policy's training noise instead.

  s2r_hil.py list                                        cases, suites, profiles
  s2r_hil.py run   --policy P --case dash100 [--profile organiser] [--seed 0] [--view] [--pi 10.42.0.2]
  s2r_hil.py bench --policy P [--suite full] [--profiles organiser] [--seeds 0,1,2,3,4] [--pi 10.42.0.2]
  s2r_hil.py cockpit --policy P [--pi 10.42.0.2]         live HIL cockpit (Xbox on Mac)
  s2r_hil.py replay --session runs/hil_cockpit/<time>

On the Pi first (+cpu wheels; Pi 4 has no CUDA):
  python ~/xterra/ops_kit/hil/onboard.py --policy ~/xterra/<...>/final.pt
"""
from __future__ import annotations

import argparse
import atexit
import collections
import csv
import json
import math
import os
import random
import runpy
import socket
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
XT = HERE.parents[1]
BENCH = XT / "sim2real_bench"
KIT = XT / "dark" / "sf28_full" / "sim"          # copykit with the measured leg curve (actuator_curve.py)
sys.path.insert(0, str(HERE))
import envelope  # noqa: E402
import hardware_limits  # noqa: E402
import organizer_parity  # noqa: E402
import physical_limits as PL  # noqa: E402
import realism  # noqa: E402
import surfaces  # noqa: E402
import wire  # noqa: E402
import gates  # noqa: E402
import world_events as WE  # noqa: E402
from pacing import (DELAY_FROM, MAX_CONSEC_DROPS, MAX_PAUSE_RETRIES, OVERRUN_MODES, PAUSE_WAIT_S,  # noqa: E402
                    REPLY_WAIT_S, DropLedger, LinkMonitor, PaceClock, SimClockDriver, format_latency,
                    latency_breakdown, latency_line, summarize_drops, wait_reply_resend, wait_target_reply,
                    write_latency_csv)
from session_log import SessionLog  # noqa: E402
from rclink import RCLink, limits_from_deploy_cfg  # noqa: E402
from sensors import Accelerometer, imu_quat, imu_tilt_deg, vib_from_speed  # noqa: E402

# HIL-local cases that extend the bench (organiser fail modes the public suite does not name)
HIL_EXTRA_CASES = {
    # Aerofreak's review of this policy: 3 falls on 25° within 3 s of start — a start-up problem
    "ramp25_stand": dict(track=6, secs=12, cmd="0:0,0", steer=True, kind="hold", v=0.0, t_cmd=0.0, ramp_deg=25.0),
    "ramp25_hold": dict(track=6, secs=16, cmd="2:2,0", steer=True, kind="hold", v=2.0, t_cmd=2.0, ramp_deg=25.0),
}
HIL_EXTRA_SUITE = ["ramp25_stand", "ramp25_hold"]

SENSOR_DT = 0.005
POLICY_DT = 0.02
# How long to keep asking a silent board for its handshake. A Pi 4 can spend half a minute importing torch
# and loading the policy, hence 60 s; HIL_PI_WAIT_S shortens it for tests of what happens when nothing answers.
PI_WAIT_S = float(os.environ.get("HIL_PI_WAIT_S", 60.0))
STEP_CSV_COLS = ("t", "wall_s", "x", "y", "z", "vx", "vy", "vz", "wx", "wy", "wz", "cmd_vx", "cmd_vy", "cmd_wz",
                 "cmd_src", "roll_deg", "pitch_deg", "yaw_deg", "pi_compute_ms", "round_trip_ms", "realtime_factor",
                 "t_sim_echo")
CAM_MODES = ("chase", "orbit", "free")
RX_TIMEOUT_S = 0.5
NO_CAP_S = 1e7                                   # "no time cap": runs until a fall or the window is closed


def setup_env() -> None:
    """The bench's sim/local.env settings, from this checkout (nothing is written to the kit or the bench)."""
    os.environ.setdefault("ORG_STARTER", str(XT / "dark"))
    os.environ.setdefault("ORG_TOOL_PKG", "xfarm")
    os.environ.setdefault("ORG_ROBOT_TAG", "dhav1w")
    os.environ.setdefault("ORG_SHADOW", str(XT / "ops_kit" / "runs" / "org_shadow"))
    os.environ.setdefault("MUJOCO_GL", "disable")
    for p in (KIT, XT / "xfarm", BENCH):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


# --------------------------------------------------------------------------------------------- sensors
def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(b):
    c, s = np.cos(b), np.sin(b)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class S2RSensors:
    """The s2r profile's sensor errors for one episode (its sampled P), at the 5 ms packet rate: gyro white noise +
    constant bias + random walk, IMU mounting tilt (orientation and gyro axes), encoder noise + quantisation, joint
    velocity noise, dropped frames (the previous frame held across 1..obs_drop_burst full 20 ms policy steps), and
    optional first-order IMU low-pass filtering."""

    def __init__(self, P: dict, seed: int = 0, imu_cutoff_hz: float = 0.0, **hw_kw):
        from sensors import HardwareIO
        self.P = P
        self.hw = HardwareIO(seed=seed, **hw_kw)
        self.r = np.random.default_rng([int(seed), 77])
        ta, tb = np.radians(np.asarray(P.get("tilt_bias_deg", [0.0, 0.0]), float))
        self.R_mis = _ry(tb) @ _rx(ta)
        self.k = SENSOR_DT / POLICY_DT
        self.steps_per_pol = max(1, int(round(POLICY_DT / SENSOR_DT)))
        self.p_drop = float(P.get("obs_dropout", 0.0))
        self.burst_max = max(1, int(P.get("obs_drop_burst", 1)))
        self.imu_cutoff_hz = max(0.0, float(imu_cutoff_hz))
        self.walk = np.zeros(3)
        self.last = None
        self.pkt = 0
        self.hold_pkts = 0
        self.filt_gyro = None
        self.filt_quat = None

    def apply(self, q, dq, quat_wxyz, gyro, accel_b=None, vib: float = 0.0):
        from sensors import _tilted
        P, r = self.P, self.r
        idx = self.pkt
        self.pkt += 1
        if self.last is not None:
            if self.hold_pkts > 0:
                self.hold_pkts -= 1
                return self.last
            if idx % self.steps_per_pol == 0 and r.random() < self.p_drop:
                b = int(r.integers(1, self.burst_max + 1))
                self.hold_pkts = b * self.steps_per_pol - 1
                return self.last
        self.walk += r.normal(0.0, float(P.get("gyro_walk", 0.0)) * math.sqrt(self.k), 3)
        g = self.R_mis @ np.asarray(gyro, float) + np.asarray(P.get("gyro_bias", 0.0)) + self.walk \
            + r.normal(0.0, float(P.get("gyro_noise", 0.0)), 3)
        quat = _tilted(np.asarray(quat_wxyz, float), self.R_mis)
        if self.imu_cutoff_hz > 0.0:
            rc = 1.0 / (2.0 * math.pi * self.imu_cutoff_hz)
            alpha = SENSOR_DT / (rc + SENSOR_DT)
            self.filt_gyro = g.copy() if self.filt_gyro is None else (self.filt_gyro + alpha * (g - self.filt_gyro))
            if self.filt_quat is None:
                self.filt_quat = quat.copy()
            else:
                q_in = -quat if float(np.dot(self.filt_quat, quat)) < 0.0 else quat
                qf = self.filt_quat + alpha * (q_in - self.filt_quat)
                self.filt_quat = qf / np.linalg.norm(qf)
            g, quat = self.filt_gyro, self.filt_quat.copy()
        qq = np.asarray(q, float) + r.normal(0.0, float(P.get("jpos_noise", 0.0)), 16)
        if float(P.get("jpos_quant", 0.0)) > 0:
            qq = np.round(qq / P["jpos_quant"]) * P["jpos_quant"]
        v = np.asarray(dq, float) + r.normal(0.0, float(P.get("jvel_noise", 0.0)), 16)
        qq, v, quat, g = self.hw.apply(qq, v, quat, g, accel_b=accel_b, vib=vib)
        self.last = (qq.astype(np.float32), v.astype(np.float32), quat, g.astype(np.float32))
        return self.last


# --------------------------------------------------------------------------------------------- the link
LINK = types.SimpleNamespace(pi="127.0.0.1", sensor_port=wire.SENSOR_PORT, target_port=wire.TARGET_PORT,
                             sensor_noise="s2r", profile="organiser", deploy_cfg={}, seed=0, view=False, cam="chase",
                             csv="", cmd_source="radio", clock="sim", lag_reanchor_ms=50.0, bus_delay_ms=2.0,
                             delay_from="pi", fixed_delay_ms=10.0, overrun="late", organiser_grass=False,
                             organiser_payload=False, events={}, case_pushes=[], case_payload=None,
                             slope_heading=0.0, s2r_overrides={}, rz_fields={},
                             imu_cutoff_hz=0.0, surface="none", settle_s=0.0, rc_link=False, rc_latency_ms=0.0,
                             rc_jitter_ms=0.0, rc_bits=11, rc_drop=0.0, hw_kw={}, realism="off",
                             act_lag_ms=0.0, act_jitter_ms=0.0, brake_model="mirror",
                             drive_model="p50", wheel_model="official", wheel_vnl=envelope.WHEEL_NO_LOAD,
                             supply_voltage=1.0, motor_strength_global=None, constants="check",
                             crr=0.0, ramp_deg=0.0,
                             kp_derate=False, thermal_derate=False,
                             thermal_tau_s=hardware_limits.THERMAL_TAU_S,
                             allow_inject_delay=False, allow_emu=False, execution=None,
                             sock=None, stats=None, session=None, pad=None, track=0,
                             cockpit_cmd_fn=None)


def _new_stats(expected_src: str = "radio", reanchor_ms: float = 50.0, noise: dict | None = None,
               clock_mode: str = "wall", bus_delay_ms: float = 2.0, rc_loss_expected: bool = False,
               delay_from: str = "pi"):
    return {"targets_received": 0, "compute_ms": [], "round_trip_ms": [], "stale_steps": 0, "steps": 0,
            "pi_dwell_ms": [], "delay_from": delay_from, "pi_timed_ticks": 0,
            "max_behind_ms": 0.0, "reanchor_threshold_ms": reanchor_ms, "reanchor_count": 0, "reanchor_total_ms": 0.0,
            "rc_loss_expected": rc_loss_expected, "rc_loss_packets": 0,
            "episodes": 0, "expected_src": expected_src, "src_counts": {}, "src_mismatch_packets": 0,
            "last_rx_mono": None, "max_rx_gap_ms": 0.0, "rx_timeouts": 0, "net_diag": None,
            "clock_mode": clock_mode, "sim_ticks": 0, "missed_sim_slots": 0, "dropped_ticks": 0,
            "obs_delay_active": False, "loop_jitter_ms": 0.0, "bus_delay_ms": bus_delay_ms,
            "noise": noise or {}, "abort_reason": None, "rig_fault": False,
            "max_temp_c": None, "inject_delay_ms": 0.0, "inject_every": 0,
            "rig": "pi", "brain_card_sha": "",
            "hud_warnings": []}


def _dump_net_diag(pi_ip: str) -> str:
    parts = []
    for cmd in (["arp", "-an"], ["ifconfig"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=2).stdout
            rel = [ln for ln in out.splitlines() if pi_ip in ln or ln.startswith(("en", "\tstatus:"))]
            parts.append(" | ".join(rel[:8]))
        except Exception:  # noqa: BLE001
            pass
    return "; ".join(p for p in parts if p)[:400]


def record_target_meta(st: dict, msg: wire.Targets, now_mono: float, pi_ip: str = "",
                       check_wall_gap: bool = True) -> None:
    src_name = wire.SRC_NAMES.get(msg.src, "unknown")
    st["src_counts"][src_name] = st["src_counts"].get(src_name, 0) + 1
    if src_name == "none" and st.get("rc_loss_expected"):
        st["rc_loss_packets"] += 1       # a modelled RC dropout: the stance fallback firing is the correct answer
    elif st.get("expected_src") and src_name != st["expected_src"]:
        st["src_mismatch_packets"] += 1
    if check_wall_gap and st["last_rx_mono"] is not None:
        gap_s = max(0.0, now_mono - st["last_rx_mono"])
        st["max_rx_gap_ms"] = max(st["max_rx_gap_ms"], gap_s * 1e3)
        if gap_s > RX_TIMEOUT_S:
            st["rx_timeouts"] += 1
            if st["net_diag"] is None and pi_ip:
                st["net_diag"] = _dump_net_diag(pi_ip)
    st["last_rx_mono"] = now_mono


def _stat(x):
    if not x:
        return None
    a = np.asarray(x, float)
    return {"median": round(float(np.median(a)), 3), "p99": round(float(np.percentile(a, 99)), 3),
            "max": round(float(a.max()), 3)}


def timing_summary(st=None) -> dict:
    st = st or LINK.stats or _new_stats()
    reasons = []
    # link_dead is a rig fault, not a policy validity failure — leave valid alone for that case
    if st["steps"] > 0 and st["targets_received"] == 0 and st.get("abort_reason") != "link_dead":
        reasons.append("no_target_packets")
    if st.get("src_mismatch_packets", 0) > 0:
        reasons.append(f"cmd_source_mismatch(expected={st.get('expected_src')}, observed={st.get('src_counts')})")
    if st.get("rx_timeouts", 0) > 0 and st.get("abort_reason") != "link_dead":
        reasons.append(f"rx_gap_exceeded_{int(RX_TIMEOUT_S * 1e3)}ms(max={st.get('max_rx_gap_ms', 0.0):.1f}ms)")
    return {"valid": len(reasons) == 0, "invalid_reasons": reasons,
            "abort_reason": st.get("abort_reason"),
            "rig_fault": bool(st.get("rig_fault")),
            "max_temp_c": st.get("max_temp_c"),
            "inject_delay_ms": float(st.get("inject_delay_ms") or 0.0),
            "inject_every": int(st.get("inject_every") or 0),
            "rig": str(st.get("rig") or "pi"),
            "brain_card_sha": str(st.get("brain_card_sha") or ""),
            # what brain actually answered: the lane stamp and any cross-lane merge compare these
            "handshake": st.get("handshake"),
            "clock_mode": st.get("clock_mode", "wall"),
            "sim_ticks": st.get("sim_ticks", 0),
            "missed_sim_slots": st.get("missed_sim_slots", 0),
            "dropped_ticks": st.get("dropped_ticks", 0),
            "obs_delay_active": bool(st.get("obs_delay_active", False)),
            "loop_jitter_ms": float(st.get("loop_jitter_ms", 0.0)),
            "motor_loop_hz": int(round(1.0 / SENSOR_DT)),
            "bus_delay_ms": float(st.get("bus_delay_ms", 2.0)),
            "act_lag_ms": float(st.get("act_lag_ms", 0.0)),
            "brake_model": st.get("brake_model", "mirror"),
            "drive_model": st.get("drive_model", "p50"),
            "wheel_model": st.get("wheel_model", "official"),
            "plant": st.get("plant", envelope.plant_name(st.get("drive_model", "p50"),
                                                         st.get("wheel_model", "official"))),
            "wheel_vnl": float(st.get("wheel_vnl", envelope.WHEEL_NO_LOAD)),
            "wheel_stall": float(st.get("wheel_stall", envelope.WHEEL_STALL)),
            "supply": st.get("supply", {"supply_voltage": 1.0, "motor_strength_global": 1.0, "torque_scale": 1.0}),
            "act_jitter_ms": float(st.get("act_jitter_ms", 0.0)),
            "crr": float(st.get("crr", 0.0)),
            "crr_breakdown": st.get("crr_breakdown", {"requested": 0.0, "from_model": 0.0, "added": 0.0}),
            "ramp": st.get("ramp", {"ramp_deg": 0.0}),
            "fall_deg": float(st.get("fall_deg", organizer_parity.FALL_DEG)),
            "constants": st.get("constants", {"ok": True}),
            "brief": st.get("brief", {}),
            "self_collision": st.get("self_collision", {"self_collided": False, "contacts": 0}),
            "kp_derate": st.get("kp_derate", {"enabled": False}),
            "thermal_derate": st.get("thermal_derate", {"enabled": False}),
            "hardware": st.get("hardware", {"realism": "off"}),
            "surface": st.get("surface", {"surface": "none"}),
            "settle": st.get("settle", {"settle_s": 0.0}),
            "rc_link": st.get("rc_link", {"enabled": False}),
            "expected_source": st.get("expected_src"), "observed_sources": dict(st.get("src_counts", {})),
            "src_mismatch_packets": st.get("src_mismatch_packets", 0),
            "rc_loss_packets": st.get("rc_loss_packets", 0),
            "max_rx_gap_ms": round(st.get("max_rx_gap_ms", 0.0), 1), "rx_timeouts": st.get("rx_timeouts", 0),
            "net_diag": st.get("net_diag"),
            "targets_received": st["targets_received"], "compute_ms": _stat(st["compute_ms"]),
            "over_20ms": int(sum(c > 20.0 for c in st["compute_ms"])), "round_trip_ms": _stat(st["round_trip_ms"]),
            "delay_from": st.get("delay_from", "rtt"), "pi_timed_ticks": st.get("pi_timed_ticks", 0),
            "pi_dwell_ms": _stat(st.get("pi_dwell_ms", [])),
            "stale_fraction": round(st["stale_steps"] / max(1, st["steps"]), 4),
            "mac_max_behind_ms": round(st["max_behind_ms"], 1),
            "reanchor_threshold_ms": round(st.get("reanchor_threshold_ms", 50.0), 1),
            "reanchor_count": st.get("reanchor_count", 0),
            "reanchor_total_ms": round(st.get("reanchor_total_ms", 0.0), 1),
            "noise": st.get("noise", {}),
            "link_ping": st.get("link_ping"),
            "realtime_factor": round(st["sim_s"] / st["wall_s"], 3) if st.get("wall_s") else None,
            "latency": latency_of(st),
            "payload": st.get("payload"),
            "torque_dwell": st.get("torque_dwell"),
            "mass_kg": st.get("mass_kg"),
            "s2r_applied": st.get("s2r_applied"),
            "rz": st.get("rz"),
            "realism": st.get("realism") or st.get("hardware"),
            "job": st.get("job")}


WALL_CLOCK_LATENCY = {"delay_from": "wall clock", "ticks": 0, "rig_free": False,
                      "note": "wall-clock mode: targets land when they reach the Mac, so the Ethernet hop and every "
                              "Mac stall are IN the applied delay; judge policies with --clock sim"}


def latency_of(st: dict) -> dict:
    """The run's applied delay split into REAL / EMU / MODEL / RIG parts (pacing.latency_breakdown)."""
    if st.get("clock_mode") == "wall":
        return WALL_CLOCK_LATENCY
    c = st.get("lat_cfg")
    if not c:
        return {"delay_from": st.get("delay_from", "pi"), "ticks": 0, "rig_free": True,
                "brain": str(st.get("rig") or "pi")}
    return latency_breakdown(st.get("lat_trace", []), c["delay_from"], c["policy_dt"], c["motor_dt"],
                             can_ms=c["can_ms"], fixed_ms=c["fixed_ms"],
                             drops=summarize_drops(st.get("lat_drops", []), c["wait_ms"]), obs_ms=c["obs_ms"],
                             rig=str(st.get("rig") or "pi"), card_sha=str(st.get("brain_card_sha") or ""))


def _overlay(t, pos, pos0, lin_vel, ang_vel, roll, pitch, yaw, radio_cmd, tgt, st, rtf, mj):
    """Judged + state HUD: motion, health, command path, Pi REAL, latency, factors."""
    if tgt is not None:
        cmd, src = tgt.cmd, wire.SRC_NAMES.get(tgt.src, "?")
        compute = f"{tgt.compute_ms:5.1f} ms"
        overrun = "OVER" if tgt.compute_ms > 20.0 else "ok"
    else:
        cmd, src, compute, overrun = radio_cmd, "radio (no Pi reply yet)", "-", "-"
    rtt = st["round_trip_ms"][-1] if st["round_trip_ms"] else float("nan")
    v = np.asarray(lin_vel, float)
    fall_deg = float(st.get("fall_deg", organizer_parity.FALL_DEG))
    rd, pd = math.degrees(roll), math.degrees(pitch)
    dist = float(np.hypot(*(pos[:2] - pos0[:2]))) if pos0 is not None else 0.0
    t100 = st.get("t100")
    cot = st.get("cot")
    sc = st.get("self_collision") or {}
    falls = st.get("fall_count", 0)
    track = st.get("track_name", getattr(LINK, "track", ""))
    temp = st.get("pi_temp_c")
    cms = list(st.get("compute_ms") or [])
    win = cms[-250:] if cms else []
    p50 = p99 = 0.0
    if win:
        arr = sorted(win)
        p50 = arr[len(arr) // 2]
        p99 = arr[max(0, int(0.99 * len(arr)) - 1)]
        pi_win = f"p50 {p50:.1f} / p99 {p99:.1f} ms"
    else:
        pi_win = "-"
    ex = getattr(LINK, "execution", None) or {}
    threads = ex.get("threads", st.get("threads", "-"))
    load_sim = ex.get("load_sim", st.get("load_sim", "-"))
    dwell = st.get("torque_dwell") or {}
    dwell_txt = "-"
    if dwell.get("active") or dwell.get("flag"):
        dwell_txt = f"{dwell.get('joint_group', '?')} {dwell.get('ms', dwell.get('max_ms', ''))} ms"
    rc_drops = int(st.get("rc_loss_packets", 0) or 0)
    dropped = int(st.get("dropped_ticks", 0) or 0)
    held = int(st.get("held_replies", st.get("stale_steps", 0)) or 0)
    rig_mode = getattr(LINK, "rig_mode", "subtract")
    rtt_note = "measured, subtracted" if rig_mode == "subtract" else "measured, included"
    real_ms = float(p50) if win else 0.0
    model_ms = float(getattr(LINK, "act_lag_ms", 0.0) or 0.0) + float(getattr(LINK, "bus_delay_ms", 0.0) or 0.0)
    lat_line = f"REAL {real_ms:.1f} + MODEL {model_ms:.1f} + RIG 0.0"
    preset = st.get("active_preset") or getattr(LINK, "active_preset", getattr(LINK, "profile", ""))
    digest = st.get("factor_digest") or getattr(LINK, "factor_digest", "") or "-"
    payload_on = "on" if (st.get("organiser_events") or {}).get("payload", {}).get("on") else "off"
    if st.get("rc_hold"):
        src = "RF miss — holding stick"
    rows = [
        ("track", f"{track}"),
        ("time", f"{t:7.1f} s"),
        ("vx / cmd", f"{v[0]:+6.2f} / {cmd[0]:+6.2f} m/s"),
        ("vy / cmd", f"{v[1]:+6.2f} / {cmd[1]:+6.2f} m/s"),
        ("yaw rate / cmd", f"{ang_vel[2]:+6.2f} / {cmd[2]:+6.2f} rad/s"),
        ("roll (to 70)", f"{rd:+6.1f}  ({fall_deg - abs(rd):4.1f} deg left)"),
        ("pitch (to 70)", f"{pd:+6.1f}  ({fall_deg - abs(pd):4.1f} deg left)"),
        ("yaw / height", f"{math.degrees(yaw):+6.1f} deg / {pos[2]:5.3f} m"),
        ("distance / t100", f"{dist:6.1f} m / {t100 if t100 is not None else '-'}"),
        ("CoT / falls / selfcol", f"{cot if cot is not None else '-'} / {falls} / {sc.get('contacts', 0)}"),
        ("torque dwell", dwell_txt),
        ("command from", src),
        ("RC drops", f"{rc_drops}  (RF miss → hold)"),
        ("Pi compute", f"{compute}  [{overrun}]"),
        ("Pi window", pi_win),
        ("threads / load_sim", f"{threads} / {load_sim}"),
        ("Pi temp", (f"{st['max_temp_c']:.0f} C" if isinstance(st.get("max_temp_c"), (int, float))
                     else (f"{temp:.0f} C" if isinstance(temp, (int, float)) else "-"))),
        ("latency", lat_line),
        ("round trip (RIG)", f"{rtt:5.1f} ms  ({rtt_note} / not applied)"),
        ("dropped / held", f"{dropped} / {held}"),
        ("preset / digest", f"{preset} / {digest}"),
        ("payload", payload_on),
        ("real-time", f"x{rtf:4.2f}" + ("  (sim paused/slow)" if rtf < 0.95 else "")),
    ]
    warns = st.get("hud_warnings") or []
    if warns:
        rows.append(("WARN", "; ".join(warns[:2])))
    return (mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_TOPLEFT,
            "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows))


class View:
    """Passive viewer with a camera that follows the robot. F6 cycles the camera mode:
    chase  - behind and above, turning with the robot's heading (mouse: zoom / tilt);
    orbit  - follows the robot, the mouse turns the view freely around it;
    free   - the mouse has the camera entirely (no following).
    F7 cycles --cycle presets (takes effect at next restart / teleport)."""
    KEY_CYCLE = 295                              # GLFW F6; the letters are the viewer's own toggles
    KEY_PRESET = 296                             # GLFW F7

    def __init__(self, model, data, mode="chase"):
        import mujoco as mj
        from mujoco import viewer as mjv
        self.mj, self.mode, self.yaw, self.n, self.reset = mj, mode, None, 0, 100
        self.v = mjv.launch_passive(model, data, key_callback=self._key)
        print(f"[hil] camera '{mode}' (F6 in the window cycles {' / '.join(CAM_MODES)}; F7=preset)",
              flush=True)

    def _key(self, key):
        if key == self.KEY_CYCLE:
            self.mode = CAM_MODES[(CAM_MODES.index(self.mode) + 1) % len(CAM_MODES)]
            self.yaw = None
            print(f"[hil] camera '{self.mode}'", flush=True)
        elif key == self.KEY_PRESET:
            from cockpit import next_preset
            nxt = next_preset(LINK)
            if nxt:
                print(f"[hil] F7 -> {nxt} (at next restart)", flush=True)

    def update(self, pos, yaw, texts) -> bool:
        # Set every frame: the viewer resets camera settings made before its window is up.
        v, mj = self.v, self.mj
        self.n += 1
        with v.lock():
            if self.mode != "free":
                v.cam.type = mj.mjtCamera.mjCAMERA_FREE
                if self.n <= self.reset:         # first 2 s; after that zoom / tilt are the mouse's
                    v.cam.distance, v.cam.elevation = 4.0, -30.0
                v.cam.lookat[:] = pos
            if self.mode == "chase":             # heading smoothed over ~0.3 s
                self.yaw = yaw if self.yaw is None else self.yaw + 0.06 * math.remainder(yaw - self.yaw, 2 * math.pi)
                v.cam.azimuth = math.degrees(self.yaw)
        if self.n % 5 == 0:                      # 10 Hz is plenty to read; set_texts takes the lock itself
            v.set_texts(texts())
        v.sync()
        return v.is_running()

    def close(self):
        self.v.close()


def _apply_pi_pad_teleport(m):
    """Y/X/B on the Pi Xbox (Targets.pad_bits) -> same track teleport as Mac-pad edges."""
    bits = int(getattr(m, "pad_bits", -1.0) or -1.0)
    if bits <= 0 or LINK.stats is None:
        return
    from cockpit import names_for_link
    names = names_for_link(LINK)
    n = max(1, len(names))
    track = int(getattr(LINK, "track", 0) or 0)
    if bits & wire.PAD_Y:
        track = (track + 1) % n
        LINK.track = track
        LINK.stats["hud_warnings"] = [f"teleport -> {names[track]}"]
        LINK.stats["teleport"] = track
    elif bits & wire.PAD_X:
        track = (track - 1) % n
        LINK.track = track
        LINK.stats["hud_warnings"] = [f"teleport -> {names[track]}"]
        LINK.stats["teleport"] = track
    elif bits & wire.PAD_B:
        LINK.stats["hud_warnings"] = [f"restart {names[track % n]}"]
        LINK.stats["teleport"] = track % n


def hil_rollout(model, data, rt, idx, segs, pushes=(), driver=None, dash=False, lane_half=2.5, stop_s=6.0,
                cmd_fn=None, on_step=None, log=True, s2r=None):
    """sim2real_bench/s2r_rollout.rollout with the policy block replaced by the Pi. Same signature and Log."""
    from copykit.orgsim import _mods, _rpy, Log, TILT_FALL
    from cockpit import names_for_link, organiser_events
    m = _mods()
    mj, E, drv = m["mujoco"], m["E"], m["drv"]
    NUM_JOINTS = E.NUM_JOINTS
    sim_dt = model.opt.timestep
    decimation = max(1, int(round(rt.policy_dt / sim_dt)))
    sensor_every = max(1, int(round(SENSOR_DT / sim_dt)))
    duration = float(sum(s[0] for s in segs))
    max_steps = int(duration / sim_dt)
    if getattr(LINK, "cockpit_cmd_fn", None) is not None:
        cmd_fn = LINK.cockpit_cmd_fn
    secs = duration if duration < NO_CAP_S else 30.0
    events = getattr(LINK, "events", None) or {}
    case_pushes = list(getattr(LINK, "case_pushes", None) or [])
    # the organiser profile's own push / payload draws. Asking for the grass lanes with --surface must not
    # drag the pushes along with it: that is the coupling this surface used to have in the other direction.
    organiser_cond = LINK.profile == "organiser" and not pushes
    _, pinfo = organiser_events(LINK.seed, secs)
    pushes = WE.pushes_for_episode(events, LINK.seed, secs, organiser=organiser_cond,
                                   case_pushes=case_pushes + list(pushes))
    names = names_for_link(LINK)
    if LINK.stats is not None:
        LINK.stats["organiser_events"] = {"pushes": pushes, "payload": pinfo}
        LINK.stats["track_name"] = names[int(getattr(LINK, "track", 0)) % max(1, len(names))]
        LINK.stats["fall_deg"] = organizer_parity.FALL_DEG
        LINK.stats.setdefault("hud_warnings", [])
        LINK.stats.setdefault("fall_count", 0)
        LINK.stats.setdefault("active_preset", getattr(LINK, "active_preset", LINK.profile))
        LINK.stats.setdefault("factor_digest", getattr(LINK, "factor_digest", ""))
    pos_mask = np.array([k == "position" for k in rt.per_joint_kind], dtype=bool)
    qpos_idx_arr = np.asarray(idx.qpos_idx, dtype=int)
    dof_idx_arr = np.asarray(idx.dof_idx, dtype=int)
    # --- their reset, verbatim
    mj.mj_resetData(model, data)
    data.qpos[idx.floating_base_qadr + 2] = rt.spawn_z
    qadr = idx.floating_base_qadr
    data.qpos[qadr + 3] = 1.0; data.qpos[qadr + 4] = 0.0; data.qpos[qadr + 5] = 0.0; data.qpos[qadr + 6] = 0.0
    for i in range(NUM_JOINTS):
        data.qpos[idx.qpos_idx[i]] = rt.default_joint_pos[i]
    mj.mj_forward(model, data)
    # eval-day ground first, so the s2r profile's friction/rolling scales land on top of it
    if getattr(LINK, "organiser_grass", False) or LINK.surface == "organiser":
        surf = surfaces.apply_organiser_grass(model, seed=LINK.seed)
    else:
        surf = surfaces.apply_surface(model, LINK.surface, seed=LINK.seed)
    if surf.get("surface") not in (None, "none"):
        if "rolling" in surf:
            print(f"[hil] ground: {surf['surface']}, mu {surf['mu']}, rolling {surf['rolling']}, "
                  f"contact tc {surf['solref_tc']} s"
                  + (f" ({surf.get('note', '')})" if surf.get("note") else ""), flush=True)
        else:
            print(f"[hil] ground: {surf['surface']}, mu {surf['mu']}", flush=True)
    pl = WE.payload_for_episode(events, pinfo, bool(getattr(LINK, "organiser_payload", False)),
                                case_payload=getattr(LINK, "case_payload", None))
    payload_info = WE.apply_payload(model, *pl) if pl else None
    if LINK.stats is not None:
        LINK.stats["payload"] = payload_info
    if pushes or payload_info is not None:
        push_s = (f"push {pushes[0][1][1]:+.0f} N x {pushes[0][2]:g} s at t={pushes[0][0]:.1f}s"
                  if pushes else "no push")
        print(f"[hil] events: {push_s}; payload {payload_info}; organiser draw {pinfo}", flush=True)
    # stack: drive → wheel → brake → thermal. Settle clips through rt.actuator, so this must precede it.
    joint_names = list(getattr(rt.actuator, "names", None) or getattr(rt, "joint_names", []))
    const_report = organizer_parity.compare_deploy(LINK.deploy_cfg, joint_names)
    if not const_report["ok"]:
        print(f"[hil] WARNING: deploy.yaml diverges from dhav1w_constants on {len(const_report['mismatches'])} "
              f"fields (final eval uses dhav1w by default): "
              f"{const_report['mismatches'][:3]}{'...' if len(const_report['mismatches']) > 3 else ''}", flush=True)
    else:
        print(f"[hil] deploy.yaml matches dhav1w_constants on the {const_report['checked']} fields the final "
              f"eval will fix", flush=True)
    drive = envelope.apply_drive(rt, LINK.drive_model)
    if drive["drive_model"] != "p50":
        print(rt.actuator.describe(), flush=True)
    wheel = envelope.apply_wheel(rt, LINK.wheel_model, getattr(LINK, "wheel_vnl", None))
    if wheel["wheel_model"] != "official":
        print(rt.actuator.describe(), flush=True)
    # motor_strength_global: a profile that draws its own common strength gets that draw pinned (below, at
    # begin_episode); any other profile, and profile off, takes it on the torque envelope with the bus voltage
    s2r_cfg = getattr(s2r, "cfg", None) if s2r is not None else None
    msg = getattr(LINK, "motor_strength_global", None)
    msg_in_profile = msg is not None and isinstance(s2r_cfg, dict) and "motor_strength_global" in s2r_cfg
    supply = envelope.apply_supply(rt, getattr(LINK, "supply_voltage", 1.0),
                                   1.0 if (msg is None or msg_in_profile) else float(msg))
    if msg_in_profile:
        supply["motor_strength_global"] = float(msg)
        supply["torque_scale"] = supply["supply_voltage"] * float(msg)
    if supply["torque_scale"] != 1.0:
        print(f"[hil] supply: torque envelope x{supply['torque_scale']:.3f} (voltage x{supply['supply_voltage']:g}, "
              f"common motor strength x{supply['motor_strength_global']:g}); wheel no-load unchanged", flush=True)
    plant = envelope.plant_name(drive["drive_model"], wheel["wheel_model"])
    print(f"[hil] plant: {plant} (legs {drive['drive_model']}; wheels {wheel['wheel_model']}: stall "
          f"{wheel['wheel_stall']:g} N.m, no-load {wheel['wheel_vnl']:g} rad/s absolute)"
          + ("" if plant == "p50" else " — NOT the measured robot; do not read a readiness verdict from this run"),
          flush=True)
    brake = envelope.apply(rt, LINK.brake_model)
    if hasattr(rt.actuator, "describe") and (brake.get("wheels") or brake["brake_model"] != "mirror"):
        print(rt.actuator.describe(), flush=True)
    thermal = hardware_limits.wrap_thermal(rt.actuator, LINK.thermal_derate, tau_s=LINK.thermal_tau_s)
    if thermal is not rt.actuator:
        rt.actuator = thermal
        print(thermal.describe(), flush=True)
    else:
        thermal = None
    jl_derate = hardware_limits.derate_from_model(model, mj, joint_names, apply=LINK.kp_derate)
    if LINK.kp_derate:
        print(f"[hil] joint-limit kp derate on: soft limits at {hardware_limits.SOFT_LIMIT_FACTOR:g} of range, "
              f"kp -> {hardware_limits.KP_FLOOR:g} at the hard stop", flush=True)
    selfcol = hardware_limits.SelfCollisionMonitor(model, mj)
    ramp_meta = {"ramp_deg": 0.0}
    wheel_dofadr = organizer_parity.find_wheel_dofadr(model, mj, joint_names)
    rz = None
    rz_fields = getattr(LINK, "rz_fields", None) or {}
    if rz_fields:
        from rz_adapter import DriveRealism
        wheel_mask = [k == "velocity" for k in rt.per_joint_kind]
        rz = DriveRealism(rz_fields, model, wheel_mask, LINK.seed, policy_dt=rt.policy_dt)
        if LINK.stats is not None:
            LINK.stats["rz"] = rz.describe()
    if s2r is not None:
        ov = dict(getattr(LINK, "s2r_overrides", None) or {})
        ov.pop("motor_strength_global", None)      # not an episode parameter: handled as a range pin / supply scale
        if not hasattr(s2r, "_hil_cfg0"):
            s2r._hil_cfg0 = s2r.cfg                # the profile's own table, restored every episode
        s2r.cfg = s2r._hil_cfg0
        if msg_in_profile:
            # same number of RNG draws as the unpinned profile, so every other parameter keeps its value
            s2r.cfg = dict(s2r._hil_cfg0, motor_strength_global=(float(msg), float(msg)))
        if s2r.cfg and "obs_delay_ms" in s2r.cfg:
            # command to motor + sensor age stays within the delay cap; a pinned obs_delay_ms still wins below
            obs_cap = PL.sensor_age_cap_ms(LINK.bus_delay_ms, LINK.act_lag_ms,
                                           LINK.fixed_delay_ms if LINK.delay_from == "fixed" else 0.0)
            clipped = PL.clip_range(s2r.cfg["obs_delay_ms"], obs_cap)
            if clipped != s2r.cfg["obs_delay_ms"]:
                s2r.cfg = dict(s2r.cfg, obs_delay_ms=clipped)
                if LINK.stats is not None and "sensor_age_clip" not in LINK.stats:
                    LINK.stats["sensor_age_clip"] = {"profile_ms": s2r._hil_cfg0["obs_delay_ms"], "cap_ms": obs_cap}
                    print(f"[hil] sensor age drawn up to {obs_cap:g} ms, not the profile's "
                          f"{s2r._hil_cfg0['obs_delay_ms']} (MODEL: command to motor + sensor age stays within "
                          f"{PL.lim('delay_ms'):g} ms)", flush=True)
        s2r.overrides = dict(ov)
        s2r.begin_episode(model, idx, rt, data.time, sim_dt, decimation)
        if ov and LINK.stats is not None:
            def _j(v):
                a = np.asarray(v)
                return a.tolist() if a.ndim else float(a)
            LINK.stats["s2r_applied"] = {k: _j(s2r.P[k]) for k in ov if k in s2r.P}
    s2r_on = s2r is not None and s2r.active
    # Rolling resistance is modelled once. dhav1w.xml already gives every wheel condim-6 rolling friction
    # (0.01 m = CRR 0.116 at r 0.086, the evaluator's own grass number), and the surface and the profile's
    # rolling_scale have just scaled it, so --crr tops that total up instead of adding a second copy.
    crr = organizer_parity.crr_budget(model, LINK.crr, wheel_geoms=surfaces.wheel_geom_ids(model))
    if crr["total"] > 0:
        print(f"[hil] rolling resistance: CRR {crr['total']:g} total = {crr['from_model']:g} already in the "
              f"wheels + {crr['added']:g} added by --crr {crr['requested']:g} "
              f"(evaluator default {organizer_parity.CRR_EVAL:g})", flush=True)
    # kp is read from rt by the plain PD path and from the s2r object by the profile path (which sets its own, with
    # the episode's kp_scale folded in, during begin_episode), so hold whichever baseline the derate will scale
    base_kp = np.asarray(rt.kp, dtype=np.float64).copy()
    s2r_base_kp = np.asarray(s2r.kp, dtype=np.float64).copy() if (s2r_on and hasattr(s2r, "kp")) else None
    targets = rt.default_joint_pos.copy()
    for i in range(NUM_JOINTS):
        if rt.per_joint_kind[i] == "velocity":
            targets[i] = 0.0
    ctrl_targets = targets.astype(np.float64)
    if s2r_on:
        s2r.reset_runtime(0, ctrl_targets)

    # the robot has been standing on its pad, not spawned at the exact stance angles (imp.txt line 16)
    settle = {"settle_s": 0.0, "sag_rad": 0.0}
    if LINK.settle_s > 0:
        t_keep, q_spawn = data.time, data.qpos[qpos_idx_arr].copy()
        for _ in range(int(round(LINK.settle_s / sim_dt))):
            q_s, dq_s = data.qpos[qpos_idx_arr], data.qvel[dof_idx_arr]
            des_s = np.where(pos_mask, rt.kp * (ctrl_targets - q_s) + rt.kd * (-dq_s), rt.kd * (ctrl_targets - dq_s))
            tau_s = rt.actuator.clip(des_s, dq_s)[0]
            for i in range(NUM_JOINTS):
                if idx.act_idx[i] >= 0 and np.isfinite(tau_s[i]):
                    data.ctrl[idx.act_idx[i]] = tau_s[i]
            mj.mj_step(model, data)
        sag = float(np.abs(data.qpos[qpos_idx_arr] - q_spawn)[pos_mask].max())
        data.time = t_keep
        mj.mj_forward(model, data)
        settle = {"settle_s": round(float(LINK.settle_s), 3), "sag_rad": round(sag, 5)}
        print(f"[hil] stood on the pad for {LINK.settle_s:g} s first: legs sag {sag:.4f} rad", flush=True)

    # slope AFTER the flat-pad settle: on eval day the robot is zeroed on flat, then placed on the course
    if LINK.ramp_deg:
        # The floor IS the slope: gravity tilts, the robot stays standing on the floor as it stood, and the IMU
        # reports the slope angle (sensors.imu_quat). The body is not pitched: that set it level to gravity,
        # nose into the floor, and dropped it onto the slope, a start no robot on a ramp has.
        ramp_meta = organizer_parity.apply_slope_gravity(
            model, LINK.ramp_deg, heading_rad=float(getattr(LINK, "slope_heading", 0.0) or 0.0))
        print(f"[hil] slope gravity {LINK.ramp_deg:g} deg; g = {ramp_meta['gravity']}; the IMU reads the slope "
              f"(tilt {imu_tilt_deg(data.xquat[idx.base_id], model.opt.gravity):.1f} deg from gravity)", flush=True)
        # A slope only holds a robot when the grip is there. The surface draw (patchy grass, per-wheel spread)
        # and the profile's friction scale can leave patches under tan(slope), where nothing can stand. A
        # stress job (--allow-stress) keeps whatever floor it asked for.
        grip = ({"mu_floor": None, "raised": 0, "lowest_mu": None, "skipped": "stress job"}
                if getattr(LINK, "stress_job", False) else surfaces.slope_grip_floor(model, LINK.ramp_deg))
        ramp_meta["grip"] = grip
        if grip["raised"]:
            print(f"[hil] slope grip: {grip['raised']} ground/wheel geom(s) of the world (every track is tilted, "
                  f"not only this lane) were below mu {grip['mu_floor']:g} (1.3 x tan {abs(LINK.ramp_deg):g} deg; "
                  f"lowest {grip['lowest_mu']:g}) and were set to it: below that any robot slides", flush=True)

    # --- the link
    if LINK.stats is None:
        LINK.stats = _new_stats()
    st = LINK.stats
    st["episodes"] += 1
    loop_jit_ms = float(s2r.P.get("loop_jitter_ms", 0.0)) if s2r_on else 0.0
    st["obs_delay_active"] = bool(s2r_on and s2r.obs_delay_on)
    st["loop_jitter_ms"] = loop_jit_ms
    st["surface"] = surf
    st["settle"] = settle
    if LINK.sock is None:
        LINK.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        LINK.sock.bind(("0.0.0.0", LINK.target_port))
        LINK.sock.setblocking(False)
    sock = LINK.sock
    pi = (socket.gethostbyname(LINK.pi), LINK.sensor_port)
    run_id = random.randint(1, (1 << 31) - 1)
    newest = wire.Newest()
    seq = {"s": 0, "r": 0}
    def build_sensors():
        """This episode's sensor stack, from whatever hardware flags are in force now."""
        if LINK.sensor_noise == "s2r":
            return (S2RSensors(s2r.P, LINK.seed, imu_cutoff_hz=LINK.imu_cutoff_hz, **LINK.hw_kw)
                    if s2r_on else None)
        from sensors import SensorModel
        return SensorModel(LINK.sensor_noise, LINK.deploy_cfg, seed=LINK.seed,
                           imu_cutoff_hz=LINK.imu_cutoff_hz, **LINK.hw_kw)

    sens = build_sensors()
    LINK.hw_rebuild = False
    accel = Accelerometer(gravity=model.opt.gravity)     # reads the tilted gravity of a --ramp-deg slope

    def imu_extras(rot):
        """(accelerometer reading in body axes, ride roughness 0..1) for this frame."""
        v_b = np.asarray(drv.root_link_lin_vel_b(data, idx.base_id, rot), float)
        return accel.frame(data.time, rot @ v_b, rot), vib_from_speed(v_b)

    def sensors_now():
        if s2r_on and s2r.obs_delay_on and len(s2r.snaps) > 0:
            qd_, vd_, quat_, w_ = s2r.delayed()
            q = qd_.astype(np.float32)
            dq = vd_.astype(np.float32)
            quat = quat_.copy()
            rot = drv._rot_from_quat(quat_)
            gyro = (rot.T @ w_).astype(np.float32)
        else:
            q = data.qpos[qpos_idx_arr].astype(np.float32)
            dq = data.qvel[dof_idx_arr].astype(np.float32)
            quat = data.xquat[idx.base_id].copy()
            rot = drv._rot_from_quat(quat)
            gyro = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
        # the IMU measures gravity, not the floor: on a tilted-gravity slope it reads the slope angle
        quat = imu_quat(quat, model.opt.gravity)
        if rz is not None:
            q = np.asarray(rz.encoder(q), np.float32)
        if sens is None:
            return q, dq, quat, gyro
        acc_b, vib = imu_extras(rot)
        return sens.apply(q, dq, quat, gyro, accel_b=acc_b, vib=vib)

    use_sim_clock = LINK.clock == "sim"
    rad_mode = wire.CMD_MODE_STICK if LINK.cmd_source == "stick" else wire.CMD_MODE_RADIO
    rc = (RCLink(limits_from_deploy_cfg(LINK.deploy_cfg), latency_ms=LINK.rc_latency_ms,
                 jitter_ms=LINK.rc_jitter_ms, bits=LINK.rc_bits, drop_prob=LINK.rc_drop, seed=LINK.seed)
          if LINK.rc_link else None)
    if rc is not None:
        print(f"[hil] pilot link: {LINK.rc_latency_ms:g} +-{LINK.rc_jitter_ms:g} ms, {LINK.rc_bits}-bit channels, "
              f"{LINK.rc_drop * 100:.2f} %/frame loss at the line", flush=True)
    x_start = float(data.xpos[idx.base_id][0])

    def send_sensors(flags: int = 0, *, new_tick: bool = True, packet: bytes | None = None) -> tuple[int, bytes]:
        """Send a sensor tick. With new_tick=False, resend `packet` (same tick id) after a pause."""
        if not new_tick:
            if packet is None:
                raise ValueError("resend requires packet")
            sock.sendto(packet, pi)
            return seq["s"], packet
        seq["s"] += 1
        packet = wire.pack(wire.Sensors(run_id, seq["s"], time.perf_counter(), *sensors_now(),
                                        t_sim=float(data.time), flags=flags))
        sock.sendto(packet, pi)
        return seq["s"], packet

    def send_radio(c3):
        if rc is not None:
            c3 = rc.tick(float(data.time), c3, dist_m=abs(float(data.xpos[idx.base_id][0]) - x_start))
            if c3 is None:
                return                  # no frame reached the robot: the onboard RC-loss path takes over
        seq["r"] += 1
        payload = np.zeros(3, np.float32) if rad_mode == wire.CMD_MODE_STICK else np.asarray(c3, np.float32)
        sock.sendto(wire.pack(wire.Radio(run_id, seq["r"], np.concatenate([payload, np.zeros(3, np.float32)]),
                                         mode=rad_mode)), pi)

    pi_handshake = {"msg": None}

    def recv(track_meta: bool = True, expect_run_id: int | None = None):
        exp = run_id if expect_run_id is None else expect_run_id
        got = None
        while True:
            try:
                b = sock.recv(2048)
            except (BlockingIOError, InterruptedError):
                return got
            msg = wire.unpack(b)
            if isinstance(msg, wire.Handshake):
                pi_handshake["msg"] = msg
                continue
            if isinstance(msg, wire.Targets) and msg.run_id == exp and (not track_meta or newest.accept(msg)):
                got = msg
                if track_meta:
                    st["targets_received"] += 1
                    st["compute_ms"].append(msg.compute_ms)
                    st["round_trip_ms"].append((time.perf_counter() - msg.t_echo) * 1e3)
                    record_target_meta(st, msg, time.monotonic(), pi[0], check_wall_gap=not use_sim_clock)

    # Connectivity check on run_id=0: verifies onboard.py is reachable WITHOUT stepping the policy or sensor RNG!
    # Handshake cmd[0]/cmd[1] advertise --inject-delay-ms / --every when the Pi has them on.
    hs_flags = ((wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ) if use_sim_clock else 0) | wire.FLAG_WANT_BRAIN
    hs_seq = 0
    t_wait = time.monotonic()
    hs_msg = None
    while True:
        hs_msg = recv(track_meta=False, expect_run_id=0)
        if hs_msg is not None:
            break
        if time.monotonic() - t_wait > PI_WAIT_S:
            raise SystemExit(f"[hil] no answer from the Pi at {pi[0]}:{pi[1]} in {PI_WAIT_S:.0f} s "
                             "(is onboard.py running there?)")
        hs_seq += 1
        sock.sendto(wire.pack(wire.Sensors(0, hs_seq, time.perf_counter(), rt.default_joint_pos,
                                           np.zeros(NUM_JOINTS, np.float32), np.array([1.0, 0.0, 0.0, 0.0]),
                                           np.zeros(3, np.float32), flags=hs_flags)), pi)
        time.sleep(SENSOR_DT)
    inj_ms = float(hs_msg.cmd[0]) if hs_msg is not None and hs_msg.cmd is not None else 0.0
    inj_every = int(round(float(hs_msg.cmd[1]))) if hs_msg is not None and hs_msg.cmd is not None else 0
    st["inject_delay_ms"] = max(0.0, inj_ms)
    st["inject_every"] = max(0, inj_every)
    if st["inject_delay_ms"] > 0.0 and not getattr(LINK, "allow_inject_delay", False):
        raise SystemExit(
            f"[hil] REFUSING: Pi advertises --inject-delay-ms {st['inject_delay_ms']:g} (every "
            f"{st['inject_every']}). Turn injection off on the Pi before a scored run, or pass "
            f"--allow-inject-delay for a diagnostic-only session.")
    # An emulated brain says so in its handshake. Its compute is a replay of a board's measurement, so the run
    # screens policies and cannot be a readiness verdict: it is opt-in for the same reason injection is.
    hs = pi_handshake["msg"]
    st["rig"] = (hs.rig if hs is not None and getattr(hs, "rig", "") else "pi")
    st["brain_card_sha"] = (hs.card_sha if hs is not None else "")
    if st["rig"] == "emu" and not getattr(LINK, "allow_emu", False):
        raise SystemExit(
            f"[hil] REFUSING: the brain at {pi[0]} is an EMULATOR replaying timing card "
            f"{st['brain_card_sha'][:12]}…, not a board. Its compute is a board's past measurement of this "
            f"policy, so the run screens policies and is not a readiness verdict. Pass --allow-emu to accept "
            f"that, or point --pi at a board.")
    if st["rig"] == "emu":
        print(f"[hil] EMULATED BRAIN accepted (--allow-emu): compute replayed from card "
              f"{st['brain_card_sha'][:12]}… on {getattr(hs, 'machine', '') or '?'}. SCREENING ONLY.", flush=True)
    # v4 handshake check: only when job.execution is present (legacy jobs skip).
    exec_block = getattr(LINK, "execution", None)
    refuse = wire.check_execution(pi_handshake["msg"], exec_block)
    if refuse:
        raise SystemExit(f"[hil] REFUSING handshake: {refuse}")
    if pi_handshake["msg"] is not None:
        st["handshake"] = {
            "policy_sha256": pi_handshake["msg"].policy_sha256,
            "threads": pi_handshake["msg"].threads,
            "load_sim": pi_handshake["msg"].load_sim,
            "brain_machine": hs.machine,
            "brain_python": hs.python,
            "brain_torch": hs.torch_version,
            "rig": st["rig"],
            "card_sha256": st["brain_card_sha"],
        }
    while recv(track_meta=False, expect_run_id=0) is not None:
        pass
    st["last_rx_mono"] = time.monotonic()
    mode_lbl = "sim-clock lock-step" if use_sim_clock else "wall-clock real time"
    print(f"[hil] Pi {pi[0]} answered after {time.monotonic() - t_wait:.1f} s; {mode_lbl} from here", flush=True)

    viewer = View(model, data, LINK.cam) if LINK.view else None
    last_tgt = None
    pending_wall_msg = None
    pending_wall_due = 0.0
    pos0 = pos_prev = None                       # distance origin: reset when the track places the robot
    rtf_win = collections.deque(maxlen=50)       # (wall, sim) over the last second of control steps
    csv_f = csv_w = None
    if LINK.csv:
        csv_f = open(LINK.csv, "w", newline="")
        csv_w = csv.writer(csv_f)
        csv_w.writerow(STEP_CSV_COLS)

    edges = np.cumsum([s[0] for s in segs])
    L = {k: [] for k in ("t", "base_pos", "true_lin_vel_b", "true_ang_vel_b", "true_rpy", "cmd", "action_raw", "obs_q",
                         "true_dq", "tau_ratio", "tau")}
    term = "completed" if dash else "timeout"
    dwell_ratio: list = []
    # What the robot weighs while it drives. The drive world saves model.body_subtreemass, a number MuJoCo fixes
    # when the model is built: it still counts the 10 kg payload box when the box is switched off and misses the
    # profile's mass offset, so cost of transport was divided by the wrong mass.
    robot_bodies = np.flatnonzero(model.body_rootid == model.body_rootid[idx.base_id])
    mass_sum, mass_n = 0.0, 0
    stop_at = None
    tgt_sim_t = None
    step = 0
    sim0 = data.time
    pacer = PaceClock(sim0=sim0, reanchor_ms=LINK.lag_reanchor_ms)
    sim_drv = (SimClockDriver(sim_dt=sim_dt, policy_dt=rt.policy_dt, sim0=sim0, motor_dt=SENSOR_DT,
                              bus_delay_ms=LINK.bus_delay_ms, loop_jitter_ms=loop_jit_ms, seed=LINK.seed,
                              pipeline_ms=LINK.act_lag_ms, act_jitter_ms=LINK.act_jitter_ms,
                              delay_from=LINK.delay_from, fixed_delay_ms=LINK.fixed_delay_ms,
                              overrun=getattr(LINK, "overrun", "late"), rig=str(st.get("rig") or "pi"))
               if use_sim_clock else None)
    # the Pi's own timing is asked for in every mode: it is what splits each tick's delay into its parts
    tick_flags = wire.FLAG_SIM_CLOCK | wire.FLAG_TICK_REQ | wire.FLAG_WANT_DWELL
    reply_wait_s = PAUSE_WAIT_S if use_sim_clock and LINK.delay_from in ("pi", "fixed") else REPLY_WAIT_S[LINK.delay_from]
    drops = DropLedger(reply_wait_s)
    act_lag_s = max(0.0, float(LINK.act_lag_ms) * 1e-3)   # wall-clock path: the same wait, in sim seconds
    # The handshake stamp is stale by the time the window exists. Start the link timer here.
    st["last_rx_mono"] = time.monotonic()
    consec_drops = 0
    cmd_vel = np.zeros(3, dtype=np.float32)
    pos = data.xpos[idx.base_id].copy()
    lin_vel = np.zeros(3, dtype=np.float32)
    ang_vel = np.zeros(3, dtype=np.float32)
    roll = pitch = yaw = 0.0
    wall_start = pacer.wall_start

    def _eval_cmd_at(sim_t_val: float, pos_val: np.ndarray, yaw_val: float) -> tuple[np.ndarray, bool]:
        nonlocal stop_at
        k = int(np.searchsorted(edges, sim_t_val, side="right"))
        vx, wz = (0.0, 0.0) if k >= len(segs) else (float(segs[k][1]), float(segs[k][2]))
        vy = float(segs[k][3]) if k < len(segs) and len(segs[k]) > 3 else 0.0
        if dash and stop_at is None and pos_val[0] >= 100.0:
            stop_at = sim_t_val
        if stop_at is not None:
            vx, wz, vy = 0.0, 0.0, 0.0
            if sim_t_val - stop_at >= stop_s:
                return np.zeros(3, dtype=np.float32), True
        elif driver is not None and vx > 0.0:
            wz = float(driver(float(pos_val[1]), yaw_val))
        if cmd_fn is not None:
            vx, vy, wz = (float(c) for c in cmd_fn(float(sim_t_val), pos_val, yaw_val))
        return np.array([vx, vy, wz], dtype=np.float32), False

    try:
        while step < max_steps:
            t = data.time
            if s2r_on:
                s2r.snapshot(data, idx, qpos_idx_arr, dof_idx_arr)
            on_motor_bus = (step % sensor_every == 0)
            if not use_sim_clock and on_motor_bus:
                send_sensors(flags=0)
            elif use_sim_clock and on_motor_bus and step < sim_drv.next_tick_step:
                sensors_now()                    # advance 200 Hz sensor walk/dropout/filter state between ticks
            on_ctrl = (step % decimation == 0)
            if on_ctrl:
                jvel = data.qvel[dof_idx_arr].astype(np.float32)
                jpos = data.qpos[qpos_idx_arr].astype(np.float32)
                rot = drv._rot_from_quat(data.xquat[idx.base_id])
                proj_grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
                ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)
                lin_vel = drv.root_link_lin_vel_b(data, idx.base_id, rot)
                pos = data.xpos[idx.base_id].copy()
                if pos0 is None or float(np.linalg.norm(pos - pos_prev)) > 1.0:   # start, or placed by the track
                    pos0 = pos.copy()
                pos_prev = pos
                roll, pitch, yaw = _rpy(rot)
                cmd_vel, should_stop = _eval_cmd_at(t, pos, yaw)
                if should_stop:
                    break
                if not use_sim_clock:
                    send_radio(cmd_vel)
                # Torque over what the motor has left at this speed, every control step. The bench drives this
                # rollout with log=False, so taking it only when logging meant the torque-dwell rule (benchmark
                # section 5: no joint above 80 % of its available torque for more than a moment) never ran.
                tau_des_l = np.where(pos_mask, rt.kp * (ctrl_targets - jpos) + rt.kd * (-jvel),
                                     rt.kd * (ctrl_targets - jvel))
                tau_app_l, lo_l, hi_l = rt.actuator.clip(tau_des_l, jvel)
                lim_l = np.where(tau_app_l >= 0, np.abs(hi_l), np.abs(lo_l))
                ratio_l = np.where(lim_l > 1e-9, np.abs(tau_app_l) / np.maximum(lim_l, 1e-9), 0.0)
                # gate_score.py's rule, which the dwell check cites: torque over the LARGER of the two limits at
                # this speed. Dividing by the limit on the driving side alone calls a wheel coasting at its
                # no-load speed "saturated" (0.2 N.m of the 0.2 N.m left), which fails every case that commands
                # more than the 2.9 m/s rolling ceiling, whatever the policy does.
                dwell_ratio.append(WE.torque_fraction(tau_app_l, lo_l, hi_l).astype(np.float32))
                mass_sum += float(model.body_mass[robot_bodies].sum())
                mass_n += 1
                if log:
                    L["t"].append(float(t)); L["base_pos"].append(pos); L["true_lin_vel_b"].append(np.asarray(lin_vel, float))
                    L["true_ang_vel_b"].append(ang_vel.astype(float)); L["true_rpy"].append((roll, pitch, yaw))
                    L["cmd"].append(cmd_vel.astype(float)); L["action_raw"].append(ctrl_targets.astype(float))
                    L["obs_q"].append(jpos.astype(float)); L["true_dq"].append(jvel.astype(float))
                    L["tau_ratio"].append(ratio_l.astype(float)); L["tau"].append(np.asarray(tau_app_l, float))
                if LINK.session is not None:
                    cms = float(last_tgt.compute_ms) if last_tgt is not None else ""
                    dms = float(last_tgt.dwell_ms) if last_tgt is not None and last_tgt.dwell_ms >= 0 else ""
                    LINK.session.tick({
                        "t_sim": round(float(t), 4), "tick_id": seq["s"], "track": getattr(LINK, "track", 0),
                        "cmd_vx": float(cmd_vel[0]), "cmd_vy": float(cmd_vel[1]), "cmd_wz": float(cmd_vel[2]),
                        "body_vx": float(lin_vel[0]), "body_vy": float(lin_vel[1]), "body_wz": float(ang_vel[2]),
                        "roll_deg": round(math.degrees(roll), 2), "pitch_deg": round(math.degrees(pitch), 2),
                        "yaw_deg": round(math.degrees(yaw), 2), "applied_ms": "", "compute_ms": cms,
                        "dwell_ms": dms, "overrun": int(bool(cms != "" and cms > 20.0)), "event": "",
                    })
                # --- stop conditions (the bench's addition)
                tilt = math.acos(max(-1.0, min(1.0, -float(proj_grav[2]))))
                if LINK.ramp_deg:
                    # on a tilted-gravity slope a fall is measured from gravity, as the IMU and the organisers'
                    # rule do, not from the floor the robot started parallel to
                    tilt = math.radians(imu_tilt_deg(data.xquat[idx.base_id], model.opt.gravity))
                if not np.isfinite(pos).all():
                    term = "sim_unstable"; break
                if tilt > TILT_FALL:
                    term = "tilt"; break
                if dash and abs(pos[1]) > lane_half:
                    term = "lane_exit"; break
                # Cockpit track change / restart: race-free reset (new run_id, clear queues, Pi clears history).
                if LINK.stats is not None and "teleport" in LINK.stats:
                    k = int(LINK.stats.pop("teleport"))
                    from cockpit import names_for_link, ys_for_link, apply_preset_at_restart
                    names = names_for_link(LINK)
                    TRACK_Y = ys_for_link(LINK)
                    qadr = idx.floating_base_qadr
                    data.qpos[qadr + 0] = -1.5
                    data.qpos[qadr + 1] = TRACK_Y[k % len(TRACK_Y)]
                    data.qpos[qadr + 2] = rt.spawn_z
                    data.qpos[qadr + 3:qadr + 7] = (1.0, 0.0, 0.0, 0.0)
                    data.qvel[:] = 0.0
                    mj.mj_forward(model, data)
                    # F7 pending preset; always re-run begin_episode so teleport matches bench
                    applied = apply_preset_at_restart(
                        LINK, s2r=s2r, model=model, idx=idx, rt=rt, data=data,
                        sim_dt=sim_dt, decimation=decimation,
                    )
                    if s2r is not None and not applied:
                        ov = getattr(LINK, "s2r_overrides", None) or {}
                        if ov:
                            s2r.overrides = dict(ov)
                        s2r.begin_episode(model, idx, rt, data.time, sim_dt, decimation)
                    if getattr(LINK, "hw_rebuild", False):
                        # F7 changed a sensing flag: power the sensor stack up again on the new numbers
                        sens = build_sensors()
                        LINK.hw_rebuild = False
                    run_id = random.randint(1, (1 << 31) - 1)
                    newest = wire.Newest()
                    if sim_drv is not None:
                        sim_drv.clear_queue()
                    ctrl_targets = np.array(rt.default_joint_pos, dtype=np.float64)
                    pos0 = data.xpos[idx.base_id].copy()
                    LINK.stats["track_name"] = names[k % len(names)]
                    if LINK.session is not None:
                        LINK.session.event("teleport", track=k, run_id=run_id,
                                           preset=getattr(LINK, "active_preset", LINK.profile))
                    print(f"[hil] reset run_id={run_id} track={LINK.stats['track_name']} "
                          f"preset={getattr(LINK, 'active_preset', LINK.profile)}", flush=True)

            if use_sim_clock:
                cockpit = LINK.cockpit_cmd_fn is not None
                pause_retries = None if cockpit else MAX_PAUSE_RETRIES

                def _req_tick(_s, sim_t_req):
                    nonlocal consec_drops, last_tgt, cmd_vel, term
                    if not on_ctrl:
                        rot_r = drv._rot_from_quat(data.xquat[idx.base_id])
                        _, _, yaw_r = _rpy(rot_r)
                        cmd_vel, _ = _eval_cmd_at(sim_t_req, data.xpos[idx.base_id].copy(), yaw_r)
                    send_radio(cmd_vel)
                    s_seq, pkt = send_sensors(flags=tick_flags)
                    # Pause + resend the SAME tick id on silence: network loss must not advance the robot.
                    def _on_pause(n):
                        sim_drv.pause_events += 1
                        st["hud_warnings"] = ["Link lost — waiting"]
                        if cockpit:
                            if viewer is not None:
                                # Keep GLFW alive so Esc/quit still works during an infinite wait.
                                viewer.update(pos, yaw, lambda: _overlay(
                                    t, pos, pos0, lin_vel, ang_vel, roll, pitch, yaw, cmd_vel, last_tgt, st,
                                    float("nan"), mj))
                            if n == 1 or n % 25 == 0:
                                print(f"[hil] Link lost — waiting (pause {n}, resending tick {s_seq})…",
                                      flush=True)
                        elif n == 1 or n % 5 == 0:
                            print(f"[hil] waiting for Pi (pause {n}/{MAX_PAUSE_RETRIES}, "
                                  f"resending tick {s_seq})…", flush=True)

                    def _should_abort():
                        return viewer is not None and not viewer.v.is_running()

                    rep = wait_reply_resend(sock, run_id, s_seq, newest, pkt, pi,
                                           pause_s=reply_wait_s, max_retries=pause_retries,
                                           on_stale=drops.late_reply, on_pause=_on_pause,
                                           should_abort=_should_abort if viewer is not None else None)
                    if rep is None:
                        drops.dropped(s_seq, sim_t_req)
                        if viewer is not None and not viewer.v.is_running():
                            term = "user_stop"
                        else:
                            consec_drops = MAX_CONSEC_DROPS
                        return None
                    consec_drops = 0
                    st["hud_warnings"] = [w for w in (st.get("hud_warnings") or [])
                                          if not str(w).startswith("Link lost")]
                    rtt_s, m = rep
                    st["targets_received"] += 1
                    st["compute_ms"].append(m.compute_ms)
                    st["round_trip_ms"].append(rtt_s * 1e3)
                    if m.dwell_ms >= 0.0:
                        st["pi_dwell_ms"].append(m.dwell_ms)
                    if getattr(m, "max_temp_c", None) is not None and m.max_temp_c >= 0.0:
                        prev = st.get("max_temp_c")
                        st["max_temp_c"] = m.max_temp_c if prev is None else max(prev, m.max_temp_c)
                    _apply_pi_pad_teleport(m)
                    record_target_meta(st, m, time.monotonic(), pi[0], check_wall_gap=False)
                    last_tgt = m
                    return rtt_s, m

                applied = sim_drv.before_physics_step(step, t, _req_tick)
                if applied is not None:
                    ctrl_targets, _ = applied
                    if rz is not None:
                        ctrl_targets = np.asarray(rz.targets(ctrl_targets), float)
                    tgt_sim_t = t
                # Missing reply: never mj_step. Cockpit quit vs bench link_dead (rig fault).
                if sim_drv.link_dead or consec_drops >= MAX_CONSEC_DROPS:
                    st["rx_timeouts"] += 1
                    if st["net_diag"] is None:
                        st["net_diag"] = _dump_net_diag(pi[0])
                    if term == "user_stop":
                        break
                    st["abort_reason"] = "link_dead"
                    st["rig_fault"] = True
                    print(f"[hil] ERROR: link_dead to Pi {pi[0]} (rig fault — not a policy fail); aborting "
                          f"before physics", flush=True)
                    term = "link_dead"
                    break
            else:
                msg = recv()
                if msg is not None:
                    _apply_pi_pad_teleport(msg)
                    pending_wall_msg = msg
                    pending_wall_due = t + act_lag_s      # the motor controller's next cycle
                    last_tgt = msg
                # 200 Hz motor-loop latch: targets apply on 5 ms motor frames, never mid-frame on 0.5 ms substeps
                if on_motor_bus and pending_wall_msg is not None and t >= pending_wall_due - 1e-9:
                    ctrl_targets = pending_wall_msg.targets.astype(np.float64)
                    if rz is not None:
                        ctrl_targets = np.asarray(rz.targets(ctrl_targets), float)
                    tgt_sim_t = t
                    pending_wall_msg = None

            if on_ctrl:
                now = time.perf_counter()
                rtf_win.append((now, t))
                rtf = ((rtf_win[-1][1] - rtf_win[0][1]) / max(1e-6, rtf_win[-1][0] - rtf_win[0][0])
                       if len(rtf_win) > 10 else float("nan"))
                if csv_w is not None:
                    c = last_tgt.cmd if last_tgt is not None else cmd_vel
                    csv_w.writerow([f"{t:.3f}", f"{now - wall_start:.3f}", *(f"{v:.4f}" for v in pos),
                                    *(f"{v:.4f}" for v in lin_vel), *(f"{v:.4f}" for v in ang_vel),
                                    *(f"{v:.3f}" for v in c),
                                    wire.SRC_NAMES.get(last_tgt.src, "?") if last_tgt is not None else "radio",
                                    *(f"{math.degrees(a):.2f}" for a in (roll, pitch, yaw)),
                                    f"{last_tgt.compute_ms:.2f}" if last_tgt is not None else "",
                                    f"{st['round_trip_ms'][-1]:.2f}" if st["round_trip_ms"] else "", f"{rtf:.3f}",
                                    f"{last_tgt.t_sim_echo:.3f}" if last_tgt is not None else ""])
                if viewer is not None:
                    if not viewer.update(pos, yaw, lambda: _overlay(t, pos, pos0, lin_vel, ang_vel, roll, pitch,
                                                                     yaw, cmd_vel, last_tgt, st, rtf, mj)):
                        term = "user_stop"; break

            st["steps"] += 1
            if tgt_sim_t is None or t - tgt_sim_t > rt.policy_dt + 1e-9:
                st["stale_steps"] += 1
            # --- pushes (the bench's addition 2)
            data.xfrc_applied[idx.base_id, :] = 0.0
            for (tp, f, dur) in pushes:
                if tp <= t < tp + dur:
                    data.xfrc_applied[idx.base_id, :3] += np.asarray(f, dtype=float)
            if rz is not None:
                data.xfrc_applied[idx.base_id, :3] += rz.external_force(data, sim_dt)
            # --- their physics-rate torque law (s2r strength / kp / kd / battery when a profile is on), NO s2r delay
            q_step = data.qpos[qpos_idx_arr]
            dq_step = data.qvel[dof_idx_arr]
            if rz is not None:
                q_step = rz.encoder(q_step)
            # always measured, applied only when asked: only kp is derated, never kd, because the organisers
            # describe a joint going compliant rather than undamped
            ks = jl_derate.scale(q_step)
            if jl_derate.apply:
                rt.kp = base_kp * ks
                if s2r_base_kp is not None:
                    s2r.kp = s2r_base_kp * ks
            if s2r_on:
                tau_step = s2r.torque(rt, ctrl_targets, q_step, dq_step, pos_mask, t)
            else:
                des = np.where(pos_mask, rt.kp * (ctrl_targets - q_step) + rt.kd * (-dq_step),
                               rt.kd * (ctrl_targets - dq_step))
                tau_step = rt.actuator.clip(des, dq_step)[0]
            if thermal is not None:
                thermal.step(tau_step, sim_dt)
            if rz is not None:
                tau_step = rz.torque(tau_step, dq_step, sim_dt)
            for i in range(NUM_JOINTS):
                if idx.act_idx[i] >= 0 and np.isfinite(tau_step[i]):
                    data.ctrl[idx.act_idx[i]] = tau_step[i]
            # Live GLFW + Mac physics often stall >0.5 s while the window syncs; keep driving
            # unless the Pi really goes silent. Headless wall-clock keeps the tight 0.5 s cut.
            rx_lim = 5.0 if LINK.view else RX_TIMEOUT_S
            if not use_sim_clock and st["last_rx_mono"] is not None and time.monotonic() - st["last_rx_mono"] > rx_lim:
                st["rx_timeouts"] += 1
                st["max_rx_gap_ms"] = max(st["max_rx_gap_ms"], (time.monotonic() - st["last_rx_mono"]) * 1e3)
                if st["net_diag"] is None:
                    st["net_diag"] = _dump_net_diag(pi[0])
                print(f"[hil] ERROR: no target packets from Pi {pi[0]} for >{rx_lim:.1f} s; aborting episode",
                      flush=True)
                term = "pi_timeout"; break
            # clear previous CRR, then re-apply: qfrc_applied persists across steps unless zeroed
            if wheel_dofadr:
                for adr in wheel_dofadr:
                    data.qfrc_applied[adr] = 0.0
                organizer_parity.apply_crr(model, data, mj, wheel_dofadr, crr["added"])
            mj.mj_step(model, data)
            for f in sys.modules["s2r_rollout"].POST_STEP:
                f(data)
            selfcol.check(model, data, data.time)     # the organisers score one self-contact as a failed run
            step += 1
            if on_step is not None and on_step(model, data) is False:
                term = "user_stop"; break
            if not use_sim_clock or viewer is not None:
                pacer.step(data.time)
    finally:
        if viewer is not None:
            viewer.close()
        if csv_f is not None:
            csv_f.close()
    st["self_collision"] = selfcol.summary()
    st["kp_derate"] = jl_derate.summary()
    st["thermal_derate"] = thermal.summary() if thermal is not None else {"enabled": False}
    st["constants"] = const_report
    st["drive_model"] = drive.get("drive_model", LINK.drive_model)
    st["wheel_model"] = wheel.get("wheel_model", LINK.wheel_model)
    st["wheel_vnl"] = float(wheel.get("wheel_vnl", envelope.WHEEL_NO_LOAD))
    st["wheel_stall"] = float(wheel.get("wheel_stall", envelope.WHEEL_STALL))
    st["plant"] = plant
    st["supply"] = supply
    st["crr"] = float(crr["total"])
    st["crr_breakdown"] = crr
    st["ramp"] = ramp_meta
    st["fall_deg"] = organizer_parity.FALL_DEG
    st["brief"] = organizer_parity.brief_pins()
    st["act_jitter_ms"] = float(LINK.act_jitter_ms)
    if jl_derate.apply:
        rt.kp = base_kp                               # leave the runtime as it was found, for the next episode
        if s2r_base_kp is not None:
            s2r.kp = s2r_base_kp
    sc = st["self_collision"]
    if sc["self_collided"]:
        worst = next(iter(sc["pairs"]), "?")
        print(f"[hil] SELF-COLLISION: {sc['contacts']} contacts over {sc['steps']} steps, first at "
              f"t = {sc['first_t']:g} s, peak {sc['peak_force_n']:g} N, worst pair {worst} "
              f"-- the organisers score this as a failed run", flush=True)
    if jl_derate.steps_derated:
        verb = "derated" if jl_derate.apply else "would derate (monitor only)"
        print(f"[hil] joint limits: {sorted(jl_derate.joints_hit)} spent {jl_derate.steps_derated} steps outside "
              f"the soft limit ({jl_derate.steps_at_stop} on the hard stop); {verb}, kp down to "
              f"x{jl_derate.summary()['worst_kp_scale']:g}", flush=True)
    if thermal is not None and thermal.max_heat > 1e-3:
        print(f"[hil] torque-duration derate: peak heat {thermal.max_heat:.2f} of full "
              f"({thermal.steps_derated} steps above the continuous rating)", flush=True)
    st["rc_link"] = rc.summary() if rc is not None else {"enabled": False}
    if rc is not None:
        rcs = st["rc_link"]
        print(f"[hil] pilot link: {rcs['frames']} frames, {rcs['frames_lost']} lost "
              f"({100 * rcs['loss_fraction']:.2f} %), {rcs['dropout_bursts']} dropout bursts, worst "
              f"{rcs['max_burst_ms']} ms", flush=True)
    ps = pacer.summary(data.time)
    st["sim_s"] = st.get("sim_s", 0.0) + ps["sim_s"]
    st["wall_s"] = st.get("wall_s", 0.0) + ps["wall_s"]
    st["max_behind_ms"] = max(st["max_behind_ms"], ps["physics_max_behind_ms"])
    st["reanchor_count"] = st.get("reanchor_count", 0) + ps["reanchor_count"]
    st["reanchor_total_ms"] = st.get("reanchor_total_ms", 0.0) + ps["reanchor_total_ms"]
    if sim_drv is not None:
        sd = sim_drv.summary()
        st["sim_ticks"] += sd["sim_ticks"]
        st["missed_sim_slots"] += sd["missed_sim_slots"]
        st["dropped_ticks"] += sd["dropped_ticks"]
        st["pi_timed_ticks"] = st.get("pi_timed_ticks", 0) + sd["pi_timed_ticks"]
        st.setdefault("lat_trace", []).extend(sim_drv.trace)
        st.setdefault("lat_drops", []).extend(drops.rows())
        st["lat_cfg"] = {"delay_from": LINK.delay_from, "policy_dt": rt.policy_dt, "motor_dt": SENSOR_DT,
                         "can_ms": LINK.bus_delay_ms, "fixed_ms": LINK.fixed_delay_ms, "wait_ms": reply_wait_s * 1e3,
                         "obs_ms": ([round(s2r.P["obs_delay_ms"], 2), round(float(s2r.P.get("obs_jitter_ms", 0.0)), 2)]
                                    if s2r_on and s2r.obs_delay_on else None)}
    pos = data.xpos[idx.base_id]
    print(f"[hil] real-time factor {ps['realtime_factor']:.2f} (sim s per wall s; re-anchors {ps['reanchor_count']}, "
          f"total forgiven {ps['reanchor_total_ms']:.0f} ms @ >{ps['reanchor_threshold_ms']:g} ms)", flush=True)
    print(f"[hil] episode ended: {term} at t={data.time:.1f} s, base x {pos[0]:.1f} y {pos[1]:.1f} z {pos[2]:.2f}",
          flush=True)
    if mass_n:
        st["mass_kg"] = round(mass_sum / mass_n, 3)
    if dwell_ratio:
        jnames = list(LINK.deploy_cfg.get("joint_names") or joint_names)
        st["torque_dwell"] = WE.torque_dwell(np.asarray(dwell_ratio, float), POLICY_DT, jnames)
    steps = {k: np.asarray(v, dtype=float) for k, v in L.items()}
    return Log(steps, term)


# --------------------------------------------------------------------------------------------- cases
def bench_mod():
    setup_env()
    import bench_std
    return bench_std


def limits(policy):
    import yaml
    tw = yaml.safe_load(open(Path(policy).with_name("deploy.yaml")))["twist_command"]
    return float(tw["lin_vel_x"][1]), float(tw["ang_vel_z"][1])


def world_argv(policy, cs, vmax, profile, seed, log):
    a = [str(BENCH / "drive_world_s2r.py"), "--policy", policy, "--vx-max", f"{vmax:g}", "--track", str(cs["track"]),
         "--test", "--test-s", str(cs["secs"]), "--test-cmd", cs["cmd"], "--test-vx", "0", "--test-jitter", str(seed),
         "--s2r", profile, "--s2r-seed", str(seed)]
    if cs.get("ev"):
        a += ["--test-events", cs["ev"]]
    if cs.get("steer"):
        a += ["--test-steer"]
    if cs.get("stop_x") is not None:
        a += ["--test-stop-x", f"{cs['stop_x']:g}"]
    if cs.get("noclip"):
        a += ["--test-noclip"]
    if str(BENCH) not in sys.path:
        sys.path.insert(0, str(BENCH))
    import track_list as TL
    extra, terra = TL.needs(int(cs["track"]))
    if extra:
        a += ["--extra-tracks"]
    if terra:
        a += ["--terra"]
    if log:
        a += ["--test-log", log]
    return a


def hil_cases(vmax, wzmax):
    """Bench cases plus the HIL-only organiser fail modes."""
    B = bench_mod()
    C = B.cases(vmax, wzmax)
    for name, spec in HIL_EXTRA_CASES.items():
        c = dict(spec)
        if "v" in c and c["v"] is not None:
            c["v"] = min(c["v"], vmax) if c["v"] > 0 else c["v"]
        C[name] = c
    return C, B


def hil_suites():
    B = bench_mod()
    S = dict(B.SUITES)
    S["organizer"] = list(HIL_EXTRA_SUITE)
    S["full"] = list(S.get("full", [])) + [n for n in HIL_EXTRA_SUITE if n not in S.get("full", [])]
    return S, B


def cmd_run(a):
    import yaml
    pol = os.path.abspath(a.policy)
    a.log = os.path.abspath(a.log) if a.log else ""
    a.timing = os.path.abspath(a.timing) if a.timing else ""
    job = None
    job_path = getattr(a, "job", None)
    if job_path:
        job = json.loads(Path(job_path).read_text())
        a.case = job["case"]["id"]
        a.profile = job.get("profile") or a.profile      # a job without a profile keeps the default (organiser)
        a.seed = int(job.get("seed", getattr(a, "seed", 0)))
        a.realism = job["factors"].get("realism", getattr(a, "realism", "off"))
        a.organiser_payload = "on" if job.get("organiser_payload") else "off"
        for dest, v in (job.get("plan") or {}).get("flag", {}).items():
            setattr(a, dest, v)
    elif not a.case:
        raise SystemExit("s2r_hil.py run needs --case or --job")
    vmax, wzmax = limits(pol)
    if a.vxmax:
        vmax = a.vxmax
    C, B = hil_cases(vmax, wzmax)
    if job is not None:
        cs = dict(job["case"].get("spec") or C.get(a.case, {}))
    else:
        if a.case not in C:
            raise SystemExit(f"unknown case {a.case!r}; `s2r_hil.py list` shows them")
        cs = dict(C[a.case])
    if a.secs is not None and a.secs <= 0 or a.secs is None and a.view:
        cs["secs"] = NO_CAP_S
    elif a.secs:
        cs["secs"] = a.secs
    cmd_src = "stick" if getattr(a, "stick", False) else a.cmd_source
    # Viewer / stick still use sim-clock so Mac/Ethernet never enter the robot delay (plan: wait ≠ delay).
    clk_mode = "sim" if a.clock == "auto" else a.clock
    eff_noise = ("clean" if a.profile == "off" else a.profile) if a.sensor_noise == "s2r" else a.sensor_noise
    hw_meta = realism.resolve(a)
    noise_meta = {"sensor_noise": a.sensor_noise, "effective_profile": eff_noise, "seed": a.seed,
                  "imu_cutoff_hz": a.imu_cutoff_hz}
    LINK.pi, LINK.sensor_port, LINK.target_port = a.pi, a.sensor_port, a.target_port
    LINK.sensor_noise, LINK.profile, LINK.seed = a.sensor_noise, a.profile, a.seed
    LINK.view, LINK.cam, LINK.cmd_source, LINK.clock = a.view, a.cam, cmd_src, clk_mode
    LINK.lag_reanchor_ms = a.lag_reanchor_ms
    LINK.bus_delay_ms = a.bus_delay_ms
    LINK.delay_from = a.delay_from
    LINK.fixed_delay_ms = a.fixed_delay_ms
    LINK.overrun = getattr(a, "overrun", "late")
    LINK.rig_mode = getattr(a, "rig_mode", "subtract")
    LINK.organiser_payload = getattr(a, "organiser_payload", "off") == "on"
    if job is not None:
        plan = job.get("plan") or {}
        LINK.s2r_overrides = dict(plan.get("s2r") or {})
        LINK.rz_fields = dict(plan.get("rz") or {})
        LINK.events = dict(plan.get("event") or {})
        LINK.execution = job.get("execution")
        LINK.stress_job = bool(job.get("stress"))
    else:
        # A cockpit session has no job but does resolve a factor plan (cockpit.session_plan), and its flags
        # were already pushed onto `a`. Take the rest of the plan too, or --with pins would sit idle until
        # the first F7 and the same preset would mean two different worlds in one session.
        plan = getattr(a, "session_plan", None) or {}
        LINK.s2r_overrides = dict(plan.get("s2r") or {})
        LINK.rz_fields = dict(plan.get("rz") or {})
        LINK.events = dict(plan.get("event") or {})
        LINK.execution = None
    LINK.case_pushes = list(cs.get("pushes", []) or [])
    LINK.case_payload = cs.get("payload")
    LINK.slope_heading = float(cs.get("slope_heading", 0.0) or 0.0)
    LINK.imu_cutoff_hz = a.imu_cutoff_hz
    # case surface unless a factor already pinned surface; CLI --surface still wins when set
    if cs.get("surface") and "surface" not in LINK.events and a.surface in (None, "", "none"):
        a.surface = cs["surface"]
    LINK.surface, LINK.organiser_grass = surfaces.requested(a.surface, a.profile)
    LINK.settle_s, LINK.realism = a.settle_s, a.realism
    LINK.rc_link, LINK.rc_latency_ms, LINK.rc_jitter_ms = a.rc_link, a.rc_latency_ms, a.rc_jitter_ms
    LINK.rc_bits, LINK.rc_drop = a.rc_bits, a.rc_drop
    LINK.hw_kw = {k: getattr(a, k) for k in realism.HW_KEYS}
    # the lag this rig cannot measure: drawn once here, so the report states the value actually used
    LINK.act_lag_ms = realism.pipeline_ms(a, seed=a.seed)
    LINK.act_jitter_ms = float(a.act_jitter_ms or 0.0)
    LINK.brake_model = a.brake_model
    LINK.drive_model = a.drive_model
    LINK.wheel_model = a.wheel_model
    LINK.wheel_vnl = float(a.wheel_vnl) if getattr(a, "wheel_vnl", None) else envelope.WHEEL_NO_LOAD
    LINK.supply_voltage = float(getattr(a, "supply_voltage", None) or 1.0)
    _msg = getattr(a, "motor_strength_global", None)
    LINK.motor_strength_global = float(_msg) if _msg not in (None, "") else None
    LINK.constants = a.constants
    LINK.crr = float(a.crr or 0.0)
    # case can request a ramp (HIL_EXTRA_CASES); CLI --ramp-deg wins when set
    case_ramp = float(cs.get("ramp_deg", 0.0) or 0.0)
    LINK.ramp_deg = float(a.ramp_deg) if a.ramp_deg not in (None, 0.0) else case_ramp
    LINK.kp_derate, LINK.thermal_derate = bool(a.kp_derate), bool(a.thermal_derate)
    LINK.thermal_tau_s = float(a.thermal_tau_s)
    LINK.allow_inject_delay = bool(getattr(a, "allow_inject_delay", False))
    LINK.allow_emu = bool(getattr(a, "allow_emu", False))
    hw_meta["act_lag_ms"] = LINK.act_lag_ms
    base = {"pi": f"Pi sensor-to-reply time (REAL) + {a.bus_delay_ms:g} ms CAN write (MODEL), up to the next 5 ms "
                  "motor frame (MODEL)",
            "fixed": f"fixed {a.fixed_delay_ms:g} ms (MODEL; longer only if the Pi's compute + CAN is)",
            "rtt": "the Mac's round trip (includes the Ethernet hop and Mac stalls: RIG)"}[a.delay_from]
    if clk_mode == "wall":
        base = "arrival at the Mac in real time (includes the Ethernet hop and Mac stalls: RIG)"
    print(f"[hil] actuation delay: {base} + {LINK.act_lag_ms:g} ms controller pipeline (MODEL, "
          f"--act-lag-mode {a.act_lag_mode}, ±{LINK.act_jitter_ms:g} ms jitter); drive {a.drive_model}, "
          f"brake {a.brake_model}, wheel {a.wheel_model}"
          + (f" (no-load {LINK.wheel_vnl:g} rad/s)" if a.wheel_model != "legacy" else " (45 rad/s placeholder)"),
          flush=True)
    asked = float(a.act_lag_ms or 0.0) if a.act_lag_mode == "fixed" else None
    if a.delay_from == "fixed":
        before, parts = a.fixed_delay_ms, f"fixed {a.fixed_delay_ms:g}"
    else:
        before = a.bus_delay_ms + PL.MOTOR_FRAME_WAIT_MS
        parts = f"CAN {a.bus_delay_ms:g} + motor frame ~{PL.MOTOR_FRAME_WAIT_MS:g}"
    print(f"[hil] command to motor ≈ {before + LINK.act_lag_ms:g} ms after the Pi sends it (MODEL: {parts} + "
          f"controller {LINK.act_lag_ms:g}; compulsory minimum {PL.COMMAND_TO_MOTOR_MS:g} ms, assumed until "
          f"measured on the robot)"
          + (f"; --act-lag-ms {asked:g} raised to {LINK.act_lag_ms:g}" if asked is not None
             and asked < LINK.act_lag_ms else ""), flush=True)
    if a.delay_from in ("pi", "fixed") and clk_mode != "wall":
        print("[hil] RIG (Ethernet hop, Mac scheduling) never reaches the simulated robot in this mode", flush=True)
    if LINK.act_lag_ms + realism.SUBLAG_MEAN_MS > 30.0:
        # submission/MODEL_CARD.md: 0-30 ms is clean, 40-60 ms fell in 9 of 12 runs, ">30 ms not supported"
        print(f"[hil] WARNING: {LINK.act_lag_ms:g} ms pipeline puts the total past the 30 ms this policy is "
              f"documented to support; expect falls that say nothing about the eval-day robot", flush=True)
    if a.csv == "auto":
        a.csv = (a.log[:-4] if a.log.endswith(".npz") else a.log) + "_steps.csv" if a.log else \
            str(XT / "ops_kit" / "runs" / "hil" / f"{a.case}_{time.strftime('%Y%m%d_%H%M%S')}_steps.csv")
    LINK.csv = os.path.abspath(a.csv) if a.csv else ""
    if LINK.csv:
        Path(LINK.csv).parent.mkdir(parents=True, exist_ok=True)
        print(f"[hil] per-step speed log: {LINK.csv}", flush=True)
    ping_csv = (LINK.csv[:-4] + "_ping.csv") if LINK.csv.endswith(".csv") else None
    link_mon = LinkMonitor(a.pi, csv_path=ping_csv, enabled=a.link_ping)
    link_mon.start()
    LINK.deploy_cfg = yaml.safe_load(open(Path(pol).with_name("deploy.yaml")))
    gate = gates.refuse_or_warn(pol, LINK.deploy_cfg)
    for w in gate["warnings"]:
        print(f"[hil] WARNING: {w}", flush=True)
    if gate["errors"]:
        raise SystemExit("[hil] REFUSING to start: " + "; ".join(gate["errors"]))
    print(f"[hil] hashes final.pt={gate['hashes']['final_pt'][:16]}… "
          f"deploy.yaml={gate['hashes']['deploy_yaml'][:16]}…", flush=True)
    LINK.stats = _new_stats(expected_src=cmd_src, reanchor_ms=a.lag_reanchor_ms, noise=noise_meta, clock_mode=clk_mode,
                            bus_delay_ms=a.bus_delay_ms, rc_loss_expected=bool(a.rc_link), delay_from=a.delay_from)
    LINK.stats["hardware"] = hw_meta
    LINK.stats["realism"] = hw_meta
    LINK.stats["act_lag_ms"] = LINK.act_lag_ms
    LINK.stats["brake_model"] = LINK.brake_model
    LINK.stats["policy_hashes"] = gate["hashes"]
    LINK.stats["overrun"] = LINK.overrun
    LINK.stats["hardware"] = dict(LINK.stats.get("hardware", {}), **{
        "kp_derate": LINK.kp_derate, "thermal_derate": LINK.thermal_derate,
        "thermal_tau_s": LINK.thermal_tau_s})
    if job is not None:
        LINK.stats["job"] = {"case": job["case"], "factors": job["factors"], "draw": job.get("draw")}
        LINK.stats["realism"] = dict(LINK.stats.get("realism") or {}, act_lag_ms=LINK.act_lag_ms)
    stub = types.ModuleType("s2r_rollout")
    stub.rollout = hil_rollout
    stub.POST_STEP = []
    sys.modules["s2r_rollout"] = stub

    def _write():
        link_mon.close()
        LINK.stats["link_ping"] = link_mon.summary()
        s = timing_summary()
        # This runs from atexit, so a refused or crashed invocation writes a timing file too: a brain
        # advertising injection or emulation, a handshake mismatch, a bad case. Such a file used to read
        # valid=True with nothing in it, which anything globbing timing files would take at face value.
        if not LINK.stats.get("steps"):
            s["valid"] = False
            s["invalid_reasons"] = [*s["invalid_reasons"], "run_never_started"]
        status = "VALID" if s["valid"] else f"INVALID ({', '.join(s['invalid_reasons'])})"
        print(f"[hil] Pi [{status}]: {s['targets_received']} target packets, src {s['observed_sources']} "
              f"(expected '{s['expected_source']}'), compute ms {s['compute_ms']}, over 20 ms "
              f"{s['over_20ms']}, round trip ms {s['round_trip_ms']}, max rx gap {s['max_rx_gap_ms']} ms, "
              f"stale steps {100 * s['stale_fraction']:.1f} %", flush=True)
        if s["delay_from"] == "pi" and s["sim_ticks"] and not s["pi_timed_ticks"]:
            print("[hil] WARNING: the Pi sent no dwell time (onboard.py older than this rig?); "
                  "applied delay used Pi compute + CAN only — Mac round trip was NOT applied. "
                  "Redeploy onboard.py to get Pi I/O in the REAL part.", flush=True)
        lat = s["latency"]
        for ln in ([lat["note"]] if "note" in lat else format_latency(lat)):
            print(f"[hil] {ln}", flush=True)
        lat_csv = ((LINK.csv[:-len("_steps.csv")] if LINK.csv.endswith("_steps.csv") else LINK.csv[:-4])
                   if LINK.csv.endswith(".csv") else (a.timing[:-5] if a.timing.endswith(".json") else ""))
        if lat_csv and LINK.stats.get("lat_cfg"):
            write_latency_csv(lat_csv + "_latency.csv", LINK.stats.get("lat_trace", []), LINK.stats.get("lat_drops", []))
            s["latency_csv"] = lat_csv + "_latency.csv"
            print(f"[hil] per-tick latency trace: {s['latency_csv']}", flush=True)
        if a.timing:
            Path(a.timing).write_text(json.dumps(s))
    atexit.register(_write)
    length = "no time cap" if cs["secs"] >= NO_CAP_S else f"{cs['secs']:g} s"
    print(f"[hil] case {a.case}: track {cs['track']}, {length}, cmd '{cs['cmd']}', profile {a.profile} "
          f"seed {a.seed}, sensors '{a.sensor_noise}', Pi {a.pi}", flush=True)
    sys.argv = world_argv(pol, cs, vmax, a.profile, a.seed, a.log)
    os.chdir(BENCH)
    try:
        runpy.run_path(str(BENCH / "drive_world_s2r.py"), run_name="__main__")
    except SystemExit as e:
        if e.code not in (None, 0):
            raise
    return 0


def latency_table(runs: dict) -> list[str]:
    """Markdown rows: every run's applied delay split into the parts the robot has (REAL, MODEL) and the parts
    only this rig has (RIG), so a failure that rig latency caused can be ruled out."""
    rows = ["## Latency per run (ms)", "",
            "Sensor frame -> command at the motor. REAL = measured on the Pi (the robot has it too), MODEL = robot "
            "hardware the rig cannot measure (assumed: CAN write, controller cycle, 5 ms motor frame), RIG = the Mac "
            "and the Ethernet hop (the robot has neither). Slow = at least one motor frame over the run's median; "
            "the cause is the part furthest above its own median.", "",
            "| run | result | applied mean / p99 / max | mean = REAL + MODEL + RIG | REAL Pi compute med / p99 / max "
            "| REAL Pi I/O med / p99 | RIG Ethernet + Mac med / p99 / max | slow ticks, by | over 20 ms, by "
            "| dropped (rig) | rig-free |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]

    def s3(st, n=3):
        return "-" if not st else " / ".join(f"{st[k]:.1f}" for k in ("median", "p99", "max")[:n])

    for k, v in runs.items():
        b = (v.get("pi") or {}).get("latency") or {}
        if not b.get("ticks"):
            rows.append(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} | {b.get('note', 'no answered ticks')} "
                        f"| | | | | | | | {'yes' if b.get('rig_free') else 'NO'} |")
            continue
        m, ap, d = b["mean_ms"], b["applied_ms"], b["dropped"]
        em = b["rig"]["ethernet_mac_ms"]
        by = lambda dd: ", ".join(f"{kk.replace('_', ' ')} {vv}" for kk, vv in dd.items() if vv) or "-"   # noqa: E731
        rows.append(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} | {b['applied_mean_ms']:.1f} / {ap['p99']:.1f} / "
                    f"{ap['max']:.1f} | {m['pi_compute'] + m['pi_io']:.1f} + {m['model']:.1f} + {m['rig']:.1f} | "
                    f"{s3(b['real']['pi_compute_ms'])} | {s3(b['real']['pi_io_ms'], 2)} | {s3(em)}"
                    f"{' (APPLIED)' if m['rig'] > 0 else ' (not applied)'} | {b['slow_ticks']}: {by(b['slow_by'])} | "
                    f"{b['over_budget_ticks']}: {by(b['over_by'])} | {d.get('total', 0)} "
                    f"({d.get('rig', 0) + d.get('no_reply', 0)}) | {'yes' if b['rig_free'] else '**NO**'} |")
    return rows


def cmd_bench(a):
    realism.resolve(a)                   # resolve here too: every value is forwarded to the per-case subprocesses
    pol = os.path.abspath(a.policy)
    vmax, wzmax = limits(pol)
    if a.vxmax:
        vmax = a.vxmax
    C, B = hil_cases(vmax, wzmax)
    suites, _ = hil_suites()
    if a.suite not in suites:
        raise SystemExit(f"unknown suite {a.suite!r}; choose from {list(suites)}")
    names = [n for n in suites[a.suite] if not a.only or any(n.startswith(p) for p in a.only.split(","))]
    profiles, seeds = a.profiles.split(","), [int(s) for s in a.seeds.split(",")]
    jobs = [(p, s, n) for p in profiles for n in names for s in seeds]
    tmp = Path(tempfile.mkdtemp(prefix="hilbench_"))
    stem = Path(a.out) / f"{Path(pol).parent.name}_{a.suite}_{'+'.join(profiles)}_hil_{time.strftime('%m%d_%H%M')}"
    traces = Path(f"{stem}_traces")
    traces.mkdir(parents=True, exist_ok=True)
    print(f"[bench-hil] {len(jobs)} runs, one at a time (one Pi), Pi {a.pi}; per-tick traces in {traces}", flush=True)
    out, timing = {}, {}
    for p, s, n in jobs:
        log, tj = tmp / f"{n}_{p}_s{s}.npz", tmp / f"{n}_{p}_s{s}.json"
        args = [sys.executable, str(HERE / "s2r_hil.py"), "run", "--policy", pol, "--case", n, "--profile", p,
                "--seed", str(s), "--pi", a.pi, "--sensor-port", str(a.sensor_port), "--target-port",
                str(a.target_port), "--sensor-noise", a.sensor_noise, "--clock", a.clock,
                "--lag-reanchor-ms", str(a.lag_reanchor_ms), "--bus-delay-ms", str(a.bus_delay_ms),
                "--delay-from", a.delay_from, "--fixed-delay-ms", str(a.fixed_delay_ms),
                "--overrun", getattr(a, "overrun", "late"),
                "--csv", str(traces / f"{n}_{p}_s{s}_steps.csv"),
                *(["--link-ping"] if a.link_ping else []), "--realism", a.realism, "--surface", a.surface, "--settle-s", str(a.settle_s),
                "--imu-cutoff-hz", str(a.imu_cutoff_hz), "--rc-latency-ms", str(a.rc_latency_ms),
                "--rc-jitter-ms", str(a.rc_jitter_ms), "--rc-bits", str(a.rc_bits), "--rc-drop", str(a.rc_drop),
                "--encoder-zero-bias", str(a.encoder_zero_bias), "--can-skew-ms", str(a.can_skew_ms),
                "--can-drop-prob", str(a.can_drop_prob), "--dq-filter-hz", str(a.dq_filter_hz),
                "--ahrs-kp", str(a.ahrs_kp), "--ahrs-ki", str(a.ahrs_ki), "--gyro-vib", str(a.gyro_vib),
                "--accel-vib", str(a.accel_vib), "--act-lag-ms", str(a.act_lag_ms),
                "--act-lag-mode", a.act_lag_mode, "--brake-model", a.brake_model,
                "--drive-model", a.drive_model, "--wheel-model", a.wheel_model,
                "--wheel-vnl", str(a.wheel_vnl), "--supply-voltage", str(getattr(a, "supply_voltage", None) or 1.0),
                "--constants", a.constants, "--crr", str(a.crr), "--act-jitter-ms", str(a.act_jitter_ms),
                "--ramp-deg", str(a.ramp_deg or C[n].get("ramp_deg", 0.0)),
                "--thermal-tau-s", str(a.thermal_tau_s),
                "--log", str(log), "--timing", str(tj)]
        if a.kp_derate:
            args.append("--kp-derate")
        if a.thermal_derate:
            args.append("--thermal-derate")
        if a.dq_from_encoder:
            args.append("--dq-from-encoder")
        if a.rc_link:
            args.append("--rc-link")
        if a.vxmax:
            args += ["--vxmax", str(a.vxmax)]
        if getattr(a, "allow_inject_delay", False):
            args.append("--allow-inject-delay")
        if getattr(a, "allow_emu", False):
            args.append("--allow-emu")
        t0 = time.time()
        r = subprocess.run(args, capture_output=True, text=True)
        key = f"{p}/s{s}/{n}"
        if not log.exists():
            out[key] = {"error": (r.stdout + r.stderr)[-400:]}
            print(f"[run] {p} s{s} {n} ERROR {out[key]['error'][-200:]!r}", flush=True)
            continue
        z = np.load(log)
        L, mass, s2r_json = z["log"], float(z["mass"]), str(z["s2r"])
        try:                                             # the mass the robot really had (see hil_rollout)
            mass = float(json.loads(tj.read_text()).get("mass_kg") or mass) if tj.exists() else mass
        except (ValueError, OSError):
            pass
        cs = C[n]
        res = B.score(L, cs, s2r_json, mass) if cs["kind"] in ("dash", "hold", "regear", "course") \
            else B.G.score(L, cs, s2r_json)
        res["wall_s"] = round(time.time() - t0, 1)
        res["pi"] = json.loads(tj.read_text()) if tj.exists() else None
        pt0 = res["pi"] or {}
        # link_dead / advertised inject refusals are rig faults — never count against the policy score
        if pt0.get("abort_reason") == "link_dead" or pt0.get("rig_fault"):
            res["rig_fault"] = True
            res["abort_reason"] = pt0.get("abort_reason") or "link_dead"
            res["checks"].append(("link_dead", True, "rig fault — exclude from pass rate; re-run this case"))
            out[key] = res
            print(f"[run] {p} s{s} {n} RIG FAULT (link_dead) — not scored; re-run this case", flush=True)
            continue
        if res["pi"] is not None and not res["pi"].get("valid", True):
            res["pass"] = False
            res["checks"].append(("hil_valid", False, "; ".join(res["pi"].get("invalid_reasons", []))))
        # "even if it falls once / self collides once, it'a s fail" (organisers, 2026-11-10): the bench's own rule
        if "selfcol" in z.files:
            B.check_self_collision(res, L, cs["track"], z["selfcol"], str(z["selfcol_pairs"]))
        else:
            scol = (res["pi"] or {}).get("self_collision") or {}
            res["self_collided"] = bool(scol.get("self_collided"))
            if scol.get("self_collided"):
                res["pass"] = False
                worst = next(iter(scol.get("pairs", {})), "?")
                res["checks"].append(("self_collision", False,
                                      f"{scol['contacts']} contacts from t = {scol['first_t']} s, peak "
                                      f"{scol['peak_force_n']} N, worst {worst}"))
        out[key] = res
        bad = [c for c in res["checks"] if not c[1]]
        txt = "; ".join(f"{c[0]}: {c[2]}" for c in (bad or [c for c in res["checks"] if c[2]]))
        pt = res["pi"] or {}
        lat = pt.get("latency") or {}
        res["rig_latency"] = not lat.get("rig_free", True)
        print(f"[run] {p} s{s} {n} {'PASS' if res['pass'] else 'FAIL'}"
              f"{' (RIG LATENCY IN THIS RUN: not a verdict on the policy)' if res['rig_latency'] else ''} {txt}",
              flush=True)
        mt = pt.get("max_temp_c")
        mt_s = f"; max_temp {mt:.1f}C" if isinstance(mt, (int, float)) else ""
        print(f"      latency: {lat.get('note') or latency_line(lat)}; "
              f"stale {100 * pt.get('stale_fraction', 0):.1f} %{mt_s}", flush=True)
    head = (f"# Benchmark {B.BENCH_VERSION} with the Pi in the loop: {Path(pol).parent.name}/{Path(pol).name}\n\n"
            f"suite `{a.suite}`, profiles `{a.profiles}`, seeds `{a.seeds}`, vx max {vmax:g}, wz max {wzmax:g}, "
            f"Pi {a.pi}, sensors `{a.sensor_noise}`, simulated delays off (real ones), actuation delay from "
            f"`{a.delay_from}`{f' ({a.fixed_delay_ms:g} ms)' if a.delay_from == 'fixed' else ''}, "
            f"started {time.strftime('%Y-%m-%d %H:%M')}")
    ok_all = {k: v for k, v in out.items() if "error" not in v}
    rig_faults = {k: v for k, v in ok_all.items() if v.get("rig_fault")}
    ok = {k: v for k, v in ok_all.items() if not v.get("rig_fault")}
    md, tot = B.report(ok, names, C, profiles, seeds, head)
    md += "\n".join(["", *latency_table(ok)]) + "\n"
    # Stairs vs organiser-facing (excl stairs) pass rates when the suite includes stairs cases
    # Suite `stairs` uses temple_* / obstacles_* case names (not the word "stair").
    def _is_stair_run(key: str) -> bool:
        name = key.rsplit("/", 1)[-1].lower()
        return name.startswith(("temple", "obstacles")) or "stair" in name

    stair_keys = [k for k in ok if _is_stair_run(k)]
    if stair_keys:
        stair_pass = sum(1 for k in stair_keys if ok[k].get("pass"))
        non_stair = [k for k in ok if k not in stair_keys]
        non_pass = sum(1 for k in non_stair if ok[k].get("pass"))
        md += (f"\n**Stairs:** {stair_pass}/{len(stair_keys)} pass. "
               f"**Excluding stairs (organiser-facing):** {non_pass}/{len(non_stair)} pass "
               f"({100.0 * non_pass / max(1, len(non_stair)):.0f} %).\n")
        print(f"[bench-hil] stairs {stair_pass}/{len(stair_keys)}; "
              f"excl-stairs {non_pass}/{len(non_stair)} "
              f"({100.0 * non_pass / max(1, len(non_stair)):.0f} %)", flush=True)
    rig_fail = [k for k, v in ok.items() if v.get("rig_latency") and not v["pass"]]
    if rig_fail:
        md += (f"\n**{len(rig_fail)} failed run(s) had rig latency in them ({', '.join(rig_fail)}): rerun those before "
               f"judging the policy.**\n")
    if rig_faults:
        md += (f"\n**{len(rig_faults)} link_dead / rig-fault run(s) excluded from pass rate "
               f"({', '.join(rig_faults)}): re-run those cases — cable/link, not the policy.**\n")
        print(f"[bench-hil] {len(rig_faults)} link_dead (rig) — re-run: {', '.join(rig_faults)}", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(f"{stem}.md").write_text(md)
    Path(f"{stem}.json").write_text(json.dumps({"version": B.BENCH_VERSION, "policy": pol, "suite": a.suite,
                                                "profiles": profiles, "seeds": seeds, "pi": a.pi, "runs": out,
                                                "rig_faults": list(rig_faults)},
                                               indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(md, flush=True)
    print(f"[bench-hil] done {tot['pass']}/{tot['runs']} pass (excl. {len(rig_faults)} rig faults), "
          f"{tot['falls']} falls, {tot['selfcol']} self-collisions -> {stem}.md", flush=True)
    return 0


def cmd_list(a):
    vmax, wzmax = limits(os.path.abspath(a.policy)) if a.policy else (5.0, 1.0)
    C, _ = hil_cases(vmax, wzmax)
    suites, _ = hil_suites()
    print("suites:")
    for s, names in suites.items():
        print(f"  {s:9s} {', '.join(names)}")
    print("\ncases (track, seconds, command 't:vx,vy[,wz];...'):")
    for n, cs in C.items():
        extra = ""
        if cs.get("ramp_deg"):
            extra += f"  ramp {cs['ramp_deg']:g}deg"
        print(f"  {n:14s} track {cs['track']:2d}  {cs['secs']:4g} s  {cs['cmd']}"
              f"{'  steered' if cs.get('steer') else ''}{'  events ' + cs['ev'] if cs.get('ev') else ''}"
              f"{extra}")
    import s2r
    print("\nprofiles: " + ", ".join(s2r.PROFILES))
    print("\norganiser parity: see ops_kit/hil/docs/ORGANIZER_PARITY.md")
    return 0


def _add_hil_common(p):
    p.add_argument("--policy", required=True)
    p.add_argument("--pi", default="10.42.0.2")
    p.add_argument("--sensor-port", type=int, default=wire.SENSOR_PORT)
    p.add_argument("--target-port", type=int, default=wire.TARGET_PORT)
    p.add_argument("--sensor-noise", default="s2r", help="s2r (the profile's sensors, default) | train | clean | ...")
    p.add_argument("--clock", choices=("auto", "sim", "wall"), default="auto",
                   help="sim (lock-step; default always under auto — Mac/Ethernet never enter robot delay) | wall")
    p.add_argument("--lag-reanchor-ms", type=float, default=50.0,
                   help="re-anchor real-time pacer when Mac physics falls behind by more than this (ms)")
    p.add_argument("--bus-delay-ms", type=float, default=2.0,
                   help="non-compute actuator bus write delay floor (ms) before 200 Hz motor-loop latch")
    p.add_argument("--delay-from", choices=DELAY_FROM, default="pi",
                   help="sim-clock actuation delay: pi | fixed | rtt (see README)")
    p.add_argument("--fixed-delay-ms", type=float, default=10.0,
                   help="with --delay-from fixed: sensor frame -> command at the motor")
    p.add_argument("--overrun", choices=OVERRUN_MODES, default="late",
                   help="late = apply late Pi answers and shift the next sensor (default, real robot) | "
                        "drop = stress-test: discard late answers until organisers confirm their onboard behaviour")
    p.add_argument("--link-ping", action="store_true",
                   help="log a 1 Hz ping to the Pi during the run (off by default)")
    p.add_argument("--allow-inject-delay", action="store_true",
                   help="allow a Pi running with --inject-delay-ms (diagnostic only; scored benches refuse otherwise)")
    p.add_argument("--allow-emu", action="store_true",
                   help="allow an EMULATED brain (onboard.py --emulate), whose compute is a board's past "
                        "measurement replayed on a laptop. Screening only: the run is marked rig=emu and can "
                        "never be a readiness verdict")
    realism.add_arguments(p)
    p.add_argument("--supply-voltage", type=float, default=None,
                   help="bus voltage, x nominal (0.85-1.0): scales stall / plateau torque of every motor; the wheel "
                        "no-load speed stays absolute")
    p.add_argument("--motor-strength-global", type=float, default=None,
                   help="common motor strength, x nominal (0.80-1.0): replaces the profile's own common draw when "
                        "it has one, otherwise scales the torque envelope")
    p.add_argument("--vxmax", type=float, default=None)


def _add_run_args(p):
    p.add_argument("--case", default=None, help="required unless --job supplies case.id")
    p.add_argument("--profile", default="organiser")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--secs", type=float, default=None,
                   help="override the case length; 0 = no cap (the default with --view)")
    p.add_argument("--view", action="store_true", help="live MuJoCo window (run with mjpython on macOS)")
    p.add_argument("--log", default="", help="per-step log (npz, the bench's format)")
    p.add_argument("--timing", default="", help="Pi timing summary (json)")
    p.add_argument("--csv", default="auto",
                   help="per-step speed / command / attitude log; auto = next to --log (or runs/hil), '' = off")
    p.add_argument("--cam", choices=CAM_MODES, default="chase",
                   help="viewer camera: chase / orbit / free; F6 cycles")
    p.add_argument("--cmd-source", choices=("radio", "stick"), default="radio",
                   help="expected command source: radio (scripted) or stick (USB on the Pi)")
    p.add_argument("--stick", action="store_true", help="shorthand for --cmd-source stick")
    p.add_argument("--organiser-payload", choices=("off", "on"), default="off",
                   help="apply organiser CoM payload draw when on (hil.py passes on)")
    p.add_argument("--job", default=None, help="job.json from hil.py (factors + execution + case)")


def run_parser():
    """Argparse for `s2r_hil.py run` (flag dests for the factor registry)."""
    p = argparse.ArgumentParser(prog="s2r_hil.py run")
    _add_hil_common(p)
    _add_run_args(p)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("list")
    pl.add_argument("--policy", default=None)
    for name in ("run", "bench", "cockpit"):
        p = sub.add_parser(name)
        _add_hil_common(p)
        if name == "run":
            _add_run_args(p)
        elif name == "bench":
            p.add_argument("--suite", default="full", help="default full (=115 runs with organiser x 5 seeds)")
            p.add_argument("--profiles", default="organiser")
            p.add_argument("--seeds", default="0,1,2,3,4")
            p.add_argument("--only", default="")
            p.add_argument("--out", default=str(XT / "ops_kit" / "runs" / "hil_bench"))
            p.add_argument("--organiser-payload", choices=("off", "on"), default="off",
                           help="apply organiser CoM payload draw when on (hil.py passes on)")
        else:
            p.add_argument("--profile", default="organiser")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--js", default="auto", help="Mac joystick device or auto/none")
            p.add_argument("--session-dir", default="", help="session log directory (default runs/hil_cockpit/<time>)")
            p.add_argument("--cam", choices=CAM_MODES, default="chase")
            p.add_argument("--log", default="")
            p.add_argument("--timing", default="")
            p.add_argument("--csv", default="auto")
            p.add_argument("--track", default=None, help="starting track name or index")
            p.add_argument("--extra-tracks", action="store_true")
            p.add_argument("--terra", action="store_true")
            p.add_argument("--cycle", default="organiser,neutral,hard",
                           help="comma list of s2r profiles cycled by F7")
            p.add_argument("--with", dest="with_", action="append", default=[])
            p.add_argument("--without", action="append", default=[])
            # --realism already on _add_hil_common
    pr = sub.add_parser("replay")
    pr.add_argument("--session", required=True, help="ops_kit/runs/hil_cockpit/<time> directory")
    a = ap.parse_args(argv)
    setup_env()
    if a.cmd == "cockpit":
        from cockpit import cmd_cockpit
        return cmd_cockpit(a, sys.modules[__name__])
    if a.cmd == "replay":
        from cockpit import cmd_replay
        return cmd_replay(a, sys.modules[__name__])
    return {"list": cmd_list, "run": cmd_run, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

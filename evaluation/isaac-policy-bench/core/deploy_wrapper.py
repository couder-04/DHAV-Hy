"""Onboard deployment safety wrapper shared between evaluation and hardware bring-up.

Mirrors the safety supervisor that must sit between a TorchScript policy and the low-level
motor controllers on the physical DHAV-Hy robot:
  * Arming lockout: forces zero velocity command during the initial calibration window.
  * NaN / Inf guard: latches safe passive damping on any non-finite policy output.
  * Action slew-rate clamp: bounds step-to-step raw action jumps.
  * Joint soft-limit clamp: keeps leg position targets inside (MJCF limit - margin).
  * Tilt / E-stop watchdog: latches safe passive damping when body tilt exceeds threshold.
"""
from __future__ import annotations

import numpy as np


class DeployWrapper:
    """Wraps command/action/torque boundaries and counts safety interventions."""

    def __init__(self, contract, position_limits: dict | None = None, cfg: dict | None = None):
        cfg = dict(cfg or {})
        self.c = contract
        self.enabled = bool(cfg.get("enabled", False))
        self.arming_lockout_s = float(cfg.get("arming_lockout_s", 2.0))
        self.max_action_delta = float(cfg.get("max_action_delta", 0.0))       # 0 = disabled
        self.soft_limit_margin_rad = float(cfg.get("soft_limit_margin_rad", 0.05))
        self.estop_tilt_deg = float(cfg.get("estop_tilt_deg", 65.0))          # 0 = disabled
        self.safe_kd_leg = float(cfg.get("safe_kd_leg", 2.0))
        self.safe_kd_wheel = float(cfg.get("safe_kd_wheel", 1.0))

        self.q_lo = np.full(contract.num_joints, -np.inf, dtype=np.float64)
        self.q_hi = np.full(contract.num_joints, np.inf, dtype=np.float64)
        if position_limits:
            for i, nm in enumerate(contract.names):
                lim = position_limits.get(nm)
                if lim is not None and not contract.is_wheel[i]:
                    lo, hi = float(lim[0]) + self.soft_limit_margin_rad, float(lim[1]) - self.soft_limit_margin_rad
                    if lo < hi:
                        self.q_lo[i], self.q_hi[i] = lo, hi
        self.reset()

    def reset(self):
        self.prev_raw: np.ndarray | None = None
        self.tripped_reason: str | None = None
        self.nan_trips = 0
        self.estop_trips = 0
        self.slew_clips = 0
        self.soft_limit_clips = 0
        self.arming_locked_steps = 0

    def filter_command(self, t_s: float, cmd: np.ndarray) -> np.ndarray:
        """Enforce zero command during the startup IMU/payload calibration window."""
        cmd = np.asarray(cmd, dtype=np.float64)
        if not self.enabled:
            return cmd
        if self.arming_lockout_s > 0.0 and t_s < self.arming_lockout_s:
            if np.any(np.abs(cmd) > 1e-9):
                self.arming_locked_steps += 1
            return np.zeros_like(cmd)
        return cmd

    def check_tilt(self, tilt_deg: float) -> bool:
        """Latch E-stop if body tilt exceeds the safety cutoff."""
        if not self.enabled or self.estop_tilt_deg <= 0.0:
            return False
        if self.tripped_reason is None and tilt_deg > self.estop_tilt_deg:
            self.tripped_reason = f"estop_tilt>{self.estop_tilt_deg:.1f}deg"
            self.estop_trips += 1
        return self.tripped_reason is not None

    def filter_raw_action(self, raw: np.ndarray) -> np.ndarray:
        """Guard against NaN/Inf and optionally clamp step-to-step raw action jumps."""
        arr = np.asarray(raw, dtype=np.float64)
        if not self.enabled:
            return arr
        if not np.all(np.isfinite(arr)):
            self.nan_trips += 1
            if self.tripped_reason is None:
                self.tripped_reason = "nan_or_inf_action"
            return np.zeros_like(arr)
        if self.max_action_delta > 0.0 and self.prev_raw is not None:
            delta = arr - self.prev_raw
            clipped = np.clip(delta, -self.max_action_delta, self.max_action_delta)
            if not np.allclose(delta, clipped):
                self.slew_clips += 1
            arr = self.prev_raw + clipped
        self.prev_raw = arr.copy()
        return arr

    def filter_targets(self, targets: np.ndarray) -> np.ndarray:
        """Clamp leg position targets inside soft limits."""
        tgt = np.asarray(targets, dtype=np.float64)
        if not self.enabled:
            return tgt
        clipped = np.where(self.c.is_wheel, tgt, np.clip(tgt, self.q_lo, self.q_hi))
        if not np.allclose(tgt, clipped):
            self.soft_limit_clips += 1
        return clipped

    def safe_torque(self, dq: np.ndarray) -> np.ndarray:
        """Passive damping fallback torque when E-stop or NaN guard has tripped."""
        kd = np.where(self.c.is_wheel, self.safe_kd_wheel, self.safe_kd_leg)
        return -kd * np.asarray(dq, dtype=np.float64)

    @property
    def tripped(self) -> bool:
        return self.enabled and self.tripped_reason is not None

    def stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "tripped_reason": self.tripped_reason,
            "nan_trips": self.nan_trips,
            "estop_trips": self.estop_trips,
            "slew_clips": self.slew_clips,
            "soft_limit_clips": self.soft_limit_clips,
            "arming_locked_steps": self.arming_locked_steps,
        }

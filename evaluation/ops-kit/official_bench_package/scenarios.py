"""Medium-to-harsh edge-case matrix (B1-B9) and Monte-Carlo randomization sweeps."""

from __future__ import annotations

import math
import zlib
from typing import Any

import numpy as np

ROBOT_MASS_KG = 22.914

MEDIUM_RANGES = {
    "cmd_delay_ms": (15.0, 30.0),
    "obs_delay_ms": (0.0, 20.0),
    "jitter_ms": (0.0, 15.0),
    "loop_rate": (-0.05, 0.05),
    "drop_p": (0.0, 0.04),
    "leg_kt": (0.75, 0.95),
    "leg_vnl": (0.85, 0.98),
    "leg_gamma": (0.85, 1.15),
    "brake_k": (0.70, 0.90),
    "wheel_kt": (0.80, 1.00),
    "wheel_wmax": (33.0, 35.0),  # rad/s, real wheel no-load speed (was wheel_vnl 0.71-0.78 x 45)
    "voltage": (0.88, 0.98),
    "kp_scale": (0.85, 1.10),
    "kd_scale": (0.85, 1.10),
    "mu": (0.40, 0.70),
    "c_r": (0.08, 0.16),
    "softness_s": (0.01, 0.03),
    "slope_deg": (-10.0, 10.0),
    "side_deg": (-6.0, 6.0),
    "bumps_m": (0.015, 0.04),
    "obstacle_m": (0.0, 0.06),
    "payload_kg": (0.0, 7.0),
    "gyro_bias": (0.01, 0.03),
    "grav_bias": (0.01, 0.03),
    "obs_noise_mult": (1.0, 1.25),
}

HARSH_RANGES = {
    "cmd_delay_ms": (30.0, 60.0),
    "obs_delay_ms": (20.0, 40.0),
    "jitter_ms": (15.0, 40.0),
    "loop_rate": (-0.15, 0.30),
    "drop_p": (0.03, 0.10),
    "leg_kt": (0.60, 0.80),
    "leg_vnl": (0.75, 0.88),
    "leg_gamma": (0.78, 1.25),
    "brake_k": (0.55, 0.70),
    "wheel_kt": (0.68, 0.85),
    "wheel_wmax": (33.0, 35.0),  # rad/s, real wheel no-load speed (was wheel_vnl 0.71-0.78 x 45)
    "voltage": (0.78, 0.90),
    "kp_scale": (0.65, 1.20),
    "kd_scale": (0.70, 1.20),
    "mu": (0.22, 0.45),
    "c_r": (0.14, 0.24),
    "softness_s": (0.02, 0.045),
    "slope_deg": (-15.0, 15.0),
    "side_deg": (-10.0, 10.0),
    "bumps_m": (0.035, 0.06),
    "obstacle_m": (0.05, 0.13),
    "payload_kg": (7.0, 12.0),
    "gyro_bias": (0.03, 0.06),
    "grav_bias": (0.03, 0.06),
    "obs_noise_mult": (1.25, 2.0),
}

MEDIUM_HW = dict(
    cmd_delay_ms=20.0,
    leg_kt=0.85,
    leg_vnl=0.92,
    brake_k=0.75,
    wheel_kt=0.90,
    wheel_wmax=34.0,
    obs_noise_mult=1.0,
    gyro_bias=0.02,
)
HARSH_HW = dict(
    cmd_delay_ms=30.0,
    leg_kt=0.65,
    leg_vnl=0.85,
    leg_gamma=0.85,
    brake_k=0.60,
    wheel_kt=0.80,
    wheel_wmax=34.0,
    obs_noise_mult=1.3,
    gyro_bias=0.03,
)


def _job(
    policy: str,
    deploy: str,
    tag: str,
    category: str,
    severity: str,
    sched: list[list[float]],
    duration_s: float,
    world: dict[str, Any],
    *,
    terrain: str = "flat",
    pushes: list[dict[str, Any]] | None = None,
    checks: dict[str, Any] | None = None,
    v0: float = 0.0,
) -> dict[str, Any]:
    return {
        "policy": policy,
        "deploy": deploy,
        "tag": tag,
        "category": category,
        "severity": severity,
        "terrain": terrain,
        "cmd_sched": sched,
        "duration_s": duration_s,
        "world": world,
        "pushes": pushes or [],
        "checks": checks or {},
        "v0": v0,
    }


def build_edge_scenarios(
    policy: str,
    deploy: str,
    vmax: float,
    *,
    include_uneven: bool = False,
    quick: bool = False,
) -> list[dict[str, Any]]:
    """Build B1-B9 deterministic medium-to-harsh edge scenarios."""
    v_mid = min(vmax, 5.0)
    v_cruise = min(vmax, 2.0)
    jobs: list[dict[str, Any]] = []

    # B1: Latency, jitter, and loop-rate escalation
    for delay_ms in ((20, 40, 50) if quick else (20, 30, 40, 50, 60)):
        sev = "medium" if delay_ms <= 30 else "harsh"
        jobs.append(
            _job(
                policy,
                deploy,
                f"B1_cmd_delay_{delay_ms}ms",
                "B1_latency",
                sev,
                [[0.0, 0, 0, 0], [2.5, vmax, 0, 0], [12.5, 0, 0, 0]],
                16.5,
                {"cmd_delay_ms": float(delay_ms), "obs_noise_mult": 1.0, "seed": delay_ms},
                checks={"max_lane_m": 2.0},
            )
        )
    if not quick:
        for obs_d, jit_ms, lr in ((20, 15, 0.0), (40, 20, 0.0), (20, 40, 0.0), (20, 10, 0.30)):
            sev = "medium" if obs_d <= 20 and jit_ms <= 15 and lr == 0 else "harsh"
            jobs.append(
                _job(
                    policy,
                    deploy,
                    f"B1_obs{obs_d}_jit{jit_ms}_lr{int(lr*100)}",
                    "B1_latency",
                    sev,
                    [[0.0, 0, 0, 0], [2.5, vmax, 0, 0], [12.5, 0, 0, 0]],
                    16.5,
                    {
                        "cmd_delay_ms": 20.0,
                        "obs_delay_ms": float(obs_d),
                        "jitter_ms": float(jit_ms),
                        "loop_rate": float(lr),
                        "obs_noise_mult": 1.0,
                        "seed": obs_d + jit_ms,
                    },
                )
            )

    # B2: Lateral, rear-hip, front-hip, and brake-time pushes during sprint
    push_specs = [
        ("com_250N", "com", 250.0, 0.0, 7.5),
        ("RL_hip_250N", "RL", 250.0, 0.0, 7.5),
        ("RR_hip_250N", "RR", -250.0, 0.0, 7.5),
        ("FL_hip_300N", "FL", 300.0, -75.0, 7.5),
        ("brake_RL_250N", "RL", 250.0, 0.0, 12.7),
    ]
    for label, site, fy, fz, t_push in (push_specs[:3] if quick else push_specs):
        for sev, hw in (("medium", MEDIUM_HW), ("harsh", HARSH_HW)):
            jobs.append(
                _job(
                    policy,
                    deploy,
                    f"B2_push_{label}_{sev}",
                    "B2_pushes",
                    sev,
                    [[0.0, 0, 0, 0], [2.5, v_mid, 0, 0], [12.5, 0, 0, 0]],
                    16.5,
                    {**hw, "seed": zlib.crc32(label.encode()) % 1000},  # hash() changes per process
                    pushes=[{"t": t_push, "fx": 0.0, "fy": fy, "fz": fz, "site": site, "dur": 0.1}],
                )
            )

    # B3: Compound multi-stress corners (slope + payload + bumps/obstacles + delay)
    compounds = [
        ("up10_pl7_b3_d20", "medium", {"slope_deg": 10.0, "payload_kg": 7.0, "bumps_m": 0.03, "cmd_delay_ms": 20.0, "mu": 0.6, "seed": 31}),
        ("down10_pl10_b4_d25", "harsh", {"slope_deg": -10.0, "payload_kg": 10.0, "bumps_m": 0.04, "obstacle_m": 0.06, "obstacle_count": 4, "cmd_delay_ms": 25.0, "mu": 0.45, "seed": 32}),
        ("side8_pl10_obs8_d30", "harsh", {"side_deg": 8.0, "payload_kg": 10.0, "obstacle_m": 0.08, "obstacle_count": 5, "cmd_delay_ms": 30.0, "leg_kt": 0.70, "mu": 0.4, "seed": 33}),
    ]
    for label, sev, w in (compounds[:2] if quick else compounds):
        jobs.append(
            _job(
                policy,
                deploy,
                f"B3_{label}",
                "B3_compound",
                sev,
                [[0.0, 0, 0, 0], [2.5, vmax, 0, 0], [12.5, 0, 0, 0]],
                16.5,
                {**w, "obs_noise_mult": 1.0},
            )
        )

    # B4: Steep downhill & side-slope fast transitions
    for label, slope, side, sev in (
        ("down10", -10.0, 0.0, "medium"),
        ("side8", 0.0, 8.0, "medium"),
        ("down15_side8", -15.0, 8.0, "harsh"),
        ("up25", 25.0, 0.0, "harsh"),
        ("down25", -25.0, 0.0, "harsh"),
    ):
        jobs.append(
            _job(
                policy,
                deploy,
                f"B4_slope_{label}",
                "B4_slopes",
                sev,
                [[0.0, 0, 0, 0], [2.5, vmax, 0, 0], [12.5, 0, 0, 0]],
                16.5,
                {**MEDIUM_HW, "slope_deg": slope, "side_deg": side, "seed": 41},
            )
        )

    # B5: Emergency stop, reverse cut, and lateral cut from peak speed on low grip + weak brakes
    for label, end_cmd, mu, sev in (
        ("stop_mu04", [0.0, 0.0, 0.0], 0.4, "medium"),
        ("reverse_mid", [-0.5, 0.0, 0.0], 0.5, "harsh"),
        ("lateral_cut", [vmax, 0.5, 0.0], 0.45, "harsh"),
    ):
        hw = MEDIUM_HW if sev == "medium" else HARSH_HW
        jobs.append(
            _job(
                policy,
                deploy,
                f"B5_{label}",
                "B5_estop",
                sev,
                [[0.0, 0, 0, 0], [2.5, vmax, 0, 0], [10.0, *end_cmd]],
                15.0,
                {**hw, "mu": mu, "seed": 51},
            )
        )

    # B6: High-speed turn & spin-in-place across grip levels
    for mu in ((0.4, 0.8) if quick else (0.4, 0.8, 1.2)):
        jobs.append(
            _job(
                policy,
                deploy,
                f"B6_turn5_mu{int(mu*10)}",
                "B6_yaw",
                "medium" if mu >= 0.8 else "harsh",
                [[0.0, 0, 0, 0], [2.0, v_mid, 0, 0], [6.0, v_mid, 0, 0.4]],
                12.0,
                {**MEDIUM_HW, "mu": mu, "seed": 61},
                checks={"min_yaw_ratio": 0.5, "check_hip_only_straight": True},
            )
        )
        jobs.append(
            _job(
                policy,
                deploy,
                f"B6_spin_mu{int(mu*10)}",
                "B6_yaw",
                "medium" if mu >= 0.8 else "harsh",
                [[0.0, 0, 0, 0], [2.0, 0.0, 0.0, 1.0]],
                10.0,
                {**MEDIUM_HW, "mu": mu, "seed": 62},
                checks={"min_yaw_ratio": 0.5, "check_hip_only_straight": False},
            )
        )

    # B7: Rough rolling wheel contact + speed drop & re-gear recovery
    jobs.append(
        _job(
            policy,
            deploy,
            "B7_roll_rough_2ms",
            "B7_rough_regear",
            "medium",
            [[0.0, 0, 0, 0], [2.0, v_cruise, 0, 0]],
            14.0,
            {**MEDIUM_HW, "bumps_m": 0.02, "seed": 71},
            checks={"min_contact_all": 0.80},
        )
    )
    jobs.append(
        _job(
            policy,
            deploy,
            "B7_regear_drop_recover",
            "B7_rough_regear",
            "harsh",
            [[0.0, 0, 0, 0], [2.0, vmax, 0, 0], [8.0, 2.0, 0, 0], [12.0, vmax, 0, 0]],
            20.0,
            {**HARSH_HW, "seed": 72},
        )
    )

    # B8: Long-horizon mission (90 s) for standstill creep & estimator drift
    if not quick:
        mission = [
            [0.0, 0, 0, 0],
            [3.0, vmax, 0, 0],
            [14.0, 0, 0, 0],
            [26.0, 0, 0, 1.0],
            [30.0, 0, 0, 0],
            [34.0, v_mid, 0, 0],
            [45.0, -0.5, 0, 0],
            [50.0, 0, 0, 0],
            [65.0, vmax, 0, 0],
            [78.0, 0, 0, 0],
        ]
        jobs.append(
            _job(
                policy,
                deploy,
                "B8_long_mission_90s",
                "B8_mission",
                "medium",
                mission,
                90.0,
                {**MEDIUM_HW, "seed": 81},
                checks={"max_creep_m": 0.25},
            )
        )

    # B9: Unsettled starts (tilted / kicked) + optional official uneven terrain
    for st_mode in ("tilted", "kicked"):
        jobs.append(
            _job(
                policy,
                deploy,
                f"B9_start_{st_mode}",
                "B9_starts",
                "harsh",
                [[0.0, vmax if st_mode == "kicked" else min(vmax, 3.0), 0, 0], [10.0, 0, 0, 0]],
                14.0,
                {**MEDIUM_HW, "start_mode": st_mode, "seed": 91},
            )
        )

    if include_uneven:
        jobs.append(
            _job(
                policy,
                deploy,
                "B9_official_uneven_6cm",
                "B9_uneven",
                "harsh",
                [[0.0, 0, 0, 0], [2.5, v_mid, 0, 0], [12.5, 0, 0, 0]],
                16.0,
                {**MEDIUM_HW, "seed": 95},
                terrain="uneven",
            )
        )

    return jobs


def _sample_world(ranges: dict[str, tuple[float, float]], rng: np.random.Generator, seed: int) -> dict[str, Any]:
    world: dict[str, Any] = {"seed": seed}
    for key, (lo, hi) in ranges.items():
        world[key] = float(rng.uniform(lo, hi))
    world["obstacle_count"] = int(rng.integers(2, 7)) if world["obstacle_m"] > 0.01 else 0
    world["payload_x"] = float(rng.uniform(-0.05, 0.05))
    world["payload_y"] = float(rng.uniform(-0.05, 0.05))
    world["payload_z"] = float(rng.uniform(0.02, 0.13))
    world["grav_lag_s"] = float(rng.uniform(0.02, 0.06))
    world["joint_zero"] = float(rng.uniform(0.0, 0.02))
    return world


def _random_pushes(
    severity: str, rng: np.random.Generator, duration_s: float
) -> list[dict[str, Any]]:
    count = int(rng.integers(1, 3)) if severity == "medium" else int(rng.integers(2, 4))
    pushes: list[dict[str, Any]] = []
    sites = ("com", "FL", "FR", "RL", "RR")
    f_lo, f_hi = (150.0, 240.0) if severity == "medium" else (220.0, 320.0)
    t_cur = float(rng.uniform(3.5, 6.0))
    for _ in range(count):
        if t_cur >= duration_s - 2.0:
            break
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        mag = float(rng.uniform(f_lo, f_hi))
        fz = -0.35 * mag if (severity == "harsh" and rng.random() < 0.35) else 0.0
        pushes.append(
            {
                "t": round(t_cur, 2),
                "fx": round(mag * math.cos(ang), 1),
                "fy": round(mag * math.sin(ang), 1),
                "fz": round(fz, 1),
                "site": str(sites[int(rng.integers(0, len(sites)))]),
                "dur": 0.1,
            }
        )
        t_cur += float(rng.uniform(2.0, 4.5))
    return pushes


def build_random_scenarios(
    policy: str,
    deploy: str,
    vmax: float,
    n_random: int,
    *,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Build Monte-Carlo medium-to-harsh multi-stress scenarios (50% medium, 50% harsh)."""
    rng = np.random.default_rng(seed)
    jobs: list[dict[str, Any]] = []
    n_med = n_random // 2
    for idx in range(n_random):
        severity = "medium" if idx < n_med else "harsh"
        ranges = MEDIUM_RANGES if severity == "medium" else HARSH_RANGES
        world = _sample_world(ranges, rng, seed=10_000 + idx)
        duration_s = 16.0
        # Half dashes, half mixed multi-command schedules
        if idx % 2 == 0:
            vx_tgt = float(rng.uniform(min(3.5, vmax), vmax))
            sched = [[0.0, 0, 0, 0], [2.5, vx_tgt, 0, 0], [11.5, 0, 0, 0]]
            prog = "dash"
        else:
            sched = [[0.0, 0, 0, 0]]
            t_cur = 2.5
            while t_cur < duration_s - 2.5:
                vx = float(rng.uniform(-0.5, vmax))
                vy = float(rng.uniform(-0.4, 0.4)) if abs(vx) < 2.0 else 0.0
                wz_lim = min(1.0, 2.5 / max(abs(vx), 1.0))
                wz = float(rng.uniform(-wz_lim, wz_lim))
                sched.append([round(t_cur, 2), round(vx, 2), round(vy, 2), round(wz, 2)])
                t_cur += float(rng.uniform(3.0, 5.0))
            prog = "mixed"
        pushes = _random_pushes(severity, rng, duration_s)
        jobs.append(
            _job(
                policy,
                deploy,
                f"MC_{severity}_{prog}_{idx:03d}",
                f"MC_{severity}",
                severity,
                sched,
                duration_s,
                world,
                pushes=pushes,
            )
        )
    return jobs


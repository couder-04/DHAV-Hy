"""Stride reference: the leg/wheel feed-forward for going faster than the wheels can roll.

Physics: a wheel only pushes through its own torque, which fades to zero near 40 rad/s, so legs cannot
add thrust directly. A stance leg that sweeps its hub backward at u m/s lets the trunk run at
v = w * r + u, with the wheel turning at (v - u) / r where the motor still has torque. The stride is a
continuously variable transmission. Each leg cycle: stance (hub slides back at constant speed, wheel on
the ground), swing (hub returns forward, wheel in the air, cubic Hermite so velocity is continuous at
both ends).

Gait family: FL 0, FR 0.5, RL 0.5 + delta, RR delta. delta = 0 is a trot; delta != 0 moves toward a
rotary gallop and stays mirror-symmetric under (left <-> right, phase + 0.5), which lets the deployed
policy keep its mirror averaging. Same-side wheels clash when x_rear - x_front gets too large, and
delta is the knob that opens that gap.

Backend-neutral (`xp` = numpy or jax.numpy). model.py holds a TorchScript copy, tested for equality.
"""

from __future__ import annotations

L1 = 0.25          # thigh, MJCF: calf_link at z = -0.25
L2 = 0.22088353    # calf to axle, MJCF: wheel body at z = -0.22088353
R_WHEEL = 0.086
CALF_MAX = -0.86   # joint limit (MJCF)

DEFAULT_GAIT = {
    "S": 0.26,        # stroke (m), hub travel relative to the hip
    "f": 3.6,         # stride frequency (Hz) at full amplitude
    "D": 0.62,        # stance fraction of the cycle
    "h": 0.035,       # swing lift (m)
    "z0": -0.345,     # hub height below the hip (m)
    "dx_f": 0.03,     # stroke centre, front legs (m, + is forward of the hip)
    "dx_r": -0.06,    # stroke centre, rear legs (m)
    "delta": 0.0,     # rear-pair phase offset (cycles)
    "wheel_margin": 6.0,   # wheel target above the free-rolling speed, stance (rad/s)
    "dyn": 0.8,       # 0..1.5: how much of the PD inversion to apply (see leg_targets)
    "lead": 0.0,      # thigh phase lead, cycles
    "kap": 0.0,       # swing time shape, negative coasts through mid-swing
    "arc": 0.0,       # 1 moves the hub on a circle around the hip, so the thigh makes the sweep and the knee rests
    "v_on": 2.7,      # alpha starts rising at this forward speed
    "v_full": 3.6,    # alpha is 1 from here
}


def wrap01(xp, x):
    return x - xp.floor(x)


def alpha_of(xp, cmd_vx, v, g):
    """Stride amplitude 0..1. Needs both a fast command and a fast robot, so the low-speed band stays rolling."""
    vv = xp.minimum(cmd_vx, v + 0.4)
    return xp.clip((vv - g["v_on"]) / (g["v_full"] - g["v_on"]), 0.0, 1.0)


def hub_path(xp, phi, S, u, f, D, h, kap=0.0):
    """phi in [0, 1): stance 0..D, swing D..1. Returns x (forward +), z_lift, in_stance.

    kap reshapes the swing in time. kap < 0 coasts through mid-swing at lower joint speed and spends the acceleration
    near the swing ends; kap = 0 is the plain Hermite swing. Hub velocity at both swing ends stays the stance velocity."""
    in_st = phi < D
    s_st = phi / D
    x_st = 0.5 * S - S * s_st
    s = xp.clip((phi - D) / (1.0 - D), 0.0, 1.0)
    T_sw = (1.0 - D) / f                     # swing duration, for Hermite tangents
    m = -u * T_sw / (1.0 - kap)              # hub velocity at both swing ends equals the stance velocity
    lift_s = s
    s = s - kap * xp.sin(6.283185307179586 * s) / 6.283185307179586
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2
    x_sw = h00 * (-0.5 * S) + h10 * m + h01 * (0.5 * S) + h11 * m
    lift = h * xp.sin(3.141592653589793 * lift_s) ** 2
    x = xp.where(in_st, x_st, x_sw)
    z = xp.where(in_st, 0.0 * s, lift)
    return x, z, in_st


def ik(xp, x, z):
    """Planar 2-link IK in the hip frame (hub at (x, z), z < 0). Returns thigh, calf (knee-back branch)."""
    d = xp.sqrt(x * x + z * z)
    d = xp.clip(d, abs(L1 - L2) + 1e-3, L1 + L2 - 1e-3)
    c = xp.clip((d * d - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -1.0, 1.0)
    t2 = -xp.arccos(c)
    t1 = xp.arctan2(-x, -z) - xp.arctan2(L2 * xp.sin(t2), L1 + L2 * xp.cos(t2))
    return t1, t2


def fk(xp, t1, t2):
    a = t1 + t2
    return -L1 * xp.sin(t1) - L2 * xp.sin(a), -L1 * xp.cos(t1) - L2 * xp.cos(a)


# ---------------------------------------------------------------------------------------------------
# Full reference: phase + amplitude -> thigh / calf targets for all legs (numpy or jax, arrays of shape (4,))
# ---------------------------------------------------------------------------------------------------
F_LOW = 2.0                                     # Hz, stride frequency as alpha -> 0
_Q_DEF = ((0.65, -1.44), (0.65, -1.44), (0.87, -1.37528), (0.87, -1.37528))


def default_hubs():
    """(x, z) of each hub at the stance pose, hip frame. Pure python floats."""
    import math
    out = []
    for t1, t2 in _Q_DEF:
        a = t1 + t2
        out.append((-L1 * math.sin(t1) - L2 * math.sin(a), -L1 * math.cos(t1) - L2 * math.cos(a)))
    return out


def stride_params(alpha, g):
    """Amplitude-scheduled stroke, frequency, hub sweep speed."""
    S = g["S"] * alpha
    f = F_LOW + (g["f"] - F_LOW) * alpha
    u = S * f / g["D"]
    return S, f, u


def _leg_kin(xp, phi, alpha, g):
    hubs = default_hubs()
    offs = xp.array([0.0, 0.5, 0.5 + g["delta"], g["delta"]])
    x_def = xp.array([h[0] for h in hubs])
    z_def = xp.array([h[1] for h in hubs])
    dx = xp.array([g["dx_f"], g["dx_f"], g["dx_r"], g["dx_r"]])
    S, f, u = stride_params(alpha, g)
    pv = wrap01(xp, phi + offs)
    x, lift, st = hub_path(xp, pv, S, u, f, g["D"], g["h"] * alpha, g.get("kap", 0.0))
    x0 = x_def * (1.0 - alpha) + dx * alpha
    zb = z_def * (1.0 - alpha) + g["z0"] * alpha
    # arc = 1: the hub moves on a circle around the hip, leg length constant, so the knee holds still and the thigh,
    # which has twice the joint speed, makes the sweep. arc = 0 is the old straight line.
    X = x + x0
    zc = -xp.sqrt(xp.maximum(x0 * x0 + zb * zb - X * X, 0.01))
    z = zb + g.get("arc", 0.0) * alpha * (zc - zb) + lift
    t1, t2 = ik(xp, X, z)
    return t1, xp.minimum(t2, CALF_MAX), st


# Leg inertia about each joint, from the MJCF mass matrix at stance (incl. armature); knee-on-thigh coupling ignored.
I_THIGH = 0.17
I_CALF = 0.058
KP, KD = 40.0, 1.0
DPHI = 1.0 / 14.0      # finite-difference window, cycles (a 50 Hz policy cannot express anything sharper)


def leg_targets(xp, phi, alpha, g):
    """phi, alpha scalars. Returns thigh (4,), calf (4,), in_stance (4,) as position TARGETS.

    The legs are a soft PD (kp 40, kd 1) on about 0.2 kg m^2: natural frequency about 2 Hz, lightly damped.
    Above that a kinematic target simply does not get followed. dyn > 0 inverts the PD:
        target = q_des + dyn * (I * q_des'' + kd * q_des') / kp
    """
    # lead: the thigh carries the whole leg and lags the knee on the ground, so its target runs ahead by this
    # fraction of a cycle. Without it the hub touches down during the forward swing and brakes the robot.
    lead = g.get("lead", 0.0) * alpha
    t1, _, st = _leg_kin(xp, phi + lead, alpha, g)
    _, t2, _ = _leg_kin(xp, phi, alpha, g)
    dyn = g.get("dyn", 0.0)
    if dyn == 0.0:
        return t1, t2, st
    _, f, _ = stride_params(alpha, g)
    tp1, _, _ = _leg_kin(xp, phi + lead + DPHI, alpha, g)
    tm1, _, _ = _leg_kin(xp, phi + lead - DPHI, alpha, g)
    _, tp2, _ = _leg_kin(xp, phi + DPHI, alpha, g)
    _, tm2, _ = _leg_kin(xp, phi - DPHI, alpha, g)

    def comp(q, qp, qm, inertia):
        v = (qp - qm) / (2.0 * DPHI) * f
        a = (qp - 2.0 * q + qm) / (DPHI * DPHI) * f * f
        return q + dyn * alpha * (inertia * a + KD * v) / KP

    return comp(t1, tp1, tm1, I_THIGH), comp(t2, tp2, tm2, I_CALF), st


def phase_offset(g, n: int = 720) -> float:
    """psi such that s(phi) = (xFL + xRR) - (xFR + xRL) has fundamental A*cos(2*pi*(phi - psi)).

    Lets the env read the stride phase straight off the legs (see env._phase_from_legs).
    """
    import numpy as np

    ph = np.arange(n) / n
    x = lambda p: hub_path(np, wrap01(np, p), 1.0, 1.0 * g["f"] / g["D"], g["f"], g["D"], 0.0)[0]
    s = (x(ph) + x(ph + g["delta"])) - (x(ph + 0.5) + x(ph + 0.5 + g["delta"]))
    c1 = np.sum(s * np.exp(-2j * np.pi * ph))
    return float((-np.angle(c1) / (2.0 * np.pi)) % 1.0)


def wheel_target(v, u, g):
    """Wheel speed that lets the hub sweep: rim = trunk speed - sweep, plus enough margin to push."""
    return (max(v, 3.0) + 0.3 - u) / R_WHEEL + g["wheel_margin"] if isinstance(v, float) else None

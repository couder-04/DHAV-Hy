"""In-place stepping reference (MK8): a diagonal trot with lateral foot placement, for sidewalk and turning in place.

Why: RL alone did not discover stepping (two 300-iteration tests: no progress on sidewalk or turn in place), and skid-steering in
place at high friction rolls the body 11-49 deg (unsafe). Real steps move the body with no wheel sliding (organisers: "slide
instead of walking" is a fail), which is what this reference gives the policy to start from; the policy learns corrections.

Pattern (per leg i, phase p_i = phase + offset_i, offsets FL 0, FR 0.5, RL 0.5, RR 0: diagonal pairs FL+RR / FR+RL):
  swing  (p_i < D):  s = p_i / D        lift = g H sin^2(pi s)            lateral shape = -cos(pi s)      (-1 -> +1)
  stance (p_i >= D): s = (p_i-D)/(1-D)  lift = 0                          lateral shape = 1 - 2 s         (+1 -> -1)
  lateral foot offset y_i = g * A_i * shape,   A_i = 0.5 * T_stance * (vy + wz * x_i)       (x_i = +L front, -L rear)
      stance feet sweep -A -> +A... i.e. backwards relative to the body motion, so a planted foot stays put on the ground while
      the hip moves over it; swing feet return. T_stance = (1 - D) / f.
  hip angle = clip(y_i / LEG_DZ, +-HIP_MAX)   (verified on the MJCF: every hip axis is +x, +0.1 rad moves the wheel +0.035 m in y)
  lift -> thigh/calf by the planar 2-link IK (L1 0.25, L2 0.2209, checked against the MJCF at the stance pose)
Load compensation (PD inversion): the joints are soft PD (kp 40 N m / rad). In diagonal support a stance leg carries ~mg/2 instead
of mg/4: +9 N m at the knee = 0.22 rad of sag, so without compensation the body sinks as much as the swing leg rises (measured:
0.2-0.3 cm of lift for 5 cm commanded; hips reached 1/4 of their targets). Each leg's load change dW is known from the phase:
swing legs unload by mg/4 * sin(pi s), the stance partners take it. The static joint torque for a vertical ground force W at the
wheel is tau = -W dz/dq (z of the wheel: cos(hip) * z_planar(thigh, calf)); targets shift by tau / kp:
  hip    : total load W = mg/4 + dW  (at hip 0 no torque is needed; abducted, the weight pushes the foot outward)
  thigh, calf : load CHANGE dW only (the policy already holds the nominal stance load)
Gate g in [0, 1]: target = clip(max(|vy| / VY_ON, |wz| / WZ_ON * slow), 0, 1), slow = clip(1 - (|vx| - 0.4) / 0.4, 0, 1);
g follows its target at most 1/RAMP per second (a step command fades the gait in over 0.3 s, no jerk).
Phase advances by f * dt only while g > 0.

Mirror (left <-> right): swaps the diagonal pairs, i.e. phase + 0.5, and flips vy, wz: mirror(ff(p, g, c)) == ff(p + 0.5, g, M c)
(selftest). The deployed policy keeps (phase, gate) as internal state; env.py keeps the same state for training.

Backend-neutral: `xp` is jax.numpy or torch (eager). model.DeployPolicy has a TorchScript copy, tested for equality.
"""

from __future__ import annotations

import math

L1 = 0.25
L2 = 0.22088353
LEG_DZ = 0.354                       # hip-axis to wheel-centre height at the stance pose (MJCF)
Q_DEF = ((0.65, -1.44), (0.65, -1.44), (0.87, -1.37528), (0.87, -1.37528))
OFFSETS = (0.0, 0.5, 0.5, 0.0)       # FL, FR, RL, RR
X_LEVER = (1.0, 1.0, -1.0, -1.0)     # front / rear sign of the yaw lever

FREQ = 1.6                           # Hz
SWING = 0.4                          # swing fraction of the cycle per leg (two short double-support windows per cycle)
LIFT = 0.06                          # m, wheel lift at mid-swing (reached 1-4 cm of 5 under load: raised)
HIP_MAX = 0.35                       # rad, lateral placement cap
LEVER = 0.27                         # m, wheel distance from the yaw axis along x (front 0.26, rear 0.28 from the CoM)
TURN_GAIN = 2.8                      # yaw placement (MK8 2.0: at 1x the reference turned 7 %; MK9 base gate at 2.0: 46-57 % of the command)
VY_GAIN = 1.4                        # MK9: lateral placement x1.4 (MK9 base gate at 1.0: sidewalk 33-50 % of the command)
VY_ON = 0.1                          # m/s of vy command for the full gait
WZ_ON = 0.2                          # rad/s of wz command for the full gait (turn in place)
VX_SLOW = (0.4, 0.8)                 # gait fades out between these forward commands (wheels roll above; the wheel law turns)
RAMP = 0.3                           # s, gate 0 -> 1
DT = 0.02
KP_NOM = 40.0                        # official leg stiffness
MASS = 22.914                        # robot mass (payload unknown to the policy: the residual adapts)
GRAV_COMP = 1.2                      # scale of the load compensation (1.0 still left the lift at 1-4 cm of 5)


def _hub(t1, t2):
    a = t1 + t2
    return -L1 * math.sin(t1) - L2 * math.sin(a), -L1 * math.cos(t1) - L2 * math.cos(a)


HUB_DEF = tuple(_hub(t1, t2) for t1, t2 in Q_DEF)


REC_HIP = (0.10, 0.15)               # MK9 recovery stepping: standing with hip abduction error 0.10 -> 0.15 rad fades the gait in
REC_THIGH = (0.25, 0.35)             # or a thigh off its stance angle by 0.25 -> 0.35 rad (legs crossed after a push)
REC_CMD = 0.05                       # only with a zero command (|vx|, |vy|, |wz| below this)
# per-stage overrides from constants (MK9_CFG): the exported DeployPolicy reads these same module values
try:
    import constants as _C
    TURN_GAIN = float(getattr(_C, "SG_TURN_GAIN", TURN_GAIN))
    VY_GAIN = float(getattr(_C, "SG_VY_GAIN", VY_GAIN))
    REC_HIP = tuple(getattr(_C, "SG_REC_HIP", REC_HIP))
    REC_THIGH = tuple(getattr(_C, "SG_REC_THIGH", REC_THIGH))
except ImportError:
    pass


def gate_target(xp, cmd, qrel=None):
    """cmd (..., 3), qrel (..., 16) observed joint offsets from the stance pose (optional) -> (...).
    MK9: with qrel, a standing robot whose legs are splayed / crossed (after a push) also steps: in-place steps with zero
    lateral amplitude put every leg back at the stance pose (a wheel cannot slide sideways; it has to be lifted)."""
    vx, vy, wz = cmd[..., 0], cmd[..., 1], cmd[..., 2]
    slow = xp.clip(1.0 - (xp.abs(vx) - VX_SLOW[0]) / (VX_SLOW[1] - VX_SLOW[0]), 0.0, 1.0)
    g = xp.clip(xp.maximum(xp.abs(vy) / VY_ON, xp.abs(wz) / WZ_ON * slow), 0.0, 1.0)
    if qrel is None:
        return g
    hip = xp.max(xp.abs(qrel[..., 0::4]), axis=-1) if xp.__name__ != "torch" else xp.abs(qrel[..., 0::4]).amax(dim=-1)
    thigh = xp.max(xp.abs(qrel[..., 1::4]), axis=-1) if xp.__name__ != "torch" else xp.abs(qrel[..., 1::4]).amax(dim=-1)
    stand = (xp.abs(vx) < REC_CMD) & (xp.abs(vy) < REC_CMD) & (xp.abs(wz) < REC_CMD)
    rec = xp.maximum(xp.clip((hip - REC_HIP[0]) / (REC_HIP[1] - REC_HIP[0]), 0.0, 1.0),
                     xp.clip((thigh - REC_THIGH[0]) / (REC_THIGH[1] - REC_THIGH[0]), 0.0, 1.0))
    return xp.maximum(g, xp.where(stand, rec, 0.0 * rec))


def gate_next(xp, g_prev, cmd, qrel=None):
    step = DT / RAMP
    return g_prev + xp.clip(gate_target(xp, cmd, qrel) - g_prev, -step, step)


def phase_next(xp, phase, g):
    p = phase + FREQ * DT * (g > 0.0)
    return p - xp.floor(p)


def leg_offsets(xp, phase, g, cmd):
    """phase, g (...); cmd (..., 3) -> joint-angle offsets dict of (..., 4) arrays: hip, thigh, calf; plus swing mask, lift."""
    off = xp.asarray(OFFSETS) if xp.__name__ != "torch" else xp.tensor(OFFSETS, dtype=phase.dtype, device=phase.device)
    xl = xp.asarray(X_LEVER) if xp.__name__ != "torch" else xp.tensor(X_LEVER, dtype=phase.dtype, device=phase.device)
    p = phase[..., None] + off
    p = p - xp.floor(p)
    swing = p < SWING
    s_sw = xp.clip(p / SWING, 0.0, 1.0)
    s_st = xp.clip((p - SWING) / (1.0 - SWING), 0.0, 1.0)
    # swing: cubic Hermite -1 -> +1 whose end slopes equal the stance sweep slope (no velocity jump at lift-off / touchdown)
    m = -2.0 * SWING / (1.0 - SWING)
    h00, h10, h01, h11 = 2 * s_sw ** 3 - 3 * s_sw ** 2 + 1, s_sw ** 3 - 2 * s_sw ** 2 + s_sw, -2 * s_sw ** 3 + 3 * s_sw ** 2, s_sw ** 3 - s_sw ** 2
    shape = xp.where(swing, -h00 + m * h10 + h01 + m * h11, 1.0 - 2.0 * s_st)
    t_st = (1.0 - SWING) / FREQ
    A = 0.5 * t_st * (VY_GAIN * cmd[..., 1:2] + cmd[..., 2:3] * TURN_GAIN * LEVER * xl)
    gg = g[..., None]
    hip = xp.clip(gg * A * shape / LEG_DZ, -HIP_MAX, HIP_MAX)
    lift = xp.where(swing, gg * LIFT * xp.sin(math.pi * s_sw) ** 2, 0.0 * s_sw)
    # planar IK at the lifted hub: same x as the stance pose, z raised by `lift`
    if xp.__name__ == "torch":
        xd = xp.tensor([h[0] for h in HUB_DEF], dtype=phase.dtype, device=phase.device)
        zd = xp.tensor([h[1] for h in HUB_DEF], dtype=phase.dtype, device=phase.device)
        t1d = xp.tensor([q[0] for q in Q_DEF], dtype=phase.dtype, device=phase.device)
        t2d = xp.tensor([q[1] for q in Q_DEF], dtype=phase.dtype, device=phase.device)
    else:
        xd, zd = xp.asarray([h[0] for h in HUB_DEF]), xp.asarray([h[1] for h in HUB_DEF])
        t1d, t2d = xp.asarray([q[0] for q in Q_DEF]), xp.asarray([q[1] for q in Q_DEF])
    x = xd + 0.0 * lift
    z = zd + lift
    d = xp.clip(xp.sqrt(x * x + z * z), abs(L1 - L2) + 1e-3, L1 + L2 - 1e-3)
    c = xp.clip((d * d - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -1.0, 1.0)
    t2 = -xp.arccos(c)
    t1 = xp.arctan2(-x, -z) - xp.arctan2(L2 * xp.sin(t2), L1 + L2 * xp.cos(t2))
    # load compensation: swing weight w = sin(pi s) for this leg and for the other diagonal pair (phase + 0.5)
    w_self = xp.where(swing, xp.sin(math.pi * s_sw) ** 2, 0.0 * s_sw)            # sin^2: no kink at lift-off / touchdown
    po = p + 0.5
    po = po - xp.floor(po)
    w_other = xp.where(po < SWING, xp.sin(math.pi * xp.clip(po / SWING, 0.0, 1.0)) ** 2, 0.0 * s_sw)
    w0 = MASS * 9.81 / 4.0
    dW = gg * w0 * (w_other - w_self)
    zp = -L1 * xp.cos(t1) - L2 * xp.cos(t1 + t2)                 # planar wheel height at the reference (negative)
    ch, sh = xp.cos(hip), xp.sin(hip)
    k = GRAV_COMP / KP_NOM
    hip_c = k * (w0 + dW) * sh * zp                              # tau_hip   = -W d(cos(h) zp)/dh = W sin(h) zp
    th_c = -k * dW * ch * (L1 * xp.sin(t1) + L2 * xp.sin(t1 + t2))   # tau_thigh = -dW cos(h) d zp / d t1
    ca_c = -k * dW * ch * (L2 * xp.sin(t1 + t2))                 # tau_calf  = -dW cos(h) d zp / d t2
    return {"hip": hip + hip_c, "thigh": t1 - t1d + th_c, "calf": t2 - t2d + ca_c, "swing": swing, "lift": lift,
            "hip_geom": hip, "thigh_geom": t1 - t1d, "calf_geom": t2 - t2d}


def step_ff(xp, phase, g, cmd):
    """Action-unit offsets (..., 16) in joint order FL(hip, thigh, calf, wheel), FR, RL, RR. Wheels 0."""
    o = leg_offsets(xp, phase, g, cmd)
    z = 0.0 * o["hip"]
    cols = []
    for i in range(4):
        cols += [o["hip"][..., i] / 0.125, o["thigh"][..., i] / 0.25, o["calf"][..., i] / 0.25, z[..., i]]
    return xp.stack(cols, axis=-1) if xp.__name__ != "torch" else xp.stack(cols, dim=-1)

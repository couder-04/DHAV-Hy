"""Speed-scheduled CPG: four coupled phase oscillators + foot-path pattern layer.

Pure, batched, TorchScript-compatible functions shared by training and export,
so the deployed module runs the *same* equations the policy was trained on.

Rhythm generation (Ijspeert 2008; Bellegarda & Ijspeert CPG-RL 2022, AllGaits 2024)

    d(theta_i)/dt = 2 pi f(v) + sum_{j != i} w sin(theta_j - theta_i - Psi_ji)
    Psi_ji        = 2 pi (psi_j - psi_i)

For equal f the phase differences have a Lyapunov function
V = sum_{i<j} [1 - cos(theta_j - theta_i - Psi_ji)], and the locked pattern is
exponentially stable with rate 4w for all-to-all coupling. With w=10 a perturbed
leg re-locks with time constant 1/(4w) = 25 ms.

Gait as a function of speed (values for M = 22.9 kg, hip height 0.44 m)

    Heglund & Taylor 1988:  v_tg = 1.54 M^0.216 = 3.03 m/s
                            f_tg = 4.19 M^-0.15 = 2.62 Hz; f rises ~1.55x over the trot
    Alexander & Jayes 1983: Froude 2-3 at v^2/(g h) gives 2.97-3.63 m/s

Trot:   diagonals in phase, pairs half a cycle apart. Each hind leg lags its
        diagonal fore leg by `delta` (fore-first diagonal dissociation).
Gallop: horse-style transverse, left lead (Hildebrand 1977). In stride order:
        RR 0.0, RL 0.1, FR 0.5, FL 0.6. Re-anchored to FL = 0 below.

Hybrid rolling + stepping. A loaded wheel obeys the rolling constraint v_hub = omega*R
(Bjelonic et al. 2019) and its hub sweeps rearward at v_leg, so the two motions are in
SERIES: the same ground force f passes through wheel and leg and their speeds add,

    v = omega*R + v_leg,    P_wheel = f*omega*R,    P_leg = f*v_leg,
    f*R = tau_motor(omega) - b*omega - tau_c - c_rr*N.

A free-rolling wheel transmits no force, so a leg sweep alone cannot propel the body;
and near omega = 38 rad/s the motor has no surplus, so rolling alone stalls. Rolling
resistance measured in the MJCF contact model is c_rr*N = 0.58 N.m per wheel, which puts
the rolling-only ceiling at 3.08 m/s. analysis/hybrid/optimal_split.py solves for the
split with the real leg Jacobian and motor curves: rim speed ~ 1.0 + 0.29 v, about half of
v, feasible to ~4.75 m/s unloaded and ~4.5 m/s with 10 kg.

Wheel law, per leg:

    omega*_i(phi_i) = (v_ref - v_leg)/R + C_i(phi_i) * d_omega

First term: no-slip rolling and zero touchdown mismatch. Second: stance-synchronous torque
pulse, d_omega = tau_stance/k_d through the velocity-mode wheel drive.

Launch phase. Thrust needs ground contact and only the wheels can use the full grip from
rest, so a large speed step from near standstill latches launch mode. The gait amplitude
is held at zero (all four wheels down), the speed reference ramps at the launch rate
instead of the gait rate, and the wheels get a torque lead split by load transfer,
F_r/F_f = N_r/N_f, which is every wheel at the same friction ratio (docs/launch_physics.md).
Past v_release the gate opens over `span` and the gait takes over.

Two gallops (Hildebrand 1959; Bertram & Gutmann 2009). Transverse, the horse: landing and
take-off contralateral, hind then fore with the same lead, RR .0 RL .1 FR .5 FL .6.
Rotary, the cheetah: landing and take-off ipsilateral, RR .0 RL .1 FL .5 FR .6, so the
footfalls circle the body. A horse's legs have "little lateral and nearly equal straddle"
and it avoids interference by timing; a cheetah must straddle its forelimbs with its hind
limbs. On this robot the hips sit 0.448 m apart, so a hind wheel never passes a fore wheel
and the transverse argument does not bind; the clearance is enforced directly instead.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import Tensor

# Leg order everywhere: FL, FR, RL, RR.
L1 = 0.25          # thigh, m (dhav1w.xml)
L2 = 0.22088       # calf to axle, sagittal, m (dhav1w.xml)
THIGH0 = (0.65, 0.65, 0.87, 0.87)                  # default pose, rad
CALF0 = (-1.44, -1.44, -1.37528, -1.37528)
CALF_RANGE = (-2.80, -0.86)
WHEEL_RADIUS = 0.086
V_TROT_GALLOP = 3.03
V_ROLL = 3.1       # wheel ground speed the stroke schedule assumes, m/s (0.9 x 3.44)


def trot_bias(delta: float, device: torch.device) -> Tensor:
    return torch.tensor([0.0, 0.5, 0.5 + delta, delta], device=device)


def gallop_bias(device: torch.device) -> Tensor:
    # Stride order RR .0, RL .1, FR .5, FL .6, minus .6 so FL = 0 and written so
    # linear blending from trot takes the short way round the circle.
    return torch.tensor([0.0, 0.9, 0.5, 0.4], device=device)


def schedule(v: Tensor, freq_scale: float = 1.0) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """v [B] (m/s, >=0) -> (f Hz, duty beta, gallop blend g, half stroke d m, gait_on)."""
    a = torch.clamp(v - 0.5, 0.0, 2.5)      # trot range, 0.5 -> 3.0 m/s
    b = torch.clamp(v - 3.0, 0.0, 3.5)      # gallop range, 3.0 -> 6.5 m/s
    f = (1.6 + 0.40 * a + 0.167 * b) * freq_scale   # 1.6 -> 2.6 -> 3.2 Hz
    beta = 0.55 - 0.06 * a - 0.04 * b               # 0.55 -> 0.40 -> 0.26
    g = torch.sigmoid((v - 3.03) / 0.15)   # V_TROT_GALLOP
    # Fit to analysis/hybrid/optimal_split.py: rim = min(v - 0.4, 1.0 + 0.29 v), soft.
    rim_opt = -torch.logsumexp(torch.stack((-(v - 0.4) * 8.0, -(1.0 + 0.29 * v) * 8.0)), dim=0) / 8.0
    v_leg = torch.clamp(v - rim_opt, 0.1, 3.0)
    d = torch.clamp(v_leg * beta / (2.0 * f), 0.02, 0.16)
    on = torch.clamp((v - 0.3) / 0.3, 0.0, 1.0)
    return f, beta, g, d, on


def phase_bias(g: Tensor, delta: float, rotary: float = 0.0) -> Tensor:
    """g [B] -> per-leg phase bias psi [B,4] in cycles. rotary 0 transverse, 1 rotary."""
    t = torch.tensor([0.0, 0.5, 0.5 + delta, delta], device=g.device)
    tr = torch.tensor([0.0, 0.9, 0.5, 0.4], device=g.device)     # FL anchored: RR .4 RL .5 FR .9
    ro = torch.tensor([0.0, 0.1, 0.6, 0.5], device=g.device)     # FL anchored: RR .5 RL .6 FR .1
    h = tr + rotary * (ro - tr)
    return t + g.unsqueeze(1) * (h - t)


def heading_rate(wy: Tensor, wz: Tensor, gy: Tensor, gz: Tensor) -> Tensor:
    """World yaw rate from body rates and the projected gravity vector.

    The body z gyro is not heading rate: r = psi_dot cos(t) cos(f) - t_dot sin(f), and a
    gallop oscillates in pitch t and roll f out of phase, so t_dot sin(f) rectifies to a
    steady bias, the coning error of strapdown navigation. Measured on rotary r2 at 5 m/s
    over 30 s: true yaw -18.08 deg, integrated body gyro -1.15 deg. Inverting the Euler
    kinematics gives psi_dot = (q sin(f) + r cos(f)) / cos(t), and gravity in the body
    frame is (sin(t), -cos(t) sin(f), -cos(t) cos(f)), so the attitude is not needed:

        psi_dot = -(q gy + r gz) / (gy^2 + gz^2)        integrates to -18.08 deg on that run
    """
    return -(wy * gy + wz * gz) / (gy * gy + gz * gz).clamp(min=0.25)


def yaw_hold(psi: Tensor, psi_i: Tensor, psi_dot: Tensor, wz_cmd: Tensor, v_ref: Tensor, dt: float,
             k: float, ki: float = 0.0, lim: float = 0.6) -> Tuple[Tensor, Tensor, Tensor]:
    """Heading outer loop: integrate the heading rate going straight, command the error away.

    psi_dot comes from heading_rate, not the body gyro. A gait with a yaw bias per stride
    has a heading that grows without bound, and an MLP with 0.12 s of history cannot see
    it. With an inner loop that tracks wz the heading obeys psi_dot = bias + u. Proportional u = -k psi settles at psi = bias/k, a constant
    error: 15 deg on rotary r2, 56 m sideways by 210 m. Adding -ki * int(psi) gives
    psi_ddot + k psi_dot + ki psi = 0 for constant bias, so psi goes to zero, critically
    damped at ki = k^2/4. Clamped so the integral cannot wind up past the yaw limit.
    """
    on = (wz_cmd.abs() < 0.02) & (v_ref > 0.5)
    psi = torch.where(on, psi + psi_dot * dt, torch.zeros_like(psi))
    if ki > 0.0:
        psi_i = torch.where(on, torch.clamp(psi_i + psi * dt, -lim / ki, lim / ki), torch.zeros_like(psi))
    out = torch.where(on, torch.clamp(-k * psi - ki * psi_i, -lim, lim), wz_cmd)
    return psi, psi_i, out


def hip_limits(adduct: float, abduct: float, device: torch.device) -> Tuple[Tensor, Tensor]:
    """Hip target bounds [4] (lo, hi), FL FR RL RR. Left adducts negative, right positive.

    Measured in the MJCF: left and right wheels touch near 0.35 rad of adduction in the tall
    running stance, and keep 9 cm at 0.25 rad and 14 cm at 0.20 rad.
    """
    lo = torch.tensor([-adduct, -abduct, -adduct, -abduct], device=device)
    hi = torch.tensor([abduct, adduct, abduct, adduct], device=device)
    return lo, hi


def launch_update(latch: Tensor, v_ref: Tensor, v_cmd: Tensor, v_release: float,
                  span: float = 0.5) -> Tensor:
    """Latch on a large speed step from near rest, clear once the gait has taken over."""
    go = (v_ref < 0.5) & (v_cmd > 1.5)
    latch = torch.where(go, torch.ones_like(latch), latch)
    # Also clear on reaching the command: below v_release + span it would never open.
    done = (v_ref >= v_release + span) | (v_ref >= v_cmd - 0.05) | (v_cmd < 0.5)
    return torch.where(done, torch.zeros_like(latch), latch)


def launch_gate(latch: Tensor, v_ref: Tensor, v_release: float, span: float = 0.5) -> Tensor:
    """Gait authority [B]: 1 free, 0 all wheels down and driving."""
    return 1.0 - latch * (1.0 - torch.clamp((v_ref - v_release) / span, 0.0, 1.0))


def advance(theta: Tensor, r: Tensor, dr: Tensor, v_ref: Tensor, v_cmd: Tensor,
            dt: float, delta: float, w: float, accel: float,
            freq_scale: float, latch: Tensor, accel_launch: float,
            v_release: float, rotary: float = 0.0,
            substeps: int = 5) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """One policy tick. theta [B,4], r/dr/v_ref/v_cmd/latch [B]. accel_launch 0 disables launch."""
    # Rate-limited speed reference: the schedule sees a physically reachable ramp.
    if accel_launch > 0.0:
        latch = launch_update(latch, v_ref, v_cmd, v_release)
        rate = accel + latch * (accel_launch - accel)
    else:
        rate = torch.full_like(v_ref, accel)
    step = rate * dt
    v_ref = v_ref + torch.max(torch.min(v_cmd.clamp(min=0.0) - v_ref, step), -step)
    f, _b, g, _d, on = schedule(v_ref, freq_scale)
    on = on * launch_gate(latch, v_ref, v_release)
    psi = phase_bias(g, delta, rotary) * 2.0 * math.pi    # [B,4]
    h = dt / float(substeps)
    a = 150.0                                             # amplitude convergence
    for _i in range(substeps):
        diff = theta.unsqueeze(1) - theta.unsqueeze(2)    # [B,i,j] = theta_j - theta_i
        bias = psi.unsqueeze(1) - psi.unsqueeze(2)        # [B,i,j] = psi_j - psi_i
        coupling = w * torch.sin(diff - bias).sum(dim=2)  # j == i term is sin(0) = 0
        theta = theta + h * (2.0 * math.pi * f.unsqueeze(1) + coupling)
        ddr = a * (a / 4.0 * (on - r) - dr)               # critically damped, CPG-RL eq.1
        dr = dr + h * ddr
        r = r + h * dr
    theta = torch.remainder(theta, 2.0 * math.pi)
    return theta, r, dr, v_ref, latch


def contact_schedule(theta: Tensor, beta: Tensor, on: Tensor, kappa: float = 0.03) -> Tensor:
    """Smoothed desired stance indicator C_i in [0,1]; stance is phi in [0, beta)."""
    phi = theta / (2.0 * math.pi)
    b = beta.unsqueeze(1)
    k = kappa * 1.41421356
    def_c0 = 0.5 * (1.0 + torch.erf(phi / k))
    def_c1 = 0.5 * (1.0 + torch.erf((phi - b) / k))
    def_c2 = 0.5 * (1.0 + torch.erf((phi - 1.0) / k))
    c = def_c0 * (1.0 - def_c1) + def_c2
    return 1.0 - on.unsqueeze(1) * (1.0 - c)


def foot_path(theta: Tensor, beta: Tensor, d: Tensor, clearance: float,
              press: float) -> Tuple[Tensor, Tensor]:
    """Foot offset (dx, dz) [B,4] about the neutral hub position.

    Stance: forward to back at constant speed 2 d f / beta, slight press.
    Swing:  back to forward on a smoothstep (C1 at both ends), lifted sinusoidally.
    """
    phi = theta / (2.0 * math.pi)
    b = beta.unsqueeze(1)
    stance = phi < b
    s = torch.where(stance, phi / b, (phi - b) / (1.0 - b))
    smooth = s * s * (3.0 - 2.0 * s)
    dd = d.unsqueeze(1)
    dx = torch.where(stance, dd * (1.0 - 2.0 * s), dd * (2.0 * smooth - 1.0))
    arc = torch.sin(math.pi * s)
    dz = torch.where(stance, -press * arc, clearance * arc)
    return dx, dz


def fk(thigh: Tensor, calf: Tensor) -> Tuple[Tensor, Tensor]:
    """Hub (x forward, z up) relative to the hip, for rotation about +y."""
    x = -0.25 * torch.sin(thigh) - 0.22088 * torch.sin(thigh + calf)
    z = -0.25 * torch.cos(thigh) - 0.22088 * torch.cos(thigh + calf)
    return x, z


def ik(x: Tensor, z: Tensor) -> Tuple[Tensor, Tensor]:
    """Analytic 2-link inverse of `fk`, knee-back branch (calf < 0)."""
    l1 = 0.25
    l2 = 0.22088
    cos_c = (x * x + z * z - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    calf = -torch.acos(torch.clamp(cos_c, -0.999, 0.999))
    calf = torch.clamp(calf, -2.80, -0.86)
    alpha = torch.atan2(l2 * torch.sin(calf), l1 + l2 * torch.cos(calf))
    thigh = torch.atan2(-x, -z) - alpha
    return thigh, calf


def leg_offsets(theta: Tensor, r: Tensor, v_ref: Tensor, clearance: float, press: float,
                freq_scale: float = 1.0) -> Tensor:
    """Feed-forward joint offsets [B,4,2] (thigh, calf) from the default pose."""
    _f, beta, _g, d, _on = schedule(v_ref, freq_scale)
    t0 = torch.tensor([0.65, 0.65, 0.87, 0.87], device=theta.device).unsqueeze(0)
    c0 = torch.tensor([-1.44, -1.44, -1.37528, -1.37528], device=theta.device).unsqueeze(0)
    x0, z0 = fk(t0, c0)
    dx, dz = foot_path(theta, beta, d, clearance, press)
    rr = r.unsqueeze(1)
    thigh, calf = ik(x0 + rr * dx, z0 + rr * dz)
    return torch.stack((thigh - t0, calf - c0), dim=2)


def wheel_targets(theta: Tensor, v_ref: Tensor, wheel_kd: float, tau_stance: float,
                  freq_scale: float, gate: Tensor, tau_launch_f: float = 0.0,
                  tau_launch_r: float = 0.0, wheel_law: float = 1.0) -> Tensor:
    """Wheel speed targets [B,4] rad/s.

    Gait: rolling constraint + stance torque pulse, scaled by wheel_law. Trained
    comparison: wheel_law 0 (the network sets the wheels) reached 4.83 m/s against 4.62
    with the law, and kept low-speed tracking, so the law is optional.
    Launch: plain rolling + a torque lead split by load transfer, fading out as the gate
    opens so the policy's own wheel behaviour takes over.
    """
    f, beta, _g, d, on = schedule(v_ref, freq_scale)
    v_leg = 2.0 * d * f / beta                     # the sweep the foot path really executes
    rim = v_ref - on * v_leg
    c = contact_schedule(theta, beta, on)
    run = rim.unsqueeze(1) / 0.086 + c * on.unsqueeze(1) * tau_stance / wheel_kd
    lead = torch.tensor([tau_launch_f, tau_launch_f, tau_launch_r, tau_launch_r],
                        device=theta.device).unsqueeze(0) / wheel_kd
    g_ = gate.unsqueeze(1)
    return g_ * wheel_law * run + (1.0 - g_) * (v_ref.unsqueeze(1) / 0.086 + lead)


def gait_obs(theta: Tensor, v_ref: Tensor, freq_scale: float, gate: Tensor) -> Tensor:
    """Policy-visible CPG state [B,10]: sin/cos per leg, gait_on, gallop blend."""
    _f, _b, g, _d, on = schedule(v_ref, freq_scale)
    on = on * gate
    return torch.cat((torch.sin(theta), torch.cos(theta), on.unsqueeze(1), g.unsqueeze(1)), dim=1)

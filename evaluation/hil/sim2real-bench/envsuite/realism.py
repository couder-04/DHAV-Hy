"""Real-world effects layered on top of ``sim.run_trial`` (opt-in, default off).

``Realism`` is a frozen description of the extra effects; every field defaults to
"off" (0 / 0.0), and ``Realism()`` leaves the simulation bit-identical to a run
without it. ``RealismState`` holds the per-trial random draws and internal state
(bias, encoder hysteresis, motor temperature, cable force, ...) and is called from
small guarded hooks in ``sim.run_trial``.

Effects (ranges and sources: ``factors.FACTORS``):

* sensing    - gyro bias, gravity bias, encoder offset/quantisation, stale frames,
               backlash (encoder hysteresis), transmission compliance (encoder sees deflection)
* timing     - command-delay jitter, action filter, control-rate jitter
* actuation  - per-joint strength mismatch, Coulomb joint friction, battery sag,
               motor heating with torque derating
* dynamics   - quadratic air drag (+ wind), trunk mass / COM error, cable drag, cable tug
* contact    - traction loss (wheel slip), rolling resistance, tyre/ground softness
* simulator  - timestep scale, solver-iteration scale (does the policy overfit the simulator?)

Simplifications, stated plainly:
* backlash and compliance act on what the *encoder* reports (motor-side measurement vs the
  true output shaft); the torque that reaches the output is not delayed through the gap.
* contact effects are applied to the ground geoms (the tyre and the ground are lumped
  together), because the terrain's contact parameters take priority over the wheel's.
* the thermal model is first-order with assumed constants (see ``THERM_*``).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

# thermal model constants (assumed; first-order winding temperature per joint)
THERM_AMBIENT_C = 25.0
THERM_K = 0.05          # W per (N.m)^2 of joint torque (copper-loss proxy)
THERM_C = 80.0          # J/K heat capacity
THERM_R = 1.2           # K/W to ambient
THERM_DERATE_FROM_C = 80.0
THERM_DERATE_TO_C = 120.0   # torque scale falls linearly 1 -> THERM_MIN_SCALE between the two
THERM_MIN_SCALE = 0.5
CABLE_TAU_S = 0.5       # correlation time of the random cable tug
JITTER_HOLD_AMP_S = 0.02  # delay-jitter amplitude when only ``jitter_hold_prob`` is set (assumed)


@dataclass(frozen=True)
class Realism:
    # --- sensing
    gyro_bias_std: float = 0.0          # rad/s, std of a per-trial constant bias on angular velocity
    grav_bias_std: float = 0.0          # std of a per-trial bias on the projected-gravity vector
    enc_offset_std: float = 0.0         # rad, per-trial constant offset on each leg joint encoder
    enc_quant_rad: float = 0.0          # rad, encoder resolution (0 = continuous)
    frame_drop_prob: float = 0.0        # probability a policy step sees the previous (stale) observation
    backlash_rad: float = 0.0           # rad, gear play: encoder reading lags the output by up to +-b/2
    compliance_rad_per_nm: float = 0.0  # rad/(N.m): encoder reads output + c * applied torque
    # --- timing
    cmd_jitter_s: float = 0.0           # extra command delay drawn uniform(0, x) every policy step
    action_lpf: float = 0.0             # 0..1, a = lpf*a_prev + (1-lpf)*a_new (actuator-side filter)
    rate_jitter_frac: float = 0.0       # each policy period is (1 +- U(0, x)) x nominal
    # --- actuation
    strength_mismatch_std: float = 0.0  # std of a per-joint torque scale around 1 (clipped 0.5..1.5)
    joint_friction_nm: float = 0.0      # Coulomb friction torque on the leg joints
    sag_per_kw: float = 0.0             # supply-voltage fraction lost per kW of mechanical power
    motor_temp_start_c: float = 0.0     # initial winding temperature (0 = thermal model off)
    # --- dynamics
    drag_coeff: float = 0.0             # N / (m/s)^2 on the trunk, F = -k |v_rel| v_rel
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0)   # m/s, world frame
    mass_scale_std: float = 0.0         # std of a per-trial trunk-mass scale around 1
    com_offset_std: float = 0.0         # m, std of a per-trial trunk COM shift (x, y, z)
    cable_drag_n: float = 0.0           # N, constant-magnitude force opposing horizontal motion
    cable_tug_std_n: float = 0.0        # N, std of a random (correlated) horizontal cable tug
    # --- contact (ground geoms)
    traction_loss: float = 0.0          # fraction of sliding friction lost (0.3 -> mu x 0.7)
    rolling_resistance: float = 0.0     # MuJoCo rolling-friction coefficient (m), needs condim 6
    tyre_softness: float = 0.0          # contact time-constant grows by (1 + x): squashier contact
    # --- simulator sensitivity (these perturb the *simulator*, not the robot)
    sim_dt_scale: float = 0.0           # physics timestep x scale (snapped to divide the policy period)
    solver_iter_scale: float = 0.0      # solver iterations x scale (fewer = looser contact solve)
    # --- added for the "Sim-to-real cases" checklist (all 0 = off)
    gyro_noise_std: float = 0.0         # rad/s, extra white noise on the gyro, per policy step (S1)
    gyro_drift_std: float = 0.0         # rad/s per sqrt(s), random-walk drift of the gyro bias (S2)
    grav_lag_s: float = 0.0             # s, first-order lag (IMU filter) on the projected gravity (S4)
    joint_vel_noise_std: float = 0.0    # rad/s, extra white noise on joint speed (S6)
    vel_from_angles: float = 0.0        # 0..1, blend of joint speed with (q - q_prev)/dt of the sensed angle (S6)
    jitter_hold_prob: float = 0.0       # prob. the previous delay jitter is held instead of redrawn (T3)
    compute_delay_s: float = 0.0        # s, network compute time added to every command delay (T7)
    kp_up_scale: float = 0.0            # leg kp x scale, stiffer-than-nominal side (PD gains)
    leg_kd_scale: float = 0.0           # leg kd x scale
    wheel_kd_scale: float = 0.0         # wheel kd x scale
    passive_damping_scale: float = 0.0  # MuJoCo joint damping x scale (gearbox viscous drag)
    wheel_friction_nm: float = 0.0      # Coulomb friction torque on the wheel joints
    torsional_friction: float = 0.0     # ground torsional friction coefficient (m), needs condim 6
    wheel_clip: float = 0.0             # rad/s, wheel speed-target clip (lower than the suite's 40)

    @property
    def active(self) -> bool:
        return any(v not in (0.0, (0.0, 0.0, 0.0)) for v in asdict(self).values())

    @property
    def jitter_max(self) -> float:
        """Upper bound of the per-step delay jitter (s)."""
        return self.cmd_jitter_s or (JITTER_HOLD_AMP_S if self.jitter_hold_prob else 0.0)


_WORLD_TYPES = (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_HFIELD)


class RealismState:
    """Per-trial realisation of a ``Realism`` (draws are seeded and reproducible)."""

    def __init__(self, r: Realism, rng: np.random.Generator, model: mujoco.MjModel, contract,
                 wheel_mask: np.ndarray):
        self.r, self.rng = r, rng
        self.n = len(contract.joint_names)
        self.leg = ~np.asarray(wheel_mask, dtype=bool)
        self.gyro_bias = rng.normal(0.0, r.gyro_bias_std, 3) if r.gyro_bias_std else np.zeros(3)
        self.grav_bias = rng.normal(0.0, r.grav_bias_std, 3) if r.grav_bias_std else np.zeros(3)
        self.enc_off = np.where(self.leg, rng.normal(0.0, r.enc_offset_std, self.n), 0.0) \
            if r.enc_offset_std else np.zeros(self.n)
        self.strength = np.clip(rng.normal(1.0, r.strength_mismatch_std, self.n), 0.5, 1.5) \
            if r.strength_mismatch_std else np.ones(self.n)
        self.wind = np.asarray(r.wind, dtype=np.float64)
        self._last_obs = None
        self._prev_action = None
        self.dropped = 0
        self._bl = None                       # backlash state (sensed angle)
        self.last_tau = np.zeros(self.n)      # last applied joint torque (for compliance)
        self.temp = np.full(self.n, r.motor_temp_start_c if r.motor_temp_start_c else THERM_AMBIENT_C)
        self.min_thermal_scale = 1.0
        self.cable = np.zeros(2)              # correlated random cable force (world x, y)
        self.max_cable_n = 0.0
        self.policy_dt = float(contract.policy_dt)
        self.gyro_walk = np.zeros(3)          # random-walk part of the gyro bias
        self._grav_f = None                   # IMU-filtered gravity state
        self._q_prev = None                   # previous sensed angle (speed from angles)
        self._jit_prev = None                 # previous delay jitter (held with jitter_hold_prob)
        # model-level errors act on a private copy so the caller's model is never modified
        self.model = copy.copy(model)
        m = self.model
        if r.passive_damping_scale:
            m.dof_damping[:] = m.dof_damping * r.passive_damping_scale
        base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.mass_scale = 1.0
        self.com_shift = np.zeros(3)
        if r.mass_scale_std:
            self.mass_scale = float(np.clip(rng.normal(1.0, r.mass_scale_std), 0.5, 1.5))
            m.body_mass[base] *= self.mass_scale
            m.body_inertia[base] *= self.mass_scale
        if r.com_offset_std:
            self.com_shift = rng.normal(0.0, r.com_offset_std, 3)
            m.body_ipos[base] += self.com_shift
        if r.traction_loss or r.rolling_resistance or r.tyre_softness or r.torsional_friction:
            world = np.where((m.geom_bodyid == 0) & np.isin(m.geom_type, _WORLD_TYPES))[0]
            m.geom_priority[world] = np.maximum(m.geom_priority[world], 2)   # beat the wheel's own contact
            if r.traction_loss:
                m.geom_friction[world, 0] *= max(1.0 - r.traction_loss, 0.05)
            if r.rolling_resistance:
                m.geom_friction[world, 2] = r.rolling_resistance
                m.geom_friction[world, 1] = 0.0     # condim 6 also enables torsional (spin) friction; zero it so
                m.geom_condim[world] = 6            # only rolling resistance changes, not turning resistance
            if r.torsional_friction:                # turning (spin) resistance of the contact patch
                m.geom_friction[world, 1] = r.torsional_friction
                m.geom_condim[world] = 6
            if r.tyre_softness:
                m.geom_solref[world, 0] *= 1.0 + r.tyre_softness
        if r.sim_dt_scale:
            n = max(1, int(round(self.policy_dt / (float(m.opt.timestep) * r.sim_dt_scale))))
            m.opt.timestep = self.policy_dt / n            # keeps policy_dt an exact multiple
        if r.solver_iter_scale:
            m.opt.iterations = max(1, int(round(m.opt.iterations * r.solver_iter_scale)))
            m.opt.ls_iterations = max(1, int(round(m.opt.ls_iterations * r.solver_iter_scale)))
        fj = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.free_dof = int(model.jnt_dofadr[fj[0]])

    # ---- sensing / timing -------------------------------------------------
    def encoder(self, q):
        """What the (motor-side) encoder reports: transmission deflection and gear backlash."""
        r = self.r
        if not (r.compliance_rad_per_nm or r.backlash_rad):
            return q
        out = q.copy()
        if r.compliance_rad_per_nm:
            out = out + np.where(self.leg, r.compliance_rad_per_nm * self.last_tau, 0.0)
        if r.backlash_rad:
            half = 0.5 * r.backlash_rad
            if self._bl is None:
                self._bl = out.copy()
            self._bl = np.clip(self._bl, out - half, out + half)
            out = np.where(self.leg, self._bl, out)
        return out

    def sense(self, ang_vel, proj_grav, q, dq):
        r = self.r
        if r.gyro_drift_std:                  # slow random walk of the bias
            self.gyro_walk = self.gyro_walk + r.gyro_drift_std * np.sqrt(self.policy_dt) * self.rng.standard_normal(3)
        ang_vel = ang_vel + self.gyro_bias + self.gyro_walk
        if r.gyro_noise_std:
            ang_vel = ang_vel + self.rng.normal(0.0, r.gyro_noise_std, 3)
        if r.grav_lag_s:                      # IMU filter lag: first-order low-pass on gravity
            if self._grav_f is None:
                self._grav_f = np.array(proj_grav, dtype=np.float64)
            self._grav_f = self._grav_f + (self.policy_dt / (r.grav_lag_s + self.policy_dt)) * (proj_grav - self._grav_f)
            proj_grav = self._grav_f
        proj_grav = proj_grav + self.grav_bias
        q = q + self.enc_off
        if r.enc_quant_rad:
            q = np.round(q / r.enc_quant_rad) * r.enc_quant_rad
        if r.vel_from_angles:                 # speed worked out from the (noisy, coarse) angle
            if self._q_prev is not None:
                dq_fd = np.where(self.leg, (q - self._q_prev) / self.policy_dt, dq)
                dq = (1.0 - r.vel_from_angles) * dq + r.vel_from_angles * dq_fd
            self._q_prev = q.copy()
        if r.joint_vel_noise_std:
            dq = dq + self.rng.normal(0.0, r.joint_vel_noise_std, dq.shape)
        cur = (ang_vel, proj_grav, q, dq)
        if r.frame_drop_prob and self._last_obs is not None and self.rng.random() < r.frame_drop_prob:
            self.dropped += 1
            return self._last_obs
        self._last_obs = cur
        return cur

    def filter_action(self, action):
        a = self.r.action_lpf
        if not a:
            return action
        out = action if self._prev_action is None else a * self._prev_action + (1.0 - a) * action
        self._prev_action = out.copy()
        return out

    def jitter(self) -> float:
        amp = self.r.jitter_max
        if not amp:
            return 0.0
        p = self.r.jitter_hold_prob
        if p and self._jit_prev is not None and self.rng.random() < p:
            return self._jit_prev              # hold the previous delay (bursty / sticky delay)
        self._jit_prev = float(self.rng.uniform(0.0, amp))
        return self._jit_prev

    def substeps(self, decim: int) -> int:
        """Physics substeps this policy period (control-rate jitter)."""
        j = self.r.rate_jitter_frac
        if not j:
            return decim
        return max(1, int(round(decim * (1.0 + float(self.rng.uniform(-j, j))))))

    # ---- actuation --------------------------------------------------------
    def voltage_factor(self, power_w: float) -> float:
        if not self.r.sag_per_kw:
            return 1.0
        return float(np.clip(1.0 - self.r.sag_per_kw * power_w / 1000.0, 0.5, 1.0))

    def thermal_scale(self) -> np.ndarray:
        s = 1.0 - (1.0 - THERM_MIN_SCALE) * np.clip(
            (self.temp - THERM_DERATE_FROM_C) / (THERM_DERATE_TO_C - THERM_DERATE_FROM_C), 0.0, 1.0)
        return s

    def torque(self, tau, dq, dt: float = 0.0):
        tau = tau * self.strength
        if self.r.motor_temp_start_c:
            tau = tau * self.thermal_scale()
            self.temp += dt * (THERM_K * tau * tau - (self.temp - THERM_AMBIENT_C) / THERM_R) / THERM_C
            self.min_thermal_scale = min(self.min_thermal_scale, float(self.thermal_scale().min()))
        if self.r.joint_friction_nm:
            tau = tau - np.where(self.leg, self.r.joint_friction_nm * np.tanh(dq / 0.05), 0.0)
        if self.r.wheel_friction_nm:
            tau = tau - np.where(self.leg, 0.0, self.r.wheel_friction_nm * np.tanh(dq / 0.05))
        self.last_tau = tau
        return tau

    # ---- dynamics ---------------------------------------------------------
    def drag_force(self, data: mujoco.MjData) -> np.ndarray:
        k = self.r.drag_coeff
        if not k:
            return np.zeros(3)
        v_rel = data.qvel[self.free_dof:self.free_dof + 3] - self.wind
        return -k * np.linalg.norm(v_rel) * v_rel

    def external_force(self, data: mujoco.MjData, dt: float) -> np.ndarray:
        """Air drag + cable drag + random cable tug, world frame, applied at the trunk."""
        f = self.drag_force(data)
        r = self.r
        if r.cable_drag_n:
            v = data.qvel[self.free_dof:self.free_dof + 2]
            sp = float(np.linalg.norm(v))
            if sp > 1e-9:
                f[:2] -= r.cable_drag_n * np.tanh(sp / 0.1) * v / sp
        if r.cable_tug_std_n:
            a = dt / CABLE_TAU_S                        # Ornstein-Uhlenbeck process
            self.cable += -self.cable * a + r.cable_tug_std_n * np.sqrt(2 * a) * self.rng.standard_normal(2)
            f[:2] += self.cable
            self.max_cable_n = max(self.max_cable_n, float(np.linalg.norm(self.cable)))
        return f

    def describe(self) -> dict:
        return {**asdict(self.r), "gyro_bias": self.gyro_bias.tolist(), "grav_bias": self.grav_bias.tolist(),
                "mass_scale": self.mass_scale, "com_shift": self.com_shift.tolist(),
                "strength": self.strength.tolist(), "frames_dropped": self.dropped,
                "sim_timestep": float(self.model.opt.timestep), "solver_iterations": int(self.model.opt.iterations)}

    def finish(self) -> dict:
        """End-of-trial diagnostics stored in the log."""
        return {"max_motor_temp_c": float(self.temp.max()), "min_thermal_torque_scale": self.min_thermal_scale,
                "max_cable_tug_n": self.max_cable_n, "frames_dropped": self.dropped}

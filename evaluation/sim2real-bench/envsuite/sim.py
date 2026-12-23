"""Reference evaluator: plain MuJoCo on CPU.

Builds each trial's model (robot MJCF + suite terrain + optional payload),
runs the policy at the contract's policy rate with the starter's PD +
DC-motor actuator law evaluated every physics step, applies the scripted
pushes, checks termination and records a 50 Hz log for the metrics.

Suite v1.1 (``SuiteProfile.hw_limits``) also caps every actuator at the
organiser's hardware torque and speed limits (``apply_hw_limits``), and the
dash envs switch from the go command to the stop command when the trunk
crosses the distance mark (``CommandSchedule``).

Suite v1.2 adds, per trial: a terrain override, actuator / timing stress
(``scenarios.Stress``: supply voltage, torque constant, leg Kp, command and
observation delay), velocity-impulse pushes, a payload that is attached
mid-run, a sinusoidal yaw-rate command, per-seed sensor noise and initial
joint perturbation, tilt >= 70 deg as a fall, and a detailed per-step record
(``envsuite.steplog.StepRecorder``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import mujoco
import numpy as np

from .config import SuiteConfig
from .contract import WHEEL_MASK, Contract, DCMotor, ObsBuilder
from .scenarios import EnvSpec, Payload, Stress, Trial, trial_terrain
from .suites import SuiteProfile, get_profile, per_joint

TILT_LIMIT_DEG = 70.0     # spec: terminate beyond 70 deg of pitch or roll
MIN_BASE_HEIGHT = 0.15    # trunk origin above local ground (nominal 0.44 m)
FALL_REASONS = ("tilt", "base_height", "trunk_contact", "sim_unstable")
JOINT_LIMIT_TOL = 1e-3    # rad beyond the MJCF range counts as a violation
OVERSPEED_TOL = 1.05      # |joint speed| above this x the speed limit counts as overspeed
LEG_PREFIXES = ("FL_", "FR_", "RL_", "RR_")


# ----------------------------------------------------------------------
def apply_hw_limits(c: Contract, profile: SuiteProfile) -> Contract:
    """Contract copy whose actuator limits respect the suite's hardware caps.

    Torque: ``min(deploy effort_limit / saturation_effort, hardware)``.
    Speed: the DC-motor no-load speed becomes ``min(deploy velocity_limit,
    hardware)``, so no torque is available to drive a joint past its limit;
    wheel velocity targets are clipped to the hardware speed.
    With ``profile.wheel_no_load_from_deploy`` (v1.2.2) the wheels keep the
    deploy no-load speed in the motor curve (the hardware wheel speed is the
    speed reached, not the zero-torque point); targets are still clipped.

    Under the measured plant (``profile.plant == "p50"``, v1.2.3) the returned
    contract still carries these deploy-side numbers, but ``stress_motor`` does
    not read them: the motor is ``envsuite.plant.MeasuredPlant`` (wheel no-load
    34 rad/s whatever deploy.yaml says). Only the wheel target clip is used.
    """
    if not profile.hw_limits:
        return c
    tq = per_joint(profile.hw_torque_nm)
    vel = per_joint(profile.hw_velocity_rads)
    wheel = WHEEL_MASK
    lo = np.where(wheel, np.maximum(c.target_lo, -vel), c.target_lo)
    hi = np.where(wheel, np.minimum(c.target_hi, vel), c.target_hi)
    v_nl = np.minimum(np.abs(c.velocity_limit), vel)
    if profile.wheel_no_load_from_deploy:
        v_nl = np.where(wheel, np.abs(c.velocity_limit), v_nl)
    return replace(c, effort_limit=np.minimum(np.abs(c.effort_limit), tq),
                   saturation_effort=np.minimum(np.abs(c.saturation_effort), tq),
                   velocity_limit=v_nl, target_lo=lo, target_hi=hi)


def hw_speed_limit(c: Contract, profile: SuiteProfile) -> np.ndarray:
    """Joint speed limit for the overspeed check and the logged limit:
    ``min(contract no-load speed, hardware speed)`` when hardware limits are on.
    Under the measured plant (``profile.plant == "p50"``, v1.2.3) it is the plant's
    zero-torque speed: 24.33 rad/s hip and thigh, 12.17 calf, 34 wheel."""
    if getattr(profile, "plant", "legacy") == "p50":
        from .plant import speed_limit
        return speed_limit("p50")
    lim = np.abs(c.velocity_limit)
    if profile.hw_limits:
        lim = np.minimum(lim, per_joint(profile.hw_velocity_rads))
    return lim


def build_model(cfg: SuiteConfig, env: EnvSpec, payload: Payload | None,
                offscreen: tuple[int, int] = (1280, 720),
                profile: SuiteProfile | None = None,
                joint_names: tuple[str, ...] | list[str] | None = None,
                terrain=None) -> mujoco.MjModel:
    """Robot + terrain (+ payload). ``profile`` defaults to suite v1 physics.

    With hardware limits on, the 16 policy actuators get ``ctrlrange`` (and
    their joints ``actuatorfrcrange``) set to the hardware torque caps, so
    the robot MJCF cannot impose a different limit than the suite (the
    starter MJCF caps the wheels at 14 Nm). The suite's own torque-speed
    clip then applies the effective limits.
    """
    profile = profile or get_profile("v1")
    spec = mujoco.MjSpec.from_file(str(cfg.robot_xml))
    spec.modelname = f"dhav_{env.id}"
    _add_visuals(spec, offscreen)
    (terrain if terrain is not None else env.terrain).add_to_spec(
        spec, friction_priority=profile.friction_priority)
    if profile.hw_limits:
        _hw_ctrlrange(spec, profile, joint_names or Contract().joint_names)
    if payload is not None:
        base = spec.body("base")
        b = base.add_body(name="eval_payload", pos=list(payload.pos))
        b.add_geom(name="eval_payload_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=list(payload.half_size), mass=float(payload.mass),
                   contype=0, conaffinity=0, rgba=[0.85, 0.25, 0.20, 1.0])
    return spec.compile()


def _hw_ctrlrange(spec: mujoco.MjSpec, profile: SuiteProfile, joint_names) -> None:
    tq = per_joint(profile.hw_torque_nm)
    lim = {n: float(tq[i]) for i, n in enumerate(joint_names)}
    for a in spec.actuators:
        jn = a.target
        if jn not in lim:
            continue
        g = float(a.gear[0]) or 1.0
        r = lim[jn] / abs(g)
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.ctrlrange = [-r, r]
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_FALSE
        j = spec.joint(jn)
        if j is not None:
            j.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
            j.actfrcrange = [-lim[jn], lim[jn]]


def _add_visuals(spec: mujoco.MjSpec, offscreen):
    spec.visual.global_.offwidth = max(int(offscreen[0]), 640)
    spec.visual.global_.offheight = max(int(offscreen[1]), 480)
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    spec.visual.quality.shadowsize = 2048
    spec.add_texture(name="envsuite_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.55, 0.70, 0.85], rgb2=[0.95, 0.97, 1.0], width=256, height=1536)
    spec.add_texture(name="envsuite_grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.36, 0.40, 0.45], rgb2=[0.46, 0.50, 0.55],
                     mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.6, 0.6, 0.6],
                     width=300, height=300)
    mat = spec.add_material(name="envsuite_grid", texuniform=True, texrepeat=[1, 1],
                            reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "envsuite_grid"
    light = spec.worldbody.add_light(name="envsuite_sun", pos=[0, 0, 30], dir=[0.3, 0.2, -1],
                                     diffuse=[0.6, 0.6, 0.6], castshadow=True)
    try:
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    except AttributeError:  # older MuJoCo
        light.directional = True


# ----------------------------------------------------------------------
@dataclass
class TrialLog:
    trial: str
    dt: float
    t: list = field(default_factory=list)
    pos: list = field(default_factory=list)
    rpy: list = field(default_factory=list)
    lin_vel_b: list = field(default_factory=list)
    ang_vel_b: list = field(default_factory=list)
    cmd: list = field(default_factory=list)
    seg: list = field(default_factory=list)
    measure: list = field(default_factory=list)
    height_above_ground: list = field(default_factory=list)
    power: list = field(default_factory=list)
    limit_violation: list = field(default_factory=list)
    self_collision: list = field(default_factory=list)
    torque_saturated: list = field(default_factory=list)
    leg_collision: list = field(default_factory=list)
    overspeed: list = field(default_factory=list)
    push_events: list = field(default_factory=list)
    termination: str = "timeout"
    energy_j: float = 0.0
    total_mass: float = 0.0
    joint_limit_counts: dict = field(default_factory=dict)
    max_limit_overshoot: float = 0.0
    sim_steps: int = 0
    max_abs_torque: list = field(default_factory=list)
    """Per joint, max |actuator torque| applied (Nm, joint side)."""
    max_abs_speed: list = field(default_factory=list)
    """Per joint, max |joint speed| reached (rad/s)."""
    torque_limit: list = field(default_factory=list)
    velocity_limit: list = field(default_factory=list)
    dash: dict = field(default_factory=dict)
    """Dash envs: go/cross/stop times (s) and the commanded go speed."""
    mass_t: list = field(default_factory=list)
    """v1.2: total robot mass (kg, payload included once attached) per step."""
    joint_energy_j: list = field(default_factory=list)
    """v1.2: per-joint sum of |tau * qdot| * dt (J)."""
    steps: dict = field(default_factory=dict)
    """v1.2: detailed per-step arrays from envsuite.steplog.StepRecorder."""
    randomised: dict = field(default_factory=dict)
    """v1.2: per-seed draws (noise std, initial joint offsets) and the stress setting."""
    term_step: int = -1

    def arrays(self) -> dict[str, np.ndarray]:
        keys = ("t", "pos", "rpy", "lin_vel_b", "ang_vel_b", "cmd", "seg", "measure",
                "height_above_ground", "power", "limit_violation", "self_collision",
                "torque_saturated", "leg_collision", "overspeed")
        return {k: np.asarray(getattr(self, k)) for k in keys}


class Robot:
    """Index bookkeeping for one compiled model."""

    def __init__(self, model: mujoco.MjModel, c: Contract):
        self.m, self.c = model, c
        self.base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in c.joint_names]
        if min(jids) < 0:
            missing = [n for n, j in zip(c.joint_names, jids) if j < 0]
            raise ValueError(f"robot MJCF lacks joints {missing}")
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.act = np.full(len(jids), -1)
        for a in range(model.nu):
            if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
                jid = model.actuator_trnid[a, 0]
                if jid in jids:
                    self.act[jids.index(jid)] = a
        if (self.act < 0).any():
            raise ValueError("every policy joint needs a MuJoCo actuator")
        gear = model.actuator_gear[self.act, 0]
        self.gear = np.where(gear == 0, 1.0, gear)
        self.limited = np.array([bool(model.jnt_limited[j]) for j in jids])
        self.lo = np.array([model.jnt_range[j, 0] for j in jids])
        self.hi = np.array([model.jnt_range[j, 1] for j in jids])
        fj = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.free_q = model.jnt_qposadr[fj[0]]
        robot_bodies = set()
        for b in range(1, model.nbody):
            root = b
            while model.body_parentid[root] != 0:
                root = model.body_parentid[root]
            if root == self.base_id:
                robot_bodies.add(b)
        self.robot_bodies = robot_bodies
        # leg index (0..3 for FL, FR, RL, RR) of every robot body, -1 for the trunk
        self.body_leg = {}
        for b in robot_bodies:
            leg, bb = -1, b
            while bb not in (0, self.base_id):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bb) or ""
                hit = [i for i, pre in enumerate(LEG_PREFIXES) if name.startswith(pre)]
                if hit:
                    leg = hit[0]
                    break
                bb = model.body_parentid[bb]
            self.body_leg[b] = leg
        self.base_geoms = {g for g in range(model.ngeom)
                           if model.geom_bodyid[g] == self.base_id and model.geom_contype[g] | model.geom_conaffinity[g]}
        self.mass = float(model.body_subtreemass[self.base_id])
        self.mjcf_ctrl_lo = model.actuator_ctrlrange[self.act, 0]
        self.mjcf_ctrl_hi = model.actuator_ctrlrange[self.act, 1]
        self.ctrl_limited = model.actuator_ctrllimited[self.act].astype(bool)


def _delayed(hist, t_eff: float) -> np.ndarray:
    """Latest target issued at or before ``t_eff`` (hist: oldest first)."""
    out = hist[0][1]
    for ti, tg in hist:
        if ti <= t_eff + 1e-12:
            out = tg
        else:
            break
    return out


def _rot_rpy(R: np.ndarray) -> tuple[float, float, float]:
    roll = math.atan2(R[2, 1], R[2, 2])
    pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


class CommandSchedule:
    """Which segment / command is active.

    Time-based for ordinary envs (segment k runs from ``sum(durations[:k])``).
    For dash envs the go segment is held until the trunk has advanced
    ``dash.distance`` along +x (or ``max_go_s`` ran out), then the next
    segment (stop) runs for its own duration and the run ends.
    """

    def __init__(self, env: EnvSpec, trial: Trial, policy_dt: float):
        self.env, self.trial = env, trial
        self.seg_starts = np.cumsum([0.0] + [s.duration for s in trial.schedule])
        self.total = float(self.seg_starts[-1])
        self.n_steps = int(round(self.total / policy_dt))
        # custom trials too short to hold a go segment fall back to time mode
        self.dash = env.dash if (env.dash is not None
                                 and len(trial.schedule) > env.dash.go_segment) else None
        if self.dash is not None:
            g = self.dash.go_segment
            self.go_start = float(self.seg_starts[g])
            self.t_cross: float | None = None
            self.t_stop: float | None = None
            self.done = False
            self._hist: list[tuple[float, float]] = []

    def at(self, t: float, x_rel: float) -> tuple[int, float]:
        """Segment index and its start time at time ``t``, trunk ``x_rel`` from the start."""
        if self.dash is None:
            k = int(np.searchsorted(self.seg_starts, t + 1e-9, side="right") - 1)
            k = min(k, len(self.trial.schedule) - 1)
            return k, float(self.seg_starts[k])
        g, dsh = self.dash.go_segment, self.dash
        if t + 1e-9 < self.go_start:
            k = int(np.searchsorted(self.seg_starts, t + 1e-9, side="right") - 1)
            return k, float(self.seg_starts[k])
        if self.t_stop is None:
            if x_rel >= dsh.distance:
                self.t_cross = self.t_stop = t
            elif t - self.go_start >= dsh.max_go_s - 1e-9:
                self.t_stop = t
        if self.t_stop is None:
            return g, self.go_start
        stop_len = self.trial.schedule[g + 1].duration if g + 1 < len(self.trial.schedule) else dsh.stop_s
        if t - self.t_stop >= stop_len - 1e-9:
            self.done = True
        return min(g + 1, len(self.trial.schedule) - 1), self.t_stop

    def stalled(self, t: float, x_rel: float) -> bool:
        """Dash only: little progress in the last window while still going."""
        if self.dash is None or self.t_stop is not None or t < self.go_start:
            return False
        dsh = self.dash
        self._hist.append((t, x_rel))
        if t - self.go_start < dsh.stall_after_s:
            return False
        while self._hist and self._hist[0][0] < t - dsh.stall_window_s - 1e-9:
            self._hist.pop(0)
        return x_rel - self._hist[0][1] < dsh.stall_min_m

    @property
    def max_steps(self) -> int:
        return self.n_steps


def stress_motor(c: Contract, st: Stress | None, profile: SuiteProfile | None = None,
                 plant: str | None = None, wheel_vnl: float | None = None):
    """The torque-speed limiter of a trial, under a supply-voltage factor fV and a
    torque-constant factor fk.

    ``plant`` (default: the profile's, and ``"p50"`` when neither is given) picks the law:

    * ``"p50"``: the measured robot (``envsuite.plant.MeasuredPlant``). Torque scales with
      fV * fk; the wheel no-load speed (``wheel_vnl``, default 34 rad/s) is absolute.
    * ``"legacy"``: the linear DC law of the deploy contract, as suites up to v1.2.2 run it.
      Stall torque scales with fV * fk, no-load speed with fV / fk, the current-limit
      torque cap with fk.
    """
    from .plant import motor_for
    mode = plant or (getattr(profile, "plant", "legacy") if profile is not None else "p50")
    if mode == "legacy" and st is None:
        return DCMotor(c.effort_limit, c.saturation_effort, c.velocity_limit)
    fv, fk = (float(st.voltage), float(st.kt)) if st is not None else (1.0, 1.0)
    return motor_for(c, mode, voltage=fv, kt=fk, wheel_vnl=wheel_vnl)


def available_torque(motor, tau: np.ndarray, dq: np.ndarray) -> np.ndarray:
    """Torque available in the direction of ``tau`` at joint speed ``dq`` (>= 0)."""
    if hasattr(motor, "limits"):                      # the measured plant
        lo, hi = motor.limits(dq)
    else:
        v = np.clip(dq, -motor.v_corner, motor.v_corner)
        hi = np.minimum(motor.sat * (1.0 - v / motor.v_nl), motor.effort)
        lo = np.maximum(motor.sat * (-1.0 - v / motor.v_nl), -motor.effort)
    return np.maximum(np.where(tau >= 0, hi, -lo), 0.0)


def run_trial(model: mujoco.MjModel, env: EnvSpec, trial: Trial, policy, contract: Contract,
              video=None, rng_seed: int = 0, profile: SuiteProfile | None = None,
              recorder=None, realism=None) -> TrialLog:
    """Run one trial. ``video`` is an optional ``render.VideoWriter``.

    ``trial`` must already be in absolute units (see ``scenarios.resolve_trial``).
    ``profile`` (default: suite v1) sets the hardware limits. ``recorder`` (v1.2)
    is an ``envsuite.steplog.StepRecorder`` that gets every policy step.
    """
    profile = profile or get_profile("v1")
    rz = None
    if realism is not None and realism.active:   # opt-in real-world effects (envsuite.realism)
        from .realism import RealismState
        rz = RealismState(realism, np.random.default_rng(int(rng_seed) + 7919), model, contract, WHEEL_MASK)
    m = rz.model if rz is not None else model
    d = mujoco.MjData(m)
    c = apply_hw_limits(contract, profile)
    rb = Robot(m, c)
    st = trial.stress
    motor = stress_motor(c, st, profile)
    terrain = trial_terrain(env, trial)
    v12 = bool(profile.sensor_noise) or profile.tilt_inclusive
    rng = np.random.default_rng(rng_seed)
    noise = dict(profile.sensor_noise)
    stiff = c.stiffness * np.where(WHEEL_MASK, 1.0, st.kp_scale if st else 1.0)
    speed_lim = hw_speed_limit(c, profile)
    obs_builder = ObsBuilder(c)
    pos_mask = np.array([k == "position" for k in c.kind])
    # policy action slot a drives joint action_to_joint[a]
    a2j = np.array([c.joint_names.index(n) for n in c.action_joint_order])

    sim_dt = m.opt.timestep
    decim = max(1, int(round(c.policy_dt / sim_dt)))
    policy_dt = decim * sim_dt
    compute_s = rz.r.compute_delay_s if rz is not None else 0.0   # network compute time (adds to the command delay)
    delay_leg = (st.cmd_delay_leg_s if st else 0.0) + compute_s
    delay_wheel = (st.cmd_delay_wheel_s if st else 0.0) + compute_s
    obs_delay_steps = int(round((st.obs_delay_s if st else 0.0) / policy_dt))
    delay_jit = rz.r.jitter_max if rz is not None else 0.0
    if rz is not None:   # PD-gain errors: stiffer legs, leg / wheel damping gains
        if rz.r.kp_up_scale:
            stiff = stiff * np.where(WHEEL_MASK, 1.0, rz.r.kp_up_scale)
        kd_scale = np.where(WHEEL_MASK, rz.r.wheel_kd_scale or 1.0, rz.r.leg_kd_scale or 1.0)
    else:
        kd_scale = 1.0
    damping = c.damping * kd_scale

    # --- initial state: default stance, standing on the start pad
    mujoco.mj_resetData(m, d)
    z0 = terrain.height_at(0.0, 0.0)
    d.qpos[rb.free_q:rb.free_q + 3] = [0.0, 0.0, z0 + c.init_pos_z]
    d.qpos[rb.free_q + 3:rb.free_q + 7] = [1, 0, 0, 0]
    jitter = np.zeros(len(c.joint_names))
    if profile.init_jitter_rad:
        jitter = np.where(WHEEL_MASK, 0.0, rng.uniform(-profile.init_jitter_rad, profile.init_jitter_rad,
                                                       len(c.joint_names)))
    d.qpos[rb.qadr] = c.default_joint_pos + jitter
    # payload attached mid-run: (near) massless until trial.payload_attach_s
    pl_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "eval_payload")
    pl_attached = True
    if pl_body >= 0 and trial.payload_attach_s is not None:
        pl_mass, pl_inertia = float(m.body_mass[pl_body]), m.body_inertia[pl_body].copy()
        m.body_mass[pl_body] = 1e-6
        m.body_inertia[pl_body] = 1e-9
        pl_attached = False
    mass_now = float(rb.mass) - (0.0 if pl_attached or pl_body < 0 else pl_mass)
    mujoco.mj_forward(m, d)

    if hasattr(policy, "reset"):
        policy.reset(seed=rng_seed)
    obs_builder.reset()
    last_action = np.zeros(len(c.joint_names))
    targets = c.default_joint_pos.copy()
    targets[~pos_mask] = 0.0

    sched = CommandSchedule(env, trial, policy_dt)
    n_steps = sched.max_steps

    pushes = [dict(p=p, start=p.t, fired=p.t is not None, force=np.asarray(p.force, dtype=np.float64))
              for p in trial.pushes]
    log = TrialLog(trial=trial.name, dt=policy_dt, total_mass=rb.mass)
    log.randomised = {"init_joint_offset_rad": [float(v) for v in jitter],
                      "sensor_noise_std": noise, "stress": None if st is None else vars(st).copy(),
                      "payload_attach_s": trial.payload_attach_s, "rng_seed": int(rng_seed)}
    if rz is not None:
        log.randomised["realism"] = rz.describe()
    joint_energy = np.zeros(len(c.joint_names))
    leg_mask = ~WHEEL_MASK
    hist: list[tuple[float, np.ndarray]] = [(-1.0, targets.copy())]
    obs_hist: list[tuple] = []
    tau_c = np.zeros(len(c.joint_names))
    lim_tilt = math.radians(TILT_LIMIT_DEG)
    log.joint_limit_counts = {n: 0 for n, lim in zip(c.joint_names, rb.limited) if lim}
    x_start = float(d.qpos[rb.free_q])
    max_tau = np.zeros(len(c.joint_names))
    max_dq = np.zeros(len(c.joint_names))
    log.torque_limit = [float(v) for v in c.effort_limit]
    log.velocity_limit = [float(v) for v in speed_lim]

    for step in range(n_steps):
        t = d.time
        k, k_start = sched.at(t, float(d.qpos[rb.free_q]) - x_start)
        seg = trial.schedule[k]
        cmd = np.array([seg.vx, seg.vy, seg.wz])
        if seg.wz_amp:
            cmd[2] += seg.wz_amp * math.sin(2 * math.pi * seg.wz_freq * (t - k_start))
        measuring = (t - k_start) >= seg.settle
        if not pl_attached and t >= trial.payload_attach_s - 1e-9:
            m.body_mass[pl_body], m.body_inertia[pl_body] = pl_mass, pl_inertia
            pl_attached, mass_now = True, float(rb.mass)

        # --- observation
        R = d.xmat[rb.base_id].reshape(3, 3)
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0])
        ang_vel_b = R.T @ d.cvel[rb.base_id][:3]
        q = d.qpos[rb.qadr].copy()
        dq = d.qvel[rb.dadr].copy()
        if rz is not None:
            q = rz.encoder(q)          # backlash / transmission compliance, before noise and offsets
        if noise:
            ang_vel_b = ang_vel_b + rng.normal(0.0, noise.get("ang_vel", 0.0), 3)
            proj_grav = proj_grav + rng.normal(0.0, noise.get("proj_grav", 0.0), 3)
            q = q + rng.normal(0.0, noise.get("joint_pos", 0.0), q.shape)
            dq = dq + rng.normal(0.0, noise.get("joint_vel", 0.0), dq.shape)
        if rz is not None:
            ang_vel_b, proj_grav, q, dq = rz.sense(ang_vel_b, proj_grav, q, dq)
            if rz.r.sag_per_kw:   # battery sag: supply voltage drops with last step's mechanical power
                fv = rz.voltage_factor(log.power[-1] if log.power else 0.0)
                motor = stress_motor(c, replace(st or Stress(), voltage=(st.voltage if st else 1.0) * fv), profile)
        if obs_delay_steps:
            obs_hist.append((ang_vel_b, proj_grav, q, dq))
            if len(obs_hist) > obs_delay_steps + 1:
                obs_hist.pop(0)
            ang_vel_b, proj_grav, q, dq = obs_hist[0]
        q_rel = q - c.default_joint_pos
        q_rel[WHEEL_MASK] = 0.0
        obs = obs_builder.push(cmd, ang_vel_b, proj_grav, q_rel, dq, last_action, np.zeros(3))
        action = np.asarray(policy.act(obs), dtype=np.float64).reshape(-1)
        if action.shape[0] != len(c.joint_names):
            raise ValueError(f"policy returned {action.shape[0]} actions, expected {len(c.joint_names)}")
        if c.raw_action_clip is not None:
            action = np.clip(action, -c.raw_action_clip, c.raw_action_clip)
        last_action = action.copy()
        if rz is not None:
            action = rz.filter_action(action)
        a_j = np.empty_like(action)
        a_j[a2j] = action
        raw_t = np.where(pos_mask, c.default_joint_pos + a_j * c.action_scale, a_j * c.action_scale)
        targets = np.clip(raw_t, c.target_lo, c.target_hi)
        if rz is not None and rz.r.wheel_clip:   # lower wheel speed clip than the suite's
            targets = np.where(WHEEL_MASK, np.clip(targets, -rz.r.wheel_clip, rz.r.wheel_clip), targets)
        if delay_leg or delay_wheel or delay_jit:
            hist.append((t, targets.copy()))
            keep = max(delay_leg, delay_wheel) + delay_jit + 2 * policy_dt
            while len(hist) > 2 and hist[1][0] < t - keep:
                hist.pop(0)

        # --- position-triggered pushes
        bx = float(d.qpos[rb.free_q])
        for p in pushes:
            if not p["fired"] and p["p"].x is not None and bx >= p["p"].x:
                p["start"], p["fired"] = t, True

        # --- physics substeps
        sat_any = False
        jit_now = rz.jitter() if rz is not None else 0.0
        n_sub = rz.substeps(decim) if rz is not None else decim
        for _ in range(n_sub):
            qq = d.qpos[rb.qadr]
            if rz is not None:
                qq = rz.encoder(qq)
            vv = d.qvel[rb.dadr]
            tg = targets
            if delay_leg or delay_wheel or delay_jit:
                tg = np.where(leg_mask, _delayed(hist, d.time - delay_leg - jit_now),
                              _delayed(hist, d.time - delay_wheel - jit_now))
            tau = np.where(pos_mask, stiff * (tg - qq) - damping * vv,
                           damping * (tg - vv))
            tau_c = motor.clip(tau, vv)
            sat_any |= bool(np.any(np.abs(tau_c - tau) > 1e-9))
            if rz is not None:
                tau_c = rz.torque(tau_c, vv, sim_dt)
            ctrl = tau_c / rb.gear
            ctrl = np.where(rb.ctrl_limited, np.clip(ctrl, rb.mjcf_ctrl_lo, rb.mjcf_ctrl_hi), ctrl)
            d.ctrl[rb.act] = ctrl
            d.xfrc_applied[rb.base_id, :] = 0.0
            if rz is not None:
                d.xfrc_applied[rb.base_id, :3] += rz.external_force(d, sim_dt)
            for p in pushes:
                s0 = p["start"]
                if s0 is not None and s0 <= d.time < s0 + p["p"].duration:
                    f = p["force"]
                    if p["p"].dv is not None:
                        f = f / max(np.linalg.norm(f), 1e-12) * mass_now * p["p"].dv / p["p"].duration
                    d.xfrc_applied[rb.base_id, :3] += f
            mujoco.mj_step(m, d)
            pj = np.abs(ctrl * rb.gear * d.qvel[rb.dadr]) * sim_dt
            log.energy_j += float(np.sum(pj))
            joint_energy += pj
            np.maximum(max_tau, np.abs(d.actuator_force[rb.act] * rb.gear), out=max_tau)
            np.maximum(max_dq, np.abs(d.qvel[rb.dadr]), out=max_dq)
        log.sim_steps += n_sub
        d.xfrc_applied[rb.base_id, :] = 0.0

        # --- state after the step
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            log.termination = "sim_unstable"
            break
        R = d.xmat[rb.base_id].reshape(3, 3)
        cv = d.cvel[rb.base_id]
        off = d.subtree_com[rb.base_id] - d.xpos[rb.base_id]
        lin_w = cv[3:6] - np.cross(cv[0:3], off)
        lin_b = R.T @ lin_w
        ang_b = R.T @ cv[0:3]
        roll, pitch, yaw = _rot_rpy(R)
        pos = d.xpos[rb.base_id].copy()
        hag = float(pos[2] - terrain.height_at(pos[0], pos[1]))
        qn = d.qpos[rb.qadr]
        over = np.maximum(rb.lo - qn, qn - rb.hi)
        viol = rb.limited & (over > JOINT_LIMIT_TOL)
        for j in np.nonzero(viol)[0]:
            log.joint_limit_counts[c.joint_names[j]] += 1
        if rb.limited.any():
            log.max_limit_overshoot = max(log.max_limit_overshoot, float(over[rb.limited].max()))
        self_col, trunk_hit, leg_col = False, False, False
        for i in range(d.ncon):
            con = d.contact[i]
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            r1, r2 = b1 in rb.robot_bodies, b2 in rb.robot_bodies
            if r1 and r2:
                self_col = True
                l1, l2 = rb.body_leg[b1], rb.body_leg[b2]
                if l1 >= 0 and l2 >= 0 and l1 != l2:
                    leg_col = True
            elif (con.geom1 in rb.base_geoms and not r2) or (con.geom2 in rb.base_geoms and not r1):
                trunk_hit = True

        log.t.append(d.time)
        log.pos.append(pos)
        log.rpy.append((roll, pitch, yaw))
        log.lin_vel_b.append(lin_b)
        log.ang_vel_b.append(ang_b)
        log.cmd.append(cmd)
        log.seg.append(k)
        log.measure.append(measuring)
        log.height_above_ground.append(hag)
        log.power.append(float(np.sum(np.abs(d.actuator_force[rb.act] * d.qvel[rb.dadr]))))
        log.limit_violation.append(bool(viol.any()))
        log.self_collision.append(self_col)
        log.torque_saturated.append(sat_any)
        log.leg_collision.append(leg_col)
        log.overspeed.append(bool(np.any(np.abs(d.qvel[rb.dadr]) > OVERSPEED_TOL * speed_lim)))
        if v12:
            log.mass_t.append(mass_now)
        if recorder is not None:
            tau_now = d.actuator_force[rb.act] * rb.gear
            recorder.record(m, d, step=step, t=float(d.time), seg=k, measuring=measuring, cmd=cmd,
                            obs_ang_vel=ang_vel_b, obs_proj_grav=proj_grav, obs_q=q, obs_dq=dq,
                            action=action, targets=targets, tau=tau_now,
                            tau_avail=available_torque(motor, tau_now, d.qvel[rb.dadr]),
                            joint_energy=joint_energy, mass=mass_now, policy=policy,
                            self_col=self_col, trunk_hit=trunk_hit, leg_col=leg_col,
                            terrain=terrain, hag=hag)

        if video is not None:
            video.maybe_frame(m, d, rb.base_id, step, policy_dt,
                              hud=f"{env.id} [{trial.name}]  t={d.time:5.1f}s  cmd=({cmd[0]:.1f},{cmd[1]:.1f},{cmd[2]:.1f})  vx={lin_b[0]:.2f} m/s")

        lim = lim_tilt
        if (max(abs(roll), abs(pitch)) >= lim) if profile.tilt_inclusive else (abs(roll) > lim or abs(pitch) > lim):
            log.termination = "tilt"
            break
        if hag < MIN_BASE_HEIGHT:
            log.termination = "base_height"
            break
        if trunk_hit:
            log.termination = "trunk_contact"
            break
        if env.course_end is not None and pos[0] >= env.course_end:
            log.termination = "completed"
            break
        if env.half_width is not None and abs(pos[1]) > env.half_width:
            log.termination = "lane_exit" if env.dash is not None else "off_course"
            break
        if sched.dash is not None:
            if sched.done:
                log.termination = "completed"
                break
            if sched.stalled(d.time, float(pos[0]) - x_start):
                log.termination = "stalled"
                break

    log.term_step = len(log.t) - 1
    if rz is not None:
        log.randomised["realism_end"] = rz.finish()
    log.joint_energy_j = [float(v) for v in joint_energy]
    if pl_body >= 0 and trial.payload_attach_s is not None and not pl_attached:
        m.body_mass[pl_body], m.body_inertia[pl_body] = pl_mass, pl_inertia
    if recorder is not None:
        log.steps = recorder.finish(log.termination)
    for p in pushes:
        f = p["force"]
        if p["p"].dv is not None:
            f = f / max(np.linalg.norm(f), 1e-12) * (log.mass_t[-1] if log.mass_t else rb.mass) * p["p"].dv / p["p"].duration
        log.push_events.append({"label": p["p"].label, "force_n": [float(v) for v in f],
                                **({"dv_mps": p["p"].dv} if p["p"].dv is not None else {}),
                                "duration_s": p["p"].duration,
                                "start_s": None if p["start"] is None else round(float(p["start"]), 4),
                                "applied": p["start"] is not None and p["start"] <= d.time})
    log.x_start = x_start  # type: ignore[attr-defined]
    log.max_abs_torque = [float(v) for v in max_tau]
    log.max_abs_speed = [float(v) for v in max_dq]
    if sched.dash is not None:
        go = trial.schedule[env.dash.go_segment]
        log.dash = {"go_start_s": sched.go_start, "t_cross_s": sched.t_cross,
                    "t_stop_s": sched.t_stop, "distance_m": env.dash.distance,
                    "go_cmd": [go.vx, go.vy, go.wz]}
    return log

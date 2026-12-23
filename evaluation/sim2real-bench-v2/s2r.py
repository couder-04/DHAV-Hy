"""Sim-to-real layer for the drive world: per-episode sampled imperfections at the policy I/O boundary and in physics.

All ranges are in the single dict RANGES below (edit there only). Profiles: off | nominal | hard.
Every parameter is a (low, high) uniform range sampled once per episode, or a plain number (fixed).
Profile "off" does nothing at all: the rollout takes exactly the original code path (bit-identical results).

What is perturbed (only things a real robot has; the policy still receives only what deploy.yaml declares):
  policy I/O   action delay (+ per-policy-step jitter), observation delay, gyro white noise / constant bias / slow
               random walk, projected-gravity tilt bias from a mounting misalignment (also rotates the gyro axes),
               joint position noise and encoder quantisation, joint velocity noise, observation dropout (repeat frame)
  actuators    per-joint motor strength scale (applied to the torque limit curve), per-joint kp / kd scale error,
               battery sag (torque limit scale drifting from 1.0 down over the episode)
  physics      extra joint damping and friction loss, wheel + ground sliding-friction scale, wheel + ground rolling
               friction scale (the kit gives the wheel condim 6 with rolling friction 0.01), base mass and COM offset
"""
from __future__ import annotations

import json
from collections import deque

import numpy as np

# ------------------------------------------------------------------------------------------------ the range table
# unit in the key name. (lo, hi) = uniform per episode (per joint where noted), number = fixed value.
RANGES = {
    "nominal": {
        "act_delay_ms": (0.0, 20.0),          # action (joint target) delay, applied at physics-step granularity
        "act_jitter_ms": 2.0,                 # per policy step, delay += uniform(-j, +j) (never below 0)
        "obs_delay_ms": (0.0, 10.0),          # sensor snapshot age seen by the policy
        "gyro_noise": 0.01,                   # rad/s, white, per policy step
        "gyro_bias": (-0.02, 0.02),           # rad/s, constant per axis
        "gyro_walk": 0.00002,                 # rad/s per sqrt(policy step): ~1.6e-4 rad/s after 30 s (MEMS-class; was 5e-4 = ~1000x a MEMS bias drift; hard keeps 1e-3 as a stress case)
        "tilt_bias_deg": (-2.0, 2.0),         # roll and pitch mounting misalignment (gravity and gyro axes)
        "jpos_noise": 0.001,                  # rad, white
        "jpos_quant": 0.0005,                 # rad, encoder resolution (0 = none)
        "jvel_noise": 0.05,                   # rad/s, white
        "obs_dropout": 0.01,                  # probability per policy step that the whole sensor frame repeats
        "motor_strength": (0.85, 1.05),       # per joint, scales the torque limit
        "kp_scale": (0.90, 1.10),             # per joint, true controller kp / the policy's kp
        "kd_scale": (0.90, 1.10),             # per joint
        "leg_damping": (0.0, 0.3),            # N m s/rad extra, leg joints (hip, thigh, calf)
        "leg_friction": (0.0, 0.3),           # N m extra friction loss, leg joints
        "wheel_damping": (0.0, 0.05),         # N m s/rad extra, wheel joints
        "wheel_friction": (0.0, 0.1),         # N m extra friction loss, wheel joints
        "friction_scale": (0.85, 1.10),       # sliding friction of wheels and of every world geom
        "rolling_scale": (0.5, 1.5),          # rolling friction (kit value 0.01) of wheels and priority-2 ground
        "battery_drop": (0.0, 0.10),          # torque limit scale falls from 1.0 to 1 - drop ...
        "battery_ramp_s": 60.0,               # ... linearly over this many seconds, then holds
        "mass_kg": (-1.5, 1.5),               # added to the base body (payload is separate)
        "com_cm": (-2.0, 2.0),                # base COM offset, per axis
    },
    # "realistic" (29 Nov): hardware-class estimate from a literature audit (research/neon_r9_s2r_audit.md). UNVERIFIED on
    # the real robot (no hardware logs). Main differences to nominal: delays never 0 and shorter, PD gains near exact (the
    # PD loop runs in the motor driver; only compliance/filter effects vary), torque scale = global x small per-joint
    # factor, much smaller extra damping (nominal leg 0.3 was up to 6x the calf kd; wheel 0.05 ate most of the
    # high-speed wheel torque), calibrated gyro bias, rarer frame drops, tighter lateral COM.
    "realistic": {
        "act_delay_ms": (2.0, 10.0),
        "act_jitter_ms": 1.0,
        "obs_delay_ms": (1.0, 6.0),
        "gyro_noise": 0.005,
        "gyro_bias": (-0.006, 0.006),
        "gyro_walk": 0.00002,
        "tilt_bias_deg": (-1.0, 1.0),
        "jpos_noise": 0.0005,
        "jpos_quant": 0.0002,
        "jvel_noise": 0.04,
        "obs_dropout": 0.003,
        "motor_strength": (0.97, 1.03),
        "motor_strength_global": (0.92, 1.04),
        "kp_scale": (0.97, 1.03),
        "kd_scale": (0.95, 1.05),
        "leg_damping": (0.0, 0.03),
        "leg_friction": (0.0, 0.2),
        "wheel_damping": (0.0, 0.01),
        "wheel_friction": (0.0, 0.06),
        "friction_scale": (0.85, 1.10),
        "rolling_scale": (0.6, 1.4),
        "battery_drop": (0.0, 0.08),
        "battery_ramp_s": 60.0,
        "mass_kg": (-1.0, 1.0),
        "com_cm": (-1.5, 1.5),
    },
    "combined": {
        # Nominal sensor/IMU/asymmetry + MK9 physical extensions: 3-42 ms loop delay (no 0 ms floor),
        # aggressive +-5 cm CoM shift, and soft-ground wheel contact compliance (solref 0.01-0.03).
        "act_delay_ms": (2.0, 30.0),
        "act_jitter_ms": 2.0,
        "obs_delay_ms": (1.0, 12.0),
        "gyro_noise": 0.01,
        "gyro_bias": (-0.02, 0.02),
        "gyro_walk": 0.00002,
        "tilt_bias_deg": (-2.0, 2.0),
        "jpos_noise": 0.001,
        "jpos_quant": 0.0005,
        "jvel_noise": 0.05,
        "obs_dropout": 0.01,
        "motor_strength": (0.85, 1.05),
        "kp_scale": (0.90, 1.10),
        "kd_scale": (0.90, 1.10),
        "leg_damping": (0.0, 0.3),
        "leg_friction": (0.0, 0.3),
        "wheel_damping": (0.0, 0.05),
        "wheel_friction": (0.0, 0.1),
        "friction_scale": (0.85, 1.10),
        "rolling_scale": (0.5, 1.5),
        "battery_drop": (0.0, 0.10),
        "battery_ramp_s": 60.0,
        "mass_kg": (-1.5, 1.5),
        "com_cm": (-5.0, 5.0),
        "wheel_solref_tc": (0.01, 0.03),
    },
    "hard": {
        "act_delay_ms": (0.0, 30.0),
        "act_jitter_ms": 4.0,
        "obs_delay_ms": (0.0, 20.0),
        "gyro_noise": 0.02,
        "gyro_bias": (-0.04, 0.04),
        "gyro_walk": 0.001,
        "tilt_bias_deg": (-4.0, 4.0),
        "jpos_noise": 0.003,
        "jpos_quant": 0.001,
        "jvel_noise": 0.15,
        "obs_dropout": 0.03,
        "motor_strength": (0.80, 1.05),
        "kp_scale": (0.85, 1.15),
        "kd_scale": (0.85, 1.15),
        "leg_damping": (0.0, 0.6),
        "leg_friction": (0.0, 0.6),
        "wheel_damping": (0.0, 0.10),
        "wheel_friction": (0.0, 0.2),
        "friction_scale": (0.70, 1.10),
        "rolling_scale": (0.5, 2.5),
        "battery_drop": (0.0, 0.15),
        "battery_ramp_s": 60.0,
        "mass_kg": (-2.5, 2.5),
        "com_cm": (-3.0, 3.0),
    },
}
# ---- 30 Nov: the five timing effects (all optional keys; a profile without them behaves exactly as before)
#   act_delay_ms / act_jitter_ms   1 command delay + its per-step jitter (targets reach the motors late)
#   obs_delay_ms / obs_jitter_ms   2 observation delay + 3 its per-step jitter (the frame the network gets is old)
#   obs_dropout / obs_drop_burst   4 frame drop: the previous frame arrives again, for 1..burst policy steps
#   loop_jitter_ms                 5 loop-rate jitter: each policy period is 20 ms + uniform integer(-j..+j) ms
#                                    (physics-step granularity; e.g. 2 -> periods of 18..22 ms)
# "standard": the headline benchmark profile = "realistic" + moderate timing effects. Deliberately NOT a stack of every
# worst case (that is "combined"/"hard"), so a robust policy should keep its speed here.
RANGES["standard"] = dict(RANGES["realistic"], act_delay_ms=(4.0, 14.0), act_jitter_ms=2.0, obs_delay_ms=(2.0, 8.0),
                          obs_jitter_ms=2.0, obs_dropout=0.01, obs_drop_burst=2, loop_jitter_ms=2.0)
# "delay_x": extreme timing ONLY (all sensor/actuator/physics faults neutral), to isolate delay robustness.
_NEUTRAL = {"gyro_noise": 0.0, "gyro_bias": 0.0, "gyro_walk": 0.0, "tilt_bias_deg": 0.0, "jpos_noise": 0.0, "jpos_quant": 0.0,
            "jvel_noise": 0.0, "motor_strength": 1.0, "kp_scale": 1.0, "kd_scale": 1.0, "leg_damping": 0.0, "leg_friction": 0.0,
            "wheel_damping": 0.0, "wheel_friction": 0.0, "friction_scale": 1.0, "rolling_scale": 1.0, "battery_drop": 0.0,
            "battery_ramp_s": 60.0, "mass_kg": 0.0, "com_cm": 0.0}
RANGES["delay_x"] = dict(_NEUTRAL, act_delay_ms=(20.0, 45.0), act_jitter_ms=5.0, obs_delay_ms=(10.0, 25.0), obs_jitter_ms=4.0,
                         obs_dropout=0.04, obs_drop_burst=3, loop_jitter_ms=3.0)
# HIL cockpit / bench default: timing like standard; grass mu applied only on flat/field/dash by the HIL body
# (see surfaces.py grass 0.55..0.80). Push 250 N x 0.1 s and payload CoM draws are randomised per seed in HIL.
RANGES["organiser"] = dict(RANGES["standard"], friction_scale=(0.85, 1.15), rolling_scale=(0.9, 1.2))
RANGES["neutral"] = dict(_NEUTRAL, act_delay_ms=0.0, act_jitter_ms=0.0, obs_delay_ms=0.0, obs_jitter_ms=0.0,
                         obs_dropout=0.0, obs_drop_burst=1, loop_jitter_ms=0.0)
PROFILES = ("off", "realistic", "standard", "nominal", "combined", "delay_x", "hard", "organiser", "neutral")


def _u(rng, v, n=None):
    if isinstance(v, tuple):
        return rng.uniform(v[0], v[1]) if n is None else rng.uniform(v[0], v[1], n)
    return float(v) if n is None else np.full(n, float(v))


class S2R:
    """One object per world. set_profile() chooses the profile, begin_episode() samples + applies, the rollout calls the hooks."""

    def __init__(self, profile="off", seed=0):
        self.profile, self.seed, self.episode = "off", 0, -1
        self.active = False
        self.fresh = False
        self._saved = None
        self.P = {}
        self.overrides = {}
        self.set_profile(profile, seed)

    def set_profile(self, profile, seed=0):
        if profile not in PROFILES:
            raise ValueError(f"s2r profile must be one of {PROFILES}")
        self.profile, self.seed, self.episode = profile, int(seed), -1
        self.cfg = RANGES.get(profile)

    # ---------------------------------------------------------------------------------------- episode sampling
    def begin_episode(self, model, idx, rt, now, sim_dt, decimation, geoms=None):
        """Sample this episode's parameters (seeded by profile seed + episode counter) and apply the physics part.
        Restores the model first, so nothing accumulates over episodes and 'off' leaves the model untouched."""
        self._restore(model)
        self.episode += 1
        self.t0 = float(now); self.sim_dt = float(sim_dt); self.decimation = int(decimation)
        self.fresh = True
        self.active = self.profile != "off"
        if not self.active:
            self.P = {"profile": "off"}
            return
        c = self.cfg
        import os
        sc = float(os.environ.get("S2R_SCALE", "1.0"))      # diagnosis: shrink every range toward neutral (1.0 = as listed)
        if sc != 1.0:
            neu = {"motor_strength": 1.0, "kp_scale": 1.0, "kd_scale": 1.0, "friction_scale": 1.0, "rolling_scale": 1.0}
            def _s(k, v):
                m = neu.get(k, 0.0)
                if k == "battery_ramp_s": return v
                return tuple(m + sc * (x - m) for x in v) if isinstance(v, tuple) else m + sc * (v - m)
            c = {k: _s(k, v) for k, v in c.items()}
        rng = np.random.default_rng([self.seed, self.episode])
        n = len(rt.kp)
        P = {"profile": self.profile, "seed": self.seed, "episode": self.episode}
        P["act_delay_ms"] = float(_u(rng, c["act_delay_ms"])); P["act_jitter_ms"] = float(c["act_jitter_ms"])
        P["obs_delay_ms"] = float(_u(rng, c["obs_delay_ms"]))
        P["gyro_bias"] = _u(rng, c["gyro_bias"], 3); P["gyro_noise"] = float(c["gyro_noise"]); P["gyro_walk"] = float(c["gyro_walk"])
        P["tilt_bias_deg"] = _u(rng, c["tilt_bias_deg"], 2)               # roll, pitch
        P["jpos_noise"] = float(c["jpos_noise"]); P["jpos_quant"] = float(c["jpos_quant"]); P["jvel_noise"] = float(c["jvel_noise"])
        P["obs_dropout"] = float(c["obs_dropout"])
        P["obs_jitter_ms"] = float(c.get("obs_jitter_ms", 0.0)); P["loop_jitter_ms"] = float(c.get("loop_jitter_ms", 0.0))
        P["obs_drop_burst"] = int(c.get("obs_drop_burst", 1))
        P["motor_strength"] = _u(rng, c["motor_strength"], n)
        if "motor_strength_global" in c:                                   # correlated part (bus voltage, temperature)
            P["motor_strength"] = P["motor_strength"] * float(_u(rng, c["motor_strength_global"]))
        P["kp_scale"] = _u(rng, c["kp_scale"], n); P["kd_scale"] = _u(rng, c["kd_scale"], n)
        P["battery_drop"] = float(_u(rng, c["battery_drop"])); P["battery_ramp_s"] = float(c["battery_ramp_s"])
        P["friction_scale"] = float(_u(rng, c["friction_scale"])); P["rolling_scale"] = float(_u(rng, c["rolling_scale"]))
        P["mass_kg"] = float(_u(rng, c["mass_kg"])); P["com_cm"] = _u(rng, c["com_cm"], 3)
        if "wheel_solref_tc" in c:
            P["wheel_solref_tc"] = float(_u(rng, c["wheel_solref_tc"]))
        wheel = np.array([k == "velocity" for k in rt.per_joint_kind])
        P["extra_damping"] = np.where(wheel, _u(rng, c["wheel_damping"], n), _u(rng, c["leg_damping"], n))
        P["extra_friction"] = np.where(wheel, _u(rng, c["wheel_friction"], n), _u(rng, c["leg_friction"], n))
        # optional ablation: S2R_NEUTRAL="key1,key2" puts those parameters at their neutral value (diagnosis only)
        import os
        for k in [x for x in os.environ.get("S2R_NEUTRAL", "").split(",") if x]:
            neutral = {"motor_strength": 1.0, "kp_scale": 1.0, "kd_scale": 1.0, "friction_scale": 1.0, "rolling_scale": 1.0}
            v = neutral.get(k, 0.0)
            if k == "damping": P["extra_damping"] = np.zeros(n); continue
            if k == "friction": P["extra_friction"] = np.zeros(n); continue
            P[k] = np.full_like(np.asarray(P[k], dtype=float), v) if np.ndim(P[k]) else float(v)
        for k, v in self.overrides.items():
            if k in ("leg_damping", "wheel_damping", "leg_friction", "wheel_friction"):
                tgt = "extra_damping" if k.endswith("damping") else "extra_friction"
                P[tgt] = np.where(wheel == k.startswith("wheel"), float(v), P[tgt])
                continue
            if k not in P:
                raise KeyError(f"s2r override {k!r}: profile {self.profile!r} has no such parameter")
            P[k] = np.full_like(np.asarray(P[k], dtype=float), float(v)) if np.ndim(P[k]) else type(P[k])(v)
        self.P = P
        # runtime state (noise stream is separate from the parameter stream, same seed)
        self.rng = np.random.default_rng([self.seed, self.episode, 1])
        self.bias_walk = np.zeros(3)
        ta, tb = np.radians(P["tilt_bias_deg"])
        Rx = np.array([[1, 0, 0], [0, np.cos(ta), -np.sin(ta)], [0, np.sin(ta), np.cos(ta)]])
        Ry = np.array([[np.cos(tb), 0, np.sin(tb)], [0, 1, 0], [-np.sin(tb), 0, np.cos(tb)]])
        self.R_mis = Ry @ Rx
        self.act_steps = P["act_delay_ms"] * 1e-3 / sim_dt
        self.jit_steps = P["act_jitter_ms"] * 1e-3 / sim_dt
        self.obs_steps = int(round(P["obs_delay_ms"] * 1e-3 / sim_dt))
        self.obs_jit_steps = int(round(P["obs_jitter_ms"] * 1e-3 / sim_dt))
        self.loop_jit_steps = int(round(P["loop_jitter_ms"] * 1e-3 / sim_dt))
        self.obs_delay_on = self.obs_steps > 0 or self.obs_jit_steps > 0
        self.snaps = deque(maxlen=self.obs_steps + self.obs_jit_steps + 1)
        self.drop_left = 0
        self.next_tick = 0
        self.last_sensed = None
        self.queue = deque()
        self.q_last_apply = -1
        self.cur_targets = None
        self.kp = np.asarray(rt.kp, dtype=np.float64) * P["kp_scale"]
        self.kd = np.asarray(rt.kd, dtype=np.float64) * P["kd_scale"]
        # ---- physics (saved first, restored by the next begin_episode)
        base = idx.base_id
        wheel_g = self._wheel_geoms(model, idx, rt)
        ground_g = [g for g in range(model.ngeom) if model.geom_bodyid[g] == 0 and (model.geom_contype[g] or model.geom_conaffinity[g])]
        self._saved = {
            "dof_damping": model.dof_damping.copy(), "dof_frictionloss": model.dof_frictionloss.copy(),
            "geom_friction": model.geom_friction.copy(), "geom_solref": model.geom_solref.copy(),
            "body_mass": model.body_mass[base], "body_inertia": model.body_inertia[base].copy(),
            "body_ipos": model.body_ipos[base].copy(), "base": base,
        }
        for i in range(n):
            model.dof_damping[idx.dof_idx[i]] += P["extra_damping"][i]
            model.dof_frictionloss[idx.dof_idx[i]] += P["extra_friction"][i]
        for g in wheel_g + ground_g:
            model.geom_friction[g, 0] *= P["friction_scale"]
        for g in wheel_g + [g for g in ground_g if model.geom_priority[g] >= 2]:
            model.geom_friction[g, 2] *= P["rolling_scale"]
        if "wheel_solref_tc" in P and P["wheel_solref_tc"] > 0.0:
            for g in wheel_g:
                model.geom_solref[g, 0] = P["wheel_solref_tc"]
        m0 = float(model.body_mass[base])
        model.body_mass[base] = m0 + P["mass_kg"]
        model.body_inertia[base] = model.body_inertia[base] * (m0 + P["mass_kg"]) / m0
        model.body_ipos[base] = model.body_ipos[base] + P["com_cm"] * 0.01

    def _wheel_geoms(self, model, idx, rt):
        import mujoco
        out = []
        for i, k in enumerate(rt.per_joint_kind):
            if k != "velocity":
                continue
            body = int(model.jnt_bodyid[int(model.actuator_trnid[idx.act_idx[i], 0])]) if idx.act_idx[i] >= 0 else -1
            out += [g for g in range(model.ngeom) if model.geom_bodyid[g] == body and (model.geom_contype[g] or model.geom_conaffinity[g])]
        return out

    def _restore(self, model):
        s = self._saved
        if s is None:
            return
        model.dof_damping[:] = s["dof_damping"]; model.dof_frictionloss[:] = s["dof_frictionloss"]
        model.geom_friction[:] = s["geom_friction"]; model.geom_solref[:] = s["geom_solref"]
        b = s["base"]; model.body_mass[b] = s["body_mass"]; model.body_inertia[b] = s["body_inertia"]; model.body_ipos[b] = s["body_ipos"]
        self._saved = None

    # ---------------------------------------------------------------------------------------- per-step hooks
    def reset_runtime(self, step, targets):
        """Called on the first step of an episode (or after a live teleport): clears queues."""
        self.fresh = False
        self.snaps.clear() if self.active else None
        if self.active:
            self.queue.clear(); self.q_last_apply = -1; self.cur_targets = np.array(targets, dtype=np.float64)
            self.last_sensed = None
            self.drop_left = 0; self.next_tick = int(step)

    def policy_tick(self, step, decimation):
        """Loop-rate jitter: True when the policy runs at this physics step. Without jitter: the original step % decimation."""
        if self.loop_jit_steps <= 0:
            return step % decimation == 0
        if step < self.next_tick:
            return False
        j = self.loop_jit_steps
        self.next_tick = step + max(1, decimation + int(self.rng.integers(-j, j + 1)))
        return True

    def snapshot(self, data, idx, qpos_idx, dof_idx):
        """Called every physics step (before the policy tick) when an observation delay is sampled."""
        if self.obs_delay_on:
            b = idx.base_id
            self.snaps.append((data.qpos[qpos_idx].copy(), data.qvel[dof_idx].copy(), data.xquat[b].copy(), data.cvel[b][:3].copy()))

    def delayed(self):
        """Snapshot obs_steps (+ per-step jitter) physics steps ago, or the oldest available at episode start.
        Without jitter this is the oldest entry of a ring of obs_steps + 1 (the original behaviour, same draws)."""
        d = self.obs_steps
        if self.obs_jit_steps > 0:
            d = max(0, d + int(self.rng.integers(-self.obs_jit_steps, self.obs_jit_steps + 1)))
        return self.snaps[-min(d + 1, len(self.snaps))]

    def sense(self, jpos, jvel, proj_grav, ang_vel):
        """True sensor values in -> what the policy sees (float32 arrays). Called once per policy step."""
        P, rng = self.P, self.rng
        if self.last_sensed is not None and self.drop_left > 0:            # rest of a frame-drop burst
            self.drop_left -= 1
            return self.last_sensed
        if self.last_sensed is not None and rng.random() < P["obs_dropout"]:
            if P["obs_drop_burst"] > 1:
                self.drop_left = int(rng.integers(0, P["obs_drop_burst"]))  # 0..burst-1 more repeated frames
            return self.last_sensed
        self.bias_walk += rng.normal(0.0, P["gyro_walk"], 3)
        w = self.R_mis @ ang_vel.astype(np.float64) + P["gyro_bias"] + self.bias_walk + rng.normal(0.0, P["gyro_noise"], 3)
        g = self.R_mis @ proj_grav.astype(np.float64)
        q = jpos.astype(np.float64) + rng.normal(0.0, P["jpos_noise"], len(jpos))
        if P["jpos_quant"] > 0:
            q = np.round(q / P["jpos_quant"]) * P["jpos_quant"]
        v = jvel.astype(np.float64) + rng.normal(0.0, P["jvel_noise"], len(jvel))
        self.last_sensed = (q.astype(np.float32), v.astype(np.float32), g.astype(np.float32), w.astype(np.float32))
        return self.last_sensed

    def push_targets(self, step, targets):
        """Policy tick produced new joint targets: schedule them act_delay (+ jitter) later, at physics-step granularity."""
        d = self.act_steps + (self.rng.uniform(-self.jit_steps, self.jit_steps) if self.jit_steps > 0 else 0.0)
        apply = max(step + int(round(max(d, 0.0))), self.q_last_apply)      # order preserved
        self.q_last_apply = apply
        self.queue.append((apply, np.array(targets, dtype=np.float64)))

    def targets_at(self, step):
        while self.queue and self.queue[0][0] <= step:
            self.cur_targets = self.queue.popleft()[1]
        return self.cur_targets

    def sag(self, t):
        P = self.P
        return 1.0 - P["battery_drop"] * min(max(t - self.t0, 0.0) / max(P["battery_ramp_s"], 1e-6), 1.0)

    def torque(self, rt, targets, q, dq, pos_mask, t, actuator=None):
        des = np.where(pos_mask, self.kp * (targets - q) + self.kd * (-dq), self.kd * (targets - dq))
        _, lo, hi = (rt.actuator if actuator is None else actuator).clip(des, dq)
        s = self.P["motor_strength"] * self.sag(t)
        return np.clip(des, lo * s, hi * s)

    # ---------------------------------------------------------------------------------------- reporting
    def describe(self):
        P = self.P
        if not self.active:
            return "off"
        return (f"{P['profile']} seed {P['seed']} ep {P['episode']}: act delay {P['act_delay_ms']:.1f} +-{P['act_jitter_ms']:g} ms, "
                f"obs delay {P['obs_delay_ms']:.1f} +-{P.get('obs_jitter_ms', 0):g} ms, loop jitter +-{P.get('loop_jitter_ms', 0):g} ms, "
                f"frame drop {P['obs_dropout'] * 100:.1f}% burst<={P.get('obs_drop_burst', 1)}, "
                f"gyro bias {np.round(P['gyro_bias'], 3).tolist()} rad/s, tilt bias {np.round(P['tilt_bias_deg'], 1).tolist()} deg, "
                f"strength {P['motor_strength'].min():.2f}-{P['motor_strength'].max():.2f}, kp {P['kp_scale'].min():.2f}-{P['kp_scale'].max():.2f}, "
                f"kd {P['kd_scale'].min():.2f}-{P['kd_scale'].max():.2f}, friction x{P['friction_scale']:.2f}, rolling x{P['rolling_scale']:.2f}, "
                f"battery -{P['battery_drop'] * 100:.0f}%/{P['battery_ramp_s']:.0f} s, mass {P['mass_kg']:+.2f} kg, "
                f"COM {np.round(P['com_cm'], 1).tolist()} cm")

    def to_json(self):
        def f(v):
            return v.tolist() if isinstance(v, np.ndarray) else v
        return json.dumps({k: f(v) for k, v in self.P.items()})

    def hud(self):
        P = self.P
        if not self.active:
            return "off (ideal)"
        return (f"{P['profile']}  seed {P['seed']} ep {P['episode']}   act {P['act_delay_ms']:.0f} ms  obs {P['obs_delay_ms']:.0f} ms  "
                f"loop +-{P.get('loop_jitter_ms', 0):.0f} ms  drop {P['obs_dropout'] * 100:.1f}%x{P.get('obs_drop_burst', 1)}  "
                f"bias {np.abs(P['gyro_bias']).max():.3f}  tilt {np.abs(P['tilt_bias_deg']).max():.1f} deg")

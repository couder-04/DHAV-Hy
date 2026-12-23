# Policy methods: the maths, and what v3 keeps (2026-11-04)

Common base for every method: 50 Hz policy, 16 actions (12 leg position offsets x scale 0.125/0.25/0.25
+ 4 wheel velocity targets x 5.0, clipped at 40 rad/s), PD legs (kp 40, kd 1), velocity wheels (kd 0.5),
DC-motor torque-speed clip. Actor input = the 60-d frame (cmd 3, ang vel 3, gravity 3, q 16, dq 16,
last action 16, pose cmd 3) with a history; the critic sees privileged state.

## 1. Organisers' phase1 / phase1-highspeed (the base every mjlab method warm-starts from)
- PPO (rsl_rl): L = -min(r A, clip(r, 1+-0.2) A) + 1.0 L_V - 0.01 H, GAE gamma 0.99, lambda 0.95,
  adaptive lr on KL target 0.01, 5 epochs x 8 minibatches, actor/critic 512-256-128 ELU.
- Tracking: exp(-(v - c)^2 / s(c)^2), s(c) = 0.25 + 0.15 |c| (wide at low speed -> low-speed overshoot),
  plus linear tracking 1 - min(|v - c| / max(|c|, 0.5), 1).
- H-inf adversary (disturbance policy) + payload + friction 0.04-1.5 + terrain curriculum.
- Missing vs the gate: torque headroom, self-collision, heading hold.

## 2. HIM (ours, him-policies; official HIMLoco recipe)
- Estimator on the 6-frame history: v_hat (3) by MSE to true velocity, latent z on the unit sphere.
- SwAV contrastive: target encoder of the NEXT frame, 32 prototypes, Sinkhorn-balanced codes q,
  L_swav = -1/2 [q_src . log softmax(s_tgt / tau) + q_tgt . log softmax(s_src / tau)], tau = 3.0.
- Actor input [o_t, v_hat, z]; estimator trained only by its own loss.
- Board: HIM s3 + mirror is the most robust (0.91), 0 org falls, but reliable 2.3 m/s and low-speed overshoot.
- Mirror: a symmetrised export (left/right swap) improves robustness.

## 3. Aux-PPO (AjjuOP; own MJX sim)
- Estimator: 360-d history -> v_hat (3), z (16) + aux heads: velocity, wheel slip (4), contact (4, BCE),
  env params (5), terrain (4). Trained only by the supervised loss; the actor gets them DETACHED.
- Actor loss = PPO surrogate + 1.0 value + entropy + 2.0 x mirror symmetry
  ||pi(mirror(o)) - mirror(pi(o))||^2 + anchor (stay near a previous policy where the advantage is low).
- Unclipped value loss; 600-d history; 98-d critic (60 + 38 privileged).
- Gate pass on v1.2.1 by a deploy clip of the wheel target at 38 rad/s (keeps the wheel off the
  then-buggy torque curve); dash 48 s. StageA (no clip) is the fastest reliable policy: 3.16 m/s.

## 4. DRACO (Sai; organisers' mjlab + race tasks)
- Race env on phase1-highspeed: condim-6 wheels + rolling resistance, self-collision ON, latency on all 16
  joints, battery sag / wear, encoder bias, IMU noise + bias, pushes 150-350 N x 0.1 s, payload to 12 kg,
  65 deg termination; RC driver model with a rate-limited feasible reference for the rewards.
- CaT (Constraints as Terminations): constraints c_i >= 0 (leg torque use > 0.90, joint speed > 0.85,
  self-contacts, tilt > 0.6 rad, roll/pitch rate > 4 rad/s, joint limits); running max c_max;
  delta = max_i p_i clip(c_i / c_max_i, 0, 1), p = (0.4, 0.4, 0.95, 0.75, 0.4, 0.4); dones = max(dones, delta).
  No hand-tuned penalty weights. Gap: wheels are not in the torque constraint, and 0.90 > the 0.80 gate.
- Overdrive (> 3.3 m/s command): legs sweep grounded hubs backward, v_wheel = v_body - v_sweep, so the
  body can exceed the 3.44 m/s wheel limit while wheels stay < 40 rad/s; recover in the air (rolling trot).
  Speed-gated relaxations of air-time / posture terms; overspeed bonus 3.5 x clip(vx - 3.3, 0, 1).
- Cheetah variant: diagonal CPG, phases (theta_A, theta_B, theta_B, theta_A), theta_B = theta_A + pi,
  3 Hz, clock [sin, cos] fed to the policy; repo weights are 12-output pilots (not the 16-action export).
- MPC distill: horizon 10 x 20 ms, contact-force bounds 10-350 N, mu 0.7; DAgger with decay 0.995.
- RMA estimator: 10-step history (600) -> 14 extrinsics, regression R^2 0.93-0.98 on his tests.

## 5. RMA4 (Rudraneel; organisers' mjlab copy)
- Phase 1 teacher with privileged env factors; phase 2 adaptation phi(history) -> latent by regression.
- Extra rewards (all speed-gated 2.5/3.0 -> 3.5/3.6 m/s): lateral velocity -2.0, slip excess -0.10
  (deadband 0.35), high-speed CoM support margin -0.50, phase-contact duty 0.5 +0.10; calf lag shaping.
- Speed curriculum 3 -> 5 m/s with 10 % probes to 5.5. Only a 2000-of-16000-iteration checkpoint exists:
  the 4.5 m/s is a target, not a result.
- CPG leg prior IN THE ACTION TERM (rma4_actions.CPGPositionAction), gated on the command 3.0 -> 3.6 m/s:
  diagonal trot phases FL = RR = 0, FR = RL = pi; f = clip(1.5 + 0.4 (c - 3), 1.5, 4.0) Hz;
  thigh += g a_t sin(phi), a_t = clip(0.15 + 0.10 (c - 3), 0, 0.50); calf += g a_c sin(phi + 0.20),
  a_c = clip(0.10 + 0.08 (c - 3), 0, 0.35); phi runs on EPISODE TIME (open loop).
  RMA3 rewards underneath: leg_sweep (skating), diagonal_trot, diagonal_flight, wheel_speed_reserve,
  joint_limit_margin; heading_drift_penalty = gate x straight x sin^2(heading).
- DEPLOY GAP: the CPG is env-side, not in the exported network, so every evaluator (suite, starter-kit
  sweep, real robot) runs RMA4 without the rhythm it was trained with. Same for the DRACO cheetah pilot:
  its 68-d input = 60 + 8 CPG clock values (sin/cos of 4 phases). A fair test needs an export wrapper
  with its own clock that adds the same terms. v3 rule: any CPG / clock lives inside the export.

## 6. Ours: estimator, DreamWaQ, CTS, RMA, MPC experts + DAgger (pulsar adapt/ + distill/)
- Estimator: v_hat MSE + foot clearance MSE + contact BCE heads.
- DreamWaQ: beta-VAE, KL = -1/2 sum(1 + log s^2 - mu^2 - s^2), beta 1.0, decoder reconstructs the next
  frame, AdaBoot.
- CTS: concurrent teacher-student, the student regresses the teacher latent (latent MSE).
- MPC experts (terrain experts): per-step forward-speed QP (FISTA), acceleration bounds from wheel torque,
  slope gravity and friction, jerk weight; distilled to blind students with DAgger.
- target_s2r recipe: the widest DR on the team (see the framework report).

## What v3 should take from each
| Take | From | Why |
|---|---|---|
| Base task + PPO + adversary | organisers | reference physics |
| Realism block (condim 6, latency, wear, bias, self-collision on) | DRACO | closest to the real robot |
| CaT constraints, with wheel torque added and the threshold at 0.75 | DRACO + gate | trains exactly what the gate checks |
| Full S2R DR + section-6 penalties actually applied | pulsar | widest robustness |
| Estimator with aux heads, detached into the actor | Aux-PPO / pulsar | best tracking; cheap |
| Mirror symmetry loss | Aux-PPO / HIM mirror | robustness + straight heading |
| Lateral velocity + slip + CoM margin at speed | RMA4 | high-speed stability, lane keeping |
| Overdrive skating (sweep reward + gated relaxations) | DRACO | the only way above 3.44 m/s |
| Low-speed tracking tolerance s(c) narrower | new | fixes low-speed overshoot |
| Heading-hold term (yaw error integral) | new | dash lane |
| Methods as plug-ins (HIM, RMA, DreamWaQ, CTS, Aux estimator, MPC + DAgger) | all | one framework, every method |

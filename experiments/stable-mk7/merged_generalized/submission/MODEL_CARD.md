# Model card: `model.pt`

A single self-contained TorchScript policy for the 16-DoF wheeled-legged quadruped. Each leg has hip, thigh and calf
position-PD joints plus one velocity-controlled wheel. It runs at 50 Hz, and nothing is imported at runtime.

| file | contents |
|---|---|
| `model.pt` | the policy (two learned networks + a deterministic router) |
| `deploy.yaml` | observation terms, gains, scales, clips, history length, command ranges |
| `action.yaml` | the action space: joint order, position / velocity mapping, scales, offsets, clips, PD gains |

## Interface

* **Input:** `(1, 600)` = 10 frames × 60, **term-major, oldest frame first**. The terms are:

  | term | dims | scale |
  |---|---|---|
  | velocity command (vx, vy, wz) | 3 | — |
  | base angular velocity | 3 | × 0.25 |
  | projected gravity | 3 | — |
  | joint positions − default (wheels 0) | 16 | — |
  | joint velocities | 16 | × 0.05 |
  | last action | 16 | — |
  | pose command | 3 | zeros |

* **Output:** `(1, 16)` actions; see `action.yaml`. Legs: `q_target = default + scale·a` with scales 0.125 / 0.25 / 0.25.
  Wheels: `w_target = 5·a`, clipped to ±60 rad/s.
* **Commands:** vx −0.5 … 6 m/s, vy ±0.5 m/s, wz ±1 rad/s.
* **Stateful:** router mode, filters and heading estimate. It resets itself when the last-action input is all zero
  (episode start).

## Architecture

```
obs (600) ──► ROUTER ──┬─► BASE network   (standing, rolling, turning, sidestepping, pushes, payload; ≤ 3 m/s)
                       └─► SPRINT network (rotary gallop; 3.2–6 m/s commands)  ──► 5-step cross-fade ──► action (16)
```

**Base network and sprint network (same structure, separate weights):**

| block | structure |
|---|---|
| estimator | 1-D conv over the 10-frame history (60→64→32 channels, kernel 3) → 128 → body velocity (3) + unit latent z (16) |
| estimator aux heads (training only) | slip, wheel contact, environment (payload, friction, motor strength, latency) and terrain, decoded from a detached z |
| actor | MLP 512-256-128 (ELU) on the current frame (60) + velocity estimate (3) + z (16) + hardware descriptor (6) = 85 inputs → 16 actions |
| critic (training only) | MLP 512-256-128 on the current frame + 59 privileged values (true velocity, contacts, friction, payload, CoM, push force, delay, motor ranges, terrain, …) |

* **Base extras:**
  * exact left/right mirror averaging;
  * yaw feed-forward and an in-place stepping reference (sidestepping and recovery steps) added to the actor output;
  * deploy-time speed governor and command slew;
  * wheel drive/brake limiter (identical in training and deployment).
* **Sprint extras:**
  * no mirror averaging (a rotary gallop is asymmetric);
  * a damping shim, because it was trained with leg damping 1.0 / 0.5 / 0.3 and the file uses 1.0: the targets move
    by (kd_file − kd_trained)·dq / kp;
  * a mirror-lead wrapper: the router can run its exact mirror image.

**Router (deterministic, inside `model.pt`):**
* **Arming:** the sprint arms when the operator asks ≥ 3.2 m/s, the estimated speed is ≥ 2.5 m/s, gyro and tilt are
  quiet, and no payload is estimated.
* **Speed tracking:** the operator's speed (3.5–6 m/s) is passed to the sprint.
* **Hand-back:** the sprint brakes itself to 2.8 m/s before the base takes over. While the sprint drives, the base is
  shown the measured speed, so its command slew matches at take-over.
* **Line holding:** heading PI (gyro + gravity yaw rate) with wheel-differential steering. The gallop's sideways slide
  is used as the lateral actuator by choosing the plain or mirrored lead.
* **Abort:** tilt > 25°, followed by a cool-down.

## Training

* **Algorithm:** PPO.
  * Massively parallel MJX (JAX) simulation, 2048–4096 environments, 5 ms physics, 20 ms control.
  * 24 steps per rollout, 5 epochs, 4 minibatches, γ 0.99, λ 0.95, clip 0.2, adaptive LR (target KL 0.01), entropy 0.005.
* **Estimator:** separate supervised losses (velocity, slip, contact, environment, terrain).
* **Base curriculum:**
  1. reshape and new skills;
  2. full robustness load;
  3. hardware adaptation stages (warm start);
  4. payload-posture stage.
* **Sprint curriculum:**
  1. reference gaits recorded from a high-speed gallop;
  2. DAgger distillation;
  3. hardening;
  4. engagement reliability;
  5. a 20–35 ms latency stage.

**Main reward terms (base).** The weights and reasons are in `scripts/mk9/constants.py` and `scripts/configs/`.
* **Tracking:** vx 3.0, vy 1.5, wz 2.0, plus `progress` 3.0.
* **No drift:** heading drift −3, lateral drift −1, motion at zero command −1.
* **Posture:**
  * orientation −10;
  * base height −3, with the target only 3 cm below stance at speed;
  * pose −1.5, with the hip weighted ×6;
  * hip side angle beyond 0.08 rad −30;
  * rear wheel behind hip −2.
* **Smoothness:** action rate, action second difference, joint acceleration.
* **Effort:** energy, leg torque, and torque saturation measured against **60 % of the derated torque available at the
  current speed**.
* **Collision margins** (MJX has no self-contact): knee, same-side and left/right wheel distances, joint limits.
* **Ground:** stance slip, sideways sliding −4.
* **Stepping:** swing clearance and contact schedule.

**Main reward terms (sprint):**
* **Speed:** progress, plus a super-linear speed bonus.
* **Gait:** reference-gait prior, wheel pre-spin before touchdown, touchdown skid, stance retraction.
* **Hardware terms:** minimum stance length (latency tolerance), landing speed, vertical acceleration, hip side angle,
  torque saturation, sideways slide.
* **Training mechanics:**
  * rolling-start resets that reproduce the router hand-over;
  * termination when the gallop stalls;
  * an anchor loss that keeps the gallop while hardening.

**Domain randomisation (base):**
* legs 60–100 % torque and 80–105 % speed, curve shape 0.8–1.25; wheels 80–105 %, wheel no-load 42–60 rad/s;
* supply 88–102 %; kp / kd ±15 %;
* actuation delay 0–60 ms + 0–15 ms;
* payload 0–12 kg; CoM ±7 cm;
* friction 0.4–1.2, rolling resistance, soft ground, terrain;
* gyro bias, sensor noise;
* pushes 150–320 N (8–32 N·s) at the CoM, hips or trunk, single or in bursts, standing or moving;
* 20 % nominal episodes.

The sprint uses 20–35 ms delay, legs 85–100 %, noise, light pushes, rough terrain and bumps.

## Measured performance

CPU MuJoCo, 0.5 ms RK4, gains from `deploy.yaml`, sensor noise.

| test | result |
|---|---|
| stress suite, 0–30 ms delay (clean, noise, legs at 85 % / 60 %, friction 0.6, 3–5 cm bumps, speed tracking, 0–10 kg payload ramps) | **0 falls / 243 runs** |
| deployability checks (stance, hip, wheel placement, clearances, smoothness, starts, tracking, drift, pushes, stops) | 299 / 314 pass; the remaining 15 are margins, not falls |
| same checks in 5 hardware corners (nominal; weak legs + 40 ms; 60 ms delay; fast motors; derated) | 0 falls in every corner |
| sprint, 6 m/s command, 0 / 20 / 30 ms delay | 5.0 / 4.7 / 4.5 m/s |
| sprint, flat / uneven ground | 5.1 / 5.1 m/s |
| sprint, off the line after ~55 m | ~2.8 m average |
| measured p50 leg motor curve | standing, rolling, payload and pushes: 0 falls; galloping onto bumps: 4 / 144 falls |

## Limitations and operating notes

* **Sprint:** use on flat ground. On rough ground keep the command ≤ 3 m/s; the base handles it.
* **Payload:** with a payload the sprint is blocked automatically, so a loaded robot rolls at up to ~2.7 m/s.
* **Latency:** validated up to 30 ms command-to-torque. Beyond 40 ms, 1 / 16 runs fell.
* **Tracking margins:** sideways and in-place yaw tracking reach about 45 % and 55 % of the command.
* **Heading:** heading wander of ±10–30° during the gallop at 20–30 ms delay, corrected by the router.

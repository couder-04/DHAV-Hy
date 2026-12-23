# Model card: `final.pt`

A single self-contained TorchScript policy for the 16-DoF wheeled-legged quadruped. Each leg has hip, thigh and calf
position-PD joints and a velocity-controlled wheel. It runs at 50 Hz, it is fully blind (proprioception and IMU only),
and it imports nothing at run time.

## Files

| file | SHA-256 | contents |
|---|---|---|
| `final.pt` | `1158f90c5c40eb5eb9ba090ab6911f860ea2cf4480e2689d17cde1a17635b581` | the policy (TorchScript, identity-stripped) |
| `final_weights.pt` | `ec66d242f4e155f7b733c39a1371c8c3d41211f8e14dcafeeaee24d19248b41c` | `state_dict` of `final.pt`: 231 tensors; loading it back gives bit-identical outputs |
| `deploy.yaml` | `16690f74bcf8d21736b20c1de87fdf09c78da528f3aa1b260c8dc70bdd1b6941` | observation layout, PD gains, scales, clips, command ranges |
| `agent.yaml` | `d32e996a3728124e6bceabdfca4855801602b46cfad3892a2f94ae6db7818da6` | runner config of the high-speed network |

## What the model is

Five learned networks and a learned speed estimator, combined inside one file. A deterministic selector picks which
network drives at each step and cross-fades between them, so the hand-overs are smooth.

| network | when it drives |
|---|---|
| rolling | standing, turning, slow rolling, below about 3 m/s |
| mid-speed | about 3 to 8 m/s |
| high-speed gallop | above about 8 m/s on smooth ground (temporal-convolution encoder over recent history, fine-tuned from 2.5 m/s for low launch lean and straight tracking) |
| stairs | when leg kinematics detect a step edge at low speed (`|v_est| < 2.2 m/s`) |
| lateral | sideways stepping, turning on the spot, push-recovery steps |

All networks were trained with PPO in the reference physics with domain randomisation:
- action and observation delay
- sensor noise and IMU bias
- motor strength, PD gains, friction, rolling resistance and contact softness
- mass and centre of mass, and payloads up to 12 kg
- pushes

Every network's final action standard deviation is below 0.30 (0.22–0.28; high-speed network: 0.230). The file stores
the deterministic mean action only.

## Features

- **One command, all speeds.** It goes from standstill to about 9.45 m/s with no mode switching by the operator, with
  launch-assist capped below 7 m/s so mid-speed commands never falsely trigger the high-speed gallop.
- **Rough-ground downshift and post-rough lockout.** A high-pass lateral disturbance estimator (`r_lat_ema`, immune to
  static ramp pitch and launch pitch) drops from gallop to mid-speed on bumpy terrain, latches post-rough recovery
  until the ground is smooth for 2.5 s and speed exceeds 3.8 m/s, and pairs with a 1.5 s downshift speed cap.
- **Payload awareness.** It caps speed when it detects a heavy payload.
- **Slopes.** It holds position on 15° and 25° ramps at zero command, drifting 0.002 and 0.02 m/s. It climbs
  15° at about 1.4–1.75 m/s and 25° at about 0.8 m/s.
- **Speed-gated braking and transitions.** Braking downshifts (`mid -> roll`) wait until estimated speed drops below
  3.2 m/s, stair routing is gated on `|v_est| < 2.2 m/s`, and low-speed walking is steady-command-gated on flat ground
  (immediate on steep slopes) to prevent launch-ramp ping-ponging.
- **Braking-safe heading hold.** It corrects slow yaw drift during straight-line running while decaying heading
  integral and enforcing low-speed yaw-rate caps during hard braking.
- **Push recovery.** It takes a sideways step when pushed while slow (`|v_est| < 0.8 m/s` at standstill).

## Interface

- **Input:** `(1, 360)` = 6 frames × 60 values, term-major, oldest frame first. The terms are:
  - velocity command (3)
  - base angular velocity × 0.25 (3)
  - projected gravity (3)
  - joint positions minus default (16)
  - joint velocities × 0.05 (16)
  - last action (16)
  - pose command (3, zeros)
- **Output:** `(1, 16)` in `FL, FR, RL, RR` × `(hip, thigh, calf, wheel)` order.
  - Legs: `q_target = default + [0.125, 0.25, 0.25] * a`
  - Wheels: `w_target = clip(5.0 * a, -45, 45)` rad/s
- **PD gains** (from `deploy.yaml`):
  - legs: `kp = 40`, `kd = 1.15 / 0.2 / 0.05` (hip / thigh / calf)
  - wheels: `kd = 0.9`
- **Command range:** `vx` −1.5 to 11 m/s, `vy` ±0.5 m/s, `wz` ±0.5 rad/s.
- **Stateful:** internal state resets automatically when the newest `last_action` frame is all zeros, so it resets
  at the start of every episode. Calling `reset()` does the same thing.

## Results

All results are from simulation in the calibrated reference physics and robot model. Falls are counted as runs that fell
out of all runs. Self-contact is the number of simulation steps in which the robot's own bodies touched.

| test | result |
|---|---|
| Calibrated scenario set, no delay: flat 0–11 m/s, 15° and 25° ramps, 10 kg payload, pushes (30 runs) | **0 falls**, flat peak **9.45 m/s**, **0 self-contact steps** across all 30 runs |
| Same set with one-step action delay (30 runs) | **0 falls**, flat peak **9.26 m/s**, 0 self-contact on payload/push/flat-cmd9/11 (43 flat steps on cmd 8/10, 242 ramp steps) |
| Full-throttle acceleration with one-step action delay: flat, low friction (0.5), soft ground (24 runs) | **0 falls** (flat peak 9.29 m/s, low-friction peak 9.71 m/s, soft-ground peak 9.18 m/s; 0 self-contact on flat and soft ground, 33 steps on 1 of 8 low-friction seeds) |
| Same with one-step action delay: 2.5 cm random bumps (8 runs) | 1 fall (7/8 passed, peak 5.56–8.20 m/s) |
| Launch symmetry across cmd 4, 6, 9, 11 ideal & realistic (8 runs) | **0 falls**, **0 self-contact**, avg `|roll|_max` **5.23°**, max lateral drift at 4 s **0.62 m** |

## Robustness (sim-to-real stress tests)

| stress profile | result |
|---|---|
| Hard randomisation on flat, rough ground, 15° and 25° ramps, soft ground and bumps (12 runs). Applies action delay 0–30 ms, observation delay 0–20 ms, gyro noise and bias, tilt bias ±4°, motor strength 80–105 %, PD gain errors ±15 %, friction 70–110 %, rolling resistance 0.5–2.5×, battery sag up to 15 %, mass ±2.5 kg and CoM shift ±3 cm. | **0 falls** (2 runs with brief self-contact, avg steady speed 2.83 m/s) |
| Very large control-loop delay, 40–60 ms (12 runs) | 9 falls, mostly at low speed on ramps |

## Limits

- **Sideways lean at high speed.** In the rotary gallop at cmd 9–11, the body leans up to ~10.8° at launch (5.23°
  average across cmd 4–11) and drifts up to 0.62 m sideways in the first 4 s without operator steering.
- **Control latency above about 30 ms** is not supported. See the stress test above.
- **Bumpy ground at full speed** (2.5 cm bumps) lowers sustained speed to about 3.7–6.0 m/s, and 1 of 8 runs fell.
- **Steep ramps:** on a 25° climb with one-step action delay, the robot does not fall, but at some commands it can
  briefly slip backward on the slope with wheel-to-wheel contact.

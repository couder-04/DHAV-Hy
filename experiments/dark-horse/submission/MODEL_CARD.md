# Model card — DHAV-Hy high-speed locomotion

A single end-to-end velocity-tracking policy for the 16-DoF wheeled quadruped: one TorchScript module,
600 observations in, 16 actions out, for a 100 m dash and general velocity tracking.

## Overview

- **Task:** high-speed blind velocity tracking on flat and uneven ground, slopes to 25 degrees, 10 cm stairs
- **Robot:** DHAV-Hy wheeled quadruped, 12 leg joints + 4 driven wheels
- **Algorithm:** Aux-PPO: PPO with a supervised 1-D CNN estimator, a mirror-symmetry loss and an asymmetric critic
- **Control:** 50 Hz. Legs take position offsets from stance, wheels take velocity targets.
- **Commanded limits:** vx -0.5 to 3.5 m/s, vy +-0.5 m/s, wz +-0.5 rad/s

## Interfaces

**Actor observation: 600 dims.** 10-frame history, term-major, oldest first, 60 dims per frame:
velocity command 3, base angular velocity 3, projected gravity 3, joint position 16, joint velocity 16,
last action 16, pose command 3. See `deploy.yaml` for scales and clips.

**Action: 16 dims**, joint order FL, FR, RL, RR, each hip, thigh, calf, wheel.
Scales: hip 0.125, thigh and calf 0.25, wheel 5.0. Wheel target clip +-40 rad/s; no-load wheel speed 45 rad/s.

**File format:** `final.pt` is a TorchScript module (no `actor_state_dict`). The whole policy is inside it. It takes `(B, 600)` and returns `(B, 16)`, with no hidden state between calls. `scripts/export_final.py --check` now also tries width 600.

## Training

Stage 1 trains the velocity and latent estimator with supervised losses; stage 2 trains the actor with PPO on
estimator outputs, with the gradient stopped. The critic is separate and sees privileged state.

Fine-tuning in two steps from a gate-passing checkpoint, keeping its exploration noise, with learning rate 1e-4
and an advantage-gated anchor to the parent policy:

1. Slopes extended from 10 to 25 degrees, with a lower uphill speed target the motor can hold.
2. Straight stairs (3 to 12 cm rises, 1 m treads, up three and down three), half of all terrain, with slow commands on them.

## Artifacts

| file | what it is |
|---|---|
| `final.pt` | TorchScript policy |
| `final_weights.pt` | raw weights of the same network, without the mirror averaging and the wheel limit |
| `deploy.yaml` | observation, action and velocity contract |
| `agent.yaml` | configuration of the stairs training run |
| `aux_ppo/` | architecture, environment, training code, checkpoints and run commands (`aux_ppo/README.md`) |

The module runs the network on the observation and its left-right mirror and averages the two, then applies one
fixed rule: a wheel-target limit that keeps wheel torque under 72 % of the available torque.

## Evaluation

Suite v1.2.2, 3 seeds, CPU MuJoCo:

| metric | value |
|---|---|
| gate | pass (commands limited to 3.5 m/s) |
| robust speed | 1.95 m/s |
| max reliable speed | 3.5 m/s command |
| 100 m dash | 31.78 s, 0 falls |
| 100 m dash with 10 kg payload | 31.87 s |
| inference | p99 0.6 ms on one CPU thread |

## Known limitations

- Self-collision at forward commands above the declared 3.5 m/s limit, up to 4.25 m/s. The vehicle should not be commanded there.
- Falls under lateral pushes of 1.5 and 2.0 m/s at speed, and on a 2 m drop.
- Top speed is limited by wheel torque headroom to about 3.2 m/s, close to the motor limit. No hardware torque-speed curve exists, so this margin is unproven on the robot.
- Trained against a 40 rad/s motor curve and a 38 rad/s wheel clip, then evaluated and deployed with the 45 rad/s no-load speed and a 40 rad/s clip. The trained limits are more conservative than the declared ones.
- Evaluated in simulation only. No part of this policy has run on hardware.

## Reproducing

`scripts/eval_hs_dhav1w.sh submission/final.pt`. To retrain, see `aux_ppo/README.md`.

## Provenance

Fine-tuned from the Aux-PPO gate-pass checkpoint (iteration 1600) through a slope stage (iteration 700) and a stairs stage (iteration 1700).

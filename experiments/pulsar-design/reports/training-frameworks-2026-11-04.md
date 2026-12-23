# Training frameworks: analysis (2026-11-04)

Six training setups exist on the team. All but one build on the organisers' mjlab stack.

| Framework | Owner | Simulator | Task / env | Reward | Randomisation (DR) | Algorithm | Notes |
|---|---|---|---|---|---|---|---|
| Organisers (`dark/pulsar_loco`) | organisers | mjlab (MuJoCo-Warp) | `phase1`, `phase1_highspeed` (vx 1-3 m/s, slopes 25 deg, rough 10 cm, drop platform) | 25 terms (tracking, stability, smoothness, wheel contact, posture) | payload, wheel friction 0.04-1.5, pushes, H-inf adversary, terrain curriculum | rsl_rl PPO, actor/critic 512-256-128 ELU, lr 1e-3 adaptive, 8192 x 24 steps | Library also has `torque_reserve`, `undesired_contacts`, `joint_torque_rate_l2`, `action_saturation_l2_term`, all unused by phase1. |
| xfarm | team | organisers' mjlab task | the organisers' task | section-6 table mapped onto the task's terms | section-7 layer (`randomisation.py`) | rsl_rl PPO + `him_ppo` + custom runners | **`self_collision`, `joint_limits`, `mech_power` map to `None`: warning only, never applied.** |
| pulsar (ours) | us | organisers' mjlab task | recipes `stock` / `target` / `target_s2r`, grid curriculum | adds self-contact -1.0, power -5e-5, joint limits -1.0 | full S2R: motor strength / voltage, leg + wheel gains, joint friction / damping / armature, delays, wheel torsion / rolling / radius, link mass, IMU bias, payload, pushes, obs delay | HIM, estimator, DreamWaQ, CTS, RMA, MPC experts + DAgger (`adapt/`, `distill/`) | Most complete DR; no torque-headroom term. |
| Aux-PPO | AjjuOP | **its own MJX env** (`train/env.py`) | own task, 600-d history, 98-d critic, 16-d latent | own constants | own noise and DR | custom PPO + auxiliary estimator | Gate PASS on v1.2.1 by clipping wheel targets to **38 rad/s** in deploy.yaml; MRS 2.7, dash 48.3 s. |
| DRACO | Sai | organisers' mjlab + own race tasks | race / overdrive, CPG gait (3 Hz, 0.38 m stride) | own race rewards | own | PPO + MPC distill + RMA estimator | Own test battery and `export_final.py`; repo `weights/` are not the exports (60-74 in, 12 out). |
| RMA4 | Rudraneel | copy of the organisers' mjlab | `RMA4` task, vx curriculum 3 -> 5 m/s (+10 % probes to 5.5) | + speed-gated lateral error, CoM support margin | organisers' | RMA two-phase (teacher 16k iters + adaptation) | Only a 2000-iteration playback checkpoint is in the repo; the full run is not done. |

## Why every policy fails the gate: the training never asks for it
| Gate failure (combined board) | In training? |
|---|---|
| Torque > 80 % of available for > 0.1 s (#1, mostly at start-up) | **No framework.** Organisers' `torque_reserve` exists but is off, and its shoulder starts at u0 = 0.90 > 0.80. |
| Self-collision / trunk contact (#2) | pulsar `target` yes; **xfarm silently drops it**; organisers' phase1 no. |
| Falls under pushes / payload at 3 m/s | pushes and payload in DR, but stress at sprint speed is not trained. |
| Heading drift, lane exit in the dash | no heading-hold term anywhere (`off_direction` is lateral speed, not yaw drift). |
| Low-speed overshoot (+11-18 % at 0.25-1.5 m/s) | tracking reward tolerance s(c) = 0.25 + 0.15 c is wide at low speed. |
| Wheel no-load bug (fixed in suite v1.2.2) | Aux-PPO's 38 rad/s clip was a workaround for it. |

## Reproducibility gaps
- Three simulators (mjlab, Aux-PPO MJX, the suite's MuJoCo) with different contact and actuator models.
- Deploy-contract tweaks differ per team (wheel clip 38 vs 40, action scales).
- Checkpoints in repos are not always the deployed exports (DRACO, RMA).
- No common seed protocol; one seed per run in most cases.

## Proposal: one standard training framework ("xfarm v3")
1. **One base task:** the organisers' mjlab task, so the physics matches the reference sim.
2. **Rewards = section 6, really applied:** implement `self_collision`, `joint_limits`, `mech_power` (port from pulsar `adapt/recipes.py`) instead of mapping them to `None`.
3. **Gate-aligned terms:** `torque_reserve` with u0 = 0.75 (below the 0.80 gate), torque-rate and an acceleration limit for the start-up, a heading-hold term (yaw error integral) for the dash.
4. **DR = pulsar `target_s2r`** plus the suite's stress axes as training ranges (voltage, kt, kp, delays, friction, pushes, rolling, payload), and sprint-speed episodes.
5. **Terrain:** the organisers' generator (slopes, rough, drop platform) plus the suite's stairs and obstacles.
6. **Methods as plug-ins:** HIM, RMA (two-phase), DreamWaQ, CTS, Aux-PPO estimator, MPC expert + DAgger.
7. **Eval = the combined pipeline** (suite v1.2.2 + starter-kit sweep + sprint stress), 3 seeds, the same on every machine.
8. **Reproducibility:** pinned versions, seeds 0/1/2, one config file per run, export + deploy.yaml written by the trainer.

## First training targets (when GPUs are free)
- Fine-tune Aux-PPO stageA and HIM s3 + mirror with torque_reserve (u0 0.75), self-collision and heading hold.
- RMA4: the full 16k-iteration phase 1 + phase 2.
- DRACO cheetah: get the exported policy from Sai and test it.

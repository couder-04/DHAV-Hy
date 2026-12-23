# dark/submission policy dossier

Team 5709 end-term policy. Name: `BT2_20_R6_CBF_WIN35_WTX`.

Diagrams:

- [One tick](dark_submission_tick.drawio)
- [Gaits](dark_submission_gaits.drawio)
- [Experts](dark_submission_networks.drawio)
- [Training](dark_submission_training.drawio)
- [Envelope](dark_submission_limits.drawio)
- [Tests](dark_submission_tests.drawio)
- [Deploy architecture](dark_submission_arch.drawio)
- [Observation frame](dark_submission_obs.drawio)
- [Inside final.pt](dark_submission_module.drawio)
- [Action mapping](dark_submission_action.drawio)
- [Network architecture](dark_submission_netarch.drawio)
- [Training architecture](dark_submission_train_arch.drawio)
- [Test architecture](dark_submission_eval_arch.drawio)
- [Guards](dark_submission_guards.drawio)


This file collects what was used to produce, train, and test the policy in `dark/submission/`. Numbers come from the package, the training configs, the matched MuJoCo audit, Isaac logs, and the hardware notes already written for this workspace. Frozen envsuite scores stay in their own column. Final-opt, official bench, Isaac, and HIL use the P50 plant.

Compiled: 2026-12-10. Package path: `dark/submission/`.

---

## 1. What the submitted file is

One TorchScript module, run at 50 Hz (`policy_dt` 0.02 s). Input is the last 6 frames of a 60-value proprioceptive frame (360 values, term-major, oldest first). Output is 16 targets: 12 leg joint positions and 4 wheel velocities. No camera, LiDAR, or height scan. `reset()` clears internal state. A zero last-action frame does the same. The driver never swaps policies. Deploy emits the Gaussian mean.

A deterministic supervisor inside the same module selects among four trained experts by commanded and estimated speed: ROLL, CLIMB, MID, and HIGH. It cross-fades between them over 0.2–0.8 s, holds heading by correcting slow gyro bias, and applies an ipsilateral wheel–wheel barrier with a 30 ms look-ahead (WIN35). A second copy of HIGH for a heavy-payload mode, plus four further options, are stored and switched off.

| Expert | Role | Weights |
|---|---|---|
| ROLL | wheeled rolling, 0–2.4 m/s, reverse to 1.5 m/s | `checkpoints/composite_source/V5_MID100_WTX_final.pt` |
| CLIMB | steps and steep slopes, entered from ROLL | same `V5_MID100_WTX` source |
| MID | gallop, 2.2–7.5 m/s | `checkpoints/lineage/wsA_ULTRA_MID_BT2_model_20.pt` |
| HIGH | sprint, floor 5.5 m/s, command up to 11 m/s | `checkpoints/lineage/wsD_ULTRA_HIGH_BT2_model_20.pt` |

### Files

| File | SHA-256 | Contents |
|---|---|---|
| `dark/submission/final.pt` | `b66ab62864bcc4ee3f1f3ddfca85a9666c70b0490804bcc6a7215b9185b50a31` | TorchScript policy, debug records removed. Same bytes as `dark/final.pt` and `xterra-dhavhy-submission/final.pt`. |
| `dark/submission/final_weights.pt` | `2164d8855ca885d8b7864566e38ffa5f92c3ed9a140fd515bf8e8c1bfdb8b2f8` | `state_dict` of `final.pt` (162 tensors). |
| `dark/submission/deploy.yaml` | `8867dea0d761b28423645a0979467cd941408219bd0ca51238944ff7da6ecd9f` | Observation layout, gains, scales, clips, and compiled supervisor state. |
| `dark/submission/agent.yaml` | `ac61372d5ab4c01e82c0276fec8837df6796f4bd31b73d1e7352a4647c72fc94` | PPO configuration of the final HIGH training stage. |
| `dark/submission/MODEL_CARD.md` | — | Model card. |

Closed-loop evaluations quoted below used the export whose hash starts `8351fa2d3e1d09f3`. The committed file differs only by removal of TorchScript debug records (`checkpoints/CLEANED_HASHES.md`). Actions match with difference 0.0.

`runners/reproduce_final.sh` rebuilds `final.pt` and `deploy.yaml` from `checkpoints/` and `configs/`. The rebuild matches 162 tensors, 270 supervisor settings, and actions (difference 0.0). The packaged builder is a later revision. It adds five optional features, all off: `rc_damp_high`, `rc_fold_lim`, `sc_hi38`, `sc_raw_dq`, `tau_p50_dwell`.

Batch-1 weights are stored column-major (`WTX`), a layout measured at 7.1 ms p50 on a Raspberry Pi 4 for the same networks.

Module state: `kind: v4_supervisor_4net_composite`, 100 buffers, `state_size` 836648, `num_tensors` 162, stateful.

---

## 2. Architecture

Ticks are 20 ms. One observation arrives, the supervisor estimates speed and body state, slews the command, runs the active expert and the expert being left, blends them, then applies guards. The runner then scales the 16 outputs.

```
observation 360
    |
    +-- vest speed estimator (MID, HIGH)
    +-- wheel odometry (ROLL, CLIMB)
    +-- slope, ripple, calf-sag payload
    |
    v
slew + heading hold
    |
    v
ROLL / CLIMB / MID / HIGH   (active gait, plus the one leaving)
    |
    v
cubic smoothstep blend
parking brake
wheel-pair barrier
    |
    v
16 targets, then runner scales
```

### 2.1 Observation frame (60)

Term-major, oldest first. History length 6, first frame backfilled. Deploy scales: gyro ×0.25, joint velocity ×0.05. The supervisor undoes those scales (gyro ×4, joint velocity ×20) before the experts.

| Term | Width | Deploy scale | Training noise |
|---|---:|---|---|
| velocity command (`twist`) | 3 | 1 | — |
| base angular velocity | 3 | 0.25 | gyro noise model |
| projected gravity | 3 | 1 | uniform ±0.05 |
| joint position relative, wheels excluded from the relative map as configured | 16 | 1 | uniform ±0.01, biased |
| joint velocity relative | 16 | 0.05 | uniform ±0.5 |
| last action | 16 | 1 | — |
| pose command (`base_pose`) | 3 | 1 | — |

Deploy command box written in `deploy.yaml`:

| Command | Range |
|---|---|
| `lin_vel_x` | −1.5 to 11.0 m/s |
| `lin_vel_y` | −0.5 to 0.5 m/s |
| `ang_vel_z` | −0.5 to 0.5 m/s |
| pose height / pitch / roll | held at 0 offset from nominal height 0.44049 m |

### 2.2 Networks

**ROLL.** Stateful rolling policy from V5_MID100. It keeps its own phase, gate, and 6-frame action history, and resets on re-entry. Speed comes from the two lowest wheels.

**CLIMB.** Stair MLP from the same V5_MID100 weights, with an affine adapter. Legs use `a - g·dq`. Wheels mix `dq` with `a·5`. Lateral command clamped to ±0.3 m/s, yaw rate to ±0.8 rad/s.

**MID.** MLP, ELU, mean action. `360 → 512 → 256 → 128 → 16`. Command cap 7.5 m/s. Actor class in the MID agent config is `MLPModel`.

**HIGH.** Temporal convolutional graft plus the same MLP trunk. A 25-frame ring of the newest 60-d frame is always updated, including while HIGH is not the active gait.

| Stage | Shape |
|---|---|
| ring | 25 × 60, oldest first |
| conv | 60 → 64, kernel 5, stride 2 |
| conv | 64 → 64, kernel 3, stride 2 |
| conv | 64 → 32, kernel 3 |
| linear | 96 → latent 32 |
| graft | latent added at the first ELU |
| trunk | 360 → 512 → 256 → 128 → 16, ELU |

Temporal lengths: 25 → 11 → 5 → 3, then 32 channels × 3 = 96. Actor class: `tcn_graft:TCNMLPModel`. Actor observation groups: `actor` and `tcn_hist`.

**Vest speed estimator.** `480 → 256 → 128 → 1`, LayerNorm, SiLU, then a 70 ms filter (`vh_f`). Input 480 is the 360-d observation plus two EMAs of the newest 60-d frame (blend 0.074 and 0.020 per tick). Used for MID and HIGH speed. ROLL and CLIMB use wheel odometry.

**Critic.** MLP 512-256-128, ELU, training only. Privileged critic (`priv_critic: true`). Not present in `final.pt`.

**Stored and off.** `high_net2` (`use_high2 = 0`), a second sprint net. `launch_k = 0` (MID pitch levelling). `xf_abort_r = 0` (reverse a MID→HIGH fade on a push). `hold_in_climb = 0`.

### 2.3 Action mapping after the module

| Joints | Mapping |
|---|---|
| hips | position, scale 0.125, plus default pose |
| thigh and calf | position, scale 0.25, plus default pose |
| wheels | velocity, scale 5.0, clip ±45 rad/s |

Default pose (`default_joint_pos`), spawn height 0.45 m:

| Joint | Front | Rear |
|---|---:|---:|
| hip | 0.0 | 0.0 |
| thigh | 0.65 | 0.87 |
| calf | −1.44 | −1.37528 |
| wheel | 0.0 | 0.0 |

Nominal standing height 0.44049 m, all four wheels level.

PD gains from `deploy.yaml`:

| Joint | kp | kd |
|---|---:|---:|
| hip | 40 | 1.15 |
| thigh | 40 | 0.20 |
| calf | 40 | 0.05 |
| wheel | 0 | 0.90 |

Effort limits in the deploy contract: hip 40 N·m, thigh 40 N·m, calf 80 N·m, wheel 14 N·m. Actuator kind: DC motor. Saturation effort matches those limits. Velocity limits: hip and thigh 19.0315 rad/s, calf 9.51575 rad/s, wheel 45 rad/s. Raw action clip 100. Simulation step 0.001 s, decimation 20.

### 2.4 Gait supervisor

Four states. Up-shifts wait for measured speed. The incoming expert's command starts at that speed and then slews. Blend is a cubic smoothstep. Only the two experts in a fade run. The one leaving keeps its command.

**Speed source.** ROLL and CLIMB: wheel odometry of the two lowest wheels. MID and HIGH: vest estimate, then the 70 ms filter.

**Payload.** Calf sag sets `heavy`. Only a quiet standstill can clear it.

| Detector | Threshold |
|---|---|
| standstill sag | > 0.21 rad |
| rolling sag | > 0.29 rad |
| heavy may stay in MID | `permit_heavy = 1` |
| heavy cannot enter HIGH | `permit_heavy_high = 0` |

Measured sag on the organiser engine, P50 plant (from the H13 candidate notes): no payload 0.231–0.238 rad; 7 kg 0.318–0.329; 10 kg 0.354–0.369; 12 kg 0.378–0.397.

#### State behaviour

**ROLL.** 0 to 2.4 m/s. Reverse to 1.5 m/s. Slope cap 1.3 m/s above 0.14 rad.

**CLIMB.** Entered from ROLL only, when `|v| < 1.0` m/s and step height > 0.07 m for 10 ticks, or blocked for 60 ticks, or `|slope| > 0.21` rad for 25 ticks. Fade 0.2 s (10 ticks). On slopes steeper than 0.30 rad the command is capped at 0.6 m/s. Return to ROLL after 100 flat ticks and at least 75 ticks in climb. Fade 0.2 s. HIGH is reached only by ROLL → MID → HIGH.

**MID.** Gallop, cap 7.5 m/s. Enter from ROLL when command ≥ 2.8 m/s for 3 ticks, wheels ≥ 1.8 m/s, dwell ≥ 25 ticks, slope permit holds, and gallop is not locked. Fade 0.2 s. Release toward ROLL when estimated speed < 1.6 m/s, quiet for 15 ticks, and brake ≥ 10 ticks, or timeout 200 ticks, or stall. MID never commands more than 2 m/s below measured speed. Gallop braking starts from measured speed + 0.3 m/s.

**HIGH.** Sprint. Enter from MID when command ≥ 7.5 m/s for 3 ticks, raw vest ≥ 4.6 m/s, smooth for 20 ticks, dwell 25, `|gx|` and `|gy|` ≤ 0.22, payload clear. Fade 40 ticks = 0.8 s. Leave when command < 6.5 m/s, or filtered speed < 4.0 m/s, then estimated speed < 6.3 m/s, or timeout 5 ticks (30 ticks on the fast path). Leaving HIGH because filtered speed < 4.0 m/s locks HIGH out for 150 ticks.

**MID → ROLL stall.** Filtered speed < 3.2 m/s, command at least 2 m/s above it, dwell already ≥ 75, held for 100 ticks. Sets `gallop_lock` until command < 2.3 m/s.

**HIGH ripple trip.** Filtered ripple > 0.95, or instant > 1.60. Drops the sprint permit for 45 ticks. The compiled emergency ripple level is 1.65.

**Slope permit for a gallop.**

| Condition | Limit |
|---|---|
| on wheels, flat or uphill | `|slope|` < 0.14 rad |
| on wheels, downhill | `|slope|` < 0.10 rad |
| already galloping | `|slope|` < 0.30 rad |

Slope is a 1 s filter.

**Command slew**, m/s per tick:

| Direction | Rate |
|---|---|
| away from zero | 0.12 (6 m/s²) |
| toward zero, ROLL / CLIMB | 0.05 (2.5 m/s²) |
| toward zero, MID / HIGH | 0.12 |

### 2.5 Heading, parking, barrier

**Heading.** At standstill the supervisor estimates gyro bias, clamp ±0.06 rad/s, mount tilt ≤ 5°. Straight-line yaw PI: kp 5, ki 2. At ≥ 2.6 m/s a yaw rate > 2.5 rad/s pauses the hold for 75 ticks, then ramps it back over 50 ticks.

**Parking brake.** Wheels only, `|v|` < 0.2 m/s, command idle for 10 ticks, in ROLL. Drift hold, fade-in 0.1 per tick. `use_hold = 1`.

**Wheel-pair barrier** (`use_sc = 1`, `sc_barrier = true`), both sides. Look-ahead 1.5 ticks = 30 ms, and only inside 0.30 m. Push starts at 0.205 m, high gain inside 0.188 m. Slopes 0.8 and 6.0. Cap 2.5, or 3.5 inside the hard distance. Corrects the front and rear thigh targets.

WIN35 settings written over the builder defaults (`configs/supervisor_settings.txt`):

| Setting | Value | Role |
|---|---|---|
| `sc_cbf_tau` | 1.5 | look-ahead, ticks |
| `sc_cbf_gate` | 0.3 | activation distance, m |
| `sc_crit_cap` | 3.5 | correction cap inside the hard distance |
| `sc_k_lo` | 6.0 | high-gain slope |
| `hh_rec_ticks` | 75 | heading recovery length |
| `hh_rec_rate` | 2.5 | heading recovery rate |
| `a_dn_roll` | 0.05 | ROLL brake slew |
| `v_hand_roll` | 1.6 | MID → ROLL hand-over speed |
| `hand_quiet` | 15 | quiet ticks before hand-over |
| `slope_gallop_dn` | 0.1 | downhill gallop slope permit |
| `pl_r_thr` | 0.29 | rolling payload sag |
| `slow_lock` | 150 | HIGH lockout after a slow exit |
| `permit_heavy_high` | 0 | heavy load stays out of HIGH |
| `vh_exit_high` | 4.0 | HIGH exit speed |

---

## 3. Physical ranges

### 3.1 Robot

| Item | Value |
|---|---|
| Robot | DHAV 1.3 / DHAV-Hy, 22.914 kg |
| Wheel radius | 0.086 m |
| Fall, organiser MuJoCo | `|pitch|` or `|roll|` ≥ 70° |
| Fall, Isaac bench | tilt > 60° or base z < 0.15 m |
| Self-collision | one contact is a fail on the official bench |
| Standing spawn | z = 0.45 m |

### 3.2 Hardware readiness gate

`ops_kit/hil/physical_limits.py`. A run outside this gate is stress: it can still be run, and it does not count toward a pass.

| Limit | Value |
|---|---|
| Payload | ≤ 10 kg |
| Box CoM, horizontal | ±7 cm |
| Box CoM, height | 14 cm above the trunk |
| Push | 250 N and 25 N·s (250 N × 0.1 s) |
| Uphill slope | ≤ 25° |
| Side slope | ≤ 10° |
| Obstacle | ≤ 10 cm |
| Bumps | ≤ 6 cm |
| Floor friction | μ ≥ 0.30 (official filter floor 0.35) |
| Slope friction | μ ≥ 1.3 × tan(slope) |
| Command + sensor delay | ≤ 30 ms |
| Command to the motor | ≥ 20 ms |
| Timing jitter | ≤ 10 ms |
| Lost frames | ≤ 3 % |
| Leg torque (strength × voltage) | ≥ 0.70 of nominal |
| PD gain error | 0.80–1.20 |
| Gyro bias | ≤ 0.04 rad/s |
| Leg Coulomb friction | ≤ 0.45 N·m |
| Wheel Coulomb friction | ≤ 0.12 N·m |
| Wheel speed the gate accepts | 33–35 rad/s (2.84–3.01 m/s at r = 0.086 m) |
| Loop-rate error | ≤ 5 % |
| Observation-noise multiplier | ≤ 1.25 |
| Pushes | at most 2 |

### 3.3 Joint ranges

Hard stops from the MJCF. Working zone is 90 % of each range about its midpoint. Wheels have no position limit.

| Joint | Hard range | Soft zone (0.9) | Rated effort |
|---|---|---|---|
| Hip ×4 | ±0.8378 rad (±48.0°) | ±0.754 rad (±43.2°) | ±40 N·m |
| Thigh ×4 | −1.7169 to +2.5758 rad (−98.4° to +147.6°) | −1.502 to +2.361 rad (−86.1° to +135.3°) | ±40 N·m |
| Calf ×4 | −2.80 to −0.86 rad (−160.4° to −49.3°) | −2.703 to −0.957 rad (−154.9° to −54.8°) | ±80 N·m |
| Wheel ×4 | unlimited | — | ±14 N·m |

Leg joint friction loss in the model is 0.2 N·m. Wheel friction loss is 0.2 N·m, viscous damping 0.0339. Armature 0.013841 kg·m² on the legs, 0.01 on the wheels. Gear ratio 10, knee reduction 2.

### 3.4 P50 torque-speed curve

Used in training (`actuator_p50.py`), in the supervisor's internal model (optional features that are off), and in the Isaac evaluator. The curve binds before the 40 / 80 N·m effort ratings. Braking is the same curve flipped.

Hip and thigh:

```
τ(ω) = min(38.71, 53.34 − 0.9759·ω − 0.04997·ω²)    0 ≤ ω ≤ 24.33 rad/s
```

Calf, gear ×2: `τ(|ω|) = 2 · τ_hip(2·|ω|)`.

| Joint | Plateau | Corner | Zero torque | At a fast point |
|---|---|---|---|---|
| Hip, thigh | 38.71 N·m | 9.94 rad/s | 24.33 rad/s | 13.83 N·m at 20 rad/s |
| Calf | 77.42 N·m | 4.97 rad/s | 12.17 rad/s | 27.67 N·m at 10 rad/s |

Wheels use a linear DC law: stall 14 N·m, no-load clip 45 rad/s, free-spin balance at 40 rad/s (3.44 m/s). The measured window the gate accepts is 33–35 rad/s. Action scale 5.0. The training and Isaac wheel model (no-load 45 rad/s) is more optimistic than the real 33–35 rad/s wheel limit, so Isaac speeds should be read as optimistic relative to the matched MuJoCo audit.

Peak logged torques in the six Isaac runs of this policy:

| Joint | Peak logged | Limit |
|---|---|---|
| thigh | 39.3–39.7 N·m | 38.71 N·m plateau |
| calf | ≤ 69.4 N·m | 77.42 N·m plateau |
| wheel | ≤ 13.5 N·m | 14 N·m stall |

The rear-left thigh sits at 98 % or more of its limit for 22–24 % of ticks. Joint velocities were not logged, so the logs do not confirm tick by tick that every torque stays under the curve.

### 3.5 Official bench world ranges

`ops_kit/official_bench_package/scenarios.py`. Robot mass 22.914 kg. Under `--realistic` the actuator is P50, and the hardware filter caps the official set at about 86 jobs.

| Factor | MEDIUM | HARSH |
|---|---|---|
| command delay | 15–30 ms | 30–60 ms |
| observation delay | 0–20 ms | 20–40 ms |
| jitter | 0–15 ms | 15–40 ms |
| loop rate | −5 % to +5 % | −15 % to +30 % |
| drop probability | 0–0.04 | 0.03–0.10 |
| leg strength | 0.75–0.95 | 0.60–0.80 |
| leg no-load speed | 0.85–0.98 | 0.75–0.88 |
| leg gamma | 0.85–1.15 | 0.78–1.25 |
| brake | 0.70–0.90 | 0.55–0.70 |
| wheel strength | 0.80–1.00 | 0.68–0.85 |
| wheel speed cap | 33–35 rad/s | 33–35 rad/s |
| voltage | 0.88–0.98 | 0.78–0.90 |
| kp scale | 0.85–1.10 | 0.65–1.20 |
| kd scale | 0.85–1.10 | 0.70–1.20 |
| friction μ | 0.40–0.70 | 0.22–0.45 |
| rolling resistance | 0.08–0.16 | 0.14–0.24 |
| contact softness | 0.01–0.03 s | 0.02–0.045 s |
| slope | −10° to 10° | −15° to 15° |
| side slope | −6° to 6° | −10° to 10° |
| bumps | 1.5–4 cm | 3.5–6 cm |
| obstacle | 0–6 cm | 5–13 cm |
| payload | 0–7 kg | 7–12 kg |
| gyro bias | 0.01–0.03 | 0.03–0.06 |
| gravity bias | 0.01–0.03 | 0.03–0.06 |
| observation noise multiplier | 1.00–1.25 | 1.25–2.00 |

Medium hardware preset used by the dash grid: command delay 20 ms, leg strength 0.85, leg no-load 0.92, brake 0.75, wheel strength 0.90, wheel cap 34 rad/s, observation noise multiplier 1.0, gyro bias 0.02.

### 3.6 Challenge envelope the policy was aimed at

From the organiser brief in `dark/README.md`, plus the readiness gate:

- payload at least 10 kg; CoM shifts ±7 cm in x/y and +14 cm in z
- lateral push 250 N for 0.1 s
- surface friction unknown
- obstacles to about 10 cm, uneven terrain
- 70° pitch or roll ends the run
- the dash starts from standing
- rolling alone tops out near 3.44 m/s at the 40 rad/s wheel balance; faster running has to come from the legs

### 3.7 Bench physics rules used when reading scores

| Rule | Value |
|---|---|
| Envsuite v1.2.2 wheel cap | 40 rad/s (~3.44 m/s free-wheel) |
| Envsuite speed sweeps | stop at 4.25 m/s |
| Plant on final_opt / official bench / Isaac / HIL | P50 |
| Actuator realism | P50 dyno torque curve binds before the effort ratings |
| Score mixing | frozen envsuite scores stay in their own column |

---

## 4. Training

MID lives in `train/mid_ws`. HIGH lives in `train/high_ws`. Both use mjlab / MuJoCo-Warp and PPO (`rsl_rl`). Launch scripts: `train/launch_ultra_mid.sh` and `train/launch_ultra_high.sh`. Entry points used by the chain include `train_sf.py`, `train_rt10.py`, and `train_tcn.py` for the HIGH graft. Rewards are in `training_envs/rewards.py`. Sim-to-real randomisation is in `s2r_mix.py` and `commands_dr.py`. The P50 actuator is `actuator_p50.py`.

Each packaged run keeps the checkpoint, the command line (`configs/runs/<run>/sf_args.json` and `rt10_args.json`), environment and agent configs (`params/`), and TensorBoard files under `logs/train/<run>/`. The chain is listed in `configs/lineage.json`.

Training used a rented cloud RTX 5090 for the earlier V5 stage (single instance, CUDA 13.2, PyTorch 2.14.1). The ultra chain itself is packaged as warm-started PPO runs; the notes do not record a separate GPU-hour total for MID BT2 and HIGH BT2.

### 4.1 Lineage

Weight order, not a calendar. Training dates are not in the notes. The leaderboard snapshot that names this submission is 6 Dec 2026.

**MID**

```
MID_XC / model_50
    -> ULTRA_MID_KXB / model_60
        -> ULTRA_MID_BT2 / model_20
```

**HIGH**

```
warm_high_v4_fast
    -> ULTRA_HIGH_KEXT3 / model_100
        -> ULTRA_HIGH_KEXT4 / model_300
            -> ULTRA_HIGH_KEXT5_HARDEN / model_100
                -> ULTRA_HIGH_TERM_SC / model_50
                    -> ULTRA_HIGH_KXB / model_60
                        -> ULTRA_HIGH_BT2 / model_20
```

**ROLL and CLIMB:** `V5_MID100_WTX`.

The earliest ancestors (`MID_XC/model_50`, `warm_high_v4_fast.pt`) and the ROLL/CLIMB source come from earlier project stages. Their checkpoints are included. Those earlier training stages are not fully re-documented in the submission README.

The BT2 stage trained only the critic. Actor weights are bit-identical to `ULTRA_*_KXB/model_60`, so rebuilding from the KXB checkpoints gives the same `final.pt`. BT2 kept the existing critic (`fresh_critic: false`) and did not override action std (`init_std_override: 0.0`).

### 4.2 Stage hyperparameters

Seed 42 on every packaged agent config. PPO: 24 steps per env, 5 learning epochs, 8 mini-batches, adaptive schedule, gamma 0.995, lambda 0.95, entropy 0.01, desired KL 0.01, max grad norm 1.0, clip 0.2, Adam, clipped value loss. Action clip 100. Logger: TensorBoard.

| Run | Envs | LR | Max iter | Selected | LR note | Fresh critic |
|---|---:|---:|---:|---|---|---|
| ULTRA_MID_KXB | 6144 | 3e-5 | 150 | model_60 | warm start from MID_XC/50 | yes, std override 0.14 |
| ULTRA_MID_BT2 | 6144 | 1.5e-4 | 80 | model_20 | critic-only relative to KXB actors | no |
| ULTRA_HIGH_KEXT3 | 8192 | 3e-5 | 500 | model_100 | from warm_high_v4_fast | yes, std override 0.14 |
| ULTRA_HIGH_KEXT4 | 8192 | 3e-5 | 500 | model_300 | from KEXT3/100 | yes, std override 0.14 |
| ULTRA_HIGH_KEXT5_HARDEN | 8192 | 3e-5 | 500 | model_100 | from KEXT4/300 | yes, std override 0.14 |
| ULTRA_HIGH_TERM_SC | 8192 | 3e-5 | 200 | model_50 | from KEXT5/100 | yes, std override 0.14 |
| ULTRA_HIGH_KXB | 6144 | 3e-5 | 150 | model_60 | from TERM_SC/50 | yes, std override 0.14 |
| ULTRA_HIGH_BT2 | 6144 | 1.5e-4 | 80 | model_20 | critic-only relative to KXB actors | no |

The long ultra launch scripts default to 8192 envs and 1000 (MID) or 800 (HIGH) iterations at learning rate 3e-5, with a fresh critic, 20 critic-warmup iterations, std override 0.14, and KL anchor 0.05. The packaged KXB/BT2 runs are the shorter fine-tunes that actually produced the shipped weights. Their recorded arguments are the ones in the table.

Every expert checkpoint in the chain has a mean action std between 0.134 and 0.140. Training logs end at 0.13–0.15. Std follows `SF_STD_SCHED` and `init_std_override`. The deployed policy is deterministic.

The ultra launch std schedule is `0.14, 0.12, 0.10` with entropy end 0.0005.

### 4.3 Commands and terrain

**MID BT2.** Forward command 2.2–7.5 m/s, lateral ±0.4 m/s, yaw ±1.0 rad/s. Fraction of envs at the speed cap: 0.45. Standing fraction 0. Stop probability 0.20, stop fraction 0.35, stop minimum speed 2.0 m/s. Turn lane 0.30, strafe lane 0.15. Command switch probability 0.50. Launch acceleration weight path uses `launch_acc = 5.0`. Heading command on, heading stiffness 0.5, command resample every 7 s. Friction floor `--mu_min 0.35`. Delay cap `--delay_max_ms 35`. Symmetry loss 2.0. Heading-drift weight 8.0.

MID terrain mix:

| Terrain | Share | Detail |
|---|---:|---|
| flat | 0.20 | plane |
| grass | 0.15 | noise 0.5–1.5 cm |
| bumps5 | 0.30 | noise 0.5–5 cm |
| slope5 | 0.15 | slope 0–0.0873 rad (~5°) |
| wave | 0.10 | amplitude 0–8 cm, 3 waves |
| obstacles10 | 0.10 | height 5–10 cm, 12 obstacles |

**HIGH BT2.** Forward command 5.5–11.5 m/s, lateral ±0.1 m/s, yaw ±0.3 rad/s. Fraction at the speed cap: 0.9. Stop probability 0.10, stop fraction 0.30. No turn or strafe lanes. Command switch probability 0.55. Friction floor `--mu_min 0.45`. Delay cap 35 ms. Symmetry loss 1.5. Heading-drift weight 10.0.

HIGH terrain mix:

| Terrain | Share | Detail |
|---|---:|---|
| flat | 0.45 | plane |
| grass | 0.20 | noise 0.5–1.5 cm |
| bumps5 | 0.20 | noise 0.5–5 cm |
| slope5 | 0.15 | slope 0–0.0873 rad |

Terrain generator: seed 42, curriculum on, patch 24 × 24 m, 20 rows, 10 columns, difficulty 0–1.

### 4.4 Reward terms recorded on the final stages

**MID BT2**

| Term | Weight / setting |
|---|---|
| mid tracking | 14.0 over 2.2–7.5 m/s |
| speed bonus | from 3.5 m/s, weight 8.0 |
| hip velocity | 0.22, low-speed multiplier 3.0 |
| calf residual | speed 9.5, weight 0.25 |
| hip splay | weight 30, threshold 0.06, high 0.12, relax 0.30 |
| lateral velocity | 3.0 |
| roll | 10.5 |
| strafe | 3.0 |
| left-right sync | 2.0 |
| pitch rate | 0.6 |
| overspeed | 2.0 |
| launch pitch | −8.0 |
| base height | −3.0 |
| flat orientation | −3.0 |
| angular velocity xy | −0.2 |
| brake pitch | −12.0 |
| self-collisions | −200.0, force threshold 0.05 |
| directional progress | capped to the command |

**HIGH BT2**

| Term | Weight / setting |
|---|---|
| forward tracking | 2.5 |
| speed bonus | from 5.0 m/s, weight 8.0 |
| hip velocity | 0.06 |
| hip action | 0.02 |
| calf residual | speed 11.2, weight 0.25, stance only |
| roll rate | 0.3 |
| lateral velocity | 1.0 |
| lateral acceleration | 5 |
| roll | 10.5 |
| roll wall | 0.5 |
| strafe | 0.5 |
| touchdown slip braking | −8.0 |
| stance retract velocity | 7.0 |
| yaw-rate tracking | 5.0 |
| lane error | −5.0 |
| smoothness | −0.008 |
| action rate | −0.002 |
| self-collisions | −200.0, force threshold 0.05 |
| brake pitch | −12.0 |
| ipsilateral clearance | safe distance 0.21 m |
| forward-kinematics self-collision | 0.18 |
| retract target | 18 |
| push velocity xy | 0.3 |
| prespin | swing only |

### 4.5 Pushes during the packaged final stages

| Stage | Force | Duration | Cooldown | Lateral share |
|---|---|---|---|---|
| MID BT2 | 180–265 N | 0.08–0.12 s | 1.2–2.5 s | 0.5 |
| HIGH BT2 | 160–270 N | 0.08–0.12 s | 1.5–3.5 s | 0.5 |
| MID KXB | 160–270 N | 0.08–0.12 s | 1.2–2.5 s | 0.5 |
| HIGH KEXT3 / KEXT4 / KEXT5 | 100–240 N | 0.08–0.12 s | 1.5–3.5 s | 0.5 |
| HIGH TERM_SC / KXB | 160–270 N | 0.08–0.12 s | 1.5–3.5 s | 0.5 |

The ultra launch recipe that trained the broader family used hip/CoM/trunk sites at 0.60 / 0.20 / 0.20, a downward component on 25 % of pushes, and yield window 0.8 s keeping 0.5 of the style terms.

MID launch randomisation aimed at the measured failure mode of V5_MID100_WTX: most bench falls and self-contacts happened in MID at 2–4.4 m/s right after a hip-site push on Monte-Carlo medium worlds. That recipe uses payload probability 0.50, payload 0–10 kg, CoM x/y ±5 cm, z 2–14 cm, motor strength 0.75–1.05, observation delay 0–20 ms, slip weight 5.0, time-to-contact weight 10.0, and a calf hard-stop guard.

HIGH launch randomisation uses payload probability 0.35, payload 0–7 kg, the same CoM box, motor strength 0.75–1.05, observation delay 0–20 ms, slip weight 6.0, and time-to-contact weight 4.0. The launch notes say 150 N hip pushes fail 25–35 % of the time in HIGH, and 250 N pushes fail 84–97 %.

### 4.6 Sim-to-real mixture used in training

`s2r_dr: true`, anchor 0.2, scale 1.0, ramp over 20 iterations from 0.85. Wheel velocity ramp `34.0, 32.5, 35.5, 38.0`, enabled. Four profiles, partitioned by environment id: off, standard, nominal, tail.

| Mix | off, standard, nominal, tail |
|---|---|
| MID KXB and MID BT2 | 0.10, 0.25, 0.35, 0.30 |
| HIGH stages including BT2 | 0.15, 0.35, 0.35, 0.15 |

| Factor | standard | nominal | tail |
|---|---|---|---|
| action delay | 4–14 ms | 0–20 ms | 15–30 ms |
| action jitter | 2 ms | 2 ms | 3 ms |
| observation delay | 2–8 ms | 0–10 ms | 8–18 ms |
| observation jitter | 2 ms | 0 | 2 ms |
| loop jitter | 2 ms | 0 | 2 ms |
| observation dropout | 0.01 | 0.01 | 0.02 |
| dropout burst | 2 | 1 | 2 |
| gyro noise | 0.005 | 0.01 | 0.015 |
| gyro bias | 0.006 | 0.02 | 0.03 |
| gyro walk | 0.00002 | 0.00002 | 0.0005 |
| tilt bias | 1° | 2° | 3° |
| gravity lag | 10–40 ms | 0–60 ms | 20–60 ms |
| encoder bias | 0 | 0.015 | 0.015 |
| joint-position noise | 0.0005 | 0.001 | 0.002 |
| joint-position quantisation | 0.0002 | 0.0005 | 0.0008 |
| joint-velocity noise | 0.04 | 0.05 | 0.10 |
| motor strength | 0.97–1.03 | 0.75–1.05 | 0.65–1.00 |
| global motor strength | 0.92–1.04 | 1.0 | 1.0 |
| kp scale | 0.97–1.03 | 0.85–1.10 | 0.80–1.15 |
| kd scale | 0.95–1.05 | 0.90–1.10 | 0.88–1.12 |
| leg damping | 0–0.03 | 0–0.3 | 0–0.4 |
| leg friction | 0–0.2 | 0–0.3 | 0–0.4 |
| wheel damping | 0–0.01 | 0–0.05 | 0–0.07 |
| wheel friction | 0–0.06 | 0–0.1 | 0–0.15 |
| friction scale | 0.85–1.10 | 0.85–1.10 | 0.75–1.10 |
| rolling scale | 0.6–1.4 | 0.5–1.5 | 0.5–2.0 |
| battery drop | 0–0.08 | 0–0.10 | 0–0.12 |
| mass error | ±1.0 kg | ±1.5 kg | ±2.0 kg |
| CoM error | ±1.5 cm | ±2.0 cm | ±3.0 cm |

The `off` profile is zero delay, zero noise, and neutral physics. Submission README summary of the randomisation: friction μ ≥ 0.35, payload 0–10 kg with CoM shifts, motor strength, latency and observation delay, pushes, terrain, and wheel velocity limit 32.5–38 rad/s.

MID training also scales wheel friction on reset (`sf_foot_friction`, scale 0.85, floor μ 0.35).

### 4.7 How the composite was chosen

After the experts, the final week packaged supervisor variants of the same four networks. The 45 candidate folders are this graph with different supervisor constants. Selection used the matched MuJoCo audit: 86-scenario bench × 3 spawn yaws, 100 m dash grid, payload battery, hands-off drift, and a torque-derating probe.

Steps that led into the shipped supervisor, from the candidate notes:

1. **H13 payload gate.** `permit_heavy_high = 0`, rolling sag threshold 0.29, HIGH exit at 4.0 m/s with a 150-tick lockout. On TERM_SC networks this took payload sprint falls from 17/40 to 0/40.
2. **H13 XC50 MID.** MID replaced by `ULTRA_MID_XC/model_50`, trained with a push adversary. Bench moved from 209/258 to 223/258 on that earlier supervisor. Hand-over speed and ROLL brake slew were softened because XC/50 added stop-phase falls.
3. **H14 drift layer.** Wheel-odometry heading during long straight ROLL. Bench-neutral on that candidate. Gallop drift stayed, because wheel odometry does not track yaw while galloping.
4. **H15 lane fix.** Added 0.0085 rad/s to the heading-hold rate after 50 HIGH ticks, to cancel a 50 Hz gyro alias of the sprint yaw. On XC50 networks this cut nominal cmd-11 lateral offset at 100 m from 5.1 m to 1.6 m, and made medium-world drift worse (8.4 m to 11.1 m). The shipped WIN35 file does not carry that correction as a new network; hands-off drift on WIN35 remains large (section 6).
5. **CBF and WIN sweep.** Self-collision barrier variants (`CBF`, `CBF2`, `CBF3`, `CBF25`, `CBF_EXACT`, `WIN0`, `WIN31`, `WIN35`, `WIN38`) were scored on the same audit. `BT2_20_R6_CBF_WIN35_WTX` was the committed set. Its bench line is identical to `BT2_20_R6_CBF_WIN0_WTX` on the matched board.

KXB_R6 has the same networks without the WIN35 barrier tuning. BT2 without the barrier (`primary_BT2_20_R6_WTX`) matches KXB_R6 on that board: 219/258, 10 falls, 14 self-contact runs.

---

## 5. Testing methods

Evaluation of the submitted file used the organisers' MuJoCo engine with the P50 leg-motor model and a 33–35 rad/s wheel limit, plus Isaac Sim. HIL timing quoted for this architecture was measured on KXB_R6, which has the same networks and a different supervisor.

### 5.1 Matched MuJoCo audit

Path: `dark/logs/eval/mujoco_matched_audit/`. Plant: P50. Wheel limits 33, 34, and 35 rad/s. Worlds: nominal and medium hardware. Bench: 86 scenarios per repetition, three repetitions differing by spawn yaw.

| Suite | What it measures |
|---|---|
| bench × 3 | pass, fall, self-contact, and the fail reason of each official-style scenario |
| dash grid | 18 runs: 3 wheel limits × commands 4 / 7 / 11 m/s × nominal and medium worlds. 100 m time, 1 s peak speed, falls, self-contact, calf dwell, HIGH share |
| payload | 40 runs: 7, 10, 12 kg; CoM x, y in {−7, 0, +7} cm; z +10 / +14 cm; command 11 m/s |
| drift | 16 moving cells plus standstill creep, hands-off, over 100 m |
| derating | command 11 m/s for 60 s, then a 300 m probe, torque scale 1.00, 0.85, 0.70, 0.55 |

The bench categories include latency edges, 250 N pushes, compound payload/slope/delay, slopes, stops, yaw and spin, rough roll, a 90 s mission, start poses, and Monte-Carlo medium worlds.

### 5.2 Isaac Sim

Isaac Sim evaluator, profile `rpi4+nominal`, thermal and battery derating on, P50 actuator, deploy gains, 1 ms physics, policy every 20 steps. Dash is 100 m.

| Run family | Wheel limit | Ground |
|---|---|---|
| `win35_w35_dash_{dry,marble,wet}` | 35 rad/s (logged peaks 35.6–36.8 rad/s) | rigid contact |
| `bt2_cbf_win35_{amateur_pitch_dry, amateur_pitch_wet, indoor_marble}` | 45 rad/s allowed (logged peaks 40.6–44.3 rad/s) | compliant contact and sinkage on the pitch runs |

Self-contact is measured by an offline 50 Hz kinematic replay. The soft-ground folders do not record the policy hash. Development folders beside these runs cover KXB, BT2, CBF, and WIN38 variants.

### 5.3 Raspberry Pi 4 hardware-in-the-loop

`logs/eval/hil_pi4/HIL_stage1_KXB_R6.md`. Same networks and code as the submission, different supervisor settings. Threads = 1. A later farm plan in `diagrams/s2r_4h_plan.md` names `dark/submission/final.pt` as the policy to bring up; that plan is a test procedure, and this dossier does not treat it as a completed score of WIN35.

### 5.4 Other benches in the workspace

These harnesses exist around the policy and are the ones a later sim-to-real pass would use. Scores below are only those logged for this file or for the same-network KXB_R6 run.

| Harness | Role |
|---|---|
| `dark/scripts/eval_hs_dhav1w.sh` | organiser command sweep |
| `ops_kit/official_bench_package` | edges B1–B9, Monte-Carlo medium/harsh, hardware filter |
| envsuite v1.2.2 | frozen leaderboard suite, 40 rad/s wheel cap |
| `sim2real_bench/bench_std.py` and `gate_s2r.py` | Mac drive-world suites; delays there are MODEL |
| `isaac-policy-bench` | Isaac / MuJoCo realism profiles |
| `ops_kit/hil`, `rpi3` | Pi brain, laptop physics |

Envsuite membership used by the frozen leaderboard is listed in `diagrams/_ENV_SCENARIO_BENCH_ASSUMPTIONS.md`. That suite's wheel cap and 4.25 m/s sweep stop make its speeds incomparable with the P50 dash numbers.

### 5.5 Latency classes

Any latency figure is split as follows.

| Class | Reaches the robot | Item |
|---|---|---|
| REAL | yes, measured on the Pi | policy compute; Pi wake-up and I/O |
| MODEL | yes, assumed until calibrated on the robot | CAN write (default 2 ms), motor-controller cycle, wait for the next 5 ms motor frame, profile sensor age, fixed delay |
| RIG | this bench only | Ethernet hop and Mac scheduling, Mac physics stalls, SD-card logging, wall-clock mode, held or lost replies |

If a RIG part reached the simulated robot, the run understates the policy and must be rerun before judging it.

---

## 6. Results for `BT2_20_R6_CBF_WIN35_WTX`

### 6.1 Timing

About 1.2 ms per call at the median, 1.5–1.9 ms mean, on one x86 CPU thread. Isaac evaluator compute on the dry dash: p50 0.65 ms, p95 1.89 ms, p99 2.24 ms. That Isaac figure is host compute during simulation.

KXB_R6, same networks, Pi 4, threads = 1, `act_lag` and `obs_delay` held at 0 for the thread sweep:

| Board | p50 | p99 | Verdict |
|---|---:|---:|---|
| Pi 4B A | 7.1 ms | 8.3 ms | safe |
| Pi 4B B | 7.1 ms | 8.1 ms | safe |

```
predicted applied ≈ REAL 8.3 (Pi compute p99) + MODEL 4.5 (CAN 2.0 + motor frame 2.5) + RIG 0.0
```

Stage-1 smoke gate on KXB_R6, lane A, organiser profile, seed 0: **FAIL, 2/7**. Passed `std/hold_5` and `std/push_5`. Failed `std/dash100` and `std/dash100_steer` (self-collision and front-left thigh torque dwell), and `std/regear_7`, `std/hold_7`, `std/rough_6` (`bench_fail`).

```
applied mean 30.3 ms = REAL 10.3 (compute 9.6 + Pi I/O 0.7) + MODEL 20.0 + RIG 0.0
RIG Ethernet + Mac p99 typically 1.7–2.4 ms (one outlier 7.0 ms on push_5): measured, not applied.
Dropped ticks 0. Every slow tick attributed to Pi compute.
```

MODEL 20.0 ms = CAN write 2.0 + motor-frame wait / controller pipeline ≈ 18.0. These are assumptions until calibrated on the robot. RIG did not reach the simulated robot. Full stage 1 (70 runs) was not completed for KXB_R6.

### 6.2 Bench, 3 × 86

| Metric | WIN35 (`final.pt`) | KXB_R6 (same nets) |
|---|---|---|
| pass / falls / self-contact runs | 215/258, 15, 20 | 219/258, 10, 14 |
| per repetition, pass / falls / self-contact | 72/4/6, 72/5/6, 71/6/8 | 74/4/4, 73/4/3, 72/2/7 |

Fail reasons summed on the board: self-contact 20, roll 17, fell 15, knee low 10, hip splay 8, pitch 8, lane exit 3, wheel bounce 3, creep 3.

Scenarios that failed on every repetition:

| Scenario | Reason on the audit |
|---|---|
| `B1_cmd_delay_30ms` | lane exit about 2.55 m |
| `B2_push_RL_hip_250N_medium` | fall, roll about 65–69° |
| `B2_push_brake_RL_250N_medium` | fall, self-contact, roll 71.4° |
| `B3_down10_pl10_b4_d25` | hip splay |
| `B7_roll_rough_2ms` | wheel bounce |
| `B8_long_mission_90s` | standstill creep about 18–19 m |
| `MC_medium_dash_064` | self-contact |
| `MC_medium_dash_200` | self-contact, and a fall on repetition 2 |
| `MC_medium_dash_328` | knee low / hip splay, and a fall on repetition 1 |
| `MC_medium_dash_392` | fall |
| `MC_medium_mixed_367` | self-contact |

Categories with no falls and no self-contact, summed over 3 repetitions: latency (6), compound payload/slope/delay (9), slopes up to 25° (15), e-stop (3), yaw/spin at μ 0.4–1.2 (18), rough roll (3), 90 s mission (3), kicked/tilted starts and 6 cm uneven ground (9). The rough-roll and 90 s mission groups still fail the pass gate on wheel bounce and creep.

250 N pushes for 0.1 s, 12 runs, 6 falls:

| Push | Result |
|---|---|
| centre of mass | 3/3 passed |
| rear-right hip | 3/3 passed |
| rear-left hip | 3/3 fell |
| rear-left hip while braking | 3/3 fell, with self-contact |

Monte-Carlo medium-severity worlds, 180 runs: 9 falls, 17 runs with self-contact, 160 clean.

### 6.3 100 m dash grid

18 runs, no fall. Mean 28.27 / 22.54 / 18.53 s at command 4 / 7 / 11 m/s. Slowest command-11 run 21.18 s. Peak 1 s speed 7.52 m/s. Self-contact cells: 3, all command 7 m/s on the nominal world. HIGH share at command 11 is about 0.91–0.97. Command 4 and command 7 stay out of HIGH (`share_high = 0`).

| Wheel cap | Command | World | 100 m time (s) | Peak 1 s (m/s) | Self-contact steps | HIGH share |
|---:|---:|---|---:|---:|---:|---:|
| 33 | 4 | nominal | 26.78 | 4.04 | 0 | 0 |
| 33 | 4 | medium | 29.60 | 3.61 | 0 | 0 |
| 33 | 7 | nominal | 20.78 | 5.30 | 2 | 0 |
| 33 | 7 | medium | 23.86 | 4.55 | 0 | 0 |
| 33 | 11 | nominal | 16.46 | 7.32 | 0 | 0.965 |
| 33 | 11 | medium | 21.10 | 5.56 | 0 | 0.916 |
| 34 | 4 | nominal | 26.42 | 4.04 | 0 | 0 |
| 34 | 4 | medium | 30.54 | 3.60 | 0 | 0 |
| 34 | 7 | nominal | 21.02 | 5.41 | 3 | 0 |
| 34 | 7 | medium | 23.98 | 4.50 | 0 | 0 |
| 34 | 11 | nominal | 16.22 | 7.52 | 0 | 0.967 |
| 34 | 11 | medium | 21.18 | 5.72 | 0 | 0.913 |
| 35 | 4 | nominal | 26.90 | 3.99 | 0 | 0 |
| 35 | 4 | medium | 29.40 | 3.60 | 0 | 0 |
| 35 | 7 | nominal | 21.44 | 5.27 | 3 | 0 |
| 35 | 7 | medium | 24.16 | 4.53 | 0 | 0 |
| 35 | 11 | nominal | 16.22 | 7.49 | 0 | 0.969 |
| 35 | 11 | medium | 20.00 | 5.89 | 0 | 0.960 |

KXB_R6 on the same grid: 0 falls, 2 self-contact cells, mean times 28.48 / 22.39 / 18.34 s, peak 7.37 m/s.

### 6.4 Payload

40 runs, 7 / 10 / 12 kg, shifted centre of mass, command 11 m/s. No fall, no self-contact. HIGH share stays 0. MID share is at least 0.968, so the payload gate keeps the loaded robot on MID. Peak speed on these runs is 3.67–4.94 m/s. Mean distance at the end of the payload runs is 114.2 m.

### 6.5 Hands-off drift

16 moving cells, no fall. Mean absolute lateral offset at 100 m: 11.88 m. Maximum: 30.23 m. Mean absolute yaw at 100 m: 11.9°. Self-contact steps on this suite: 3.

| Cell | Lateral offset at 100 m | Yaw at 100 m | Time to 100 m |
|---|---:|---:|---:|
| w33, 2 m/s, nominal | −14.60 m | −9.1° | 51.40 s |
| w33, 2 m/s, medium | +28.38 m | +27.5° | 53.18 s |
| w33, 4 m/s, nominal | −3.36 m | −0.7° | 26.34 s |
| w33, 4 m/s, medium | −25.94 m | −28.5° | 30.44 s |
| w33, 7 m/s, nominal | +7.12 m | +7.3° | 20.70 s |
| w33, 7 m/s, medium | −14.49 m | −12.9° | 24.08 s |
| w33, 11 m/s, nominal | −0.27 m | −1.3° | 16.14 s |
| w33, 11 m/s, medium | −1.93 m | −4.1° | 20.70 s |
| w35, 2 m/s, nominal | +9.01 m | +13.8° | 51.14 s |
| w35, 2 m/s, medium | +30.23 m | +31.1° | 53.80 s |
| w35, 4 m/s, nominal | +11.33 m | +8.4° | 26.56 s |
| w35, 4 m/s, medium | −6.26 m | −7.3° | 29.22 s |
| w35, 7 m/s, nominal | −0.53 m | −0.5° | 20.68 s |
| w35, 7 m/s, medium | +22.01 m | +29.4° | 24.72 s |
| w35, 11 m/s, nominal | +9.30 m | +7.9° | 16.00 s |
| w35, 11 m/s, medium | +5.33 m | +0.8° | 20.68 s |

Standstill creep over the drift probe is 0.24–0.29 m, with yaw drift under 0.1°.

### 6.6 Torque derating

Command 11 m/s, 60 s, then a 300 m probe.

| Wheel | Torque scale | Distance in 60 s | Time to 300 m | Fall | Self-contact |
|---|---:|---:|---:|---|---|
| 33 | 1.00 | 415.1 m | 43.66 s | no | 0 |
| 33 | 0.85 | 381.0 m | 47.54 s | no | 0 |
| 33 | 0.70 | 315.4 m | 57.10 s | no | 0 |
| 33 | 0.55 | 142.3 m | — | yes, at 34.38 s | 1 |
| 35 | 1.00 | 399.6 m | 44.64 s | no | 0 |
| 35 | 0.85 | 381.1 m | 47.10 s | no | 0 |
| 35 | 0.70 | 315.1 m | 57.20 s | no | 0 |
| 35 | 0.55 | 253.9 m | — | no | 0 |

The fall at 55 % torque on the 33 rad/s wheel is the derating weakness named in the submission README.

### 6.7 Isaac Sim dashes

| Run | 100 m time | Peak vx | Falls | Self-contact | Max lateral deviation | CoT |
|---|---:|---:|---:|---|---:|---:|
| dry, 35 rad/s, rigid | 18.64 s | 6.45 m/s | 0 | 0 | 3.11 m | 0.515 |
| marble, 35 rad/s, rigid | 18.96 s | 6.44 m/s | 0 | 0 | 3.29 m | 0.504 |
| wet, 35 rad/s, rigid | 18.90 s | 6.37 m/s | 0 | 0 | 5.38 m | 0.524 |
| amateur pitch, dry, soft ground | 19.22 s | 6.79 m/s | 0 | 1 step, −46.7 mm, trunk front-left and FL thigh | 5.70 m | 0.533 |
| amateur pitch, wet, soft ground | 19.54 s | 6.53 m/s | 0 | 0 | 5.40 m | 0.540 |
| indoor marble, soft-ground set | 20.16 s | 6.35 m/s | 0 | 2 steps, −16.4 mm, FL and RL wheels | 6.60 m | 0.527 |

Dry-run means: 4.85 m/s over the course, peak tilt 14.1°, torque saturation fraction 0.175, mean wheel friction 0.56. All three rigid-ground dashes finished the course and crossed the 1.22 m lane (`lane_violation: true`). Lateral deviation of 3–6.6 m over 100 m means the driver has to steer. Mean speed on the dry dash is below the 6.19 m/s figure on the 6 Dec leaderboard line for team 5709 (commit `07f8a6f`, 3 falls, 3 self-contacts). Those two numbers come from different evaluations.

On the dry rigid-ground replay, the closest non-adjacent pair was front-right wheel to rear-right wheel, 12.0 mm, with no overlap. Rear calves touch the straight-leg stop: rear-right calf within 1° of the limit for 9.0 % of steps.

### 6.8 Leaderboard lines that are not this checkpoint

| Line | What it is |
|---|---|
| Team 5709, commit `07f8a6f`, 6 Dec 2026 | 3 falls, 3 self-contacts, max vx 6.19 m/s |
| envsuite v1.2.2, `dark-final` / `xterra_1044`, 7 Nov 2026 | gate pass, score 72.3, robust speed 1.952, MRS 3.50, nominal top speed 3.176 m/s, raw average 2.027 m/s. Earlier dark-final export, 40 rad/s wheel cap. Do not mix with the P50 dash. |
| `policies/xterra_dhavhy_submission/final.pt` | different file, sha256 `60ea8121…`. An rpi45 HIL run of that file was interrupted by a dead link and is not a score of `dark/submission/final.pt`. |

### 6.9 Known weaknesses

- 250 N pushes at the rear-left hip during gallop, and the same push while braking: 6 of 6 fell.
- Hands-off sideways drift, mean 11.9 m over 100 m, worst 30.23 m.
- Brief self-contact in some randomised worlds, and on the command-7 nominal dashes.
- A fall in the derating probe at 55 % torque on the 33 rad/s wheel.
- Rear calves sit on the straight-leg stop during sprint.
- Isaac dashes leave the lane by 3–6.6 m.

---

## 7. Earlier families that fed this policy

The submitted graph is the four-expert supervisor. The same repository also holds the families that were trained or exported while searching for it. They are context for how the submission was reached. Their scores are not scores of `final.pt`.

| Family | Shape | Note |
|---|---|---|
| Hybrid gait | 3 networks, 360 → 16 | fast MLP + CPG, lateral CNN, stair MLP |
| Superspeed | 4 networks | sprint above 7.5 m/s; notes record 9.09 m/s and 100 m in 13.5–13.6 s on that line |
| sf28 full stack | stair router plus roll / mid / sprint | handwritten gates, mirror-averaged roll and mid |
| Gear composite | 5 networks | launch pulse, slope hold, payload cap |
| Combined v2 | 600 → 16 | base branch plus trot branch |
| Aux-PPO | 600 → 16 | convolutional estimator, privileged critic |
| Sprint router | 600 → 16 | sprint net plus low-speed Aux-PPO |
| Distill student | 600 → 16 | DAgger student of the sprint router |
| Single network | 600 → 16 MLP | about 0.13 ms on one x86 thread |
| Single network R7d | same MLP plus a gravity-window guard | about 0.165 ms on x86 |
| V5_MID100_WTX | earlier four-expert release | ROLL/CLIMB source of the submission; sealed 100 m 16/16, median 18.45 s |
| V4_B1_FIX_EXACT_FAST | incumbent before V5 | official-bench peak 7.77 m/s in the curated speed table |

Candidate exports around the submission, all the same four-expert graph:

`primary_V5_MID100_WTX`, `primary_TERM_SC_50_WTX`, `primary_XC50_R6_WTX`, `primary_KXB_R6_WTX`, `primary_KEXT5_M200_H5_100_WTX`, `primary_BT2_20_R6_WTX`, `primary_BT2_20_R6_CBF_WTX`, `candidate_H13_*`, `candidate_H14_R9_DRIFTFIX_WTX`, `candidate_H15_R10_LANEFIX_WTX`, and the BT2 / BT4 / BT5 / BT6 WIN, S2R, CLEAN, HYB, and CBF variants.

---

## 8. Reproduce and run

```bash
pip install torch numpy pyyaml
python runners/run_policy.py --policy final.pt --ticks 500
bash runners/reproduce_final.sh
```

`runners/export_neon_v5.py` assembles the module from the expert checkpoints and `runners/build_neon_v5_sup.py`, using `configs/supervisor_settings.txt`. `runners/verify_rebuild.py` checks weights, supervisor settings, and actions.

Expected rebuild tail:

```
state dict: 162 tensors, same keys: True, differing tensors: []
settings: 270 compared, differing: []
seed 0: max |action diff| over 2000 ticks = 0.0
seed 1: max |action diff| over 2000 ticks = 0.0
EQUIVALENT
```

Report: `dark/report/5709_technical_report.pdf`. The showcase video `dark/media/policy_movie.mp4` films `checkpoints/candidates/primary_BT2_20_R6_WTX`, the same four experts without the self-collision barrier.

---

## 9. Sources

| Source | Used for |
|---|---|
| `dark/submission/MODEL_CARD.md` | identity, measured summary, hashes |
| `dark/submission/deploy.yaml` | contract, gains, supervisor state |
| `dark/submission/agent.yaml` | HIGH PPO config |
| `dark/README_SUBMISSION.md` | training chain, audit tables, Isaac table, torque notes |
| `dark/README.md` | leaderboard, robot envelope, observation contract |
| `dark/configs/lineage.json` | warm-start chain |
| `dark/configs/supervisor_settings.txt` | WIN35 and H13 overrides |
| `dark/configs/runs/*/sf_args.json`, `rt10_args.json`, `params/` | stage hyperparameters, terrain, commands |
| `dark/train/launch_ultra_mid.sh`, `launch_ultra_high.sh` | ultra randomisation recipe |
| `dark/train/mid_ws/training_envs/s2r_mix.py` | four-profile S2R ranges |
| `dark/train/mid_ws/training_envs/actuator_p50.py` | P50 curve |
| `dark/train/high_ws/training_envs/tcn_graft.py` | HIGH encoder |
| `dark/checkpoints/candidates/*/README.md` | H13–H15 selection evidence |
| `dark/checkpoints/CLEANED_HASHES.md` | evaluated hash versus committed hash |
| `dark/logs/eval/mujoco_matched_audit/` | bench, dash, payload, drift, derating |
| `dark/logs/eval/isaac_sim/` | dash summaries and self-contact replay |
| `dark/logs/eval/hil_pi4/HIL_stage1_KXB_R6.md` | Pi timing of the same networks |
| `dark/logs/eval/reports/` | earlier-stage fall notes |
| `diagrams/dark_submission_gait_policy.txt` | gait edges and tick order |
| `diagrams/dark_policy_architectures.txt` | family comparison |
| `diagrams/hardware_physical_limits.md` | joint, torque, and readiness ranges |
| `diagrams/_ENV_SCENARIO_BENCH_ASSUMPTIONS.md` | bench membership and score-mixing rule |
| `diagrams/policy_speeds_by_bench.md` | envsuite versus P50 speed columns |
| `ops_kit/official_bench_package/scenarios.py` | MEDIUM and HARSH ranges |
| `benchmarks/LEADERBOARD.csv` | envsuite `xterra_1044` row |

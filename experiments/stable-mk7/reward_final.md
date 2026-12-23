# Reward-function history: MK6 / MK7 → MK8 → MK9 → merged_v3

This file records every reward change from the MK6 / MK7 sprint stack to the final merged policy: why each change was
made, what it gave, where it failed, and how the failure was corrected. The numbers come from our evaluations (CPU
MuJoCo evaluator, the deployability gate, the organisers' evaluator) and the training logs.

**Notation:**
* **Weights** multiply a per-step term and then × 0.02 s.
* **Gate** = our 314-check deployability test built from the organisers' review criteria.
* **Release gate** = the same checks in 5 hardware corners (nominal; weak legs + 40 ms; 60 ms delay; fast motors; derated).

---

## 0. Timeline in one table

| version | main reward idea | best result | what failed | correction |
|---|---|---|---|---|
| **MK6 / job 1103** (hybrid CPG stride + wheels, gait blend α) | speed-first sprint: `speed` +6, heavy anti-yaw (`yaw_rate_zero` −10, `heading_drift` −16, `lateral_drift` −8), `wheel_target_diff` −2 | ~5.9 m/s full stick | no turning (0.08 of 0.5 rad/s); 4 m/s command gave 5.8 m/s; torque runs 0.16–0.24 s; self-contact; stairs | v2: turning terms up, drift penalties down, hip-mirror only when straight, `sat_run` and clearance stronger |
| **MK7** (same stack, Track B plan M1–M8) | gate `wheel_target_diff` and drift by context, `brake_pitch` −10, bounded `sat_run`, PS payload / pushes | 3.73 / 4.26 m/s at 4 / 5 m/s commands | the organisers' review criteria: legs > 80 % torque 93 % of the time, joint acc ~220 rad/s², crouch 0.30–0.35 m, knees 1.5–3 cm off the ground, hips 0.45 rad, push falls | **new goal: pass the gate first** → MK8 |
| **MK8** (rolling + stepping base, rewritten reward) | gate items as rewards: pose / hip, `stand_motion`, clearance margins, `lateral_slide`, derated torque barrier, stepping reference | 283 / 314 gate (Kaggle) | wheel exploration blew up (std 0.2 → 4.0): a checkpoint reversed at 1.2 m/s for a 3 m/s command; stance not recovered after pushes; sidewalk / turn 40–80 % | MK9: wheel std cap, recovery stepping, `progress` reward |
| **MK9 base** (adapt2 → adapt8) | `progress`, gate-matched height target, `rear_behind`, `hip_abd` | **300 / 314** (adapt7), then payload posture fixed (adapt8: 299) | adapt2 forward-driving collapse; adapt5 posture ×10 hurt push recovery; adapt8 it200+ lost speed; adapt9 / 9b broke speed tracking | progress term; matched height target; reject over-weighted stages; pick the earliest good checkpoint |
| **MK9 sprint** (gallop) | `progress`, `sprint_speed`, `ref_prior` + hardware terms (`short_stance`, `landing`, `vert_accel`, `hip_excess`) + rolling starts, stall termination, anchor | 50 / 50 engagements at 0–30 ms, 0 falls; 5.0 / 4.7 / 4.5 m/s at 0 / 20 / 30 ms | RL from rolling never found a gallop; hardening to 40 ms collapsed it; stance penalty too strong froze it; the sprint "froze" at the hand-over | distillation first; curriculum; rolling-start resets; stall termination; anchor loss |
| **merged v1–v3** | no new rewards: router logic | 0 / 243 in-spec falls, gate 299 / 314 | gallop ignored the speed command; fell with payload; drifted sideways | router: speed tracking, payload block, lead control + heading hold |
| **after v3** (smoothness, straightness, real motor curve) | `sprint_jerk`, `sprint_lat`, `sprint_head`, `sprint_xtrack`, `sprint_over`, `settle`, action filter, motor-range training | none better than v3 overall | smoothness / straightness pressure collapsed the gallop to rolling or added falls | kept v3; logged as "do not repeat" |

---

## 1. Starting point: MK6 and MK7 (sprint stack)

### 1.1 Reward set (job 1106 / MK6 / MK7 share it; MK6 adds `vertical_bounce` −0.5 and `soft_landing` −1)

| term | weight | intent |
|---|---|---|
| `track_vx` | +2.5 | track the scheduled speed reference |
| `speed` | **+6.0** | linear pay for real forward speed in dash episodes |
| `track_vy`, `track_wz` | +1.0, +1.0 | sideways / yaw tracking |
| `yaw_rate_zero` | **−10** | no yaw on straight commands |
| `heading_drift`, `lateral_drift` | **−16, −8** | hold the line |
| `wheel_target_diff` | −2 | equal wheel targets (straight driving) |
| `orientation`, `base_height`, `lin_vel_z`, `ang_vel_xy` | −5, **+0.5**, −2, −0.05 | posture (height was a small *bonus*, not a penalty) |
| `stand_still` | −1 | no motion at zero command |
| `action_rate`, `action_smooth` | −0.01, −0.005 | smoothness |
| `leg_torques`, `energy` | −2e-5, −1e-4 | effort |
| `torque_sat`, `sat_run` | −2, −0.05 | torque barrier above a fixed share of the peak; runs > 80 % torque |
| `stance_slip`, `touchdown`, `stride_gear`, `contact_sched` | −0.05, −0.5, +0.5, +1 | stride gait shaping |
| `abad_mirror` | −2 | hips mirrored left/right (anti-yaw) |
| `cross_leg_clearance`, `joint_limits` | −5, −10 | same-side wheel distance, limits |

### 1.2 What we measured, and why

| failure (measured) | root cause in the reward |
|---|---|
| **No turning:** 0.08 rad/s at 3 and 6 m/s and 0.00 standing, for a 0.5 command (job 1103) | turning was punished harder than rewarded: `yaw_rate_zero` −10, `heading_drift` −16 and an always-on `abad_mirror` against `track_wz` +1. The anchor and the low-speed distillation also copied non-turning networks |
| **The penalties ran the optimisation:** a reward audit of the 1106 policy found `wheel_target_diff` 51 % and `yaw_rate_zero` 24 % of the whole weighted reward magnitude, with `speed` + `track_vx` only ~2.5 % | two static penalties dominated; every small wheel difference or yaw oscillation while accelerating was punished |
| **No speed tracking:** 4 m/s commanded gave 5.8 m/s, 5 gave 5.9 | the stride's legs alone move the body at ~4.4 m/s once the gait is fully blended. That's a gait problem, not one reward term |
| **Torque runs:** 0.16–0.24 s above 80 % (rule 0.1 s) | `sat_run` too weak (−0.05) |
| **Self-contact** in some runs | `cross_leg_clearance` −5 too weak |
| **Stairs and obstacles at 6 m/s:** falls | never trained at speed |

### 1.3 Corrections (v2 / MK7)

* **v2 (job 1103 → 1105 / 1106):**
  * `track_wz` 4 with a sharper kernel; `track_vy` 2 ("turn, don't skid");
  * drift penalties lowered to −4 / −6 / −2.5;
  * `abad_mirror` only when going straight;
  * anchor and distillation only on straight commands;
  * stride yaw gain 2 → 8;
  * `sat_run` −0.1; `cross_leg_clearance` −10;
  * new `transition_smooth` (action change and pitch rate while blending);
  * a critic warm-up after reward changes.
  * Result: open-loop turn at 6.5 m/s went 0.09 → 0.14 rad/s (better, still weak).
  * A wider blend to fix overspeed cut top speed to 3.2–4.1 m/s and was reverted (v2b).
* **MK7 (Track B plan):**
  * M1: `wheel_target_diff` × (1 − α)(1 − braking), so no penalty while striding or braking;
  * M2: drift penalties only when commanded or moving forward;
  * M3: `brake_pitch` −10, with stops mostly ramped;
  * M4: `sat_run` with a free zone of 3 steps and a cap of 6;
  * M5: distillation off;
  * M6: self-anchor 0.5 → 0.2, and terrain dashes capped at 6.2 m/s;
  * M7: problem-statement payload, pushes and CoM in stage 2.
  * Result on the PS-style dash: **3.73 / 4.26 m/s for 4 / 5 m/s commands**, about 5.6 m/s mean over 100 m in the screen.

### 1.4 Why we stopped improving MK7: the organisers' review

The review redefined success: first a **deployability gate**, then speed and COT. Its criteria were:
* body near stance height, hip side joint near 0, wheels under or in front of the body;
* no self-collision with a safe gap;
* smooth joints and no violent starts;
* tracking of vx / vy / yaw, including yaw at high friction;
* no drift at zero command;
* pushes at any time;
* motors derated (never rely on peak torque); no stairs.

Measured against it:

| criterion | MK7 s2 | safe_ffb_r0 (rolling baseline) |
|---|---|---|
| leg torque | > 80 % of peak **93 % of the time** at ≥ 4 m/s | fine |
| smoothness | joint acceleration RMS ~**220 rad/s²** (rolling: 1–2) | smooth (COT 0.42) |
| power / COT | 1.2–1.3 kW, COT 1.0–1.3 | 0.42 |
| stance height | crouched to 0.30–0.35 m (stand 0.44) | same crouch |
| knees | 1.5–3 cm off the ground at 4–5 m/s | ≥ 14 cm |
| hips | splay to 0.45 rad; at 2 m/s + 0.5 rad/s turn, 0.20 m height and 0.8 rad abduction | 0.12–0.19 rad |
| wheel placement | – | rear wheels 0.29–0.34 m behind the hips |
| turning / sideways | – | 0.06 of 0.5 rad/s while moving; no vy |
| pushes | one 250 N CoM push survived but the stance stayed 9–11 cm narrower and the **2nd push toppled it**; **any 250 N hip push toppled every policy** | same |

The push failures came from training too: pushes only at the CoM (no torque), 5–10 s apart, and `stand_still` at about
3 % of the standing reward.

**Decision:** a new base policy (MK8) whose reward encodes the gate, and a separate fast policy later.

---

## 2. MK8: the reward rewritten around the gate

### 2.1 What changed against MK7 (criterion → term)

| organiser criterion | MK7 behaviour | MK8 term |
|---|---|---|
| stance height | crouch 0.30–0.37 m | `base_height` −1 as a **penalty** (was a +0.5 bonus): Huber beyond ±3 cm of a target 0.44 m standing → 0.38 m at 3 m/s |
| hip ≈ 0, wheels under hips | hips 0.12–0.19 rad, rear wheels 0.13–0.34 m behind | `pose` −1.5 to the stance pose, **hip weighted ×3**, ×4 when standing, relaxed only while stepping |
| no drift at zero command | creep | `stand_motion` −1 = (vx² + vy² + 0.1 wz²) / 0.01 while standing (0.09 m/s of creep costs 0.8 / s) |
| safe gaps | knees 1–3 cm, left-right wheels down to 0.11 m after pushes | `knee_clearance` (≥ 8 cm), `same_side_clearance` (≥ 0.26 m), `left_right_clearance` (≥ 0.24 m): all −10 squared barriers. MJX has no self-contact, so these are the only protection |
| derated motors | legs above 80 % torque 93 % of the time | `torque_sat` −5 from **60 % of the torque available at the current speed and derating**; `sat_run` −0.1; leg strength 0.6–1.0 in training |
| smooth, no violent starts | 50 % of commands arrive as steps | `action_rate_legs` −0.02, `action_smooth` (2nd difference) −0.01, `joint_acc` −1e-5 |
| sliding instead of walking = fail | – | `lateral_slide` −4: grounded wheels must not slide sideways (vy must come from steps) |
| yaw / vy / turn in place | none of the policies did it | `track_vx` 3 / `track_vy` 1.5 / `track_wz` 2 (Gaussian + linear), 7 command modes, friction to 1.2 |
| straight driving | `yaw_rate_zero` −10, `heading_drift` −16, `lateral_drift` −8, `abad_mirror` −2 dominated | **removed** `yaw_rate_zero` and `abad_mirror`; `heading_drift` −3 and `lateral_drift` −1, only for forward, straight commands. Left/right symmetry now comes from the **mirror-averaged policy** (exact, not a penalty) |
| stepping | – | `swing_clearance` +0.5, `contact_sched` +1, tied to a scripted stepping reference |
| COT | – | `energy` 10× MK7 (−1e-3) |
| pushes | CoM only, far apart | not a reward: pushes at CoM / hip / trunk with torque r × F, bursts 1–3 s apart, 8–32 N·s, some from above; `pose` returns 0.3 s after each push |

**Removed sprint-only terms:** `speed`, `stride_gear`, `touchdown`, `transition_smooth`, `vertical_bounce`, `soft_landing`.

**Not rewards, but required (RL alone made no progress in 300-iteration tests):**
* **Stepping reference** for sidewalk and turn in place. Lifting a leg costs posture with no reward until the robot moves.
* **Yaw wheel law** while moving. Skid-steer needs 1.3–3.8 action units of wheel difference before tyre scrub breaks
  loose, so exploration gets no gradient.
* The uncapped yaw law rolled the robot 28–70° in sharp turns; it was capped at 0.5 action units.

### 2.2 Failures found in MK8 confirmation runs, and the fixes

| measured | cause | fix |
|---|---|---|
| robots **crept at 0.24–0.39 m/s at zero command** | `wheel_target_diff` penalised the *exploration noise* on the wheels (−6 / s with the actor frozen vs −0.35 deterministic); the policy escaped by saturating the brake limiter so all targets clipped equal | **`wheel_target_diff` removed**; straight driving left to `heading_drift` / `track_wz` |
| 1 / 2 / 3 m/s commands → 0.84 / 1.43 / 1.94 m/s | with `track_vx` 2.0 and a 0.42 m height target at 3 m/s, the policy traded 0.99 / s of tracking for 2.42 / s of height + pose | `track_vx` 2 → **3**; height target relaxed to 0.38 m at 3 m/s; thigh / calf pose weight relaxes ≤ 50 % with speed (hip stays fully weighted). Cruise balance: tracking 3.9 / s vs posture 1.7 / s (was 2.6 vs 3.2) |
| crept 0.08 m/s when told to stand | zero velocity held too weakly | **`stand_motion` added** |
| height term was 59–70 % of the total reward when cruising / turning | pure square | Huber height penalty |
| sliding still paid at −1 (+1.95 tracking vs −0.36 at 0.3 m/s) | too weak | `lateral_slide` **−4** |

### 2.3 MK8 result (Kaggle, two seeds) and what it exposed

* **Gate:** best **283 / 314** (seed 1, stage 2 it 600). The final checkpoints were worse (269–280).
* **Wheel exploration std grew 0.2 → 4.0** (its cap) in both seeds. The wheel limiter clips targets, so noise was nearly
  free and the deterministic wheel policy degraded: one checkpoint stood still for a 2 m/s step and reversed at 1.2 m/s
  for 3 m/s.
* **Remaining failures in every seed:**
  * stance not recovered after standing pushes;
  * sidewalk and turn in place at 40–80 % of the command;
  * height while turning at speed;
  * 10 kg hip splay.
* **Release gate** of the best checkpoint: blocked in all corners, almost all of it stance recovery after pushes.

---

## 3. MK9 base: adaptation stages (warm start from MK8, one change at a time)

General MK9 changes (not reward weights):
* hardware randomisation: motor speed and curve shape, faster wheel, 5 ms delay steps, a hardware descriptor input;
* **wheel exploration std capped at 0.5** (fixes the MK8 blow-up);
* **recovery stepping:** a standing robot with splayed legs steps back to its stance;
* deploy-time command slew and governor.

| stage | reward change | result | verdict |
|---|---|---|---|
| adapt2 | (MK8 weights + MK9 randomisation) | gate 281 at it 400, but **forward driving collapsed**: 2 m/s step → 0.0, 3 m/s → −1.17; after pushes, crouched at 0.421 m | **cause:** `track_vx` uses a reference clipped to ±1 m/s of the current speed, so far below the command it pays the same at 1.2 and 2.8 m/s and gives no gradient to accelerate. Once MK8's wheel-noise problem scrambled driving, nothing pulled it back |
| adapt3 | **`progress` +2** = clip(vx, −1, cmd)/cmd for forward commands ≥ 1 (gradient at any speed); thigh/knee pose weight 2; `base_height` −2 | it 100: vx_2 0.0 → 1.88; joint error after pushes 0.19–0.26 → 0.085–0.137; it 200: 276 (harder launches → 4 "violent start" peaks) | progress term kept |
| adapt4 | **height target matched to the gate** (`HEIGHT_DROP` 0.06 → 0.03, deadband 0.03 → 0.02); **`rear_behind`** penalty beyond 0.10 m; stronger stepping reference (turn 2.8, sideways 1.4) | robot no longer at 0.385–0.39 m (the gate wanted 0.427 ± 0.03, training had accepted 0.37–0.43): v1 = 294 / 314, **0 falls in all 130 release-gate runs** | MK9 base v1 |
| adapt5 | standing posture ×10 | 288 → 285; push recovery *worse* (stance width) | stopped: over-weighting posture fights recovery stepping |
| adapt6 | more cruise commands, `progress` 3 | tracks up to 2.6 m/s, gate 293; release gate no falls | v1-fast |
| adapt7 | half the cruise commands at 2.2–3.0 m/s, `progress` 3, `base_height` −2, `rear_behind` −2 | it 500: **gate 300 / 314** (best ever), 2.0…3.0 → 2.01…2.80 m/s, no stop region; release gate 13 / 7 / 6 / 7 / 8, 0 falls | MK9 base v2. Later checkpoints drifted past the best (297 → 285 by it 1000), so we **pick by gate, not by last iteration** |
| adapt8 | **`hip_abd` −30** beyond 0.08 rad (outside stepping), payload 0–12 kg, `base_height` −3 | it 100: rear-hip splay with 10 kg 0.234 → about half; release gate better in every corner (15 / 6 / 4 / 5 / 6, 0 falls), worst-corner speed 2.0 → 3.0; it 200 / 300 lost speed (vx_3 → 1.5) | **it 100 = base of merged_v3** |
| adapt9 | `settle` (stance reset 1–2 s after a push, joint error beyond 0.05 rad), earlier recovery steps, stepping gains | it 100: 300 / 314, sidewalk / turn and the rear-hip push fixed, but **the 3 m/s command only reached 1.1 m/s** | rejected |
| adapt9b | more high-speed cruise episodes, `progress` 4 | 298 / 295 / 298, always with new speed-tracking failures | rejected |

**Lessons:**
* A tracking kernel that is flat far from the command needs a **linear progress term**.
* The gate's targets and the training targets must be **numerically identical**.
* Strong posture weights fight push recovery and speed.
* Every stage must be judged by gate and release gate, with the earliest good checkpoint kept.

---

## 4. MK9 sprint (gallop)

### 4.1 RL from the base failed: four probes

| probe | reward / setting | result | cause → fix |
|---|---|---|---|
| 1 | sprint 3–5.5 m/s, thigh / knee damping 0.5 / 0.3 | falls 0.997 at it 50, then **stood still** | damping change from the warm start, too hard; → official damping, ramped commands, flat, no pushes |
| 2 | tracking only | stable but **slowed 1.6 → 1.15 m/s** for a 4.1 command | same flat-kernel flaw as adapt2 → **`progress` +4** and `sprint_speed` from 2–3 m/s |
| 3 | `progress` | 1.5 → **2.9 m/s (rolling ceiling), no flight**; imitation 0.52 → 0.42 | rolling is a strong local optimum; a rolling pose scores ~0.5 on the phase-free prior → reference-state starts, sharper prior, prior weight 3 |
| 4 | 50 % starts inside the recorded gallop | robots fell from the gallop, then **braked into rolling** (2–2.6 m/s) | 400 RL iterations from a rolling policy cannot hold a gallop → **distillation first** |

### 4.2 Distillation (DAgger from the teammate's superspeed gallop)

* **v1 / v2:** the student alone drifted to 2.4–3.0 m/s.
* **Diagnosis:** the network was **mirror-averaged**. At a symmetric state an equivariant policy can only output
  symmetric actions, so it cannot *start* an asymmetric rotary gallop. → mirror averaging off for the sprint network.
* **v3:** the student alone matches the teacher at 3.65 / 4.91 / 5.34 m/s for 4 / 5 / 6 m/s commands. It also inherits
  the teacher's hardware failures:
  * stance 30–46 ms;
  * legs torque-limited 84–93 %;
  * hip 0.20–0.24 rad;
  * 20 ms delay → 0.3 m/s; 40 ms delay → falls;
  * derated → 1.6 m/s.

### 4.3 Hardening: rewards added for hardware, and the failures

| step | reward / setting | result | correction |
|---|---|---|---|
| stage 2 probe | full MK9 randomisation at once | falls 30–58 %, 2.8 m/s | curriculum 2a → 2b → 2c |
| 2a | delay ≤ 20 ms + sub-step, legs 85–100 %; **`short_stance`, `landing`, `vert_accel`, `hip_excess`**, `torque_sat` −2 | 20 ms delay 4.73 m/s (distilled −0.87), 3 cm bumps 4.39; legs torque-limited 57–86 % (was 84–98 %) | kept (s2a). The 50 Hz stance count was exploited by micro-bounces (true stance 7–13 ms) → **`short_stance` counted per 5 ms physics sub-step** (60 ms minimum) |
| 2b | delay ≤ 40 ms | **gallop gone**: 1.6–2.2 m/s, flight ~0.03 | 40 ms + weak legs pushed it into rolling, the safest local optimum → target lowered to 30 ms |
| s2r | per-sub-step stance penalty **−0.4** | it 200 gallops 4.55 / 4.88, then **froze** (0.7–0.9 m/s) at it 400 | the penalty outweighed progress for a 35–45 ms-stance gallop → −0.05, **still froze**: the freeze had another cause |
| **h1** | **rolling-start resets** (40 % of episodes start at 2.5–3.5 m/s in the normal stance, the router hand-over), **stall termination** (vx < 2.2 m/s with a ≥ 3.5 command for 2 s ends the episode), **anchor loss** to the frozen s2a | it 400: engages 8 / 9 at 0 ms, 6 / 9 at 20 ms | **the freeze came from never training on the hand-over, with freezing as a safe attractor** |
| **h2** | delay 20–35 ms emphasised, commands 4–6 m/s | **it 300: 50 / 50 engagements at 0–30 ms, 0 falls**; 5.0 / 4.1–4.6 / 4.4–4.5 m/s at 0 / 10–20 / 30 ms; derated 18 / 18, μ 0.6 18 / 18 | **sprint of merged_v3** |
| h3 | `sprint_speed` 1.2, 15 % bump tiles | slightly faster, but **4 falls on 3 cm bumps** | rejected |

### 4.4 Sprint reward terms after the merge (all tried, none adopted)

| stage | term | result |
|---|---|---|
| h4 | damping shim inside training | no gain, worse heading |
| h5 | `sprint_over` (overspeed) + 3.5–6 m/s tracking | no gain over router-side speed tracking |
| h6 | `sprint_lat` (non-saturating sideways + yaw error) | crab unchanged (inherited gait) |
| smooth_gallop A / B (Kaggle, ~5,500 it) | `sprint_jerk`, `action_rate` / `action_smooth` ×10–20, `landing` ×4–8, `vert_accel`, `sprint_lat`, `sprint_head`, `sprint_xtrack`; imitation fading 1.0 → 0.3 / 0.1; **ramped only while speed ≥ 97 %** | both **collapsed to rolling** (A by it 1750, B by it 3500). B it 2250 was the best checkpoint: drift halved (5.2 vs 10.5 m per 50 m), legs ~33 % calmer by action rate. In the router it fell 6× on bumps and 2× in payload hand-backs, so it was not adopted |
| action filter F 0.35–0.7 (local) | not a reward: low-pass on leg actions | calmer legs but −0.3 to −1.3 m/s, and 4 new bump falls in the router |
| P1 (motor-range training on the measured leg curve) | rewards unchanged | +0.2–0.3 m/s at real latency, real-curve bump falls 4 → 1, but **heading drift at 30 ms** (15–18 m per 55 m) and slower on the organisers' uneven sprint |
| P2 | P1 + ~40 % of smooth_gallop B's pressure | smooth (leg acc 104) but 3.8–4.0 m/s and falls on the pessimistic motor |

**Lesson:** with this inherited gallop, any reward pressure on smoothness or straightness strong enough to matter
reaches the rolling attractor, which pays smoothness and straightness with no risk. The speed guard slows the collapse
but cannot prevent it. Drift and speed tracking were fixed in the **router** instead.

---

## 5. Merged policy: problems fixed outside the reward

| problem | why not a reward | router fix | result |
|---|---|---|---|
| sprint froze when commanded 4 m/s | 4 m/s is an unstable half-gallop | command the sprint at its trained 3.5–6 m/s (TRACK) | tracks 3.5–4.5 at 0–20 ms |
| hand-back falls | the base took over at 4 m/s; the base's slew had already ramped to the stop | sprint brakes itself to ≤ 2.8 m/s first; base shown the measured speed while the sprint drives | hand-back falls → 0 |
| sprint fails with official damping (5 / 9) | retraining with the shim (h4) gave nothing | damping shim (target += Δkd·dq / kp) | 8 / 9 |
| fell galloping with payload | sprint trained without payload | block arming when the base estimator's payload head reads high | payload ramps 3 / 12 → 0 / 30 falls |
| rear-leg splay with payload | – | adapt8 `hip_abd` (a reward, see §3) | splay halved |
| sideways drift (2–8° slip, inherited) | h6 / smooth_gallop could not change the gait | plain / mirrored lead chosen by the router + heading PI + wheel steering | 4.5 → 2.8 m off per 55 m |

---

## 6. Final reward sets

### 6.1 Base (`cand_a8_100`)

| term | weight | | term | weight |
|---|---|---|---|---|
| track_vx | +3.0 | | action_rate_legs / wheels | −0.02 / −0.002 |
| track_vy | +1.5 | | action_smooth | −0.01 |
| track_wz | +2.0 | | joint_acc | −1e-5 |
| progress | +3.0 | | energy | −1e-3 |
| heading_drift / lateral_drift | −3 / −1 | | leg_torques | −5e-5 |
| orientation | −10 | | torque_sat (from 60 % of available) | −5 |
| base_height (target 3 cm below stance at 3 m/s) | −3 | | sat_run | −0.1 |
| lin_vel_z / ang_vel_xy | −2 / −0.1 | | knee / same-side / left-right clearance, joint limits | −10 each |
| pose (hip ×6) | −1.5 | | stance_slip / lateral_slide | −0.05 / −4 |
| stand_motion | −1 | | swing_clearance / contact_sched | +0.5 / +1 |
| rear_behind | −2 | | hip_abd (beyond 0.08 rad) | −30 |

### 6.2 Sprint (`sprint_h2_300`)

| term | weight | | term | weight |
|---|---|---|---|---|
| progress | +4.0 | | short_stance (per 5 ms sub-step) | −1 |
| sprint_speed | +0.5 | | landing / vert_accel | −0.05 / −0.5 |
| ref_prior | +1.0 | | hip_excess (beyond 0.15 rad) | −20 |
| wheel_prespin / stance_retract | +1.0 / +0.5 | | torque_sat / sat_run | −2 / −0.05 |
| td_skid | −1 | | lateral_slide / stance_slip | −1 / −0.01 |
| pose / base_height | −0.5 / −0.5 | | action_rate_legs / action_smooth / joint_acc | −0.005 / −0.01 / −1e-6 |

Sprint training mechanics:
* rolling-start resets (40 %);
* stall termination;
* anchor loss (0.01 → 0.002);
* delay 20–35 ms; legs 85–100 %;
* no mirror averaging.

---

## 7. What the whole history taught us

1. **Penalties that dominate the reward magnitude stall learning.** MK6/MK7 `wheel_target_diff` + `yaw_rate_zero` were
   75 % of it. Gate behaviour should be shaped by *targeted* terms with free zones, not by large static penalties.
2. **A penalty on something exploration can't control gets exploited.** `wheel_target_diff` led to brake-limiter
   saturation and creep. Uncapped wheel noise did the same: std 4.0, then reversing.
3. **Tracking needs a gradient far from the command.** The clipped Gaussian tracking was flat; the linear `progress`
   term fixed the forward-driving collapse (adapt2) and the slowing sprint (probe 2).
4. **Training targets must equal test targets.** The height target mismatch alone cost several gate rows.
5. **Some skills need a reference, not a reward:** stepping, turning in place, the gallop. RL alone found none of them.
6. **Robustness came from where we start and what we sample, more than from penalties:**
   * rolling-start resets and stall termination fixed the sprint freeze;
   * hip pushes and bursts fixed push falls;
   * derated torque in the barrier fixed the reliance on peak torque.
7. **For the gallop, smoothness and straightness pressure leads to rolling.** Those problems were solved in the
   router (lead control, heading hold, speed tracking, payload block) instead.
8. **Judge every checkpoint on the gate and the release gate, and keep the earliest good one.** Later checkpoints
   repeatedly drifted past their best (MK8 finals, adapt7 it 600 +, adapt8 it 200 +).

---

## 8. Reward equations (exactly as implemented)

### 8.0 Notation and how the total reward is formed

$$R_t = \Delta t \sum_k w_k\, r_k \;+\; \mathbb{1}[\text{terminated}]\cdot(-10), \qquad \Delta t = 0.02\ \text{s}$$

| symbol | meaning |
|---|---|
| $c_x, c_y, c_z$ | commanded vx, vy, yaw rate |
| $v_x, v_y, v_z$ | body-frame base velocity |
| $\omega$ | base angular velocity |
| $g_x, g_y$ | projected gravity |
| $\psi$ | yaw; $\psi_{ref}$ and the reference line are latched when a straight command starts |
| $d$ | cross-track distance from the reference line |
| $h$ | base height above the ground under the wheels |
| $q, \dot q$ | joint positions and velocities; $q_0$ = default stance |
| $a, a', a''$ | this step's action, the previous one, the one before |
| $\tau$ | applied joint torque; $\tau_{avail}$ = torque the motor can give at the current speed after derating and supply voltage |
| $c_i$ | wheel $i$ on the ground; $first_i$ = touchdown this step |
| $\alpha$ | MK6/MK7 roll ↔ stride blend factor (0 rolling, 1 striding) |

Gates (MK8 / MK9):

| gate | definition |
|---|---|
| `standing` | $\|c\| < 0.05$ |
| `straight` | $\|c_z\| < 0.05 \wedge \|c_y\| < 0.05$ |
| `fwd` | $\|c_x\| > 0.2 \vee \|v_x\| > 0.5$ |
| `step` | a sideways command, or turning at $\|c_x\| < 0.3$ |
| $sg$ | gate of the stepping reference, 0…1 |
| `rec` | recovery factor: 0 during a push and shortly after, ramping back to 1 |
| $g_{sp}$ | sprint gate $= \mathrm{clip}((c_x - 2)/(3 - 2), 0, 1)$ |

### 8.1 Tracking

| term | MK6 / MK7 | MK8 / MK9 (final) | what changed and why |
|---|---|---|---|
| `track_vx` | $v_{ref}=\mathrm{clip}(c_x, v_x\pm1)$, $e=v_x-v_{ref}$, $\sigma=\max(0.25, 0.2\|v_{ref}\|)$: $\max(0,1-\tfrac{\|e\|}{4}) + 2e^{-e^2/\sigma^2}$, weight 2.5 | $e^{-e^2/0.04} + 0.5\max(0, 1-\tfrac{\|e\|}{2})$, weight **3.0** | fixed, sharper core (0.2 m/s) instead of a width growing with speed; weight up because the policy traded speed for posture at 2.0 |
| `speed` → `progress` | `speed` $= \mathbb{1}[\text{dash}]\,\mathrm{clip}(v_x, 0, c_x)/4$, weight **6** | `progress` $= \mathbb{1}[c_x \ge 1]\,\dfrac{\mathrm{clip}(v_x, -1, c_x)}{\max(c_x, 1)}$, weight 3 (base) / 4 (sprint) | MK8 had neither, so a flat tracking kernel far below the command gave no gradient and forward driving collapsed (adapt2, sprint probe 2). `progress` is normalised by the command, so it never dominates like `speed` did |
| `track_vy` | $e^{-(v_y-c_y)^2/0.0625}$, weight 1 (v2: 2) | $e^{-e^2/0.01} + 0.5\max(0, 1-\tfrac{\|e\|}{0.5})$, weight 1.5 | linear tail added: before the robot can step, a pure Gaussian gives no gradient |
| `track_wz` | $e^{-(\omega_z-c_z)^2/\sigma^2}$, $\sigma=0.05$ when $c_z\approx0$, weight 1 (v2: 4) | $e^{-e^2/0.0225} + \max(0, 1-\|e\|)$, weight 2 | strong linear tail: turning was never discovered with a weak one (300-iteration test) |

### 8.2 Straight driving and drift

| term | MK6 / MK7 | MK8 / MK9 | what changed and why |
|---|---|---|---|
| `yaw_rate_zero` | $\mathbb{1}[\|c_z\|<0.05]\,\omega_z^2$, weight **−10** | **removed** | it was 24 % of the reward magnitude and blocked turning; symmetry now comes from the mirror-averaged policy |
| `heading_drift` | $\text{fwd}\cdot\text{straight}\cdot(1-k\alpha)\sin^2(\psi-\psi_{ref})$, weight **−16** (v2: −6); MK7 M2 added `fwd` | $\text{fwd}\cdot\text{straight}\cdot\sin^2(\psi-\psi_{ref})$, weight **−3** | same form, much smaller weight, gated to straight forward driving only |
| `lateral_drift` | $\text{fwd}\cdot\text{straight}\cdot(1-k\alpha)\,[v_y^2 + 0.25\,\mathrm{clip}(d, \pm2.5)^2]$, weight **−8** | $\text{fwd}\cdot\text{straight}\cdot\mathrm{clip}(d, \pm1)^2$, weight **−1** | the $v_y^2$ part fought `track_vy` (measured gradient conflict −0.999), so it was removed; only the line offset remains |
| `abad_mirror` | $\text{straight}\cdot[(q_{FL,hip}+q_{FR,hip})^2 + (q_{RL,hip}+q_{RR,hip})^2]$, weight −2 (v2: straight only) | **removed** | replaced by exact mirror averaging of the policy |
| `wheel_target_diff` | $\text{straight}\,(1-\text{braking})\,(1-\alpha)\,[(w_{FL}-w_{FR})^2 + (w_{RL}-w_{RR})^2 + (1-\alpha)\,0.5\,((w_{FL}-w_{RL})^2 + (w_{FR}-w_{RR})^2)]$ on wheel targets $w$, weight −2 (MK7 M1 added the braking and $\alpha$ gates; before: $\times(1-0.8\alpha)$) | same form with $\text{rec}\cdot(1-\max(\text{step}, sg))$ gates, **weight 0** | 51 % of the reward magnitude in the audit; in MK8 the policy escaped it by saturating the brake limiter, which made robots creep 0.24–0.39 m/s at zero command |

### 8.3 Posture

| term | MK6 / MK7 | MK8 / MK9 | what changed and why |
|---|---|---|---|
| `base_height` | **bonus** $+0.5\cdot\exp\!\big(-(h-h_t)^2/s\big)$, $s = 0.01$ rolling / 0.025 striding, $h_t$ blended between a crouch and the stride height | **penalty**: $h_t = 0.4405 - D\min(1, \|c_x\|/3)$, $e = \max(0, \|h-h_t\| - b)/0.04$, $r = e^2$ if $e<1$, else $2e-1$ (Huber); weight −1 (MK8) → −2 (adapt3) → **−3** (adapt8) | a bonus with a narrow kernel gave nothing once the robot crouched (0.30–0.35 m). Huber, not square: the square was 59–70 % of the total at a crouched warm start. **MK8:** $D = 0.06$, $b = 0.03$. **adapt4:** $D = 0.03$, $b = 0.02$, so training equals the gate band (0.427 ± 0.03) |
| `orientation` | $(1-k\alpha)(g_x^2+g_y^2)$, weight −5 | $g_x^2+g_y^2$, weight **−10** | no stride relaxation; stronger |
| `lin_vel_z` | $(1-k\alpha)\,v_z^2$, weight −2 (MK6 also `vertical_bounce` −0.5 on the same $v_z^2$) | $v_z^2$, weight −2 | the duplicate `vertical_bounce` was dropped (100 % collinear while rolling) |
| `ang_vel_xy` | $\omega_x^2+\omega_y^2$, weight −0.05 | same, weight −0.1 | |
| `stand_still` → `pose` | `stand_still` $= \text{standing}\sum_{legs}(q-q_0)^2$, weight −1 (about 3 % of the standing reward) | `pose` $= \text{rec}\,(1+3\,\text{standing})\sum_j w_j\,m_j\,(q_j - q_{ref,j})^2$, weight −1.5 | **always on**, not only standing; hip weighted most; returns 0.3 s after a push. $w_j$ = hip 6 / thigh 1 / calf 0.5 (MK8: hip 3; adapt3: thigh / calf 2). $m_{hip} = 0.3$ while stepping; $m_{thigh,calf} = (1-0.25\,\text{step})(1-0.5\min(1, \|c_x\|/3))$. $q_{ref}$ = stance pose, or the stepping reference while stepping |
| `stand_motion` (MK8, new) | – | $\text{standing}\cdot\text{rec}\cdot(v_x^2 + v_y^2 + 0.1\,\omega_z^2)/0.01$, weight −1 | robots crept 0.08 m/s at zero command; 0.09 m/s now costs 0.8 / s |
| `rear_behind` (MK9 adapt4, new) | – | $\sum_{rear}\big(\max(0, -x_{rear\,wheel - hip} - 0.10)/0.05\big)^2$, weight −2 | gate: rear wheels not behind the hips (≥ −0.12 m) |
| `hip_abd` (MK9 adapt8, new) | – | $(1-\max(\text{step}, sg))\sum_{hips}\max(0, \|q_{hip}\| - 0.08)^2$, weight **−30** | rear-hip splay with 10 kg (0.234 rad, gate limit 0.15) halved |
| `settle` (MK9 adapt9, tried) | – | $\text{standing}\cdot\mathbb{1}[50 \le t_{since\,push} \le 100]\sum_{legs}\max(0, \|q-q_0\| - 0.05)^2$ | fixed push rows but broke 3 m/s tracking (1.1 m/s): rejected |

### 8.4 Smoothness and effort

| term | MK6 / MK7 | MK8 / MK9 | what changed and why |
|---|---|---|---|
| `action_rate` | $(1-k\alpha)\sum_{all}(a-a')^2$, weight −0.01 | legs $\sum_{legs}(a-a')^2$, weight **−0.02**; wheels $\sum_{wheels}(a-a')^2$, weight −0.002 | split: wheels need fast changes, legs must be smooth (organisers: no violent motion) |
| `action_smooth` | $(1-k\alpha)\sum(a-2a'+a'')^2$, weight −0.005 | $\sum_{legs}(a-2a'+a'')^2$, weight −0.01 | legs only, stronger |
| `joint_acc` (MK8, new) | – | $\sum_{legs}\big((\dot q - \dot q')/\Delta t\big)^2$, weight −1e-5 | MK7's stride had joint acceleration ~220 rad/s²; this term is about 0.03 / s rolling and 5.8 / s for that stride |
| `energy` | $(1-k\alpha)\sum\|\tau\dot q\|$, weight −1e-4 | $\overline{\sum\|\tau\dot q\|}$ (mean over physics sub-steps), weight **−1e-3** | 10×: COT is scored after the gate |
| `leg_torques` | $\sum\tau^2$, weight −2e-5 | $\overline{\sum_{legs}\tau^2}$, weight −5e-5 | |
| `torque_sat` | $\sum_{legs}\max(0, \|\tau\|/\tau_{avail} - \mathbf{0.80})^2$, weight −2 | $\overline{\sum_{legs}\max(0, \|\tau\|/\tau_{avail} - \mathbf{0.60})^2}$, $\tau_{avail}$ including **derating (legs 60–100 %), speed droop and supply voltage**, weight **−5** | barrier starts at 60 % of what the *derated* motor has at this speed: never rely on peak torque (MK7: > 80 % torque 93 % of the time) |
| `sat_run` | $run_j$ = consecutive steps with $\|\tau_j\|/\tau_{avail} > 0.8$: $\sum_j \mathrm{clip}(run_j - F, 0, C)^2$, $F = 4$, $C = 5$, weight −0.05 (MK7 M4: $F = 3$, $C = 6$) | same, $F = 3$, $C = 6$, weight **−0.1** | torque runs were 0.16–0.24 s against the 0.1 s rule; bounded because unbounded it taught the robot to stand still |

### 8.5 Collision margins (MJX has no self-contact)

| term | MK6 / MK7 | MK8 / MK9 |
|---|---|---|
| same-side wheels | `cross_leg_clearance` $= \max(0, 0.205 - d_{min})^2/0.01$, weight −5 (v2: −10) | `same_side_clearance` $= \sum\big(\max(0, \mathbf{0.26} - d_{FL\text{-}RL,\,FR\text{-}RR})/0.05\big)^2$, weight −10 |
| knees | termination only (knee < 3 cm) | `knee_clearance` $= \sum\big(\max(0, 0.08 - z_{knee})/0.05\big)^2$, weight −10 (termination stays at 3 cm) |
| left-right wheels | – | `left_right_clearance` $= \sum\big(\max(0, 0.24 - d_{FL\text{-}FR,\,RL\text{-}RR})/0.05\big)^2$, weight −10 |

**Why:** knees were 1.5–3 cm off the ground in the MK7 stride, and left-right wheels came within 0.11 m after pushes.
The margins now match the gate (knee ≥ 0.08 m, same side ≥ 0.26 m, left-right ≥ 0.24 m).

### 8.6 Ground interaction and stepping

| term | MK6 / MK7 | MK8 / MK9 | what changed and why |
|---|---|---|---|
| `stance_slip` | $\sum_i c_i\,(v_{long,i} - \omega_i r)^2$, weight −0.05 | same, weight −0.05 | |
| `lateral_slide` (MK8, new) | – | $\text{rec}\cdot\max(\mathbb{1}[\|c_z\|<0.05], sg)\sum_i c_i\, v_{lat,i}^2$, weight **−4** | organisers: sliding instead of walking is a fail; at −1, sliding at 0.3 m/s still paid (+1.95 tracking vs −0.36) |
| `touchdown`, `stride_gear`, `transition_smooth` | $\sum first_i\,slip_i^2$ (−0.5); $\alpha\sum c_i\,\mathrm{clip}(v_{sweep}, 0, 3)/4$ (+0.5); $4\alpha(1-\alpha)[\sum(a-a')^2 + \omega_y^2]$ (v2) | **removed** in the base | stride-gait terms; the base rolls and steps |
| `contact_sched` | $\alpha\cdot\mathrm{mean}_i(\text{ref stance}\ ?\ c_i : 1-c_i)$, weight +1 | $sg\cdot\mathrm{mean}_i(\text{ref swing}\ ?\ air_i : c_i)$, weight +1 | now tied to the stepping reference (sidewalk / turn in place / recovery) |
| `swing_clearance` (MK8, new) | – | $sg\cdot\mathbb{1}[n_{air} \le 2]\sum_i swing_i\, air_i\,\dfrac{\min(clear_i, 0.06)}{0.06}$, weight +0.5 | real 6 cm steps, never more than 2 wheels in the air |
| `brake_pitch` (MK7) | $\text{braking}\,(4\sin^2\theta + 0.05\,\omega_y^2)$, weight **−10** (M3) | not used; braking pitch handled by the limiter (≤ 5.7 m/s², below the 7.2 m/s² pitch-over) and the deploy slew | |

### 8.7 Sprint terms (MK9, all multiplied by $g_{sp}$)

| term | equation | weight in `sprint_h2` | why |
|---|---|---|---|
| `progress` | as in 8.1 | +4 | gradient toward the command at any speed |
| `sprint_speed` | $\mathrm{clip}(\min(v_x, c_x) - 2, 0, 4)^2$ | +0.5 | super-linear speed incentive |
| `ref_prior` | $\max\big(P(q, \dot q, c),\ P(\text{mirror})\big)$ with $P = 0.45\,e^{-\overline{(q-q_k)^2}/0.45^2} + 0.35\,e^{-\overline{(\dot q-\dot q_k)^2}/4.5^2} + 0.20\,(1 - \overline{\|c - c_k\|})$, where $k = \arg\min_k \big(\|q - Q_k\|^2 + 0.01\,\|\dot q - \dot Q_k\|^2\big)$ over the recorded gait nearest the command | +1 | phase-free imitation of the gallop; mirror-symmetric reward |
| `wheel_prespin` | $\tfrac14\sum_i air_i\big[0.5\,\mathrm{clip}(\omega_i/\omega_t, 0, 1) + 0.5\,e^{-((\omega_i-\omega_t)/4)^2}\big]$, $\omega_t = 0.85\,\omega_{no\,load}V$ | +1 | airborne wheels spun up before touchdown |
| `td_skid` | $\sum_i first_i\,\mathrm{clip}(v_{long,i} - \omega_i r - 0.15, 0, 4)^2$ | −1 | no braking skid at touchdown |
| `stance_retract` | $\tfrac14\sum_i c_i\,\mathrm{clip}(\dot q_{thigh,i}/12, 0, 1)$ | +0.5 | thigh sweeps back in stance |
| `short_stance` | $\sum$ over lift-offs of $\max(0,\ 12 - run^{sub}_i)$, $run^{sub}$ = stance length in **5 ms physics sub-steps** (60 ms minimum) | −1 | latency tolerance. The first version counted at 50 Hz and was exploited by micro-bounces (true stance 7–13 ms). At −0.4 it froze the gallop |
| `landing` | $\sum_i first_i\,\min(\dot z_{wheel,i}, 0)^2$ | −0.05 | touchdown impact |
| `vert_accel` | $\max(0, \|a_z\| - 15)^2/100$ | −0.5 | body impact / bounce beyond 1.5 g |
| `hip_excess` | $\sum_{hips}\max(0, \|q_{hip}\| - 0.15)^2$ | −20 | hip side joint near 0 |
| `torque_sat`, `sat_run`, `lateral_slide`, `pose`, `base_height`, smoothness | as above | −2, −0.05, −1, −0.5, −0.5, lighter | lighter posture / smoothness: heavier collapsed the gallop |

**Training mechanics (not reward terms):**
* **Stall termination:** the episode ends when $c_x \ge 3.5$ is held for 2 s with $v_x < 2.2$ m/s, plus the −10
  termination penalty. This fixed the "freeze".
* **Anchor loss** in PPO: $L = L_{PPO} + w_a \cdot \tfrac12\,\mathbb{E}\big[\sum_j\big((\mu_j - \mu^{anchor}_j)/\sigma_j\big)^2\big]$,
  with $w_a$ fading 0.01 → 0.002 over 400 updates.

### 8.8 Terms tried after the merge (not adopted)

| term | equation | result |
|---|---|---|
| `sprint_over` (h5) | $g_{sp}\,\mathrm{clip}(v_x - c_x - 0.25, 0, 3)^2$ | no gain over router speed tracking |
| `sprint_lat` (h6, smooth_gallop) | $g_{sp}\,[\mathrm{clip}(v_y - c_y, \pm2)^2 + 0.5\,\mathrm{clip}(\omega_z - c_z, \pm2)^2]$ | crab unchanged (inherited gait) |
| `sprint_head` | $g_{sp}\cdot\text{straight}\cdot\sin^2(\psi - \psi_{ref})$ | collapsed to rolling at high weight |
| `sprint_xtrack` | $g_{sp}\cdot\text{straight}\cdot\mathrm{clip}(d, \pm3)^2$ | same |
| `sprint_jerk` | $g_{sp}\cdot 10^{-4}\sum_{legs}\big((\dot q - \dot q')/\Delta t\big)^2$ | same |
| reward ramp (smooth_gallop) | $w = w_0 + (w_1 - w_0)\,p$; $p \mathrel{+}= 1/N$ if $\bar v_{sprint} \ge 0.97\,v_{start}$, else $p \mathrel{-}= 0.5/N$ | slowed the collapse, did not stop it (A collapsed by it 1750, B by it 3500) |

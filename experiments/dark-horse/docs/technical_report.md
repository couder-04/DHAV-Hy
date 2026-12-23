# DHAV-Hy speed report

As of 2026-11-07. Companion to `docs/launch_physics.md` (derivations and literature).
All speeds and times below are measured in standalone MuJoCo at 2 kHz on the exported
TorchScript policy, the same contract the evaluator runs (50 Hz, 16 joint outputs).

## 1. Result so far

Best policy: rotary-gallop **r2** (round 2, iteration 1000), exported with the exact
heading estimate and a heading integral (`analysis/launch/sweep/r2_pi_export/final.pt`).

| Measure | Value |
|---|---|
| Top speed, cmd 7 | 5.36 m/s |
| Top speed, cmd 5 | 4.96 m/s |
| 100 m dash from standing, cmd 7, in lane | 19.50 s (path 19.48 s) |
| Time to 2.8 m/s from standing | 0.56 s (baseline 0.72 s) |
| Lateral error over 220 m | 6.8 m (56 m before the heading fix) |
| Internal collisions | 0 contacts, any speed 1 to 7 m/s |
| Falls in 11 scenarios (10 kg payload, grip 0.5 and 1.0, pushes, uneven) | 0 |
| Mechanical cost of transport | 0.48 at 5.36 m/s (positive work only) |

r2 ignores low commands (cmd 2 runs 3.9 m/s), which the single-policy rule penalises.
Round 3's **r6** fixes that (cmds 2 to 5 tracked within 5 %, cmd 1 runs 21 % slow) at a cost
of 0.09 m/s top speed: 5.26 m/s, dash 19.90 s, zero contact, 0 falls (Section 8).

Round 4's **r8** (Section 9) is now the fastest single policy that also tracks low
commands: 5.42 m/s at cmd 7, dash **19.28 s** in lane, cmds 2 to 5 within 5 %, zero
contact, 0 falls in 10 scenarios. It is the current submission candidate, pending the
stateful-policy question (Section 11). The crouch start of round 4's **c7** reaches 2.8 m/s
in **0.48 s** against 0.54 s from standing.

## 2. What the rules score

From `xTerra.pdf`: very fast forward velocity is the main criterion; then low cost of
transport, velocity tracking at low speed (lateral and yaw), no falls, minor
disturbances. One policy, no switching; 50 Hz; velocity commands from an RC
transmitter; the dash starts from a standing pose; controllability at high speed counts.
Real run 60 %, technical report 10 %.

## 3. Physics limits

| Limit | Formula | Value |
|---|---|---|
| Grip | a = mu (g + z_ddot) | 7.85 m/s^2 at mu 0.8, flat |
| Pitch-over (front wheels unload) | a = g l_r / h | 7.68 predicted, 7.5 measured (6.4 to 6.6 with 10 kg) |
| Lean needed for a | tan(theta) = a / g | 37 deg at 7.5 m/s^2 |
| Dash time | T = (100 + D) / v | D = distance lost while accelerating |
| Value of top speed | dT/dv = -(100 + D) / v^2 | 0.1 m/s is worth 0.42 s at 5 m/s |

Robot: 22.91 kg (32.91 with payload), standing COM 0.354 m, l_f 0.260, l_r 0.277,
wheel R 0.086 m. Motors: tau = tau_max (1 - omega / omega_0); wheel 14 N m, 45 rad/s.

At top speed the wheels sit on their torque-speed limit 100 % of the time at
38 to 43 rad/s (rim 3.3 to 3.7 m/s). The rest of the speed, about 1.7 m/s, comes
from the stance leg sweeping back, so wheel and leg act in series: speeds add.
The calf is the binding leg joint: on its torque-speed limit 26 % of the time, past
no-load speed in swing. Mean power at cmd 7: hip 11 W, thigh 96 W, calf 167 W,
wheels 307 W, total 581 W.

## 4. Training setup

- Simulator: mjlab 1.5.3 on mujoco-warp, physics 200 Hz, policy 50 Hz, 3072
  environments, 10 s episodes. Training on Kaggle (2 x T4), one variant per GPU.
- PPO (rsl_rl): actor and critic MLP 512-256-128 ELU, 24 steps per env, 5 epochs,
  8 minibatches, lr 1e-3 adaptive (KL 0.01), gamma 0.99, lambda 0.95, clip 0.2,
  entropy 0.01.
- Observations: history of 6 steps of command, gyro, gravity, joint positions and
  velocities, last action, pose command (60 per step) plus 10 gait features.
- Gait: a central pattern generator inside the policy. Four coupled phase
  oscillators (Kuramoto coupling) with a speed schedule: 1.6 to 3.2 Hz, duty 0.55 to
  0.26, trot below 3 m/s, gallop above. Rotary gallop footfall order
  FL, RL, RR, FR. The policy adds residuals to the CPG foot paths.
- Launch: a latch that ramps the speed reference at 7 m/s^2 from standing, with a
  rear-heavy wheel torque lead, released at 2.5 m/s.
- Heading: an outer loop holds heading when the yaw command is zero, using the exact
  heading rate from body rates and gravity (Section 7) with PI gains k 1, k_i 0.25.
- Motors: DC-motor model with torque-speed saturation on every joint (40, 40, 80,
  14 N m; no-load 19.0, 19.0, 9.5, 45 rad/s); leg commands delayed 1 to 4 physics
  steps (5 to 20 ms) at random.
- Randomisation: friction 0.3 to 1.2, payload 0 to 10 kg with COM offset, pushes up
  to 0.6 m/s and 0.5 rad/s, encoder bias 0.015 rad, uneven terrain. Not randomised:
  motor strength, wheel delay.
- Rewards: 39 terms. Speed (capped at the command from round 3), velocity tracking,
  gait contact schedule (Siekmann et al. 2021), launch terms (support, pitch, slip,
  jerk, grip balance), and the leg-clearance terms of Section 6.
- Supervisor (`scripts/kaggle_supervisor.py`): every 100 iterations it exports the
  checkpoint and judges it in standalone MuJoCo at 2 kHz (dash time, launch, payload,
  collisions, track width, tracking at low commands), stops a variant with no gain for
  600 iterations, and runs a full exam on each track's best.

## 5. Experiments and ablations

| Run | Change | Top speed | T to 2.8 m/s | 100 m | Verdict |
|---|---|---|---|---|---|
| research_2k_b | baseline, no CPG | about 3.0 m/s | 0.72 s | - | hops, falls with 10 kg |
| t14 | CPG trot-gallop | 4.83 m/s | 0.94 s | 21.66 s path | legs hit trunk at stop, wheels strike, 19 deg drift |
| h3, h5 | hybrid wheel law | 4.59, 4.62 | - | - | lost speed and low-speed tracking |
| l0 | launch latch, warm t14 | 4.52 | 0.58 | 22.78 | faster start, slower top |
| l1 | armed crouch | 4.83 | - | - | arming cheated (2.9 m/s at go), narrow track |
| c1, c2 | round 2 crouch variants | 4.64, 4.70 | - | - | stopped early, no gain |
| c3 | crouch, transverse gallop | 4.72 | 0.52 armed (0.58 standing) | 21.96 lane | real crouch, COM 0.35 to 0.21 m |
| r1 | rotary gallop | 4.77 | - | - | one contact at k100 (264 N) |
| r2 | rotary, track margin 0.34, hip limit 0.20 | 4.96 (cmd 5), 5.36 (cmd 7) | 0.56 | 21.12, then 19.50 with heading fix | best |
| r3 | rotary, stride frequency x1.1 | 4.91 | - | 21.12 judged | worse than r2 (20.92) |

Scripted launches (no learning, same robot) set the reference for the start:

| Start | to 2.0 m/s | to 2.5 | to 2.8 | x at 1 s |
|---|---|---|---|---|
| Stand | 0.34 s | 0.46 | 0.62 | 2.22 m |
| Dip | 0.34 | 0.44 | 0.54 | 2.28 |
| Crouch | 0.28 | 0.38 | 0.44 | 2.41 |
| Crouch, front wheels reversing | 0.26 | 0.34 | 0.42 | 2.44 |
| Ideal bound (optimiser) | 0.25 | 0.33 | 0.40 | - |

Findings: lowering the COM before the go helps; moving it forward does not. The trained
crouch (c3) reaches 2.8 m/s 0.06 s sooner than its own standing start (0.52 against
0.58 s) and 2.34 m against 2.28 m at 1 s, worth about 0.06 s over 100 m. Top speed is the larger
lever: 0.1 m/s is worth 0.42 s.

## 6. Leg clearance and gait

Terms that keep the legs apart, each with a stated basis:

- Barrier on 12 leg-pair clearances, control barrier function form
  psi = h_dot + alpha h >= 0 (Ames et al. 2019), alpha 10, cost when violated.
- Track-width reward towards 0.34 m, so left and right wheels keep an even gap.
- Termination at 50 N of self-contact (constraints as terminations, Chane-Sane et al. 2024).
- Hip abduction limit 0.20 rad.

Result: zero internal contact at every checkpoint from iteration 200 in round 2.
Track width 0.32 m front and rear (+-0.03), minimum 0.25 m at cmd 5. Wheel-to-wheel gap
0.14 to 0.20 m. Front-to-rear hub distance at least 0.41 m (touch at 0.17).

Gait against animals (`analysis/launch/gait_similarity.py`, r2 at cmd 7): stride
3.19 Hz, stride length 1.67 m, Froude number v^2/(g h) = 8.2. Relative stride length
4.7 lies between the animal fits 2.3 Fr^0.3 = 4.3 and 2.4 Fr^0.34 = 4.9 (Alexander and
Jayes 1983, as quoted by Basu et al. 2019). Support: 42 % flight, 43 % one wheel.

Gait probe (`analysis/launch/gait_probe.py`, 2 kHz, the CPG phase read from inside the
policy): the oscillators hold the rotary phases exactly, but the policy runs FL half a
cycle off its schedule. Footfall times in cycles after the CPG's FL stance:

| Leg | Intended (rotary) | Measured |
|---|---|---|
| RL | 0.40 | 0.37 |
| RR | 0.50 | 0.62 |
| FR | 0.90 | 0.93 |
| FL | 1.00 | 0.53 |

Schedule agreement per leg is 0.56 for FL against 0.79 to 0.86 for the others.
c3 and t14 show milder versions, so it is inherited. Cause: the gait reward averages
over legs, so one leg off schedule costs a quarter. A soft-min over legs,
`gait_phase_lock` (`DARK_GAIT_LOCK`), removes that loophole; it is ready for round 4.

## 7. Faults found and fixed

1. **Overspeed was the reward optimum.** The progress term paid 1 per m/s with no cap,
   while tracking terms flatten far from the command. At cmd 1, running 5 m/s scored
   5.06 against 2.80 for 1 m/s, so the policy ignored low commands. Fix: cap the
   speed reward at the command and add a penalty 0.5 max(0, v - c - 0.1)^2.
2. **Heading drift from coning.** In a gallop the body z gyro is not heading rate:
   r = psi_dot cos(theta) cos(phi) - theta_dot sin(phi), and pitch and roll oscillate
   out of phase, so the second term averages to a bias. Over 30 s: true yaw -18.08 deg,
   integrated gyro -1.15 deg. Exact rate from body rates and gravity:
   psi_dot = -(q g_y + r g_z) / (g_y^2 + g_z^2), which integrates to -18.08 deg.
   With it the dash lateral error fell from 56 m to 6.8 m, no retraining.
3. **False wheel gap.** `mj_geomDistance` returns exactly 0 for near-parallel wheel
   faces, so earlier "wheel gap 0" reports were wrong. Replaced by an exact rim test.
   True gap 0.14 to 0.20 m.
4. **FL off its gait phase** (Section 6). Fix built, not yet trained.
5. **Armed starts timed 20 ms late.** Trace times are float32, so the go time 1.8 s is
   stored as 1.79999995 and the start lookup took the next sample. The armed launch read
   0.50 s to 2.8 m/s and 2.49 m at 1 s; the true values are 0.52 s and 2.34 m. Standing
   starts (go at 1.0 s) were exact. Fixed in `scripts/launch_eval.py`; found because the
   live replay in `scripts/show_results.py` disagreed with the reported numbers.

## 8. Round 3

Kaggle run `dhav-rounds` v2, 2026-11-07 10:45 to 15:59 IST. Both tracks warm from r2, speed
reward capped at the command, overspeed penalty, judged every 100 iterations at cmd 7
plus tracking at cmds 2 and 3.5. Six variants, 72 checkpoints judged.

| Variant | Change | Best k | Score S | v at cmd 7 | cmd 2 runs | cmd 3.5 runs | Stop |
|---|---|---|---|---|---|---|---|
| r6 | gait weight 1.2 | 1100 | 20.10 | 5.23 | 1.92 | 3.60 | time limit, still improving |
| c5 | crouch, speed weight 6 | 1000 | 20.11 | 5.22 | 1.98 | 3.65 | finished |
| c6 | crouch, stride ramp 3.5 | 200 | 20.23 | 5.22 | 1.97 | 3.68 | no gain for 600 |
| c4 | crouch, base | 500 | 20.39 | 5.11 | 2.00 | 3.59 | no gain for 600 |
| r5 | stride ramp 3.5 | 1300 | 20.47 | 5.20 | 1.78 | 3.81 | finished |
| r4 | base | 800 | 20.65 | 5.12 | 1.86 | 3.72 | no gain for 600 |

Final exam of the rotary winner r6 (standalone MuJoCo, 2 kHz):

| Command (m/s) | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Speed reached (m/s) | 0.79 | 1.93 | 2.95 | 3.80 | 4.99 | 5.11 | 5.26 |
| Internal contact (s) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Track front / rear (m) | 0.37 / 0.39 | 0.36 / 0.37 | 0.38 / 0.35 | 0.35 / 0.30 | 0.36 / 0.34 | 0.34 / 0.32 | 0.33 / 0.32 |

- Low-speed tracking is fixed: r2 ran 3.93 m/s at cmd 2, r6 runs 1.93. Above 5 m/s the
  robot is at its limit, so the command saturates at 5.1 to 5.3 m/s.
- Top speed fell 0.09 m/s against r2 (5.26 against 5.35), the dash 19.90 s against
  19.50 s. That is the price of a single policy that also follows low commands.
- Zero internal contact at every checkpoint after the first 100 iterations of r4 (the
  switch to capped rewards: 5 s of contact, 427 N, a fall). Wheel gap at least 0.17 m,
  front-to-rear hub distance at least 0.35 m.
- 0 falls in 11 scenarios; 5.00 m/s with 10 kg; 5.11 m/s on grip 0.5.
- The dash drifts 17.8 m sideways over 45 s (r2 with the heading fix: 6.8 m).
- The crouch lost its edge: c5 crouches (COM 0.202 m) but reaches 2.8 m/s in 0.72 s
  armed against 0.56 s standing; c4 and c6 kept 0.52 s. At about 0.06 s per 100 m, the
  crouch is worth less than the checkpoint-to-checkpoint spread of the dash time.

Round 4 (pushed next): rotary from r6 with the phase-lock reward (r7), a looser gait
weight 0.8 (r8) and a stiffer heading loop k 1.5, k_i = k^2/4 = 0.5625 (r9); crouch from
c5 with stride ramp 3.5 (c7), phase lock (c8) and a control (c9); tracking also judged at
cmd 1.

## 9. Round 4

Kaggle `eminsaji/dhav-rounds` v3, 16:22 to 21:50 IST, T4 x2, 5 h limit per track. Both
tracks warm-started from round 3 (rotary from r6 k1100, crouch from c5 k1000); all variants
use the corrected armed-start timing. The supervisor judged every 100 iterations in MuJoCo
at cmd 7, plus tracking at cmds 1, 2 and 3.5.

| Variant | Change | Best k | 100 m (s) | v (m/s) | Standing / armed T(2.8) (s) | cmd 1 / 2 / 3.5 (m/s) | Stopped |
|---|---|---|---|---|---|---|---|
| **r8** | gait weight 0.8 | 1000 | **19.30** | **5.41** | 0.54 / - | 0.69 / 1.96 / 3.42 | finished, 3.2 h |
| r9 | heading k 1.5, k_i 0.5625 | 200 | 19.48 | 5.37 | 0.56 / - | 0.76 / 1.97 / 3.40 | no gain after 200 |
| r7 | phase lock 2.0 | 300 | 19.93 | 5.24 | 0.56 / - | 0.70 / 1.93 / 3.90 | no gain after 300, 1.25 h |
| **c7** | stride ramp 3.5 | 1300 | 19.44 | 5.35 | 0.54 / **0.48** | 0.73 / 1.85 / 3.43 | finished, 2.0 h |
| c8 | phase lock 2.0 | 1000 | 19.70 | 5.32 | 0.54 / 0.50 | 0.77 / 1.94 / 3.57 | finished, 3.9 h |
| c9 | control | 800 | 19.96 | 5.22 | 0.56 / 0.54 | 0.99 / 1.94 / 3.35 | time limit |

Final exams of the two winners (standalone MuJoCo, 2 kHz, 10 scenarios each):

| | r8 | c7 |
|---|---|---|
| Dash cmd 7, in lane | 19.28 s | 19.44 s (armed start) |
| Top speed, nominal | 5.46 m/s | 5.43 m/s |
| Speed at cmd 1 / 2 / 3 / 4 / 5 | 0.68 / 1.96 / 3.15 / 3.91 / 5.02 | 0.74 / 1.84 / 2.84 / 3.84 / 4.99 |
| 10 kg payload, top speed | 5.19 to 5.23 m/s | 5.12 to 5.13 m/s |
| Grip 0.5: T(2.8) | 0.80 s | 0.82 s |
| Internal contact, falls | 0 s, 0 of 10 | 0 s in the judged scenarios, 0 of 10 falls; the live armed-crouch replay shows 0.058 s, peak 430 N, FL hip against FL calf (see below) |
| Lateral error in the 45 s dash | 19.0 m | 15.5 m |
| RMS jerk, nominal / armed | 34.9 / 36.4 | 35.7 / 53.8 |

- **New best dash:** r8 19.28 s, against r2 19.50 s and r6 19.90 s, and it keeps r6's
  low-speed tracking. Loosening the gait weight from 1.2 to 0.8 bought 0.16 m/s.
- **Crouch head start works again:** c7 lowers its COM from 0.350 m to 0.145 m (base 0.188 m,
  pitch +2.2 deg nose down), with 0.00 m/s at the go, then extends its legs while
  the wheels drive. T(2.8) falls from 0.54 s standing to 0.48 s, the best start measured
  so far (t14 0.94 s, scripted crouch 0.44 s). Over 100 m it is worth 0.09 s (armed 19.44 s
  against 19.53 s standing). The lowest trunk corner stays 6.4 cm above the ground at the
  deepest crouch; the fall test trips at a base height of 0.16 m, 1.7 cm under it. The price
  is a 50 % higher RMS jerk in the launch.
- **Correction on c7 contact:** the judged scenarios (standing nominal, armed, loads) report zero internal contact, but the live MuJoCo replay of the armed crouch start (viewer preset `c7_armed`, 2 kHz) measured one 0.058 s contact, peak 430 N, between FL_hip_collision and FL_calf_collision3. The "no self-collision" statement for the crouch start therefore holds for the judged runs only; the cause (which phase of the crouch) is not yet located.
- **The phase lock did not fix the front-left leg.** Gait probe at cmd 7: FL carries 0 % of
  its stance load in r8, c7, r7 and c8 alike (loaded only in its swing window). The lock
  pulled the other three legs closer to the schedule (r7 FR 100 %, RR 96 %, RL 51 % against
  r8's 42 %, 94 % and 25 %), but its reward stayed flat during training (0.74 at the start,
  0.73 at the end), so warm-starting from a policy that already sacrifices FL is a local
  optimum the lock at weight 2 does not leave. It also cost speed: r7 is the slowest variant.
- The supervisor ranks by dash time only, so it stopped r7 after 1.25 h; a gait fix that
  costs speed would always lose under this score.

## 10. Timeline

| Date | Work |
|---|---|
| 2026-11-07 | Round 4: r8 dash 19.28 s with low-speed tracking; c7 crouch start T(2.8) 0.48 s; phase lock leaves FL off schedule |
| 2026-11-07 | Round 3 results: tracking fixed, r6 best; round 4 prepared |
| 2026-11-07 | Live replay viewer with ground truth; armed-start timing bug found and fixed |
| 2026-11-07 | Gait probe finds FL off phase; phase-lock reward built |
| 2026-11-07 | Round 3 pushed (crouch and rotary from r2, speed cap) |
| 2026-11-07 | Three faults found by measurement: overspeed optimum, heading coning, false wheel gap |
| 2026-11-07 | Round 2 (c1-c3, r1-r3): r2 4.96 m/s, zero contacts, 0 falls |
| 2026-11-07 | Launch work: physics, scripted launches, l0 and l1 |
| 2026-11-07 | t14 reaches 4.83 m/s with the CPG gallop |
| 2026-11-06 | CPG trot-to-gallop task, hybrid wheel law (lost), Kaggle pipeline |

## 11. Open questions for xTerra

- Is a stateful policy accepted (the CPG clock lives inside the TorchScript module)?
- Does a crouch before the go count as a standing-pose start, and when does the timer start?
- Is there a spare transmitter channel, or only velocity commands?
- What is the largest forward command the transmitter or evaluator sends?

## Sources

See `docs/launch_physics.md` for the full list. Added here:

- Alexander, Jayes. A dynamic similarity hypothesis for the gaits of quadrupedal mammals. J. Zool. 201, 135-152, 1983.
- Basu et al. The locomotor kinematics and ground reaction forces of walking giraffes. J. Exp. Biol. 2019, Table 2. https://www.originalwisdom.com/wp-content/uploads/bsk-pdf-manager/2019/10/Basu-et-al_2019_The-locomotor-kinematics-and-ground-reaction-forces-of-walking-giraffes.pdf
- Siekmann et al. Sim-to-real learning of all common bipedal gaits via periodic reward composition. ICRA 2021.
- Ames et al. Control barrier functions: theory and applications. ECC 2019.
- Chane-Sane et al. CaT: Constraints as Terminations for legged locomotion RL. arXiv 2403.18765.

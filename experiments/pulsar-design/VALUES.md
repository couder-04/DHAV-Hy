# Values register

Status: draft structure, 16 Nov 2026, asked for by the user: one separate document with every
value we use, and what kind of value it is. The other tabs explain; this one only lists. When a
note uses a number, it should be in here.

## How to read it

Every value has one **kind**:

| Kind | Meaning | Can we change it? |
|---|---|---|
| Given | fixed by the organisers, the official files or the hardware | no |
| Measured | read from an experiment or the leaderboard; the experiment is named | no, but it can be measured again |
| Derived | worked out by hand from given values (theory); the formula is in a note | only if its inputs change |
| Assumed | taken as true to make the maths work, not yet checked | yes; each one needs a check |
| Inferred | our best reading of unclear evidence | yes, once confirmed |
| Chosen | a design choice. Draft until the user decides it after discussion and an experiment | yes, by the user |
| Unknown | we need it and do not have it | to be found |

Columns: **ID**, **Quantity**, **Value**, **Kind**, **Source** (file, note or experiment),
**Used in** (where it matters), **Check** (how to confirm it, or "none needed" for given values).

## 1. Robot body

| ID | Quantity | Value | Kind | Source | Used in | Check |
|---|---|---|---|---|---|---|
| V1 | Mass | 22.9 kg (weight 224.6 N) | Given | official robot file | notes 1, 2 | none needed |
| V2 | Wheel radius | 0.086 m | Given | `dhav1w_constants.py` | notes 1, 2 | none needed |
| V3 | Hip to wheel axle, standing | 0.355 m | Given | official robot file, standing pose | note 1 section 5 | none needed |
| V4 | Calf length | 0.221 m | Given | official robot file | note 1 section 7 | none needed |
| V5 | Standing height | 0.44049 m (start at 0.45 m) | Given | `dhav1w_constants.py`, contract file | pose command | none needed |
| V6 | Standing joint angles | thigh 0.65 front, 0.87 rear; calf -1.44 front, -1.375 rear; hip 0 | Given (tunable, G5) | `dhav1w_constants.py` | stage 1 | none needed |
| V7 | Joint ranges | hip ±0.838; thigh -1.717 to 2.576; calf -2.80 to -0.86 rad | Given | `dhav1w.xml` | stage 5 | none needed |
| V8 | Soft joint limit | 90 % of the range | Given | `dhav1w_constants.py` | stage 5 | none needed |

## 2. Motors and joints

| ID | Quantity | Value | Kind | Source | Used in | Check |
|---|---|---|---|---|---|---|
| V10 | Hip and thigh motor | 40 N·m stall, 19.03 rad/s no-load | Given | `scripts/_actuator.py` | note 1 section 5 | none needed |
| V11 | Knee motor | 80 N·m stall, 9.52 rad/s no-load | Given | `scripts/_actuator.py` | note 1 section 7 | none needed |
| V12 | Wheel motor | 14 N·m stall, 45 rad/s no-load (suite v1.1 to v1.2.1 use 40; v1.2.2 uses 45) | Given | `scripts/_actuator.py`; `envsuite/suites.py` (M11) | note 1 section 2 | which suite version the final evaluation runs |
| V13 | Wheel top speed | 40 rad/s (3.44 m/s at the rim) | Given | `dhav1w_constants.py` | note 1 | none needed |
| V14 | Joint dry friction | 0.2 N·m, all 16 joints | Given | `dhav1w.xml` | note 1 sections 1b, 2, 5 | none needed |
| V15 | Joint damping | legs 0.1; wheel 0.0339 N·m·s/rad | Given (wheel value derived by the organisers from V12, V13, V14) | `dhav1w.xml` | note 1 | none needed |
| V16 | Leg gains | kp 40, kd 1.0 | Given (tunable, G5) | Sia's contract file | stage 4 | none needed |
| V17 | Wheel gain kd | 0.5 in the constants file, 0.6 in Sia's contract file; at most 1.5 | Given limit; value Chosen, free up to 1.5 (user, 16 Nov), not picked yet (ledger O10) | `dhav1w_constants.py`, `policies/sia_1106/deploy.yaml` | note 1 section 3 | which one the evaluator reads |
| V18 | Torque rule for the second policy | 80 % of the official torque | Chosen, decided 14 Nov (D4) | user | T6 | none needed |

## 3. Contact and friction

| ID | Quantity | Value | Kind | Source | Used in | Check |
|---|---|---|---|---|---|---|
| V20 | Wheel sliding friction | 0.8 (official file); 0.6 (training config) | Given, two values | `dhav1w.xml`; `dhav1w_constants.py` | note 1 section 4 | which one the evaluator uses (M10) |
| V21 | Wheel torsional friction | 0.02 m (official file); off (training config) | Given, two values | same | turning | same check |
| V22 | Wheel rolling friction | 0.01 m (official file); off (training config) | Given, two values | same | note 2 section 3 | same check |
| V23 | Static friction | same as sliding (MuJoCo has one value) | Given (simulator) | MuJoCo | note 1 section 1b | none needed |
| V25 | Friction vector | `(mu_slide, tors, roll, static_extra, joint_dry, joint_damp)`; official: (0.8 or 0.6, 0.02, 0.01, 0, 0.2, 0.1 legs / 0.0339 wheel) | Chosen, draft (ledger O19) | note 1 section 1b | step 2 world, stage 2 | ranges to set in O5 |
| V24 | Ground friction range in tests | 0.04 to 1.5 in training configs | Chosen (by past teams) | `env_cfgs.py` | step 2 world | does the ground value matter at all, given the wheel's priority? (M10) |

## 4. Control and contract

| ID | Quantity | Value | Kind | Source | Used in | Check |
|---|---|---|---|---|---|---|
| V30 | Control rate | 50 Hz (20 ms); physics 200 Hz, 4 steps per action | Given | contract file | everything | none needed |
| V31 | Observation frame | 60 numbers (ledger G10) | Given | contract file | note 3 | stage 1 check 1 |
| V32 | Observation scales | gyro x 0.25; joint speed x 0.05 | Given | contract file | note 3 | none needed |
| V46 | Problem statement section 7 ranges (sensing and timing) | command delay legs 0–40 ms, wheels 0–20 ms; observation delay 0–20 ms; IMU bias ±0.03 (optional) | Given | team copy in `xfarm/randomisation.py` | notes/04 | none needed |
| V47 | sim2real-bench factor levels (timing, sensing) | delay jitter 5–40 ms; frame drop 1–10 %; loop-rate jitter 5–30 %; gyro bias 0.005–0.04 rad/s; gravity bias 0.005–0.04; encoder offset 0.005–0.04 rad; encoder steps 0.0005–0.006 rad; gear play 0.002–0.02 rad | Assumed (by its own README) | team repo `sim2real-bench` | notes/04 | replace with measured values when a robot exists |
| V45 | Sensors in the robot file | gyro, orientation, accelerometer, velocimeter (IMU); joint angle and speed; motor force; base position, speed, acceleration and angular momentum (simulator truth). No magnetometer | Given | `dhav1w.xml` `<sensor>` | note 3 section 1a | none needed |
| V33 | Sensor noise in the contract | gyro ±0.2, gravity ±0.05, joint angle ±0.01, joint speed ±0.5 | Given; the suite adds its own smaller noise instead (gyro 0.02, gravity 0.01, joint angle 0.003, joint speed 0.05, no bias); in which versions is Unknown | contract file; `envsuite/suites.py` | note 3 | read the suite profiles |
| V34 | Frames of history | 10 today | Chosen (ledger O12, open) | contract file | note 3 | stage 1 check 3 |
| V35 | History fields | `history_size: 10`, `history_length: 9` disagree | Given: both evaluators read `history_size`, neither reads `history_length`; no upper limit (code read 16 Nov) | Sia's contract file | note 3 | stage 1 check 3 |
| V36 | Action scales | hip 0.125; thigh, calf 0.25; wheel 5.0 | Given (keep, G6) | contract file | stage 4 | none needed |
| V37 | Wheel target clip | ±40 (official contract); ±45 (Sia's file) | Chosen: ±40, decided 16 Nov for now (ledger D8); suite v1.1+ clips to ±40 anyway | contract files; `envsuite/suites.py` | note 1 section 3 | read the rules again (we do not ask the organisers) |
| V39 | Command units | m/s and rad/s in the frame; the suite writes scenarios as stick fractions -1 to 1 times our declared `vx_max`, `vy_max`, `wz_max` | Given | `envsuite/scenarios.py`, `suites.py` | note 3 section 1b | none needed |
| V43 | Delay the suite tests | command delay legs 0, 10, 20, 40 ms must pass (60 extra), wheels half; observation delay 0, 20 ms must pass (40 extra) | Given | `envsuite/scenarios_v12.py` | note 3 section 1b, D11 | none needed |
| V44 | Compute time of the network on the Raspberry Pi | not measured | Unknown | none | note 3 section 1b | time it on the Pi; the user does this after the policy lands |
| V38 | Actor size | about 1 M parameters, for the actor, not final | Given, loosely (G8) | organisers, 14 Nov | note 3 | whether the history reader counts is Unknown |

## 5. Rules

| ID | Quantity | Value | Kind | Source | Used in | Check |
|---|---|---|---|---|---|---|
| V40 | Failure rule | one fall or one self-collision anywhere = not ranked | Given | organisers, leaderboard (G7) | every pass rule | none needed |
| V41 | Declared top speed | the forward command range in our file sets what the judges command | Inferred (G9) | experiment E5 | O8 | not confirmed by the organisers |
| V42 | Rank 1 speed | 8.43 m/s | Measured | leaderboard | note 1 section 6 | none needed |

## 6. Derived results (theory)

| ID | Quantity | Value | Kind | Source | Used in | Check |
|---|---|---|---|---|---|---|
| V50 | Wheel torque left | `13.8 - 0.345 w` N·m | Derived | note 1 section 2 (M1) | note 1 | simulator |
| V51 | Steady rolling speed | 3.19 m/s at kd 0.5; 3.35 at kd 1.5 | Derived | note 1 section 3 (M3) | O10 | E3 measured 3.2 m/s |
| V52 | Speed while pushing | `9.86 - 0.0787 F` m/s | Derived | note 1 section 6 (M6) | ceiling | rank 1 fits F = 18.1 N |
| V53 | Grip limit | 180 N at mu 0.8, 90 N at 0.4 | Derived | note 1 section 4 (M4) | T1 | simulator |
| V54 | Rolling resistance | 26 N in total, `c_r` = 0.116 | Derived, only if V22 applies | note 2 section 3 (M8) | O11 | M10 |

## 7. Assumptions in the maths

| ID | Assumption | Where | How to check |
|---|---|---|---|
| V60 | Wheels do not slip while pushing | note 1 sections 2, 5, 6 | simulator: compare rim and body speed |
| V61 | Leg near vertical during the push | note 1 section 5 | simulator: thigh angle through a stride |
| V62 | Two legs push at a time when running | note 2 section 1 | simulator: contact count |
| V63 | Little wheel and leg inertia | note 1 section 2 | simulator: acceleration runs |
| V64 | Air drag about 6 N at 8 m/s (area 0.15 m²) | note 2 section 2 | none possible in the simulator (no air) |
| V65 | 900 clean runs prove a fall chance under 0.34 % | pipeline, test ladder | statistics (rule of three: 3 / 900) |

## 8. Unknowns we need

| ID | Unknown | Why it matters | How to find |
|---|---|---|---|
| V70 | Which wheel contact the evaluator uses (V20 to V22) | rolling speed, turning, grip tests | code read 16 Nov: suite v1.2 floor values win (nominal rolling 0); confirm with `tools/check_contacts.py` (M10) |
| V71 | Whether the evaluator adds sensor noise (V33) | training noise | server check |
| V72 | Which history field it reads (V35) | stage 1 | answered by code: `history_size` |
| V73 | Lengths of history it accepts | ledger O12 | Measured (E7): 10, 25, 50 frames load in both loaders; full evaluation run still to come |
| V74 | Whether the history reader counts toward the actor size (V38) | ledger O12, O17 | read the rules again (we do not ask the organisers) |

## Open questions on this register

1. Are these seven kinds the right ones, or do you want more (for example "proposed")?
2. Should the ledger drop its own value columns and point here instead, so each number lives in
   one place?
3. Should this become its own page, apart from the notes?

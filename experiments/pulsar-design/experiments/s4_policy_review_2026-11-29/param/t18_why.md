# Why the t18 runs on param_iuac failed the team gate (design session, 29 Nov 2026)

Source: `analyse_t18.py` -> `analyse_t18.txt`, `t18_trials.csv`; configs from the copied env.yaml (A0s0).
18 evaluated runs (A0, A1, A2a, A2b, C_full, C_nostairs x 3 seeds; C_field not evaluated), team suite v1.2.2,
9,774 trials, 297 falls. Training code = part_train (Parth), run by GPU_Runner, 500 PPO iterations each (~1.1 h).

## 1. Where the falls are
| Test | Level (suite value) | Survival | In training range (suite flag) |
|---|---|---|---|
| push (velocity change, m/s) | 0.75 / 1.1 / 1.5 / 2.0 | 1.00 / 0.98 / 0.50 / 0.00 | yes / yes / no / no |
| slope (deg) | 10 / 20 / 25 | 0.94 / 0.65 / 0.54 | yes |
| stairs (m) | 0.05 / 0.08 / 0.10 | 0.56 / 0.61 / 0.89 | not stated |
| drop (m) | 0.05-0.2 / 2.0 | 1.00 / 0.00 | 0.2 and 2.0 no |
Flat, payload mass, payload CoM, friction, voltage, kt, kp, delays, rolling, obstacles, turns: 0 falls.
All stress falls happen at the "stress point" segment with command vx 2.0 m/s.

- The rule push (250 N for 0.1 s on 22.9 kg) is a velocity change of 250 x 0.1 / 22.9 = 1.09 m/s: survived in 98 %.
  The push falls are at 1.5 and 2.0 m/s, beyond the rule. The training push was a kick of at most 0.6 m/s per axis.
- The 2.0 m drop kills every run (it is far outside anything trained). Together with push 2.0 this alone makes the
  suite's gate False for every run: the gate failure says little about the rule tests.
- The real weak spots inside the rules: slopes of 20-25 deg (35-46 % falls, inside the training range) and small
  stairs of 5-8 cm (about 40 % falls; 10 cm does better than 5 cm, a sign that small steps are not detected as steps).

## 2. How they fall
- Termination: tilt 259, lane exit 31, base height 22, trunk contact 16.
- Falls are sideways: mean max roll 56 deg in falls vs 7 deg in survived trials (point-biserial r +0.79); pitch 31 vs
  7 deg (r +0.56). Lateral balance is the failure mode.
- Before a fall the legs work harder: front calf torque 0.68 of its limit vs 0.46 (r +0.18), thigh 0.92 vs 0.77,
  torque-saturated share 0.41 vs 0.27, calf joint speed 1.04 x its limit vs 0.82. Weak correlations each (r 0.1-0.2):
  saturation goes with falls but does not explain them alone.
- In training the lateral command range was only +-0.5 m/s, the roll-rate penalty tiny (ang_vel_xy -0.02), and the
  push kick +-0.6 m/s: little reason to learn strong roll recovery.

## 3. Problems that are not falls
- Calf joint limit touched in 86-90 % of ALL trials (falls and no falls alike, r -0.03): the knees ride on their joint
  limit almost always. A posture or limit-margin problem (default pose / action scale), and a gate and hardware risk.
- Standing dash (CORRECTED 29 Nov, after the agy review): the suite commands the dash at the run's own "max reliable
  speed" (`command_mode: mrs`). For 9 of 18 runs that speed was 0.25-0.5 m/s, so the dash was commanded at 0.25-0.5 m/s
  and the robot followed it. They did not fail to start. The other 9 had mrs 0.0, which the suite turns into an 8 m/s
  command (a suite fallback bug: mrs 0 -> 8 m/s, mrs 0.25 -> 0.25 m/s). At 8 m/s they reach 2.7-3.2 m/s mean progress;
  best C_full_s2 4.4 m/s (17.4 s per 100 m). So the low mrs itself (poor tracking in the sweeps) is the real problem.
- Self-collision is OFF in training (FACT, env.yaml: every robot `.*_collision` geom has contype 1, conaffinity 0, so
  MuJoCo makes no robot-robot contacts; the self_collision sensor and its -1.0 cost can never fire). Leg hits are
  untrained; only the FK `leg_barrier` proxy acts. Same issue as the superspeed carry-forward note (mjlab filter).
- 42 reward terms with weights from -750 (termination) to +4 (launch_speed). With so many terms the gradient is a
  tug of war; see the part_train review for each formula.

## 4. Was anything learned about the arms?
- Falls per run: 10-29 of 543 trials; seed spread inside one arm (A0: 13, 11, 29) is as large as the spread between
  arms (2.4-3.9 % falls per arm). No arm is distinguishable from another at 3 seeds: the experiment did not answer
  its own questions.
- End-of-training reward varies by seed from -17 to +34 in the same arm (C_full, C_nostairs, A2b): unstable.
- Only 500 iterations; the C arms end with larger velocity-tracking error (4.5-5.5 vs 2.9-3.4 for A arms).

## 5. What S4 takes from this
1. Train pushes at and above the rule (Delta v >= 1.1 m/s lateral, with payload), and lateral commands wider than
   +-0.5 m/s; reward roll recovery explicitly or terminate on roll (CaT style).
2. Slopes 20-25 deg and 5-8 cm steps need their own coverage in training and tests.
3. The standing start must be its own curriculum stage and test (60 % of the score starts from standing); our own
   tests must command the dash at a fixed speed, not at a measured mrs (the team suite's fallback bug).
7. Self-collision must be physically on in training (contype / conaffinity), or a geometric check must replace it.
4. Keep joint margins from limits (calf) as a hard constraint, not a soft penalty.
5. Fewer reward terms; seeds >= 3 and a statistical rule before calling an arm better (falls per run, 2-SE).
6. Our own gate must separate "rule-level" tests from "beyond-rule" tests, else every run fails for the same reason.

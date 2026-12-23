# Framework analysis (xfarm + envsuite) — 2026-11-04

Versions: xfarm ad6f0f0, envsuite v1.2.1 = bd8a903 (org moved the tag; adds unscored stress_stairs / stress_drop).

## Split of work
- envsuite: scenarios, physics, per-step logs, metrics, gate and ranking (doc sections 2–6).
- xfarm: orchestration (eval, orgcheck, check, export, Kaggle pool, publish), training hooks and
  per-iteration training metrics (doc section 1, `xfarm/train_metrics.py`).

## How the leaderboard really ranks (envsuite/selection.py)
Lexicographic, each criterion quantised by a tolerance:
1. Gate. Fails the WHOLE policy if, on any gate point (in-range stress points, in-range command-sweep
   points, both dashes), any of 3 seeds: survival < 1, self-collision or trunk contact, tilt >= 70°,
   torque > 80 % of available for > 0.1 s; or any NaN; or second-sim interface fail.
2. Robust speed = min over in-range stress points of mean(survival x speed). Stress runs at a FIXED
   2.0 m/s command, so it caps near 2.0; tol 0.05 -> good policies tie here.
3. MRS: chain over forward commands (cmd_sweep_flat < 2.0, then top_speed_fine 2.0 -> 4.0 by 0.1);
   a command passes if all seeds survive and |mean vx - c| / c <= 10 %; MRS = last command before the
   first failure. tol 0.1.
4. Degradation = 1 - mean over axes of retention beyond training range. tol 0.02.
5. Dash 100 m time, run AT the MRS. tol 0.5 s.
6. Hardware load index (torque rate, action rate, slip, peak force vs HW_REF). 5 % tol.
7. Tie-break: nominal top speed, then CoT.
The 0–100 `score` (the 61.8 / 47.4 numbers) is reported but does NOT rank.

## Consequences for us
- Speed tracking precision decides the ranking (MRS) AND the dash speed (dash runs at MRS).
  HIM s3 + mirror reached 2.85 m/s at a 4.0 command -> undershoot breaks the MRS chain.
- One fall at one in-range point on one seed = gate fail. Robustness first, then accurate speed.
- Judging: 25 % hidden sim, 60 % real 100 m dash, 5 % novelty, 10 % report.
- Wheel no-slip speed at 40 rad/s cap ~3.4 m/s; dash speed term normalised by 5.0.

## Gaps vs the team doc
- Second simulator: stub (interface check only), no second physics.
- tau_avail: linear DC-motor placeholder, not a measured curve.
- Stress axes at fixed 2.0 m/s (doc: fraction of MRS); pushes are instantaneous velocity changes;
  observation delay rounded to 20 ms.
- Turning and composite are not gate points.
- Velocity estimate and latent are logged only if the policy exposes them (our TorchScript exports do
  not -> estimator bias cannot be measured yet).
- Training metrics hook only wraps rsl_rl OnPolicyRunner; custom PPO (Aux-PPO) is not covered.
  Explained-variance health band is 0.5 (doc says 0.8).
- Mean over 3 training seeds is not automated.

## Existing v1.2.1 results through the ranking (auxppo_stageA, him_s1)
| | Aux-PPO stageA | HIM s1 |
|---|---|---|
| score (does not rank) | 61.8 | 47.4 |
| gate | FAIL (103 reasons / 125 points) | FAIL (108) |
| main gate reasons | torque > 80 % for > 0.1 s; self-collision | torque; falls on 20–25° slope; tilt; self-collision |
| robust speed | 0.77 m/s (falls on 25° slope) | 0.0 |
| MRS | 3.4 (plateaus at 3.05 m/s; 10 % rule lets 3.4 pass) | 0.0 (overshoots 0.25–0.75 by > 10 %) |
| dash at MRS | all 6 runs exit the lane: yaw drift 60°, 2.5 m lateral after 21 m; self-collision 3.5 s | all 6 fall (tilt > 70°) at 5.0 fallback |
| degradation | 0.014 | 0.39 (delays, push, obstacle) |

Torque gate mechanism: wheel motor curve tau_avail = 14 N·m x (1 − ω/45 rad/s). At 3 m/s
(~35 rad/s) only ~3 N·m is left, so any propulsive torque is > 80 %. In top_speed_fine, wheels sit
> 80 % for ~78 % of the time at >= 3.0 m/s (0–2 % at 2.0–2.5). Effect: with this placeholder
curve, a gate pass needs MRS (= dash speed) where wheels are not near no-load speed, i.e. below
~3 m/s on wheels alone. Higher speed needs leg-assisted propulsion or lower wheel torque.
Question for the team: is the linear curve right (organiser data), since it decides the gate?

## Verification layer 1 — ranking rules vs the team doc section 5 (envsuite/selection.py)
Legend: MATCH / DEVIATION (code differs from doc) / DESIGN RISK (matches doc but can mislead).

Gate
- MATCH: survival < 1, tilt >= 70°, NaN anywhere, second-sim fail.
- DEVIATION (lenient): self-collision / trunk contact only checked on gate points; doc says "any".
- DEVIATION (interpretation): "torque > 80 % for more than a moment" = longest contiguous run of ONE joint
  above 80 % > 0.1 s (metrics_v12.py:116). Reasonable, but the threshold is the code's choice.
- DEVIATION (strict): both dashes are gate points, and lane exit counts as survival 0. A policy that never
  falls but drifts out of the lane fails the gate (Aux-PPO). Doc's gate says survival inside the
  training range; the dash runs at MRS, not a training-range point.
- DESIGN RISK: command-sweep gate points = commands within the policy's command limits; limits come
  from deploy.yaml if present, else suite default 5.0 / 0.5 / 1.0. Both scored runs used the default
  (no limits in deploy.yaml). A deploy.yaml with a lower vx_max removes high-speed sweep points from
  the gate (and lowers the dash fallback). Legit lever, but it must match what we really claim.
- DESIGN RISK: second simulator is a stub, so that gate line always passes.

Robust speed
- MATCH: min over in-range stress points of mean over seeds of survival x max(0, mean vx).
- DESIGN RISK: stress command fixed at 2.0 m/s -> ceiling ~2.0; one fall on the 25° slope (inside
  the doc's 0–25° range) drops it to that point's value (Aux-PPO 0.77).

MRS
- DEVIATION (strict): doc = fine sweep only (2.0 -> 4.0). Code prepends cmd_sweep_flat forward points
  0.25 ... 1.75 to the chain. A 10 % relative error at 0.25 m/s is only 0.025 m/s, so a small
  low-speed overshoot gives MRS 0 (HIM s1: +13 % at 0.25, +11 % at 0.5).
- DEVIATION (lenient): "speed error" = |mean vx − c| / c (bias of the mean), not mean absolute error;
  an oscillating policy can pass.
- DESIGN RISK: 10 % band lets a plateau pass: Aux-PPO plateaus at 3.06 m/s, so 3.4 passes
  (err 0.0998) and the dash is then commanded at 3.4, which it cannot reach.

Degradation
- MATCH in intent: 1 − mean over axes of retention beyond the training range.
- DEVIATION (minor): area under the curve approximated by the plain mean of points (unequal spacing,
  e.g. 15 / 20 kg, 60 ms, ignored); retention clamped to [0, 1].

Dash
- MATCH: 100 m time ranks. Heading / lateral drift reported, not ranked. Payload dash not ranked.
- DESIGN RISK: one seed not crossing -> time None -> worst possible key.
- If no MRS exists the dash runs at vx_max fallback (5.0 m/s) — HIM s1's dash ran at 5.0 and fell.

Hardware load
- MATCH in content (leg / wheel torque rate, action rate, slip, peak contact force).
- DESIGN RISK: normalisers HW_REF = 500 / 500 / 1.0 / 0.3 m/s / 500 N are arbitrary; peak contact
  force dominates (Aux-PPO 744 N -> 1.49 alone).

Tie-break: MATCH (top speed = max mean vx over fine-sweep points where all seeds survive; nominal CoT).
Across seeds: NOT IMPLEMENTED (training_seeds None).

Quantisation (rank_key): floor(x / tol) bins, not a true tolerance. Two policies 0.002 m/s apart can
land in different bins (1.949 vs 1.951 with tol 0.05) while 0.049 apart can tie.

## Verification layer 2 — recomputed from raw 50 Hz logs (Aux-PPO stageA, 516 runs)
Checker: scratchpad verify/recompute.py.
- Torque ratio = |tau| / tau_avail: 0 mismatches. Longest > 80 % run: 0. Survival: 0. Tilt: 0.
  Mean forward speed (last segment, measured window): 0. MRS chain: 3.4 = reported. -> arithmetic correct.
- Terminations: 508 timeout (survived), 6 lane_exit (all dashes), 2 tilt (25° slope).
- Which joint trips the torque gate: front-left wheel in 360 runs; other wheels 18; hips/thighs 9 (only on
  turn-in-place commands).
- At 1.5–2.25 m/s the trip happens at t ≈ 1.0 s = the start-up acceleration (0.14–0.38 s above 80 %).
  At 2.5–3.0 m/s it is steady cruising (1–8 s above 80 %).
- At steady 2.0 m/s the FR wheel pushes 0.15 N·m while the others push 1.1–1.5 N·m: the policy drives
  unevenly; FL does the most work and saturates first.
- IMPORTANT model choice: available wheel torque = 14 x (1 − ω / 40), because apply_hw_limits
  (sim.py:43) turns the 40 rad/s hardware speed CAP into the motor's NO-LOAD speed (deploy says 45).
  So torque available falls to 0 at 40 rad/s (≈ 3.35 m/s with the measured 0.0837 m wheel radius).
  At 3.0 m/s only 1.47 N·m is left per wheel. -> To check in layer 3 against organiser motor data.

## Verification layer 3 — physics numbers vs the organisers' robot files
Source: dark/pulsar_loco/mjlab/assets/dhav1w/dhav1w_constants.py and xmls/dhav1w.xml.
- Organisers: WHEEL_NO_LOAD_SPEED = 45 rad/s ("zero-torque intercept ... not reachable");
  WHEEL_MAX_SPEED = 40 rad/s ("the speed the wheel actually reaches"; 40 x 0.086 m = 3.44 m/s).
  Wheel damping 0.0339 is DERIVED so that free spin balances exactly at 40 rad/s with the 45 curve:
  14 (1 − 40/45) = 1.556 N·m = friction 0.2 + 0.0339 x 40. Training actuators use velocity_limit 45.
- envsuite (sim.py:43 apply_hw_limits + suites.py:59 HW_VELOCITY_RADS wheel 40): sets the DC-motor
  no-load speed to min(45, 40) = 40, and sim.py:493 clips the APPLIED torque with that curve.
  -> BUG (mismatch with the organisers' model). The 40 is a reached speed, not the zero-torque point.
- Effect, free-spin balance 14 (1 − ω/v_nl) = 0.2 + 0.0339 ω:
  organisers (45): ω = 40.0 rad/s = 3.44 m/s.  envsuite (40): ω = 35.9 rad/s = 3.09 m/s.
  Aux-PPO plateaus at 3.06 m/s in envsuite -> the plateau is this ceiling, not the policy.
  Torque left at 3.0 m/s (34.9 rad/s): organisers 3.14 N·m, envsuite 1.79 N·m (gate 80 % = 1.43).
- Legs: hip 19.0315 vs cap 19.0, calf 9.51575 vs 9.5 -> negligible.
- Wheel radius 0.086 m (XML); effective rolling radius measured from logs 0.0837 (slip / contact).
- Lane exit: dash lane ±2.5 m (5 m wide) — reasonable; Aux-PPO's exit is a real heading-drift failure.
Fix to propose to the envsuite owner: keep the wheel no-load speed at the contract value (45) in the
motor curve; apply the 40 rad/s cap only to the wheel velocity targets (already done in the same function).

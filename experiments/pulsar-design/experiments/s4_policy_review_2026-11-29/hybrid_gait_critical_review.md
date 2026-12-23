# Critical review: Ajhithesh's hybrid_gait release (29 Nov 2026)

Sources: Codex read-only review `codex/hybrid_gait.md` (every claim with file:line), checked by the design session against
`ARCHITECTURE_AND_TRAINING.md`, `README.md`, `final/deploy.yaml`, `results/*.txt`. Organiser files were removed before review.

## His claims vs what the repo proves
| Claim (his message / README) | What the repo shows |
|---|---|
| 9.8 m/s top speed (old 9.1) | Only a README claim, "ideal" physics (s2r off). No trace or log for it. The three nominal logs (older `J_L23c`) peak at 7.29 / 8.04 / 8.53 m/s and all fail his own 9 m/s gate. |
| "upgraded to new torque curves" | deploy.yaml still declares dc_motor 40/40/80/14 N m, 19/19/9.5/45 rad/s. The P50 curve used in training is not in the repo. Organiser leg curve (23 Nov) and new braking curve not shown anywhere. Cannot verify. |
| core gait is learned, sim2real part learned | True for the 6 actors (MLPs, one TCN, one RMA-style lateral net). But 9 hand-written stages sit around them and decide speed caps, gears, stairs, pushes, yaw, payload. |
| push recovery: sidesteps with the push | Hand-written `PushStep2`: when gyro wx and gravity change pass thresholds, it overwrites the vy command to -sign(wx) x 0.5 m/s for 1 s. Only below 2.6 m/s and with a 3.5 s cooldown after fast driving. Not learned (the actors were trained with pushes, the trigger is a rule). |
| sim2real env with delays, IMU bias, physics | Exists (`scripts/bench/s2r.py`): realistic / nominal / hard profiles, numbers in table below. He says it is "vibecoded": values are guesses, not measured on the robot. |
| soft football pitch, mud, sand | Exists (`scripts/terra/terra.py`, Bekker-Wong style). Evaluation only; parameters fixed per preset, many marked "guessed". Not shown that training used it. |
| 7 videos | Not in the repo. |
| reproducible | No trainer, no reward code, no exporter, no specialist checkpoints, no training logs. final.pt cannot be rebuilt: fails the endterm reproducibility rule as it stands. |

## The 9 stages (outer to inner) and the 6 networks
1. StairRouter: forward kinematics finds a step (front-rear wheel height > 7 cm for 10 ticks, or blocked, or heading stall) and crossfades to the stair net.
2. PushStep2: push sidestep rule (above).
3. PitchFF: P-controller on pitch adds leg offsets below 6 m/s (gain 8, clip 0.6).
4. PayloadCap: at standstill, calf tracking error > 0.21 rad = "heavy", caps vx at 7 m/s.
5. YawKit: gyro-bias and tilt calibration at standstill (needs ~2 s still), PI heading hold.
6. Guard2: roughness from gyro/gravity peaks caps speed from 11 down to 4.5 m/s, brake holds.
7. Smooth + lateral gear: command slew, lateral/turn net (teammate RMA lowb8) below 2.5 m/s.
8. GearRough: sprint TCN above 8 m/s, back below 7 or when rough.
9. GearSwitchLoad: roll MLP below 3.2, mid MLP (light or heavy chosen by stage 4-like detector) above.

Networks: roll, mid-light, mid-heavy, stair (each MLP 360-512-256-128-16, 351k params), sprint (MLP + 25-frame TCN,
408k), lateral (RMA adaptation encoder + MLP, 259k). Mirror averaging doubles the first three. 3.4 M stored weights;
all branches run every tick even at zero weight (Pi latency not measured).

Training (from docs only): PPO (rsl-rl, mjlab), 512-256-128 ELU, lr 1e-4, gamma 0.995, warm-start chains
(R1->R5->R6b->R7, L13b->sf_L22->sf_L23 at 300 iterations each), privileged critic (17 extra s2r features), symmetry loss,
S2R curriculum 0.7->0.85->1.0, pushes 100-300 N, payload 5-12 kg in half the episodes, terrains flat/grass/bumps/wave/
slope10/obstacles. Rewards: tracking exp, convex speed bonus, 4-wheel contact in the rolling band, yaw tracking (w 5),
heading drift, launch / brake pitch, posture, hip splay, leg clearance, push yield. Most weights not given.

## Risks found (detail and file:line in codex/hybrid_gait.md section 9)
- Real slope at start gets absorbed into the IMU calibration (thinks the field tilt is mounting error).
- Payload detection needs 1.5 s still; the dash test gives 0.5-1 s: a launch can be classed "light" and skip the cap.
- Episode reset = "last action all zero"; a single NaN output (harness sets zeros) resets every estimator mid-run.
- Roughness cap can release when the stick drops slightly (7.52 -> 7.49).
- Hip action scale in the docs (0.25) differs from the file (0.125); yaw formula differs too.
- Local fall check uses combined tilt and lane exit only; leg-leg hits are not counted.
- Many hard switches (6 actors, private action histories): each handover is a place for a jerk; the "single policy"
  question is answered by the user (switching inside one file allowed).
- Torque logging in his rollout uses the new target, not the applied one: his COT / saturation numbers can be wrong.
- Yaw at 5 and 8 m/s fails in all his own nominal logs (ratio 0.10-0.48); stairs: 2 falls of 5.

## How it will do in sim and on the real robot (our judgement, to be tested)
- Hidden sim test: likely strong top speed if the eval actuator matches his P50 curve; unknown if the organisers'
  new torque and braking curves differ. Must be run in the organisers' evaluator with the new curves before any belief.
- Real 100 m dash: the risks are start calibration on grass, traction on soft ground, sprint-gear handover at 7-8 m/s,
  and Pi timing with all branches running. Nothing in the repo is measured on hardware.

## How to be sure (tests to ask for)
1. Organisers' evaluator, new torque + braking curves, released hash, 3 speeds and full stick.
2. Our S3 harness (garuda) on hybrid_gait as a 10th policy: same grids, noise on, 0-fall edges.
3. His nominal/hard s2r profiles re-run on the released hash (logs are for older checkpoints), seeds 0-8, plus
   payload 10 kg with total-CoM +-7/+14 cm and a 250 N push at speed.
4. Pi 4 latency: median and 99th percentile per tick with all branches.
5. Ask him for: trainer + rewards + exporter + stage checkpoints + logs (reproducibility), the 9.8 m/s trace, the videos.

# RMA policy results (10 Nov)

## Deliverable
`autoloop/export_auto8_it1200_r0/final.pt` (TorchScript, soft-start ramp off) + `deploy.yaml` in the same folder.
Source: run `auto8` (2250 PPO iterations, warm start from `c4_lateral`, RMA9 task, full benchmark randomisation),
checkpoint 1200, phase-2 adaptation 300 iterations. The RMA checkpoint form is `autoloop/cands/auto8_it1200/`.

## How it was judged
`scripts/gate_score.py` runs the benchmark gate in the evaluator's CPU MuJoCo (63 cases): flat command sweep (forward,
backward, sideways, yaw, combined), uneven ground, 8 cm stairs, payload / CoM / friction / push (up to 270 N = 1.2 m/s),
observation delay, and one-at-a-time hardware gaps at their benchmark training-range extremes (supply voltage, torque
constant, leg gain, derivative gain, command delay, rolling resistance, joint friction / damping, rotor inertia, link
mass, wheel radius). Gate fails on any self-collision, trunk contact, tilt >= 70 deg, torque > 80 % of available for
more than 0.1 s, NaN, or a fall. Forward commands above the declared range (3.5 m/s) are reported, not counted.

Result: 0 of 63 failures (the TorchScript export and the checkpoint agree), all 10 sideways/yaw commands tracked.

## Trained against (RMA9, `R9_DR=1`)
Payload -1..12 kg, CoM +-7 cm / -3..14 cm, supply voltage 0.85-1.05, torque constant 0.9-1.1, kp 0.9-1.1, kd 0.75-1.25,
wheel loop gain 0.7-1.3, command delay (legs 0-40 ms, wheels 0-20 ms), observation delay 0-20 ms, friction 0.04-1.5,
pushes up to 1.2 m/s every 1-1.5 s, joint friction (hip/thigh 0.05-0.4, calf 0.1-0.8 N m), joint damping x0.5-2, rotor
inertia x0.8-1.2, link mass x0.9-1.1, wheel radius +-2 % per wheel, rolling resistance (emulated as 0.04-0.4 N m wheel
joint friction; wheel contact is condim 3 in mjlab), terrain roughness 0.5-10 cm and slopes to 26.7 deg. Self-collision
and leg-crossing are hard terminations plus penalties.

## Known gaps
- Speed: saturates near 2.4-2.5 m/s for any forward command (3..7 m/s commands are safe but not followed).
- Forward 0.5 m/s reads 0.44 (12 % low; benchmark window is 10 %), so "maximum reliable speed" scores 0.0.
- Stairs: stands at the step, does not climb.
- Not trained or not testable here: IMU bias, torsional friction, slopes in the evaluator (no scene token).
- Scorer is an approximation; the official `envsuite` suite is not installed on this machine.
- Late-training drift: final checkpoints of long runs are worse than middle ones (auto8 final stumbles at 5-7 m/s
  commands), so always sweep intermediate checkpoints (`scripts/ckpt_sweep.py`).

## Other candidates (all in `autoloop/`)
| folder | trained under full randomisation | gate | sideways/yaw tracked |
|---|---|---|---|
| export_auto8_it1200_r0 | yes | 0/63 | 10/10 |
| export_auto7_r0 | yes | 0/63 | 9/10 |
| export_e1_it800_r0 | yes | 0/63 | 9/10 |
| export_d1_r0 | yes | 0/63 | 4/10 (weak yaw) |
| export_c4_r0 | no (partial) | 0/63 | 10/10 |
| export_c2_r0 | no (partial) | 0/43 (older scorer) | 6/10 |

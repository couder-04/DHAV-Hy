# dark-alt: alternative policy

A second policy for the 16-joint wheeled quadruped, next to the main submission. It is the same network shape and
runs the same way (one TorchScript file, 600 observations in, 16 joint commands out, 50 times a second, GRU state
kept between calls), and it is trained from the main submission's weights.

What it adds over the main submission: it **strafes and turns**, and it **no longer falls when the command changes
during a sprint**. What it gives up: a little top speed, and it drifts sideways on the 100 m dash.

## Files

| Path | What |
|---|---|
| `submission/final.pt` | the policy (TorchScript) |
| `submission/final_weights.pt` | the same weights as a plain `state_dict` |
| `submission/deploy.yaml` | deploy config (same observation layout and action scaling as the main submission) |
| `submission/agent.yaml` | architecture and training summary |
| `training/fast_aux/` | network code (`model.py`) and the DAgger trainer (`train_dagger.py`) |
| `training/make_teacher6.py` | builds the teacher from four networks, chosen by the command |
| `training/train_dagger.sh` | the run that produced `final.pt` (round 8) |
| `training/weights/teacher_v6C.pt` | the teacher used (variant C) |
| `training/weights/init_student.pt` | starting weights: the main submission's policy |

## Measured in the evaluator's physics

Same tests for both policies: the evaluator's 92-run command battery (flat, uneven ground, stairs, never reset
between runs), the 100 m dash at full stick, command switches while moving, payload and push tests.

| | this policy | main submission |
|---|---|---|
| Falls / leg contacts, 92-run battery | **0 / 0** | 0 / 0 |
| Safety gate | pass | pass |
| Average speed, 6–8 m/s commands | 6.87 m/s | 6.97 m/s |
| Top speed | 6.89 m/s | 6.99 m/s |
| Sideways tracking error | **0.40 m/s** | 0.90 m/s |
| Turning tracking error | **0.39 rad/s** | 1.16 rad/s |
| Falls when the command changes while moving | **0 of 8** | 6 of 8 |
| 100 m dash time | 15.7 s | 15.3 s |
| 100 m dash sideways drift | 22.5 m | 5.2 m |
| Payload tests, falls | 5 of 6 | 5 of 6 |
| Push tests, falls | 1 of 5 | 1 of 5 |
| Leg contacts in robustness tests | 2 | 5 |
| Longest joint run above 80 % torque | 1.65 s | 1.66 s |

## How it was built

1. **Teacher.** Four networks run side by side every step, and the output cross-fades to the one that suits the
   command (`make_teacher6.py`, variant C):
   - straight sprint (forward 4.5 m/s and up): an evolution-strategies-tuned conv + GRU sprint network;
   - just after a sprint, and fast turns: a network that brakes from 6 m/s safely;
   - sideways or turning commands: a network that strafes and turns (sideways capped at 0.5 m/s);
   - everything else: the Aux-PPO policy at iteration 1700, forward capped at 3.5 m/s.
2. **Student.** One conv + GRU network, started from the main submission's weights, learns the teacher by DAgger
   in the evaluator's CPU MuJoCo (2 kHz, evaluator motor model): student and teacher take turns driving, and the
   teacher labels every step. Data: the evaluator's command battery, the test suite's scenarios, dashes and command
   switches while moving, with random ground friction and a torque penalty shaped like the safety rule.
3. **Selection.** Every round was checked on the full test set above; round 8 is this policy.

## Known issues

- **Dash drift.** On the 100 m dash it drifts about 22 m sideways. This comes from the sprint teacher, which the
  student copies at high speed.
- **Stairs.** It does not climb the 8 cm stairs; it stops safely at the first step.
- **Payload.** With 10 kg it falls in 5 of 6 tests.
- **Torque.** At top speed a joint stays above 80 % of its available torque for up to 1.65 s.

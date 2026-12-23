# Fast policy (forward driving and the 100 m dash)

`final.pt`, `deploy.yaml`, `agent.yaml`: the sprint policy that does all normal driving in the combined submission.
On its own it cannot strafe (a 0.5 m/s sideways command gives 0.00 m/s) and it does not climb steps of 10 cm or more.

## How it works

One TorchScript file with a learned part and a hand-written part, run 50 times a second on the standard
360-input observation (6-frame history of command, gyro, gravity, joint positions, joint velocities, last action, pose command).

- **Learned actor.** MLP 512-256-128, ELU, trained with PPO, then fine-tuned with RL for sprinting. On 22 Nov it got
  30 more PPO iterations on an infinite flat plane at a 1 ms physics step (`t26_j` checkpoint 90). The earlier fine-tunes
  ran at 5 ms on a tile grid whose edge the robot reached at speed; see the T26 experiment record.
- **Gait generator (CPG).** An open-loop phase oscillator gives each leg a trot or gallop offset. Its output is added
  to the actor's action. A launch latch handles the standing start.
- **Command conditioning.** A heading hold integrates the gyro yaw rate while you are not steering and feeds a
  correction into the yaw command. Above 4.0 m/s the forward command is stretched by 1.2, capped at 6.8 m/s.
  Reverse, sideways and yaw commands are clamped to the trained ranges.
- **Speed-scheduled stiffness.** Above a speed reference of 4.0-5.2 m/s the joint targets are rescaled so the thigh and
  calf act as if kp were 43 and 58 instead of 40. Standing keeps kp 40.
- **Bounded cruise lunge.** Above 6.4 m/s, in calm cruise, it briefly cancels part of the thigh and calf damping
  (virtual -0.25 / -0.10 kd), adds wheel speed and command. Each burst lasts 0.36 s, at most 8 per run, the first 0.6 s
  into calm cruise, with a 0.8 s cool-down (until 22 Nov: 4 per run, 1.0 s, 1.1 s; that file is in git history and
  inside `candidates/F3v11_lat_stair_desc`).
- **Gains** (`deploy.yaml`): kp 40 on every leg joint; kd hip 1.15, thigh 0.2, calf 0.05, wheel 0.9.

The policy is stateful (gait phase, speed reference, heading integral, lunge counter) and exposes `reset()`.

## Measured alone (organisers' physics, no reset between runs)

| Test | Result |
|---|---|
| Driven 100 m, 6 runs | 15.92-16.26 s (median 16.04), peak 7.51 m/s, sustained 6.63-6.84 m/s |
| Organisers' 39-run battery | 0 falls, top speed 6.557 m/s |
| Standing pushes 250 N / 0.1 s | 0 of 78 falls |
| Command switches, stops | 0 of 30, 0 of 4 falls |
| Driven 100 m with 10 kg | 20.86 / 21.24 s, 0 falls |
| Stairs, 8 cm risers | climbs at 3 and 7.5 m/s commands (slowly, about 0.8-1.3 m/s) |
| Stairs, 12 cm risers | stuck at the first step at 1.2 and 3 m/s; falls on impact at 7.5 m/s |

Torque: at full speed at least one joint is above 80 % of its limit for most of the dash.

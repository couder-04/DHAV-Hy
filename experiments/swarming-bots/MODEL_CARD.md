# Model card

A single neural network that drives the 16-joint wheeled quadruped. One TorchScript file (`final.pt`), 360 observations
in (a 6-frame history of commands, gyro, gravity, joint positions and velocities, last action), 16 joint commands out,
50 times a second. Inside the one file are six small networks (low speed, mid speed, high speed, lateral, stairs, vest)
and the switching between them; the whole thing is exported as a single module with no outside code at run time.
`final.pt` sha256 `30d4af60de99cf5e200d15ce0afa3780d3add0089ebad25877dad6d8df777e3c`.

## Deploy

`deploy.yaml` declares a forward command range of -1.5 to 11 m/s, sideways and turn commands of +-0.5, and the
evaluator's motor limits and damping. The history is 6 frames; the module clears its internal state on `reset()`.

## Measured in simulation (MuJoCo, evaluator physics, quick battery, 1 seed)

| Test | Result |
|---|---|
| 100 m dash, full stick, no steering, no delay | no fall; 7.95 m/s over 100 m (12.4 s), peak 9.4 m/s, 1.2 m sideways |
| 100 m dash, 20 ms command delay, steered | no fall; 7.76 m/s over 100 m (12.7 s), peak 9.2 m/s, 0.09 m sideways |
| Wet football grass, 20 ms delay | no fall; 43 m covered, mean 3.3 m/s, peak tilt 34.5 degrees |
| 40 ms command delay, flat | no fall; mean 2.9 m/s, peak tilt 34.5 degrees |
| Re-gear 7 - 2 - 7 m/s | no fall; mean 4.7 m/s, recovered in 1.7 s |
| Spin turn | no fall; peak tilt 8.6 degrees |
| Hidden simulator stress | no fall; peak tilt 36.8 degrees |
| Self-contact | 141 sub-steps in 3 of 7 scenarios (wheel against the same-side wheel); no trunk or hip/thigh ground contact |
| Re-start parity | two consecutive episodes give identical actions |
| Latency (x86, one thread) | mean 0.41 ms, p99 0.66 ms; about 4 ms p99 on a Raspberry Pi 4B estimate (6x) |

All seven scenarios exceed the 90 % torque-saturation gate for more than 0.1 s (longest 4.5 s, in the 40 ms delay run).

## Known limits

- Torque is saturated for long stretches at speed; the leg-only gate also fails in four of seven scenarios.
- Unsteered, the 100 m dash drifts about 1.2 m sideways.
- Wheel-against-wheel contact on the same side shows up during the steered dash and on wet grass.
- Only one seed and a quick battery have been run; the full suite has not.

## How it was built

Six sub-networks trained with PPO on the evaluator-compatible MuJoCo model (1 kHz physics, 50 Hz control, DC motor
model), then flattened into one module with smoothstep blending between speed bands, a self-collision barrier on the
legs, and left-right mirror averaging on the low and mid speed networks.

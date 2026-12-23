# sim2real — wheeled-quadruped policy (flagship: beta6)

One TorchScript file drives a 16-joint wheeled quadruped (12 leg joints + 4 wheels, about 23 kg) from a joystick command.

| File | What it is |
|---|---|
| `final_fast.pt` | **Deploy this one.** beta6 frozen and optimised: the same policy (max action difference 4e-6), about 2.3x faster |
| `final.pt` | beta6 as built (reference) |
| `deploy.yaml` | observation/action layout, joint order, gains, command limits (`vx_max` 8.0 m/s) |
| `rpi_bench.py` | times both files on the Raspberry Pi: `python3 rpi_bench.py` (needs torch + pyyaml) |
| `NOTES.md` | build recipe and full test log |

## What is inside the policy (50 Hz)
- **Inputs:** IMU angular velocity, projected gravity, joint positions and velocities, last action, command (vx, vy, wz); 6-frame history (360 values).
- **Outputs:** 12 leg position targets and 4 wheel velocity targets.
1. **Low-speed network**: an RL (PPO) policy for walking, turning, steps and push recovery below about 4.4 m/s. It was fine-tuned from our `part_train` C_full_s2 base, with our measured motor curve and motor/gain/latency randomisation.
2. **Dash gait**: a tuned rhythm generator (19 parameters) for the full-stick sprint, up to about 8 m/s.
3. **Speed switch**: hands over between the two, with a 1.5 s blend in each direction.
4. **Heading hold**: a small PI correction so the robot runs straight at speed.
5. **Stop logic**: after the stick is released, wheel braking torque is capped at 2.5 N·m so the robot stays under its 6.7 m/s² pitch-over limit, and the stand pose waits until the robot has really slowed.

## Results (MuJoCo, measured actuator model)
| Test | Result |
|---|---|
| Full acceptance suite (v1.2.2) | gate **PASS**, score 63.3, robust speed 1.61 m/s, max reliable speed 3.5 m/s, 0 self-collisions |
| 100 m standing-start dash at full stick, real wheel spec (40 N·m, 40 rad/s) | median **17.2 s** |
| Falls, 400 random runs (friction 0.3–1.0, payload −2 to +5 kg, motors 85–100 %, 0 or 5 ms extra delay) | about 7 % overall; about 2–3 % on grass/marble friction (≤ 0.7) |
| Where falls happen | all in the stop after 100 m, none during the dash |
| Stop distance from top speed | about 4 m median, up to 9 m on low grip |
| Inference, 1 laptop core | `final_fast.pt` 2.2 ms mean / 3.8 ms p99 (`final.pt` 5.1 / 7.3 ms) |

## Improvements, release by release
| Release | Change | Effect |
|---|---|---|
| beta4 | Non-learned heading (yaw) controller added on top of the speed switch | Holds a straight line at 4–7 m/s (yaw ratio 0.72–1.17) |
| beta5 | Lane/heading wrapper with clamp-aware yaw trim, burst-torque clamp and a full-stick dash floor | First stack to pass the full suite gate (score 63.38, 0 self-collisions) |
| beta6 | **Handoff blend from fast gait to network: 0.3 s → 1.5 s** | The network no longer takes over at about 4.6 m/s and tips the robot forward. This was the root cause of beta5's post-dash falls |
| beta6 | **Wheel braking torque capped at 2.5 N·m after stick release** | Deceleration stays under the 6.7 m/s² pitch-over limit (COM lever 0.244 m over height 0.358 m) |
| beta6 | **Stand-hold delay** that scales with recent speed | The robot doesn't drop into its stand pose while still moving; wheel speed under-reads ground speed in the gallop |
| beta6 | **`final_fast.pt`**: frozen and optimised TorchScript | 2.3x faster inference, so less control-loop delay on the Pi; outputs identical to 4e-6 and suite gate still passes (63.29) |

beta5 against beta6, with the real wheel model: beta5 fell in every real-wheel dash test tried; beta6 falls in about 7 % of 400 random runs, with the same suite score and robust speed.

## How sim2real was tested
- **Physics audit of the dash and stop** (not just the suite, which only stresses about 2 m/s). Each step logs wheel spin, contact slip, friction use, normal force, mechanical power and deceleration. Findings: the dash is a gallop with no wheel down 30–35 % of the time, peak normal force 3.6x body weight, about 680 W mean mechanical power, and wheel spin up to 51 rad/s.
- **Real wheel actuator model**: 40 N·m, usable to 40 rad/s, tapering to 0 drive torque at 45 rad/s, in place of the simulator's placeholder 14 N·m.
- **Random-condition testing**: 400 runs per candidate over friction, payload, motor strength and control delay, run on two machines (x86 and ARM) so floating-point differences act as an independent second sample. Single runs proved chaotic: changing nothing but a constant recomputation can turn a clean stop into a flip, so only fall rates are reported.
- **Latency sweep**: delays of 5–20 ms. This set the ≤ 5 ms loop-delay budget.
- **Surface split**: falls are concentrated on grippy ground. Grass and marble friction (≤ 0.7) is the low-risk case.
- **Rejected after testing**: swarm-generated brake variants (+67–73 % more falls), lower brake caps (no change), stand-hold changes (0.3 is worse), a faster 0.3 s handoff variant (more latency-sensitive).

## Running it on the robot
- Run at a fixed 50 Hz. Read the IMU and joints **immediately** before inference and send the command immediately. Extra loop delay above about 5 ms raises the fall rate in the stop (10–15 ms: about 1 in 3 in testing).
- For the dash, use **full stick** (vx = 8 m/s). Partial stick at 5–6 m/s is less tested.
- Stopping from top speed regenerates about 600 W, so check the battery's over-voltage cutoff.
- Run `rpi_bench.py` on the Pi first. The p99 should be well under 20 ms.

## Known limits
- On grippy ground (friction above 0.7) the stop falls about 12 % of the time in simulation.
- An experimental stop observer (0 falls in 400 random stops) is not included, because it fails the payload-dash scenario of the suite. Work on it continues.

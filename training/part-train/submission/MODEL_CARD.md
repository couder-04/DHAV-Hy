# Model card

A single TorchScript policy (`final.pt`) for the 16-joint wheeled quadruped: 360 observations in (a 6-frame history of commands, gyro,
gravity, joint positions and velocities, last action), 16 joint commands out, 50 times a second.
`final.pt` sha256 `c6f12bae609add71eb72514b13fd799a0f44f88c2d247cfef99d30770d519487`,
`final_weights.pt` sha256 `397ee649b7f8ad9060981a16dc21bbb73fdfc4883d3f97aa86853aa9c32b500d`.

## What it is

One policy, packaged entirely in `final.pt`, made of a **learned part** and a **non-learned part**:

- **Learned:** a 4-layer MLP actor (`420 -> 512 -> 256 -> 128 -> 16`, ELU, `381,840` parameters, `t18_C_fields0`), trained with PPO (`gamma = 0.995`) over `lin_vel_x in [-0.5, 8.0]` m/s with CPG-gated launch transition rewards, closed-loop wheel-lead launch pacing, quadratic (`p = 2`) smoothness scaling, and straight-line lateral/yaw drift penalties.
  `final_weights.pt` holds these actor weights (the actor's state dict).
- **Non-learned:** a stateful CPG gait generator with closed-loop launch wheel-lead capping (`wheel_lead: 1.2`, `b_max: 5.0`, `accel_launch: 7.0`, `v_release: 2.5`) whose output is added to the actor's action, and a small conditioning layer on the command input (heading hold, speed shaping, launch and turn/stop input guards). Nothing is imported at run time.

The policy keeps state between calls (gait phase, amplitude, speed reference, launch latch, heading integral), as declared under `stateful:` in `deploy.yaml`;
reset it between episodes.

## Deploy

`deploy.yaml` (`schema_version: 2`) declares the 50 Hz (`policy_dt: 0.02`, `decimation: 4`, `sim_dt: 0.005`) contract, 6-frame `term_major_oldest_first` observation layout (`360` dims), and forward command range `lin_vel_x: [-0.5, 8.0]` (`vx_max: 8.0`, `cmd_cap: 8.0`, `b_max: 5.0`, `wheel_lead: 1.2`).
Position gains kp 40 on all leg joints; damping kd 1.0 on leg joints and 0.5 on wheels. Motor limits (`[40, 40, 80, 14]` Nm), scales and clips are unchanged.
Single-thread PyTorch step time (`torch.set_num_threads(1)`, 10,000 steps on Apple M4): `0.52 ms` mean, `0.61 ms` p95, `0.80 ms` p99 (`~5.2 ms` mean / `~8.0 ms` p99 under an assumed 10x Cortex-A76 slowdown vs the `20.0 ms` 50 Hz budget; real Raspberry Pi hardware timing still to be recorded once the Pi is online).

## Measured in simulation (3 seeds per scenario)

| Test | Result |
|---|---|
| Official `eval_hs_dhav1w.sh` battery (31 flat + 51 multi-terrain rollouts) | 82 / 82 completed with 0 falls; flat `vx_err_rms` 0.121 m/s, `cot` 0.577; terrain `vx_err_rms` 0.189 m/s |
| Forward speed tracking, 1.00-3.00 m/s flat (`envsuite v1.2.2`) | 5.5-17.7 % relative error (`2.00 m/s -> 2.14 m/s`, `3.00 m/s -> 3.17 m/s`), 100 % survival |
| Nominal top speed / dash speed | 4.61 m/s nominal sweep mean; 5.83 m/s mean and 6.23 m/s peak in standing 100 m dash |
| Robust speed under combined stress | 1.75 m/s (overall stress degradation 6.7 %, suite score 57.09) |
| Hands-off standing 100 m dash, empty and 10 kg (3 runs each) | 3/3 crossed empty (`17.79 +/- 0.11 s`, `|lat| 1.32 +/- 0.81 m`) and 3/3 crossed with 10 kg (`31.87 +/- 0.01 s`, `|lat| 2.24 m`), 0 falls, 0 lane exits |
| Scored trial survival across 21 scored `v1.2.2` scenarios | 98.64 % (509 / 516 points; 7 falls total: 4 high-speed stair trials `>= 3.5 m/s` + 3 extreme `2.0` push trials) |
| Vertical drops up to 0.50 m (`stress_drop`) | 12 / 15 passed (0.05, 0.10, 0.20, 0.50 m all 3/3 passed; 2.0 m fails) |

## Known issues

- **Joint torque:** at moderate and high speeds (`>= 0.50 m/s` and turns), wheel/leg joints can exceed 80 % of available torque for longer than 0.1 s.
- **Low-speed tracking offset (`0.25-0.50 m/s`):** `0.25 m/s` under-tracks at `0.19 m/s`, while `0.50 m/s` slightly over-tracks at `0.75 m/s`.
- **Hands-off 100 m lateral drift under 10 kg payload:** empty 100 m dashes average `1.32 m` offset (`-0.73` to `-2.25 m`), while 10 kg loaded dashes stay inside the `+-2.5 m` lane (`0` lane exits) at `-2.24 m` lateral offset.
- **Extreme lateral pushes (`push_p2_00`):** all pushes up to `1.50` pass (`12 / 12`), while the maximum `2.00` impulse tips the robot (`12 / 15` overall push survival).
- **High-speed stairs and 2.0 m drop:** stairs are not in `C_field`'s training mix — stairs pass up to `3.25 m/s` (`47 / 51` in `terrain_sweep_stairs`, `17 / 17` in `eval_hs_dhav1w.sh <= 2.0 m/s`), but fail above `3.50 m/s` on seed 0 and in `5 / 12` `stress_stairs` step-height trials, and the `2.0 m` vertical drop fails.

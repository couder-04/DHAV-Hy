# Feed-forward candidate (`policy_ff/`)

One plain feed-forward network: 600 observations (10-frame history) in, 16 actions out, 276,611 parameters.
No recurrent state, no wrapper, no switching, no hand-written logic. `final.pt` sha256
`ba952233ffd069b1758f6cf0ab7512288815990974f207a47c991588a16ac957`.

## How it was made

The earlier single-network submission finished every driver-steered course, but its module averaged the network
with its left-right mirror and then applied a hand-written wheel-torque limit. Those two steps are not allowed.
Its inner network alone also finishes every course, but breaks the torque rule on the wheels (0.68 to 0.92 s above
80 % of available torque).

`fast_aux/distill_ff.py` distils the wrapped module (teacher, used only in simulation) into `FFPolicy`
(`fast_aux/ff_policy.py`), starting from the inner network's weights. Four DAgger rounds of about 210 suite rollouts
each (every scenario of suite v1.2.2 plus the five farm courses, with and without 10 kg). The loss is the action
error plus a differentiable torque barrier: each joint's torque ratio is computed in closed form from the action and
the current observation (legs: PD with Kp 40, Kd 1; wheels: 0.5 x (5 a - wheel speed); DC motor curve), checked
against the suite's logged ratios, and penalised above 0.6. Round 2 is shipped.

## Results

| Test | v5 (`policy/`) | This network |
|---|---|---|
| Deployability (organisers' export check) | ok | ok |
| Deployability (team farm check, strict) | FAIL (recurrent) | **ok** (p99 1.7 ms on one CPU thread) |
| `farm_speed@1`, 5 driver-steered courses x 3 seeds | no score (falls on every course) | **33.98 s, all 15 finish** |
| Suite v1.2.2 gate | FAIL, 22 reasons | **pass, 0 reasons** (score 72.0) |
| Driver-steered courses, 6 seeds each | 14 of 30 | **30 of 30** |
| Longest torque run over 80 % (courses) | 0.08 to 0.44 s | **0.10 s at most** (rule: more than 0.1 s fails) |
| Hands-off 100 m dash, 12 seeds | 0 of 12 | **12 of 12**, max drift 0.81 m, 32.8 s |
| Hands-off 100 m dash with 10 kg, 12 seeds | 0 of 12 | **12 of 12**, max drift 2.19 m, 32.9 s |
| 10 kg stop, payload +7 / 0 / -7 cm | 3 of 3 | 3 of 3 (0.58 s, 0.8 m) |
| Official script, falls flat / terrain | 0 / 4 | 0 / 2 |
| Official script, top speed flat / uneven | 5.87 / 5.22 m/s | **2.96 / 2.91 m/s** |
| Official script, stairs climbed (avg) | 0.91 m | 0.14 m |

Course table (6 seeds each):

```
course       runs finished falls lane(drv) lane(brk) max sat80 s yaw gain
flat            6        6     0         0         0        0.00     0.00
grass           6        6     0         0         0        0.02     0.02
marble          6        6     0         0         0        0.00     0.05
bumps_5cm       6        6     0         0         0        0.06     0.11
bumps_10cm      6        6     0         0         0        0.10     0.18
TOTAL finished 30/30
```

## Weaknesses

- **Slow.** About 3.2 m/s at full stick. It rolls on its wheels, and the deploy contract's 40 rad/s wheel target limit
  caps pure rolling near 3.4 m/s. Raising `vx_max` without training makes it fall; a recurrent-PPO speed run from
  this network got slower, not faster.
- **Poor stair climber** (0.14 m average in the official terrain pass) and 2 terrain falls there: reversing into
  stairs at -1.0 m/s and driving into them at 6 m/s.
- **Steering response is weak** (yaw gain 0.0 to 0.2 on the courses), but it barely drifts, so the driver rarely needs to steer.
- The deploy contract keeps a -40..40 rad/s wheel target clip (a standard `deploy.yaml` field applied by the harness).
  Confirm with the organisers that this is acceptable.

Reproduce: `python -m fast_aux.distill_ff --teacher <wrapped final.pt> --deploy <its deploy.yaml> --out runs/ff
--rounds 4 --workers 5 --epochs 6 --torque-w 2.0 --torque-cap 0.6`, then `tools/course_gate.sh` and
`tools/submission_gate.sh`.

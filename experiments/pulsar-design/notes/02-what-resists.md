# Note 2: what resists motion

Status: draft for discussion, 14 Nov 2026. Hand mathematics only; nothing here is simulated.
Sources: the official robot file `dhav1w.xml`, Ajitesh's training code (`Aux-PPO/train/env.py`,
`constants.py`).

Note 1 ended with: speed while pushing `v = 9.86 - 0.0787 F`, where F is the force each grounded
leg must give. This note asks how big F is.

## 1. The balance

At steady speed the push equals the resistance:

    (number of legs pushing) x F = R        so        F = R / n

`R` is the total resisting force. `n` is how many legs are on the ground and pushing, on average.
With all four rolling, n = 4. In a running gait with two legs down at a time, n = 2.

## 2. The parts of R

| Part | Formula | Depends on | In the simulator? |
|---|---|---|---|
| Slope | `m g sin(theta)` | slope angle, total mass | yes |
| Rolling resistance of the wheels | `c_r m g` | ground and tyre | yes, see section 3 |
| Ground drag (grass, sand) | `c_d m g` | ground | only in training code that adds it |
| Air | `0.5 rho C A v²` | speed squared | no (real robot only) |
| Gait losses | landing impacts, braking part of each step | gait and speed | yes, but no simple formula |

`m g` = 224.6 N without payload.

**Slope**

| Slope | Force (N) | Friction needed just to hold (tan theta) |
|---|---|---|
| 5° | 20 | 0.09 |
| 10° | 39 | 0.18 |
| 15° | 58 | 0.27 |
| 25° | 95 | 0.47 |
| 25° with 10 kg payload | 136 | 0.47 |

**Ground drag**, as used in Ajitesh's training (`CRR_RANGE = 0 to 0.08`, 30 % of robots get none):

| Coefficient | Force (N) | Rough meaning |
|---|---|---|
| 0.05 | 11 | grass |
| 0.08 | 18 | top of today's training range |
| 0.20 | 45 | sand |
| 0.25 | 56 | top of the draft range |

**Air** at 8 m/s, for a frontal area of about 0.15 m²: about 6 N. Small, and absent in simulation.

Should we worry about it now? (user's question, 16 Nov.) Probably not, for three reasons:

1. **Size.** 6 N shared by two pushing legs is 3 N each. By note 1, `v = 9.86 - 0.0787 F`, that
   costs about 0.24 m/s at 8 m/s, about 3 %.
2. **Scoring.** The judges run the simulator, and MuJoCo's air density is 0 unless set. So air
   does not change the score.
3. **Already covered.** The total-resistance range we plan to train with (O11; drag up to 0.25,
   about 56 N) is much larger than 6 N, so a policy that handles it also handles air.

It matters only on the real robot (readiness level 5). Claude's suggestion: no separate term now;
look again at level 5. Not decided.

## 3. A finding: the official wheels have rolling resistance built in

The official robot file gives each wheel contact `condim="6"` and `friction="0.8 0.02 0.01"`.
The third number is a rolling friction coefficient. In MuJoCo it is a length: the ground can
resist the wheel's rolling with a torque up to

    T_roll = 0.01 m x (normal force on that wheel)

Standing evenly, each wheel carries 56 N, so `T_roll` = 0.56 N·m per wheel. As a force at the rim:

    F_roll = 0.01 x m g / r = 26 N in total        (c_r = 0.01 / 0.086 = 0.116)

Three things follow, if the simulator really applies it in full:

1. **It is larger than anything in today's training.** Ajitesh's range tops out at 0.08, and 30 %
   of robots train with none. The official ground would sit at 0.116.
2. **It eats wheel torque where little is left.** At 35 rad/s the wheel has 1.7 N·m left
   (`13.8 - 0.345 x 35`). Rolling resistance takes 0.56 of it, a third.
3. **Steady rolling drops** from 3.19 to 3.10 m/s at kd 0.5.

**Does it really act in full? Not settled.** Two measurements disagree:

- Our suite (experiment E3): the policies rolled at 3.2 m/s. That fits no rolling resistance
  (3.19) better than full rolling resistance (3.10).
- The organisers' evaluator (6 Nov, from the memory notes): wheels settled near 36.3 rad/s. That
  fits full rolling resistance (36.0 rad/s) better than none (37.1).

So this needs one clean simulator check: roll at a fixed wheel target on flat ground and read the
wheel speed. It is on the list of checks for when the servers are reachable.

## 4. Gait losses: the part with no simple formula

When the robot runs instead of rolls, three losses appear that a formula for R does not capture:

1. **Landing.** A wheel that lands must match the ground's speed at once. Any mismatch is lost as
   slip and impact. A leg that lands with the wheel already spinning at the right speed loses
   little; one that lands slow or fast loses more.
2. **Braking inside the step.** A foot planted ahead of the body pushes backward at first. A wheel
   can roll through that part instead of braking, which is an advantage of this robot over a
   plain legged one.
3. **Swinging the leg back.** The leg must stop, reverse and fly forward each stride. That costs
   motor torque, and by the motor law torque costs speed.

Evidence that these matter: rank 1 runs 8.43 m/s. In the simple model that needs 18 N per pushing
leg, about 36 N in total with two legs down. On flat firm ground the named parts of R add up to
26 N at most. So the simple model is in the right region but is not yet a ceiling. Note 3 treats
the leg's return swing and the knee, which decide the real number.

## 5. Grip limits the push as well

The ground gives at most `mu x (normal force)`. To hold a steady speed:

    mu >= R / (m g cos(theta))

and more is needed to accelerate or brake. On a 25° slope the friction must be above 0.47 before
any speed is possible. On marble-like ground (0.4) with sand-like drag (0.2), half the grip is
spent just holding speed.

## 6. What this means for the estimator (preview of step 3)

R is built from four numbers the robot cannot see directly: slope, rolling resistance plus drag,
payload, and friction (through the grip limit). Three of them act through the same thing: extra
motor effort that does not become acceleration. So from effort alone the robot can estimate their
**sum**, but may not be able to tell them apart. Slope is the exception: the gravity direction
shows it.

That is good news for the speed limit, which only needs the total R and the grip, not each part.

## 7. Questions for the discussion

1. Is `F = R / n` with the parts of R in section 2 clear? Like note 1, this is mechanics; it is
   checked by a simulator measurement (M7), not accepted. The open part is whether the list of
   parts is complete.
2. Rolling resistance: until the check is run, do we plan for the official value (0.116) as the
   normal case in training, with a range around it? **User's answer, 16 Nov: "as discussed, we
   plan for the values of the ranges."** This follows D7 (option C): no single normal case;
   rolling is drawn over a range from 0 to above the official 0.01 m (c_r 0 to above 0.116).
   Still open: the exact range ends, and whether more draws sit near the official value (O5, O19).
3. Drag and rolling resistance act the same way on the robot. Shall we treat them as one number
   (total resistance coefficient) in training and in the estimator? **User's answer, 16 Nov: "for
   now different, until we are final with one."** So drag (`c_d`) and rolling resistance (`roll`
   in the friction vector) stay two separate quantities in training, each with its own range.
   Whether to merge them is looked at again later. The estimator may still only see their sum
   (section 6).

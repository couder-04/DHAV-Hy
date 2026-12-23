# Pulsar deep review: physics, maths, code, benchmarks and plan (2026-11-10)

This replaces the short report of the same day. It is long on purpose.

**How to read it.** Each claim carries one of these labels:
- **[code]** read directly in the source today. File names are given.
- **[log]** read from a result file or training log today.
- **[calc]** my hand calculation from the robot's constants. Not simulated.
- **[guess]** reasoning that fits the evidence but is not proven.
- **[earlier]** taken from our 4 Nov reports, not re-read today.
- **[memory]** a published paper recalled from memory. Not looked up today; check before citing to judges.

Nothing was run on the laptop. Servers were only read. param_iuac could not be reached, so its result
files are not in here.

Contents
1. The problem written as mathematics
2. The robot's physics from first principles
3. The learning maths we use (PPO, GAE, estimator, mirror, DAgger, ES, constraints)
4. Ajitesh's Aux-PPO pipeline, line by line
5. The submission chain (ES sprint, router, DAgger student)
6. Our RL fine-tune ("best world") and why sprint_a collapsed
7. The other team policies (HIM, DRACO, RMA4)
8. The benchmarks: what each computes, what each misses
9. What the organisers probably test
10. Design of the benchmark we actually want
11. Design of the training pipeline (xfarm)
12. The solution I propose, stage by stage
13. What is still unknown

---

## 1. The problem written as mathematics

### 1.1 What the policy sees and does

Every 20 ms (50 Hz) the policy gets one frame `o_t` of 60 numbers **[code: deploy.yaml, Aux-PPO constants.py]**:

| Part | Size | Scaling |
|---|---|---|
| velocity command (vx, vy, wz) | 3 | none |
| gyro (roll, pitch, yaw rate) | 3 | x 0.25 |
| gravity direction in the body frame | 3 | none |
| joint positions minus default (wheels set to 0) | 16 | none |
| joint velocities | 16 | x 0.05 |
| previous action | 16 | none |
| pose command (height, pitch, roll) | 3 | none |

The network input is the last 10 frames (600 numbers), "term-major": all 10 commands first, then all
10 gyros, and so on, oldest first.

It outputs 16 numbers `a_t`. For each leg: hip, thigh, calf, wheel.

    leg joint target:    q*_j = q_default_j + s_j a_j        s = 0.125 (hip), 0.25 (thigh, calf)
    wheel speed target:  w*_j = clip(5.0 a_j, -40, 40)        rad/s

**In plain words.** The network never sets motor torque. It gives 16 plain numbers, mostly between
-1 and +1. Each number becomes a target, and the fixed controller of section 1.2 turns the target
into torque.

- **Leg joints get a position target, measured from the standing pose.** `a = 0` means "stay in the
  standing pose". `a = +1` on a thigh or calf means "aim 0.25 rad (about 14 degrees) past standing".
  On a hip it is only 0.125 rad (about 7 degrees). Example: the target for a thigh with `a = 0.8` is
  its standing angle plus `0.25 x 0.8 = 0.2 rad`.
- **Wheels get a speed target.** `a = 1` asks for 5 rad/s. `a = 8` asks for 40 rad/s, which is
  `0.086 m x 40 = 3.44 m/s` at the rim. The clip stops the request at 40 rad/s.

Why it is built this way:

- A wheel can turn for ever, so an angle target means nothing for it. A speed target fits. A leg
  joint moves in a small range, so an angle target fits.
- Measuring from the standing pose means a new network, which outputs about 0, already stands.
  Training starts from a robot that is up.
- The scales (0.125, 0.25, 5) set how far one unit of output moves a joint. Small leg scales stop
  the random actions of early training from throwing the legs around. The hip has half the scale
  because sideways leg swing is the quickest way to tip over or hit the other leg.
- A position target with a spring-and-damper controller is easier to learn, and forgives modelling
  errors better, than raw torque.

**Things the policy cannot see:** its own speed, the ground, friction, payload, pushes, its position in
the lane. All of these must be inferred from the history. In maths this is a partially observed
decision process (POMDP): the best action depends on a belief built from past frames, not on the
current frame alone. That is why every good policy here has an estimator or a memory.

### 1.2 The motors

Between policy steps the simulator runs the low-level controller **[code: Aux-PPO env.py `substep`, dhav1w_constants.py]**:

    leg torque:    tau = kp (q* - q) - kd dq          kp = 40, kd = 1
    wheel torque:  tau = kd_w (w* - w)                kd_w = 0.5

then clips it with the DC-motor law. With stall torque `T_s` and no-load speed `w_0`:

    tau_max(w) = min( T_s (1 - w / w_0),  T_eff )
    tau_min(w) = max( T_s (-1 - w / w_0), -T_eff )

| Joint | T_s (N·m) | w_0 (rad/s) |
|---|---|---|
| hip, thigh | 40 | 19.03 |
| knee | 80 | 9.52 |
| wheel | 14 | 45 (it tops out at 40 because of friction, see 2.2) |

The physical meaning: a spinning motor makes a back-voltage that fights the battery. The faster it
spins in the direction it pushes, the less torque is left. At `w_0` nothing is left.

### 1.3 What "winning" means

From the problem statement and README **[code/earlier]**: 60 % real 100 m dash from standing (two
attempts, a fall scores zero), 25 % hidden simulation test, 10 % report, 5 % novelty. The leaderboard
today ranks only teams with **no fall and no self-collision in every scenario**, then by speed
**[memory note of 10 Nov]**.

So the objective is not "maximise speed". It is:

    maximise   speed
    subject to P(fall) = 0 and P(self-collision) = 0 over every scenario the judges choose

A constrained problem. Sections 3.7 and 12 come back to this, because most of our training code
treats the constraint as a small penalty inside the reward, which is a different problem.

---

## 2. The robot's physics from first principles

Constants **[code: dhav1w.xml, dhav1w_constants.py]**: total mass m = 22.9 kg; wheel radius r = 0.086 m;
thigh link 0.25 m; calf link to the wheel axle 0.221 m; hips at x = ±0.2235 m; half track
b = 0.0535 + 0.098 + 0.046 = 0.198 m; standing height h = 0.44 m. Default pose thigh 0.65, calf -1.44
(front). In that pose the axle sits 0.355 m below the hip and 0.006 m ahead **[calc]**:

    x = -0.25 sin(0.65) - 0.221 sin(0.65 - 1.44) = -0.151 + 0.157 = +0.006 m
    z = -0.25 cos(0.65) - 0.221 cos(0.65 - 1.44) = -0.199 - 0.156 = -0.355 m

So the effective leg length is L = 0.355 m, and 0.355 + 0.086 = 0.441 m matches the stance height.

### 2.1 Where speed comes from

Take one wheel on the ground. Its contact point does not slide (ideal case). The axle moves over the
ground at `r w`. The body moves relative to the axle at the leg's backward sweep speed `v_s`. So

    v_body = r w (1 - slip) + v_s                                                  (1)

- **Rolling only** (`v_s = 0`): the wheel settles where motor torque equals its own friction:

      14 (1 - w/45) = 0.2 + 0.0339 w   ->   w = 40.0 rad/s   ->   3.44 m/s

  That is the organisers' "3.44 m/s" **[code: constants comment]**. With the 0.5 gain and a 40 rad/s
  target the wheel only reaches `(0.5 x 40 - 0.2) / 0.5339 = 37.1 rad/s` = 3.19 m/s **[calc]**. Measured
  in their evaluator: 2.5 to 2.7 m/s rolling, because of slip and contact losses **[earlier, memory note]**.
- **Leg sweep.** `v_s ≈ L w_thigh` near mid-stance. The thigh's no-load speed is 19.03 rad/s, so the
  paper ceiling is 0.355 x 19.03 = 6.8 m/s.

Every policy that goes above about 3 m/s does it by "skating": legs sweep the grounded wheels
backwards, in diagonal pairs, and bring them forward in the air. Our 7.6 m/s is about 3.1 + 4.5, i.e.
thigh at 4.5 / 0.355 = 12.7 rad/s = 67 % of no-load **[calc; matches the 67 % in our motor note]**.

### 2.2 The force budget (the real ceiling)

Speed needs force: to accelerate, to beat rolling drag, to climb, to recover from bumps.

**Wheel.** The ground pushes the rim with force F. That makes a torque `F r` on the wheel which the
wheel motor must hold, on top of its friction. So the largest push one wheel can pass to the ground is

    F_w(w) = [ 14 (1 - w/45) - 0.2 - 0.0339 w ] / r = (13.8 - 0.345 w) / 0.086      (2)

| w (rad/s) | 0 | 20 | 30 | 36.3 | 40 |
|---|---|---|---|---|---|
| rim speed (m/s) | 0 | 1.72 | 2.58 | 3.12 | 3.44 |
| F_w (N) | 160 | 80 | 40 | 15 | 0 |

**Thigh.** Sweeping at `w_t` the thigh has `40 (1 - w_t / 19.03)` N·m left, so at the foot

    F_t(w_t) = 40 (1 - w_t / 19.03) / L                                            (3)

| body speed (wheels at 3.1) | 6.0 | 7.6 | 8.5 | 9.0 |
|---|---|---|---|---|
| needed w_t (rad/s) | 8.2 | 12.7 | 15.2 | 16.6 |
| share of no-load | 43 % | 67 % | 80 % | 87 % |
| F_t per leg (N) | 64 | 38 | 23 | 14 |

The push that reaches the ground is the smaller of (2) and (3). Two legs are down at a time (diagonal
pairs), so at 8.5 m/s with wheels at 36.3 rad/s the total is about 2 x 15 = 30 N: 1.3 m/s² on a
22.9 kg robot, before any loss **[calc]**.

**The trade-off inside equation (1).** Slowing the wheels gives much more force (table under (2)) but
then the legs must sweep faster, which costs thigh torque (table under (3)). Setting F_w = F_t and
maximising speed is a small optimisation the policy has to discover. Nobody on the team has trained
for it explicitly. It is also the only lever left for more top speed.

**Under the 80 % torque rule** the numbers shrink. The rule allows `tau <= 0.8 tau_max(w)`. For a wheel:

    F_w80(w) = [ 0.8 x 14 (1 - w/45) - 0.2 - 0.0339 w ] / r = (11.0 - 0.283 w) / 0.086

giving 62 N at 20 rad/s, 29 N at 30, 8.5 N at 36.3, and zero at 38.9 rad/s. A free-rolling wheel
breaks the rule by itself once its target is above 41.9 rad/s **[calc]**. This is why Ajitesh clipped
wheel targets at 38 and why "gate pass" policies stop near 3.2 m/s. A rule-compliant sprint is possible
only with wheels well below top speed and legs doing more of the work.

**What the ground takes away.**

| Ground | Extra force needed | Effect |
|---|---|---|
| rolling drag, coefficient c | c m g = 225 c N (grass 0.05: 11 N; sand 0.2: 45 N) | sand removes all the reserve above about 3 m/s |
| slope angle a | m g sin a (25°: 95 N) | rolling up 25° is possible only below 34 rad/s = 2.9 m/s (solve (2) x 4 = 95) |
| friction mu | push limited to mu m g (0.4: 90 N in total) | limits acceleration, braking and turning, see 2.4 |

**Conclusion [calc].** 8.5 m/s on flat firm ground is at the edge of the motors with almost no
reserve. 8.5 m/s on grass, sand, slopes or bumps is not available from this hardware. A plan that
promises it everywhere will fail; a plan that gets the best speed each ground allows can win.

### 2.3 The 100 m dash is also an acceleration problem

From standing, with top speed `v` and mean acceleration `a`, the time is about

    T = 100 / v + v / (2 a)                                                        (4)

Our submission: 100 m in 15.3 s with v = 7.6 **[memory note]**. Cruise alone would be 13.2 s, so 2.1 s
is lost to acceleration, which means a ≈ 7.6 / (2 x 2.1) = 1.8 m/s² **[calc]**.

Limits on a: grip `mu g` (7.8 m/s² at mu 0.8) and the wheelie limit `g x_rear / h` = 9.81 x 0.22 / 0.44
= 4.9 m/s². So 3 m/s² is realistic. Then T = 13.2 + 1.27 = 14.4 s: 0.84 s saved, the same gain as
raising top speed from 7.6 to 8.1 m/s **[calc]**. Acceleration is much cheaper to win than top speed,
and nobody has trained it as a goal.

### 2.4 Stability limits: stopping, turning, pushes

Treat the robot as a block with its mass centre at height h over a support of half-length
x_f = 0.23 m and half-width b = 0.198 m.

**Braking.** It tips forward when the braking force's moment beats gravity's: `a > g x_f / h`.

    a_tip = 9.81 x 0.23 / 0.44 = 5.1 m/s²      grip limit on marble (mu 0.4) = 3.9 m/s²

A safe design value is 2.5 m/s²: from 7.6 m/s that takes 3.0 s and 11.6 m. farm_speed allows 6 s and
30 m after the line **[code: scenarios.py `stop_s`, `DASH_END`]**. So the stop is easy if it is gentle.
The submission falls because the command steps from full to zero and the network has no learned
response to that step **[log: farm_speed result in memory]**.

**Turning.** Side acceleration is `v wz`. Rollover when `v wz > g b / h` = 4.4 m/s². With margin 2.5:

    wz_max(v) = 2.5 / v        3 m/s: 0.83 rad/s      7.6 m/s: 0.33 rad/s

The simulated driver asks for `wz = clip(1.5 (clip(-0.3 y, ±0.35) - yaw), ±wz_max)`
**[code: sim.py `driver_yaw_rate`]**, where `wz_max` is what the policy declares. Policy 1700 declares
1.0 rad/s, so at 3 m/s the driver can demand 3.0 m/s² sideways. The submission declares 0.5, which at
7.6 m/s is 3.8 m/s². Both are above the safe value. Declaring an honest, speed-dependent yaw limit is a
free fix.

**Payload.** 10 kg placed 0.14 m above the base raises the mass centre to
(22.9 x 0.44 + 10 x 0.58) / 32.9 = 0.483 m. A 7 cm sideways offset moves it 0.021 m toward one side.
Then: braking tip limit 4.7 m/s², rollover limit 9.81 x 0.177 / 0.483 = 3.6 m/s² **[calc]**. Every
limit above gets about 15 to 20 % tighter with payload. The submission's payload dash tilts over
3 out of 3 **[log]**.

**The 250 N push for 0.1 s.** Impulse 25 N·s gives a sideways speed of 25 / 22.9 = 1.09 m/s. A rigid
block tips over its wheels if its sideways speed exceeds `sqrt(2 g dh)` with
`dh = sqrt(h² + b²) - h` = 0.0425 m, i.e. 0.91 m/s **[calc]**. So a robot that does nothing tips. It
survives only by (a) sliding, which happens when mu < b / h = 0.45, (b) widening its stance with the
hips, or (c) crouching (h = 0.35 raises the limit to 1.01 m/s). This must be trained; it will not
appear by itself. All our policies fall on some push tests **[log]**.

### 2.5 Timing: how many decisions per stride

Stroke length is about 2 L sin(30°) = 0.355 m. Stance time is stroke / v_s.

| body speed | sweep speed | stance time | policy ticks | stride frequency (50 % duty) |
|---|---|---|---|---|
| 4.8 m/s | 1.7 m/s | 209 ms | 10 | 2.4 Hz |
| 7.6 m/s | 4.5 m/s | 79 ms | 4 | 6.3 Hz |
| 8.5 m/s | 5.4 m/s | 66 ms | 3.3 | 7.6 Hz |

Three or four decisions per stance is very coarse. A delay of 20 to 60 ms (1 to 3 ticks), which the
real robot will have, shifts the gait by up to a full stance. Consequences:
- The sprint must be a rhythm the network produces ahead of time (feed-forward), corrected slowly by
  feedback. A purely reactive policy cannot do it.
- Training without delay randomisation at these speeds gives a gait that only exists in simulation.
- Ajitesh's skating clock runs at 2.6 Hz **[code]**. Good for 4.8 m/s, wrong by a factor 2.5 for 7.6.

### 2.6 Bumps

A wheel of radius r can roll over a step of height s only if s < r. At the edge, the wheel centre's
velocity turns by the angle `acos((r - s) / r)`: 5 cm gives 65°, 8 cm gives 86°, 10 cm cannot be
rolled **[calc]**.

Two different speeds matter in a sprint:
- A **stance** wheel moves over the ground at only `r w` ≈ 3 m/s (equation 1). Gentle.
- A **swing** leg moves forward at v_body + return speed ≈ 7.6 + 4.5 = 12 m/s. If its clearance is
  lower than the bump, it hits at 12 m/s. This is the likely trip mechanism **[guess]**.

Clearance needs the knee. The knee's no-load speed is 9.5 rad/s; in a 79 ms swing it can move at
most 0.75 rad in total, so about 0.37 rad up and 0.37 down. That lifts the wheel a few centimetres,
not ten **[calc]**. So at 7.6 m/s the robot physically cannot clear 10 cm bumps with every swing.
It must slow down, which lengthens the swing. A blind robot must therefore (a) feel roughness from its
joints and gyro within a few strides and (b) lower its own speed. That is a skill to train and to
measure, not a tuning detail.

### 2.7 What these limits say about each surface

| Surface | What limits speed | Physically sensible top speed |
|---|---|---|
| flat, firm, mu >= 0.8 | thigh speed and wheel torque (2.2) | 7.5 to 8.5 m/s |
| marble, mu 0.4 | grip for acceleration, braking and turning | near flat top speed in a straight line, but 2x longer to start and stop |
| grass (mu 0.6, 1.5 cm bumps, drag) | drag takes a third of the reserve; small bumps disturb a 4-tick stance | 6 to 7 m/s **[guess]** |
| 5 cm bumps | swing clearance | 4 to 5 m/s **[guess]** |
| 10 cm bumps, roots, gravel | not rollable; swing clearance at the knee limit | 2 to 3.5 m/s **[guess]** |
| sand (drag 0.2, soft) | 45 N of drag | about 3 m/s |
| stairs 8 cm | each step costs m g s = 18 J of lift; the wheel must climb an edge | 1 to 2 m/s |
| 25° slope | 95 N of gravity | under 2.9 m/s up; braking-limited down |

The **[guess]** rows must be measured in Stage 0 (section 12). They set the targets.

---

## 3. The learning maths we use

### 3.1 PPO

The policy is a Gaussian: `pi(a | o) = N(mu_theta(o), sigma²)`. After collecting a batch with the old
policy, PPO maximises **[memory: Schulman et al. 2017]**

    L_clip = E[ min( rho A,  clip(rho, 1 - 0.2, 1 + 0.2) A ) ],     rho = pi_new(a|o) / pi_old(a|o)

`A` is the advantage: how much better this action was than the critic expected. The clip stops one
batch from moving the policy too far. Full loss used by the team:

    L = -L_clip + c_v E[(V(s) - R)²] - c_e H[pi] + extra terms

### 3.2 GAE (how the advantage is computed)

    delta_t = r_t + gamma V(s_{t+1}) (1 - done_t) - V(s_t)
    A_t = delta_t + gamma lambda (1 - done_t) A_{t+1}            gamma = 0.99, lambda = 0.95

`1 / (1 - gamma) = 100 steps = 2 s`: the policy plans about two seconds ahead. Braking from 7.6 m/s
takes 3 s. So the cost of a late brake is partly invisible to the critic. For stop and brake skills a
longer horizon (gamma 0.995 = 4 s) is justified **[calc]**.

**Time-outs.** When an episode ends by time limit, the future is not zero. Ajitesh handles it by adding
`gamma V(s_t)` to the last reward **[code: train.py "bootstrap through time-outs"]**. It uses the value
of the current state where the next state's value belongs. The error is one step of value change:
small. Correct in spirit.

### 3.3 Adaptive learning rate

After each minibatch the code measures the KL distance between the old and new Gaussians. If
KL > 2 x target the learning rate is divided by 1.5; if KL < target / 2 it is multiplied by 1.5
**[code: ppo.py]**. When updates keep overshooting, the rate falls to its floor and learning stops.
That is exactly what the sprint_a log shows (section 6).

### 3.4 Estimator with side tasks (Aux-PPO, HIM)

A second network `E` reads the history and is trained by plain supervised learning on things the
simulator knows:

    L_est = MSE(v_hat, v) + 0.5 [ MSE(slip) + BCE(contact) + MSE(env) + MSE(terrain) ]

The actor gets `[o_t, stopgrad(v_hat), stopgrad(z)]`. `stopgrad` means the RL loss cannot change the
estimator. Why it helps: the tracking reward needs velocity; velocity is not observed; a network that
is told to predict it learns it far faster than RL would discover it.

**Observability limit.** `v ≈ r w (1 - slip) + v_s`. Wheel speeds and joint speeds are observed, slip
is not. On low friction or in the air the estimate drifts. The estimator is weakest exactly where
the sprint lives (flight phases, slipping wheels). The log of sprint_a shows vx correlation 0.98 but
lateral 0.55 and heading 0.58 **[log]**: forward speed is well estimated, sideways motion is not. That
is the root of lane drift.

### 3.5 Mirror symmetry

The robot is left-right symmetric. With `M` the mirror of an observation and `S` the mirror of an
action **[code: ppo.py `mirror_obs`, `mirror_actions`]**:

    L_sym = || mu(M o) - S mu(o) ||²          weight 2.0

and at deploy the action is averaged: `a = 0.5 (mu(o) + S mu(M o))`. This removes any built-in
left/right bias, which is what makes a blind robot hold a straight line. Cost: two network passes.
**[memory: Mittal et al. 2024, symmetry in task-symmetric policies]**

A subtle point for recurrent policies: the mirrored pass needs its **own** memory. The DAgger code
does this correctly (two hidden states) **[code: stateful_tbptt.py]**.

### 3.6 DAgger (how the student was made)

Behaviour cloning trains on the teacher's own trajectories. Small errors push the student into states
the teacher never visited, and errors grow like `T² eps` over a horizon T. DAgger lets the student
drive and asks the teacher what it would have done there; the error then grows like `u T eps`, where
`u` measures how well the **teacher** recovers from the student's mistakes **[memory: Ross et al. 2011]**.

That last factor is the catch for us. Our sprint teacher has no recovery skill off flat ground. On
bumps its labels are the labels of a policy that is itself about to fall. DAgger cannot produce a
student better than its teacher in states where the teacher is wrong.

Loss in our code **[code: stateful_tbptt.py]**:

    L = sum_t w_t [ 0.65 Huber_0.15(d_t) + 0.35 d_t² ] / 16  +  0.5 L_latent  +  w_tau L_torque
    d_t = (a_student - a_teacher) x [1.3, 1.2, 1.2, 1.0] per leg (hip, thigh, calf, wheel)

`L_latent` makes the student's memory predict 24 hidden quantities of the teacher (gait phase,
heading, lateral offset, braking flags). `L_torque` is a soft count of ticks above 78 % torque within
the last 5 ticks, penalised beyond 4: a smooth copy of the "80 % for 0.1 s" rule.

Mixing rule **[code: collector.py]**: student and teacher alternate in bursts (teacher
`max(4, 16 beta)` ticks, student `max(8, 24 (1 - beta))` ticks), beta from 0.5 down to 0.15. Bursts of
4 to 20 ticks are 1 to 5 strides: the student never drives long enough to reach the states where it
would really fail on its own. So the data under-covers exactly the dangerous states.

### 3.7 Evolution strategies (how the sprint was tuned)

ES treats the whole rollout as a black box `F(theta)` and estimates a gradient from random pushes
**[memory: Salimans et al. 2017]**; ours uses mirrored pairs and ranks **[code: es_speed.py]**:

    g = 1 / (2 n sigma) * sum_i [ u(F(theta + sigma e_i)) - u(F(theta - sigma e_i)) ] e_i,   e_i ~ N(0, I)

with n = 23 pairs, sigma = 0.03, and Adam on top. The tuned parameters are the last actor layer and
three bias vectors: 16 x 256 + 16 + 256 + 512 = 4,880 numbers.

Two facts follow from the maths:
1. With 23 pairs in 4,880 dimensions, each estimate lines up with the true gradient only by about
   `sqrt(23 / 4880)` = 0.07 **[calc]**. Progress is slow and noisy; 375 generations were used.
2. ES optimises exactly the `F` it is given. Here `F` = six fixed commands, flat ground, one start
   state, no noise. The only randomness is the parameter noise `sigma`. So the result is robust to
   small weight changes and to nothing else. Robustness to terrain, friction, delay or pushes needs
   those inside `F`, averaged over many samples.

**Focus note (11 Nov, from review).** Fact 2 is the primary suspect for why the submission failed.
It is marked as a focus area from now on.

- **What is supported.** The sprint was tuned on six fixed commands, flat ground, friction 0.8, no
  noise, no stop, no turn (table in 5.3). Stage 0a then showed the result: the submission falls in
  29 of 30 flat runs once a steering driver and a final stop are added, and it breaks near 3 m/s on
  grass, marble and bumps (section 22) **[log]**.
- **What is not yet proven.** That this is the exact cause of the organisers' line "fell,
  self-collision, max vx 2.98". Two other causes are still open: the policy memory that is never
  reset between runs (5.2) and the contact-physics difference between simulators (8.5) **[guess]**.
  Stage 0c tests the first and Stage 0e the second.
- **What it means for the work.** Any tuning or training step must have terrain, friction, delay,
  pushes, turns and stops inside its objective, averaged over many samples. A speed number from a
  single clean flat world is not accepted as a result any more.

### 3.8 Constraints: penalty versus termination

A penalty adds `-w c(s, a)` to the reward. The policy then trades the constraint against speed at an
exchange rate `w` that we pick by hand. With a strong speed reward it will buy violations.

"Constraints as terminations" (CaT) ends the episode with probability `p c_hat`, where `c_hat` in
[0, 1] is the normalised violation **[memory: Chane-Sane et al. 2024; earlier: DRACO]**. In the return
this multiplies all future reward by `(1 - p c_hat)`. The cost of a violation then scales with how much
reward is at stake, with no hand weight. It is the right tool for "never do X".

But it has a failure mode we hit: if the **only** way to earn the reward violates the constraint, the
policy gives up the reward. Section 6 shows this happened to the sprint.

---

## 4. Ajitesh's Aux-PPO pipeline, line by line

Source: `repos/Aux-PPO/train/` (constants.py, env.py, model.py, ppo.py, train.py, terrain.py).

### 4.1 Simulator

His own environment on MJX (MuJoCo on the GPU through JAX), 4096 robots, physics at 200 Hz (4 substeps
of 5 ms per policy step). One large height map made of tiles 60 m x 10 m; 5 terrain kinds x 10 levels
**[code: terrain.py]**:

| Kind | Level 0 -> level 9 |
|---|---|
| rough | smooth noise, 0.6 cm -> 5 cm |
| steps | curbs and platforms, 3 -> 12 cm, one every 5 to 8 m |
| bumps | rounded speed bumps, 4 -> 10 cm, 0.5 to 0.9 m wide, every 3 to 6 m |
| slopes | 2° -> 10° |
| field | noise up to 2 cm plus 20 to 80 small blocks, 3 -> 10 cm |

There are no stairs (repeated steps), no drops, no slope above 10°, and bumps are sparse (one every
3 to 6 m, i.e. one every 0.4 to 0.8 s at 7.6 m/s). farm_speed's bump courses are bumps "along the
full 100 m" **[code: scoring_v2.md]**: continuous, a different thing.

### 4.2 Randomisation per episode **[code: constants.py, env.py `_sample_dr`]**

| Quantity | Range |
|---|---|
| friction | 0.3 to 1.0, plus patches that change it by up to 50 % every 2 m |
| rolling drag coefficient | 0 to 0.08 (30 % of robots: none) |
| ground softness (contact time constant) | 0.01 to 0.04 s |
| motor strength | 0.80 to 1.05 |
| PD gains | 0.85 to 1.15 |
| payload | 0 to 10 kg, COM ±7 cm sideways/forward, 0 to 14 cm up (20 % nominal) |
| pushes | 100 to 250 N sideways, ±100 N forward, 0.1 s, every 5 to 10 s |
| action delay | 0, 20, 40, 60 ms with probability 0.35, 0.35, 0.20, 0.10 |
| supply voltage | 0.90 to 1.02 |
| sensor noise | gyro ±0.2, gravity ±0.05, joint position ±0.01, joint speed ±0.5 |

This is the best randomisation set on the team and matches the problem statement's stress list.
Missing: sensor bias (constant offsets), wheel radius and link mass errors, observation delay (only
action delay), friction below 0.3.

### 4.3 Commands **[code: env.py `_sample_cmd`]**

Every 5 s a new command:
- 35 %: "sprint", vx uniform in [2.8, vmax], **vy = 0 and wz = 0 always**.
- otherwise vx uniform in [-0.5, vmax], vy in ±0.5, wz in ±1.0, each zeroed half the time; 8 % all zero.
- `vmax = 2.8 + 2.0 x level`, so 2.8 -> 4.8 m/s.

What this distribution never or rarely contains:
1. A turn command while sprinting. Probability zero by construction.
2. Full speed to zero. A sprint is followed by zero with probability 0.65 x 0.08 = 5 %; and after the
   switch there is one fixed 5 s segment. So perhaps 1 in 20 command changes is a hard stop **[calc]**.
3. Any command above 4.8 m/s.
4. Smooth joystick motion. Real commands ramp; these jump.

Items 1 and 2 are exactly what farm_speed's driver and end stop do. Policy 1700 rolling over under
steering and every policy struggling at the stop follow directly from this table.

### 4.4 Rewards **[code: env.py, constants.py `REWARD_WEIGHTS`]**

Per step, `reward = 0.02 x sum_i w_i r_i`, minus 2 on a fall. With `e = v_x - c_x`:

| Term | Formula | Weight |
|---|---|---|
| track_vx | `max(0, 1 - \|e\| / 4) + 2 exp(-e² / s²)`, `s = max(0.25, 0.2 \|c_x\|)` | 2.5 |
| track_vy | `exp(-(v_y - c_y)² / 0.0625)` | 1.0 |
| track_wz | `exp(-(w_z - c_z)² / s_w²)`, s_w = 0.05 if c_z = 0 else 0.5 | 1.0 |
| yaw_rate_zero | `w_z²` when c_z = 0 | -5.0 |
| heading_drift | `sin²(yaw - yaw_ref)` on straight commands, halved in overdrive | -6.0 |
| lateral_drift | `v_y² + 0.25 clip(y - y_c, ±1.5)²` on straight commands | -2.5 |
| wheel_target_diff | squared left-right and front-rear wheel target differences | -2.0 |
| lin_vel_z, ang_vel_xy, orientation | `v_z²`, `w_x² + w_y²`, `g_x² + g_y²` | -2.0, -0.05, -5.0 |
| base_height | `exp(-(h - h*)² / 0.01)`, h* = 0.44 - 0.05 min(1, c_x / 4.8) | 0.5 |
| stand_still, joint_limits | pose error at zero command; soft limit violation | -1.0, -10.0 |
| action_rate, action_smooth | first and second differences of the action | -0.01, -0.005 |
| leg_torques, energy | `sum tau²`, `sum \|tau dq\|` (reduced 65 % in overdrive) | -2e-5, -1e-4 |
| wheel_slip | `sum slip²` when v_x > 0.5 | -0.2 |
| torque_sat | `sum max(0, tau/tau_max - 0.72)²` averaged over substeps | -2.5 |
| skate_sweep | clock-gated backward sweep while grounded + forward return in the air | 1.2 |
| skate_thrust | forward acceleration + `0.5 clip(v_x - 3, 0, 1.5)` | 0.8 |
| skate_clearance | swing wheel 3 cm above ground, clock-gated | 0.4 |
| cross_leg_clearance | `max(0.22 - d, 0)² / 0.01`, d = front-rear wheel distance per side | -5.0 |

"Overdrive" is `g = clip((c_x - 2.6) / 0.5, 0, 1)`: above 2.6 m/s commanded, the skating terms switch on
and several penalties relax.

**How the tracking reward shapes behaviour.** At c_x = 4.8, s = 0.96. A robot doing 3.8 (1 m/s short)
still earns `0.75 + 2 exp(-1.09)` = 1.42 of 3.0. So half the tracking reward is paid for missing the
command by 1 m/s. The linear part pays something up to a 4 m/s error. This keeps gradients alive (good
early on) but makes "roll at 3.2 and collect most of the reward" a comfortable resting place.

**The hidden clock.** The skating terms use
`phi = 2 pi x 2.6 x t_episode`, phases FL 0, FR pi, RL pi, RR 0, and gates
`m_drive = max(0, sin phi)`, `m_swing = max(0, -sin phi)`. The clock is not in the observation. So the
reward depends on a variable the policy cannot see. The policy can only match it by keeping its own
rhythm and getting lucky with the phase. In maths: the reward is not a function of the state the
actor (or even the critic) observes, which adds irreducible noise to the advantage. Either feed the
clock to the policy or define the reward from measured contact timing, not from a clock.

**Fall cost.** -2 on termination looks small beside a per-step reward near 0.1. But falling also
forfeits the rest of the episode, worth about `0.1 / (1 - 0.99)` = 10. So the effective cost of a
fall is about 12 steps-of-return. Reasonable, though it scales with how well the policy already
tracks: a policy that tracks badly has little to lose by falling.

### 4.5 Curriculum **[code: train.py, env.py]**

Two curricula:
- **Speed level** (one number for all robots, 0 to 1 in steps of 0.05 per iteration): up if the mean
  speed error on top-band commands is under **0.95 m/s** and the fall rate on easy terrain is under
  **25 %**; down if error > 1.4 or falls > 45 %.
- **Terrain level** (per robot): up if the episode timed out or covered 15 m with mean error under
  0.65 m/s; down on a fall.

The thresholds are loose. A policy 0.9 m/s short of every top command with a quarter of its robots
falling still levels up. So the curriculum can reach "4.8 m/s" while the policy really does 3.2 to
3.9. This matches the outcome: declared 4.8, reliable 3.2 **[code: README]**.

### 4.6 Networks and loss **[code: model.py, ppo.py]**

- Estimator: Conv1d(60 -> 64, k3), Conv1d(64 -> 32, k3), Linear(320 -> 128); heads: velocity (3),
  z (16, normalised to unit length), slip, contact, env (5), terrain (4).
- Actor: MLP 79 -> 512 -> 256 -> 128 -> 16 on `[o_t, v_hat, z]`. **It sees only the current frame plus
  19 numbers of summary.** Anything about the past that the estimator's heads do not need is lost.
  Gait phase is not among the supervised targets, so the actor has no reliable phase signal.
- Critic: MLP on 98 numbers (clean frame + 38 privileged: velocity, contacts, friction, payload, COM,
  push, delay, drag, softness, motor strength, ground under wheels, 15-point height scan ahead).
- Loss: `L_PPO + 1.0 L_V - 0.005 H + 2.0 L_sym + c L_anchor`, PPO with 24 steps x 4096 robots,
  5 epochs x 4 minibatches, KL target 0.015, gradient clip 1.0.
- Anchor: `L_anchor = E[ 1{A < 0.25} || mu - mu_old ||² ]`, c from 0.5 down to 0.05. It holds the new
  policy to an old one except where the new action is clearly better. A sound way to fine-tune without
  forgetting. It also means the policy cannot leave the old policy's habits unless the advantage
  signal is clear, and section 4.4 shows the advantage for skating is noisy.

### 4.7 The deploy wrapper adds hand-written control **[code: model.py `DeployPolicy.forward`]**

The exported file is not just the trained network. It also contains:
1. **Dead-reckoning steering.** It integrates the gyro to get heading, integrates `c_x sin(heading)`
   to get a lateral offset, and adds `clip(-1.2 yaw - 0.15 y, ±0.2)` to the yaw command the network
   sees. A PI lane-keeper around the network.
2. **Wheel equaliser.** On straight commands above 2.4 m/s with all wheels above 20 rad/s it replaces
   the wheel actions with a computed target `(w_des + (0.2 + 0.0339 w_des) / 0.5) / 5`, w_des up to
   34.1 rad/s, keeping only the left-right difference.
3. **Torque envelope.** Each wheel action is capped at `(w + 0.72 x 14 (1 - w/40) / 0.5) / 5`.

Consequences:
- None of this exists during training. The network was never trained with its yaw command being
  altered or its wheel outputs replaced. Train and deploy differ.
- Parts 2 and 3 run only when the batch size is 1. In batched use (as a DAgger teacher, or in a
  vectorised evaluator) the policy behaves differently **[matches the note in our final-day plan]**.
- The integrators reset by looking for an all-zero action history. An evaluator that fills history
  differently will not reset them.
- It is the reason the gate passes: the "policy" is a network plus a hand controller tuned to the
  gate's formula. That is legitimate, but it is fragile and it is not learning.

### 4.8 What to keep and what to change

Keep: the randomisation table, estimator with side tasks, mirror loss, anchor with advantage gate,
per-robot terrain curriculum, value bootstrap at time-outs.

Change:
1. Commands: turns during sprints, scripted stops, ramps, speeds to 8+.
2. Curriculum thresholds tied to the gate's own numbers (10 % speed error, 0 falls on easy ground).
3. Rhythm: a phase the policy can see or produce (recurrent actor or a clock it controls).
4. Actor input: give it memory (GRU), not one frame plus 19 numbers.
5. Terrain: continuous bumps, stairs, drops, 25° slopes, low friction, soft ground with drag.
6. Constraints: real CaT with the gate's rule, phased in, wheels included.
7. Move hand controllers into training (train with them on) or learn them.
8. Train in the judge's contact physics, or randomise over both (section 8.5).

---

## 5. The submission chain

Source: `dark/sprint_router/`, `dark/distill/fast_aux/`, `dark/submission/`.

### 5.1 Network **[code: conv_gru_policy.py]**

    frames (10 x 60) -> Conv1d(60->128,k3) -> Conv1d(128->128,k3) -> Linear(1280->256) = feat
    h_t = GRU([feat, o_t], h_{t-1})                    256 units of memory
    a_t = MLP([h_t, feat, o_t]) : 572 -> 512 -> 512 -> 256 -> 16

The GRU gives real memory (gait phase, heading, terrain feel), which the Aux-PPO actor lacks. The file
also defines a "linear integrator" and a "steer layer", but the submitted weights use
`integ_dim = 0`, so they are inactive.

### 5.2 The memory is never reset by the evaluator

The hidden state lives in a buffer inside the TorchScript file and is updated on every call:
`self.hx.copy_(nhx[0:1].detach())`. There is no reset function.

- The organisers' evaluator loads the policy once and runs all commands one after another. Between
  runs it resets the simulator and the observation history, **not the policy** **[code:
  eval_policy_dhav1w.py: no reset call on the policy]**.
- Our suite calls `policy.reset()`, but for TorchScript files that function is empty
  **[code: envsuite/policy.py]**.
- Our ES tuner zeroed the buffers by hand before every run **[code: es_speed.py `run`]**. So the tuner
  always started clean, which the judges' harness does not.

The designers knew: training streams run across episode boundaries and 60 % of streams start from a
leftover memory, "so the GRU learns gate-based resetting" **[code: stateful_tbptt.py]**. That teaches
the network to clear itself when it sees a fresh history. It was verified on the organisers' flat
battery **[memory note]**. It is not verified after a fall, after a drop, after a payload run, or in a
different scenario order. A run that ends badly leaves a memory state the network may never have seen
in training, and the next scenario starts from it.

This is a real risk for any recurrent submission and a candidate cause of the organisers' result
**[guess]**. The fix is cheap: detect a fresh episode inside the exported module (all ten frames
identical and last action zero) and zero the memory explicitly.

### 5.3 The sprint tuner **[code: es_speed.py]**

- Start: Ajitesh's conv+GRU policy ("fast_aux", top 5.9 m/s on the board) **[memory note]**.
- Tuned: last actor layer + three bias vectors (4,880 numbers), section 3.7.
- Each candidate: 6 rollouts of 8 s on flat ground in the organisers' CPU evaluator: forward 6.5, 8.0
  and 1.0 m/s; sideways -1.0; yaw ±2.0.
- Fitness:

      F = mean(v_x at commands >= 6) - 6 x (falls) - 6 x (runs with a leg hit) - 2 |v_x(1.0) - 0.95|

- Every 5 generations: a 30-command board check; the best fall-free result is saved.

What the tuner cannot see, by construction:

| Not in `F` | Result in the field **[log]** |
|---|---|
| any terrain but flat | gait breaks near 4 m/s on bumps, grass, marble |
| friction other than the evaluator's 0.8 | grass (0.6) and marble (0.4) fail |
| command changes, stop | falls at the final stop |
| turn at speed | no yaw response at speed, lane exits |
| runs longer than 8 s | 3.8 to 5.2 m drift per 100 m |
| noise, delay, payload, pushes | untested |
| the 80 % torque rule | broken for 1 to 1.7 s in every sprint |

The tuner found a real 7.6 m/s gait, which proves the physics of section 2 allows it. It found it as
a single point in a very large space, with nothing around it.

### 5.4 Router and student

`router.py`: sprint network if `c_x >= 4.5` and `|c_y|, |c_z| < 0.25`, else policy 1700 with the forward
command clipped to 3.5. Both networks run every tick so the GRU stays warm.

The hard switch creates two problems the student inherits:
- Between 3.5 and 4.5 m/s nothing is trained: 1700 is told 3.5, the sprint is not active.
- At the switch the action jumps between two unrelated gaits. The student copies a discontinuity
  through a smooth network, so near the boundary it outputs a blend that neither teacher would
  produce. Falls when the command drops through 4.5 **[log: 6 of 8 switch tests]** fit this.

The DAgger student and its limits are in 3.6. dark-alt (dag4C_r8) used a better teacher (braking and
turning data, bump-course labels from a second teacher capped at 3.5 m/s **[code: collector.py
`bump_teacher`]**) and passes flat with the stop, 3 of 3 at 7.06 m/s **[log]**. It still fails rough
ground because the label there is "drive like the slow teacher while being asked for full speed",
which the student mixes with the sprint gait.

---

## 6. Our RL fine-tune ("best world") and why sprint_a collapsed

Source: `adapt/bestworld.py`, `adapt/bestworld_env.py`, `adapt/recipes.py`, `adapt/configs/bw_sprint.json`,
and the H100 log `inf/sprint/sprint_a_9528.out` (2000 iterations, 393 million steps, 5 h 27 min).

### 6.1 The recipe **[code]**

- Simulator: the organisers' mjlab task (GPU, MuJoCo-Warp), with our "evalphys" patch that copies the
  CPU evaluator's wheel contact (section 8.5). 6,144 robots, 32 steps per iteration.
- Start: the submitted student. Memory actor (GRU 256 plus leaky integrators).
- Loss: `L_PPO + bc_coef x L_BC + memory side tasks`, with

      L_BC = E[ 1{A < 0.25} x Huber(mu - mu_teacher(route(cmd))) ],   bc_coef 1.0 -> 0.3 over 600 iterations

  Four teachers chosen by the command: "self" (the submission) for fast straight commands, "agile"
  for fast turns and 2 to 4.5 m/s, "side" for sideways and yaw, "low" (1700) otherwise.
- Rewards added: `directional_progress = min(v·u, |c|)` weight 1; `overspeed` weight -1;
  `speed_bonus = clamp(v_x - 6, 0, 2)` when c_x >= 6, weight 3; `torque_barrier` (fraction of joints
  above the barrier) weight -2.5; `straight_hold = (dyaw/0.05)² + (v_y/0.2)² + (w_z/0.2)²` on sprint
  robots, weight -0.05; fall penalty -10.
- Terminations as constraints: `torque_sustained` (any joint over 80 % of available torque for more
  than 0.1 s, then terminate with probability p = 0.5, ramped in over 300 iterations) and
  `self_contact` (p = 0.25).
- Half the robots get straight 6 to 8 m/s commands.

### 6.2 What the log shows **[log]**

Sampled every 200 iterations:

| Iteration | 0 | 200 | 400 | 600 | 800 | 1000 | 1200 | 1400 | 1600 | 1800 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ended by torque rule | 0.5 | 11.3 | 8.2 | 7.5 | 9.0 | 7.7 | 8.9 | 9.3 | 8.9 | 9.2 | 10.0 |
| ended by fall | 0.1 | 1.5 | 1.8 | 0.9 | 1.1 | 1.0 | 1.6 | 1.2 | 0.9 | 0.9 | 1.6 |
| ended by time-out | 7.8 | 5.4 | 6.1 | 6.6 | 6.5 | 6.3 | 6.5 | 6.8 | 6.7 | 7.1 | 6.1 |
| speed error (m/s) | 0.22 | 2.33 | 2.89 | 3.11 | 3.11 | 3.00 | 3.02 | 2.82 | 2.82 | 2.65 | 2.30 |
| speed_bonus reward | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| learning rate | 1e-4 | 3.4e-4 | 1.5e-4 | 1e-4 | 1.1e-4 | 1.5e-5 | 1.5e-5 | 5e-5 | 2.3e-5 | 1e-5 | 1e-5 |

Last iteration: KL 0.044 against a target of 0.01; largest probability ratio 10; clip fraction 29 %;
head gradient norm 990 before clipping at 1.0; advantage skew -8.5; "student to agile teacher" gap
0.90; lateral-speed estimate correlation 0.55; GPU memory 6.0 GB of 20.

### 6.3 Diagnosis

**(a) The constraint forbids the only way to earn the reward.** From 2.2: at sprint speed the wheels
sit near 36 rad/s where `tau_max` is under 3 N·m, and each stance pushes on them. The submission is
known to exceed 80 % for 1 to 1.7 s per sprint. So with the rule on, a sprinting robot is terminated
within about 0.1 to 0.2 s with probability 0.5 per check. More than half of all episode ends are this
rule from iteration 200 to the end.

**(b) The speed bonus has no slope where the robots are.** `clamp(v_x - 6, 0, 2)` is exactly zero and
flat for every v_x below 6 m/s. Robots were at 3 to 5 m/s. A reward that is constant gives no
gradient, however large its weight. It read 0.0000 for all 2000 iterations.

**(c) Three forces pull in different directions.** Progress reward says "faster". Imitation says "do
the submission's sprint" (bc weight never below 0.3, active on 69 % of samples). The torque
termination says "that sprint ends your episode". The compromise the optimiser found is rolling plus
a half-hearted gait at about 3 to 5 m/s: 2.3 to 3.1 m/s below command.

**(d) The optimiser was unstable, then frozen.** Advantage skew of -8.5 means a few samples (the
terminations) carry huge negative advantages. They produce large gradients (norm 990, clipped 1000x),
big policy jumps (ratio 10, KL four times the target), and the adaptive rule answers by cutting the
learning rate to its floor. After iteration 1000 the measured update size is zero. The run spent its
second half doing nothing.

**(e) Capacity was wasted.** 6 GB of a 20 GB slice. Three times more robots would have fit.

The four paused runs on param_iuac (B850, C800, D700, E800) use the same recipe **[memory note]**; I
could not read them today, but the same mechanism is expected.

### 6.4 Lessons that go into the plan

1. Decide first whether the sprint must obey the 80 % rule. If yes, the gait itself must change
   (slower wheels, more leg work, see 2.2) and the anchor to the old sprint must go. If no, the rule
   must not be a termination in sprint training.
2. A reward must have slope where the policy currently is. Use `v_x` capped at the command (progress)
   or a soft-plus, never a dead zone.
3. Never combine "imitate X" with "X is forbidden".
4. Normalise or clip advantages per batch against outliers; watch KL and the learning rate; stop a
   run whose learning rate has sat at the floor for 100 iterations.
5. A 20-iteration smoke test that prints every reward term would have caught (b) in three minutes.

---

## 7. The other team policies **[earlier unless marked]**

Details and formulas are in `policy-methods-maths-2026-11-04.md`. Summary with the physics of section 2
applied:

| Policy | Core idea | What the maths says | Result |
|---|---|---|---|
| HIM s3 + mirror | estimator `v_hat` + contrastive latent (SwAV, 32 prototypes) on 6 frames | best latent for disturbance rejection; no rhythm, no speed push | most robust under stress, reliable only to 2.3 m/s, overshoots low commands by 11 to 13 % |
| DRACO | CaT constraints + skating reward + realism (latency on all joints, battery sag, encoder bias) | the right constraint tool (3.8); wheels left out of the torque constraint, threshold 0.90 instead of 0.80 | best realism model; never reached a gate pass |
| DRACO cheetah | CPG clock fed to the policy (sin/cos of 4 phases, 3 Hz) | right idea for 2.5 (policy sees its rhythm) but 3 Hz fixed; clock not in the export | pilots only |
| RMA4 | teacher with privileged factors, then history -> latent regression; CPG added to actions | CPG runs on episode time in the env, lost at deploy; 2000 of 16000 iterations | not finished |
| policy 1700 | Aux-PPO v2 at iteration 1700 (section 4) | no turn-at-speed data | 0 falls to 3.5 m/s straight; rolls under steering |

Common gaps across all of them: rhythm outside the network or absent; no turn-at-speed; no stop
skill; constraint as penalty; one seed; chosen by a benchmark that stops at 4.25 m/s.

---

## 8. The benchmarks: what each computes and what each misses

### 8.1 Organisers' evaluator **[code: eval_policy_dhav1w.py, eval_hs_dhav1w.sh]**

- One command held for 8 s (terrain pass: 6 s); statistics after a 2.5 s transient.
- Flat pass: vx -2 to 3, vy ±1.5, wz ±2, plus pose sweeps. Terrain pass (flat, uneven 6 cm, stairs
  8 cm): vx up to 2, vy ±1, wz ±1.5. Drop is opt-in. Payload is an option (kg and height).
- "Fell" means: upright for less than 95 % of the run, or mean height below 0.1 m, where upright is
  `g_z < -0.436` (tilt under about 64°).

  A fall in the last 5 % of a run (0.4 s of 8 s) is **not** counted. A policy can look clean here and
  still be falling at the end of each run.
- No command changes, no long runs, no steering, no stop.
- The policy's memory is not reset between runs (5.2).

### 8.2 envsuite v1.2.2 **[earlier: xfarm-analysis.md; code: metrics_v12.py]**

Lexicographic ranking: gate, robust speed, max reliable speed (MRS), degradation, dash time, hardware
load, top speed, cost of transport.

    gate fails if any gate point has: survival < 1, self-collision, tilt >= 70°, or any joint with
                                      |tau| / tau_max(w) > 0.8 for longer than 0.1 s
    MRS  = last command c in the chain with all seeds alive and |mean v_x - c| / c <= 10 %
    CoT  = sum |tau dq| dt / (m g distance)

Weak points for our purpose:
- Commands stop at 4.25 m/s. Everything above is invisible. The top five rows of our leaderboard have
  identical numbers (MRS 3.50, dash 31.78 s) **[code: LEADERBOARD.md]**.
- Stress tests run at a fixed 2 m/s. A push at 7 m/s is never tested.
- 3 seeds per point.

### 8.3 bench_v2 (our 92 runs) **[memory note]**

Battery, command switches, dash, payload, push, torque. No full-stick courses on rough ground, no
steering driver, no end stop. It said "0 falls" for a policy the judges marked as fallen.

### 8.4 farm_speed **[code: scoring_v2.md, farms.py, scenarios.py]**

Five 100 m courses x 3 seeds, full stick at the policy's own `vx_max`, a driver steering to the lane
centre (law in 2.4), lane half-width 2.5 m, then command 0 for 6 s on a 30 m run-out.

    run points = 100 x (100 m / time) / 5.54        fall or no finish = 0
    score = mean over 5 courses of the mean over 3 seeds

Written by a teammate on 8 Nov; "the 5.54 reference is a choice, not a measurement". It is our best
check today and it is still a guess at the judges' test. It has no stairs, drop, slope, payload or
push course in its score (those run but are unscored).

### 8.5 The simulators do not agree with each other **[code: bestworld_env.py `evalphys_part` docstring, sprint log]**

| Setting | Organisers' training task (GPU) | Organisers' CPU evaluator |
|---|---|---|
| wheel contact dimension | 3 (sliding friction only) | 6 (adds rolling and torsional friction) |
| wheel friction | 0.6 | (0.8, 0.02, 0.01) |
| contact softness (solimp width) | 23 mm (soft) | 1 mm (stiff) |
| physics step | 2 ms in our runs (the log shows the scene's 0.002 overriding the robot's 0.0005) | 0.5 ms |
| integrator, impratio | Euler-type, 1 | RK4, 100 |

Our own comment in the code says "policies tuned in one fail in the other". Ajitesh's MJX environment
is a third variant. The ES sprint was tuned only in the right-hand column.

We do not know which column the hidden test uses. If it uses the left one (or anything softer or
more slippery than 0.8), the sprint gait meets grass-like friction on "flat" ground, and farm_speed
already shows it fails at friction 0.6 **[log]**. This is a second candidate cause of the judges'
result **[guess]**.

### 8.6 Three seeds prove very little

If a policy's true fall probability per run is p, the chance of n clean runs is `(1 - p)^n`. Seeing n
clean runs only tells us, with 95 % confidence, that `p < 1 - 0.05^(1/n) ≈ 3 / n`.

| clean runs | 3 | 15 | 30 | 150 | 300 |
|---|---|---|---|---|---|
| p could still be up to | 63 % | 18 % | 9.5 % | 2.0 % | 1.0 % |

And if the judges run K scenarios each with fall probability p, the chance to be ranked is
`(1 - p)^K`. With K = 5 scenarios x 3 seeds = 15 and p = 5 %, that is 46 %. To be ranked 95 % of the
time over 15 runs we need p under 0.34 %, which takes about 900 clean runs to demonstrate. "Zero falls"
is a statistical claim, and our benchmarks have been two orders of magnitude too small to make it.

---

## 9. What the organisers probably test

Facts **[memory note of 10 Nov, user]**: five scenarios; a team is ranked only with no fall and no
self-collision in all; our result was "fell, self-collision, max vx 2.98"; rank 1 is 6.21 m/s; the
organisers' own baseline is 5.54 m/s.

Evidence in their code:

| Set | Members | Source |
|---|---|---|
| A: their training terrain mix, "five-column" | flat, random rough (0.5 to 10 cm), slope up 25°, slope down 25°, drop platform | phase1_highspeed_env_cfg.py |
| B: their evaluator's terrains + options | flat, uneven 6 cm, stairs 8 cm, drop, payload | eval_policy_dhav1w.py |
| C: the problem statement's list | 10 cm obstacles, 10 kg payload with COM shift, 250 N push, unknown friction, self-collision, 70° tilt | README section 6, PS |

Set A has exactly five members and is what their baseline was trained on. A baseline that reaches
5.54 m/s must have been trained with a higher speed ceiling than the public task (which caps at 3)
but most likely on the same five columns. So Set A is my first guess for "five scenarios" **[guess]**,
Set B second.

What "max vx 2.98" tells us:
- It is the speed of plain rolling. Our policy sprints only on straight commands of 4.5 m/s or more,
  in the stiff 0.8-friction contact model, on flat ground. If any of those conditions is missing it
  rolls, at about 3 m/s.
- So either they never commanded above 4.5 (unlikely, since rank 1 shows 6.21), or the sprint broke in
  their world: different contact physics (8.5), rough or sloped ground (Set A has four non-flat
  columns), or a stale memory (5.2) **[guess]**.
- "Fell" and "self-collision" on Set A are expected from what we know: our policies fail drop tests
  3 of 15, were never trained on 25° slopes (Aux-PPO: 10° at most), and break on rough ground at speed.

What cannot be settled from files: the command profile (constant, ramp, or driver), the duration,
whether max vx is a peak or a mean, and which physics. **One question to the organisers, "is the
hidden test run with scripts/eval_policy_dhav1w.py physics or with the mjlab task physics?", would
remove the largest unknown.** Asking is within the rules of most contests; your call.

Until then the only safe target is the union: Sets A, B and C plus farm_speed, in both contact models.

---

## 10. Design of the benchmark we actually want ("farm_all")

### 10.1 Principles

1. **A policy is "safe" only as a statistical statement.** Target: fall probability under 0.5 % per
   run with 95 % confidence, i.e. 600 clean runs spread over the scenario families, before anything
   is submitted. A quick tier of about 60 runs is used during training only to reject bad candidates.
2. **Every scenario is a family, not a point.** Each has random seeds for terrain shape, friction,
   payload, delay and command timing. A fixed scenario gets overfitted (that is what happened to the
   flat sprint).
3. **Both contact models.** Every family runs in the stiff CPU-evaluator contact and in the soft
   training contact (8.5).
4. **Commands are scripts.** Constant, ramp, step to zero, driver with noise and reaction delay,
   random joystick.
5. **Report the same numbers always:** falls, self-collisions, average speed at 6 to 8 m/s commands,
   top speed, 100 m time, plus torque-rule time and lane drift.
6. **Memory state.** Each scenario is run twice: fresh policy, and policy reused after a fall, to
   catch the reset problem (5.2).

### 10.2 The coverage matrix

Columns are command scripts; rows are worlds. "x" = in the full tier; "q" = also in the quick tier.

| World \ command | hold | ramp up/down | full stick + driver + stop | step to zero | turn at speed | reverse / sideways | fine control 0.1-1 m/s |
|---|---|---|---|---|---|---|---|
| flat, mu 0.8 | q | x | q | q | q | x | q |
| flat, mu 0.2 to 0.6 (marble, wet) | x | x | q | q | x | x | x |
| grass: mu 0.6, 1.5 cm, drag 0.05 | x | x | q | x | x | | |
| rough 0.5 to 10 cm (Set A) | q | x | x | x | x | x | x |
| bumps 5 cm, continuous | x | | q | x | x | | |
| bumps 10 cm, continuous | x | | q | x | | | |
| stairs 5 / 8 / 10 cm up and down | q | | | | | x | x |
| slope ±25°, side slope 15° (Set A) | q | x | | x | x | | x |
| drop 0.1 to 0.2 m (Set A, B) | q | | | | | | |
| sand: drag 0.2, soft contact | x | | x | | | | x |
| gravel: 1 to 3 cm noise, mu varying per patch | x | | x | | x | | |
| forest: sparse 5 to 10 cm bars (roots) | x | | x | | | | |
| payload 10 kg, COM ±7 cm, +14 cm | q | x | q | x | x | | |
| push 250 N x 0.1 s at 0, 2, 4, 6 m/s | q | | x | | | | |
| delay 0 to 60 ms, motor 80 %, voltage sag | x | | q | x | | | |
| sensor noise and bias | x | | x | | | | |

### 10.3 Scores

- **Safety gate:** zero falls and zero self-collisions in the tier. No exceptions, no averaging.
- **Speed score:** farm_speed's points, plus the same formula on the Set A rows.
- **Per-surface speed table:** best safe speed found on each row. This is the number that tells us
  whether section 2.7's limits are being approached.
- **Dash model check:** fit `T = 100 / v + v / (2a)` to each dash to report v and a separately (2.3).

### 10.4 Cost

A 100 m run is about 20 s of simulated time and about 10 to 20 s of CPU on one core **[guess from the
8 min for a farm_speed run on 48 cores]**. 600 runs is roughly 2 to 3 node-hours on a 48-core node.
The quick tier is a few minutes. Affordable after every training run.

---

## 11. Design of the training pipeline (xfarm)

What xfarm has today **[code: repos/xfarm]**: experiment folders, queue and workers, Kaggle / Colab /
PARAM runners, export, publish to the leaderboard, plus training-side modules `randomisation.py`
(section-7 randomisation), `realism.py` (motor strength, voltage, gains), `gate_terms.py`
(self-contact, mechanical power terms), `terrain_set.py`, `slew.py` (wheel slew), `deploy_wrap.py`
(governor and CPG inside the export), `nan_guard.py`, `train_metrics.py` (only for rsl_rl runners).

What it lacks, and the design to add:

**11.1 One scenario source for training and testing.** A scenario is a small file: world generator +
parameter ranges + command script. The benchmark reads it with test seeds and narrow ranges; training
reads the same file with training seeds and wider ranges. A new failure found in testing becomes a
training scenario by adding one file. This closes the loop that failed us.

**11.2 Command-script library** (training and test): hold; ramp at ±1 to ±4 m/s²; step to zero from
any speed; driver model (2.4 law) with gain, delay and noise randomised; joystick random walk
(Ornstein-Uhlenbeck) clipped to the policy's declared limits; sprint with small yaw commands inside
`|wz| <= 2.5 / v`.

**11.3 Physics randomisation over simulators.** Contact dimension 3 or 6, wheel friction 0.2 to 1.0
with rolling friction 0 to 0.03, contact softness 1 to 25 mm, physics step 0.5 to 2 ms where the GPU
allows. A policy that works across this band does not care which one the judges use.

**11.4 Constraint manager.** Each constraint (torque rule with the gate's exact formula and wheels
included, self-contact, tilt, joint limits) has: a measured violation rate, a termination probability
that ramps with a schedule, and an automatic hold: if a constraint ends more than 20 % of episodes
the ramp pauses. That rule alone would have stopped sprint_a's collapse.

**11.5 Health checks, automatic.**
- Smoke test (20 iterations): every reward term non-zero somewhere, no NaN, GPU memory above 80 %.
- During a run: stop if the learning rate sits at its floor for 100 iterations, if KL stays above
  3 x target, or if any termination cause exceeds 50 %.
- Works for custom trainers too (Aux-PPO, best-world), not only rsl_rl.

**11.6 Selection.** Every saved checkpoint goes through the quick tier automatically; the best five
through the full tier. Three training seeds per recipe; a recipe is judged by its worst seed.
Results are stored beside the weights with code version, config and seed.

**11.7 Export contract tests.** Before any policy is called a candidate: memory resets on a fresh
episode; batch size 1 and N give the same action; the action is identical in our suite and in the
organisers' script on the same observation stream; no hand controller in the export that was not
active in training.

**11.8 Private by construction.** Nothing in this design uploads anything. Results stay on the
servers and in private repos, as now.

---

## 12. The solution I propose

### 12.1 The policy we are building

One recurrent network (conv encoder + GRU, as in the submission) with three additions:

1. **A rhythm it owns.** Internal phase `phi` with `phi_{t+1} = phi_t + 2 pi f_t dt`, where the network
   outputs the frequency `f_t` (0 to 8 Hz). `sin phi, cos phi` are fed back as inputs. The network
   chooses stride rate by speed (2.5: 2.4 Hz at 4.8 m/s, 6.3 Hz at 7.6 m/s) and the clock is inside the
   exported file. Contact-timing rewards are defined against this visible phase, so the reward is a
   function of what the policy sees (fixes 4.4).
2. **A ground-feel head.** The estimator predicts roughness, friction and drag (side tasks, as in
   Aux-PPO). From them a learned or simple rule sets a speed limit `v_safe(ground)`. The effective
   command is `min(c_x, v_safe)`.
3. **Command shaping from physics inside the export**, trained with it on:

       dc_x/dt in [-2.5, +3.5] m/s²        (2.4 braking limit, 2.3 acceleration)
       |c_z| <= 2.5 / max(v, 1)            (2.4 rollover limit)
       both tightened 20 % when the estimated payload is high

   Plus an explicit memory reset when a fresh episode is detected (5.2).

Why one network and not a router: the switch between two gaits is where we fell (5.4). A single
policy trained across the speed range has a continuous transition.

### 12.2 The training problem, written properly

    maximise    E[ sum_t  min(v·u, |c|) ]  -  small regularisers (energy, smoothness)
    subject to  P(fall) -> 0,  P(self-contact) -> 0,
                torque rule: time above 80 % <= 0.1 s      (see the decision below)
    over        scenario families of section 10 x command scripts x randomised physics

- The speed reward is progress capped at the (shaped) command: it has slope everywhere (6.3 b).
- Constraints are terminations with the manager of 11.4, not penalties (3.8).
- The critic gets privileged information (true velocity, friction, terrain scan, payload, push).
- Mirror loss with separate memories; estimator side tasks; advantage clipping.
- gamma 0.995 for the stop and brake skills (3.2).

**Decision needed on the torque rule.** The leaderboard rule as you reported it is "no fall, no
self-collision". The 80 % torque rule is our own suite's gate, taken from the team doc. If the judges
do not apply it, enforcing it costs us most of the sprint (2.2: 8.5 N per wheel at 36 rad/s). My
proposal: train two variants from Stage 2 on: (i) rule-free above 4 m/s, (ii) rule-compliant with
slower wheels. Keep (ii) if its speed loss is under 10 %, because it is also kinder to the real
motors in the 60 % hardware dash.

### 12.3 Curriculum

Order matters because the sprint is a narrow skill (5.3) and RL noise destroys narrow skills (6).

1. **Widen the sprint on flat first.** Warm start from the submission. Flat ground, straight
   commands, but randomised friction (0.4 to 1.0), both contact models, delay 0 to 40 ms, sensor
   noise, payload 0 to 5 kg. Low action noise (std 0.05 to 0.1). Anchor to the old gait fading over
   500 iterations. No torque termination yet. Pass condition: 7 m/s with zero falls in 300 runs across
   that band. This step alone tells us whether the 7.6 m/s gait can be made robust at all.
2. **Add command scripts:** stop, ramps, steering inside the rollover limit, driver. Pass: farm_speed
   flat course 30 of 30 including the stop.
3. **Add grounds one at a time:** marble, grass, 5 cm bumps, rough to 10 cm, with the ground-feel head
   and `v_safe`. Pass per ground: zero falls in the quick tier; record the safe speed.
4. **Add the hard set:** 10 cm bumps, stairs, 25° slopes, drop, pushes at speed, 10 kg payload.
5. **Fine control and the rest:** low-speed tracking, reverse, sideways, turn in place, sand, gravel,
   forest.
6. **Constraint ramp** for the rule-compliant variant; then the 600-run full tier.

If step 1 fails (the old gait cannot be widened), the fallback is to learn the sprint from the
rule-compliant side: start from 1700's 3.5 m/s, raise the command ceiling 0.25 m/s at a time with
strict thresholds (10 % error, zero falls), with the visible clock. Slower, but it does not depend
on a fragile starting point.

### 12.4 Stages and gates

| Stage | Work | Needs | Exit condition |
|---|---|---|---|
| 0 | Truth table: all policies x (Set A, Set B, farm_speed) x both contact models, 30 seeds; measure the safe speed per surface; test memory reset after a fall | CPU nodes | table done; section 2.7 guesses replaced by numbers |
| 1 | Fallback: dark-alt + command shaping + memory reset + speed cap; search the highest cap with zero falls on farm_all quick tier, then full tier | CPU only | a rankable policy in hand |
| 2 | Pipeline: scenario files, command scripts, constraint manager, health checks, auto-gating (section 11) | laptop edits, small GPU smoke tests | sprint_a's failure reproduced and caught by the checks |
| 3 | Curriculum steps 1-3 (12.3), 3 seeds | H100 slice or A100s, full VRAM | farm_speed 5 courses clean, 30 seeds each |
| 4 | Curriculum steps 4-6, both torque variants | same | farm_all full tier clean |
| 5 | Speed: wheel/leg split of 2.2, stride frequency, acceleration (2.3) | same | flat 8+ m/s, a >= 3 m/s² |
| 6 | Sim-to-real: delay to 60 ms, bias, wear, a second simulator | same | no fall across the realism band |

I will ask before placing any training, as agreed.

### 12.5 Risks

| Risk | Sign | Answer |
|---|---|---|
| the 7.6 m/s gait cannot be made robust | step 1 stuck under 6 m/s after 1000 iterations | fallback path in 12.3 |
| judges use physics we did not cover | Stage 0 shows large differences between contact models | randomise over both (11.3); ask the organisers |
| "zero falls" claimed on too few runs | fewer than 600 clean runs | do not submit before the full tier |
| speed lost to the torque rule | variant (ii) more than 10 % slower | submit (i) if the judges do not apply the rule |
| real robot differs (60 % of marks) | only two attempts | Stage 6; prefer the slower, rule-compliant variant on hardware |

### 12.6 Related work to check **[memory; verify before citing]**

- PPO: Schulman et al. 2017. GAE: Schulman et al. 2016. Massively parallel training and terrain
  curriculum: Rudin et al. 2022 (legged_gym).
- Teacher-student with privileged information: Lee et al. 2020; RMA: Kumar et al. 2021.
- Velocity/latent estimators: DreamWaQ (Nahrendra et al. 2023); HIMLoco (Long et al. 2024).
- Fast running with a command curriculum: Margolis et al. 2022 ("Rapid Locomotion", grid-adaptive
  curriculum); gait-conditioned policies: Margolis and Agrawal 2023 ("Walk These Ways").
- Wheeled-legged: Bjelonic et al. (ANYmal on wheels); Lee, Bjelonic et al. 2024 (learned
  wheeled-legged navigation and locomotion).
- Constraints: Chane-Sane et al. 2024 (CaT); Kim et al. 2024 (constraints in legged RL).
- Symmetry: Mittal et al. 2024. H-infinity adversary: Long et al. 2024. DAgger: Ross et al. 2011.
  ES: Salimans et al. 2017. Actuator modelling: Hwangbo et al. 2019.

I have not looked these up today. A proper literature pass (finding the papers, reading the method
sections, and mapping each idea to a line in our code) is a separate piece of work I can do next if
you want it.

### 12.7 Reward catalogue, for discussion

Every reward term we should consider for the new policy, in one place. It folds in the decisions of
Part C (one rule-compliant variant, torque clamp of 21.1, state-relative commands) and the lessons of
4.4 and 6.4. Weights are starting points only **[guess]**; they are what we tune
in the smoke tests. Notation: `c` command, `u` unit command direction, `v` body velocity,
`phi` the policy's own visible phase (12.1), `v_safe` the ground-feel speed limit (12.1),
`c_eff = min(c_x, v_safe)`.

**Rules every term must pass before it goes in.**

1. It has slope where the policy is now (6.3 b). No dead zones like `clamp(v - 6, 0, 2)`.
2. It is a function of what the actor or the critic sees. No hidden clocks (4.4).
3. It never pays for imitating something another rule forbids (6.3 c).
4. It shows a non-zero value somewhere in the 20-iteration smoke test (11.5).
5. Hard rules (fall, self-collision, torque) are enforced by clamp or termination, not bought with reward. Reward terms for them are only shaping and backstop.

#### A. Task: what we pay for

| # | Term | Formula | Active when | Start weight | Source, status |
|---|---|---|---|---|---|
| A1 | progress | `min(v·u, c_eff)` | always | +2.0 | bestworld `directional_progress`, now capped at `c_eff` so sand does not ask for 4.8 m/s. Replaces the track_vx linear part and speed_bonus |
| A2 | speed precision | `exp(-(v_x - c_eff)² / s²)`, `s = max(0.15, 0.1 c_eff)` | always | +1.5 | Aux-PPO track_vx, tightened from 0.2 to 0.1 so it matches the 10 % MRS rule (8.2) |
| A3 | yaw tracking | `exp(-(w_z - c_z)² / s_w²)` | always | +1.0 | Aux-PPO, keep |
| A4 | sideways tracking | `exp(-(v_y - c_y)² / 0.0625)` | always | +1.0 | Aux-PPO, keep |
| A5 | acceleration | `min(dv_x/dt, 3) / 3` | `c_eff - v_x > 0.5` | +0.5 | new; 2.3 shows 3 m/s² saves as much time as +0.5 m/s of top speed |
| A6 | braking quality | `-max(0, \|dv_x/dt\| - 2.5)²`, and `-v_x²` after the stop window | `c_x` dropped by more than 2 m/s in the last 3 s | -1.0 | new; 2.4 braking limit; the stop is where the submission fell |
| A7 | heading hold | `sin²(yaw - yaw_ref)`, `yaw_ref` set when the command starts | straight commands | -6.0 | Aux-PPO, keep; not RMA4's world-frame version (16) |
| A8 | lane hold | `v_y² + 0.25 clip(y - y_ref, ±1.5)²` | straight commands | -2.5 | Aux-PPO, keep; Stage 0a shows 29 of 30 lane exits on the dash |
| A9 | stand still | pose error | `c = 0` and `v < 0.2` | -1.0 | Aux-PPO, keep |

#### B. Gait and rhythm

| # | Term | Formula | Active when | Start weight | Source, status |
|---|---|---|---|---|---|
| B1 | contact timing | `+1` per leg when its contact matches `sign(sin(phi + offset_leg))` | `c_eff > 3` | +0.6 | replaces Aux-PPO's hidden-clock gates; the phase is now visible (12.1) |
| B2 | sweep and return | backward foot speed in stance, forward in swing, both gated by `phi` | `c_eff > 3` | +1.0 | Aux-PPO skate_sweep, re-gated on the visible phase |
| B3 | swing clearance | `-(h_swing - h_target)²`, `h_target` from ground feel (3 cm flat, 6 to 8 cm rough) | swing legs | -0.4 | Aux-PPO skate_clearance, made ground-dependent (Walk These Ways: higher swing is more robust) |
| B4 | frequency smoothness | `-(f_t - f_{t-1})²` | always | -0.1 | new; stops the network jumping stride rate, the failure behind RMA4's phase jump (16) |
| B5 | wheel speed headroom | `-max(0, \|w\| - 34)²` | stance wheels | -0.2 | new; pushes the gait toward the compliant wheel/leg split of 21.3. May be redundant with the clamp |

#### C. Stability and margins

| # | Term | Formula | Active when | Start weight | Source, status |
|---|---|---|---|---|---|
| C1 | orientation | `g_x² + (g_y - g_y*)²`, `g_y*` from the C4 lean | always | -5.0 | Aux-PPO, changed so it does not fight the lean |
| C2 | body rates | `w_x² + w_y²`; `v_z²` | always | -0.05; -2.0 | Aux-PPO, keep |
| C3 | base height | `exp(-(h - h*)² / 0.01)`, lower `h*` with payload and at speed | always | +0.5 | Aux-PPO, keep; a crouch also helps the push case (2.4) |
| C4 | lean into turns | `-(roll + v w_z / g)²` | `\|w_z\| > 0.05` and `v > 1.5` | -1.0 | new; Eisman et al., 17.4 |
| C5 | ZMP margin | `-max(0, 0.05 - d_zmp)²`, `d_zmp` = distance from pressure point to support edge | always (simulator state) | -1.0 | new; RoboGauge (20.2); warns before a tip, not after |
| C6 | friction margin | `-max(0, \|F_t\| / (mu F_n) - 0.8)²` per wheel | wheels in contact | -0.5 | new; RoboGauge; key on marble (Stage 0a: 28 to 30 falls of 30) |
| C7 | load transfer | `-LTR²` | turns | -0.5 | new; Eisman et al.; may overlap C4 |

#### D. Hardware, torque rule and efficiency

| # | Term | Formula | Active when | Start weight | Source, status |
|---|---|---|---|---|---|
| D1 | torque reserve backstop | `sum max(0, rho - 0.7)²` over all 16 joints, averaged over substeps | always | -2.5 | Aux-PPO torque_sat with wheels kept in; the clamp (21.1) does the main work |
| D2 | power sharing | `-var(\|tau_i w_i\|)` over the 4 wheels | always | -0.01 | new; DreamWaQ; one wheel caused 360 of 387 gate trips |
| D3 | wheel slip | `sum slip²` | `v_x > 0.5` | -0.2 | Aux-PPO, keep |
| D4 | energy | `sum \|tau dq\|` | always | -1e-4 | Aux-PPO, keep, but without the 65 % relief at speed |
| D5 | action rate, smoothness | first and second differences of the action | always | -0.01; -0.005 | Aux-PPO, keep; matters more with 20 to 60 ms delay |
| D6 | joint limits, joint speed reserve | soft limit violation; `max(0, \|dq\| / w_0 - 0.85)²` | always | -10.0; -1.0 | Aux-PPO plus DRACO's joint speed reserve |
| D7 | wheel target difference | left-right and front-rear wheel target differences, squared | straight commands | -2.0 | Aux-PPO, keep |

#### E. Safety: constraints first, reward only as backstop

| # | Rule | How it is enforced | Reward part | Source, status |
|---|---|---|---|---|
| E1 | fall (tilt, trunk contact, height) | termination | -2 at termination (the lost future does most of the work, 4.4) | keep |
| E2 | self-collision | CaT, p up to 0.9 (DRACO) | `-max(0.22 - d, 0)² / 0.01`, d = front-rear wheel gap per side, weight -5 | Aux-PPO cross_leg_clearance plus CaT |
| E3 | torque rule | clamp (21.1) plus CaT with p <= 0.25, no reset | D1 | Part C decision |
| E4 | tilt over 34°, roll/pitch rate over 4 rad/s | CaT, p up to 0.5 | C1, C2 | DRACO |

**Not rewards, but trained beside them:** estimator side tasks (12.1, 20.3), the mirror loss with
separate memories (3.5), and an anchor to gait timing only, never to the submission's actions (21.4).

**Dropped on purpose.** `speed_bonus = clamp(v_x - 6, 0, 2)` (dead zone, 6.3 b); behaviour cloning
of the submission (it breaks the torque rule, 21.4); the 65 % energy relief in overdrive (it pays for
exactly the torque use the rule forbids).

**Open points for the discussion.**

1. A1 plus A2, or A2 alone? A1 alone makes "slightly slow" comfortable; A2 alone gives no gradient far from the command.
2. Keep explicit skating terms (B1, B2), or give only the visible phase and let the gait emerge? Explicit terms learn faster but build in assumptions like Aux-PPO's fixed 2.6 Hz.
3. C5 to C7 use simulator-only quantities. That is fine for a reward (the critic sees them too), but check that the policy can feel them from its history.
4. B5: keep it as shaping, or trust the clamp alone?
5. Weights: start from Aux-PPO's set (4.4) and change only the new terms, so any regression traces back to one change.

### 12.8 The wider list: every candidate term and its alternatives

12.7 is a first-pass set with start weights. This section is the wider list behind it: every term
we could use, including alternatives to rows of 12.7. Nothing here is decided.

Where the two sections differ, and we must choose:

- **Wheel slip.** 12.7 (D3) keeps today's term, which is off below 0.5 m/s. F1 here has no such gate,
  because the gate makes wheel spin at the start of a dash free.
- **Energy.** 12.7 (D4) keeps `sum |tau dq|`. F5 here divides by weight and speed, so it is fair
  across speeds.
- **Fall cost.** 12.7 (E1) keeps -2. H3 and H4 here add an alive bonus and a fixed larger cost.
- **Only in 12.7:** acceleration reward (A5), frequency smoothness (B4), friction margin (C6), load
  transfer (C7), power sharing between wheels (D2), the stop probabilities for each constraint.
- **Only here:** the clamp-honesty term F2, stumble D7, touchdown impact D8, no flight at low speed
  D6, stop distance A6, pose-command tracking A8, leg-to-leg distance over all pairs H1. Per step the reward is
`dt x sum_i w_i r_i`, as in 4.4. All formulas are proposals **[guess]** unless a section is named.

Symbols: `v` body velocity, `c` command, `c_eff = min(c, v_safe(ground))` the command after the
ground limit of 12.1, `u` the unit direction of the command, `w_z` yaw rate, `F_i` ground force on
wheel `i`, `m g` = 225 N, `phi` the visible phase of 12.1, `C_i(phi)` in [0, 1] the planned stance
of leg `i` (1 = on the ground).

Three rules decide if a term is allowed at all:

1. **It must have slope where the policy is now.** A bonus that is zero below 6 m/s teaches nothing
   to a robot at 4 m/s (6.3).
2. **It must depend only on things the policy can see or infer.** No hidden clocks (4.4).
3. **It must not fight another term or a termination.** Copy-the-old-gait plus stop-on-torque was
   such a fight (6.3).

#### A. The task: go where the command says

| # | Term | Formula | What it is for | Watch out |
|---|---|---|---|---|
| A1 | Capped progress | `min(v·u, \|c_eff\|) / max(\|c_eff\|, 0.5)` | The main reward. It grows with speed all the way up to the command, then stops. Faster acceleration earns more by itself, so it also covers the 100 m dash | Pays nothing for precision; needs A2 |
| A2 | Tight tracking | `exp(-\|v_xy - c_xy\|² / s²)`, `s = max(0.25, 0.1 \|c\|)` | Fine control. Half as wide as today's kernel, so "roll at 3.2 when asked for 4.8" earns almost nothing | Alone it has no slope far from the command; that is why A1 exists |
| A3 | Yaw-rate tracking | `exp(-(w_z - c_z)² / 0.25²)` | Turning on command | Today's kernel jumps between 0.05 and 0.5; one width avoids the jump |
| A4 | Overspeed | `-max(0, v·u - \|c\| - 0.3)²` | Do not run faster than asked | Small weight; A1 already stops paying |
| A5 | Stop | when `c = 0`: `-\|v_xy\|² - w_z²` | Come to rest | Needs gamma 0.995 (12.2) |
| A6 | Stop distance | `-max(0, d_after - v0² / (2 x 2.5))²` once per stop | Brake inside the physical limit of 2.4, not later | Only defined in stop scripts |
| A7 | Stand still | pose error and wheel speed² when `c = 0` for over 1 s | Quiet standing | Must not leak into slow driving |
| A8 | Pose command | `exp(-(h - h_cmd)² / 0.01)` plus the same for pitch and roll commands | The contract has 3 pose commands; they must be obeyed | Height is above the local ground, not world height |

Reverse and sideways need no extra term: `u` points wherever the command points.

#### B. Run straight (the standing dash left the lane in 29 of 30 runs, section 22)

| # | Term | Formula | What it is for | Watch out |
|---|---|---|---|---|
| B1 | Heading hold | `-sin²(yaw - yaw_ref)`, `yaw_ref` = integral of `c_z` | No slow turn on a straight command | The policy cannot see yaw, only integrate the gyro. Gyro bias must be in the randomisation |
| B2 | Yaw rate at zero | `-w_z²` when `c_z = 0` | Kills drift at the source | Same as today |
| B3 | Side velocity | `-v_y²` when `c_y = 0` | No crabbing | |
| B4 | Side position | `-clip(y - y_ref, ±1.5)²` | Stay near the line | Position is not observable. Use a small weight, or give it to the critic only |
| B5 | Left-right wheel match | `-(w_L - w_R)²` on measured wheel speeds, weighted by contact | Equal push on both sides | On a commanded turn it must switch off |

#### C. Turn at speed

| # | Term | Formula | What it is for | Watch out |
|---|---|---|---|---|
| C1 | Lean into the turn | `-(roll - roll*)²`, `roll* = -atan(v w_z / g)` clipped to ±0.2 rad | Moves weight to the inside (Eisman et al., section 20) | Must replace the flat-body term E1 during turns, not add to it |
| C2 | Side acceleration | `-max(0, \|v w_z\| - 2.0)²` | Safety net for the 2.0 m/s² limit of 21.4 | Should never fire if the command shaping works |
| C3 | Tip margin | `-max(0, 0.05 - d_zmp)²`, `d_zmp` = distance of the pressure point from the edge of the support | Sees a rollover coming before it happens | Needs contact forces; simulation only, so reward and critic only |

#### D. Rhythm and contacts (all against the visible phase)

| # | Term | Formula | What it is for | Watch out |
|---|---|---|---|---|
| D1 | No force in planned swing | `-(1 - C_i(phi)) (F_i / m g)²` | The leg is really off the ground when the plan says swing | Phase must be an input (12.1) |
| D2 | No lift in planned stance | `-C_i(phi) max(0, h_i - 0.01)²` | The wheel stays down when the plan says stance | |
| D3 | Swing clearance | `-(1 - C_i) max(0, h_clear - h_i)²`, `h_clear = 0.03 + roughness estimate`, up to 0.08 | Lift higher on rough ground | Clearance costs speed (2.6); tie it to the ground estimate |
| D4 | Stance sweep | `C_i x clip(-v_wheel,x relative to body, 0, v_max)` | Today's "skate_sweep": the leg pushes backward while grounded | It prescribes how to run. Use it only to start the gait, then fade it to zero |
| D5 | Frequency prior | `-(f - f*(v))²`, `f*` from 2.5 (2.4 Hz at 4.8 m/s, 6.3 Hz at 7.6 m/s) | Stops silly stride rates early on | Weak weight; the policy should find its own rate |
| D6 | No flight at low speed | `-[no wheel on the ground] x [v < 3]` | Rolling stays rolling | Above 3 m/s flight is allowed |
| D7 | Stumble | `-[F_i,horizontal > 2 F_i,vertical]` | Hitting a bump edge-on | Standard in legged training; counts events, so it is coarse |
| D8 | Touchdown impact | `-max(0, F_i / m g - 1.5)²` | Soft landings; protects hardware and the drop test | |

#### E. Body

| # | Term | Formula | What it is for | Watch out |
|---|---|---|---|---|
| E1 | Flat body | `-(g_x² + g_y²)` against the target pitch and roll (C1, A8) | Upright trunk | Allow a pitch target under hard acceleration, or it fights A1 |
| E2 | Vertical bounce | `-v_z²` | Less bouncing | Running needs some bounce; keep the weight low above 4 m/s |
| E3 | Roll and pitch rate | `-(w_x² + w_y²)` | Calm trunk | |
| E4 | Height | `exp(-(h - h*)² / 0.01)` | Ride height; lower at speed as today | Same as A8 if the pose command is used |

#### F. Wheels and motors

| # | Term | Formula | What it is for | Watch out |
|---|---|---|---|---|
| F1 | Wheel slip | `-sum_i (F_i / m g) (r w_i - v_i,x)² / max(v, 1)²` | Grip. Weighted by contact force and scaled by speed | Today's term is off below 0.5 m/s, so wheel spin at the start of a dash is free. This one has no gate |
| F2 | Ask only for what you can get | `-sum (a_raw - a_clamped)²` | With the torque clamp of 21.1 the motors get less than the network asks. This term teaches the network to ask honestly | Without it the policy never learns the clamp exists |
| F3 | Torque fraction | `-sum max(0, \|tau\| / tau_max(w) - 0.72)²`, averaged over the inner steps | Backstop behind the clamp | Same as today |
| F4 | Speed margin | `-max(0, \|w_wheel\| - 38)²` and `-max(0, \|dq\| - 0.9 w0)²` for legs | Keep away from the no-torque end of the motor curve; the knee is the tight one (9.52 rad/s) | |
| F5 | Energy as cost of transport | `-sum \|tau dq\| / (m g max(v, 1))` | Efficiency that is fair across speeds | Plain `sum \|tau dq\|` punishes going fast |
| F6 | Leg torque | `-sum tau²` | Low effort | Small |
| F7 | Joint limits | soft limit violation | Stay inside the range | Hard limit is a termination |

#### G. Smoothness

| # | Term | Formula | What it is for | Watch out |
|---|---|---|---|---|
| G1 | Action rate | `-\|a_t - a_{t-1}\|²` | No jitter | Legs and wheels have different units; scale each group |
| G2 | Action second difference | `-\|a_t - 2 a_{t-1} + a_{t-2}\|²` | No sawtooth | |
| G3 | Joint acceleration | `-sum ddq²` | Gentle on gears | At 6.3 Hz strides it grows fast; relax with speed |

#### H. Safety

| # | Term | Formula | What it is for | Watch out |
|---|---|---|---|---|
| H1 | Leg-to-leg distance | `-max(0, d_min - d)² / 0.01` over all leg pairs, `d_min` 0.05 m (0.22 m for the front-rear wheels, as today) | Slope before a hit happens | Today only one pair per side is covered |
| H2 | Shin and thigh ground contact | `-[contact]` | Only wheels touch the ground | |
| H3 | Alive bonus | `+1` per step | A policy that tracks badly must still lose something by falling (4.4, "fall cost") | Too large and standing still becomes the best plan; keep it under 20 % of A1 |
| H4 | Fall cost | fixed, about 2 s of full reward | Makes a fall cost the same at every skill level | |

#### What should end the episode instead of costing reward (3.8)

| Event | Kind | Note |
|---|---|---|
| Fall (tilt, trunk contact, body too low) | hard termination | Always |
| Leg-to-leg contact | hard termination once H1 has taught the distance | Zero self-collision is a ranking rule |
| Hard joint limit | hard termination | |
| Torque above 80 % for more than 0.1 s | soft constraint, stop probability rising to 0.25 (15) | With the clamp it should almost never fire |
| Lane exit | termination only in episodes with the steering driver | The lane is not observable without it |

#### Traps we have already walked into

| Trap | Where | Rule it breaks |
|---|---|---|
| Speed bonus that is zero below 6 m/s | 6.3 | 1 |
| Clock in the reward but not in the input | 4.4 | 2 |
| Copy the old gait and stop on torque at once | 6.3 | 3 |
| Tracking kernel so wide that 1 m/s short still pays half | 4.4 | 1 (slope points at the wrong place) |
| Slip penalty switched off below 0.5 m/s | 4.4 | 1 |
| Reward measured on one clean flat world | 3.7 | none of the three; the objective itself was too narrow |

#### Questions to settle together

1. Do we keep the stance-sweep term D4 as a starter, or trust A1 and the phase terms alone?
2. Side position B4: small reward, critic only, or dropped?
3. How big is the alive bonus H3 against A1?
4. One fixed fall cost H4, or scaled with the command speed?
5. Weights. My proposal for a first pass: set every penalty so that a typical violation costs 10 to
   20 % of what A1 pays at that moment, then tune from the logged per-term sums.
6. Which terms change with speed (E2, G3, D6), and do they change by command or by measured speed?

---

## 13. What is still unknown

1. The judges' five scenarios, command profile, and physics (section 9).
2. Whether the judges apply the 80 % torque rule.
3. The measured safe speed per surface (2.7 is hand calculation).
4. Whether the submission's memory misbehaves after a fall in the judges' harness (5.2).
5. param_iuac results (farm_speed details, paused sprint runs): server unreachable today.
6. HIM, DRACO and RMA4 code was not re-read today; section 7 relies on the 4 Nov report.
7. Where "fast_aux" (the 5.9 m/s conv+GRU start point) was trained and with what recipe: its training
   code is not in the repos I read.

---
---

# Part B (added later on 10 Nov): HIM, DRACO and RMA4 code read; literature checked; new server evidence

Labels as before. **[paper]** means I read the paper's text today through the paper database.

## 14. HIM: two different implementations in the team

### 14.1 The method

History of 6 frames -> estimator -> velocity estimate (3) and a latent `z` (16, unit length). Actor input
`[o_t, v_hat, z]` (79 numbers), actor MLP 256-128. Two losses on top of PPO:

    L_vel  = MSE(v_hat, v_true)
    L_swap = -1/2 [ q_t · log softmax(s_s / T) + q_s · log softmax(s_t / T) ]

`s = z · prototypes` are similarity scores against 32 learned prototype vectors. `q` are balanced soft
cluster assignments from the Sinkhorn-Knopp iteration (3 rounds, eps 0.05): it rescales rows and
columns until every prototype gets the same share of the batch, which stops all latents collapsing onto
one cluster. The idea of the method: the latent from the **history** (source) and the latent from what
happens **next** (target) should land in the same cluster. That makes `z` a summary of "how the robot
will respond", which is what a disturbance-rejecting policy needs.

### 14.2 himloco-train (teammate's) **[code: mdp/algorithms/him_ppo.py]**

    scores = prototypes(z) / T ;  half = B // 2
    scores_s = scores[:half] ;  scores_t = scores[half : 2*half]

The "source" and "target" are the first and second half of a shuffled minibatch. They are unrelated
samples: different robots, different times. The loss then asks random pairs to share a cluster. There
is no "what happens next" in it. It still spreads latents evenly over prototypes (anti-collapse), but it
does not teach the latent anything about dynamics. This is a real deviation from the method.

Second deviation: one optimiser, one summed loss
(`L_PPO + L_V - c H + 1.0 L_vel + 0.1 L_swap`), and the estimator output is not cut off from the actor.
So the RL gradient also reshapes the estimator. Velocity estimation then competes with the policy loss
inside the same network.

The code also skips any minibatch that contains a non-finite number and keeps training. That hides
simulator blow-ups; the run continues with fewer samples and no alarm.

### 14.3 him-policies / pulsar `adapt/actor.py` (ours) **[code]**

    zs = normalize(feature(history_t)) ;  zt = normalize(target(successor_state_{t+1}))
    L_swap = -1/2 [ q_src · log softmax(s_tgt / 3.0) + q_tgt · log softmax(s_src / 3.0) ]

The target encoder sees the next step's proprioception plus true velocity. The feature enters the
policy detached; only the auxiliary loss trains it. This follows the method.

So "HIM" results in the team come from two different algorithms. The benchmark rows `him_s2`, `him_s3`
and mirrors come from ours **[earlier]**. Any comparison "HIM versus Aux-PPO" should say which one.

### 14.4 Why HIM is robust but slow

Estimator on 6 frames (0.12 s) and a feed-forward actor. At 7.6 m/s one stride is 0.16 s (2.5), so the
history does not even cover one stride, and there is no rhythm source. The structure cannot hold a
sprint gait. It is a good disturbance-rejection front end, not a sprint policy.

---

## 15. DRACO: the constraint machinery is already written

**[code: draco-multi-teacher/train/.../race/race_ppo.py]**

    c_max_i <- max( 0.97 c_max_i + 0.03 max_batch c_i , 0.001 )
    delta   = max_i  p_i · clip(c_i / c_max_i, 0, 1)
    reward  <- reward · (1 - delta)   (positive rewards only)
    done    <- max(done, delta)        (a fractional "done": it scales the bootstrapped future)

Constraints: leg torque reserve, joint speed reserve, self-contact, tilt over 34°, roll/pitch rate over
4 rad/s, soft joint limits. Probabilities ramp from (0.02, 0.02, 0.10, 0.10, 0.02, 0.02) to
(0.25, 0.25, 0.90, 0.50, 0.25, 0.25) over 1500 iterations.

It also has a second mode, "lagrange": each `p_i` rises while that constraint's violation rate is above
a target (10 %, 5 %, 0.5 %, 2 %, 5 %, 5 %) and falls when below, with ceilings. That is the "constraint
manager" I proposed in 11.4. It exists; it needs the wheel torque added and the gate's exact formula.

Comparison with the paper **[paper: Chane-Sane et al. 2024, CaT]**:
- Formula (6) and (7) of the paper are implemented exactly.
- The paper uses p from 0.05 to 0.25 for soft constraints (torque, joint speed, action rate) and
  p = 1 only for body/knee collisions and foot force.
- The paper's ablation "hard constraints only" (p = 1 for everything) **fails to learn at all**: reward
  0. Their explanation: at the start the robot always violates something, so nothing is learned.
- In the paper the episode is **not reset**; only the future reward is scaled. The robot keeps going
  and learns to recover.
- Result: torque violated 0.5 % of the time, not 0 %. CaT lowers violations; it does not remove them.

Our sprint_a (section 6) against this:

| | CaT paper | DRACO | our sprint_a |
|---|---|---|---|
| torque constraint probability | 0.05 -> 0.25 | 0.02 -> 0.25 | 0.5, ramped in 300 iterations |
| violation measure | graded, normalised by c_max | graded | yes/no after 0.1 s |
| on violation | scale future reward | scale future reward | real episode reset |
| starting policy | from scratch | staged | a policy that violates it in every sprint |

We used the version the paper shows to fail (near-hard, binary, with resets), on a starting policy
that needs the violation. The collapse is what the paper predicts.

Other DRACO parts worth reusing: the privileged regression head sits on the actor's last hidden layer
(no separate estimator at deploy); mirror loss through the library's own symmetry hook.

Gap: the torque constraint covers legs only, and the wheel is the joint that trips our gate
(360 of 387 trips were one wheel **[earlier: xfarm-analysis]**).

---

## 16. RMA4: a rhythm added from outside, with a phase bug

**[code: RMA/pulsar_loco/.../rma4_actions.py, rma4_rewards.py, rl/rma_model.py]**

Model: history (360) -> MLP 128-64 -> z (16); policy on `[o_t, z]`. Phase 1 trains with privileged
factors; phase 2 regresses z from history **[paper idea: RMA, Kumar et al.; not re-read today]**.

CPG added to the leg targets after the policy's output, for commands above 3 m/s:

    g   = clip((c - 3.0) / 0.6, 0, 1)
    f   = clip(1.5 + 0.4 (c - 3), 1.5, 4.0)  Hz
    phi = phase_offset + 2 pi f t          t = time since episode start
    thigh += g a_t sin(phi),        a_t = clip(0.15 + 0.10 (c - 3), 0, 0.50) rad
    calf  += g a_c sin(phi + 0.20), a_c = clip(0.10 + 0.08 (c - 3), 0, 0.35) rad

What the numbers give **[calc]**: peak sweep speed is `L a_t 2 pi f`.

| command | f | a_t | peak sweep | implied top speed (3.1 + sweep) |
|---|---|---|---|---|
| 4 m/s | 1.9 Hz | 0.25 | 1.06 m/s | 4.2 |
| 5 m/s | 2.3 Hz | 0.35 | 1.80 m/s | 4.9 |
| 7.6 m/s | 3.3 Hz | 0.50 (cap) | 3.72 m/s | 6.8 |

So the prior is consistent up to about 5 m/s and runs out of amplitude above that. A sine sweep also
means the sweep speed changes through the stance, so the wheels must speed up and slow down every
stride to keep the body speed steady.

**Bug: the phase is `2 pi f t`, with f depending on the command.** When the command changes at time t,
the phase jumps by `2 pi (f_new - f_old) t`. A change from 4 to 5 m/s at t = 9.3 s moves the phase by
2 pi x 0.4 x 9.3 = 3.72 turns, i.e. a jump of 0.72 of a stride: the legs are told to be somewhere
else instantly. The size of the jump depends on when the command changes. The correct form accumulates: `phi <- phi + 2 pi f dt`. The same line was
copied into `xfarm/deploy_wrap.py` (`phi = 2 pi f self.t`) **[code]**, so the wrapper has the same bug.
The reward `phase_contact` uses the same clock.

Other points:
- `heading_drift_penalty = gate x straight x sin²(heading_world)`. It uses the heading in the world
  frame, not the change since the command began. It only rewards facing world +x. A robot spawned at any
  other yaw is punished for holding its line.
- The CPG lives in the environment's action term, not in the exported network: every evaluator runs
  RMA4 without it **[earlier, confirmed in code]**.
- Slip penalty with a 0.35 m/s deadband, lateral-speed penalty and a support-polygon term, all gated
  to high speed: sensible terms for a sprint and reusable.

---

## 17. What the literature says, mapped to our code

### 17.1 Sprinting at the actuator limit **[paper: Tao et al., "Extending the Speed Limit of Quadrupedal Locomotion via Refined Actuator Modeling and Adaptive Command Scheduling", RA-L 2026, arXiv 2609.13289]**

A 36.5 kg quadruped: 13.2 m/s on a treadmill, 100 m outdoors in 11.67 s, peak 11.65 m/s.

| Their finding | What it means for us |
|---|---|
| A simple DC torque-speed line **overestimates** torque at high motor speed. Policies trained on it use torque the real motor cannot give; on hardware the commands are clipped and the body pitches. | Our whole sprint lives at 67 to 80 % of the thigh's no-load speed, on a curve the organisers call "an approximation between two real endpoints" **[code: README]**. The 60 % hardware dash is exposed. Train with the curve's shape randomised (bowed below the line), and prefer the rule-compliant sprint, which keeps a 20 % margin. |
| **Adaptive command scheduling**: the next command is sampled within ±1 m/s of the robot's **current speed**, not from the whole range. | This is the fix for our command jumps (4.3). It is better than my fixed-rate limit of 12.1: they report that a **fixed acceleration schedule made training collapse**. I am changing the proposal to state-relative commands. |
| Uniform command sampling over the full range was the least stable option. | Matches Aux-PPO's and our sprint_a's sampling. |
| Two-stage curriculum: up to 6 m/s first, then the full range with extra stabilising terms near saturation. | Supports 12.3: widen at moderate speed before pushing the top. |
| Estimator predicts velocity, base height and foot contacts through a VAE latent. | Same family as Aux-PPO's estimator. Base height is a cheap extra target we do not have. |
| Evaluation protocol: accelerate, hold, **decelerate**, in a second simulator, then on hardware. | The stop is part of their standard test. It should be part of ours everywhere. |

### 17.2 Fast running with a learned policy **[paper: Margolis et al., "Rapid Locomotion via Reinforcement Learning", 2022, arXiv 2205.02824]**

Mini Cheetah, 3.9 m/s, blind, 50 Hz.

| Their finding | What it means for us |
|---|---|
| Commanded 6 m/s: 5.46 in simulation, **3.81 on the real robot**. Without the adaptation module: 2.49 real. | A 30 % loss from simulation to reality at the limit, 55 % without a good estimator. Our 7.6 in simulation is not 7.6 on the floor. Plan the hardware dash around this. |
| With no curriculum, learning at high commands fails completely. | Agrees with everything we saw. |
| **Grid-adaptive curriculum** over (vx, wz) **jointly**: a cell opens its neighbours only when tracking reward passes a threshold. | We sample vx and wz independently, and force wz = 0 in sprints. The joint grid is how they learned turn-at-speed. Our best-world code has a grid command with `grid_success_rate` **[log]**; it should drive (vx, wz) jointly. |
| The learned boundary has the shape `wz ~ 1 / vx`: centrifugal limit. | Confirms the turn limit of 2.4 from data, not only from my block model. |
| Training on rougher terrain **shrinks** the flat-ground command area: a trade-off between rough-ground robustness and top speed for a blind policy. | The core tension of our problem, measured. A single blind policy cannot be both the fastest on flat and the safest on bumps unless it knows which ground it is on. This is the argument for the ground-feel head and `v_safe` (12.1). |

### 17.3 Constraints **[paper: Chane-Sane et al., CaT, 2024, arXiv 2403.18765]**: covered in section 15.

### 17.4 Turning a wheeled quadruped at speed **[paper: Eisman et al., "Racing a Wheeled Quadruped: Active Load Transfer Mitigation via MPC", 2026, arXiv 2606.26313]**

Go2-W (16 actuators, the robot we used as a proxy early on), real hardware.

- In a turn, load moves to the outer wheels. Load transfer ratio LTR = 0 means even; |LTR| = 1 means
  the inner wheels lift.
- Leaning into the turn cancels it. The lean that gives LTR = 0 is

      roll* ≈ - v wz / g

- With active lean: peak side acceleration 1.98 m/s² versus 1.64 without (+21 %), LTR down by up to
  44 %, lap time 6 to 9 % better.

For us:
1. Their real robot reached about 2 m/s² sideways, with lean. My "safe 2.5 m/s²" in 2.4 came from a rigid
   block and is too generous. **Use 2.0 m/s²**: `wz_max = 2.0 / v`, i.e. 0.26 rad/s at 7.6 m/s.
2. Our observation already contains a pose command (height, pitch, roll) and no policy uses the roll
   part at speed. A reward for `roll ≈ -v wz / g` during turns is a known, hardware-proven way to raise
   the turn limit. At 7.6 m/s and 0.26 rad/s that is 0.2 rad (11.5°) of lean.
3. Their low-level controller is an RL policy tracking acceleration, yaw moment and roll moment.

### 17.5 Other papers found, not yet read

"MUJICA" (multi-skill wheeled-legged, 2605.13058), "Actuator Reality Shaping" (2607.02205), "Unleashing
the Agility of Wheeled-Legged Robots" (2604.23761), "Toward Reliable Sim-to-Real Predictability for
MoE-based Robust Quadrupedal Locomotion" (2602.00678), "Towards Torque-Driven RL for Quadruped
Locomotion" (2607.18365). The older papers in 12.6 (RMA, HIMLoco, DreamWaQ, legged_gym, DAgger, ES)
are still from memory.

### 17.6 Changes to the plan because of the literature

1. Command generator: state-relative sampling (next command within ±1 m/s of current speed) replaces
   fixed-rate limits in training. The exported policy still limits how fast it follows the stick.
2. Curriculum: a joint (vx, wz) grid that grows cell by cell.
3. Turn limit 2.0 m/s², plus a lean reward.
4. Actuator curve randomised in shape, not only in scale.
5. Constraint manager: reuse DRACO's CaT with the Lagrange mode; soft constraints capped at 0.25; no
   resets on soft violations.
6. Expect a 30 % simulation-to-hardware loss at top speed unless the estimator is good and the motor
   model is conservative.

---

## 18. New evidence from param_iuac (partial; the link kept dropping)

dark-alt on farm_speed, first scenario group **[log: runs/farmspeed/dark_alt/a.log]**:

| Course | fell | share of course covered | mean vx (m/s) |
|---|---|---|---|
| flat | no | 100 % | 7.06 |
| grass | yes | 38 % | 3.16 |
| 5 cm bumps | yes | 14 % | 2.51 |
| 10 cm bumps | yes | 11 % | 2.15 |
| marble | yes | 6.7 % | **2.98** |

Two things stand out:

1. **The falls come early, at about 3 m/s.** On marble the robot covers 7 m; on bumps 11 to 14 m. It
   never reaches sprint speed. The failure is in the **change from rolling to running** (3 to 4.5 m/s)
   on anything but grippy flat ground. That is the least-trained part of the policy (the router's
   untrained gap, 5.4), and it is where the wheels have the least spare torque (2.2).
2. **Marble gives 2.98 m/s**, the same number the organisers reported for our submission (2.98). It is
   a different policy of the same family, so this is not proof. But it fits the picture of section 9:
   in the judges' world our sprint broke during acceleration, as it does here on low friction.

This sharpens the target for training: the first thing to fix is not top speed, it is a **safe
acceleration through 3 to 5 m/s on imperfect ground**.

---

## 19. Stage 0 (truth table): what is ready and what is blocked

**Status: not started. param_iuac stopped answering again (port 4422 timed out on 8 of the last 10
tries), so no job was submitted.**

What I learned for it from the code:

- `envsuite run` accepts `--farm farm_speed --scenarios ... --seed N --vx-max V --wz-max W --workers K`
  **[code: cli.py]**. So the full-stick speed and the yaw limit can be changed per run without touching
  the policy. That makes the Stage 1 speed-cap search a pure evaluation job.
- **The bump courses use one fixed terrain.** `course_bumps_10cm` is `{bumps_m: 0.10, seed: 3110}`
  **[code]**. The three "seeds" of a farm_speed run change the noise, not the bumps. All 15 course runs
  see the same two bump fields. For a fair test the terrain seed must vary too, which needs our own
  copies of the course files (new terrain seeds), in our own evaluation environment under
  `pulsar_cluster`, not the shared read-only one.
- One farm_speed pass takes about 8 minutes on one 48-core node **[memory note]**.

The Stage 0 job set, to submit when the server is back (CPU nodes only, everything inside
`pulsar_cluster/runs/stage0/`, nothing deleted):

| Step | Policies | What | Runs |
|---|---|---|---|
| 0a | submission, dark-alt, 1700 | farm_speed 5 courses + dashes + push + drop, base seeds 0 to 9 | 30 seeds each, same terrain |
| 0b | same | the 5 courses with 10 different terrain seeds for the bump and grass courses | 10 terrains x 3 seeds |
| 0c | same | organisers' evaluator: flat, uneven, stairs, drop; payload 0 and 10 kg; commands up to each policy's limit; run twice, the second time without reloading the policy (memory-reset test, section 5.2) | about 300 short runs |
| 0d | dark-alt, 1700 | farm_speed with `--vx-max` at 2.5, 3.0, 3.5, 4.0, 5.0, 6.0 and `--wz-max` at 0.3, 0.5: where does each course start failing? | 12 settings x 15 runs |
| 0e | all | the same in the soft-contact physics (training contact model), if the suite can switch it | to be checked |

Step 0d answers two questions at once: the safe speed per surface (section 2.7) and the Stage 1
fallback cap.

I will send you the exact job script before submitting the first one, since it is the first job of a
new kind.

---
---

# Part C (11 Nov): remaining papers read; plan fixed for the 80 % torque rule

Decisions from you on 10 Nov: **the sprint must obey the 80 % torque rule**, and **we do not ask the
organisers anything**. So the target stays the union of all candidate tests (section 9), in both
contact models, and the two-variant idea of 12.2 is dropped: there is one variant, rule-compliant.

## 20. The remaining papers **[paper: all read today as structured summaries of the full text]**

### 20.1 The older papers our methods are named after

| Paper | What it really does | Check against our code |
|---|---|---|
| RMA (Kumar et al. 2021, 2107.04034) | Base policy takes an "extrinsics" vector; an adaptation module predicts it from the last **50 steps** of states and actions; adaptation runs at 10 Hz, policy at 100 Hz. Two phases: train with true environment factors, then regress the vector from history. | Our RMA4 encoder reads 6 frames (0.12 s) through a small MLP **[code]**. The paper uses 0.5 s. Slow factors such as payload, friction and drag cannot be identified from 0.12 s, and at 7.6 m/s that is less than one stride. |
| HIMLoco (Long et al. 2024, 2312.11460) | Estimator on 5 past frames gives velocity (regression) and a 16-number latent trained by SwAV: **source = history, target = the successor state**, positive pair = same trajectory. The estimator is updated, then **frozen** while actor and critic are updated. Contrastive beats regression in their ablation. | Confirms section 14: ours in `adapt/actor.py` follows the paper; himloco-train's "two halves of a shuffled batch" and its shared gradient do not. |
| DreamWaQ (Nahrendra et al. 2023, 2301.10602) | One encoder, two heads: velocity, and a VAE latent whose decoder reconstructs the **next observation**. Asymmetric critic with height scan and disturbance force. "AdaBoot": the chance of feeding the estimator's own output to the policy rises when episode rewards are stable across randomised worlds. A **power-distribution reward** penalises unequal motor power across joints. | Our DreamWaQ mode has the VAE and AdaBoot **[earlier]**. We do not use the power-distribution term. It targets exactly our gate problem: one wheel (front-left) does most of the work and trips the torque rule first **[earlier: 360 of 387 trips]**. |
| Walk These Ways (Margolis and Agrawal 2022, 2212.03238) | The policy takes **behaviour parameters** as inputs: step frequency, phase offsets between feet, footswing height, body height, pitch, stance width. One policy, many gaits, tunable at run time. Fixing a gait costs a little tracking but gives large gains off-distribution; **higher footswing is more robust at higher speed**. | This is the published form of "rhythm inside the network" (12.1). Our observation already has a 3-number pose command that no policy uses for this. Frequency and footswing height should be inputs that the ground-feel head sets: rough ground -> higher swing, lower frequency. |
| legged_gym (Rudin et al. 2021, 2109.11978) | 4096 robots on one GPU; needs at least about 25 steps per robot per update (0.5 s) for the advantage estimate to work; distinguishes time-outs from falls and bootstraps the value at time-outs; terrain levels move up when a robot walks off its tile and down when it covers less than half the commanded distance. On hardware they limited speed to 0.6 m/s because of state-estimation errors. | Aux-PPO has the time-out bootstrap and 24 steps **[code]**: at the paper's lower bound. Its promotion rule is looser than the paper's (4.5). |

### 20.2 The newer wheeled-legged and sprint papers

**MUJICA (Li et al. 2026, 2605.13058): Go2-W, blind, one policy for driving, 1 m platform climbing and fall recovery.**
- Estimator: GRU over 6 frames predicting velocity, **collision probability of each body part**, **wheel-to-ground distance**, plus a SwAV latent against the successor state. Removing any of the three targets hurt.
- Constraints by a constrained-RL method (P3O: a second critic for constraint cost and a penalty term). The **DC-motor constraint** (torque limit that falls with joint speed; for the knee also with joint angle) cut samples outside the allowed region from over 90 % to under 3.5 %. Without it the joints oscillated and hit limits; with it the real robot's motor protection never tripped.
- A skill indicator input plus a learned high-level selector. Without the indicator, success on the sequence task dropped from 91-95 % to 38-72 %.

For us: wheel-to-ground distance and per-part collision probability are cheap estimator targets that directly serve bump clearance and the self-collision rule. A motor-envelope constraint as a learned cost is a proven alternative to terminations.

**AWARE (Zhao et al. 2026, 2604.23761): wheeled-legged evasion at high speed.**
- Measured start-up acceleration: **rolling 4.13 m/s², stepping 2.78 m/s²**. Rolling uses the wheels and hip pitch; stepping loads hip roll and knee.
- Feeding the **last 5 commands** to the low-level controller let it learn fast, stable braking (it pitches the body ahead of the stop). Wheel locking for braking emerged by itself.
- One low-level network for both modes suffered "mode confusion" and balance failures; two experts with a selector fixed it.
- Real robot success only 59 % against much higher in simulation.

For us: (i) the fastest start is on the wheels, then the legs join. That matches the force table in 2.2 (160 N per wheel at standstill, 15 N at 36 rad/s). (ii) Our history already holds 10 commands, so the stop can be anticipated; the missing piece is training data with stops. (iii) A warning against my "one plain network" in 12.1.

**MoE + RoboGauge (Wu et al. 2026, 2602.00678): Go2, blind, 4.0 m/s in 2.16 s, 30 cm obstacle, sand, ice.**
- Mixture of experts placed in the **encoder** (a gate mixes expert latents). Placing the mixture on the **actions** diverged in training.
- A separate evaluation suite in a **second simulator** (MuJoCo, training in IsaacGym) predicted real performance much better than training-simulator metrics. A **higher training terrain level did not mean a better evaluation score.**
- The suite finds, per terrain, the hardest level passed with 80 % success by binary search, and adds two margins: **ZMP margin** (how far the pressure point is from the edge of support) and **friction margin** (how far contact forces are from slipping).
- Training details: command curriculum, extra sampling of **stationary and maximum** commands, tracking tolerance that widens with terrain difficulty and command size.

For us: this is the published version of our lesson "do not select on the training metric". The two margins are leading indicators: they show how close to tipping or slipping a run was even when it did not fall. That makes 30 runs far more informative than counting falls.

**Tao et al. 2026 and Eisman et al. 2026:** covered in 17.1 and 17.4.

**Actuator Reality Shaping (Yamamori et al. 2026, 2607.02205):** real servos differ from the simulator's ideal PD through friction, backlash and delay; they fix it in the motor driver. We cannot change the robot's driver, so the use for us is only the warning: the real PD loop will not match kp 40, kd 1 exactly. Randomise gains, friction and delay (Aux-PPO does gains and delay; add joint friction).

**Torque-driven RL (Dowdy and Vaz 2026, 2607.18365):** simulation only, direct torque actions on a heavy quadruped. Not applicable: our contract fixes position and velocity targets.

### 20.3 What the literature changes in the design of 12.1

1. Not "one plain network" and not a hard router: **one exported network whose encoder is a small mixture of experts with a soft gate**, plus gait parameters (frequency, footswing) as internal variables. Continuous across speeds, but with room for different skills.
2. Estimator targets: velocity, base height, contacts, wheel-to-ground distance, collision probability per part, roughness, friction, drag.
3. History for slow factors: 0.5 s or a GRU; never 0.12 s.
4. Rewards: add power-distribution across the four wheels.
5. Benchmark: second simulator, binary search on difficulty, ZMP and friction margins.

---

## 21. The 80 % torque rule: enforce it by construction, not by punishment

### 21.1 Why a clamp can do what penalties and terminations could not

The gate measures, for each joint, `rho = |tau| / tau_avail(w)` and fails on `rho > 0.8` for longer than
0.1 s. The torque is not chosen by the ground or by the load. It is produced by the low-level
controller from the policy's own targets (1.2):

    wheel:  tau = 0.5 (w* - w)
    leg:    tau = 40 (q* - q) - dq

So the rule is a condition on **how far the target leads the joint**. Solving `|tau| <= k tau_avail`
with a margin k < 0.8:

    wheel:  |w* - w|  <=  k x 14 (1 - |w|/45) / 0.5  =  28 k (1 - |w|/45)
    leg:    | 40 (q* - q) - dq |  <=  k x T_s (1 - |dq|/w_0)        (accelerating direction)

With k = 0.75 the wheel target may lead the wheel speed by at most:

| wheel speed (rad/s) | 0 | 10 | 20 | 30 | 36 | 40 |
|---|---|---|---|---|---|---|
| allowed lead (rad/s) | 21.0 | 16.3 | 11.7 | 7.0 | 4.2 | 2.3 |

The policy observes `q` and `dq` for every joint. So a small layer at the output of the exported
network can clamp each target into this band. Then the wheel cannot break the rule under any load:
if the ground pushes harder, the wheel slows down, which is physics doing the right thing.

This is **[calc]** and follows directly from the controller equations **[code]**. Ajitesh's export
already has the wheel half of it (with 0.72 and a 40 rad/s curve, batch size 1 only, not used in
training) **[code: model.py]**. The proposal is to make it general, for all 16 joints, and to **train
with it inside the loop**, so the policy learns the best gait that exists under the rule.

### 21.2 Limits of the clamp (honest list)

- The policy acts every 20 ms; the simulator's controller runs every 0.5 to 5 ms. Between two policy
  steps a leg joint moving at 13 rad/s travels 0.26 rad, which changes the PD torque by about 10 N·m.
  So leg torque can rise above the band inside a step. Two helps: clamp around the predicted
  mid-step position `q + dq x 0.01`, and rely on the rule's own tolerance (only runs longer than
  0.1 s = 5 steps count).
- Sensor noise (joint speed ±0.5 rad/s) needs k below 0.8; start with 0.70 to 0.75 and measure.
- A separate soft constraint (DRACO's CaT at p <= 0.25, or MUJICA's motor-envelope cost) stays on as a
  backstop for whatever leaks.

### 21.3 What the rule does to speed **[calc]**

During stance the wheel passes at most `F = (0.75 x 14 (1 - w/45) - 0.2 - 0.0339 w) / r` to the ground:

| wheel speed | 20 rad/s | 26 | 30 | 33 | 36 |
|---|---|---|---|---|---|
| push per wheel under the rule | 58 N | 39 N | 27 N | 17 N | 8 N |

and the thigh `F = 0.75 x 40 (1 - w_t/19.03) / 0.355`:

| body speed with wheels at 33 rad/s (2.84 m/s) | 6.0 | 7.0 | 7.6 | 8.0 |
|---|---|---|---|---|
| thigh speed needed (rad/s) | 8.9 | 11.7 | 13.4 | 14.5 |
| push per leg under the rule | 45 N | 33 N | 25 N | 20 N |

So a rule-compliant sprint at 7 to 7.6 m/s has about 17 N per wheel and 25 to 33 N per leg: 34 N in
total with two legs down, 1.5 m/s² at best. That is enough to cruise on flat ground and thin for
anything else. Three consequences:

1. **The submission's way of sprinting (wheel targets pinned at the 40 clip) is what breaks the rule,
   not the speed itself.** A gait with wheels near 33 rad/s and slightly faster legs can be compliant.
2. **Acceleration must be done mostly on the wheels at low speed**, where the rule still allows 58 N
   per wheel x 4 wheels (10 m/s², so grip and pitch limit it, not torque), and handed to the legs
   gradually above about 2.5 m/s. This agrees with AWARE's measurement (rolling start 4.13 m/s²).
3. **On drag or bumps the compliant top speed drops quickly.** Grass drag of 11 N takes a third of the
   34 N. The speed the policy picks per surface (`v_safe`) is therefore part of obeying the rule.

Expected rule-compliant flat top speed: 7 to 7.5 m/s **[guess from the tables; to be measured]**.
8.5 m/s is not compatible with the rule on these motors unless losses are near zero.

### 21.4 The plan, updated

Changes to section 12 (everything else stands):

| Item | Was | Now |
|---|---|---|
| Torque rule | two variants | one variant, compliant; enforced by the target clamp of 21.1 in training and in the export, with a soft constraint as backstop |
| Starting point | warm start from the submission and widen its gait | the submission's gait violates the rule by design, so it is **not** the anchor. Start from the compliant side: policy 1700's network and rewards up to 3.5 m/s, then raise the command ceiling in steps with strict thresholds. The submission is used only as a source of gait timing (frequency, phase), not as an action target |
| Command generator | fixed-rate limits | next command within ±1 m/s of current speed (Tao et al.), joint (vx, wz) grid (Margolis et al.), extra sampling of zero and maximum |
| Network | one plain recurrent network | recurrent network, mixture-of-experts encoder with soft gate, gait frequency and footswing as internal variables |
| Turn limit | 2.5 m/s² | 2.0 m/s² plus lean reward `roll = -v wz / g` (Eisman et al.) |
| Estimator targets | velocity, slip, contact, env, terrain | add base height, wheel-to-ground distance, collision probability per part, roughness |
| First training goal | top speed | **clean acceleration through 3 to 5 m/s on imperfect ground** (section 18), then speed |
| Benchmark | falls only | falls plus ZMP margin, friction margin, torque-rule time; binary search on difficulty; second physics |
| Organisers | maybe ask | not asked; test against Sets A, B, C and farm_speed, in both contact models |

Stage 1 (the fallback, no training) gets simpler under this decision: take policy 1700 or dark-alt,
add the clamp of 21.1, the memory reset, the stop and turn limits, declare an honest `vx_max` and
`wz_max`, and search the highest `vx_max` with zero falls. That needs only CPU evaluation.

Stage 0 was blocked when this was written (it has since run; see Part D, section 22): param_iuac did not answer from this laptop on any of the last
12 tries (11 Nov, after you reported it reachable).

---

# Part D (11 Nov, 02:30): Stage 0a is done. The first truth table

Section 19 said Stage 0 was blocked. It is no longer blocked. The link works through a tmux session
on the login node. Stage 0a ran and finished.

## 22. Stage 0a: 30 seeds on farm_speed for three policies **[log]**

### 22.1 What was run

| Item | Value |
|---|---|
| Job | `pulsar_s0a`, id 804969, partition `hm`, node `rphm004`, 48 cores |
| Time | 11 Nov 02:02 to 02:11 (9 minutes), exit code 0 for all three policies |
| Suite | envsuite v1.2.2, farm `farm_speed`, CPU MuJoCo 3.10.0, 0.5 ms step, 50 Hz policy |
| Tests | five 100 m courses, standing dash, dash with payload, push ladder, drop ladder |
| Seeds | 0 to 29 (`--seed 0 --episodes 30`) |
| Command | 7.0 m/s on every course and dash |
| Policies | submission `21e0ecae`, dark-alt `b6313f9a`, policy 1700 `268025b3` (checksums printed by the job) |
| Script | `/scratch/CLUSTER_USER/pulsar_cluster/runs/stage0/0a/s0a.sh` |
| Output | `/scratch/CLUSTER_USER/pulsar_cluster/runs/stage0/0a/<policy>/out/` (results.json, results.csv, details/, logs/) |
| Summary script | `summ.py` in the same folder (read only; counts falls, finishes, leg hits per test) |

Nothing was deleted. Policy files were copied with `cp -n` into our own folder.

### 22.2 Falls out of 30 runs (runs that finished the 100 m in brackets)

| Test | Submission | dark-alt | Policy 1700 |
|---|---|---|---|
| Flat | 29 (0) | 4 (26) | 30 (0) |
| Grass | 18 (0) | 17 (1) | 30 (0) |
| Marble | 28 (0) | 30 (0) | 30 (0) |
| Bumps 5 cm | 21 (0) | 21 (2) | 30 (0) |
| Bumps 10 cm | 25 (0) | 24 (1) | 28 (1) |
| Standing dash | 1 (0) | 9 (0) | 30 (0) |
| Dash with payload | 30 (0) | 30 (0) | 26 (2) |

A run that neither fell nor finished left the lane (one dark-alt grass run stalled instead).

Lane exits out of 30:

| Test | Submission | dark-alt | Policy 1700 |
|---|---|---|---|
| Flat | 1 | 0 | 0 |
| Grass | 12 | 11 | 0 |
| Marble | 2 | 0 | 0 |
| Bumps 5 cm | 9 | 7 | 0 |
| Bumps 10 cm | 5 | 5 | 1 |
| Standing dash | 29 | 21 | 0 |
| Dash with payload | 0 | 0 | 2 |

### 22.3 Speed: average while running / top speed seen (m/s), command 7.0

| Test | Submission | dark-alt | Policy 1700 |
|---|---|---|---|
| Flat | 6.67 / 7.67 | 7.06 / 7.49 | 3.01 / 3.21 |
| Grass | 3.01 / 4.94 | 3.23 / 4.84 | 3.05 / 3.18 |
| Marble | 3.88 / 7.63 | 2.92 / 3.30 | 3.14 / 3.22 |
| Bumps 5 cm | 2.62 / 4.51 | 2.55 / 4.24 | 2.90 / 3.08 |
| Bumps 10 cm | 2.21 / 3.31 | 1.97 / 3.47 | 2.59 / 2.97 |
| Standing dash | 6.66 / 7.51 | 5.01 / 7.21 | 3.01 / 3.22 |
| Dash with payload | 2.59 / 3.56 | 1.93 / 3.26 | 2.93 / 3.13 |

The average is over the time the robot was still up. It is not a 100 m time.
dark-alt on flat: mean 100 m time 14.75 s over the 29 runs that crossed the 100 m line
(3 of those fell after the line, during the stop).

### 22.4 Mean distance covered before the run ended (m)

| Test | Submission | dark-alt | Policy 1700 |
|---|---|---|---|
| Flat | 56.0 | 112.0 | 11.0 |
| Grass | 14.4 | 38.0 | 9.8 |
| Marble | 23.9 | 6.5 | 9.4 |
| Bumps 5 cm | 22.0 | 29.0 | 16.4 |
| Bumps 10 cm | 12.6 | 22.4 | 52.2 |
| Standing dash | 22.6 | 12.7 | 12.1 |
| Dash with payload | 4.2 | 4.6 | 19.6 |

### 22.5 Leg hits: runs with a leg hit out of 30 (total seconds of leg contact in brackets)

| Test | Submission | dark-alt | Policy 1700 |
|---|---|---|---|
| Flat | 20 (0.92) | 1 (0.04) | 30 (11.46) |
| Grass | 16 (0.52) | 4 (0.12) | 30 (4.66) |
| Marble | 16 (0.60) | 2 (0.04) | 0 (0.00) |
| Bumps 5 cm | 16 (0.62) | 6 (0.18) | 3 (0.08) |
| Bumps 10 cm | 8 (0.34) | 3 (0.14) | 17 (0.54) |
| Standing dash | 1 (0.06) | 3 (0.06) | 30 (13.12) |
| Dash with payload | 30 (1.64) | 30 (0.74) | 30 (63.34) |

### 22.6 How each run ended (counts out of 30)

| Test | Submission | dark-alt | Policy 1700 |
|---|---|---|---|
| Flat | tilt 29, lane 1 | finished 26, tilt 4 | tilt 30 |
| Grass | tilt 17, lane 12, trunk 1 | tilt 14, lane 11, trunk 2, finished 1, stalled 1, height 1 | tilt 30 |
| Marble | tilt 23, trunk 5, lane 2 | tilt 17, trunk 13 | tilt 30 |
| Bumps 5 cm | tilt 16, lane 9, trunk 4, height 1 | tilt 14, lane 7, trunk 5, height 2, finished 2 | tilt 30 |
| Bumps 10 cm | tilt 13, trunk 10, lane 5, height 2 | tilt 22, lane 5, finished 1, trunk 1, height 1 | tilt 28, finished 1, lane 1 |
| Standing dash | lane 29, tilt 1 | lane 21, tilt 9 | tilt 30 |
| Dash with payload | tilt 30 | tilt 29, trunk 1 | tilt 26, finished 2, lane 2 |

tilt = tipped over; trunk = body touched the ground; height = body too low; lane = left the 5 m lane.

### 22.7 Push and drop ladders

Each run has 5 steps of rising difficulty, so 150 trials per policy.

| Test | Submission | dark-alt | Policy 1700 |
|---|---|---|---|
| Push: falls / trials | 60 / 150 | 60 / 150 | 60 / 150 |
| Drop: falls / trials | 30 / 150 | 30 / 150 | 30 / 150 |
| Speed during the test | 1.50 m/s | 1.50 m/s | 1.50 m/s |
| Leg hits | 0 | 0 | 0 |

The three policies give the same counts. Every run of every policy failed exactly 2 of 5 push steps
and 1 of 5 drop steps.

### 22.8 What these numbers say

Facts **[log]**:

1. No policy has zero falls on any course at a 7.0 m/s command. The best single cell is dark-alt on
   flat: 26 clean runs of 30.
2. The submission falls on flat in 29 of 30 runs, after 56 m on average. The earlier 3-seed result
   (falls at the final stop) was the lucky end of this spread.
3. On grass and on both bump courses the submission and dark-alt average 2 to 3.2 m/s while up, and
   never hold more than 5 m/s. On marble dark-alt never passes 3.3 m/s; the submission averages
   3.9 m/s, with one run reaching 7.6 m/s. This matches section 18: the break is at the change from
   rolling to running, near 3 m/s.
4. The submission's average on marble while up is 3.88 m/s and dark-alt's is 2.92 m/s. The organisers
   reported max vx 2.98 for us.
5. The standing dash has no steering driver. The submission leaves the lane in 29 of 30 runs after
   about 23 m. So it does not run straight by itself.
6. With payload every sprint policy tips over within 5 m.
7. Policy 1700 tips over on every flat run when it is given 7.0 m/s. It was trained for 3.5 m/s.
8. Push and drop results do not depend on the policy at all.

Reading **[guess]**:

- Point 8 means the push and drop ladders, as built, measure the test more than the policy: the top
  steps are beyond any of the three, the lower steps are passed by all three. The ladder steps need
  to be read (0d) before these two tests are used to rank anything.
- Point 2 with the statistics of section 8: 3 seeds could not see a 13 % survival rate properly.
  30 seeds can. For the final "is it ranked" claim we still need about 900 clean runs.
- Points 3, 5 and 6 are three separate faults: the gait change on imperfect ground, no heading hold,
  and no payload margin. They match the faults listed in section 12.

### 22.9 Stage 0, what is left

| Step | What | State |
|---|---|---|
| 0a | 30 seeds, farm_speed | done (this section) |
| 0b | bump and grass courses with varied layouts | not started; needs our own copy of the course files |
| 0c | organisers' evaluator: flat, uneven, stairs, drop, payload 0 and 10 kg, memory-reset test | not started |
| 0d | speed-cap and turn-cap sweep (`--vx-max`, `--wz-max`); read the push and drop ladder steps | not started |
| 0e | soft-contact physics check | not started |

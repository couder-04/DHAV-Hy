# DHAV-Hy launch: physics, literature and method

The question: from a standing pose, how fast can the robot reach running speed, does
a crouch with the centre of mass (COM) shifted forward help, and how should torque be
split between the wheels?

Every number below comes from the MJCF model or from a measurement in MuJoCo at the
2 kHz solver, unless it is cited to a paper.

## 1. What the robot actually is

| Quantity | Value | Source |
|---|---|---|
| Mass | 22.91 kg, 32.91 kg with payload | MJCF |
| COM height standing | 0.354 m (0.411 m with 10 kg at +0.10 m) | `analysis/launch/stance_search.py` |
| COM to rear axle l_r, front axle l_f | 0.277 m, 0.260 m | same |
| Wheel radius R | 0.086 m | MJCF |
| Wheel inertia I | 0.0107 kg·m² per wheel, mostly reflected rotor | MJCF |
| Wheel friction μ | 0.8 nominal, unknown on the day | MJCF, rule book |
| Wheel motor | τ(ω) = 14(1 − ω/45) N·m | `dhav1w_constants.py` |
| Wheel losses | 0.0339 ω + 0.2 N·m, plus 0.58 N·m rolling at 56 N | MJCF, `analysis/hybrid/measure_resistance.py` |

Stall thrust is 4 × 14 / 0.086 = 651 N, or 28 m/s² on 22.9 kg. Grip allows μg = 7.85 m/s².
So torque is not what limits a launch on this robot. That is the opposite of most
vehicles, and it decides everything below.

## 2. The three limits

Only external forces move the COM, so with total traction F and total support N:

    m ẍ = F − F_rr
    m z̈ = N − m g
    I θ̈ = l_r N_r − l_f N_f − h F        (θ nose-down positive)

**Traction.** Each wheel obeys F_i ≤ μ N_i, so at best F = μN and

    a_grip = μ (g + z̈)

**Pitch.** Steady pitch (θ̈ = 0) with N_r + N_f = m g gives the load split

    N_f / (m g) = l_r/L − (a/g)(h/L)

The front axle lifts when N_f = 0:

    a_pitch = g l_r / h

Williams et al. (2009) proposed exactly this bound for quadrupeds, by analogy with a
motorcycle wheelie.

**Motor.** With rolling, ω = v/R, and the wheels add rotational inertia:

    (m + 4I/R²) a = (4/R) [τ(ω) − bω − τ_c − c N/4]

Here 4I/R² is 5.8 kg, a quarter of the robot again, so spinning up the wheels is
expensive once the motor rather than the ground is the limit.

The launch is limited by the smallest of the three:

    a(v) = min( a_grip, a_pitch, a_motor(v) )

### Verified in the simulator

Rather than trust the algebra, `analysis/launch/verify_pitch_limit.py` uses d'Alembert's
principle: a robot accelerating at a is equivalent to a robot at rest under gravity
(−a, 0, −g). It holds the pose, tilts gravity and reads the axle loads.

| a (m/s²) | N_f/mg measured | predicted |
|---|---|---|
| 0.0 | 0.515 | 0.516 |
| 1.5 | 0.412 | 0.415 |
| 3.0 | 0.309 | 0.314 |
| 4.5 | 0.206 | 0.213 |
| 6.0 | 0.102 | 0.112 |

The zero crossing gives the measured limits:

| Load | Formula | Measured | Grip μg |
|---|---|---|---|
| 0 kg | 7.67 | 7.5 | 7.85 |
| 10 kg at +0.10 m | 6.84 | 6.6 | 7.85 |
| 10 kg at +0.14 m | 6.64 | 6.4 | 7.85 |

Unloaded, pitch barely binds. With the rule-book payload it binds clearly, 18% below grip.

## 3. Lean, and why a crouch works

Set N_f = 0 at the target acceleration and solve for the stance. The ground force must
pass through the COM, which is the same statement as the runner's forward lean:

    tan(lean) = a/g

di Prampero et al. (2005) treat a sprinter's acceleration as running up an equivalent
slope ES = a/g. For a* = 7.85 m/s² the lean is 38.7°. A robot cannot lean that far
as a rigid body, but it does not have to: a_pitch = g l_r / h needs only l_r/h ≥ a/g,
which a lower COM and a longer rear lever both provide.

The stance search covers the robot's real kinematics, joint limits, self-collision,
ground clearance and joint torque. Of 141,453 candidates, 67,691 are feasible, and they
reach a_pitch of about 25 m/s² at h = 0.20 m. So geometry is not the problem. The
reachable stances go far past what grip can use, and the real question is what it
costs in time to get there.

## 4. The torque split is not a free choice

Under F_i ≤ μ N_i the total is maximised only if every wheel works at the same friction
ratio F_i/N_i. So

    F_r / F_f = N_r / N_f

Rear-biased torque is correct, by exactly the load transfer. Standing at a = 6 m/s² that
ratio is 0.90 : 0.10, nine to one. With the wheels at equal torque the front saturates
and slips while the rear has grip to spare.

## 5. Support is a budget, not a free gain

Integrate the vertical equation over any interval that starts and ends at rest in height:

    (1/T) ∫ N dt = m g

So pushing down harder cannot raise average support, and a crouch cannot create traction
from nothing. What it can do is move support in time. In the traction-limited phase,

    Δv_x = μ Δ(∫ (N − mg) dt)/m = μ v_z

where v_z is the vertical speed gained rising out of the crouch. Support owed afterwards
is paid when the motor, not the ground, is the limit. A crouch stroke that gives
v_z = 0.77 m/s is worth up to 0.6 m/s of forward speed, if and only if the crouch itself
happened before the launch began. Lowering the body during the launch spends the same
budget in the wrong order, because N < mg while grip is the limit.

This also shows why the trained policies hop. A jump off the rear wheels reaches
N = 2 mg and about 12 m/s² for a moment, then gets no thrust at all in flight.

## 6. Bound on the launch

`analysis/launch/ideal_launch.py` integrates the limits with real parameters, seconds
from standstill:

| Case | to 2.0 m/s | to 2.5 | to 2.8 | to 3.0 |
|---|---|---|---|---|
| Motor alone, no grip or pitch limit | 0.14 | 0.22 | 0.29 | 0.37 |
| μ 0.8, standing | 0.26 | 0.34 | 0.41 | 0.49 |
| μ 0.8, pitch limit removed | 0.25 | 0.33 | 0.40 | 0.48 |
| μ 0.8, rise 8 cm, support repaid slowly | 0.20 | 0.28 | 0.35 | 0.42 |
| 10 kg, standing | 0.30 | 0.41 | 0.52 | 0.65 |
| 10 kg, pitch limit removed | 0.26 | 0.37 | 0.48 | 0.61 |

## 7. What animals and athletes do

| Source | Finding | What it means here |
|---|---|---|
| Williams et al. 2009 | Acceleration is pitch-limited at low speed and power-limited at high speed. Greyhounds 10 m/s², polo ponies 6 m/s², limits 60 and 30 W/kg | The same structure as Section 2. DHAV-Hy's wheels give 13.8 W/kg, close to the 8 to 13 W/kg quoted for bipeds |
| Walter, Carrier & Kim (SICB abstract) | Dogs start by "temporarily unweighting the forelimbs or throwing them forward while they flexed all four limbs and adopted a more crouched posture" | The crouch-and-reach start is real animal behaviour |
| Walter & Carrier | Forelimbs carry 63±3% standing and 43±2% accelerating. Added mass at the shoulders or hips lowered speed over the first 2 m. Traction, pitch and muscle power each limit a different moment of the start | Quadruped weight sits forward at rest. DHAV-Hy stands at 52% |
| Wilson et al. 2013 | Cheetah grip reaches μ ≈ 1.3, and the pitch limit "can be circumvented by posture due to the cheetah's flexible spine" | Posture beats the pitch limit, in the animal built for it |
| Valamatos et al. 2022 | Faster sprinters set their COM closer to the line and closer to the ground. Block velocity 3.2 to 3.6 m/s, block acceleration 7.4 to 9.7 m/s² | Low and forward is what fast humans do too |
| Valamatos et al. 2022, citing a pre-tension study | "A pre-tensioned start does not seem to yield a performance advantage", because the extra leg force is cancelled by back force through the hands | Direct evidence on reverse-torque preload |
| Bezodis et al. 2019 | Set positions vary widely even among fast sprinters | There is no single magic pose |
| Morin (normative data) | Elite F0 10 to 12 N/kg, peak ratio of forces up to 60% | Humans reach about 1 g horizontally |

Robotics:

| Source | Finding | Use |
|---|---|---|
| Zhao et al. 2026, AWARE (arXiv 2604.23761) | On a wheeled quadruped, rolling start-up reaches 4.13 m/s² and stepping 2.78 m/s² | Launch on the wheels, not in a trot |
| Eisman et al. 2026 (arXiv 2606.26313) | Leaning a Go2-W against load transfer raised peak lateral acceleration by 21% | Posture is a real control input on a wheeled quadruped |
| Wang et al. 2026, Bolt (arXiv 2609.11083) | Reward is forward COM speed. Train the run first, then fine-tune with the block start | Same recipe here: warm-start, reward COM speed |
| Bjelonic et al. 2019, Keep Rollin' | Rolling constraint for wheeled legs | Series coupling of wheel and leg |

## 8. Honest size of the prize

The time for 100 m is (100 + D)/v_end, where D is the distance lost to the launch, and D
grows as v²/(2a). At 3 m/s a perfect launch loses about 0.6 m, or 0.2 s of 33 s, so the
launch barely mattered for a rolling policy. At 4.83 m/s it matters: policy t14 lost 4.73 m,
0.98 s of 21.68 s, and 4.83²/(2 × 2.5) = 4.67 m shows that nearly all of it was the CPG's own
2.5 m/s² speed ramp, not physics. The launch phase in the CPG removes that ramp.

## 9. Results of the scripted launches

Direct search on the real plant with the same budget per mode, μ 0.8, no non-wheel part
closer than 3 cm to the ground. Seconds from rest.

| Launch | to 2.0 m/s | to 2.5 | to 2.8 | x at 1 s | Nose-up peak |
|---|---|---|---|---|---|
| Standing, 0 kg | 0.34 | 0.46 | 0.62 | 2.22 m | 10.3° |
| Dip during the run, 0 kg | 0.34 | 0.44 | 0.54 | 2.28 m | 10.9° |
| Crouch before go, 0 kg | 0.28 | 0.38 | 0.44 | 2.41 m | 1.1° |
| Crouch plus reverse-torque preload, 0 kg | 0.26 | 0.34 | 0.42 | 2.44 m | 1.4° |
| Standing, 10 kg | 0.44 | 0.56 | 0.66 | 2.06 m | 12.7° |
| Crouch before go, 10 kg | 0.30 | 0.40 | 0.50 | 2.35 m | 6.2° |

What this settles:

- **Lowering the COM is what works.** 12.5 cm lower cuts time to 2.8 m/s by 29% unloaded and
  24% with the payload, and nearly removes the wheelie.
- **Moving the COM forward is not needed.** The search had 30 cm of forward shift available
  and did not use it. Once h is low, a_pitch is far above what grip can use. It instead
  reaches both axles forward, which gives the legs stroke to sweep back during the rise.
- **The crouch must come before the go signal.** Crouching during the run spends support
  while grip is the limit, as Section 5 predicts, and the search refuses to go below 2 cm.
- **Reverse-torque preload gives a small gain.** 0.02 s to 2.8 m/s, only 2.3 N·m. An earlier
  run showed a spectacular result that was invalid: the preload had rolled the robot to
  1.47 m/s before the timer started. Held at rest, little remains, which agrees with the
  sprint pre-tension study in Section 7.

## 10. Leg clearance

Hildebrand (1959): a horse's legs have "little lateral and nearly equal straddle", so it
avoids interference by timing, the transverse sequence. A cheetah passes both hind feet
ahead of both forefeet and "must therefore straddle the forelimbs with the hind limbs". On
this robot the hips sit 0.448 m apart, so wheels on one side stay apart by geometry, and the
real hazards measured were left-right wheel strikes up to 542 N and the legs folding into
the trunk up to 2,043 N.

Clearances h(q) ≥ 0 are computed by forward kinematics: track width front and rear, knee to
knee, wheel-centre distances, each knee below the trunk. The barrier reward penalises
violation of

    ψ = ḣ + α h ≥ 0

If ψ ≥ 0 along a trajectory, then h(t) ≥ h(0) e^(−αt), so a pair that starts clear stays
clear (Ames et al. 2019). The closing speed allowed is α times the remaining gap, so the term
is silent however close two legs run, as long as they could still stop.

A strike above 50 N ends the episode (Chane-Sane et al. 2024). This relies on positive
returns, otherwise terminating would pay. The hip target is limited toward the midline:
measured in the MJCF, wheels touch near 0.35 rad of adduction in the tall stance, with 9 cm
clear at 0.25 rad and 14 cm at 0.20 rad. That bounds the commanded angle, not the actual
one, since the joints are soft at kp 40, which is why the barrier is still needed.

## 11. Trained results, rounds 1 and 2

All numbers are from standalone MuJoCo at 2 kHz, on the exported policy, not from training
logs. T(2.8) is seconds from go to 2.8 m/s. The time is 100 m along the start lane.

| Policy | Top speed, m/s | T(2.8), s | 100 m, s | Internal contact | Notes |
|---|---|---:|---:|---|---|
| research_2k_b, baseline | ~3.0 | 0.72 | | | launches by hopping, falls with 10 kg |
| t14, gait only | 4.83 | 0.94 | 21.66 by path | 1.5 s, 329 N | drifts 19 deg, folds at zero command |
| l0, launch, no crouch | 4.52 | 0.58 | 22.78 | none | track front 0.25, rear 0.19 m |
| c3 k400, crouch | 4.72 | **0.52** (armed; 0.50 before the 20 ms timing fix) | 21.96 | none | COM 0.35 to 0.208 m, moving 0.09 m/s at go |
| r2 k1000, rotary, cmd 5 | 4.96 | 0.56 | 21.12 | none | track 0.32 m front and rear |
| r2, cmd 7, exact heading | **5.36** | 0.56 | **19.50** | none | same weights, no retraining |

Round 2 trained six variants and judged 54 checkpoints in MuJoCo, one per 100 iterations.
From iteration 200 on, not one checkpoint of any variant had an internal contact. The barrier
and the track term did what they were designed to do: track width went from 0.18-0.22 m
with the rear legs 0.11 m apart at worst, to 0.32 m with a worst case of 0.25 m.

What a crouch is worth, honestly: 0.08 s to 2.8 m/s and about 0.35 m of launch deficit. Over
100 m that is about 0.07 s, while every 0.1 m/s of top speed is worth 0.42 s, from
dT/dv = -(100 + D)/v^2. The crouch does what it was meant to do and beats the old T, but
top speed is the larger lever by far.

## 12. Three faults found by measuring

**The reward preferred overspeed.** At cmd 1 the policy ran 3.8 m/s, and at cmd 2, 3.9 m/s.
`directional_progress` returns raw m/s, so with weight 1 it pays a slope of 1 per m/s, capped
at 6 m/s rather than at the command. A Gaussian tracking kernel cannot take that back: at
cmd 2, sigma = 0.8 m/s, running at 3.9 m/s still costs only what the kernel has already lost.
With the trained weights the reward per second is:

| cmd | at v = cmd | at v = 5 m/s | best v, old | best v, capped |
|---:|---:|---:|---:|---:|
| 1 | 2.80 | 5.06 | 5.95 | 1.00 |
| 2 | 3.80 | 5.12 | 5.95 | 2.00 |
| 3 | 4.80 | 5.26 | 5.95 | 3.00 |
| 5 | 6.80 | 6.80 | 5.95 | 5.00 |

So training had not got stuck. It had found the optimum of the wrong function, and this
mattered because the rules allow one policy with no switching. The fix caps both speed
rewards at the command and adds an exterior penalty max(0, v - cmd - 0.1)^2, whose slope grows
with the error and which cannot act on a sprint commanded above the top speed.

**The gyro cannot see heading in a gallop.** Rotary r2 walked 56 m sideways by 210 m, and
adding integral action changed nothing. The body z rate is not the heading rate:

    r = psi_dot cos(theta) cos(phi) - theta_dot sin(phi)

Pitch and roll oscillate out of phase in a gallop, so theta_dot sin(phi) rectifies to a steady
bias, the coning error of strapdown navigation. Measured over 30 s at 5 m/s:

| Estimate | Heading change, deg | Mean rate error, rad/s |
|---|---:|---:|
| True yaw from attitude | -18.08 | |
| Integral of body gyro | -1.15 | +0.0098 |
| Integral of world z rate | -34.27 | -0.0094 |
| Integral of exact rate | **-18.08** | 0.00000 |

Sideslip stayed under 1 deg, so all of the drift was heading. Inverting the Euler kinematics,
with gravity in the body frame (sin t, -cos t sin f, -cos t cos f), gives a rate that needs no
attitude estimate, only the gyro and gravity the policy already reads:

    psi_dot = -(q g_y + r g_z) / (g_y^2 + g_z^2)

With this rate and PI on heading (k = 1, k_i = k^2/4 for critical damping), lateral error
fell from 56.7 to 5.8 m over 220 m, on the same weights.

**A clearance metric that read zero.** `mj_geomDistance` returns exactly 0 for two nearly
parallel cylinder faces, so wheel gaps were logged as 0.000 at a 0.32 m track. Rims computed
analytically give a true gap of 0.14-0.20 m. Earlier reports of a zero wheel gap were this
artifact.

## 13. What limits speed now

Measured at 2 kHz over the last 3 s, from the torque actually applied:

| Joint | Peak speed / no-load | Peak torque / effort | On the motor curve | Mean power, W |
|---|---:|---:|---:|---:|
| Hip | 0.19 | 0.35 | 0% | 11 |
| Thigh | 0.56 | 1.00 | 5% | 96 |
| Calf | 1.14 | 0.79 | 26% | 167 |
| Wheel | 0.90 | 0.40 | 100% | 307 |

At cmd 7, 5.36 m/s. At 4.97 m/s the wheels turn at 38-43 rad/s, a rim speed near 3.3 m/s, under
the 45 rad/s no-load speed. The other 1.7 m/s comes from the stance leg sweeping back, the
series speed of Section 5, with about 40% of samples in flight. The wheels are on their
curve all the time and the calf is the joint running out, so stride frequency has little left:
FSCALE 1.1 did not help in round 2. Further speed has to come from a longer stride.

Mechanical cost of transport, positive work over m g v at 22.91 kg, is 0.49 at 4.97 m/s and
0.48 at 5.36 m/s. That excludes motor and driver losses, so the electrical figure is higher.

## Sources

- Williams, Tan, Usherwood, Wilson. Pitch then power: limitations to acceleration in quadrupeds. Biol. Lett. 2009. https://pmc.ncbi.nlm.nih.gov/articles/PMC2781967
- Walter, Carrier. Effects of fore-aft body mass distribution on acceleration in dogs. J. Exp. Biol. https://carrier.biology.utah.edu/Dave's%20PDF/Walter%20fore-aft%20mass.pdf
- Walter, Carrier, Kim. Acceleration in Dogs. SICB abstract. https://sicb.org/abstracts/acceleration-in-dogs
- Wilson et al. Locomotion dynamics of hunting in wild cheetahs. Nature 2013. https://pubmed.ncbi.nlm.nih.gov/23765495
- Valamatos et al. Biomechanical performance factors in the track and field sprint start. IJERPH 2022. https://www.mdpi.com/1660-4601/19/7/4074
- Bezodis, Willwacher, Salo. The biomechanics of the track and field sprint start. Sports Med. 2019. https://pmc.ncbi.nlm.nih.gov/articles/PMC6684547
- di Prampero et al. Sprint running: a new energetic approach. J. Exp. Biol. 2005. https://journals.biologists.com/jeb/article/208/14/2809/15645/Sprint-running-a-new-energetic-approach
- Hildebrand. Motions of the running cheetah and horse. J. Mammalogy 1959.
- Bertram, Gutmann. Motions of the running horse and cheetah revisited. J. R. Soc. Interface 2009. https://pmc.ncbi.nlm.nih.gov/articles/PMC2696142
- Ames et al. Control barrier functions: theory and applications. ECC 2019.
- Chane-Sane et al. CaT: Constraints as Terminations for legged locomotion RL. arXiv 2403.18765.
- Morin. Sprint force-velocity-power profiling norms. https://jbmorin.net/2017/12/13/a-spreadsheet-for-sprint-acceleration-force-velocity-power-profiling
- Zhao et al. Unleashing the agility of wheeled-legged robots. arXiv 2604.23761.
- Eisman et al. Racing a wheeled quadruped. arXiv 2606.26313.
- Wang et al. Learning realistic athletic sprinting without demonstrations. arXiv 2609.11083.

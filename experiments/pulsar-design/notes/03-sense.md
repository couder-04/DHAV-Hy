# Note 3: Sense (robot stage 1)

Status: draft for discussion, 16 Nov 2026. Sources: the two contract files in `policies/`
(`deploy.yaml`), deep review section 1.1, the organisers' summary of 14 Nov. Nothing simulated.

Stage 1 is the start of the robot pipeline: what the network is given every 20 ms.

**The short version is the Stage 1 tab.** This note keeps the full reasoning behind it.

## 1. What arrives every 20 ms (given)

One frame of 60 numbers, always in this order.

| Part | Count | What it is | Scale | Kind |
|---|---|---|---|---|
| Speed command | 3 | forward, sideways (m/s), turn (rad/s) | none | joystick |
| Gyro | 3 | how fast the body rotates (rad/s) | x 0.25 | sensor |
| Gravity direction | 3 | which way is down, seen from the body: shows tilt | none | sensor |
| Joint angles | 16 | each joint's angle minus its standing angle; the 4 wheel slots are always 0 | none | sensor |
| Joint speeds | 16 | each joint's speed, wheels included (rad/s) | x 0.05 | sensor |
| Last action | 16 | the network's own previous output | none | own echo |
| Pose command | 3 | body height, pitch, roll | none | joystick |

So of the 60 numbers, 34 come from sensors, 6 from the joystick, 16 are the network's own last
output, and 4 are always zero.

Example of the scales: a wheel at 40 rad/s arrives as 2.0; a gyro at 4 rad/s arrives as 1.0.

The contract also lists noise for each sensor (gyro ±0.2, gravity ±0.05, joint angle ±0.01,
joint speed ±0.5). Whether the organisers' evaluator adds it, or it is for training only, is not
known.

## 1a. Which sensors exist, and which reach the network (user's question, 16 Nov)

The official robot file (`dhav1w.xml`, `<sensor>` block, read on 16 Nov) defines these:

| Sensor | Where | What it measures | Real on a robot? | In our 60-number frame? |
|---|---|---|---|---|
| Gyro | IMU | how fast the body turns (rad/s) | yes | **yes** (x 0.25) |
| Orientation (quaternion) | IMU | which way the body points | yes, fused from gyro and accelerometer | **as gravity direction** (3 numbers) |
| Accelerometer | IMU | acceleration plus gravity (m/s²) | yes | no |
| Velocimeter | IMU | the body's own speed (m/s) | **no**: no real sensor measures this; it is simulator truth | no |
| Joint angle | each of 16 joints | angle (rad) | yes (encoder) | **yes** (legs; wheel slots 0) |
| Joint speed | each of 16 joints | speed (rad/s) | yes | **yes** (x 0.05) |
| Motor force | each of 16 motors | torque the motor gives (N·m) | often, from motor current | no |
| Base position, speed, acceleration | body | where the body is and how it moves | no: simulator truth | no |
| Angular momentum | whole body | spin of the whole robot | no: simulator truth | no |
| Magnetometer | | compass heading | usually yes on a real IMU | **not in the robot file** |

What this means:

1. **The frame is fixed (G2).** Only the gyro, gravity direction, joint angles and speeds reach
   the network. The accelerometer, motor force and magnetometer do not, and we may not add them.
   Why (user's question, 16 Nov), there are three separate reasons:
   - **Not allowed.** The organisers said the 60 numbers stay unchanged (G2).
   - **Not possible.** The evaluator builds the frame itself and hands only those 60 numbers to
     the policy file. Its code checks the list of inputs in our contract file and stops with an
     error if it differs from the fixed seven parts (`envsuite/contract.py`, read on 16 Nov). So an
     accelerometer term in our file would not even run.
   - **Not real.** The body-speed sensor (velocimeter) does not exist on a real robot at all.
     The accelerometer is real; it is left out by the rules, not by the hardware.
2. **What is left out still helps training.** Simulator-truth sensors (velocimeter, base speed,
   position) can feed the critic and be the "true answers" stage 2 learns to guess (note 3
   section 2). They never go into the policy we hand in.
3. **The magnetometer would only give heading.** A blind robot running a lane does not need
   compass heading, and motors disturb it. Not having it costs little.
4. **The accelerometer is the biggest loss.** It would show pushes and braking directly. Without
   it, stage 2 must read them from the gyro, gravity direction and joint effort over time.
5. **Noise.** The file puts noise on some of these (gyro 0.1, accelerometer 0.1, joint angle 0.01,
   joint speed 0.1), but the gyro the contract uses (`imu_ang_vel`) has none in the file; the
   contract itself lists ±0.2. Whether the evaluator adds either is still unknown (section 1).

**How the gravity direction is measured** (user's question, 16 Nov). No sensor measures it
directly. It is "which way is down", written in the body's own axes: standing level it is
(0, 0, -1); tilted it shifts toward the side that dips. "Scale: none" means it is used as it is,
a length-1 arrow whose numbers stay between -1 and 1.

- **In the suite** (`envsuite/sim.py`, read, not run): it takes the body's true orientation from
  the simulator and turns the world's "down" into body axes (`R.T @ (0, 0, -1)`), then adds noise
  if noise is on. The gyro numbers are made the same way, from the body's true turn rate. So the
  suite uses neither the IMU's gyro nor its orientation sensor; both are simulator truth plus noise.
- **On a real robot:** the IMU's own filter estimates orientation. It adds up the gyro's turn
  rates (which drift slowly) and corrects them with the accelerometer, which points at "down"
  when the body is not accelerating much. During hard braking, impacts or long turns the
  accelerometer misleads, so the real gravity direction is noisier and lags.
- **So:** in the simulator this input is cleaner than it will be on the robot. Training with
  noise, a small slowly changing bias and some lag on it covers that gap (step 5, training world).

**Gyro errors without the accelerometer** (user's question, 16 Nov; ledger O23, draft). The worry:
gyro errors add up over time, and we cannot add the accelerometer to fix them. Four points:

1. **The accelerometer is already used, just not by us.** The gravity direction in the frame is
   the IMU's own fused orientation. On the real robot the IMU's filter mixes gyro and accelerometer
   before the frame is built. So the part that stops tilt errors from growing happens outside our
   network, and we get its result.
2. **We do not add up the gyro.** The network reads the gyro as a turn rate, not as an angle. A
   constant gyro error is a small constant offset; it does not grow. It grows only if something
   adds it up over time: heading. Heading is not in the frame, so it cannot drift inside it.
3. **Where it can still hurt.** If stage 2 or a memory adds up the turn rate over a long history,
   a gyro bias becomes a slow heading drift. Also, the real gravity direction drifts and lags in
   hard braking and impacts (above). Both are training-world items.
4. **What we do about it.** Train with a per-run gyro bias that also wanders slowly, plus bias and
   lag on the gravity direction, so the network learns not to trust either too much. On the real
   robot, the start-up code can average the gyro for 1 to 2 s while standing still and subtract
   it (normal practice; outside the policy).

   **Decided by the user, 16 Nov, for now (ledger D9):** train with gyro drift (a per-run bias
   that wanders slowly). The other effects (gravity bias and lag, start-up calibration) are looked
   at later (O23).

What the suite adds (read in `envsuite/suites.py`, not run): random noise only, no bias. Standard
deviations: gyro 0.02, gravity direction 0.01, joint angle 0.003, joint speed 0.05. These are much
smaller than the contract's ±0.2 / ±0.05 / ±0.01 / ±0.5. In which suite versions they are switched
on is not yet checked.

## 1b. The command's units, and delay (user's questions, 16 Nov)

**0 to 1, or -1 to 1?** Neither, for the network. The speed command arrives in real units: m/s
forward and sideways, rad/s for turning (ledger D1). The stick fraction is only how the judges
write a scenario. In the environment suite (`envsuite/scenarios.py`, read, not run) a scenario
gives stick fractions from -1 to 1, and the suite multiplies them by our declared `vx_max`,
`vy_max`, `wz_max` before the robot sees them. So full stick forward means "our declared top
speed", and negative values (backward, right, clockwise) do occur. The suite's own summary says
"0..1" in one place and "-1 to 1" in another; its backward test goes to -1.5 m/s. If we wanted
the network to see fractions, we could divide inside the policy file; that is a choice, not done.

**Decided by the user, 16 Nov, for now (ledger D10):** plan for stick fractions from -1 to 1 on
every axis, so backward, right and clockwise commands are trained too. Still open: what full
backward stick means in m/s (the suite multiplies -1 by the same declared `vx_max`, while its
backward test only goes to -1.5 m/s), and whether the network sees fractions or m/s.

**Delay.** The policy runs every 20 ms. Delay means the robot acts on old news. There are two kinds:

| Kind | What it is | On a Raspberry Pi it comes from |
|---|---|---|
| Observation delay | the frame the network sees is older than "now" | sensor reading, bus, filtering |
| Command delay | the joint targets reach the motors later than they were computed | the network's own compute time, the bus to the motor drivers |

What a given delay does, at 20 ms per step:

| Total delay | Effect |
|---|---|
| under 20 ms | the action lands late inside the same step; mild |
| 20 ms | every action is one full step late: the robot always reacts to the world 20 ms ago |
| 40 ms | two steps late; at 8 m/s the robot moves 0.32 m before a reaction lands |
| compute alone over 20 ms | the Pi cannot keep 50 Hz at all. Then the network must be smaller or faster, or frames get skipped. This also limits size (G8) and any world model (O17) |

How the suite tests it (read from `envsuite/scenarios_v12.py` and `sim.py`, not run): command delay
on the legs 0, 10, 20, 40 ms must pass, 60 ms is an extra point; the wheels get half the leg delay.
Observation delay 0 and 20 ms must pass, 40 ms is an extra point. Command delay is applied
smoothly (5 ms resolution); observation delay is rounded to whole 20 ms steps.

How a policy copes:

1. **Train with delay.** Each training situation draws a delay, wider than the test: for example
   legs 0 to 60 ms, observation 0 to 40 ms. **Agreed by the user, 16 Nov (ledger D11).**
2. **The last action is in the frame.** It tells the network what is still "in flight".
3. **History.** A longer history (O12) helps it judge how late its actions land. **User, 16 Nov:
   "we need that."** So the history will be longer than today's 10 frames; option A is out. How
   long (B, C or a sweep) and window or memory (D) are still set by experiment (section 3).
4. **Measure the Pi.** Time the network on the Pi itself. That is a readiness level 5 check.
   **User, 16 Nov: will do it after the policy lands.** (If size becomes a question earlier, a
   network of the planned shape with random weights times the same as a trained one.)

**Can we measure the delay and give it to the network?** (user's question, 16 Nov; ledger O22, not
decided.) The 60 numbers are fixed, so the evaluator will not hand us a delay number. Three ways:

| Way | How | Works in the judges' simulator? | Catch |
|---|---|---|---|
| D1 Guess it | Stage 2 learns to guess the delay from the history: it compares what it asked the joints to do (last actions) with when the joints really moved. Trained against the simulator's true delay | yes | needs enough history to see the lag (O12); one more guess for stage 2 |
| D2 Clock it | On the Pi, time each loop with a clock and feed the measured delay in | **no**: in the simulator the delay is simulated, and a wall clock inside the policy file measures the wrong thing | only possible on the real robot, so the network would see an input in deployment that it never had in the judges' test |
| D3 Look ahead | Do not measure it; predict where the body will be when the action lands and act for that moment (close to world model W2, O17) | yes | needs a good short-term predictor |

Claude's suggestion (only a suggestion): D1, since it works the same in the simulator and on the
robot and uses only the frames we already have. D2 can still be used on the Pi for logging, to
check D1's guess. Test: guess against the true delay in the simulator, as for every stage 2 guess.

User, 16 Nov: "we can also go with D3 as well, but we need to wait for this and see in the actual
pipeline." So D1 and D3 both stay candidates. Nothing is chosen until the real pipeline is
built and they can be tried; D3 is tied to the world model question (O17).

## 2. What is not in the frame

The robot cannot measure these directly: its own speed over the ground, its height, which wheels
touch the ground, the friction, the resistance, the slope ahead, the payload, a push, its place in
the lane.

Wheel speed is not body speed. The body moves at `r w + L w_t` (note 1, M5), and slip breaks even
that. Everything in this list is the job of stage 2, "feel the ground", which must guess it from
past frames.

## 3. The one real choice here: how far back the network sees

Today every policy gets the last 10 frames, 0.2 s. The organisers say the history length follows
the policy input, so we may change it.

What 0.2 s covers: 1.6 m of road at 8 m/s, 0.6 m at 3 m/s. That is likely less than one running
stride. Slow things like payload, friction and drag need longer: the RMA paper uses 0.5 s.

| Option | Frames | Time | Inputs | For | Against |
|---|---|---|---|---|---|
| A | 10 | 0.2 s | 600 | what all past policies used | too short for slow things |
| B | 25 | 0.5 s | 1,500 | as long as RMA; no hidden memory | bigger input; not yet tried in the evaluator |
| C | 50 | 1.0 s | 3,000 | sees a few strides | input is large; a plain first layer alone is 0.77 M parameters |
| D | 10 + memory (GRU) | as long as it likes | 600 | small input, long reach | the organisers' evaluator never clears the memory between runs (deep review 5.2) |

**What "memory" means here, and what a GRU is** (user's question, 16 Nov):

- **A window of frames (options A to C).** Every 20 ms the network is handed the last N frames,
  fresh. It keeps nothing of its own between steps. Like re-reading the last half second of a
  logbook each time: anything older than N frames is simply gone.
- **A memory (option D).** The network carries a small notepad of numbers (for example 128) from
  one step to the next. Each step it reads the new frame plus its notepad, and writes an updated
  notepad. So it can, in principle, keep something it felt 10 s ago, such as "I am carrying a
  load", without being shown 10 s of frames.
- **A GRU** (gated recurrent unit) is the usual way to build that notepad. It is a network layer
  with two "gates" that learn, each step, how much of the old notepad to keep and how much to
  overwrite with what the new frame says.

| | Window of frames | Memory (GRU) |
|---|---|---|
| How far back | exactly N frames, fixed | as long as it learns to keep things |
| Input size | grows with N | one frame, small |
| Training | simple: each step stands alone | needs runs fed in order; slower and touchier |
| Testing | the same frames always give the same answer | the answer also depends on everything before |
| Start of a run | the window is filled in a known way | the notepad must be wiped; **the organisers' evaluator never wipes it** (deep review 5.2), so the end of one run leaks into the start of the next |

That last row is the main risk of option D for us.

**Is a memory allowed, and should a general policy be reset all the time?** (user's question,
16 Nov.)

- **Allowed: as far as we know, yes.** No rule we have forbids it, and an earlier team policy
  already shipped a GRU inside its TorchScript file, keeping the notepad in a buffer, and it ran in
  the organisers' evaluator (deep review 5.2). What the evaluator does not do is reset it: it
  loads the policy once and runs every test one after another. Our suite calls `reset()` per run,
  but for TorchScript and ONNX files that call does nothing (`envsuite/policy.py`, read 16 Nov).
- **Should it depend on a reset? No.** On the real robot there are no "runs": it starts, stops,
  gets kicked and carries on. A policy that only works from a wiped notepad is fragile. A general
  policy should work whatever is in its notepad. Two ways to get that:
  1. a window (A to C) forgets by itself after N frames, so it never needs a reset;
  2. a memory trained so that runs start from a leftover notepad part of the time, so it learns to
     clear itself when the world changes. The earlier team did this: 60 % of training streams
     started from a leftover memory (deep review 5.2).

**Option E: a decay function** (user's idea, 16 Nov; ledger O12, not decided). Instead of keeping
every old frame at full weight, let old information fade. Two ways:

| Way | How | Inputs | Reach | Reset? |
|---|---|---|---|---|
| E1 Running averages | keep a few smoothed copies of the frame, each fading at its own speed: `s = a s + (1 - a) frame`. For example three, with fade times about 0.05 s, 0.2 s and 1 s | 3 x 60 = 180, against 1,500 for 25 frames | about 3 fade times (here about 3 s) | none needed: old values fade out by themselves |
| E2 Thinned window | keep the newest frames every step, older ones ever more sparsely: 1, 2, 4, 8, 16, 32 steps back | 6 to 8 frames | 0.64 s with 32 steps, longer if wanted | none: it is still a window |

Why it fits our questions:

- **Size.** A long reach for few inputs, so the 1 M actor figure is no longer the limit.
- **The reset problem.** E1 keeps a tiny state the evaluator never wipes, but it fades in a known
  time: a leftover from the previous run is gone after about 3 s, by design. E2 keeps no state.
- **Delay.** Recent frames stay sharp, which is what judging delay needs (section 1b).
- **Seen before.** The Go2-W navigation paper uses two running averages (0.03 s and 0.14 s) on
  the same frame as ours (section 3b).

Catch: a fixed fade throws information away in a fixed way; a GRU learns what to keep. E1 and E2
can be added as arms of the history experiment (section 3), next to 10, 25 and 50 frames.

**Option F: layers (user's idea, 16 Nov; ledger O12, not decided).** Combine them by age: the near
past in detail, the far past in summary, and a GRU only as the last resort. The user's version:
running averages over the first 25 frames, a thinned window from 25 to 50, a self-clearing GRU
beyond that if needed, GRU last.

Does it help? Yes, layering by age is the right shape: what happened 0.1 s ago (an impact, how
late an action landed) needs detail; what happened 2 s ago (payload, grip) only needs a summary.
One change Claude would suggest (only a suggestion): put the averages at the far end, not the
near end. Averaging the newest frames blurs exactly what judging delay and impacts needs.
**Agreed by the user, 16 Nov (ledger D12):** layers in this order: raw recent frames, thinned
middle, running averages far back, GRU last. Option F is the user's answer to "how far back"
(section 6, question 2). The size of each layer is still set by experiment.

| Layer | Age | Form | Inputs | For |
|---|---|---|---|---|
| F1 | 0 to 0.2 or 0.5 s (10 to 25 frames) | raw frames, every step | 600 to 1,500 (or far fewer with a small filter over time) | delay, impacts, contacts |
| F2 | 0.5 to 1 s (frames 25 to 50) | thinned: every 5th frame | 5 x 60 = 300 | strides, steps, pushes |
| F3 | beyond 1 s | 2 running averages, fading over about 1 s and 3 s | 2 x 60 = 120 | payload, grip, resistance |
| F4 | only if F1 to F3 are not enough | GRU trained to clear itself | small | anything longer; must pass the self-clear test |

Two practical points:

- **Who keeps the frames.** The evaluator stacks only as many frames as our file declares. For F2
  and F3 we either declare 50 frames (if the evaluator accepts it; section 5, check 3) or keep our
  own buffer inside the policy file. Our own buffer is state the evaluator never wipes, so it too
  must pass the self-clear test, though it overwrites itself within about 1 s.
- **How to test it.** Add F as one more arm of the history experiment, and add layers one at a
  time (F1, then F1 + F2, then F1 + F2 + F3), so we see what each layer buys.

So "reset all the time" is neither needed nor something to rely on. Either way we test it the
judges' way: many runs back to back with no reset.

**User, 16 Nov: a memory (D) or a fading state (E1) is used only once we are sure it clears
itself, and that has to be tested in the pipeline.** Draft of that test (not run):

1. Run a world that leaves a strong trace in the notepad (for example 12 kg payload on low grip).
2. Without any reset, switch straight to a very different world (no payload, high grip, a new
   command).
3. Measure how long the stage 2 guesses take to come back to the true values, and count falls and
   leg hits in the first seconds.
4. Compare with the same second world started from a wiped notepad.

Pass rule (draft): no falls or leg hits in either case, and the guesses recover within a set time
(to be chosen). Many world pairs, in both orders.

On size: a plain first layer of 256 units costs 0.15 M parameters at 600 inputs, 0.38 M at 1,500,
0.77 M at 3,000. A small filter that slides over time costs far less, so a long window need not
mean a big network.

On the size limit: the organisers said the actor may be about 1 M parameters, and that the upper
limit is still to be tested. So the 1 M is for the actor (the part that picks the action), and it
is not a final number. Whether the part that reads the history counts toward it is not known. So
size is something to keep an eye on, not a hard limit, for now (user's point, 16 Nov).

One side effect: at the start of a run, every past frame is filled with copies of the first frame.
A longer window means a longer "fake" still past at the start (0.5 s for option B).

**Claude's suggestion (only a suggestion; the user decides after discussion and an experiment):** B, 25 frames, read by a small filter over time, no memory.
It sees slow things, cannot carry stale memory from one run to the next, and stays small.
It needs one check first: that the organisers' evaluator accepts 25 frames (section 5, check 3).
*Update 16 Nov:* that check passed for 25 and 50 frames (E7). Since then the user ruled out A and
agreed the layer order of option F (D12); this suggestion is kept only as the first draft.

**How we could settle it (draft experiment, not run, needs your OK):**

1. First check that the organisers' evaluator runs a policy with 25 and with 50 frames. If it
   does not, the answer is 10 and the question is closed.
2. Train the same small recipe three times, changing only the frame count: 10, 25, 50.
3. Compare: how well each guesses speed, payload and friction (against the simulator's true
   values), falls, and training time.

## 3b. What others use, and what we could add (paper search, 16 Nov)

Asked by the user. Read from the papers themselves, not from memory.

**How far back other robots see**

| Work | Robot | Past it sees | Read by | What they found |
|---|---|---|---|---|
| HIMLoco 2024 (2312.11460) | legged | 6 frames, 0.12 s | plain layers | no test of length |
| MUJICA 2026 (2605.13058) | wheeled dog, 16 joints, almost our frame | 6 frames plus a memory (GRU) | memory | guesses speed, leg hits and wheel-to-ground distance; removing any one made it worse |
| Go2-W navigation 2026 (2606.21387) | wheeled dog, same frame as ours | 1 past frame; or two running averages (0.03 s and 0.14 s) | plain layers | the averages give a longer view cheaply |
| Walk These Ways 2022 (2212.03238) | legged | 30 frames, 0.6 s | plain layers | also feeds a clock per foot and 8 style numbers |
| RMA 2021 (2107.04034) | legged | 50 frames, 0.5 s | filter over time | raw history straight into the policy gave unnatural gaits; a separate reader worked |
| Lee et al. 2020 (2010.11251) | legged | 100 frames, 2 s | filter over time | tested 1, 20 and 100 frames: longer climbed higher steps and held a 50 N push better (35 % less drift than 1 frame); no gain on plain slopes; a memory network scored between 20 and 100 frames |

What this tells us:

- There is no single answer. Real robots work with 0.1 s and with 2 s.
- The one direct test (Lee) says longer helps on steps and pushes. Both are in our tests.
- Nobody tested this on a fast wheeled robot. So we need our own experiment.

**What we could add to the input**

The 60 numbers are fixed and there are no new sensors. But inside the policy file we may compute
new numbers from the 60. Candidates, none decided:

| Idea | Plain meaning | Seen in | Catch |
|---|---|---|---|
| More past frames | options A to C above | RMA, Lee | size |
| Thinned old frames | keep every recent frame, but only every 5th older one | Lee (picked past joint states) | which ones to keep is one more choice |
| Running averages | a smoothed copy of the frame, at a fast and a slow speed | Go2-W navigation | keeps a little state, but it fades by itself in under 1 s |
| Motor effort | target minus actual for each joint: how hard each motor is being asked to push. The target comes from the last action, so all of it is already in the frame | Lee (joint error history); our own motor formula | the network could learn it alone; untested whether giving it helps |
| Guessed quantities | speed, slip, grip from stage 2 | HIMLoco, MUJICA, Walk These Ways | this is stage 2 |
| A clock | a rhythm signal per leg | Walk These Ways, Lee | it scripts the rhythm, and it is a memory the evaluator never clears |

**The "motor effort" row in plain words** (user asked "what do you mean?", 16 Nov). Each leg motor
is driven by a simple rule: torque asked = `40 x (target angle - angle) - 1 x joint speed`. The
target angle is the standing angle plus 0.125 or 0.25 times the last action. Every part of that
(last action, joint angle, joint speed) is already in the frame. So inside the policy file we can
work out, for all 16 motors, how hard each one is being asked to push, and give those 16 numbers
to the network as extra inputs. We can also compare them with what the motor can really give at
that speed (the motor curve, note 1) and flag motors at their limit.

Example: target 0.90 rad, angle 0.80 rad, speed 1 rad/s: `40 x 0.10 - 1 x 1 = 3 N·m`.

- **"Seen in Lee"**: Lee et al. 2020 gave their network the history of "target minus actual" for
  every joint, the same idea.
- **"The network could learn it alone"**: since every ingredient is already in the frame, a
  network could discover this sum by itself. Handing it over is a shortcut. It may help (faster
  learning, a clearer picture of resistance and payload for stage 2, and of torque left for stage
  3), or make no difference. The motor-limit part is harder for a network to work out itself,
  so that part is more likely to help.
- **"Untested"**: nobody has tried it on this robot. Test: same recipe with and without it.

The experiment above could test these too, one at a time, after the frame count. A wider frame
sweep (5, 10, 15, 25, 35, 50, 75) is also possible, but each point is a full training run with a
few seeds.

## 4. What this stage does not decide

The noise and bias we train with belong to step 5, the training world. What to guess from the
frames belongs to stage 2.

## 5. How we test stage 1

Nothing is learned here, so the test is that our training code and the organisers' evaluator see
the same thing.

1. **Same frame.** Record one run in the organisers' evaluator. Build the frame from the same
   states in our training code. All 60 numbers must match in order and scale.
2. **Same history.** The frames are stacked the same way (all commands first, then all gyros, and
   so on, oldest first), and the start is filled the same way.
3. **Length accepted.** The evaluator runs a policy with our chosen length without error. Sia's
   file had two fields that disagree (`history_size: 10`, `history_length: 9`); find which one the
   evaluator reads. **Answered by reading the code, 16 Nov (not run):** both the organisers'
   script (`scripts/sim2sim_mujoco_dhav1w.py`, `_resolve_obs_split`) and the suite
   (`envsuite/contract.py`) read `history_size`; neither reads `history_length`. The script can
   also take the count from the network's input width (width / 60). Neither has an upper limit.
   So declaring 50 frames (3,000 inputs) should work, as the user expected. **Checked once, 16 Nov
   (experiment E7, `tools/check_history_len.py`):** tiny networks with 10, 25 and 50 frames load in
   both loaders and give 16 outputs, no error. A full evaluation run with a trained policy is
   still to come.

Checks 1 and 3 need a server. They go on the list of checks.

## 6. Questions for the discussion

1. Do you accept the list in section 2 as stage 2's job? **Deferred (user, 16 Nov): taken up
   when we discuss stage 2; we are in stage 1 now.**
2. How far back: A, B, C or D? **Answered by the user, 16 Nov: option F**, the layered history up
   to 50 frames and beyond: raw recent frames, thinned middle, running averages far back, a
   self-clearing GRU last and only if needed (ledger D12). Only the size of each layer is left to
   the experiment (O12).
3. Do you accept the three checks of section 5 as the test for stage 1? **Yes, for now (user,
   16 Nov; ledger D13).** Check 3 has passed for loading (E7); checks 1 and 2 need a run of the
   evaluator.

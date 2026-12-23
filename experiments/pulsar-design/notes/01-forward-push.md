# Note 1: where forward push comes from

Status: draft for discussion, 14 Nov 2026. Corrected the same day: the leg joints have their own
friction (0.2 N·m) and damping (0.1 N·m·s/rad) in the official robot file. The first version left
them out. Sections 5 and 6 now include them; the top number moved from 10.2 to 9.86 m/s. Hand mathematics only; nothing here is simulated.
Sources: `pulsar_loco/mjlab/assets/dhav1w/dhav1w_constants.py` and `scripts/_actuator.py` in the
organisers' repository (official values).

## 1. The numbers we start from (given)

| Quantity | Symbol | Value |
|---|---|---|
| Wheel radius | r | 0.086 m |
| Wheel motor stall torque | T_w | 14 N·m |
| Wheel motor no-load speed | w_0 | 45 rad/s |
| Wheel joint friction loss | T_f | 0.2 N·m |
| Wheel joint damping | b | chosen by the organisers so a free wheel tops out at 40 rad/s |
| Thigh motor stall torque | T_t | 40 N·m |
| Thigh motor no-load speed | w_t0 | 19.03 rad/s |
| Leg joint friction loss and damping | | 0.2 N·m and 0.1 N·m·s/rad (official robot file) |
| Hip-to-wheel-axle distance, standing | L | 0.355 m |
| Mass, weight | m, m g | 22.9 kg, 224.6 N |
| Wheel command | | a speed target w*, clipped to ±40 rad/s; torque request = kd (w* - w), kd = 0.5 |

## 1b. Every kind of friction in the simulator (added 16 Nov, user's comment)

The user pointed out that there is rolling, static and torsional friction as well, not only the
joint friction. In the simulator (MuJoCo) there are six kinds:

| Kind | Where | Plain meaning | Official robot file | Training config (team copies) |
|---|---|---|---|---|
| Sliding | wheel on ground | the most sideways or forward force the ground can give before the wheel slides: `F <= mu N` | mu = 0.8 | mu = 0.6 |
| Torsional | wheel on ground | resists the wheel twisting on the spot about the up axis, as in a turn: up to `0.02 m x N` | 0.02 m (1.1 N·m per wheel standing) | off |
| Rolling | wheel on ground | resists rolling itself: up to `0.01 m x N` (note 2, section 3) | 0.01 m (0.56 N·m per wheel standing) | off |
| Static | wheel on ground | the grip before sliding starts. MuJoCo uses the same mu for sticking and sliding, and the contact is soft, so a "stuck" wheel creeps a little | same as sliding | same as sliding |
| Joint dry friction | inside every joint | a fixed 0.2 N·m the motor must beat before the joint moves (so it also acts like static friction inside the joint) | 0.2 N·m, all 16 joints | same |
| Joint damping | inside every joint | a loss that grows with joint speed | legs 0.1, wheel 0.0339 N·m·s/rad | same |

"Off" means: the training config sets the wheel contact to `condim 3`, which keeps only sliding.
The official file uses `condim 6`, which adds torsional and rolling. Sources: `dhav1w.xml`
(wheel geoms) and `dhav1w_constants.py` (`FULL_COLLISION`), in all four team copies of the
organisers' code.

**What the code says (read on 16 Nov, nothing run).** There are not two ways the robot is built,
but three, plus the suite's own versions:

| Where | How the wheel contact is built | What the wheel feels |
|---|---|---|
| mjlab training config | `FULL_COLLISION`: wheel `condim 3`, sliding 0.6 | sliding only |
| Organisers' sim2sim script (`scripts/sim2sim_mujoco_dhav1w.py`, `_scene_load.py`) | robot file loaded as it is; floor has no friction of its own and priority 0, so the wheel's values win | sliding 0.8, torsional 0.02, rolling 0.01 (full) |
| Environment suite v1 (`repos/environments/envsuite`) | floor friction at priority 1, the same as the wheel, so MuJoCo takes the larger of each number | the wheel's 0.8 / 0.02 / 0.01 at least; low-friction patches ran at 0.8 (the suite says so itself) |
| Environment suite v1.1 and v1.2 (the suite calls these "the organiser's evaluation rules") | floor friction at priority 2, so the floor's values win. Nominal floor: 1.0 / 0.02 / 0.0 | rolling 0 on the nominal floor |

What follows from this:

1. **The disagreement in note 2, section 3 now has a likely cause.** 3.2 m/s (no rolling) fits a
   suite v1.1 or v1.2 run, where the nominal floor has rolling 0. 36.3 rad/s (full rolling) fits
   the sim2sim script or suite v1. Which suite version E3 used is not recorded.
2. **A possible fault in suite v1.2.** In MuJoCo, when priorities differ, the higher one also sets
   the contact size (`condim`). The suite never sets `condim` on its floor, so it is the default,
   3. If so, the floor's torsional and rolling numbers do nothing, and the suite's own
   rolling-resistance test may test nothing. This is the one point that needs a run to confirm.
3. **Which one the final evaluation uses** cannot be read from our copies. Suite v1.2 claims to
   follow the organisers' rules, so it is the best guess. Inferred, not confirmed.
4. Real ground has static friction a bit above sliding. The simulator does not, so if we want it,
   it has to be added on purpose.

**Which build should we consider? Decided by the user, 16 Nov: option C, for now (ledger D7)**

| Option | Train on | Test on | For | Against |
|---|---|---|---|---|
| A | suite v1.2 build only | suite v1.2 | best guess of the final evaluation | if the guess is wrong, the policy has never felt rolling or torsional friction |
| B | robot file as it is (full rolling, `condim 6`) | sim2sim and the suite | the official robot file; the harder case for speed | may be slower than needed if the final evaluation has no rolling |
| C | all of them: draw the friction vector (O19) with `condim 6`, rolling from 0 up to and above 0.01 m, torsional around 0.02, sliding over a wide range | every build in the table | safe whichever build the judges use; fits D5 (train on quantities, not named cases) | `condim 6` makes the simulator slower (by how much is not measured); wider ranges are harder to learn |

The user chose C ("we use option C; it is done for now"). The ranges of the friction vector are
still open (O5, O19). The check below still tells us whether suite v1.2 really ignores the floor's
rolling value, which matters for how we read its test results.

**How to confirm (needs your OK to run).** `tools/check_contacts.py` builds the robot the five ways
above (sim2sim, suite v1, suite v1.2 nominal, suite v1.2 rolling test, training config), lets it
stand for 0.5 s with motors off, and prints each wheel contact: its size (`dim` 3 = sliding only,
6 = all) and its five friction numbers. It runs no policy and takes about a second. Two numbers
answer everything: the `dim` and the rolling value in the two suite v1.2 rows.

    .venv/bin/python design/tools/check_contacts.py repos/himloco-train/pulsar_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml

These go on the list of server checks (ledger M10).

**All of them as one vector (user's direction, 16 Nov; ledger O19, draft).** We carry every friction
value together as one friction vector, instead of a single "friction" number:

    f = (mu_slide, tors, roll, static_extra, joint_dry, joint_damp)

| Entry | Meaning | Official value |
|---|---|---|
| mu_slide | wheel sliding friction | 0.8 (file) or 0.6 (training config) |
| tors | wheel torsional friction | 0.02 m |
| roll | wheel rolling friction | 0.01 m |
| static_extra | grip above sliding before a wheel breaks loose | 0 (MuJoCo has none) |
| joint_dry | joint dry friction, per joint group (hip, thigh, knee, wheel) | 0.2 N·m |
| joint_damp | joint damping, per joint group | legs 0.1, wheel 0.0339 |

Where the vector would be used (each part still to discuss):

1. **World (step 2).** Each training situation draws a whole vector, not one number. Ranges go in
   the scenario table (ledger O5).
2. **Stage 2 guesses.** The estimator could guess the vector, or only the parts that can be told
   apart. Note 2, section 6 warns: rolling friction, drag and slope all show up as extra effort,
   so their sum may be all it can see.

Three things to settle first:

- Torsional and rolling only act with `condim 6`. Under the training config (`condim 3`) those two
  entries do nothing, so we must use `condim 6` in training if we vary them.
- Because the wheel contact has priority 1, the values must be set on the wheel, not on the
  ground, or they may be ignored.
- static_extra does not exist in MuJoCo. It would need code of our own, or be left out.

## 2. One wheel

**The motor law.** A DC motor gives less torque the faster it turns:

    T_motor(w) = T_w (1 - w / w_0) = 14 (1 - w / 45)

**Losses inside the joint.** The simulator subtracts friction and damping:

    T_net(w) = T_motor(w) - T_f - b w

The organisers set `b` so that `T_net(40) = 0`:

    b = (14 (1 - 40/45) - 0.2) / 40 = 0.0339 N·m·s/rad

So

    T_net(w) = 13.8 - 0.345 w            (N·m, zero at w = 40 rad/s)

**Force on the ground.** For a wheel that is not slipping and has little inertia, torque = force x radius:

    F_w(w) = T_net(w) / r = 160.5 - 4.01 w        (N per wheel)

| Wheel speed (rad/s) | Rim speed (m/s) | Push per wheel (N) | Four wheels (N) |
|---|---|---|---|
| 0 | 0 | 160.5 | 642 |
| 10 | 0.86 | 120.3 | 481 |
| 20 | 1.72 | 80.2 | 321 |
| 30 | 2.58 | 40.1 | 160 |
| 37.1 | 3.19 | 11.6 | 47 |
| 40 | 3.44 | 0 | 0 |

**Result 1.** Wheels alone cannot pass 3.44 m/s. At that speed they push with zero force.

## 3. A second limit on the wheel: the command itself

The policy does not set torque. It sets a speed target, and the controller asks for
`kd (w* - w)`. With the target clipped at 40 rad/s the request can never exceed

    T_request_max(w) = kd (40 - w)

Steady rolling on flat ground needs `T_request = T_f + b w`:

    kd (40 - w) = 0.2 + 0.0339 w    ->    w = (40 kd - 0.2) / (kd + 0.0339)

| kd | Target clip | Steady wheel speed | Rolling speed |
|---|---|---|---|
| 0.5 (official) | 40 | 37.1 rad/s | 3.19 m/s |
| 1.5 (highest allowed) | 40 | 39.0 rad/s | 3.35 m/s |
| 0.5 | 45 | 40 rad/s (motor limit) | 3.44 m/s |

**Check against measurement.** In experiment E3 all three policies rolled at 3.2 m/s with the cap
between 3.5 and 4.5. The formula gives 3.19 m/s. They agree.

**Result 2.** With the official gain and clip, the command limits the wheel before the motor does,
above about 32 rad/s. Wheel kd (allowed up to 1.5) and the target clip are real design choices.

## 4. Grip: the limit at low speed

The ground cannot push harder than friction allows: `F_total <= mu m g`.

| Friction mu | Grip limit | Motors exceed grip below | Best acceleration there |
|---|---|---|---|
| 0.8 | 180 N | 2.48 m/s | mu g = 7.8 m/s² |
| 0.4 | 90 N | 2.96 m/s | 3.9 m/s² |

**Result 3.** From a standing start, grip limits the push, not the motors. Asking for more only
spins the wheels. (Tipping also limits acceleration; that is note 5.)

## 5. The leg sweep

While a wheel is on the ground, the leg can swing backward under the body. If the axle moves
backward relative to the body at speed `v_s`, and the wheel does not slip:

    v_body = r w + v_s

For a leg near vertical, swinging about the hip: `v_s = L w_t`, where `w_t` is the thigh speed.

The thigh motor follows the same law, and the joint has its own losses:

    T_t,net(w_t) = 40 (1 - w_t / 19.03) - 0.2 - 0.1 w_t = 39.8 - 2.20 w_t     (zero at 18.07 rad/s)

So the horizontal force it can pass down the leg is

    F_t(w_t) = T_t,net(w_t) / L = (39.8 - 2.20 w_t) / 0.355

| Thigh speed (rad/s) | Sweep speed (m/s) | Force the thigh can give (N) |
|---|---|---|
| 0 | 0 | 112.1 |
| 5 | 1.77 | 81.1 |
| 10 | 3.55 | 50.1 |
| 15 | 5.32 | 19.1 |
| 18.07 | 6.42 | 0 |

## 6. The key point: wheel and leg are in series

The ground pushes on the wheel with force F. That same force passes up through the axle into the
leg. So one force F has to be supplied by **both** motors at once:

    wheel:  F r <= 13.8 - 0.345 w        thigh:  F L <= 39.8 - 2.20 w_t

The speeds add, and the force is the smaller of the two, like two gears in a row. It is not two
engines pushing side by side.

Solving both for the speed each can hold while giving force F:

    w(F)   = (13.8 - F r) / 0.345
    w_t(F) = (39.8 - F L) / 2.20

    v(F) = r w(F) + L w_t(F) = 9.86 - 0.0787 F        (m/s, F in N per leg on the ground)

| Force per grounded leg (N) | Wheel (rad/s) | Thigh (rad/s) | Body speed (m/s) |
|---|---|---|---|
| 0 | 40.0 | 18.1 | 9.86 |
| 10 | 37.5 | 16.5 | 9.07 |
| 18.1 | 35.5 | 15.2 | 8.43 (rank 1 on the leaderboard) |
| 20 | 35.0 | 14.9 | 8.28 |
| 30 | 32.5 | 13.2 | 7.50 |
| 40 | 30.0 | 11.6 | 6.71 |
| 60 | 25.0 | 8.4 | 5.14 |

**Result 4.** The speed while a leg is pushing is `v = 9.86 - 0.0787 F`. More force needed means
less speed. The share is fixed: the wheel gives at most 3.44 m/s, the thigh sweep at most 6.42 m/s.

**Result 5.** 9.86 m/s is the limit of this simple model only when no force at all is needed.
Any real resistance pulls the number down. How much force is needed is note 2.

## 7. What this note leaves out (so the 9.86 is not yet a ceiling)

1. **The knee.** It also moves the axle (up to 9.52 rad/s on a 0.221 m calf, about 2 m/s at best).
   It could add to the sweep or be used up holding the leg length. Note 3.
2. **The leg is not always vertical.** The lever and the sweep speed change through the stroke.
3. **The leg must come back.** A stroke is short. The leg has to lift, swing forward faster than the
   body moves, and land again. Reversing the leg takes torque, which takes speed away. Note 3.
4. **Only some legs push at a time.** With two of four on the ground, each pushes for two.
5. **Wheel and leg inertia** during acceleration.
6. **The command limit of section 3** also applies during the sweep: at 35 rad/s the wheel needs
   3.1 N·m to give 20 N, but kd = 0.5 with clip 40 can only request 2.5 N·m. With kd = 1.5 it can.

## 8. Questions for the discussion

1. Is the series argument of section 6 clear? It is mechanics, not a choice, so it is not yours to
   "accept" (corrected after the user's comment, 16 Nov). What can be wrong is the simple model
   behind it (leg near vertical, no slip, only the thigh sweeps). That is settled by a simulator
   measurement (M5, M6), not by agreement. Everything later rests on it.
2. The wheel target clip: the official contract has ±40, Sia's submission used ±45. The organisers
   say torque and velocity values must not change. Does the clip count as one of those?
   **User's question, 16 Nov: "we can go till max, but is it better to use 80 % of it, so 45 or
   40?"** What the suite code says (read, not run):

   - Suite v1.1 and later clip every wheel target to ±40 rad/s, whatever our file says. So 45 in
     our file gains nothing there.
   - Suite v1.1 to v1.2.1 also use 40 rad/s as the wheel motor's no-load speed (not 45). Then the
     wheel's torque runs out at about 36 rad/s (3.09 m/s), not 40. That fits the 36.3 rad/s seen in
     the organisers' evaluator on 6 Nov, so rolling friction is not the only possible cause of the
     note 2 disagreement (ledger M11). Suite v1.2.2 went back to the file's 45 for the motor curve,
     and still clips targets at 40.
   - The 80 % rule (D4) is about torque, not this clip. The clip is a speed target, not a load on
     the motor, so lowering it to 80 % (36 rad/s) protects nothing and caps rolling near 3.1 m/s.

   | Option | Clip | For | Against |
   |---|---|---|---|
   | A | 40 | matches the official contract and what the suite applies anyway | none found |
   | B | 45 | Sia's value | gains nothing in suite v1.1 and later; may break "values must not change" |
   | C | 80 %, 36 | none found | costs rolling speed; protects nothing |

   **Decided by the user, 16 Nov: 40, for now (ledger D8).**
3. Wheel kd: do we treat it as a free design choice up to 1.5? **User's answer, 16 Nov: yes,
   free.** So kd is a design variable between 0 and 1.5. Its value is not picked yet; it is set by
   experiment (ledger O10).

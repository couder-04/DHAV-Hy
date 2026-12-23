# Stage 3: set the safe limits (draft, 26 Nov 2026)

Status: draft for discussion. Nothing here is decided. First S3 page.
Reads: `carry-forward.md` (Stage 3 section), ledger D1, D3, D4, D19, O8, O18, M1-M11, Emin's fall analysis
(discussion log 25 Nov), team repos (read only, 26 Nov).

## Why S3 at all (discussion, 26 Nov night; draft, nothing decided)

**The problem.** The stick asks for one speed. The world allows a different speed at every moment. Our old
policies obeyed the stick, not the world, so they fell. One fall anywhere = not ranked (G7).
- E3: a fixed stick cap of 3.5-4.5 m/s gave 0 falls in 210 runs; cap 5.0 gave 9 / 29 falls; cap 6.0 gave
  121 / 163. A fixed cap is safe only because it is slow everywhere.
- E1, E5: at the declared range (6-7 m/s) no policy is clean on any course.
- Rank 1 is 8.59 m/s (21 Nov). So we need high speed where the world allows it, and low speed where it does not.
- Emin (25 Nov): falls depend on delay, stairs, drops, and their mixes. Ajhithesh: a sudden release at 8-9 m/s
  fell 4/14; the same with a ramp fell 0. So how fast we change speed matters, not only the speed.

**Why a separate stage and not "the policy learns it" alone.** Three reasons, for the user to weigh against D3/D19:
1. One fixed number cannot be right on every ground. The limit must move with what S2 feels.
2. A hidden limit inside S4 cannot be tested alone or written in the report; a stage with its own input and output can
   (pipeline page row 3, D6).
3. The scoring trade: a slow-down costs some tracking score; a fall costs the whole ranking. So when unsure, slow.

**How S3 solves it.** Each tick: read the stick `c` and S2's beliefs (mu, sigma); compute what this world allows using
a careful bound (`mu - k sigma`); send `u = min(c, allowed)` to S4, and change `u` no faster than the world allows
(braking and speed-up limits). Unsure S2 -> wider sigma -> lower u by itself.

**What S3 must get right (the requirements, from the problems above):**
- R1 Speed where it is safe: not slower than needed on good ground (else we lose to 8.59 m/s).
- R2 Zero falls: the bound must hold in the rare bad cases, proved with >= 300 clean runs per cell.
- R3 Survive a wrong S2: the screen showed S2 worse than the prior on held-out drivers for grip, motor, delays,
  and every arm failing after a mid-run grip change. S3 cannot trust sigma blindly.
- R4 Blind ahead: braking from 9 m/s at mu 0.04 takes 103 m. S3 needs a stated assumption about ground not yet felt.
- R5 S4 must be trained behind S3 (it must see slowed commands and ramps), else a clamp can upset it.
- R6 Swap S2 without redesign: S3 reads named heads (mu, sigma) only, so the interim S2 (screen / round 2 best) can be
  replaced by final S2 (job 2) and S3 retrained or fine-tuned.

## The job in one line

S3 takes the stick `c` and the S2 beliefs (mu, sigma per guess) and returns the request `u` that the robot really
follows: `u = min(c, v_safe(belief))` (D1), plus any other limits we keep (O18).

## First question: what form S3 takes (user decides)

| Form | What it is | For | Against |
|---|---|---|---|
| F-a Formula layer | hand formulas in the policy file, fed by the S2 beliefs | testable alone against the mechanics notes (pipeline page row 3); allowed (G14) | D19 says no hand-written layers on the main line |
| F-b Learned risk | from S2's fall-risk heads: `u = max{v <= c : p_fall(h, v) <= eps}` | stays one learned network (D19); learns interactions (Emin: Kp x delay) | needs fall labels around every command; hard to prove |
| F-c Training only | S3 shapes the training commands and the tracking target; the network learns the limits itself (D3) | nothing hand-written at run time | no separate S3 box to test; limits are implicit |

Claude's reading of the records, not a choice: D3 + D19 point to F-c or F-b. The team's working policies all use
F-a (the hints below). The first thing to settle with you is how D19 reads for S3.

## Which limits (O18), with the maths and the team evidence

| # | Limit | Draft formula | Worked number | Team evidence |
|---|---|---|---|---|
| L1 | Forward speed | `v_max = min(v_motor, v_grip, v_resist)`; motor side from the wheel curve `tau = 14 (1 - w/45)` and the organisers' leg curve `tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2)` | wheel alone: net drive zero at 40 rad/s = 3.44 m/s (rolling); faster needs the legs | Ajhithesh: 9.09 m/s with a sprint net, fast net fed at most 7.5; Deepak MK7: 5.6 m/s peak at 6.5 command |
| L2 | Speed-up and braking | grip bound `a <= g (mu_lb cos(theta) - sin(theta))`; stop distance `d = v tau + v^2 / (2 a_b)` | mu 0.8 flat: 7.8 m/s2; mu 0.3: 2.9 m/s2. Ajhithesh's 4 m/s2 ramp needs mu >= 0.41 on flat. From 8 m/s at 4 m/s2, tau 60 ms: d = 0.48 + 8.0 = 8.5 m | Ajhithesh: release at 8-9 m/s fell 4/14; ramp (jump to <= 4, then 4 m/s2) 0 falls, stop 7.3-7.5 m. Sai: decel cap 3.5 m/s2. Deepak: stop ramps, brake pitch reward |
| L3 | Turn rate | side grip `|v w_z| <= mu_lb g` (times a margin) | v 6, mu 0.8: w_z <= 1.31 rad/s; mu 0.3: 0.49 | Deepak: at speed 0.21 achieved for 0.4 commanded. Sai: roll bank `phi = atan(v w_z / g)`, clamp 0.2 rad |
| L4 | Sideways | shrinks with forward speed (O2) | open | Ajhithesh: lateral net only below 1.5 m/s; forward rises from 1 m/s at 3 m/s2 after a strafe (roll 29 deg -> 9 deg) |
| L5 | Terrain mode | on a step met (S2 hint H-d): clamp the request | Ajhithesh's stair mode: 1.2 m/s forward, 0.3 sideways, 0.8 rad/s turn | same |
| L6 | Delay | blind distance `v tau`; delay eats phase margin `omega_c tau` | Emin: safe at 2 steps (40 ms), 50 % falls at 4 steps (80 ms) for that policy | Emin (25 Nov); our training draws 0-60 ms (D11) |
| L7 | Torque margin | second policy under the 80 % rule (D4): ratio `|tau| / tau_avail <= 0.8` | Sai's barrier starts at 0.72 | Sai `safety_limits.py` (first commit, later removed from the repo) |
| L8 | Standstill and heading | hold heading when not steering; fade wheels to 0 after 0.5 s at rest | hands-off drift 122.7 m -> 3.8 m | Ajhithesh and Deepak (heading hold, PI `k 1.0, ki 0.25, lim 0.6`) |

Knee fold (Sai: soft limit -2.60 rad, contact at -2.80) and output clamps belong to S5 (guard), not here.

## Using the belief, not the point guess

- Use a lower bound: `mu_lb = mu_hat - k sigma`. With an honest Gaussian, `P(mu < mu_lb) = Phi(-k)`; k 2.33 gives 1 %.
  This only works if S2's sigma is calibrated (coverage about 68 % at 1 sigma). That is S2's job 2 check.
- When S2 is unsure (large sigma), the limit falls by itself. Before the first slip, grip is a censored guess (S2-3),
  so S3 sees the prior lower bound. The robot starts careful and opens up as evidence comes in.

## Tests (draft)

1. Each formula against a simulator sweep of one axis (implementer brief): grip, slope, payload, delay.
2. Scoring: track `u`, not `c` (carry-forward, s2-c2).
3. Zero falls: with 0 falls in n runs, the 95 % upper bound on the fall rate is about 3/n. To claim <= 1 % per cell
   we need n >= 300 runs per cell.
4. Emin's lesson: test interactions (delay x gains, delay x terrain), not one factor at a time.

## What can start now, before the screen ends

- Derive L1 to L3 as full formulas from notes 1 and 2 and the organisers' leg curve (design, here).
- Write the sweep brief for the implementer (single-axis sim sweeps, no training).
- Fix which S2 heads S3 reads (feeds S2-1, S2-2): grip, slope, payload, motor strength, delay, fall risk, step met.
- The declared maximum speed (O8) comes out of L1.

## R4 and the world model (user comment, 26 Nov night; draft)
- User: R4 is "like knowing the entire world in S2 and then predicting like a world model inside us".
- Split: S2 = belief about ground already felt; a world model predicts next frames from it. Ground not yet touched is
  unknowable; the R4 assumption is a prior on how much the world may change ahead, which a world model also needs.
- Form: `mu_worst = (1 - Delta) mu_lb`, stop distance `d = v^2 / (2 mu_worst g)`. Worlds standard: grip changes up to
  50 % between patches (Delta 0.5): from mu 0.8, worst 0.4, stop from 9 m/s = 10.3 m (vs 103 m for "ice from nowhere").
- Open (user): A fixed Delta from the worlds standard; B learned change spread from S2 or a small world model (O17).

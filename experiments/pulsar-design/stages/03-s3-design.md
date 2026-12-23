# Stage 3 design, for the user's review (28 Nov 2026)

Status: draft for review before any code. Decided items are marked with their D-number or "user, date"; everything
else is a proposal. Earlier version kept in the session scratchpad (03-s3-design.before_review.md). Sources: chats of
26-28 Nov, `03-safe-limits.md`, `03-s3-literature.md`, Emin's findings F9-F19 (27 Nov), `deep/s2/targets/heads.py`,
`deep/data/collection/actuators.py`. Experiments: `03-s3-experiments.md`; sweep brief: `handoff/brief_s3_physics_sweeps.md`.

## 1. What S3 is, in one paragraph

Every tick (50 Hz), inside the policy file, in training and at test, S3 takes the stick command c and S2's beliefs
about the world (mean and spread per guess), and returns the command u that S4 is allowed to follow: the largest
command no bigger than the stick that is safe enough on the world as S2 believes it, changing no faster than the
ground allows. S3 limits commands only. S4 decides how to move; S5 keeps every joint inside its limits.

## 2. Why S3 exists (from the problems we saw)

| Problem | Evidence |
|---|---|
| Robots obey the stick, not the ground, and fall | E1, E5: no policy clean at 6-7 m/s |
| A fixed cap is safe only because it is slow | E3: 3.5-4.5 m/s caps 0 falls in 210 runs; leader 8.59 m/s |
| Speed changes matter, not only speed | Ajhithesh: release at 8-9 m/s 4/14 falls, 4 m/s2 ramp 0/14 |
| Hidden limits can't be tested; rare falls are weakly learned; sigma is not used by itself | design reasons, 27 Nov |

## 3. Inputs

- S2 beliefs (mu, sigma per guess), heads marked read_by S3 in `heads.py`: vx, vy, height, vx_com, vy_com, slip x4,
  slip_flag x4, grip, payload, slope, side_slope, motor, rolling, sinkage, air_drag, resistance, bus_sag, battery_r,
  saturated, use_* x16.
- S2 fall heads fall_h05 / fall_h10 ("danger now"), D34; today read_by S5 only -> add S3 (work order task 7).
- The stick c (frame cols 0-2).
- Gaps (S2 not yet enough): (G1) delay heads read_by S4 only; (G2) no step / obstacle / roughness head; (G3) no
  ground-change or surprise head; (G4) grip_margin, torque_headroom are labels only; (G5) quality: grip, motor and
  delays worse than the prior on the held-out driver (screen).

## 4. Outputs

- Inside S3: caps vx_max (forward and a separate reverse cap), vy_max, wz_max, a_brake_max, a_accel_max.
- To S4: the governed command u = (vx, vy, wz) in place of the stick (frame cols 0-2), so S4's input layout stays.
- Open (Q9): S4 also reads the caps and p_fall(belief, u)?
- Proposed out of S3: body height / tilt and gait mode (S4 learns them). Open (Q1).

## 5. Inside S3: four parts per tick

```
cap = min( physics envelope(S2 bounds), terrain table(terrain class), motor limits ) x safety factor s
u   = largest candidate <= c (8-16 candidates) with  candidate <= cap  and  p_fall(belief, candidate) <= eps
u_t = governor(u, u_(t-1))          rate limit, hysteresis, reopen rule
```

### 5.1 Physics envelope (proposal; checked by the S3-E1/E2 sweeps)
Symbols: g 9.81, mu grip, theta slope, h CoM height 0.354 m, w track 0.395 m, l_f, l_r CoM to axles (wheelbase
0.537 m), r wheel 0.086 m, m robot 22.9 kg + payload, tau delay. Sources: notes 1-2, Emin F11/F13, organisers.
| Output | Bound | Worked number |
|---|---|---|
| speed-up | min(g(mu cos th - sin th), front-lift g(l_r cos th/h - sin th), motor) | mu 0.8 flat: grip 7.8, lift 7.7 m/s2 |
| braking | min(g(mu cos th + sin th) uphill / - downhill, rear-lift g(l_f cos th/h + sin th), motor) | mu 0.37 flat: 3.6 m/s2 |
| turn | v wz <= min(mu g, g w/(2h)) | roll-over 5.5 m/s2, binds above mu ~0.56 |
| stop | v <= sqrt(2 a_brk d), blind distance v tau | 8 m/s, a 4, tau 60 ms: 8.5 m |
| slope | min(atan mu, atan(l_r/h), motor) | |
| speed | motor curves (5.3) and "can't do" caps from tracking error | wheel roll ends at 3.44 m/s |
| reverse | from data | Emin F19: < -0.5 m/s 11 % falls (superspeed) |
| push | capture impulse J = m b sqrt(g/h) = 23.8 N s (1.04 m/s); tip force 125 N | |
Two kinds of cap: "would fall" (safety) and "can't do it anyway" (capability). Unit tests: more grip never lowers a
limit; every cap <= motor cap; the worked numbers above.

### 5.2 Uncertainty (proposal)
Plan with careful bounds: mu_lb = mu_hat - k sigma, slope and payload upper bounds the same way; k from split
conformal on held-out episodes per head (Lindemann 2023), so a stated 1 % is a real 1 %. Blind ahead: mu_worst =
(1 - Delta) mu_lb (Q5). When S2 may be wrong (G3, G5): fall back to careful caps (Q7).

### 5.3 Actuators used everywhere (user, 28 Nov)
Legs: organisers' measured curve tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2) (knee x2 torque, /2 speed) on the
motoring side and mirrored on the braking side (|tau_brake| <= tau(|w|)); for the S3 sweeps and for round 3
(work order task 8). Wheels: no organisers' curve and no public wheel-motor curve found for similar robots (28 Nov search: Go2-W has
no wheel-motor figures; B2-W lists only 50 N m peak and 57 rad/s, a larger robot; small QDD datasheets give 2-3 points,
not curves). Options (Q12):
- W-A sim linear: tau = 14 (1 - w/45)  -> free roll 40.0 rad/s = 3.44 m/s.
- W-B the organisers' measured leg shape scaled to the wheel (same kind of BLDC + gear unit: flat at the current limit,
  then droop): tau = (14 / 38.71) tau_leg(w x 24.33 / 45)  -> 14 N m flat to 18.4 rad/s, 8.8 at 30, 0 at 45;
  free roll 42.5 rad/s = 3.65 m/s. An estimate, not a measurement.
| w rad/s | 0 | 10 | 18.4 | 25 | 30 | 35 | 40 |
|---|---|---|---|---|---|---|---|
| W-A N m | 14.0 | 10.9 | 8.3 | 6.2 | 4.7 | 3.1 | 1.6 |
| W-B N m | 14.0 | 14.0 | 14.0 | 11.2 | 8.8 | 6.1 | 3.2 |
Braking side mirrored in both (user rule for the legs). Until the organisers give the wheel curve.

### 5.4 Terrain table (proposal, Emin F11)
Where no formula works (stairs, bumps, drop): a measured safe speed per terrain class from the S3-E2 sweeps, with its
Clopper-Pearson bound. Needs a terrain-class input from S2 (G2).

### 5.5 Learned risk (D34)
p_fall(belief, u): a small head on S2's outputs plus the candidate u, scored on 8-16 candidates in one pass. Trained
first on S2 data (commands independent of the world, D22), then retrained on S4's own runs. Rules: monotone in u
(more speed never lowers risk), calibrated at eps (conformal), only tightens the cap. Labels: fall within 1 s;
leaving the patch is not a fall (Emin F19).

### 5.6 Governor (proposal)
Reference governor u_t = u_(t-1) + kappa (c - u_(t-1)), kappa the largest in [0, 1] that stays admissible (Gilbert
1999); rate limits = a_brake_max / a_accel_max; a hysteresis band so u does not flicker; a reopen rule (how fast caps
rise when the ground looks good). Optional smooth form: control barrier function (Grandia 2021).

## 6. Training and use

- S4 is trained behind S3: S4 sees governed commands and ramps from the start (no surprise clamp at test).
- The risk head is retrained on S4 rollouts (falls depend on the driving policy).
- Second policy (80 % torque, D4): same S3, motor caps x 0.8.
- Cost: a few formulas + one small head x 16 candidates per tick; to be timed with S2 + S4 on Pi-class hardware (G13).

## 7. Proof

Formula vs sweep (S3-E1/E2); interaction tests (delay x gains, grip x speed); >= 300 clean runs per test cell to
claim <= 1 %; tracking scored against u, not c; S3 fed truth / S2 belief / no S3 (L9 style); governor replay (S3-E6).

## 8. Decided so far

D34 fall risk in S2 and S3 (27 Nov). User, 27-28 Nov: braking limited by S3; S3 uses physics + learning; S3
experiments in one CPU job (param_iuac default, garuda possible); S2's standard 8 drivers; organisers' leg curve,
mirrored for braking, in the sweeps and round 3; 3 seeds everywhere + 30 at the edge cells (proposed, not yet confirmed).

## 9. Open, for discussion

| # | Question | Options | Unsure because |
|---|---|---|---|
| Q1 | Outputs | caps only, or also height / gait mode | soft ground may need a mode hint |
| Q2 | Safe rule | R-a no fall in 1 s at 1 - eps; R-b can always stop; R-c R-a + torque <= 80 % | R-b forces very low speed on low grip |
| Q3 | eps | per 1 s horizon or per episode | 1 % per second over 60 s is not 1 % per run (literature) |
| Q4 | Safety factor s | 1.0, or 0.7-0.8 (Emin) | the judge's world is also MuJoCo; the real robot comes later |
| Q5 | Blind ahead Delta | A fixed 0.5 (worlds patches); B learned | how much grip can drop on the next patch |
| Q6 | Calibration | split conformal per head on held-out drivers | valid only if held-out looks like test; the screen says it may not |
| Q7 | When S2 is wrong | surprise / ground-change head, ensemble spread, fall back to careful caps or a stop mode (ABS) | which signal round 3 gives |
| Q8 | Terrain table input | needs a terrain-class head (G2) | S2 has none yet |
| Q9 | S4 extras | u only, or u + caps + p_fall | more inputs may let S4 lean on S3 |
| Q10 | Governor details | kappa rule, hysteresis width, reopen speed | flicker vs. slow recovery |
| Q11 | Torque saturation | superspeed saturates thigh/calf from 4-6 m/s | interacts with the 80 % policy (D4) |
| Q12 | Wheel curve | sim linear 14(1 - w/45) or a standard curve from similar robots | organisers' curve not given |
| Q13 | S2 gaps G1-G4 into round 3 | add delay read_by S3, step/roughness, ground-change, margins | each new head needs labels and data |

## 10. Added 28 Nov (audit against earlier records); page series R1-R21 follows the seven steps

- Requirements R1-R6 (from 03-safe-limits.md): fast where safe; zero falls proved; survive a wrong S2; a rule for
  unfelt ground; S4 trained behind S3; S2 swappable.
- Form question vs D3 / D19 (open, "F"): D3 says the network learns limits with clamps only as backstop; D19 says
  nothing hand-written on the main line; G14 allows anything in the TorchScript. This design is F-a + F-b + F-c.
  The user decides how D19 reads for S3.
  - User comment (R3, old page, 27 Nov 22:05): "everything is allowed until it is in torchscript". Answer (28 Nov,
    in chat, the old page cannot be replied to from the new account): true for the organisers (G14, 18 Nov), so
    nothing outside blocks F-a. The only block is our own D19 (17 Nov, "I do not trust this", about hand-written
    switching and layers on the main line). Three readings, user to choose: (1) D19 strict: S3 only through training
    (F-c) plus the learned risk head (F-b); (2) D19 = "no hand-written gait or mode switching": S3 formulas (F-a)
    allowed as an explained, tested layer; (3) D19 dropped for every stage.
  - **DECIDED 28 Nov (user, D35): readings 2 and 3 allowed.** The S3 design F-a + F-b + F-c stands as written;
    hand-written parts are allowed in other stages too.
- Interim S2: S3 reads named heads only; build on the screen networks (812102), then round 2 best, then job 2.
- Full limit list L1-L10: L1 forward speed, L2 brake / speed-up, L3 turn, L4 sideways (shrinks with speed),
  L5 terrain mode on steps (table), L6 delay (blind distance v tau and phase margin omega_c tau), L7 torque margin
  (80 % policy; Sai's barrier from 0.72), L8 standstill and heading hold (drift 122.7 -> 3.8 m; Q14: S3 or S4),
  L9 reverse cap, L10 slope and push.
- Soft ground: rut drag c_r ~ tan(theta0/2), cos theta0 = 1 - z/r (z 2 cm -> 0.36); stepping may beat rolling.
- Limits and scores use CoM speed (vx_com, vy_com): up to 0.6 m/s from base speed in a lunge (superspeed).
- The same v_max(w), from the true world, draws the training commands (worlds standard).
- eps (Q3): 1 % per second over 60 s gives 1 - 0.99^60 = 45 % per run.
- To S5, not S3: knee-fold soft limit -2.60 rad, output clamps, Emin's self-collision-free joint box, late-frame
  watchdog (1.5 T), optional look-ahead veto (O17 W2).
- Learned-risk faults (literature): overconfidence on unseen ground (ensemble / conservative), not monotone in speed,
  wrong probabilities at 1 % (conformal); backup "stop safely" mode (ABS, He 2024).
- Delta for the ground ahead may be learned (S2 or a small world model, thread on R4).
- Emin F10 stability rule for proof: fall bound <= eps AND p95 grip use <= 0.8 AND p5 torque headroom >= 20 % AND
  capture margin > 0; worst-case percentiles. Re-sweep for every new checkpoint (F9).
- Step 2 sweep answers (proposed, waiting for the user) and seeds 3 + 30 at edges: Q15.

## Q9 detail: what S3 hands to S4 (user comment on R7, 28 Nov; draft, not decided)
User: should S3 output the limits (min / max, max allowed, capped by S3) for the next horizon, not just the 3-tuple?
| Option | S4 gets | Extra inputs | For | Against |
|---|---|---|---|---|
| A | u = (vx, vy, wz) in the stick slots | 0 | S4 layout unchanged; nothing new to learn | S4 cannot tell "asked 5" from "capped at 5"; no headroom known |
| B | u + caps now: vx_min, vx_max, vy_max, wz_max, a_brake_max, a_accel_max | 6 | S4 knows its headroom (gait, lean, posture near the edge) | S4 must be trained with them; it may lean on S3 |
| C | B + caps over a horizon (now, +0.5 s, +1 s) | 18 | brake / turn prepared ahead (posture before a stop) | blind: future caps come only from the R4 assumption (Delta), not from felt ground |
| D | any of A-C + p_fall(u) and the gap c - u | +2 | S4 sees risk and how hard it is held back | most inputs; risk head must be calibrated first |
Worked: stick 8 m/s, cap 5 m/s. Under A, S4 sees 5 and runs its "5 m/s" habit. Under B it also sees vx_max = 5 and
a_brake_max = 3.6 m/s2 (mu_lb 0.37): it is at the edge, with a stop of 5^2 / (2 x 3.6) = 3.5 m.
Whatever is chosen, S4 must be trained with exactly those inputs (R5).
- Q2 (28 Nov, user comment on R7: "it must be there", D36): R-a is always part of the safe rule. R-b, R-c and eps
  (Q3) stay open. Note: a 1 s rule with eps per second compounds over a run: eps_1s = 1 - (1 - eps_run)^(1/T), so a
  1 % run budget over 60 s needs about 0.017 % per second.
- Q2 R-b (28 Nov, user comment on R7: "use mirror curves"): the stop check uses the mirrored organisers' leg curve on
  the braking side (same as the 28 Nov actuator decision, IMPLEMENTER task 8): a_max(v) = min(g (mu_lb cos theta -
  sin theta), F_brake(v) / m), with |tau_brake| <= leg_curve(|w|) (hip/thigh 38.71 N m up to ~10 rad/s, 13.8 N m at
  20 rad/s; knee x2 torque, /2 speed); stop distance d(v) = v tau + integral of v dv / a_max(v). Wheels: sim model
  until a wheel curve is given. Whether R-b joins R-a in the rule is still open.
- Q2 R-c (28 Nov, user comment on R7: "debatable but we need to consider its sim to real gap specifically more and not
  just 80 % specifically it is a symbolic for it"). Reframed draft, not decided: replace the fixed 80 % by a lower
  bound on the torque really available, from the sim-to-real gap sources:
  `tau_used(w) <= tau_avail_lb(w) = leg_curve(w) x kt_lb x f_V(w) x f_derate - tau_friction_ub`, where kt (x0.7-1.1),
  voltage (x0.7-1.05) and battery resistance (0.02-0.05 ohm) are the Worlds ranges, f_V shrinks the speed side
  (back-EMF), f_derate covers joint-limit derating (G15) and heat, and the leg curve is the organisers' measured one
  (2x the sim at 10 rad/s). With S2's motor guess (mu, sigma) the bound can use kt_lb = mu - k sigma instead of the
  range end. Worked: at stall, kt at its 0.7 end already leaves 70 % of nominal, below the 80 % line, so a fixed 80 %
  is not safe at the range edge and too careful in the middle. The D4 second policy (organisers' 80 % rule) stays as
  its own requirement. Open: which sources, their ranges, and whether S2's motor head is good enough (G5).
- Q9 (28 Nov, user follow-up: "it should be decided by s4 specifically i believe?"): proposal, user to confirm: S3
  computes and exposes all candidate outputs (u, the 6 caps, horizon caps, p_fall, c - u); S4's design picks which it
  reads by an ablation. Carried to Stage 4 in carry-forward.md.
- How S3's job is fixed if S4 picks its inputs (user, 28 Nov, Q9 thread: "but then how we decide what s3 does?").
  Draft answer: S3 is defined by its own contract, not by S4's input choice. Its one required output is u, and u must
  satisfy the safe rule (R-a, D36). S3 is judged on its own tests with a fixed stand-in S4 (today the existing
  policies: dark 62d9c6a / the 8 drivers): (1) safety: falls and leg hits under u within eps (0 in >= 300 at the
  edge cells); (2) not too slow: u / v_edge per cell, v_edge = the measured last safe speed from T1-T5 and the sweeps
  (R1); (3) caps match the measured edges (each formula on its own, D35). The caps, p_fall and c - u are by-products
  S3 computes to make u; S4 only chooses which by-products it reads. Loop: S3 v1 -> S4 trained behind S3 -> re-measure
  the edges with that S4 -> adjust S3 -> fine-tune (as with the interim S2, R6).
- Q12 (28 Nov, user comment on R13: "use the difficult one for now", D37): wheels use W-A, tau = 14 (1 - w/45) N m,
  the sim's own model and the harder option. No code change (IMPLEMENTER task 8 already keeps the sim wheel model).
  Replace when the organisers give a wheel curve.

## How k and Delta are computed (user, 28 Nov, comment on R16; draft)
- k (split conformal, per head): on calibration episodes never used in training (incl. the held-out driver), the
  standardised error r = (mu_hat - mu_true) / sigma (positive = grip over-estimated). Sort the n errors; k is the
  ceil((n+1)(1 - delta))-th smallest; delta 1 %, n 999 -> the 990th. Then P(mu_true < mu_hat - k sigma) <= 1 %
  for data like the calibration set. Honest Gaussian sigma -> k ~ 2.33; an over-sure S2 (screen, unseen driver) ->
  larger k. Ticks in one episode are correlated, so n counts episodes (one error per episode per slice, e.g. its
  worst tick, or blocks), not ticks. Separate k for the slices that differ (after a grip change, the seam).
- Delta: A fixed from the Worlds standard (grip changes 0-50 % between patches -> Delta 0.5 covers every drawn
  change); B measured from data: the 1 - delta quantile of (1 - mu_next / mu_now) over patch edges (in our worlds
  ~0.495); C learned: S2 (or a small world model) predicts the next patch's grip spread from what it feels (needs
  the G2 / G3 heads). Any choice is an assumption about the real field; ice after grass (Delta 0.95) lies outside A.
- Together: mu_worst = (1 - Delta)(mu_hat - k sigma); braking a = mu_worst g. Worked: mu_hat 0.8, sigma 0.1,
  k 2.33 -> mu_lb 0.567; Delta 0.5 -> mu_worst 0.283; a 2.78 m/s2; stop from 8 m/s = 64 / 5.56 = 11.5 m.
- DECIDED 28 Nov (user, R16 thread, D38): k by split conformal as above; Delta = 0.5 fixed for now; after S2 round 3
  (G2 / G3 heads) Delta is learned from S2 and k is recalibrated on the final S2.
- Risk-head faults and fixes (28 Nov, user comment on R17: "take a note on there and for there fix", D39): every fix
  is a requirement for both risk heads. (1) Overconfident on unseen ground -> ensemble of >= 3 (S2's 3 seeds, D33);
  risk = mean + spread; tested on the held-out driver and terrain. (2) Risk not rising with speed -> monotone along
  the speed axis of the 8-16 candidate grid (a monotone head with non-negative increments, or a running max over the
  sorted grid); 0 violations by construction. (3) Probabilities wrong at 1 % -> calibration in the low tail
  (reliability bins below 5 %, conformal bound) on held-out episodes; AUC alone does not pass.

## Q16 (new, 28 Nov, user comment on R17): only the learned risk, or more learned parts in S3? (draft, open)
Today only p_fall(belief, u) learns; caps, terrain table and governor are formulas (D35 allows both).
| Candidate | What it learns | Label from | Guard |
|---|---|---|---|
| L-a cap correction | a factor c(belief) <= 1 on each physics cap: cap = c x physics | T1-T5 / sweeps: measured v_edge vs the formula | tighten only, so it can never raise a cap above physics |
| L-b edge regression | v_edge(belief) directly, as a low quantile (q 1 %) | the same sweep edges | must stay <= the physics cap; quantile calibrated (D39-3) |
| L-c terrain caps | the terrain table's numbers per terrain class | S4 / driver runs per class | needs the G2 heads (round 3) |
| L-d Delta | how much grip can drop ahead | patch edges in the data | already planned after round 3 (D38) |
| L-e governor rate | how fast u may move toward c | brake / turn runs | must stay <= the a_brake / a_accel caps |
Common risks: each learned part needs its own labels and calibration, and learns the driver policy as well as the
physics (labels from today's policies, re-measured with S4). Draft order: L-d (planned), then L-a (cheapest, tighten
only, uses the T1-T5 data), others only if a test shows a gap.
- Q16 plan (28 Nov, user, R17 thread: "also log them for learning; these are coming from today's policies; we will
  test them in the experiment and if they are useful we will use them with backpropagated learned S4", D40): L-a..L-e
  are logged as candidates whose first labels come from today's policies. Each is tested in the S3 experiments
  (T1-T5, sweeps); the useful ones are then trained together with S4 (gradients through S3's learned parts into S4's
  training), so they re-learn on our own S4's behaviour. Guards stay inside that training: tighten-only factors clamped
  c <= 1, every learned value <= its physics cap; a smooth min (soft-min) is needed where the gradient passes a cap.
- Q10 timing (28 Nov, user, R18 thread: "can we decide this after experiment or does it impact it?"): after. The
  garuda tests T1-T5 use the plain harness (clamp + ramp), not the governor, so its details do not change them; T2
  measures the ramp rates the governor's rate limit will use. Hysteresis width and the reopen rule are set from T2 and
  the S3-E6 governor replay. Deadline: before S4 is trained behind S3 (R5); a later change means fine-tuning S4.

## S3 additions from the organisers' review meet (28 Nov; drafts, thresholds open)
Source: `sources/organiser_review_meet_2026-11-28.md`, "Gate metrics and S3 additions". To discuss in the review.
| # | Addition | Draft form | Touches |
|---|---|---|---|
| A1 | Jerk-limited governor (S-curve) | `abs(du/dt) <= a_max`, `abs(d2u/dt2) <= j_max` | governor, Q10 |
| A2 | Nosedive brake cap; front-lift speed-up cap | `a_brake <= g x_f / h`, `a <= g x_r / h` (x_f, x_r CoM to wheel contact, h CoM height; from the model) | caps (R10) |
| A3 | Lateral lean cap | `abs(v w_z + dvy/dt) <= g tan(phi_max)` | turn / sideways caps |
| A4 | Zero-command deadband + stand flag | below a small command, u = 0 and a "stand" flag | governor; drift metric |
| A5 | Cap at reachable speed | never ask above what the motors reach on this ground (no straining at 5 m/s) | speed cap (L1) |
| A6 | Torque margin for both policies | L7 / R-c for the official and the 80 % policy (D4) | safe rule R-c |
| A7 | Short speed hold after a detected push | lower cap for a short time after push_recent | governor reopen rule |
| A8 | Clamp only to the declared range | no other hidden clamp on the stick | contract |
Safe rule R-a (D36) stays the core; A1-A8 are additions to the caps and the governor, not new safe rules.

- Q9 DECIDED for now (28 Nov, user, D42): S4 gets everything S3 computes: u (3), caps now incl. the lean cap (7),
  torque-available lower bound per joint group (4), the 6 speed / accel caps at +0.5 s and +1 s (12), p_fall(u) and
  its ensemble spread (2), c - u (3), stand and push-hold flags (2): about 33 numbers. The S4 ablation may prune later.
- Q2 rest (28 Nov, user comment on R21: "i do not know, test in the experiment we do now"): R-b and R-c are decided
  from T1-T5. The brief records per-tick speed, grip, slope, joint speeds (R-b stop distance offline with the mirrored
  curve) and derating shares at nominal and lower-bound motor values (R-c); the design session compares falls where
  each rule was broken vs kept, and the speed each rule costs.
- DECIDED 28 Nov (user, R21 item 2: "yes add", D43): the safe rule R-a is extended: within 1 s, with p >= 1 - eps: no
  fall, no leg hit, height inside the stance band, roll / pitch under their limits, self-collision gap kept, jerk under
  its limit. Thresholds from today's policies and T1-T5. The S3 risk head predicts this extended "unsafe" event, so its
  labels include the gate breaches, not only falls.
- Q3 DECIDED 28 Nov (user, R21 item 3: "per sec", D44): eps is per 1 s. Value open. Run risk 1 - (1 - eps)^T:
  eps 0.1 %/s -> 1.2 % on a 12.5 s run (100 m at 8 m/s), 5.8 % on 60 s; 0.01 %/s -> 0.12 % and 0.6 %.
- Q4 DECIDED 28 Nov (user, R21 item 4, D45): no fixed 0.8. Three margins, one source each: k = S2's belief error
  (D38), Delta = unseen ground ahead (D38), s = what the cap formula gets wrong, measured per cap from T1-T5 as a low
  quantile of (measured edge / formula cap), capped at 1.0. Same idea as L-a (D40). Report the speed cost: u / v_edge
  with s = 1 vs the measured s, and falls under both.
- A1-A8 DECIDED 28 Nov (user, R21 item 5: "yes add", D46): all eight go in; numbers from the robot model and T1-T5.
  A6 as a cap is in; whether R-c also joins the safe rule stays with the experiment (Q2 rest).
- Q14 heading hold DECIDED for now (28 Nov, user, R21 item 6: "lets keep a limit and then we will see", D47): S3 holds
  the heading when the turn stick is 0 with a limited PI (start k 1.0, ki 0.25, correction <= 0.6 rad/s, inside the
  turn cap); S4 still learns yaw tracking; the tests compare drift and yaw error with and without it.
- Q1 DECIDED 28 Nov (user, R21 item 7, D48): S3 gives soft mode scores (roll / step / stair) to S4, never a forced
  mode; S4 learns whether to use them (part of D42's inputs; S4 ablation later). Rolling score from S2's rolling
  resistance and sinkage (c_r 0.36 -> 81 N drag vs 26 N at 0.116); step / stair scores need the round 3 terrain heads.
- Q7 DECIDED 28 Nov (user, R21 item 8: "lets have a safe mode and it also relays this info to s4", D49): sigma always
  widened by the ensemble spread; a safe mode when S2 looks unreliable (spread, surprise / ground change from round 3,
  or risk > eps for a short time): careful caps from the prior bounds, governor ramps down, hysteresis to leave. S4 gets
  a safe_mode flag and its reason (D42 list grows to ~35 numbers). Thresholds open (T4 and round 3 data).
- Q11 DECIDED 28 Nov (user, R21 item 9, D50): no full saturation as a habit in either policy; the margin idea behind the
  80 % rule holds for both. Consequence for Q2 rest: R-c is in (tau_used <= tau_avail_lb from the sim-to-real gap); the
  experiment now sets the margin size, not whether R-c exists. S3: A6 cap; S4: saturation penalty. R-b still by the
  experiment.
- Q16 (28 Nov, user, R21 item 10: "lets decide during / after test"): which learned part first is chosen during or after T1-T5.

### Q16 test protocol: how each learned candidate is tested on the T1-T5 data (28 Nov, user: "test this during the experiment, from literature or innovate"; draft)
All offline on the recorded episodes; no extra runs.
1. Leave-one-driver-out (domain generalisation): fit on 7 drivers (+ dark 62d9c6a), test on the held-out one; repeat
   for each. It answers D40's worry (labels learn a policy's habits): a candidate that only works on its own drivers fails.
2. Coverage first, then speed: a candidate passes only if, on the held-out driver, >= 99 % of measured edges sit at
   or above its cap (the cap is safe), and then it is ranked by speed kept, cap / v_edge, against the plain formula
   (s = 1) and the measured s (D45).
3. Conformalised quantile regression for L-a / L-b (Romano et al. 2019): fit a low quantile of v_edge from the belief
   features, then shift it by a conformal margin from held-out drivers, so the 99 % holds without trusting the model.
4. Counterfactual replay (offline evaluation of a safety filter): replay each recorded episode with the candidate's cap
   and count the falls it would have avoided (the episode exceeded the new cap before the fall) and the speed it would
   have removed. Same tool as the R-b / R-c check.
5. Per candidate: L-a / L-b from T1 edges; L-e (governor rate) from T2's survived ramps per (mu, v); L-d (Delta) from
   T4's survival against the grip drop per speed, compared with Delta 0.5; L-c waits for the terrain heads.
6. Outside the data, fall back to the formula: where the world values leave the tested range, the learned part is
   switched off (an extrapolation guard).
- Q15 delay point (28 Nov, user, R21 item 11: "why delay 0 ms? we have observation and command delays"). Options:
  A 0 ms everywhere except the delay sweep (clean, but edges too optimistic for a real robot); B a realistic nominal
  delay in every sweep, held fixed so each sweep still changes one thing: command legs 20 ms, wheels 10 ms, observation
  10 ms (spec section 7 midpoints; D11 trains to 60 / 40); C both 0 and nominal (2x cost). The delay sweep itself should
  vary command AND observation delay (Emin: delay is the main fall driver). Proposal B + the 2-D delay sweep; user decides.
- Q15 delays DECIDED 28 Nov (user: "test for B and C", D51): T1-T3 at 0 ms and at the realistic nominal (legs 20,
  wheels 10, obs 10 ms); 2-D delay sweep (command x observation). Still waiting for a yes: the 200 m plane / 150 m
  slope patch, the release / ramp / push definitions, tilted ground.
- Stairs (28 Nov, user, R21 item 13, D52): not tested; S3 keeps the stair score / terrain table only while cheap;
  Q8 terrain table priority is low for stairs, normal for steps, curbs and obstacles.

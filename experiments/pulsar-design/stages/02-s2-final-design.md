# S2 final design, step by step (from 26 Nov 2026)

Method: the user's 7 steps (output and loss; ceilings; memory vs physics; the screen per head; size and cost;
L6 switches; job 2 and L7-L9). One step at a time; the user answers after each. Nothing here is decided.
Standing rule (user, 26 Nov): the screen tables are made for every training (memory `standard-analysis-every-training`).

User's framing (26 Nov): "we need fast networks and slow and effort based networks, but each is good for some other
value. Should we pick a best from these or design a mathematical hybrid? Train some combinations of them, but first
design them, then compare, then use the best or the one we like." Both paths stay open until step 4.

## Step 1: output and loss (26 Nov)

Source: `deep/s2/targets/heads.py` (kinds, readers), `deep/s2/targets/groups.py:47` (sigma floors and units),
`deep/data/collection/episode_truth.py` (labels). Screen job 812102 trained the 53 heads below.

**Two kinds of head.**
- Amount (42 heads): mean mu and spread sigma, loss = Gaussian NLL
  `L = 0.5 log(2 pi sigma^2) + (y - mu)^2 / (2 sigma^2)`, with sigma >= floor_k.
- Yes/no (11 heads): probability p, loss = cross-entropy `L = -[y log p + (1 - y) log(1 - p)]`.
- Gain = L(model) - L(prior). Prior: the training mean and spread (amount), the base rate (yes/no).
  For a calibrated Gaussian, gain = log(sigma / sigma_prior): vx gain -2.93 (lru_wide) means sigma is about
  e^2.93 = 19 times smaller than the prior's. A yes/no head can gain at most the prior's entropy H(p).

| Group | Head | Unit | Kind | Floor | Read by |
|---|---|---|---|---|---|
| body motion | vx, vy, vz | m/s, body frame | amount | 0.01 | S3, S4 (vz: S4) |
| body motion | vx_com, vy_com | m/s, centre of mass | amount | 0.01 | S3, S4 |
| body motion | height | m, over the terrain (ray) | amount | 0.002 | S3, S4 |
| wheels | slip_FL..RR | m/s, rim speed minus ground speed | amount | 0.01 | S3 |
| wheels | slip_flag_FL..RR | yes/no: slipping and in contact | yes/no | - | S3 |
| wheels | contact_FL..RR | yes/no | yes/no | - | S4 |
| ground | grip | mu, ratio | amount | 0.005 | S3 |
| ground | rolling | c_r, ratio (0 to 0.34) | amount | 0.005 | S3 |
| ground | resistance | c_r + drag / (m g), ratio | amount | 0.005 | S3 |
| ground | sinkage | m | amount | 0.001 | S3, S4 |
| ground | stickiness | N (0 to 9) | amount | 0.05 | S4 |
| terrain | slope, side_slope | degrees | amount | 0.1 | S3, S4 |
| load | payload | kg | amount | 0.05 | S3, S4 |
| load | payload_z | m (-0.03 to 0.21) | amount | 0.005 | S4 |
| robot | motor | k_t x voltage, ratio | amount | 0.005 | S3 |
| robot | bus_sag | ratio (about 0.95 to 1.0) | amount | 0.001 | S3 |
| robot | battery_r | ohm (0.02 to 0.05) | amount | 0.0005 | S3 |
| robot | air_drag | C_d A, m^2 (0 to 0.25) | amount | 0.005 | S3 |
| timing | cmd_delay_ms, obs_delay_ms | ms | amount | 1.0 | S4 |
| timing | tick_s | s (14 to 26 ms period) | amount | 0.001 | S4 |
| effort | use_<leg>_<joint> (16) | abs(torque) / limit, ratio | amount | 0.005 | S3, S5 |
| events | push_recent | yes/no: a push started in the last 0.6 s | yes/no | - | S4, S5 |
| events | drop_recent | yes/no: crossed a drop edge in the last 1 s | yes/no | - | S4, S5 |
| events | saturated | yes/no: a motor at its limit | yes/no | - | S3, S5 |

Not trained in the screen, but defined:
- `fall_h05`, `fall_h10` (yes/no: a fall within 0.5 / 1 s; derived from the episode clock). S3's learned risk
  (form F-b) would need them.
- Auxiliary columns: grip_bound, motor_bound, grip_margin, torque_headroom (the "margins" of S2-3), mu_used per
  wheel, fall, leg_hit, event flags. Recorded, but not heads.

**Found while listing (facts):**
1. tick_s is not a near-constant target: its floor note says a 14-26 ms period. So the reading "near-constant
   target" in `02-s2-screen-analysis.md` is likely wrong. The same +0.75 in every arm points elsewhere (a mask, a
   scaler, or the label itself). To check in code.
2. Two heads are piled by design: payload (20 % of worlds at exactly 0 kg) and stickiness (0 unless soft ground).
   A single Gaussian cannot fit a spike plus a spread.
3. S3 needs fall risk and the margins, and neither is a head today.

**Open for the user (step 1):**
- Keep the 53 heads as they are, or change the output set: a two-part head for payload and stickiness; add
  fall_h05 / fall_h10; add grip_margin / torque_headroom.
- tick_s: a code check first (brief), before it is kept or dropped.

## Step 2: ceilings first (26 Nov)

User's answer to step 1: keep the 53 guesses for now; two-part head, fall risk and margins stay options.

**What job 812102 made, and what it did not.** It ran pack + check + the screen only
(`experiments/deep_refactor_2026-11-26/param_jobs/s2_full_job.sbatch:44-47`; run folders hold DONE.json, metrics,
calibration, checkpoint, val_score and val_heldout predictions). So:
- Prior: exists implicitly (gain 0 is the prior). The prior's own numbers per head (sigma_prior, base rate,
  share of positive ticks) were not saved.
- Floor: mlp5 (5 frames, 0.1 s) is in the screen.
- Ridge and kinematic baselines (C2): **not produced**.
- Controls K1 (oracle input), K2 (shuffled labels), K5 (offline ceiling): **not produced**. attn_full (whole-episode
  attention) is the only ceiling-like arm.

**attn_full is not a ceiling at this budget.** Its card says "the highest gain on every group". On 34 of 53 heads a
streaming arm beats it by more than 0.02 nats (val_fit subset, mean of 3 seeds, final update). Theory says it can;
the run says it does not: by the 19.2 table that points to training (same 23,220 updates for every arm), not to the
design. A true ceiling needs a longer run.

**Heads with no information seen.** Best arm within 0.07 nats of the prior, or worse:
| Head | mlp5 | best arm | attn_full | Why it may be hard (theory, not measured) |
|---|---|---|---|---|
| air_drag | -0.02 | -0.06 (tcn) | -0.03 | drag `0.5 rho CdA v^2` = 9.8 N at 8 m/s and CdA 0.25, against rolling `c_r m g` = 26 N; only its v^2 shape separates them |
| battery_r | +0.00 | +0.00 | +0.03 | voltage drop `I R` shows only at high current; range 0.02-0.05 ohm |
| push_recent | -0.00 | -0.01 | -0.01 | rare; ceiling is H(p) (p = 5 % gives 0.20 nats); jolt lasts a few ticks, label 0.6 s |
| drop_recent | -0.01 | -0.02 (tok) | -0.02 | rare; half of drops are 1-10 cm (log-uniform), close to bumps |
| tick_s | +0.75 | +0.75 | +0.75 | same in every arm: a head or label problem, not information |

"No information seen" is not yet "no information in the 60 numbers": only K1 (oracle input) and the baselines can
separate "not in the data" from "not learned". Brief: `design/handoff/brief_s2_ceilings.md`.

**Open for the user (step 2):**
- Run the brief (where and when is the user's call).
- Until it reports: carry the five heads as "unknown", or drop some now.

**Decided (user, 26 Nov):** step 1 keep the 53 guesses (D24); step 2 the five no-signal heads stay "unknown" until
the ceilings brief reports (D25).

## How each reference number is computed (design session, 26 Nov; added on the user's question)

All on the same split and scored ticks; fitted on train (or val_fit where a spread is fitted), scored on val_score
(and val_heldout), mean loss per tick, paired episode bootstrap for intervals. Gain = L(method) - L(prior).

**Prior.** Amount head: mu_0, sigma_0 = mean and std of y over train ticks;
`L_prior = mean[ 0.5 ln(2 pi sigma_0^2) + (y - mu_0)^2 / (2 sigma_0^2) ]`.
Yes/no head: p_0 = share of 1s on train; `L_prior = mean[ -(y ln p_0 + (1 - y) ln(1 - p_0)) ]` (= H(p_0) when the
shares match).

**Ridge (C2).** Inputs x = the H1 features (F1 raw 10 frames, F2 thinned 8, F3 averages: 1,200 numbers), standardised
on train. Train ticks at stride 4. `w = (X^T X + lambda I)^-1 X^T y`, lambda by val_fit. mu = w^T x;
sigma = RMS of the residual on val_fit (one per head). Yes/no: logistic regression with the same inputs.

**Kinematic (no training).** vx from wheels: `v = r mean(omega_w over wheels in contact)`, r = 0.086 m.
vx from legs: `v = max over legs of R dq_w + L1 cos(q_t) dq_t + L2 cos(q_t + q_c)(dq_t + dq_c)` (R 0.086, L1 0.25,
L2 0.221 m). slip = r omega_w - v. contact = wheel speed locked to v within a tolerance. sigma = RMS error on val_fit.

**Hand evidence stores (no network).**
- Grip floor: wheel torque `tau_w = k_d (omega* - omega)`, push `F_x = tau_w / r`, load `F_z = m g / 4`;
  `mu_lb(t) = max over ticks <= t of |F_x| / F_z`. Worked: tau_w 1.2 N m -> F_x 14 N; F_z 56 N -> mu_lb 0.25.
- Payload: knee torque `tau_k = k_p (q* - q) - k_d qdot` (PD law on the previous action), averaged only while
  standing still (commands ~0, speed < 0.3 m/s for 1.5 s); `m_hat = (tau_k - tau_empty) / s`, tau_empty and slope s
  fitted on train (Ajhithesh: about 0.4 N m per kg).

**K1, oracle input.** The same network, with the head's own truth (standardised) added as an input at every tick.
Best possible gain for an amount head is set by its floor: `log(sigma_floor / sigma_0)`; e.g. sigma_0 = 2 m/s,
floor 0.01 m/s -> -5.3 nats. If K1 stays far from this, the head, scaler, mask or loss is broken.

**K2, shuffled labels.** Labels moved to another training episode (episodes permuted), inputs unchanged; scored on
real validation labels. Expected gain about 0 or above. A gain below about -0.05 nats means the network can spot the
episode or the world from the inputs in a way that leaks into the score.

**K5, ceiling.** attn_full (whole episode visible) trained 3x longer (69,660 updates), 3 seeds.

**Share captured.** `share = (L_baseline - L_best) / (L_baseline - L_ceiling)`, with the best of ridge, kinematic
and hand store as the baseline. Worked (made-up numbers): baseline -0.10, best -2.93, ceiling -3.20 -> 2.83 / 3.10 = 91 %.

**tick_s, code reading (26 Nov, corrected the same day).** First reading (wrong): "the label is always 0.020 s".
Correct: `EpisodeActuator.configure()` sets `runtime.policy_dt = driver_period_s * (1 + loop_rate)`
(`deep/data/collection/actuators.py:155`) before `self._period_s = runtime.policy_dt` (`episode_runner.py:124-125`),
and the label is `"tick_s": self.period_s` (`episode_truth.py:311`). So tick_s is the episode's own tick period:
constant within an episode, 14-26 ms across episodes (loop_rate U[-0.30, 0.30], `deep/s0/parameters.py:229`), if
the 32k data were collected with this code. It is visible at every tick through `dt_hat = (q_t - q_(t-1)) / qdot`,
so it should be easy. The +0.75 in every arm is therefore NOT explained: a scaler, mask, floor, cleaning rule
(`deep/data/cleaning/rules.py:103` compares tick_s with the period) or the data version may be the cause.
DECIDED (user, 26 Nov, D27): keep tick_s; the implementer confirms in the pack what the label holds and, if it is
not the period actually used, records it.

## Step 3: memory against physics, per guess (26 Nov)

Screen numbers below are provisional (val_fit subset, last update; see step 2).

**Five time scales.** What a guess needs depends on how fast it changes and how often the 60 numbers say
something about it.

| Class | Guesses | How it shows in the 60 numbers | Best form (theory card, 25 Nov) |
|---|---|---|---|
| A fast state | vx, vy, vz, vx_com, vy_com, height, slip x4, slip flag x4, contact x4, use x16, saturated | every tick, changes within a stride (3 Hz -> 0.33 s) | short window: delay (3 ticks) + response, about 0.2-0.6 s |
| B slow state | slope, side_slope, sinkage, bus_sag | every tick, but the true value changes within an episode (ICC 0.81, 0.59, 0.55, 0.49; quality page 24 Nov) | an average that forgets: `T* = (sigma^2 dt / 4 r^2)^(1/3)` |
| C constant, steady evidence | rolling, resistance, air_drag, cmd_delay, obs_delay, payload_z | a little at most moving ticks (coasting, action changes) | a running mean over the episode, spread `sigma / sqrt(n)` |
| D constant, rare evidence | grip (slip), motor (saturation), payload (standstill), stickiness (lifting on soft ground), battery_r (high current) | only at events | gated sum `b / P`, never forget; spread `1 / sqrt(P)` |
| E recent event | push_recent (0.6 s), drop_recent (1 s) | a jolt of a few ticks | hold "it happened" for the label window |
| C (as recorded) | tick_s | the episode's own tick period, every tick via dt_hat = (q_t - q_(t-1)) / qdot | running mean; should be easy, yet +0.75 in every arm (unexplained) |

**What each network can keep** (theory cards; weight of one reading after 4, 8, 12 s; gated = can choose when to write).

| Arm | Keeps | 4 s | 8 s | 12 s | Gated write? |
|---|---|---|---|---|---|
| mlp5 | 5 frames (0.1 s) | 0 | 0 | 0 | no |
| h1 | 10 raw + 8 thinned frames (0.9 s), fades 1 and 3 s | 0.264 | 0.070 | 0.018 | no |
| tcn | convs 0.62 s, fades to 5 s | 0.449 | 0.202 | 0.091 | no |
| tok | exact rows 0.9 s, fades to 5 s | 0.449 | 0.202 | 0.091 | no (attention picks rows inside 0.9 s) |
| mtgru | GRU, keep 0.99 at start (2 s) | 0.134 | 0.018 | 0.002 | yes, learned |
| mtgru_spread | slow units up to 20 s | 0.819 | 0.670 | 0.549 | yes, but writes 0.001 per tick |
| lru, lru_wide | gated hold (a -> 1) | up to 1 | up to 1 | up to 1 | yes (wide: 2x faster writes) |
| tcn_store | 16 plain sums | 1 | 1 | 1 | yes, learned w per tick |
| attn_full | every past tick | 1 | 1 | 1 | content-chosen |

Worked numbers: one slip in a 3 s average weighs 1/150 (dilution). A 2 s GRU keeps 0.99^500 = 0.0066 of a reading
after 10 s. A 20 s unit that writes 0.001 per tick takes in only about 1 % of a 10-tick event.

**Class against arm, and what the screen says (provisional).**

| Class | Arms whose form can (card) | Screen, one guess (best "can" arm vs best "cannot" arm) |
|---|---|---|
| A fast | all | vx: lru_wide -2.93, tcn -2.78, mlp5 -2.17. All gain; longer windows add about 0.15-0.75 nats |
| B slow state | all with forgetting | slope: tcn_store -3.59, tcn -3.14, h1 -2.63. Long memory still helps (the gait's pitch makes gravity noisy, so a longer T* pays) |
| C steady constant | mtgru_spread, lru, lru_wide, tcn_store, attn_full | obs_delay: tcn_store -2.93, tcn -0.14 |
| D rare constant | lru, lru_wide, tcn_store, attn_full (mtgru partly) | grip: mtgru_spread -1.44, lru -1.37, tcn -0.66; motor small everywhere (best -0.55) |
| E recent event | tok, lru, tcn_store, attn_full (tcn partly) | push_recent: all about -0.01: no arm learns it yet |

What it suggests (a reading, not a choice): the five classes ask for four kinds of memory, so a hybrid would have
one branch per kind (short window; forgetting bank; gated sums; event hold). That is the user's "fast, slow and
effort" idea in maths terms; effort is class A. It is a candidate for step 6, next to "pick the best arm per group".

**Open for the user (step 3):**
- Accept the five classes and which guess goes where (or move some).
- tick_s: DECIDED keep (D27); label check in the pack by the implementer.

## Step 3b: the memory types (user's mapping from a side chat, 26 Nov), checked per guess

Mapping (user): sensory = F1 raw frames (0-0.2 s); working = F2 thinned frames / TCN window (0.2-1 s); episodic =
evidence store (writes only at events, keeps the moment all episode); semantic = F3 running averages and the store's
(mu, sigma) (facts about this world, `s <- a s + (1 - a) x`, `a = e^(-dt/T)`); procedural = the trained weights.

Arms by memory type: mlp5 = sensory only (0.1 s); h1, tcn, tok = sensory + working + fixed semantic fades;
mtgru, mtgru_spread = working + gated semantic (GRU gate); lru, lru_wide = gated hold (write at events, then hold);
tcn_store = all of the above + episodic stores; attn_full = recall of every past tick.

Best gain per memory family (screen, val_fit subset, mean of 3 seeds; provisional):

| Class | Guess | sensory | +working, fixed semantic | gated semantic (GRU) | gated hold (LRU) | episodic store | recall |
|---|---|---|---|---|---|---|---|
| A | vx | -2.17 | -2.78 | -2.83 | -2.93 | -2.78 | -2.79 |
| A | slip_FL | -1.71 | -2.12 | -1.95 | -2.20 | -2.08 | -2.16 |
| B | slope | -2.39 | -3.21 | -3.57 | -3.57 | -3.59 | -3.58 |
| C | rolling | -0.09 | -0.15 | **-1.06** | -0.93 | -1.04 | -0.85 |
| C | obs_delay | -0.09 | -0.14 | -1.10 | -2.46 | **-2.93** | -2.85 |
| C | cmd_delay | -0.07 | -0.12 | -0.37 | -0.66 | **-0.89** | -0.82 |
| D | grip | -0.39 | -0.73 | **-1.44** | -1.38 | -1.31 | -1.31 |
| D | motor | -0.01 | -0.14 | **-0.54** | -0.30 | -0.31 | -0.24 |
| D | payload | **-1.12** | -0.90 | +0.71 | -0.90 | +1.39 | -0.94 |
| D | stickiness | -0.06 | -0.25 | +87.9 | +1.16 | +93.9 | +50.9 |
| E | push_recent | -0.00 | -0.01 | -0.01 | -0.01 | -0.01 | -0.01 |

What holds:
- Fast guesses (A) gain from working memory (sensory -> working: vx -2.17 -> -2.78) and nothing more.
- Slope (B) gains from semantic memory (-3.21 -> -3.57).
- mlp5 (sensory only) is near 0 on every constant: confirmed.

What the screen does not support (corrections to the side-chat text):
1. "mtgru has no episodic memory (0.99^500 = 0.7 % after 10 s), so it lost heads." 0.99 is only its start value; the
   gate is learned. The GRU family is the best on grip (-1.44) and motor (-0.54), the two event constants. Its gate
   learned to act like an episodic write. It is weak only on the delays (obs_delay -1.10 vs -2.93).
2. "tcn_store has all five and won." It wins slope and the delays, ties on grip and rolling, and is the worst on the
   piled guesses (payload +1.39, stickiness +93.9). It is not a clean winner.
3. "Payload is a semantic fact seen every step." The best payload network is sensory-only mlp5 (-1.12): payload acts
   like a sensory fact (one frame of knee torque says it), and long memory makes it overconfident (piled target).
   This also conflicts with our step 3 class D for payload.

New, from the mapping: the **delays behave as episodic facts**. Their evidence comes at action steps (an event),
so gated writes win (store -2.93, LRU -2.46) over a smooth gated average (GRU -1.10). That suggests moving cmd_delay
and obs_delay from class C to class D.

Limits of the mapping (side chat, kept): the store accumulates but cannot recall like attention; the weights
(procedural) do not learn on the robot; semantic memory must clear itself on new ground. Added: the episodic store
never forgets, so a grip patch that changes mid-run (worlds standard: patches 2-26 m) would leave it holding the old
grip. Test L7.6 (mid-run world change) checks exactly this.

Open for the user (step 3b):
- Move payload (to C, or "sensory") and the delays (to D) between classes, or keep step 3 as written.

**User (26 Nov): "need to do about this" (the never-forgetting store).** Four ways to let an episodic memory clear
itself when the ground changes (drafts, for the step 6 switch list; nothing decided):
| Way | Rule | Worked number | Cost |
|---|---|---|---|
| F1 slow leak in time | `P <- lam P + w`, `b <- lam b + w z`, `lam = e^(-dt/T_keep)` | T_keep 30 s: an old slip keeps e^(-10/30) = 72 % after 10 s | one number per store |
| F2 leak by distance | `lam = e^(-v dt / L_keep)`: forget per metre, since patches are 2-26 m long | L_keep 10 m at 6 m/s: one tick keeps e^(-0.12/10) = 98.8 %; 10 m later 37 % | needs speed (vx guess) |
| F3 reset on surprise | if new evidence z is far from the store, `abs(z - b/P) > k / sqrt(P)`, shrink P (P <- P / 4) | k = 3: a 3-sigma surprise clears most of the old weight | a test per event |
| F4 two stores | a never-forget store and a fast one (T 2 s); the head reads both, or the gap between them | gap = sudden-change signal | 2x the stores |
Test for any of them: L7.6 (a grip patch change mid-run): the guess must move to the new value within a set time.
**Decided (user, 26 Nov, D28):** step 3 classes kept as written; forgetting F1-F4 go to step 6.

**User (26 Nov): agreed on the forgetting options, "but we need to test or during training".** Both routes, recorded:
- Train: the worlds already draw grip patches (mu changes by 0-50 % between patches 2-26 m long), so every run was
  trained on mid-run grip changes. F1-F4 enter as step 6 switches, trained on the same worlds.
- Test: L7.6 (a patch change mid-run, the guess must move to the new value within a set time) plus a new slice in
  the step 4 brief: score grip and motor by time since the last change of the true value.
- A hint in the screen (provisional, not a proof): the never-forgetting store gets grip -1.31; the GRUs, which can
  forget, get -1.44. If the patch slice shows the store stuck after a change, that is the reason.

## Step 4: the screen per guess group, theory against outcome (26 Nov, provisional)

The full step 4 (val_score per head with the paired episode bootstrap, the 2-SE rule on all 3 seeds, slices by time
since start, before/after the first event, near a fall, held-out driver, time since a grip change) needs the 30 runs'
val_pred files on param_iuac; that is a job. Brief: `design/handoff/brief_s2_screen_slices.md`.

What can be read now, from the final val_fit gains:

**Share of the gap closed.** Per guess, from the 0.1 s floor (mlp5) to the best arm:
`share = (g_mlp5 - g_arm) / (g_mlp5 - g_best)`, averaged over the group's guesses with a gap above 0.02 nats.
Reading rule (provisional, the user may change it): share >= 0.7 "does", 0.3-0.7 "partly", < 0.3 "does not".
Groups as in the theory cards: fast = class A + B states (21 guesses), constants = grip, motor, rolling, resistance,
both delays, payload_z (7; piled and no-signal guesses out), effort = use x16 + saturated + bus_sag.

| Arm | fast: card / share / reading | constants: card / share / reading |
|---|---|---|
| mlp5 | can / floor | cannot / floor (0 by definition) |
| h1 | can / 0.34 / partly | partly / -0.02 / does not |
| tcn | can / 0.84 / does | partly / 0.10 / does not |
| tok | can / 0.81 / does | partly / -0.20 / does not |
| mtgru | can / 0.53 / partly | partly / 0.52 / partly |
| mtgru_spread | can / 0.55 / partly | can / 0.64 / partly |
| lru | can / 0.86 / does | can / 0.78 / does |
| lru_wide | can / 0.90 / does | can / 0.69 / partly (edge) |
| tcn_store | can / 0.83 / does | can / 0.76 / does |
| attn_full | can / 0.84 / does | can / 0.82 / does |

Effort: every arm is within about 0.15 nats of the best on the 16 effort guesses, so the share is noise there (it
ranges from -0.25 to 0.85); not read. Events (push, drop): every card says "can", every arm gains about 0.01:
"can / does not" for all, which by 19.2 points to training, data or scoring (rare labels, H(p) ceiling); the
by-event scoring the user agreed is the check. Piled guesses (payload, stickiness): long-memory arms are worse than
the prior; a head/scoring problem (two-part head, step 6).

Readings by the 19.2 table (facts, no choice):
- can / does on both groups: lru, tcn_store, attn_full.
- can / partly: the GRUs on fast guesses (0.53-0.55; also the slowest to train, 15-34 updates/s) and lru_wide on
  constants (0.69): look at training first.
- partly / does not on constants: h1, tcn, tok: their cards said "partly"; the outcome is "does not". Confirms that
  ungated fades do not hold rare evidence.
- partly / partly: mtgru on constants, better than its card's 2-4 s reach (its gate learned longer keeps, step 3b).

**Open for the user (step 4):** run the slices brief; whether to read the shortlist (can/does on both) now or only
after the slices.

## Step 2 results, computed here on local data (26 Nov, evening)

How: Codex (bili, workspace-write) wrote 6 analysis scripts in `experiments/s2_reference_2026-11-26/` (brief
`codex_brief.md`, README); Claude reviewed and ran them on the laptop over all 16 raw folders. The split was rebuilt
here: hash f3282695... equal to job 812102; scored rows equal to the screen (val_score 2,102 episodes / 969,563 rows;
val_heldout 3,755 / 1,752,465; train 16,738 after 81 blow-up drops). Scores on val_score; network numbers are still
the screen's val_fit gains (provisional, so network vs baseline differences under ~0.1 nats are not read).

**1. Ridge on the H1 inputs: the networks are far above it on every guess.**
| Guess | ridge | best network | Guess | ridge | best network |
|---|---|---|---|---|---|
| vx | -1.09 | -2.93 lru_wide | grip | -0.13 | -1.44 mtgru_spread |
| slip_FL | -0.48 | -2.20 lru_wide | motor | -0.02 | -0.55 mtgru_spread |
| height | -0.78 | -2.34 tcn | rolling | -0.01 | -1.06 mtgru |
| slope | -0.65 | -3.59 tcn_store | obs_delay | -0.02 | -2.93 tcn_store |
| side_slope | -0.26 | -3.45 tcn_store | cmd_delay | -0.05 | -0.89 tcn_store |
| use_FL_thigh | -0.32 | -1.65 tcn_store | payload | -0.32 | -1.12 mlp5 |
| contact_FL | -0.18 | -0.27 attn_full | saturated | -0.46 | -0.56 tcn_store |
| push_recent | -0.008 | -0.008 tcn_store | tick_s | **-0.22** | +0.75 (all arms) |
So a linear read of the same 1,200 inputs gets almost nothing on the constants: the memory and the non-linearity do
the work. Source: `out/ridge_baseline.csv` (stride-4 train fit, lambda by val_fit).

**2. Kinematic formulas.** Wheel odometry (wheel-lock rule) vx -0.56, vx_com -0.59 (networks -2.9 to -3.0). The leg
formula (+0.02) and the formula slips (+0.03 to +0.49, worse than the prior) did not work as built (angle
convention or contact rule): a construction problem, not a data fact. `out/kinematic_baselines.csv`.

**3. Hand stores.** The grip floor scored +4.14 (its spread blew up, sigma 9.7: the unclipped PD torque request makes
F_x / F_z huge): construction problem. The standstill payload store could not be scored: **there is no 1.5 s
standstill window in val_score at all** (commands ~0 and wheels < 0.3 m/s). `out/hand_stores.csv`.

**4. tick_s, settled.** 97.9 % of ticks are exactly 0.020 s; spread 0.47 ms; the head floor is 1 ms. A network's
sigma cannot go below 1 ms, the trainer's prior keeps 0.47 ms: ln(1 / 0.47) = +0.755 nats, the screen's +0.75 in
every arm. With the same floor on both, ridge gains -0.22: the information is there; the floor blocks it.
`out/label_stats.csv`, `out/priors.csv`.

**5. Yes/no ceilings H(p) (train positive share):** push_recent 0.31 % -> 0.021 nats; drop_recent 0.91 % -> 0.052;
fall_h05 2.1 % -> 0.10; fall_h10 4.3 % -> 0.18; slip flags ~12 % -> 0.37; contacts ~50 % -> 0.69; saturated 43 % ->
0.68. Share of H(p) the best network takes: push 0.008 / 0.021 = 38 %, drop 35 %, slip flags 38 %, contacts 39 %,
saturated 82 %. So push and drop are not "no signal": their ceiling is tiny.

**6. Two data facts that change the reading of every constant** (`out/label_stats.csv`, `out/time_scales.csv`):
- Share of train ticks at the nominal value: payload 90 % (0 kg), payload_z 90 %, air_drag 88 %, battery_r 88 %,
  stickiness 87 %, slope 79 %, side_slope 79 %, grip 78 % (0.8), motor 77 % (1.0), rolling 77 %, obs_delay 50 %.
  The worlds standard planned 20 % nominal. Every constant is a piled target in this data.
- Within-episode change (1 - ICC): payload, motor, both delays, rolling, stickiness, air_drag, battery_r, payload_z,
  tick_s 0 (episode constants); grip 0.005 (patches barely change it); slope 0.15, side_slope 0.40, sinkage 0.49,
  bus_sag 0.54 (class B confirmed). Grip changes mid-run are rare in this data, so the forgetting slice will have
  few cases.

Open for the user (step 2 results):
- tick_s: the floor (1 ms) is above the label's spread (0.47 ms): lower the floor, or keep the head as is.
- The 78-90 % nominal share and the missing standstill windows are data-design facts (worlds sampler, command draw):
  whether to act on them now or at the next collection.

## Step 4 results: full scoring with slices (26 Nov, night; 26 of 30 runs, 4 seed-0 runs still running)

Source: `experiments/s2_reference_2026-11-26/out/step4/` (re-predicted from the 30 checkpoints with the trainer's
own path; every run checked against its calibration.json: max diff 1e-15 .. 4e-4, the largest on stickiness).
Seeds 1-2: implementer job 812665 on rpgpu015 (GPU), 27 min. Seed 0: laptop CPU. Summary tables:
`out/step4/summary_*.csv` (script `step4_summary.py`). Gains in nats per tick, val_score 2,102 episodes unless said.

**1. On all of val_score the piled guesses do not blow up.** payload -2.3 to -2.5 in every memory arm (mlp5 -0.90),
stickiness -0.2 to -0.4. The +88 / +94 of the screen came from the 64-episode val_fit subset. Correction to step 1
and D3b: "long memory breaks piled targets" is not supported on the full set.

**2. The held-out driver (3,755 episodes, a driver no network saw): constants do not transfer.**
| Guess | best on val_score | on held-out driver (same arms) |
|---|---|---|
| vx | -2.73 lru_wide | -2.36 .. -2.81 (holds) |
| slope | -3.16 tcn_store | -1.21 .. -2.78 (mostly holds) |
| grip | -0.89 tcn_store / lru_wide | +0.08 .. +9.15 (every arm worse than the prior) |
| motor | -0.33 mtgru_spread | +0.02 .. +0.12 (worse than the prior) |
| obs_delay | -2.59 tcn_store | -0.04 (fixed fades) .. +4.67 (attn_full) |
| payload | -2.47 lru_wide | -1.86 (h1) .. +4.00 (mtgru) |
So the constants were learned partly from driver-specific cues. The fast states carry over.

**3. Grip after it changes mid-run (the forgetting check the user asked for): every arm fails.** After a true grip
change: fixed-fade arms +0.7 .. +1.8, memory arms +3.7 .. +18.4 (mtgru 3-6 s after a change +18.4, tcn_store +13.4);
never changed: -0.24 .. -0.94. The memory that holds evidence also holds the old grip.

**4. Past 12 s: NOT measured (corrected 26 Nov, 21:30).** Every episode in the data is about 12 s (600 ticks x 0.020 s;
sample of 320 episodes: 11.9-12.2 s). The "> 12 s" slice holds 7 episodes and 19 ticks (val_score), so the values
quoted first (lru_wide +2.13, attn_full +3.12) are noise. Long-run behaviour is untested; L7.5 (60 s runs) is the check.

**4b. 3-seed wins (all 30 runs; beats h1 by > 2 SE on every seed; `out/step4/wins.csv`).** Guesses won on val_score:
tcn_store 45, tcn 41, tok 39, lru_wide 36, lru 32, attn_full 31, mtgru 26, mtgru_spread 23, mlp5 3. On val_heldout:
tok 30, tcn 27, tcn_store 21, mlp5 20, lru_wide 15, lru 7, attn_full 6, mtgru 5, mtgru_spread 3.

**5. Theory-card time claims.** Grip 6-12 s after the start: memory arms -0.76 .. -0.92, fixed fades -0.33 .. -0.42;
beyond 12 s the fixed fades fall to -0.15 .. -0.20 while memory arms keep -0.61 .. -0.82: as the cards predicted.
Before the first slip grip is at or worse than the prior in every arm (+0.16 .. -0.10): no evidence yet, as expected.

**6. Events by event (1 % false alarms).** push_recent detection val_score 77-84 %, held-out 56-72 %, median delay
0-0.09 s, PR-AUC 0.56-0.60 (mlp5 0.30); drop_recent detection 26-63 %, PR-AUC 0.03-0.16. Push is learned; drop
weakly.

**7. tick_s** +0.23 (val_score) and +0.46 (held-out) in every arm: the floor effect of step 2.

## Research: unseen driver, forgetting, long runs (26 Nov, night)

Sources: `experiments/s2_generalisation_research_2026-11-26/` (prompt.md; codex_research.md = Codex with web search,
23 KB; agy could not run: snap-confine lacks cap_dac_override in this session's shells). Claude's own answer was
given first in chat; Codex agrees on every problem. 10 arXiv IDs checked against the arXiv API: all match
(1505.07818 DANN, 1907.02893 IRM, 1911.08731 group DRO, 2107.04034 RMA, 2003.03523 RLS variable-direction
forgetting, 1809.03557 Keep Rollin', 2108.12409 ALiBi, 2303.06349 LRU, 0710.3742 BOCPD, 2010.11251 teacher-student
locomotion). Nothing decided; these are candidates for steps 6-7.

| Problem | Idea (ranked) | Maths / rule | Source |
|---|---|---|---|
| Unseen driver | 1 matched worlds + excitation: every world driven by several drivers; add exciting / random drivers (slips, saturation, action steps, standstill) | a parameter is learnable only if the inputs excite it (persistent excitation); world independent of driver | Swevers et al. 1997 (DOI 10.1109/70.631234) |
| Unseen driver | 2 physics residuals as inputs (PD torque, slip r w - v, knee torque, Jacobian forces) that gate the evidence | mean the same for any driver | 1809.03557 |
| Unseen driver | 3 train on the S4 policy's own rollouts (teacher-student, DAgger), mixed with old drivers | RMA phase 2 / DAgger aggregation | 2107.04034, 2010.11251 |
| Unseen driver | 4 hide the driver: domain-adversarial (gradient reversal), IRM, group DRO over drivers | `L_NLL - lambda L_judge(driver)`; worst-driver loss | 1505.07818, 1907.02893, 1911.08731 |
| Forgetting | 1 discount the evidence + train on mid-run switches | `P <- lam P + w`, `b <- lam b + w z` (fading memory RLS) | 2003.03523 |
| Forgetting | 2 surprise reset (CUSUM / Bayesian online change-point) | shrink P when `abs(z - b/P) > k / sqrt(P)` | Page 1954; 0710.3742 |
| Forgetting | 3 fast + slow modes weighted by likelihood (IMM) | two estimates, weights by predictive likelihood | Blom and Bar-Shalom 1988 |
| Long runs | 1 bounded state: gates abs(a) < 1, leaked sums, no growing inputs | contractive recurrence -> bounded state | 2303.06349 |
| Long runs | 2 train with carried state, burn-in, random lengths 12-60 s; test state norm and calibration over the run | R2D2-style burn-in | Kapturowski et al. 2019 |
| Long runs | 3 fixed window + relative time instead of absolute age (our log-age input, blocks.py:197) | ALiBi relative bias | 2108.12409 |

Fine-tune vs joint: the usual recipe is teacher (true values) -> student S2 on the policy's own rollouts, then a short
fine-tune; end-to-end joint training is used less (less stable, harder to test S2 alone). The user's plan
("a small S3/S4 driver, then fine-tune S2 later, or fine-tune the whole pipeline") fits this; for later.

## User ideas on the research (26 Nov, night; discussion, nothing decided)

1. **Random moves in the driver, or an adversary that minimises the mutual information between the drivers and the
   collected data.** Reading: the information to remove is between the driver D and the world W (and the labels),
   not the frames (the frames always show the driver's own actions). Three tools: (a) matched worlds give
   I(D; W) = 0 exactly by sampling, for free; (b) random moves: a_t = pi_d(o_t) + eps_t with eps an
   Ornstein-Uhlenbeck noise, and switching drivers mid-episode, so driver identity carries less and the events
   (slips, saturation, action steps) the constants need become common; (c) an adversary on S2's features
   (DANN) pushes I(D; Z) -> 0 where Z is S2's representation; an adversarial *driver* that seeks S2's worst worlds
   is active data collection (risk: unrealistic motions, falls).
2. **Mixture / multiple models / a memory section per parameter / a small network per parameter.** Candidates:
   (a) one store per constant, (b_k, P_k) with its own learned write gate w_k(t) and forgetting lam_k (tie
   tcn_store's 16 stores to named heads); (b) a multiple-model filter per constant: M hypotheses with weights
   `pi_m <- p(z | m) sum_j T_jm pi_j`, switch probability T as the forgetting; a 2-mode mixture also fits a piled
   target (spike + spread); (c) a small expert per time class (A-E) with the shared trunk, a mixture of experts.
3. **"12 s is long enough; the ground changes after that anyway."** At 6 m/s, 12 s is 72 m, and patches are
   2-26 m, so ground evidence older than ~12 s is usually stale: a horizon fits ground values (grip, rolling,
   sinkage, slope), best measured in metres. Robot values (payload, motor, delays) do not change with the ground and
   should be kept for the whole run. Separate issue: the network must still run stably past 12 s (bounded state,
   capped or relative age), whatever its memory horizon.
4. **User: "or we can train on larger random lengths, 60 s".** Two ways: (a) collect new episodes of random length
   12-60 s (a collection change; time and disk x up to 5); (b) stitch existing 12 s episodes into 24-60 s sequences
   with the state carried across the seam. (b) needs no new data and the seam is a true world change, so it also
   trains forgetting (problem 2); the jump at the seam is less natural than a patch change. Training cost: memory
   and time grow with length for recurrent backprop; truncated backprop with carried state (chunks of 12 s) keeps it
   flat. Test: L7.5 (60 s runs) and the state-norm check.

## DECIDED (user, 26 Nov, D29): stitch the 12 s episodes into 24-60 s sequences, for now. What changes in steps 1-4

**Step 1 (outputs and loss).** The 53 guesses stay (D24). Every label stays per tick; at a seam all world values
jump to the next episode's values. The age input changes meaning: "time since the sequence start" grows to 60 s
(out of the 12 s range of the screen); a capped or relative age is the natural pair (research table, long runs 3).
New derived label for scoring only: time since the last seam.

**Step 2 (ceilings, baselines).** Priors per tick are unchanged (same ticks, reordered). Tick-wise baselines
(ridge, wheel odometry) are unchanged. What changes: the hand stores and any memory baseline must forget at the
seam; K5 (the ceiling) must be trained on stitched sequences to be a ceiling for them. The D26 rule stands.

**Step 3 (time classes).** With stitching, every constant changes at the seams, including robot values (payload,
motor, delays) that on the real robot stay for the whole run. Trade-off, stated: the network learns to forget
everything at some rate, which fixes the grip-change failure (step 4) but can make it drop robot values too early.
Ways to soften it (open): stitch so that robot values carry over across a seam for part of the sequences
(re-collection, later), or score robot values only within one episode.

**Step 4 (scoring).** The screen was trained on 12 s episodes; its results describe that training. With stitched
training the comparison is redone (a new screen of the shortlist), and scoring adds: slices by time since the seam
(0-1, 1-3, 3-6, > 6 s), long-run slices 12-24, 24-48, 48-60 s, and the state-norm check over the run. The 12 s
screen's numbers stay as the baseline to beat.
**DECIDED (user, 26 Nov, D30):** robot values (payload, payload_z, motor, battery_r, bus_sag, both delays, tick_s)
are scored only inside one episode of a stitched sequence; ground values are scored everywhere, seams included.
**"Stitched sampler" (user asked):** no new worlds are sampled. The trainer's episode sampler
(`deep/training/sampler.py`, EpisodeSampler) only chooses which collected train episodes go into each batch and in
what order. The stitched version chooses 2-5 of those same episodes and joins them end to end into one sequence.

## Step 5: size and cost (26 Nov, night)

Sources: DONE.json / runs.csv (job 812102); metrics.jsonl (learning curves, val_fit subset); one-tick latency measured
here (`experiments/s2_reference_2026-11-26/step5_latency.py`, seed-0 checkpoints, streaming reset(1) + step(),
600 ticks of random frames, batch 1, one thread, Intel i5-1135G7; `out/step5_latency.csv`).

| Arm | weights | train updates/s (A100) | train time (23,220 updates) | GPU MB | one tick, laptop 1 thread: median / p99 ms | learning curve (val_fit subset) |
|---|---|---|---|---|---|---|
| mlp5 | 122,463 | 213 | 2 min | 4,945 | 0.16 / 0.18 | flat at the end |
| h1 | 357,215 | 90 | 4 min | 4,988 | 0.28 / 0.32 | flat |
| tcn | 398,659 | 84 | 5 min | 5,004 | 1.05 / 1.92 | flat |
| tok | 406,383 | 14 | 28 min | 6,805 | 1.12 / 1.62 | slightly worse in the last quarter |
| mtgru | 400,735 | 15 | 19 min | 5,082 | 0.36 / 0.48 | best at 11-14k, then worse on the subset |
| mtgru_spread | 400,735 | 28 | 14 min | 5,082 | 0.36 / 0.41 | best at 10-12k, then worse on the subset |
| lru | 398,813 | 43 | 9 min | 5,382 | 0.89 / 1.23 | **still improving** (-0.05 in the last quarter) |
| lru_wide | 398,813 | 41 | 11 min | 5,382 | 0.89 / 1.10 | flat |
| tcn_store | 400,224 | 82 | 5 min | 5,016 | 1.08 / 1.43 | best at 14-16k, then worse on the subset |
| attn_full | 438,623 | 42 | 8 min | 5,037 | 0.61 / 0.82 (0.74 at 12 s, grows with the run) | worse in the last quarter |

Readings (facts):
- Every arm is about 0.4 M weights (mlp5 0.12 M), well inside the ~1 M actor budget (G8) even with the actor.
- One tick costs 0.2-1.1 ms on one laptop thread. The Pi 4 (Cortex-A72) is slower per thread; with an ASSUMED
  4-8x factor, 0.6-9 ms per tick, inside the 20 ms tick but next to the S4 actor. A real Pi measurement (G13) is
  the check. attn_full's cost grows with the run length (its cache), so it stays an offline reference.
- Training is cheap: 2-28 min per arm on one A100. A 3x longer budget costs at most ~1.5 h per arm.
- The "worse late in training" curves are on the 64-episode val_fit subset that carries the piled blow-ups; on full
  val_score those arms are fine (step 4). So read them as subset noise until a full-set curve exists; lru is the one
  arm still improving at the end.
**Decided (user, 26 Nov, D31):** keep every candidate on cost; next training 3x the updates; real Pi check later.

## Step 6: the switch list (26 Nov, night; draft, nothing decided)

Rules already decided: stitched 24-60 s sequences (D29), robot values scored inside one episode (D30), 3x updates
= 69,660 (D31), the standard tables + prior + baselines + K2 after every training (D26). Each switch is one change
against its base, 3 seeds, scored with the step 4 scorer (val_score, held-out driver, slices, seams).

**Base networks (the user picks).** Evidence from step 4 (3-seed wins vs h1): val_score tcn_store 45, tcn 41, tok
39, lru_wide 36; held-out driver tok 30, tcn 27, tcn_store 21. Candidates: tcn_store (best on val_score, cheap),
tcn or tok (best on the unseen driver), lru_wide (strong on both). Cost with stitching and 3x updates (estimate:
sequences ~3.5x longer on average): tcn_store ~50 min, tcn ~50 min, lru_wide ~2 h, tok ~5 h per run on one A100.

**Switches (one per run, model side; no new data needed):**
| ID | Switch | Maths / rule | Problem it targets |
|---|---|---|---|
| W1 | forgetting F1: time leak on stores (ground values only) | `P <- lam P + w`, `lam = e^(-dt / T_keep)`, T_keep 12 s | grip changes |
| W2 | forgetting F3: reset on surprise | shrink P when `abs(z - b/P) > 3 / sqrt(P)` | grip changes |
| W3 | forgetting F4: fast + slow stores per constant | two stores, T 2 s and none; head reads both | grip changes |
| W4 | one store per named constant (instead of 16 free stores) | store k feeds head k only | constants, clarity |
| W5 | age input capped at 12 s, or none | `log(1 + min(t, 12))` | long runs |
| W6 | physics inputs: fixed leg-FK speed, slip `r w - v`, step probe d_fr | step 2 baselines, fixed | unseen driver |
| W7 | driver adversary (gradient reversal) | `L_NLL - lambda L_judge(driver)`, lambda 0.1 | unseen driver |
| W8 | tick_s floor 1 ms -> 0.1 ms | floor below the label spread 0.47 ms | tick_s |
| W9 | dropout 0.1, locked across time | same mask for a whole sequence | over-fitting |

**Data switches (need a new collection, later):** matched worlds (each world, several drivers); exciting drivers and
OU action noise; mid-run patch changes more often; robot values carried across some seams.

**Run count.** One base, 9 switches + the base, 3 seeds = 30 runs (at ~50 min each on 2 A100s: ~13 h, or less with
several runs per GPU as in the screen). Two bases: 60 runs.

**Open for the user (step 6):** which base network(s) carry the switches; which switches go in the first round.

**Step 6 discussion (user, 26 Nov night): "tcn_store + lru or something else? why not all in parallel? why not
collect more data on the same GPU node in parallel with training?"**
- Bases: tcn_store + tcn = the same trunk with and without stores (a clean test of whether stores generalise);
  tcn_store + lru = two different memory mechanisms that both keep evidence (explicit sums vs gated recurrence; lru
  was still improving, but won only 7 guesses on the held-out driver). A third option: all three.
- Parallel: "one switch per run" is about the comparison, not the order; all runs can run at once. The screen ran
  2 runs per A100 at ~5-7 GB each; an 80 GB A100 holds many more, limited by GPU compute (packing slows each run) and
  the CPU data loaders.
- Node (scontrol, rpgpu009): 48 CPUs, ~176 GB free RAM, 2 GPUs (job 812665 had all 48 CPUs). Collection is CPU
  MuJoCo; E13 gave ~0.7 episodes per core-minute (800 episodes, 70 min, 4 CPUs on Kaggle; to confirm on param). With
  ~32 cores left after the training loaders: ~23 episodes/min, ~10k episodes in ~7 h, inside a 6-13 h training
  round. New data can only feed the NEXT round (a run trains on a fixed set). It needs the collector changes first
  (matched worlds, exciting drivers, OU action noise, more patch changes): pipeline code for the implementer.

**DECIDED (user, 26 Nov, D32):** round 2 = three bases (tcn_store, tcn, lru) x switches W1-W9, 3 seeds, all in
parallel in one node job; new data collected on the spare CPUs in the same job for round 3.

**Which switch applies to which base (proposed mapping, the user may correct):** W1-W4 act on evidence stores, which
only tcn_store has. For lru, W1 becomes a forgetting floor on the gate (`a_t <= e^(-dt / 12 s)` for ground units);
W2-W4 have no natural form there. For tcn (fixed fades, already forgetting), W1-W4 do not apply.
| Base | Configs | Count |
|---|---|---|
| tcn_store | base, W1, W2, W3, W4, W5, W6, W7, W8, W9 | 10 |
| tcn | base, W5, W6, W7, W8, W9 | 6 |
| lru | base, W1 (gate floor), W5, W6, W7, W8, W9 | 7 |
23 configs x 3 seeds = 69 runs.

## Step 7: job 2 (the final S2) and the tests L7, L8, L9 (26 Nov, night; draft, nothing decided)

**Order.** Round 2 (D32, switches) -> round 3 (the best switches on the new data: matched worlds, exciting drivers,
OU noise, more patch changes) -> job 2 (final) -> L7 / L8 -> handed to S3 and S4 -> L9 with S4 -> later, fine-tune on
S4's own rollouts. Until job 2 ends, round 2's best checkpoint serves S3/S4 work as an interim S2 (same 53-guess
output contract, D24).

**Job 2, the final training.**
| Item | Draft | Why |
|---|---|---|
| Design | the base + switches that win by the 2-SE rule in rounds 2-3, on val_score AND the held-out driver | the unseen driver is the real test |
| Data | all train episodes of the 32k set + round 3 data; stitched 24-60 s (D29) | more drivers, matched worlds |
| Budget | until the full val_fit curve is flat (no gain over 10 % of updates), cap 5x the screen (116,100 updates) | training is cheap (D5); lru was still improving |
| Seeds | 3; either keep the best on val_score, or an ensemble of 3 (mean of mu; sigma from the mixture) | an ensemble gives a more honest sigma off the training drivers, at 3x the robot cost |
| Calibration | c_k per guess on val_fit, then a split-conformal k on val_score for S3's lower bound | S3 plans with mu - k sigma |
| Controls | K1 and K5 once (D26: the architecture changed), prior + baselines + K2 as always | ceilings for the final design |
| Test split | opened once, at the very end, for the report only | no choice may use it |
| Export | TorchScript, streaming = batch within 1e-5, determinism, then L8 | what the robot runs |

**L7, robustness of S2 alone (pass rules are drafts for the user).**
| Test | What | Draft pass rule |
|---|---|---|
| L7.1 | held-out driver and held-out gait family | gain per group >= 70 % of its val_score gain; no guess worse than the prior |
| L7.2 | ladders per axis (grip, payload, delay, slope, push, sensor error), nominal to edge | no cliff; 1-sigma coverage stays 63-73 % |
| L7.3 | beyond the training range (mu 0.03, delay 80 ms, payload 25 kg) | sigma grows; no confident wrong guess (|z| > 4 under 1 %) |
| L7.4 | inference stress: 10 % frame drops, 40 ms delay jitter, +-30 % loop rate | gain drop under 20 % |
| L7.5 | 60 s runs | state norm flat (growth < 10 % from 12 to 60 s); gains at 48-60 s within 10 % of 6-12 s |
| L7.6 | grip patch change mid-run | the guess reaches the new value within 2 s (settle time), coverage back to 63-73 % |
| L7.7 | bad input (one NaN frame, spikes) | outputs finite; back to normal within 1 s |

**L8, on the robot's terms.** L8.1 export parity (max |diff| < 1e-4); L8.2 latency of S2 + S4 together on Pi-class
hardware (G13; worst case well under 20 ms); L8.3 determinism; L8.4 our frame equals the evaluator's frame (stage 1
check 1a).

**L9, does S2 help the policy (needs S4).** The same S4 trained three ways: with the true hidden values, with S2's
belief (mu, sigma), with no belief. Measured on falls and leg hits first (zero-falls rule), then speed. S2 is kept
only if "with belief" beats "no belief"; the gap to "true values" is what S2 still costs.

**After L9 (later):** fine-tune S2 on S4's own rollouts (teacher-student / DAgger), re-run L7.1 and L9.

**Open for the user (step 7):** the pass thresholds above; best seed or an ensemble; whether job 2 waits for round 3
data or runs on the 32k set first.
**DECIDED (user, 26 Nov, D33):** pass rules accepted as drafted; ensemble of 3 seeds; job 2 waits for round 3 data.

## Round 3: gaps carried from S3 (user, 28 Nov: "remember them for round 3 for S2")
From the S3 review page R6 ("Inputs, and what S2 still lacks"). The user asked to keep all five for round 3. What
each needs is a draft; sizes and labels are open until round 3 is designed.
| Gap | What is missing | Draft for round 3 |
|---|---|---|
| G1 | delay guesses (cmd_delay_ms, obs_delay_ms) are read by S4 only | mark them read_by S3 too (no new training; heads.py metadata) |
| G2 | no step / roughness / terrain-class guess | new heads from the terrain truth: step height met recently, roughness (rms height), terrain class as yes/no flags |
| G3 | no "ground changed" / surprise signal | next-frame head back (H5) for the surprise residual, and W2 with the fixed test (D34) |
| G4 | grip margin and torque headroom exist only as labels | make them heads with mu, sigma |
| G5 | grip, motor, delay weak on the unseen driver | round 2's results (W8 driver adversary, W1/W3 forgetting) choose the fix; round 3 data adds matched worlds and the exciting segments |

### Round 3 gaps: class, network, and how to make them pass (user, 28 Nov; draft, not decided)
User: how do we decide which class and network the new heads belong to, and how do we make sure they do well in
round 3, since S2 is to be final after round 3?
- Class (D28 rule, measured not guessed): from the round 3 labels, the autocorrelation time T_auto of each truth and
  its event rate. Draft: grip_margin, torque_headroom -> A (change within one stride); roughness, terrain class -> B
  (change at patch edges); step met recently, ground changed -> E (events); delays stay C.
- Network: no new network. The heads ride on round 2's winning base + switches; the class only says which part feeds
  them (raw recent frames for A, the fades / stores for B-D, event windows for E).
- Before round 3 trains (cheap checks on data we have): (1) do the labels exist per tick; (2) K1 oracle and the K5
  attn_full ceiling per new head: if the ceiling is near the prior, the information is not in the 60 numbers and the
  head is carried as "unknown" (as D25 did).
- In round 3: each new head gets the D33 pass rules (gain vs prior, calibration c_k, held-out driver, seam slices), and
  a no-harm check: the old heads' gains stay within 2 SE of round 2's best.
- Fallback: a head that fails is not used as a belief; S3 treats it as unknown (R3), so S3 must work without it.
- Found 28 Nov (code read, deep/data/collection/episode_truth.py): per-tick truth has grip_margin, torque_headroom,
  drop_recent, slope, side_slope, sinkage, but NO step-met / roughness / terrain-class label. Round 3 collection is
  already running without them. Whether they can be rebuilt offline (from the saved world values and per-tick base
  position over the terrain layout) needs the implementer's check (IMPLEMENTER task 10).
- Round 3 must also serve D38 (28 Nov): a learned Delta (spread of the next patch's grip, from the G2 / G3 heads) and
  the calibration episodes S3 needs for its conformal k (held-out driver included, counted in episodes).
- Round 3 fall heads fall_h05 / fall_h10 (IMPLEMENTER task 7) must meet D39: ensemble spread reported, low-tail
  reliability (bins below 5 %) on held-out episodes; monotonicity applies to S3's p_fall(belief, u) only.

## Mass bug in the S2 data (found by the implementer 28 Nov; checked by the design session; options open)
Cause: the collector recorded `mass_kg = mj_getTotalmass(model)`, which counts the terrain body. Fixed in code
(`body_subtreemass[base_id]`). Read-only check on `data_s2/s2_32k` (experiments/s2_mass_bug_2026-11-28/):
- 10,624 of 30,034 episodes (35.4 %) carry a wrong mass: 43.5 kg to 3.2e18 kg (median 1.7e5 kg); the robot is 22.91 kg
  + payload (max 42.9 kg). The wrong mass depends on the terrain body (e.g. 502.9 kg with a 1 cm deck), so it is tied
  to terrain type, not random.
- Where the mass is used: (1) push force F = m dv / 0.1 s, so a pushed wrong-mass episode got a push M / m times too
  strong; (2) the `resistance` label's air-drag term 0.5 rho CdA v^2 / (m g), which becomes ~0 (missing up to 0.044 at
  8 m/s with CdA 0.25, 0.011 at 4 m/s). Nothing else uses it (payload, air_drag, pushes' timing are right).
- Effect seen: 1,770 wrong-mass episodes had a push; 24.6 % of them fell within 1 s of the push vs 9.7 % with the right
  mass. Unpushed falls differ less (39.4 % vs 36.0 %; the gap there is the terrain, not the bug).
- Round 3 data (57,591 episodes, job 812964) used the old code: expect the same kind of share; not checked yet.
Options (user): A relabel `resistance` offline with m = 22.91 + payload (exact, no rerun); B mask each wrong-mass
pushed episode from its first push to its end (keeps the part before); C drop those episodes whole; D recollect them
with the fixed code. Round 2's comparisons used the same data for every arm, so relative results mostly stand; the
push_recent and resistance heads' absolute numbers are affected.
- DECIDED 28 Nov (user, D53): A + C. Brief: handoff/brief_s2_mass_fix.md (IMPLEMENTER task 11).

## Round 2 analysis by the design session, and the round 3 plan (29 Nov; proposal, nothing decided)
Script and output: experiments/s2_round2_2026-11-27/analysis_design_2026-11-29.{py,txt}.
Findings:
1. Every run gets worse late in training: best val_fit at 30-70 % of the updates, final far worse (lru best -1.18 ->
   final +1.59; tcn -1.20 -> -0.77; tcn_store -1.20 -> -0.66). Scores used the best checkpoint, so the headline gains
   stand, but `report/job/head_gains.csv` (and the dashboard's per-head view) are FINAL-checkpoint numbers.
2. Cause found: spike labels. payload 90 % at 0, payload_z 90 %, stickiness 87.5 % at 0, air_drag 88 %, battery_r
   88 % at 0.02, tick_s 98 % at 0.02. A Gaussian head shrinks sigma onto the spike, then the rare off-spike values
   give huge NLL (final-checkpoint stickiness +114 nats on lru, +28 tcn_store, +13 tcn). These heads drive the late
   divergence and sit at or above the prior; payload, learnable in E13 (R2 0.76), is worse than the prior everywhere.
3. Bases (best checkpoint): equal on known drivers (-1.19 to -1.24); on the unseen driver tcn -1.06, tcn_store -1.02,
   lru -0.79. lru also over-sure (c_k p90 2.49 vs 1.3) and least stable (best at 34 %). lru is clearly best only on
   delays (cmd -0.57 vs -0.16; obs -0.80 vs -0.16) and slope.
4. Switches on the unseen driver: tcn_store W4 (store per constant) wins 10 heads incl. grip (-0.33) and payload
   (-0.16); tcn W9 (dropout) wins 9 incl. grip and motor while losing 14 on known drivers; W6 (physics inputs) helps
   slope / vx but payload +0.62; W3 mixed (grip +1.0 worse); W7 broke the trunk; W1, W5, W8 no effect.
5. Long 60 s runs: gain flat over 12 s blocks, state norms flat: stitched training works; no forgetting collapse seen.
6. Not trained / not tested: tok, mtgru (no stitched mode), W2 (stopped, D34), G1-G5 heads, fall heads (task 7).
7. Data: mass bug (D53); spike shares near 88 % differ from the Worlds standard's 20 % nominal share (question).
Round 3 proposal (final S2): fix first, then 3 configs x 3 seeds on ~85k cleaned episodes.
- Fixes: two-part heads for spike labels (P(at spike) + Gaussian on the rest; D24's two-part option); a sigma floor per
  head; per-head loss clipping; LR decay with early stop at the best val_fit; report per-head numbers at the best
  checkpoint; D53 data fix; G1 (delays read by S3); G4 (grip_margin, torque_headroom as heads); fall heads (D39);
  G2 terrain heads only if task 10 finds the labels.
- Step 0 check (1 run, ~1 h): tcn_store base with the fixes on the new data; pass = best at > 70 % of updates, final
  within 0.1 of best, payload / stickiness gains below 0.
- Configs: N1 tcn_store + W4; N2 tcn + W9; N3 tcn_store + W4 + W2 (fixed test). lru dropped (unstable, over-sure,
  weakest on the unseen driver); its delay strength is the one thing to recover (watch the delay heads in N1-N3).
- Then job 2 per D33: ensemble of 3 seeds of the winner (or per-head selection between N1-N3), conformal k per head on
  episodes (D38), sealed test once, L7-L9.
- Time: ~21 upd/s alone, ~16-18 with 3 per GPU: 69,660 updates ~1.2 h per run; 9 runs on 2 GPUs ~2.5-4 h + step 0.
- DECIDED 29 Nov (user, D54): N1, N2, N3 with the fixes and step 0. Brief: handoff/brief_s2_round3.md (IMPLEMENTER task 12).
- User question (29 Nov, after D54): "lru + tcs + tcn, what about?" Draft answer, not decided: lru's late collapse
  was the worst, and its worst heads were the spike labels (stickiness +114), so F1-F4 may fix lru too; dropping it
  before the fix is premature. Options: (a) add lru to step 0 (one more check run); if it passes, add N4 = lru (+W5b)
  with 3 seeds (~2.5 h per run, slower net); (b) in job 2, combine at the output: per-head selection (lru's delay
  heads, tcn_store / tcn for the rest) or a 3-architecture ensemble (all ~0.4 M weights; D31 cost fits); (c) one hybrid
  network with three branches (untested; risky for the final round).
- DECIDED 29 Nov (user, D55): lru + W5b checked in step 0; N4 if it passes; job 2 may combine at the output. Brief updated.

## Accuracy of every guess over the round 2 runs (29 Nov; experiments/s2_round2_2026-11-27/accuracy_per_head_2026-11-29.*)
Best-checkpoint step-4 scoring, 90 main runs (controls excluded), overall slice; RMSE ~ label std x sqrt(1 - R2).
- Read well: vx R2 0.98 known / 0.90 unseen driver (~0.23 / 0.46 m/s); height 0.91 / 0.75 (1.7 / 2.9 cm); vy 0.80 /
  0.69; slips 0.8 / 0.66; hip / thigh torque use ~0.8; contacts PR-AUC 0.88 / 0.97; saturation 0.99 / 0.75; bus_sag 0.78 / 0.70.
- Weak: grip 0.60 known but -1.00 (median) on the unseen driver (error 0.10 -> 0.23); motor ~0.1 / 0; delays cmd 0.34 /
  0.11, obs 0.20 / 0.05 (single configs reach 0.87-0.99 known); rolling / resistance 0.36 / -0.09; payload median
  0.06 (seeds flip between ~0 and ~0.85); stickiness, sinkage, air_drag, battery_r, tick_s ~0; push PR-AUC 0.65 / 0.34;
  drop 0.13 / 0.01; slip flags 0.55 / 0.3.
- Spread honesty: fast states cover ~0.74 at 1 sigma on known drivers (near 0.68) but ~0.58 on the unseen driver
  (over-sure); constants cover 0.88-0.98 (too wide).
- Suspected bug: slope R2 = 0.00 in all 60 tcn / tcn_store runs (and side_slope) while their slope gain is about -3
  nats and lru reaches 0.4-0.9 (E13 MLP 0.97). A gain that large with R2 exactly 0 points at the scoring or the head
  wiring (unit conversion, head order), not at learning. Implementer check: task 13.
- Most "constants" (grip, slope, motor, payload, ...) sit at their nominal value in ~78-90 % of the data; R2 on such
  labels is dominated by the few off-nominal episodes, which is where the networks fail. Supports the two-part heads
  (D54) and the Worlds-standard question (20 % nominal).

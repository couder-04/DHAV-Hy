# S2 training check: Codex audit (C) and agy design (D) against the code

Checked on 24 Nov 2026 at commit a8fcbe4, working tree `design/pipeline`. Nothing in the repo was changed. No training
or simulation was run. Small synthetic probes only: `verify/probe1.py` (numpy, scipy, torch from the project .venv).
Data facts come from `design/experiments/s2_data_quality_32k/quality.json` (the 32k quality pass).

Verdicts: CONFIRMED = code and a probe or the data agree. REFUTED = code or maths says no. UNCLEAR = mechanism is real
but no evidence that it fires, or two sources disagree.

## 0. The short story

1. The paired comparator scores the wrong truth for 38 of the 42 amount heads. Every `experiments.py compare` verdict
   made so far is meaningless. This is the first fix.
2. The "before / after first slip" slices do not work. A-D write all-zero event flags. H1 keeps events only on every
   4th tick. So the one test that separates "no evidence yet" from "failed to learn" cannot run today.
3. Five "world constants" are not constant in the labels. The 32k data gives ICC 0.49 (bus_sag), 0.55 (sinkage),
   0.59 (side_slope), 0.81 (slope). problem.md says ICC 1. Part of "constants stay at the mean" may be this.
4. For a piled constant (nominal on 77-98 % of rows), the Gaussian NLL gain is set by the sigma floor, not by physics.
   One head that spots "nominal" can gain about 7 nats. A good vx head gains about 0.8. The per-guess mean is then
   ruled by piled heads.
5. `push_recent` has about 2/3 false positives (DISCUSSION_LOG.md:1362). It can be fixed in the loader.
6. `predict()` returns the weighted-BCE probability (0.5 where the truth is 0.1). Only `test_pred.npz` is corrected.

Everything else is smaller, conditional, or a design choice for you.

---

## 1. Codex audit (C): every defect, checked

Severity is mine, after checking. "Real now" means it fires on the current code and the 32k data.

### 1.1 Confirmed, ranked by severity

| Rank | C# | Verdict | Severity | Real now | Evidence and worked example | Smallest fix |
|---|---|---|---|---|---|---|
| 1 | 23 | CONFIRMED | Critical | Yes | `test_pred.npz` saves `Y` in config order (train.py:390). `report.json` lists Gaussian heads first, then yes/no (evaluate.py:50-73). The comparator takes the column index from the report order and uses it on `Y` (experiments.py:159-160). Probe: `slip_FL` is scored against `contact_FL`, `grip` against `slip_FL`, `payload` against `slip_FR`. That is 38 of 42 Gaussian heads wrong. The `mu` columns are right (experiments.py:161-162). Only the truth is wrong. | Save `guess_names` in `test_pred.npz`. Index `Y` by name. Assert that A and B truths match on the shared rows. |
| 2 | cap: evidence slices | CONFIRMED | Critical | Yes | A-D bundles set `events=np.zeros` (train.py:301), so `slip_seen` is always False. H1 stores events only on kept stride-4 rows (dataset.py:203, 215), and `np.maximum.accumulate` (evaluate.py:29) misses a slip on ticks 1-3. Example: slip at tick 1, scored ticks 0 and 4. The M2 label switches at tick 4, but the slice says "slip not seen". Age is split only at 1 s (evaluate.py:38). | Compute cumulative event masks and first-event times at full rate, before the stride. Carry them in both paths. Add age bins. |
| 3 | 6 | CONFIRMED | High | Yes | slope and side_slope come from the heading every tick (collect.py, `truths`: `slope = atan(-(n_ter.heading)/n_ter[2])`). sinkage is 0 with no contact. resistance contains speed squared. bus_sag follows load. grip follows patches. 32k data: ICC slope 0.811 (6,664 episodes vary), side_slope 0.588, sinkage 0.551 (29,001 vary), bus_sag 0.487 (all vary), resistance 0.9999, grip 0.9955 (207 vary). | Decide per head: a world parameter (e.g. terrain slope in the terrain frame, base mu, soil sink parameter, battery_r) or a changing state (body-frame slope, sinkage now, sag now). Score the two kinds separately. Your call. |
| 4 | 20 + D-B6 | CONFIRMED | High | Yes | Selection = mean over heads of (head NLL - prior NLL) (train.py:190-197). Gaussian NLL in standard units is `0.5 z^2 + log s + 0.919`, floor `log s >= -7` (guesser.py:24). Worked numbers: prior NLL = 1.419 nats. A head sure of "nominal" with s = e^-7 gives -6.08. Gain on those rows is about -7.5 nats. A vx head with R^2 = 0.8 gains about 0.5 ln(1/0.2) = 0.80 nats. A yes/no head at 2 % base rate can gain at most H(0.02) = 0.098 nats. So the mean is ruled by piled heads, and the size of their gain is set by the floor -7. | Options: a per-head sigma floor in physical units, or score piled heads as "is nominal" log loss plus off-nominal NLL (see 3.3). The 23 Nov rule stays unless you change it. Always publish the per-head gains. |
| 5 | 14 = D-B3 | CONFIRMED | High | Yes, for any reader | `to_units` returns `sigmoid(logit)` (guesser.py:221). The shift is applied only to test predictions (train.py:233-236). With w = 9 and true p = 0.1, the weighted optimum logit is `logit(p) + log w`, raw p = 0.50 (probe). `EV.permutation` and any S3/S5 call get the raw p. The checkpoint stores `logit_shift` outside the state dict (train.py:240). | Register `logit_shift` as a buffer. Return `sigmoid(logit + shift)` in `to_units`. |
| 6 | 30 (+ D-B1) | CONFIRMED | High | Yes | Raw arrays: 17.41M ticks x (60+60+16+67 float32 + t + epi) = about 14.4 GB, then a concatenate and sort copy (dataset.py:82-84). H1 X: 4.35M rows x 1,218 x 4 B = 21.2 GB (16.3 GB pre-cut), plus the column-select copy (dataset.py:225), then all of train+val on the device (train.py:102-103). A-D: about 167 floats x 600 x 23,218 x 4 B = 9.3 GB padded on the GPU (train.py:135-136). Legacy GRU/EMA f12: 1,080 x 17.41M x 4 B = 75 GB. | Load by episode (memory-map). Streaming moments. Move one batch at a time to the GPU. |
| 7 | 5 | CONFIRMED | High once the loader changes | Yes when `S2_FEATURE_CACHE` is set | `digest` hashes only the first 1 MiB of each part (dataset.py:73). The JSON sidecars and worlds.npz are not hashed. The cache key has no code version (train.py:63-67). So the loader fixes below (push relabel, fall tags) would quietly reuse the old cache. `read_bytes()` reads the whole file anyway. | Hash full files in chunks. Add a `LOADER_VERSION` constant to the key. Save the split ids with the checkpoint. |
| 8 | cap: fall tags | CONFIRMED | High | Yes | There is no time-to-fall in any bundle. `_bad` joins fall with blow-up (dataset.py:92-95). 32k: 11,177 falls, 129 of them blow-ups. | Save `t_fall`, cause (tilt / low / blow-up), censored flag per episode. Metadata only, never an input. |
| 9 | cap: fall within H | CONFIRMED | High | Yes | `targets.py` has only aux `fall` (targets.py:33). | Label on the uncut timeline: 1 if 0 < t_fall - t <= H, 0 if the full window [t, t+H] was seen with no fall, NaN if censored. Train H = 0.5 s and H = 1 s as two heads in one run while H is open. |
| 10 | 12 | CONFIRMED | High for deployment, none for the offline screen | Yes | `nets.py` forward takes whole episodes (nets.py:95, 120, 166, 193). No `reset()` or `step()`. One call on frame 23 alone restarts age, EMA and GRU state. | `reset()` and `step(x)` per model with conv caches, recurrent states, EMA sums and counts, and D's frame ring. A parity test: batch prefix == step output at every tick. |
| 11 | cap: streaming parity | CONFIRMED | High for deployment | Yes | tests/run_tests.py:48-78 test only `sense` streaming vs batch. Nothing loads an A-D checkpoint. | The parity test above, plus tick latency on the Pi-class board. |
| 12 | cap: held-out driver | CONFIRMED | High | Yes | `split` is random by episode (dataset.py:103-109). 32k: fall rate by driver runs from 6.5 % (lateral_auto8) to 63 % (dark_submission). So driver identity is strongly tied to the fall head. | A second split: whole drivers or gait families held out for test. Keep the 64/16/20 split too. |
| 13 | 25 | CONFIRMED | Medium | Yes | H1 trains on every 4th tick (dataset.py:203). Sequences train on every valid tick (train.py:107, `score_stride=0` for train). Both are scored on every 4th tick. H1 has no 600-tick cap. Sequences do (train.py:31). H1 in the screen has H5 on, A-D do not (experiments.py:115-116). `H1_noH5` exists as the control. | Use `H1_noH5` as the trunk control. Report supervised ticks and updates per run. One shared tick manifest for scoring. |
| 14 | 19 + D-B9 | CONFIRMED (fact). Whether it is wrong is your choice | Medium | Yes | Loss, scalers and priors weight by rows. Example: 90 episodes x 600 rows at 0 kg and 10 x 200 rows at 10 kg give a row mean of 0.357 kg, against 1.0 kg per episode (probe). 32k: survivors 600 ticks, falling episodes mean 4.77 s = 238.5 ticks, ratio 2.52. 19-25 % of off-nominal episodes have < 4 s. | Report an equal-episode score for constants beside the row score. Test equal-episode weight as one arm (section 4). |
| 15 | 16 | CONFIRMED (mechanism). Trigger rate unknown | Medium | Yes in H1 (H5 on by default) | The H5 mask multiplies: `((pred-tgt)**2)*m` (guesser.py:363). NaN x 0 = NaN (probe). The last kept row before a cut has the cut frame as its next-frame target (dataset.py:210-213). dataset.py:255 notes blow-up frames hold NaN or 1e6. 32k has 129 blow-ups. The H5 scaler is fit on all rows, including masked ones and the fake final zero (train.py:101, guesser.py:158-159). One 1e6 value lifts the scale. | `torch.where(m, sq, 0)` before the sum. Fit `nx_m, nx_s` only on rows with `has_nxt` and finite values. |
| 16 | 13 | CONFIRMED | Medium (legacy H3 and fade-C only) | Yes for those runs | Legacy sequences build F1/F2 with no mask (dataset.py:246: `use_mask` left False). Seq slices hold only F1, F2 (train.py:111). `LayeredHistory` defaults to `use_mask=False` and a global unseeded RNG (sense.py:31, 114). A-D configs still carry `fill="random"` and fades (1, 3) that they do not use (experiments.py:113-116). `episode_started` is True for 10 identical frames (sense.py:237-241). | Pass the mask into the legacy seq path, or retire it. Write the real start behaviour of each checkpoint into it. |
| 17 | 24 | CONFIRMED | Medium (report only) | Yes | The report prior uses all train rows, post-cut too, and M2 labels built across joined episodes (train.py:369-374, dataset.py:124). `kl_posterior_vs_prior` is labelled "information gained" (metrics.py:76-77). KL is always >= 0. Example: truth 0, prior N(0,1), model N(3,1): KL = +4.5 nats, true NLL gain = -4.5 nats (probe). No prior gain for yes/no heads. | Prior from pre-cut train rows, labelled per episode. Report "prior NLL - model NLL" on the same rows for both kinds. Rename KL. |
| 18 | 22 | CONFIRMED (mechanism). Harm unclear | Medium | Yes | The frame records the raw command c; the driver sees `clip(u)` with vx capped at v_max(w) = 8 min(1, V/kt) (collect.py `call`: `f_drv[0:3]`; worlds.py:166-168, 289). So the action stream can show the cap and leak `motor`. Note: on the robot S3 will also cap the command, so the shortcut may partly stay. | Held-out driver test, and report how often u != c. |
| 19 | 21 | CONFIRMED | Medium | Yes | H1's oldest raw lag is 45 ticks = 0.9 s (sense.py:166-170). Only 2 EMAs after that. No dropout in `mlp` (guesser.py:58-64) or in D (nets.py:186, 190). | Retention slice (section 2, step 6). Dropout as its own arm. |
| 20 | 7 | CONFIRMED | Medium | Yes when M2/M3 run | labels() swaps the target but keeps the head name (dataset.py:116-127). Under M2 the Gaussian treats the bound as an exact truth. grip_bound is a running max and can sit above a patch's lower grip. | Always also score every mode against M1 grip. A one-sided loss for M2 if you pick M2. |
| 21 | 8 | CONFIRMED | Low-Medium | Yes | `slip_seen` and M2 use the truth tick, while the frame physics is obs_k ticks old (collect.py `Delays.frame`). Pairing delayed x with current z is right for the posterior. Only the word "seen" is wrong. pose_cmd (57:60) stays delayed while cmd and last action are restored (collect.py `call`: `f_seen[0:3], f_seen[41:57] = ...`). | Name the slice "after physical slip". Add "after first delivered frame". Restore pose_cmd like cmd. |
| 22 | 11 | CONFIRMED | Low | Yes | `push_recent` uses the time t at which the force is scheduled for the next tick, so the label is on one tick early (collect.py `world_forces`, then `truths(t, a, recent)`). `event_action_step` compares the new action with `a_prev`, while the frame holds `a_prev`. | Shift by one tick, or log the first applied tick. |
| 23 | 10 | CONFIRMED (mechanism). Size UNCLEAR | Low-Medium | Yes | `tau = actuator_force` from the last physics substep, the limit from `dq` after the step (collect.py `truths`). The evaluator runs the torque law at physics rate (eval_policy_dhav1w.py:336-344). So the gap is one substep, not one policy tick. C's 10 vs 5 N m example needs a large speed change in one substep. | Record tau and its limit at the same evaluation. |
| 24 | 9 | CONFIRMED. Impact small | Low | Yes | loop_rate is -0.30..+0.30 (worlds.py:99). At 14 ms, 12 s = 857 ticks, and the 600 cap keeps 8.4 s. Decimation is rounded to physics steps (eval_policy_dhav1w.py:336), while the recorded t uses the requested period. In 32k tick_s is nominal on 98 % of rows (481 episodes off). | Use the same time window for every model. Log the actual period. |
| 25 | 26 | CONFIRMED | Low | Yes | Tied p: y=[1,0] gives AP 1.0, y=[0,1] gives 0.5 (probe). `_ok` drops NaN predictions (metrics.py:39-43). Permutation scores a NaN yes/no truth as 0 (evaluate.py:103). | Group ties. One target mask shared by both models. |
| 26 | 28 | CONFIRMED | Low | Yes | Settle tolerance = max(0.1 sd, the model's own RMSE) (evaluate.py:59). Lag counts scored rows (one row = 80 ms) (metrics.py:243-255). The knee-load baseline scores only "still" ticks (baselines.py:47-56) and reports `covered`. | Fixed tolerance per head. Lag in seconds. Paired rows for baselines. |
| 27 | 29 | CONFIRMED | Low | Yes | `se=0` becomes inf, so the verdict is a tie (evaluate.py:158; probe). `mahalanobis` with K=1 raises LinAlgError (probe, metrics.py:182). `mixing` drops a row for all heads if any one head is NaN (metrics.py:137). | `se is None` check. Handle K=1. Mask per pair. |
| 28 | 27 | CONFIRMED in part | Low-Medium (MDN runs only) | Yes for `rival_mdn3` | Validation scores the mixture NLL (guesser.py:376-379). The test report scores a Gaussian from the moments (guesser.py:88-90, 217-221). The `ck = 0` case needs zero residuals on every validation row, which cannot happen with noisy labels. | Score the same exported Gaussian at both points, or keep the mixture both times. |
| 29 | 31 | CONFIRMED | Low (speed only) | Yes | `slow_fades` as a length-T conv: 8 x 60 x 4 x 600 x 600 = 691M MACs per batch (probe). D's token tensor: 8 x 600 x 22 x 96 x 4 B = 40.6 MB. LRU loops over T in Python (nets.py:150-152). | A recurrent EMA (scipy `lfilter` style scan). Profile before changing. |
| 30 | 4 | CONFIRMED (process) | Medium | Yes | Every screen run writes a test report (train.py:375-391). `guard` logs test-label outliers (train.py:317-325). Checkpoint choice inside a run uses validation only (train.py:187-210). | Rank screen runs on validation. Open test only for frozen picks. |
| 31 | 18 | CONFIRMED | Low | Rare | resolve() checks labels on all train rows, post-cut too (train.py:48-49). A head whose labels exist only after the cut gets NaN scalers and drops out silently: `labelled = isfinite(prior)` (train.py:191). | Check support on the rows that are really trained. Log dropped heads. |
| 32 | 17 | CONFIRMED in part | Low | Only with old data or fade method A | `tstar` runs before dropping unlabelled heads (train.py:40-41 vs 48-53). An all-NaN head gives T* = NaN and `fade_set` returns NaN (fades.py:42-55). tstar uses post-cut rows (fades.py:21-28). The theta = 20 case is real in float32 (sigmoid = 1, probe), but it means T = 0.02 e^20 s. Training will not reach it. | Drop heads first. Pre-cut rows only. |

### 1.2 Refuted or unclear

| C# | Verdict | Why |
|---|---|---|
| 3 (H4 privileged) | REFUTED as a leak | The H4 constants are per driver, read from `rt.kp` at load (collect.py worker: `phys.append(dict(kp_calf=float(rt.kp[2]) ...))`). They are the nominal deploy gains, not the episode's random `w["kp"]`. On the robot the S4 gains are known config. So nothing hidden leaks. What is true: H4 uses nominal gains while the episode gains are random, so H4 is only an approximation. That is fine for a blind estimator. |
| 1 (duplicate worlds) | UNCLEAR, not shown | The mechanism is real (no dedup in dataset.py:54-86). But the 16 32k folders use different seeds (90000, 90001, ...; quality.json `folders`). No duplicate was found or ruled out. |
| 2 (phys and world names overwritten) | UNCLEAR | Real in code: `phys[i] = c` is overwritten per part and per folder (dataset.py:79-81). `names` comes from the last folder (dataset.py:68). It is harmless if all 16 folders use the same 8 drivers in the same order and the same world columns. That is likely (same drivers.json), but I did not check each `collect.json`. One assert would settle it. |
| 15 (NaN poisons EMA) | UNCLEAR | Mechanism CONFIRMED: `lfilter` on [1, NaN, 2, 3] gives [0.1, NaN, NaN, NaN] (probe). `fill_stats` uses plain mean (dataset.py:173). But all of these read only pre-cut rows, and nothing shows NaN in pre-cut frames. A one-line scan of `np.isfinite(seen)` before the cut settles it. |

---

## 2. Data processing steps that are needed

In order. Each one is in the loader (dataset.py), so no recollection. Each needs the cache key change (C#5) first.

1. **Cache key.** Hash full part files, sidecars and worlds.npz. Add `LOADER_VERSION`. Otherwise steps 2-6 are ignored.
2. **Schema checks over the 16 folders.** Assert the same driver list and order, the same world column names, the same
   truth names. Keep `phys` per (folder, driver).
3. **push_recent relabel.** Keep a positive only if the episode really had a push: `push_dv > 0` for scheduled pushes,
   or `start == 3` and t < 0.7 s for the kicked start. This removes about 2/3 of the positive episodes
   (3,147 worlds with push_count > 0, only 512 with push_dv > 0, plus 921 kicked starts). drop_recent: likewise keep it
   only for drops > 5 cm (393 of 3,629 worlds), if you agree with that threshold.
4. **Changing "constants".** For slope, side_slope, sinkage, resistance, bus_sag (and grip on patch worlds) choose
   per head: (a) the world parameter from worlds.npz (terrain slope, base mu, soil sink parameter, battery_r), or
   (b) keep the per-tick state and treat it as a fast head. This is your decision. The data already gives the ICCs
   (section 1.1, rank 3).
5. **Full-rate tags, computed before the stride:** cumulative `seen_slip`, `seen_sat`, first-event time, age in s,
   time-to-fall, fall cause, censor flag. These are metadata, never inputs. Both H1 and sequence bundles carry them.
6. **fall_within_H labels** (formula in 1.1, rank 9). Cut point = first tilt or low-height fall, not a blow-up.
   Blow-up episodes: cut, and give no fall label (they are sim failures, 129 episodes).
7. **Finite-value policy.** One scan of pre-cut frames. If any NaN is found: a causal hold-last-value plus a validity
   bit, done before the history is built. Fit all scalers with finite-only moments (nanmean, nanstd) on pre-cut train rows.
8. **H5 targets.** Fit `nx` scalers on `has_nxt` and finite rows only. Mask with `where`, not a multiply.
9. **Second split.** Held-out driver (or gait family) test set beside 64/16/20. Fit every scaler on train only.
10. **Memory.** Memory-map parts by episode and stream batches to the GPU. This is needed for H1 at 32k (16-21 GB X)
    and for legacy sequences (75 GB). A-D (9.3 GB padded) may fit on an A100 40 GB with small batches, but it is close.

Not needed now: target rescaling by off-nominal RMS (D 1.6). It only rescales the loss by a constant per head. The
NLL optimum does not move (see D19 below).

---

## 3. Loss and optimisation choices, with equations

Symbols: y = label, mu and s = predicted mean and spread in standard units (y minus train mean, over train sd),
z = (y - mu)/s, p = predicted probability, pi = train base rate, w = positive weight, H(pi) = Bernoulli entropy in nats.
The current choices stay unless you change them.

### 3.1 Gaussian heads

Current (guesser.py:349-351):

    L_NLL = 0.5 z^2 + log s + 0.5 log(2 pi),   log s clamped to [-7, 5]

Gradients: dL/dmu = -(y - mu)/s^2 ; dL/dlog s = 1 - z^2.

Option beta-NLL (Seitzer et al. 2022, ICLR), checked:

    L_beta = sg(s^(2 beta)) * [ 0.5 z^2 + log s ],   beta = 0.5
    dL/dmu = -(y - mu) / s^(2 - 2 beta) ;   dL/dlog s = s^(2 beta) (1 - z^2)

The best s is the same: s^2 = E[(y - mu)^2 | x]. Only the weight between rows changes. Selection and reports must still
use plain NLL (head_losses already does, guesser.py:380-382).

Option: a per-head floor s_min in physical units (for example the label's rounding or noise level), in place of
e^-7 SD. This bounds the nominal-pile gain in rank 4 above.

### 3.2 Yes/no heads

Current: weighted BCE, w = clip((1 - pi)/pi, 1, 50) (train.py:126):

    L_wBCE = -w y log sigma(l) - (1 - y) log(1 - sigma(l));   best l = logit(p) + log w;   honest p = sigma(l - log w)

The code correction `lg - lw` (train.py:233-236) and the validation shift `-log w` (train.py:146) are both right. The
only defect is that `predict()` does not apply it (rank 5).

Logit-adjusted BCE (D 2.4), `BCE(l + log(pi/(1-pi)), y)`. The maths is right. But with one learned bias per head
it is the same model family as plain unweighted BCE. Only the start point differs. So expect little change.

### 3.3 Piled constants: spike and slab (D 2.2)

    p(y | x) = (1 - q) N(y; y_nom, s_spike^2) + q N(y; mu_off, s_off^2),   q = sigma(l_off)
    exported mean     = q mu_off + (1 - q) y_nom
    exported variance = q s_off^2 + q (1 - q)(mu_off - y_nom)^2 + (1 - q) s_spike^2

Score it as: log loss of the "is off-nominal" bit (bounded by H(pi_k)) plus the off-nominal Gaussian NLL on off-nominal
rows. That removes the floor-driven gain from rank 4. S3/S5 would need to read q, or only the moments (D open question 4).

### 3.4 Weights between heads

Current total (guesser.py:364): L = mean over all Gaussian entries + mean over all yes/no entries. Each yes/no head
gets 42/11 = 3.82 times the weight of a Gaussian head. The 16 use_j heads are 16/42 = 38 % of the Gaussian part
(checked). Options:

- Group weights: L = sum over groups g of (lambda_g / |G_g|) sum_{k in g} L_k (fast, constants, events, effort).
- Kendall uncertainty weighting, `sum_k L_k/(2 tau_k^2) + log tau_k`, is NOT safe with Gaussian NLL: L_k < 0 is
  possible (log s < -0.92), and then tau_k -> 0 sends the loss to minus infinity (D 2.3, checked). Use it only on
  terms that cannot go negative.

### 3.5 Episode weight for constants

    L_const = (1/B) sum_e (1/L_e) sum_t l(e, t)      (each episode counts once)
    L_fast  = sum_{e,t} l(e, t) / sum_e L_e          (each tick counts once, as now)

### 3.6 Sampling

Off-nominal oversampling tilts the training prior. A single Gaussian then learns the tilted mean. That is wrong before
evidence arrives (D 1.1, checked). It can be undone exactly only for a discrete bit:
`logit p_true = logit p_tilted - log rho_k` (rho_k = the oversampling odds ratio). So oversampling fits only with the
spike-and-slab head. Batch size: with 8 episodes per batch, P(no off-nominal payload episode) = 0.8975^8 = 0.42.
With 64 it is 0.001 (checked).

### 3.7 Calibration (post hoc, no retraining)

Current: c_k = sqrt(mean z^2) on validation (train.py:221-226). This is the exact maximum-likelihood scale. It is
one number for all rows. One z = 50 among 1e4 rows adds 0.25 to mean z^2 (checked). Options: c_k by age bin and by
evidence state; Platt scaling `p = sigma((l + b)/T)` for yes/no. Diagnostic for "properly shrunk" vs "collapsed"
(D 2.7, checked from the law of total variance): for the Bayes posterior,

    Var(mu*)/Var(y) + E[sigma*^2]/Var(y) = 1,   and slope of y on mu* = 1.

A slope well above 1 means the guesses are squeezed toward the mean (collapse). Report this per constant and per age bin.

### 3.8 Optimiser

Current: AdamW lr 1e-3, wd 1e-4 on every parameter, ReduceLROnPlateau, early stop patience 10 (train.py:31, 130-132).
D's worry that weight decay drags the learned fades to 29 ms is REFUTED: the decoupled decay per step is
lr x wd = 1e-7, so over 1e5 steps theta shrinks by a factor of 0.990 (probe). Taking time constants out of weight
decay is still tidy, but it will not change results.

---

## 4. Agy design (D): the 20 most important claims

| D | Claim | Verdict | Evidence |
|---|---|---|---|
| D1 | B1: 60.2 GB f12, 69.5 GB, so it runs out of memory | REFUTED for A-D | A-D use `with_f12=False` (train.py:107, dataset.py:248-249), so f12 has zero width. True only for legacy GRU/EMA. A-D need about 9.3 GB (C#30). |
| D2 | B2: the seq path drops mask and count; GRU input not clamped | CONFIRMED | train.py:111; guesser.py:317 has no clamp on the GRU path (the EMA path clamps, guesser.py:321). |
| D3 | B3: logit shift missing in `to_units`, up to log 50 = 3.91 | CONFIRMED | guesser.py:221; the clip at 50 is in train.py:126. |
| D4 | B4/2.1: nominal rows get s = 0.01 and outweigh off-nominal rows 10,000 times; clipping "zeroes" the other heads | REFUTED | s is a function of the input x. Before evidence, nominal and off-nominal rows look alike, so they get the same s. The 1/s^2 starvation only splits rows the model can already tell apart. `clip_grad_norm_` scales every gradient by one factor. It does not zero any. The real floor effect is in rank 4. |
| D5 | B5: yes/no 3.82 times, use_j 38 % | CONFIRMED | guesser.py:351, 358, 364; 42/11 and 16/42. |
| D6 | B6: per-guess score ruled by piled heads | CONFIRMED (the scale part). Calling it "gaming" is REFUTED | Knowing "nominal" is real information. The problem is that its size comes from the floor -7 (rank 4). |
| D7 | B7: 42.1 % of batches with no off-nominal episode; no dropout | CONFIRMED | Probe 0.421; guesser.py:58-64. |
| D8 | B8: weight decay collapses the learned EMA | REFUTED | Factor 0.990 over 1e5 steps (3.8). The Python loop (guesser.py:284) is real. |
| D9 | B9: survivors weigh 2.52 times a falling episode | CONFIRMED | (74.3 h - 17,849 x 12 s)/11,173 = 4.77 s mean fall time. |
| D10 | beta-NLL gradients, same best s | CONFIRMED | Derivation in 3.1. |
| D11 | Kendall weighting diverges with negative NLL | CONFIRMED | 3.4. |
| D12 | c_k is the maximum-likelihood scale but not robust | CONFIRMED | argmin_c sum (log c + z^2/(2c^2)) gives c^2 = mean z^2. |
| D13 | Logit-adjusted BCE beats pos_weight BCE | UNCLEAR | Maths right, but with a learned bias it is the same model family as plain BCE (3.2). Only a test can show a gain. |
| D14 | Oversampling biases a Gaussian head; the exact fix exists only for a bit | CONFIRMED | 3.6. Its example pi_k = 0.044 assumes off-nominal episodes last 4 s on average. The data gives a median of 12 s (quality.json `evidence`: usable_med 12.0), so the number is not supported. |
| D15 | fall_within_H with censoring | CONFIRMED (the label). Base rates 2.1 % / 4.3 % UNCLEAR | Fall rate by driver runs from 6.5 % to 63 %, so the base rate depends on the driver mix. |
| D16 | push_recent: 2/3 false positives, relabel or quarantine | CONFIRMED. "Probably feature-dependent" REFUTED | DISCUSSION_LOG.md:1362: the cause is push_dv = 0 worlds, which the world table shows. So the loader relabel in section 2 step 3 is exact. No need to detach the head. |
| D17 | Shrinkage diagnostic (NPV + NRV = 1, slope = 1) | CONFIRMED | Law of total variance (3.7). Round 1c spread 7-37 % gives NPV 0.005-0.137. |
| D18 | Plan: "Resolution IV half-fraction", 44 runs, about 10 A100-h | REFUTED | The phase 2 cells are a hand-picked set, not a fractional design with a known alias pattern. The run times are guesses. It also ignores that the comparator and evidence slices are broken. |
| D19 | Off-nominal RMS scaling removes a "20 times gradient distortion" | UNCLEAR | The z = 8.94 arithmetic holds. But rescaling y by a constant shifts NLL by log s_k and leaves the optimum in place. With Adam the step sizes adapt too. Expect a small effect. Only a test would show one. |
| D20 | Evidence slices: before, just after (0.2-1 s), retention (4-8 s after, no repeat) | CONFIRMED as needed | The code lacks it (rank 2). This is the test that splits "not seen yet", "failed to detect" and "forgot". |

---

## 5. Minimal experiment matrix (options for you; nothing is decided)

Before any run: fix ranks 1, 2, 5 and 7, and data steps 1-6. Without them the answers are not readable.

Common to every run: 32k data, the same split seed, the same tick manifest, selection by the current per-guess rule,
and per-head gains published. Comparison = paired episode bootstrap of the per-head NLL gain on validation (test
opened only at the end). A win needs |diff| > 2 SE over both seeds.

| Block | Runs | Seeds | Total | What it answers |
|---|---|---|---|---|
| E0 plumbing | `H1_noH5`, `B_mtgru` on a 2k-episode subset | 1 | 2 | No NaN, memory fits, the step API matches the batch output, `predict()` p is honest. No science. |
| E1 trunk | `H1_noH5`, A, B, C, D (current loss) | 2 | 10 | Which trunk keeps evidence: compare the retention slice (4-8 s after the first slip) and the age curve past 6 s. The 2 seeds give a seed SE for every later block. |
| E2 loss | best 2 trunks from E1 x {plain NLL, beta-NLL 0.5} | 1 new (plain = E1) | 2 | Does mean starvation hold back the constants? Read the off-nominal R^2 and the slope of y on mu. |
| E3 piled heads | best trunk x {Gaussian, spike-and-slab on the piled constants} | 2 | 2 new | Does the "is nominal" bit plus a slab fix the floor-driven score and the shrinkage? |
| E4 episode weight | best trunk x {tick weight, 1/L_e for constants} | 1 | 1 new | Do short off-nominal (falling) episodes count too little? Read the short-episode slice. |
| E5 dropout | best trunk x {0, 0.1 (locked across time for recurrences)} | 1 | 1 new | Is overfitting part of the round 1c failure? Read the train-val gap. |
| E6 held-out driver | final config, 2 gait families held out in turn | 1 | 2 | Does the estimator transfer to a driver it never saw (S4 will be new)? |
| E7 confirm | final 2 configs | +1 seed each | 2 | Seed spread on the final pick. |
| Post hoc | calibration by age and evidence, Platt, M1/M2/M3 scored against M1 truth, fall H = 0.5 vs 1 s (both heads in every run) | none | 0 | Calibration and label-mode choices without new training. |

About 22 training runs. The two fall horizons ride along as two heads, so they need no runs of their own.
Label modes M2/M3 need 2 extra runs only if you want them trained, not just scored.

## Files

- This report: `/tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/17fb7747-5cfc-4165-8b4f-d185b8538edc/scratchpad/s2design/verify/train.md`
- Probe script: `/tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/17fb7747-5cfc-4165-8b4f-d185b8538edc/scratchpad/s2design/verify/probe1.py`

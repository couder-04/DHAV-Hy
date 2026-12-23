# Stage 2: Feel the world

**Status (22 Nov):** builder chosen (G4, D18), spreads on every guess (D17); E13 measured; fixes open.
Explainer: `reports/pipeline_explainer.html`, tab "2 · Feel the world" + series of 8 sub-pages (s2-why ... s2-traps).
Sources: Note 5 (what to guess, builders), Note 7 (theorems, floors, worked examples), E10/E13 (EXPERIMENT_LOG),
stage2_state_2026-11-21 report, Sai audit (reports/stage2_sai_review_2026-11-20.html).

## Sub-page record

| Page | Content | Source | Status |
|---|---|---|---|
| s2-why | belief p(z|H) (POMDP); MMSE mu* = E[z|H]; Gaussian NLL proper scoring: dL/dsigma = 0 -> sigma^2 = e^2 | Note 7 section 2 | theory |
| s2-what | unobservable: grip (until slip), motor (until saturation, tau = clip(tau*, +-s tau_max)), command delay (lag); bias floors: slope asin(0.03)=1.7 deg, payload ~1.6 kg; E13 clean slope RMSE 0.97 deg < real floor | Note 7 section 3; E13 | maths; floors assume Doc 1 bias ranges |
| s2-payload | tau_knee = kp(q0 + s a - q) - kd qdot (kp 40, s 0.25, kd 1); 0.245 N m/kg with lever 0.1 m (ASSUMED); noise 0.23 N m -> 0.9 kg (1 knee), 0.47 (4), 0.07 (50 frames); bias 0.02 rad -> 0.8 N m -> 3.3 kg (1), 1.6 kg (4); E13 1.40 kg, mixing with slope/grip is a GUESS (E13 2c) | Note 7 section 3; E13 | worked example |
| s2-grip | mu_lb = max |Fx|/Fz; Fz 56 N; cruise 6.5 N -> 0.12; force noise 1.7 N -> 0.03; max bias sigma sqrt(2 ln N), N=500 -> 3.5 sigma ~ 0.1; E13 grip 0.56 +- 0.15 | Note 7 section 3; E13 | worked example |
| s2-build | G1 none (dark F3v7, Ajhithesh), G2 RMA summary (Rudraneel 16 numbers), G3 named (Sai policy 16 numbers; Sai stage2 repo 18), G4 named + summary = D18 | Note 5 section 2; team review 20 Nov | decided G4; team contents unmeasured |
| s2-test | split by episode; n = test episodes; SE(R2) ~ sqrt(4R2(1-R2)^2/n); R2 ~ 1-(RMSE/sigma_prior)^2; spread factor 1/Phi^-1((1+c)/2), c=0.54 -> 1.36 | stage2_state report; Sai audit | maths; SE formula approximate (bootstrap pending) |
| s2-e13 | E13 table (L50, no command, 80 test episodes); 2e: slope 0.97 -> 0.79, payload 0.76 -> 0.43 | results/stage2/*_E13_400.json; EXPERIMENT_LOG E13 | measured |
| s2-plan..s2-h5 | build plan with our versions H1-H5: maths, our change, prediction (user comment 22 Nov) | E10/E13 2c, Notes 3 and 5 | proposals, not run |
| s2-traps | blind delay test (eval_policy_dhav1w.py:463 + RealRobot.action lines 86-88); slip = omega r - v_c; motor needs saturation; ridge beats NN on calf torque use; spread scale c_k = sqrt(mean z^2) | stage2_state report section 4 | found 21 Nov; fixes not run |

## Open (user decides; not pushed)
- O6: which guesses to keep.
- Offline checks on saved E13 data (Kaggle): spread scale, bootstrap, motor by saturation, slip baseline, push classifier, recipe.
- New collect: delay cue fix (a_sent in frame cols 41-56), commands to 8 m/s.
| s2-h1m, s2-h1c, s2-h1l (22 Nov) | H1 = stage 1 layers tested through stage 2: scaled 1,200 inputs -> 256 -> 128 -> 2K; K = 18 -> 344,996 weights; Gaussian NLL for amounts, Bernoulli for contact/push (proposal); c_k calibration; code plan 6 steps (sense, dataset, guesser, train, evaluate, Kaggle run); checkpoint = weights + scalers + c_k + config + data hash + commit; limits: fixed fades, no time order, unobservables, single driver (F3v7); falsifiable prediction: >= plain 50 frames on half the guesses, coverage 68 +- 5 % after c_k | this session | plan, not run |
| s2-net, s2-data, s2-rand, s2-kind (22 Nov) | architecture; collect (MuJoCo + driver) vs fit (offline); E13 world draws; ridge vs MLP evidence | stage2a_identify.py, _scene_load.py, E13 JSON | explanation, no new runs |
| s2-data, s2-rand, s2-targets, s2-h1c (22 Nov, update to Worlds standard) | data collection on p(w) (max entropy, widest ranges) and speed-biased p(c|w) to 8 m/s, new command every 2-6 s, several drivers (fast, stair, 1700) with falls flagged, errors on in half; proposal 2,000 episodes (~2.9 h on Kaggle 4 CPUs, scaled from E13 800 eps ~70 min); E13-vs-standard table; 9 new truth candidates (c_r, sinkage, per-wheel grip, stickiness, air drag, side slope, drop/step met, command delay with fixed cue, tick period) with keep rule (R2 > 0 on unseen episodes with errors AND a reader); code plan + worlds.py (sampler, test 1e5 draws) + collect.py (E13 collector on the standard, smoke run with OK) | worlds-and-ranges.md, carry-forward.md | proposals; nothing run |
| s2-c1, s2-c2, s2-c3 (22 Nov) | H1 code choices: (1) start fill - eval default copies (eval_policy_dhav1w.py:179) vs sim2sim zeros (sim2sim_mujoco_dhav1w.py:1009), zero-start share after 1 s 13/37/72 % for T 0.5/1/3 s, option C bias-corrected EMA; (2) command/pose in or out - E13 L50 height 0.97 vs 0.79 with command, flag use_cmd; pose commands missing from Worlds list; (3) fade pairs (0.5,1.5) (1,3) (0.25,1) (0.5,3) compared offline | this session | open, user decides |

**23 Nov, modelling the hidden three (thread answer, proposal):** sim: mu logU 0.04-1.6 + patches; s = k_t*V (ln-sd 0.175), tau = clip(PD, +-s tau_max); action queue 0-60 ms (sd 17 ms). Guesser: NLL prior fallback (ln mu sd 1.06); history gives censored lower bounds for mu and s; delay needs fast action changes. Options M1 true-value belief / M2 censored labels / M3 grip margin + torque headroom; score on NLL, calibration split by event seen, bound violations. Not decided.

**23 Nov, metric set for H1 evaluate.py (user request in s2-payload thread):** E13 kept summaries only, so save per sample: mu, sigma, truth, episode id, world vector w, event flags. Log per guess: RMSE, MAE, bias, R2, Pearson, Spearman, error p50/p90/p99/max. Mixing: error covariance and correlation matrix, truth correlation in worlds, partial corr(e_payload | slope, grip), MI(e_payload; slope); test corr != 0 by episode bootstrap 95 % CI, and payload error with slope/grip given. Belief: Gaussian NLL, z mean/var, coverage 1/2 sigma, calibration curve, CRPS, sharpness, KL(z || N(0,1)), KL(posterior || prior). Yes/no: confusion, precision, recall, F1, accuracy vs base rate, ROC-AUC, PR-AUC, Brier, log-loss, ECE. Distances: Mahalanobis d2 ~ chi2_K, Wasserstein-1, train-test feature shift KL/JS. Time: settle time, detection delay, lag. Every number with n episodes, bootstrap CI, slices (terrain family, payload bin, speed bin, event seen/not). User's 'ioc' read as ROC/AUC and 'discande' as distance (to confirm).

**23 Nov, theory + experiment per hidden value (s2-e13 thread, proposal):** method: physics formula, Cramer-Rao bound, one-factor sweep, compare network vs formula vs bound. Payload: dm = sum F_z/(g cos theta) - m0, F = J^-T tau (PD), sweep payload at slope 0/high grip then add slope, grip. Grip: mu_lb = max|F_x|/F_z, tau_w = k_d(w* - w); sweep by event (cruise, brake, turn, probe). Motor: DC curve tau_max = tau_sat(1 - |w|/w_nl) (scripts/_actuator.py:38, wheel 14 N m, 45 rad/s), seen at saturation and top wheel speed; R2(s) vs f_sat. Push: residual change detection (CUSUM/LR), detection rate vs dv, weighted Bernoulli head, PR-AUC. Delay: xcorr(da_sent, dq) peak, sub-frame via (20-d)/20; needs a_sent in frame and action steps. Open fact: s2-traps says the checks run on saved E13 data, but only summary JSONs are local; raw episodes may be in the Kaggle output (check needs OK); page text to correct once known.

**23 Nov DECISION (user, s2-plan thread): H1 design = layered history + H2 time filters on F1 + H5 next-frame summary, outputs mu, sigma per guess (and summary m to Stage 4). H3 (GRU for F3) and H4 (physics features) are with/without switches; runs: H1, H1+H3, H1+H4, H1+H3+H4. Code impact: guesser.py gets a filter bank on F1 and a summary head + next-frame loss; size beyond the 344,996-weight MLP core set in the code discussion. Published v27.**

**23 Nov update (user): H2 and H5 also tested off. All four switches H2-H5 on/off on the H1 core; run design open: 2^4 = 16 factorial (main effects over 8 runs per side, interactions) or 5 one-off runs. Published v28.**

**23 Nov: code choice 1 = option C for F3 (user; reading 'too intuitive to start from C').** F3 = avg/(1-a^n) with count n in reset/push/features. Open: F1/F2 raw fill before n frames exist (frame-0 copies vs zeros + count input). Published v29.

**23 Nov: max-entropy commands (proposal, s2-c2):** c independent of w (I(c;w)=0); frame holds raw c; driver runs u = min(c, v_max(w)); c ~ 0.5 U[6.4,8] + 0.5 U[-2,8] gives P(u >= 0.8 v_max) 58/70/78 % at v_max 8/5/3. Fixes the population leak of the w-speed p(c|w); not finite-sample memorisation (handled by resampling, episodes, split, use_cmd test). Collect.py consequence: recorded cmd != driver's cmd. Open.

| s2-h1v (23 Nov) | H1 confidence and architecture checks: claims vs E13 evidence (stage2a_report_E13_400.json, L50_nocmd MLP vs ridge per guess); layer ablation 7 subsets, permutation dNLL, memory profile vs T*; model rivals ridge/GBT/MLP grid/MDN/H2/H3 under 20 ms | user comment on s2-h1m | proposal, nothing run |

**23 Nov: finding the decay factor (s2-c3, proposal):** A T*_k from measured sigma_k, r_k; B log bank T_i = 0.1*2^i s, i = 0..6, T_eff,k readout (F3 420 inputs, total 1,500); C learned a per channel via forward sensitivity g_t = (s_{t-1} - x_t) + a g_{t-1}. Check T_eff vs T*. Fixed pairs remain the baseline. Open.

**23 Nov DECISION (user): fade length chosen by experiment, not by hand: 7 fits (4 pairs, A, B, C) on the H1 core; order proposal: fades first, winner into the 16 switch runs. Published v33.**

**23 Nov:** s2-h1v layer tests AGREED (user). Cross-attention rival added (learned per-guess query over frame tokens, 89 k weights, 0.28-0.58 M MACs; catches: linear averaging, data hunger). SSM family noted. Rival list a proposal. Published v34.

**23 Nov: Stage 2 code written (design/pipeline/, for the user's review).** Files: sense, worlds, targets, collect, dataset, guesser, rivals, metrics, evaluate, fades, train, experiments, plots, tests/run_tests.py (12/12 pass, no sim, no training). Open in code: raw_fill() (TODO(human)); command mode and hold law (flags); switch design factorial/oneoff (flag); scikit-learn not in pyproject (trees rival only); v_max(w) is a placeholder until Stage 3; params marked "approx" or "off" in worlds.PARAMS (patches by distance, soil sinkage via solref, delays as blends, play/flex in sensing only, Perlin, waves, battery sag not built). Sample graphs: experiments/s2_code_check_2026-11-23/.

## Driver inventory for Stage 2 data (23 Nov, read only: energy-dust GitHub + laptop copies)
Need: many different policies (styles, ranges, training lineages) so the guesser learns physics, not one driver's habits (user, 23 Nov). Every row has deploy.yaml (organisers' evaluator can load it). Ranges = deploy.yaml twist_command.

| Family | Best-documented member(s) | Obs | vx | vy | wz | Notes |
|---|---|---|---|---|---|---|
| CPG hybrid + switch | dark submission f1597e3 | 60x6, stateful | -0.5..7.5 | +-0.5 | +-0.5 | fast+lateral+stair nets in one file; 0 falls on organisers' suite, pushes, field course |
| CPG hybrid nets | dark hybrid_gait fast; F3v7, F3v9*, F3v11* | 60x6, stateful | -0.5..7.0 | +-0.5 | +-0.5 | F3v7 = E13's driver |
| CPG Round-C (part_train) | C_full_s2 (stairs+drops), C_field_s0, C_nostairs, A3_s1 | 60x6, stateful | -0.5..8.0 | +-0.5 | +-0.5 | dark suite 101/101 (C_field_s0); trained at 5 ms physics |
| dhav-r6 lineage | thou-shall-not-fall, thou-shall-climb, thou-shall-not-drift, dark-horse lc5/r6/r8, train_fast, emin round6, GPU_Runner r13w60 sweeps | 60x6, stateful | -0.5..6.0 (6.5) | +-0.5 | +-0.5 | many near-copies; pick 1-2 |
| MLP, no state | design/policies/submission_2026-11-08 (dark cd306c5), dark-alt, router3/4, sia_1106, fast_aux, teacher_v6C | 60x10 | -0.5..7.0 | +-0.5 | +-0.5 (fast_aux wz +-1) | different architecture |
| Aux-PPO | v2_hard_speed, stageA | 60x10 | -0.5..4.5 | +-0.5 | +-1.0 | widest DR (soft contact, patches, delays) |
| Omni / lateral (25-frame) | thou_shall_move_laterally auto8_it1200, dark lateral, RMA rma4_2000, sim2real-policy r10k/c4/d1 | 60x25 | -1.0..2.5 (3.0) | +-1.0 | +-1.5 | auto8 trained with friction 0.04-1.5, pushes 1.2 |
| Turn / side only | deepak_HIM-PPO submission | 60x6 | 0 | +-1.5 | +-2.0 | only one covering our full vy, wz ranges |
| Stair | dark hybrid_gait stair | 60x6 | +-0.67 | +-0.3 | +-0.8 | slow |
| unclear | draco-multi-teacher (vx -1..0.5), himloco-train submission (vx +-0.5, vy/wz +-1), saipipeline1 (no twist block) | | | | | check before use |

Qualification proposal: smoke run on all shortlisted drivers, plots.data_per_driver (falls share, top speed per driver); keep drivers that hold up. Choice: user.

## S2 training, rebuilt: T1 problem + research R0-R10 (24 Nov)

Sources: design/experiments/s2_design_research_2026-11-24/ (prompts, agy/Codex reports in out/, Claude Opus checks in verify/).

## S2 training, rebuilt: research record R0-R10 (24 Nov 2026)

Record for `design/stages/02-feel-the-world.md`. Pages R0-R10 of the Pipeline explainer (ids `s2-r0` ... `s2-r10`)
are the short version; this is the full audit trail.

Inputs: five outside reports in `scratchpad/s2design/out/` (A `A_agy_neon.md`, B `B_agy_hydrogen.md`,
C `C_codex_audit.md`, D `D_agy_neon.md`, E `E_codex_research.md`), checked in `verify/arch.md` (A + E networks),
`verify/inputs.md` (B + E inputs) and `verify/train.md` (C and D). Checks ran against papers (arXiv), maths
(`verify/checks.py`, `verify/count_params.py`, `verify/probe1.py`; numpy/scipy/torch, no simulation, no training)
and the code at commit `a8fcbe4` (`design/pipeline/`). Data facts from
`design/experiments/s2_data_quality_32k/quality.json`. Nothing in the repo was edited.

Verdicts: CONFIRMED (paper, maths or code agrees), REFUTED (one says no), UNCLEAR (not checkable, or two sources
disagree). Only CONFIRMED items are used as facts on the pages. UNCLEAR items are labelled. REFUTED items are kept
here for the record and used on the pages only as "what did not hold". Nothing below is a decision.

Symbols used throughout: dt = 0.02 s (one tick, 50 Hz); n = ticks seen this episode; T or tau = fade/e-folding
time (s); a = exp(-dt/T) keep factor per tick; T_ep = 600 ticks (12 s); C = 60 channels; MAC = multiply-add.

---

### R0 - Research map

| Report | Model | Topic | Checked in | Confirmed | Refuted | Unclear |
|---|---|---|---|---|---|---|
| A | agy gemini-4-neon-high | network memory | arch.md | 31 (A + E) | 1 | 3 |
| E | Codex gpt-6.2-sol high | networks and inputs | arch.md, inputs.md | (with A, B) | | |
| B | agy gemini-4-hydrogen-high | input features | inputs.md | 18 (B + E) | 6 | 3 |
| C | Codex | audit of training code | train.md 1.1-1.2 | 32 | 1 | 3 |
| D | agy neon | training design and plan | train.md 4 | 14 | 4 | 2 |
| **Total** | | | | **95** | **12** | **11** |

Notes on the counts: arch.md claim 9 is counted CONFIRMED (maths) with A's "bug" label refuted inside it; claim 24
is CONFIRMED for A and REFUTED for E's title (the 1 refuted). train.md D6 counted CONFIRMED (scale part) with
"gaming" refuted inside it; D16 CONFIRMED with "probably feature-dependent" refuted inside it.

Five points ranked most important on the page:
1. Comparator scores wrong truth for 38/42 Gaussian heads (train.md 1.1 rank 1; `train.py:390`,
   `evaluate.py:50-73`, `experiments.py:159-160`).
2. Evidence slices empty (rank 2; `train.py:301`, `dataset.py:203, 215`, `evaluate.py:29, 38`).
3. Five labelled "constants" vary in episode: ICC bus_sag 0.487, sinkage 0.551, side_slope 0.588, slope 0.811
   (rank 3; quality.json).
4. No net keeps evidence for seconds except fixed fades: H1 and D exact rows to 45 ticks = 0.90 s
   (`sense.py:166-170`), TCN R = 31 frames = 0.60 s (`nets.py:89`), B slow GRU z0 = 0.99 for all 152 units
   (`nets.py:116-118`), 0.99^500 = 0.00657. Both A and E rank "fast branch + evidence accumulator" first (arch.md 2, 4).
5. Per-guess mean ruled by piled heads via the sigma floor: about 7.5 nats vs 0.80 for an R^2 = 0.8 vx head
   (train.md rank 4; `guesser.py:24`, `train.py:190-197`).

Refuted examples cited on R0: B's triangle filter (inputs R1), D's 60 GB OOM for A-D (D1), D's weight-decay collapse
(D8), E's HIMLoco title (arch 24).

Open: R0.1 accept the scoring rule; R0.2 which of the 11 unclear items to check before reporting.

---

### R1 - Frames and thinning

Confirmed:
- F1 = ages 0..9 ticks (0-0.18 s), F2 = ages 10, 15, ..., 45 (`sense.py:113, 150-152, 166-170`). Oldest row read
  45 ticks = 0.90 s. Rows 46-49 kept, never read (`sense.py:116`). [inputs R2 refutes B's "W = 1.00 s"; E right.]
- 10 raw ticks cover cmd delay 0-3 + obs delay 0-2 = up to 5 ticks, plus 5 ticks of response (inputs §2 item 1).
- F2 point-sampled at 10 Hz, Nyquist 5 Hz; f_alias = |f - 10 round(f/10)|: 6->4, 7->3, 8->2, 12->2, 13->3 Hz
  (inputs C5; `sense.py:152`, no filter).
- 5-tap box has nulls at 10 and 20 Hz, delay 2 ticks = 0.04 s (inputs §2 item 3).
- Start: on tick 1, 17 of 18 F1/F2 rows are fake = 1,020 of 1,080 numbers; mask m_i = 1[age_i < n]
  (`sense.py:157`) (inputs §2 item 18).
- Linear layer h = W x + w_m m cannot multiply mask by row; random fake rows add noise; normalised-zero fill adds 0.
  `fill_zeros` writes raw 0 (`sense.py:218-222`); normalising later `(x - x_m)/x_s` clamp +-10 (`guesser.py:189`),
  so raw 0 -> -x_m/x_s. No train-mean fill exists (`sense.py:234`) (inputs C7).
- `LayeredHistory` and `history_features` default `use_mask=False` (`sense.py:114, 174`); `raw_fill` unseeded
  (`sense.py:31, 34, 49`). Training config defaults `use_mask=True` (`dataset.py:25`), training fills seeded per
  episode (`dataset.py:176-185`). So the unseeded draw affects the robot path (`fill="user"`): two resets on one frame
  differ for the first 0.9 s (inputs C6).
- H1 count = min(n, 50)/50, flat after 1 s (`sense.py:155, 192`); A-D get log(1 + t) (`nets.py:43-46`) (inputs C15).
- `push()` copies the (50, C) buffer each tick: `np.vstack([self.buf[1:], x])` (`sense.py:136`), 3,000 floats per
  tick; a ring index avoids it (inputs C8).

Refuted: triangle [1,2,3,2,1]/9 "-3 dB near 3.6 Hz, > 20 dB at 7-13 Hz" (B §1). Measured: -3 dB at 5.6 Hz;
-4.8 dB at 7 Hz, -6.4 dB at 8 Hz, -10.7 dB at 10 Hz, -21.4 dB at 13 Hz (inputs R1).

Hypotheses (inputs §4 items 3, 4, 5): filtered F2; log n age; normalised-zero fill.
Open: R1.1 F1 length 10/16/25 (E); R1.2 F2 filter; R1.3 fill kind + seeded robot fill; R1.4 H1 age input.

---

### R2 - Running averages and decay functions

Confirmed:
- EMA s_t = a s_{t-1} + (1-a) x_t, a = exp(-dt/T). Bank T = 0.1..6.4 s: a = 0.81873..0.99688, N_eff =
  (1+a)/(1-a) = 10..640, noise std factor sqrt((1-a)/(1+a)) = 0.316..0.040, f_c ~ 1/(2 pi T) = 1.59..0.025 Hz.
  T = 1 s: a = 0.98020, N_eff = 100, factor 0.10, f_c 0.16 Hz. E: ESS of 5 s fade = 49.8 at 1 s, 416.8 at 12 s
  (inputs C1).
- Fixed tau ties write and keep: tau 5 s writes 1 - exp(-0.04) = 0.0392 in 0.2 s, keeps exp(-2) = 0.135 after
  10 s (arch 16). Slip at 2 s through 6.4 s fade keeps exp(-8/6.4) = 0.2865 at 10 s (inputs C18).
- Option C bias-corrected: x_bar = s_n/(1 - a^n), Var = sigma^2 (1-a)/(1+a) (1+a^n)/(1-a^n). T = 6.4 s: n = 1 ->
  sigma^2, n = 10 -> sigma^2/10, n = 50 -> sigma^2/49.9 (12.8x steady), n = 100 -> sigma^2/99 (6.5x). Code
  `sense.py:139-146`, batch `sense.py:189`, torch `nets.py:31-40` (inputs C2, §2 item 5).
- Banks: H1 0.1*2^m s, m = 0..6 (`sense.py:28`); A-D 0.25, 1, 2.5, 5 s (`nets.py:28`). 7 fades x 60 ch = 420 states.
- Adjacent fades on white noise rho = 2 sqrt(T1 T2)/(T1+T2) = 0.943 (sim 0.9432, 0.9428); 0.866 for 1/3 s; 0.80 for
  0.25/1 s (inputs C4). `t_eff_from_bank` sums |W| over all first-layer rows (`fades.py:62`): one T_eff for the
  whole net, weak per-timescale read (inputs C11).
- T* = (sigma^2 dt / 4 r^2)^(1/3) from MSE ~ sigma^2 dt/(2T) + r^2 T^2 (`fades.py:43`). sigma 0.20 m/s, r 0.10 m/s^2
  -> 0.271 s; r 0.01 -> 1.260 s. r -> 0 gives T* -> infinity (inputs C3, arch 17).
- T* breaks: yes/no target switching lambda/s gives r = sqrt(lambda/dt) (sim 14.16 vs 14.14 at lambda = 4), T*
  ~ dt^(2/3); sigma = 0.4 gives 0.016 s, clipped to T_MIN 0.04 s (`fades.py:14, 43`). Correlated noise tau_c << T:
  T* grows by (2 tau_c/dt)^(1/3) = 2.15 (0.1 s) to 3.42 (0.4 s); approximation, gait is periodic (inputs C12).
- Episode mean c_n = c_{n-1} + (x_n - c_{n-1})/n, variance sigma^2/n (sigma^2/600 at 12 s) (inputs §2 item 7).
- Power law (1 + l/T0)^-beta, T0 0.2 s, beta 1: 1/31 at 6 s; 1/T mixture weights c = 0.504, 0.252, ..., 0.008; as a
  fixed sum of fed fades it adds nothing a linear layer cannot form (inputs C16).
- Gamma mu = 0.1: tap k mean delay k dt/mu = 0.2..1.0 s, spread sqrt(k(1-mu))/mu dt = 0.19..0.42 s; pole T 0.19 s;
  Laguerre orthonormal (Gram of L0..L4 at a = 0.9 = identity); recursion l_k[t] = a l_k[t-1] + l_{k-1}[t-1] -
  a l_{k-1}[t] (inputs C13). E's continuous Gamma m = 3, T = 0.5 s -> peak 1.0 s, mean 1.5 s also right.
- HiPPO-LegS c0 = running mean; bilinear from 0: c_k = mean 2k/(2k+1) = 0.667 (k=1), 0.995 (100), 0.9992 (600)
  (inputs C14). HiPPO NeurIPS 2020, arXiv 2008.07669 (inputs C17; LegS matrix entries not shown, unverified).
- Distance fade a_t = exp(-v dt/L), L = 1 m: a = 0.9900 at 0.5 m/s (T_eff 2 s), 0.9608 at 2 m/s, 0.9418 at 3 m/s
  (inputs C16); 6 m/s a = 0.887, T_eff 0.17 s; 8 m/s a = 0.852, T_eff 0.125 s (inputs §2 item 16).

Refuted:
- Laguerre K = 5 "exact same subspace as Gamma": Gamma taps carry z^-1, L0 has a direct term; same pole family
  shifted one tick; minor (inputs R4).
- Haar bands "12.5, 6.25, 3.1, 1.56 Hz": peaks 25, 9.8, 4.7, 2.33 Hz (inputs R5).
- "Sigmoid keep factor saturates near a -> 1": code learns theta = logit(a) (`guesser.py:273`); d ln tau/d theta
  = 0.91 (0.1 s), 0.99 (1 s), 0.998 (6.4 s): already a log-tau parameter (inputs R6).
- `fades.py` "data bug" from subsampling X, Y only (`fades.py:30-32`): sigma and r are separate self-consistent
  statistics; harmless (inputs R3).

Unclear: Legendre-window resolution N/(2 theta) = 4 Hz for theta 1 s, N 8 (B's estimate, not simulated).
Hypotheses (inputs §4 items 1, 8, 9, 10). Open: R2.1 episode mean; R2.2 fade channels; R2.3 T* tool scope.

---

### R3 - Event memories and physics features

Confirmed (maths, inputs §2 items 13-14, arch 20):
- Peak M_t = max(gamma M_{t-1}, e_t), count N_t = N_{t-1} + E_t, recency phi = exp(-delta/tau_ev); tau_ev 0.5 s:
  0.37 at 0.5 s, 0.018 at 2 s. gamma = 1 keeps max grip demand (M2 lower bound) and any glitch.
- Accumulator P_t = P_{t-1} + w_t, b_t = b_{t-1} + w_t y_t, mu = b/P, sigma = P^-1/2 (information-form Gaussian,
  Kalman 1960). Jacobian across quiet ticks = 1; outputs prior before evidence. 100 frames sigma_y 0.2 -> 0.02 if
  independent; 10 correlated frames counted independent give 10x precision (arch 20). Matrix form G = sum w phi phi^T.
  Cost < 5k weights and MAC (arch 4 rank 1).
- Physics channels knee [2,6,10,14] and wheel [3,7,11,15] only, no hip/thigh (`sense.py:66-86`). PHYS per driver
  (`collect.py:714-717`) (inputs C9).
- roll = asin(g_y) with g_y ~ sin phi cos theta: theta 20 deg, phi 10 deg -> 9.39 deg (0.61 deg error); atan2(g_y,
  g_z) removes it (`sense.py:84-85`) (inputs C10).
- H4 gains are nominal per driver from `rt.kp` (collect.py worker), not episode `w["kp"]`: no leak (train.md C#3
  REFUTED as leak).
- Delay lag features EMA_T(a_{t-k} dq_dot_t), k = 0..5: 96 numbers for 16 joints, 24 pooled (inputs §2 item 20).

Unclear:
- U2: wheel force cap 14/0.086 = 162.8 N; 45 x 0.086 = 3.87 m/s (`sense.py:66-67, 81`) arithmetic right, but
  `worlds.py:22` V_TOP = 8 m/s needs omega ~ 93 rad/s; above 45 rad/s the cap is 0 when tau omega > 0, so the
  wheel-force channel reads 0 at race speed. Official no-load speed needs the actuator config.
- U3: pitch = -asin(g_x), roll = asin(g_y) sign convention (`sense.py:85`) not checked against `collect.py`.

Hypotheses (inputs §4 items 2, 6, 7). Open: R3.1 which event memories; R3.2 meaning of y_t (label mode M1/M2/M3);
R3.3 hip/thigh + atan2; R3.4 wheel cap.

---

### R4 - Memory per network family

Confirmed (arch.md):
- Weights A 402,799 / B 400,735 / C 403,205 / D 379,871 (42 Gaussian + 11 yes/no, C = 60) (claim 1).
- All four causal: +5 on every frame from tick 50 changed outputs before tick 50 by 0.0 (claim 2).
- a^n = exp(-n dt/tau): tau 2 s over 6 s 0.0498; tau 20 s over 12 s 0.549; 0.99^500 = 0.00657; 0.999^500 = 0.6064
  (claim 15).
- TCN k = 3, d = 1,2,4,8 (`nets.py:89`): R = 31 frames; 30 lags = 0.60 s. 600 ticks need 9 layers (1 + 2(2^9-1) =
  1023); 8 layers reach 511 frames, 8 x 3 x 144^2 = 497,664 MAC (claims 3-4).
- B: z bias log(99)/2 in both `bias_ih` and `bias_hh` z slices (`nets.py:116-118`), sigmoid(log 99) = 0.99, tau0 =
  100 ticks = 2 s, write 0.01, all 152 units. Fast GRU never reads slow; slow reads [features, fast] (`nets.py:123-124`)
  (claims 7-8).
- C: lam = exp(-dt/tau)^(2/c) (`nets.py:137`); log a_t = -2 r_t dt/tau, c cancels, tau_eff in [tau/2, inf). tau 20 s:
  a 0.9990 (r 0.5), 0.9980 (r 1); write sqrt(1-a^2) 0.045 / 0.063. Griffin same by design ("a^c uniformly between
  0.9 and 0.999", De et al. 2024 Sec. 2.4, arXiv 2402.19427). A's "bug" label REFUTED (claim 9). LRUBlock
  `nets.py:129-154` matches RG-LRU plus width-4 depthwise conv (claim 30).
- C Python loop of 600 steps (`nets.py:149-152`); associative rule (a2,b2)o(a1,b1) = (a2 a1, a2 b1 + b2) allows a scan
  (claim 10).
- `slow_fades` full-length conv 600^2 x 60 x 4 = 86.4M MAC per episode, O(T^2) at deploy (`nets.py:37-40`) (claim 11).
- No dropout in A-D (`guesser.py:58-64`; `nets.py:186, 190`) (claim 12).
- log_age = log(1 + t) grows past 12 s (`nets.py:45-48`); impact UNCLEAR (deploy run length unknown) (claim 13).
- Streaming state floats: A 4,680, B 688, C 1,800 (claim 14).
- Chrono init b_f ~ log U([1, T_max - 1]), b_i = -b_f (Tallec and Ollivier, ICLR 2018, Eq. 16; arXiv 1804.11188);
  log-uniform tau is our variant (claim 29).
- LRU lambda = exp(-exp(nu) + i exp(theta)) with gamma normalisation (Orvieto 2023, arXiv 2303.06349; venue not
  rechecked) (claim 31).

Unclear: claim 34 minGRU/Mamba "do not suffer C's write limit": minGRU z can span (0,1) but write/keep coupled;
Mamba large Delta resets, Delta -> 0 freezes. Claim 33 venues (Mamba COLM 2024, minGRU) not confirmed; arXiv
2312.00752, 2410.01201.

A vs E (arch.md §2): same maths on C; A calls it a bug, E a property; both rank C second; both rank fast branch +
evidence store first. Pi latency in ms (A) has no measurement: UNCLEAR.

Hypotheses: H-store, H-select, H-tau, H-data (arch.md §4 ranks 1-4, with their tests).
Open: R4.1 families in first screen; R4.2 C as built / wider gate; R4.3 B tau spread or LSTM slow cell.

---

### R5 - Attention

Confirmed (arch.md):
- Softmax gap for 50 % weight on 10 of 600 ticks: 10 e^g/(10 e^g + 590) = 0.5, g = ln 59 = 4.08 (claim 18).
- Full causal at t = 600: A 4 layers d 96 = 294,912 + 460,800 = 756k MAC, 1.84 MB cache; E 2 layers d 128 =
  569,344 MAC, 1.17 MiB (claim 19).
- D 4,855,936 MAC per tick (embed 126,720; 2 encoder layers 2 x 1,714,944; cross-attn 586,752; mix 602,112; out MLP
  98,304; heads 12,160), 12.1x A-C (claim 5).
- D no state between ticks (`self.q` fixed, `nets.py:188`); oldest exact row 45 frames (0.90 s, `sense.py:166-170`);
  4 raw EMAs tau <= 5 s (`nets.py:28`) (claim 6).
- Transformer-XL stops gradient on previous segment (Dai et al., ACL 2019) (claim 32).
- Memory-slot form M_t = (1 - g_t) M_{t-1} + g_t Write(M_{t-1}, f_t), y = f + Attn(f, M) (arch §3, checker's summary).
- Causal Swin windows: finite horizon, worse peak-tick cost; lower priority (arch §4, checker's reasoning).
- D tensor 8 x 600 x 22 x 96 x 4 B = 40.6 MB per batch (train.md rank 29).

Caveat: A's "information-theoretic ceiling" too strong; it is a ceiling for this size and training (arch §2).
Hypothesis: H-observe (arch §4 rank 5). Open: R5.1 D; R5.2 full-attention reference; R5.3 robot run length.

---

### R6 - Legged-robot estimators

Confirmed (arch.md claims 22-28):
- RMA, Kumar et al. RSS 2021, arXiv 2107.04034: k = 50 steps = 0.5 s, 2-layer MLP embed to 32, 3-layer 1D CNN,
  z in R^8, adaptation 10 Hz, policy 100 Hz.
- DreamWaQ, arXiv 2301.10602: H = 5; head 1 v_t, head 2 o_{t+1}. 16-D latent UNCLEAR (third-party code only).
- HIMLoco, Long et al., ICLR 2024 poster 19306, arXiv 2312.11460: "Hybrid Internal Model: Learning Agile Legged
  Locomotion with Simulated Robot Response"; H = 5; 16 prototypes; latent R^16; MLP 512-256-128. E's title REFUTED.
- Ji et al. 2022 RA-L, arXiv 2202.05481: estimator MLP [256 x 128] at 100 Hz, joint history t-0.02/-0.04/-0.06 s plus
  2 past targets (~0.06 s); LSTM tried, "could not find meaningful differences".
- Miki et al. 2022 Science Robotics, arXiv 2201.08117: GRU belief encoder with sigmoid gate; decoder reconstructs
  privileged info with the same gate.
- Lee et al. 2024 Science Robotics, arXiv 2405.01792: GRU student policy after Miki.
- LocoFormer, Liu, Pathak, Agarwal, CoRL 2025 (PMLR 305), arXiv 2509.23745: Transformer-XL-style segment cache,
  context over several episodes; a policy, not a calibrated estimator.
- Short-window precedents (DreamWaQ, HIMLoco, Ji) fit fast states only (arch §4 lower priority).

Worked: RMA 0.5 s = 25 of our ticks vs 600 per episode. Hypothesis (page's own): 5-frame MLP baseline.
Open: R6.1 5-frame baseline; R6.2 which citations go to the team report.

---

### R7 - Audit of the training code (Codex C, checked)

Confirmed, ranked by the checker (train.md 1.1):
1. Comparator truth order (C#23, critical): `train.py:390`, `evaluate.py:50-73`, `experiments.py:159-160`; probe:
   slip_FL vs contact_FL, grip vs slip_FL, payload vs slip_FR; 38/42 wrong; mu columns right
   (`experiments.py:161-162`). Fix: save guess_names, index by name, assert truths match.
2. Evidence slices (critical): `train.py:301` events zeros; `dataset.py:203, 215` stride 4; `evaluate.py:29`
   `np.maximum.accumulate`; age split only at 1 s (`evaluate.py:38`).
3. Changing constants (C#6, high): see R8.
4. Piled-head score (C#20 + D-B6, high): see R9.
5. predict() raw p (C#14 = D-B3, high): `guesser.py:221`; shift only on test (`train.py:233-236`); w = 9, p 0.1 ->
   0.50; `logit_shift` outside state dict (`train.py:240`). Fix: buffer + sigmoid(logit + shift).
6. Memory (C#30, high): raw 17.41M ticks ~14.4 GB + copy (`dataset.py:82-84`); H1 X 4.35M x 1,218 x 4 B = 21.2 GB
   (16.3 pre-cut) + copy (`dataset.py:225`), device (`train.py:102-103`); A-D ~9.3 GB padded (`train.py:135-136`);
   legacy f12 75 GB.
7. Cache key (C#5): first 1 MiB hashed (`dataset.py:73`), no sidecars/worlds.npz, no code version (`train.py:63-67`).
8. Fall tags: none; `_bad` joins fall and blow-up (`dataset.py:92-95`); 11,177 falls, 129 blow-ups.
9. fall within H: only aux `fall` (`targets.py:33`).
10. No reset()/step() (`nets.py:95, 120, 166, 193`). 11. Parity tests only for sense (`tests/run_tests.py:48-78`).
12. Random split by episode (`dataset.py:103-109`); fall rate 6.5 % (lateral_auto8) to 63 % (dark_submission).
13. H1 stride 4 vs sequences every tick (`dataset.py:203`, `train.py:107`); 600 cap (`train.py:31`); H5 on for H1,
    off for A-D (`experiments.py:115-116`); `H1_noH5` control exists.
14. Row weighting (C#19 + D-B9): 0.357 vs 1.0 kg example; survivors 600 ticks vs falls mean 238.5 ticks, ratio 2.52.
15. H5 NaN x 0 (C#16): `guesser.py:363`; last kept row target = cut frame (`dataset.py:210-213`); scaler fit on
    masked rows (`train.py:101`, `guesser.py:158-159`). Trigger rate unknown.
16. Legacy seq no mask (C#13): `dataset.py:246`, `train.py:111`; A-D configs carry unused fill/fades
    (`experiments.py:113-116`); `episode_started` true for 10 identical frames (`sense.py:237-241`).
17. Report prior and KL label (C#24): `train.py:369-374`, `dataset.py:124`, `metrics.py:76-77`; KL +4.5 vs true
    gain -4.5 example.
18. Command clip leak (C#22): frame records raw c, driver sees clip(u), v_max = 8 min(1, V/kt) (`worlds.py:166-168,
    289`); harm unclear.
19. H1 oldest lag 0.9 s, no dropout (C#21). 20. M2/M3 keep head name (C#7, `dataset.py:116-127`).
21. "seen" uses truth tick; pose_cmd stays delayed (C#8). 22. push_recent one tick early (C#11).
23. tau vs limit one substep apart (C#10; `eval_policy_dhav1w.py:336-344`). 24. loop rate +-0.30
    (`worlds.py:99`), 14 ms -> 857 ticks, cap keeps 8.4 s; tick_s nominal on 98 % (C#9).
25-29. Ties in AP, NaN masks (`metrics.py:39-43`, `evaluate.py:103`); settle tolerance and lag units
    (`evaluate.py:59`, `metrics.py:243-255`, `baselines.py:47-56`); se = 0 and K = 1 (`evaluate.py:158`,
    `metrics.py:182, 137`); MDN val vs test (`guesser.py:376-379, 88-90, 217-221`); slow_fades 691M MAC per batch.
30. Test report written every run (`train.py:375-391`); guard logs test outliers (`train.py:317-325`).
31. Post-cut label check (`train.py:48-49`, `:191`). 32. tstar before dropping heads (`train.py:40-41` vs `48-53`,
    `fades.py:21-28, 42-55`).

Refuted: C#3 H4 privileged leak; D1 60 GB OOM for A-D (`with_f12=False`, `train.py:107`, `dataset.py:248-249`).
Unclear: C#1 duplicate worlds (seeds 90000, 90001, ... differ; not ruled out); C#2 phys/names overwritten
(`dataset.py:68, 79-81`; one assert settles); C#15 NaN in EMA (`lfilter` probe; no NaN shown pre-cut).
Open: R7.1 fix order; R7.2 re-score old runs or start clean; R7.3 validation-only ranking.

---

### R8 - Data processing before training

Confirmed (train.md §2 and rank 3):
- ICC from 32k: slope 0.811 (6,664 episodes vary), side_slope 0.588, sinkage 0.551 (29,001 vary), bus_sag 0.487
  (all vary), resistance 0.9999, grip 0.9955 (207 vary). slope = atan(-(n_ter . heading)/n_ter[2]) per tick
  (collect.py `truths`).
- push_recent: 3,147 worlds push_count > 0, 512 push_dv > 0, plus 921 kicked starts (start == 3, t < 0.7 s); ~2/3
  false (`DISCUSSION_LOG.md:1362`; D16). drop_recent > 5 cm: 393 of 3,629 worlds (threshold open).
- fall_within_H: 1 if 0 < t_fall - t <= H; 0 if [t, t+H] seen without fall; NaN if censored. Cut at first tilt or
  low-height fall; 129 blow-ups cut, no label. H 0.5 and 1 s as two heads. Base rates 2.1 % / 4.3 % (D15) UNCLEAR.
- Steps in order: cache key + LOADER_VERSION; schema asserts over 16 folders, phys per (folder, driver); push relabel;
  per-head constant vs state; full-rate tags before stride; fall labels; finite-value scan + nanmean/nanstd on
  pre-cut train rows; H5 scalers on has_nxt + finite, `where` mask; second split (held-out driver/gait family);
  memory-map by episode.
- Normalising z = clamp((x - x_m)/x_s, +-10) with train-only stats (`dataset.py:172-173`, `guesser.py:189`).
  Example mean -0.98, std 0.05 -> raw 0 maps to +19.6, clamped +10 (illustrative, not measured; inputs §2 item 17).
- Not needed: off-nominal RMS target rescaling (D19 UNCLEAR, optimum unchanged).
Open: R8.1 constant vs state per head; R8.2 drop threshold; R8.3 held-out driver/family; R8.4 normalising kind.

---

### R9 - Losses, weights and calibration

Confirmed (train.md §3, ranks 4-5, D items):
- L_NLL = 0.5 z^2 + log s + 0.5 log 2 pi, log s in [-7, 5] (`guesser.py:24, 349-351`). dL/dmu = -(y - mu)/s^2;
  dL/dlog s = 1 - z^2. Prior NLL 1.419; s = e^-7 nominal head -6.08, gain ~7.5; vx R^2 0.8 gain 0.80; yes/no at 2 %
  max H(0.02) = 0.098. Selection mean over heads (`train.py:190-197`).
- beta-NLL (Seitzer et al., ICLR 2022): L = sg(s^(2 beta))[0.5 z^2 + log s], beta 0.5; dL/dmu = -(y-mu)/s^(2-2beta);
  same best s. Selection must stay plain NLL (`guesser.py:380-382`) (D10).
- Weighted BCE w = clip((1-pi)/pi, 1, 50) (`train.py:126`); best l = logit p + log w (arch 21); correction
  `lg - lw` (`train.py:233-236`) and validation shift (`train.py:146`) right.
- Logit-adjusted BCE: same family with one learned bias (D13 UNCLEAR on gain).
- Spike and slab: p = (1-q) N(y_nom, s_spike^2) + q N(mu_off, s_off^2); mean q mu_off + (1-q) y_nom; variance
  q s_off^2 + q(1-q)(mu_off - y_nom)^2 + (1-q) s_spike^2. Score: log loss of q + off-nominal NLL.
- Head weights (`guesser.py:351, 358, 364`): yes/no 42/11 = 3.82x; use_j 16/42 = 38 % (D5).
- Kendall weighting diverges with negative NLL (log s < -0.92) (D11).
- Episode weight L_const = (1/B) sum_e (1/L_e) sum_t l; row example 0.357 vs 1.0 kg (probe).
- Oversampling tilts prior; exact undo only for a bit: logit p_true = logit p_tilted - log rho_k (D14; its
  pi_k = 0.044 example unsupported, usable_med 12.0 s). P(no off-nominal payload in batch) 0.8975^8 = 0.42 (probe
  0.421; D7); 64 -> 0.001.
- Calibration c_k = sqrt(mean z^2) on validation (`train.py:221-226`), exact ML scale (D12); one z = 50 in 1e4 rows
  adds 0.25. Shrinkage diagnostic Var(mu*)/Var(y) + E[sigma*^2]/Var(y) = 1, slope 1 (D17); round 1c spread 7-37 % ->
  0.005-0.137.
- Optimiser AdamW lr 1e-3, wd 1e-4, ReduceLROnPlateau, patience 10 (`train.py:31, 130-132`).
Refuted: D4 nominal rows outweigh off-nominal 10,000x / clipping zeroes heads (s depends on x; clip scales all);
D6 "gaming"; D8 weight decay collapse (lr x wd = 1e-7 per step, factor 0.990 over 1e5 steps).
Open: R9.1 selection rule / floor / spike-slab; R9.2 group weights; R9.3 calibration bins.

---

### R10 - Experiment matrix

Confirmed as the checker's option set (train.md §5); nothing decided:
- Prerequisites: ranks 1, 2, 5, 7 and data steps 1-6.
- Common: 32k data, same split seed, same tick manifest, current selection rule, per-head gains published; paired
  episode bootstrap of per-head NLL gain on validation; win |diff| > 2 SE over both seeds; test opened at the end.
- Blocks: E0 plumbing (H1_noH5, B_mtgru, 2k episodes, 1 seed, 2 runs); E1 trunk (H1_noH5, A, B, C, D x 2 seeds, 10);
  E2 loss (best 2 x beta-NLL, 2); E3 piled heads (spike-slab, 2); E4 episode weight (1); E5 dropout 0.1 locked across
  time (1); E6 held-out driver, 2 gait families (2); E7 confirm (+1 seed each, 2). Post hoc: calibration by age and
  evidence, Platt, M1/M2/M3 scored against M1, fall H 0.5 vs 1 s as heads. About 22 runs; M2/M3 training +2 if wanted.
- Retention slice: before, just after (0.2-1 s), 4-8 s after with no repeat (D20).
Refuted: D18 "Resolution IV half-fraction, 44 runs, ~10 A100-h" (hand-picked cells, guessed times, ignores broken
comparator and slices).
Not in the matrix yet: arch.md hypotheses H-store, H-select, H-tau, H-observe; inputs.md hypotheses 1-10; 5-frame
baseline (R6). Each would be an E1 arm or later block.
Open: R10.1 E1 arms; R10.2 seeds and win rule; R10.3 which blocks and which cluster; R10.4 train or only score M2/M3.

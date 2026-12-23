# S2 architecture check: A (agy neon) and E (Codex) against papers, maths and nets.py

Date 24 Nov 2026. Inputs: `out/A_agy_neon.md` (A), `out/E_codex_research.md` (E),
`design/pipeline/nets.py`, `design/pipeline/sense.py`, `design/pipeline/guesser.py`.
Nothing in the repo was edited. No training or simulation ran.
One small script, `verify/count_params.py`, built the four nets on random input to count weights,
print gate ranges and test causality (it only builds the nets and runs one forward pass).

Symbols used throughout: dt = 0.02 s (one tick), tau = e-folding time in s, a = exp(-dt/tau) = keep factor per tick,
T = 600 ticks (12 s), C = 60 channels, d = hidden width, MAC = one multiply-add.

---

## 1. Verified claims

Verdicts: CONFIRMED = paper, maths or code agrees. REFUTED = it does not. UNCLEAR = not checkable, or sources disagree.

### 1a. Claims about our nets.py

| # | Claim (who) | Verdict | Evidence |
|---|---|---|---|
| 1 | Weights: A 402.8k, B 400.7k, C 403.2k, D 379.9k (A) | CONFIRMED | count_params.py prints 402,799 / 400,735 / 403,205 / 379,871 (42 Gaussian + 11 yes/no heads, C = 60). |
| 2 | All four nets are causal (A, E) | CONFIRMED | I added +5 to every frame from tick 50 on. Outputs before tick 50 changed by 0.0 for all four nets. |
| 3 | TCN receptive field: 31 frames. That is 0.62 s counted as frames (A) or 0.60 s counted as past lag (E) | CONFIRMED (both right) | nets.py:89, k = 3, dilations 1, 2, 4, 8. R = 1 + (k-1)(1+2+4+8) = 31 frames. 30 lags x 0.02 s = 0.60 s. |
| 4 | Covering 600 ticks with k = 3 needs 9 dilated layers (A). 8 layers at width 144 reach 511 frames for about 498k MAC (E) | CONFIRMED | 1 + 2(2^8 - 1) = 511 < 600. 1 + 2(2^9 - 1) = 1023. 8 x 3 x 144^2 = 497,664 MAC. |
| 5 | D costs about 4.86M MAC per tick, about 12x A-C. The two self-attention layers alone cost 3.43M (A, E) | CONFIRMED | Count by layer (d = 96, 22 tokens): token embedding 126,720. Two encoder layers 2 x 1,714,944. Cross-attention 586,752. Mix layer 602,112. Out MLP 98,304. Heads 12,160. Total 4,855,936. A-C cost about 0.40M each, so D is 12.1x. |
| 6 | D keeps no state between ticks. Its oldest exact row is 45 frames back (0.90 s). Beyond that it has only 4 raw EMAs, tau <= 5 s (A, E) | CONFIRMED | nets.py:188, `self.q` is a fixed learned parameter, reset every tick. sense.py:166-170 gives ages 0..9 and 10, 15, ..., 45 frames. FADES_S (nets.py:28) = 0.25 to 5 s. |
| 7 | B: every slow-GRU unit starts at keep z0 = 0.99, so tau0 = 100 ticks = 2 s. The write weight 1 - z0 = 0.01 (A, E) | CONFIRMED | nets.py:116-118 puts log(99)/2 into both the z slices `bias_ih` and `bias_hh` (PyTorch order r, z, n). sigmoid(log 99) = 0.99. The same value fills all 152 units. |
| 8 | B: the fast GRU never reads the slow state. The slow GRU reads [features, fast state] on every tick (A, E) | CONFIRMED | nets.py:123-124. |
| 9 | C: `c_gate` = 8 cancels out at init. The gate can at most halve a unit's tau. A 20 s unit is limited to a >= 0.998, so its write per tick is <= 0.063 (A) | Maths CONFIRMED. A's label "bug" REFUTED | nets.py:137 sets lam = exp(-dt/tau)^(2/c). So log a_t = c r_t log lam = -2 r_t dt/tau, with r_t in (0,1). c drops out, and tau_eff lies in [tau/2, infinity). count_params.py: tau = 20 s gives a = 0.9990 at r = 0.5 and 0.9980 at r = 1. The write sqrt(1-a^2) is 0.045 at r = 0.5 and 0.063 at r = 1. Griffin has the same limit, by design: "a^c is uniformly distributed between 0.9 and 0.999" at init (De et al. 2024, Sec. 2.4). Our slowest unit at r = 1 (0.998) sits inside Griffin's range. It is a design property to measure, not a code error. E describes it neutrally (write about 0.045). |
| 10 | C trains with a Python loop of 600 dependent steps per block. Its update h = a h + v allows an associative (parallel) scan (A, E) | CONFIRMED | nets.py:149-152. The rule (a2, b2) o (a1, b1) = (a2 a1, a2 b1 + b2) is associative. |
| 11 | `slow_fades` is a full-length convolution: 600^2 x 60 x 4 = 86.4M MAC per episode. Run as-is at deploy it is O(T^2). Streaming needs 240 recursive updates per tick instead (A, E) | CONFIRMED | nets.py:37-40. The kernel length is T. The arithmetic checks out. |
| 12 | None of A-D has dropout (A) | CONFIRMED | guesser.py:58-64 `mlp` has only Linear and activation layers. nets.py:186 and 190 set `dropout=0.0`. Round 1c named missing dropout as one cause of failure. |
| 13 | `log_age` = log(1 + t) keeps growing past 12 s, so a robot run longer than training sees values it never trained on (A) | CONFIRMED (code). Whether it matters is UNCLEAR | nets.py:45-48. The real run length on the evaluator is not stated in problem.md. |
| 14 | Streaming state in floats: A 4,680, B 688, C 1,800 (A, E) | CONFIRMED | A: 2(1+2+4+8) x 144 = 4,320 conv buffer, + 120 derivative buffer, + 240 EMA. B: 152 + 152 recurrent, + 4 x 96 conv buffer. C: 3 x 150 recurrent, + 3 x 3 x 150 depthwise buffer. |

### 1b. Maths claims

| # | Claim (who) | Verdict | Evidence |
|---|---|---|---|
| 15 | Direct retention over n ticks is a^n = exp(-n dt/tau). Examples: tau 2 s over 6 s gives 0.050. tau 20 s over 12 s gives 0.549. 0.99^500 = 0.0066. 0.999^500 = 0.606 (A, E) | CONFIRMED | exp(-3) = 0.0498, exp(-0.6) = 0.549, 0.99^500 = 0.00657, 0.999^500 = 0.6064. |
| 16 | One fixed EMA cannot both write fast and keep long. tau 5 s writes 3.9 % in 0.2 s and keeps 13.5 % after 10 s (A) | CONFIRMED | 1 - exp(-0.04) = 0.0392. exp(-2) = 0.135. A fixed tau ties the two together. Selective gates, or an accumulator with a = 1, break that tie. |
| 17 | T* = (sigma^2 dt / 4 r^2)^(1/3), from MSE(T) ~ sigma^2 dt/(2T) + r^2 T^2 (A, E). sigma = noise std, r = drift rate in units/s | CONFIRMED | EMA noise variance is sigma^2 (1-a)/(1+a) ~ sigma^2 dt/(2T). Lag ~ T, so bias^2 = r^2 T^2. Setting dMSE/dT = 0 gives T^3 = sigma^2 dt/(4 r^2). E's example sigma = 0.2 m/s, r = 0.1 m/s^2 gives T* = 0.27 s. As r -> 0, T* -> infinity, so the formula has nothing to say about constants (both say this). |
| 18 | Softmax needs a logit gap of ln(590/10) = 4.1 to put 50 % weight on 10 slip ticks among 600 (A) | CONFIRMED | 10 e^g / (10 e^g + 590) = 0.5 gives e^g = 59, so g = 4.08. |
| 19 | Full causal attention at t = 600: 4 layers, d = 96 costs 756k MAC with a 1.84 MB cache (A). 2 layers, d = 128 costs 569k MAC with a 1.17 MiB cache (E) | CONFIRMED (two different configs) | A: 4(4 x 96^2 + 2 x 96 x 192) + 4 x 2 x 600 x 96 = 294,912 + 460,800. E: 2(4 x 128^2 + 2 x 128 x 256 + 2 x 600 x 128) = 569,344. Either is far cheaper per tick than D. Cost and cache grow with run length. |
| 20 | Precision accumulator: P_t = P_{t-1} + w_t, b_t = b_{t-1} + w_t y_t, mu = b/P, sigma = P^(-1/2). Its Jacobian across quiet ticks is exactly 1 (A, E). Both warn that correlated frames inside one event make it overconfident | CONFIRMED | Standard information-form Gaussian update (Kalman 1960). With w_t = 0, P and b do not change. The overconfidence warning holds: 10 correlated frames counted as independent give 10x the precision. |
| 21 | The weighted-BCE fix logit - log w is correct for a constant positive-class weight w (E) | CONFIRMED | The weighted optimum is p_w = w p/(w p + 1 - p), so logit p_w = logit p + log w. |

### 1c. Paper facts

| # | Claim (who) | Verdict | Evidence |
|---|---|---|---|
| 22 | RMA (Kumar et al., RSS 2021): a 1D CNN reads the last 50 state-action steps (0.5 s) and outputs an 8-D extrinsics vector z. Policy at 100 Hz, adaptation at 10 Hz (A, E) | CONFIRMED | arXiv 2107.04034: "k = 50 ... corresponds to 0.5s". Each step is embedded to 32 dims by a 2-layer MLP, then a 3-layer 1D CNN. z_t in R^8. Adaptation runs at 10 Hz, policy at 100 Hz. |
| 23 | DreamWaQ: history H = 5 frames. One head estimates v_t, the other reconstructs o_{t+1}. 16-D latent (A) | H = 5 and o_{t+1} CONFIRMED. 16-D UNCLEAR | arXiv 2301.10602: "we use H=5". "The first head estimates vt, whereas the second reconstructs ot+1". The 16-D latent appears only in a third-party implementation. |
| 24 | HIMLoco: Long et al., ICLR 2024. H = 5, SwAV-style contrastive loss plus velocity regression (A). E did not know the title and guessed "...Robust Quadrupedal Locomotion" | A CONFIRMED. E's title REFUTED | Real title: "Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response", ICLR 2024 poster 19306, arXiv 2312.11460. "H is set as 5 by default". 16 prototypes, latent in R^16, MLP 512-256-128. |
| 25 | Ji et al. 2022 (RA-L): feedforward estimator trained alongside the policy; outputs velocity, foot height, contact. A was unsure of the history | CONFIRMED, with details | arXiv 2202.05481: estimator MLP [256 x 128] at 100 Hz. Joint history at t-0.02, -0.04, -0.06 s plus 2 past targets, so about 0.06 s of memory. The authors also trained an LSTM and "could not find meaningful differences". |
| 26 | Miki et al. 2022 (Science Robotics): GRU belief encoder with a sigmoid attention gate, and a decoder that reconstructs privileged information (A, E) | CONFIRMED | arXiv 2201.08117 and the project page. The decoder reuses the same gate. |
| 27 | Lee et al. 2024 (Science Robotics, wheeled-legged): GRU student policy (A) | CONFIRMED | arXiv 2405.01792: "the low-level student policy was based on the GRU ... architecture by Miki et al." |
| 28 | LocoFormer: A says Liu et al., long context, Transformer-XL style. E could not identify it | A CONFIRMED | Liu, Pathak, Agarwal, "LocoFormer: Generalist Locomotion via Long-context Adaptation", CoRL 2025 (PMLR 305), arXiv 2509.23745. A segment cache in the style of Transformer-XL, with context spanning several episodes. It is a policy, not a calibrated estimator. |
| 29 | Chrono init (Tallec and Ollivier, ICLR 2018): b_f ~ log U([1, T_max - 1]), b_i = -b_f (A, E) | CONFIRMED | Paper Eq. 16, "Published as a conference paper at ICLR 2018". The paper samples uniformly. Log-uniform, as A suggests, is our own variant. |
| 30 | Griffin RG-LRU: a_t = a^(c r_t), c = 8, write sqrt(1 - a_t^2) (i_t x_t) (A, E) | CONFIRMED | arXiv 2402.19427, Sec. 2.4. Our LRUBlock (nets.py:129-154) matches it, plus a depthwise conv of width 4 (as in Griffin's block). |
| 31 | LRU (Orvieto et al. 2023): lambda = exp(-exp(nu) + i exp(theta)), with gamma normalisation (A, E) | CONFIRMED | arXiv 2303.06349 states the exponential parameterisation "decouples magnitude and oscillation" and "the gamma parameter ... scale[s] the input". The ICML 2023 venue was not rechecked. |
| 32 | Transformer-XL detaches the cache, so a late loss cannot train an early write across segments (A, E) | CONFIRMED | Dai et al., ACL 2019, SG(.) on the previous segment's hidden states. |
| 33 | Venues: Mamba at COLM 2024 (A, E). minGRU "possibly ICLR 2025" (A) or a 2024 preprint (E) | UNCLEAR | Search found only the arXiv listings (2312.00752; 2410.01201 v1 "under review"). Neither venue affects a design choice. |
| 34 | minGRU and Mamba "do NOT suffer" C's write limit (A) | UNCLEAR (partly true) | minGRU: h = (1 - z) h + z h~, and z = sigmoid(W u) can swing over the whole range (0,1), so a full event write is possible. But write and keep are still coupled (z vs 1 - z), as in a GRU. E notes the input-only gate cannot see stored evidence. For Mamba, a large Delta resets the state, and Delta -> 0 freezes it with zero write. The real difference from C is how wide the gate's range is, not whether gates exist. |

Score: 31 confirmed (some with caveats), 1 refuted (E's HIMLoco title; A's "bug" label on C is counted inside claim 9), 3 unclear (DreamWaQ 16-D, venues, minGRU/Mamba vs C).

---

## 2. Where A and E disagree

| Point | A | E | Check |
|---|---|---|---|
| C's slow-unit write limit | Calls it an "algebraic bug/trap" and wants it fixed before any benchmark | Calls it a property. Wants retention and write logged around events, and C tested as built | The maths is the same in both. Griffin uses the same limit on purpose. Whether it hurts is an experiment question. |
| C's ranking | #2, only after the fix, with Mamba as an alternative | #2 as built, then with event inputs, then with an accumulator | Both put C second. |
| B's alternatives | MTLSTM with chrono init and slow-to-fast feedback | Spread timescales. LSTM or minGRU only if writing turns out to be the limit | Same direction. A adds the feedback path. |
| Full causal transformer | Rank 4, as an "oracle" ceiling | A test of whether old-event retrieval is valuable | Same role. A's "information-theoretic ceiling" is too strong: it is a ceiling only for this model size and training. |
| HIMLoco, LocoFormer, Ji 2022 | Gave titles and details (mostly right) | Marked them unverified | A's citations check out (claims 24, 25, 28). |
| Pi latency in ms | Gives ms ranges | Says unmeasured | No measurement exists. Treat every ms figure as UNCLEAR until we profile on the board. |

Both rank the same design first: a fast branch plus an explicit episode evidence store.

---

## 3. How each family remembers (3-5 lines each)

**MLP on stacked frames (H1).** It stores a fixed list of past frames plus a few raw EMAs. A frame older than the oldest lag (45 frames, 0.90 s) has no effect at all.
Key equation: u_t = [x_{t-l_1}, ..., x_{t-l_K}, EMA_1(x)_t, ...], y_t = MLP(u_t).
Gradients reach only the gathered frames. Training never needs a sequence.

**TCN / 1D CNN (A).** It stores ring buffers of past features, one per layer.
Key equation: y_t = b + sum_{i<k} W_i h_{t - i d}, with receptive field R = 1 + sum_l (k_l - 1) d_l frames.
The memory is finite: anything older than R - 1 ticks has exactly zero effect, and gradients stop there too. This fits short lags (delays of 0-3 ticks, slip onset).

**Fixed EMA bank (inside A, D, H1).** Each channel keeps one number per fade.
Key equation: s_t = a s_{t-1} + (1 - a) x_t, a = exp(-dt/T).
A fixed a ties write speed to forgetting (claim 16). Averaging raw channels also mixes informative ticks with routine gait ticks.

**GRU / LSTM (B).** The state is a dense vector, updated through gates that depend on the input and on the state itself.
GRU: h_t = z_t h_{t-1} + (1 - z_t) n_t, so keeping and writing are tied.
LSTM: c_t = f_t c_{t-1} + i_t g_t, with separate forget and write gates.
The gradient along the direct path is the product of z_t (or f_t), so it fades with the gate's timescale (claim 15).

**Diagonal linear recurrence, LTI (S4, S5, LRU).** Each mode decays (and may oscillate) at its own fixed rate, the same at every tick.
Key equation: h_t = Lambda h_{t-1} + gamma B u_t, Lambda diagonal, |lambda| < 1.
It cannot choose to ignore routine ticks: every tick writes. Complex modes suit periodic gait signals. Training can use a parallel scan.

**Selective linear recurrence (RG-LRU in C, Mamba, minGRU).** The decay and the write depend on the current input, per channel.
RG-LRU: h_t = a_t h_{t-1} + sqrt(1 - a_t^2)(i_t u_t), a_t = lam^(c r_t).
Mamba: h_t = exp(Delta_t A) h_{t-1} + Delta_t B_t u_t.
On quiet ticks it can hold (a_t -> 1, write -> 0). On an event it can write. How far a_t can move sets how fast a slow unit can write (claim 9).

**Attention (full, windowed, XL, D tokens).** It stores past items themselves (keys and values) and reads them by content.
Key equation: o_t = sum_s softmax_s(q_t . k_s / sqrt(d_k)) v_s.
Full attention keeps everything and gives a one-hop gradient to any old tick. But the cache grows with run time, and a rare event must win the softmax (claim 18). A window forgets exactly at its edge, like a TCN. Transformer-XL keeps old values but detaches their gradient (claim 32). D attends only within its 22 tokens, about 0.9 s of exact rows plus EMAs.

**Memory slots and cross-attention (RMT, Perceiver-style, recurrent latents).** It keeps K slot vectors that are written by attention or gates, and a fast query reads them every tick.
Key equation: M_t = (1 - g_t) M_{t-1} + g_t Write(M_{t-1}, f_t); y_t = f_t + Attn(f_t, M_t).
It lasts as long as the gate g_t stays near 0. Its value is having separate slots for separate constants.

**Explicit evidence accumulator (proposed by both).** Each constant keeps two numbers: precision P and the weighted sum b.
Key equation: P_t = P_{t-1} + w_t, b_t = b_{t-1} + w_t y_t, mu_t = b_t/P_t, sigma_t = P_t^(-1/2), with w_t >= 0 learned from fast features.
With w_t = 0 nothing changes, so it never forgets inside an episode and the gradient is exactly 1. Before any evidence it outputs the prior. Risks: correlated frames make it overconfident, and a false event stays for the whole episode.

---

## 4. Ranked shortlist for discussion (each tests one hypothesis)

This order comes from the checked facts above. It is not a decision. The user picks the designs after discussion and experiments.

1. **Fast branch (A's TCN, or a small GRU) plus a per-constant evidence accumulator.** Give it support or count features and a cap per event. Cost: under 5k extra weights and MAC.
   *Hypothesis H-store:* constants stay at the prior because no part of the net keeps evidence for seconds. A store that does not decay will keep the NLL gain flat as time since the first slip or saturation grows.
   *Test:* A vs A + accumulator. Plot NLL gain against time since the last informative event, and check 68 % coverage before and after the event (to catch overconfidence).
2. **C (gated diagonal recurrence) as built, then C with a wider gate range for slow units.**
   *Hypothesis H-select:* learned selective retention is enough. The slow-unit write limit (at most 0.063 per tick for a 20 s unit) either is or is not what holds it back.
   *Test:* log a_t and the write sqrt(1 - a_t^2) i_t around events. Compare late-constant NLL on episodes with one early event followed by a quiet suffix. Run once with the Python loop replaced by a scan, for speed only.
3. **B with spread timescales.** Use log-uniform chrono-style tau0 from 0.2 to 20 s, compared with today's single 2 s value. Optionally use an LSTM slow cell.
   *Hypothesis H-tau:* the single 2 s timescale (0.99^500 = 0.0066) limits late constants. Spreading the timescales costs no MAC.
   *Test:* same seeds and full 600-tick training. Compare late NLL, then rerun with a 128-tick gradient horizon.
4. **Baselines: corrected H1 and plain A.**
   *Hypothesis H-data:* the round 1c failure came mostly from data and loss fixes (worlds, dropout, early stop, BCE, mask), not from architecture.
   *Test:* same split and losses. If H1 gains a lot, the gap left for memory models is smaller.
5. **Full causal attention over the episode (2 layers, d = 128, 600-tick cache) as an offline reference.** Cost 0.57M MAC and 1.17 MiB at t = 600 (claim 19).
   *Hypothesis H-observe:* if even direct retrieval of every past frame gains nothing on a constant, then that constant cannot be seen in the 60 inputs. The fix then lies in data or labels, not in memory.
   *Test:* NLL gain per constant against ranks 1-3, split before and after the event.

Lower priority, with the reason: D as written (12x the cost, no memory past 0.9 s plus raw EMAs, claims 5-6); Transformer-XL (gradient detached); causal Swin windows (finite horizon, worse peak-tick cost); short-window precedents such as DreamWaQ, HIMLoco and Ji 2022 (5 frames or 0.06 s; good for fast states only). A recurrent slot memory makes sense only if ranks 1-3 show one constant's update disturbing another.

Open items no model settled: Pi latency is unmeasured. The deploy run length matters for log_age and the attention cache. Label mode M1/M2/M3 decides what the accumulator's y_t should mean.

Sources: arXiv 2402.19427 (Griffin), 2107.04034 (RMA), 2301.10602 (DreamWaQ), 2312.11460 (HIMLoco),
2202.05481 (Ji 2022), 2201.08117 (Miki 2022), 2405.01792 (Lee 2024), 2509.23745 (LocoFormer),
1804.11188 (Chrono), 2303.06349 (LRU), 2312.00752 (Mamba), 2410.01201 (minGRU).

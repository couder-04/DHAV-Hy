### 1. Failure Modes No Test in the Plan Catches

- **FM-1 | Critical | Piled-head $\sigma$-floor hijacking of model selection (Defect #4)**
  - *Scenario*: Arm B memorizes the nominal pile (77–98% of rows) on 10 constants, drives $\log \sigma \to -7$ (+7.5 nats/head), and wins E1's mean-over-heads rule even while `vx`, `fall_within_H`, and off-nominal `grip` regress by 0.2 nats.
  - *Test to add*: **Inputs**: Val predictions of candidate vs baseline. **Procedure**: Split every constant head into nominal ($|y - y_{\text{nom}}| \le \epsilon$) vs off-nominal rows; compute mean NLL gain separately on (i) nominal rows, (ii) off-nominal rows, (iii) fast states, (iv) events; compute share of total mean gain contributed by top-3 heads. **Pass rule**: Top-3 heads contribute $< 35\%$ of total gain; off-nominal constant gain, fast-state gain, and event gain each $\ge \text{baseline} - 0.01$ nats.

- **FM-2 | Critical | Closed-loop shortcut feedback runaway (Defect #18 + S3)**
  - *Scenario*: S2 learns `motor` from the discrepancy between raw `cmd` and driver-clipped `last_action` ($v_{\max}(w)$). On the robot, S3 clips `cmd` using *S2's own* `motor`/`grip` estimate: a transient low estimate causes S3 to cap speed, which S2 reads as a weak motor, driving $\hat{\mu}_{\text{motor}} \downarrow$ and $\hat{\sigma} \to 0$ in a self-fulfilling lock-in. Neither open-loop L7 nor task-only L9 isolates this.
  - *Test to add*: **Inputs**: 200 val episodes in sim with S3 active, plus 200 counterfactual episodes where the driver's command cap is randomized independently of true `motor` ($v_{\text{cap}} \sim U[0.3, 1.0]\,v_{\max}$). **Procedure**: (a) Compare offline `motor` NLL gain on counterfactual vs standard episodes; (b) run closed-loop S2+S3+S4 while injecting a 1 s forced low-`motor` bias ($-0.4$) into S3's read of S2 at $t=3\text{ s}$, then release. **Pass rule**: (a) Counterfactual off-nominal `motor` $R^2 \ge 0.70 \times$ standard $R^2$; (b) after perturbation release, $|\hat{\mu}_{\text{motor}} - \mu_{\text{true}}|$ recovers to $< 0.10$ within $2.0\text{ s}$ on $\ge 90\%$ of episodes.

- **FM-3 | Critical | Exported S2→S3/S4/S5 interface contract mismatch (Defects #1, #5)**
  - *Scenario*: L8.1 exports `net.forward()` and confirms parity with PyTorch `forward()`, passing completely—while the exported artifact omits `to_units()`, `logit_shift`, input scalers, or head-name ordering, feeding S3/S5 standardized units, wrong columns, or biased $p=0.50$ instead of $0.10$.
  - *Test to add*: **Inputs**: Exported ONNX/TorchScript artifact, frozen schema JSON (`head_names`, `units`, `is_prob`), 100 real val episodes. **Procedure**: Feed *raw unscaled* 60-float frames tick-by-tick through the exact runtime wrapper used by S3/S4/S5; compare named physical outputs against reference `predict()` and ground truth. **Pass rule**: Exact head-name set match; $\max |\Delta| < 10^{-4}$ vs `predict()` in physical units; per-boolean-head $|\bar{p} - \bar{y}| < \max(0.01, 0.15\bar{y})$.

- **FM-4 | High | Survival-bias shortcut via `age` at $t > 4\text{ s}$**
  - *Scenario*: Because 38.5% of episodes fall (median 4.0 s, driven by delays), surviving past 6 s strongly predicts nominal delay/grip. S2 uses `age` to drift beliefs toward nominal at $t > 6\text{ s}$. It passes L5 and L7.5 ("no blow-up"), then blinds a stronger S4 policy that actually survives past 6 s on high-delay/low-grip worlds.
  - *Test to add*: **Inputs**: 200 simulated 20 s episodes on hard off-nominal worlds (`obs_delay=40 ms`, `grip=0.25`, `payload=+high`) driven by a slow/safe policy that does not fall. **Procedure**: Evaluate NLL gain and bias $(\hat{\mu} - y)$ on $t \in [2, 6]\text{ s}$ vs $t \in [12, 20]\text{ s}$; also re-score val with `age` frozen at $t=1\text{ s}$ vs true `age`. **Pass rule**: Late-window ($12\text{--}20\text{ s}$) bias $|\overline{\hat{\mu} - y}|$ does not drift toward nominal by $> 15\%$ of $|y - y_{\text{nom}}|$; freezing `age` changes off-nominal constant $R^2$ by $< 0.05$.

- **FM-5 | High | Multi-fault mutual-exclusion shortcut**
  - *Scenario*: Since each constant is nominal on 77–98% of rows, combined off-nominal worlds are rare. S2 learns "if `payload` is high, assume `grip` and `motor` are nominal." It passes L5 and L7.2 (1D ladders per axis) and fails on simultaneous payload + low grip + slope.
  - *Test to add*: **Inputs**: 300 sim episodes with 2–3 simultaneous off-nominal axes (factorial grid of `grip` $\in \{0.2, 0.4\} \times$ `payload` $\in \{+50\%, +100\%\} \times$ `slope` $\in \{10^\circ, 15^\circ\}$ and `motor` $\times$ `cmd_delay`). **Procedure**: Score per-head NLL gain, $R^2$, and 68% coverage on the combined grid vs the 1D L7.2 ladders at matched marginal severity. **Pass rule**: Mean off-nominal $R^2$ drop vs 1D ladder $< 0.15$; 68% coverage stays within $[0.55, 0.80]$ on every pair.

- **FM-6 | High | High-frequency output chattering masked by stride-4 scoring**
  - *Scenario*: Rule 7 scores every 4th tick (80 ms). D (age-gathered tokens) or strided TCN aliases at 10–25 Hz between scored ticks; `fall_within_H` or `grip` oscillates wildly at 50 Hz, causing S3 speed-pumping and S5 false trips while stride-4 metrics look clean.
  - *Test to add*: **Inputs**: 200 val episodes evaluated at full 50 Hz (stride 1). **Procedure**: Compute (a) tick-to-tick total variation $\text{TV}_1 = \text{median}(|\hat{\mu}_t - \hat{\mu}_{t-1}|) / \text{sd}(y)$ for constants, (b) flip rate of $(p_t > 0.5)$ for yes/no heads, (c) ratio of stride-1 NLL to stride-4 NLL. **Pass rule**: For true constants after $t=2\text{ s}$, $\text{TV}_1 < 0.03$ per tick; yes/no flip rate $\le 1.5\times$ ground-truth flip rate; $|\text{NLL}_{\text{s1}} - \text{NLL}_{\text{s4}}| < 0.01$ nats.

- **FM-7 | High | Tail-risk miscalibration & uninformative (non-shrinking) $\sigma$**
  - *Scenario*: S2 hits 68% 1$\sigma$ coverage using a nearly constant marginal $\sigma$, while 10% of ticks exceed $3\sigma$ (heavy tails) and $\sigma_{\text{grip}}$ never shrinks after a slip. S3's lower confidence bound ($\hat{\mu} - 2\hat{\sigma}$ or $-3\hat{\sigma}$) is dangerously overconfident on low-grip worlds.
  - *Test to add*: **Inputs**: Val predictions split by pre-evidence vs post-evidence (slip/saturation). **Procedure**: Measure empirical coverage at $1\sigma, 2\sigma, 3\sigma$, lower-tail 5% quantile pinball loss on `grip`/`motor`, and ratio $\text{median}(\sigma_{\text{post}}) / \text{median}(\sigma_{\text{pre}})$ on off-nominal episodes. **Pass rule**: $2\sigma$ coverage $\in [0.92, 0.98]$; $3\sigma$ excess rate $P(|y-\mu| > 3\sigma) \le 0.015$; $\text{median}(\sigma_{\text{post}}) / \text{median}(\sigma_{\text{pre}}) \le 0.75$ for observable constants (`grip`, `motor`).

- **FM-8 | High | Mid-episode stationary pause falsely triggers `episode_started` reset (Defect #16)**
  - *Scenario*: `sense.py:237-241` sets `episode_started=True` after 10 identical frames. On the real robot, pausing stationary for 0.5 s triggers a false reset, wiping learned `payload`/`slope`/`grip` back to prior.
  - *Test to add*: **Inputs**: 100 episodes with 5 s locomotion, then 2 s completely stationary (identical/quantized frames), then 5 s locomotion. **Procedure**: Stream through `step()` without calling `reset()`; log reset triggers and constant beliefs before vs immediately after the 2 s pause. **Pass rule**: 0 false resets; $|\hat{\mu}_{\text{after}} - \hat{\mu}_{\text{before}}| < 0.10\,\text{sd}(y)$ for `payload` and `grip`.

- **FM-9 | Medium | Offline loader / M2 labeler episode-boundary bleed (Defect #17)**
  - *Scenario*: `dataset.py:124` builds M2 bounds or finite-difference/EMA features across concatenated episodes inside a part file; tick 0 of episode $k+1$ inherits events or history from tick 599 of episode $k$. L1.7 only tests `step()`, not the offline loader.
  - *Test to add*: **Inputs**: Synthetic 2-episode part file where episode 0 has extreme values ($10\times$ nominal + slip at tick 5) and episode 1 is nominal with no slip. **Procedure**: Load both episodes together through `dataset.py` vs loading episode 1 alone; compare all built features `X`, event masks, and labels `Y` for episode 1. **Pass rule**: $\max |\Delta X| = 0$, $\max |\Delta Y| = 0$, exact equality of event masks at every tick of episode 1.

- **FM-10 | Medium | Causal lag corruption in labels (`push_recent` 1-tick early, `pose_cmd` delayed; Defects #21–22)**
  - *Scenario*: `push_recent=1` fires one tick *before* the external force enters `gyro`/`dq`, forcing S2 to predict an unobservable future event; L1.11 only checks total counts and `push_dv=0`.
  - *Test to add*: **Inputs**: 1,000 push episodes and 500 `pose_cmd`-step episodes from L2 data. **Procedure**: Compute cross-correlation of `push_recent` onset vs `|Δgyro|` spike (lag $\tau \in [-3, +5]$ ticks) and `pose_cmd` step vs `cmd` timestamp under `obs_delay=40 ms`. **Pass rule**: Peak `|Δgyro|` spike occurs at lag $\tau \le 0$ relative to `push_recent` onset (i.e. force already applied, never $\tau = +1$); `pose_cmd` delay matches `cmd` delay ($0\text{ ms}$ obs delay) with max mismatch $0$ ticks.

---

### 2. Weak Pass Criteria (Tests That Pass While Broken)

- **WC-1 | Critical | L3.4 (`p` calibration slope 0.8–1.2) misses Defect #5 completely**
  - *Why weak*: Logistic calibration slope is invariant to an additive logit bias. An unfixed `predict()` returning $p=0.50$ when truth is $0.10$ has slope $= 1.00$ and passes L3.4.
  - *Stronger test*: **Inputs**: Val predictions from `predict()`/`to_units()`. **Procedure**: Fit logistic recalibration $\text{logit}(y) \sim a + b\,\text{logit}(p)$ and 10-bin equal-mass ECE per yes/no head. **Pass rule**: Intercept $|a| \le 0.15$, slope $b \in [0.85, 1.15]$, $|\bar{p} - \bar{y}| \le \max(0.005, 0.10\bar{y})$, and $\text{ECE} \le \max(0.01, 0.20\bar{y})$.

- **WC-2 | Critical | L1.5 (Causality at tick 50 only) misses boundary, train-mode, and cross-batch leaks**
  - *Why weak*: Single cut $t=50$ in `eval()` with batch=1 misses `t=0/1` padding bugs, `train()` BatchNorm/time-norm leaks, and cross-episode leakage within a minibatch.
  - *Stronger test*: **Inputs**: Batch of $B=4$ random sequences, $T=120$. **Procedure**: Run in BOTH `train()` and `eval()`: (a) perturb $x_{t \ge k}$ for $k \in \{1, 2, 17, 50, 119\}$; (b) perturb episode 1 entirely; (c) backprop $L_{<k}$ and inspect $\partial L_{<k} / \partial x_{t \ge k}$. **Pass rule**: $\max_{t<k}|\Delta y_t| = 0$, $\max |\Delta y_{\text{ep }0}| = 0$, and $\max_{t\ge k}|\partial L_{<k}/\partial x_t| = 0$ (exact zeros).

- **WC-3 | High | L1.8 (NaN safety) misses PyTorch `torch.where` backward-NaN and `1e6` blow-ups (Defect #15)**
  - *Why weak*: In PyTorch, `torch.where(m, sq, 0)` still backpropagates `NaN` gradients if `sq` contains `NaN` on masked positions; and `1e6` blow-ups on the cut frame poison scalers without being `NaN`.
  - *Stronger test*: **Inputs**: Tiny batch with `NaN`, `±Inf`, and `1e6` placed on post-cut frames, the exact cut boundary frame (H5 next-frame target), and masked labels. **Procedure**: Fit scalers, run forward + backward + 1 optimizer step; repeat replacing masked values with `0.0`. **Pass rule**: All scalers, loss, `.grad`, and updated weights are finite; `max |grad_corrupted - grad_clean| == 0.0` bitwise.

- **WC-4 | High | L1.16 (Win rule tested on "identical runs") has trivial 0% false-positive rate**
  - *Why weak*: Identical runs have $\Delta_i \equiv 0$ on every episode, so even a broken bootstrap passes. It never tests null Type-I error under non-zero episode variance or piled-head heavy tails, nor Defect #27 (`se=0`).
  - *Stronger test*: **Inputs**: 1,000 simulated null pairs with $\mathbb{E}[L_A - L_B] = 0$, non-identical heavy-tailed episode losses matching 32k skewness (90% near-0 + 10% large), plus 10 identical pairs. **Procedure**: Run paired episode bootstrap comparator on all pairs. **Pass rule**: Null false-win rate $\in [0.02, 0.06]$ at $\alpha=0.05$; identical pairs return explicit tie with finite output (no NaN/Inf).

- **WC-5 | High | L5/L6 win rule ($\Delta > 2\text{ SE}$ on 2 seeds) ignores shared-val correlation & multiple testing**
  - *Why weak*: Both seeds share the *same* validation episodes, so episode-sampling variance is correlated (not $0.023^2$); testing 9 arms vs baseline inflates family-wise false wins to ~15–20%.
  - *Stronger test*: **Inputs**: Val episode losses for all E1 arms × 2 seeds. **Procedure**: Compute paired episode bootstrap $\Delta$ per arm vs baseline on 4 head groups (fast, off-nominal constants, events, effort), applying Holm–Bonferroni across the 9 comparisons. **Pass rule**: Candidate wins only if $\min_{\text{cand seeds}} > \max_{\text{base seeds}}$ on the target group, Holm-adjusted $p < 0.05$ on both seeds, and no other group regresses by $> 2\text{ SE}$ or $> 0.02$ nats.

- **WC-6 | High | L1.6 / L3.3 (Streaming parity over 600 ticks, abs `< 1e-4`) misses wraparound & small-$\sigma$/rare-$p$ relative errors**
  - *Why weak*: 600 ticks never tests ring-buffer wraparound or age clamping beyond the training cap ($T=600$); `1e-4` absolute error on $\sigma = e^{-7} \approx 9\times 10^{-4}$ is an 11% error.
  - *Stronger test*: **Inputs**: Real + synthetic episodes of lengths $\{1, 7, 150, 1200\}$ ticks back-to-back with `reset()`. **Procedure**: Compare `step()` vs batch prefix on both raw outputs and `to_units()` (`mu`, `sigma`, `p`). **Pass rule**: $\max |\Delta| < 10^{-5}$ AND $\max |\Delta| / \max(|y|, 10^{-6}) < 10^{-3}$ across all 1,200 ticks and all 53 heads.

- **WC-7 | High | L8.2 ("worst case well under 20 ms") ignores S4 contention, thermal throttle, and ARM denormals**
  - *Why weak*: Short idle benchmarks miss thread contention with S4, CPU thermal throttling, memory leaks, and 10–50× ARM subnormal float slowdowns in EMA/LRU states during quiet periods.
  - *Stronger test*: **Inputs**: Exported S2 + dummy/real 1M-param S4 actor on target Pi-class CPU, 15,000 ticks (5 min at 50 Hz) including a 3,000-tick near-zero segment ($10^{-38}$ inputs). **Procedure**: Pin to deployment core/thread count; time full `frame_build + S2.step + S4.forward + S3/S5` every tick; log RSS. **Pass rule**: Total loop `p50 < 5 ms`, `p99 < 10 ms`, `max < 15 ms` (5 ms I/O margin); `ΔRSS < 1 MB`.

- **WC-8 | High | L9 ("with belief beats no belief") can pass via crippled ablation or RL seed luck**
  - *Why weak*: Zeroing S2 inputs on a policy trained *with* S2 creates an unfair OOD ablation; 1 RL seed has 10–30% fall-rate noise.
  - *Stronger test*: **Inputs**: 500 held-out test worlds (250 nominal, 250 off-nominal/edge). **Procedure**: Train 3 RL seeds each from scratch for: (i) `No-S2` (matched-param proprioceptive policy), (ii) `S2-belief`, (iii) `Oracle-z`, (iv) `S2-shuffled` (same input dim, zero info). **Pass rule**: `S2-belief` achieves fewer falls/leg-hits than both `No-S2` and `S2-shuffled` (paired McNemar $p < 0.05$ across pooled seeds, winning on $\ge 2/3$ seeds) AND closes $\ge 30\%$ of the `Oracle-z` minus `No-S2` gap on off-nominal worlds.

- **WC-9 | Medium | L4.1 ("near its floor") & L4.2 ("R² > 0.95") let broken heads and uncalibrated $\sigma$ pass**
  - *Why weak*: Mean loss drops on 50 episodes even if 5 slow heads have zero gradient; `R² > 0.95` checks only $\mu$, not $\sigma$ or rare yes/no calibration.
  - *Stronger test*: **Inputs**: (L4.1) 50 episodes; (L4.2) oracle channel for 1 fast head, 1 95%-nominal piled constant, and 1 ~2%-base-rate yes/no head. **Procedure**: Score every head individually. **Pass rule**: (L4.1) Every non-constant continuous head $R^2 > 0.90$, every 2-class yes/no head $\text{AUC} > 0.95$; (L4.2) off-nominal $R^2 > 0.98$, $\sigma < 0.15\,\text{sd}_{\text{prior}}$ with 1$\sigma$ coverage $\in [0.60, 0.76]$, yes/no $\text{AUC} > 0.99$ and $|\bar{p}-\bar{y}| < 0.005$.

- **WC-10 | Medium | L3.2 (Reproducibility within `1e-3`) hides nondeterminism on rare heads**
  - *Why weak*: On a 2% base-rate head (max gain `0.098` nats) or slow constant (gain `0.01` nats), `1e-3` is 1–10% of the metric, masking unseeded fills (Defect #16) or shuffle bugs.
  - *Stronger test*: **Inputs**: 2 runs, identical config/seed on 2k episodes. **Procedure**: Compare step-0 batch hash, step-0 loss, and final per-head val NLL. **Pass rule**: Exact batch hash match, step-0 loss $|\Delta| < 10^{-6}$, final per-head NLL $|\Delta| < \max(10^{-5}, 10^{-3}|\text{NLL}|)$.

- **WC-11 | Medium | L2.6 (Expected sign only) & L8.4 (Unspecified rollout) miss scale/delay bugs**
  - *Why weak*: Sign checks pass with 10× unit errors; checking L8.4 on a nominal `t=0` frame misses Defect #21 (`pose_cmd` delay) and wheel-angle zeroing.
  - *Stronger test*: **Inputs**: (L2.6) 1,000 pre-cut episodes; (L8.4) 600-tick rollout with `cmd_delay=40 ms`, `obs_delay=40 ms`, 5% frame drops, and a `pose_cmd` step at $t=2\text{ s}$. **Procedure**: (L2.6) Check static torque vs $(m+\text{payload})g$ Jacobian, $\int v_x\,dt$ vs $\Delta x$, stance `slope` vs $\text{atan2}(g_x, g_z)$, and `cmd`→`gyro` lag vs `cmd_delay+obs_delay`; (L8.4) diff all 60 channels × 600 ticks against evaluator. **Pass rule**: (L2.6) Torque error $< 15\%$, position drift $< 2\text{ cm/s}$, slope error $< 2^\circ$, lag error $\le 1$ tick; (L8.4) $\max |x_{\text{ours}} - x_{\text{eval}}| < 10^{-6}$.

---

### 3. Missing Controls, Statistics, or Leakage Checks

- **MC-1 | Critical | Technical lock preventing test-split access during L3–L7 (Defect #30)**
  - *Gap*: `train.py:375-391` currently writes a test report on every run and `guard` logs test outliers; Rule 4 is only a verbal promise.
  - *Test to add*: **Inputs**: Screen-mode `train.py` run with test-split episode IDs replaced by sentinel `NaN`s (or `chmod 000` test manifest). **Procedure**: Execute a full L3/L5 training+eval job with `split_mode="val_only"`. **Pass rule**: Job completes with exit code 0, zero file opens on test split, and `report.json` contains zero test-split keys.

- **MC-2 | High | Folder/parameter-level leakage & near-duplicate world check across splits**
  - *Gap*: L0.2 checks only `episode_id` and `world_seed` across 16 folders; if seeds restart per folder or identical world parameter vectors appear under different seeds, train/val/test leak worlds. Also no stratification check for rare off-nominal constants (`tick_s` has only 481 episodes).
  - *Test to add*: **Inputs**: L0.2 split file + all 16 `worlds.npz` tables. **Procedure**: Check pairwise $L_\infty$ distance on non-nominal world-parameter vectors between train and val/test, plus per-folder and per-rare-constant (all 16 constants + push/drop) proportions across splits. **Pass rule**: Zero identical off-nominal world-parameter vectors across splits; every folder and every off-nominal constant/event split ratio lies within target `64/16/20 ± 2%`.

- **MC-3 | High | Equal-episode weighting AND nominal/off-nominal decomposition missing from L5**
  - *Gap*: Defect #14 shows survivors have 2.52× more ticks than falling episodes, and 77–98% of rows are nominal. L5's listed splits omit both equal-episode scoring and off-nominal-only scoring.
  - *Test to add*: **Inputs**: L5 val predictions. **Procedure**: For every constant head, compute (a) equal-episode-weighted NLL gain (each episode weighted $1/N_{\text{ep}}$ regardless of survival length) and (b) off-nominal-only NLL gain and $R^2$, alongside row-weighted scores. **Pass rule**: Both metrics reported in every `report.json`; model selection requires off-nominal equal-episode gain $> 0$ with $p < 0.05$ on all target constants.

- **MC-4 | High | Training-budget & supervised-tick parity control across E1 arms (Defect #13)**
  - *Gap*: Rule 7 enforces *scoring* parity (stride 4), but H1 trains on stride 4 with no 600-tick cap while A–D train on stride 1 (4× more supervised ticks/epoch) with a 600-tick cap.
  - *Test to add*: **Inputs**: E1 run configs for H1 and A–D. **Procedure**: Log total supervised ticks, optimizer steps, wall-clock GPU-hours, and parameter count; include one matched-stride (`stride=1` or matched gradient-step budget) control and verify each family's LR via a 3-point mini-sweep ($0.3\times, 1\times, 3\times$) on 2k episodes before L5. **Pass rule**: Parameter count within $0.40\text{M} \pm 10\%$, identical 600-tick window (or explicit time cap in seconds) across all arms, and documented LR-sweep optimality (selected LR beats or ties both neighbors by $< 1\%$ loss).

- **MC-5 | High | Missing trivial-prior (`gain = 0`) and analytical kinematic baselines**
  - *Gap*: L4.4 only has linear/ridge on hand features; no pipeline sanity check verifies the exact prior gives `gain = 0.000`, and no kinematic baseline (wheel odometry `vx = r * dq_wheel`, gravity-vector `slope = atan2(g_x, g_z)`) bounds trivial physics.
  - *Test to add*: **Inputs**: Val split. **Procedure**: Score (a) frozen train-prior dummy predictor and (b) 10-line analytical physics baseline (`vx` from wheel speed, `slope`/`side_slope` from gravity vector, `use_j` from last action/speed) through the exact comparator. **Pass rule**: Prior dummy gives `|gain| < 1e-6` on all 53 heads (catches prior-bug Defect #17); every winning S2 arm beats the analytical baseline on `vx` and `slope` by $\ge 0.05$ nats.

- **MC-6 | Medium | Minimum episode-count / effective-sample-size gate on slices**
  - *Gap*: Rare slices (e.g., "after first saturation" on an off-nominal constant or specific driver) may contain $< 30$ val episodes, making bootstrap CIs and 68% coverage meaningless.
  - *Test to add*: **Inputs**: Val slice index from L2.5. **Procedure**: Count unique episodes $N_{\text{ep}}$ per `(head, slice)` cell before running L5. **Pass rule**: Any slice with $N_{\text{ep}} < 50$ is flagged `UNDERPOWERED` and excluded from automated win/fail decisions; report 95% episode-bootstrap CI widths on all remaining cells.

- **MC-7 | Medium | Linear-probe leakage check on L4.3 (shuffled labels)**
  - *Gap*: A 0.4M deep net trained on shuffled labels overfits train and produces negative val gain (`-0.05`), which can mask a `+0.03` data/scaler leak.
  - *Test to add*: **Inputs**: Cached train/val features `X` from `dataset.py` and episode-shuffled `Y`. **Procedure**: Fit ridge regression (L2 $\lambda \in \{10^0, 10^2, 10^4\}$) on train and evaluate val $R^2$/NLL gain (also with within-episode future-shifted $Y_{t+5}$ for fast states to catch non-causal loader leaks). **Pass rule**: $\max_{\lambda} \text{val gain} \le +2\text{ SE}$ and $\le 0.002$ nats on every head.

---

### 4. Ordering Mistakes

- **OR-1 | Critical | L8.4 (Evaluator frame parity) is in L8 instead of L0/L2**
  - *Problem*: Running 35+ GPU runs (L3–L7) before verifying our 60-number frame equals the evaluator's risks invalidating every trained model (especially given Defect #21 on `pose_cmd`).
  - *Fix / Test to add*: Move L8.4 (with WC-11's delayed/drop rollout) to **Gate L0.5** before L2/L3. **Inputs**: 10 recorded sim episodes + evaluator binary. **Procedure**: Compare all 60 channels × 600 ticks. **Pass rule**: $\max |\Delta| < 10^{-6}$ before any GPU job launches.

- **OR-2 | Critical | L8.2 (Pi-class CPU latency) is in L8 instead of after L1**
  - *Problem*: Latency is unmeasured, yet you run 30+ GPU jobs on A, B, C, D before knowing whether D (40.6 MB tokens) or C (Python LRU loop, Defect #29) fits inside 20 ms on a Pi! Randomly initialized weights suffice to benchmark latency.
  - *Fix / Test to add*: Move L8.2 (with WC-7's 15k-tick benchmark) to **Gate L1.5** before L3. **Inputs**: Untrained exported A, B, C, D, H1 + 1M actor stub on target Pi CPU. **Procedure**: Benchmark `step()` + actor over 15k ticks. **Pass rule**: Any family with `p99 > 10 ms` or `max > 15 ms` is shrunk or dropped *before* L5.

- **OR-3 | Critical | L6 (piled-head loss & dropout fixes) is AFTER L5 (10-arm architecture screen)**
  - *Problem*: Ranking 10 architectures in L5 under a known broken selection objective (Defect #4: piled heads hijack mean gain by 10×) and with zero dropout on H1/D (Defect #19) invalidates the E1 ranking.
  - *Fix / Test to add*: Move the piled-head scoring/loss fix (two-part head or physical $\sigma$-floor + group-balanced selection) and baseline dropout to **before L5** (validated in L3/L4). **Inputs**: L3 `H1_noH5` and `B` runs. **Procedure**: Run FM-1's dominance check. **Pass rule**: Top-3 heads $< 35\%$ of total gain before L5 starts.

- **OR-4 | High | L4.6 (Offline full-attention ceiling) is buried inside L5 (E1) instead of gating L5**
  - *Problem*: Section 12 admits that if L4.6 ceiling is 0 for a constant, you must drop/relabel it or change data. Running 20 E1 GPU jobs *simultaneously* with L4.6 wastes compute modeling unobservable targets.
  - *Fix / Test to add*: Run L4.6 (1 seed, offline full attention) as a hard **Gate L4** prerequisite before L5. **Inputs**: 32k train/val split. **Procedure**: Compute per-head off-nominal NLL gain and $R^2$. **Pass rule**: Freeze the active target list (drop or move to aux any head with L4.6 off-nominal gain $\le 0.01$ nats and $\text{AUC} \le 0.55$) before launching L5.

- **OR-5 | High | L7.1 (Held-out driver split) is AFTER L5 and L6**
  - *Problem*: Fall rate varies 10× across drivers (Defect #12) and `motor` leaks via driver clipping (Defect #18). Selecting architectures (L5) and switches (L6) only on the random split selects the best driver-memorizer.
  - *Fix / Test to add*: Freeze the held-out gait-family split in **L0.2**, and score E1 finalists (top 3–4 from L5) on the held-out driver split **before L6**. **Inputs**: L0.2 driver-holdout split (1 full gait family held out). **Procedure**: Evaluate top E1 arms on held-out driver val. **Pass rule**: Held-out-driver gain retains $\ge 70\%$ of in-distribution gain on `fall_within_H`, `vx`, and off-nominal `motor`/`grip`.

- **OR-6 | Medium | L3 only smoke-tests `H1_noH5` and `B`, leaving `A`, `C`, `D`, and full-attention unverified until L5**
  - *Problem*: Defect #29 flags `C` (Python loop over $T$) and `D` (40.6 MB token tensor) as slow/heavy. Discovering OOM or 10× slowdown mid-L5 wastes cluster time and breaks budgets.
  - *Fix / Test to add*: Extend **L3.1** to run a 2-epoch micro-budget on *every* E1 family (`H1_noH5`, `A`, `B`, `C`, `D`, `FullAttn`). **Inputs**: 2k episodes on target GPU. **Procedure**: Record peak VRAM, ticks/sec, finite loss, and L3.3 streaming parity. **Pass rule**: Peak VRAM $< 80\%$ GPU memory, projected 32k run $< \text{max walltime}$, finite loss, and streaming parity pass for all 6 families before L5.

---

### 5. Wasteful Elements

- **W-1 | High | L5 runs 10 arms × 2 seeds = 20 full 32k runs upfront, including speculative sub-variants**
  - *Why wasteful*: Running `A + evidence store`, `C with wider gate`, and `B with spread slow units` (plus 2 seeds of `FullAttn`) on full 32k *before* knowing whether base `A/B/C/D` pass L4.5 memory retention and Pi latency burns 8–10 unnecessary GPU runs.
  - *Replacement test*: Two-stage screen: **Inputs**: L4.5 synthetic memory probe + L1.5 Pi latency + 1-seed 8k-episode (25%) screen of the 5 base families (`H1_noH5`, `A`, `B`, `C`, `D`, `5-frame`). **Procedure**: Advance only families passing Pi latency (`p99 < 10 ms`) and beating `5-frame` by $> 2\text{ SE}$; run sub-variants only on the top 2–3 families on full 32k × 2 seeds (cuts E1 from 20 to ~10 full runs). **Pass rule**: Top-2 8k-screen rank correlation with 32k rank verified on the promoted arms; save $\ge 40\%$ GPU hours.

- **W-2 | Medium | Rule 6 (3-LLM review: Codex + agy + Claude) on EVERY code change**
  - *Why wasteful*: Running a 3-model committee on unit tests, plotting scripts, and YAML configs stalls iteration and causes review rubber-stamping on actual high-risk code.
  - *Replacement test*: Tiered review gate: **Inputs**: `git diff --name-only`. **Procedure**: Enforce 2+1 LLM review strictly when diff touches core files (`dataset.py`, `targets.py`, `sense.py`, `guesser.py`, `nets.py`, `evaluate.py`, `experiments.py`, `train.py`, export wrapper); tests/configs/plots use automated L1 CI + 1 reviewer. **Pass rule**: 100% of core-file PRs carry dual-review sign-off in commit metadata; 0 review blocks on non-core test/config diffs.

- **W-3 | Medium | Writing fail-first tests & fixes for dead/retired code paths (Defects #16 legacy seq, #28 `rival_mdn3`, #32 fade-A)**
  - *Why wasteful*: L1 specifies "one test per confirmed defect 1–32", which forces maintaining and testing retired code (`rival_mdn3`, legacy maskless seq, fade method A) that will never be used in E1–L10.
  - *Replacement test*: **Inputs**: Repo grep/AST check in L1. **Procedure**: Delete retired code paths (`legacy seq`, `rival_mdn3`, `fade method A`) instead of patching and unit-testing them. **Pass rule**: 0 references to retired paths in codebase; L1 defect tests cover only active production code paths.

- **W-4 | Medium | Training all 53 heads (incl. 16 per-joint `use_j` and unobservable constants) before verifying downstream need & L4.6 observability**
  - *Why wasteful*: Sharing a 0.4M parameter budget across 106 outputs (including 16 joint efforts and constants with L4.6 ceiling $\approx 0$) starves critical S3/S4/S5 heads (`vx`, `grip`, `motor`, `fall_within_H`) and inflates eval/bootstrap time.
  - *Replacement test*: **Inputs**: S3/S4/S5 interface list + L4.6 ceiling table. **Procedure**: Tag every head as `required_by_downstream` (yes/no) and `L4.6_learnable` (off-nominal gain $> 0.01$ nats); prune non-required/unlearnable heads (or compress 16 `use_j` to max-per-leg = 4 if S3/S5 only need margin). **Pass rule**: Every retained head is either required by S3/S4/S5 or explicitly approved auxiliary with L4.6 gain $> 0.01$ nats.

- **W-5 | Low | Running L4.1–L4.5 as ~6 separate cluster jobs instead of one batched diagnostic job**
  - *Why wasteful*: Separate PBS/A100 queue cycles and repeated dataset loading for 50-episode overfit (L4.1), oracle (L4.2), shuffled (L4.3), and synthetic pulse (L4.5) wastes hours of scheduling overhead for $< 10$ minutes of actual GPU compute.
  - *Replacement test*: **Inputs**: Single 500-episode cached slice + synthetic pulse generator. **Procedure**: Execute L4.1, L4.2, L4.3, and L4.5 sequentially in one GPU script writing one structured JSON report. **Pass rule**: Full L4.1–L4.5 suite completes in $< 15$ wall-clock minutes with all individual gates (WC-9, MC-7) passing.

### (1) Is Layered History (`F1`/`F2`/`F3` + `mask`) the Right Input?

#### Fit by Guess Timescale
* **Fast-response guesses (`vx`, `vy`, `vx_com`, `vy_com`, `height`, `slope`, `contact`, `slip`, `torque use`, `falls/pushes`):**
  * **Well served by `F1` (10 frames = 0–180 ms at 50 Hz) + `H2` convs:** 20 ms resolution captures foot impacts, wheel spin-up, slope/gravity orientation (`-asin g_x`), and instantaneous derivatives.
  * **Weakness in `F2` (8 frames, `thin_every=5`, 0.20–0.90 s):** `F2` takes raw aliased point samples every 100 ms rather than windowed summaries (mean/RMS/max over each 100 ms bin), so high-frequency gait/impact vibration aliases into `F2`.
* **Slow / episode-constant / event-gated guesses (`payload`, `grip` $\mu$, `motor strength` $s$, `delays`):**
  * **`F3` (linear EMAs of raw channels) is structurally mismatched for `grip`, `motor strength`, and `delays`:**
    1. **Nonlinear & sparse evidence:** `grip` is mostly unidentifiable until `event_slip` (a brief 40–100 ms spike), `motor strength` until near-saturation torque, and `delays` until an `event_action_step` (0–60 ms phase lag between `last_action`/`cmd` and `qdot`/`gyro` response). A linear 1.0 s / 3.0 s EMA of raw `x_t` smears a brief slip/saturation burst into gait noise and **forgets it within ~3 s** (e.g. an early slip at $t=1\text{ s}$ is decayed by $e^{-9/3}\approx 0.05$ by $t=10\text{ s}$), while completely wiping out 20–60 ms delay phase shifts. (Even E13 originally added a *grip running max*, which `sense.py` dropped.)
    2. **Payload confounding:** Linear EMA across 1–3 s mixes standing frames, flight phases, and impacts; `tau_knee` is linear in `(a, q, qdot)`, so its EMA survives, *provided* `H4` or the MLP separates standing/stance load from swing/slope—which requires hip/thigh torques too, not just `KNEE` and `WHEEL`.
  * **`H3` (GRU / state-space recurrence) vs. `F3`:** Only a recurrent/running-stat state updated every 20 ms tick can *latch* onto a transient slip, saturation, or action-step delay measurement early in an episode and retain it across the full 12 s rollout. No choice of linear fade constant (`A`/`B`/`C`) in `F3` can solve this.

#### Bugs & Gaps in Feature Construction (`sense.py`, `fades.py`, `dataset.py`)
1. **`dataset.py` — `sequences()` drops `use_mask`:** Line `F = sense.history_features(ch, cfg.n_raw, cfg.n_thin, cfg.thin_every, (1.0,), False, _fill(cfg, e, stats, fill))` omits `cfg.use_mask` and slices `f12 = F[:, :cfg.n_ch() * (cfg.n_raw + cfg.n_thin)]`. Sequence models (`H3` GRU, `fades_C_learned`) therefore receive i.i.d. `N(mean, std)` fake frames in `f12` at episode start **without** the 18 mask bits telling them which rows are fake.
2. **`sense.py` / `guesser.py` — `raw_fill` Gaussian noise feeds blindly into `H2` convs:** At $t < 0.18\text{ s}$, `raw_fill()` puts uncorrelated white noise in `F1`, causing huge artificial temporal differences in `H2` `Conv1d`, while `mask` is only concatenated at the end of the flat MLP vector (never seen by `H2`).
3. **`dataset.py` — `features()` & `sequences()` include post-fall/blowup frames in `H5` `nxt`:** `keep < fell[0]` keeps step `fell[0] - 1`, and `has[-1] = False` leaves `has[fell[0] - 1] = True`. Thus `nxt[fell[0] - 1]` is `fr[fell[0]]` (the actual fall or `|v| > 20 m/s` blowup frame), spiking `H5` next-frame MSE and gradients.
4. **`fades.py` — `tstar()` and `t_eff_from_bank()` bugs:**
   * `tstar()` does **not** filter by `DS._bad(tr)` (so fall/blowup spikes corrupt `sigma_one_frame` and `drift_rms_per_s`), does not subsample `D` alongside `X, Y`, and includes binary targets alongside constants (`T* = T_MAX = 10.0`), skewing 2-cluster `fade_set()`.
   * `t_eff_from_bank()` computes a single global $T_{\text{eff}}$ across all outputs and assumes `F1`+`F2` are both present and raw-concatenated (`n_ch * (n_raw + n_thin)`), which breaks under `H2` convs, `layers` ablations, or `FADE_BANK_S` standardization differences.
5. **`sense.py` — `physics_channels()` incomplete & hardcoded `PHYS`:** `KNEE` and `WHEEL` omit hip abduction/thigh torques (needed for payload, lateral slope, hip splay) and omit running/windowed event statistics (slip residual, torque headroom ratio, pitch-rate RMS). Also `PHYS` is hardcoded at deployment instead of read from checkpoint/policy config.
6. **`sense.py` / `dataset.py` — Peak RAM during feature building:** `history_features()` and `frame_channels()` run in `float64` and `dataset.features()` only casts to `float32` at return. On 32k episodes (~1.7M `stride=4` samples $\approx 8.3\text{ GB}$ in `float32`), `float64` intermediates push peak RAM to ~25+ GB per process, threatening OOM on multi-run GPU nodes.

#### Concrete Changes (`sense.py`, `fades.py`, `dataset.py`)
* **`pipeline/sense.py`**:
  * In `physics_channels()`: add hip/thigh PD torques (`HIP`, `THIGH`), wheel power `tau_w * w`, torque headroom `|tau_knee| / tau_knee_max` and `|tau_w| / cap`, and add optional **running event/latch channels** (running max of wheel slip proxy `|w * r - v_kin_est|` / wheel speed mismatch, running max of torque saturation proxy, running pitch-rate RMS for roughness) updated in `LayeredHistory.push()` / `history_features()`.
  * In `LayeredHistory` / `history_features()`: replace raw point-sampling in `F2` with bin-averaged frames (mean over each `thin_every=5` window) and keep `float32` throughout (`dtype=np.float32`) to cut RAM ~2x.
  * For `raw_fill` + `use_mask`: gate masked rows to `0` *after* standardization (or pass the mask channel directly as an extra channel into `H2` convs and `sequences()`).
* **`pipeline/dataset.py`**:
  * In `features()` and `sequences()`: set `has_nxt[fell[0] - 1] = False` whenever `drop_after_fall` triggers (or mask `has_nxt &= ~_bad(tr)` shifted by 1).
  * In `sequences()`: append `mask` from `F` when `cfg.use_mask=True` (and optionally pass `eval_stride=cfg.stride` mask so sequence val/test scoring matches the feature path step-for-step).
  * In `features()` / `history_features()`: build in chunks or `float32` to avoid 25+ GB float64 peaks on 32k episodes.
* **`pipeline/fades.py`**:
  * In `tstar()`: mask out `DS._bad(tr)` rows before computing `D`, `X`, `Y`, subsample `D` consistently, and restrict `fade_set()` to continuous non-constant targets (or report separate $T^*$ groups for fast kinematics vs. slow states).

---

### (2) Is the Evaluation Able to Tell a Good Guesser from a Bad One?

The core design (episode-level splits, episode bootstrap, per-guess continuous + binary metrics, `mixing`, `mahalanobis`, `shift`, `calibration_curve`) is strong, **but several bugs in `metrics.py` and `evaluate.py` currently allow bad guessers to score well or break evaluation:**

1. **`evaluate.py` `report()` — `settle_time` rewards bad models (`median_s = 0`):**
   * `eps = max(0.1 * np.nanstd(y), res["slices"]["all"].get("rmse", 0.0))` sets the "settled" threshold to the **model's own RMSE**. A terrible model with huge RMSE satisfies `|mu - y| < eps` immediately upon any jump, giving an artificially tiny settle time.
   * `settle_time()` in `metrics.py` also lacks `NaN` guards on `ye`/`me` and triggers `np.diff(ye) > 0.1 * std(y)` on normal oscillatory motion (e.g. `vx` during gait) rather than genuine step/patch changes.
2. **`evaluate.py` `compare()` & `experiments.py` `compare()` ignore all 11 binary guesses, NLL, calibration, and lag:**
   * `compare()` filters to `kind == "gauss"` and judges solely by `R2_A - R2_B > 2 * SE`. A model with collapsed/exploded $\sigma$ (terrible NLL/calibration), bad `slip`/`contact`/`fall` AUC, or high response lag can tie or win.
3. **No baseline / trivial-mean gates in `evaluate.py`:**
   * `M.r2` uses test-set variance `y.var()` (in-sample test mean) rather than out-of-sample train-prior MSE, and `report()` does not compute or compare against: (a) **train-prior dummy** (`N(m0, s0)` NLL and `p = base_rate` logloss/AP), and (b) **`baselines.py`** (kinematic `vx`, standing knee-torque `payload`) on the exact same test bundle (especially critical on the new 32k dataset where $R^2=0.41$ from Round 1 no longer applies).
4. **`evaluate.py` `report()` O(N · E) hang in `mixing()`:**
   * `W = np.array([[DS.world_of(data, e)...] for e in bundle.epi])` calls `np.flatnonzero(data.world_epi == e)` for every sample. On 32k episodes ($\sim 600\text{k}$ test/val samples $\times$ 32k worlds), this performs $\sim 1.9 \times 10^{10}$ comparisons.
   * Also in `mixing()`, `m = np.all(np.isfinite(E), 1) & np.all(np.isfinite(T), 1)` drops any row where *any* Gaussian guess has a `NaN` (e.g. `use_*` undefined rows or missing labels in mixed datasets).
5. **`evaluate.py` `slice_masks()` misses key observability slices:**
   * `dataset.py` extracts `events[:, 2]` (`event_action_step`), yet `slice_masks()` ignores it—missing `action_step_seen` / `action_step_not_seen` (critical for delay estimation).
   * Missing `standing` vs `moving` (payload observability), `k_hard` buckets (`0`, `1..8`, `9..16` for the new difficulty budget), and **per-driver** slices (to detect memorization of a single driver's gait).
   * `errors_on` / `errors_off` in `slice_masks()` no longer separates delays (delays are always on now via `timing_on`).
6. **`metrics.py` minor metric bugs:**
   * `average_precision_score()`: when `p` is constant (e.g. collapsed classifier), `argsort(-p, kind="stable")` preserves episode-grouped array order, biasing PR-AUC away from `base_rate`.
   * `binary()` uniform `bins=10` ECE hides miscalibration on rare events (`fall`, `push`, `slip`, 1–5% base rate), where all predictions sit in `[0, 0.1)`.
   * `lag()` reports `"median_ticks"` without scaling by `dt * stride`, making `stride=4` (80 ms/tick) and `stride=1` (20 ms/tick) incomparable.
7. **`evaluate.py` `memory()` crashes on non-default configs:** Hardcodes `n_raw=10, n_thin=8, fades_s=(1.0, 3.0)` and flat `X` tensor input, raising `IndexError` on `FADE_BANK_S` (7 fades) or failing on layer ablations / sequence models.

#### Concrete Changes (`metrics.py`, `evaluate.py`)
* **`pipeline/metrics.py`**:
  * Replace `average_precision_score()` with `sklearn.metrics.average_precision_score` (or average precision over tied score groups) so constant predictions yield `base_rate`.
  * In `continuous()`: add `r2_oos` against train prior mean `m0` and `nll_skill = 1 - nll / nll_prior` (where `nll_prior = 0.5 * log(2 * pi * e * s0^2)`).
  * In `binary()`: add `logloss_skill = 1 - logloss / h_prior` and quantile-binned ECE (`ece_quantile`) alongside uniform `ece`.
  * In `settle_time()`: require `np.isfinite` mask, accept an explicit fixed tolerance `eps` (never `rmse`), and optionally evaluate on true step-change events (e.g. `surf_mu` patches or `cmd` jumps) rather than normal gait variance.
  * In `lag()`: accept `dt_eff = sense.DT * stride` and return `"median_s"` alongside `"median_ticks"`.
* **`pipeline/evaluate.py`**:
  * In `report()`: build a `{e: world_dict}` lookup once for `W` in `mixing()`; fix `eps = 0.25 * np.nanstd(y)` in `settle_time`; compute `mixing()` per-target or drop only columns with >5% `NaN`s before row-filtering; add `train_prior` and `baselines.py` scores to the report.
  * In `slice_masks()`: add `action_step_seen` / `action_step_not_seen` (from `bundle.events[:, 2]`), `standing` (`|vx| < 0.15` & `|vy| < 0.15`) vs `moving`, `k_hard` tiers (`k_hard == 0`, `1..8`, `9..16`), and per-driver slices.
  * In `memory()`: pass `cfg` (`bundle.layer_cols` + `cfg.fades_s` + `sense.ages(cfg.n_raw, cfg.n_thin, cfg.thin_every)`) instead of hardcoded defaults.
  * In `compare()`: include **all** guesses:
    * Gaussian guesses: check both paired bootstrap $\Delta R^2$ and paired bootstrap $\Delta \text{NLL}$ (or $\Delta \text{CRPS}$) plus post-val-$c_k$ calibration (`cover_1sigma`, `calib_c`).
    * Binary guesses: check paired bootstrap $\Delta \text{PR-AUC}$ (or $\Delta \text{ROC-AUC}$) and $\Delta \text{logloss}$.

---

### (3) Standard Experiment Protocol for Every S2 Network

Every S2 architecture and candidate change should pass a deterministic, budgeted 4-stage protocol before full training:

#### Stage A: Fixed Splits & Data Hygiene
* **Primary split (`DS.split`):** Fixed episode split (`64 / 16 / 20`, `seed=0`) over the 32k collection (`~20,480 train / 5,120 val / 6,400 test` episodes).
* **Generalization split (new):** Add a **leave-one-driver-out (LODO)** split (e.g., hold out `superspeed` or `C_field_s0` purely for test) to catch gait-style memorization before Stage 3/4.
* **Comparable stepping:** All sequence models (`H3` GRU, learned fades, TCN) step at 50 Hz (`stride=1`) internally, but compute val early-stopping loss and test predictions on the **exact same `stride=4` sample indices** as feature models.
* **Per-guess early stopping & validation calibration:** Stop/checkpoint using **per-guess normalized validation loss** (e.g., mean across guesses of `NLL_k / NLL_prior_k` or `CE_k / CE_prior_k`) so easy kinematics cannot mask overfitting on slow world parameters via $\sigma \to 0$. Fit `c_k` solely on `val`, evaluate calibrated `sigma * c_k` on `test`.

#### Stage B: Fast Screening & Architecture Design (25% Train Subset $\times$ 3 Seeds)
* Run screening ablations on a fixed nested 25% train subset (~5,120 train episodes — 2.5x Round 1's total data, keeping full `val`/`test`) with **3 seeds (`0, 1, 2`)** so seed noise ($\sim 0.03\text{–}0.06$ NLL) never masquerades as a win:
  1. **Baselines first:** Train-prior dummy, `ridge`, `trees`, and `baselines.py` (`vx` kinematics, standing knee torque `payload`) on the exact 32k split.
  2. **Architecture design candidates (before running the full 16-way factorial):**
     * **Clean masked `H1` baseline:** `H1` with `mask`-aware `H2` convs (masked frames zeroed post-normalization + mask channel concatenated to conv input) + `HIP`/`THIGH` PD channels in `physics_channels()`.
     * **Dual-timescale / Decoupled Architecture (addressing (1)):**
       * *Fast branch:* TCN / multi-scale `Conv1d` over `F1` (+ bin-averaged `F2`) with mask input $\rightarrow$ predicts instantaneous kinematics & binary events (`vx`, `vy`, `vx_com`, `height`, `slope`, `contact`, `slip`, `torque use`, `falls/pushes`).
       * *Slow / Event-latched branch:* Causal GRU (or lightweight gated state / running-max + running-RMS accumulator of slip, saturation, and `action_step`-triggered responses) fed by the fast branch's hidden/residual features at 50 Hz $\rightarrow$ predicts `payload`, `grip`, `motor strength`, `delays`.
       * *Grouped heads:* Separate linear/MLP heads per target group so `NLL` scaling of fast states doesn't dominate slow-state gradients.
  3. **Targeted ablations (3 seeds each on 25%):** `fill` (`random+mask` vs `zeros+mask` vs `learned+mask`), `cmd` (`in` vs `out`), `labels` (`M1`/`M2`/`M3` for `grip`/`motor`), `H2`/`H3`/`H4`/`H5` (`oneoff` first, promoting only significant switches to `factorial`).

#### Stage C: Promotion, Learning Curve & Full Training (100% $\times$ 3 Seeds)
* Promote only candidates that beat `baselines.py` + `H1` on the 25% screen to **100% of training episodes $\times$ 3 seeds**.
* Run nested **learning-curve points** (`10%, 25%, 50%, 100%` of train episodes, same `val`/`test`) on the winning architecture to verify scaling before investing in >32k data.

#### Stage D: Deployment & Multi-Metric Win Rule Gates
A candidate promotes over the incumbent (`H1`) only if it passes **all** gates on the unseen `test` + `LODO` splits (pooled across 3 seeds or paired per seed):
1. **Dominance over blind baselines:** Beats `baselines.py` on `vx` and `payload` by $> 2\,\text{SE}$ (paired episode bootstrap).
2. **Per-guess win rule (Gauss + Bern):** Paired episode-bootstrap difference ($> 2\,\text{SE}$) across **both**:
   * **Gaussian:** $\Delta R^2$ AND $\Delta \text{NLL}$ (plus post-val-$c_k$ calibration check: `cover_1sigma` $\in [0.63, 0.73]$, `calib_c` $\in [0.9, 1.1]$).
   * **Binary:** $\Delta \text{PR-AUC}$ AND $\Delta \text{logloss}$ (especially on `slip`, `contact`, `fall`, `push`).
   * **No silent regressions on key slices:** Check `first_second`, `slip_seen` vs `slip_not_seen`, `action_step_seen`, `standing`, `k_hard` (`9..16`), and `LODO` driver.
3. **Pi-4 CPU Latency Gate:** Measure streaming single-thread CPU latency of `LayeredHistory.push() + features() + model.forward()` (`p50` and `p99` ms over 1,000 ticks) and parameter count; require guesser + policy budget comfortably `< 20 ms` (target $\le 2\text{–}3\text{ ms}$ for the guesser).

#### Concrete Changes (`experiments.py`, plus `train.py` / `dataset.py` hooks)
* **`pipeline/experiments.py`**:
  * Update `plan()` so **every** study supports `seeds` (default `3`, matching `fade_round()`) and `train_frac` (default `0.25` for fast screening studies `rivals`/`fill`/`command`/`labels`, `1.0` for promoted finalists), plus add `curve` (`0.10, 0.25, 0.50, 1.00`) as a standard sub-study.
  * Add `lodo_driver` config support (passed to `DS.split` to hold out a driver ID) and add the baseline dummy / `baselines.py` runs to `plan()`.
  * Add the new dual-timescale architecture configs (`tcn_gru_decoupled`, `h1_running_stats`) to `rivals`.
  * Update `compare()` to pass binary predictions (`p`), `sigma`, and `report.json` latency/calibration fields into `EV.compare()`, printing Gaussian wins (`R2` & `NLL`), Binary wins (`PR-AUC` & `logloss`), calibration status, and CPU step latency (`ms`).
* **`pipeline/dataset.py` (`split`)**:
  * Add `holdout_driver=None` (using `world_of` / `data.worlds`) so `experiments.py` can generate deterministic LODO splits alongside the `seed=0` episode split.
* **`pipeline/train.py` (pipeline hook)**:
  * Implement the agreed per-guess normalized val early stop, save val-fitted `c_k` inside the checkpoint, and record single-thread streaming CPU `p50`/`p99` step latency into `report.json["run"]` alongside `n_params`.

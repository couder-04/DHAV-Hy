# S2 inputs: checked claims, input designs, sense.py vs options, hypotheses

Checked on 24 Nov 2026. Sources read: `out/B_agy_hydrogen.md` (B), the input sections of `out/E_codex_research.md` (E),
`design/pipeline/sense.py`, `design/pipeline/fades.py`. For context I also read the call sites:
`dataset.py:165-205`, `guesser.py:180-195, 265-282`, `nets.py:1-60`, `collect.py:700-720`, `worlds.py:20-22`.
I checked the numbers with a script (`verify/checks.py`, numpy/scipy only, no simulation, no training).
Labels: CONFIRMED, REFUTED, UNCLEAR. If two sources disagree, I marked it UNCLEAR.

Symbols used throughout:
- Δt = 0.02 s, the tick (50 Hz). n = ticks seen this episode (n = 1 on the first frame).
- T = fade time constant (s). a = exp(-Δt/T), the keep factor per tick.
- x_t = one channel at tick t. σ² = noise variance of that channel. r = drift rate of a truth (units/s).

---

## 1. Checked claims (27)

### CONFIRMED (18)

| # | Claim (source) | Evidence |
|---|---|---|
| C1 | EMA bank table: for T = 0.1…6.4 s, a = 0.81873…0.99688, N_eff = (1+a)/(1−a) ≈ 2T/Δt = 10…640, white-noise std factor √((1−a)/(1+a)) = 0.316…0.040, f_c ≈ 1/(2πT) = 1.59…0.025 Hz (B §2). E: ESS of a 5 s fade = 50 at 1 s and 417 at 12 s. Retention exp(−t/T) = 0.050/0.0025 (T=2 s), 0.301/0.091 (5 s), 0.741/0.549 (20 s) at 6/12 s. | Script reproduces every value (49.8, 416.8 for ESS). |
| C2 | Bias-corrected EMA (option C) has variance Var = σ²·(1−a)/(1+a)·(1+aⁿ)/(1−aⁿ) (B §3). | Derivation: weights w_i = (1−a)a^(n−i)/(1−aⁿ); Σw_i² = (1−a)²(1−a²ⁿ)/((1−a²)(1−aⁿ)²) = the formula. T = 6.4 s: n = 1 → σ², n = 10 → σ²/10, n = 100 → σ²/99 (6.5× steady). Script agrees. The code matches option C: `sense.py:139-146`, batch form `sense.py:189`, torch form `nets.py:31-40`. |
| C3 | T* = (σ²Δt / 4r²)^(1/3) from MSE(T) ≈ σ²Δt/(2T) + r²T² (B §13.2, E). E's worked numbers: σ = 0.20 m/s, r = 0.10 m/s² → 0.27 s; r = 0.01 → 1.26 s. | dMSE/dT = −σ²Δt/(2T²) + 2r²T = 0 → T³ = σ²Δt/(4r²). Code: `fades.py:43`. Numbers reproduced (0.271, 1.260). |
| C4 | Adjacent dyadic fades on white noise correlate at ρ = 2√(T₁T₂)/(T₁+T₂) = 0.943 (B §2). | Derivation: cov = 1/(T₁+T₂), var_i = 1/(2T_i). Simulation: 0.9432 (0.1/0.2 s), 0.9428 (3.2/6.4 s). Also 0.866 for the A/D pair 1 s/3 s and 0.80 for 0.25/1 s. |
| C5 | Point-sampled F2 runs at 10 Hz (Nyquist 5 Hz). 6, 7, 8 Hz fold to 4, 3, 2 Hz (B §1, E). | f_alias = \|f − 10·round(f/10)\|. Script: 6→4, 7→3, 8→2, 12→2, 13→3 Hz. Code: `sense.py:152` takes every 5th row with no filter. |
| C6 | Start fill and its defaults (B §11, §13.1). `LayeredHistory` defaults to `use_mask=False` (`sense.py:114`) and `history_features` does too (`sense.py:174`). `raw_fill` draws from an unseeded generator (`sense.py:31, 34, 49`). | True as written. Context B missed: the training config defaults to `use_mask=True` (`dataset.py:25`), and training fills are seeded per episode (`dataset.py:176-185`). So the random-draw issue holds only for the robot path (`fill="user"` → `raw_fill`). There, two resets on the same frame give different outputs for the first 0.9 s. |
| C7 | A linear layer cannot multiply mask × fake row. Random fake rows add noise to every hidden unit. A fill equal to 0 in normalised space adds exactly 0 (B §11). | Derivation: h = W·x + w_m·m. The mask enters as an added term only. Code detail: `fill_zeros` writes raw 0 (`sense.py:218-222`). Normalising comes later, `(x − x_m)/x_s` clamped to ±10 (`guesser.py:189`). So raw 0 becomes −x_m/x_s, not 0. No "train mean" fill exists (`sense.py:234`). |
| C8 | `push()` copies the whole (50, C) buffer every tick (B §13.1). | `sense.py:136` `np.vstack([self.buf[1:], x])`. 50 × 60 = 3,000 floats copied per tick. A ring index avoids the copy. |
| C9 | The physics channels cover only the knee (4) and wheel (4) joints. Hip and thigh are missing (B §8). | `sense.py:66-86`: KNEE = [2,6,10,14], WHEEL = [3,7,11,15]. No hip or thigh torque. PHYS is recorded per driver (`collect.py:714-717`), so B's driver-mismatch worry is smaller in training than B says. |
| C10 | `roll = asin(g_y)` drifts when the body is pitched (B §8). | Derivation with ZYX angles: g_y ∝ sin φ · cos θ. Example: θ = 20°, φ = 10° gives asin(sin10°·cos20°) = 9.39°, a 0.61° error. atan2 over g_y and g_z removes the cos θ factor. Code: `sense.py:84-85`. |
| C11 | `t_eff_from_bank` gives one T_eff for the whole net, not one per guess (B §13.2). | `fades.py:62` sums \|W\| over all rows of the first layer. With ρ = 0.94 between neighbours (C4), +w/−w pairs can put large weight on slow fades that act as a fast difference. So \|W\| is a weak per-timescale read. |
| C12 | The T* rule breaks for yes/no targets and for correlated noise (B §13.2). | Yes/no target switching λ times per second: r = √(λ/Δt). Simulation: 14.16 /s against a formula value of 14.14 for λ = 4 /s. Then T* ∝ Δt^(2/3), which depends on the tick and is not a physical time. With σ = 0.4 it gives 0.016 s, clipped to T_MIN = 0.04 s (`fades.py:14, 43`). Correlated noise (correlation time τ_c ≪ T): Δt becomes 2τ_c in the noise term, so T* grows by (2τ_c/Δt)^(1/3) = 2.15 (τ_c = 0.1 s) to 3.42 (0.4 s). This is an approximation. Gait is periodic, not exponentially correlated. |
| C13 | Gamma memory with μ = 0.1: tap k has mean delay kΔt/μ = 0.2, 0.4, … 1.0 s and spread √(k(1−μ))/μ·Δt = 0.19…0.42 s. Pole T = 0.19 s. Laguerre outputs are orthonormal. Recursion ℓ_k[t] = a·ℓ_k[t−1] + ℓ_{k−1}[t−1] − a·ℓ_{k−1}[t] (B §4.2). | Script: delays 10, 20, … 50 ticks; spreads 9.5…21.2 ticks; Gram matrix of L₀..L₄ (a = 0.9) = identity. The recursion follows from (1−az⁻¹)L_k = (z⁻¹−a)L_{k−1}. E's continuous Gamma example (m = 3, T = 0.5 s → peak 1.0 s, mean 1.5 s) is also right. |
| C14 | HiPPO-LegS coefficient c₀ is the plain running mean of the whole episode (B §4.3). | Continuous form: dc₀/dt = (f − c₀)/t → c₀ = (1/t)∫f. B's bilinear step from c₀ = 0 gives (2k+1)c_k = (2k−1)c_{k−1} + 2x_k, so c_k = mean·2k/(2k+1). That is 0.667 at k = 1, 0.995 at k = 100, 0.9992 at k = 600 (script). It is equal weights with a small start bias, not "exact" at k = 1 as B says. The same mean is option C with a → 1. |
| C15 | (My own check.) H1's count feature stops growing after 1 s. | `sense.py:155` and `:192`: count = min(n, depth)/depth with depth = 50. After 1 s it is always 1, so H1 cannot tell 2 s of history from 10 s. A–D get log(1 + t) (`nets.py:43-46`). |
| C16 | Kernel worked numbers (B §4.1, §6; E). Power-law (1 + ℓ/T₀)^−β with T₀ = 0.2 s, β = 1: weight 1/31 at 6 s. 1/T mixture over the bank: c = 0.504, 0.252, … 0.008. Distance fade, L = 1 m: a = 0.9900 at 0.5 m/s, 0.9608 at 2 m/s, 0.9418 at 3 m/s. | All reproduced. B's point holds: if the net already reads all 7 fades, a fixed sum of them adds nothing a linear layer cannot form. |
| C17 | HiPPO (Gu, Dao, Ermon, Rudra, Ré) is NeurIPS 2020, and LegS scales its window to remember the whole history. | Web search: NeurIPS 2020 proceedings page and arXiv 2008.07669. The LegS matrix entries were not shown in the search results. They match my memory of the paper, but treat them as unverified. |
| C18 | A slip at 2 s seen through a 6.4 s fade keeps exp(−8/6.4) = 0.29 of its weight at 10 s (B §2). | Script: 0.2865. With 8 s of quiet frames mixed in, a one-off event fades out of a time-based average. |

### REFUTED (6)

| # | Claim (source) | Evidence |
|---|---|---|
| R1 | A 5-tap triangle [1,2,3,2,1]/9 is −3 dB "near 3.6 Hz" and cuts 7–13 Hz aliases by "> 20 dB" (B §1). | Script: −3 dB at 5.6 Hz. Attenuation: −4.8 dB at 7 Hz, −6.4 dB at 8 Hz, −10.7 dB at 10 Hz, −21.4 dB at 13 Hz. It is a weak anti-alias filter, as E says. A 5-tap box has nulls at exactly 10 and 20 Hz, the frequencies that fold onto 0 Hz after keeping every 5th frame. |
| R2 | The raw buffer "spans W = 1.00 s" (B §1). | Ages fed are 0…9 (F1) and 10, 15, … 45 (F2) (`sense.py:166-170`, `:150-152`). The oldest row read is 45 ticks = 0.90 s old. E got this right. Buffer rows at ages 46–49 are kept but never read (`sense.py:116`). |
| R3 | `fades.py` has a "data bug": X, Y are subsampled but D is not, so σ and r use "mismatched sample sets" (B §13.2). | `fades.py:30-32` subsamples X, Y only. σ (`:39-40`) and r (`:41-42`) are separate statistics, each consistent with itself. Using all of D for r does not bias either one. This is harmless. |
| R4 | Laguerre K = 5 "spans the exact same subspace as Gamma" (B §4.2). | Transfer functions: Gamma taps g₁..g₅ all carry a z⁻¹ factor (one tick of delay). Laguerre L₀ has a direct term. The span is the same pole family shifted by one tick, not the identical subspace. The difference is minor in practice. |
| R5 | Haar detail bands: s = 0…3 at 12.5, 6.25, 3.1, 1.56 Hz (B §4.4). | Script, peak of \|H(f)\|: 25, 9.8, 4.7, 2.33 Hz. B's values are low by a factor of 1.5–2. |
| R6 | A sigmoid parameter for the keep factor "saturates near a → 1", so log τ should be used instead (B §5). | The code learns θ = logit(a) (`guesser.py:273`). Near a = 1, τ ≈ Δt·e^θ, so ln τ ≈ θ + ln Δt. Script: d ln τ/dθ = 0.91 (T = 0.1 s), 0.99 (1 s), 0.998 (6.4 s). This already is a log-τ parameter. No saturation. |

### UNCLEAR (3)

| # | Claim | Why unclear |
|---|---|---|
| U1 | Citation details in B: Shankar & Howard 2012 "J. Math. Psychol."; Mamba "COLM 2024"; E: "Ogura, IEEE TAC 1985" for Gamma/Laguerre. | The searches confirmed that the 2012 Shankar–Howard model exists but did not show its venue. My memory says Neural Computation 24(1), which disagrees with B. Mamba's arXiv record (2312.00752) was found, but COLM was not shown; B itself flagged it "verify venue". No Ogura 1985 TAC paper was found. Wahlberg 1991 TAC "System identification using Laguerre models" was found and is the safer citation. |
| U2 | B: "max wheel force 162.8 N, no-load rim speed 3.87 m/s" from the wheel cap in `physics_channels`. | Arithmetic is right: 14/0.086 = 162.8 N, 45 × 0.086 = 3.87 m/s (`sense.py:66-67, 81`). But `worlds.py:22` sets V_TOP = 8 m/s, and 8 m/s needs ω ≈ 93 rad/s. Above 45 rad/s the cap is 0 whenever the wheel drives (τ·ω > 0), so the wheel-force channel reads 0 at race speed. Whether 45 rad/s is the true official no-load speed, or the cap formula is wrong at speed, needs the actuator config. |
| U3 | Sign convention of pitch = −asin(g_x), roll = asin(g_y) (`sense.py:85`, "E13 2b sign fix"). | Correct only for one gravity convention. I did not read the convention in `collect.py`, and B also left it open. |

---

## 2. Input designs: equation and one worked number at 50 Hz

Every number uses Δt = 0.02 s and our 12 s episodes (600 ticks). The median fall is 4.0 s (200 ticks).

**1. Raw recent frames (F1).** Keep x_{t−j} for j = 0…n_raw−1. Span (n_raw−1)Δt.
Worked: n_raw = 10 → ages 0–0.18 s. Total delay is up to 60 + 40 ms = 5 ticks, so 10 raw ticks hold every delay plus 5 ticks of response.

**2. Thinned older frames (F2).** x_{t−n_raw−k·i}, i = 0…n_thin−1, keep every k-th. Sample rate f_s/k. Nyquist f_s/(2k).
Worked: k = 5 → 10 Hz, Nyquist 5 Hz. A 7 Hz gait harmonic shows up as 3 Hz (C5). Oldest row 0.90 s (R2).

**3. Filtered thinning.** x̃_t = Σ_j h_j x_{t−j}, Σh_j = 1, then keep every k-th.
Worked: a 5-box h_j = 1/5 has exact nulls at 10 and 20 Hz. Those are the frequencies that would fold onto 0 Hz. Delay is 2 ticks = 0.04 s. The triangle is weaker than B claims (R1).

**4. EMA fade (time).** s_t = a·s_{t−1} + (1−a)·x_t, a = e^(−Δt/T).
Worked: T = 1 s → a = 0.98020, N_eff = 100 ticks, noise std × 0.10, cutoff 0.16 Hz.

**5. Bias-corrected EMA (option C, decided 23 Nov).** x̄_n = s_n / (1 − aⁿ).
Worked: T = 6.4 s at n = 50 (1 s) has variance σ²/49.9, 12.8× its steady value (C2). Without an age input, the net sees early averages that are much noisier than late ones.

**6. Fade bank.** Fades with T_m = 0.1·2^m s, m = 0…6 (`sense.py:28`). A–D use 0.25, 1, 2.5, 5 s (`nets.py:28`).
Worked: neighbours correlate at 0.943 on white noise (C4). The 7 fades on 60 channels hold 420 states.

**7. Episode running mean (T = ∞, = LegS c₀).** c_n = c_{n−1} + (x_n − c_{n−1})/n.
Worked: weight 1/n on every frame. A slip at 2 s still has its full weight at 10 s, against 0.29 for T = 6.4 s (C18). Variance σ²/n: σ²/600 at 12 s.

**8. Power-law kernel.** k(ℓ) = (1 + ℓ/T₀)^(−β), done as a mix of the EMA bank.
Worked: T₀ = 0.2 s, β = 1 → weight 1/31 at 6 s old. As a fixed sum it adds nothing over feeding the bank (C16).

**9. Gamma / Laguerre memory.** g_k[t] = (1−μ)g_k[t−1] + μ·g_{k−1}[t−1]. Laguerre is the orthonormal version.
Worked: μ = 0.1, K = 5 → taps centred at 0.2, 0.4, 0.6, 0.8, 1.0 s, spread 0.19–0.42 s. That is 5 channels instead of 8 point samples, with orthogonal outputs (C13).

**10. Legendre window (LMU / HiPPO-LegT).** dc/dt = −(1/θ)A·c + (1/θ)B·x over a sliding window θ.
Worked: θ = 1 s, N = 8 → 8 numbers per channel describe the last 50 ticks. Rough resolution N/(2θ) = 4 Hz (B's estimate, not checked by simulation).

**11. Legendre whole episode (HiPPO-LegS).** dc/dt = −(1/t)A·c + (1/t)B·x.
Worked: c₀ = episode mean (start bias 2k/(2k+1): 0.667 at the first tick, C14). c₁ says whether evidence came early or late in [0, t].

**12. Haar / multiresolution.** A_s = mean of the last 2^s ticks. D_s = A_s[t] − A_s[t − 2^s].
Worked: D₀…D₃ peak at 25, 9.8, 4.7, 2.3 Hz (R5). D₂ (0.16 s window) sits on the gait band.

**13. Event memories.** M_t = max(γM_{t−1}, e_t), count N_t = N_{t−1} + E_t, recency φ_t = exp(−δ_t/τ_ev). Here e_t is an event score, E_t ∈ {0,1} an event flag, and δ_t the time since the last event.
Worked: τ_ev = 0.5 s → φ = 0.37 at 0.5 s after a push, 0.018 at 2 s. γ = 1 keeps the largest grip demand seen ("M2 lower bound") for the whole episode. One glitch frame is also kept forever.

**14. Evidence accumulator (Gaussian).** P_t = P_{t−1} + w_t, b_t = b_{t−1} + w_t·y_t, θ̂ = b_t/P_t, σ_θ = P_t^(−1/2). Here y_t is a measurement in the constant's units and w_t its precision (E §1). The matrix form is G = Σ w φφᵀ, b = Σ w φ y.
Worked: 100 slip frames with σ_y = 0.2 (grip units) give σ_θ = 0.2/√100 = 0.02. That holds only if the frames are independent. Within one slip they are not, so count by event or cap w per event.

**15. Learned τ.** a = sigmoid(θ), the current `LearnedEMA` (`guesser.py:270-282`). Gated form: a_t = exp(−Δ_t/τ) with Δ_t = softplus(wᵀh_t + b).
Worked: d ln τ/dθ ≈ 0.99 at T = 1 s, so one step in θ changes τ by about ×e (R6). The gated form can freeze the memory (Δ_t → 0) between events.

**16. Distance fade.** a_t = exp(−v_t·Δt/L), with weight sum W_t = a_t·W_{t−1} + (1 − a_t) and mean s_t/W_t.
Worked at our speeds, L = 1 m: 0.5 m/s → T_eff = 2 s. 6 m/s → a = 0.887, T_eff = 0.17 s. 8 m/s → a = 0.852, T_eff = 0.125 s. At race speed this forgets almost as fast as F1, which is the wrong direction for constants that stay fixed in each episode.

**17. Normalisation.** z = clamp((x − x_m)/x_s, −10, 10), with train-only mean and std (`dataset.py:172-173`, `guesser.py:189`). The robust option is (x − median)/(0.7413·IQR), with asinh for heavy tails.
Worked (illustrative, not measured): a channel with mean −0.98 and std 0.05 maps raw 0 to +19.6, which is clamped to +10. That is what `fill_zeros` feeds such a channel (C7).

**18. Start fill + mask + age.** The fake F1/F2 rows get m_i = 0, where m_i = 1[age_i < n] (`sense.py:157`).
Worked: on the first tick, 17 of the 18 F1/F2 rows are fake. That is 1,020 of the 1,080 F1/F2 numbers at 60 channels. A random fill puts N(0,1) noise (after normalising) into all of them.

**19. Physics channels (H4).** τ_knee = k_p(s·a − q) − k_d·q̇. τ_w = k_d,w(s_w·a − ω), capped and divided by r. Plus rim speed ω·r, pitch and roll (`sense.py:72-86`).
Worked: wheel force cap 14/0.086 = 162.8 N. The cap reaches 0 at ω = 45 rad/s = 3.87 m/s rim speed, below race speed (U2).

**20. Delay features (lag cross-moments).** EMA_T(a_{t−k}·Δq̇_t), k = 0…5. Here a is the last action and Δq̇ the change in joint speed.
Worked: cmd delay 0–3 ticks plus obs delay 0–2 ticks covers 0–5 ticks, so 6 lags per chosen channel. For 16 joints that is 96 numbers, or 24 if pooled per leg.

---

## 3. What sense.py does today vs the options

| Topic | Today (file:line) | Options from the checked material |
|---|---|---|
| F1 | 10 raw frames, ages 0–0.18 s (`sense.py:113, 150`) | 10 / 16 / 25 frames (E). A–D do not read F1/F2; they read the per-tick stream (`nets.py:4-6`). D tokens do. |
| F2 | Every 5th frame, ages 10–45, no filter (`sense.py:151-152`) | 5-box or longer low-pass before thinning; Gamma/Laguerre taps; Haar details |
| Fades | Option C on raw channels; H1 1 s + 3 s (`sense.py:113`), bank 0.1–6.4 s (`:28`), A–D 0.25–5 s (`nets.py:28`) | Add T = ∞ running mean / LegS; apply fades to evidence channels, not only raw q, q̇ |
| Age / support | `use_count` = min(n, 50)/50, flat after 1 s (`:155`); A–D log(1 + t) (`nets.py:43`) | log n, or the option C variance factor √((1−aⁿ)/(1+aⁿ)) per fade; per-statistic support P_t |
| Start fill | Random N(mean, std) + mask, decided 23 Nov (`sense.py:40-51`); robot path unseeded | Train mean (0 after normalising) + mask; copies + mask; learned fill row (`guesser.py:44`) |
| Normalising | Mean/std, clamp ±10, after features (`guesser.py:189`) | Median/IQR + asinh on heavy-tailed physics channels |
| Physics | Knee + wheel only, asin pitch/roll (`sense.py:72-86`) | Add hip/thigh torques, effort ratios, total power Σ τ·q̇, atan2 roll; check the wheel cap at speed |
| Event memory | None | Max / count / recency per event type; Gaussian evidence accumulators for grip, motor, payload |
| Delay | Only through F1 | Lag cross-moments k = 0…5 |
| Streaming | `np.vstack` copy per tick (`:136`) | Ring buffer |
| T* tooling | Global T* table and one global T_eff (`fades.py:17-63`) | Per-guess Jacobian or permutation read of fade use; skip T* for yes/no and event-gated targets |

Nothing in this table is a choice. Each row is a list of options to discuss.

---

## 4. Testable hypotheses

Each one names the change, what to measure, and what would count against it.
All compare on the held-out 20 % split, per guess, sliced by time since start and by before/after the first event.

1. **Episode mean (T = ∞) on raw channels.** Adding one running-mean bank (7 above) raises the NLL gain of the constants at t > 6 s compared with the 5 s fade alone. Against: no gain at t > 6 s. Then retention is not the bottleneck, and writing or observability is.
2. **Evidence accumulators.** Slip-gated (P_t, b_t) for grip and saturation-gated ones for motor lower grip/motor NLL after the first event, and make 68 % coverage before it closer to 68 %. Against: gain only on the episodes used to tune the gates.
3. **Fill.** Train-mean fill + mask against random fill + mask: lower NLL and lower spread across repeat resets in t < 0.9 s, with no change after 1 s. Against: equal NLL in t < 0.9 s. Then the mask already handles the noise.
4. **Age for H1.** Replacing min(n, 50)/50 with log n improves H1 constant calibration at 2–12 s. Against: no change, because the fades already carry age.
5. **Filtered F2.** A 5-box before thinning keeps vx R² and improves contact AUC on 3–4 Hz gaits. Against: a drop on push/drop yes/no targets, where peaks matter.
6. **Physics +.** Hip/thigh torques improve use_j R² for those 8 joints. Fixing the wheel cap at speed (U2) changes wheel-force channel use above 4 m/s. Against: no gain over raw q, q̇, action.
7. **Delay lags.** Lag cross-moments k = 0…5 raise R² for cmd_delay_ms and obs_delay_ms. E predicts the sum of the two delays is easier than each one alone; test both.
8. **Distance fade.** No gain over the time fade on constants fixed per episode (ICC 1). It forgets faster at race speed (T_eff 0.125 s at 8 m/s). Against: a gain only on standing segments.
9. **T* theory.** Per-guess Jacobian T_eff matches `fades.py` T* for smooth fast states (vx, height) but not for yes/no or event-gated targets (C12). Against: a match on all of them.
10. **Learned τ.** Learned (logit-a) fades start at the bank values and stay within ×2 of them for the fast states. The constants' fades move to the longest allowed value. Against: they stay at their start values (weak gradient over truncated sequences).

---

## 5. Open items for the user

- U2: the official wheel no-load speed and how the cap should behave above 45 rad/s.
- U3: the gravity sign convention in `collect.py`.
- U1: citation venues before any of them go into a report.

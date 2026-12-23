# Stage 2 Estimator (Pulsar) — Training Design, Data Processing, Code Audit & Experiment Plan

**System Baseline Parameters (used throughout)**
- Control/sensing rate: $f_s = 50\text{ Hz}$, step period $\Delta t = 0.02\text{ s}$ ($20\text{ ms}$), episode horizon $T_{\max} = 12\text{ s}$ ($L_{\max} = 600$ steps).
- Dataset (32k collection): $N_{\text{ep}} = 29,022$ episodes across $8$ driver policies ($4$ gait families); $96.74\text{ h}$ recorded ($17.41\text{M}$ steps); $74.3\text{ h}$ pre-fall ($13.374\text{M}$ valid steps; mean valid length $\bar{L} = 460.8$ steps $= 9.22\text{ s}$).
- Fall statistics: $38.5\%$ fall ($N_{\text{fall}} = 11,173$, median $4.0\text{ s} = 200$ steps, implied mean $4.77\text{ s} = 238.5$ steps); $61.5\%$ survive ($N_{\text{surv}} = 17,849$, $600$ steps $= 59.50\text{ h}$).
- Split (64 / 16 / 20): $18,574$ train ($8.56\text{M}$ steps) / $4,644$ val ($2.14\text{M}$ steps) / $5,804$ test ($2.67\text{M}$ steps).
- I/O & budget: input frame $x_t \in \mathbb{R}^{60}$; $K = 53$ default targets ($K_G = 42$ Gaussian: $10$ fast, $16$ world constants, $16$ joint efforts `use_j`; $K_B = 11$ Bernoulli: $4$ `contact`, $4$ `slip_flag`, $3$ events; $K_B = 12$ once `fall_within_H` is added). Parameter budget $P \approx 0.4\text{M}$ ($1.6\text{ MB}$ fp32).
- Pi-class CPU step-latency baseline (unmeasured; roofline estimate for Cortex-A72/A76 single core): reading $1.6\text{ MB}$ weights at $4\text{–}12\text{ GB/s}$ effective bandwidth + $2P \approx 0.8\text{ MFLOPs}$ GEMV + $\sim 0.2\text{ ms}$ runtime overhead gives $\sim 0.4\text{–}1.5\text{ ms}$ per $20\text{ ms}$ step for step-wise MLP/GRU/LRU/ring-TCN.

---

## 0. Forensic Audit of `guesser.py` and `train.py`

Before running any 32k experiments, twelve concrete defects in the provided code must be resolved.

| # | Location | Defect | Quantitative Impact on 32k Set | Required Fix |
|---|---|---|---|---|
| **B1** | `train.py` `_pad()` + `run_batches` | Pre-loads entire padded train+val `f12`, `ch`, `y`, `nxt`, `act` onto GPU. | `f12` ($1080$ floats) $\times 23,218$ eps $\times 600 \times 4\text{ B} = \mathbf{60.2\text{ GB}}$; total $\mathbf{69.5\text{ GB}}$ before activations. Immediate OOM on A100-40GB; near-OOM on 80GB. | Keep dataset in pinned host RAM; stream length-bucketed batches to GPU ($64 \times 600 \times 167 \times 4\text{ B} = \mathbf{25.6\text{ MB}}$/batch). Compute `f12` on GPU if needed. |
| **B2** | `train.py` `train_nn` (`seq=True`) & `guesser.py` `SequenceGuesser` | Hardcodes `slices={"F1":..., "F2":...}`, dropping `"mask"` and `"count"`. Normalises `f12` blindly; never clamps `chn = (ch - ch_m) / ch_s`. | Start-of-episode cold-start mask is lost in sequence models; raw sensor spikes enter GRU/EMA unclamped. | Pass explicit `valid_mask` / `t_norm` channel to sequence models; clamp `chn` to $[-10, 10]$; preserve $0/1$ mask in `SequenceGuesser`. |
| **B3** | `guesser.py` `to_units()` vs `train.py` | `train.py` undoes `log(pos_weight)` on test predictions *outside* the model, while `to_units()` returns raw `sigmoid(o["logit"])`. `logit_shift` is not a `Scalers` buffer. | Any downstream reader (S3/S4/S5) calling `model.predict(x)` receives probabilities inflated by up to $+\log 50 = +3.91$ logits. | Register `logit_shift` as a buffer in `Scalers` and apply `sigmoid(o["logit"] + sc.logit_shift)` inside `to_units()`. |
| **B4** | `guesser.py` `LOG_SIG = (-7.0, 5.0)` | Lower bound $\sigma_{\min} = e^{-7} = 9.12 \times 10^{-4}$ SD; upper bound $e^{5} = 148.4$ SD. | On a 95% nominal pile, $\sigma \to e^{-7}$ yields gradient $\propto 1/\sigma^2 = 1.2\times 10^6$ on rare off-nominal rows; upper bound lets hard heads inflate $\sigma$ and starve $\mu$ gradients. | Tighten to $\sigma \in [0.05, 5.0]$ SD (softplus parametrisation) + $\beta$-NLL. |
| **B5** | `guesser.py` `loss()` | `sum(parts.values())` adds mean over $42$ Gaussians to mean over $11$ Bernoullis 1:1. | Each Bernoulli head gets $42/11 = \mathbf{3.82\times}$ the weight of each Gaussian head; $16$ correlated `use_j` heads take $38\%$ of Gaussian weight. | Use explicit per-head / per-group weighting (Section 2.3). |
| **B6** | `train.py` `select="per_guess"` | `score = mean(per_head - prior)` averages raw nats across all 53 heads. | A 95% nominal-pile constant can gain **$-3.3\text{ nats}$** purely by shrinking $\sigma$ on nominal rows with $R^2=0$ off-nominal, swamping a 2%-base-rate event head whose entire entropy is $0.098\text{ nats}$. | Use group-balanced, prior-normalised selection + off-nominal constant slice (Sections 2.3, 3.5). |
| **B7** | `train.py` `DEFAULT_TRAIN` | `seq_batch = 8`, `wd = 1e-4`, no dropout anywhere in `guesser.py`. | For a constant off-nominal in $10.25\%$ of episodes ($2,976/29,022$), $0.8975^8 = \mathbf{42.1\%}$ of batches have **zero** off-nominal episodes. | Increase `seq_batch` to $64$ ($P(\text{zero}) = 0.10\%$); add dropout ($0.1\text{–}0.2$) and LayerNorm; raise `wd` to $10^{-3}\text{–}10^{-2}$ (excluding biases/norms/time constants). |
| **B8** | `guesser.py` `LearnedEMA` | Python `for t in range(600)` loop + `s / (1 - apow)` without clamp; `theta` receives AdamW weight decay. | 600 tiny kernel launches/step (slow GPU training); `1 - apow` underflows at large $\tau$; weight decay pulls $\theta \to 0 \implies a = 0.5 \implies \tau = 29\text{ ms}$, erasing long memory. | Vectorise via FFT/parallel associative scan; clamp `1 - apow` $\ge 10^{-6}$; set `weight_decay=0` on $\theta$. |
| **B9** | `train.py` `run_batches` (`seq=True`) | `nll.sum() / ok.sum()` weights each step equally across an episode batch. | Surviving 12 s episodes ($600$ steps) receive $2.52\times$ the gradient weight of falling episodes (mean $238.5$ steps), which carry disproportionate off-nominal delay/grip signal. | Weight per-episode (or per-window) equally, or apply inverse-length episode weighting for world constants. |
| **B10** | `train.py` calibration `ck` | `ck = sqrt(nanmean(z**2, 0))` globally per head; not applied to MDN components. | Non-robust to rare outliers (one $z=50$ point in $10^4$ inflates $\overline{z^2}$ by $+0.25$); ignores nominal vs off-nominal heteroscedasticity. | Use NLL-optimal / winsorised or conformal scaling, stratified by regime/time (Section 2.5). |
| **B11** | `train.py` `DS.split(data.epi)` | Random split by episode ID only. | If multiple episodes share world parameters or if driver policies correlate with failure modes, no held-out driver or stratified off-nominal guarantee exists. | Group by `world_id`, stratify by `(driver, fell, off_nominal)`, plus a separate held-out driver/gait-family fold (Section 1.4). |
| **B12** | `guesser.py` `Core` (H5) & `Attention` | H5 predicts raw $x_{t+1}$ (dominated by $q_t$) with un-detached `out["mu"]`; `Attention` silently ignores `mdn` and `h5_summary`. | H5 spends capacity copying $q_t \to q_{t+1}$ instead of learning dynamics; un-detached `mu` can distort state heads. | Predict residual $\Delta x_t = x_{t+1} - x_t$ (and multi-step $\Delta x_{t+\delta}$); test `detach(mu)` ablation; assert unsupported flags in `Attention`. |

---

## 1. Data Processing of the 32k Dataset

### 1.1 Nominal Piles (77–98 % Rows at Nominal) & Reweighting / Balanced Sampling

- **What it is:** Combining (a) episode-level stratified oversampling of off-nominal worlds with (b) exact Bayesian prior-shift correction at inference, contrasted against per-head off-nominal loss weighting.
- **How it works (maths):**
  Let $k \in \{1,\dots,16\}$ index a world constant $z_k$ with nominal value $z_{k,\text{nom}}$, true prior density $p(z_k) = (1 - \pi_k)\delta(z_k - z_{k,\text{nom}}) + \pi_k p_{\text{off}}(z_k)$, where $\pi_k \in [0.02, 0.23]$ is the row-level off-nominal probability (smaller than the episode-level rate $p_{\text{ep},k} \in [0.103, 0.235]$ because off-nominal worlds fall earlier: if $p_{\text{ep},k} = 0.103$ and off-nominal episodes average $4.0\text{ s}$ vs $10.0\text{ s}$ nominal, then $\pi_k = \frac{0.103 \times 4}{0.103 \times 4 + 0.897 \times 10} = 0.044$).
  1. *Episode importance sampling:* Assign episode $e$ sampling probability $q(e) \propto 1 + \alpha \sum_{k=1}^{16} \mathbb{I}[z_{e,k} \neq z_{k,\text{nom}}] / p_{\text{ep},k}$ with tuning scalar $\alpha > 0$. Define the oversampling ratio for constant $k$:
     $$\rho_k = \frac{q(z_k \neq z_{k,\text{nom}}) / q(z_k = z_{k,\text{nom}})}{p(z_k \neq z_{k,\text{nom}}) / p(z_k = z_{k,\text{nom}})} \ge 1$$
     Effective sample size under weights $w_e = p(e)/q(e)$ is $N_{\text{eff}} = \left(\sum_e w_e\right)^2 / \sum_e w_e^2$ (Kish, 1965, Wiley).
  2. *Exact prior-shift correction (Elkan, 2001, IJCAI):* Under a tilted training distribution $q(z_k) \propto \lambda(z_k) p(z_k)$, a Bayes-optimal model learns $q(z_k \mid x_{1:t}) \propto \lambda(z_k)\, p(z_k \mid x_{1:t})$. For a binary indicator $I_k = \mathbb{I}[z_k \neq z_{k,\text{nom}}]$ (e.g., in a spike-and-slab head, Section 2.2), the exact log-odds correction is:
     $$\operatorname{logit} p(I_k = 1 \mid x_{1:t}) = \operatorname{logit} q(I_k = 1 \mid x_{1:t}) - \log \rho_k$$
     For a single Gaussian head, importance reweighting of the *loss* without tilting the *posterior* is impossible if $w(z_k)$ depends on $z_k$ (reweighting NLL by $w(z_k)$ shifts the optimal mean toward the high-weight tail!). Instead, **per-episode importance sampling with $\rho_k \in [2, 4]$** works cleanly ONLY when paired with a **Spike-and-Slab head** (so $-\log\rho_k$ exactly restores the true posterior) OR when **reweighting is restricted to training epoch warm-up** followed by unweighted fine-tuning on the true distribution.
  - *Alternative (effective-number weighting; Cui et al., 2019, CVPR):* $w_k = \frac{1 - \beta_{\text{cb}}}{1 - \beta_{\text{cb}}^{n_k}}$ with $\beta_{\text{cb}} = (N-1)/N$, applied only to separate off-nominal heads or balanced across constants rather than inside a single Gaussian NLL.
- **Why it should work for our problem:** At $98\%$ nominal rows, a standard SGD mini-batch delivers $\sim 50\times$ more nominal than off-nominal gradients; the trunk allocates capacity to fitting minor nominal-world kinematics rather than learning subtle off-nominal signatures (`grip`, `battery_r`, `air_drag`). Oversampling off-nominal episodes by $\rho_k \approx 3$ triples gradient signal-to-noise on slow constants while keeping $N_{\text{eff}} > 0.6 N_{\text{train}}$.
- **When it fails:** If applied to a single unimodal Gaussian head *without* prior correction, it biases $\hat{\mu}$ away from nominal before evidence arrives (violating Bayes optimality at $t < t_{\text{ev}}$ and inflating NLL on the $77\text{–}98\%$ nominal rows). Also fails if $\rho_k > 10$ (collapses $N_{\text{eff}}$ and causes rapid memorisation of the $2,976$ off-nominal worlds).
- **Cost per 20 ms step:** $0\text{ FLOPs}$ (sampling is training-only; optional $-\log\rho_k$ subtraction on 16 spike-and-slab logits is $16\text{ FLOPs}$, $< 10^{-4}\text{ ms}$).
- **Testable hypothesis:** *Prediction:* Oversampling off-nominal episodes ($\rho_k \approx 3$) paired with a spike-and-slab head + exact $-\log\rho_k$ correction improves post-evidence off-nominal $R^2$ on the 6 most nominal-piled constants by $\ge +0.08$ while keeping all-row NLL within $\pm 0.02$ nats of unweighted training. *Experiment:* Phase 2 cells $(D_0, L_2)$ vs $(D_1, L_2)$ on the top-2 architectures.

### 1.2 Fall Data: Cut at First Bad Step, Time-to-Fall Tagging, and `fall_within_H` Head

- **What it is:** Truncating episodes at the first unrecoverable failure step $t_{\text{cut}}$, tagging every valid step with right-censored time-to-fall $\tau_{\text{fall}}(t)$, and supervising a calibrated binary hazard head $y_{\text{fall},H}(t)$ (plus optional multi-horizon discrete-time survival heads).
- **How it works (maths):**
  Let $t_{\text{cut}} \in \{1,\dots,L_{\max}\}$ be the first tick where any failure predicate fires (e.g., body roll/pitch $|\phi|,|\theta| > \theta_{\text{crit}}$, base height $h < h_{\text{crit}}$, or non-foot link ground contact; $t_{\text{cut}} = \infty$ if the episode survives to $L_{\max} = 600$). All steps $t \ge t_{\text{cut}}$ are dropped (`valid[t] = False`).
  Define time-to-fall (seconds):
  $$\tau_{\text{fall}}(t) = (t_{\text{cut}} - t)\,\Delta t \quad [\text{s}], \qquad t \in \{0, \dots, \min(t_{\text{cut}}, L_{\max}) - 1\}$$
  For horizon $H \in \{0.5\text{ s}, 1.0\text{ s}\}$ ($K_H = H/\Delta t \in \{25, 50\}$ steps), the label is:
  $$y_{\text{fall},H}(t) = \begin{cases} 1 & \text{if } t_{\text{cut}} < \infty \text{ and } 0 < t_{\text{cut}} - t \le K_H \\ 0 & \text{if } (t_{\text{cut}} < \infty \text{ and } t_{\text{cut}} - t > K_H) \text{ or } (t_{\text{cut}} = \infty \text{ and } L_{\max} - t > K_H) \\ \text{NaN (right-censored)} & \text{if } t_{\text{cut}} = \infty \text{ and } L_{\max} - t \le K_H \end{cases}$$
  - **Worked numbers for Pulsar:**
    - $H = 0.5\text{ s}$ ($K_H = 25$): $17,849 \times 25 = 446,225$ right-censored steps ($3.34\%$ of $13.374\text{M}$ valid steps) must be masked `NaN`. Positive steps $\approx 11,173 \times 24.6 \approx 275\text{k}$ (slight reduction for episodes falling in $<0.5\text{ s}$). True base rate $\pi_{0.5} \approx 275\text{k} / 12.93\text{M} = \mathbf{2.13\%}$.
    - $H = 1.0\text{ s}$ ($K_H = 50$): $17,849 \times 50 = 892,450$ censored steps ($6.67\%$). Positive steps $\approx 540\text{k}$; base rate $\pi_{1.0} \approx 540\text{k} / 12.48\text{M} = \mathbf{4.33\%}$.
  - *Multi-horizon discrete-time survival extension (Cox, 1972, JRSS-B; Gensheimer & Narasimhan, 2019, PeerJ):* Predict conditional step-bin hazards $h_j(t) = P(t_{\text{cut}} \in (t+b_{j-1}, t+b_j] \mid t_{\text{cut}} > t+b_{j-1}, x_{1:t})$ over bins $b = (0.25, 0.5, 1.0, 2.0)\text{ s}$. Then $P(\text{fall within } b_m) = 1 - \prod_{j=1}^{m}(1 - h_j(t))$, guaranteeing monotonic probabilities across horizons ($p_{0.5} \le p_{1.0}$) and letting S3/S5 pick the reaction horizon without retraining.
- **Why it should work for our problem:** Post-fall tumbling violates normal contact/wheel kinematics and corrupts gradients for `vx`, `contact`, and world constants. Masking the last $H$ seconds of surviving episodes prevents systematic false-negative bias (an episode about to fall at $12.2\text{ s}$ is not a guaranteed safe state at $11.5\text{ s}$). Comparing $H=0.5\text{ s}$ vs $1.0\text{ s}$ trades off warning lead time for S5 guard (at $2\text{ m/s}$ and $4\text{ m/s}^2$ deceleration, stopping takes $0.5\text{ s}$) against predictability.
- **When it fails:** If $t_{\text{cut}}$ is defined too late (after the robot is already mid-air/inverted), the last $0.2\text{ s}$ before $t_{\text{cut}}$ makes $H=0.5\text{ s}$ trivially easy (high AUC on already-doomed states) while hiding poor skill at $\tau_{\text{fall}} \in [0.3, 1.0]\text{ s}$. Conversely, if $t_{\text{cut}}$ is too early (minor stumble that recovers), surviving episodes get falsely tagged as falls. Always evaluate `fall_within_H` stratified by $\tau_{\text{fall}} \in (0, 0.25], (0.25, 0.5], (0.5, 1.0]\text{ s}$.
- **Cost per 20 ms step:** $1$ extra logit ($128$ params, $256\text{ FLOPs}$, $< 10^{-4}\text{ ms}$); $4$-bin survival adds $512$ params ($< 10^{-3}\text{ ms}$).
- **Testable hypothesis:** *Prediction:* Masking right-censored tail steps ($L_{\max} - t \le K_H$) reduces Brier error on $t \in [11, 12]\text{ s}$ by $\ge 15\%$; $4$-bin survival matches or beats standalone $H=0.5\text{ s}$ and $H=1.0\text{ s}$ heads in AUC at $\tau_{\text{fall}} \in [0.3, 0.8]\text{ s}$ while eliminating monotonicity violations ($p_{0.5} > p_{1.0}$). *Experiment:* Phase 3 ablation comparing $H=0.5\text{ s}$, $H=1.0\text{ s}$, and 4-bin survival on the top architecture.

### 1.3 Episode vs Window Sampling

- **What it is:** Length-bucketed full-episode training ($L \le 600$) with episode-normalised loss, compared against fixed-length truncated windows ($W \in \{128, 256\}$) and Truncated BPTT (Williams & Peng, 1990, Neural Computation).
- **How it works (maths):**
  - *Full-episode length-bucketed batching:* Sort/group training episodes into $4$ length buckets $[1, 150], (150, 300], (300, 450], (450, 600]$ (with bucket-level shuffling each epoch). Each batch of $B = 64$ episodes pads only to the bucket max $L_b$, reducing wasted padding compute from $1 - 460.8/600 = 23.2\%$ down to $\sim 5\%$.
  - *Episode-normalised loss vs step-normalised loss:* For episode $e$ of valid length $L_e$, step-level loss averages over $\sum_e L_e$, giving a $600$-step survivor $2.52\times$ more weight than an average $238.5$-step falling episode. Episode-normalised loss uses per-step weight $w_{e,t} = 1 / L_e$ for world constants (so every world counts equally regardless of survival time) while keeping uniform per-step weight $w_{e,t} = 1$ for fast states and events (which vary step-by-step):
    $$\mathcal{L}_{\text{const}} = \frac{1}{B}\sum_{e=1}^{B} \frac{1}{L_e}\sum_{t=1}^{L_e} \ell_{\text{const}}(e, t), \qquad \mathcal{L}_{\text{fast}} = \frac{\sum_{e,t} \ell_{\text{fast}}(e,t)}{\sum_e L_e}$$
  - *Cold-start alignment:* Full episodes always begin at $t = 0$ with empty state ($h_0 = 0$, fill + mask $= 0$), matching real deployment 1:1. Random mid-episode windows $t_0 \sim \text{Unif}(0, L_e - W)$ with $h_0 = 0$ break the $t = 0$ cold-start distribution (mid-stride start) AND truncate the maximum memory horizon to $W\Delta t$ ($2.56\text{ s}$ for $W=128$, $5.12\text{ s}$ for $W=256$ — fatal for learning $10\text{ s}$ constants!). If mid-episode estimator restarts are desired, apply random start-crop augmentation to only $10\%$ of batches.
  - *Why TBPTT is unnecessary here:* $L_{\max} = 600$ with a $0.4\text{M}$ model and $B = 64$ requires only $\sim 1.5\text{–}3.0\text{ GB}$ of activation VRAM in bf16/fp32 — full BPTT over all 600 steps fits effortlessly on an A100-40GB once bug **B1** is fixed!
- **Why it should work for our problem:** Full BPTT over $600$ steps gives exact gradients across the full $12\text{ s}$ horizon needed for slow constants (`battery_r`, `grip` after a late slip at $t=7\text{ s}$), preserves exact $t=0$ cold-start statistics, and episode-normalisation stops surviving nominal episodes from drowning out shorter off-nominal falling episodes.
- **When it fails:** Length-bucketing correlates batch composition with failure/off-nominal status (short buckets are 100% falling episodes, long buckets are 100% survivors!), which creates high gradient variance between batches. **Mitigation:** Mix episodes from all lengths inside each batch (no pure-short buckets); on an A100, $23\%$ padding waste adds only $\sim 0.8\text{ s/epoch}$ and completely eliminates bucket-correlation bias! (Alternatively, use `torch.nn.utils.rnn.pack_padded_sequence` for GRU / masked padding for TCN/LRU.)
- **Cost per 20 ms step:** $0\text{ FLOPs}$ (training-only).
- **Testable hypothesis:** *Prediction:* Full-episode ($L=600$) unbucketed batches ($B=64$) with $1/L_e$ constant weighting outperform $W=200$ random windows on $t \in [6, 12]\text{ s}$ constant NLL gain by $\ge 0.06$ nats and outperform step-weighted batches on off-nominal delay/grip $R^2$ by $\ge +0.05$. *Experiment:* Phase 1/2 ablation comparing $L=600$ ($1/L_e$) vs $L=600$ (step-weighted) vs $W=200$ windows on Candidate B/C.

### 1.4 Per-World Splits and Held-Out Driver Evaluation

- **What it is:** Hierarchical grouped splitting by `world_id` stratified on `(driver_id, fell, off_nominal_group)`, paired with an auxiliary Leave-One-Gait-Family-Out (LOGFO) evaluation protocol (Roberts et al., 2017, Ecography).
- **How it works (maths):**
  1. *Primary 64/16/20 split:* Partition unique `world_id` values (if each episode is a unique max-entropy world draw, `world_id == epi`; if any worlds are re-rolled across drivers, group all episodes of the same world into one split!). Stratify the world assignment across strata $s \in \{\text{driver} \in \{1..8\}\} \times \{\text{fell} \in \{0,1\}\} \times \{\text{any\_off\_nom} \in \{0,1\}\}$ ($32$ strata, $\sim 900$ episodes/stratum on average; verify every individual constant $k$ has $\ge 18\%$ of its off-nominal episodes in test, i.e., $\ge 535$ test episodes even for the rarest constant at $2,976$ total).
  2. *Held-out driver / gait-family split (LOGFO):* Hold out all episodes from 1 gait family ($2$ driver policies, $\approx 7,255$ episodes) or 1 driver ($\approx 3,628$ episodes) as `test_ood_driver`, splitting the remaining 3 gait families 80/20 into train/val. Measure transfer gap:
     $$\Delta_{\text{OOD}, k} = \text{NLL\_Gain}_k(\text{held-out driver}) - \text{NLL\_Gain}_k(\text{in-distribution test})$$
- **Why it should work for our problem:** S2 will ultimately run under **S4** (a newly trained policy, unseen in the 32k dataset!). A model that infers `vx` or `slope` by memorising a specific driver's gait frequency will achieve high in-distribution $R^2$ and fail under S4. LOGFO directly tests policy-invariant physics inference.
- **When it fails:** If one gait family uniquely excites a physical mode (e.g., only the fast-trot family triggers wheel slip or motor saturation), holding out that family creates an observability deficit rather than a generalisation failure. Must always report LOGFO conditioned on post-evidence slices (Section 4).
- **Cost per 20 ms step:** $0\text{ FLOPs}$.
- **Testable hypothesis:** *Prediction:* Models with physics channels (H4) or residual dynamics auxiliary loss (H5) exhibit a $\ge 30\%$ smaller LOGFO transfer gap $\Delta_{\text{OOD}}$ on `vx`, `contact`, and `payload` than raw-feature MLP/Transformer baselines. *Experiment:* Phase 4 LOGFO check on winner and runner-up (2 gait families held out).

### 1.5 Label Noise: The `push_recent` Bug (2/3 False Positives)

- **What it is:** Quantifying and correcting class-conditional asymmetric label noise in `push_recent`, where $2/3$ of positive labels have no true push.
- **How it works (maths):**
  Let $y \in \{0,1\}$ be true push, $\tilde{y} \in \{0,1\}$ be recorded label, $\pi = P(y=1)$, $\tilde{\pi} = P(\tilde{y}=1)$. Given no false negatives ($P(\tilde{y}=1 \mid y=1) = 1$) and $P(y=0 \mid \tilde{y}=1) = 2/3$, we have $\tilde{\pi} = 3\pi$, and the false-positive flip rate is:
  $$\eta_0 = P(\tilde{y}=1 \mid y=0) = \frac{2\pi}{1-\pi}, \qquad T = \begin{pmatrix} 1 - \eta_0 & \eta_0 \\ 0 & 1 \end{pmatrix}$$
  Under standard BCE on $\tilde{y}$, the Bayes-optimal output is:
  $$\tilde{p}^*(x) = P(\tilde{y}=1 \mid x) = \eta_0 + (1-\eta_0)\,p(x)$$
  If true push rate is $\pi = 0.015$, then $\tilde{\pi} = 0.045$ and $\eta_0 = 0.0305$: even when $p(x) = 0$, the model is forced to predict $3.05\%$ push probability, and every noisy $\tilde{y}=1$ row injects a wrong gradient into the shared trunk (amplified by `pos_weight` $\approx 21\times$!).
  **Three fixes in strict priority order:**
  1. *Upstream re-labelling (strongly preferred):* Recompute `push_recent` directly from simulator ground-truth external force/impulse logs (or body linear/angular momentum jump $\Delta p_t - \int F_{\text{contact}} dt$) before training. Zero statistical loss.
  2. *Forward loss correction (Patrini et al., 2017, CVPR):* If raw logs are unavailable and $\eta_0$ is known/estimated (and noise is feature-independent), keep model outputting clean $p_\theta(x)$ and train with:
     $$\mathcal{L}_{\text{fwd}}(p_\theta, \tilde{y}) = -\tilde{y}\log\big(\eta_0 + (1-\eta_0)p_\theta\big) - (1-\tilde{y})\log\big((1-\eta_0)(1-p_\theta)\big)$$
     Proven statistically consistent (Patrini et al., 2017, Theorem 2) when noise is class-conditional (independent of $x$).
  3. *Quarantine + Confident Learning (Northcutt et al., 2021, JAIR):* If the bug is **feature-dependent** (e.g., triggered by a specific gait or timer glitch — very likely for a sim bug!), forward correction is misspecified. In that case: **detach `push_recent` head gradients from the shared trunk** (`o["push"] = head(h.detach())`) and **exclude `push_recent` from early-stopping selection** until the simulator bug is fixed!
- **Why it should work for our problem:** Prevents a corrupted head (amplified by $20\text{–}50\times$ `pos_weight` and $3.8\times$ Bernoulli group weight in `guesser.py`) from poisoning the shared trunk representation and distorting model selection.
- **When it fails:** Forward correction fails if the 2/3 false positives are *systematically correlated with $x_t$* (e.g., phantom push tags fired during landing impacts), in which case $\eta_0(x)$ is non-constant and the model still learns the bug. Only upstream re-labelling truly solves feature-dependent label bugs.
- **Cost per 20 ms step:** $0\text{ FLOPs}$.
- **Testable hypothesis:** *Prediction:* Detaching `push_recent` from the trunk (or using re-labelled clean targets) eliminates spurious `push_recent` activations during normal stance impacts and improves `vx`/`contact` NLL by $\ge 0.005$ nats; if noise is uniform, Patrini forward correction recovers clean-label AUC within $0.02$ of re-labelled ground truth. *Experiment:* Inspect correlation of false `push_recent` flags with `contact`/time-of-episode first (5-min data audit); if feature-dependent, quarantine immediately.

### 1.6 Target Normalisation

- **What it is:** Replacing global `nanmean`/`nanstd` on heavily nominal-piled and strictly-positive targets with robust scale normalisation and domain-appropriate monotonic transforms.
- **How it works (maths):**
  1. *The nominal-pile SD trap:* For a target $y$ nominal on $1 - \pi$ of rows and off-nominal with std $\sigma_{\text{off}}$ on $\pi$ of rows (centered at $y_{\text{nom}}$), $\sigma_{\text{tot}} = \sqrt{\pi}\,\sigma_{\text{off}}$. At $\pi = 0.05$ ($95\%$ nominal), $\sigma_{\text{tot}} = 0.224\,\sigma_{\text{off}}$, so a $2\sigma_{\text{off}}$ off-nominal world sits at $z = 8.94$ SD ($z^2 = 80$, $20\times$ larger than an unpiled target!).
  2. *Off-nominal-anchored scaling:* For world constants with nominal piles ($\pi_k < 0.5$), centre at $y_{k,\text{nom}}$ (or train mean) and scale by **off-nominal RMS deviation**:
     $$s_k = \sqrt{\frac{1}{|\mathcal{O}_k|}\sum_{i \in \mathcal{O}_k} (y_{i,k} - y_{k,\text{nom}})^2}, \qquad \tilde{y}_k = \frac{y_k - y_{k,\text{nom}}}{s_k}$$
     where $\mathcal{O}_k = \{i : y_{i,k} \neq y_{k,\text{nom}}\}$. Now off-nominal values have unit RMS ($z \sim O(1)$), and nominal sits cleanly at $\tilde{y}_k = 0$!
  3. *Log-transform for positive multi-scale constants* (e.g., `air_drag`, `resistance`, `battery_r`, `sinkage`, `stickiness` if spanning orders of magnitude): let $u = \log(y + \epsilon)$ standardised to $\tilde{u} = (u - m_u)/s_u$. To keep NLL comparable in original physical units $y$, include the exact change-of-variables Jacobian:
     $$p_Y(y) = p_{\tilde{U}}(\tilde{u})\left|\frac{d\tilde{u}}{dy}\right| = \frac{p_{\tilde{U}}(\tilde{u})}{s_u (y + \epsilon)} \implies \text{NLL}_Y(y) = \text{NLL}_{\tilde{U}}(\tilde{u}) + \log s_u + \log(y + \epsilon)$$
     (Note: `log(y + eps)` is constant w.r.t. network parameters during training, so gradients are unaffected, but MUST be added when comparing NLL against untransformed models!)
  4. *`use_j` clipping:* Keep `use_j > USE_UNDEFINED` as `NaN` (already in `train.py` `guard()`); verify `USE_CLIP` does not create an artificial boundary spike at the clip value (if $>2\%$ of rows sit at `USE_CLIP`, treat as right-censored / Tobit NLL).
- **Why it should work for our problem:** Prevents $20\times$ gradient distortion on off-nominal rows of nominal-piled constants, ensures positive physical parameters never get negative Gaussian predictions, and places all 42 Gaussian heads on a uniform $O(1)$ off-nominal scale.
- **When it fails:** Log-transform hurts if a target can equal $0$ with high density (e.g., `rolling = 0` or `air_drag = 0` nominal), where $\log(y + \epsilon)$ depends sensitively on $\epsilon$. Apply log-transform *only* to strictly positive targets with $\max/\min > 5$.
- **Cost per 20 ms step:** $O(K_G)$ scalar ops ($< 10^{-4}\text{ ms}$).
- **Testable hypothesis:** *Prediction:* Scaling nominal-piled constants by off-nominal RMS $s_k$ (rather than full-dataset `nanstd`) reduces training gradient norm spikes by $>5\times$ and improves off-nominal $R^2$ on the 5 most piled constants by $\ge +0.04$ without changing architecture. *Experiment:* Phase 0/2 ablation on `Scalers.fit`.

---

## 2. Loss Functions, Uncertainty, Multi-Task Weighting & Calibration

### 2.1 Heteroscedastic Gaussian NLL Pitfalls & Fixes ($\beta$-NLL, Warm-up, $\sigma$ Floor)

- **What it is:** Diagnosing variance collapse and mean-gradient starvation in heteroscedastic Gaussian NLL (Nix & Weigend, 1994, IEEE ICNN) and fixing them via $\beta$-NLL (Seitzer et al., 2022, ICLR), variance warm-up, and a bounded softplus $\sigma$ floor.
- **How it works (maths):**
  Standard Gaussian NLL for target $y$ (standardised units, dimensionless) with outputs $(\mu, \sigma)$:
  $$\mathcal{L}_{\text{NLL}}(\mu, \sigma; y) = \frac{1}{2}\left(\frac{y - \mu}{\sigma}\right)^2 + \log\sigma + \frac{1}{2}\log(2\pi)$$
  Its gradients are:
  $$\frac{\partial \mathcal{L}_{\text{NLL}}}{\partial \mu} = -\frac{y - \mu}{\sigma^2}, \qquad \frac{\partial \mathcal{L}_{\text{NLL}}}{\partial \log\sigma} = 1 - \frac{(y - \mu)^2}{\sigma^2}$$
  Two coupled pathologies occur on Pulsar:
  1. *Mean-gradient starvation (Seitzer et al., 2022, ICLR):* Hard/poorly-fit points (off-nominal episodes early in training) inflate $\sigma$, which shrinks $\nabla_\mu$ by $1/\sigma^2$. Meanwhile easy/nominal points shrink $\sigma \to \sigma_{\min}$, multiplying their $\nabla_\mu$ by $1/\sigma_{\min}^2$. Under `LOG_SIG = (-7, 5)`, a nominal row ($\sigma = 0.01$) outweighs an off-nominal row ($\sigma = 1.0$) by **$10,000\times$** in $\nabla_\mu$, permanently locking $\mu$ onto the nominal pile!
  2. *Outlier gradient explosion:* A single unpredicted off-nominal point with $|y-\mu|=5$ and $\sigma = e^{-7}$ yields $|\nabla_\mu| = 6\times 10^6$ (clipped globally by `clip_grad_norm_(1.0)`, which **zeroes out gradients for all other 52 heads** for that step!).

  **Three complementary fixes:**
  1. **$\beta$-NLL (Seitzer et al., 2022, ICLR):** Multiply the per-element NLL by stop-gradient $\operatorname{sg}(\sigma^{2\beta})$ with $\beta \in [0, 1]$ (default $\beta = 0.5$):
     $$\mathcal{L}_{\beta\text{-NLL}}(\mu, \sigma; y) = \operatorname{sg}\!\left(\sigma^{2\beta}\right)\left[\frac{(y - \mu)^2}{2\sigma^2} + \log\sigma\right]$$
     Resulting gradients:
     $$\frac{\partial \mathcal{L}_{\beta\text{-NLL}}}{\partial \mu} = -\frac{y - \mu}{\sigma^{2(1-\beta)}}, \qquad \frac{\partial \mathcal{L}_{\beta\text{-NLL}}}{\partial \log\sigma} = \sigma^{2\beta}\!\left(1 - \frac{(y - \mu)^2}{\sigma^2}\right)$$
     At $\beta = 0.5$, $\nabla_\mu \propto -(y-\mu)/\sigma$ (100$\times$ gentler than $1/\sigma^2$), and the stationary point of $\nabla_{\log\sigma} = 0$ is **unchanged**: $\sigma^*(x) = \sqrt{\mathbb{E}[(y-\mu(x))^2 \mid x]}$!
  2. **Variance warm-up:** For epochs $e < E_{\text{warm}}$ (e.g., $E_{\text{warm}} = 5$ out of $50$), freeze $\log\sigma = 0$ (pure MSE/Huber on $\mu$) so $\mu(x)$ fits both nominal and off-nominal regimes first; then linearly ramp $\beta$-NLL variance gradient weight from $0 \to 1$ over epochs $[5, 10]$.
  3. **Smooth bounded $\sigma$ floor:** Replace `logsig.clamp(-7, 5)` with:
     $$\sigma = \sigma_{\min} + (\sigma_{\max} - \sigma_{\min})\,\operatorname{sigmoid}(s_{\text{raw}}) \quad \text{or} \quad \sigma = \sigma_{\min} + \operatorname{softplus}(s_{\text{raw}})$$
     with $\sigma_{\min} = 0.05$ SD (still allows $R^2$ up to $1 - 0.05^2 = 0.9975$ and caps $1/\sigma^2 \le 400$, a $3,000\times$ reduction in max gradient amplification vs $e^{-7}$!) and $\sigma_{\max} = 5.0$ SD.
- **Why it should work for our problem:** Directly resolves the exact mechanism by which nominal piles hijack heteroscedastic NLL and cause global gradient-clipping stalls across the 53 heads.
- **When it fails:** $\beta$-NLL at $\beta = 1.0$ weights $\nabla_{\log\sigma}$ by $\sigma^2$, slowing variance convergence on very crisp fast states (like `height` or `use_j` where true $\sigma \approx 0.1$ SD); $\beta = 0.5$ is the empirical sweet spot (Seitzer et al., 2022). Setting $\sigma_{\min}$ too large (e.g., $0.2$) caps achievable NLL on clean fast states (`vx`, `height`).
- **Cost per 20 ms step:** $0$ extra parameters; `softplus` replaces `exp`+`clamp` (identical cost, $< 10^{-3}\text{ ms}$).
- **Testable hypothesis:** *Prediction:* Replacing standard NLL (`LOG_SIG=(-7,5)`) with $\beta$-NLL ($\beta=0.5$) + 5-epoch variance warm-up + $\sigma_{\min}=0.05$ reduces global gradient-clipping trigger rate from $>30\%$ to $<5\%$ of steps and improves mean Gaussian $R^2$ on both fast states ($\ge +0.02$) and off-nominal constants ($\ge +0.06$) with equal or better calibrated NLL. *Experiment:* Phase 2 comparison $L_0$ vs $L_1$.

### 2.2 Mixture Heads (MDN) vs Spike-and-Slab Heads

- **What it is:** Modelling non-Gaussian / bimodal posteriors via either a general $M$-component Mixture Density Network (Bishop, 1994, Aston Tech. Rep. NCRG/94/004) or a structured **Nominal-Inflated Spike-and-Slab** head for world constants.
- **How it works (maths):**
  - *General MDN ($M$ components, already in `guesser.py`):*
    $$p(y \mid x) = \sum_{m=1}^{M} \pi_m(x)\,\mathcal{N}\!\left(y;\, \mu_m(x),\, \sigma_m^2(x)\right), \qquad \pi_m = \frac{e^{\ell_m}}{\sum_j e^{\ell_j}}$$
    Moment-matched output for S3/S4/S5: $\mu = \sum_m \pi_m \mu_m$, $\sigma^2 = \sum_m \pi_m (\sigma_m^2 + \mu_m^2) - \mu^2$.
  - *Nominal-Inflated Spike-and-Slab (recommended for the 16 world constants):*
    $$p(y_k \mid x_{1:t}) = (1 - q_k(x_{1:t}))\,\mathcal{N}\!\left(y_k;\, y_{k,\text{nom}},\, \sigma_{\text{spike}}^2\right) + q_k(x_{1:t})\,\mathcal{N}\!\left(y_k;\, \mu_{\text{off},k}(x_{1:t}),\, \sigma_{\text{off},k}^2(x_{1:t})\right)$$
    where $\sigma_{\text{spike}} = 0.02$ SD (fixed narrow kernel smoothing the Dirac mass at nominal), $q_k = \sigma(\ell_{\text{off},k}) \in (0,1)$ is the posterior probability that constant $k$ is off-nominal, and $(\mu_{\text{off},k}, \sigma_{\text{off},k})$ is trained with $\beta$-NLL **exclusively on off-nominal rows** (or via exact mixture NLL)!
    - Exact moment-matched summary for downstream readers (standardised with $y_{k,\text{nom}} = 0$):
      $$\mu_k = q_k \mu_{\text{off},k}, \qquad \sigma_k^2 = q_k \sigma_{\text{off},k}^2 + q_k(1 - q_k)\mu_{\text{off},k}^2 + (1-q_k)\sigma_{\text{spike}}^2$$
    - *Notice the exact Bayes behaviour:* When $t < t_{\text{ev}}$ (no evidence yet), $q_k = \pi_k$ (base rate), $\mu_{\text{off},k} = \bar{y}_{\text{off},k}$, and $(\mu_k, \sigma_k)$ automatically equals the exact prior mean and variance! When evidence arrives showing nominal, $q_k \to 0 \implies \sigma_k \to \sigma_{\text{spike}}$ cleanly without corrupting $\mu_{\text{off},k}$! When evidence arrives showing off-nominal, $q_k \to 1 \implies (\mu_k, \sigma_k) \to (\mu_{\text{off},k}, \sigma_{\text{off},k})$!
- **Why it should work for our problem:** The true data-generating prior for Pulsar's 16 world constants IS literally a spike-and-slab ($77\text{–}98\%$ point mass at nominal + continuous off-nominal slab). A unimodal Gaussian is severely misspecified here; a general $M$-component MDN suffers mode collapse and symmetry ambiguity; the Spike-and-Slab head matches the exact generative family, decouples *"is it off-nominal?"* ($q_k$) from *"what value is it?"* ($\mu_{\text{off},k}$), and allows exact prior-tilt correction $-\log\rho_k$ under balanced sampling (Section 1.1).
- **When it fails:** For continuous, non-piled fast states (`vx`, `vy`, `height`, `use_j`), there is no nominal spike — use unimodal $\beta$-NLL (or $M=2$ MDN only if genuine physical bimodality exists, e.g., slip vs stick). Also, if S3/S5 only read moment-matched $(\mu, \sigma)$, they cannot distinguish a $50/50$ bimodal belief from a wide unimodal belief unless $q_k$ is also exposed.
- **Cost per 20 ms step:** For the 16 world constants, Spike-and-Slab adds only $1$ extra output per constant ($16 \times 128 = 2,048$ params $= 0.5\%$ of budget; $\sim 4\text{ kFLOPs}$, $< 0.002\text{ ms}$). General $M=3$ MDN on all 42 Gaussians adds $42 \times 7 \times 128 = 37,632$ params ($\sim 9.4\%$ of budget; $\sim 75\text{ kFLOPs}$, $\sim 0.02\text{ ms}$).
- **Testable hypothesis:** *Prediction:* Spike-and-Slab on the 16 world constants beats both unimodal $\beta$-NLL and $M=3$ MDN by $\ge 0.15$ nats on all-row constant NLL AND $\ge +0.05$ on post-evidence off-nominal $R^2$, with zero mode collapse across 3 seeds. *Experiment:* Phase 2 comparison $L_1$ (unimodal $\beta$-NLL) vs $L_2$ (Spike-and-Slab on constants + unimodal on fast/effort) vs $M=3$ MDN.

### 2.3 Multi-Task Weighting (53 Heterogeneous Heads)

- **What it is:** Balancing gradient contributions across $K = 53$ heads of wildly different loss scales, entropies, and task redundancy using Group-Normalised Static Weights, Modified Uncertainty Weighting (Kendall et al., 2018, CVPR), GradNorm (Chen et al., 2018, ICML), or Group-PCGrad (Yu et al., 2020, NeurIPS).
- **How it works (maths):**
  Partition the $53$ (+1 fall) heads into $G = 4$ semantic groups: $\mathcal{G}_1$ Fast State ($10$ G + $8$ B = 18), $\mathcal{G}_2$ World Constants ($16$ G), $\mathcal{G}_3$ Events ($3$–$4$ B), $\mathcal{G}_4$ Effort `use_j` ($16$ G).
  1. *Group-balanced static weighting (baseline fix for bug **B5**):*
     $$\mathcal{L}_{\text{total}} = \sum_{g=1}^{4} \frac{\lambda_g}{|\mathcal{G}_g|} \sum_{k \in \mathcal{G}_g} \alpha_k\,\mathcal{L}_k$$
     Recommended initial group budgets: $\lambda = (\lambda_{\text{fast}}=0.35,\; \lambda_{\text{const}}=0.35,\; \lambda_{\text{event}}=0.20,\; \lambda_{\text{effort}}=0.10)$ (downweighting the 16 mutually correlated `use_j` heads so they don't dominate the trunk), with $\alpha_k = 1/\max(H_{\text{prior},k}, 0.1)$ for Bernoulli heads (or uniform $\alpha_k = 1$ with Logit-Adjusted BCE).
  2. *Uncertainty Weighting (Kendall, Gal & Cipolla, 2018, CVPR):*
     $$\mathcal{L}_{\text{UW}} = \sum_{k=1}^{K} \left(\frac{1}{2\tau_k^2}\mathcal{L}_k + \log\tau_k\right)$$
     **Critical mathematical bug if applied naively to Gaussian NLL:** Because continuous Gaussian NLL $\mathcal{L}_k$ can be **negative** (e.g., $\mathcal{L}_k = -2.0$ nats when $\sigma < 0.39$), $\frac{1}{2\tau_k^2}(-2.0) + \log\tau_k \to -\infty$ as $\tau_k \to 0$! **Fix:** Either shift to strictly non-negative excess loss $\tilde{\mathcal{L}}_k = \max(\mathcal{L}_k - \mathcal{L}_{\min,k}, 0)$ with $\mathcal{L}_{\min,k} = \log\sigma_{\min} + \frac{1}{2}\log(2\pi)$ (since $\mathcal{L}_{\text{NLL}} \ge \mathcal{L}_{\min,k}$ strictly!) and use $\log(1 + \tau_k^2)$ (Liebel & Körner, 2018, arXiv:1805.06334), or apply Kendall UW only to MSE/BCE components.
  3. *Group-GradNorm (Chen et al., 2018, ICML):* Maintain dynamic positive weights $w_g(t)$ ($g \in \{1..4\}$, $\sum_g w_g = 4$). Let $G_g(t) = \|\nabla_{W_{\text{last}}} (w_g \mathcal{L}_g)\|_2$ on the last shared trunk layer, $\bar{G}(t) = \frac{1}{4}\sum_g G_g$, relative loss ratio $\tilde{L}_g(t) = \mathcal{L}_g(t) / \mathcal{L}_g(0)$, inverse training rate $r_g(t) = \tilde{L}_g(t) / \frac{1}{4}\sum_j \tilde{L}_j(t)$. Update $w_g$ to minimise $\sum_g |G_g(t) - \operatorname{sg}(\bar{G}(t)\, r_g(t)^{\alpha_{\text{gn}}})|_1$ ($\alpha_{\text{gn}} \in [0.5, 1.5]$). Using $G=4$ groups instead of $K=53$ heads reduces extra backward passes from $53$ to $4$ ($\sim 1.4\times$ step time on last layer only!).
  4. *Group-PCGrad (Yu et al., 2020, NeurIPS):* Compute shared-trunk gradients $\mathbf{g}_1, \dots, \mathbf{g}_4$ for the 4 groups. For each pair $(i, j)$ in random order, if $\mathbf{g}_i \cdot \mathbf{g}_j < 0$, project:
     $$\mathbf{g}_i \leftarrow \mathbf{g}_i - \frac{\mathbf{g}_i \cdot \mathbf{g}_j}{\|\mathbf{g}_j\|_2^2}\,\mathbf{g}_j$$
     Sum the projected gradients. Requires $G = 4$ backward passes through the trunk ($\sim 2.5\times$ training time; infeasible at $K = 53$ where it needs $53$ backward passes and $1,378$ dot products).
- **Why it should work for our problem:** Fast states (`tau ~ 0.02–0.5 s`) and slow constants (`ICC = 1`) pull recurrent representations in opposing temporal directions (forgetting vs integrating); fixing `GS.loss`'s $3.8\times$ Bernoulli bias and `use_j` overweighting is mandatory, and Group-GradNorm / Group-PCGrad test whether active gradient conflict actually limits our 0.4M trunk.
- **When it fails:** Kendall UW with unshifted negative NLL diverges immediately. GradNorm requires strictly positive $\mathcal{L}_g(0)$ to define $\tilde{L}_g(t) = \mathcal{L}_g(t)/\mathcal{L}_g(0)$ (must shift by $-\mathcal{L}_{\min,g}$!). PCGrad slows training $2.5\times$ and can oscillate if one group's gradient is pure noise (e.g., noisy `push_recent`).
- **Cost per 20 ms step:** $0\text{ FLOPs}$ (training-only).
- **Testable hypothesis:** *Prediction:* Group-balanced static weights ($\lambda = (0.35, 0.35, 0.20, 0.10)$) outperform `GS.loss`'s current weighting on constant NLL gain by $\ge 0.05$ nats with no loss on fast states; Group-GradNorm/PCGrad add $< 0.02$ nats once $\beta$-NLL and group weights are applied (unless fast-vs-slow trunk conflict is severe, detectable via cosine similarity $\cos(\mathbf{g}_{\text{fast}}, \mathbf{g}_{\text{const}}) < -0.1$). *Experiment:* Log $\cos(\mathbf{g}_i, \mathbf{g}_j)$ during Phase 1; only run Group-PCGrad/GradNorm in Phase 2 if $\cos(\mathbf{g}_{\text{fast}}, \mathbf{g}_{\text{const}}) < -0.05$ persistently.

### 2.4 Class Imbalance (11–12 Bernoulli Heads)

- **What it is:** Comparing `pos_weight`-BCE + exact logit-shift (`train.py`), Logit-Adjusted BCE (Menon et al., 2021, ICLR), and Focal Loss (Lin et al., 2017, ICCV) across base rates $\pi_k \in [0.02, 0.80]$.
- **How it works (maths):**
  - *Weighted BCE + exact shift (current `train.py`, fixed per **B3**):*
    $$\mathcal{L}_{\text{wBCE}}(z, y) = -w y \log\sigma(z) - (1-y)\log(1-\sigma(z)), \qquad w = \operatorname{clip}\!\left(\frac{1-\pi}{\pi},\, 1,\, w_{\max}\right)$$
    Bayes optimum is $z^* = \operatorname{logit}(p) + \log w$, so $\hat{p} = \sigma(z - \log w)$. Pitfall: at $w = 50$, a single mislabelled positive (e.g., `push_recent`) exerts $50\times$ gradient force, destabilising the trunk.
  - *Logit-Adjusted BCE (Menon et al., 2021, ICLR):* Train raw logit $z$ directly against shifted target logit:
    $$\mathcal{L}_{\text{LA}}(z, y) = \operatorname{BCE}\!\left(z + \tau_{\text{la}}\log\frac{\pi}{1-\pi},\; y\right), \qquad \tau_{\text{la}} \in [0, 1]$$
    At $\tau_{\text{la}} = 0$, this is standard unweighted BCE (proper scoring rule, exact calibration). At $\tau_{\text{la}} = 1$, the model outputs the balanced-class log-odds ratio $\log\frac{p(x)/(1-p(x))}{\pi/(1-\pi)}$ WITHOUT multiplying gradients by $50\times$! True calibrated probability is recovered identically via $\hat{p} = \sigma\!\left(z + \tau_{\text{la}}\log\frac{\pi}{1-\pi}\right)$ (Wait: double-check sign! If $\mathcal{L} = \text{BCE}(z + \delta, y)$ where $\delta = \tau_{\text{la}}\log\frac{\pi}{1-\pi} < 0$ for rare $\pi < 0.5$, then at Bayes optimum $z^* + \delta = \operatorname{logit}(p) \implies \hat{p} = \sigma(z + \delta)$, and $z^* = \operatorname{logit}(p) - \delta = \operatorname{logit}(p) + \tau_{\text{la}}\log\frac{1-\pi}{\pi}$ is boosted for positives while gradient magnitudes stay $O(1)$!).
  - *Focal Loss (Lin et al., 2017, ICCV):* $-(1-p_t)^\gamma \log p_t$ ($\gamma = 2$). Strictly **not** a proper scoring rule: compresses predicted probabilities toward $0.5$ and requires post-hoc recalibration (Guo et al., 2017).
- **Why it should work for our problem:** For rare heads (`fall_within_H` $\pi \approx 2.1\text{–}4.3\%$, `saturated` $\pi \approx 2\text{–}10\%$, `slip_flag`), Logit-Adjusted BCE ($\tau_{\text{la}} = 1$) gives balanced-margin gradients without the $50\times$ gradient explosions of `pos_weight`, and yields exact calibrated probabilities when $+\delta$ is stored as a `Scalers` buffer.
- **When it fails:** If $\pi_{\text{train}} \neq \pi_{\text{deploy}}$ (e.g., real robot falls far less often than $38.5\%$ under S4!), the prior shift $\log\frac{\pi}{1-\pi}$ reflects sim-collection prevalence; S5 guard should threshold on the **likelihood ratio** $z = \operatorname{logit}(p) - \operatorname{logit}(\pi)$ (which $\tau_{\text{la}} = 1$ outputs directly!) rather than raw sim-prior $p$.
- **Cost per 20 ms step:** $K_B \le 12$ additions ($< 10^{-4}\text{ ms}$).
- **Testable hypothesis:** *Prediction:* Logit-Adjusted BCE ($\tau_{\text{la}} = 1$) matches or beats `pos_weight`-BCE on AUC for `fall_within_H`, `slip_flag`, and `saturated` while reducing val log-loss by $\ge 0.01$ nats and eliminating rare-event gradient spikes. *Experiment:* Phase 2 comparison $L_0$ (`pos_weight`-BCE) vs $L_1$ (Logit-Adjusted BCE).

### 2.5 Calibration (Temperature Scaling, Conformal Scaling, Isotonic Regression)

- **What it is:** Post-hoc recalibration of Gaussian spread $\sigma_k$ and Bernoulli probability $p_k$ on the held-out validation split ($4,644$ episodes, $2.14\text{M}$ steps) so downstream S3 (safe speed) and S5 (guard) receive trustworthy uncertainty.
- **How it works (maths):**
  1. *Gaussian spread calibration:*
     - Current `train.py` sets $c_k = \sqrt{\frac{1}{N}\sum_i z_{i,k}^2}$ where $z_{i,k} = (y_{i,k} - \mu_{i,k})/\sigma_{i,k}$. Note this IS the exact MLE of $c_k$ under Gaussian NLL, $\arg\min_c \sum_i (\log c + \frac{z_i^2}{2c^2})$, **but** it has zero breakdown point against outliers.
     - *Fix A — Winsorised/Huberised NLL scaling:* Clip $z_i^2$ at the $99.5$th percentile (or Huber loss on $z_i$) before computing $c_k$, and fit **two** scalars per nominal-piled constant: $c_{k,\text{early}}$ ($t < 2\text{ s}$) and $c_{k,\text{late}}$ ($t \ge 2\text{ s}$) — or use a 2-parameter power-law calibration $\sigma_{\text{cal}} = c_k \sigma^{\gamma_k}$ (minimised by 1D/2D L-BFGS on val NLL).
     - *Fix B — Split Conformal Calibration for safety-critical S3/S5 bounds (Romano et al., 2019, NeurIPS):* Compute non-conformity scores $s_i = |y_i - \mu_i| / \sigma_i$ on episode-subsampled validation rows (1 random step per val episode to ensure exchangeability across episodes, $N_{\text{cal}} = 4,644$). For target coverage $1 - \alpha$ (e.g. $68.3\%$ or $95\%$), set $q_{1-\alpha} = \operatorname{Quantile}_{\lceil (N_{\text{cal}}+1)(1-\alpha)\rceil / N_{\text{cal}}}(\{s_i\})$. Then $[ \mu_t - q_{1-\alpha}\sigma_t,\; \mu_t + q_{1-\alpha}\sigma_t ]$ has a distribution-free finite-sample marginal coverage guarantee $\ge 1 - \alpha$ on exchangeable test episodes!
  2. *Bernoulli calibration:*
     - *Temperature + Bias (Platt) Scaling (Platt, 1999; Guo et al., 2017, ICML):* Fit $(T_k > 0, b_k)$ on val unweighted log-loss:
       $$\hat{p}_{\text{cal},k} = \sigma\!\left(\frac{z_k + b_k}{T_k}\right)$$
       Requires only $2$ parameters per head (24 total), preserves exact ranking (AUC unchanged), smooth and monotonic.
     - *Isotonic Regression (Zadrozny & Elkan, 2002, KDD):* Fits a non-parametric monotonic step function $\hat{p}_{\text{iso}} = g_{\text{iso}}(\hat{p})$ minimising $\sum_i (g(\hat{p}_i) - y_i)^2$.
     - *Diagnostics:* Expected Calibration Error ($\text{ECE}$, 15 equal-mass bins) and Murphy's Brier decomposition (Murphy, 1973, J. Appl. Meteorol.): $\text{BS} = \text{REL} - \text{RES} + \text{UNC}$.
- **Why it should work for our problem:** S3 computes conservative speed bounds from $\mu_k \pm \kappa \sigma_k$; uncalibrated $\sigma_k$ causes either overly timid locomotion ($\sigma_k$ too large) or crashes ($\sigma_k$ too small). Temperature+bias scaling fixes any residual bias from Logit-Adjusted BCE or $\text{pos\_weight}$ clipping without overfitting rare events (on $4,644$ val episodes, `fall_within_0.5s` has $\sim 1,788$ falling episodes; isotonic regression overfits noisy steps in the high-probability tail whereas 2-parameter Platt/Temperature scaling has negligible variance).
- **When it fails:** Global scalar $c_k$ cannot fix *inverse* heteroscedasticity (if $\sigma(x)$ is uncorrelated with $|y-\mu|$); conformal guarantees weaken under distribution shift (held-out driver S4). Isotonic regression fails when val positive counts are small ($< 500$ independent episodes) and introduces discontinuous jumps harmful to continuous control readers (S4).
- **Cost per 20 ms step:** Storing $(c_k, \gamma_k)$ and $(T_k, b_k)$ in `Scalers`: $< 150\text{ FLOPs}$, $< 10^{-4}\text{ ms}$. (Isotonic lookup table via binary search is also fast, $\sim 0.01\text{ ms}$, but piecewise-constant.)
- **Testable hypothesis:** *Prediction:* 2-parameter $(c_k, \gamma_k)$ NLL scaling reduces Gaussian 68%/95% coverage error by $\ge 40\%$ relative to `train.py`'s scalar RMS $c_k$ on off-nominal slices; Temperature+bias scaling achieves lower test log-loss and ECE than Isotonic Regression on rare Bernoulli heads (`fall_within_H`, `saturated`). *Experiment:* Post-hoc evaluation on validation-fitted calibrators scored on test split (zero extra training runs!).

### 2.6 Auxiliary Next-Frame Prediction (H5)

- **What it is:** A training-only forward-dynamics decoder predicting the **frame residual** $\Delta x_t = x_{t+1}^{\text{dyn}} - x_t^{\text{dyn}}$ (and optionally multi-step $\Delta x_{t+5}$, $100\text{ ms}$ ahead) from current frame $x_t$, executed action $a_t$, state estimates $\mu_t$, and latent summary $m_t$ (Jaderberg et al., 2017, ICLR; Kumar et al., 2021, RSS).
- **How it works (maths):**
  Let $x^{\text{dyn}}_t \in \mathbb{R}^{38}$ denote the $38$ dynamic channels (gyro 3, gravity 3, joint angles 16, joint velocities 16). Replace raw next-frame prediction in `guesser.py` with **standardised residual prediction** over horizons $\delta \in \{1, 5\}$ ($20\text{ ms}$, $100\text{ ms}$):
  $$\Delta x_{t,\delta} = x^{\text{dyn}}_{t+\delta} - x^{\text{dyn}}_t, \qquad \widehat{\Delta x}_{t,\delta} = f_\psi\!\left(x_t,\, a_t,\, \operatorname{sg}(\mu_t),\, m_t\right)$$
  $$\mathcal{L}_{\text{H5}} = \lambda_{\text{H5}} \sum_{\delta \in \{1, 5\}} \frac{1}{38}\left\|\frac{\widehat{\Delta x}_{t,\delta} - \Delta x_{t,\delta}}{s_{\Delta,\delta}}\right\|_2^2$$
  where $s_{\Delta,\delta} \in \mathbb{R}^{38}$ is the training std of $\Delta x_{t,\delta}$, and $\operatorname{sg}(\mu_t)$ stops H5 gradients from distorting supervised state heads (tested against un-detached $\mu_t$).
- **Why it should work for our problem:** At $50\text{ Hz}$, raw $x_{t+1} \approx x_t$ ($R^2 > 0.98$ trivially for joint positions and gravity), so raw-frame MSE in current `guesser.py` yields weak learning signal for dynamics. By contrast, $\Delta \dot{q}_t / \Delta t \approx M(q)^{-1}(\tau - C - g - J^T F)$ directly isolates net acceleration and contact impulses — which are exact functions of `payload`, `grip`, `slope`, `motor`, `battery_r`, and `cmd_delay_ms`! Adding $\delta = 5$ ($100\text{ ms}$) exceeds the maximum command+observation delay ($60 + 40 = 100\text{ ms}$), forcing $m_t$ to encode delay and inertia rather than 1-step noise.
- **When it fails:** On heavily delayed or jittered episodes (`cmd_delay_ms` up to $60\text{ ms}$), $20\text{ ms}$ $\Delta x_{t,1}$ is noisy because $a_t$ has not yet reached the actuators — another reason $\delta = 5$ ($100\text{ ms}$) is critical! Also fails if $\lambda_{\text{H5}}$ is too large ($> 0.5$), stealing trunk capacity from the 53 supervised heads inside the tight $0.4\text{M}$ budget.
- **Cost per 20 ms step:** **$0\text{ FLOPs}$ at inference** if `summary` + `decoder` are stripped at deployment (unless S4 consumes `summary` $m_t$, in which case `summary` linear layer $128 \times 16 = 2,048$ params costs $\sim 4\text{ kFLOPs}$, $< 0.002\text{ ms}$).
- **Testable hypothesis:** *Prediction:* Residual H5 ($\delta \in \{1, 5\}$, $\lambda_{\text{H5}} = 0.2$, detached $\mu$) improves held-out driver (LOGFO) constant NLL gain by $\ge 0.04$ nats over no-H5 and beats current raw-frame H5 by $\ge 0.03$ nats. *Experiment:* Phase 2 comparison $L_1$ vs $L_3$ (residual H5) + raw-H5 check.

### 2.7 Posterior Collapse to Prior for Constants & Measuring Bayes-Optimal Shrinkage

- **What it is:** Separating legitimate **Bayes-optimal shrinkage toward the prior** (low information / pre-evidence) from **pathological posterior collapse** (failing to update when Fisher information is positive), using the Law of Total Variance and an offline information oracle.
- **How it works (maths):**
  Let $y$ be a world constant with prior mean $\mu_0$ and variance $\sigma_0^2$, and let $(\mu_t^*, \sigma_t^*)$ be the exact Bayes posterior moments given $x_{1:t}$ (Dawid, 1982, JASA; Gneiting & Raftery, 2007, JASA). By the Law of Iterated Expectations and Law of Total Variance:
  $$\mathbb{E}[\mu_t^*] = \mu_0, \qquad \operatorname{Cov}(\mu_t^*, y - \mu_t^*) = 0, \qquad \underbrace{\frac{\operatorname{Var}(\mu_t^*)}{\sigma_0^2}}_{\text{Normalized Pred. Variance (NPV)}} + \underbrace{\frac{\mathbb{E}[\sigma_t^{*2}]}{\sigma_0^2}}_{\text{Normalized Residual Var. (NRV)}} = 1$$
  Furthermore, for an optimal estimator, $\text{NPV}(t) = R^2(t)$ and the calibration slope of $y$ regressed on $\hat{\mu}_t$ is $\beta_{\text{cal}}(t) = \frac{\operatorname{Cov}(y, \hat{\mu}_t)}{\operatorname{Var}(\hat{\mu}_t)} = 1.0$.
  **Worked diagnostic on Round 1c:** Round 1c reported $\operatorname{Std}(\hat{\mu})/\sigma_0 \in [0.07, 0.37]$, so $\text{NPV} \in [0.0049, 0.137]$ — meaning at most $0.5\%\text{–}13.7\%$ of constant variance was explained even at $t = 12\text{ s}$!
  To diagnose *why* $\text{NPV}(t)$ is small, compute three metrics at each time/evidence bin $t$:
  1. **Shrinkage Consistency Ratio:** $S_k(t) = \text{NPV}_k(t) + \text{NRV}_k(t)$ and slope $\beta_{\text{cal},k}(t)$.
     - If $\beta_{\text{cal}} \approx 1$ and $S_k \approx 1$: the model is **properly shrunk** for whatever information its representation extracts.
     - If $\beta_{\text{cal}} \gg 1$ (under-dispersed $\hat{\mu}$) or $\text{NRV} \gg 1 - R^2$: **over-shrunk / collapsed** (optimisation or regularisation suppressed $\hat{\mu}$ despite signal in the features).
     - If $\beta_{\text{cal}} < 1$: **over-confident** (overfitting episode idiosyncrasies).
  2. **Bayesian Linear/Conjugate Information Ceiling ($\text{NLL}_{\text{oracle}}$):** Train a dedicated, single-head, high-capacity **non-causal full-episode probe** (or single-head causal GRU trained *only* on constant $k$ with all 18.5k worlds) to estimate the empirical irreducible Bayes NLL $\hat{H}_k(t) \approx H(y_k \mid x_{1:t})$.
  3. **Bayes Gap (Bröcker, 2009, QJRMS score decomposition):**
     $$\Delta_{\text{Bayes}, k}(t) = \text{NLL}_{\text{model}, k}(t) - \text{NLL}_{\text{oracle}, k}(t) \ge 0$$
     - If $\text{NLL}_{\text{oracle}}(t) \approx \text{NLL}_{\text{prior}}$: **genuinely no evidence yet** (irreducible uncertainty).
     - If $\text{NLL}_{\text{oracle}}(t) \ll \text{NLL}_{\text{prior}}$ while $\Delta_{\text{Bayes}}(t) \gg 0$: **model failed to learn or forgot** (architecture/loss/multi-task failure).
- **Why it should work for our problem:** Prevents wasting GPU-hours trying to squeeze NLL out of genuinely unobservable pre-slip `grip` while pinpointing the exact constants where multi-task S2 lags the single-head observability ceiling.
- **When it fails:** If the single-head oracle itself lacks the right inductive bias (e.g., an MLP oracle cannot detect a 1-step slip 6 seconds ago), $\text{NLL}_{\text{oracle}}$ overestimates the irreducible floor. Use a high-capacity bidirectional GRU/Transformer ($2\text{M}$ params, single head) as the offline oracle on 3–4 representative constants (`payload`, `grip`, `motor`, `cmd_delay_ms`).
- **Cost per 20 ms step:** $0\text{ FLOPs}$ (offline diagnostic only).
- **Testable hypothesis:** *Prediction:* On `grip`, $\text{NLL}_{\text{oracle}}(t < t_{\text{slip}}) \approx \text{NLL}_{\text{prior}}$ (confirming true non-observability), whereas for $t \ge t_{\text{slip}} + 0.5\text{ s}$, $\text{NLL}_{\text{oracle}}$ drops by $\ge 0.4$ nats; Candidate B/C (GRU/LRU) closes $\ge 70\%$ of this post-slip gap while H1 MLP closes $< 25\%$. *Experiment:* Phase 0 single-head oracle probes + Phase 1 comparison.

---

## 3. Optimisation

### 3.1 AdamW & Parameter-Group Hygiene

- **What it is:** AdamW with decoupled weight decay (Loshchilov & Hutter, 2019, ICLR) and strict exclusion of normalisation, bias, variance-head, and time-constant parameters from weight decay.
- **How it works (maths):**
  $$\theta_{t+1} = (1 - \eta_t \lambda_g)\,\theta_t - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
  Set $\beta_1 = 0.9$, $\beta_2 = 0.99$, $\epsilon = 10^{-8}$, global gradient norm clip $1.0$. Partition parameters into three groups:
  1. *Decay group* ($\lambda = 3 \times 10^{-3}$, sweep $[10^{-3}, 10^{-2}]$): Linear/Conv/Attention weights, GRU input weights $W_{ih}$.
  2. *No-decay group* ($\lambda = 0$): all biases, LayerNorm/RMSNorm scales, `fill_param`, `pos`, `q`, `guess_emb`, `logsig` head bias, and recurrent hidden-to-hidden/time-constant params (`LearnedEMA.theta`, LRU log-decay $\nu$ and phase $\theta$ — Orvieto et al., 2023, ICML).
  3. *Time-constant LR group* (for LRU / LearnedEMA): $\eta_{\tau} = 0.5\,\eta_t$, $\lambda = 0$, preventing wild early swings in $\tau \in [0.2, 20]\text{ s}$.
- **Why it should work for our problem:** Current `train.py` applies `wd=1e-4` uniformly to all parameters — too weak to prevent overfitting on 18.5k episodes for MLP weights, yet actively harmful to `LearnedEMA.theta` and LRU decay rates (pulling $\theta \to 0$ collapses memory to $\tau = 29\text{ ms}$!).
- **When it fails:** Weight decay $\lambda > 3\times 10^{-2}$ on a compact $0.4\text{M}$ model underfits high-frequency fast states (`vx`, `use_j`).
- **Cost per 20 ms step:** $0\text{ FLOPs}$.
- **Testable hypothesis:** *Prediction:* Excluding time-constant parameters from weight decay and raising trunk `wd` from $10^{-4}$ to $3\times 10^{-3}$ increases learned EMA/LRU retention at $t = 8\text{ s}$ and improves val constant NLL gain by $\ge 0.03$ nats. *Experiment:* Phase 1/3 ablation.

### 3.2 Learning-Rate Schedule

- **What it is:** Linear warmup + Cosine Annealing (Loshchilov & Hutter, 2017, ICLR), replacing `ReduceLROnPlateau`.
- **How it works (maths):**
  For total steps $S$ (e.g., $E = 60$ epochs $\times 290$ steps/epoch $= 17,400$ steps at `seq_batch=64`) and warmup $S_w = 0.05 S$ ($870$ steps $= 3$ epochs):
  $$\eta(s) = \begin{cases} \eta_{\max} \frac{s}{S_w} & s \le S_w \\ \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi \frac{s - S_w}{S - S_w}\right)\right) & s > S_w \end{cases}$$
  Settings: $\eta_{\max} = 1\times 10^{-3}$ (TCN/MLP/GRU), $5\times 10^{-4}$ (LRU/Transformer), $\eta_{\min} = 1\times 10^{-5}$.
- **Why it should work for our problem:** `ReduceLROnPlateau(patience=4)` in `train.py` triggers premature LR halving whenever fast states plateau/overfit at epoch 10–15 even while slow constants are still actively descending, and introduces noisy run-to-run schedule lengths that confound factorial comparisons. Cosine decay is deterministic, smoothly cools all 53 heads, and handles variance unfreezing at epoch 5 cleanly.
- **When it fails:** If $E$ is far too short ($< 25$ epochs), LR decays before slow constants converge; if $E$ is far too long ($> 150$ epochs), fast states overfit in the high-LR phase (mitigated by per-group early stopping, Section 3.5).
- **Cost per 20 ms step:** $0\text{ FLOPs}$.
- **Testable hypothesis:** *Prediction:* 3-epoch warmup + 60-epoch cosine schedule achieves $\ge 0.02$ nats better mean group score and $2\times$ lower seed-to-seed variance than `ReduceLROnPlateau(patience=4)`. *Experiment:* Phase 1 plumbing verification.

### 3.3 Regularisation: Dropout, LayerNorm & Sensor Perturbation

- **What it is:** Adding `LayerNorm` + `Dropout(p=0.1–0.2)` to feedforward trunks, **variational (time-locked) dropout** (Gal & Ghahramani, 2016, NeurIPS) to recurrent blocks, and structured input frame-drop augmentation.
- **How it works (maths):**
  - *Feedforward trunk (`Core`):* `Linear -> LayerNorm -> ELU/SiLU -> Dropout(p)` ($p \in \{0.1, 0.15\}$).
  - *Variational recurrent dropout (Gal & Ghahramani, 2016):* Sample one binary mask $m_h \sim \text{Bernoulli}(1 - p_{\text{rec}})$ **per episode** (fixed across all $t = 1,\dots,L$) and apply to recurrent inputs/outputs ($p_{\text{rec}} = 0.1$). Standard per-step dropout destroys multi-second state integration by multiplying memory by $(1-p_{\text{rec}})^t \to 0$!
  - *Input channel/frame drop:* Randomly zero-hold $x_t \leftarrow x_{t-1}$ with probability $0.02$ during training (matching real-robot frame drops) and inject small additive Gaussian bias on gyro/joints.
- **Why it should work for our problem:** Round 1c explicitly failed partly due to zero dropout, and `guesser.py` still has no dropout or normalisation layers. With only $18,574$ training worlds and $0.4\text{M}$ parameters, an unregularised trunk memorises episode-specific trajectories rather than generalisable physics.
- **When it fails:** Applying non-locked per-step dropout inside a GRU/LRU hidden state destroys $10\text{ s}$ memory; applying dropout $> 0.3$ on a $128$-wide bottleneck underfits the 53-head output.
- **Cost per 20 ms step:** Dropout is $0\text{ FLOPs}$ at inference. `LayerNorm` on width $256+128$ adds $\sim 2,300\text{ FLOPs}$ ($< 0.002\text{ ms}$).
- **Testable hypothesis:** *Prediction:* Adding LayerNorm + trunk dropout ($p=0.15$) + locked recurrent dropout ($p_{\text{rec}}=0.1$) narrows the train–val NLL gap by $> 40\%$ and improves test constant NLL gain by $\ge 0.04$ nats over unregularised `guesser.py`. *Experiment:* Phase 3 regularisation sweep ($p \in \{0, 0.1, 0.2\}$).

### 3.4 Sequence Length & Batch Size

- **What it is:** Full-episode sequences ($L = 600$) with batch size $B = 64$ episodes ($\approx 29,500$ valid steps/update, $290$ optimiser steps/epoch).
- **How it works (maths):**
  For the rarest off-nominal constant ($p_{\text{ep}} = 2,976/29,022 = 0.1025$), the number of off-nominal episodes per batch is $N_{\text{off}} \sim \text{Binomial}(B, 0.1025)$:
  - Current `seq_batch = 8`: $\mathbb{E}[N_{\text{off}}] = 0.82$, $P(N_{\text{off}} = 0) = 0.8975^8 = \mathbf{42.1\%}$, $\text{CV} = 1.05$.
  - Proposed `seq_batch = 64`: $\mathbb{E}[N_{\text{off}}] = 6.56$, $P(N_{\text{off}} = 0) = 0.8975^{64} = \mathbf{0.097\%}$, $\text{CV} = 0.37$.
  For non-sequence models (H1 MLP baseline), sample $B_{\text{row}} = 4,096$ rows drawn from $\ge 64$ distinct episodes per batch.
- **Why it should work for our problem:** Eliminates zero-signal batches for rare world constants while saturating A100 Tensor Cores (8-episode batches severely under-utilise an A100).
- **When it fails:** At $B \ge 256$ episodes ($< 75$ steps/epoch), large-batch generalisation degradation appears unless LR is scaled and epochs increased. If Candidate D (Token Transformer) OOMs at $B=64, L=600$, use micro-batch $32 \times 2$ gradient accumulation (exact mathematical equivalence except BatchNorm, which we avoid in favour of LayerNorm).
- **Cost per 20 ms step:** $0\text{ FLOPs}$.
- **Testable hypothesis:** *Prediction:* Increasing `seq_batch` from $8$ to $64$ cuts A100 wall-clock time per epoch by $\ge 3\times$ and reduces validation loss oscillation on slow constants by $\ge 50\%$. *Experiment:* Phase 0 profiling benchmark.

### 3.5 Early Stopping Per Head, Weight EMA & Model Selection

- **What it is:** Replacing single-metric global early stopping with (a) a **Group-Normalised Selection Score**, (b) **EMA weight averaging** (Polyak & Juditsky, 1992, SIAM J. Control Optim.), and (c) **Frozen-Trunk Per-Head Early Stopping / Readout Fine-Tuning**.
- **How it works (maths):**
  1. *Group-normalised selection metric (fixes bug **B6**):* For each head $k$, define relative gain over train-mean prior:
     $$g_k = \frac{\text{Loss}_k - \text{Prior}_k}{S_k}, \qquad S_k = \begin{cases} 1.0 & \text{Gaussian (nats)} \\ \max(H(\pi_k),\, 0.05) & \text{Bernoulli (fraction of prior entropy)} \end{cases}$$
     For nominal-piled constants ($k \in \mathcal{G}_2$), evaluate $\text{Loss}_k$ as the average of `all_rows` and `off_nominal_post_evidence` NLL gain (so gaming nominal spikes alone cannot win!). Aggregate across the 4 groups:
     $$J_{\text{select}} = 0.30\,\bar{g}_{\text{fast}} + 0.35\,\bar{g}_{\text{const}} + 0.25\,\bar{g}_{\text{event}} + 0.10\,\bar{g}_{\text{effort}}$$
  2. *Polyak/EMA weights:* $\bar{\theta}_{s} = \gamma \bar{\theta}_{s-1} + (1-\gamma)\theta_s$ with $\gamma = 0.995$ (effective window $\sim 200$ steps $\approx 0.7$ epochs), evaluated on validation.
  3. *Frozen-trunk per-head early stopping:* Save the shared trunk at $e^* = \arg\min_e J_{\text{select}}(e)$ (typically when slow constants peak, e.g., epoch 35–50). Then, for any head $k$ whose validation loss peaked *earlier* or keeps improving *later*, freeze the trunk and re-fit only its small linear/2-layer readout head (`Heads` row $k$) with per-head early stopping ($< 30\text{ s}$ on GPU for all 53 heads in parallel!).
- **Why it should work for our problem:** Fast states (`vx`, `contact`) and slow constants (`grip`, `battery_r`) overfit at completely different epochs. Freezing the trunk at the best representation epoch and letting each head early-stop independently resolves the tug-of-war at zero inference overhead.
- **When it fails:** If the trunk itself overfits fast states by epoch 15 while constants still need epoch 40 to form memory features, freezing the trunk at epoch 40 may slightly degrade fast-state features (check via val fast-state curve at epoch 15 vs 40; if the gap exceeds $0.05$ nats, use a dual-trunk split: fast $0.15\text{M}$ + slow $0.25\text{M}$).
- **Cost per 20 ms step:** **$0\text{ FLOPs}$** (identical architecture/weights count at inference).
- **Testable hypothesis:** *Prediction:* Frozen-trunk per-head early stopping recovers $\ge 90\%$ of the gap between each head's best individual epoch and the single global checkpoint epoch across all 53 heads. *Experiment:* Phase 3 check on the winning model (adds $< 1\text{ min}$ per run).

### 3.6 Random Seeds & Statistical Uncertainty

- **What it is:** Staged multi-seed replication (1 seed for Phase 1 screening, 2 seeds for Phase 2 finalists, 3 seeds for Phase 4 confirmation) paired with **cluster-bootstrap confidence intervals across test episodes**.
- **How it works (maths):**
  Because consecutive $20\text{ ms}$ steps within an episode are strongly autocorrelated, step-level SE underestimates uncertainty by $\sim \sqrt{460} \approx 21\times$. Compute paired differences between models A and B at the **episode level**:
  $$\Delta_e = \bar{\ell}_{A}(e) - \bar{\ell}_{B}(e), \quad e \in \{1,\dots,5804\}, \qquad \text{SE}_{\text{ep}} = \frac{\operatorname{Std}(\{\Delta_e\})}{\sqrt{5804}}$$
  Combine with run-to-run seed variance $\text{SE}_{\text{seed}} = s_{\text{seed}} / \sqrt{n_{\text{seed}}}$: total $\text{SE} = \sqrt{\text{SE}_{\text{ep}}^2 + \text{SE}_{\text{seed}}^2}$. Declare a genuine win only when $|\bar{\Delta}| > 2\,\text{SE}$ (and $> 0.01$ nats practical significance).
- **Why it should work for our problem:** On $5,804$ test episodes, $\text{SE}_{\text{ep}}$ is very small ($\sim 0.002\text{–}0.005$ nats), so seed variance usually dominates; 1-seed screening avoids wasting $3\times$ compute on dead architectures while 3-seed confirmation prevents selecting a lucky initialisation.
- **When it fails:** If two architectures differ by $< 0.01$ nats, 3 seeds cannot separate them — in that case, pick the lower Pi-CPU latency model rather than running 10 seeds.
- **Cost per 20 ms step:** $0\text{ FLOPs}$.
- **Testable hypothesis:** *Prediction:* Across 3 seeds of the winning config, seed-to-seed std of $J_{\text{select}}$ is $< 0.015$ nats, making single-seed Phase 1 pruning with a $0.05$-nat margin safe ($> 3\sigma$). *Experiment:* Verified directly in Phase 2/4 multi-seed runs.

---

## 4. Evaluation: Separating "No Evidence Yet" from "Failed to Learn"

A pooled test score cannot distinguish a Bayes-optimal estimator waiting for a slip event from a broken estimator stuck at the prior. We define a **5-axis diagnostic evaluation protocol** built directly on `test_pred.npz` ($5,804$ test episodes, $2.67\text{M}$ valid steps).

### 4.1 Observability Classification & Evidence Triggers

Partition the 16 world constants into two operational observability classes:
1. **Smoothly-integrable constants** (`payload`, `payload_z`, `slope`, `side_slope`, `rolling`, `air_drag`, `cmd_delay_ms`, `obs_delay_ms`, `tick_s`, `resistance`): Fisher information accumulates monotonically with elapsed motion/excitation $E_k(t) = \int_0^t \phi_k(\tau)^2 d\tau$ (e.g., cumulative distance travelled for `rolling`, cumulative $\|v\|^2$ for `air_drag`, cumulative commanded step changes $\|\Delta a_t\|^2$ for `cmd_delay_ms`).
2. **Event-gated constants** (`grip`, `motor`, `bus_sag`, `battery_r`, `sinkage`, `stickiness`): Define per-episode **first-evidence time** $t_{\text{ev}, k}$ from ground-truth channels:
   - `grip`: first step where any foot has `slip_flag == 1` (or tangential-to-normal force ratio approaches $\mu$).
   - `motor`: first step where any joint has `saturated == 1` (or `use_j > 0.9`).
   - `battery_r` / `bus_sag`: first step where total mechanical power $\sum_j |\tau_j \dot{q}_j|$ exceeds the 80th percentile threshold.
   - `sinkage` / `stickiness`: first full foot stance-to-liftoff cycle ($t \ge t_{\text{liftoff}}$).

### 4.2 Five Mandatory Diagnostic Slices (with Worked Test-Set Sample Sizes)

| Diagnostic Slice | Definition | Expected Behaviour of a Good Estimator | What Failure Proves | Approx. Test Sample Size ($N_{\text{test}}=5,804$) |
|---|---|---|---|---|
| **1. Time-since-start curve** $M_k(t)$ | Bins $[0,0.2), [0.2,0.5), [0.5,1), [1,2), [2,4), [4,6), [6,9), [9,12]\text{ s}$ | Monotonic drop in $\text{NLL}_k(t)$ & $\mathbb{E}[\hat{\sigma}_k(t)]$; continues improving past $6\text{ s}$ for constants. | Flat after $2\text{–}6\text{ s}$ $\implies$ **memory horizon too short** (Round 1c failure mode). | $5,804$ eps at $t<1\text{ s}$; $\sim 3,570$ surviving eps at $t \in [9,12]\text{ s}$. |
| **2. Pre- vs Post-Evidence** $M_k(t - t_{\text{ev}})$ | Split into **Pre** ($t < t_{\text{ev}}$), **Immediate Post** ($t - t_{\text{ev}} \in [0.2, 1.0]\text{ s}$), and **Delayed Retention** ($t - t_{\text{ev}} \in [4, 8]\text{ s}$ with *no repeat event* in $(t_{\text{ev}}+1, t]$). | **Pre:** $\text{NLL} \approx \text{Prior}$, $\hat{\sigma} \approx \sigma_0$ (no leakage). **Immediate Post:** sharp NLL drop & $\hat{\sigma}$ contraction. **Delayed Retention:** NLL stays low! | Low skill at Immediate Post $\implies$ **failed to detect**. Good at $0.5\text{ s}$ but reverts to prior at $6\text{ s}$ $\implies$ **forgot (leaky memory)**! Beating prior at Pre $\implies$ **spurious leakage**. | For a $15\%$ off-nom constant: $\sim 870$ off-nom test eps; if $50\%$ trigger evidence, $\sim 435$ eps ($\text{SE}_{R^2} \approx 0.03$). |
| **3. Nominal vs Off-Nominal Stratification** | Compute NLL gain, $R^2$, MAE, 68% coverage separately on $y_k = y_{\text{nom}}$ and $y_k \neq y_{\text{nom}}$. | Positive $R^2$ and calibrated 68% coverage on **off-nominal only**; tight calibrated $\sigma$ on nominal post-evidence. | Good all-row NLL gain but $R^2_{\text{off}} \approx 0$ $\implies$ **nominal-pile gaming**. | $595\text{–}1,362$ off-nominal test episodes per constant. |
| **4. Near-Fall vs Safe & Cold-Start** | $\tau_{\text{fall}} \le 1.0\text{ s}$ vs $\tau_{\text{fall}} > 2.0\text{ s}$; cold-start $t \in [0, 0.5]\text{ s}$ (mask active). | Fast states & `fall_within_H` stay calibrated in $\tau_{\text{fall}} \le 1\text{ s}$; no NaN or spike when fill+mask active at $t=0$. | Degradation at $\tau_{\text{fall}} \le 1\text{ s}$ $\implies$ **fails right when S3/S5 need it most**. | $2,235$ falling test episodes ($\sim 110\text{k}$ steps within $1\text{ s}$ of fall). |
| **5. Held-Out Driver (LOGFO) + Bayes Gap** | Compare against single-head offline oracle $\Delta_{\text{Bayes}}(t)$ (Section 2.7) and held-out gait family $\Delta_{\text{OOD}}$. | Small $\Delta_{\text{Bayes}}$ post-evidence; small $\Delta_{\text{OOD}}$ across gait families. | Large $\Delta_{\text{Bayes}}$ $\implies$ **architecture/multi-task bottleneck**. Large $\Delta_{\text{OOD}}$ $\implies$ **memorised driver gait**. | $\sim 7,255$ episodes per held-out gait family. |

### 4.3 Decision Matrix: "No Evidence Yet" vs "Failed to Learn"

For any constant $k$ at slice $(t, \text{evidence})$:
- **Case 1 (No Evidence Yet):** $\text{NLL}_{\text{oracle}} \approx \text{NLL}_{\text{prior}}$ AND $\text{NLL}_{\text{model}} \approx \text{NLL}_{\text{prior}}$ AND $\beta_{\text{cal}} \approx 1$, $S_k = \text{NPV}+\text{NRV} \approx 1$. $\rightarrow$ **Optimal; do not tune.**
- **Case 2 (Failed to Detect):** $\text{NLL}_{\text{oracle}} \ll \text{NLL}_{\text{prior}}$ at $t - t_{\text{ev}} \in [0.2, 1.0]\text{ s}$, yet $\Delta_{\text{Bayes}} \gg 0$. $\rightarrow$ **Input/feature/loss problem** (add H4 physics channels, $\beta$-NLL, Spike-and-Slab, or balanced sampling).
- **Case 3 (Detected then Forgot):** $\Delta_{\text{Bayes}}$ is small at $t - t_{\text{ev}} = 0.5\text{ s}$, but grows large at $t - t_{\text{ev}} = 5\text{ s}$ without repeat events. $\rightarrow$ **Memory architecture problem** (need gated long-$\tau$ recurrence: Candidate B/C, not TCN/H1).
- **Case 4 (Spurious Shortcut):** $\text{NLL}_{\text{model}} < \text{NLL}_{\text{prior}}$ on Pre-evidence ($t < t_{\text{ev}}$) or collapses on LOGFO. $\rightarrow$ **Data leakage or driver-gait memorisation**.

- **Cost per 20 ms step:** $0\text{ FLOPs}$ (offline evaluation script only).
- **Testable hypothesis:** *Prediction:* Applying the 5-axis diagnostic to Candidate A (TCN + fixed EMA) vs Candidate B/C (GRU/LRU) separates *detection* from *retention*: Candidate A will match B/C on Immediate Post-slip `grip` ($\Delta t_{\text{ev}} \in [0.2, 1.0]\text{ s}$) but degrade by $\ge 0.10$ nats on Delayed Retention ($\Delta t_{\text{ev}} \in [4, 8]\text{ s}$) because passive EMA dilutes a 0.2 s slip impulse over $5\text{ s}$ of non-slip frames, whereas gated recurrence (GRU/LRU) latches it. *Experiment:* Phase 1 diagnostic evaluation on `test_pred.npz`.

---

## 5. Factorial Experiment Plan (A100 GPU-Hour Budget)

### 5.1 Compute Cost Model on 1× A100 (40/80 GB)

- One training epoch: $18,574$ episodes $\times 460.8$ mean steps $= 8.56\text{M}$ valid steps.
- A $0.4\text{M}$-parameter model uses $\approx 2.4\text{ MFLOPs}$ fwd+bwd per step $\implies \mathbf{20.5\text{ TFLOPs/epoch}}$.
- Accounting for low-width kernel overhead, bf16/TF32 mixed precision, `seq_batch = 64`, and CPU-pinned streaming (after fixing **B1**):
  - **H1 MLP ($M_0$) & TCN+EMA ($M_A$):** $\sim 3\text{–}5\text{ s/epoch}$ $\implies$ 50 epochs $\approx 4\text{ min}$ (+2 min val/test/plots = **0.10 GPU-h/run**).
  - **Fast+Slow GRU ($M_B$) & Parallel LRU ($M_C$):** $\sim 7\text{–}12\text{ s/epoch}$ $\implies$ 60 epochs $\approx 10\text{ min}$ (+2 min eval = **0.20 GPU-h/run**).
  - **Token Transformer ($M_D$):** $\sim 12\text{–}18\text{ s/epoch}$ $\implies$ 60 epochs $\approx 15\text{ min}$ (+3 min eval = **0.30 GPU-h/run**).
- Conservative average across mixed architectures: **~0.22 A100 GPU-h/run**.

### 5.2 Factor Space (Avoiding a 120-Config Full Factorial)

A full factorial over $3$ Input designs $\times 5$ Architectures $\times 4$ Losses $\times 2$ Sampling schemes $= 120$ configs ($\times 3$ seeds $= 360$ runs $\approx 80$ A100 GPU-h) is wasteful. Because main effects and 2-factor interactions (`Arch × Input`, `Arch × Loss`, `Loss × Sampling`) dominate while 3-/4-way interactions are negligible (Box, Hunter & Hunter, 2005, Wiley), we use a **4-phase stage-gated fractional factorial** requiring **44 runs (~10.5 A100 GPU-hours total)**.

**Factor Definitions:**
- **Input ($I$):** $I_0$ = Raw 60-ch stream + cold-start mask + $t_{\text{norm}}$; $I_1$ = $I_0$ + H4 physics channels; $I_2$ = $I_1$ + `learned_fill` (for window/token models) or explicit $\Delta x_t$ velocity/accel finite-difference channels (for stream models).
- **Memory Architecture ($M$, all $\sim 0.4\text{M}$ params):** $M_0$ = H1 MLP (with fixed bugs/dropout); $M_A$ = TCN + slow EMA bank; $M_B$ = Fast+Slow GRU; $M_C$ = Gated LRU ($\tau \in [0.2, 20]\text{ s}$); $M_D$ = Token Transformer.
- **Loss ($L$):** $L_0$ = Unimodal NLL ($\sigma_{\min}=0.05$) + `pos_weight`-BCE (fixed shift); $L_1$ = $\beta$-NLL ($\beta=0.5$, 5-ep warm-up) + Group-balanced weights + Logit-Adjusted BCE; $L_2$ = $L_1$ + Spike-and-Slab on 16 constants; $L_3$ = $L_1$ + Residual H5 ($\delta \in \{1,5\}$, $\lambda=0.2$). *(Phase 2 also tests $L_{2+3}$ if both $L_2$ and $L_3$ win!)*
- **Data Sampling ($D$):** $D_0$ = Uniform full-episode ($1/L_e$ constant weighting); $D_1$ = Off-nominal oversampling ($\rho \approx 3$) + exact prior-tilt correction.

### 5.3 Execution Schedule (44 Runs, ~10.5 A100 GPU-Hours)

| Phase | Goal | Exact Runs (Configs $\times$ Seeds) | Runs | Est. A100-h | Gate / Stopping Rule |
|---|---|---|---|---|---|
| **Phase 0: Plumbing & Oracles** | Verify fixes B1–B12, VRAM, throughput; establish empirical Bayes ceiling. | (a) 1× smoke-test $M_B$ ($B=64$ vs $B=8$ speed check); (b) 3× single-head bidirectional/large ($2\text{M}$) offline oracle probes on `{payload, grip, cmd_delay_ms}` (post-evidence ceiling). | 4 | **0.8 h** | Abort if VRAM $> 20\text{ GB}$, NaN occurs, or `logit_shift` val-check fails. Confirm oracle beats prior post-evidence on all 3 constants. |
| **Phase 1: Arch $\times$ Input Screening** *(Fractional)* | Rank all 5 memory architectures; test H4 physics & input design + Arch$\times$Input interaction. | **(1a) Main Arch sweep** at $(I_0, L_1, D_0)$: $M_0, M_A, M_B, M_C, M_D$ (5 runs, seed 0).<br>**(1b) Input sweep** on top-2 distinct arch families from (1a) (e.g., 1 gated recurrent + 1 non-recurrent): $\times \{I_1, I_2\}$ (4 runs, seed 0).<br>**(1c) Cross-check** $I_1$ on 3rd-ranked arch (1 run) + $W=200$ window ablation on #1 arch (1 run). | 11 | **2.4 h** | **Epoch-15 ASHA prune** (Li et al., 2020, MLSys): abort any run $> 0.15$ nats behind median at epoch 15.<br>**Advance rule:** Keep top-2 architectures ($M^{(1)}, M^{(2)}$) and winning input $I^*$ (keep $I_0$ unless $I_1/I_2$ improves $J_{\text{select}}$ by $\ge 0.02$ nats or reduces Pi-step FLOPs). |
| **Phase 2: Loss $\times$ Data Fractional Factorial** | Measure main effects of $\beta$-NLL, Spike-and-Slab, Residual H5, Balanced Sampling, and `Loss × Sampling` / `Arch × Loss` interactions. | **Resolution IV half-fraction** of $2_{\text{arch}} \times 4_{\text{loss}} \times 2_{\text{samp}}$:<br>On $M^{(1)}$: $(L_0,D_0), (L_1,D_0), (L_2,D_0), (L_3,D_0), (L_2,D_1), (L_{2+3},D_1)$ (6 runs).<br>On $M^{(2)}$: $(L_1,D_0), (L_2,D_0), (L_3,D_0), (L_2,D_1)$ (4 runs).<br>Plus **seed 1 replication** on top-3 configs from Phase 2 (3 runs). *(If $\cos(\mathbf{g}_{\text{fast}}, \mathbf{g}_{\text{const}}) < -0.05$ in Phase 1, add 1 Group-GradNorm run.)* | 14 | **3.2 h** | **Advance rule:** Keep each loss/sampling component ONLY if it improves $J_{\text{select}}$ OR post-evidence off-nominal constant $R^2$ by $> 2\,\text{SE}_{\text{ep}}$ across both seeds (prefer simpler config on ties). |
| **Phase 3: Target Modes, `fall_within_H` & Regularisation Polish** | Settle open target/optimisation decisions on the winning $(M^*, I^*, L^*, D^*)$. | (a) Label modes: M1 vs M2 vs M3 for event-gated constants (2 extra runs beyond default M1).<br>(b) Fall head: $H=0.5\text{ s}$ vs $H=1.0\text{ s}$ vs 4-bin survival (2 runs).<br>(c) Regularisation: dropout $p \in \{0.0, 0.15, 0.25\}$ / `wd` $\in \{10^{-3}, 10^{-2}\}$ (2 runs).<br>(d) Frozen-trunk per-head early stopping + post-hoc calibration suite (runs offline on existing checkpoints, $\sim 5\text{ min}$). | 6 | **1.4 h** | Select final recipe maximising $J_{\text{select}}$ + LOGFO stability + Pi-CPU budget ($\le 2.5\text{ ms}$). |
| **Phase 4: Confirmation, LOGFO & Data Scaling** | Statistical validation, policy transfer, and data-saturation check. | (a) Champion & runner-up $\times 3$ seeds (4 new seeds + 2 from Phase 2/3 = 4 runs).<br>(b) **LOGFO held-out gait family** on champion (2 distinct gait families held out = 2 runs).<br>(c) **Learning curve** at `train_frac` $\in \{0.25, 0.50\}$ on champion (2 runs) + 1 run with quarantined vs re-labelled `push_recent` (1 run). | 9 | **2.2 h** | **Ship criterion:** Champion beats $M_0$ on all 4 groups, closes $\ge 60\%$ of post-evidence Bayes gap on constants, $|\text{cov}_{68} - 0.683| < 0.03$, and retains $\ge 80\%$ of in-distribution gain on LOGFO. |
| **TOTAL** | | | **44 runs** | **~10.0 h** | Fits in **12–15 A100 GPU-hours** including $\sim 30\%$ contingency buffer. |

### 5.4 Early-Stopping & Futility Rules During Runs
1. **Hard abort (step-level):** Stop immediately if loss is `NaN`/`Inf` for 3 consecutive batches or if $\ge 20\%$ of heads produce non-finite validation loss after epoch 2.
2. **Futility pruning (Phase 1–2 only):** At epoch 15, if a run's $J_{\text{select}}$ lags the current phase leader by $> 0.15$ nats *and* its 5-epoch slope is worse than $-0.005$ nats/epoch, terminate early (reclaiming ~60% of GPU time on dead configs).
3. **Convergence stopping:** Use cosine annealing over fixed $E = 60$ epochs (no premature `ReduceLROnPlateau` stopping), save best-validation EMA checkpoint on $J_{\text{select}}$, and apply frozen-trunk per-head early stopping at the end.

---

## 6. Ranked Shortlist (Priority Order)

Ranked by **expected impact per unit of engineering & compute risk**:

| Rank | Tier | Item | Primary Target Fixed | Inference Cost / 20 ms |
|---|---|---|---|---|
| **1** | Tier 0 (Blocker) | Fix `train.py` `_pad()` GPU OOM (**B1**), restore cold-start `mask` + `ch` clamp in `SequenceGuesser` (**B2**), and register `logit_shift` inside `Scalers`/`to_units()` (**B3**). | Enables 32k sequence training; fixes silent deployment miscalibration for S3/S4/S5. | $0\text{ FLOPs}$ |
| **2** | Tier 0 (Blocker) | Fix `GS.loss` group weighting (**B5**), `select="per_guess"` nominal-pile/entropy bias (**B6**), `seq_batch=64` (**B7**), and `1/L_e` constant weighting (**B9**). | Eliminates $3.8\times$ Bernoulli distortion, $42\%$ zero-off-nominal batches, and nominal-pile selection gaming. | $0\text{ FLOPs}$ |
| **3** | Tier 0 (Blocker) | Fix `push_recent` bug (re-label from sim force logs if available; else detach from trunk & exclude from selection) + mask right-censored last $H$ s of surviving episodes for `fall_within_H`. | Stops corrupted $50\times$-weighted gradients from poisoning trunk; prevents false negatives in fall head. | $0\text{ FLOPs}$ |
| **4** | Tier 1 (Core) | **$\beta$-NLL ($\beta=0.5$) + 5-epoch variance warm-up + smooth $\sigma_{\min}=0.05$ floor** + off-nominal RMS scaling for piled constants. | Eliminates nominal-pile variance collapse, $10^6\times$ gradient spikes, and mean starvation. | $0\text{ FLOPs}$ |
| **5** | Tier 1 (Core) | **Gated long-horizon recurrence (Candidate B Fast+Slow GRU / Candidate C Parallel LRU)** with LayerNorm, trunk + locked recurrent dropout, AdamW (`wd=3e-3`, $\lambda=0$ on $\tau$/biases), and cosine LR. | Solves Round 1c's inability to integrate and latch slow constants over $6\text{–}12\text{ s}$. | $\sim 0.4\text{–}1.5\text{ ms}$ (within 0.4M budget) |
| **6** | Tier 1 (Core) | **5-Axis Diagnostic Evaluation** (time curves, pre/post-evidence + retention, off-nominal only, LOGFO held-out driver, single-head Bayes oracle). | Replaces blind aggregate scores with exact causal diagnosis of detection vs retention vs non-observability. | $0\text{ FLOPs}$ |
| **7** | Tier 1 (Core) | **Logit-Adjusted BCE ($\tau_{\text{la}}=1$) + post-hoc $(c_k, \gamma_k)$ / Conformal Gaussian & Temperature+Bias Bernoulli calibration** + Frozen-trunk per-head early stopping. | Calibrated uncertainty for S3/S5 without $50\times$ gradient explosions or fast-vs-slow checkpoint conflict. | $< 0.001\text{ ms}$ |
| **8** | Tier 2 (High Upside) | **Nominal-Inflated Spike-and-Slab head** on the 16 world constants + stratified off-nominal oversampling ($\rho \approx 3$) with exact $-\log\rho_k$ correction. | Matches exact generative prior of piled constants; decouples detection from estimation. | $< 0.002\text{ ms}$ ($+2\text{k}$ params) |
| **9** | Tier 2 (High Upside) | **Residual multi-step H5 auxiliary decoder** ($\Delta x_{t+1}, \Delta x_{t+5}$, detached $\mu$) + **H4 physics channels**. | Improves policy invariance (LOGFO transfer to unseen S4 actor) by grounding latent state in dynamics. | $0\text{ FLOPs}$ (H5 stripped); minor for H4 |
| **10** | Tier 2 (High Upside) | **4-bin discrete-time survival head** for `fall_within_H` ($0.25, 0.5, 1.0, 2.0\text{ s}$). | Monotonic multi-horizon fall risk for both S3 (speed) and S5 (emergency guard). | $< 0.001\text{ ms}$ |
| **11** | Tier 3 (Conditional) | **Group-GradNorm / Group-PCGrad** (only if Phase 1 logs $\cos(\mathbf{g}_{\text{fast}}, \mathbf{g}_{\text{const}}) < -0.05$) and **Dual-Trunk Fast/Slow split** (only if frozen-trunk early stopping still shows fast-vs-slow interference $> 0.05$ nats). | Addresses true gradient conflict if static group weights prove insufficient. | $0\text{ FLOPs}$ (GradNorm/PCGrad); same total params (dual trunk) |

---

## 7. Open Questions Requiring Decisions / Data Checks

1. **Can `push_recent` be re-labelled from existing 32k files?** Do the 67 recorded truth channels (or episode metadata) contain raw external wrench / impulse magnitude so we can reconstruct exact `push_recent` without re-collecting data, or must we quarantine the head for now?
2. **World uniqueness across the 29,022 episodes:** Are all 29,022 episodes drawn from distinct worlds (`world_id == epi`), or do multiple driver policies run on shared world seeds? (Determines whether `DS.split` requires a `world_id` grouping key.)
3. **Exact Pi-class hardware & runtime target:** Which exact board (Pi 4 Cortex-A72 vs Pi 5 Cortex-A76 vs Jetson/CM4), runtime (PyTorch CPU, ONNXRuntime, TorchScript, C++), and hard p99 latency ceiling for S2 (e.g., $\le 2.0\text{ ms}$ alongside the $1\text{M}$ S4 actor)? Must benchmark Candidates A–D on the target board before Phase 2 locks the architecture.
4. **Downstream reader interface (S3 / S4 / S5) for bimodal / spike-and-slab beliefs:** Can S3 and S5 consume the 3-tuple $(q_k, \mu_{\text{off},k}, \sigma_{\text{off},k})$ (or $P(\text{off-nominal})$) from a Spike-and-Slab head, or is the interface strictly frozen to moment-matched $(\mu_k, \sigma_k)$?
5. **Label mode semantics (M1 true vs M2 lower-bound vs M3 always-visible margin):** What do S3 and S5 actually need for `grip` and `motor` before first slip/saturation? Note that under M1 (true constant) with a properly calibrated posterior, the lower quantile $\mu_k - \kappa \sigma_k$ already acts as a conservative bound, whereas M2 alters the target distribution to be state-dependent and non-stationary — Phase 3 should test M1 vs M2/M3 specifically on S3 downstream safety/speed utility, not just NLL.
6. **Exact fall-cut definition ($t_{\text{cut}}$) & horizon $H$:** What physical predicate defines the "first bad step" in the 32k collection, and what is Pulsar's physical stopping/recovery time from max operating speed (settling whether S5 needs $H = 0.5\text{ s}$, $1.0\text{ s}$, or a 4-bin survival curve)?
7. **Is `act` in `train.py` $a_t$ (commanded at step $t$, causing $x_{t+1}$) or $a_{t-1}$ (already present in $x_t$ as "last action")?** Confirming the exact 1-step alignment of `act` vs `nxt` is required before enabling residual H5 so the decoder neither leaks $a_{t+1}$ nor misses $a_t$.
8. **Uncertainties in external references:** All cited venues/years above are high-confidence except *Gensheimer & Narasimhan (2019, PeerJ)* and *Liebel & Körner (2018, arXiv:1805.06334)*, where exact page/version details were recalled from memory without lookup; verify before citing in external publications.

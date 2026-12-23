# Stage 2 Input Design: Engineering Report

**System:** Pulsar (16-joint blind wheeled quadruped: 4 legs × hip/thigh/calf/wheel)  
**Operating Point:** $f_s = 50\text{ Hz}$ ($\Delta t = 0.02\text{ s}$), episode length $T_{\text{ep}} = 12\text{ s}$ ($N_{\text{ep}} = 600\text{ ticks}$), raw frame width $C_0 = 60$, parameter budget $P_{\text{max}} \approx 4.0 \times 10^5$ float32 weights ($\approx 1.6\text{ MB}$), Pi-class ARM CPU (e.g., Cortex-A72/A76, $\sim 2\text{--}10\text{ GFLOP/s}$ single-thread NEON, $\sim 10\text{--}25\text{ GB/s}$ DRAM bandwidth).  
**Target Latency Budget:** $\le 1\text{--}3\text{ ms}$ total for Stage 2 per $20\text{ ms}$ tick ($\le 0.5\text{ ms}$ for input feature extraction so S3/S4/S5 retain margin).

---

## 0. Quantitative Budget Constraint on Input Width

Before evaluating individual features, note how the $0.4\text{M}$-weight ceiling couples to input dimension $D_{\text{in}}$:
- If an MLP (H1) takes flattened `LayeredHistory` ($D_{\text{in}} = 60 \times 20 = 1200$, or $1480$ with H4 physics) into a first hidden layer of width $H = 256$, that single matrix uses $1480 \times 256 = 378{,}880$ weights ($94.7\%$ of the budget).
- Conversely, if a causal sequence model (TCN, GRU, LRU) consumes a per-tick stream of width $C_{\text{stream}} \approx 90\text{--}130$ into width $H = 128$, the input projection uses $130 \times 128 = 16{,}640$ weights ($4.2\%$ of the budget).
- **Implication:** For Candidates A–D, raw lag concatenation (F1/F2) belongs only in static models (MLP/attention tokens), whereas temporal sequence models should receive *instantaneous + engineered sufficient-statistic + slow-memory channels* rather than duplicating $18$ lagged copies of $60$ channels per tick.

---

## 1. Raw Frame Window Length and Thinning

### What it is
Keeping the newest $n_{\text{raw}}$ frames at full $50\text{ Hz}$ resolution (F1) plus $n_{\text{thin}}$ decimated frames spaced every $k$ ticks (F2) to span a wider window without scaling $D_{\text{in}}$ linearly with window duration.

### Maths
Let $x_t \in \mathbb{R}^C$ be the frame vector at tick $t$.
- Full-rate Nyquist frequency: $f_{\text{Nyq},0} = \frac{f_s}{2} = \frac{1}{2\Delta t}$ ($\text{Hz}$).
- Decimated F2 sampling rate and Nyquist frequency:
  $$f_{s,\text{F2}} = \frac{f_s}{k}, \qquad f_{\text{Nyq},\text{F2}} = \frac{f_s}{2k} \quad (\text{Hz})$$
- Total raw-buffer span:
  $$W = \left(n_{\text{raw}} + k \, n_{\text{thin}}\right)\Delta t \quad (\text{s})$$
- Aliasing map for an un-filtered signal component at frequency $f > f_{\text{Nyq},\text{F2}}$:
  $$f_{\text{alias}}(f) = \min_{m \in \mathbb{Z}} \left| f - m f_{s,\text{F2}} \right| \in [0, f_{\text{Nyq},\text{F2}}] \quad (\text{Hz})$$
- Anti-aliased decimation (boxcar or triangular FIR of length $L_f$ before sampling every $k$-th tick):
  $$\tilde{x}_t = \sum_{j=0}^{L_f - 1} h_j \, x_{t-j}, \quad \sum_{j=0}^{L_f-1} h_j = 1, \qquad |H(e^{j 2\pi f \Delta t})| = \left|\sum_{j=0}^{L_f-1} h_j e^{-j 2\pi f j \Delta t}\right|$$
  (Shannon, 1949, *Proc. IRE*; Nyquist, 1928, *Trans. AIEE*).

### Worked numbers (Pulsar)
- $f_s = 50\text{ Hz} \implies f_{\text{Nyq},0} = 25\text{ Hz}$.
- Gait fundamental $f_{\text{gait}} \in [2, 4]\text{ Hz}$ (period $0.25\text{--}0.50\text{ s} = 12.5\text{--}25\text{ ticks}$). Leg impact transients and 2nd/3rd harmonics span $4\text{--}15\text{ Hz}$.
- Current `sense.py` ($n_{\text{raw}}=10, n_{\text{thin}}=8, k=5$):
  - F1 span: $10 \times 0.02 = 0.20\text{ s}$ (captures $0.4\text{--}0.8$ gait cycles — less than one full period at $2\text{ Hz}$).
  - F2 rate: $f_{s,\text{F2}} = 50/5 = 10\text{ Hz}$, $f_{\text{Nyq},\text{F2}} = 5.0\text{ Hz}$.
  - Total span: $W = (10 + 40)\times 0.02 = 1.00\text{ s}$ ($2\text{--}4$ gait cycles).
  - **Aliasing without pre-filtering:** A 2nd harmonic at $f = 7.0\text{ Hz}$ ($2 \times 3.5\text{ Hz}$) or foot-slap chatter at $8.0\text{ Hz}$ folds to $|7-10| = 3.0\text{ Hz}$ and $|8-10| = 2.0\text{ Hz}$ — indistinguishable from the $2\text{--}4\text{ Hz}$ gait fundamental.
  - A 5-tap causal triangular filter $h = [1,2,3,2,1]/9$ (group delay $2\Delta t = 0.04\text{ s}$) gives $-3\text{ dB}$ near $3.6\text{ Hz}$ and suppresses $7\text{--}13\text{ Hz}$ aliases by $> 20\text{ dB}$.

### Why it should work
- F1 at $50\text{ Hz}$ resolves contact impacts, `obs_delay` ($0\text{--}40\text{ ms} = 0\text{--}2\text{ ticks}$), `cmd_delay` ($0\text{--}60\text{ ms} = 0\text{--}3\text{ ticks}$), and short-time derivatives ($\ddot{q}$).
- Pre-filtered F2 extends window coverage across $1\text{--}2$ full strides without paying $50\text{ Hz}$ dimensionality.

### When it fails
1. **Unfiltered point-sampling (`sense.py` current):** Aliases $5\text{--}25\text{ Hz}$ impacts/wheel slip spikes into $0\text{--}5\text{ Hz}$, corrupting velocity and gait-phase inference.
2. **Too short F1 ($< 0.2\text{ s}$):** Misses a full half-stride at $2\text{ Hz}$ ($0.25\text{ s}$), making MLP unable to separate transient impact from steady velocity if F2 is distorted.
3. **Feeding F1+F2 into recurrent/convolutional sequence models:** Wastes parameters (e.g., $18 \times C$) on lags that TCN/GRU/LRU already observe at earlier ticks.

### Cost per 20 ms step
- Ring buffer update + slicing: $O(C)$ writes ($\sim 60$ floats), $< 5\,\mu\text{s}$ in C/NumPy ring buffer (`np.vstack` in `sense.py` copies $3000$ floats $\approx 15\,\mu\text{s}$).
- 5-tap pre-filter for F2: $5C \approx 300$ MACs/tick ($\approx 1\,\mu\text{s}$).
- **Network cost:** $D_{\text{in}} = (n_{\text{raw}} + n_{\text{thin}})C$. For $C=74$, $18 \times 74 = 1332$ dims ($\sim 341\text{k}$ weights at width $256$).

### Concrete testable hypothesis
- **Prediction:** Replacing point-sampled F2 in `LayeredHistory` with a 5-tap causal low-pass filter $h = [1,2,3,2,1]/9$ before $\div 5$ decimation (keeping $n_{\text{raw}}=10, n_{\text{thin}}=8$) reduces held-out MSE on fast body velocities (`vx`, `vy`) and increases `contact` AUC during $3\text{--}4\text{ Hz}$ trotting/galloping gaits, with zero gain or slight loss only if raw impact peaks in F2 were relied upon (F1 already retains raw peaks for $0.2\text{ s}$).
- **Experiment:** Train identical H1 MLP and Candidate D (token transformer) on the 64/16/20 split with `F2_point` vs `F2_lowpass`, evaluating `vx`, `vy`, `vz`, `contact` NLL gain and $R^2$ stratified by driver gait family ($2\text{ Hz}$ vs $4\text{ Hz}$).

---

## 2. Exponential Moving Averages (EMAs) and Banks of Time Constants

### What it is
First-order causal IIR low-pass filters running in parallel across $M$ time constants $\{T_1, \dots, T_M\}$ per channel (Roberts, 1959, *Technometrics*; multi-timescale filter banks).

### Maths
For channel vector $x_t \in \mathbb{R}^C$ and decay $a_m = \exp(-\Delta t / T_m)$ ($T_m > 0$ in $\text{s}$, $a_m \in (0,1)$ dimensionless):
$$s_{t}^{(m)} = a_m \, s_{t-1}^{(m)} + (1 - a_m) \, x_t, \qquad s_0^{(m)} = 0$$
- Impulse response at lag $j \ge 0$ ticks: $h_m[j] = (1 - a_m) a_m^j$.
- Half-life: $t_{1/2, m} = T_m \ln 2$ ($\text{s}$).
- $-3\text{ dB}$ cutoff frequency: $f_{c,m} \approx \frac{1}{2\pi T_m}$ ($\text{Hz}$, for $\Delta t \ll T_m$).
- Effective sample count (reciprocal of $\sum_{j=0}^\infty h_m[j]^2$):
  $$N_{\text{eff},m} = \frac{1 + a_m}{1 - a_m} \approx \frac{2 T_m}{\Delta t}$$
- Stationary output variance for white input noise of variance $\sigma^2$:
  $$\text{Var}(s_\infty^{(m)}) = \sigma^2 \frac{1 - a_m}{1 + a_m} \approx \frac{\sigma^2 \Delta t}{2 T_m}$$

### Worked numbers (Pulsar, $\Delta t = 0.02\text{ s}$, `FADE_BANK_S`)
| $T_m$ ($\text{s}$) | $a_m = e^{-0.02/T_m}$ | $t_{1/2}$ ($\text{s}$) | $N_{\text{eff}}$ (ticks / $\text{s}$) | $f_c$ ($\text{Hz}$) | White-noise std factor $\sqrt{\frac{1-a}{1+a}}$ |
|---:|---:|---:|---:|---:|---:|
| $0.1$ | $0.81873$ | $0.069$ | $10.0$ / $0.20\text{ s}$ | $1.59$ | $0.316$ |
| $0.2$ | $0.90484$ | $0.139$ | $20.0$ / $0.40\text{ s}$ | $0.80$ | $0.224$ |
| $0.4$ | $0.95123$ | $0.277$ | $40.0$ / $0.80\text{ s}$ | $0.40$ | $0.158$ |
| $0.8$ | $0.97531$ | $0.555$ | $80.0$ / $1.60\text{ s}$ | $0.20$ | $0.112$ |
| $1.6$ | $0.98758$ | $1.109$ | $160.0$ / $3.20\text{ s}$ | $0.10$ | $0.079$ |
| $3.2$ | $0.99377$ | $2.218$ | $320.0$ / $6.40\text{ s}$ | $0.05$ | $0.056$ |
| $6.4$ | $0.99688$ | $4.436$ | $640.0$ / $12.80\text{ s}$ | $0.025$ | $0.040$ |

Notice that $T = 6.4\text{ s}$ has an effective window of $12.8\text{ s}$ (exceeding the entire $12\text{ s}$ episode), while $T = 0.1\text{ s}$ ($f_c = 1.59\text{ Hz}$) already attenuates the $2\text{--}4\text{ Hz}$ gait fundamental!

### Why it should work
- Log-spaced bank ($T_m = 0.1 \times 2^m$) spans two decades ($0.1\text{--}6.4\text{ s}$) with $O(M C)$ state, matching $1/f$-like multi-scale dynamics and enabling linear differences $s^{(m)} - s^{(m+1)}$ to act as bandpass filters (Difference-of-Exponentials) covering $0.025\text{--}1.6\text{ Hz}$.
- Strictly causal, exact $O(1)$ per-tick state update regardless of $T_m$.

### When it fails
1. **Linear averaging before nonlinearities:** Averaging raw `qdot`, `gyro`, or `last_action` over $T \ge 1\text{ s}$ sends zero-mean oscillatory signals to $\approx 0$, destroying second-order physics ($\tau \ddot{q}$ for payload, $F_t / F_n$ during slip).
2. **Collinearity & weight cancellation:** Adjacent dyadic fades ($T, 2T$) have correlation $\rho = \frac{2\sqrt{T_1 T_2}}{T_1 + T_2} = \frac{2\sqrt{2}}{3} = 0.943$. Without regularisation, linear weights $+w_m - w_{m+1}$ cancel to synthesize noisy high-pass filters, invalidating `|W|` as a timescale diagnostic (`t_eff_from_bank`).
3. **Unweighted forgetting of sparse events:** For a $0.2\text{ s}$ slip at $t=2\text{ s}$, even $T=6.4\text{ s}$ decays its amplitude by $e^{-8/6.4} = 0.29$ by $t=10\text{ s}$ and dilutes it with $8\text{ s}$ of non-slip frames.

### Cost per 20 ms step
- Update: $2 M C$ FLOPs ($3 M C$ with bias correction). For $M=7, C=74$: $1{,}554$ FLOPs ($\sim 2\,\mu\text{s}$ in C, $\sim 20\,\mu\text{s}$ in Python/NumPy); state memory $7 \times 74 \times 8\text{ B} = 4.1\text{ KB}$.
- **Network cost (bottleneck):** Appending $M C = 518$ channels into a dense layer of width $256$ costs $132{,}608$ weights ($33\%$ of the $0.4\text{M}$ budget).

### Concrete testable hypothesis
- **Prediction:** Applying the $M=7$ EMA bank to **engineered instantaneous observables / sufficient-statistic terms** (Section 7–8: $\hat{\tau}_j$, $\hat{P}_j$, slip-gated $\hat{\mu}$, pitch/roll) rather than raw oscillatory `q`/`qdot` increases held-out NLL gain on world constants (`payload`, `grip`, `slope`, `motor`, `rolling`) by $> 0.05\text{ nats}$ at $t > 4\text{ s}$, while feeding the raw bank on `q`/`qdot` adds $< 0.01\text{ nats}$ once physics channels are present.
- **Experiment:** Ablate Candidate A (TCN + slow EMA bank) across (i) EMA bank on all $60$ raw channels, (ii) EMA bank on physics + sufficient-statistic channels only, measuring held-out NLL gain per constant at $t \in [0,2], [2,6], [6,12]\text{ s}$.

---

## 3. Bias-Corrected EMA (Option C)

### What it is
Normalising the zero-initialized EMA $s_n$ by the sum of weights accumulated up to tick $n \ge 1$ (Kingma & Ba, 2015, *ICLR*, Adam bias correction).

### Maths
Starting from $s_0^{(m)} = 0$ at tick $n=0$, after $n \ge 1$ ticks:
$$s_n^{(m)} = (1 - a_m) \sum_{i=1}^{n} a_m^{n-i} x_i, \qquad \bar{x}_n^{(m)} = \frac{s_n^{(m)}}{1 - a_m^n} = \sum_{i=1}^{n} w_{n,i}^{(m)} x_i, \qquad w_{n,i}^{(m)} = \frac{(1 - a_m) a_m^{n-i}}{1 - a_m^n}$$
Note $\sum_{i=1}^n w_{n,i}^{(m)} = 1$ identically for every $n \ge 1$, so $\mathbb{E}[\bar{x}_n^{(m)}] = \mu$ for any stationary signal $x_i$ with mean $\mu$ (zero startup bias).  
Exact variance under i.i.d. noise $\text{Var}(x_i) = \sigma^2$:
$$\text{Var}\!\left(\bar{x}_n^{(m)}\right) = \sigma^2 \sum_{i=1}^n \left(w_{n,i}^{(m)}\right)^2 = \sigma^2 \frac{1 - a_m}{1 + a_m} \cdot \frac{1 + a_m^n}{1 - a_m^n}$$

### Worked numbers (Pulsar, $T_m = 6.4\text{ s}$, $a_m = 0.99688$)
- At $n=1$ ($t=0.02\text{ s}$): $1 - a_m^1 = 0.00312$, $\bar{x}_1 = x_1$, $\text{Var}(\bar{x}_1) = \sigma^2$ ($640\times$ larger than steady-state variance $\sigma^2/640$!).
- At $n=10$ ($t=0.20\text{ s}$): $1 - a_m^{10} = 0.0308$, $\text{Var}(\bar{x}_{10}) \approx \sigma^2 / 10$ ($64\times$ steady state).
- At $n=100$ ($t=2.0\text{ s}$): $1 - a_m^{100} = 0.268$, $\text{Var}(\bar{x}_{100}) \approx \sigma^2 / 99$ ($6.5\times$ steady state).
- Numerical floor: in float32 ($\epsilon_{\text{mach}} \approx 1.19 \times 10^{-7}$), for $T_m \le 20\text{ s}$, $1 - a_m \ge 10^{-3}$, so division is exact to $\sim 4\text{--}5$ significant digits.

### Why it should work
- Eliminates the artificial zero-ramp transient at episode start ($t < 3 T_m$) without injecting fake prior constants (`copies` assumes the initial pose lasted forever; `zeros` biases nonzero quantities like `gravity_z = -1` or `payload` toward zero).

### When it fails
- **Non-stationary variance & early overconfidence (critical for NLL):** Because $\bar{x}_n^{(m)}$ has variance $\propto 1/n$ at small $n$ while the network sees the same channel at steady state with variance $\propto 1/N_{\text{eff}}$, a network *without* $n$ (or the analytical variance-inflation feature $\sqrt{(1+a^n)/(1-a^n)}$) underestimates $\sigma$ during $t < T_m$, incurring huge Gaussian NLL penalties $(y-\mu)^2/(2\sigma^2)$ in the first $1\text{--}2\text{ s}$.
- **Masking the first tick (`n=1`):** If $x_1$ is corrupted by an initial drop or contact shock, $\bar{x}_1 = x_1$ passes that raw shock straight into *every* slow fade channel simultaneously.

### Cost per 20 ms step
- $M$ scalar powers $a_m^n$ (maintain $p_m \leftarrow a_m p_m$, $1$ mul/fade) + $M C$ divisions: $\approx M C$ FLOPs ($< 1\,\mu\text{s}$).

### Concrete testable hypothesis
- **Prediction:** Adding the analytical precision/effective-count feature $u_n^{(m)} = \sqrt{\frac{1-a_m^n}{1+a_m^n}}$ (or `log(n)`) alongside Option C bias-corrected EMAs improves early-episode ($t \in [0, 2]\text{ s}$) calibration ($|y-\mu| < \sigma$ closer to $68\%$) and reduces $t < 2\text{ s}$ Gaussian NLL without changing $t > 6\text{ s}$ NLL.
- **Experiment:** Compare Option C alone vs Option C + $u_n^{(m)}$ (or `use_count=True`) on held-out episodes, slicing NLL and empirical $68\%$ coverage across $t \in [0, 0.5], [0.5, 2], [2, 6], [6, 12]\text{ s}$.

---

## 4. Non-Exponential Decay Kernels

### 4.1 Power-Law Memory (via Multi-Exponential Approximation)

- **What it is:** A heavy-tailed kernel $K(\tau) \propto (1 + \tau/\tau_0)^{-\alpha}$ ($\alpha > 0$) that forgets recent ticks quickly while retaining an algebraic tail across the full $12\text{ s}$ episode (Anderson & Schooler, 1991, *Psychol. Sci.*; approximated as a discrete Laplace mixture of exponentials per Drew & Abbott, 2006, *J. Neurophysiol.*, and Shankar & Howard, 2012, *J. Math. Psychol.*).
- **Maths:** Exact power-law convolution is non-Markovian ($O(t)$ per step). Using the Gamma/Laplace identity $t^{-\alpha} = \frac{1}{\Gamma(\alpha)} \int_0^\infty u^{\alpha-1} e^{-u t}\,du$ discretized on log-spaced $T_m$:
  $$K_{\text{PL}}[j] = \sum_{m=1}^{M} c_m (1 - a_m) a_m^j, \qquad c_m \propto T_m^{-\alpha} \Delta(\ln T_m)$$
  where $\alpha \in (0.5, 1.5)$ controls tail heaviness (dimensionless), $\sum_m c_m = 1$.
- **Worked numbers:** With `FADE_BANK_S` ($M=7$, $T_m = 0.1\dots 6.4\text{ s}$, $\Delta\ln T = \ln 2$) and $\alpha = 1.0$: $c_m \propto 1/T_m$ gives $c = [0.504, 0.252, 0.126, 0.063, 0.031, 0.016, 0.008]$. Wait—if the network already receives all $M=7$ EMA channels, any linear layer can *already* form any linear combination $c_m$! Thus a fixed power-law sum offers **zero** expressivity beyond the bank, and only saves $6C$ input channels if $M$ must be compressed to $1$ fixed kernel.
- **Why it works / When it fails:** Saves input width ($1C$ vs $7C$) while keeping multi-scale sensitivity; fails if different targets need different $\alpha$ (fast states want $\alpha \gg 2$, constants want $\alpha \to 0$).
- **Cost:** Same $O(MC)$ recurrence as the EMA bank ($1{,}554$ FLOPs), reducing output dim to $1C$ if summed.
- **Testable hypothesis:** *Prediction:* A single compressed power-law kernel ($\alpha=1$) underperforms the full 7-scale bank on a weighted average over fast + constant targets because fast targets get contaminated by slow tails; a 2-kernel split ($\alpha=2$ fast, $\alpha=0.2$ slow) recovers $> 95\%$ of the 7-bank NLL gain at $2/7$ the input width. *Experiment:* Compare $M=7$ bank vs 1-kernel ($\alpha=1$) vs 2-kernel ($\alpha \in \{2.0, 0.2\}$) feeding Candidate A/MLP.

### 4.2 Gamma and Laguerre Memory Filters

- **What it is:** Cascaded identical first-order poles producing localized impulse responses peaked at specific past delays without storing raw buffers (de Vries & Principe, 1992, *Neural Networks*; Principe et al., 1993, *IEEE Trans. Neural Networks*; Laguerre orthogonalization: Wahlberg, 1991, *IEEE Trans. Autom. Control*).
- **Maths:**
  - *Gamma memory* of order $K$ with feedback $\mu = 1 - a \in (0,1)$:
    $$g_0[t] = x_t, \qquad g_k[t] = (1-\mu)\,g_k[t-1] + \mu\,g_{k-1}[t-1] \quad (k=1,\dots,K)$$
    Impulse response of tap $k$: $h_k[j] = \binom{j-1}{k-1} \mu^k (1-\mu)^{j-k}$ ($j \ge k$), with mean delay $\bar{\tau}_k = \frac{k \Delta t}{\mu}$ ($\text{s}$) and temporal width $\sigma_{\tau,k} = \frac{\sqrt{k(1-\mu)}}{\mu}\Delta t$ ($\text{s}$).
  - *Discrete Laguerre basis* (orthogonalizes the Gamma span via all-pass cascade in $z$-domain):
    $$L_0(z) = \frac{\sqrt{1-a^2}}{1 - a z^{-1}}, \qquad L_k(z) = \frac{z^{-1} - a}{1 - a z^{-1}} L_{k-1}(z) \quad (k \ge 1)$$
    In time domain: $\ell_k[t] = a\,\ell_k[t-1] + \ell_{k-1}[t-1] - a\,\ell_{k-1}[t]$ (note: orthogonal over $j \ge 0$, $\sum_{j=0}^\infty \ell_m[j]\ell_n[j] = \delta_{mn}$).
- **Worked numbers:** Pick $a = 0.90$ ($\mu = 0.10$, pole $T = 0.19\text{ s}$) and $K = 5$:
  - Gamma tap delays $\bar{\tau}_k = 0.20, 0.40, 0.60, 0.80, 1.00\text{ s}$ ($10, 20, 30, 40, 50$ ticks), with widths $\sigma_\tau = 0.19\sqrt{k}\text{ s} \in [0.19, 0.42]\text{ s}$.
  - Laguerre with $K=5, a=0.90$ spans the exact same $1\text{ s}$ subspace as Gamma, **but its $5$ output channels are mutually orthogonal**, eliminating the $\rho = 0.94$ collinearity of an EMA bank!
- **Why it works:** Resolves delayed events (`cmd_delay`, `obs_delay`, push impulses $0.2\text{--}1.0\text{ s}$ ago) smoothly with zero aliasing and orthogonal channels (well-conditioned linear readout).
- **When it fails:** Temporal resolution blurs as $\sqrt{k}/\mu$: cannot pinpoint exact $20\text{ ms}$ delays at lag $0.5\text{ s}$ (use F1 for $0\text{--}0.2\text{ s}$). Also, standard $a$ fixed across channels cannot preserve events at $t=1\text{ s}$ through $t=12\text{ s}$ unless $a \approx 0.99$ ($K=5$ would span $10\text{ s}$, blurring everything $< 2\text{ s}$).
- **Cost per 20 ms step:** $3 K C$ FLOPs for Laguerre ($K=5, C=74 \implies 1{,}110$ FLOPs, $< 2\,\mu\text{s}$); state $5 \times 74 \times 8\text{ B} = 3.0\text{ KB}$.
- **Testable hypothesis:** *Prediction:* Replacing F2 ($8$ point-sampled lags) with a $K=5$ Laguerre basis ($a=0.90$, spanning $\sim 1\text{ s}$) in H1 MLP improves conditioning, reduces input dim by $3C$ ($180$ channels), and matches or beats F2 on `push_recent`, `drop_recent`, and `fall_within_H`. *Experiment:* Compare F1+F2 vs F1+Laguerre($K=5, a=0.90$) on H1 MLP with identical hidden layers and dropout.

### 4.3 Legendre / HiPPO-LegT and HiPPO-LegS Memory

- **What it is:** Continuous-time optimal polynomial projections onto Legendre polynomials $P_n$ over either a sliding window $[t-\theta, t]$ (**LMU / HiPPO-LegT**, Voelker et al., 2019, *NeurIPS*; Gu et al., 2020, *NeurIPS*) or the full expanding episode $[0, t]$ (**HiPPO-LegS**, Gu et al., 2020, *NeurIPS*).
- **Maths:** Given state $c(t) \in \mathbb{R}^{N \times C}$ representing $x(\tau) \approx \sum_{n=0}^{N-1} c_n(t) P_n(\text{mapped }\tau)$:
  - **HiPPO-LegT** (sliding window $\theta$ in $\text{s}$):
    $$\dot{c}(t) = -\frac{1}{\theta} A_{\text{LegT}} c(t) + \frac{1}{\theta} B_{\text{LegT}} x(t), \qquad (A_{\text{LegT}})_{nk} = (2n+1)\begin{cases}(-1)^{n-k} & k \le n \\ 1 & k > n\end{cases}, \quad (B_{\text{LegT}})_n = (2n+1)(-1)^n$$
  - **HiPPO-LegS** (entire history $[0, t]$ from episode start $t=0$):
    $$\dot{c}(t) = -\frac{1}{t} A_{\text{LegS}} c(t) + \frac{1}{t} B_{\text{LegS}} x(t), \qquad (A_{\text{LegS}})_{nk} = \begin{cases}(2n+1)^{1/2}(2k+1)^{1/2} & n > k \\ n+1 & n = k \\ 0 & n < k\end{cases}, \quad (B_{\text{LegS}})_n = (2n+1)^{1/2}$$
  - **Discrete bilinear (Tustin) update at tick $k$ ($t_k = k \Delta t$):**
    - LegT uses *constant* matrices $(\bar{A}, \bar{B})$ precomputed once for $(\Delta t, \theta)$.
    - LegS uses tick-indexed $1/k$: $c_k = \left(I + \frac{A_{\text{LegS}}}{2k}\right)^{-1} \left[\left(I - \frac{A_{\text{LegS}}}{2k}\right) c_{k-1} + \frac{B_{\text{LegS}}}{k} x_k\right]$ (since $A_{\text{LegS}}$ is lower-triangular, forward substitution solves this in $O(N^2)$ with zero matrix inversion, or precompute the $600$ scalars/matrices for $k=1\dots 600$ offline!).
- **Worked numbers (Pulsar):**
  - **LegT** with $\theta = 1.0\text{ s}$ ($50$ ticks), order $N = 8$: reconstructs signals up to $\sim \frac{N}{2\theta} = 4\text{ Hz}$ (entire gait fundamental!) across a $1\text{ s}$ window in $8 C$ dims (vs $50 C$ raw).
  - **LegS** with $N = 6$, $k \in [1, 600]$ ($0.02\text{--}12\text{ s}$): at $k=1$, $c_0(1) = x_1$ (exact mean); at $k=600$, $c_0(600) = \frac{1}{600}\sum_{j=1}^{600} x_j$ (exact unweighted episode mean!), while $c_1\dots c_5$ record linear trend, curvature, and higher moments over $[0, t]$!
- **Why it should work:**
  - **HiPPO-LegS on sufficient-statistic channels is mathematically ideal for world constants:** It never forgets a slip at $t=1.5\text{ s}$ even at $t=11.5\text{ s}$ ($c_0$ is an exact $1/t$ cumulative mean, and $c_1$ tells the network *whether* the evidence came early or late!).
  - **HiPPO-LegT** gives a compact orthogonal summary of the past $1\text{ s}$ gait cycle without aliasing.
- **When it fails:**
  - LegS's $1/t$ step shrinks as $1/600$ by $t=12\text{ s}$, making it blind to fast changes or late events unless paired with fast features (F1 / TCN / LegT).
  - LegT with $\theta=1\text{ s}, N=8$ exhibits Gibbs ringing on step discontinuities (`contact` transitions, `drop_recent`).
- **Cost per 20 ms step:**
  - LegT ($N=8, C=74$): $2 N^2 C = 2 \times 64 \times 74 = 9{,}472$ FLOPs ($\sim 5\,\mu\text{s}$).
  - LegS ($N=6, C=20$ constant-relevant stats): $N^2 C = 36 \times 20 = 720$ FLOPs (lower-triangular solve, precomputed per $k \in 1..600$ in $600 \times 36 \times 4\text{ B} = 86\text{ KB}$ LUT).
- **Testable hypothesis:** *Prediction:* Adding $N=4$ HiPPO-LegS channels on physics/event statistics (`slip_gated_mu`, `tau_ddq`, `power`, `obs_lag_xcorr`) to Candidate A or B beats the $T=6.4\text{ s}$ EMA bank on held-out NLL for constants when the informative event occurred before $t=3\text{ s}$ and is tested at $t > 8\text{ s}$. *Experiment:* Stratify held-out episodes where first slip/saturation occurs in $[0.5, 2.5]\text{ s}$ and no repeat event occurs after $4\text{ s}$; compare `grip`/`motor` NLL at $t \in [8, 12]\text{ s}$ between EMA($6.4\text{ s}$) and LegS($N=4$).

### 4.4 Wavelet / Multi-Resolution Filter Banks (Causal À Trous / Haar)

- **What it is:** Dyadic bandpass decomposition separating fast transients from medium-band gait oscillations and slow trends using dilated Haar or causal Daubechies wavelets (Mallat, 1989, *IEEE Trans. PAMI*; undecimated causal wavelets / WaveNet dilated kernels: van den Oord et al., 2016).
- **Maths:** Undecimated causal Haar at dyadic scale $s \in \{0, 1, \dots, S-1\}$ (window $2^{s+1}$ ticks $= 2^{s+1}\Delta t$):
  $$A_s[t] = \frac{1}{2^s}\sum_{j=0}^{2^s-1} x_{t-j}, \qquad D_s[t] = A_s[t] - A_s[t - 2^s]$$
  where $A_s[t]$ is the scale-$s$ boxcar average and $D_s[t]$ is the Haar detail (bandpass difference between the newest $2^s$ ticks and the preceding $2^s$ ticks).
- **Worked numbers (Pulsar, $\Delta t = 0.02\text{ s}$, $S = 6$):**
  - $s=0$: $[0, 0.04]\text{ s}$ (2 ticks, $12.5\text{ Hz}$ diff — impact/drop detector)
  - $s=1$: $[0, 0.08]\text{ s}$ ($6.25\text{ Hz}$), $s=2$: $[0, 0.16]\text{ s}$ ($3.1\text{ Hz}$ — gait stride!)
  - $s=3$: $[0, 0.32]\text{ s}$ ($1.56\text{ Hz}$), $s=4$: $[0, 0.64]\text{ s}$ ($0.78\text{ Hz}$), $s=5$: $[0, 1.28]\text{ s}$ ($0.39\text{ Hz}$).
- **Why it should work:** Cleanly isolates `drop_recent` / `push_recent` (sharp spikes in $D_0, D_1$), gait oscillations ($D_2, D_3$), and slow drift ($A_5$), with exact finite support (no infinite tail bleed).
- **When it fails:** Requires a circular ring buffer of length $2^S = 64$ frames ($1.28\text{ s}$). Haar's rectangular passband has $-13\text{ dB}$ sidelobes, and extending to $12\text{ s}$ ($S=9 \implies 512$ frames) requires storing $512 \times C$ history (unlike O(1) IIR).
- **Cost per 20 ms step:** Using incremental prefix/ring updates, $A_s[t] = A_s[t-1] + (x_t - x_{t-2^s})/2^s$: only $3 S C$ FLOPs ($S=6, C=74 \implies 1{,}332$ FLOPs), memory $64 \times 74 \times 8\text{ B} = 38\text{ KB}$.
- **Testable hypothesis:** *Prediction:* Causal Haar details $D_0\dots D_3$ + $A_3$ improve `push_recent`, `drop_recent`, and `fall_within_H` AUC over raw F1+F2 on H1 MLP because explicit bandpass differences isolate impulse transients without MLP needing to learn subtractions across sparse F2 taps. *Experiment:* Compare F1+F2 vs F1+Haar($S=5$) on `push_recent`, `drop_recent`, `fall_within_H` AUC.

### 4.5 Hold-Max, Running Variance/Min/Max, and Event-Counter Memories

- **What it is:** Nonlinear order-statistic and event-triggered state variables that track extremes, dispersion, and time elapsed since discrete events (online moments: Welford, 1962, *Technometrics*; event-decay masks: Che et al., 2018, *Sci. Rep.* [GRU-D]).
- **Maths:**
  1. *Hold-max / hold-min* (or slow-decay envelope with fast attack, decay $\gamma \in (0.99, 1.0]$, e.g. $\gamma=1$ for episode-to-date lower bounds):
     $$M_t = \max\left(\gamma M_{t-1}, \, |u_t|\right), \qquad m_t = \min\left(\gamma m_{t-1} + (1-\gamma)u_t, \, u_t\right)$$
  2. *Welford / bias-corrected EMA running variance* (second central moment):
     $$\mu_t = \frac{s_t}{1-a^t}, \qquad v_t = a \, v_{t-1} + (1-a)(x_t - \mu_{t-1})(x_t - \mu_t), \qquad \sigma_t = \sqrt{\max\!\left(\frac{v_t}{1-a^t}, 0\right)}$$
  3. *Time/ticks since last event* $E_t \in \{0,1\}$ (e.g., slip $|v_{\text{slip}}| > v_{\text{th}}$, motor saturation $|\tau_{\text{cmd}}| > \tau_{\text{cap}}$, impact $|\Delta v_z| > a_{\text{th}}$, frame drop):
     $$\delta_t = \begin{cases} 0 & \text{if } E_t = 1 \\ \delta_{t-1} + \Delta t & \text{otherwise} \end{cases}, \qquad \phi_t = \exp(-\delta_t / \tau_{\text{event}}), \qquad N_{E,t} = N_{E,t-1} + E_t$$
- **Worked numbers (Pulsar):**
  - Hold-max of required traction ratio $\max_{s \le t} (|F_{\text{wheel},s}| / F_{n,s})$ with $\gamma = 1.0$: gives the **exact M2 lower bound** on `grip` $\mu$ before any slip occurs!
  - Hold-max of motor effort $\max_{s \le t} |\tau_{\text{cmd},j,s}|$ and minimum high-load speed ratio: bounds `motor` and `bus_sag`.
  - Event counter $N_{\text{slip},t}$ ($0$ to $\sim 200$): tells the `grip` head whether it has seen $0$ slips (output prior!) or $30$ slips (collapse $\sigma_{\text{grip}}$!).
  - $\delta_t$ since high-jerk impact: with $\tau_{\text{event}} = 0.5\text{ s}$, $\phi_t = e^{-\delta_t/0.5}$ directly represents `push_recent` / `drop_recent`!
- **Why it works:** Directly solves the **label-mode M2 / sparse-evidence problem** ("constants visible only after an event"): linear EMAs cannot compute $\max_s |u_s|$ or cumulative event counts $N_E$, nor preserve an exact lower bound for $12\text{ s}$ without dilution.
- **When it fails:**
  - **Outlier sensitivity ($\gamma=1$ hold-max):** A single frame-drop glitch, gear-play spike, or observation spike permanently corrupts $\max_{s \le t} |u_s|$ for the rest of the episode! Mitigation: apply 2-tick median/confirmation or soft-percentile / capped slew, OR pair $\gamma=1$ max with a slightly decaying $\gamma = 0.995$ ($\tau = 4\text{ s}$) envelope and $N_{E,t}$.
  - **Hard thresholds $E_t$:** Threshold mis-tuning (e.g., $v_{\text{th}}$ too high on icy floor) misses slow slip; mitigation: provide continuous soft gates $\sigma((|v_{\text{slip}}| - v_{\text{th}})/w)$ alongside hard counters.
- **Cost per 20 ms step:** Negligible: $O(1)$ per tracked channel ($\sim 50\text{--}150$ FLOPs total, $< 1\,\mu\text{s}$).
- **Testable hypothesis:** *Prediction:* Adding $12$ event/order-statistic features (running max traction ratio, running max effort, slip count $N_{\text{slip}}$, saturation count $N_{\text{sat}}$, $\log(1+N)$, and time-since-slip/impact $\phi_t$) cuts `grip` and `motor` Gaussian NLL in half on episodes split into "before vs after first event" and eliminates overconfident predictions before the first event. *Experiment:* Evaluate `grip` and `motor` NLL, $R^2$, and $68\%$ calibration separately on `pre_event` vs `post_event` slices with and without these $12$ features.

---

## 5. Learned Decay (Per-Channel $\tau$)

### What it is
Parameterizing the EMA decay per channel (and optionally per head/group) as a learnable parameter $\tau_c > 0$ trained end-to-end with backpropagation, as in diagonal linear recurrent units / state-space models (S4D: Gu et al., 2022, *NeurIPS*; LRU: Orvieto et al., 2023, *ICML*; trainable decay in GRU-D: Che et al., 2018, *Sci. Rep.*).

### Maths
To ensure stability ($a_c \in (0,1)$) and well-scaled gradients across decades of $\tau_c \in [\tau_{\min}, \tau_{\max}]$ (Orvieto et al., 2023, *ICML*):
- **Log-exponential parameterization** (preferable to raw $\sigma(\theta_c)$ which saturates near $a \to 1$):
  $$\tau_c = \tau_{\min} + (\tau_{\max} - \tau_{\min}) \cdot \text{sigmoid}(\theta_c) \quad \text{or} \quad \log \tau_c = \theta_c \in [\log \tau_{\min}, \log \tau_{\max}]$$
  $$a_c = \exp(-\Delta t / \tau_c), \qquad s_{t,c} = a_c s_{t-1,c} + (1 - a_c) x_{t,c}$$
- Bias-corrected variant: $\bar{x}_{t,c} = s_{t,c} / (1 - a_c^t)$.
- **Input-dependent (gated) decay** (analogous to GRU update gate / Mamba $\Delta_t$, Gu & Dao, 2024, *COLM* — verify venue):
  $$\Delta_{t,c} = \text{softplus}(w_c^\top h_t + b_c), \qquad a_{t,c} = \exp(-\Delta_{t,c} / \tau_c)$$
  Allows freezing memory ($a_{t,c} \to 1$) when there is no evidence (e.g. non-slip) and updating ($a_{t,c} < 1$) only during informative events!

### Worked numbers (Pulsar)
- Suppose $\tau_{\min} = 0.04\text{ s}$ ($a=0.6065$) and $\tau_{\max} = 20\text{ s}$ ($a=0.99900$).
- Initialize $M=4$ copies per channel across log-uniform $\theta \in [\ln 0.05, \ln 10.0]$ ($C_{\text{learn}} = 4 \times 74 = 296$ parameters — $0.07\%$ of budget!).
- Notice: if you only learn **one** $\tau_c$ per raw channel $c$, channel `gyro_x` has to serve BOTH `fall_within_H` (needs $\tau \approx 0.1\text{ s}$) and `slope` (needs $\tau \approx 5\text{ s}$). A single $\tau_c$ per channel creates a multi-task tug-of-war! You need either $M \ge 3$ learnable timescales per channel OR learned decay inside the latent hidden state (which Candidate C LRU already does!).

### Why it should work
- Automatically discovers task-optimal bandwidths without manual $T^*$ estimation errors (handles autocorrelation and nonlinear readout).
- Input-dependent gating ($a_{t,c}$) solves sparse-event retention without hand-crafted `slip_flag` thresholds.

### When it fails
1. **Single $\tau_c$ per raw channel:** Multi-task gradient conflict between fast ($0.05\text{ s}$) and constant ($10\text{ s}$) targets collapses $\tau_c$ to an unhelpful compromise ($\sim 0.5\text{ s}$).
2. **Vanishing gradients on $\tau_c$:** Under BPTT over truncated windows ($< 100$ ticks), gradients w.r.t. $\tau_c > 4\text{ s}$ are tiny unless parameterized in $\log \tau$ and trained over full $600$-tick ($12\text{ s}$) sequences (note: $38.5\%$ of episodes fall by $4\text{ s}$!).
3. **Training/inference mismatch if `sense.py` stays pure NumPy:** Learned $\tau_c$ must live inside the torch model (or be exported back to `sense.py` constants at deploy time).

### Cost per 20 ms step
- Static learned $a_c$: exact same $O(MC)$ cost as fixed EMA bank ($< 2\,\mu\text{s}$), only $M C$ extra scalars.
- Input-gated $a_{t,c}$: adds a linear projection $h_t \to C$ ($\sim H C$ MACs, e.g., $64 \times 74 = 4{,}736$ MACs $\approx 3\,\mu\text{s}$).

### Concrete testable hypothesis
- **Prediction:** A $M=3$ per-channel log-$\tau$ learned bank (initialized at $0.1, 0.8, 6.4\text{ s}$) does *not* significantly beat a fixed $M=7$ dyadic bank (`FADE_BANK_S`) when fed into a linear/MLP readout (because the dense layer can recombine the 7 fixed bases), *unless* input-dependent gating $a_{t,c}(x_t)$ is enabled — which will significantly outperform the fixed bank on `grip` and `motor`.
- **Experiment:** Compare (i) fixed 7-scale bank, (ii) learned static $M=3$ per-channel $\tau_c$, and (iii) input-gated $M=3$ decay $a_{t,c}(x_t)$ in Candidate C/TCN on `grip`, `motor`, and `vx` NLL.

---

## 6. Distance-Based Fades ($a = \exp(-v \Delta t / L)$)

### What it is
Replacing elapsed-time forgetting with arc-length forgetting: integrating memory over distance travelled $ds = v\,\Delta t$ with characteristic length constant $L$ ($\text{m}$), equivalent to time-warping or state-dependent ODE step size (related to path-length filtering in mobile robotics and input-dependent step discretization in selective SSMs, Gu & Dao, 2024, *COLM* — unsure of a single canonical paper for $a = \exp(-v\Delta t/L)$ in legged estimation).

### Maths
Given linear travel speed $v_t \ge 0$ ($\text{m/s}$) and length scale $L$ ($\text{m}$):
$$a_t = \exp\!\left(-\frac{v_t \, \Delta t}{L}\right), \qquad s_t = a_t \, s_{t-1} + (1 - a_t) \, x_t$$
Over $k$ ticks, cumulative distance is $\Delta d = \sum_{j=t-k+1}^t v_j \Delta t$ ($\text{m}$), so $s_t$ weights past frames by $\exp(-d(t, j)/L)$.  
With bias correction (sum of weights $W_t = a_t W_{t-1} + (1 - a_t)$, $W_0 = 0$, $\bar{x}_t = s_t / W_t$ — note $1 - a^n$ no longer holds when $a_t$ varies!):
$$W_t = a_t W_{t-1} + (1 - a_t), \qquad \bar{x}_t = \frac{s_t}{W_t}$$

### Worked numbers (Pulsar)
- Suppose $L = 1.0\text{ m}$ (roughly 1.5–2 robot body lengths):
  - When standing still ($v_t = 0\text{ m/s}$): $a_t = 1.0$, $1 - a_t = 0$ — **memory freezes completely!** Terrain properties (`grip`, `slope`, `sinkage`) measured before stopping are preserved indefinitely!
  - At slow walk ($v_t = 0.5\text{ m/s}$): $a_t = e^{-0.5 \times 0.02 / 1.0} = 0.99005$ (effective time constant $T_{\text{eff}} = L/v = 2.0\text{ s}$).
  - At fast run ($v_t = 3.0\text{ m/s}$): $a_t = e^{-3.0 \times 0.02 / 1.0} = 0.94176$ ($T_{\text{eff}} = 0.33\text{ s}$, adapting faster as the robot covers new terrain).

### Why it should work
- Terrain-coupled constants (`grip`, `slope`, `side_slope`, `rolling`, `sinkage`, `stickiness`) are functions of *space* (even if fixed per episode in sim, on the real robot or across terrain transitions they vary with distance, and standing still gives zero new wheel-rolling/slip evidence!).
- **Crucial hidden benefit:** If $v_t$ uses wheel rim speed $|\bar{\omega} r|$ or $\|\text{cmd}_{xy}\|$, when the robot stops moving ($v_t \approx 0$), $1 - a_t \approx 0$ prevents stationary bias/noise from overwriting moving estimates of `rolling`, `sinkage`, or `grip`.

### When it fails
1. **Chicken-and-egg blindness ($v_t$ is a target!):** True body speed $\sqrt{v_x^2 + v_y^2}$ is *hidden* (it is one of Stage 2's targets!). Using raw `cmd` fails when `cmd_delay > 0` or when stuck against a wall (`cmd` $>0$ while $v=0$); using wheel speed $\bar{\omega} r$ fails during 100% wheel spin on ice ($\omega r \gg 0$ while body is stationary, rapidly forgetting everything!).
2. **In-place turns & vertical events:** Pure yaw ($\omega_z \neq 0, v_{xy} = 0$) or `drop_recent` happens at $v_{xy} = 0$: distance fade freezes $1 - a_t = 0$ and ignores all evidence collected while turning in place or dropping! Fix: use generalized motion $v_{\text{eff}} = \sqrt{v_{\text{rim}}^2 + (R_{\text{eff}} |\omega_z|)^2 + \epsilon_{\text{floor}}}$ with a small floor $\epsilon_{\text{floor}} \approx 0.05\text{ m/s}$.
3. **World constants in sim:** In the 32k dataset, constants have $\text{ICC}=1$ (fixed for the whole 12 s episode), so spatial forgetting is strictly worse than non-forgetting (LegS / $\gamma=1$) unless terrain varies mid-episode on the real robot.

### Cost per 20 ms step
- Compute $v_{\text{eff}}$, one `exp`, $3 C$ ops for $s_t, W_t, s_t/W_t$: $\sim 200$ FLOPs ($< 1\,\mu\text{s}$).

### Concrete testable hypothesis
- **Prediction:** On the current fixed-per-episode dataset ($\text{ICC}=1$), distance-based fades ($L \in \{0.5, 2.0\}\text{ m}$ using $v_{\text{eff}}$) yield *no improvement* over $T=6.4\text{ s}$ EMA on `grip`/`rolling` overall, **except** on episodes containing idle/standing segments ($v \approx 0$ for $> 2\text{ s}$) where freezing updates preserves prior moving estimates.
- **Experiment:** Compare fixed EMA ($T=2.0\text{ s}$) vs distance fade ($L=1.0\text{ m}$, $v_{\text{eff}} = |\bar{\omega}_{\text{wheel}}| r + 0.05$) on `rolling` and `sinkage` NLL, specifically slicing episodes with $> 2\text{ s}$ near-zero command pauses.

---

## 7. Sufficient Statistics by Target Kind

A temporal average $\bar{x}_t$ is a sufficient statistic *only* for estimating the mean of $x$. Different target families require fundamentally different summary statistics before temporal integration:

| Target Family | Examples | Underlying Physics / Estimator | Required Sufficient Statistics (per tick $\to$ integrated) |
|---|---|---|---|
| **Fast State** ($\tau \sim 0.02\text{--}2\text{ s}$) | `vx`, `vy`, `vz`, `height`, `contact` x4, `slip` x4 | Kinematic fusion: $v_{\text{body}} \approx \omega_{\text{wheel}} r - v_{\text{slip}} - \omega \times p_{\text{foot}}$; contact from $\ddot{q}_{\text{knee}}$ shock + steady load | F1 raw ($0.2\text{ s}$), filtered $\dot{q}, \ddot{q}$, $\omega_{\text{wheel}} r$, leg height proxy from $q_{\text{hip,thigh,knee}}$, short EMAs ($T \in \{0.04, 0.1, 0.2\}\text{ s}$) |
| **Always-Active World Constants** ($\text{ICC}=1$) | `payload`, `payload_z`, `slope`, `side_slope`, `air_drag`, `rolling`, `sinkage` | Linear/bilinear regression over trajectory: $\tau \approx m_{\text{eff}} \ddot{q} + m_{\text{eff}} g \sin\theta + c_r v + c_d v^2$ | **Second-order cross-products & energy:** $\ddot{q}^2$, $\tau \ddot{q}$, $\tau^2$, $v_{\text{rim}}^2$, $v_{\text{rim}}^3$, $f_{\text{wheel}} v_{\text{rim}}$, $g_{\text{body}}$ (slow EMA + **HiPPO-LegS**) |
| **Event-Gated Constants** ($\text{ICC}=1$, sparse evidence) | `grip`, `motor`, `stickiness`, `bus_sag`, `battery_r` | Identifiable only during high force/slip/saturation/power: $\mu = \|F_t\|/F_n$ during slip; $V_{\text{drop}} = I R_{\text{batt}}$ | **Gated sums + order stats:** $\max_t(|F_t|/F_n)$, $\sum w_{\text{slip}} (|F_t|/F_n)$, $\sum w_{\text{slip}}$, $\sum P_t$, $\sum P_t^2$, $\max_t |\tau_{\text{cmd}}|$, saturation count $N_{\text{sat}}$ |
| **Delay & Timing Constants** | `cmd_delay_ms`, `obs_delay_ms`, `tick_s` | System ID time-lag cross-correlation (Ljung, 1999): peak lag between $u_{t-k}$ and $\Delta y_t$ | **Lagged cross-products:** $\text{EMA}_T(a_{t-k} \cdot \Delta \dot{q}_t)$ for $k \in \{0,1,2,3,4\}$ ($0\text{--}80\text{ ms}$) and $\text{EMA}_T(\text{cmd}_{t-k} \cdot a_t)$ |
| **Events** (yes/no) | `push_recent`, `drop_recent`, `saturated`, `fall_within_H` | Innovation residuals & energy bounds: unexpected $\Delta \omega_{\text{body}}$, $\Delta v_z$, $|\tau_{\text{cmd}}| > \tau_{\text{cap}}$, ZMP / tilt-rate stability margin | Fast Haar/high-pass $\Delta \text{gyro}$, $\Delta \dot{q}$, instantaneous saturation flag, tilt margin $|\theta| + \tau_c |\dot{\theta}|$, time-since-event $\phi_t$ |
| **Joint Effort** (16) | `use_j = |\tau_j| / \text{limit}_j$ | Instantaneous PD + speed-torque curve (modulated by `motor`, `bus_sag`) | $|\hat{\tau}_{\text{PD}, j}|$, $|\dot{q}_j|$, $|\hat{\tau}_{\text{PD}, j} \dot{q}_j|$, plus slow `motor`/`bus_sag` belief |

### Worked mathematical example: Online OLS Sufficient Statistics for `payload` & `grip`
For a linear regression $y_t = \theta z_t + \epsilon_t$ (e.g., $y_t = \tau_{\text{leg},t}$, $z_t = \ddot{q}_t + g_{\text{proj},t}$ for `payload`; or $y_t = |F_{\text{wheel},t}|$, $z_t = F_{n,t}$ gated by slip weight $w_t \in [0,1]$ for `grip`):
$$S_{zz,t} = \gamma S_{zz,t-1} + w_t z_t^2, \qquad S_{zy,t} = \gamma S_{zy,t-1} + w_t z_t y_t, \qquad W_t = \gamma W_{t-1} + w_t$$
(Use $\gamma = 1$ for $\text{ICC}=1$ constants, or $\gamma = 0.998$ for $\sim 10\text{ s}$ drift.)  
The exact sufficient summary is $(S_{zz,t}, S_{zy,t}, W_t)$ — or pre-normalized $(\hat{\theta}_t, \log(1 + S_{zz,t}))$ where $\hat{\theta}_t = \frac{S_{zy,t}}{S_{zz,t} + \lambda_0}$ ($\lambda_0 > 0$ ridge prior) and $S_{zz,t}$ directly measures **Fisher information / inverse posterior variance** $\sigma_{\theta,t}^2 \propto \frac{1}{\lambda_0 + S_{zz,t}}$.
- *Numbers for Pulsar:* Even $4$ legs $\times$ $3$ regression pairs = $12$ accumulators ($36$ floats total!). Update cost: $< 200$ FLOPs/tick ($< 1\,\mu\text{s}$).
- *Why it works:* A neural net reading $\sum \tau_t$ and $\sum \ddot{q}_t$ separately *cannot* compute $\sum \tau_t \ddot{q}_t / \sum \ddot{q}_t^2$ from those averages (since $\overline{\tau \ddot{q}} \neq \bar{\tau}\bar{\ddot{q}}$). Providing $(S_{zz}, S_{zy}, W)$ gives the network exact linear-Gaussian sufficient statistics.
- *When it fails:* If the assumed proxy $y_t, z_t$ has unmodeled nonlinearities (e.g., `obs_delay` shifts $y_t$ relative to $z_t$ by $2$ ticks, biasing $S_{zy}$ toward $0$!). Fix: align $a_{t-k}$ using a $1\text{--}2$ tick nominal lag or compute cross-products at $k \in \{0, 1, 2\}$.

### Concrete testable hypothesis
- **Prediction:** Adding $18$ online sufficient-statistic channels (weighted $S_{zz}, S_{zy}, W$ for `payload`, `grip`, `rolling`, and $k=0..3$ action-velocity lag cross-products for `obs_delay`) reduces held-out NLL on `payload`, `grip`, `rolling`, and `obs_delay_ms` by $> 15\%$ relative to raw+EMA-bank features alone, and improves $\sigma$ calibration ($|y-\mu|<\sigma$ gap from $68\%$ reduced).
- **Experiment:** Train Candidate A (TCN + slow EMA bank) with and without the $18$ sufficient-statistic channels; compare per-head NLL gain and calibration error on `payload`, `grip`, `rolling`, `obs_delay_ms`, `cmd_delay_ms`.

---

## 8. Physics Features (`sense.py` H4 Audit and Extensions)

### What it is
Deterministic kinematic and actuator-law quantities computed from the $60$-number frame so the $0.4\text{M}$-weight network does not waste capacity re-learning trigonometric/PD formulas (`physics_channels` H4 in `sense.py`, plus extensions).

### Maths & Audit of `sense.py` H4 (`N_PHYS = 14`)
1. **Knee PD torque (4 channels):**
   $$\hat{\tau}_{\text{knee}, i} = k_{p,\text{calf}} (s_{\text{calf}} a_{\text{knee},i} - q_{\text{knee},i}) - k_{d,\text{calf}} \dot{q}_{\text{knee},i} \quad (\text{N}\cdot\text{m})$$
   - *Units & values:* $k_p = 40\text{ N}\cdot\text{m/rad}$, $s_{\text{calf}} = 0.25\text{ rad}$, $k_d = 1.0\text{ N}\cdot\text{m}\cdot\text{s/rad}$, $\dot{q} = \text{frame}[25:41] / 0.05\text{ rad/s}$. Note: valid under the assumption that `q` in the frame is $q_{\text{abs}} - q_{\text{stand}}$ and the simulator's PD target is $q_{\text{stand}} + s_{\text{calf}} a$ (verify in `collect.py`).
   - *Gap:* Computes ONLY knee (4 joints) and wheel (4 joints). **Hip (4) and thigh (4) torques are omitted**, yet `targets.py` predicts `use_j` for all 16 joints, and thigh/hip torques carry critical `payload`, `side_slope`, and `slope` information!
2. **Wheel drive force (4 channels):**
   $$\tau_{w,i} = k_{d,\text{wheel}} (s_{\text{wheel}} \cdot a_{\text{wheel},i} - \omega_i), \qquad \tau_{\text{cap},i} = \begin{cases} \tau_{\text{stall}} \cdot \text{clip}\!\left(1 - \frac{|\omega_i|}{\omega_{\text{noload}}}, 0, 1\right) & \tau_{w,i}\omega_i > 0 \\ \tau_{\text{stall}} & \text{otherwise} \end{cases}, \qquad \hat{F}_{\text{wheel},i} = \frac{\text{clip}(\tau_{w,i}, -\tau_{\text{cap},i}, \tau_{\text{cap},i})}{r_{\text{wheel}}} \quad (\text{N})$$
   - *Values:* $k_{d,w} = 0.5$, $s_w = 5.0$, $\tau_{\text{stall}} = 14.0\text{ N}\cdot\text{m}$, $\omega_{\text{noload}} = 45.0\text{ rad/s}$, $r_{\text{wheel}} = 0.086\text{ m}$ (max wheel force $14/0.086 = 162.8\text{ N}$/wheel; no-load rim speed $45 \times 0.086 = 3.87\text{ m/s}$).
   - *Nuance:* Provide *both* unclamped $|\tau_{w,i}| / \tau_{\text{cap},i}$ (nominal effort ratio -> directly flags `saturated`!) and clamped $\hat{F}_{\text{wheel},i}$!
3. **Wheel rim speed (4 channels) & Rim-minus-body slip proxy (missing!):**
   $$v_{\text{rim}, i} = \omega_i \, r_{\text{wheel}} \quad (\text{m/s})$$
   - *Missing channel:* **Rim-speed spread & cmd slip proxy:**
     - Left-vs-right and front-vs-rear rim discrepancies $\Delta v_{\text{rim}, i} = v_{\text{rim}, i} - \text{median}_j(v_{\text{rim}, j})$ (robust outlier-resistant slip indicator when 1–2 wheels slip while others roll, zero-cost!).
     - Commanded vs rim slip proxy: $v_{\text{rim}, i} - (\text{cmd}_{v_x} \pm \frac{W_{\text{track}}}{2}\text{cmd}_{\omega_z})$ (body speed is hidden, so intra-wheel differential $\Delta v_{\text{rim},i}$ and $\text{median}_j(v_{\text{rim},j}) - \text{cmd}_{v_x}$ are observable!).
     - Also note: **body velocity from kinematics** requires integrating/differentiating leg pose $(\dot{q}_{\text{hip}}, \dot{q}_{\text{thigh}}, \dot{q}_{\text{knee}})$ + $\omega_{\text{wheel}} r_{\text{wheel}}$ when legs swing!
4. **Pitch & Roll (2 channels):**
   - Current `sense.py`: `pitch = -arcsin(clip(g_x, -1, 1))`, `roll = arcsin(clip(g_y, -1, 1))`.
   - *Flaws:* (a) Ignores $g_z$ — fails near $\pm 90^\circ$ or inverted states near a fall ($|\theta| \to 90^\circ$ causes `arcsin` gradient $\to \infty$ or $0$ when clipped), whereas `atan2(-g_x, -g_z)` and `atan2(g_y, -g_z)` (check exact gravity sign convention in `collect.py`: if world down is $[0,0,-1]$, use `-g_z`; if $[0,0,+1]$, use `+g_z`) are smooth and scale-invariant to noisy $|g| \neq 1$. (b) Sign convention should be double-checked once against sim truth `slope` / `side_slope`.
5. **Missing Motor Power & Joint Acceleration (critical additions):**
   - *Nominal electrical/mechanical power per leg/total:* $P_{\text{tot},t} = \sum_{j=1}^{16} \hat{\tau}_j \dot{q}_j$ ($\text{W}$) and $\sum_j |\hat{\tau}_j| \propto I_{\text{bus}}$ ($\text{A}$ proxy): essential for `bus_sag` and `battery_r` ($V_{\text{sag}} = I R_{\text{batt}}$).
   - *Joint acceleration:* $\ddot{q}_t \approx (\dot{q}_t - \dot{q}_{t-1})/\Delta t$ (or 3-tap smoothed derivative $(\dot{q}_t - \dot{q}_{t-2})/(2\Delta t)$ to halve noise amplification). Needed for `payload` and `contact` impact spikes.

### Why it should work
- Removes the burden of learning bilinear products ($\tau \dot{q}$, `clip` saturation curves, $\text{atan2}$) in a tiny $0.4\text{M}$-weight network.

### When it fails
- **Driver mismatch:** `PHYS` hardcodes E13 constants (`kp_calf=40`, etc.). If held-out drivers or real-robot hardware use different $k_p, k_d$, or `motor` scale $< 1$, nominal $\hat{\tau}$ diverges from true $\tau$. (Actually beneficial for estimating `motor` if raw `q, qdot, last_action` remain in the input!)
- **Obs-delay misalignment:** $\hat{\tau}_{\text{knee}, t}$ mixes `last_action_t` (sent at $t-1$) with `q_t, qdot_t` (delayed by `obs_delay` $0\text{--}40\text{ ms}$). Providing $\hat{\tau}$ at $k=0$ AND with 1-tick delayed action $a_{t-1}$ avoids phase-error torque spikes.

### Cost per 20 ms step
- Expanding H4 from $14$ to $\sim 32$ channels (all 16 torques, 4 rim speeds, 4 rim-median diffs, 4 effort ratios, pitch/roll `atan2`, total power, current proxy): $\sim 300$ FLOPs/tick ($< 1\,\mu\text{s}$).

### Concrete testable hypothesis
- **Prediction:** Extending `physics_channels` from $14$ to $32$ channels (adding hip/thigh torques, effort ratios $|\hat{\tau}_j|/\tau_{\text{cap},j}$, wheel rim-median differences $\Delta v_{\text{rim},i}$, and total power $P_{\text{tot}}$) improves `use_j` ($16$ joints) $R^2$, `saturated` AUC, `bus_sag`/`battery_r` NLL, and `grip`/`slip` detection.
- **Experiment:** Compare `physics=False`, `physics=H4(14)`, and `physics=H4+(32)` across Candidates A and B on all $53$ targets.

---

## 9. Per-Channel Normalisation and Robust Scaling

### What it is
Mapping heterogeneous raw and engineered channels ($\text{rad}$, $\text{rad/s}$, $\text{N}\cdot\text{m}$, $\text{W}$, binary flags) to $O(1)$ dimensionless quantities using statistics frozen from the **training split only**, avoiding outlier dominance.

### Maths
1. **Standard z-score** (sensitive to outliers): $\tilde{x}_c = \frac{x_c - \mu_c}{\max(\sigma_c, \epsilon)}$.
2. **Robust median / IQR or MAD scaling** (Huber, 1964, *Ann. Math. Stat.*):
   $$\tilde{x}_c = \frac{x_c - q_{0.50, c}}{\max\!\left(0.7413 \cdot (q_{0.75, c} - q_{0.25, c}), \; \epsilon\right)}$$
   where $0.7413 = 1 / (2 \Phi^{-1}(0.75))$ matches normal $\sigma$, followed by smooth tail compression (or soft clip):
   $$\check{x}_c = \alpha \tanh\!\left(\frac{\tilde{x}_c}{\alpha}\right) \quad (\text{e.g. } \alpha = 10)$$
3. **Log1p compression for heavy-tailed non-negative powers/squared statistics** ($P_{\text{tot}}$, $S_{zz}$, counts $N_E$):
   $$\tilde{u} = \text{sign}(u) \log(1 + |u| / s_u)$$
4. **Warning against RevIN / per-window InstanceNorm (Kim et al., 2022, *ICLR*):** Subtracting the per-window mean $\bar{x}_{\text{win}}$ erases DC gravity tilt (`slope`, `side_slope`), steady joint sag (`payload`), and DC effort offsets (`motor`/`rolling`). **Never** normalize across time per-episode for Stage 2.

### Worked numbers (Pulsar)
- In raw `frame_channels`, `gyro` is $\times 0.25$ ($\sim [-1, 1]$), `qdot` is $\times 0.05$ ($\sim [-2, 2]$), `tau_knee` is $\sim [-40, 40]$, and power $P_{\text{tot}}$ spikes to $10^3\text{ W}$ during drops/falls! Without scaling, $P_{\text{tot}}$ dominates first-layer gradients by $10^3\times$ over `gravity` ($\sim [-1, 1]$).
- Using training median/IQR (computed on pre-fall data, or all training frames) + $\alpha=10\,\tanh(\cdot/10)$ preserves linearity in $[-3\sigma, +3\sigma]$ ($< 3\%$ distortion) while bounding extreme fall-impact / drop spikes to $[-10, +10]$.
- Special case for `q`, `gyro`, `gravity`, `cmd`: for zero-centered symmetric quantities, check whether centering by $\mu_c$ shifts true zero (e.g., `gravity_z` has $\mu \approx -0.98$, shifting it to $0$ is fine for NN weights, *provided* zero-fill padding is applied **after** normalisation so `0` means training mean, not raw `0`!).

### Why it should work
- Equalizes gradient magnitudes across $60\text{--}100$ heterogeneous channels, prevents fall transients from blowing up EMA/TCN activations, and makes `fill_zeros` align with the empirical mean.

### When it fails
- Clipping at $\alpha = 5$ is too tight for legitimate extreme events (`drop_recent`, severe saturation, steep slope $> 30^\circ$): keep $\alpha \ge 10$ or use $\text{asinh}(\tilde{x}_c / 2)$ which grows logarithmically without saturating completely.
- Computing $\mu_c, \sigma_c$ on raw frames *including* post-fall tumbling skews scales for normal driving; compute scaling stats on pre-fall training frames (with `q01..q99` sanity check).

### Cost per 20 ms step
- One multiply-add (plus optional `tanh`/`asinh`) per channel: $2 C \approx 180$ FLOPs ($< 0.5\,\mu\text{s}$).

### Concrete testable hypothesis
- **Prediction:** Robust scaling (`median/IQR` + $\text{asinh}$ or $\alpha=10\tanh$ on heavy-tailed physics/power channels) accelerates convergence and improves `payload`, `slope`, and `drop_recent` NLL compared to raw unscaled `frame_channels` or unclipped z-scores when `physics=True`.
- **Experiment:** Train Candidate A (`physics=True`) with (i) raw unscaled, (ii) z-score, (iii) median/IQR + `asinh` on power/squared stats; compare validation loss curves and extreme-event NLL.

---

## 10. Handling Delays, Frame Drops, Jitter, and Gear Play

### What it is
Real-robot data includes `cmd_delay` ($0\text{--}60\text{ ms} = 0\text{--}3\text{ ticks}$), `obs_delay` ($0\text{--}40\text{ ms} = 0\text{--}2\text{ ticks}$), loop-rate jitter (`tick_s`), frame drops (stale repeated sensor frame), rounding, bias, and gear play (backlash deadzone).

### Maths
Let $m_{\text{drop}, t} \in \{0, 1\}$ indicate a suspected sensor frame drop:
$$m_{\text{drop}, t} = \mathbb{I}\!\left(\|x_{\text{sens}, t} - x_{\text{sens}, t-1}\|_\infty < \epsilon_{\text{dup}}\right)$$
where $x_{\text{sens}}$ is the sensor slice (`gyro`, `gravity`, `q`, `qdot` — excluding `cmd` and `last_action`!) and $\epsilon_{\text{dup}} \approx 10^{-7}$ (chosen below real sensor noise/rounding floor, verified on data!).
- **GRU-D style drop-aware gating** (Che et al., 2018, *Sci. Rep.*):
  - Track ticks since last fresh sensor frame $\delta_{\text{obs}, t}$: reset to $0$ when $m_{\text{drop}, t}=0$, else $\delta_{\text{obs}, t-1} + \Delta t$.
  - **Crucial fix for finite-difference derivatives:** On a dropped frame ($m_{\text{drop}, t}=1$), naive $\dot{q}_t - \dot{q}_{t-1} = 0$, corrupting $\ddot{q}$ and event detectors! Instead compute:
    $$\ddot{q}_t = \frac{\dot{q}_t - \dot{q}_{\text{prev\_fresh}}}{\Delta t_{\text{fresh}}}, \qquad \Delta t_{\text{fresh}} = (\text{ticks since prev fresh}) \cdot \Delta t$$
    and gate EMA/sufficient-statistic updates by $(1 - m_{\text{drop}, t})$ (or pass $m_{\text{drop},t}$ and $\delta_{\text{obs},t}$ explicitly!).
- **Backlash / Gear Play:** Deadzone of width $\pm \delta_{\text{play}}$ on $q_{\text{cmd}} - q$ where $\tau_{\text{actual}} \approx 0$ during velocity reversals; add $\text{sign}(\dot{q}_j)$ and $|\dot{q}_j|$ alongside PD torque so the network can learn deadzone hysteresis.
- **Loop-rate jitter (`tick_s`):** If actual tick interval $\Delta t_t$ is not provided in the 60-number frame (fixed evaluator!), instantaneous $\Delta t$ variability behaves as multiplicative velocity/derivative noise; high-frequency noise is suppressed by 3-tap derivative smoothing and $f_c \approx 4\text{ Hz}$ low-pass filtering, while persistent `tick_s` drift is identifiable from the ratio of integrated `gyro`/`qdot` vs position change $\Delta q$! Explicitly adding $\hat{\Delta t}_{\text{est}, j} = \frac{q_{j,t} - q_{j,t-1}}{0.5(\dot{q}_{j,t} + \dot{q}_{j,t-1}) + \epsilon}$ (gated when $|\dot{q}| > 0.5\text{ rad/s}$) directly exposes `tick_s`!

### Worked numbers (Pulsar)
- Sensor vector `x_sens` has $3 + 3 + 16 + 16 = 38$ numbers. With Gaussian noise + rounding, genuine consecutive frames differ in `gyro`/`qdot`, whereas a dropped frame produces exact equality $\|x_{\text{sens}, t} - x_{\text{sens}, t-1}\|_\infty = 0$ (unless sensor quantisation is so coarse that static standing rounds to 0 — check $\epsilon_{\text{dup}}$ against `collect.py` rounding step!).
- At $40\text{ ms}$ `obs_delay` + $60\text{ ms}$ `cmd_delay`, total loop delay is up to $5\text{ ticks}$ ($100\text{ ms}$). Notice that **$38.5\%$ of episodes fall driven by delays**: a $100\text{ ms}$ delay is $\approx 40\%$ of a $4\text{ Hz}$ gait period ($144^\circ$ phase lag!), which requires F1/TCN receptive field $\ge 6\text{--}10$ ticks ($0.12\text{--}0.20\text{ s}$) to align action and observation!

### Why it should work
- Prevents dropped frames from masquerading as zero acceleration ($\ddot{q}=0$) or zero gyro jerk, and directly hands `tick_s` and `obs_delay` signals to the estimator instead of hiding them behind fixed-$\Delta t$ assumptions.

### When it fails
- If sensor rounding quantisation step is coarse enough that standing still produces consecutive identical 38-D sensor frames even without a drop, `m_drop` triggers falsely at rest. Mitigation: feed $m_{\text{drop}}$ as a soft/informational channel rather than hard-halting all updates when $\|\dot{q}\| \approx 0$.

### Cost per 20 ms step
- $38$-D `max(abs(diff))` + $\delta_{\text{obs}}$ + 1-line $\hat{\Delta t}$ proxy: $< 150$ FLOPs ($< 0.5\,\mu\text{s}$).

### Concrete testable hypothesis
- **Prediction:** Adding $m_{\text{drop}, t}$, $\delta_{\text{obs}, t}$, and motion-gated $\hat{\Delta t}_{\text{est}}$ (mean across moving joints) improves `tick_s` $R^2$ by $> 0.20$ and reduces `vx`/`use_j` spikes on frames immediately following a frame drop.
- **Experiment:** Evaluate `tick_s`, `obs_delay_ms`, `vx`, and `use_j` NLL on held-out episodes stratified by frame-drop rate and `tick_s` offset, with vs without drop/tick features.

---

## 11. Episode Start-Up: Fill, Mask, and Count

### What it is
Initializing the causal input buffer at $t=1$ ($n=1$) when no past frames $t \le 0$ exist (`raw_fill`, `use_mask`, `use_count` in `sense.py`).

### Maths & Comparison of Fill Modes
Suppose normalised input channels are $\tilde{x}_t \in \mathbb{R}^C$ (zero mean, unit scale in training). At tick $n \ge 1$, a buffer of depth $D$ contains $D - n$ synthetic rows (for $n < D$) and $n$ real rows, paired with binary mask $m_i = \mathbb{I}(\text{age}_i < n) \in \{0, 1\}$ and normalized count $c_n = \min(n, D)/D \in (0, 1]$.

1. **`fill_copies` ($x_{-k} = x_1$):**
   - *Behaviour:* Pretends the robot has been frozen in state $x_1$ for $1.0\text{ s}$.
   - *Flaw:* If $x_1$ starts mid-motion or with nonzero `qdot_1`/`gyro_1`, copying $x_1$ implies $1\text{ s}$ of constant velocity/turn rate ($a=0$) — physically false! Also, `episode_started(policy_history)` relies on detecting exact copies; if the real robot doesn't pad with copies (or has sensor noise), `episode_started()` fails silently!
2. **`fill_random` ($x_{-k} \sim \mathcal{N}(\mu, \sigma^2)$ — current `sense.py` default):**
   - *Flaws:*
     1. **Unnecessary variance injection:** Normalised `fill_random` puts $\mathcal{N}(0,1)$ random numbers into $49$ of $50$ buffer slots at $n=1$! A linear layer $W_{\text{F1,F2}} x + w_{\text{mask}} m$ *cannot* multiply $m \odot x$ in one layer: the random noise passes straight into hidden units with variance $(1 - n/D)\sum W^2$, forcing the first hidden layer to learn high-bias ReLU deadzones driven by `mask` just to kill noise the developer injected!
     2. **Non-determinism:** Calling `raw_fill` at test time produces stochastic Stage 2 outputs at $t < 1\text{ s}$ unless RNG is seeded per episode.
     3. **Default trap:** In `LayeredHistory.__init__`, `use_mask=False` is the default! Calling `LayeredHistory()` with defaults feeds pure Gaussian hallucination without a mask.
3. **`fill_zeros` *after* normalisation ($\tilde{x}_{-k} = 0$) + `use_mask=True` + `use_count=True`:**
   - *Behaviour:* Masked slots contribute **exact zero** ($W_i \cdot 0 = 0$) to every linear projection! The mask bit $m_i \in \{0,1\}$ then cleanly acts as a learnable per-row bias offset when a frame transitions from missing ($0$) to observed ($1$).
   - *Why it is strictly superior:* Deterministic, zero variance injection, exact $0$ linear contribution when missing, and matches standard transformer/TCN causal zero-padding. (For `LayeredHistory` operating on *un-normalised* `frame_channels`, `fill_zeros` should fill with $\mu_{\text{train}}$ — i.e., zeros in normalised space!)

### Episode Reset Detection on the Robot (`episode_started`)
- *Flaw in `sense.py:episode_started`:* Checking `all(|h - h[-1]| < 1e-6)` over `policy_history` works *only* inside the organisers' specific `eval_policy_dhav1w.py` harness (which pads history with copies at reset). On a real Pi-class robot or a different evaluator, if reset doesn't copy-pad, `episode_started` never fires; conversely, if a sensor freezes for `H` frames, it triggers a false reset! On the robot, reset should be triggered explicitly by the control state machine / rollout boundary whenever available, keeping `episode_started` strictly as an evaluator-harness fallback.

### Worked numbers (Pulsar)
- In the 32k dataset, median fall time is $4.0\text{ s}$ ($200$ ticks), and $19\text{--}25\%$ of off-nominal constant episodes have $< 4\text{ s}$ before fall. Every $0.2\text{--}1.0\text{ s}$ wasted fighting startup noise is $5\text{--}25\%$ of the available data on critical episodes!
- Remember also the **sequence-path bug** noted in Round 1c ("sequence path drops the mask"): for Candidates A (TCN), B (GRU), C (LRU), if they use causal zero-padding internally, passing `count` / $\log(n)$ or $1/n$ (plus Option C's $\sqrt{(1-a^n)/(1+a^n)}$) at every tick lets the sequence model know exact elapsed episode age $t$.

### Cost per 20 ms step
- Normalised zero-fill + mask + count: $< 50$ FLOPs ($< 0.1\,\mu\text{s}$), deterministic.

### Concrete testable hypothesis
- **Prediction:** Switching `raw_fill` from `fill_random` to normalised zero-fill (`fill_mean` in raw space = `0` after normalisation) paired with `use_mask=True` and `use_count=True` reduces NLL and variance of predictions across seeds during $t \in [0, 1.0]\text{ s}$ on H1 MLP and Candidate D (token transformer).
- **Experiment:** Evaluate identical H1 MLP and Candidate D models trained with `fill_random + mask` vs `fill_copies + mask` vs `fill_norm_zero + mask + count` on held-out episodes at $t \in [0, 0.2], [0.2, 1.0], [1.0, 4.0]\text{ s}$.

---

## 12. Whether to Feed `cmd` and `last_action`

### What it is
Deciding whether to include `cmd` (`[0:3]` $v_x, v_y, \omega_z$ + `[57:60]` height, pitch, roll commands, $6$ dims) and `last_action` (`[41:57]`, $16$ dims) in Stage 2 inputs (`use_cmd` flag in `sense.py`).

### Analysis (System Identification Theory vs Policy Coupling Risk)
From closed-loop system identification (Ljung, 1999, *System Identification*):
1. **`last_action` (16 dims) — MUST FEED:**
   - Without `last_action`, Stage 2 sees only the plant *output* ($q, \dot{q}, \text{gyro}$), never the plant *input* $u_t$!
   - Consequence: `use_j` (joint effort from PD law), `saturated`, `motor`, `bus_sag`, `payload`, `obs_delay_ms`, and `grip` become partially or wholly **unidentifiable** (you cannot tell a heavy payload from a small motor command, or motor saturation from low command!).
   - Also, `last_action` is policy-agnostic as an actuator input (the PD law maps `last_action` $\to$ torque identically regardless of which policy produced it).
2. **`cmd` + `pose_cmd` (6 dims) — NUANCED (Split Recommendation):**
   - *Why `cmd` helps:*
     - `cmd_delay_ms` is **literally unidentifiable without `cmd`** (it is the lag between `cmd` and robot/policy response)!
     - For `fall_within_H`, aggressive `cmd` relative to current speed/tilt predicts imminent destabilization.
   - *Why `cmd` hurts (shortcut / OOD driver risk):*
     - Stage 2 is evaluated on **held-out driver policies** (8 drivers across 4 gait families). If a driver policy exhibits driver-specific mapping $\text{cmd} \mapsto \text{gait}$ or tracking bias (e.g., Driver 3 always walks $15\%$ slower than `cmd_vx`), Stage 2 can overfit `cmd` $\to v_x$ on training drivers and fail catastrophically on a held-out driver or on S4 (whose learned policy may map `cmd` differently from the 8 data-collection drivers!).
   - *Clean engineering solution:*
     - **Keep `last_action` everywhere.**
     - **Test `use_cmd=False` vs `use_cmd=True` on the held-out driver split** (the prompt explicitly lists `held-out driver` in MEASURES!), and consider **aux-branch / gated `cmd`**: feed `cmd` only to `cmd_delay_ms` / `fall_within_H` (or apply strong dropout $p=0.5$ to the $6$ `cmd` channels during training so the estimator cannot rely on `cmd` as a shortcut for `vx`/`vy`/`height`, while retaining `cmd` cross-correlation for `cmd_delay_ms`).

### Cost per 20 ms step
- Keeping `cmd` (6 dims) adds $6 \times 128 = 768$ weights ($0.2\%$ of budget) in a stream model; zero compute overhead.

### Concrete testable hypothesis
- **Prediction:** On **in-distribution drivers**, `use_cmd=True` slightly improves `vx`/`vy` NLL (via command feedforward) and is *essential* for `cmd_delay_ms`; however, on **held-out driver** evaluation, `use_cmd=True` without `cmd` dropout degrades `vx`/`vy`/`height` NLL relative to `use_cmd=False` (or `cmd` with $p=0.5$ channel dropout).
- **Experiment:** Train Candidate A/B under (i) `use_cmd=False`, (ii) `use_cmd=True`, (iii) `use_cmd=True` with $p=0.5$ random zeroing of the $6$ `cmd` channels during training; evaluate `vx`, `vy`, `height`, `cmd_delay_ms`, `fall_within_H` on BOTH random held-out episodes AND leave-one-driver-out splits.

---

## 13. Audit of Current Design (`sense.py`, `fades.py`) and the $T^*$ Theory

### 13.1 Audit of `sense.py`
1. **Default `use_mask=False` + `fill=raw_fill` (`N(mean, std)`):** Unsafe default; injects random noise without a mask if caller omits `use_mask=True`, and injects high-variance noise even when masked. Fix: default `use_mask=True`, `use_count=True`, and replace `raw_fill` noise with training-mean fill (= `0` after normalisation).
2. **Unfiltered decimation in F2 (`older[::5]`):** Nyquists at $5\text{ Hz}$ with $2\text{--}4\text{ Hz}$ gait + $5\text{--}25\text{ Hz}$ impacts -> guaranteed aliasing. Add 5-tap causal low-pass pre-filter before decimation.
3. **EMA over raw channels (`self.avg`):** Averages zero-mean oscillations (`qdot`, `gyro`, `last_action`) instead of sufficient statistics (Section 7), and exposes Option C `avg` without its $n$-dependent variance factor $\sqrt{(1-a^n)/(1+a^n)}$.
4. **Incomplete H4 `physics_channels`:** Missing hip/thigh torques ($8$ of $16$ joints), rim-median slip differentials, motor power $P_{\text{tot}}$, and effort ratios; `arcsin(clip(g, -1, 1))` loses $g_z$ near falls compared to `atan2`.
5. **Streaming allocation (`np.vstack([self.buf[1:], x])`):** Allocates and copies the entire $(50, C)$ buffer every tick; replace with a preallocated ring buffer index `idx = (idx + 1) % depth`.
6. **Heuristic `episode_started()`:** Hardcoded to the evaluator's copy-padding quirk; unsafe on real robot unless explicit reset signal exists.

### 13.2 Evaluation of the $T^*$ Theory and `fades.py`

**Derivation of $T^*$:**
Suppose at each tick an instantaneous unbiased estimator produces $\hat{z}_t = z_t + \epsilon_t$ with white noise $\text{Var}(\epsilon_t) = \sigma^2$, while truth $z_t$ drifts at RMS slope $r = \sqrt{\mathbb{E}[\dot{z}^2]}$ ($\text{units}/\text{s}$). Filtering $\hat{z}_t$ with an EMA of time constant $T$ ($\Delta t \ll T$) gives steady-state noise variance $\approx \frac{\sigma^2 \Delta t}{2T}$ and tracking lag bias $\approx r T$, yielding total MSE:
$$\text{MSE}(T) \approx \frac{\sigma^2 \Delta t}{2 T} + r^2 T^2 \implies \frac{d\,\text{MSE}}{dT} = -\frac{\sigma^2 \Delta t}{2 T^2} + 2 r^2 T = 0 \implies T^* = \left(\frac{\sigma^2 \Delta t}{4 r^2}\right)^{1/3} \quad (\text{s})$$

**Five concrete ways `fades.py` and the $T^*$ theory break on Pulsar:**
1. **Linear single-frame ridge $\sigma_k$ overestimates optimal $\sigma_k$ for nonlinear/multi-frame targets:** For `payload`, `grip`, or `obs_delay`, a linear regression on one frame $X_t$ gets $R^2 \approx 0$, so `fades.py` sets $\sigma_k \approx \text{std}(y_k)$. Furthermore, if `cfg.seen == "seen"` (delayed by $0\text{--}40\text{ ms}$) is regressed on un-delayed $Y_t$, phase lag inflates $\sigma_k$ for fast targets.
2. **White-noise error independence is violated at 50 Hz:** Gait residuals are correlated over $\tau_{\text{corr}} \approx 0.1\text{--}0.4\text{ s}$ ($\sim 5\text{--}20$ ticks). Effective noise variance under EMA is $\approx \sigma^2 \frac{2\tau_{\text{corr}} + \Delta t}{2T}$, shifting true $T^*$ upward by $(2\tau_{\text{corr}}/\Delta t)^{1/3} \approx 2.1\text{--}3.4\times$!
3. **Jump / binary targets (`contact`, `slip_flag`, `push_recent`, `saturated`) violate smooth drift $r$:** For a binary process switching at rate $\lambda$ ($\text{s}^{-1}$), finite-difference `r = sqrt(mean((diff(y)/dt)^2))` $= \sqrt{\lambda / \Delta t}$, which depends artificially on $\Delta t$! Substituting into $T^*$ gives $T^* \propto \Delta t^{2/3} \to 0$ as $\Delta t \to 0$ — the formula ceases to be a physical timescale.
4. **Constants with sparse events ($r = 0 \implies T^* = T_{\max}$):** Setting $T^* = 10\text{ s}$ assumes constant evidence SNR on every tick. For `grip` (visible only during slip) or `motor` (visible only during saturation), a $T=10\text{ s}$ unweighted EMA still decays/dilutes early events and is strictly dominated by **gated cumulative sums / HiPPO-LegS / hold-max**.
5. **`t_eff_from_bank` readout flaw in `fades.py`:**
   - Computes *one global* scalar `T_eff` from `abs(first_layer_weight)` across the entire network instead of per-target sensitivity (cannot validate per-guess $T^*_k$!).
   - With highly correlated bank channels ($\rho = 0.943$), weights cancel (`+W_5 - W_6`) to form fast high-pass filters that have huge `|W|` on slow fades ($T=3.2, 6.4\text{ s}$) while functioning at fast timescales — making `sum(|W_i| * T_i) / sum(|W_i|)` severely biased upward!
   - Also minor data bug in `fades.py`: `X, Y` are randomly subsampled to `max_n=100k`, whereas `D` (length $\sum (T_e - 1)$) is not subsampled, evaluating $\sigma$ and $r$ on mismatched sample sets.

### Concrete testable hypothesis for the $T^*$ theory
- **Prediction:** Measured per-target effective timescales obtained via **Jacobian / permutation sensitivity** $S_{k,m} = \|\partial \mu_k / \partial x_{\text{fade } m}\|_2$ (normalized across $m$) will *not* match `fades.py`'s `tstar()` for binary events (`contact`, `slip_flag`) or sparse-event constants (`grip`), and `t_eff_from_bank` via `|W|` will systematically overestimate true Jacobian $T_{\text{eff}, k}$ on fast heads due to weight cancellation across correlated bank scales.
- **Experiment:** On a trained Candidate A model with `FADE_BANK_S`, compute per-target Jacobian sensitivity $T_{\text{jac}, k} = \sum_m S_{k,m} T_m / \sum_m S_{k,m}$ vs `fades.py` $T^*_k$ (fixing `D` subsampling and checking linear vs nonlinear $\sigma_k$).

---

## 14. Ranked Shortlist (Implement First $\to$ Last)

| Rank | Design Change | Target Impact | Param / Compute Delta per 20 ms | Key Risk |
|---:|---|---|---|---|
| **1** | **Online sufficient-statistic + event/order-stat channels ($\sim 25\text{--}30$ dims):** slip-gated $\hat{\mu}$ & $S_{zz}$, hold-max traction & effort, `payload` $(\tau\ddot{q}, \ddot{q}^2)$, lag cross-prod $a_{t-k}\Delta\dot{q}_t$, $N_{\text{slip}}, N_{\text{sat}}, \phi_{\text{event}}$ | Directly unlocks world constants (`grip`, `payload`, `motor`, `obs_delay`) and event calibration | $+30$ dims ($\sim 3.8\text{k}$ weights in stream model), $< 500$ FLOPs ($< 2\,\mu\text{s}$) | Proxy misalignment under large delays (mitigate by $k=0..2$ lag terms & soft gates) |
| **2** | **Expanded H4+ physics channels ($\sim 32$ dims) + robust scaling (`median/IQR` + `asinh` on power/squared stats)** | `use_j` (all 16), `bus_sag`, `battery_r`, `saturated`, `slope`/`side_slope` (via `atan2`), training stability | $+18$ dims over H4, $< 400$ FLOPs ($< 1\,\mu\text{s}$) | Hardcoded E13 constants diverge if driver configs change (keep raw `q, qdot, last_action` too) |
| **3** | **HiPPO-LegS ($N=4$) on sufficient-statistic / constant-bearing channels + Option C variance-inflation feature $\sqrt{\frac{1-a^n}{1+a^n}}$ (or `log(n)`)** | Retains early-episode evidence across full $12\text{ s}$ without dilution; fixes early-tick NLL overconfidence | $+4 \times 20 = 80$ dims, $\sim 400$ FLOPs ($< 2\,\mu\text{s}$) | LegS ignores late changes after $t > 6\text{ s}$ if constant were non-stationary (fine for $\text{ICC}=1$) |
| **4** | **Deterministic normalised zero-fill + `use_mask=True` + `use_count=True` + drop-aware $\ddot{q}_t$ & $m_{\text{drop},t}, \delta_{\text{obs},t}, \hat{\Delta t}_{\text{est}}$** | Fixes $t < 1\text{ s}$ variance/calibration, fixes `tick_s` & frame-drop spikes | $+4$ dims, $< 200$ FLOPs ($< 0.5\,\mu\text{s}$) | False drop detection if sensor quantisation is coarse at rest (keep $m_{\text{drop}}$ informational) |
| **5** | **Causal 5-tap low-pass pre-filter before F2 decimation (for H1/D) / Drop F1+F2 for A/B/C stream models** | Eliminates $5\text{--}25\text{ Hz}$ gait/impact aliasing in F2; reclaims up to $80\%$ of $0.4\text{M}$ budget in TCN/GRU/LRU | Saves $\sim 250\text{k}$ weights in stream models; $300$ FLOPs for F2 filter | Minor loss of raw peak amplitude in F2 (mitigated because F1 keeps raw $0\text{--}0.2\text{ s}$) |
| **6** | **Input-gated learned decay in latent/statistic channels & `cmd` channel dropout ($p=0.5$)** | Automatic event gating without manual thresholds; prevents held-out driver overfitting on `cmd` | $\sim 5\text{k}$ weights, $\sim 5\text{k}$ FLOPs ($< 5\,\mu\text{s}$) | Harder optimization if truncated BPTT $< 100$ ticks |

---

## 15. Open Questions Requiring Data/Code Verification

1. **Exact `q` & `gravity` sign conventions in `collect.py`:** Does `q_obs = q - q_stand` with PD target `q_stand + scale * a` (making `scale * a - q_obs` exact for all 16 joints), and is world "down" $[0, 0, -1]$ or $[0, 0, +1]$ for `atan2` pitch/roll?
2. **Exact actuator constants across the 8 driver policies:** Do all 8 drivers share identical `PHYS` gains/limits (hip/thigh $k_p, k_d, \text{scale}, \tau_{\text{limit}}$), or must `frame_channels` read driver-specific constants (which cannot be assumed unknown at test time unless fixed by "official actuator config")?
3. **Quantisation floor & frame-drop signature in `seen` data:** What is the exact minimum $\|\Delta x_{\text{sens}}\|_\infty$ during genuine motionless frames (given rounding and sensor noise) vs dropped frames, so $\epsilon_{\text{dup}}$ has zero false positives?
4. **Evaluator reset behaviour on the physical Pi robot:** Will the Pi deployment loop provide an explicit `reset()` signal to Stage 2, or must `sense.py` infer resets solely from `policy_history`?
5. **Latency benchmark on target Pi CPU:** What is the actual single-thread wall-clock time (in $\text{ms}$) of the chosen Stage 2 Torch/ONNX/NumPy forward pass + ring-buffered `sense.py` on the physical robot alongside S3/S4/S5?
6. **Target weighting for `use_cmd`:** How sensitive is `cmd_delay_ms` to `cmd` dropout ($p=0.5$) vs keeping `cmd` dedicated solely to delay/fall heads while excluding it from `vx`/`vy`?

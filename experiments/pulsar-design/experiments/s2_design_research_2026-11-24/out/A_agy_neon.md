# Stage 2 Estimator: Memory and Sequence Architectures (Pulsar)

**System specification:** Blind 16-joint wheeled quadruped (4 legs $\times$ hip/thigh/calf/wheel), sampling rate $f_s = 50\text{ Hz}$ ($\Delta t = 0.02\text{ s}$), episode duration $T_{\text{ep}} = 12.0\text{ s}$ ($T = 600$ steps; pre-fall median $200$ steps), input frame $x_t \in \mathbb{R}^{C}$ with $C = 60$, target outputs: 42 Gaussian $(\mu_k, \log\sigma_k)$ + 11 Bernoulli logits ($95$ scalar head outputs), parameter budget $W \approx 4.0 \times 10^5$ FP32 weights ($1.60\text{ MB}$), target runtime on Pi-class ARM CPU.

---

## 1. Two-Regime Memory Physics: Fast States vs. World Constants

The estimator approximates the causal Bayesian posterior $p(z_t \mid x_{1:t})$ at every step $t \in \{1,\dots,T\}$. The targets $z_t$ split into two mathematically incompatible filtering regimes:

1. **Fast dynamic states** ($v_x, v_y, v_z, h$, contacts, slip, joint effort): autocorrelation time $\tau_{\text{fast}} \in [0.02, 2.0]\text{ s}$ ($1\text{--}100$ steps), intra-class correlation $\text{ICC} \in [0.05, 0.65]$. These evolve via noisy continuous dynamics $z_t = f(z_{t-1}, u_t) + w_t$. Optimal filtering requires **active forgetting** so stale velocity/contact states do not lag new kinematics.
   - For a scalar signal drifting at RMS rate $r$ ($\text{units}\cdot\text{s}^{-1}$) observed with white noise $\sigma$ ($\text{units}$) at step $\Delta t$ ($\text{s}$), a fixed exponential moving average (EMA) with time constant $\tau$ ($\text{s}$) incurs steady-state MSE $\approx r^2 \tau^2 + \frac{\sigma^2 \Delta t}{2\tau}$. Setting $\frac{d\,\text{MSE}}{d\tau} = 0$ yields the optimal decay constant:
     $$\tau^* = \left(\frac{\sigma^2 \Delta t}{4 r^2}\right)^{1/3} \quad [\text{s}]$$
     where $r$ is signal drift rate $[\text{unit}/\text{s}]$, $\sigma$ is per-frame noise std $[\text{unit}]$, and $\Delta t = 0.02\text{ s}$.

2. **World constants** (`grip`, `payload`, `payload_z`, `slope`, `side_slope`, `motor`, `rolling`, `sinkage`, `stickiness`, `air_drag`, `resistance`, `cmd_delay_ms`, `obs_delay_ms`, `tick_s`, `bus_sag`, `battery_r`): fixed per episode ($r = 0$, $\text{ICC} = 1$).
   - Taking $r \to 0$ gives $\tau^* \to \infty$: **any fixed forgetting rate is strictly suboptimal**.
   - Worse, several constants have **sparse, event-triggered observability**:
     - `grip` ($\mu_f$): unobservable while $|F_{\text{tangential}}| < \mu_f F_{\text{normal}}$; equality holds only during slip bursts ($\Delta t_{\text{ev}} \approx 0.1\text{--}0.5\text{ s}$).
     - `motor`: unobservable until `saturated = 1` (`use_j` $\to 1$).
     - `stickiness`: observable only at contact break.
     - `cmd_delay_ms` ($0\text{--}60\text{ ms} = 0\text{--}3$ ticks) and `obs_delay_ms` ($0\text{--}40\text{ ms} = 0\text{--}2$ ticks): observable only during sharp command/action transients by correlating `last_action[t-k]` with `joint_speed[t]` or `gyro[t]`, then constant thereafter.

### Quantitative failure of linear raw-channel EMAs on event-triggered constants
Suppose a slip event lasts $\Delta t_{\text{ev}} = 0.20\text{ s}$ ($10$ steps) at $t = 1.0\text{ s}$ and must be recalled at $t = 11.0\text{ s}$ ($\Delta t_{\text{wait}} = 10.0\text{ s} = 500$ steps). Consider a linear EMA $s_t = a s_{t-1} + (1 - a)\phi(x_t)$ with $a = e^{-\Delta t / \tau}$:

| Memory mechanism | Effective $\tau$ | Write gain in $0.2\text{ s}$ ($1 - a^{10}$) | Retention after $10\text{ s}$ ($a^{500}$) | Net residual signal | Attenuation |
|---|---:|---:|---:|---:|---:|
| Fixed EMA $\tau = 1.0\text{ s}$ | $1.0\text{ s}$ | $18.1\%$ | $4.54 \times 10^{-5}$ | $8.2 \times 10^{-6}$ | $-102\text{ dB}$ |
| Fixed EMA $\tau = 5.0\text{ s}$ (`nets.py` max) | $5.0\text{ s}$ | $3.92\%$ | $13.5\%$ | $0.53\%$ ($0.60\%$ bias-corr.) | $-44\text{ dB}$ |
| Gated latch ($a_{\text{ev}}=0.80,\; a_{\text{idle}}=0.9999$) | $0.09\text{ s} / 200\text{ s}$ | $89.3\%$ | $95.1\%$ | $84.9\%$ | $-1.4\text{ dB}$ |
| Precision accumulator ($a = 1$, $\tau_t > 0$ only on event) | $\infty$ | $100\%$ of event precision | $100\%$ | $100\%$ | $0.0\text{ dB}$ |

Two distinct failures compound in raw-channel EMAs (used by Candidates A and D):
1. **Linear-averaging cancellation**: constants are nonlinear functions of local cross-channel correlations (e.g., $\mu_f \propto \frac{|\tau/r - I\dot{\omega}|}{F_n}$ during slip; delay $\propto \arg\max_k \text{corr}(\Delta u_{t-k}, \Delta \dot{q}_t)$). Averaging raw $x_t$ *before* extracting the nonlinear local statistic cancels zero-mean gait oscillations and destroys high-frequency lag signatures.
2. **Write–retention trade-off**: any LTI filter with a single constant $a$ cannot simultaneously achieve fast writing ($1 - a^{10} \approx 1$) and long retention ($a^{500} \approx 1$).

**Four architectural requirements for world-constant memory:**
1. **Local nonlinear feature extraction** over $0.06\text{--}0.50\text{ s}$ ($3\text{--}25$ ticks) *before* slow aggregation (to detect slip kinematics, saturation, and $0\text{--}3$-tick delays).
2. **Input-selective (event-gated) writing** so non-informative ticks write weight $\approx 0$ while event ticks write weight $O(1)$.
3. **Near-unit retention** ($a_t \to 1$ during non-events) to hold evidence across $600$ steps with Jacobian $\partial h_{t+500}/\partial h_t \approx 1$.
4. **Uncertainty / evidence-count tracking** so predicted $\sigma_t$ stays at the prior $\sigma_0$ before the first event and collapses after evidence arrives.

---

## 2. Pi-Class CPU Compute & Latency Model

To compare per-step costs consistently, we model single-tick ($B=1, T=1$) FP32 inference on Pi-class ARM hardware:
- **Pi 4 (Cortex-A72, 1.5 GHz, 1 MB L2, ~4–8 GB/s effective DRAM/L2 stream, ~1.5 GFLOP/s realistic batch=1 GEMV)**.
- **Pi 5 (Cortex-A76, 2.4 GHz, 512 KB L2/core + 2 MB L3, ~12–17 GB/s, ~4–6 GFLOP/s realistic)**.
- **Memory-bandwidth roof**: for dense batch=1 GEMV, each FP32 weight (4 B) performs 1 MAC (2 FLOPs), giving arithmetic intensity $0.5\text{ FLOP/byte}$. Streaming $W = 4\times 10^5$ weights ($1.60\text{ MB}$) takes $\approx 0.40\text{ ms}$ on Pi 4 (at $4\text{ GB/s}$) and $\approx 0.13\text{ ms}$ on Pi 5.
- **Operator dispatch overhead**: $\sim 15\text{--}40\;\mu\text{s}$ per op in C++/ONNX Runtime/XNNPACK; $\sim 40\text{--}100\;\mu\text{s}$ in eager Python PyTorch.
- **20 ms control-loop budget**: S4 actor ($\sim 1\text{M}$ weights, $\sim 2\text{--}4\text{ ms}$) + I/O/CAN ($\sim 2\text{ ms}$) + S3/S5 + OS jitter leaves **$\le 2.5\text{ ms}$ target for S2** (hard ceiling $\sim 5\text{ ms}$, since loop-rate jitter and obs/cmd delay directly cause falls in Pulsar).

Notation used below: $1\text{ MAC} = 2\text{ FLOPs}$. Parameter counts include biases; heads add $\approx 12.3\text{k}$ ($n_{\text{trunk}}=128$) to $24.4\text{k}$ ($n_{\text{trunk}}=256$) weights.

---

## 3. Architecture Analysis

### 3.1 MLP on Stacked / Layered History (Baseline H1)
- **What it is:** Feedforward network mapping a fixed concatenation of recent frames (and optionally multi-rate subsampled frames + running averages, as in H1: 10 raw frames + 8 every-5th frames + 2 EMAs at $\tau \in \{1, 3\}\text{ s}$) to outputs. Standard blocks use smooth activations — ELU (Clevert et al., 2016, ICLR), GELU (Hendrycks & Gimpel, 2016, arXiv), or SiLU (Elfwing et al., 2018, *Neural Networks*) — with LayerNorm (Ba et al., 2016, arXiv; Pre-LN per Xiong et al., 2020, ICML) and residual skips (He et al., 2016, CVPR).
- **Maths:** Let $u_t = \text{concat}\big(x_{t-l_1}, \dots, x_{t-l_K}, \bar{x}_t^{(1)}, \dots, \bar{x}_t^{(M)}\big) \in \mathbb{R}^{D_{\text{in}}}$ where $l_k \in \mathbb{Z}_{\ge 0}$ are fixed frame lags [steps] and $\bar{x}_t^{(m)} \in \mathbb{R}^C$ are raw EMAs. Layer $\ell \in \{1,\dots,L\}$ computes:
  $$h^{(\ell)}_t = h^{(\ell-1)}_t + W_2^{(\ell)}\,\phi\!\left(W_1^{(\ell)}\,\text{LN}\!\left(h^{(\ell-1)}_t\right) + b_1^{(\ell)}\right) + b_2^{(\ell)}, \qquad h^{(0)}_t = W_{\text{in}} u_t + b_{\text{in}}$$
  where $h^{(\ell)}_t \in \mathbb{R}^d$ is hidden activation [dimensionless], $W_1^{(\ell)}, W_2^{(\ell)} \in \mathbb{R}^{d\times d}$, $b_1^{(\ell)}, b_2^{(\ell)} \in \mathbb{R}^d$, $\text{LN}$ is LayerNorm, and $\phi \in \{\text{ELU}, \text{GELU}, \text{SiLU}\}$. (Smooth $\phi$ avoids dead-neuron variance collapse on normalized sensor channels; ELU preserves negative mean near zero, SiLU/GELU provide mild input-dependent gating $x\,\sigma(x)$.)
- **Memory mechanism:**
  - *Stored:* Raw input buffer of $K$ delayed frames ($60K$ floats) + $M$ raw EMAs ($60M$ floats). No learned internal state.
  - *Horizon:* Exact lag horizon $l_{\max}\Delta t$ ($\approx 0.90\text{--}1.0\text{ s}$ for H1's 10 raw + 8 $\times$ 5 thinned); EMA tail $\tau \le 3\text{ s}$.
  - *Forgetting:* Hard cliff (frame dropped completely at lag $l_{\max}+1$); exponential decay on raw EMAs.
  - *Gradients:* Zero temporal gradient flow through recurrence ($\frac{\partial h_t}{\partial h_{t-1}} = 0$); training treats every tick $t$ as an i.i.d. regression row.
- **Why it should work for Pulsar:** Fast states ($v_x, v_y, v_z, h$, contact, slip) have $\tau \le 1\text{ s}$ and are strongly observable inside the $1\text{ s}$ stack; explains H1 achieving $v_x\; R^2 = 0.81$ even with 1,309 worlds. Zero train–deploy state mismatch.
- **When it fails:** Cannot remember events older than $l_{\max}\Delta t \approx 1\text{ s}$. Linear raw EMAs dilute short events by $>40\text{ dB}$ (Section 1). Cannot align variable lags cleanly without dedicating separate input weights to every lag position (poor translation equivariance over $0\text{--}60\text{ ms}$ delay jitter).
- **Cost per 20 ms step ($\sim 0.40\text{M}$ params, e.g., $D_{\text{in}}=1200 \to 256 \to 256 \to 128$):**
  - MACs: $\approx 400\text{k}$ ($0.80\text{ MFLOPs}$).
  - State RAM: ring buffer of $50$ raw frames ($3{,}000$ floats $= 12\text{ kB}$) + EMAs ($0.5\text{ kB}$).
  - Latency: $\sim 0.5\text{--}1.2\text{ ms}$ (C++/ORT Pi 4), $\sim 0.2\text{--}0.4\text{ ms}$ (Pi 5).
- **Testable hypothesis:** *Prediction:* Even trained on the full 29k-world dataset with proper dropout, mask, and per-head early stopping, H1's NLL gain on `grip` and `motor` at $t > t_{\text{ev}} + 2\text{ s}$ will decay back toward $0$ (train-mean prior), whereas `payload` and `slope` (continuously observable) will improve substantially. *Experiment:* Plot held-out NLL gain vs. elapsed time since first slip/saturation $(t - t_{\text{ev}}) \in [0, 10]\text{ s}$ for H1 vs. stateful models.

---

### 3.2 1D CNN / Dilated Causal TCN (Candidate A)
- **What it is:** Stack of 1D causal convolutions with exponentially increasing dilation factors $d_\ell = 2^{\ell-1}$ and residual connections (WaveNet, van den Oord et al., 2016, arXiv; TCN, Bai, Kolter & Koltun, 2018, arXiv).
- **Maths:** For block $\ell \in \{1,\dots,L\}$ with kernel size $k$, dilation $d_\ell \in \mathbb{Z}_+$ [steps], weights $W^{(\ell)}_j \in \mathbb{R}^{d\times d}$ for $j \in \{0,\dots,k-1\}$:
  $$y^{(\ell)}_t = \sum_{j=0}^{k-1} W^{(\ell)}_j h^{(\ell-1)}_{t - j d_\ell} + b^{(\ell)}, \qquad h^{(\ell)}_t = \text{LN}\!\left(h^{(\ell-1)}_t + \phi\!\left(y^{(\ell)}_t\right)\right)$$
  (Bai et al. 2018 use two convs + WeightNorm + dropout per block; `nets.py` Candidate A uses one conv + Post-LN + GELU.) The exact receptive field in steps is:
  $$R = 1 + (k - 1)\sum_{\ell=1}^{L} d_\ell \quad [\text{steps}], \qquad T_{\text{RF}} = R\,\Delta t \quad [\text{s}]$$
  For Candidate A ($k=3$, $d_\ell \in \{1,2,4,8\}$): $R = 1 + 2(15) = 31$ steps $\implies T_{\text{RF}} = 0.62\text{ s}$. Covering a full $12\text{ s}$ ($600$-step) episode with $k=3$ requires $L = \lceil \log_2(1 + 599/2)\rceil = 9$ dilated layers ($R = 1 + 2(511) = 1023$ steps).
- **Memory mechanism:**
  - *Stored:* Per-layer activation ring buffers of length $(k-1)d_\ell$ frames; total buffer $\sum_\ell (k-1)d_\ell \cdot d$ floats.
  - *Horizon:* Strictly bounded by $T_{\text{RF}}$.
  - *Forgetting:* Exact finite impulse response (FIR) cutoff: any event older than $R$ steps has mathematically **zero** effect.
  - *Gradients:* Direct $O(L)$-depth convolutional path to all steps within $[t - R + 1, t]$ — zero vanishing gradient inside $R$, zero gradient outside $R$.
- **Why it should work for Pulsar:** Time-shift equivariance across short lags matches `cmd_delay_ms` ($0\text{--}3$ ticks), `obs_delay_ms` ($0\text{--}2$ ticks), finite-difference accelerations, and gait-phase derivatives. Fast parallel training over $T=600$.
- **When it fails:** Cannot hold a $t=1\text{ s}$ slip event to $t=11\text{ s}$ unless $L \ge 9$. Under a $0.4\text{M}$ budget, $L=9$ layers of `Conv(d,d,k=3)` forces $d \approx \sqrt{350\text{k}/(9 \times 3)} \approx 114$, and sparse dilation gaps cause "gridding" where an isolated $0.1\text{ s}$ event at lag $300$ only hits a tiny subset of receptive paths; worse, ring buffer memory grows to $1022 \times 114 \approx 116\text{k}$ floats ($465\text{ kB}$). Candidate A tries to patch this with `slow_fades(x)`, inheriting the raw-EMA failure from Section 1.
- **Cost per 20 ms step (Candidate A, $W = 403\text{k}$):**
  - MACs (with ring buffers + recursive EMA): $\approx 402\text{k}$ ($0.80\text{ MFLOPs}$).
  - State RAM: $4{,}680$ floats ($18.7\text{ kB}$). (Naive non-buffered forward on growing $t$: up to $480\text{ MFLOPs}$ — unusable.)
  - Latency: $\sim 0.6\text{--}1.5\text{ ms}$ (C++/ORT Pi 4), $\sim 0.25\text{--}0.5\text{ ms}$ (Pi 5).
- **Testable hypothesis:** *Prediction:* Moving `slow_fades` in Candidate A from raw `x` to the *output of the TCN* (`slow_fades(h)` — nonlinear features!) will measurably improve NLL gain on `grip`, `motor`, and `cmd_delay_ms` at $t \in [1, 5]\text{ s}$, yet NLL gain will still decay for $t - t_{\text{ev}} > 5\text{ s}$ because EMA decay is fixed. *Experiment:* Ablate `slow_fades(x)` vs. `slow_fades(h)` in Candidate A, measuring NLL gain binned by $t - t_{\text{ev}} \in \{0.5, 2, 5, 10\}\text{ s}$.

---

### 3.3 Recurrent Neural Networks: LSTM, GRU, Multi-Timescale GRU, Chrono Init (Candidate B)
- **What it is:** Nonlinear state-space recurrences with learned multiplicative gates controlling memory retention and writing: LSTM (Hochreiter & Schmidhuber, 1997, *Neural Computation*; forget gate Gers et al., 2000, *Neural Computation*), GRU (Cho et al., 2014, EMNLP), multi-timescale / hierarchical RNNs (Clockwork RNN, Koutník et al., 2014, ICML; HM-RNN, Chung et al., 2017, ICLR), and Chrono Initialization (Tallec & Ollivier, 2018, ICLR).
- **Maths:**
  - **LSTM** (hidden $h_t \in \mathbb{R}^d$, cell $c_t \in \mathbb{R}^d$, input $u_t \in \mathbb{R}^{d_{\text{in}}}$):
    $$f_t = \sigma(W_f u_t + U_f h_{t-1} + b_f), \quad i_t = \sigma(W_i u_t + U_i h_{t-1} + b_i), \quad o_t = \sigma(W_o u_t + U_o h_{t-1} + b_o)$$
    $$\tilde{c}_t = \tanh(W_c u_t + U_c h_{t-1} + b_c), \qquad c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \qquad h_t = o_t \odot \tanh(c_t)$$
    Crucial property: **decoupled forget ($f_t$) and write ($i_t$) gates** allow $f_t \approx 1$ (zero decay) while independently setting $i_t \approx 0$ (idle) or $i_t \approx 1$ (event write).
  - **GRU** (PyTorch convention used in `nets.py`, $h_t \in \mathbb{R}^d$):
    $$r_t = \sigma(W_r u_t + U_r h_{t-1} + b_r), \qquad z_t = \sigma(W_z u_t + U_z h_{t-1} + b_z)$$
    $$n_t = \tanh\!\big(W_n u_t + b_n + r_t \odot (U_n h_{t-1} + b_{hn})\big), \qquad h_t = z_t \odot h_{t-1} + (1 - z_t) \odot n_t$$
    Crucial property: **coupled keep/write gate** ($z_t$ vs. $1 - z_t$) preserves bounded state ($h_t \in [-1, 1]^d$) automatically, with $25\%$ fewer parameters than LSTM, but couples slow retention to weak writing.
  - **Chrono Initialization (Tallec & Ollivier, 2018, ICLR):** To place characteristic time constants $\tau_j = \frac{\Delta t}{1 - z_{0,j}}$ across $[T_{\min}, T_{\max}]$ steps, sample $T_j \sim \mathcal{U}(T_{\min}, T_{\max})$ (original paper) or $\text{LogUniform}(T_{\min}, T_{\max})$ (better for Pulsar's 3-decade span $0.04\text{--}12\text{ s}$: $2\text{--}600$ steps) and set:
    $$b_{z,j} = \ln(T_j - 1) \implies z_{0,j} = \sigma(b_{z,j}) = 1 - \frac{1}{T_j}$$
    For LSTM: $b_{f,j} = \ln(T_j - 1)$, $b_{i,j} = -b_{f,j}$ (or $b_{i,j} = 0$ if wanting strong event writes from step 1, with small $W_c$ to avoid drift).
  - **Multi-Timescale GRU (MTGRU):** Splits state into fast $h^f_t \in \mathbb{R}^{d_f}$ ($\tau_0 \sim 0.04\text{--}0.5\text{ s}$) and slow $h^s_t \in \mathbb{R}^{d_s}$ ($\tau_0 \sim 1\text{--}20\text{ s}$). Optionally adds **slow-to-fast top-down conditioning** $h^f_t = \text{GRU}_f([u_t, h^s_{t-1}], h^f_{t-1})$ so estimated constants (`grip`, `payload`, `obs_delay_ms`) directly refine fast velocity/slip dynamics.
- **Memory mechanism:**
  - *Stored:* Compact dense hidden vector $h_t$ (and $c_t$ for LSTM) encoding nonlinear summaries of arbitrary past events.
  - *Horizon:* Unbounded in principle ($z_t \to 1$ or $f_t \to 1$ latches indefinitely).
  - *Forgetting:* Input- and state-dependent multiplicative gating ($z_t$ or $f_t$).
  - *Gradients:* Through BPTT, $\frac{\partial c_t}{\partial c_{t-k}} = \prod_{s=t-k+1}^{t} \left(\text{diag}(f_s) + \frac{\partial(\cdot)}{\partial c_{s-1}}\right)$. Along the diagonal highway, gradient retention over $\Delta t_{\text{wait}} = 10\text{ s}$ ($500$ steps) is $f^{500}$:
    - At $\tau = 2.0\text{ s}$ ($f = 0.99$, Candidate B init): $0.99^{500} = 6.57 \times 10^{-3}$ ($152\times$ attenuation).
    - At $\tau = 12.0\text{ s}$ ($f = 0.99833$): $0.99833^{500} = 0.434$ ($2.3\times$ attenuation).
    - At $\tau = 20.0\text{ s}$ ($f = 0.999$): $0.999^{500} = 0.606$ ($1.65\times$ attenuation).
- **Why it should work for Pulsar:** Can detect a $0.1\text{ s}$ slip in `fast`, drop $z^s_t$ (or raise $i^s_t$) briefly to write inferred friction into `slow`, then hold $z^s_t \approx 0.9999$ for the remaining $11\text{ s}$. Stateful $O(1)$ per-step inference, tiny RAM ($\sim 3\text{ kB}$), proven in real quadruped deployments (Miki et al., 2022; Lee et al., 2024).
- **When it fails:**
  1. **Coupled-gate write starvation (GRU):** If $z_0 = 0.998$, $(1-z_0) = 0.002$ shrinks input gradients $\partial h_t / \partial n_t$ by $500\times$, slowing convergence on rare off-nominal events (only $10\text{--}23\%$ of episodes). LSTM decouples $f_t$ and $i_t$, avoiding this when $b_i$ is not pushed heavily negative.
  2. **Hidden-state interference:** All 16 constants share one dense $U_h h_{t-1}$ matrix; updating `motor` during saturation can perturb `grip` stored in the same subspace unless the network learns near-orthogonal blocks.
  3. **Slow sequential GPU training:** $U_h h_{t-1}$ prevents parallel prefix scan across $T=600$, though PyTorch's fused cuDNN GRU/LSTM kernel on $T=600, d=152$ is still very fast on GPU ($\sim 1\text{--}2\text{ ms}$ per batch).
- **Cost per 20 ms step (Candidate B `MTGRU`, $W = 401\text{k}$; or equivalent `MTLSTM` with $d_f = d_s = 132$, $W \approx 400\text{k}$):**
  - MACs: $\approx 400\text{k}$ ($0.80\text{ MFLOPs}$).
  - State RAM: $688$ floats ($2.75\text{ kB}$) for MTGRU; $\sim 900$ floats ($3.6\text{ kB}$) for MTLSTM.
  - Latency: $\sim 0.6\text{--}1.4\text{ ms}$ (C++/ORT Pi 4), $\sim 0.2\text{--}0.5\text{ ms}$ (Pi 5).
- **Testable hypothesis:** *Prediction:* Replacing Candidate B's uniform $\tau_0 = 2.0\text{ s}$ init with log-uniform Chrono init $\tau_0 \in [0.5, 25]\text{ s}$ (and testing an `MTLSTM` variant with $b_f = \ln(T_j - 1), b_i = -1.0$ plus slow-to-fast feedback $h^s_{t-1} \to \text{fast}$) will increase held-out NLL gain on `grip` and `motor` at $t > t_{\text{ev}} + 4\text{ s}$ by $\ge 15\%$ and improve `vx`/`slip` R² via slow-to-fast conditioning. *Experiment:* Controlled 3-way ablation on the 29k dataset: `MTGRU(flat 2s)` vs. `MTGRU(log-chrono 0.5-25s + feedback)` vs. `MTLSTM(log-chrono + feedback)`.

---

### 3.4 Linear Recurrences and State-Space Models (SSMs)

All models in this family make the state transition **linear in $h_{t-1}$**, enabling $O(\log T)$ parallel prefix scans (Blelloch, 1990) during training and $O(1)$ per-step recurrence at deploy. They split sharply into **Linear Time-Invariant (LTI)** vs. **Input-Selective (Time-Varying)** recurrences.

#### A. LTI SSMs: S4/S4D, S5, and Complex LRU
- **What they are:**
  - **S4** (Gu, Goel & Ré, 2022, ICLR) / **S4D** (Gu et al., 2022, NeurIPS): Continuous-time SISO diagonal complex SSMs initialized via HiPPO polynomial projections (Gu et al., 2020, NeurIPS).
  - **S5** (Smith, Warrington & Linderman, 2023, ICLR): MIMO diagonalized complex SSM computed via parallel scan instead of FFT convolution.
  - **LRU** (Orvieto et al., 2023, ICML): Discrete-time complex diagonal linear recurrence with exponential parameterization and variance-preserving normalization.
- **Maths (Complex LRU / S5 discrete form):** With complex state $h_t \in \mathbb{C}^N$, input $u_t \in \mathbb{R}^d$, output $y_t \in \mathbb{R}^d$:
  $$h_t = \Lambda h_{t-1} + \Gamma \odot (B u_t), \qquad y_t = \text{Re}(C h_t) + D u_t$$
  where $\Lambda = \text{diag}(\lambda_1,\dots,\lambda_N) \in \mathbb{C}^{N\times N}$ is parameterized in log-polar form $\lambda_n = \exp\!\big(-e^{\nu_n} + i e^{\theta_n}\big)$ ($\nu_n, \theta_n \in \mathbb{R}$), guaranteeing $|\lambda_n| < 1$ [dimensionless per step], $\Gamma_n = \sqrt{1 - |\lambda_n|^2}$ preserves unit variance for white input, $B \in \mathbb{C}^{N\times d}$, $C \in \mathbb{C}^{d\times N}$, $D \in \mathbb{R}^{d\times d}$. (For S4D/S5, continuous poles $A_c \in \mathbb{C}^N$ [$\text{s}^{-1}$] are discretized via zero-order hold $\Lambda = \exp(A_c \Delta t)$.)
- **Memory mechanism:**
  - *Stored:* Bank of $N$ damped complex exponentials (oscillatory + exponential filters) over input stream $u_t$.
  - *Horizon:* Determined by slowest pole $\tau_{\max} = \Delta t / (-\ln|\lambda|_{\max})$, easily initialized to $20\text{ s}$.
  - *Forgetting:* **Fixed, input-independent** exponential decay $|\lambda_n|^k$.
  - *Gradients:* Exact diagonal flow $\frac{\partial h_t}{\partial h_{t-k}} = \Lambda^k$; smooth, non-exploding across $600$ steps when $|\lambda_n| \in [0.99, 0.999]$.
- **Why it should work for Pulsar:** Complex poles naturally represent damped oscillations (gait harmonics at $1\text{--}4\text{ Hz}$, body pitch/roll resonances) and multi-scale linear integrals. Exact discretization $\exp(A_c \Delta t)$ even allows adapting to measured `tick_s` jitter if $\Delta t_t$ is known!
- **When it fails:** **Fundamental LTI limitation** (identified in Gu & Dao, 2024): because $\Lambda$ and $B$ do not depend on $u_t$, LTI SSMs cannot selectively write during a brief slip event and freeze afterward. A slow pole ($|\lambda|=0.999$, $\tau=20\text{ s}$) has $\Gamma = \sqrt{1 - 0.999^2} = 0.045$, so non-event frames continuously overwrite and dilute the slip signature unless an upstream nonlinear layer outputs exact zero on all non-event frames (hard under sensor noise and $77\text{--}98\%$ nominal skew).
- **Cost per 20 ms step (3-block S5/LRU, $d=128, N=128$, $W \approx 400\text{k}$):**
  - MACs: $\approx 400\text{k}$ ($0.80\text{ MFLOPs}$; complex diagonal update is $4N$ real ops per block).
  - State RAM: $3 \times 2N = 768$ floats ($3.1\text{ kB}$).
  - Latency: $\sim 0.6\text{--}1.5\text{ ms}$ (C++/ORT Pi 4), $\sim 0.25\text{--}0.5\text{ ms}$ (Pi 5).
- **Testable hypothesis:** *Prediction:* An LTI complex LRU will match or beat gated recurrences on periodic/continuously observable states (`vx`, `payload`, `slope`, `tick_s`), but will lose by a clear margin on event-triggered constants (`grip`, `motor`) when $t_{\text{ev}} < 3\text{ s}$ and evaluated at $t > 8\text{ s}$. *Experiment:* Compare complex LTI LRU vs. gated RG-LRU at matched $400\text{k}$ weights, stratified by continuously observable vs. event-triggered constants.

#### B. Input-Selective Linear Recurrences: Mamba / Mamba-2, RG-LRU (Griffin / Candidate C), minGRU
- **What they are:**
  - **Mamba / S6** (Gu & Dao, 2024, COLM / 2023 arXiv): Diagonal real SSM where discretization step $\Delta_t$, input map $B_t$, and output map $C_t$ are linear projections of $u_t$.
  - **Mamba-2 / SSD** (Dao & Gu, 2024, ICML): Multi-head structured state-space duality with scalar-times-identity transition $A_t = a_t I$ per head, permitting tensor-core chunked matmuls.
  - **RG-LRU / Griffin** (De et al., 2024, arXiv): Real-Gated Linear Recurrent Unit combining an input-dependent decay gate $r_t$ and input gate $i_t$ with a short depthwise causal conv (basis of Candidate C in `nets.py`).
  - **minGRU / minLSTM** (Feng et al., 2024, arXiv — exact conference venue uncertain, possibly ICLR 2025): Removes $h_{t-1}$ from the gate equations of GRU/LSTM, turning them into parallel-scannable input-selective linear recurrences.
- **Maths:**
  - **Mamba (S6)** (channel $j \in \{1,\dots,d\}$, state dim $N$, $h_{t,j} \in \mathbb{R}^N$):
    $$\Delta_{t,j} = \text{softplus}(W_\Delta u_t + b_\Delta)_j\; [\text{s}], \qquad B_t = W_B u_t \in \mathbb{R}^N, \qquad C_t = W_C u_t \in \mathbb{R}^N$$
    $$\bar{A}_{t,j} = \exp(\Delta_{t,j} A_j) \in (0,1)^N, \qquad h_{t,j} = \bar{A}_{t,j} \odot h_{t-1,j} + (\Delta_{t,j} B_t)\,u_{t,j}, \qquad y_{t,j} = C_t^\top h_{t,j} + D_j u_{t,j}$$
    where $A_j \in \mathbb{R}_{<0}^N$ [$\text{s}^{-1}$] is a learned negative decay vector. Notice: when $\Delta_{t,j} \to 0$, $\bar{A}_{t,j} \to 1$ and $\Delta_{t,j} B_t \to 0$ (**exact ignore/freeze**); when $\Delta_{t,j}$ is large, $\bar{A}_{t,j} \to 0$ and the state resets to new evidence (**exact event write**).
    *(Mamba-2 replaces vector $\bar{A}_{t,j}$ with scalar $a_t^{(m)} \in (0,1)$ per head $m$, expanding head state matrix $H_t^{(m)} \in \mathbb{R}^{N \times d_h}$ via outer product $H_t^{(m)} = a_t^{(m)} H_{t-1}^{(m)} + B_t^{(m)} (u_t^{(m)})^\top$.)*
  - **RG-LRU (Griffin / Candidate C)** ($h_t, u_t \in \mathbb{R}^d$):
    $$r_t = \sigma(W_a u_t + b_a), \qquad i_t = \sigma(W_i u_t + b_i), \qquad a_t = \lambda^{c\,r_t} \in (0,1)^d$$
    $$h_t = a_t \odot h_{t-1} + \sqrt{1 - a_t^2} \odot (i_t \odot u_t)$$
    where $\lambda = \sigma(\Lambda) \in (0,1)^d$ is the learned base decay and $c = 8$ is a scalar sharpness multiplier [dimensionless].
  - **minGRU** ($h_t, u_t \in \mathbb{R}^d$):
    $$z_t = \sigma(W_z u_t + b_z), \qquad \tilde{h}_t = W_h u_t + b_h, \qquad h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$
    (with $1-z_t$ as keep gate, $z_t$ as write gate; no $\tanh$ saturation, no $h_{t-1}$ inside $z_t$).
- **Memory mechanism:**
  - *Stored:* Per-channel scalar state $h_{t,j}$ (RG-LRU, minGRU: $d$ floats/block) or expanded rank-$N$ state $h_{t,j} \in \mathbb{R}^N$ (Mamba: $dN$ floats/block; e.g., $d=128, N=16 \implies 2{,}048$ floats/block).
  - *Horizon:* Dynamically modulated from $0.02\text{ s}$ to $\infty$ per step, per channel.
  - *Forgetting:* Input-selective ($\Delta_t$ in Mamba, $r_t$ in RG-LRU, $z_t$ in minGRU). Crucially, **Mamba and RG-LRU have a separate input gate/projection** ($B_t$ or $i_t$), allowing a channel to hold ($a_t \approx 1$) with zero input leak ($i_t \approx 0$).
  - *Gradients:* Exact diagonal Jacobian $\frac{\partial h_t}{\partial h_{t-k}} = \prod_{s=t-k+1}^{t} \text{diag}(a_s)$. During non-events ($a_s \approx 1$), gradients reach $10\text{ s}$ back virtually unattenuated.
- **Why it should work for Pulsar:** Directly matches Pulsar's two-regime physics: fast channels track kinematics ($\Delta_t$ large), while slow channels ignore non-event ticks ($\Delta_t \to 0$ or $r_t \to 0, i_t \to 0$) and latch world constants during slip/saturation/delay-edge events. Diagonal structure prevents cross-constant interference inside the recurrence (mixing happens cleanly in the FFN). Parallelizable in training via associative prefix scan.
- **When it fails:**
  1. **No state-dependent gating ($h_{t-1} \not\to a_t, i_t$):** Unlike LSTM/GRU, Mamba/RG-LRU/minGRU cannot decide whether to overwrite *based on whether it already observed a high-confidence event earlier* (Wait: multi-layer stacking partially remedies this because Layer 2's $u_t$ contains Layer 1's state $h^{(1)}_t$!).
  2. **Initialization trap in `nets.py` Candidate C (see Section 4):** Coupling write gain to $\sqrt{1 - a_t^2}$ when $a_t$ cannot drop below $0.998$ prevents rapid event writes! **Mamba and minGRU do NOT suffer this trap** when $\Delta_t$ (or $z_t$) can swing from $10^{-4}$ to $1.0$ dynamically.
  3. **Real-only eigenvalues:** Cannot oscillate per single channel (unlike complex S4/LRU), though 3 stacked blocks + depthwise conv easily synthesize oscillatory derivatives.
  4. **Mamba-2 overhead at small $d$:** Mamba-2's SSD speedup targets large GPU LLMs ($d \ge 1024, N \ge 64$); at Pulsar's $d \approx 128, N=16$, standard Mamba (S6) or RG-LRU has lower overhead and simpler C++ deployment.
- **Cost per 20 ms step (3 blocks, $W \approx 400\text{k}$):**
  - **RG-LRU (Candidate C, $d=150, ff=224$):** $\approx 403\text{k}$ MACs ($0.81\text{ MFLOPs}$), state $1{,}800$ floats ($7.2\text{ kB}$). Pi 4 C++/ORT: $\sim 0.7\text{--}1.6\text{ ms}$; Pi 5: $\sim 0.25\text{--}0.6\text{ ms}$.
  - **Mamba (S6, 3 blocks, $d=112$, expand $E=1.5 \implies d_{\text{in}}=168$, $N=16$):** $\approx 395\text{k}$ MACs + $3 \times 3 \times 168 \times 16 \approx 24\text{k}$ SSM ops $\implies \approx 420\text{k}$ MACs ($0.84\text{ MFLOPs}$); state $3 \times (3\times 168 + 168\times 16) = 9{,}576$ floats ($38.3\text{ kB}$). Pi 4 C++/ORT: $\sim 0.9\text{--}2.0\text{ ms}$; Pi 5: $\sim 0.3\text{--}0.7\text{ ms}$.
  - **minGRU (4 residual blocks, $d=160, ff=160$):** $\approx 400\text{k}$ MACs ($0.80\text{ MFLOPs}$), state $640$ floats ($2.6\text{ kB}$). Pi 4 C++/ORT: $\sim 0.6\text{--}1.3\text{ ms}$.
- **Testable hypothesis:** *Prediction:* Fixing Candidate C's `log_lam` parameterization (so $r_t=1$ can reset down to $\tau \approx 0.1\text{ s}$ while $r_t \approx 0$ holds $\tau > 100\text{ s}$, or switching to Mamba S6 with free $\Delta_t$) will increase NLL gain on `grip` and `motor` immediately after the first event ($t \in [t_{\text{ev}}, t_{\text{ev}}+0.5\text{ s}]$) AND retain $>80\%$ of that gain at $t_{\text{ev}} + 8\text{ s}$. *Experiment:* Compare stock Candidate C vs. unconstrained-write RG-LRU vs. 3-block Mamba S6 at $W=400\text{k}$.

---

### 3.5 Transformer Architectures

#### A. Causal Transformer (Full Episode Context, $T=600$)
- **What it is:** Standard decoder-only Transformer (Vaswani et al., 2017, NeurIPS; Radford et al., 2018) with causal self-attention over all past steps $1\dots t$, relative/rotary positional encoding (RoPE, Su et al., 2024, *Neurocomputing* / 2021 arXiv; or ALiBi, Press et al., 2022, ICLR), and KV caching at deploy.
- **Maths:** Per layer $\ell$, head $m \in \{1,\dots,H\}$ ($d_h = d/H$):
  $$q_t^{(m)} = W_Q^{(m)} \tilde{h}_t, \quad k_s^{(m)} = W_K^{(m)} \tilde{h}_s, \quad v_s^{(m)} = W_V^{(m)} \tilde{h}_s, \qquad \tilde{h}_t = \text{LN}(h_t^{(\ell-1)})$$
  $$\alpha_{t,s}^{(m)} = \frac{\exp\!\left(\frac{\langle \text{RoPE}(q_t^{(m)}, t),\, \text{RoPE}(k_s^{(m)}, s)\rangle}{\sqrt{d_h}}\right)}{\sum_{j=1}^{t} \exp\!\left(\frac{\langle \text{RoPE}(q_t^{(m)}, t),\, \text{RoPE}(k_j^{(m)}, j)\rangle}{\sqrt{d_h}}\right)} \quad (1 \le s \le t), \qquad o_t^{(m)} = \sum_{s=1}^{t} \alpha_{t,s}^{(m)} v_s^{(m)}$$
  where $\alpha_{t,s}^{(m)} \in [0,1]$ is attention weight [dimensionless] and $d_h$ is head dimension.
- **Memory mechanism:**
  - *Stored:* Complete lossless KV cache $\{(k_s^{(\ell)}, v_s^{(\ell)})\}_{s=1}^t$ for every past tick.
  - *Horizon:* Exact full episode ($0\text{--}12\text{ s}$, $600$ steps); **zero compression loss**.
  - *Forgetting:* Content-addressable retrieval (softmax suppresses irrelevant ticks without deleting them).
  - *Gradients:* Direct $O(1)$ path length from step $t=600$ to a slip event at step $s=50$ via $\alpha_{600,50}^{(m)}$ — zero multiplicative vanishing.
- **Why it should work for Pulsar:** Can attend directly to the exact $10$-step slip burst $10\text{ s}$ ago with zero decay and zero write/retention trade-off. Surprisingly affordable at $T=600, d=96$!
- **When it fails:**
  1. **Unbounded deploy horizon:** On a real robot running for $>12\text{ s}$ (minutes!), the KV cache grows linearly in memory and latency, and RoPE extrapolates poorly past training length $T=600$ unless capped/evicted.
  2. **Variable per-step latency:** Step $t=600$ costs $\sim 2.5\times$ more compute and reads $1.84\text{ MB}$ extra KV RAM vs. $t=1$, injecting deterministic latency drift into the 50 Hz loop.
  3. **Softmax dilution on rare events:** Over $590$ nominal ticks and $10$ slip ticks, attention must produce a logit gap of $\ge \ln(590/10) \approx 4.1$ just to give $50\%$ weight to the slip (mitigated by attention sinks / null key token, Xiao et al., 2024, ICLR).
- **Cost per 20 ms step (4 layers, $d=96, H=4, d_{\text{ff}}=192$, $W \approx 330\text{k}$):**
  - MACs at $t=600$ (with KV cache): $295\text{k}$ (projections) $+ 4 \times 2 \times 600 \times 96 = 461\text{k}$ (attn) $\approx 756\text{k}$ MACs ($1.51\text{ MFLOPs}$) — **6.4x cheaper than Candidate D!**
  - State RAM (KV cache at $t=600$): $4 \times 2 \times 600 \times 96 \times 4\text{ B} = 1.84\text{ MB}$.
  - Latency at $t=600$: $\sim 1.5\text{--}3.5\text{ ms}$ (C++/ORT Pi 4, doubling memory reads), $\sim 0.5\text{--}1.2\text{ ms}$ (Pi 5).
- **Testable hypothesis:** *Prediction:* A 4-layer causal Transformer ($T=600$) with RoPE + 1 learned null/prior KV token will serve as the **empirical upper bound** on event-triggered world-constant NLL gain inside $12\text{ s}$ episodes, outperforming A–D on `grip` and `motor` at $t - t_{\text{ev}} > 5\text{ s}$. *Experiment:* Train 4-layer Causal Transformer ($W \approx 350\text{k}$) as an oracle benchmark against Candidates A–D to measure the exact compression gap of recurrent models.

#### B. Windowed / Local Attention
- **What it is:** Restricts causal attention to the last $W_{\text{win}}$ ticks: $s \in [\max(1, t - W_{\text{win}} + 1), t]$ (Sparse Transformer, Child et al., 2019, arXiv; Longformer, Beltagy et al., 2020, arXiv).
- **Maths:** Identical to Causal Transformer with attention sum restricted to $j \in [t-W_{\text{win}}+1, t]$. Effective receptive field across $L$ layers is $L(W_{\text{win}} - 1) + 1$ steps.
- **Memory mechanism:** Bounded ring-buffer KV cache of size $W_{\text{win}}$ per layer; hard forgetting outside $L W_{\text{win}}$; direct gradients inside window.
- **Why it works / fails:** Constant $O(W_{\text{win}})$ latency and works indefinitely past $12\text{ s}$ — strong for fast states and $0\text{--}60\text{ ms}$ delay alignment ($W_{\text{win}} = 32 \implies 0.64\text{ s}$ per layer). Fails on world constants for the exact same FIR cutoff reason as TCN unless paired with a persistent memory.
- **Cost ($L=4, d=96, W_{\text{win}}=32$, $W \approx 330\text{k}$):** $\approx 320\text{k}$ MACs ($0.64\text{ MFLOPs}$), KV cache $98\text{ kB}$, Pi 4 $\sim 0.7\text{--}1.5\text{ ms}$.
- **Hypothesis:** Local attention alone ($W_{\text{win}}=32, L=4 \implies 2.5\text{ s}$ max RF) will match full causal attention on `vx`/`slip`/`contact` but drop to prior on `grip` for $t - t_{\text{ev}} > 3\text{ s}$.

#### C. Memory Tokens (Recurrent Memory Transformer, RMT)
- **What it is:** Prepends $M$ persistent memory tokens $m_t \in \mathbb{R}^{M \times d}$ to fixed-length chunks of length $S$ (e.g., $S = 25$ steps $= 0.5\text{ s}$); the updated memory tokens from chunk $k$ become the input memory tokens for chunk $k+1$ (Burtsev et al., 2020, arXiv; Bulatov et al., 2022, NeurIPS, RMT).
- **Maths:** For chunk $k$ covering steps $t \in [(k-1)S+1, kS]$, let $X_k \in \mathbb{R}^{S\times d}$ be token embeddings. Form $[m_{k-1}^{\text{read}}, X_k, m_{k-1}^{\text{write}}] \in \mathbb{R}^{(2M+S)\times d}$, pass through $L$ causal Transformer layers, and set $m_k = \text{out}(m_{k-1}^{\text{write}})$ for the next chunk.
- **Memory mechanism:** *Stored:* $M \times d$ summary slots (e.g., $M=8, d=96 \implies 768$ floats). *Horizon:* Unbounded across chunks ($12\text{ s} = 24$ chunks). *Forgetting:* Implicitly learned via attention overwrites at chunk boundaries. *Gradients:* Flows through $24$ chunk hops (far shorter than $600$ tick hops!).
- **Why it works / fails:** Compresses 600 steps into 24 recurrence steps, making gradients reach $12\text{ s}$ back with only 24 matrix products; constant deploy cost forever. *Fails when:* Because memory updates only every $S=25$ steps ($0.5\text{ s}$), an event mid-chunk does not update the slow memory until chunk end unless per-tick read/write attention is used (which raises cost). Also, standard RMT has no explicit residual gate $m_k = z_k m_{k-1} + (1-z_k)\tilde{m}_k$, making identity preservation harder than gated recurrences unless residual gating is added.
- **Cost ($L=3, d=96, M=8, S=25$ with within-chunk KV cache, $W \approx 300\text{k}$):** $\approx 300\text{k}$ MACs/tick normal ticks; $\sim 900\text{k}$ MACs on chunk-boundary tick (spike every $0.5\text{ s}$!). Pi 4: $\sim 0.8\text{ ms}$ normal, $\sim 2.0\text{ ms}$ boundary.
- **Hypothesis:** Adding a residual update gate $m_k = z_k \odot m_{k-1} + (1-z_k)\odot \tilde{m}_k$ to RMT ($M=8, S=25$) will prevent memory drift across 24 chunks and outperform ungated RMT on `grip`/`motor` NLL at $t > 6\text{ s}$.

#### D. Transformer-XL
- **What it is:** Segment-level recurrence caching detached hidden states $H^{(\ell)}_{k-1} \in \mathbb{R}^{S\times d}$ from the previous segment with relative positional embeddings (Dai et al., 2019, ACL).
- **Maths:** Key/value inputs at layer $\ell$ are $\tilde{H}^{(\ell)}_k = [\text{SG}(H^{(\ell)}_{k-1}),\; H^{(\ell)}_k]$ where $\text{SG}$ is stop-gradient; attention uses relative-position score $q_t^\top W_K k_s + q_t^\top W_{K,R} R_{t-s} + u^\top k_s + v^\top R_{t-s}$.
- **Memory mechanism:** Effective receptive field grows by $S$ per layer: $L \cdot S$ steps (e.g., $L=4, S=50 \implies 200$ steps $= 4.0\text{ s}$). **CRITICAL FAILURE FOR PULSAR:** Because $\text{SG}(\cdot)$ stops gradients across segment boundaries, gradients CANNOT train representations at $t=1\text{ s}$ to preserve `grip` for a loss at $t=11\text{ s}$! (Compressive Transformer, Rae et al., 2020, ICLR, shares this stop-gradient boundary limitation.)
- **Cost ($L=4, d=96, S=50$, $W \approx 350\text{k}$):** $\approx 370\text{k}$ MACs/tick (at cached length $2S=100$), Pi 4 $\sim 0.9\text{--}2.0\text{ ms}$.
- **Hypothesis:** Transformer-XL ($S=50$, detached cache) will plateau in NLL gain on world constants beyond $2\text{--}4\text{ s}$, matching the round 1c plateau, unless gradients flow through the cache (which degenerates into full causal attention).

#### E. Cross-Attention Between a Fast Stream and a Slow Memory
- **What it is:** Decouples a high-rate local encoder (TCN/GRU/local-attn producing fast state $f_t \in \mathbb{R}^{d_f}$ at $50\text{ Hz}$) from a persistent slow memory bank $M_t \in \mathbb{R}^{K \times d_m}$ (e.g., $K = 8\text{--}16$ slots, or an event-keyed buffer inspired by Memorizing Transformers, Wu et al., 2022, ICLR, / Perceiver AR / Flamingo gated cross-attention, Alayrac et al., 2022, NeurIPS).
- **Maths:** Bidirectional gated cross-attention at each tick (or sub-sampled at $5\text{--}10\text{ Hz}$ for memory write):
  1. **Memory write (slow update):** Memory slots $M_{t-1}$ query the fast summary $f_t$ (or a local window $F_{t-w:t}$):
     $$\Delta M_t = \text{MHA}(Q=M_{t-1},\; K=F_{t-w:t},\; V=F_{t-w:t}), \qquad g_t = \sigma(W_g [M_{t-1}, \Delta M_t] + b_g)$$
     $$M_t = (1 - g_t) \odot M_{t-1} + g_t \odot \text{LN}(M_{t-1} + \Delta M_t)$$
     with $b_g$ initialized negatively ($g_0 \approx 0.01\text{--}0.05$).
  2. **Fast read:** $y_t = f_t + \tanh(\beta)\,\text{MHA}(Q=f_t,\; K=M_t,\; V=M_t)$, where $\beta$ is a learned scalar gate (Flamingo-style, init $0$).
- **Memory mechanism:** *Stored:* $K$ factorized slots (e.g., $K=16$ slots $\approx$ one slot per world-constant cluster, mitigating interference!). *Horizon:* Unbounded ($g_t \to 0$ freezes a slot indefinitely). *Forgetting:* Slot-selective gating $g_t$. *Gradients:* Flow along $M_t = (1 - g_t)M_{t-1} + \dots$ directly across $600$ steps with near-unit Jacobian when $g_t \approx 0$.
- **Why it works / fails:** Combines slot specialization (less cross-constant interference than dense GRU) with $O(1)$ constant deploy cost forever. *Fails when:* If $M_t$ is updated at $50\text{ Hz}$ via cross-attention over $w=16$ frames, compute grows by $K \times w$; updating $M_t$ from single $f_t$ (rank-1 key/value) collapses cross-attention softmax to $1$, degenerating into gated multi-slot recurrence! Solution: update $M_t$ every $10$ ticks ($5\text{ Hz}$) over the last $10$ fast frames, OR use slot-wise sigmoid gating against $f_t$.
- **Cost (fast conv/GRU $d_f=128$ + $K=16, d_m=64$ slot memory updated at $5\text{ Hz}$ over $10$ frames, $W \approx 400\text{k}$):** $\approx 420\text{k}$ MACs/tick amortized ($0.84\text{ MFLOPs}$), state $1.5\text{ kB}$, Pi 4 $\sim 0.8\text{--}1.8\text{ ms}$.
- **Hypothesis:** A $K=16$ gated-slot slow memory updated at $5\text{ Hz}$ from a fast GRU/TCN will reduce cross-constant interference (measured as correlation of prediction errors between `grip` and `motor` when only one is perturbed) compared to a single-vector `MTGRU`.

#### F. Swin-Style Shifted Windows Over Time
- **What it is:** Hierarchical multi-scale 1D adaptation of Swin Transformer (Liu et al., 2021, ICCV): alternates causal local windows of size $W_{\text{win}}$ with windows shifted by $\lfloor W_{\text{win}}/2 \rfloor$, combined with temporal patch merging (strided downsampling by $2\times$ across stages).
- **Maths:** Stage $s \in \{1,2,3\}$ operates at stride $2^{s-1}\Delta t$ ($0.02, 0.04, 0.08\text{ s}$). Within window $b$ of length $W_{\text{win}}$, apply standard causal self-attention; next layer shifts window boundaries by $W_{\text{win}}/2$ (strictly causal: never peeking past $t$).
- **Memory mechanism:** Bounded hierarchical receptive field $\sim \sum_s 2^{s-1} W_{\text{win}}$. Finite horizon (e.g., 3 stages $\times W_{\text{win}}=16 \implies \sim 2.2\text{ s}$).
- **Why it works / fails:** Designed for offline 2D grids where all pixels exist simultaneously. In **strictly causal 50 Hz streaming**, shifted windows and strided merging cause phase aliasing and bursty latency spikes whenever multiple pyramid stages align on a tick, while still having a finite FIR cutoff that forgets events from $t=1\text{ s}$ by $t=11\text{ s}$.
- **Cost ($W \approx 380\text{k}$, 3 stages):** $\sim 350\text{k}$ MACs avg, up to $\sim 1.5\text{M}$ MACs on aligned coarse-stage ticks; awkward multi-rate ring-buffer state.
- **Hypothesis:** Causal 1D Swin offers no NLL advantage over a dilated TCN or local-attn+SSM hybrid at $T=600$, while increasing implementation complexity and worst-case tick latency jitter. *Experiment:* Skip unless comparing offline batch-only baselines.

#### G. Perceiver / Perceiver IO (and Candidate D `Tokens`)
- **What it is:** Asymmetric cross-attention projecting a large input array $X \in \mathbb{R}^{N_{\text{in}}\times C}$ into a fixed latent array $Z \in \mathbb{R}^{M \times d}$ ($M \ll N_{\text{in}}$), processing $Z$ with self-attention, and decoding via output query cross-attention (Jaegle et al., 2021, ICML; Jaegle et al., 2022, ICLR). Candidate D (`Tokens`) is a **stateless per-step Perceiver-like decoder** with $N_{\text{in}} = 22$ age-gathered tokens and $M = n_q = 8$ group queries (preceded by 2 self-attention layers on the 22 input tokens).
- **Maths:**
  $$Z^{(0)} = \text{MHA}(Q=Q_{\text{lat}},\; K=E(X),\; V=E(X)) \in \mathbb{R}^{M\times d}, \qquad Z^{(L)} = \text{TransformerEnc}(Z^{(0)})$$
  Note that a **Recurrent Perceiver** (passing $Z_{t-1}$ as $Q_{\text{lat}}$ to attend to new frames) IS stateful across time; **Candidate D is NOT** (it resets $Q_{\text{lat}} = q$ every tick!).
- **Memory mechanism (Candidate D):** Identical to H1/TCN — zero learned persistence across ticks; relies solely on 18 gathered frames ($\sim 1.0\text{ s}$) + 4 raw linear EMAs ($\tau \le 5\text{ s}$).
- **Why it works / fails:** Group queries (`n_q = 8`) let each target family attend to different time lags (e.g., `cmd_delay_ms` attends to F1 lags 0–4; `payload` attends to 5 s EMA) and cleanly mask missing start-of-episode rows (`pad = ages > t`). **Fails** on event-triggered constants beyond $1\text{ s}$ (stateless + raw EMAs) and burns **$12\times$ more compute per tick** than A–C because 2 encoder layers run on all 22 tokens from scratch every 20 ms!
- **Cost (Candidate D, $W = 380\text{k}$):** $\approx 4.86\text{M}$ MACs ($9.72\text{ MFLOPs}$) per tick! Pi 4 C++/ORT: $\sim 2.5\text{--}6.0\text{ ms}$; eager Python PyTorch: $\sim 5\text{--}12\text{ ms}$ (risking 20 ms overrun!).
- **Testable hypothesis:** *Prediction:* Converting Candidate D into a **Recurrent Perceiver** (keeping $Z_t \in \mathbb{R}^{8 \times 96}$ stateful via gated cross-attention against only the $k=4$ newest frames instead of 22 tokens, removing the 22-token self-attention) will cut per-step FLOPs by $>6\times$ (to $<0.8\text{M}$ MACs) AND unlock $>5\text{ s}$ memory on `grip`/`motor`. *Experiment:* Benchmark latency and $t > 5\text{ s}$ NLL gain of Candidate D vs. Recurrent Perceiver at $W \approx 380\text{k}$.

---

### 3.6 Hybrid Fast/Slow Designs

Because Pulsar needs both $20\text{ ms}$-accurate kinematics AND infinite-horizon event-triggered constant posteriors $p(c \mid x_{1:t})$, the strongest architecture family decouples the two pathways explicitly:

#### Hybrid 1: Local Conv/Window + Input-Selective Recurrence (Griffin / Mamba-Hybrid)
- **What it is:** Interleaves short causal conv or local sliding-window attention ($W_{\text{win}} = 16\text{--}32$, $0.32\text{--}0.64\text{ s}$) with RG-LRU or Mamba blocks (Griffin, De et al., 2024, arXiv; Jamba, Lieber et al., 2024, arXiv).
- **Why it works:** Local conv/attention computes exact cross-lag correlations (`cmd_delay_ms`, `obs_delay_ms`, finite differences, slip onset); the selective recurrence integrates and latches extracted evidence over $12\text{ s}$.

#### Hybrid 2: Fast Backbone + Precision-Weighted Bayesian Evidence Accumulator (RKN-style)
- **What it is:** Inspired by Recurrent Kalman Networks (Becker et al., 2019, ICML) and conjugate Gaussian filtering. A fast causal backbone (TCN, GRU, or Mamba producing $f_t \in \mathbb{R}^{d_f}$) drives two heads:
  1. **Fast-state head** reading $[f_t, \hat{c}_t, \log\hat{\sigma}_{c,t}]$ (so estimated constants feed back into fast kinematics!).
  2. **World-constant Bayesian accumulator** directly outputting the exact conjugate Gaussian posterior for each world constant $k \in \{1,\dots,16\}$ (or a $d_c$-dim latent constant vector):
- **Maths:** At every tick $t$, the fast backbone outputs a **per-step local estimate** $y_{t,k} \in \mathbb{R}$ [target units] and a **non-negative local evidence precision** $\tau_{t,k} = \text{softplus}(W_{\tau,k} f_t + b_{\tau,k}) \ge 0$ [$\text{unit}^{-2}$] (initialized with negative bias $b_{\tau,k} \approx -4$ so $\tau_{t,k} \approx 0$ during uninformative ticks). Starting from learned prior mean $\mu_{0,k}$ and prior precision $P_{0,k} = \sigma_{0,k}^{-2} > 0$:
  $$P_{t,k} = \gamma_k P_{t-1,k} + (1 - \gamma_k) P_{0,k} + \tau_{t,k}, \qquad \eta_{t,k} = \gamma_k \eta_{t-1,k} + (1 - \gamma_k) P_{0,k}\mu_{0,k} + \tau_{t,k}\,y_{t,k}$$
  $$\hat{\mu}_{t,k} = \frac{\eta_{t,k}}{P_{t,k}}, \qquad \hat{\sigma}_{t,k} = P_{t,k}^{-1/2} \quad [\text{target units}]$$
  with $\gamma_k = 1$ for true episode constants (or $\gamma_k = 0.9995$ if slight real-robot thermal/battery drift is expected).
- **Memory mechanism:**
  - *Stored:* Exact sufficient statistics $(P_{t,k}, \eta_{t,k})$ — just $2$ floats per constant ($32$ floats total!).
  - *Horizon:* Infinite ($\gamma_k = 1$).
  - *Forgetting:* Zero forgetting for constants; **zero write/retention trade-off**! If $\tau_{t,k} = 0$ on non-slip ticks, $(P_{t,k}, \eta_{t,k})$ are mathematically untouched. During a $0.1\text{ s}$ slip burst, $\tau_{t,k}$ spikes, snapping $\hat{\mu}_{t,k}$ to the slip measurement and collapsing $\hat{\sigma}_{t,k}$ immediately! Before the first slip, $\hat{\mu}_{t,k} = \mu_{0,k}$ and $\hat{\sigma}_{t,k} = \sigma_{0,k}$ (exact calibrated prior!).
  - *Gradients:* $\frac{\partial P_t}{\partial P_s} = \gamma^{t-s} = 1$, $\frac{\partial \eta_t}{\partial \eta_s} = 1$. Gradients from $t=600$ reach an event at $t=50$ with **exact Jacobian $1.0$**!
- **When it fails:**
  1. **Correlated frame overconfidence:** Treating consecutive $50\text{ Hz}$ frames inside one $0.2\text{ s}$ slip event as $10$ i.i.d. observations can inflate $P_{t,k}$ linearly with duration, making $\hat{\sigma}_{t,k}$ under-dispersed. *Mitigation:* Train directly with Gaussian NLL (which penalizes overconfidence quadratically via $(y-\mu)^2/(2\sigma^2)$), and include a learned calibration scale $\sigma_{\text{out},k} = \sqrt{P_{t,k}^{-1} + \sigma_{\text{floor},k}^2}$ or pass $[P_{t,k}, \eta_{t,k}/P_{t,k}]$ through a 2-layer head.
  2. **Non-Gaussian / lower-bound posteriors (Mode M2):** Before slip, the true posterior of `grip` is a *truncated* distribution ($\mu_f \ge \mu_{\min}$), not a symmetric Gaussian. Extending the accumulator with a `running_max` channel $m_{t,k} = \max(m_{t-1,k}, \psi_k(f_t))$ captures exact lower-bound evidence natively!
- **Cost per 20 ms step:** Adds $<5\text{k}$ params and $<5\text{k}$ MACs ($\approx 0.01\text{ ms}$) on top of any fast backbone (TCN, GRU, or Mamba)!
- **Testable hypothesis:** *Prediction:* Adding a Precision-Weighted Bayesian Accumulator (+ running-max channel for M2 lower bounds) to Candidate A (`TCN`) or a fast GRU will eliminate the $>5\text{ s}$ NLL decay on `grip`, `motor`, `cmd_delay_ms`, and `obs_delay_ms`, achieving the best calibration ($|y-\mu| < \sigma \approx 68\%$) before and after events across all $0.4\text{M}$ candidates. *Experiment:* Attach the accumulator to Candidate A's TCN trunk (`f_t = h`) replacing `slow_fades(x)`, and evaluate NLL gain and $1\sigma$ coverage split by `before_event` vs. `after_event`.

---

### 3.7 Estimators from Legged-Robot Literature

| Work (Authors, Year, Venue) | Architecture & Window | Memory Mechanism | Relevance to Pulsar | Failure Mode on Pulsar |
|---|---|---|---|---|
| **RMA** (Kumar et al., 2021, RSS) | 3-layer 1D CNN over $50$ steps ($0.5\text{ s}$ at $100\text{ Hz}$) regressing 8-D privileged extrinsics $e_t$ (teacher–student MSE) | Fixed FIR conv buffer ($0.5\text{ s}$); no recurrence; hard forgetting after $0.5\text{ s}$ | Shows short 1D convs extract continuous mass/friction/motor extrinsics *while actively excited* | Drops `grip`/`motor` back to prior $0.5\text{ s}$ after slip/saturation ends; outputs point estimate (no $\sigma$ calibration for S3/S5) |
| **DreamWaQ** (Nahrendra, Yu & Myung, 2023, ICRA) | CENet ($\beta$-VAE MLP) over $H = 5$ frames ($\sim 0.1\text{ s}$) predicting $\hat{v}_t$ + 16-D latent $z_t$ via $o_{t+1}$ reconstruction | $0.1\text{ s}$ raw stack; zero long memory | Next-frame reconstruction (`o_{t+1}`) acts as an auxiliary self-supervised regularizer (cf. H5 in `nets.py` note) | $0.1\text{ s}$ window cannot infer slow constants, delays, or post-event friction; point-estimate velocity |
| **HIMLoco** (Long et al., 2024, ICLR / 2023 arXiv) | Short-history MLP ($H = 5$ frames, $\sim 0.1\text{ s}$) trained with contrastive loss against future state + explicit velocity MSE | $0.1\text{ s}$ raw stack; zero long memory | Fast-state velocity estimation via predictive representation learning; tiny compute ($<0.2\text{ ms}$) | Structurally blind to anything $>0.1\text{ s}$ ago; no uncertainty estimates |
| **Concurrent Estimator** (Ji et al., 2022, IEEE RA-L / ICRA) | Supervised state estimator trained concurrently with PPO actor on proprioceptive history (*uncertain of exact $H$ and layer widths without checking paper; recall short MLP history stack*) predicting $v_t$, foot height, contacts | Short fixed window; supervised MSE/BCE on simulator ground truth | Directly validates supervised physical-quantity estimation (as in Pulsar S2) over purely implicit latents | Short history fails on world constants; no heteroscedastic $\sigma$ |
| **ETH Belief Encoder** (Miki et al., 2022, *Science Robotics*) | **GRU** belief encoder taking proprioception (+ height scan) with privileged-info reconstruction + belief gate/attention | Recurrent GRU state spanning full episode; learned gating | Closest quadruped precedent for Pulsar's episode-long blind estimation of friction, payload, and external pushes | Standard single-timescale GRU (without Chrono init or slow/fast split) struggles to balance $20\text{ ms}$ contact timing with $12\text{ s}$ constant retention; originally point estimates, not NLL posteriors |
| **LocoFormer** (Liu et al., 2024/2025, arXiv — *exact venue/year uncertain*; distinct from LocoTransformer, Yang et al., 2021, CoRL) | Causal Transformer / long-context Transformer-XL over multi-second / multi-episode histories for in-context adaptation | Long-context KV attention across seconds/episodes | Demonstrates in-context adaptation to unseen dynamics/morphologies over seconds via attention | High deploy latency/KV memory on Pi-class CPU if unwindowed; trained end-to-end as policy rather than calibrated probabilistic estimator |
| **Wheeled-Legged Estimators** (e.g., ANYmal-on-wheels: Lee et al., 2024, *Science Robotics*; Bjelonic et al., 2020–2022) | Recurrent (GRU) teacher–student adaptation (Lee et al., 2024) or EKF/kinematic fusion; must handle dual rolling + stepping modes | GRU episode state (Lee et al., 2024) or EKF state covariance | **Directly exposes Pulsar's core observability physics:** wheel angles are zeroed in $x_t$; during pure rolling, $v_x \approx r_w \omega_w$ gives clean velocity, *but* during slip $\omega_w$ decouples from $v_x$ while `rolling` resistance and `slope` confound at constant speed (separable only via gravity vector + pitch/roll + acceleration) | Wheel-odometry-style estimators diverge under simultaneous 4-wheel slip (`slip_flag=1`) unless gyro/gravity integration and latched `grip` estimates gate wheel-speed trust |

**Key synthesis from legged literature:** Nearly all short-window quadruped estimators (RMA, DreamWaQ, HIMLoco, Ji 2022) assume continuous foot-ground excitation at $0.1\text{--}0.5\text{ s}$ timescales and output uncalibrated point estimates. Only recurrent belief encoders (Miki 2022, Lee 2024) and long-context Transformers (LocoFormer) address multi-second persistence—and none directly target **calibrated Gaussian NLL posteriors for 16 sparse-event world constants under a $0.4\text{M}$ Pi-CPU budget**.

---

## 4. Code-Level Audit & Comparison of Candidates A–D (`nets.py`)

### Quantitative Resource Comparison (Exact Counts from `nets.py`, $C=60$, $95$ Head Outputs)

| Model | Params ($W$) | Deploy MACs/tick | Deploy FLOPs/tick | State RAM (FP32) | Est. Pi 4 (C++/ORT) | Est. Pi 4 (PyTorch) | Est. Pi 5 (C++/ORT) | Effective Memory Horizon | Event Latching? |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **A `TCN`** | $402.8\text{k}$ | $402\text{k}$* | $0.80\text{ M}$* | $18.7\text{ kB}$* | $0.6\text{--}1.5\text{ ms}$ | $1.5\text{--}3.5\text{ ms}$ | $0.25\text{--}0.5\text{ ms}$ | $0.62\text{ s}$ fast / $5\text{ s}$ raw EMA | **No** |
| **B `MTGRU`** | $400.7\text{k}$ | $400\text{k}$ | $0.80\text{ M}$ | $2.8\text{ kB}$ | $0.6\text{--}1.4\text{ ms}$ | $1.5\text{--}3.5\text{ ms}$ | $0.2\text{--}0.5\text{ ms}$ | Unbounded (init $\tau_0 = 2.0\text{ s}$) | **Yes** (coupled gate) |
| **C `LRU`** | $403.2\text{k}$ | $403\text{k}$ | $0.81\text{ M}$ | $7.2\text{ kB}$ | $0.7\text{--}1.6\text{ ms}$ | $2.0\text{--}4.5\text{ ms}$ | $0.25\text{--}0.6\text{ ms}$ | Unbounded (init $0.2\text{--}20\text{ s}$) | **Weak at init** (see below) |
| **D `Tokens`** | $379.9\text{k}$ | **$4.86\text{M}$** | **$9.72\text{ M}$** | $13.0\text{ kB}$ | **$2.5\text{--}6.0\text{ ms}$** | **$5.0\text{--}12\text{ ms}$** | $0.8\text{--}2.0\text{ ms}$ | $\sim 1.0\text{ s}$ raw / $5\text{ s}$ raw EMA | **No** |
| *Ref: 4L Causal Attn ($T=600$)* | $330\text{k}$ | $756\text{k}$ (at $t=600$) | $1.51\text{ M}$ | $1.84\text{ MB}$ | $1.5\text{--}3.5\text{ ms}$ | $3.0\text{--}7.0\text{ ms}$ | $0.5\text{--}1.2\text{ ms}$ | Exact $12.0\text{ s}$ | **Yes** (lossless KV) |
| *Ref: TCN/GRU + Bayes Accum.* | $400\text{k}$ | $405\text{k}$ | $0.81\text{ M}$ | $4\text{--}19\text{ kB}$ | $0.6\text{--}1.5\text{ ms}$ | $1.5\text{--}3.5\text{ ms}$ | $0.25\text{--}0.5\text{ ms}$ | $\infty$ for constants | **Exact ($\gamma=1$)** |

*\*Assumes `TCN` and `slow_fades` are rewritten as ring-buffered convs + recursive EMA at deploy. Running `nets.py` `slow_fades` verbatim at deploy is $O(T^2)$.*

### Specific Mechanical Defects Found in `nets.py`

1. **Candidate A (`TCN`)**:
   - `slow_fades(x)` runs on **raw** `x`, causing the $-44\text{ dB}$ dilution and zero-mean cancellation proved in Section 1.
   - Post-LN `norm(h + F.gelu(conv(h)))` is slightly less stable than Pre-LN, and there is **zero dropout** (recall round 1c identified missing dropout as a failure cause; `nets.py` still has no dropout in A, B, C, or D!).
   - `slow_fades` uses a length-$T$ `F.conv1d` which cannot be used as-is for streaming deploy; must share a verified recursive EMA implementation.

2. **Candidate B (`MTGRU`)**:
   - **Single scalar $\tau_0 = 2.0\text{ s}$**: `bz = math.log(100 - 1)` sets *all* $152$ slow units to identical $z_0 = 0.99$ ($\tau_0 = 2.0\text{ s}$). Over a $10\text{ s}$ wait, $0.99^{500} = 0.0066$ ($152\times$ gradient shrinkage). Replacing with log-uniform Chrono init across $\tau_0 \in [0.5, 25]\text{ s}$ immediately spans the $12\text{ s}$ episode.
   - **Coupled gate write suppression**: At $z_0 = 0.99$, write weight $1 - z_0 = 0.01$ suppresses initial gradients into `slow`'s candidate state `n` by $100\times$.
   - **No slow-to-fast feedback**: `fast` cannot read `hs[t-1]`, so estimated `obs_delay_ms`, `grip`, or `payload` cannot improve `fast`'s own recurrent integration (only fused late at `out`).
   - **No normalization** on `hf`/`hs` concatenation.

3. **Candidate C (`LRU` — actually RG-LRU)**:
   - **Algebraic bug/trap in `c_gate` initialization:** Look closely at lines 109–114 of `nets.py`:
     $$\lambda = \left(e^{-\Delta t/\tau}\right)^{2/c} \implies \ln \lambda = -\frac{2\Delta t}{c\tau}$$
     $$\ln a_t = c\, r_t \ln \lambda = -2 r_t \frac{\Delta t}{\tau}$$
     **`c_gate = 8.0` cancels out completely at initialization!** Even at maximum forget/write ($r_t = 1$), a slow unit with $\tau = 20\text{ s}$ is trapped at $a_{\min} = e^{-2(0.02)/20} = 0.9980$, forcing its write gain $\sqrt{1 - a_t^2} \le 0.063$! Over a $0.1\text{ s}$ ($5$-step) slip event, it can absorb only $1 - 0.998^5 = 1.0\%$ of a steady signal, and $\partial a_t/\partial r_t \propto \Delta t/\tau = 10^{-3}$ starves early learning of the decay gate!
     *Fix:* Either initialize $\lambda$ with a much faster floor (e.g., $\tau_{\text{fast}} = 0.1\text{ s}$ at $r_t = 1$ via `lam = exp(-DT / 0.1) ** (1 / c_gate)` and set `gate_a` bias negatively per-channel so initial $r_{0,j}$ places $\tau_{0,j} \sim \text{LogUniform}(0.2, 20)\text{ s}$!), OR decouple the write gain from $\sqrt{1 - a_t^2}$ (Mamba / minGRU / precision accumulator style).
   - **Training speed bottleneck:** `for t in range(u.shape[1]):` runs $3 \times 600 = 1{,}800$ Python-dispatched ops per forward pass. Replace with a PyTorch Blelloch parallel prefix scan ($\lceil \log_2 600\rceil = 10$ vectorized steps per block, $\sim 20\text{--}50\times$ faster on GPU) or `torch.compile` / Triton kernel.

4. **Candidate D (`Tokens`)**:
   - **Stateless beyond raw EMAs** (no episode memory >$1\text{ s}$ for events) AND **$12\times$ higher deploy compute** ($4.86\text{M}$ MACs/tick) than A–C. Worst accuracy-per-FLOP design of the four for world constants, though its explicit `pad = ages > t` masking and group-query structure are useful patterns to borrow.

---

## 5. Training Long Memory & Stateful Streaming Deployment

### 5.1 Episode-Length Sequences vs. Truncated BPTT (TBPTT) and Burn-In
- **Use full episode-length sequences ($T = 600$), NOT truncated BPTT.**
  - *Why it fits:* At $W = 0.4\text{M}$ ($d \approx 150$), activation memory for $B = 64, T = 600$ is only $\sim 64 \times 600 \times 150 \times 10\text{ tensors} \times 4\text{ B} \approx 230\text{ MB}$ — trivial on any training GPU!
  - *Why TBPTT breaks world constants:* With TBPTT chunk length $L_{\text{BPTT}}$ (e.g., $100$ steps $= 2\text{ s}$), the loss at $t = 10\text{ s}$ sends **zero gradient** to a slip event at $t = 1\text{ s}$ ($9\text{ s}$ earlier). The network receives no gradient incentive to keep $z_t \to 1$ beyond $L_{\text{BPTT}}\Delta t$.
  - *When TBPTT + Burn-in is needed:* Only if training on multi-minute trajectories ($T \gg 2{,}000$). There, one passes hidden state $h$ forward with detach (`SG`), runs a burn-in of $L_{\text{burn}} \approx 1\text{--}2\text{ s}$ without loss to warm up fast states, and backprops over $L_{\text{BPTT}} \ge 10\text{ s}$.
  - **Do NOT apply burn-in masking to $t \in [0, 2\text{ s}]$ on Pulsar episodes!** At deploy, Pulsar starts from cold $t = 0$ with fill + mask, and $19\text{--}25\%$ of off-nominal episodes fall before $4\text{ s}$. Supervising $t = 0\dots 600$ (masked strictly at the fall cut $t \le T_{\text{fall}}$) teaches calibrated prior uncertainty at $t = 0$ and rapid ramp-up over $0\text{--}4\text{ s}$.

### 5.2 Training Protocol Specifics for Pulsar's Data Distribution
1. **Masking fall cuts & start fill:** Multiply per-step loss by valid mask $m_t \in \{0,1\}$ ($m_t = 0$ after fall cut and on padding). For start-of-episode fill, never feed random $N(\mu,\sigma)$ fill into a recurrent state *before* $t=0$ — start cleanly at $t=0$ with learned $h_0$ (or $h_0 = 0$ + `log_age`) so there is no artificial transient to unlearn. (For fixed-window inputs like H1/D, pass explicit binary validity masks.)
2. **Regularization (fixing round 1c):** Add dropout ($p = 0.05\text{--}0.15$) on FFN/fusion layers (and variational/locked dropout on recurrent inputs, Gal & Ghahramani, 2016, NeurIPS, keeping the same mask across $t$ inside an episode so dropout noise does not mimic sensor jitter). Add weight decay ($10^{-4}\text{--}10^{-2}$).
3. **Gradient clipping & stability:** Global L2 norm clip at $1.0$; clamp `logsig` to $[-6, 3]$ (or softplus $\sigma_{\min} = 10^{-3}$) to prevent NLL explosion on nominal-pile constants ($77\text{--}98\%$ identical rows can otherwise drive $\sigma \to 0$ on nominal rows and produce huge NLL spikes on off-nominal held-out worlds!).
4. **Per-head loss weighting & selection:** Keep per-head validation tracking (fast states peak early; rare event-triggered constants converge $2\text{--}5\times$ later). Consider **episode-level stratification or mild upweighting** of off-nominal episodes during sampling (correcting train-mean prior / evaluating strictly on unweighted held-out split) so rare events provide sufficient gradient signal per batch.
5. **Label modes M1 / M2 / M3:**
   - Under **M1 (true constant)**, the Bayes-optimal predictor before an event outputs the marginal prior $(\mu_0, \sigma_0)$; Gaussian NLL naturally rewards this, *provided* the network can tell whether an event has occurred (precision accumulator excels here).
   - Under **M2 (lower bound until event)**, the target itself jumps at $t_{\text{ev}}$; a running-max feature + precision accumulator handles both the pre-event monotone bound and post-event jump cleanly.

### 5.3 Stateful Streaming at Deploy (Zero Train–Deploy Skew)
1. **Exact equivalence unit test (mandatory CI gate):** Run the trained model in batch mode on a held-out 600-step episode, then tick-by-tick (`step(x_t, state)`) with ring buffers / recurrent state, asserting $\max_{t,k} |\hat{\mu}_{\text{batch}}(t,k) - \hat{\mu}_{\text{stream}}(t,k)| < 10^{-5}$ in FP32.
2. **FP32 numerical stability over $>12\text{ s}$ real-robot runs:**
   - Standardize `log_age`: **Warning!** `nets.py` feeds `log1p(t * DT)` which grows unbounded past $12\text{ s}$ on a real robot! Cap `log_age` at `log1p(12.0)` (or train with random episode start offsets / truncated `t_eff = min(t, 600)`), or better yet, remove `log_age` from recurrent models once learned $h_0$ + accumulator precision $P_t$ inherently track elapsed information.
   - For precision accumulators ($\gamma_k = 1$), cap $P_{t,k} \le P_{\max}$ (e.g., $10^4 \cdot P_{0,k}$) or use $\gamma_k = 0.9997$ ($\tau \approx 67\text{ s}$) at deploy if the robot runs for minutes over changing terrain, preventing numeric saturation and allowing slow adaptation if the robot walks from concrete onto ice!
3. **Frame drops & loop-rate jitter (`tick_s`):** Pass measured inter-frame $\Delta t_t$ (if available on hardware; if blind to wall clock, `tick_s` is inferred) or train with the exact frame-drop/jitter augmentation already in the 32k dataset. Never reset hidden state on a single dropped frame; hold/mask or feed zero-order-hold with a `dropped` flag if observable.
4. **Export path for Pi-class CPU:** Export the `step(x_t, state_in) -> (out_t, state_out)` graph to **ONNX Runtime (XNNPACK/ARM NEON)** or **TorchScript C++** with `torch.set_num_threads(1)` (single-core avoids thread-sync jitter in a 50 Hz RT loop; pin to an isolated CPU core).

---

## 6. Ranked Shortlist

Ranked by expected NLL gain across **both** fast states and sparse event-triggered world constants, calibration quality, and Pi-4 latency compliance ($\le 2\text{ ms}$):

1. **Rank 1 — Fast Backbone (GRU or Dilated TCN) + Precision-Weighted Bayesian Evidence Accumulator (with Running-Max + Slow-to-Fast Feedback)**
   - *Why #1:* Structurally solves the exact math of Pulsar's two regimes: zero write–retention trade-off, exact $1.0$ gradient flow across $600$ steps, automatic calibrated prior before first event, instant posterior collapse on slip/saturation, $<1.5\text{ ms}$ on Pi 4, $\sim 400\text{k}$ weights.
   - *Immediate prototype:* Drop-in upgrade to Candidate A (`TCN` trunk feeding `y_t, tau_t` into accumulator instead of `slow_fades(x)`) AND to a fast GRU trunk.

2. **Rank 2 — Fixed RG-LRU (Candidate C v2) or Mamba (S6) with Parallel Scan**
   - *Why #2:* General-purpose selective linear recurrence with per-channel dynamic decay, minimal cross-constant interference, $O(1)$ deploy ($\sim 0.8\text{--}1.8\text{ ms}$ Pi 4), and fast parallel training once `LRUBlock`'s Python loop is replaced with prefix scan.
   - *Required fix before benchmarking:* Fix Candidate C's `c_gate` cancellation bug so slow channels can actually reset/write rapidly on $0.1\text{ s}$ events; add dropout.

3. **Rank 3 — Chrono-Initialized `MTLSTM` / `MTGRU` v2 (Candidate B v2) with Slow-to-Fast Feedback**
   - *Why #3:* Battle-tested on real legged robots (Miki 2022, Lee 2024), lowest state RAM ($3\text{ kB}$), $\sim 0.8\text{--}1.4\text{ ms}$ Pi 4, and uniquely supports *state-dependent* gating ($h_{t-1}$ controls whether to overwrite).
   - *Required fix before benchmarking:* Replace uniform $\tau_0=2\text{ s}$ with log-uniform Chrono init $\tau_0 \in [0.5, 25]\text{ s}$; test LSTM to decouple write/forget gates; feed $h^s_{t-1}$ into `fast`; add LayerNorm + dropout.

4. **Rank 4 — 4-Layer Causal Transformer ($T=600$, RoPE + Null Token) [Offline Benchmark / Oracle]**
   - *Why #4:* Zero-compression lossless KV memory over the full $12\text{ s}$ episode; surprisingly cheaper at deploy than Candidate D ($0.76\text{M}$ vs $4.86\text{M}$ MACs). Best tool to measure the **information-theoretic ceiling** of $p(z_t \mid x_{1:t})$ and quantify how much memory compression costs Ranks 1–3, even if unbounded deploy horizon ($>12\text{ s}$) disfavors it for final robot deployment.

5. **Rank 5 — Recurrent Gated-Slot Cross-Attention (Recurrent Perceiver, $K=16$ slots, $5\text{ Hz}$ write)**
   - *Why #5:* Clean replacement for Candidate D (`Tokens`) that fixes both its statelessness and its $4.86\text{M}$-MAC compute bloat, providing factorized constant slots. Worth testing if Ranks 1–3 show cross-constant interference.

*(Deprioritized: Stock Candidate A raw-EMA TCN, Stock Candidate D stateless `Tokens`, Transformer-XL, Causal 1D Swin, and short-window MLPs H1/DreamWaQ/HIMLoco — all structurally fail multi-second event retention or deploy latency.)*

---

## 7. Open Questions

1. **Multi-minute deploy horizon vs. $12\text{ s}$ training episodes:** On the real robot, can world constants change mid-run (e.g., rolling from tile onto wet grass $\implies$ `grip` changes; battery drains $\implies$ `bus_sag` increases)? If yes, $\gamma_k = 1$ permanently locks stale terrain friction; we must either set a finite leakage ($\gamma_k \approx 0.999\text{--}0.9997$, $\tau \approx 20\text{--}67\text{ s}$) or allow a **surprise-triggered reset** when innovation $|y_{t,k} - \hat{\mu}_{t-1,k}| / \hat{\sigma}_{t-1,k}$ exceeds a threshold.
2. **Label mode interaction (M1 vs. M2 vs. M3):** How strongly does M1's pre-event unobservability pull shared trunk features toward the nominal mode (given $77\text{--}98\%$ nominal rows)? Should world-constant heads use **stop-gradient or separate slow trunk capacity** so fast-state losses (`vx`, `contact`) do not drown out rare constant gradients?
3. **Actual Pi-class CPU profiling:** Latency numbers above are analytical estimates; we need a 10-minute microbenchmark on the exact target board (Pi 4 vs. Pi 5, OS kernel, ONNX Runtime vs. libtorch, pinned single-core with S4 actor running concurrently) to lock the hard FLOP/op-count ceiling.
4. **Head architecture vs. trunk bottleneck:** `nets.py` uses one shared linear `Heads` layer for all 53 targets and single-Gaussian NLL. For bimodal posteriors (e.g., $85\%$ nominal pile + $15\%$ off-nominal tail before an event, or M2 truncated lower bounds), is single-Gaussian NLL forcing the trunk to mis-estimate $\sigma$ compared to a 2-component MDN or histogram/quantile head?
5. **Self-supervised auxiliary loss (`o_{t+1}` / H5):** Given $38.5\%$ falls and 8 driver policies, does adding a lightweight next-frame prediction head (as in DreamWaQ) improve held-out driver generalization on world constants, or does it consume $0.4\text{M}$ trunk capacity needed for `grip`/`motor`?

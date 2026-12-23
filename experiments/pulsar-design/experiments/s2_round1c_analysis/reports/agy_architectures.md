### 0. Diagnosis: Why Round-1 H1 Underperformed (Before Picking a New Architecture)

Inspecting `pipeline/guesser.py` and `pipeline/train.py`, H1’s Round-1 failure (*train ~1.1 vs val ~1.85 by epoch 2–5, “did not properly respond”*) is caused by **both** architectural bottlenecks and loss/training pathologies that will hurt *any* new backbone unless fixed together:

1. **Unregularized dense first layer memorizes trajectories:** Flattening F1+F2+F3+H2 convs puts ~350–400k of H1’s 413k weights into a single `Linear(1218 + n_conv, 256)` with **no LayerNorm, no residual connections, and zero Dropout**. It discards temporal shift-invariance and memorizes training episodes in 3 epochs.
2. **Heteroscedastic NLL gradient collapse & `use_*` dominance:**
   - `LOG_SIG = (-7.0, 5.0)` lets $\sigma \to e^{-7} \approx 9\times 10^{-4}$. Since $\partial \mathcal{L}_{\text{NLL}}/\partial \mu \propto 1/\sigma^2$, easy targets (`use_*`, `slope`, `height`) receive **$10^2\text{–}10^5\times$ larger gradients** than hard/censored targets (`vx`, `payload`, `grip`, `motor`, `cmd_delay_ms`). The network collapses $\sigma$ on easy targets and lazily falls back to the prior mean + wide $\sigma$ on hard targets.
   - `DEFAULT_GUESSES` has **42 Gaussian + 11 Bernoulli = 53 guesses**, of which the 16 `use_*` joint torques make up **38% (16/42)** of the flat Gaussian NLL average, starving the 128-dim trunk (`128 -> 95` linear readout).
3. **Random-noise start fill corrupts temporal filters:** Injecting $\mathcal{N}(0,1)$ noise into masked F1/F2 slots creates huge artificial step edges at the mask boundary, poisoning H2’s `Conv1d(k=2,3,5)` derivative filters throughout the first second.
4. **Sequence-path memory & normalization bugs in `train.py` / `guesser.py`:**
   - `SequenceGuesser` duplicates `f12` (1,080 floats) at every timestep. On 20,480 training episodes $\times 600$ steps, `_pad(st, device)` would allocate **~56 GB VRAM** (vs **2.95 GB** for raw 60-channel `ch` alone!).
   - `SequenceGuesser.forward` drops mask handling on `f12`, and `train.py` averages sequence loss per batch (`count + 1`) rather than per valid step.

#### Mandatory Shared Pipeline Fixes (Applied to H1 Baseline & All 4 Candidates)
- **$\beta$-NLL ($\beta = 0.5$) + tighter spread clamp:** Clamp `LOG_SIG = (-3.5, 2.5)` ($\sigma \in [0.03, 12]$ in standardized units) and weight per-element Gaussian NLL gradients by $\text{sg}(\sigma^{2\beta})$ during backprop (still logging exact unweighted NLL for eval/early-stop).
- **Group-balanced loss:** Average NLL within physical target groups (weighting the 16 `use_*` terms by $1/4$ so they don't drown out `vx`, `payload`, `grip`, `motor`, `delay`).
- **Optimization & early stopping:** Linear LR warmup (3 epochs) + cosine decay (instead of `ReduceLROnPlateau` firing after overfitting), `Dropout(0.1)`, and the decided **per-guess normalized skill early stop** (mean clipped val NLL improvement over train prior across guesses).
- **Apples-to-apples sequence evaluation:** Score feature-path and sequence-path models on the exact same test step indices.

---

### 1. The 4 Candidate Architectures

All 4 models are sized to **372k–419k deployed parameters** (matching H1’s ~413k budget so experiments test inductive bias, not model size), preserve the exact `to_units` / `c_k` / H5 summary `m` (32-dim) contract, and accept H4 physics channels (`C=60` base; `C≈84` with H4).

Target grouping used by the grouped heads (all 53 guesses in `targets.py`):
- **Fast Kinematics & Per-Joint/Wheel (26 gauss + 9 bern):** `vx, vy, vz, vx_com, vy_com, height`, `slip_4`, `use_16`, `contact_4`, `slip_flag_4`, `saturated`.
- **Delays & Transient Events (3 gauss + 2 bern):** `cmd_delay_ms, obs_delay_ms, tick_s`, `push_recent, drop_recent`.
- **Terrain & Slow/Censored World (13 gauss):** `slope, side_slope, rolling, sinkage, stickiness` (medium) + `grip, motor, payload, payload_z, air_drag, resistance, bus_sag, battery_r` (slow/censored).

---

#### Candidate A: `TCN-DualHead` (Causal Dilated TCN + Multi-Scale EMA + Grouped Heads)
*A clean, shift-invariant, feed-forward upgrade over H1+H2.*

```text
Raw window X[t-30:t] (31 x 60)                        4-Scale Bias-Corrected EMA (4 x 60) + log_age (1)
   │                                                     │ [T = 0.25, 0.75, 2.0, 5.0 s]
   ├──► CausalConv1d(60->32, k=3, d=1) ─► deriv (32)     ▼
   │                                                  LN(241) -> Linear(241->128) -> SiLU -> Drop(0.1)
   ▼                                                  -> Linear(128->96) -> LN(96) ──► slow (96)
Linear(60->96) -> LN -> SiLU                                                           │
   ▼                                                                                   │
4x Pre-LN Causal TCN ResBlocks (96->96, k=3, dilations d=1,2,4,8; RF = 31 frames = 620 ms)
   │  [each: LN -> CausalConv1d(96,96,k=3,d) -> SiLU -> Drop(0.1) -> Linear(96,96) + res]
   ▼                                                                                   │
fast_tcn (96)                                                                          │
   │                                                                                   │
   └──────────────► Concat [fast_tcn(96), deriv(32), slow(96)] = 224 ◄─────────────────┘
                                     │
                    Linear(224->192) -> LN -> SiLU -> Drop(0.1) ─► shared (192)
                     │               │                │                │
         ┌───────────┘       ┌───────┘        ┌───────┘                └──► Linear(192->32) -> m (H5)
         ▼                   ▼                ▼                              (+ train-only decoder)
  [Fast(128), Shared(192)] [Fast, Shared]  [Slow(96), Shared(192)]
   Linear(320->128->61)    Linear(320->64->8) Linear(288->128->78)
   Fast Kin + Joints       Delays + Events   13 Terrain/World (2-MDN)
   (26 Gauss + 9 Bern)     (3 Gauss + 2 Bern) (13 x 2 x 3 params)
```

- **Input representation:** Split dual-rate input: (1) contiguous raw window of the last 31 frames (620 ms, ~1–2 gait cycles + all 0–60 ms delays), plus (2) 4 bias-corrected EMAs ($T \in \{0.25, 0.75, 2.0, 5.0\}\text{ s}$) and scalar age $\log(1 + t/50)$. No thinned F2 grid needed.
- **Temporal module:** 4-block causal dilated 1D TCN (dilations $1,2,4,8$, kernel $k=3$, receptive field 31 frames) + parallel 3-frame raw derivative conv (`k=3`) for crisp delay/impulse detection.
- **Heads & uncertainty:** 3 grouped MLP heads preventing gradient interference. Gaussian ($\beta$-NLL) + `c_k` for fast kinematics/delays, Bernoulli for yes/no, and **2-component MDN** on the 13 terrain/slow-world targets to represent skewed/censored posteriors (exact mean & variance readout via `Heads` in `guesser.py`).
- **Parameter count:**
  - Stem (`6,048`) + 4× TCN blocks (`148,992`) + deriv conv (`5,792`) + Slow EMA MLP (`44,034`) + Fusion (`43,584`) + 3 Grouped Heads (`49,213 + 21,192 + 47,310 = 117,715`) + H5 summary (`6,176`) = **372,341 deployed params** (**396,571** during training with 24.2k H5 decoder).
- **Raspberry Pi 4 CPU latency:** Using causal ring-buffer activation caching (4 buffers of `16×96` = 24 KB, L1/L2 resident), each 20 ms tick computes **only 1 step** per conv layer: **~365k MACs**, 1.49 MB weights read → **~1.0–1.5 ms p50 (< 2.5 ms p99)** on 1 Cortex-A72 thread (ONNX Runtime / TorchScript fp32). Fits comfortably with a 1M-param policy (~3–5 ms).
- **Episode start & missing history:** **Zero-pad** missing past frames (no random Gaussian noise!) with partial-convolution scaling (or mask channel concatenated to stem) so derivative filters never see fake jump discontinuities; EMA branch uses Option C bias correction $s_t/(1-a^n)$ + `log_age`.
- **Why it generalizes better than H1 on 32k episodes:** Replaces H1’s unregularized 406k-weight dense layer with shift-invariant weight-shared temporal convolutions (~25× fewer spatial-temporal parameters per frame), adds LN + dropout + residual pathways, and decouples fast torque/kinematics from slow world estimates via grouped heads.

---

#### Candidate B: `MT-GRU` (Multi-Timescale Conv-GRU Belief Filter)
*An online learned Bayesian filter with Chrono-initialized event-latching memory.*

```text
Streaming raw frame x_t (60) + age_t (1)  [no F1/F2/F3 feature vector!]
   │
   ▼
Linear(61->96) -> LN -> SiLU ─► stem_t (96)
   │                                │
   ├──► CausalConv1d(96->96, k=5)   │   [100 ms local lag/derivative filter]
   │        -> LN -> SiLU           │
   ▼                                ▼
Concat [conv_t(96), stem_t(96)] = 192 -> Linear(192->128) -> LN -> SiLU ─► feat_t (128)
   │                                                                          │
   ▼                                                                          │
Fast GRUCell(128 -> 128) + LN ────────────────────► h_fast_t (128)            │
   [standard init; tracks 20 ms - 1.5 s dynamics]      │   │                  │
   │                                                   │   └─► Concat [feat_t(128), h_fast_t(128)] = 256
   │                                                   │                │
   │   ┌───────────────────────────────────────────────┘                ▼
   │   │                                                 Slow Chrono-GRUCell(256 -> 128) + LN ─► h_slow_t (128)
   │   │                                                 [update-gate bias b_z ~ -log U(5,500) steps: 0.1s..10s]
   │   ▼                                                                │
   │ Concat [feat_t(128), h_fast_t(128)] = 256           Concat [h_fast_t(128), h_slow_t(128)] = 256
   │   │                                                   │                              │
   │   ▼                                                   ▼                              ▼
   │ Linear(256->128)->LN->SiLU->Drop(0.1)               Linear(256->128)->LN->SiLU->Drop Linear(256->32) -> m (H5)
   │ -> Linear(128->69)                                  -> Linear(128->78)               (+ train-only decoder)
   │ Fast Kin + Joints + Delays + Events                 13 Terrain/World (2-MDN)
   │ (29 Gauss + 11 Bern)                                (13 x 2 x 3 params)
```

- **Input representation:** Pure **raw streaming sequence** $x_t \in \mathbb{R}^{60}$ (+ scalar `age_t = 1 - exp(-t/25)`). Eliminates `f12` completely—shrinking 20.5k-episode GPU training memory from ~56 GB down to **2.95 GB**.
- **Temporal module:**
  1. 5-frame local `CausalConv1d` (100 ms) explicitly extracts finite differences, wheel slip transients, and 0–60 ms action-to-motion lags before recurrence.
  2. **Tier 1 (`Fast GRU`, 128):** Tracks instantaneous kinematics, contact, slip, torque use, pushes, and delays.
  3. **Tier 2 (`Slow Chrono-GRU`, 128):** Takes `[feat_t, h_fast_t]` with **Chrono-initialized update-gate bias** $b_z \sim -\log \mathcal{U}(5, 500)$ steps (effective decay constants spanning 0.1 s to 10 s). Crucially, unlike linear EMAs, its nonlinear update gate can **open during a brief slip/saturation burst and latch the inferred `grip` or `motor` strength for the rest of the episode** without exponential decay.
- **Heads & uncertainty:** Split Fast Head (Gaussian $\beta$-NLL + Bernoulli) and Slow World Head (2-component MDN + `c_k` calibration; also directly compatible with Candidate C’s HL-Gauss head as an ablation).
- **Parameter count:**
  - Stem (`6,144`) + k=5 Conv (`46,368`) + Merge (`24,960`) + Fast GRU+LN+`h0` (`99,456`) + Slow GRU+LN+`h0` (`148,608`) + Fast Head (`42,053`) + Slow MDN Head (`43,214`) + H5 summary (`8,224`) = **419,027 deployed params** (**443,257** with H5 decoder).
- **Raspberry Pi 4 CPU latency:** Strict $O(1)$ per tick. Persistent state is 4 stem frames `(4,96)` + `h_fast(128)` + `h_slow(128)` = **2.5 KB**. Compute = **~415k MACs**, 1.67 MB weight read → **~1.2–1.8 ms p50 (< 3.0 ms p99)** on 1 thread.
- **Episode start & missing history:** **Zero fake fill.** On `episode_started()`, reset `h_fast = h_fast_0` and `h_slow = h_slow_0` (learned prior states) and zero-pad the 4-frame conv buffer. At $t=0$, the learned initial states output the exact prior mean & spread cleanly and smoothly tighten as evidence arrives.
- **Why it generalizes better than H1 on 32k episodes:** Trains end-to-end on all 600 steps per episode (not just thinned snapshots), adapts its memory horizon *online* based on whether informative events occur (solving the censored `grip`/`motor`/`payload` problem), and eliminates the 1,218-dim dense memorization bottleneck.

---

#### Candidate C: `RG-LRU-Dist` (Real-Gated Diagonal State-Space Model + HL-Gauss Distributional Head)
*The continuous-time generalization of Fade C, paired with bin-based uncertainty that eliminates Gaussian NLL collapse.*

```text
Streaming raw frame x_t (60) + age_t (1)
   │
   ▼
Linear(61->112) -> RMSNorm -> SiLU ─► u_0 (112)
   │
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3x Residual RG-LRU Blocks (d=112, FFN=168)                              │
│  1. RMSNorm -> Linear(112->224) -> split [x(112), gate g(112)]          │
│  2. DepthwiseCausalConv1d(112, k=4) [80 ms lag/derivative]              │
│  3. RG-LRU diagonal recurrence:                                         │
│       r_t = sigmoid(W_r x_t),  i_t = sigmoid(W_i x_t)                   │
│       a_t = exp(-c * softplus(Lambda) * r_t)   [init T in 0.04..15 s]   │
│       h_t = a_t * h_{t-1} + sqrt(1 - a_t^2) * (i_t * x_t)               │
│  4. Linear(112->112) on (SiLU(g) * h_t) + residual                      │
│  5. RMSNorm -> Linear(112->168) -> SiLU -> Drop(0.1) -> Linear(168->112)│
└─────────────────────────────────────────────────────────────────────────┘
   │ (tap h1 after Block 1 = fast, h3 after Block 3 = deep/slow)
   │
   ├──► Concat [h1(112), h3(112)] = 224 -> Linear(224->112)->RMSNorm->SiLU->Linear(112->69)
   │      Fast Kin + Joints + Delays + Events (29 Gauss + 11 Bern)
   │
   ├──► h3(112) -> Linear(112->128)->RMSNorm->SiLU->Linear(128->312)
   │      13 Terrain/World via HL-Gauss (24 bins/target -> softmax -> closed-form mu, sigma)
   │
   └──► h3(112) -> Linear(112->32) -> m (H5 summary)  (+ train-only decoder)
```

- **Input representation:** Pure **raw streaming sequence** $x_t \in \mathbb{R}^{60}$ (+ `age_t`).
- **Temporal module:** 3 stacked **Real-Gated Linear Recurrent Unit (RG-LRU)** blocks (Griffin/Hawk-style diagonal SSM), each combining a lightweight `k=4` depthwise causal conv (80 ms lag) with an input-gated diagonal recurrence $h_t = a_t \odot h_{t-1} + \sqrt{1-a_t^2}\odot (i_t \odot x_t)$ where $\Lambda$ is log-uniformly initialized across $T \in [0.04\text{ s}, 15\text{ s}]$.
  - Directly generalizes Fade C from uncoupled scalar EMAs on raw channels to deep, **event-gated** multi-timescale state-space filtering (when $r_t \to 0$, $a_t \to 1$ and the state latches; when an event hits, $r_t \to 1$ and it updates).
  - Pure elementwise recurrence ($O(d)$ instead of GRU’s $O(d^2)$) with an exact parallel associative scan on A100 and trivial 5-line step update on Pi 4.
  - Naturally extensible to variable `tick_s` by multiplying $\Lambda$ by $\Delta t / 0.02$.
- **Heads & uncertainty:**
  - Fast targets (29 gauss + 11 bern): tap both Block 1 (`h1`, crisp fast signals) and Block 3 (`h3`, global context) → Gaussian ($\beta$-NLL) + Bernoulli.
  - **13 Terrain/Slow World targets: HL-Gauss (Histogram Loss with Gaussian target smoothing, $B = 24$ bins per target)** spanning $[-3.5, +3.5]$ standardized units (or physical bounds like $\ln \mu$).
    - **Why HL-Gauss:** Converts regression into bounded cross-entropy (gradients $\in [-1, 1]$, zero $1/\sigma^2$ explosion), naturally represents **truncated/censored lower-bound posteriors** (flat mass above $\mu_{\text{lb}}$) and **bimodal/skewed beliefs** without MDN mode collapse, and still exports exact $\mu = \sum_b p_b c_b$ and $\sigma = \sqrt{\sum_b p_b (c_b - \mu)^2}$ calibrated by `c_k`!
- **Parameter count:**
  - Stem (`7,056`) + 3× RG-LRU blocks (`3 × 102,200 = 306,600`) + Fast Head (`33,109`) + HL-Gauss Slow Head (`54,840`) + H5 summary (`3,616`) = **405,221 deployed params** (**429,451** with H5 decoder).
- **Raspberry Pi 4 CPU latency:** Strict $O(1)$ per tick. Persistent state = 3 blocks $\times$ (`3×112` conv buffer + `h(112)`) = **5.4 KB**. Compute = **~400k MACs**, 1.62 MB weight read → **~1.3–2.0 ms p50 (< 3.5 ms p99)** on 1 thread.
- **Episode start & missing history:** Learned prior state $h_0 \in \mathbb{R}^{112}$ per block + zero-padded 3-frame depthwise conv buffer + `age_t`. No random fill.
- **Why it generalizes better than H1 on 32k episodes:** Diagonal recurrence acts as a strong structural regularizer (no dense $d\times d$ recurrent matrix overfitting), log-uniform continuous-time decay matches physical timescales, and HL-Gauss completely prevents the heteroscedastic NLL overconfidence that degraded H1 on hard world parameters.

---

#### Candidate D: `PhysTok-XFormer` (Layered-Token Cross-Attention Transformer with Inter-Group De-Mixing)
*Fixes the “linear-averaging only” limitation of `guesser.py`’s `Attention` rival and explicitly models cross-target de-mixing (`payload | slope, grip`).*

```text
F1 (10x60) ──► CausalConv1d(60->96, k=3) ──► 10 tokens ─┐
F2 (8x60)  ──► Linear(60->96)            ──►  8 tokens ─┼─► 22 Tokens (22 x 96) + Pos/Type Emb + LN
F3 (4x60)  ──► Linear(60->96)            ──►  4 tokens ─┘      │ [mask=0 tokens get -inf attn mask]
                                                               ▼
                                          2x Pre-LN Self-Attention Encoder Layers
                                          (d=96, 4 heads, FFN=192, Drop=0.1; 22x22)
                                                               │
                                                               ▼
8 Learned Semantic Queries ───────► 1x Cross-Attention (8 queries x 22 tokens, d=96, 4h, FFN=192)
[vel, contact_slip, torque_use,        [produces readable alpha_group(age) attention maps!]
 delay_events, terrain, grip_motor,                            │
 mass_power, summary_m]                                        ▼
                                    1x Inter-Group Self-Attention (8x8, d=96, 4h, FFN=192)
                                       [e.g., mass_power reads terrain slope & knee torque!]
                                                               │
                                                               ▼
                                    7 Per-Group MLP Heads (96->64->n_out_g) + Summary Linear(96->32)
                                    [Gauss/Bern for fast/terrain; 2-MDN for grip_motor & mass_power]
```

- **Input representation:** Layered history as **22 frame tokens**: 10 F1 raw tokens (pre-filtered by a local `k=3` causal conv so tokens encode derivatives/lags before attention), 8 thinned F2 tokens, and 4 bias-corrected EMA F3 tokens ($T = 0.25, 0.75, 2.0, 5.0\text{ s}$), plus the existing 18-bit `mask` from `sense.py`.
- **Temporal module:** 2-layer Pre-LN Transformer encoder (`d=96`, 4 heads, FFN `192`) over the 22 tokens (enabling nonlinear cross-time comparisons like `a_{t-d}` vs `dq_t` that `guesser.py`’s current `Attention` cannot express), followed by Perceiver-style cross-attention from 8 semantic group queries and a 1-layer **inter-group self-attention** among the 8 latents.
- **Heads & uncertainty:** 7 dedicated per-group heads (`96 -> 64 -> n_out_g`) + H5 summary `m`. Gaussian ($\beta$-NLL) + Bernoulli for fast/terrain groups; 2-component MDN for `grip_motor` and `mass_power`.
- **Parameter count:**
  - Tokenizers + embeddings (`31,392`) + 2× Token Self-Attn (`149,568`) + Cross-Attn (`75,744`) + Inter-Group Self-Attn (`74,784`) + 7 Group Heads + Summary (`55,711`) = **387,199 deployed params** (**411,429** with H5 decoder).
- **Raspberry Pi 4 CPU latency:** Runs over all 22 tokens every tick (**non-streaming** across the window): **~5.2M MACs** (vs ~0.4M for A/B/C) + softmax/transpose overhead → **~3.5–5.5 ms p50 (~7–9 ms p99)** on 1 thread. Still fits in 20 ms alongside a ~4 ms policy, but leaves much tighter p99 margin than A/B/C (can be trimmed to ~1.8 ms with 1 encoder layer + `d=64` if needed).
- **Episode start & missing history:** Exact **`-inf` attention masking** on missing F1/F2 tokens (`mask == 0`) in both self-attention and cross-attention—zero contribution from uninitialized slots, while F3 tokens stay valid via Option C bias correction.
- **Why it generalizes better than H1 on 32k episodes:** Exact missing-token masking eliminates start-of-episode corruption; shared per-token projections + attention prevent the dense input layer from memorizing absolute frame indices; and **inter-group self-attention** directly addresses known cross-target mixing (letting `mass_power` condition `payload` on `terrain`’s `slope` and `torque_use`’s knee torques).

---

### 2. Comparison Summary & Ranking

| Rank | Candidate | Input | Temporal Core | Slow Head | Deployed Params | Est. Pi 4 Latency (1T fp32) | Memory Mechanism | Training VRAM (20.5k eps) |
|---:|---|---|---|---|---:|---:|---|---|
| **1** | **B: `MT-GRU`** | Raw stream (60 ch) | `k=5` Conv + 2-tier Fast / Chrono-Slow GRU | 2-MDN (or HL-Gauss) | **419k** | **1.2–1.8 ms** ($O(1)$) | **Nonlinear event-latching** (up to 12 s) | **~3.0 GB** |
| **2** | **C: `RG-LRU-Dist`** | Raw stream (60 ch) | 3× `k=4` DWConv + Gated Diagonal SSM | **HL-Gauss (24 bins)** | **405k** | **1.3–2.0 ms** ($O(1)$) | **Gated diagonal continuous-time** | **~3.0 GB** |
| **3** | **A: `TCN-DualHead`** | 31-frame win + 4 EMAs | 4-block Causal Dilated TCN + `k=3` deriv | 2-MDN | **372k** | **1.0–1.5 ms** ($O(1)$ cache) | Fixed linear EMAs (no latching) | **~11 GB** (thinned) |
| **4** | **D: `PhysTok-XFormer`** | 22 tokens (F1+F2+F3) | 2L Self-Attn + Group Cross-Attn + Inter-Group SA | 2-MDN | **387k** | **3.5–5.5 ms** (5.2M MACs) | Fixed linear EMAs + attn routing | **~11 GB** (thinned) |
| *Base* | *H1 (fixed pipeline)* | 1,218 flat + H2 conv | Dense `256-128` MLP | 1-Gauss | *413k* | *~1.2 ms* | Fixed 2 EMAs | *~11 GB* |

#### Rationale for Ranking
1. **#1 `MT-GRU`:** Strongest inductive-bias match to this POMDP. Censored parameters (`grip`, `motor`, `payload`, `battery_r`) require **event-gated latching**—retaining a 200 ms slip or saturation observation for 10+ seconds—which a Chrono-initialized slow GRU performs natively, while the `k=5` conv + fast GRU handles 20–100 ms lags and kinematics. Uses stock fused cuDNN `nn.GRU` (fast, zero custom-kernel risk), streams in ~1.5 ms on Pi 4, and uses 4–18× less VRAM than windowed/hybrid models.
2. **#2 `RG-LRU-Dist`:** Best theoretical generalization of Fade C and cleanest uncertainty head (HL-Gauss). Ranked #2 only because its associative scan / ONNX export needs slightly more engineering care than `nn.GRU`. Notably, **its HL-Gauss slow head is drop-in portable onto #1 `MT-GRU`**—a key Phase 2 ablation.
3. **#3 `TCN-DualHead`:** Fastest to implement and lowest risk on fast kinematics/delays (`vx`, `vx_com`, `slip`, `cmd/obs_delay_ms`), with the lowest Pi 4 latency (~1.2 ms). Ranked #3 because its slow memory is still linear EMA, so brief `grip`/`motor` cues decay exponentially.
4. **#4 `PhysTok-XFormer`:** Best diagnostic/interpretability model (attention maps over age + explicit inter-group de-mixing for `payload | slope`). Ranked #4 because it is 3–4× slower on Pi 4 (tight p99 budget), still relies on linear F3 EMAs beyond 1 s, and transformers typically trail recurrent/TCN inductive biases on 50 Hz sensor streams.

---

### 3. What Each Experiment Proves (Falsifiable Predictions)

| Experiment / Comparison | Hypothesis Tested | Falsifiable Prediction / Win Criterion |
|---|---|---|
| **H1 (raw) vs H1 (fixed pipeline)** | Round-1 collapse was caused by `use_*` dominance, $1/\sigma^2$ NLL explosion, and missing regularization. | Fixed H1 trains past epoch 15 without val-NLL divergence, improves hard-target $R^2$ (`vx`, `payload`, `cmd_delay_ms`) by $\ge +0.10$, and cuts train–val gap by $>50\%$. |
| **A (`TCN-DualHead`) vs Fixed H1** | Shift-invariant causal filtering + grouped heads beat dense F1+F2+H2 flattening. | A beats Fixed H1 on fast kinematics (`vx_com` $R^2$, `slip` RMSE), cuts `cmd_delay_ms` / `obs_delay_ms` RMSE by $\ge 20\%$, and improves `first_second` slice NLL via zero-pad vs random fill. |
| **B (`MT-GRU`) vs A (`TCN-DualHead`)** | Event-gated nonlinear latching beats linear EMAs on censored parameters. | On the **post-event slice** (`t > t_event + 3s` after a slip or saturation burst), B retains significantly higher `grip` / `motor` $R^2$ and lower NLL than A (whose EMA decays away). |
| **C (`RG-LRU-Dist`) vs B (`MT-GRU`)** | (a) Gated diagonal SSM matches/beats dense GRU with better generalization; (b) HL-Gauss beats 2-MDN on censored/skewed world targets. | C matches B on kinematics while improving slow-world CRPS, ECE/coverage, and **bound-violation rate** (predicting $\hat{\mu} < \mu_{\text{lb}}$), and generalizes better on extreme `tick_s` slices. |
| **D (`PhysTok-XFormer`) vs A & B** | Explicit inter-group self-attention reduces error mixing between coupled physical parameters. | D achieves the lowest **partial correlation** $\text{corr}(e_{\text{payload}}, \text{slope})$ and lowest `payload` error on high-slope ($|\theta| > 8^\circ$) slices, while exposing readable $\alpha_{\text{group}}(\text{age})$ profiles matching theoretical $T^*_k$. |

---

### 4. Concrete Test Plan (2× A100 80 GB, 32,000-Episode Dataset)

**Dataset footprint (32k episodes, 64/16/20 episode split):** ~20,480 train / 5,120 val / 6,400 test episodes (~9.2M unthinned / ~2.3M 4×-thinned train frames). Use `bf16` mixed precision on A100, shared `S2_FEATURE_CACHE` for A/D/H1, and GPU-batched permutation importance in `train.py`.

#### Phase 0: Pipeline Fix Gate (~25 min wall-clock on 2× A100)
- **Runs (4 total):** `H1_raw` vs `H1_fixed` ($\beta$-NLL + group balance + `LOG_SIG(-3.5, 2.5)` + LN/Drop + warmup/cosine + per-guess early stop) $\times$ 2 seeds.
- **Gate:** Confirm `H1_fixed` eliminates epoch-3 overfitting and cleanly beats blind baselines (`vx` $R^2 \gg 0.41$, `payload` $R^2 \gg 0.008$) before launching the architecture sweep.

#### Phase 1: Core Architecture Bake-Off (~2.5 h wall-clock on 2× A100)
- **Runs (15 total):** `H1_fixed`, `A (TCN-DualHead)`, `B (MT-GRU)`, `C (RG-LRU-Dist)`, `D (PhysTok-XFormer)` $\times$ **3 seeds** (`seed ∈ {0, 1, 2}`), all with H5 on (`m=32`, `w=0.5`), H4 off (60 ch), M1 labels, and identical `train/val/test` splits.
- **Parallelism & per-run time on 1× A100 (2 runs in parallel across 2 GPUs):**
  - `H1_fixed`: ~2 min/run (batch 2048, 50 ep)
  - `A (TCN-DualHead)`: ~5 min/run (batch 2048, 50 ep)
  - `B (MT-GRU)`: ~6 min/run (seq_batch 128, full 600 steps, fused cuDNN GRU, 50 ep)
  - `C (RG-LRU-Dist)`: ~10 min/run (seq_batch 128, associative scan, 50 ep)
  - `D (PhysTok-XFormer)`: ~9 min/run (batch 2048, 50 ep)
  - Total GPU-hours: ~1.6 GPU-h (~50 min training + ~1.5 h eval/report/bootstrap across 2 GPUs).

#### Phase 2: Decoupled Ablations on Top 2 Winners (~3.5 h wall-clock on 2× A100)
Run **3 seeds** per arm on the top 2 backbones from Phase 1 (expecting B and C, or B and A):
1. **Slow-Head / Uncertainty Swap (decouples head from backbone):** 1-Gauss ($\beta$-NLL) vs 2-MDN vs **HL-Gauss (24 bins)** on the 13 slow/terrain guesses (e.g., testing **`MT-GRU + HL-Gauss`**!).
2. **H4 Physics Channels:** Off (60 ch) vs On (~84 ch: PD torque, $\omega r$, $-\arcsin g_x, \arcsin g_y$).
3. **H5 Next-Frame Loss:** Off vs On (`w=0.5`) — checks whether predicting `nxt` regularizes `m` or steals capacity from slow world parameters.
4. **Hidden-Three Label Modes:** `M1` (true value) vs `M2` (running lower bound until event) vs `M3` (always-visible grip margin / torque headroom) for `grip` and `motor`.
5. **Generalization Stress Tests (on the single overall winner, 3 seeds):**
   - **Data-scaling curve:** 25% / 50% / 100% of the 20.5k train episodes (confirm whether 32k saturates or still drops steeply).
   - **Leave-One-Driver-Out (LODO):** Hold out `superspeed` (and separately `C_full_s2`) completely from training; evaluate zero-shot transfer to prove physics learning rather than driver-style memorization.

#### Phase 3: Metrics, Win Rule & Pi 4 Deployment Gate
- **Primary selection metrics (all with 95% episode-bootstrap CIs):**
  - *Accuracy:* Per-group normalized skill score (mean $\Delta\text{NLL}$ vs prior), per-guess $R^2$ / RMSE (must beat `vx` $R^2=0.41$ and `payload` $R^2=0.008$ by wide margins), yes/no PR-AUC & ROC-AUC.
  - *Uncertainty & Censoring:* Post-`c_k` 1$\sigma$/2$\sigma$ coverage (target $68\pm 3\%$ / $95\pm 2\%$), CRPS, KL($z \parallel \mathcal{N}(0,1)$), and bound-violation rate on `grip`/`motor` sliced by **event unseen vs event seen (+3 s later)**.
  - *De-mixing & Robustness:* Partial correlation $\text{corr}(e_{\text{payload}}, \text{slope} \mid \text{grip})$, `first_second` slice (`t < 1.0 s`), high-difficulty slice (`k_hard >= 12`), and LODO driver transfer.
  - *Latency / Runtime:* Export winner to ONNX Runtime / TorchScript (fp32), verify exact `streaming == batch` parity (`max |diff| < 1e-5`), and confirm **guesser + 1M-param policy p99 < 15 ms** (leaving 5 ms OS/I/O margin inside the 20 ms tick) on Raspberry Pi 4.

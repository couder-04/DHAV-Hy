Below is a literature-grounded design analysis for **S4** on your 16-DoF (~23 kg) blind wheeled-legged quadruped running at 50 Hz on a Raspberry Pi-class CPU in MuJoCo/MJX. Anything I am not certain of (exact venue, year, author order, or unpublished/recent details) is explicitly tagged **UNSURE**. Where exact benchmark numbers are not recalled with certainty, I state so rather than fabricating them.

---

## 1. Training Algorithm

### Options & Literature Evidence
* **On-policy PPO / Asymmetric Actor-Critic PPO (AAC-PPO)**:
  * *Schulman et al., "Proximal Policy Optimization Algorithms", arXiv 2017*; *Pinto et al., "Asymmetric Actor Critic for Image-Based Robot Learning", RSS 2018*; *Rudin et al., "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning", CoRL 2022*.
  * Remains the **dominant workhorse** for massively parallel legged and wheeled-legged sim-to-real RL (e.g., *Lee et al., "Learning robust autonomous navigation and locomotion for wheeled-legged robots", Science Robotics 2024* — **UNSURE** exact author order). When an MJX/Isaac GPU sim runs $4\text{k}\text{–}16\text{k}$ parallel environments, PPO's sample inefficiency is mostly amortized by wall-clock throughput, while its trust-region updates remain unusually stable under aggressive domain randomization (DR), contact discontinuities, and non-stationary curricula.
* **AuxPPO / Concurrent Estimation + PPO**:
  * *Ji et al., "Concurrent Training of a Control Policy and a State Estimator for Dynamic and Robust Legged Locomotion", IEEE RA-L 2022*; *Nahrendra et al., "DreamWaQ", ICRA 2023*; *Long et al., "Hybrid Internal Model (HIMLoco)", arXiv 2023 / ICLR 2024* (**UNSURE** exact venue).
  * Adds supervised/self-supervised auxiliary losses (velocity, contact, next-state latent) to PPO's encoder. Stabilizes representation learning in blind/noisy regimes without destabilizing policy gradients.
* **Off-Policy RL (SAC, PQL, FastTD3, FastSAC)**:
  * *Haarnoja et al., "Soft Actor-Critic", ICML 2018*; *Smith et al., "A Walk in the Park: Learning to Walk in 20 Minutes With Model-Free Reinforcement Learning", RSS 2023*; *Li et al., "Parallel Q-Learning: Scaling Off-Policy Reinforcement Learning under Massively Parallel Simulation", ICML 2023*; *Seo et al., "FastTD3: Simple, Fast, and Capable Reinforcement Learning for Humanoid Control", arXiv 2025* (**UNSURE** exact venue/full author list); *FastSAC* / MuJoCo Playground off-policy variants (2025–2026, **UNSURE** exact citations).
  * **Evidence**: Classical SAC struggled to beat parallel PPO in wall-clock time on GPU sims due to replay-buffer overhead and Q-value instability under severe DR. However, recent massively parallel off-policy methods (**FastTD3**, **FastSAC**, **PQL**) combine distributional critics (C51), LayerNorm, large batch sizes, and clipped noise to match or beat PPO in wall-clock time and final reward on MJX/IsaacLab locomotion tasks (exact speedup/return numbers not recalled with certainty).
  * **Caveat for your task**: Off-policy replay buffers lag behind rapidly changing **adaptive curricula** and **DR distributions** (stale transitions from easier terrains/lower pushes contaminate Q-targets), and off-policy critics are historically more sensitive to sparse catastrophic termination penalties ("one fall = run lost") and non-Markovian partial observability (blind history/recurrence is much messier in off-policy replay buffers than in on-policy rollouts).
* **Model-Based RL (DreamerV3, TD-MPC2)**:
  * *Hafner et al., "Mastering Diverse Domains through World Models" (DreamerV3), arXiv 2023 / Nature 2025* (**UNSURE** exact Nature year); *Hansen et al., "TD-MPC2: Scalable, Robust World Models for Continuous Control", ICLR 2024*.
  * Great when real-world or slow-sim sample efficiency is the bottleneck; generally **worse wall-clock and contact precision** than model-free RL when you already have a fast MJX simulator (detailed further in Q3).
* **Evolution Strategies (ES / ARS)**:
  * *Salimans et al., "Evolution Strategies as a Scalable Alternative to Reinforcement Learning", arXiv 2017*; *Mania et al., "Simple Random Search Provides a Competitive Approach to Reinforcement Learning" (ARS), NeurIPS 2018*.
  * Handles non-differentiable, long-horizon, episode-level objectives directly (e.g., actual 100 m dash time with 0 falls). However, variance scales poorly with parameter count (~200k–1M params); practically unusable from scratch for high-DoF general policies, though viable as a **final fine-tuning stage** on a tiny subset of parameters (e.g., gating weights or low-dim residual).
* **Distillation (DAgger / Teacher-Student)**:
  * *Ross, Gordon, Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning" (DAgger), AISTATS 2011*; *Lee et al., Science Robotics 2020*; *Miki et al., Science Robotics 2022*.
  * **Key limitation (the "imitation gap")**: A privileged teacher with perfect ground-truth friction, CoM, and push forces learns aggressive behaviors (e.g., leaning right up to the exact friction cone) that a blind student *cannot* execute safely because the blind student must hedge against uncertainty. Asymmetric Actor-Critic (AAC) avoids this because the actor is *always* constrained to deployable inputs during RL and naturally learns information-gathering / risk-hedging behaviors.

### Pros/Cons Summary
| Algorithm | Pros for S4 | Cons for S4 |
|---|---|---|
| **Asymmetric PPO (+ Aux / Constrained)** | Rock-solid with curricula, heavy DR, CaT/CMDP, recurrence, and multi-critic decomposition; avoids teacher-student imitation gap. | Lower sample efficiency than off-policy; requires careful entropy/KL tuning to avoid premature convergence on high-speed dash. |
| **FastTD3 / FastSAC** | Strong sample efficiency & exploration in MJX; distributional critics handle heavy-tailed risk well. | Harder with recurrent/history actors, shifting curricula/ADR, and non-stationary DR; replay buffer staleness. |
| **Teacher-Student / DAgger** | Very useful if distilling *multiple* specialist policies into one student (though MoE RL can also do this). | Imitation gap on unknown friction/payload; two-stage pipeline overhead. |
| **Model-Based / ES** | ES optimizes true 100 m score directly (tiny param subset only). | MBRL adds model error over exact MJX; ES too high-variance for ~500k params from scratch. |

### What to Test First
**Asymmetric Actor-Critic PPO** (with adaptive KL LR schedule, LayerNorm, privileged critic, and multi-critic / CaT constraints — see Q6) as your primary engine. Once the reward/DR/evaluator pipeline is stable, run a clean side-by-side benchmark of **FastTD3** (or **FastSAC**) on the *exact same* MJX environment and stateless TCN actor to test whether off-policy distributional critics find a faster/safer dash policy.

---

## 2. Adaptation Methods (Given Existing S2 & S3)

### Literature Comparison
* **RMA**: *Kumar et al., "RMA: Rapid Motor Adaptation for Legged Robots", RSS 2021*. Phase 1 trains policy + privileged environment encoder $e_t = \mu(x_{\text{priv}})$; Phase 2 trains a 1D-CNN adaptation module $\hat{e}_t = \phi(o_{t-H:t})$ via supervised regression to match $e_t$.
  * *Weakness*: Two-stage distribution shift (policy never experiences imperfect $\hat{e}_t$ during Phase 1 unless fine-tuned); also suffers from the imitation gap if $e_t$ encodes unobservable quantities.
* **Regularized Online Adaptation (ROA)**: *Fu et al., "Deep Whole-Body Control: Learning a Unified Policy for Manipulation and Locomotion", CoRL 2022*. Single-stage: jointly trains privileged encoder and history encoder with an $L_2$ pull loss and stop-gradient, feeding the *history* encoder (or mixed) to the actor so the actor adapts to estimation error online.
* **Teacher-Student with Belief Encoder**: *Lee et al., Science Robotics 2020*; *Miki et al., Science Robotics 2022*. Privileged teacher distilled into a recurrent/TCN student with a belief encoder that reconstructs privileged state and gates exteroception/proprioception.
* **Concurrent State Estimator**: *Ji et al., IEEE RA-L 2022*. Trains an explicit state estimator (base velocity, foot height/contacts) concurrently with PPO using privileged sim targets, feeding *predicted* estimates into the actor during RL so the policy naturally learns to be robust to estimator errors.
* **DreamWaQ**: *Nahrendra, Yu, Myung, "DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning", ICRA 2023*. Single-stage asymmetric actor-critic with a $\beta$-VAE encoder (CENet) that outputs **both explicit base velocity $\hat{v}_t$ and an implicit latent $z_t$** trained to reconstruct $o_{t+1}$.
* **HIMLoco**: *Long et al., "Hybrid Internal Model", arXiv 2023 / ICLR 2024* (**UNSURE** venue). Predicts explicit $\hat{v}_t$ + an implicit latent $z_t$ trained with a contrastive/prototypical loss against next-observation embeddings (avoiding noisy pixel/raw-obs reconstruction).

### Explicit Estimates (S2/S3) vs. Implicit Latent vs. Raw History (S1)
What the literature consistently finds (especially DreamWaQ, HIMLoco, and Concurrent Estimator):
1. **Explicit estimates alone are incomplete**: Even with ~57 well-chosen physical variables in S2, critical high-frequency control cues are inevitably missing or lagged — e.g., sudden contact impact phase, nonlinear grass/turf viscoelastic drag, asymmetrical wheel-bearing stiction, early onset of a 250 N push *before* S2's filter converges, and actuator back-EMF saturation.
2. **Implicit latents alone throw away structure & calibration**: Pure RMA/implicit latents are harder to interpret, harder to bound under OOD shifts, and waste actor capacity rediscovering base velocity, slope, and payload CoM that S2 already explicitly estimates (along with calibrated uncertainty $\sigma$!).
3. **Hybrid (Explicit + Implicit/Raw) consistently wins**: DreamWaQ and HIMLoco both demonstrate that combining explicit physical estimates ($\hat{v}_t$, etc.) with an implicit proprioceptive latent outperforms either alone.

### Specific Implications for Your S1 → S2 → S3 → S4 Pipeline
* **Yes, S4 should read BOTH (S2 + S3) AND a short raw S1 history (via a small learned encoder).**
  * Let **S2 ($\mu, \sigma$)** and **S3** act as the slow/medium-timescale structured world state & safety context (payload, CoM shift, friction, slope, delays, safe command caps, fall risk).
  * Let a **lightweight raw-history branch** (last 10–25 steps of S1 = 0.2–0.5 s) give S4 direct, zero-lag reflex access for high-speed wheel slip onset, bumpy grass impacts, and 0.1 s 250 N pushes.
* **Critical trap — S2/S3 distribution shift**: If S2/S3 are trained separately and fed cleanly into S4 during RL, S4 will over-trust S2 and collapse on real grass/mud when S2's estimates lag or bias!
  * **Fix**: (a) Run the *actual* S2/S3 models (or a realistic lagged + biased + noisy surrogate) inside the MJX rollout loop during S4 training (like Ji et al. 2022), AND (b) apply **structured S2/S3 dropout / noise injection** (randomly inflate S2 $\sigma$, inject bias into friction/velocity, occasionally mask subsets of S2) so S4 learns to check S2's $\sigma$ and fall back to its raw S1 reflex branch when S2 is uncertain!

### What to Test First
Single-stage **Asymmetric PPO** where the actor takes `[current proprioception, S2 (mu, log_sigma), S3, short S1 history -> TCN/MLP implicit latent z]` with a **HIMLoco/DreamWaQ-style 1-step forward prediction auxiliary loss** on `z`, plus **S2/S3 noise + dropout augmentation** during RL. Ablate against (i) S2+S3 only (no raw S1 history) and (ii) raw S1 history only (no S2/S3) to quantify exactly how much each stream contributes.

---

## 3. World Models

### Literature on World-Model Locomotion (2022–2026)
* **DayDreamer**: *Wu, Escontrela, Hafner, Abbeel, Goldberg, "DayDreamer: World Models for Physical Robot Learning", CoRL 2022*. Trained DreamerV2 directly on a physical Unitree A1 quadruped to walk in ~1 hour of real-world experience.
* **DreamerV3**: *Hafner et al., arXiv 2023 / Nature 2025* (**UNSURE** exact year). General RSSM world model across diverse domains using symlog predictions and categorical latents.
* **WMP (World Model-based Perception)**: *Lai et al., "World Model-based Perception for Visual Legged Locomotion", arXiv 2024 / ICRA 2025* (**UNSURE** exact authors/venue). Uses a Dreamer-style RSSM world model trained in sim on proprioception + depth images to supply a filtered latent state to a PPO locomotion policy, improving blind/occluded terrain traversal.
* **TD-MPC2**: *Hansen et al., ICLR 2024*. Learns a decoder-free latent dynamics model + reward/value functions and performs online MPPI planning in latent space at test time.
* **Other 2023–2026 locomotion world-model directions**: Latent dynamics auxiliary losses (DreamWaQ 2023, HIMLoco 2024), physics-informed / learned residual dynamics models for real-world fine-tuning, and safety-filter rollout predictors (**UNSURE** specific 2025–2026 wheeled-legged world-model papers).

### Worth It Here? And 50 Hz Pi Deployment?
* **Full model-based RL (training policy inside learned imagination, Dreamer-style): NO.**
  * DayDreamer shines when you *cannot* simulate and must learn from 1 hour of real data. You have MJX generating millions of exact physics steps rapidly. Replacing MJX rollouts with learned RSSM rollouts introduces compounding model error on sharp wheel-slip transitions, 250 N impulse impacts, and grass bumps.
* **Online test-time planning (TD-MPC2 / MPPI): NO (too slow and risky on Pi CPU).**
  * At 50 Hz (20 ms total loop budget, minus I/O, S1, S2, S3 → realistic S4 budget is **< 3–5 ms** with strict tail latency), running MPPI over hundreds of latent rollouts across 16 DoF on a Raspberry Pi CPU without GPU/NPU is infeasible or forces tiny horizons/samples that cause noisy control jitter at 7.5+ m/s.
* **World-model *encoder* only (WMP / DreamWaQ / HIMLoco style): YES, cheap and useful.**
  * Running a **single-step** recurrent/encoder update (no imagination rollout at test time!) costs $<0.5$ ms on a Pi CPU, while the 1-step forward-dynamics loss during training forces the encoder to capture latent terrain softness, unmodeled drag, and contact dynamics.
* **Risks**: Compounding hallucination on OOD mud/grass if used for multi-step rollouts; decoder reconstruction losses can waste capacity on irrelevant sensor noise (prefer contrastive/latent-space prediction like HIMLoco or privileged-feature prediction rather than full raw-obs decoding).

### What to Test First
Do **not** build a full Dreamer/TD-MPC2 planner for S4. Instead, test a lightweight **1-step latent forward-prediction auxiliary loss** (HIMLoco or DreamWaQ-style) on S4's raw-history encoder during Asymmetric PPO training.

---

## 4. Gaits for a Wheeled-Legged Robot

### Key Wheeled-Legged Literature
* **ANYmal on Wheels / Swiss-Mile**:
  * *Bjelonic et al., "Keep Rollin'—Whole-Body Motion Control and Planning for Wheeled Quadrupedal Robots", IEEE RA-L 2019* and *Bjelonic et al., "Whole-Body MPC and Online Gait Sequence Generation for Wheeled-Legged Robots", IROS 2021*: Established the physics of hybrid rolling-walking (pure rolling for flat/high-speed efficiency, hybrid skating/trotting for acceleration, stairs, and rough terrain).
  * *Lee, Bjelonic, Reske, Wellhausen, Miki, Hutter, "Learning robust autonomous navigation and locomotion for wheeled-legged robots", Science Robotics 2024* (**UNSURE** exact author order): Landmark RL wheeled-legged paper demonstrating a single learned RL controller unifying smooth rolling, stepping over obstacles/stairs, high-speed traversal, and robust disturbance recovery.
* **Unitree B2-W / Go2-W and 2024–2026 Wheeled-Legged RL**:
  * Multiple recent RL works on Unitree Go2-W / B2-W and custom wheeled quadrupeds (e.g., Isaac Gym / IsaacLab wheeled-legged policies combining wheel velocity + leg position control, hybrid rolling-jumping/stepping, and unified agile locomotion — **UNSURE** of exact paper titles/authors/venues for 2024–2026 B2-W/Go2-W papers, so I won't cite unverified titles).
  * Consistent finding across wheeled-legged RL: letting the policy freely coordinate wheel velocities with leg joints—rather than rigidly prescribing a legged gait—allows **emergent active-suspension rolling** on smooth/semi-rough surfaces and **emergent stepping/skating** under large disturbances, high friction loss, or obstacles.

### Gait Paradigms & How One Policy Holds Many Gaits Smoothly
1. **Emergent Gaits via Energy / CoT Minimization**:
   * *Fu et al., "Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots", CoRL 2021*.
   * On a wheeled-legged robot, minimizing mechanical power / CoT naturally discovers **rolling with active leg suspension** at steady speeds (vastly lower CoT than trotting/galloping), while keeping leg stepping available for standing-start launch, mud recovery, and 250 N pushes.
   * *Physical speed-ceiling check*: Whether pure rolling or hybrid **wheel-assisted galloping/skating** wins the 100 m dash depends on your **wheel motor no-load speed and torque-speed curve**. If wheels can reach >8–9 m/s with torque margin, pure rolling + active suspension + leg-assisted launch is faster, lower-CoT, and dramatically safer (fewer flight phases = fewer falls on grass/mud). Only if wheel max RPM caps below target speed does leg-pumping/bounding add top speed—at a large safety risk.
2. **CPG Priors / Trajectory Generators / Residual Policies**:
   * *Iscen et al., "Policies Modulating Trajectory Generators" (PMTG), CoRL 2018*; *Bellegarda & Ijspeert, "CPG-RL: Learning Central Pattern Generators for Quadruped Locomotion", IEEE RA-L 2022*.
   * *Pros*: Fast early exploration for rhythmic leg motion (galloping/trotting).
   * *Cons*: For wheeled-legged robots, a hard-wired leg CPG hurts rolling efficiency, creates unnecessary vertical CoM bounce on grass, and fights traction during braking/yaw. If tested, the policy **must** be able to collapse CPG amplitude smoothly to zero for rolling.
3. **Phase-Based / Command-Conditioned Multiplicity of Behavior**:
   * *Siekmann et al., "Sim-to-Real Learning of All Common Bipedal Gaits via Periodic Reward Composition", ICRA 2021*; *Margolis & Agrawal, "Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior", CoRL 2023*.
   * *Pros*: Explicit knobs over contact schedule / body height.
   * *Cons*: Requires someone (or S3) to schedule the right gait at runtime; suboptimal if the hand-chosen gait schedule mismatches unseen mud/grass or a sudden 250 N push.
4. **Mixture of Experts (MoE) / Soft Gating Networks (Inside One TorchScript File)**:
   * *Yang et al., "Multi-Expert Learning of Adaptive Legged Locomotion" (MELA), Science Robotics 2020*; *Peng et al., "MCP: Learning Composable Hierarchical Control with Multiplicative Compositional Policies", NeurIPS 2019*.
   * **Huge strategic fit for your constraints**: Rules ban *switching policies* during a run, but explicitly allow *one policy file containing several networks*. A single TorchScript MoE with $K = 3\text{–}4$ lightweight expert heads and a learned **continuous softmax gating network** $g(s) \in \Delta^K$ blends behaviors seamlessly (no switching discontinuities!) and prevents gradient interference between wildly different regimes (e.g., 8 m/s straight rolling vs. standing-start launch vs. 250 N lateral push stepping vs. 10 kg payload low-friction crawl).
5. **AMP (Adversarial Motion Priors) / Style Rewards**:
   * *Peng et al., SIGGRAPH 2021*; *Escontrela et al., "Adversarial Motion Priors Make Good Substitutes for Complex Reward Functions", IROS 2022*.
   * *Pros*: Natural, smooth gaits without brittle hand-tuned posture rewards.
   * *Cons*: Requires reference trajectories for a *16-DoF wheeled quadruped* (must be generated via whole-body MPC/TO); discriminator can penalize unconventional but optimal recovery steps under a 250 N push + 10 kg high-CoM payload, and adds GAN training instability.

### What to Test First
1. First, train an **emergent-gait policy (no forced CPG)** with active-suspension rolling incentives (low CoT, wheel contact continuity at cruise, free leg stepping during high acceleration / high slip / disturbance) to see what gaits emerge naturally on grass and pushes.
2. Second, test a **MELA-style Soft-Gated MoE (3–4 experts in one TorchScript file)** where experts can specialize end-to-end (optionally seeded with S3's mode scores as gating inputs) so dash rolling, launch, and disturbance recovery don't fight over shared weights. Skip AMP and rigid CPGs initially.

---

## 5. Network Architecture & Raspberry Pi Deployment

### Actor Architectures Compared
* **MLP + Short Stacked History / 1D-TCN (Temporal Convolutional Network)**:
  * Used in *Lee et al. (2020)*, *Kumar et al. (RMA 2021)*, *DreamWaQ (2023)*, *HIMLoco (2024)*.
  * *Pros*: Ultra-fast deterministic CPU inference on Raspberry Pi; trivial TorchScript export; stateless (zero risk of hidden-state drift over a 100 m run); easy mini-batching in PPO (and compatible with off-policy FastTD3).
  * *Cons*: Finite memory window (e.g., 15–30 steps = 0.3–0.6 s). **Crucially**, because your **S2** already tracks slow state (payload, CoM shift, friction, slope, delays), S4 rarely needs multi-second raw history!
* **GRU / LSTM**:
  * Used in *Miki et al. (2022)*, recurrent IsaacGym PPO (*Rudin et al. 2022*), and *Lee et al. (Science Robotics 2024)* (**UNSURE** exact recurrent cell in Lee 2024).
  * *Pros*: Arbitrary memory length; tiny per-step FLOPs (a single GRU step with hidden dim 128–256 is very cheap on CPU).
  * *Cons*: Harder PPO training (truncated BPTT, sequence chunking, hidden-state staleness during epochs); potential hidden-state drift on long OOD grass/mud runs if not regularized (e.g., random hidden-state resets during training).
* **Transformer (Causal Attention over History)**:
  * *Radosavovic et al., "Real-World Humanoid Locomotion with Reinforcement Learning", Science Robotics 2024*.
  * *Pros*: Expressive temporal credit assignment over history windows.
  * *Cons*: High CPU latency and memory traffic on Raspberry Pi at 50 Hz; overkill when S2 already provides structured slow-state estimation.
* **State-Space Models (S4 / Mamba)**:
  * *Pros*: Linear-time recurrent inference in theory.
  * *Cons*: Poor ARM CPU TorchScript ecosystem compared to standard GEMM (MLP/GRU/Conv1d); no compelling locomotion sim-to-real advantage over GRU/TCN at this scale.

### Critic Architecture & Privileged Inputs
* The critic is **discarded at deployment** (no 1M cap, no Pi latency cost).
* Use a wider/deeper MLP (e.g., `512 -> 512 -> 256` with `LayerNorm` + `ELU`/`SiLU`), or **multi-head critic** (separate value heads for task reward vs. constraint/regularization costs — see Q6).
* **Privileged critic inputs**: Ground-truth base linear velocity $v_{\text{gt}}$, true body height & local terrain slope/roughness patch under each wheel, 3D contact forces & slip ratios per wheel, true friction / rolling resistance / ground compliance (`solref`), true payload mass & CoM offset $(m, \Delta x, \Delta y, \Delta z)$, exact external push force vector, true motor torques & saturation flags, and true observation/action delays.

### Sizes, Pi CPU Latency, & Observation Normalization
* **Parameter budget (~1M cap)**: Very comfortable.
  * A strong locomotion actor (`TCN(60 -> 32)` + `MLP(512 -> 256 -> 128 -> 16)`) is only **~250k–350k parameters**.
  * A 4-expert MoE (`shared encoder` + `gating net` + 4 × `256 -> 128 -> 16` experts) is **~450k–650k parameters** — well under 1M.
* **Raspberry Pi CPU latency (50 Hz = 20 ms period)**:
  * Exact latency depends on Pi generation (Pi 4 Cortex-A72 vs Pi 5 Cortex-A76, **UNSURE** your exact board), but FP32 TorchScript inference of a 250k–500k param MLP/TCN/GRU typically takes **~0.3–2.0 ms** (exact number must be benchmarked on your actual Pi!).
  * **Critical Pi deployment details**:
    * Pin `torch.set_num_threads(1)` (or benchmark 1 vs 2) — PyTorch OpenMP multi-threading on ARM frequently causes 5–15 ms tail-latency jitter spikes on small matrices!
    * Use `torch.jit.freeze` / `optimize_for_inference` and test **99.9th-percentile latency** under full CPU load (with S1/S2/S3 + comms running).
* **Observation normalization**:
  * Bake frozen running mean/std (`EmpiricalNormalization`) **inside** the exported TorchScript module, followed by input clipping (e.g., `[-5, 5]` or `[-10, 10]`) so OOD spikes on grass/mud cannot explode hidden activations.
  * For S2's $\sigma$ outputs, transform with $\log(\sigma + \epsilon)$ (clamped) before normalization; uncertainties span orders of magnitude and behave poorly linearly.
  * Use `LayerNorm` in the actor/critic trunks to maintain well-behaved gradients across extreme DR ranges (0 kg vs 10+ kg payload, 0 vs 8 m/s).

### What to Test First
1. **Stateless Dual-Stream Actor (~300k params)**: 1D-TCN over last 15–20 steps of S1 (60-dim) → 32-dim latent, concatenated with normalized `[current obs, S2 (mu, log_sigma), S3, cmd]` → `LayerNorm + ELU MLP (512 -> 256 -> 128 -> 16)`, paired with a privileged `512 -> 512 -> 256` multi-head critic.
2. Benchmark **GRU (hidden 256)** and **4-expert Soft-Gated MoE** against it on both MJX performance and real Pi p99 latency.

---

## 6. Reward Design Without Conflicts

Your team's history ("rewards fought each other and caused chaotic behaviour") is the #1 failure mode in high-speed agile locomotion RL.

### Why Rewards Fight
Additive penalties (torque$^2$, action rate$^2$, slip$^2$, joint velocity$^2$) grow quadratically with speed, fighting bounded exponential velocity rewards. Meanwhile, high-speed dash rewards want aggressive lean and max torque, while safety/CoT/yaw penalties punish those exact motions — producing jitter, timid local optima, or violent oscillations.

### Proven Techniques from Literature
1. **Constraints as Terminations (CaT)** — *Chane-Sane et al., "CaT: Constraints as Terminations for Legged Locomotion Reinforcement Learning", arXiv 2024 / IROS 2024* (**UNSURE** exact venue):
   * Instead of tuning 10 competing negative penalty weights for hard limits (joint pos/vel limits, torque limit, excessive roll/pitch, base/knee collision, excessive wheel slip), convert constraint violations $c_i(s,a) > 0$ into a **stochastic termination probability** $p_{\text{term}} = \max_i \text{clip}(c_i / c_{i,\max}, 0, p_{\max})$.
   * *Why it is gold for S4*: Eliminates almost all reward-penalty scale fighting and aligns *directly* with "one fall = run lost" and the 25% hidden safety test.
2. **Constrained RL (CMDP: Lagrangian PPO, P3O, IPO, NP3O)**:
   * *Zhang et al., "Penalized Proximal Policy Optimization for Safe Reinforcement Learning" (P3O), IJCAI 2022*; *Liu et al., "IPO: Interior-point Policy Optimization under Constraints", AAAI 2020*; *Lee / Kim et al., "Not Only Rewards But Also Constraints: Applications on Legged Robot Locomotion" (NP3O), IEEE T-RO 2024* (**UNSURE** exact author list/venue).
   * Assigns dedicated cost critics $V_C^k$ for safety/efficiency constraints (e.g., expected torque utilization, roll/pitch limit, wheel slip bound, CoT budget) and enforces them via penalized surrogate or adaptive Lagrange multipliers.
   * *Pro*: Clean separation of task objective vs. hard constraints. *Con*: Lagrangian multipliers can oscillate; P3O/NP3O and CaT are usually more stable in practice.
3. **Multi-Critic Reward Decomposition**:
   * *Mysore et al., "Multi-Critic Actor Learning", ICLR/ICML 2022* (**UNSURE** exact venue); also used in recent agile locomotion pipelines.
   * Split reward into 2–4 clean groups (e.g., `r_task`, `r_energy_smooth`, `r_stability`) with **separate critic heads** $V_1, V_2, V_3$, compute separate GAE advantages $A_1, A_2, A_3$, **normalize each advantage independently** (or weight them cleanly), and sum. Prevents high-variance regularization terms from drowning out the task advantage signal!
4. **Multiplicative vs. Additive Composition & Positive Rewards**:
   * *Rudin et al. (CoRL 2022)* & *Margolis et al. ("Rapid Locomotion via Reinforcement Learning", RSS 2022)*: Positive exponential tracking kernels $r_v = \exp(-\|v - v^*\|^2 / \sigma^2)$ and total step-reward clipping $r_{\text{total}} = \max(r_{\text{pos}} + r_{\text{neg}}, 0)$ to eliminate "suicide" (falling early to stop accumulating negative penalties).
   * **Bounded multiplicative shaping**: Multiplying tracking by a *floored* quality factor, e.g., $r = r_{\text{vel}} \cdot (0.25 + 0.75 \cdot r_{\text{upright}} \cdot r_{\text{slip}})$, ensures the robot cannot farm tracking reward while dangerously tilted or spinning out, without suffering zero-gradient dead zones.
5. **Reward Curricula & Fading**:
   * *Hwangbo et al., Science Robotics 2019*: Multiply smoothness/CoT costs by a curriculum factor $k_c \in [0.05 \to 1.0]$ that ramps up slowly as tracking improves — learn to move fast first, polish CoT second.
   * *Margolis et al., RSS 2022* (MIT Cheetah speed record): Adaptive grid curriculum on $(v_x, v_y, \omega_z)$ commands + adaptive tracking kernel width $\sigma$ (loose at first, tight later).
   * *Zhuang et al., "Robot Parkour Learning", CoRL 2023*; *Cheng et al., "Extreme Parkour with Legged Robots", ICRA 2024*: Minimize overly prescriptive posture rewards; reward **velocity projection / goal progress** and let the robot choose body posture naturally.
6. **Potential-Based Reward Shaping (PBRS)**:
   * *Ng, Harada, Russell, ICML 1999*: $F(s,s') = \gamma \Phi(s') - \Phi(s)$ is theoretically policy-invariant (cannot distort the optimal steady-state policy). Useful for standing-start progress or recovery to nominal height after a push, though not applicable to ongoing CoT/smoothness costs.
7. **Command Gating**:
   * Gate terms strictly by regime so they cannot conflict:
     * Stand-still / zero-wheel-motion reward active *only* when $\|v^*\| < 0.1$ m/s.
     * CoT / torque-efficiency term **relaxed during acceleration transients** ($\|\dot{v}^*\|$ high or $\|v - v^*\|$ large) so it never fights the 100 m standing-start launch!
     * High-speed yaw/roll damping tightened monotonically with $\|v_x\|$.
8. **Termination Penalties & Time-Limit Bootstrapping**:
   * *Pardo et al., "Time Limits in Reinforcement Learning", ICML 2018*: **Mandatory** — bootstrap $V(s_T)$ on timeout truncations, and set $V(s_T) = 0$ on true falls.
   * Keep per-step task rewards positive so losing all remaining discounted steps ($\approx \frac{\bar{r}}{1-\gamma}$) naturally penalizes falling, supplemented by a calibrated terminal fall penalty (especially under CaT).

### How to Detect Fighting Reward Terms
* **Per-term gradient cosine similarity**: Periodically compute $\cos(\nabla_\theta J_{\text{task}}, \nabla_\theta J_k)$ across actor parameters on a rollout batch. Persistent strongly negative cosine similarity ($<-0.3$) flags an active tug-of-war.
* **Advantage variance ratio**: Track $\text{Std}(A_k) / \text{Std}(A_{\text{task}})$ per term. If a minor smoothness penalty dominates advantage variance, it is hijacking policy updates.
* **Pareto scatter plots**: Across training checkpoints, plot `100 m speed` vs `CoT` vs `fall rate` vs `action smoothness` to spot oscillatory trade-offs immediately.

### What to Test First
Keep the reward **ultra-minimal (5–7 terms total)**:
1. Positive tracking (`v_x`, `v_y`, `omega_z` with velocity-scaled $\sigma$ + bounded multiplicative uprightness factor).
2. **CaT (Constraints as Terminations)** for hard safety violations (base/thigh collision, excessive roll/pitch, torque saturation, extreme wheel slip, joint limit violation) instead of heavy additive penalties.
3. **Multi-critic decomposition** (2–3 value heads: Task vs. Efficiency/CoT vs. Smoothness) with **Hwangbo-style fading-in** of CoT/smoothness and **command-gated** CoT relaxation during standing-start acceleration.

---

## 7. Domain Randomization (DR) and Coverage

### Solving the Coverage Problem (Worst-Case Corners)
In 10+ DR dimensions, independent uniform sampling almost never hits simultaneous hard corners (e.g., 10 kg high-CoM payload + wet low-friction grass + 250 N lateral push during high-speed yaw)—exactly what a hidden safety suite tests.
* **Terrain & Command Curricula**: *Rudin et al., CoRL 2022* (level promotion/demotion); *Margolis et al., RSS 2022* (adaptive command box expansion).
* **Automatic Domain Randomization (ADR)**: *Akkaya et al., "Solving Rubik's Cube with a Robot Hand", arXiv 2019*. Expands DR ranges automatically when success exceeds a threshold, and deliberately samples **boundary-heavy** mixtures (e.g., 50% at current range extremes, 50% interior) so worst-case corners are continuously trained.
* **Prioritized Level Replay (PLR) / Regret-Based Sampling**: *Jiang et al., "Prioritized Level Replay", ICML 2021*; *Mehta et al., "Active Domain Randomization", CoRL 2019*. Maintain a rolling archive of DR parameter vectors where the policy **fell or had highest value loss/regret**, and allocate 20–30% of parallel MJX envs to replay + slightly perturb those hard parameter vectors. Very simple to implement in MJX and dramatically reduces tail-case failures!
* **Adversarial Pushes (RARL)**: *Pinto et al., "Robust Adversarial Reinforcement Learning", ICML 2017*. Apply pushes preferentially at the robot's most vulnerable moments (peak yaw, standing-start pitch, single-side unloading) rather than uniformly.

### Modeling Each Physical Challenge in MuJoCo / MJX
* **Soft Ground (Grass, Mud, Sand)**:
  * *Choi et al., "Learning Quadrupedal Locomotion on Deformable Terrain", Science Robotics 2023* (models granular/soft ground via vertical compliance/sinkage + velocity-dependent damping).
  * In MJX (where discrete particles are too slow), combine 4 cheap effects:
    1. **Contact compliance**: randomize MuJoCo `solref` / `solimp` (soften contact time-constant & damping) to emulate turf/mud sinkage.
    2. **Sliding + torsional + rolling friction**: randomize sliding friction widely (e.g., $\mu \in [0.25, 1.3]$ for mud → dry turf) AND add **wheel rolling resistance / viscous drag torque** (grass and sand produce large rolling resistance even when sliding friction is decent!).
    3. **Spatially varying friction & drag patches**: sudden friction drops mid-stride (e.g., grass → mud patch) so S4 learns slip recovery, not just steady-state friction.
    4. **Micro-roughness heightfields**: randomized 2–6 cm turf tufts, shallow ruts, gentle field crown/slopes ($\pm 5^\circ\text{–}10^\circ$).
* **Payload + CoM Shift**:
  * Attach a randomized rigid payload body exceeding spec during training: mass $m \in [0, 13]\text{ kg}$, CoM offset $x, y \in [-9, +9]\text{ cm}$, $z \in [-2, +17]\text{ cm}$, plus randomized rotational inertia tensor (compact steel weight vs. wide backpack!).
* **250 N Lateral Push for 0.1 s**:
  * Note the physics: $250\text{ N} \times 0.1\text{ s} = 25\text{ N}\cdot\text{s}$ impulse on a 23 kg robot ($\Delta v \approx 1.1\text{ m/s}$ unloaded, plus large roll/yaw moment if applied off-CoM!).
  * Train with pushes up to **300–350 N** over randomized durations ($0.05\text{–}0.20\text{ s}$), randomized application points on the torso (creating roll/yaw torques, not just pure CoM force!), across all states (standing, launching, 7.5 m/s cruise, yawing, with 10 kg high-CoM payload).
* **Fixed PD Gains, Latency, and High-Speed Actuator Modeling**:
  * *Hwangbo et al., Science Robotics 2019* (Actuator Net trained on real robot logs to model nonlinear gearbox friction, latency, and motor dynamics).
  * Because PD gains are **fixed**, sim-to-real at >7 m/s is dominated by **actuator fidelity**:
    * Model the true **motor torque-speed envelope (back-EMF / voltage limit)** for both leg joints and wheels! Standard constant torque-limit sim wildly overestimates power at 7–8 m/s.
    * Model gearbox friction/viscous damping, reflected rotor inertia (`armature`), and battery voltage sag.
    * Randomize observation + action delays (e.g., 10–35 ms with sub-step interpolation and jitter), gyro bias/noise, joint zero-offset errors ($\pm 1\text{–}2^\circ$), and **S2/S3 estimation errors**.

### What to Test First
1. **High-speed actuator fidelity audit** first (torque-speed curve, wheel velocity inner loop, latency, `armature`) — no amount of RL fixes a sim whose wheels produce 2× real high-speed torque.
2. **ADR + Failure-Buffer PLR** over `[friction, rolling drag, contact compliance, heightfield roughness, payload mass + 3D CoM, push impulse/point, latency]`, overshooting every competition spec by 15–25%.

---

## 8. Evaluation & Matching a ~100-Metric Daily Evaluator

### Literature Standards & Statistical Rigor
* *Henderson et al., "Deep Reinforcement Learning that Matters", AAAI 2018*; *Agarwal et al., "Deep Reinforcement Learning at the Edge of the Statistical Precipice", NeurIPS 2021* (`rliable`: interquartile mean [IQM], stratified bootstrap confidence intervals, performance profiles across multiple training seeds).
* **Sample size math for "one fall = run lost"**:
  * Small eval sets (10–30 runs) are statistically blind to a 3–5% fall rate that ruins a competition run.
  * By the **Rule of 3**, observing $0$ falls in $N$ independent episodes only guarantees a 95% upper confidence bound on true failure rate of $p_{\text{fail}} \le 3/N$:
    * $0/30$ falls $\Rightarrow$ true fall rate could still be **10%**.
    * $0/300$ falls $\Rightarrow$ $\le 1\%$.
    * $0/1000$ falls $\Rightarrow$ $\le 0.3\%$.
  * Because MJX runs thousands of episodes in seconds, your local eval suite should run **$N \ge 500\text{–}1000$ episodes per critical stress bucket** and report **Wilson score 95% confidence intervals** on survival rate alongside IQM for continuous metrics (dash time, tracking RMSE, CoT).
  * For comparing major algorithm/architecture candidates, always train **3–5 random seeds** (single-seed comparisons in locomotion RL routinely mislead).

### Matching a ~100-Metric External Daily Evaluator (Without Overfitting)
1. **Mirror the scoring hierarchy with lexicographic gates**:
   * **Gate 1 (Hard Safety)**: Near-zero fall rate across nominal + worst-case corner matrix (250 N pushes, 10 kg + high CoM, low friction, high-speed yaw). Remember: 1 fall = 0 score on the 60% dash and heavy loss on the 25% hidden safety test!
   * **Gate 2 (Composite Score)**: Weighted score matching competition weights (60% 100 m dash on grass/mud/sand + 25% safety margin metrics + 15% lateral/yaw tracking, high-speed yaw, CoT).
2. **Hold-out OOD Stress Suite (Anti-Goodhart)**:
   * Never train on your exact evaluation terrains/dynamics. Maintain a **frozen OOD validation suite** with physics effects *not* explicitly in training DR (e.g., asymmetric left/right wheel friction split, sudden step-drop divots, unmodeled +10 ms extra delay, sloshing/off-axis payload inertia, corrupted S2 friction estimate) to proxy the **hidden 25% sim safety test**.
3. **Failure taxonomy & daily diffing**:
   * Cluster the ~100 daily metrics into 6–8 orthogonal pillars (`Dash Speed`, `Standing Start`, `Push Survival`, `Payload+CoM`, `Low-Friction/Soft Ground`, `Yaw/Lateral Tracking`, `CoT`, `Actuator/Safety Margins`) so regressions are diagnosed at a glance rather than chasing noisy individual metrics.

### What to Test First
Build an automated **MJX Local Shadow Benchmark** (runs in <2 min on GPU per checkpoint) with: (a) 1,000-episode stratified safety stress grid (reporting Wilson 95% CI on fall rate), (b) 200-episode 100 m grass/mud/sand dash suite, and (c) a **held-out OOD suite** with perturbed dynamics + S2 fault injection. Gate every daily submission on passing this suite.

---

## 9. Standing Start & 100 m Straight Dash on Grass

### Physics & Control Strategies
1. **Standing Start (0 → Max Speed)**:
   * **Weight transfer & pitch-back**: Hard forward acceleration shifts normal force onto the rear wheels and unloads the front wheels. A wheeled-legged robot should **crouch slightly and shift/lean the torso forward** during launch to keep all four wheels loaded and maximize total traction (similar to vehicle launch geometry + sprint start).
   * **Hybrid leg-assisted push-off**: From standstill, wheels alone may be limited by peak torque or tire-grass shear limit. Allowing the 12 leg joints to execute a short **push-off / skating impulse** during $0\text{–}2\text{ m/s}$ boosts initial acceleration before transitioning smoothly into rolling.
   * **Avoid premature top-speed command shock**: Feed smooth acceleration targets (coordinated with S3's accel caps) or train S4 directly on step-input stick commands from $0 \to v_{\max}$ so S4 itself learns the optimal acceleration ramp without wheelspin.
2. **Traction Control & Wheel Slip Control (Critical Design Lever)**:
   * **The fixed-gain wheel velocity-control hazard**: Because your 4 wheels are velocity-controlled with fixed gains, commanding a raw target $\omega_{\text{cmd}} \gg v_x / r$ on wet grass/mud causes immediate wheelspin, dropping tire force past the peak of the slip-traction curve (in terramechanics, peak traction on turf/soil typically occurs at moderate slip ratios $\lambda = \frac{\omega r - v_x}{\max(\omega r, v_x)} \approx 0.1\text{–}0.25$ — **UNSURE** exact peak for your specific wheel tread on wet grass/mud) and destroying lateral tire grip (causing high-speed yaw spinouts!).
   * **Action parameterization trick**: Instead of having S4 output raw absolute wheel velocity, test **body-velocity-relative (slip-offset) wheel commands**:
     $$\omega_{i,\text{cmd}} = \frac{\hat{v}_{x,\text{wheel},i}}{r} + \Delta \omega_i$$
     where $\hat{v}_{x,\text{wheel},i}$ comes from S2's body velocity + yaw rate kinematics (clamped/sanitized), and the policy outputs a bounded slip/torque offset $\Delta \omega_i$ (scaled by S3's accel/torque margin).
     * *Pros*: Automatically tracks ground speed, bounds wheel slip cleanly across unknown friction, and makes smooth launch + braking dramatically easier to learn.
     * *Risk to guard against*: Positive feedback loop if S2 overestimates $\hat{v}_x$ from spinning wheels! Mitigate by ensuring S2 fuses IMU acceleration + non-slipping leg kinematics, clamping $\hat{v}_x$ rate of change, and letting S4 override via raw S1 gyro/wheel-vel inputs.
3. **100 m Straight Dash on Grass/Mud/Sand**:
   * **Active leg suspension**: At 7–8 m/s over uneven grass, stiff legs bounce wheels off the ground; unloaded wheels instantly lose lateral and longitudinal traction. Active leg compliance keeps the torso flat and all 4 wheels pressed evenly into the turf (also minimizing rolling resistance from uneven sinkage).
   * **High-speed yaw stability**: At 7+ m/s, hitting a mud patch on one side creates a violent yaw moment. Differential wheel velocity (electronic torque vectoring) reacts much faster than leg stepping; combine with slight inward body lean during yaw turns.
   * **Expected-value speed vs. safety trade-off**: Because **1 fall = run lost** on the 60% dash, optimizing for **expected score** $E[\text{score}] = (1 - p_{\text{fall}}) \cdot \text{score}(v)$ strongly favors a rock-solid 7.5 m/s with $p_{\text{fall}} < 0.5\%$ over a chaotic 8.2 m/s with $p_{\text{fall}} = 15\%$. Train explicitly with full-length 15–20 s high-speed episodes (not just 4 s episodes!) so late-run resonance, yaw drift, or pitch buildup over 100 m is exposed and eliminated in training.

### What to Test First
1. Compare **absolute wheel velocity actions** vs. **slip-relative ($\hat{v}_x/r + \Delta\omega$) wheel actions** on standing-start 100 m dashes across wet grass/mud friction ($\mu \in [0.3, 1.0]$).
2. Train explicitly with **long high-speed episodes** (enough to cover 100 m at 7+ m/s, ~15 s) starting from exact standing poses with random grass bumps, rolling resistance, and sudden friction patches.

---

## 10. Recommended S4 Designs (3 Candidates & Build/Train/Test Order)

All three candidates compile to a **single TorchScript file ($\le 650\text{k}$ params, well under 1M)**, run at 50 Hz on a Raspberry Pi CPU, respect fixed PD gains, require no runtime policy switching, and use S1 + S2 + S3.

### Candidate A — **Workhorse Baseline: Dual-Stream TCN-MLP + Asymmetric Multi-Critic PPO + CaT**
* **Architecture (~300k params)**:
  * *Raw Reflex Stream*: 1D-TCN over last 20 steps of S1 (60-dim) → 32-dim implicit latent $z_{\text{raw}}$ (trained with HIMLoco/DreamWaQ-style 1-step forward-prediction auxiliary loss).
  * *Structured Stream*: Normalized `[current obs, S2 (mu, log_sigma), S3, cmd]` → `Linear + LayerNorm + ELU`.
  * *Actor Trunk*: `LayerNorm MLP (512 -> 256 -> 128 -> 16)` outputting 12 leg position targets (residual around nominal crouch/rolling pose) + 4 slip-relative wheel velocity offsets.
  * *Privileged Multi-Head Critic* (discarded at deploy): `512 -> 512 -> 256` with 3 value heads (`Task`, `CoT/Smoothness`, `Safety`).
* **Training**: Asymmetric PPO + **CaT** (hard safety constraints as probabilistic terminations) + command-gated CoT fading + **ADR + Failure-Buffer PLR** + S2/S3 noise/dropout injection.
* **Why**: Simplest, fastest to debug, stateless (no hidden-state drift over 100 m), directly fixes reward fighting.

### Candidate B — **Multi-Regime Single-File Policy: Soft-Gated MoE (MELA-Style) + Asymmetric PPO + CaT/NP3O**
* **Architecture (~550k params, 1 TorchScript file)**:
  * Shared `S1 TCN + S2/S3` encoder → 128-dim shared feature $h$.
  * **Gating Network**: `MLP(h, S3 mode scores, cmd) -> softmax weights g` over $K = 4$ experts (with slight entropy/load-balance regularizer during early training so experts don't collapse).
  * **4 Lightweight Experts** (each `256 -> 128 -> 16`, ~90k params each): free to specialize end-to-end across (i) high-speed active-suspension rolling, (ii) standing-start launch & hybrid skating, (iii) high-payload / low-friction traction, (iv) 250 N push recovery & high-speed yaw.
  * Output: smooth weighted combination $\sum_{k=1}^4 g_k a_k$ (zero switching discontinuities).
* **Training**: Same Asymmetric PPO + CaT (plus optional NP3O/Lagrangian cap on CoT & wheel slip) + ADR/PLR.
* **Why**: Directly captures the upside your team saw with "specialists + switch" while strictly complying with the single-policy, no-switching rule and eliminating cross-regime gradient fighting.

### Candidate C — **Recurrent GRU-Belief Actor (PPO vs. Off-Policy FastTD3 Side-Test)**
* **Architecture (~350k params)**:
  * Single-layer **GRU (hidden 256)** ingesting `[current obs, S2 (mu, log_sigma), S3, cmd]` → `MLP (256 -> 128 -> 16)`, trained with auxiliary 1-step dynamics + privileged-contact prediction (WMP/DreamWaQ spirit, single-step inference only).
  * Random hidden-state reset/perturbation during training to prevent drift over 100 m runs.
* **Algorithmic side-benchmark**: Run **FastTD3 (or FastSAC)** on Candidate A's stateless architecture with the exact same reward/DR/evaluator to test whether distributional off-policy RL achieves higher safe dash speed than PPO in MJX.
* **Why**: Tests whether unbounded temporal memory (GRU) beats a 0.4 s TCN window under slow/corrupted S2 estimates and sustained mud/sand transitions, and explicitly validates on-policy vs. modern off-policy in your exact MJX setup.

---

### Execution Order: Build → Train → Test

1. **Phase 0 — Physics, Actuator & Eval Foundation (Week 1)**
   * Audit MJX actuator model against real robot bench/field logs: wheel & leg torque-speed curves (back-EMF), fixed PD gains, latency, `armature`, and grass rolling resistance.
   * Build the **Local Shadow Benchmark** (1,000-ep safety stress grid with Wilson CIs, 200-ep 100 m grass/mud/sand dash from standstill, + frozen OOD suite with S2 fault injection).
   * Benchmark TorchScript FP32 p99 latency on the actual Raspberry Pi (`num_threads=1` vs `2`) for Candidate A, B, and C dummy graphs before training a single step.
2. **Phase 1 — Reward & Action Space Lock-In on Candidate A (Weeks 2–3)**
   * Train **Candidate A** with minimal reward + CaT + multi-critic decomposition.
   * Run 3 critical targeted ablations (3 seeds each):
     1. *Wheel action space*: absolute wheel vel vs. slip-relative ($\hat{v}_x/r + \Delta\omega$).
     2. *Observation streams*: S2+S3 only vs. S1 TCN only vs. Dual-stream (S1 TCN + S2/S3 with noise/dropout).
     3. *Constraint handling*: additive penalties vs. CaT vs. CaT + NP3O/Lagrangian CoT cap.
   * Check gradient cosine similarity between reward terms to confirm zero reward fighting.
3. **Phase 2 — Curriculum, DR Coverage & 100 m Dash Polish (Weeks 3–4)**
   * Turn on **ADR + Failure-Buffer PLR** (overshooting 10 kg CoM, 250 N pushes, mud/grass compliance & rolling drag) + full 15–20 s standing-start 100 m dash episodes.
   * Verify <0.5% fall rate on the 1,000-ep safety grid and strong OOD survival.
4. **Phase 3 — Head-to-Head Candidate Comparison (Weeks 4–5)**
   * Using the locked reward, action space, and ADR/PLR pipeline from Phases 1–2, train **Candidate B (4-Expert Soft-Gated MoE)**, **Candidate C (GRU)**, and the **FastTD3/FastSAC** check (3–5 seeds each).
   * Compare all candidates on the Local Shadow Benchmark + daily ~100-metric evaluator + Pi p99 latency.
5. **Phase 4 — Real-Robot Progressive Transfer (Weeks 5–6+)**
   * Deploy the top 1–2 winners on hardware in a strict progression: (1) tethered static/payload/push checks → (2) low-speed yaw & lateral tracking → (3) standing-start acceleration ramps on turf → (4) full 100 m grass dash while logging real S2 errors, wheel slip, and motor currents to close the final sim-to-real gap.

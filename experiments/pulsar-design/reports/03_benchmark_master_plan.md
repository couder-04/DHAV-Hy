# Benchmark master plan — methods, algorithms, MPC, compute, telemetry

*Private (git-ignored). Neutral names: "the robot", "the stack" (organizers' pipeline, renamed by
you). Companion to `02_adaptation_benchmark_guide.md`. Status: PLAN — nothing here is run yet.*

---

## 0. The shape of the benchmark: five tracks

We change **one axis at a time** and keep the rest fixed, so every result has a single cause.

| Track | Question | Arms (see §2–§6) | Simulator / hardware |
|---|---|---|---|
| **A. Estimator / architecture** | what should the policy *infer* from history? | baseline MLP, estimator, RMA, DreamWaQ, HIM, CTS, **MUJICA-style**, **GRU**, **MoE**, longer history | mjlab (Warp) · NVIDIA |
| **B. RL algorithm** | which *optimizer* learns best/fastest? | PPO, PPO+staggered resets, SAPG, SAC (ETH fixes), FastTD3, FastSAC/FlashSAC, TD-MPC2*, diffusion-PPO* | mjlab · NVIDIA |
| **C. Training recipe** | which *rewards / curriculum / randomization* make it fast and safe? | speed cap 3+ m/s, adaptive command scheduling, stall penalty, stance hold, wheel anti-wobble, spec-matched DR, 70° termination | mjlab · NVIDIA |
| **D. Model-based control (MPC)** | how far does planning get, and can it teach the policy? | MJPC (sampling / iLQG), DIAL-MPC, hybrid MPC-high + RL-low, MPC→policy distillation | MuJoCo CPU · MJX GPU/**TPU** |
| **E. Tuning** | best hyperparameters for the winners | Population-Based Training / Optuna sweeps | many NVIDIA GPUs |

*\* = optional, run only if earlier tracks leave budget.*

Order: **A → C (speed cap first) → B → E**, with **D** in parallel because it uses different
hardware (CPU / TPU). Each track's winner is carried into the next.

**Important constraint:** the deliverable is ONE learned policy (`final.pt`) running at 50 Hz on a
Pi-class computer. Pure MPC (Track D) cannot be the submission — it is a **reference ceiling**
and a **teacher**. Anything from Track B must still export to the same 360→16 inference graph.

---

## 1. Research catalog (2023+, prioritised for our problem)

Regions per your request: Zurich/Europe, China, San Francisco Bay / US, plus Unitree & Go2-W.

### 1.1 Wheeled-legged locomotion

| Work | Group / region | Why it matters to us | Code | Use in benchmark |
|---|---|---|---|---|
| **MUJICA** (2026), arXiv:2605.13058 | Fudan (CN) | Blind, Go2-W. HIM-style GRU estimator predicting velocity + **wheel–ground distance** + **collisions**; ablation: velocity estimate is the most important part; beats DreamWaQ+P3O and PPO | project page | Track A arm |
| **ATRos** (2025), arXiv:2510.09980 | Huawei/Fudan/CMU (CN/US) | Go2-W, blind; velocity + latent predictor (HIM-like) + **energy-aware rewards** (CoT is scored) | project page | Track A/C reference |
| **Racing a wheeled quadruped** (2026), arXiv:2606.26313 | UC Berkeley (Bay Area) | Go2-W: **MPC (bicycle model + active roll) high level + RL low level** at 50 Hz; +21 % peak lateral accel, −8.7 % lap time, up to 3 m/s | [github](https://github.com/meisman-ucb/go2w-roll-control-mpc) | Track D hybrid; **yaw-at-speed** idea for Track C (lean into turns: $\theta^* \approx -v\dot\psi/g$) |
| Lee et al., *Science Robotics* 2024 | ETH Zurich | Wheeled-legged RL navigation + locomotion at city scale | — | background |
| Bjelonic et al. (2019–2022) | ETH Zurich | Whole-body MPC for wheeled quadrupeds | — | Track D background |
| Chamorro et al., ICRA 2024 | ETH Zurich | Blind stair climbing, **stall penalty** | — | Track C |
| FLORES (2025), arXiv:2507.22345 | (CN) | history handling, **hip-anchor posture** terms | — | Track C |
| Learning to Recover (2025), arXiv:2506.05516 | (EU/CN) | wheel **anti-oscillation** recipe | — | Track C |
| Energy-efficient omni locomotion (2025), arXiv:2601.10723 | Tsinghua (CN) | energy-aware gait selection for wheeled quadrupeds | — | Track C (CoT) |
| MoE-Loco (2025), arXiv:2503.08564 | Tsinghua (CN) | Mixture-of-Experts for multi-terrain | — | Track A MoE arm |
| DIABLO sparse-MoE PPO | DDT (CN) | rolling-vs-stepping gradient conflict | [repo](https://github.com/DDTRobot/Col_DIABLO_Issac_RL) | Track A MoE arm |
| Wheeled-legged evasion (2026), arXiv:2604.23761 | Tianjin/NUS/Deep Robotics (CN/SG) | high-dynamic wheeled-legged agility | — | background |
| Go2-W long-distance nav (2026), arXiv:2606.21387 | Chiba Tech (JP) | DRL locomotion on real Go2-W | — | background |

**Go2-W / Unitree code we can read for rewards, DR ranges and conventions:**
[fan-ziqi/robot_lab](https://github.com/fan-ziqi/robot_lab) (Isaac Lab, has a Go2W velocity
task), [Z-Robotics-Lab/go2W_Sim](https://github.com/Z-Robotics-Lab/go2W_Sim) (Go2W digital twin
on robot_lab), [rl_sar](https://gitee.com/AlEX_2473/rl_sar) (sim2real deploy for Go2W),
[unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab),
[Wheel-Legged-Gym](https://github.com/clearlab-sustech/Wheel-Legged-Gym) (SUSTech, CN),
[legged_gym](https://github.com/leggedrobotics/legged_gym) (ETH).
Go2-W product spec says top speed 0~2.5 m/s — our robot's rolling ceiling is 3.44 m/s.

### 1.2 Estimators / adaptation (Track A) — already covered in guide 02
RMA (2021), concurrent estimator (2022), DreamWaQ (KAIST, 2023), HIM (Shanghai AI Lab, 2023/24),
CTS (SUSTech/LimX, 2024), SLR (Tsinghua, 2024, no privileged info), plus MUJICA above.

### 1.3 RL algorithms beyond PPO (Track B)

| Algorithm | Group | Claim | Code | Fit with our stack |
|---|---|---|---|---|
| **SAC, ETH fixes** (2026), arXiv:2605.24975 | ETH Zurich | closes the PPO gap on 7 legged robots with **unchanged PPO rewards**: tight action bounds from joint limits, timeout-aware bootstrapping (store pre-reset obs), n-step returns (n=5), auto temperature | `leggedrobotics/rsl_rl_sac` | **Best fit** — built on RSL-RL, our library. Caveat: slower wall-clock than PPO, more seed variance |
| **FastTD3** (2025), arXiv:2505.22642 | UC Berkeley | TD3 + massive parallel envs + 32k batch + distributional critic + clipped double-Q; beats PPO wall-clock on humanoids (IsaacLab, MuJoCo Playground) | `younggyoseo/FastTD3` | needs RSL-RL-style env wrapper (they have one). Caveat: **PPO-tuned rewards gave bad gaits; needed stronger penalties** |
| FastSAC / FlashSAC (2025/26), arXiv:2604.04539 | Berkeley / KAIST+EU | faster, more stable off-policy SAC at scale | public | as FastTD3 |
| WarpSAC (2026), arXiv:2608.24479 | Tianjin/Imperial | rethinks exploration for parallel off-policy | — | optional |
| **SAPG** (2024), arXiv:2407.20230 | CMU | PPO variant: split the env fleet into followers + leader, aggregate with importance sampling; better when PPO plateaus at large env counts | public | moderate change to PPO update |
| **Staggered resets** (2025), arXiv:2511.21011 | Harvard/UCSD | desynchronised episode resets improve massively parallel PPO | — | tiny change, cheap win |
| TD-MPC2 | UCSD | model-based: learned world model + MPPI planning | public | slow wall-clock (FastTD3 paper); optional — but it *is* "MPC inside RL" |
| GenPO (2025), arXiv:2505.18763 / trust-region diffusion (2026), arXiv:2606.15260 | various / Bosch+KIT | diffusion policies inside on-policy RL | — | optional; heavier inference on a Pi |

### 1.4 MPC / planning (Track D)

| Tool | Group | What | Runs on | Effort to use our robot |
|---|---|---|---|---|
| **MuJoCo MPC (MJPC)** | Google DeepMind | real-time predictive sampling, iLQG, CEM on a MuJoCo model | CPU (C++/Python API) | **Lowest**: reads our MJCF directly; write a cost (track $v_x$, upright, height) |
| **DIAL-MPC** (ICRA'25 best-paper finalist), arXiv:2409.15610 | CMU LeCAR | full-order sampling MPC with diffusion-style annealing, 50 Hz, Go2 configs | JAX → **GPU or TPU** | medium: port robot to MJX; ⚠️ MJX can't collide cylinder wheels with heightfields → flat/box terrain or sphere-wheel approximation |
| **Quadruped-PyMPC** | IIT Genoa (EU) | single-rigid-body MPC: acados (gradient) or JAX sampling (MPPI/CEM) | CPU / GPU / TPU (JAX) | medium-high: models feet, not rolling wheels |
| OCS2 / legged_control | ETH / community | NMPC + whole-body control, C++/ROS | CPU | high: no wheel model; huge monorepo |
| Hybrid MPC + RL (Berkeley racing, ETH DTC) | Berkeley / ETH | MPC plans (accel, yaw moment, roll), RL tracks at joint level | CPU + GPU | high, but it's the **strongest MPC story** for yaw at speed |

**How MPC enters the benchmark** (since it can't be `final.pt`):
1. **Ceiling reference:** MJPC/DIAL-MPC with *privileged* state (true velocity, friction) in sim →
   "how fast/stable can this robot be with perfect planning?" Tells us how much headroom RL leaves.
2. **Teacher:** roll out MPC, record (history → action) pairs, **distill** into our 360→16 policy
   (rsl_rl has a DistillationRunner), then fine-tune with PPO. Tests "does a planner's behaviour
   transfer to a blind policy?"
3. **Hybrid idea → recipe:** take the MPC's *insight* (lean into turns, braking profiles) and turn
   it into rewards/commands for RL (Track C).

### 1.5 Simulation / tooling

| Tool | Notes |
|---|---|
| mjlab + MuJoCo Warp (current) | NVIDIA only; same physics family as the organizers' evaluator → our main path |
| [MuJoCo Playground](https://playground.mujoco.org/) (DeepMind/Berkeley) | MJX (JAX) **and** Warp backends, Brax PPO + RSL-RL; JAX path can run on **TPU** |
| Brax PPO on TPU | Google's Barkour trained quadruped policies on TPU pods with Brax (≈200 M steps in ≈2 min) — but reported less smooth motion and more porting work |
| Isaac Lab + robot_lab | allowed by the organizers; different physics (PhysX) → must re-validate in MuJoCo evaluator |

---

## 2. Compute plan — what runs where

| Hardware | Use | Notes |
|---|---|---|
| **Kaggle T4 ×2** (30 GPU-h/week) | smoke tests, pilots | private kernels only |
| **GCP NVIDIA (L4 / A100 / H100)** | Tracks A, B, C, E at full scale; PBT | torch cu126 build covers T4/L4/A100/H100 (not RTX 50-series) |
| **GCP CPU VMs** | MJPC MPC runs, evaluator sweeps (evaluator is plain MuJoCo CPU) | many cores → parallel eval |
| **GCP / Kaggle TPU** | **only JAX things**: DIAL-MPC, Brax-PPO cross-check in MuJoCo Playground | nothing in our main stack can use TPU (Warp is NVIDIA-only); **nothing we need is TPU-only** |

Secrecy on GCP: private project, private buckets (uniform access, no `allUsers`), no public IPs
for TensorBoard (use SSH tunnel), no public notebooks.

---

## 3. Telemetry — record everything

Principle: **log cheap summaries every iteration, expensive distributions every N iterations,
raw evaluation rollouts on every evaluation.** Everything machine-readable so plots are scripts.

### 3.1 Storage layout (per run)

```
runs/<tag>/<arm>_s<seed>/
  manifest.json        git SHA, uv.lock hash, package versions, GPU/driver, seed, start/end
                       time, full env + agent config, method config, command line
  metrics.jsonl        one JSON line per iteration: every scalar below
  tb/                  TensorBoard events (scalars + histograms)
  checkpoints/         model_N.pt + model_N.jit.pt + params/ (deploy.yaml, agent.yaml)
  eval/<ckpt>/<cond>/  evaluator runs.csv, summary.csv, per-step rollout logs (.npz)
  plots/               generated figures
```

### 3.2 What gets logged

**PPO internals (every iteration)**
| Metric | Formula / meaning | Why |
|---|---|---|
| approx KL (mean, max) | $\mathbb{E}[\log\pi_{\text{old}} - \log\pi_{\text{new}}]$ | step size health; adaptive LR follows it |
| clip fraction | share of samples with $\lvert\rho-1\rvert>\varepsilon$ | too high ⇒ steps too big |
| ratio $\rho$ mean/std/max | $\pi_\theta/\pi_{\text{old}}$ | divergence early warning |
| entropy (total, leg group, wheel group) | | exploration; wheel std runaway was seen by the organizers |
| action std per joint (16) | | which joints still explore |
| learning rate | | adaptive schedule trace |
| value loss, clipped-value fraction | | critic health |
| **explained variance** | $1 - \mathrm{Var}(G - V)/\mathrm{Var}(G)$ | does the critic explain returns? (→1 good, ≤0 bad) |
| **TD error** $\delta_t$: mean, mean $\lvert\delta\rvert$, std, p5/p50/p95 | $r_t+\gamma V(s_{t+1})-V(s_t)$ | value-function surprise; spikes = something changed (curriculum jump, bug) |
| advantage mean/std (pre-normalisation) | | signal strength |
| returns mean/std, value mean | | |
| grad norm pre-clip (actor, critic, encoder) | | exploding/vanishing gradients |
| parameter norm, update ratio $\lVert\Delta\theta\rVert/\lVert\theta\rVert$ | | learning speed per network |
| feature effective rank (every N) | entropy of normalised singular values of last hidden layer | representation collapse (arXiv:2609.06958) |

**Method / auxiliary (every iteration)**
estimator velocity error per axis **in m/s** (unscaled), latent mean/std, SwAV loss, prototype
usage entropy (HIM), KL & reconstruction (DreamWaQ), latent MSE (RMA/CTS), teacher–student
action gap (CTS).

**Off-policy algorithms (Track B)**
Q mean/std, target Q, critic loss, temperature α, policy entropy, replay buffer size/age, UTD.

**Environment & physics (every iteration, fleet means; histograms every N)**
- every **reward term** separately; every **termination reason** rate
- curriculum: terrain level distribution, speed cap, command box
- commands sampled vs achieved: $v_x$ cmd/actual histograms, tracking error vs command speed
- **actuator saturation**: % steps at torque limit per joint group; wheel speed > 38 rad/s %;
  joint-limit hits
- power $\sum\lvert\tau\dot q\rvert$, CoT, wheel slip, contact counts, airborne time
- base height, roll/pitch RMS, max tilt, pushes applied, payload mass/COM drawn

**System (every iteration)**
FPS (env steps/s), collect time, learn time, GPU memory/utilisation, CPU RAM, wall clock.

**Evaluation (every evaluation)**
all evaluator CSV columns + per-step rollout traces (commands, velocities, torques, wheel speeds,
contacts, tilt) + our push/friction/payload-COM results.

### 3.3 Plots (generated by script, per tag)
1. Learning curves for every logged scalar, arms overlaid, mean ± std over seeds, vs iteration
   **and** vs wall-clock **and** vs env steps.
2. Diagnostics panel per run: KL, clip fraction, explained variance, |δ|, grad norms, entropy.
3. Tracking error vs commanded speed (where each method breaks down).
4. **Speed–energy Pareto**: top tracked speed vs CoT, one point per arm.
5. Robustness bars: falls under push / friction / payload-COM per arm.
6. Estimator accuracy vs true speed (does it stay accurate at 3 m/s?).
7. Actuator-saturation heatmap (joint × speed).
8. MPC ceiling vs best RL (Track D).

### 3.4 Cost control
TD-error and ratio percentiles come from the rollout already on GPU (cheap). Histograms and
effective rank every 50 iterations. Per-step rollout traces only in evaluation, not training.

---

## 4. What I would build, in order

1. **Telemetry layer** (`adapt/telemetry.py`): manifest writer, metrics.jsonl writer, extra PPO
   diagnostics inside `AdaptPPO.update`, env-physics stats hook, system stats; wired into the
   existing runner mixin. Applies to every arm automatically.
2. **Plot script** (`script/plot_runs.py`): §3.3 figures from metrics.jsonl + eval CSVs.
3. **Track A additions**: MUJICA-style targets, GRU arm (after checking the evaluator handles a
   stateful TorchScript policy), MoE arm.
4. **Track C first item**: speed-cap 3+ m/s with $\sigma_{\max}=k\,x_{\max}$ + adaptive command
   scheduling (shared env override, all arms).
5. **Track B**: integrate `rsl_rl_sac` (same library family), then FastTD3.
6. **Track D**: MJPC baseline on CPU (cost function for our robot), then DIAL-MPC on TPU/GPU.
7. **Push / friction / payload-COM evaluator.**
8. **Track E**: PBT over the winners on GCP.

## 5. Decisions needed from you
- Priority order above OK? (my recommendation: 1 → 2 → 4 → 3 → 5 → 7 → 6 → 8)
- GCP: which GPUs/TPUs and region; private bucket name.
- MPC role: ceiling reference only, or also teacher for distillation?
- Organizers: is a TorchScript / non-MLP `final.pt` accepted? (affects every non-baseline arm)

## Sources
Papers via arXiv IDs above. Code/pages:
[robot_lab](https://github.com/fan-ziqi/robot_lab) ·
[go2W_Sim](https://github.com/Z-Robotics-Lab/go2W_Sim) ·
[rl_sar](https://gitee.com/AlEX_2473/rl_sar) ·
[Go2-W racing MPC](https://github.com/meisman-ucb/go2w-roll-control-mpc) ·
[MuJoCo MPC](https://github.com/google-deepmind/mujoco_mpc) ·
[DIAL-MPC paper](https://arxiv.org/abs/2409.15610) ·
[Quadruped-PyMPC](https://www.github.com/iit-DLSLab/Quadruped-PyMPC) ·
[legged_control](https://github.com/qiayuanl/legged_control) ·
[MuJoCo Playground](https://playground.mujoco.org/) ·
[rsl_rl](https://github.com/leggedrobotics/rsl_rl) ·
[Barkour (TPU/Brax)](https://arxiv.org/pdf/2305.14654) ·
[DTC](https://arxiv.org/abs/2309.15462) ·
[Unitree Go2-W](https://m.unitree.com/go2-w)

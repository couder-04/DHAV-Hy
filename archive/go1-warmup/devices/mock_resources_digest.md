# Combined digest: every resource on mock.pdf page 3

> Full verbatim extractions: `devices/mock_resources_combined.md`  
> Raw JSON: `devices/mock_resources_extract.json`  
> Note: "OpenAI Spinning Up" had no hyperlink in the PDF; standard Spinning Up URLs are included.

---

## Learn RL

### 1. OpenAI Spinning Up — Intro + PPO page
- [Spinning Up home](https://spinningup.openai.com/en/latest/)
- [PPO page](https://spinningup.openai.com/en/latest/algorithms/ppo.html)

**What it is:** Educational Deep RL curriculum from OpenAI: intro, installation, algorithm docs, and reference implementations.

**PPO takeaways (from the PPO page):**
- Same motivation as TRPO: take the largest safe policy step without collapsing performance.
- Two variants: **PPO-Penalty** (KL penalty) and **PPO-Clip** (clipped surrogate; the usual one).
- First-order, much simpler than TRPO; empirically at least as good.
- On-policy actor-critic; typically shares a value baseline; uses GAE-style advantages in practice.
- Pseudocode / key equations and PyTorch/TF docs are on the page.

### 2. PPO paper — Schulman et al., 2017
- [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)

**Abstract (core):** Family of policy-gradient methods that sample by interacting with the env, then optimize a *surrogate* objective with multiple minibatch epochs (unlike classic PG’s one update per sample). Benefits of TRPO but simpler, more general, better sample complexity empirically. Tested on simulated robotic locomotion and Atari; outperforms other online policy-gradient methods.

**Why it matters for this PS:** Almost all modern legged-robot training stacks (rsl_rl, Isaac Lab, Playground, legged_gym) use PPO as the default.

---

## Simulators and code

### 3. MuJoCo Playground
- [github.com/google-deepmind/mujoco_playground](https://github.com/google-deepmind/mujoco_playground)
- Site: https://playground.mujoco.org/

**What it is:** GPU-accelerated robot-learning envs on MuJoCo MJX / MuJoCo Warp. Includes classic control, **quadruped + biped locomotion**, manipulation, optional vision.

**Why useful:** Colab-friendly path; final policy can stay in MuJoCo (matches Part B requirement). Train with JAX MJX or Warp. Installable via PyPI (`playground`).

### 4. Isaac Lab
- [github.com/isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab)

**What it is:** NVIDIA’s unified GPU robot-learning framework (RL, imitation, etc.) on Isaac Sim. Current line targets Isaac Sim 6.x / Isaac Lab 3.x. Multi-physics / renderer support; heavy but production-grade for massively parallel training.

**Why useful:** Main training host for robot_lab / Go2W bonus; pairs with rsl_rl.

### 5. rsl_rl
- [github.com/leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl)
- PyPI: `rsl-rl-lib`

**What it is:** ETH RSL’s lightweight GPU RL library: **PPO**, student–teacher distillation, multi-GPU. Used by Isaac Lab, legged_gym, mjlab, MuJoCo Playground.

**Install:** `pip install rsl-rl-lib` or editable clone.

### 6. legged_gym
- Docs: [leggedrobotics.github.io/legged_gym](https://leggedrobotics.github.io/legged_gym/)
- Code: https://github.com/leggedrobotics/legged_gym
- Paper twin: Rudin et al. (below)

**What it is:** Isaac Gym env suite for massively parallel legged RL (ANYmal, A1, Cassie, etc.). Game-inspired terrain curriculum: succeed → harder level; fail → easier. Flat walk **<4 min**, rough **~20 min** on one workstation GPU; sim-to-real on ANYmal C.

### 7. robot_lab
- [github.com/fan-ziqi/robot_lab](https://github.com/fan-ziqi/robot_lab)

**What it is:** RL extension library **on top of Isaac Lab** (isolated from core Isaac Lab). Ships many velocity-tracking envs, including for Part C:

| Type | Examples |
| --- | --- |
| Quadruped | Go2, A1, B2, Anymal D, … |
| **Wheeled** | **Unitree Go2W**, B2W, Deeprobotics M20, … |
| Humanoid | G1, H1, … |

Env example: `RobotLab-Isaac-Velocity-Rough-Unitree-Go2W-v0` — exactly the PS bonus path.

---

## Papers for A5 and C1

| Paper | Speed / result | Trick to borrow |
| --- | --- | --- |
| **Rudin et al. 2021** — [Learning to Walk in Minutes](https://arxiv.org/abs/2109.11978) | Flat <4 min, rough ~20 min train; real ANYmal C | Massively parallel PPO + **game-inspired terrain curriculum** |
| **Margolis et al. 2022** — [Rapid Locomotion via RL](https://arxiv.org/abs/2205.02824) | **3.9 m/s** MIT Mini Cheetah; grass/ice/gravel | **Adaptive velocity curriculum** + online system ID for sim2real |
| **Ji et al. 2022** — [Concurrent Policy + State Estimator](https://arxiv.org/abs/2202.05481) | **3.75 m/s** flat; **3.54 m/s** on μ=0.22 slippery | Train **policy + estimator** together (vel, foot height, contact) for blind/rough |
| **Wang et al. 2024** — [CTS Concurrent Teacher–Student](https://arxiv.org/abs/2405.10830) | Up to **~20% lower** vel-tracking error vs 2-stage TS | Train teacher & student **concurrently with RL** (modified PPO), not SL distillation only |
| **Lee et al. 2024** — [Wheeled-Legged Nav & Loco](https://arxiv.org/abs/2405.01792) | km-scale urban autonomy (Zurich, Seville); walk↔drive | Privileged RL loco + **hierarchical RL nav**; hybrid wheeled-legged modes |
| **Tao et al. 2026** — [Extending Speed Limit](https://arxiv.org/abs/2609.13289) | **13.2 m/s** treadmill, **11.65 m/s** outdoor on 36.5 kg BP2 | **Refined actuator model** (voltage coupling, magnetic sat) + **ACS** adaptive command scheduling + 2-stage curriculum |

### Paper abstracts (compressed)

**Rudin (2109.11978):** Massive single-GPU parallelism for real-world robot policy generation; analyze algorithm pieces in the parallel regime; novel game-inspired curriculum for thousands of parallel robots; open-source training code; real transfer.

**Margolis (2205.02824):** End-to-end learned controller for Mini Cheetah sprinting/turning in the wild up to 3.9 m/s; keys = adaptive command curriculum + online system identification; RSS 2022. Site: https://agility.csail.mit.edu/

**Ji (2202.05481):** Concurrent training of joint-position policy + state estimator (base lin. vel, foot height, contact prob.); hills, slippery, bumpy; RA-L / ICRA 2022.

**Wang CTS (2405.10830):** Concurrent teacher–student under RL (not RL-then-SL); shared modified PPO using both policies’ rollouts; blind loco on uneven terrain; quad + point-foot biped real experiments. Site: https://clearlab-sustech.github.io/concurrentTS

**Lee (2405.01792):** Full stack for wheeled-legged: adaptive loco (walk/drive), mobility-aware local nav, city-scale planning; privileged learning; Science Robotics 2024.

**Tao (2609.13289):** High-speed framework closing sim2real near actuator limits; refined torque–speed envelope model; ACS stabilizes wide command range (standstill → >10 m/s); SOTA / claimed world-record quad speeds on BP2.

---

## How this maps onto the mock PS

- **Part A (RL families):** Spinning Up + PPO paper → on-policy PPO dominates; teacher–student / concurrent estimator variants for blind robots.
- **Part B (train + MuJoCo):** Playground (native MuJoCo) or train elsewhere then deploy in MuJoCo; rsl_rl PPO everywhere.
- **Part C (wheeled 100 m dash):** Lee (hybrid loco/nav) + Tao (extreme speed / actuator fidelity) + robot_lab Go2W env; Margolis curriculum for pushing speed safely.

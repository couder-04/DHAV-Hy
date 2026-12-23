# S4 policy: literature review (Claude, 29 Nov 2026)

Scope: the ten questions in `prompt_lit.md`. Every paper below was looked up on the web on 29 Nov 2026.
I opened the arXiv abstract page, and for the most important papers the full HTML text.

How to read the marks:

- A number with no mark was seen on the paper page (abstract or full text).
- **UNVERIFIED** means I did not see it on a page in this session. It comes from memory or from a search
  snippet. Check it before you rely on it.
- "Our setting" means: 16-DoF wheeled quadruped, ~23 kg, fixed PD gains, 50 Hz, proprioception only,
  one TorchScript file on a Pi-class CPU, S1 history + S2 world guesser + S3 safety limits in front of S4.

This file gives options and evidence. It does not choose. The choice is yours after experiments.

---

## 1. Training algorithm

### Options

1. PPO with a symmetric actor and critic.
2. Asymmetric PPO: the critic sees privileged simulator state, the actor sees only what the robot has.
3. PPO with auxiliary losses (AuxPPO): extra supervised heads on the actor trunk.
4. Off-policy actor-critic at scale: Parallel Q-Learning (PQL), FastTD3, FastSAC.
5. Model-based: Dreamer-style world models, TD-MPC2.
6. Evolution strategies.
7. Distillation: privileged teacher, then a student by behaviour cloning or DAgger.

### Evidence

- **PPO at scale is still the standard.** Rudin, Hoeller, Reist, Hutter, "Learning to Walk in Minutes Using
  Massively Parallel Deep RL", CoRL 2021, [arXiv:2109.11978](https://arxiv.org/abs/2109.11978).
  Flat terrain policies in under 4 minutes, rough terrain in about 20 minutes, on one GPU.
  Most later locomotion papers below (CaT, Spot, Lee 2024, Rapid Locomotion, DreamWaQ, HIMLoco) use PPO.
- **Asymmetric actor-critic.** Pinto, Andrychowicz, Welinder, Zaremba, Abbeel, "Asymmetric Actor Critic for
  Image-Based Robot Learning", arXiv 2017, [arXiv:1710.06542](https://arxiv.org/abs/1710.06542). The critic uses
  full simulator state, the actor uses only its sensors. DreamWaQ (below) uses the same idea for locomotion:
  its critic sees body velocity, disturbance force and a height scan.
- **Parallel Q-Learning.** Li, Chen, Hong, Ajay, Agrawal, "Parallel Q-Learning: Scaling Off-policy RL under
  Massively Parallel Simulation", ICML 2023, [arXiv:2307.12983](https://arxiv.org/abs/2307.12983).
  Claims better wall-clock than PPO with "tens of thousands of parallel environments".
- **FastTD3.** Seo, Sferrazza, Geng, Nauman, Yin, Abbeel, "FastTD3: Simple, Fast, and Capable RL for Humanoid
  Control", arXiv 2025, [arXiv:2505.22642](https://arxiv.org/abs/2505.22642). Parallel envs, large batches,
  distributional critic. Faster than PPO on humanoid locomotion in IsaacLab and MuJoCo Playground,
  "particularly on rough terrain with domain randomization". Sim-to-real on Booster T1. The authors say they do
  not claim novelty over PQL.
- **FastSAC / FastTD3 sim-to-real recipe.** Seo, Sferrazza, Chen, Shi, Duan, Abbeel, "Learning Sim-to-Real
  Humanoid Locomotion in 15 Minutes", arXiv Dec 2025, [arXiv:2512.01996](https://arxiv.org/abs/2512.01996).
  Seen in the full text:
  - about 15 minutes on one RTX 4090 for G1 and T1 locomotion;
  - C51 distributional critic; FastSAC averages the two Q values instead of clipped double Q;
  - batch up to 8K; Adam lr 3e-4, weight decay 0.001, beta2 0.95; observation normalisation and layer norm;
  - gamma 0.97 for velocity tracking;
  - fewer than 10 reward terms; penalty weights ramp up with a curriculum as episodes get longer;
  - "PPO struggles under strong push perturbations" (pushes every 1-3 s), while FastSAC and FastTD3 still train.
  - No numeric PPO table was given; the comparison is in plots.
- **Off-policy in the real world.** Smith, Kostrikov, Levine, "A Walk in the Park: Learning to Walk in 20 Minutes
  With Model-Free RL", arXiv 2022, [arXiv:2208.07860](https://arxiv.org/abs/2208.07860). 20 minutes of real
  data. Not relevant for us as we train in sim, but it shows off-policy works on legged hardware.
- **Model-based.** Hansen, Su, Wang, "TD-MPC2: Scalable, Robust World Models for Continuous Control",
  ICLR 2024, [arXiv:2310.16828](https://arxiv.org/abs/2310.16828). 104 tasks, one hyperparameter set. It plans at
  run time, which is costly on a Pi. See question 3 for world models.
- **Distillation.** Ross, Gordon, Bagnell, "A Reduction of Imitation Learning and Structured Prediction to
  No-Regret Online Learning" (DAgger), AISTATS 2011, [arXiv:1011.0686](https://arxiv.org/abs/1011.0686).
  Lee et al. 2024 (wheeled-legged, below) train a PPO teacher with privileged data, then a GRU student by
  imitation. Barkour (below) distils several specialist skills into one Transformer generalist.
- **Evolution strategies.** I found no 2022-2026 paper that beats PPO for quadruped locomotion with ES alone.
  PMTG (Iscen et al., CoRL 2018, [arXiv:1910.02812](https://arxiv.org/abs/1910.02812)) used a linear policy over a
  trajectory generator learned in under 1000 rollouts; that is the strongest ES-style result I found, and it
  is old and slow. Treat ES as a fine-tuning tool at most (UNVERIFIED as a claim of the literature).

### Pros and cons for our setting

| Option | For us | Against us |
|---|---|---|
| PPO | Known, our past runs used it, all tooling exists | Past team runs showed reward fights; PPO needs many samples per change |
| Asymmetric PPO | Critic can see true friction, payload, slip from sim; cheap to add | None found; the actor still must infer state |
| AuxPPO | Our S2 already does the auxiliary job | Double work if S2 already predicts the same things |
| FastTD3 / FastSAC | Faster wall clock; holds up under strong pushes (FastSAC paper); reuses old data | Shown on humanoids, not on wheeled robots; more hyperparameters; MJX port of the recipe needed |
| TD-MPC2 / Dreamer | Sample-efficient | Planning cost on a Pi; larger nets; risk of model errors at high speed |
| ES | Simple, parallel | Very sample-hungry for 16-DoF |
| Teacher-student | Teacher can use full privileged state; student imitates | Imitation gap when the student cannot infer what the teacher used (see question 2) |

### What to test first

Run asymmetric PPO and FastSAC on the same task, same rewards, same DR and same evaluation. Compare wall
clock to a fixed fall rate, final speed, and fall rate under strong pushes. Both are cheap to set up.

---

## 2. Adaptation methods and what S4 should read

### Options

1. RMA: privileged encoder -> latent; then an adaptation module learns the latent from history.
2. Teacher-student with a privileged teacher (Lee 2020, Miki 2022, Lee 2024).
3. Concurrent estimator: a supervised network predicts explicit states (velocity, contacts), trained at
   the same time as the policy.
4. HIMLoco: explicit velocity plus a contrastive latent.
5. DreamWaQ: explicit velocity plus a VAE latent that predicts the next observation.
6. Regularised online adaptation (ROA): train encoder and adaptation module together in one phase.
7. Feed S2 estimates (mu, sigma), feed a learned latent, feed raw history, or a mix.

### Evidence

- **RMA.** Kumar, Fu, Pathak, Malik, "RMA: Rapid Motor Adaptation for Legged Robots", RSS 2021,
  [arXiv:2107.04034](https://arxiv.org/abs/2107.04034). Base policy plus adaptation module; adapts "within
  fractions of a second". Architecture details not on the abstract page (UNVERIFIED here).
- **Rapid Locomotion** (an RMA-style setup at speed). Margolis, Yang, Paigwar, Chen, Agrawal,
  "Rapid Locomotion via Reinforcement Learning", RSS 2022, [arXiv:2205.02824](https://arxiv.org/abs/2205.02824).
  Seen in the full text: history 15 steps; privileged 12 numbers -> 8-dim latent; adaptation module from
  42x15 history -> [256, 32] -> 8-dim latent. With system ID the real robot sustained 3.81 m/s at a 6.0 m/s
  command; without it 2.49 m/s. In sim, 5.46 vs 5.07 m/s. So the adaptation latent mattered much more on the
  real robot than in sim. This is a direct warning: sim-only tests can hide the value of adaptation.
- **Teacher-student.** Lee, Hwangbo, Wellhausen, Koltun, Hutter, "Learning Quadrupedal Locomotion over
  Challenging Terrain", Science Robotics 2020, [arXiv:2010.11251](https://arxiv.org/abs/2010.11251). Zero-shot to
  ANYmal, mud and snow not seen in training. The TCN student and terrain curriculum are from memory
  (UNVERIFIED on the abstract page).
  Miki et al., "Learning robust perceptive locomotion for quadrupedal robots in the wild", Science Robotics 2022,
  [arXiv:2201.08117](https://arxiv.org/abs/2201.08117): "attention-based recurrent encoder". The gated belief
  encoder name is from memory (UNVERIFIED).
- **Wheeled-legged teacher-student.** Lee, Bjelonic, Reske, Wellhausen, Miki, Hutter, "Learning Robust
  Autonomous Navigation and Locomotion for Wheeled-Legged Robots", Science Robotics 2024,
  [arXiv:2405.01792](https://arxiv.org/abs/2405.01792). Seen in the full text: PPO teacher with privileged data
  (contact state, terrain normal, contact force, velocity); GRU student by imitation; teacher is a 3-layer MLP;
  the student gets raw IMU, joint encoders and noisy height scan; **the authors skip a conventional state
  estimator and feed raw IMU data**.
- **Concurrent estimator.** Ji, Mun, Kim, Hwangbo, "Concurrent Training of a Control Policy and a State
  Estimator for Dynamic and Robust Legged Locomotion", RA-L 2022, [arXiv:2202.05481](https://arxiv.org/abs/2202.05481).
  Estimates base linear velocity, foot height and contact probability. 3.75 m/s on flat ground, 3.54 m/s on a
  slippery plate (friction 0.22). The KAIST Hound speed paper (question 6, 9) reuses this estimator.
- **HIMLoco.** Long, Wang, Li, Gao, Cao, Pang, "Hybrid Internal Model: Learning Agile Legged Locomotion with
  Simulated Robot Response", ICLR 2024, [arXiv:2312.11460](https://arxiv.org/abs/2312.11460). Explicit velocity
  plus an implicit latent trained by contrastive learning against the next state. About 1 hour on one RTX 4090.
  FLORES (a wheel-legged robot, RA-L 2026, [arXiv:2507.22345](https://arxiv.org/abs/2507.22345)) adapts HIM for
  wheel-leg control.
- **DreamWaQ.** Nahrendra, Yu, Myung, "DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain
  Imagination via Deep RL", ICRA 2023, [arXiv:2301.10602](https://arxiv.org/abs/2301.10602). Seen in the full
  text: one encoder, two heads (velocity by MSE; beta-VAE latent that reconstructs the next observation);
  history 5 steps; asymmetric critic. Survival 95.23 % vs 82.37 % for an RMA-style "AdaptationNet"; max push
  1.121 vs 0.714 m/s.
- **ROA.** Fu, Cheng, Pathak, "Deep Whole-Body Control", CoRL 2022, [arXiv:2210.10044](https://arxiv.org/abs/2210.10044).
  Names "Regularized Online Adaptation" for sim-to-real. The mechanism (one-phase training, latent
  regularised toward the adaptation module output) is from memory (UNVERIFIED on the page).
- **Explicit vs implicit, compared.** "Toward Understanding Key Estimation in Learning Robust Humanoid
  Locomotion", [arXiv:2403.05868](https://arxiv.org/abs/2403.05868) (authors and venue UNVERIFIED): compares
  explicit-only, velocity+latent, two key states, and a pure 16-dim latent. "SLR: Learning Quadruped Locomotion
  without Privileged Information", [arXiv:2406.04835](https://arxiv.org/abs/2406.04835) (authors, venue
  UNVERIFIED): self-learned latent, no privileged data. I did not open their result tables.
  **I found no quadruped paper that cleanly tests "explicit estimator outputs only" against "estimator + raw
  history" for the same policy.** This is a gap; we must test it ourselves.

### What papers point to for our S2/S3 case

- Methods that are strongest in the papers above (DreamWaQ, HIMLoco, Ji 2022, Hound) all feed **both** an
  explicit estimate (at least velocity) **and** some learned context, plus the current observation.
- Lee 2024 feeds raw IMU and lets the GRU learn. Rapid Locomotion shows the learned latent mattered on the real
  robot.
- So the evidence favours: S4 reads S2 mu and sigma, S3 caps, **and** a short raw history (or a small latent from
  it). Pure "estimates only" has no direct support in what I found.
- Risk if S4 reads S2 outputs: S4 learns to trust S2. If S2 is wrong on grass (out of distribution), S4 is wrong
  too. Training S4 with the **real S2 outputs** (with their errors) rather than true values reduces this
  mismatch. Feeding sigma lets S4 learn to be careful when S2 is unsure. The sigma idea is my reasoning, not a
  published result (UNVERIFIED as evidence).

### What to test first

Three actors, same everything else:
(a) S2 mu+sigma + S3 caps + current frame;
(b) (a) + last 5-15 raw frames;
(c) (b) with S2 replaced by its true values during training and S2 at test.
Score falls and speed on held-out DR cells, especially low friction and soft ground.

---

## 3. World models

### Options

1. Dreamer-style: learn a latent dynamics model, train the actor in imagination.
2. TD-MPC2: latent model plus planning at run time.
3. World model as a feature extractor only (WMP, DWL): the policy reads the model's latent.
4. Learned simulator (RWM) used to train a policy, then deploy.

### Evidence

- Wu, Escontrela, Hafner, Goldberg, Abbeel, "DayDreamer: World Models for Physical Robot Learning", arXiv 2022
  (CoRL 2022 UNVERIFIED), [arXiv:2206.14176](https://arxiv.org/abs/2206.14176). A quadruped learned to roll over,
  stand and walk in about 1 hour in the real world, no simulator; adapts to pushes in about 10 minutes.
- Lai, Cao, Xu, Wu, Lin, Kong, Yu, Zhang, "World Model-based Perception for Visual Legged Locomotion" (WMP),
  arXiv 2024 (ICRA 2025 UNVERIFIED), [arXiv:2409.16784](https://arxiv.org/abs/2409.16784). World model trained in
  sim predicts future perception; policy reads its state. Unitree A1. Code Apache-2.0.
- Gu, Wang, Zhu, Shi, Guo, Liu, Chen, "Advancing Humanoid Locomotion: Mastering Challenging Terrains with
  Denoising World Model Learning" (DWL), RSS 2024 (best paper finalist), [arXiv:2408.14472](https://arxiv.org/abs/2408.14472).
  One network, zero-shot sim-to-real on snow, slopes, stairs.
- Li, Krause, Hutter, "Robotic World Model: A Neural Network Simulator for Robust Policy Optimization in Robotics",
  arXiv 2025, [arXiv:2501.10100](https://arxiv.org/abs/2501.10100). Policy trained inside the learned model.
- "Uncertainty-Aware Robotic World Model", ETH, arXiv 2025, [arXiv:2504.16680](https://arxiv.org/abs/2504.16680)
  (authors UNVERIFIED): offline policy learning on real quadruped and humanoid.
- TD-MPC2 as in question 1.

### Pros and cons for our setting

- For: our S2 is already a "world guesser". WMP and DWL show a model latent helps a blind policy.
- Against: Dreamer-style imagination training adds a second simulator that can be wrong at 6-8 m/s, where we
  care most. Errors compound over the horizon.
- Against: TD-MPC2 plans at run time. A Pi CPU at 50 Hz (20 ms) leaves little room. I found no paper running
  TD-MPC2 on a Pi (UNVERIFIED either way).
- The useful part for us is "predict the next frame as a training signal". S2 already does next-frame targets
  (round 1c notes). That is the DreamWaQ / DWL idea in a cheaper form.

### What to test first

No full world-model training. Test only: does adding S2's latent (or a next-frame-prediction head) to the S4
input improve falls and speed against S2 mu/sigma alone? This is the cheap part of the world-model idea.

---

## 4. Gaits for a wheeled-legged robot

### Options

1. Pure RL, no gait prior (emergent walking/driving).
2. CPG or trajectory generator, policy modulates it (CPG-RL, PMTG).
3. Phase-based rewards or gait-parameter commands (Walk These Ways).
4. Residual policy over a hand-written gait.
5. Mixture of experts or several heads in one file, with a learned gate.
6. AMP / style rewards from reference motions.
7. Hierarchical: high-level picks a mode or expert, low-level experts act.

### Evidence

- **Lee et al. 2024 (wheeled ANYmal / Swiss-Mile).** Seen in the full text:
  - Actions: 12 joint position targets + 4 wheel velocity targets, into PD controllers. Same action space as ours.
  - "The earlier CPG-based action space was dropped to remove engineered gait bias." Gait switching is learned
    "without handcrafted heuristics like CPG or predefined gait sequences".
  - Training command range: vx -2.5 to 2.5 m/s, vy -1.2 to 1.2 m/s, yaw -1.5 to 1.5 rad/s.
  - Peak 5.0 m/s on flat ground; hardware limit 6.3 m/s (45 rad/s x 0.14 m wheel radius).
  - Mean 1.68 m/s in missions with mechanical cost of transport 0.16; 53 % lower than an ANYmal comparison.
  - Behaviour: drives, creeps over large obstacles, trots on stairs, uses wheels as active suspension.
  - Actuator network for the joints; joint friction randomised.
- **Swiss-Mile is now RIVR** (Robot Report, Jan 2025, [link](https://www.therobotreport.com/swiss-mile-rebrands-to-rivr-continues-developing-wheeled-quadrupeds/)).
- **Model-based wheeled gait generation.** Bjelonic, Grandia, Harley, Galliard, Zimmermann, Hutter, "Whole-Body
  MPC and Online Gait Sequence Generation for Wheeled-Legged Robots", IROS 2021,
  [arXiv:2010.06322](https://arxiv.org/abs/2010.06322). Aperiodic gaits from "kinematic leg utilities"; cost of
  transport reduced "by up to 85 %". Useful as an idea for when to lift a leg.
- **Other wheel-leg RL.** ATRos (Sun, Ji, Qu, Wang, Zhang, IROS 2025 workshop submission,
  [arXiv:2510.09980](https://arxiv.org/abs/2510.09980)): 12 leg + 4 wheel actions, proprioception only, no
  predefined gaits, energy-aware reward, tested on grass; no numbers on the page.
  AWARE (Zhao et al., RA-L 2026, [arXiv:2604.23761](https://arxiv.org/abs/2604.23761)): high-level policy routes to
  learned rolling, stepping and hybrid experts; smooth mode switching on the M20 robot.
  Chamorro et al., "RL for Blind Stair Climbing with Legged and Wheeled-Legged Robots", arXiv 2024,
  [arXiv:2402.06143](https://arxiv.org/abs/2402.06143): asymmetric actor-critic and a boolean mode input.
  "Learning to Recover: Dynamic Reward Shaping with Wheel-Leg Coordination for Fallen Robots",
  [arXiv:2506.05516](https://arxiv.org/abs/2506.05516), tested on Go2-W (99.1 % / 97.8 % recovery rates from the
  search snippet; UNVERIFIED on page).
  Unitree B2-W product page ([link](https://unitree.com/b2-w)) gives wheel data only (search snippet: 225 mm
  wheel, 50 N·m, 57 rad/s; UNVERIFIED on page). I found no RL paper specific to B2-W.
- **CPG.** Bellegarda, Ijspeert, "CPG-RL: Learning Central Pattern Generators for Quadruped Locomotion", RA-L 2022,
  [arXiv:2211.00458](https://arxiv.org/abs/2211.00458). Policy sets oscillator amplitude and frequency; handled an
  added load of 13.75 kg (115 % of body mass).
- **PMTG.** Iscen et al., "Policies Modulating Trajectory Generators", CoRL 2018,
  [arXiv:1910.02812](https://arxiv.org/abs/1910.02812).
- **Walk These Ways.** Margolis, Agrawal, CoRL 2022, [arXiv:2212.03238](https://arxiv.org/abs/2212.03238). One
  policy, many gaits chosen by command inputs (foot swing, posture, speed). Code MIT.
- **MoE.** Huang, Zhu, Du, Zhao, "MoE-Loco: Mixture of Experts for Multitask Locomotion", arXiv 2025,
  [arXiv:2503.08564](https://arxiv.org/abs/2503.08564). MoE "reduces the gradient conflicts" of multitask RL;
  experts specialise.
- **AMP.** Peng, Ma, Abbeel, Levine, Kanazawa, "AMP: Adversarial Motion Priors for Stylized Physics-Based
  Character Control", SIGGRAPH 2021 (venue UNVERIFIED on page), [arXiv:2104.02180](https://arxiv.org/abs/2104.02180).
  Escontrela, Peng, Yu, Zhang, Iscen, Goldberg, Abbeel, "Adversarial Motion Priors Make Good Substitutes for
  Complex Reward Functions", arXiv 2022 (IROS 2022 UNVERIFIED), [arXiv:2203.15103](https://arxiv.org/abs/2203.15103).
  Style from a few seconds of dog motion; "energy-efficient locomotion with natural gait transitions". We have
  no wheeled reference motion, so AMP would need motions from our own earlier policies.

### Pros and cons for our setting

- Pure RL with 16 actions is what the strongest wheeled-legged result (Lee 2024) used. It removed the CPG on
  purpose. For a 100 m dash on wheels, driving is the main gait; legs act as suspension and for balance.
- CPG / gait generator: our team's past CPG dash gaits reached 7.3-7.6 m/s in sim, but a CPG biases toward
  stepping, which wastes energy when rolling.
- MoE in one file is allowed by the rules. It reduces gradient conflict between, say, dash and turn and push
  recovery. Risk: the gate switches during a run and causes a jerk; a soft gate (weighted sum) avoids hard
  switches.
- AMP needs reference data we do not have for wheels.

### What to test first

Pure RL (16 actions, no gait prior) against the same policy with a 2-4 expert soft MoE head. Same rewards.
Look at speed, falls, and whether the gate weights jump at speed changes.

---

## 5. Network architecture

### Options

MLP over a stacked history; GRU/LSTM; TCN (1D conv over history); Transformer; state-space (S4/Mamba/LRU).
Critic: MLP on privileged state.

### Evidence

- CaT: actor and critic [512, 256, 128] ELU MLP; **policy at 50 Hz on a Raspberry Pi 4**; PD at 10 kHz
  (Chane-Sane et al. 2024, full text). This is the closest proof that a ~0.3M-parameter MLP fits our compute.
- Rapid Locomotion: policy [512, 256, 128], adaptation [256, 32], history 15.
- KAIST Hound: policy and value [256, 128, 64], estimator [256, 128] (Shin et al., full text, see question 6).
- Lee 2024: teacher MLP, student GRU.
- Barkour: Transformer generalist distilled from specialists (Caluwaerts et al., arXiv 2023,
  [arXiv:2305.14654](https://arxiv.org/abs/2305.14654)).
- FastSAC recipe: observation normalisation and layer norm help stability.
- Smoothness: Chen et al., "Learning Smooth Humanoid Locomotion through Lipschitz-Constrained Policies",
  IROS 2025 per project page, [arXiv:2410.11825](https://arxiv.org/abs/2410.11825). A gradient penalty makes
  actions change smoothly with inputs. A spectral-normalisation version ([arXiv:2504.08246](https://arxiv.org/abs/2504.08246))
  uses less GPU memory.

### Pros and cons for our setting

- MLP: fastest on a Pi, easy to export to TorchScript, no hidden state to reset. S1/S2 already compress the
  history, so S4 may not need memory of its own.
- GRU: handles long context (slow friction change over the run). Hidden state must be handled in TorchScript.
- TCN: fixed window, no state, good on CPU. Our S2 round 2 already compared TCN vs GRU vs LRU.
- Transformer: costly on CPU for small gain at 50 Hz.
- Latency: I found no paper with a timed 1M-parameter network on a Pi 5. A rough count: a 1M-weight MLP is
  about 2M multiply-adds per step. That should be a few milliseconds or less on a Pi CPU (UNVERIFIED estimate;
  measure it on the device in TorchScript with one thread).

### What to test first

Time S2 + S3 + S4 together on the target Pi in TorchScript, one thread, 1000 steps, report p50 and p99. Then
compare MLP vs GRU actor of equal size with the same inputs. Add the Lipschitz penalty as a third arm only if
actions are jerky.

---

## 6. Reward design without conflicts

### Options

1. Many additive terms (task + regularisers), hand-tuned weights.
2. Multiplicative or gated terms (task reward scales the penalties).
3. Constraints as terminations (CaT).
4. Constrained RL: Lagrangian PPO, P3O, IPO.
5. Reward curricula: penalty weights grow over training.
6. Potential-based shaping.
7. Command-based gating (some terms only on for some commands).

### Evidence

- **CaT.** Chane-Sane, Léziart, Flayols, Stasse, Souères, Mansard, "CaT: Constraints as Terminations for Legged
  Locomotion RL", IROS 2024, [arXiv:2403.18765](https://arxiv.org/abs/2403.18765). Seen in the full text:
  - termination probability: delta = max_i p_i_max · clip(c_i+ / c_i_max, 0, 1), with c_i_max a moving
    average of the batch maximum violation;
  - reward is multiplied by (1 - delta), and done is set to delta;
  - hard constraints (p_max = 1): knee/base contact, foot contact force above 50 N;
  - soft constraints (p_max from 0.05 to 0.25 over training): torque, joint velocity, joint acceleration, action
    rate;
  - style constraints only on flat ground (orientation, air time, number of contacts, stand still);
  - **the only reward is velocity tracking** (or even a constant 1 with tracking as a constraint);
  - sim, flat: CaT reward 682.9 with torque violation 0.5 %; N-P3O 593.2 with 8 %;
  - real Solo-12 obstacles: average success 79.4 % (tracking reward) and 90.6 % (tracking as constraint),
    vs 34.4 % when style was always on.
  - Code: [gepetto/constraints-as-terminations](https://github.com/gepetto/constraints-as-terminations).
- **Constraints with IPO.** Kim, Oh, Lee, Choi, Ji, Jung, Youm, Hwangbo, "Not Only Rewards But Also Constraints:
  Applications on Legged Robot Locomotion", T-RO 2024, [arXiv:2308.12517](https://arxiv.org/abs/2308.12517).
  Seen in the full text:
  - modified IPO (log barriers, adaptive thresholds, multi-head cost value), with TRPO;
  - two constraint types: probabilistic (chance of a bad event: joint limits, body contact, gait pattern) and
    average (mean of a quantity: foot clearance, contact velocity, symmetry);
  - 11 constraints, only 3 reward terms (command tracking, torque, smoothness);
  - one reward coefficient retuned per robot over 7 robots (Raibo, Hound, Go1, Mini Cheetah, ANYmal B/C,
    Atlas);
  - IPO beat P3O in their table (traversability 0.811 vs 0.781); P3O sometimes violated thresholds.
- **P3O.** Zhang, Shen, Yang, Chen, Yuan, Wang, Tao, "Penalized Proximal Policy Optimization for Safe RL",
  IJCAI 2022, [arXiv:2205.11814](https://arxiv.org/abs/2205.11814).
- **What high-speed papers used.**
  - Rapid Locomotion (3.9 m/s): xy tracking +0.02, yaw +0.01, plus small penalties (z velocity -0.04, base
    height -0.6, torques -2e-7, action rate -2e-4, air time +0.02, ...). A grid adaptive curriculum on
    (vx, yaw) commands: cells next to a mastered cell are added when tracking passes a threshold.
  - KAIST Hound (6.5 m/s treadmill): Shin, Song, Ji, Park, "Actuator-Constrained RL for High-Speed Quadrupedal
    Locomotion", arXiv 2023, [arXiv:2312.17507](https://arxiv.org/abs/2312.17507). Torques outside the motor
    operating region −V_bus ≤ (R/K_t)τ + (1/K_v)ω ≤ V_bus are **saturated**, not penalised. Rewards: tracking,
    contact velocity, foot slip, clearance, orientation, joint penalties, smoothness, and a symmetric gait term.
  - Spot RL (5.2 m/s): Miller, Yu, Brauckmann, Farshidian, "High-Performance RL on Spot: Optimizing Simulation
    Parameters with Distributional Measures", arXiv 2025, [arXiv:2504.17857](https://arxiv.org/abs/2504.17857).
    PPO (RSL_RL), commands up to 5.5 m/s, usual task + style + regulariser terms, **no special speed reward**.
    The jump from 3.8 to 5.2 m/s came from better simulator parameters, not from rewards.
  - FastSAC recipe: fewer than 10 terms; penalty weights ramp up with episode length.
- **Reward curriculum.** FastSAC recipe and CaT (p_max schedule) both start soft and tighten.
- **Multiplicative rewards, potential-based shaping.** I did not find a 2022-2026 locomotion paper in this
  session that tests multiplicative against additive rewards. Potential-based shaping is Ng, Harada, Russell,
  ICML 1999 (no arXiv; UNVERIFIED in this session). Treat both as untested ideas here.

### How to detect terms that cancel

No paper above gives a standard tool for this. Practical checks (my proposals, not from papers):
- log each term's per-step mean and std per command bin; a term whose sign flips with the speed bin is fighting;
- compute the correlation between per-episode sums of each pair of terms; strong negative pairs are fighting;
- per-term gradient conflict: cosine between policy gradients of term pairs (the MoE-Loco paper uses the
  "gradient conflict" framing).

### Positive vs negative rewards and termination

- CaT makes the reward positive (tracking only) and turns all "bad" things into a lower chance of future reward.
  Then dying early always costs, so the agent does not learn to end episodes on purpose.
- With many negative penalties, a fall can look attractive (it stops the penalties). An alive bonus (FastSAC)
  or a positive-only reward (CaT) avoids this.

### Pros and cons for our setting

- CaT fits our "one fall = run lost" rule: falls, leg hits and body contacts become hard terminations; torque
  margin, lean and wheel slip become soft constraints. It reuses PPO with a small change. It worked on a
  Raspberry Pi 4 robot.
- IPO (Kim 2024) is more principled but uses TRPO and a cost critic per constraint; more code.
- S3 already gives caps (speed, accel, turn, lean, torque margin). These caps can be the constraint limits in
  CaT, so S3 and S4 agree by design.

### What to test first

Our current reward set vs CaT (tracking reward + energy, everything else as constraints, limits from S3).
Same algorithm, same DR. Compare falls, leg hits, speed and the term-fighting checks above.

---

## 7. Domain randomisation and coverage

### Options

Uniform DR; terrain and command curricula; automatic DR (ADR); adversarial or worst-case DR; actuator models;
soft-ground contact models; latency and noise models; simulator parameter fitting.

### Evidence

- **ADR.** OpenAI et al., "Solving Rubik's Cube with a Robot Hand", arXiv 2019,
  [arXiv:1910.07113](https://arxiv.org/abs/1910.07113). DR ranges grow as the policy succeeds ("ever-increasing
  difficulty").
- **Game-inspired terrain curriculum.** Rudin et al. 2021 (question 1).
- **Grid command curriculum.** Rapid Locomotion (question 6). DR ranges there: friction 0.05-4.00, restitution
  0-1, payload -1 to 3 kg, CoM ±0.10 m, motor strength 90-110 %.
- **Adversarial testing and training.** "Rethinking Robustness Assessment: Adversarial Attacks on Learning-based
  Quadrupedal Locomotion Controllers", RSS 2024 (per search snippet; authors UNVERIFIED),
  [arXiv:2405.12424](https://arxiv.org/abs/2405.12424): learned attack sequences find failures; fine-tuning on
  them improves robustness. Adversarial disturbance learning, [arXiv:2404.14405](https://arxiv.org/abs/2404.14405)
  (details UNVERIFIED): a learned state-conditioned push generator.
- **Actuator models.** Hwangbo, Lee, Dosovitskiy, Bellicoso, Tsounis, Koltun, Hutter, "Learning agile and dynamic
  motor skills for legged robots", Science Robotics 2019, [arXiv:1901.08652](https://arxiv.org/abs/1901.08652).
  The actuator network is from memory (UNVERIFIED on the abstract page); Lee 2024 confirms an actuator network
  on the wheeled ANYmal. Hound uses a DC motor torque-speed region (question 6).
- **Simulator parameter fitting at speed.** Spot RL (2025): CMA-ES (100 iterations, population 10, 8 params:
  joint friction and torque-speed limits) to match real and sim joint data using Wasserstein and MMD distances.
  Peak 3.8 -> 5.2 m/s. Also modelled 5 ms action delay; friction static U(0.3, 1.0), dynamic U(0.3, 0.8);
  ±2.5 kg mass. They say unmodelled power limits held back the baseline.
- **Soft ground.**
  - Choi, Ji, Park, Kim, Mun, Lee, Hwangbo, "Learning quadrupedal locomotion on deformable terrain", Science
    Robotics 2023, DOI 10.1126/scirobotics.ade2256 (no arXiv found). A granular-media contact model from soft
    beach sand to asphalt; 3.03 m/s on sand with feet fully sunk (from press release and news; UNVERIFIED in
    the paper text).
  - MILD, Luo et al., RA-L, [arXiv:2608.19955](https://arxiv.org/abs/2608.19955): discrete-element contact
    solver for yielding ground; says randomising MuJoCo's built-in spring-damper contact is "fundamentally
    limited" (search snippet; I did not read the full text).
  - Lee 2020: mud and snow handled without being in training.
  - Rapid Locomotion on grass: 10 m in 2.94 s (about 3.4 m/s), vs 3.9 m/s peak indoors.
- **Payload / CoM.** Rapid Locomotion CoM ±0.10 m; CPG-RL 115 % added load; FastSAC recipe CoM randomisation.

### Pros and cons for our setting

- Uniform DR over a large box leaves corners (low friction + heavy payload + push at top speed) rarely
  sampled. Our eval cares about the worst cell, not the mean.
- ADR or a grid curriculum over DR cells (like the Rapid Locomotion command grid) keeps training where the
  policy is weak.
- Adversarial pushes/attacks find the worst cell directly; they can also be used as a test tool only.
- Soft ground: our sticky-soil force and sinkage are in place. MILD's warning means the MuJoCo contact
  softness alone may not be enough; keep a separate grass/mud model in the test set, not only in training.
- Spot RL says the largest real-world gain came from fitting actuator and friction parameters. We cannot fit to
  our real robot yet (no real data), so wide actuator DR is the fallback.

### What to test first

Build a DR grid (friction x payload/CoM x soil type x push x delay), train with uniform sampling, then measure
the per-cell fall rate. Then add a "sample weak cells more" curriculum and compare the worst-cell fall rate.

---

## 8. Evaluation

### Evidence

- Agarwal, Schwarzer, Castro, Courville, Bellemare, "Deep RL at the Edge of the Statistical Precipice",
  NeurIPS 2021 (outstanding paper), [arXiv:2108.13264](https://arxiv.org/abs/2108.13264). Use interval
  estimates, performance profiles and the interquartile mean (IQM) over seeds. Library `rliable` (Apache-2.0).
- CaT reports success per obstacle over 4 seeds and many attempts, plus constraint violation rate.
- DreamWaQ reports survival rate and max survivable push.
- Barkour: time-based score on a fixed course.
- Spot RL: Wasserstein and MMD between real and sim distributions; scripted command sequences.
- Adversarial attacks (arXiv:2405.12424) as a worst-case test.

### Sample sizes for "zero falls"

Plain statistics, not from a paper above: if a policy has 0 falls in n independent episodes, the 95 % upper
bound on the true fall rate is about 3/n ("rule of three"). So 0 falls in 300 episodes only shows the fall
rate is below about 1 %. To claim below 0.1 % you need about 3000 clean episodes per condition.
Seeds: report at least 3-5 training seeds; IQM and bootstrap intervals over seeds (Agarwal 2021).

### Matching an external evaluator with ~100 metrics

- Keep our own suite as a superset of every metric we know the organisers run (lateral, yaw, high-speed yaw,
  CoT, 250 N push for 0.1 s, payload ≥ 10 kg with CoM shift, unknown friction).
- Run it on the exact official actuator config.
- Track a per-metric pass/fail table and the worst cell, not only the mean.
- Add an adversarial search as a final check (arXiv:2405.12424).

### What to test first

Fix the eval suite and seed count before comparing designs. Every candidate below uses the same suite.

---

## 9. Standing start and a 100 m dash on grass

### Evidence

- Lee 2024 (wheeled): peak 5.0 m/s; hardware limit 6.3 m/s from 45 rad/s × 0.14 m. Our wheel line in sim is
  14(1 − ω/45) (memory D37), so the same 45 rad/s ceiling appears.
- Hound: 100 m in 19.87 s outdoors (peak about 5.9 m/s), 6.5 m/s on a treadmill, 7 m/s failed. Speed limited by
  the motor torque-speed region; they saturate torque to that region in training.
- Spot RL: better motor model raised peak from 3.8 to 5.2 m/s; limit was power delivery.
- Rapid Locomotion: on grass 3.4 m/s vs 3.9 m/s peak indoors; command grid curriculum to reach high speed.
- Friction-aware wheeled-legged safety (Peng et al., [arXiv:2409.09845](https://arxiv.org/abs/2409.09845), from
  search snippet): slip is especially dangerous for wheeled-legged robots.
- I found no RL paper on wheel slip control or traction control for a wheeled-legged sprint. This is a gap.
- Classical traction control (car tyres) keeps the slip ratio near the peak of the friction curve, usually
  quoted around 0.1-0.2 on hard ground (textbook knowledge, Pacejka; UNVERIFIED in this session, and grass may
  differ a lot).

### Options

1. Let RL learn acceleration with an acceleration cap from S3 (u is already a safe command).
2. A ramped command during training (start from rest, command rises at a rate drawn from a range).
3. A soft constraint on wheel slip ratio (CaT-style), with the limit from S2's friction guess.
4. A hand-written slip limiter inside the TorchScript (allowed by D35), after the network: cut wheel speed
   target when slip ratio passes a limit.
5. Lean forward / weight shift learned by the legs to load the driven wheels.

### Pros and cons

- 1 and 2 are simple and need no new code beyond the command sampler.
- 3 keeps the policy in charge and is easy to test.
- 4 is safe and explainable but may fight the policy; train with it inside the loop, not added later.
- On grass, the peak slip and friction are unknown; S2's friction mu and sigma are the inputs for 3 or 4.

### What to test first

Add standing-start episodes (zero speed, command ramp from 0 to 6-8 m/s) on each soil type. Measure time to
100 m, peak slip ratio, falls. Then compare "no slip constraint" vs "soft slip constraint".

---

## 10. Candidate S4 designs

All three share: the same simulator and DR grid, the same eval suite (question 8), the same S1/S2/S3 in front,
the 16-dim action (12 leg position targets, 4 wheel velocity targets), fixed PD gains, and the S3 caps as
constraint limits. They differ in algorithm, constraint handling, and network.

### Design A: asymmetric PPO + CaT constraints + MLP

Build:
- Actor input: current frame, S2 mu and sigma, S3 caps and safe command u, last 5-15 raw frames.
- Actor: MLP about [512, 256, 128] (size as CaT, which ran on a Pi 4 at 50 Hz).
- Critic: MLP on actor input + true sim state (true velocity, friction, payload, CoM, soil, slip, delays).
- Reward: velocity tracking (+ small energy term). Hard constraints: fall, leg/body contact. Soft constraints
  (p_max ramp 0.05 -> 0.25 as in CaT): torque margin, joint velocity, lean, turn rate, acceleration, wheel slip,
  each with limits from S3.
- Commands: grid adaptive curriculum over (vx, vy, yaw), with standing-start episodes.

Train: PPO on MJX, thousands of envs; S2 run online so S4 sees S2's real errors.

Test: full suite; per-cell fall rate; term-fighting checks; Pi latency.

### Design B: FastSAC (or FastTD3) with the same inputs and constraints

Build: same actor/critic inputs as A. FastSAC recipe: C51 critic, layer norm, observation normalisation,
large batch, gamma about 0.97, penalty curriculum. CaT terminations work with any algorithm that takes a
non-boolean done; FastSAC needs that change (CaT used rl-games, modified for this).

Train: same envs, same wall-clock budget as A.

Test: same as A, plus a strong-push stress test (pushes every 1-3 s), where the FastSAC paper says PPO
struggles.

### Design C: privileged teacher, then a student with a soft mixture-of-experts head

Build:
- Teacher: Design A or B trained with true state as actor input.
- Student: GRU or TCN over raw history + S2 mu/sigma + S3 caps, ending in 2-4 experts mixed by a soft gate
  (weighted sum, no hard switch), as MoE-Loco and AWARE suggest for many behaviours in one file.
- Distil with DAgger (student acts, teacher labels), then fine-tune the student with RL (the same constraints).

Train: teacher first, then student; check that the student reaches the teacher's fall rate on every cell.

Test: same suite; also look at gate weights over time to confirm no jerky switches at speed changes.

### Order to run (each step uses the result of the one before)

1. Fix the eval suite, seed count and Pi latency test.
2. Design A with our current rewards vs Design A with CaT. This answers question 6.
3. Design A input variants (S2 only vs S2 + raw history). This answers question 2.
4. Design B vs the best A, same wall clock. This answers question 1.
5. Design C only if A or B shows a gap between cells (e.g. dash fine, push recovery poor) that a single head
   does not close.
6. Standing-start and slip-constraint tests on the best design (question 9).

---

## Sources

| # | Paper (authors, title, venue, year) | Link | Public code and licence |
|---|---|---|---|
| 1 | Rudin, Hoeller, Reist, Hutter. Learning to Walk in Minutes Using Massively Parallel Deep RL. CoRL 2021 | [arXiv:2109.11978](https://arxiv.org/abs/2109.11978) | [legged_gym](https://github.com/leggedrobotics/legged_gym): BSD-3-Clause style text (GitHub shows NOASSERTION); [rsl_rl](https://github.com/leggedrobotics/rsl_rl): same |
| 2 | Pinto, Andrychowicz, Welinder, Zaremba, Abbeel. Asymmetric Actor Critic for Image-Based Robot Learning. arXiv 2017 | [arXiv:1710.06542](https://arxiv.org/abs/1710.06542) | none checked |
| 3 | Li, Chen, Hong, Ajay, Agrawal. Parallel Q-Learning. ICML 2023 | [arXiv:2307.12983](https://arxiv.org/abs/2307.12983) | [Improbable-AI/pql](https://github.com/Improbable-AI/pql): MIT |
| 4 | Seo, Sferrazza, Geng, Nauman, Yin, Abbeel. FastTD3. arXiv 2025 | [arXiv:2505.22642](https://arxiv.org/abs/2505.22642) | [younggyoseo/FastTD3](https://github.com/younggyoseo/FastTD3): MIT (with BAIR Commons header) |
| 5 | Seo, Sferrazza, Chen, Shi, Duan, Abbeel. Learning Sim-to-Real Humanoid Locomotion in 15 Minutes. arXiv 2025 | [arXiv:2512.01996](https://arxiv.org/abs/2512.01996) | [amazon-far/holosoma](https://github.com/amazon-far/holosoma): Apache-2.0 |
| 6 | Smith, Kostrikov, Levine. A Walk in the Park. arXiv 2022 | [arXiv:2208.07860](https://arxiv.org/abs/2208.07860) | not checked |
| 7 | Hansen, Su, Wang. TD-MPC2. ICLR 2024 | [arXiv:2310.16828](https://arxiv.org/abs/2310.16828) | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2): MIT |
| 8 | Ross, Gordon, Bagnell. DAgger. AISTATS 2011 | [arXiv:1011.0686](https://arxiv.org/abs/1011.0686) | none |
| 9 | Iscen, Caluwaerts, Tan, Zhang, Coumans, Sindhwani, Vanhoucke. Policies Modulating Trajectory Generators. CoRL 2018 | [arXiv:1910.02812](https://arxiv.org/abs/1910.02812) | none checked |
| 10 | Kumar, Fu, Pathak, Malik. RMA. RSS 2021 | [arXiv:2107.04034](https://arxiv.org/abs/2107.04034) | not checked |
| 11 | Margolis, Yang, Paigwar, Chen, Agrawal. Rapid Locomotion via RL. RSS 2022 | [arXiv:2205.02824](https://arxiv.org/abs/2205.02824) | [Improbable-AI/rapid-locomotion-rl](https://github.com/Improbable-AI/rapid-locomotion-rl): MIT |
| 12 | Lee, Hwangbo, Wellhausen, Koltun, Hutter. Learning Quadrupedal Locomotion over Challenging Terrain. Science Robotics 2020 | [arXiv:2010.11251](https://arxiv.org/abs/2010.11251) | none |
| 13 | Miki, Lee, Hwangbo, Wellhausen, Koltun, Hutter. Learning robust perceptive locomotion in the wild. Science Robotics 2022 | [arXiv:2201.08117](https://arxiv.org/abs/2201.08117) | none |
| 14 | Lee, Bjelonic, Reske, Wellhausen, Miki, Hutter. Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots. Science Robotics 2024 | [arXiv:2405.01792](https://arxiv.org/abs/2405.01792) | none |
| 15 | Ji, Mun, Kim, Hwangbo. Concurrent Training of a Control Policy and a State Estimator. RA-L 2022 | [arXiv:2202.05481](https://arxiv.org/abs/2202.05481) | none found |
| 16 | Long, Wang, Li, Gao, Cao, Pang. Hybrid Internal Model (HIMLoco). ICLR 2024 | [arXiv:2312.11460](https://arxiv.org/abs/2312.11460) | [InternRobotics/HIMLoco](https://github.com/InternRobotics/HIMLoco): CC BY-NC-SA 4.0 (non-commercial) |
| 17 | Nahrendra, Yu, Myung. DreamWaQ. ICRA 2023 | [arXiv:2301.10602](https://arxiv.org/abs/2301.10602) | no official code found |
| 18 | Fu, Cheng, Pathak. Deep Whole-Body Control (ROA). CoRL 2022 | [arXiv:2210.10044](https://arxiv.org/abs/2210.10044) | not checked |
| 19 | Key estimation in humanoid locomotion (authors UNVERIFIED). arXiv 2024 | [arXiv:2403.05868](https://arxiv.org/abs/2403.05868) | not checked |
| 20 | SLR: Learning Quadruped Locomotion without Privileged Information (authors UNVERIFIED). arXiv 2024 | [arXiv:2406.04835](https://arxiv.org/abs/2406.04835) | not checked |
| 21 | Wu, Escontrela, Hafner, Goldberg, Abbeel. DayDreamer. arXiv 2022 | [arXiv:2206.14176](https://arxiv.org/abs/2206.14176) | [danijar/dreamerv3](https://github.com/danijar/dreamerv3) (later algorithm): MIT |
| 22 | Lai, Cao, Xu, Wu, Lin, Kong, Yu, Zhang. World Model-based Perception for Visual Legged Locomotion. arXiv 2024 | [arXiv:2409.16784](https://arxiv.org/abs/2409.16784) | [bytedance/WMP](https://github.com/bytedance/WMP): Apache-2.0 |
| 23 | Gu, Wang, Zhu, Shi, Guo, Liu, Chen. Denoising World Model Learning (DWL). RSS 2024 | [arXiv:2408.14472](https://arxiv.org/abs/2408.14472) | none found |
| 24 | Li, Krause, Hutter. Robotic World Model. arXiv 2025 | [arXiv:2501.10100](https://arxiv.org/abs/2501.10100) | not found |
| 25 | Uncertainty-Aware Robotic World Model (ETH; authors UNVERIFIED). arXiv 2025 | [arXiv:2504.16680](https://arxiv.org/abs/2504.16680) | not checked |
| 26 | Bjelonic, Grandia, Harley, Galliard, Zimmermann, Hutter. Whole-Body MPC and Online Gait Sequence Generation for Wheeled-Legged Robots. IROS 2021 | [arXiv:2010.06322](https://arxiv.org/abs/2010.06322) | none |
| 27 | Sun, Ji, Qu, Wang, Zhang. ATRos. IROS 2025 workshop submission | [arXiv:2510.09980](https://arxiv.org/abs/2510.09980) | none |
| 28 | Zhao, Xu, Lu, Chu, Lyu, Sun, Hao. AWARE: agility of wheeled-legged robots for reflexive obstacle evasion. RA-L 2026 | [arXiv:2604.23761](https://arxiv.org/abs/2604.23761) | none listed |
| 29 | Song, Xu, Zheng, Li, Bi, Ma. FLORES: A Reconfigured Wheel-Legged Robot. RA-L 2026 | [arXiv:2507.22345](https://arxiv.org/abs/2507.22345) | [ZhichengSong6/FLORES](https://github.com/ZhichengSong6/FLORES): no licence file |
| 30 | Chamorro, Klemm, de la Iglesia Valls, Pal, Siegwart. RL for Blind Stair Climbing with Legged and Wheeled-Legged Robots. arXiv 2024 | [arXiv:2402.06143](https://arxiv.org/abs/2402.06143) | none |
| 31 | Learning to Recover: Dynamic Reward Shaping with Wheel-Leg Coordination (authors UNVERIFIED). arXiv 2025 | [arXiv:2506.05516](https://arxiv.org/abs/2506.05516) | not checked |
| 32 | Peng et al. Friction-aware safety locomotion for wheeled-legged robots (title UNVERIFIED). arXiv 2024 | [arXiv:2409.09845](https://arxiv.org/abs/2409.09845) | not checked |
| 33 | Bellegarda, Ijspeert. CPG-RL. RA-L 2022 | [arXiv:2211.00458](https://arxiv.org/abs/2211.00458) | none |
| 34 | Margolis, Agrawal. Walk These Ways. CoRL 2022 | [arXiv:2212.03238](https://arxiv.org/abs/2212.03238) | [Improbable-AI/walk-these-ways](https://github.com/Improbable-AI/walk-these-ways): MIT |
| 35 | Huang, Zhu, Du, Zhao. MoE-Loco. arXiv 2025 | [arXiv:2503.08564](https://arxiv.org/abs/2503.08564) | not checked |
| 36 | Peng, Ma, Abbeel, Levine, Kanazawa. AMP. 2021 | [arXiv:2104.02180](https://arxiv.org/abs/2104.02180) | not checked |
| 37 | Escontrela, Peng, Yu, Zhang, Iscen, Goldberg, Abbeel. AMP Make Good Substitutes for Complex Reward Functions. arXiv 2022 | [arXiv:2203.15103](https://arxiv.org/abs/2203.15103) | [escontra/AMP_for_hardware](https://github.com/escontra/AMP_for_hardware): BSD-3-Clause style text (legged_gym base) |
| 38 | Caluwaerts, Iscen, et al. Barkour. arXiv 2023 | [arXiv:2305.14654](https://arxiv.org/abs/2305.14654) | none |
| 39 | Chen, He, Wang, et al. Learning Smooth Humanoid Locomotion through Lipschitz-Constrained Policies. IROS 2025 | [arXiv:2410.11825](https://arxiv.org/abs/2410.11825) | not checked |
| 40 | Shin et al. Spectral Normalization for Lipschitz-Constrained Policies. arXiv 2025 | [arXiv:2504.08246](https://arxiv.org/abs/2504.08246) | not checked |
| 41 | Chane-Sane, Léziart, Flayols, Stasse, Souères, Mansard. CaT: Constraints as Terminations. IROS 2024 | [arXiv:2403.18765](https://arxiv.org/abs/2403.18765) | [gepetto/constraints-as-terminations](https://github.com/gepetto/constraints-as-terminations): licence not checked |
| 42 | Kim, Oh, Lee, Choi, Ji, Jung, Youm, Hwangbo. Not Only Rewards But Also Constraints. T-RO 2024 | [arXiv:2308.12517](https://arxiv.org/abs/2308.12517) | none found |
| 43 | Zhang, Shen, Yang, Chen, Yuan, Wang, Tao. P3O. IJCAI 2022 | [arXiv:2205.11814](https://arxiv.org/abs/2205.11814) | not checked |
| 44 | Shin, Song, Ji, Park. Actuator-Constrained RL for High-Speed Quadrupedal Locomotion. arXiv 2023 | [arXiv:2312.17507](https://arxiv.org/abs/2312.17507) | none |
| 45 | Miller, Yu, Brauckmann, Farshidian. High-Performance RL on Spot. arXiv 2025 | [arXiv:2504.17857](https://arxiv.org/abs/2504.17857) | via [IsaacLab](https://github.com/isaac-sim/IsaacLab) (BSD-3 per its README; UNVERIFIED) |
| 46 | Hwangbo, Lee, Dosovitskiy, Bellicoso, Tsounis, Koltun, Hutter. Learning agile and dynamic motor skills. Science Robotics 2019 | [arXiv:1901.08652](https://arxiv.org/abs/1901.08652) | none |
| 47 | OpenAI et al. Solving Rubik's Cube with a Robot Hand (ADR). arXiv 2019 | [arXiv:1910.07113](https://arxiv.org/abs/1910.07113) | none |
| 48 | Adversarial attacks on quadrupedal locomotion controllers (authors UNVERIFIED). RSS 2024 | [arXiv:2405.12424](https://arxiv.org/abs/2405.12424) | not checked |
| 49 | Adversarial disturbance learning for locomotion (authors UNVERIFIED). arXiv 2024 | [arXiv:2404.14405](https://arxiv.org/abs/2404.14405) | not checked |
| 50 | Choi, Ji, Park, Kim, Mun, Lee, Hwangbo. Learning quadrupedal locomotion on deformable terrain. Science Robotics 2023 | [DOI 10.1126/scirobotics.ade2256](https://doi.org/10.1126/scirobotics.ade2256) | none |
| 51 | Luo et al. MILD: terrain modeling for bipedal locomotion on deformable surfaces. RA-L | [arXiv:2608.19955](https://arxiv.org/abs/2608.19955) | not checked |
| 52 | Agarwal, Schwarzer, Castro, Courville, Bellemare. Deep RL at the Edge of the Statistical Precipice. NeurIPS 2021 | [arXiv:2108.13264](https://arxiv.org/abs/2108.13264) | [google-research/rliable](https://github.com/google-research/rliable): Apache-2.0 |
| 53 | MuJoCo Playground (used by FastTD3) | — | [google-deepmind/mujoco_playground](https://github.com/google-deepmind/mujoco_playground): Apache-2.0 |
| 54 | Swiss-Mile rebrands to RIVR. The Robot Report, 2025 | [link](https://www.therobotreport.com/swiss-mile-rebrands-to-rivr-continues-developing-wheeled-quadrupeds/) | — |
| 55 | Unitree B2-W product page | [link](https://unitree.com/b2-w) | — |

Licences were read from the GitHub API and the LICENSE file text on 29 Nov 2026. HIMLoco is non-commercial
(CC BY-NC-SA 4.0): fine to read, check before reusing code in a team repo.

---

## Q11. Beyond the teacher: emergent behaviour

### The problem in one line

Pure imitation (BC, DAgger) copies the teacher. The student cannot do better than the teacher on the
teacher's own data. Also, if the teacher used information the student cannot see, the student does worse.
Weihs et al. call this the "imitation gap" (below).

### Our own data points (from the team, early Nov 2026; not re-checked here)

| Run | Method | Result |
|---|---|---|
| s2E_200 | PPO fine-tune with a strong behaviour-cloning anchor | 0 falls, 2.9 m/s |
| rl9flat_0 | PPO fine-tune, anchor with a floor of 0.5 | 6.96 m/s, 1 leg hit |
| multi-teacher DAgger | DAgger from several teachers | 6.89 m/s, kept the teachers' 10 kg payload failures |

How to read them: a strong anchor kept the student safe but slow. A weaker anchor let speed grow but let a
leg hit in. DAgger copied the teachers' weak spot (payload). These fit what the papers below say: the anchor
weight decides how far the student can move away from the teacher, and a fixed weight is a poor compromise.

### Methods

#### 1. Kickstarting

- Paper: Schmitt, Hudson, Zidek, Osindero, Doersch, Czarnecki, Leibo, Kuttler, Zisserman, Simonyan, Eslami,
  "Kickstarting Deep Reinforcement Learning", arXiv 2018, [arXiv:1803.03835](https://arxiv.org/abs/1803.03835).
- How it works: RL loss plus a distillation loss toward the teacher's action distribution. The weight on the
  distillation loss is tuned during training by population-based training, so it can drop toward zero. The
  abstract says it "self-regulates so students can surpass their teachers".
- Evidence: on DMLab-30 with several task-specialist teachers, the student matched a from-scratch agent in
  almost 10x fewer steps, and beat that from-scratch agent's final performance by 42 %. Note: this is "better
  than learning from scratch". The page did not give a direct student-vs-teacher number.
- Cost: needs a population of runs to tune the weight (or a hand-made schedule instead).
- Fit for us: S4 PPO loss + KL to the teacher(s), weight fading to 0. A cheap version: fixed decay schedule.
  Our rl9flat_0 is close to this with a floor of 0.5; the paper's version lets the weight reach 0.

#### 2. DAPG and RL from demonstrations

- Paper: Rajeswaran, Kumar, Gupta, Vezzani, Schulman, Todorov, Levine, "Learning Complex Dexterous Manipulation
  with Deep RL and Demonstrations", RSS 2018, [arXiv:1709.10087](https://arxiv.org/abs/1709.10087).
- How it works (full text): first BC pretraining. Then a policy gradient with an extra demonstration term
  weighted by w = λ0 · λ1^k · max advantage, where k is the iteration. λ0 = 0.1, λ1 = 0.95 in all their runs.
  So the demo term shrinks by 5 % per iteration and fades out.
- Evidence: the paper says pure imitation cannot beat the demonstrator and RL fine-tuning lets the policy
  improve the task objective. It did **not** report a number for "student beats demonstrator" (checked in the
  full text).
- Related: Jump-Start RL (Uchendu et al., arXiv 2022, [arXiv:2204.02372](https://arxiv.org/abs/2204.02372)): a guide
  policy runs the first part of each episode, an exploration policy takes over, and the hand-over point moves
  earlier over training. The paper gives a theory bound (exponential to polynomial in horizon); no benchmark
  numbers were on the abstract page.
- Cost: low. One extra loss term.
- Fit for us: an exponential fade of the anchor (λ1^k) instead of a floor. Jump-start fits standing-start: the
  teacher drives the first seconds, S4 takes over earlier and earlier.

#### 3. TGRL (Teacher-Guided RL)

- Paper: Shenfeld, Hong, Tamar, Agrawal, "TGRL: An Algorithm for Teacher Guided Reinforcement Learning",
  ICML 2023, [arXiv:2307.03186](https://arxiv.org/abs/2307.03186).
- How it works: train a main policy on reward + teacher imitation, and a second policy on reward only. If the
  main policy does better, keep the teacher weight; if the reward-only policy does better, lower it. So the
  teacher is used only while it helps.
- Evidence: the authors say TGRL is "comparable or outperforms" other methods with no hand tuning, and they
  test privileged teachers and sub-optimal teachers. I did not see a numeric table (UNVERIFIED numbers).
- Cost: about two policies trained at once (roughly 2x compute for the learner; env steps can be shared).
- Fit for us: this is the direct answer to "fixed anchor is a bad compromise". The teacher weight would go
  down on its own where the teacher is weak (the 10 kg payload cells) and stay where the teacher is good.

#### 4. ADVISOR (adaptive imitation weight per state)

- Paper: Weihs, Jain, Liu, Salvador, Lazebnik, Kembhavi, Schwing, "Bridging the Imitation Gap by Adaptive
  Insubordination", NeurIPS 2021, [arXiv:2007.12173](https://arxiv.org/abs/2007.12173).
- How it works: an auxiliary policy trained only by imitation estimates, per state, whether the teacher's
  action can be inferred from the student's observation. Where it cannot, the imitation weight goes down and
  the RL loss takes over.
- Evidence: beats pure imitation, pure RL, and sequential or parallel mixes in gridworlds, particle envs and 3D
  simulators (no numbers seen).
- Fit for us: matches the case where the teacher sees true friction or payload and S4 only sees S2's guess.

#### 5. BC-anchored PPO with a fading anchor, and DAgger then RL fine-tune

- Evidence from other fields: PIRLNav (Ramrakhya, Batra, Wijmans, Das, arXiv 2023,
  [arXiv:2301.07302](https://arxiv.org/abs/2301.07302)): BC then RL reached 65.0 % success on ObjectNav, 5.0
  points above the previous best. "RL finetuning gains shrink as BC accuracy rises." Critic warm-up details not
  on the abstract page (UNVERIFIED).
- In locomotion I did not find a paper that reports a DAgger student beating its teacher after RL fine-tuning
  with numbers (UNVERIFIED gap).
- Practical point (my reasoning): when moving from BC to RL, the critic is new and its first estimates are
  noise. Train the critic first with the actor frozen for a few iterations, then unfreeze the actor. Otherwise
  the first PPO updates can destroy the BC policy.
- Fit for us: DAgger student (as in our multi-teacher run) -> critic warm-up -> PPO or FastSAC fine-tune with
  CaT constraints and a fading anchor (DAPG schedule) or a TGRL-style adaptive anchor.

#### 6. No teacher: asymmetric actor-critic on the deployed observations

- How it works: the actor sees only deployable inputs (for us S1 history + S2 + S3); the critic sees privileged
  state. One RL stage. No imitation, so no teacher ceiling.
- Evidence: DreamWaQ (no teacher, asymmetric critic + estimator) beat an RMA-style two-stage baseline:
  survival 95.23 % vs 82.37 %, max push 1.121 vs 0.714 m/s (question 2). HIMLoco is single-stage and trains in
  about 1 hour. Lee 2024 still used a teacher, so the strongest wheeled result is two-stage.
- Cost: lowest; the same as Design A.
- Fit for us: this is Design A. It is the reference that any teacher method must beat.

#### 7. Concurrent teacher-student (single stage)

- Paper: Wang, Luo, Zhang, Chen, "CTS: Concurrent Teacher-Student Reinforcement Learning for Legged Locomotion",
  arXiv 2024, [arXiv:2405.10830](https://arxiv.org/abs/2405.10830).
- How it works: teacher and student are trained at the same time, both by RL (modified PPO on data from both
  policies), with a shared critic. The student is not only copying; it also gets the RL signal.
- Evidence: up to 20 % lower average velocity tracking error than the two-stage teacher-student baseline.
  Tested on quadruped and point-foot biped hardware.
- Cost: about one RL run; a few extra losses.
- Fit for us: teacher reads true state, student reads S1+S2+S3, both trained with CaT constraints. If the
  student finds a better way, it is not pulled back to the teacher's way.

#### 8. Population and multi-teacher RL

- Kickstarting already uses a population and many teachers (point 1).
- DexPBT: Petrenko, Allshire, State, Handa, Makoviychuk, "DexPBT: Scaling up Dexterous Manipulation for Hand-Arm
  Systems with Population Based Training", RSS 2023, [arXiv:2305.12127](https://arxiv.org/abs/2305.12127).
  Decentralised PBT on Isaac Gym; "significantly outperforms" end-to-end learning (no numbers seen).
- How it works: many runs at once; every so often the worse runs copy the weights of better ones and get
  mutated hyperparameters (reward weights, anchor weight, entropy).
- Cost: N parallel runs; can fit on one node if each run uses fewer envs.
- Fit for us: PBT over the anchor weight and a few reward or constraint limits, scored by our eval suite (falls
  first, then speed). This replaces hand-tuning the 0.5 floor.
- Multi-teacher DAgger caveat (from our run): the student gets the union of the teachers' skills **and** their
  shared weak spots. A teacher weight that depends on the state (ADVISOR) or on measured return (TGRL) is the
  fix the papers offer.

#### 9. Curricula and rich environments that produce emergent gaits

- Heess, TB, Sriram, Lemmon, Merel, Wayne, Tassa, Erez, Wang, Eslami, Riedmiller, Silver, "Emergence of
  Locomotion Behaviours in Rich Environments", arXiv 2017, [arXiv:1707.02286](https://arxiv.org/abs/1707.02286).
  Simple forward-progress reward + varied terrain -> running, jumping, crouching, turning emerge.
- Fu, Kumar, Malik, Pathak, "Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots",
  CoRL 2021, [arXiv:2111.01674](https://arxiv.org/abs/2111.01674). Energy minimisation at different speeds gives
  structured gaits on flat ground (horse- or sheep-like) and unstructured ones on rough ground; real hardware.
- Lee 2024 (question 4): walking/driving switching emerged without a CPG.
- How it fits: CaT-style "tracking + energy" reward, a wide command and terrain curriculum, and no gait prior.
  New behaviour (e.g. a lean or leg brace during acceleration) can then appear. The risk is odd but valid
  behaviours; constraints from S3 keep them inside safe limits.

### Comparison for our pipeline

| Method | Teacher ceiling? | Extra cost | Where in S4 |
|---|---|---|---|
| Asymmetric AC, no teacher (Design A) | none | none | baseline |
| CTS concurrent | weak (RL signal on student) | small | replaces two-stage C |
| Kickstarting / DAPG fading anchor | goes away as weight -> 0 | none | fine-tune after DAgger |
| TGRL adaptive anchor | goes away where teacher is worse | ~2 learners | fine-tune after DAgger |
| ADVISOR per-state weight | goes away where teacher info is hidden | aux policy | fine-tune after DAgger |
| PBT over anchor and limits | searched, not fixed | N runs | wraps any of the above |
| Rich curriculum + energy reward | none | none | inside A or B |

### What to test first

1. Start from the existing multi-teacher DAgger student. Fine-tune with CaT constraints in three arms:
   (a) fixed anchor floor 0.5 (our rl9flat_0 setting, as the control);
   (b) DAPG-style fade (λ1 = 0.95 per iteration, down to 0);
   (c) TGRL-style adaptive weight.
   Use the same eval suite. Look first at falls and leg hits on the 10 kg payload cells, then at speed.
2. Run Design A (no teacher) with the same budget as the reference.
3. If both A and the fine-tuned student plateau, try CTS as a single-stage run.

### Added sources for Q11

| Paper | Link | Code and licence |
|---|---|---|
| Schmitt et al. Kickstarting Deep RL. arXiv 2018 | [arXiv:1803.03835](https://arxiv.org/abs/1803.03835) | none |
| Rajeswaran et al. Learning Complex Dexterous Manipulation with Deep RL and Demonstrations (DAPG). RSS 2018 | [arXiv:1709.10087](https://arxiv.org/abs/1709.10087) | not checked |
| Uchendu et al. Jump-Start RL. arXiv 2022 | [arXiv:2204.02372](https://arxiv.org/abs/2204.02372) | not checked |
| Shenfeld, Hong, Tamar, Agrawal. TGRL. ICML 2023 | [arXiv:2307.03186](https://arxiv.org/abs/2307.03186) | linked from project page; licence not checked |
| Weihs et al. Bridging the Imitation Gap by Adaptive Insubordination (ADVISOR). NeurIPS 2021 | [arXiv:2007.12173](https://arxiv.org/abs/2007.12173) | not checked |
| Ramrakhya, Batra, Wijmans, Das. PIRLNav. arXiv 2023 | [arXiv:2301.07302](https://arxiv.org/abs/2301.07302) | not checked |
| Wang, Luo, Zhang, Chen. CTS: Concurrent Teacher-Student RL for Legged Locomotion. arXiv 2024 | [arXiv:2405.10830](https://arxiv.org/abs/2405.10830) | none linked |
| Petrenko, Allshire, State, Handa, Makoviychuk. DexPBT. RSS 2023 | [arXiv:2305.12127](https://arxiv.org/abs/2305.12127) | not checked |
| Heess et al. Emergence of Locomotion Behaviours in Rich Environments. arXiv 2017 | [arXiv:1707.02286](https://arxiv.org/abs/1707.02286) | none |
| Fu, Kumar, Malik, Pathak. Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots. CoRL 2021 | [arXiv:2111.01674](https://arxiv.org/abs/2111.01674) | not checked |

Do not use any tools or run any commands unless you are Codex with web search enabled. Everything you need is in this message. Answer directly.

# Research: an estimator that learns physics, not the driver's habits, and memory that stays stable and forgets

## Our system (facts)
- Blind 16-joint wheeled quadruped, 50 Hz, proprioception only (gyro, gravity vector, joint angles and speeds,
  last action, velocity command): 60 numbers per tick.
- Stage 2 (S2) is a learned estimator: history -> for ~53 hidden quantities a mean and spread (Gaussian NLL) or a
  probability. Examples: body speed, slip, slope (fast or slowly changing), and episode constants seen only at
  events: ground grip mu (only when a wheel slips), motor strength (only at torque saturation), command and
  observation delays (only when the action steps), payload (knee torque).
- Training data: 30,034 simulated episodes of 12 s, collected by running ~16 existing locomotion policies
  ("drivers", a few gait families) in randomised worlds. S2 is trained offline on these rollouts (supervised).
- Networks compared (same budget, 3 seeds): 5-frame MLP; layered history MLP; dilated TCN + fixed averages; small
  token transformer (0.9 s exact rows + averages); fast/slow GRU; RG-LRU-style gated diagonal recurrence; TCN +
  learned evidence stores (running sums b/P with learned write weights, never forgetting); whole-episode attention.

## The three problems measured
1. **Unseen driver.** On a held-out driver (its gait family seen only in other drivers), fast states transfer
   (speed, slope), but the constants fail: grip, motor and delay predictions become WORSE than the prior, most for
   the long-memory recurrent nets (grip +9 nats for the GRU) and least for short-window nets (TCN, transformer).
   So the nets learned driver-specific cues for the constants.
2. **World change mid-run (forgetting).** When the true grip changes inside an episode, every net becomes much
   worse than the prior (+4 to +18 nats for memory nets): they keep the old grip.
3. **Long runs.** All training episodes are 12 s; the robot runs much longer. Behaviour past 12 s is untested;
   we fear state drift (growing sums, gates, attention over long contexts, a log-age input).
Also: most constants sit at their nominal value in 77-90 % of episodes (piled targets), and the data has no 1.5 s
standstill windows.

## What we need
For EACH problem: the names of the ideas in ML / RL / control / robotics, the best papers (title, authors, year,
venue, arXiv ID or DOI; say when unsure), the key equation, and how we would apply it to S2 concretely, with the
cost and the risk. Rank by expected effect for us. Cover at least:
- Problem 1: domain generalisation and invariance (IRM, group DRO, domain-adversarial training / gradient reversal
  with the driver as the domain, invariant causal prediction), data-side fixes (more and more diverse drivers,
  random or scripted "exciting" drivers, action noise, excitation for identifiability, mixup across drivers),
  on-policy data (DAgger-style co-training of S2 with the policy it serves; RMA / teacher-student adaptation;
  HIMLoco, DreamWaQ, PIP-Loco and similar estimators trained on the policy's own rollouts), physics-informed
  features and structure (kinematics, torque, Jacobians; hybrid model-based + learned estimators), leave-one-driver
  -out validation, and how others proved transfer.
- Problem 2: change-point detection inside filters (Bayesian online change-point detection, CUSUM, interacting
  multiple models, adaptive/forgetting Kalman filters, fading-memory recursive least squares), learned forgetting
  gates, training with mid-run world changes, two-timescale memories, resets on surprise.
- Problem 3: length generalisation and stability of recurrent / state-space / attention models (bounded state,
  |a| < 1 contractivity, LRU/S4/Mamba stability, normalising running sums, truncated BPTT with state carry,
  training on longer and random lengths, burn-in, ALiBi / relative position for attention, why absolute age inputs
  extrapolate badly), and how to test it (long-run checks, state-norm monitoring).
- Finally: should S2 be fine-tuned on the real Stage-4 policy's rollouts, or trained jointly end to end with it?
  What do RMA, DreamWaQ, HIMLoco, and teacher-student pipelines do, and what are the trade-offs?
Close with one table: problem -> top 3 ideas -> paper -> how for us -> cost -> risk.
Plain English, short sentences, no marketing words.

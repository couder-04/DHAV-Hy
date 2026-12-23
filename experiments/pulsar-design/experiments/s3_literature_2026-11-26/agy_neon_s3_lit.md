### 1. Names of the ideas (ranked by fit to S3)

Ranked from closest match to S3 (a fast module filtering command `c -> u` using belief `(mu, sigma)`) to broader or training-time ideas. Your teammate's forgotten term is most likely in the top 12.

1. **Reference Governor (RG) / Command Governor (CG)** — An add-on filter between a user reference `c` and a closed-loop controller `S4` that clamps `c -> u` so constraints stay satisfied; exact architectural match for S3.
2. **Explicit Reference Governor (ERG)** — A closed-form, QP-free version of a Reference Governor that scales command change by a dynamic safety margin; fits S3 inside TorchScript in microseconds.
3. **Safety Filter (or Learned / Predictive Safety Filter)** — A runtime layer that takes a nominal command `c` and returns the closest safe command `u`; the most common modern name in safe RL and control.
4. **Action Shielding (Pre-emptive / Post-posed Shield)** — Intercepts unsafe commands before `S4` (pre-emptive, i.e., S3) or overrides unsafe outputs after `S4` (post-posed, i.e., S5).
5. **Safety Critic (or Risk Critic / Failure-Value Function)** — A learned network `Q_risk(history, u)` estimating future fall probability; directly enables F-b (`u = max{v <= c : Q_risk <= eps}`).
6. **Chance-Constrained Control / Constraint Tightening (Back-off)** — Converts a probabilistic constraint `P(unsafe) <= alpha` under belief `(mu, sigma)` into a deterministic bound `mu - k * sigma`; exact math behind F-a.
7. **Friction-Aware / Traction-Aware Speed Limiting (Friction Circle / Kamm's Circle)** — Caps combined acceleration, braking, and turn rate using estimated tire-ground friction `mu_eff * g`; exact physical basis for F-a on wheels.
8. **Command Conditioning / Command Shaping / Velocity Governor / Slew-Rate Limiter** — Robotics engineering names for bounding command magnitude, acceleration, braking, and yaw rate before the locomotion policy.
9. **Control Barrier Function (CBF) / Robust or Stochastic CBF** — Enforces forward invariance of a safe set `{h(x) >= 0}` via `h_dot + alpha(h) >= 0`; reduces to a closed-form command clamp for 1D/2D speed commands.
10. **Runtime Assurance (RTA) / Simplex Architecture** — Monitors an untrusted or high-speed controller and switches or clips to a safe fallback when leaving the recoverable region.
11. **Conformal Prediction (CP) / Conformal Safety Calibration** — Uses held-out rollouts to calibrate `k` in `mu - k * sigma` or `eps` in `p_fall <= eps` with finite-sample guarantees and no Gaussian assumption.
12. **Recovery Policy / Learned Recovery Zones** — Pairs a fast policy with a separate braking/stabilizing policy triggered when a learned risk predictor crosses a threshold.
13. **Feasible Command Set / Safe Command Envelope / Safety Envelope** — Computes the set of commands `u` the robot can track without slipping or tipping, then projects `c` onto that set.
14. **Risk-Aware / CVaR-Constrained Control (Distributionally Robust Control)** — Bounds tail risk (worst `alpha`-fraction of outcomes, e.g., sudden ice) rather than average risk when setting `v_safe`.
15. **Safety Layer / Action Projection** — Projects a nominal command or action onto learned linearized safety constraints in closed form at every step.
16. **Hamilton-Jacobi (HJ) Reachability / Backward Reachable Tube (BRT)** — Computes the exact set of states from which failure is unavoidable under worst-case disturbances; triggers a safe command on the boundary.
17. **Viability Kernel / Maximal Output Admissible Set (MOAS) / Capturability** — The set of states from which a robot can still avoid falling forever (viability) or come to a full stop (capturability); defines the true physical speed limit.
18. **Confidence-Gated / Uncertainty-Aware Speed Control (Epistemic Gating / OOD Gating)** — Lowers speed automatically whenever estimator spread `sigma` or ensemble disagreement is high.
19. **Model Predictive Shielding (MPS) / Backup CBF** — Allows command `u` only if a short rollout of a known backup maneuver (like emergency braking) remains safe.
20. **Constrained RL (CMDP) / Primal-Dual (Lagrangian) RL** — Enforces expected failure cost `<= d` during training; maps to F-c (and can produce a cost critic for F-b).
21. **Feasibility-Aware Command Curriculum / Command-Space Shaping** — Shapes training commands so the RL policy only practices achievable speeds and learns self-limiting behavior; maps to F-c.
22. **Dual Control / Active Exploration (Belief-Space Control)** — Accounts for how actions shrink `sigma`; e.g., starts cautiously until wheel slip/torque reveals ground grip, then accelerates.

---

### 2. Papers (22 papers, grouped by term)

*Honesty note on citations: Since no tools/web search are used, any arXiv ID, DOI, or bibliographic detail I am not 100% certain of is marked **(verify exact ID/details)** rather than guessed.*

#### A. Reference Governor & Explicit Reference Governor

1. **Reference and command governors for systems with constraints: A survey on theory and applications**
   - **Authors / Year / Venue:** E. Garone, S. Di Cairano, I. Kolmanovsky, 2017, *Automatica* (Vol. 75, pp. 306–328).
   - **ID:** DOI `10.1016/j.automatica.2016.08.013` (verify exact DOI). *(Foundational RG papers: Gilbert, Kolmanovsky & Tan, 1995/2002.)*
   - **Key idea:** Surveys add-on governors that sit between a reference command `r(k)` and a closed-loop controller. The governor computes the largest step toward `r(k)` that keeps the state inside the maximal output admissible set `O_inf`.
   - **Key equation:** `v(k) = v(k-1) + kappa * (r(k) - v(k-1))`, maximizing `kappa in [0, 1]` s.t. `(x(k), v(k)) in O_inf`.
   - **Mapping to S3:** **F-a** (or **F-b** if `O_inf` is learned). Copy the recursive command update `u_t = u_{t-1} + kappa * (c_t - u_{t-1})` so S3 limits both speed and acceleration smoothly.

2. **The Explicit Reference Governor: A General Framework for the Closed-Form Control of Constrained Nonlinear Systems**
   - **Authors / Year / Venue:** M. M. Nicotra, E. Garone, 2018, *IEEE Control Systems Magazine* (Vol. 38, No. 4, pp. 89–107).
   - **ID:** DOI unverified from memory.
   - **Key idea:** Removes online optimization from the Reference Governor by moving the applied command toward the user command at a rate proportional to a closed-form Dynamic Safety Margin (DSM). Zero solver overhead.
   - **Key equation:** `v_dot = k_g * Delta(x, v) * rho(v, r)`, where `Delta(x, v) >= 0` is the safety margin to constraints and `rho` points from `v` toward `r`.
   - **Mapping to S3:** **F-a**. Copy the closed-form DSM update: when grip margin or torque margin shrinks (`Delta -> 0`), command changes automatically freeze or pull back to zero.

#### B. Safety Filters, CBFs & Runtime Assurance

3. **Control Barrier Functions: Theory and Applications**
   - **Authors / Year / Venue:** A. D. Ames, S. Coogan, M. Egerstedt, G. Notomista, K. Sreenath, P. Tabuada, 2019, *European Control Conference (ECC)*.
   - **ID:** `arXiv:1903.11199`.
   - **Key idea:** Foundational tutorial on CBFs. Enforces that a scalar safety function `h(x) >= 0` never crosses zero by solving a small quadratic program (QP) that minimally alters a nominal control input.
   - **Key equation:** `u* = argmin ||u - u_nom||^2` s.t. `L_f h(x) + L_g h(x) u >= -alpha(h(x))`.
   - **Mapping to S3:** **F-a / F-b**. Copy the barrier condition on reduced-order speed/braking constraints; for 1–2 scalar command constraints, the QP has an exact closed-form solution.

4. **Data-Driven Safety Filters: Hamilton-Jacobi Reachability, Control Barrier Functions, and Predictive Methods for Uncertain Systems**
   - **Authors / Year / Venue:** K. P. Wabersich, A. J. Taylor, J. J. Choi, K. Sreenath, C. J. Tomlin, A. D. Ames, M. N. Zeilinger, 2023, *IEEE Control Systems Magazine* (Vol. 43, No. 5).
   - **ID:** arXiv/DOI unverified from memory.
   - **Key idea:** Unifies CBFs, HJ reachability, and predictive safety filters under one architecture that certifies learned policies under model uncertainty. Explains how estimation uncertainty tightens the filter boundary.
   - **Key equation:** `u_safe = argmin_{u in U_safe(x, belief)} ||u - u_nom||^2`.
   - **Mapping to S3:** **F-a / F-b**. Use as the overall design guide for combining an uncertainty-tightened analytic filter (F-a) with a learned value/risk boundary (F-b).

5. **Multi-Layered Safety for Legged Robots via Control Barrier Functions and Model Predictive Control**
   - **Authors / Year / Venue:** R. Grandia, A. J. Taylor, A. D. Ames, M. Hutter, 2021, *IEEE ICRA*.
   - **ID:** `arXiv:2011.00032` (verify exact ID).
   - **Key idea:** Places a fast reduced-order CBF safety layer above a whole-body legged locomotion controller on a quadruped. Decouples safety filtering from low-level joint control so it runs in real time.
   - **Key equation:** Discrete-time CBF: `h(x_{k+1}) - h(x_k) >= -gamma * h(x_k)`, `gamma in (0, 1]`.
   - **Mapping to S3:** **F-a**. Copy the two-layer split: S3 uses a simple reduced-order body model (mass, grip, slope, delay), leaving 16-joint balance to S4.

6. **Using Simplicity to Control Complexity (The Simplex Architecture)**
   - **Authors / Year / Venue:** L. Sha, 2001, *IEEE Software* (Vol. 18, No. 4, pp. 20–28).
   - **ID:** DOI unverified from memory.
   - **Key idea:** Foundational Runtime Assurance paper. Pairs an unverified high-performance controller with a simple, verified safety monitor and fallback controller, switching whenever the state nears the boundary of the recoverable set.
   - **Key equation:** `u = u_perf` if `f(x, u_perf) in S_recoverable`, else `u = u_fallback`.
   - **Mapping to S3:** **F-a / F-b**. Copy the conservative monitor + safe fallback logic (e.g., force `u = 0` or controlled braking if S2's uncertainty or fall risk spikes).

#### C. Shielding & Action Projection

7. **Safe Reinforcement Learning via Shielding**
   - **Authors / Year / Venue:** M. Alshiekh, R. Bloem, R. Ehlers, B. Könighofer, S. Niekum, U. Topcu, 2018, *AAAI*.
   - **ID:** `arXiv:1708.08611`.
   - **Key idea:** Foundational shielding paper. Synthesizes a formal shield that either restricts the allowed action set before the policy acts (pre-emptive) or replaces unsafe actions after the policy acts (post-posed).
   - **Key equation:** `a_exec = Shield(s, a_policy) in A_safe(s)`.
   - **Mapping to S3:** **F-a**. Directly clarifies the split between S3 (pre-emptive command shield before S4) and S5 (post-posed output guard after S4).

8. **Safe Exploration in Continuous Action Spaces**
   - **Authors / Year / Venue:** G. Dalal, K. Dvijotham, M. Vecerik, T. Hester, C. Paduraru, Y. Tassa, 2018, *arXiv preprint*.
   - **ID:** `arXiv:1801.08757`.
   - **Key idea:** Learns a state-conditioned linear model of next-step constraint values and projects the policy's continuous action onto the safe half-space in closed form.
   - **Key equation:** `a* = a_0 - lambda* w(s)`, with `lambda* = max(0, (c(s) + w(s)^T a_0 - C) / ||w(s)||^2)` (single active constraint).
   - **Mapping to S3:** **F-b**. Copy the closed-form projection if S3 predicts constraint sensitivity with respect to candidate command `u`.

#### D. Safety Critics, Recovery RL & Learned Fall Filters

9. **Recovery RL: Safe Reinforcement Learning with Learned Recovery Zones**
   - **Authors / Year / Venue:** B. Thananjeyan, A. Balakrishna, S. Nair, M. Luo, K. Srinivasan, M. Hwang, J. E. Gonzalez, J. Ibarz, C. Finn, K. Goldberg, 2021, *IEEE RA-L / ICRA*.
   - **ID:** `arXiv:2010.15920`.
   - **Key idea:** Trains a safety critic `Q_risk(s, a)` from offline/online rollouts to predict discounted probability of future constraint violations. Switches from the task policy to a recovery policy whenever `Q_risk > eps_risk`.
   - **Key equation:** `Q_risk(s, a) = c(s) + (1 - c(s)) * gamma_risk * E[Q_risk(s', a')]`; intervene if `Q_risk(s, a) > eps_risk`.
   - **Mapping to S3:** **F-b**. Direct blueprint for your learned fall-risk score `p_fall(history, u) <= eps`.

10. **Learning to be Safe: Deep RL with a Safety Critic (SQRL)**
    - **Authors / Year / Venue:** K. Srinivasan, B. Eysenbach, S. Ha, J. Tan, C. Finn, 2020, *arXiv preprint* (verify if later published in a workshop/conference).
    - **ID:** `arXiv:2004.07584`.
    - **Key idea:** Pre-trains a failure-probability critic `Q_safe(s, a)` in a base setting, then uses it as a rejection filter (`Q_safe <= eps`) during deployment and adaptation on new tasks.
    - **Key equation:** `Q_safe(s, a) = P(failure in episode | s, a)`; reject/project `a` if `Q_safe(s, a) > eps_safe`.
    - **Mapping to S3:** **F-b**. Copy the idea of filtering candidate commands `u` with a pre-trained failure critic that generalizes across ground conditions.

11. **Conservative Safety Critics for Exploration (CSC)**
    - **Authors / Year / Venue:** H. Bharadhwaj, A. Kumar, N. Rhinehart, S. Levine, F. Shkurti, A. Garg, 2021, *ICLR*.
    - **ID:** `arXiv:2010.14497`.
    - **Key idea:** Standard safety critics underestimate risk on out-of-distribution actions. CSC adds a conservative penalty (inspired by CQL) so `Q_C(s, a)` upper-bounds true failure probability on unseen actions.
    - **Key equation:** `min_Q alpha * (E_{a~pi}[Q(s, a)] - E_{a~D}[Q(s, a)]) + BellmanError(Q)` (upper-bounding variant pushes Q up on OOD actions).
    - **Mapping to S3:** **F-b**. Essential fix for F-b: train `p_fall(history, u)` conservatively so high-speed commands never look falsely safe on unseen surfaces.

12. **Agile But Safe: Learning Collision-Free High-Speed Legged Locomotion (ABS)**
    - **Authors / Year / Venue:** T. He, C. Zhang, W. Xiao, G. He, C. Liu, G. Shi, 2024, *RSS*.
    - **ID:** `arXiv:2401.17583` (verify exact ID).
    - **Key idea:** Pairs a high-speed agile quadruped RL policy with a learned recovery policy, gated by a learned Reach-Avoid (RA) value network that predicts whether the agile policy can stay safe.
    - **Key equation:** Trigger recovery when learned RA value `V_RA(s, cmd)` crosses the safety threshold (indicating imminent failure if agile tracking continues).
    - **Mapping to S3:** **F-b**. Directly proves a small neural failure-value filter works at real-time rates on a fast quadruped. Copy the dual agile + braking/recovery structure.

#### E. HJ Reachability & Viability / Capturability

13. **Hamilton-Jacobi Reachability: A Brief Overview and Recent Advances**
    - **Authors / Year / Venue:** S. Bansal, M. Chen, S. Herbert, C. J. Tomlin, 2017, *IEEE CDC*.
    - **ID:** `arXiv:1709.07523`.
    - **Key idea:** Foundational overview of HJ reachability. Computes the Backward Reachable Tube (BRT) of states that inevitably fail under worst-case disturbances, giving a least-restrictive safety filter.
    - **Key equation:** `D_t V(x, t) + min(0, H(x, nabla V(x, t))) = 0`, where `H = max_u min_d nabla V^T f(x, u, d)`.
    - **Mapping to S3:** **F-a / F-b**. Use as a reduced-order design model (2D/3D velocity + yaw-rate + friction + delay) to find exact safe braking envelopes.

14. **DeepReach: A Deep Learning Approach to High-Dimensional Reachability**
    - **Authors / Year / Venue:** S. Bansal, C. J. Tomlin, 2021, *IEEE ICRA*.
    - **ID:** `arXiv:2011.02082`.
    - **Key idea:** Solves the HJ PDE in higher dimensions by training a compact sinusoidal neural network on the PDE residual instead of a grid. Inference is a single forward pass.
    - **Key equation:** Loss `L = |D_t V_theta + H(x, nabla_x V_theta)|` with boundary condition `V_theta(x, T) = l(x)`.
    - **Mapping to S3:** **F-b**. Can distill a continuous-time worst-case safety envelope (over velocity, slope, friction, delay) into a tiny TorchScript MLP.

15. **Capturability-based analysis and control of legged locomotion, Part 1: Theory and application to three simple gait models**
    - **Authors / Year / Venue:** T. Koolen, T. de Boer, J. Rebula, A. Goswami, J. Pratt, 2012, *IJRR* (Vol. 31, No. 9, pp. 1094–1113).
    - **ID:** DOI unverified from memory. *(Foundational viability book: J.-P. Aubin, 1991, Viability Theory.)*
    - **Key idea:** Defines the N-step capture region—a computable subset of the viability kernel—giving the states from which a legged robot can come to a stop without falling.
    - **Key equation:** Instantaneous Capture Point `xi = x_com + x_dot_com / omega_0`, `omega_0 = sqrt(g / z_com)`.
    - **Mapping to S3:** **F-a**. Copy the stopping-margin logic: cap speed so stopping distance under worst-case grip and actuator delay stays within the robot's controllable envelope.

#### F. Uncertainty-Aware Limits, Friction Control & Conformal Prediction

16. **Chance-Constrained Optimal Path Planning With Obstacles**
    - **Authors / Year / Venue:** L. Blackmore, M. Ono, B. C. Williams, 2011, *IEEE Transactions on Robotics* (Vol. 27, No. 6, pp. 1080–1094).
    - **ID:** DOI unverified from memory.
    - **Key idea:** Foundational robotics paper turning probabilistic safety constraints under Gaussian uncertainty into deterministic tightened inequalities via the inverse normal CDF.
    - **Key equation:** `P(a^T x <= b) >= 1 - delta  <=>  a^T mu + Phi^{-1}(1 - delta) * sqrt(a^T Sigma a) <= b`.
    - **Mapping to S3:** **F-a**. Gives the exact formula for choosing `k = Phi^{-1}(1 - delta)` in `mu - k * sigma` (or Cantelli's bound if non-Gaussian).

17. **Cautious Model Predictive Control Using Gaussian Process Regression**
    - **Authors / Year / Venue:** L. Hewing, J. Kabzan, M. N. Zeilinger, 2020, *IEEE Transactions on Control Systems Technology* (Vol. 28, No. 6, pp. 2736–2743).
    - **ID:** `arXiv:1705.10702` (verify exact ID).
    - **Key idea:** Propagates learned model/friction uncertainty `(mu, Sigma)` forward and tightens track and friction constraints by a variance-dependent margin. Automatically slows a fast vehicle down where uncertainty is high.
    - **Key equation:** `h(mu_x) + c(alpha) * sqrt(nabla h^T Sigma_x nabla h) <= 0`.
    - **Mapping to S3:** **F-a**. Copy the exact coupling: higher `sigma` from S2 directly tightens the speed and lateral-acceleration envelope.

18. **How Should a Robot Assess Risk? Towards an Axiomatic Theory of Risk in Robotics**
    - **Authors / Year / Venue:** A. Majumdar, M. Pavone, 2020, *IJRR* (Vol. 39, No. 10–11).
    - **ID:** `arXiv:1710.11040`.
    - **Key idea:** Shows why expected-value and simple mean-variance rules miss catastrophic tail events in robotics, and establishes Conditional Value-at-Risk (CVaR) as a coherent tail-risk measure.
    - **Key equation:** `CVaR_alpha(Z) = inf_tau { tau + (1 / (1 - alpha)) * E[max(0, Z - tau)] }`.
    - **Mapping to S3:** **F-a / F-b**. Use CVaR instead of mean when turning S2's belief distribution (or an ensemble of fall predictors) into a speed limit.

19. **Dynamic Locomotion on Slippery Ground**
    - **Authors / Year / Venue:** F. Jenelten, J. Hwangbo, F. Tresoldi, C. D. Bellicoso, M. Hutter, 2019, *IEEE RA-L* (Vol. 4, No. 4, pp. 4170–4176).
    - **ID:** DOI unverified from memory.
    - **Key idea:** Detects foot slip purely from proprioception (IMU + joint encoders) on a quadruped and immediately tightens friction-cone limits so the robot stays upright on very low friction (`mu ~ 0.05–0.1`).
    - **Key equation:** Friction cone `sqrt(f_x^2 + f_y^2) <= mu_hat * f_z`, dropping `mu_hat` rapidly when slip probability rises.
    - **Mapping to S3:** **F-a**. Crucial for your blind `mu = 0.04` target: drop effective grip limit fast on detected slip, and let it recover slowly.

20. **Safe Planning in Dynamic Environments Using Conformal Prediction**
    - **Authors / Year / Venue:** L. Lindemann, M. Cleaveland, G. Sheng, G. J. Pappas, 2023, *IEEE RA-L* (Vol. 8, No. 8).
    - **ID:** arXiv/DOI unverified from memory.
    - **Key idea:** Uses split conformal prediction on held-out rollouts to calibrate a finite-sample error quantile `q` on normalized prediction residuals, providing distribution-free safety bounds.
    - **Key equation:** `R_i = |y_i - mu_i| / sigma_i`; `q = Quantile_{ceil((n+1)(1-alpha))/n}({R_i})`; guaranteed bound `mu_safe = mu - q * sigma`.
    - **Mapping to S3:** **F-a & F-b**. Use offline to calibrate `k` in `mu - k * sigma` and `eps` in `p_fall <= eps` without assuming S2's errors are Gaussian.

#### G. Constrained RL, Command Curricula & Wheeled-Legged RL (F-c)

21. **Constrained Policy Optimization (CPO)**
    - **Authors / Year / Venue:** J. Achiam, D. Held, A. Tamar, P. Abbeel, 2017, *ICML*.
    - **ID:** `arXiv:1705.10528`.
    - **Key idea:** Foundational deep safe-RL algorithm for Constrained MDPs (CMDPs). Updates a policy inside a trust region while enforcing expected discounted safety cost `<= d`.
    - **Key equation:** `max_pi J_R(pi)` s.t. `J_C(pi) <= d` and `D_KL(pi || pi_k) <= delta`.
    - **Mapping to S3:** **F-c** (and **F-b** via the learned cost critic `Q_C`). Note that CMDP bounds *expected* cost, not strict zero-fall per episode, so F-c alone is risky under a one-fall = fail rule.

22. **Rapid Locomotion via Reinforcement Learning**
    - **Authors / Year / Venue:** G. B. Margolis, G. Yang, K. Paigwar, T. Chen, P. Agrawal, 2022 (*RSS*) / 2024 (*IJRR*).
    - **ID:** `arXiv:2205.02824`.
    - **Key idea:** Uses a grid-adaptive velocity command curriculum to train a blind proprioceptive quadruped to run fast, expanding `(v_x, omega_z)` commands only after lower speeds succeed safely.
    - **Key equation:** Expand command grid around cell `c` iff episodic tracking reward `R(c) >= R_thresh` without early termination.
    - **Mapping to S3:** **F-c**. Great for teaching S4 to run at 6–9 m/s, and pairs well with F-a/F-b so S4 also sees S3-filtered commands during training.

*(Bonus hardware-specific reference: **Lee, Bjelonic, Reske, Wellhausen, Miki, Hutter, 2024, Science Robotics**, "Learning robust autonomous navigation and locomotion for wheeled-legged robots" — DOI unverified from memory. Closest platform match: 16-DOF wheeled quadruped using RL with velocity-command tracking and terrain-aware conditioning, primarily F-c + command conditioning.)*

---

### 3. Uncertainty-aware limits (setting speed/action caps from `(mu, sigma)`)

How the literature turns an estimator's mean `mu` and spread `sigma` into hard command limits:

- **Step 1 — Conservative parameter bounds (Chance Constraint / Conformal):**
  - Replace each hidden quantity with a worst-case quantile:
    - Friction: `mu_eff = max(mu_floor, mu_hat - k_mu * sigma_mu)`
    - Slope (downhill is worst for braking): `theta_eff = |theta_hat| + k_theta * sigma_theta`
    - Payload: `m_eff = m_robot + m_hat + k_m * sigma_m`
    - Motor strength scale: `s_eff = max(s_min, s_hat - k_s * sigma_s)`
    - Actuator delay: `tau_eff = tau_hat + k_tau * sigma_tau`
  - How to pick `k`:
    - Gaussian assumption (Blackmore 2011): `k = Phi^{-1}(1 - alpha)` (`2.33` for 1%, `3.09` for 0.1%).
    - Heavy-tailed / non-Gaussian (one-sided Cantelli inequality): `k = sqrt((1 - alpha) / alpha)` (`4.36` for 5%).
    - Best in practice: **Split Conformal Prediction** (Lindemann 2023) on held-out randomized episodes to pick `k` directly from empirical residuals `|y - mu| / sigma`.

- **Step 2 — Physics caps from conservative parameters (F-a):**
  - **Grip & slope braking limit:** On a slope `theta_eff`, net deceleration capacity is `a_grip = g * (mu_eff * cos(theta_eff) - sin(theta_eff))`. On `mu = 0.04` and a 3 deg downhill slope, `sin(theta) > mu_eff`, so net braking is zero or negative—S3 must cap speed aggressively whenever `mu_eff` is low or uncertain.
  - **Friction circle (Kamm's circle):** Limit combined longitudinal acceleration `a_x` and lateral centripetal acceleration `v * omega_z` inside `eta * a_grip` (safety factor `eta ~ 0.7–0.85`):
    - `|a_x| <= eta * a_grip`
    - `|omega_z| <= sqrt(max(0, (eta * a_grip)^2 - a_x^2)) / max(|v|, v_eps)`
    - Cap sideways speed `|v_y|` sharply as `|v_x|` rises (driven wheels resist lateral slip; sliding sideways into high grip causes rollovers).
  - **Torque & back-EMF margin:** With wheel radius `r_w = 0.086 m`, 6–9 m/s is `70–105 rad/s` wheel speed. Available wheel torque drops with motor speed (back-EMF) and scales with `s_eff`. Cap longitudinal acceleration by `a_motor = (4 * s_eff * tau_max(v / r_w) / r_w) / m_eff - g * sin(theta_eff)`.
  - **Delay-aware speed cap:** During delay `tau_eff` (up to 60 ms), the robot travels `v * tau_eff` (0.54 m at 9 m/s) before any reaction takes effect, and closed-loop phase margin shrinks. Tighten acceleration/turn-rate caps and peak `v_safe` as `tau_eff` grows.

- **Step 3 — Epistemic uncertainty gating (slow down until you know the ground):**
  - Classic papers coupling learned uncertainty directly to speed: **Kahn et al. (2017)**, *"Uncertainty-Aware Reinforcement Learning for Collision Avoidance"* (`arXiv:1702.01182`, ensemble variance directly caps robot velocity); **Lütjens, Everett, How (2019)**, *ICRA*, *"Safe Reinforcement Learning with Model Uncertainty Estimates"* (MC-dropout/ensemble uncertainty triggers conservative speeds); **Fan et al. (2021)**, *IEEE RA-L*, **STEP** (CVaR over traversability uncertainty sets speed limits).
  - Because your robot is blind, S2 starts every sudden terrain transition with high `sigma_mu`. Using `mu_hat - k * sigma_mu` automatically slows the robot down when `sigma_mu` spikes, then lets it speed back up once wheel torque/slip history shrinks `sigma_mu`.

---

### 4. Learned failure / fall prediction used as a safety layer (F-b)

How the literature builds and runs `u = max{v <= c : p_fall(history, v) <= eps}` safely:

- **Core pattern (Safety Critics / Reach-Avoid Filters):**
  - Instead of predicting fall risk only from current state `p_fall(history)`, condition the network on the **candidate command** `u`: `p_fall(z_hist, u)` (like `Q_risk(s, a)` in Recovery RL / SQRL / CSC, or `V_RA` in ABS).
  - Train targets: binary indicator of fall OR self-collision within 0.5 s and 1.0 s (or discounted hazard `gamma^t_fall`), supervised on rollouts that include both normal and intentionally aggressive/unsafe commands.

- **Running the `argmax` in < 2 ms on Raspberry Pi 4 (TorchScript):**
  - Compute the history embedding `z_hist` once (already produced by S1/S2).
  - Evaluate a small 2-layer MLP `p_fall(z_hist, u_i)` on a batch of `K = 8–16` candidate commands along the ray `u_i = alpha_i * c` (plus a braking candidate `u = 0`) in **one batched matrix multiply**.
  - On a Raspberry Pi 4 CPU in TorchScript, a `(16, d_in) -> 64 -> 64 -> 1` MLP takes roughly `0.1–0.4 ms`.
  - Pick the largest `alpha_i` whose predicted risk is `<= eps` (for both 0.5 s and 1.0 s heads). If even `u = 0` exceeds `eps`, output the lowest-risk command (emergency brake/stabilize).

- **Three known failure modes in the literature—and their fixes:**
  1. **OOD overconfidence (most dangerous):** A plain neural predictor underestimates `p_fall` for speeds/grounds rarely seen in training. *Fix:* Train a small ensemble (3–5 tiny heads) and use upper bound `p_mean + k * p_std`, or add conservative training (Bharadhwaj et al., 2021, CSC) + counterfactual aggressive rollouts.
  2. **Non-monotonicity:** An unconstrained MLP can predict lower risk at 8 m/s than at 5 m/s. *Fix:* Enforce monotonicity in `|u|` (e.g., non-negative weights on speed/accel features) or take the cumulative max `max_{j <= i} p_fall(u_j)` along the candidate grid before thresholding.
  3. **Uncalibrated probabilities:** Raw sigmoid outputs are inaccurate at `eps = 0.01` or `0.001`. *Fix:* Calibrate `eps` on a held-out validation suite using Split Conformal Prediction (Section 5).
  4. **Policy-filter mismatch:** If S4 was trained without S3, sudden command clamping can confuse S4. *Fix:* Include S3 (or randomized S3-like clamping) during S4's RL training (hybrid F-a/F-b + F-c).

---

### 5. How to prove safety with zero failures in finite tests

With a hard rule of "one fall or self-collision = fail," finite tests can never prove `p_fail = 0` with 100% certainty, but they can prove **probabilistic upper bounds** on `p_fail`. Four main tools exist in the literature:

1. **Rule of Three (Exact Clopper-Pearson Bound for Zero Failures)**
   - *Reference:* J. A. Hanley, A. Lippman-Hand (1983), *JAMA*, "If Nothing Goes Wrong, Is Everything All Right? Interpreting Zero Numerators."
   - *Math:* If you run `N` independent i.i.d. tests on a **frozen** policy and see **0 failures**, the one-sided `(1 - delta)` upper confidence bound on true failure rate `p` is:
     `p <= 1 - delta^(1/N)  approx  ln(1/delta) / N`.
   - At 95% confidence (`delta = 0.05`), `p <= 3 / N`:
     - `N = 30` with 0 fails -> `p <= 9.5%`.
     - `N = 300` with 0 fails -> `p <= 1.0%`.
     - `N = 3,000` with 0 fails -> `p <= 0.1%`.
   - *Catch:* Only valid if you do **not** tune S3 on those `N` tests, and only for the tested distribution.

2. **The Scenario Approach (When You Tune Parameters on Test Scenarios)**
   - *References:* G. C. Calafiore, M. C. Campi (2006), *IEEE TAC*, "The Scenario Approach to Robust Control Design"; M. C. Campi, S. Garatti (2008), *SIAM J. Optim.*; M. C. Campi, S. Garatti, F. A. Ramponi (2018), *IEEE TAC* (non-convex "wait-and-judge" theory).
   - *Math:* If you tune `d` safety parameters (e.g., `k_mu`, `k_theta`, `eps`, accel caps) so all `N` i.i.d. scenarios pass with 0 violations, the required `N` grows with `d`:
     `N >= (2 / eps) * (ln(1 / beta) + d)` (convex case; for non-convex policies, use the number of active "support" scenarios `s_N` in place of `d`, or freeze the parameters and re-test on a fresh holdout set with the Rule of Three).

3. **Split Conformal Calibration & PAC-Bayes Generalization Bounds**
   - *References:* V. Vovk, A. Gammerman, G. Shafer (2005), *Algorithmic Learning in a Random World*; A. Majumdar, A. Farid, A. Snyder (2021), *IJRR*, "PAC-Bayes Control: Learning Policies that Provably Generalize to Novel Environments" (`arXiv:1806.04225`, verify exact ID).
   - *Idea:* Freeze S1–S4. Use a fresh calibration set of `N_cal` episodes to pick **one** scalar threshold (`eps` or global safety scale `k`) so 0 failures occur on the calibration set; because only 1 scalar is calibrated on fresh i.i.d. data, the generalization bound is nearly as tight as the Rule of Three.

4. **Rare-Event Simulation & Adversarial Stress Testing (Finding the One Failure Fast)**
   - *References:* M. O'Kelly, A. Sinha, H. Namkoong, J. Duchi, R. Tedrake (2018), *NeurIPS*, "Scalable End-to-End Autonomous Vehicle Testing via Rare-event Simulation" (`arXiv:1811.00145`, verify exact ID); A. Corso, R. J. Moss, M. Koren, R. Lee, M. J. Kochenderfer (2021), *JAIR*, "A Survey of Algorithms for Black-Box Safety Validation of Cyber-Physical Systems" (`arXiv:2005.02979`, verify exact ID).
   - *Idea:* Random testing wastes runs on easy ground. Use **Importance Sampling (IS)** to oversample brutal corners (`mu = 0.04`, 20 kg payload, 60 ms delay, downhill, lateral push) and reweight by `p(x) / q(x)` to estimate `p_fail` 10–100x faster. Pair with **Adaptive Stress Testing (AST)** (an RL/search adversary choosing worst-case pushes and grip drops) to actively hunt for any single failure before claiming zero-fall compliance.
   - *Sim-to-real caveat:* Statistical bounds in simulation only hold under the sim distribution. For real hardware, combine a deterministic corner-case test matrix, sim-to-real margin inflation (conformal shift / DRO), and real-world Rule-of-Three trials.

---

### 6. Closing summary table

Runtime estimates assume a **Raspberry Pi 4 CPU inside TorchScript** at 50 Hz (budget `< 2 ms`).

| Term | Best 1–2 papers | Fits F-a / F-b / F-c | Cost at run time (RPi 4 CPU) |
| :--- | :--- | :--- | :--- |
| **Explicit Reference Governor (ERG)** | Nicotra & Garone (2018); Garone et al. (2017) | **F-a** | `< 0.05 ms` (closed-form) |
| **Chance-Constrained / Friction Circle** | Blackmore et al. (2011); Hewing et al. (2020); Jenelten et al. (2019) | **F-a** | `< 0.05 ms` (closed-form formulas) |
| **Safety Filter / Reduced-Order CBF** | Ames et al. (2019); Grandia et al. (2021); Wabersich et al. (2023) | **F-a / F-b** | `< 0.1 ms` (1–2D closed-form) to `0.5 ms` (tiny QP) |
| **Action Shielding / Safety Layer** | Alshiekh et al. (2018); Dalal et al. (2018) | **F-a / F-b** | `< 0.1 ms` (closed-form projection) |
| **Safety Critic / Recovery RL** | Thananjeyan et al. (2021); Bharadhwaj et al. (2021); He et al. (2024, ABS) | **F-b** | `~0.1–0.5 ms` (1 batched forward pass of small MLP) |
| **HJ Reachability / DeepReach** | Bansal et al. (2017); Bansal & Tomlin (2021) | **F-a** (table) / **F-b** (MLP) | `~0.1–0.4 ms` (small neural net or LUT) |
| **Viability / Capturability** | Koolen et al. (2012) | **F-a** | `< 0.05 ms` (analytic stopping bound) |
| **Conformal Prediction Calibration** | Lindemann et al. (2023) | Calibrates **F-a & F-b** | `0 ms` extra (sets offline scalar `k` or `eps`) |
| **Constrained RL / Command Curriculum** | Achiam et al. (2017); Margolis et al. (2022/2024) | **F-c** | `0 ms` at runtime (training-time only) |

**Practical takeaway for S3:** The strongest low-latency design for a blind 6–9 m/s wheeled quadruped is a **hybrid**: use **F-a** (uncertainty-tightened friction circle + slope + torque/delay ERG clamp, calibrated via Conformal Prediction) as a guaranteed hard envelope, intersect it with **F-b** (a small conservative batched `p_fall(z_hist, u)` head for complex multi-factor interactions like steps + pushes + delay), and keep S3 active during RL training (**F-c**) so S4 tracks S3's filtered commands cleanly. Total runtime stays under `~0.5 ms` in TorchScript on a Raspberry Pi 4.

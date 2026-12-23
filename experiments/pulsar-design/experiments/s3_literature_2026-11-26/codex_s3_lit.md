**Stage 3 is a reference governor.** It sits ahead of an existing controller and changes the requested reference only as much as needed to keep the predicted closed-loop behavior within limits. **Command governor** is the search term to use when S3 jointly changes forward speed, sideways speed, yaw rate, and command slew. **Chance-constrained reference governor** is the closest name when S2’s uncertainty sets those limits. A learned fall predictor can supply the governor’s risk estimate. [Reference governor survey](https://merl.com/publications/docs/TR2016-102.pdf), [Kalabić et al.](https://doi.org/10.1016/j.automatica.2019.108500)

For this robot, I would use **F-a to bound the commands S3 can issue, F-b to tighten those bounds when predicted failure risk rises, and F-c to train S4 on the commands and transitions it will actually receive.** The first version can use a few coupled inequalities and a small batched risk network. A positive risk threshold and zero failures in testing are compatible. They give different kinds of evidence.

## 1. Names to search, ranked by fit

| Rank | Term | Meaning for S3 |
|---:|---|---|
| 1 | **Reference governor** | Modifies the reference to an existing closed-loop controller. S3 governs the speed requested from S4. |
| 2 | **Command governor**, **predictive reference management** | Chooses a feasible command vector or sequence. Use it when speed, yaw, sideways motion, and slew limits interact. |
| 3 | **Chance-constrained reference governor**, **stochastic reference governor** | Admits commands whose modeled probability of violating constraints is below a budget. This is the closest match to S2 uncertainty feeding S3. |
| 4 | **Robust reference governor**, **constraint tightening** | Reserves margin for a bounded set of disturbances and estimation errors. Use it for grip, slope, actuator lag, payload, and torque limits. |
| 5 | **Predictive safety filter**, **safety layer** | Checks a proposal against a short prediction and changes it if needed. Filtering commands is S3. Filtering joint actions is closer to S5. |
| 6 | **Safety envelope**, **safe operating envelope**, **velocity governor** | Names the permitted range of speed and maneuvering. Search these terms for speed–curvature and braking limits. |
| 7 | **Dynamic Window Approach**, **admissible velocities** | Searches velocities the robot can reach soon and brake from. Use its acceleration-limited command window and stopping test. |
| 8 | **Safety critic**, **risk critic**, **failure-to-go**, **fall predictor** | Scores the future consequences of a state or action. F-b needs the score to change with the proposed command. |
| 9 | **Shielding**, **action masking**, **action projection** | Rejects, masks, or replaces unsafe proposals. A finite command grid makes this a direct fit for F-b. |
| 10 | **Runtime assurance**, **Simplex**, **backup controller**, **recovery policy** | Hands control to a backup while the robot can still recover. For your rule, recovery must prevent the first fall or self-collision. |
| 11 | **Control barrier function**, **CBF-QP** | Enforces a condition on the evolution of a safety margin. A reduced model could constrain speed, slip, attitude, or clearance. |
| 12 | **Viability kernel**, **controlled invariant set**, **maximal output-admissible set** | Describes states from which constraints can keep being satisfied. Compute on a reduced model offline and query it online. |
| 13 | **Hamilton–Jacobi reachability**, **backward reachable tube** | Computes states from which failure can be forced within a horizon. Use a reduced speed, attitude, or slip model. |
| 14 | **Capturability**, **capture region** | Tests whether feasible contacts can arrest the current motion. It can supply a balance margin or trigger for S3. |
| 15 | **Chance constraint**, **stochastic MPC**, **risk-aware planning**, **CVaR** | Bounds violation probability or tail severity over a horizon. Use the resulting margin or an offline approximation in S3. |
| 16 | **Conformal prediction**, **uncertainty calibration** | Calibrates prediction bounds from held-out errors. S3 can use a lower grip bound or an upper forecast-error bound. |
| 17 | **Constrained MDP**, **safe RL**, **command curriculum**, **risk-sensitive RL** | Shapes the policy or training distribution. This is F-c and can also prepare S4 for intervention by S3. |
| 18 | **Statistical verification**, **zero-event bound**, **scenario approach**, **rare-event simulation** | Quantifies failure risk or searches for failures. These methods sit outside the deployed policy. |

## 2. Papers and what to copy

The equations below use consistent notation where possible. Equations marked *schematic* express the paper’s mechanism in S3 terms.

### Reference and command governors

1. **Fast reference governors for systems with state and control constraints and disturbance inputs** — Elmer G. Gilbert and Ilya Kolmanovsky, 1999, *International Journal of Robust and Nonlinear Control*. **DOI** `10.1002/(SICI)1099-1239(19991230)9:15<1117::AID-RNC447>3.0.CO;2-I`.  
   Moves from the previous governed command toward the request by the largest feasible fraction. A precomputed admissible set accounts for bounded disturbances.  
   **Equation** \(v^+=v+\kappa^\star(c-v)\), with \(\kappa^\star\) the largest feasible \(\kappa\in[0,1]\). **F-a.** Copy the one-dimensional search and retain the previous governed command in the state. [Author PDF](https://web.eecs.umich.edu/~grizzle/GilbertFest/Gilbert%2885%29.pdf)

2. **Nonlinear control of constrained linear systems via predictive reference management** — Alberto Bemporad, Alessandro Casavola, and Edoardo Mosca, 1997, *IEEE Transactions on Automatic Control*. **DOI** `10.1109/9.557577`.  
   Chooses an executable sequence of virtual commands for a fixed inner loop. Applies its first element and replans.  
   **Equation** \(\mathbf v^\star=\arg\min_{\mathbf v\in\mathcal V(x)}J(\mathbf v,c)\), \(u=v_0^\star\) (*schematic*). **F-a.** Copy the joint feasible set for forward speed, lateral speed, yaw, and rates. [Author PDF](https://cse.lab.imtlucca.it/~bemporad/publications/papers/ieeetac-rg.pdf)

3. **Reference governors for chance-constrained systems** — Uroš V. Kalabić, Nan I. Li, Christopher Vermillion, and Ilya V. Kolmanovsky, 2019, *Automatica*. **DOI** `10.1016/j.automatica.2019.108500`.  
   Extends the governor to stochastic disturbances and systems with observers. The probability constraint applies at a given time under the paper’s model.  
   **Equation** \(\Pr\{y_t\in\mathcal Y\}\ge 1-\epsilon\) (*pointwise constraint*). **F-a.** Copy the observer-to-governor interface and the tightened admissible set. [Publisher](https://doi.org/10.1016/j.automatica.2019.108500)

4. **The dynamic window approach to collision avoidance** — Dieter Fox, Wolfram Burgard, and Sebastian Thrun, 1997, *IEEE Robotics & Automation Magazine*. **DOI** `10.1109/100.580977`.  
   A mobile robot searches velocity pairs that its actuators can reach shortly and from which it can stop before an observed obstacle.  
   **Equation** \((v,\omega)\in V_{\rm reachable}\cap V_{\rm braking}\cap V_{\rm physical}\) (*schematic*). **F-a.** Copy the reachable command window and braking check. The obstacle-distance input requires sensing or a course assumption. [Author PDF](https://publications.ri.cmu.edu/storage/publications/pub_files/pub1/fox_dieter_1997_1/fox_dieter_1997_1.pdf)

### Friction uncertainty, chance constraints, and calibration

5. **Chance-Constrained Programming** — Abraham Charnes and William W. Cooper, 1959, *Management Science*. **DOI** `10.1287/mnsc.6.1.73`.  
   Introduces optimization with constraints that must hold at a stated probability. Distributional assumptions determine how to turn them into deterministic inequalities.  
   **Equation** \(\Pr\{g(u,\xi)\le0\}\ge1-\epsilon\). **F-a or F-b.** Define the violation event and the probability budget before choosing the margin or score threshold. [Publisher](https://doi.org/10.1287/mnsc.6.1.73)

6. **Friction-Adaptive Stochastic Nonlinear Model Predictive Control for Autonomous Vehicles** — Sean Vaskov, Rien Quirynen, Marcel Menner, and Karl Berntorp, 2024 issue, *Vehicle System Dynamics*. **DOI** `10.1080/00423114.2023.2219791`, **arXiv** `2305.03798`.  
   Estimates tire–road parameters online and propagates uncertainty through vehicle dynamics. It tightens constraints and also uses a friction-dependent lateral-acceleration limit.  
   **Equation** \(c_j(x,u)+\nu\sqrt{\nabla c_j^\top P\nabla c_j}\le0\), where \(P\) is predicted state covariance. **F-a.** Copy the back-off and the coupling between \(v\) and yaw rate. [Paper](https://arxiv.org/abs/2305.03798)

7. **Chance-Constrained Convex MPC for Robust Quadruped Locomotion Under Parametric and Additive Uncertainties** — Ananya Trivedi, Sarvesh Prajapati, Mark Zolotas, Michael Everett, and Taşkın Padır, 2025, *IEEE Robotics and Automation Letters*. **DOI** `10.1109/LRA.2025.3585315`, **arXiv** `2411.03481`.  
   Propagates uncertainty into contact-force constraints. The authors tested a blind Go1 with added payloads exceeding half its body weight.  
   **Equation** \(C_j\bar f+\Phi^{-1}(1-\alpha)\sqrt{C_j\Sigma_f C_j^\top}\le0\), for a friction-pyramid row \(C_j\). **F-a.** Copy the directional force margin, then translate it into conservative acceleration and yaw bounds. [Paper](https://arxiv.org/html/2411.03481)

8. **Risk-Averse Model Predictive Control for Racing in Adverse Conditions** — Thomas Lew, Marcus Greiff, Franck Djeumou, Makoto Suminaka, Michael Thompson, and John Subosits, 2025, *ICRA*. **arXiv** `2410.17183`.  
   Plans across multiple tire models and constrains the tail severity of track violations over the whole horizon. The reported implementation uses GPU parallelism.  
   **Equation** \(\operatorname{CVaR}_{\alpha}(\max_{k\le H}g_k(x_k))\le0\). **F-a or F-b.** Copy the worst-margin-over-the-horizon target for offline envelope construction or critic training. [Paper](https://arxiv.org/abs/2410.17183)

9. **Friction-Aware Speed Planning with Gaussian Process Uncertainty and Chance-Constrained Model Predictive Control** — Ektor Karyotakis, Nikolce Murgovski, Derong Yang, and Mats Jonasson, 2026, *Chalmers preprint*. **Identifier** `553444`. I found an institutional record but could not verify a DOI or arXiv ID.  
   Converts uncertainty in friction work along a braking path into a speed bound. Simulated rare low-friction patches can push failures above the modeled risk budget.  
   **Equation** \(v_0^2\le v_f^2+2[m_W(L)-z_{1-\epsilon}\sigma_W(L)]\), where \(W=g\int_0^L\mu(s)\,ds\). **F-a.** Copy the braking-energy calculation where a conservative braking distance \(L\) and friction bound are available. The paper uses information about the road ahead. [Institutional preprint](https://research.chalmers.se/en/publication/553444)

10. **Safe Planning in Dynamic Environments Using Conformal Prediction** — Lars Lindemann, Matthew Cleaveland, Gihyun Shim, and George J. Pappas, 2023, *IEEE Robotics and Automation Letters*. **DOI** `10.1109/LRA.2023.3292071`, **arXiv** `2210.10254`.  
    Builds calibrated prediction regions from held-out trajectory errors and uses them in planning. Inductive conformal regression dates back to Papadopoulos et al.  
    **Equation** \(q=r_{(\lceil(n+1)(1-\delta)\rceil)}\), with an infinity sentinel, and \(\|Y-\hat Y\|\le q\) (*split-conformal form*). **F-a.** Copy residual calibration for an S2 lower grip bound or a trajectory error bound. Coverage is marginal under exchangeability. [Robotics paper](https://arxiv.org/abs/2210.10254), [Foundational regression paper](https://doi.org/10.1007/3-540-36755-1_29)

### Safety filters, invariance, reachability, and shields

11. **Control Barrier Function Based Quadratic Programs for Safety Critical Systems** — Aaron D. Ames, Xiangru Xu, Jessy W. Grizzle, and Paulo Tabuada, 2017, *IEEE Transactions on Automatic Control*. **DOI** `10.1109/TAC.2016.2638961`.  
    Enforces forward invariance of a safe set by constraining the derivative of a safety margin. A quadratic program makes a minimal correction to the proposed input.  
    **Equation** \(L_fh(x)+L_gh(x)u\ge-\alpha(h(x))\). **F-a.** Copy a small constraint on command slew or yaw if the reduced model includes tracking error, sampling, and lag. At joint-action level this belongs in S5. [Publisher](https://doi.org/10.1109/TAC.2016.2638961)

12. **A predictive safety filter for learning-based control of constrained nonlinear dynamical systems** — Kim Peter Wabersich and Melanie N. Zeilinger, 2021, *Automatica*. **arXiv** `1812.05506`.  
    Minimally modifies a learning controller’s proposal when needed to preserve a feasible trajectory into a terminal safe set.  
    **Equation** \(\min_{\mathbf u}\|u_0-u_{\rm proposed}\|^2\), subject to tightened trajectory constraints and \(x_H\in\mathcal X_{\rm terminal}\) (*schematic*). **F-a.** Copy the requirement that an admitted command leaves a feasible continuation. Precompute where possible. [Paper](https://arxiv.org/abs/1812.05506)

13. **Approximation of the viability kernel** — Patrick Saint-Pierre, 1994, *Applied Mathematics and Optimization*. **DOI** `10.1007/BF01204182`.  
    Approximates the set of initial conditions from which an admissible control can keep the system within constraints.  
    **Equation** \(K_{j+1}=K_j\cap\operatorname{Pre}(K_j)\) (*schematic*). **F-a.** Build a table over a few relevant variables, such as speed, attitude, and available grip. Use a robust predecessor if the table must cover bounded disturbances. [Publisher](https://doi.org/10.1007/BF01204182)

14. **A Time-Dependent Hamilton–Jacobi Formulation of Reachable Sets for Continuous Dynamic Games** — Ian M. Mitchell, Alexandre M. Bayen, and Claire J. Tomlin, 2005, *IEEE Transactions on Automatic Control*. **DOI** `10.1109/TAC.2005.851439`.  
    Computes a backward reachable tube for a system facing an adversarial disturbance. Its level-set boundary separates safe and unsafe initial conditions under the modeled game.  
    **Equation** \(\mathcal B_H=\{x:V(-H,x)\le0\}\), for a value function signed negative inside the unsafe tube. **F-a.** Solve offline for a reduced model and keep S3 outside the tube. [Author PDF](https://www.cs.ubc.ca/~mitchell/Papers/publishedIEEEtac05.pdf)

15. **Safe Reinforcement Learning via Shielding** — Mohammed Alshiekh, Roderick Bloem, Rüdiger Ehlers, Bettina Könighofer, Scott Niekum, and Ufuk Topcu, 2018, *AAAI*. **arXiv** `1708.08611`.  
    Uses a formal model to remove or replace actions that could break a safety specification.  
    **Equation** \(A_{\rm safe}(x)=\{a:\operatorname{Post}(x,a)\subseteq W\}\) for a simple invariance specification with winning set \(W\) (*schematic*). **F-a.** Copy the finite command mask when the transition abstraction conservatively covers the robot. [Paper](https://arxiv.org/abs/1708.08611)

### Learned failure prediction and recovery

16. **Recovery RL: Safe Reinforcement Learning with Learned Recovery Zones** — Brijen Thananjeyan, Ashwin Balakrishna, Suraj Nair, Michael Luo, Krishnan Srinivasan, Minho Hwang, Joseph E. Gonzalez, Julian Ibarz, Chelsea Finn, and Ken Goldberg, 2021, *IEEE Robotics and Automation Letters*. **arXiv** `2010.15920`.  
    Learns a state–action risk critic and switches to a recovery policy when a proposed action exceeds the risk threshold.  
    **Equation** \(Q_{\rm risk}^{\pi}(s,a)=\mathbb E_\pi[\sum_{k\ge0}\gamma^k c_{t+k}\mid s_t=s,a_t=a]\). **F-b.** Copy the command-conditioned score and backup switch. Use finite-horizon binary labels if the output needs to mean “probability within 0.5 s or 1 s.” [Paper](https://arxiv.org/abs/2010.15920)

17. **Safe Reinforcement Learning for Legged Locomotion** — Tsung-Yen Yang, Tingnan Zhang, Linda Luu, Sehoon Ha, Jie Tan, and Wenhao Yu, 2022, *IROS*. **DOI** `10.1109/IROS47612.2022.9982038`, **arXiv** `2203.02638`.  
    Uses a model-based safety supervisor and a backup controller during quadruped learning. The authors report fewer falls, including fewer than five over 115 minutes of real-world learning.  
    **Equation** \(a=\pi_{\rm backup}(s)\) if the predicted state enters the trigger set, and \(a=\pi_{\rm task}(s)\) otherwise (*schematic*). **F-a, with the same switch usable in F-b.** Copy the early intervention trigger. [Paper](https://arxiv.org/abs/2203.02638)

18. **Sim-to-Lab-to-Real: Safe Reinforcement Learning with Shielding and Generalization Guarantees** — Kai-Chieh Hsu, Allen Z. Ren, Duy Phuong Nguyen, Anirudha Majumdar, and Jaime F. Fisac, 2023, *Artificial Intelligence*. **arXiv** `2201.08355`.  
    Learns a backup using a reachability-based safety value. It shields policy actions during transfer and uses PAC-Bayes to bound performance and safety over an environment distribution. The quadruped task is vision-based navigation.  
    **Equation** \(a=a_{\rm task}\) if \(Q_{\rm backup}(o,a_{\rm task})\ge\tau\), else \(a=a_{\rm backup}\), with sign and threshold chosen for a safety margin (*schematic*). **F-b.** Copy the test of whether the proposed command leaves the backup able to recover. [Paper](https://arxiv.org/abs/2201.08355)

19. **Safe Reinforcement Learning with Receding-Horizon Safety Critic and Differentiable Action Shields** — Siwei Ju, Jan Peters, and Oleg Arenz, 2026, *arXiv preprint*. **arXiv** `2610.20255`.  
    Trains a critic with short-horizon failure labels and uses a barrier-style action correction. The quadruped results are simulated.  
    **Equation** \(h(x_{t+1}(u_t))-h(x_t)+\tilde\alpha[h(x_t)-\gamma_c]\ge0\). **F-b and F-c.** Copy the horizon labels and train PPO to anticipate intervention. Score joystick candidates if the filter lives in S3. [Preprint](https://arxiv.org/abs/2610.20255)

20. **Fall prediction, control, and recovery of quadruped robots** — Hao Sun, Junjie Yang, Yinghao Jia, Chong Zhang, Xudong Yu, and Changhong Wang, 2024, *ISA Transactions*. **DOI** `10.1016/j.isatra.2024.05.039`.  
    Predicts falls with a capturability model. The control system can change contact sequences before impact and self-right afterward.  
    **Equation** \(\xi_{k+1}=A_{d,k}\xi_k+B_{d,k}u_k\), the discrete prediction model used in the capture analysis. **F-a.** Copy the pre-fall capture margin concept. Its usefulness on wheels depends on the contact and body-motion estimates available to S2. [Publisher](https://doi.org/10.1016/j.isatra.2024.05.039)

### Training-only limits and wheeled-legged locomotion

21. **Constrained Policy Optimization** — Joshua Achiam, David Held, Aviv Tamar, and Pieter Abbeel, 2017, *ICML*. **arXiv** `1705.10528`.  
    Optimizes return subject to expected discounted constraint costs. This gives a way to structure training costs for unsafe behavior.  
    **Equation** \(\max_\pi J_R(\pi)\) subject to \(J_{C_i}(\pi)\le d_i\). **F-c.** Copy separate costs for falls, self-collision, and saturation if using constrained RL. These are expected training costs. [Proceedings](https://proceedings.mlr.press/v70/achiam17a.html)

22. **Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots** — Joonho Lee, Marko Bjelonic, Alexander Reske, Lorenz Wellhausen, Takahiro Miki, and Marco Hutter, 2024, *Science Robotics*. **DOI** `10.1126/scirobotics.adi9641`, **arXiv** `2405.01792`.  
    Trains a wheeled-legged controller to track velocity commands and integrates it with a higher-level navigation policy. Its high-speed hardware result uses larger wheels, and the system uses lidar terrain scans.  
    **Equation** \(r_{\rm yaw}=\exp[-2(\omega_z^{\rm body}-\omega_{\rm des})^2]\). **F-c.** Copy the command interface and train tracking on governed commands and their transitions. Treat the reported speed as specific to that hardware and sensing setup. [Paper](https://arxiv.org/html/2405.01792)

### Statistical verification and rare events

23. **If Nothing Goes Wrong, Is Everything All Right? Interpreting Zero Numerators** — James A. Hanley and Abby Lippman-Hand, 1983, *JAMA*. **DOI** `10.1001/jama.1983.03330370053031`.  
    Explains how to put an upper confidence bound on the rate of an event that was never observed.  
    **Equation** \(p_{\rm upper}=1-\alpha^{1/n}\), approximately \(3/n\) at 95% confidence. **F-a, F-b, or F-c offline.** Count independent complete episodes, with either failure mode making the episode a failure. [Publisher](https://doi.org/10.1001/jama.1983.03330370053031)

24. **The Exact Feasibility of Randomized Solutions of Uncertain Convex Programs** — Marco C. Campi and Simone Garatti, 2008, *SIAM Journal on Optimization*. **DOI** `10.1137/07069821X`.  
    Bounds the probability that a solution of a sampled convex design problem violates more than an \(\epsilon\) fraction of unseen scenarios.  
    **Equation** \(\Pr^N\{V(u_N)>\epsilon\}\le\sum_{i=0}^{d-1}{N\choose i}\epsilon^i(1-\epsilon)^{N-i}\), with \(d\) the decision dimension in the stated bound. **F-a offline.** Use it to fit an envelope if its design problem meets the convex scenario assumptions. [Author PDF](https://garatti.faculty.polimi.it/Publications/Journals/2008_campi-garatti.pdf)

25. **Scalable End-to-End Autonomous Vehicle Testing via Rare-event Simulation** — Matthew O’Kelly, Aman Sinha, Hongseok Namkoong, John C. Duchi, and Russ Tedrake, 2018, *NeurIPS*. **arXiv** `1811.00145`.  
    Changes the simulation sampling distribution to find failures more often. Importance weights recover an estimate under a specified base distribution.  
    **Equation** \(\hat p=N^{-1}\sum_i \mathbf1_{\rm fail}(x_i)p(x_i)/q(x_i)\), for base density \(p\) and sampling density \(q\). **F-a, F-b, or F-c offline.** Search joint failures around grip transitions, braking, delay, pushes, and payload. Estimate rates only where the base distribution and weights are defined. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2018/hash/653c579e3f9ba5c03f2f2f8cf4512b39-Abstract.html)

## 3. What S3 should compute

**F-a — use a lower grip bound to constrain the maneuver.** Let \(m_\mu,\sigma_\mu\) be S2’s estimate and spread. Use \(\mu_{\rm lo}=m_\mu-k\sigma_\mu\) if you can attach a coverage interpretation to it. A calibrated Gaussian model gives \(k=\Phi^{-1}(1-\epsilon_\mu)\). With valid conditional moments and no distribution shape assumption, the one-sided Cantelli choice is \(k=\sqrt{(1-\epsilon_\mu)/\epsilon_\mu}\), which can be very conservative. You can also calibrate a one-sided bound on held-out runs with measured grip. Check coverage around grip changes and during low-excitation motion, where the proprioceptive history may reveal little about available traction. [Vaskov et al.](https://arxiv.org/abs/2305.03798), [Lindemann et al.](https://arxiv.org/abs/2210.10254)

On flat ground with small sideslip, a first approximation is
\[
\sqrt{a_x^2+(v\omega)^2}\le \mu_{\rm lo}g .
\]
Here \(a_x\) is forward acceleration or braking, and \(v\omega\) is lateral acceleration in a turn. Use a conservative estimate of **actual** speed and the tracking transient when checking it. On slopes or steps, the model needs gravity along the surface, available normal load, feasible contacts, and torque and joint-clearance margins. At 50 Hz, the stated 60 ms actuator delay spans three policy ticks. Include commands already in flight when checking braking or turning. [Vaskov et al.](https://arxiv.org/abs/2305.03798), [Trivedi et al.](https://arxiv.org/html/2411.03481)

The low-grip end of your range matters more for braking than a scalar speed cap suggests. With \(\mu=0.04\) on level ground, ideal straight-line braking from 6 and 9 m/s takes about **46 m and 103 m**, respectively, plus **0.36 m and 0.54 m** traveled during 60 ms of delay at constant speed. Rolling at those speeds with a 0.086 m wheel requires about **70 and 105 rad/s**. These are idealized calculations. Proprioception can reveal grip after contact and sufficient excitation. A high speed justified by current grip therefore needs an operating assumption about what terrain can appear within the braking distance. [Friction-aware braking model](https://research.chalmers.se/en/publication/553444)

**F-b — score the proposed maneuver and define the continuation.** At 50 Hz, train 25-step and 50-step labels for fall and self-collision, and track the union because either event fails the test. Score \(p_H(\text{failure}\mid h_t,u)\) for each candidate command \(u\), including yaw and acceleration when they vary. Specify how long that candidate is applied and which S3/S4/S5 policy runs afterward. Generate labels with that same continuation. A risk head that sees only history can warn S3, while a candidate-conditioned head can tell S3 which change is safer. [Recovery RL](https://arxiv.org/abs/2010.15920), [Receding-horizon safety critic](https://arxiv.org/abs/2610.20255)

Evaluate a fixed set of candidates in one small forward pass. Select the closest to the joystick request among candidates that pass F-a and the learned risk thresholds. For forward-only commands, this gives the largest feasible candidate at or below the request. A discrete scan allows nonmonotone risk, which can arise when the controller changes gait or when braking itself is destabilizing. When the candidate set is empty, execute a backup while it is still feasible. A zero-speed request still has to be tracked and can arrive too late. Calibrate on held-out episodes from the deployed command-selection loop, since scoring many candidates and choosing one can change the selected population. [Predictive safety filter](https://arxiv.org/abs/1812.05506), [Recovery RL](https://arxiv.org/abs/2010.15920)

**F-c — train on the deployed governor’s outputs.** Include slowed commands, command-rate limits, interventions, backup transitions, and the S5 guard in rollout generation. This teaches S4 to track the commands it will actually receive. F-c alone leaves enforcement to the learned policy. Keep self-collision in the failure labels and in S5’s geometric checks, since a speed constraint can admit a joint configuration that collides. [Wheeled-legged locomotion](https://arxiv.org/html/2405.01792), [Constrained Policy Optimization](https://proceedings.mlr.press/v70/achiam17a.html)

## 4. What zero failures proves

**Zero failures passes the stated test suite.** For an additional statistical claim, freeze the policy and run \(n\) independent episodes sampled from a defined operating distribution. Count any fall or self-collision during an episode as one failed episode. With zero observed failures, the one-sided 95% upper bound on the episode failure probability is \(1-0.05^{1/n}\). That is **below 1% after 299 episodes** and **below 0.1% after 2,995 episodes**. Consecutive control ticks and overlapping 0.5 s windows belong to their episode. Simulation and hardware bounds each apply to the distribution that produced those trials. [Hanley and Lippman-Hand](https://doi.org/10.1001/jama.1983.03330370053031)

Run targeted corner cases as well as representative episodes. Combining low grip, downhill braking, delay, a turn, and a push can expose failures that individual parameter sweeps miss. Use importance sampling when you can specify the base distribution, and the scenario approach when fitting a convex envelope under its sampling assumptions. An S3 threshold on predicted 0.5 s risk is a decision threshold. It does not by itself bound failure probability over a complete episode. [O’Kelly et al.](https://proceedings.neurips.cc/paper_files/paper/2018/hash/653c579e3f9ba5c03f2f2f8cf4512b39-Abstract.html), [Campi and Garatti](https://garatti.faculty.polimi.it/Publications/Journals/2008_campi-garatti.pdf)

A universal zero-failure claim needs a separate invariance argument for the actual sampled S2–S5 closed loop. Define the starting set, terrain changes, disturbances, sensor errors, actuator delays, and collision geometry. Show that for every allowed state consistent with the available history, the chosen command keeps the robot in the safe set and leaves a feasible continuation. If two indistinguishable histories require incompatible commands to avoid failure, the operating envelope must exclude that situation or the robot needs more information. Finite tests quantify evidence within their scope. [Saint-Pierre](https://doi.org/10.1007/BF01204182), [Mitchell et al.](https://www.cs.ubc.ca/~mitchell/Papers/publishedIEEEtac05.pdf), [Wabersich and Zeilinger](https://arxiv.org/abs/1812.05506)

## 5. Closing comparison

Runtime entries describe the work per policy tick. I did not benchmark a Raspberry Pi 4. The 2 ms budget needs measurement on the exported TorchScript file, including command scoring and selection.

| Term | Best starting papers | Form | Runtime work |
|---|---|---|---|
| Reference or command governor | Gilbert and Kolmanovsky, Bemporad et al. | F-a | A few inequalities or a small fixed candidate scan |
| Chance-constrained governor | Kalabić et al., Trivedi et al. | F-a | Scalar margins or small matrix operations |
| Friction-aware speed and braking | Vaskov et al., Karyotakis et al. | F-a | A few scalar operations with precomputed margins. Online MPC adds a solve |
| CBF or predictive safety filter | Ames et al., Wabersich and Zeilinger | F-a | Closed-form clamp for simple constraints. QP or horizon optimization for coupled constraints |
| Viability or reachability shield | Saint-Pierre, Mitchell et al. | F-a | Lookup and interpolation after offline computation |
| Fall-risk critic and backup | Thananjeyan et al., Ju et al. | F-b | One small network pass over a fixed batch of candidates, then a mask and selection |
| Conformal calibration | Lindemann et al. | F-a | Quantile computed offline. A scalar or table lookup online |
| Training-only limits | Achiam et al., Lee et al. | F-c | No additional S3 inference |
| Zero-event bound and rare-event testing | Hanley and Lippman-Hand, O’Kelly et al. | All, offline | No deployment cost |
# Why the 10-Frame Proprioceptive Velocity Estimator Works: Empirical Verification, Causal Ablation, and Sim-to-Hardware Benchmark of Aux-PPO v2

**Target System:** 16-DoF Wheeled-Legged Platform (12 Revolute Leg Joints + 4 Driven Wheels)  
**Control Frequency:** 50 Hz ($\Delta t = 20\text{ ms}$) | **Physics Engine:** MuJoCo 500 Hz ($4\times$ Substepping, True-Cylinder Wheel Primitives)  
**Evaluated Checkpoints:** `wheeled-quad-rl-v2/release/stageA/{final.pt, model_3000.pt}` & `train/logs/v2_warm_hard_speed/model_2000.pt`

---

## Executive Summary: Addressing the 5 Core Engineering Objections

When reviewing the **Aux-PPO v2** pipeline (`wheeled-quad-rl-v2`), five primary questions arise regarding the **10-frame ($200\text{ ms}$) Temporal Convolutional Estimator** that predicts body-frame linear velocity $\hat{\mathbf{v}}_t = [\hat{v}_x, \hat{v}_y, \hat{v}_z]^\top \in \mathbb{R}^3$ and hyperspherical context $\mathbf{z}_t \in \mathbb{S}^{15}$ from the past 10 proprioceptive frames ($10 \times 60\text{-D} = 600\text{-D}$) and feeds them into the Actor:

| # | Team Lead Question / Skepticism | Empirical Finding from 50 Hz Closed-Loop MuJoCo Telemetry | Primary Evidence |
| :--- | :--- | :--- | :--- |
| **Q1** | *"Does the predicted velocity $\hat{\mathbf{v}}_t$ sent to the Actor actually match ground-truth simulator velocity $\mathbf{v}_t$?"* | **Yes.** Across a 36 s multi-regime mission (flat acceleration $0.8 \to 3.3\text{ m/s}$, omnidirectional crabbing, $250\text{ N}$ lateral shoves, $\mu=0.30$ ice slip, and $3\text{--}12\text{ cm}$ curbs), $\hat{v}_x$ tracks true $v_x$ with **$R^2 = 0.951$** overall (**$R^2 = 0.985$, $\text{RMSE} = 0.067\text{ m/s}$** on high-speed sprints), **$0.0847\text{ m/s}$ RMSE** on flat speed stairs, and **$0.0380\text{ m/s}$ RMSE** during omnidirectional weaving. | **Figure 1**, **Table 1** |
| **Q2** | *"We already have wheel encoders $\omega_i$ and wheel radius $r_w = 0.086\text{ m}$. Why not just compute $v_x = \bar{\omega} r_w$ instead of a neural network?"* | Kinematic wheel odometry fails in three regimes: **(a)** on low friction ($\mu=0.30$) or rapid acceleration, wheel spin causes $+0.45\text{ to }+0.90\text{ m/s}$ overspeed illusions; **(b)** non-steered wheels have **zero lateral observability** ($v_{y,\text{odom}} \equiv 0$) during crabbing or $250\text{ N}$ lateral shoves; **(c)** airborne wheels spin freely on $3\text{--}12\text{ cm}$ curbs ($\text{RMSE} = 0.509\text{ m/s}$). The 10-frame Estimator cuts RMSE by **41.1% on flat sprints**, **72.6% on omnidirectional maneuvers**, and **60.0% on curbs**, while recovering $v_y$ with **$4.37\text{ cm/s}$ RMSE**. | **Figure 2**, **Table 1** |
| **Q3** | *"How do we know the Actor doesn't just ignore $\hat{\mathbf{v}}_t$ and rely on raw single-step observations $\mathbf{o}_t$?"* | **Causal counterfactual interventions** at $v_{x,\text{cmd}} = 1.80\text{ m/s}$ prove the Actor uses $\hat{\mathbf{v}}_t$ as its primary closed-loop feedback signal: **(a)** zeroing $\hat{\mathbf{v}}_t \leftarrow \mathbf{0}$ tricks the Actor into perceiving zero speed, causing **runaway acceleration to $2.793\text{ m/s}$ (+61.3%)**; **(b)** clamping $\hat{v}_x \leftarrow 3.2\text{ m/s}$ triggers **hard braking down to $0.546\text{ m/s}$ (-68.5%)**; **(c)** perturbing $\hat{v}_x + \Delta v$ reveals a strict negative feedback slope $\partial(\bar{\omega}_{\text{cmd}} r_w)/\partial \hat{v}_x = -0.21$. | **Figure 3A, 3B, 3D**, **Table 2** |
| **Q4** | *"Why 10 frames ($200\text{ ms}$) specifically? Why not 1 or 3 frames?"* | A single $20\text{ ms}$ frame cannot disambiguate wheel slip from chassis acceleration or span an aerial curb phase ($140\text{--}180\text{ ms}$). Sweeping effective history $H \in \{1, 2, 3, 5, 7, 10\}$ frames reduces velocity RMSE monotonically from **$0.2624\text{ m/s}$ ($H=1$) to $0.1492\text{ m/s}$ ($H=10$, $-43.1\%$)** while matching the $200\text{ ms}$ half-period of the $2.5\text{ Hz}$ leg trot gait. | **Figure 3C** |
| **Q5** | *"Why use a detached bottleneck ($\hat{\mathbf{v}}_t \in \mathbb{R}^3, \mathbf{z}_t \in \mathbb{S}^{15}$) plus 4 auxiliary heads instead of an end-to-end 600-D Actor?"* | Calling `.detach()` on $\hat{\mathbf{v}}_t$ and $\mathbf{z}_t$ before the Actor prevents noisy PPO policy gradients from corrupting physical state estimation during curriculum transitions. Co-supervising `slip`, `contact`, `env`, and `terrain` heads from $\mathbf{z}_t$ forces the 16-D hypersphere to encode foot contact (**98.0% accuracy**), terrain height (**$R^2 = 0.728$, $\text{MAE} = 1.98\text{ cm}$**), and wheel slip without privileged test-time sensors. | **Figure 4**, **Figure 5A** |

---

## 1. Exact Mathematical Formulation (`train/model.py` & `train/ppo.py`)

### 1.1 Proprioceptive Ring Buffer & 1D Temporal Convolutional Estimator
At each $50\text{ Hz}$ control tick ($\Delta t = 0.02\text{ s}$), the controller observes a 60-D proprioceptive frame $\mathbf{o}_t \in \mathbb{R}^{60}$:

$$\mathbf{o}_t = \Big[\underbrace{\bm{\omega}_{\text{imu},t}}_{3},\; \underbrace{\mathbf{g}_{\text{body},t}}_{3},\; \underbrace{\mathbf{c}_t}_{4},\; \underbrace{\tilde{\mathbf{q}}_{\text{leg},t}}_{12},\; \underbrace{\dot{\mathbf{q}}_{\text{leg},t}}_{12},\; \underbrace{\bm{\omega}_{\text{wheel},t}}_{4},\; \underbrace{\mathbf{a}_{t-1}}_{16},\; \underbrace{\bm{\phi}_{\text{gait},t}}_{6}\Big] \in \mathbb{R}^{60}$$

The last $H = 10$ frames are stacked into a temporal tensor $\mathbf{O}_{t-9:t} \in \mathbb{R}^{10 \times 60}$ ($200\text{ ms}$ window). In `Estimator.encode()` (`train/model.py` lines 53–83), this tensor is transposed to $(B, 60, 10)$ and processed by a two-stage 1D Temporal Convolutional Network (TCN) followed by a dense compression layer:

$$\mathbf{H}^{(1)}_t = \text{ELU}\!\left(\text{Conv1D}_{60 \to 64,\; k=3,\; p=1}\!\left(\mathbf{O}_{t-9:t}^\top\right)\right) \in \mathbb{R}^{64 \times 10}$$

$$\mathbf{H}^{(2)}_t = \text{ELU}\!\left(\text{Conv1D}_{64 \to 32,\; k=3,\; p=1}\!\left(\mathbf{H}^{(1)}_t\right)\right) \in \mathbb{R}^{32 \times 10}$$

$$\mathbf{h}_t = \text{ELU}\!\left(\mathbf{W}_{\text{fc}}\,\text{vec}\!\left(\mathbf{H}^{(2)}_t\right) + \mathbf{b}_{\text{fc}}\right) \in \mathbb{R}^{128}$$

Two parallel heads project $\mathbf{h}_t$ into the explicit 3-D velocity estimate $\hat{\mathbf{v}}_t$ and the 16-D unit-norm hyperspherical context $\mathbf{z}_t$:

$$\hat{\mathbf{v}}_t = f_{\text{vel}}(\mathbf{h}_t) \in \mathbb{R}^3, \qquad \mathbf{z}_t = \frac{f_z(\mathbf{h}_t)}{\left\lVert f_z(\mathbf{h}_t) \right\rVert_2 + \epsilon} \in \mathbb{S}^{15} \subset \mathbb{R}^{16}$$

### 1.2 Stop-Gradient Isolation & Multi-Task Supervision
In `PPO.act()` and `PPO.update()` (`train/ppo.py` lines 97–101, 162–170), the Actor receives the current 60-D frame concatenated with the **detached** Estimator outputs:

$$\mathbf{x}_{\text{actor},t} = \Big[\mathbf{o}_t \;\Vert\; \text{sg}\!\left(\hat{\mathbf{v}}_t\right) \;\Vert\; \text{sg}\!\left(\mathbf{z}_t\right)\Big] \in \mathbb{R}^{79} \xrightarrow{\text{MLP } 512 \to 256 \to 128} \bm{\mu}_{\text{act},t} \in \mathbb{R}^{16}$$

Because $\text{sg}(\cdot)$ (`.detach()`) blocks all policy gradients from entering the Estimator, the Estimator weights $\bm{\psi}$ are trained purely via supervised regression (`est_opt`, $\text{lr} = 10^{-3}$) on five ground-truth physical targets:

$$\mathcal{L}_{\text{est}}(\bm{\psi}) = \left\lVert \hat{\mathbf{v}}_t - \mathbf{v}_t \right\rVert_2^2 + 0.5\left\lVert \hat{\mathbf{s}}_t(\mathbf{z}_t) - \mathbf{s}_{\text{slip},t} \right\rVert_2^2 + 0.2\,\text{BCE}\!\left(\hat{\mathbf{c}}_{\text{foot},t}(\mathbf{z}_t), \mathbf{c}_{\text{foot},t}\right) + 0.2\left\lVert \hat{\mathbf{e}}_t(\mathbf{z}_t) - \mathbf{e}_{\text{env},t} \right\rVert_2^2 + 0.5\left\lVert \hat{\mathbf{h}}_{\text{terr},t}(\mathbf{z}_t) - \mathbf{h}_{\text{terr},t} \right\rVert_2^2$$

---

## 2. Primary Verification: Predicted $\hat{\mathbf{v}}_t$ vs. Ground-Truth $\mathbf{v}_t$

![Figure 1: Predicted Velocity Sent to Actor vs Ground-Truth Velocity](figures/aux_ppo_v2_report/fig1_velocity_tracking_composite.png)

### Table 1: Phase-by-Phase Velocity Estimation Accuracy (50 Hz Closed-Loop MuJoCo Rollout)

| Phase | Locomotion Regime & Operating Condition | Time Window | Estimator $\hat{v}_x$ RMSE | Wheel Odom $\bar{\omega}r_w$ RMSE | Error Reduction |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Phase 0** | Flat-Ground Speed Staircase ($0.8 \to 1.8 \to 2.8 \to 3.3\text{ m/s}$) | $0\text{--}12\text{ s}$ | **$0.0847\text{ m/s}$** | $0.1438\text{ m/s}$ | **$-41.1\%$** |
| **Phase 1** | Omnidirectional Crabbing ($v_y = \pm 0.55\text{ m/s}$) & Yaw Weaving | $12\text{--}18\text{ s}$ | **$0.0380\text{ m/s}$** | $0.1386\text{ m/s}$ | **$-72.6\%$** |
| **Phase 2** | External Impulse Shoves ($F_y = \pm 250\text{ N}$, $F_x = -220\text{ N}$) | $18\text{--}24\text{ s}$ | **$0.1231\text{ m/s}$** | $0.1355\text{ m/s}$ | **$-9.2\%$** |
| **Phase 3** | Low-Friction Ice Patch ($\mu = 0.30$) Traction Loss & Recovery | $24\text{--}30\text{ s}$ | **$0.2194\text{ m/s}$** | $0.2738\text{ m/s}$ | **$-19.9\%$** |
| **Phase 4** | $3\text{--}12\text{ cm}$ Discrete Vertical Curbs at $2.6\text{ m/s}$ | $30\text{--}36\text{ s}$ | **$0.2036\text{ m/s}$** | $0.5090\text{ m/s}$ | **$-60.0\%$** |
| **Lateral $v_y$** | Full 36 s Mission (Crabbing + $250\text{ N}$ Lateral Shoves) | $0\text{--}36\text{ s}$ | **$0.0437\text{ m/s}$** ($R^2=0.628$) | Unobservable ($\equiv 0$) | **Full Observability** |
| **v2 Sprint** | Hard-Speed Specialist (`v2_warm_hard_speed/model_2000.pt`) | $0\text{--}12\text{ s}$ | **$0.0672\text{ m/s}$** ($R^2=0.985$) | $0.1684\text{ m/s}$ | **$-60.1\%$** |

---

## 3. Why Not Naive Wheel Odometry? ($\bar{\omega}_t r_w$ vs. 10-Frame Estimator)

![Figure 2: Why Not Wheel Odometry - Slip, Friction Sweep, and Lateral Shoves](figures/aux_ppo_v2_report/fig2_why_not_wheel_odom_slip.png)

1. **Coulomb Friction Cone Violation ($\mu \le 0.45$):** Across a controlled friction sweep $\mu \in \{1.0, 0.8, 0.6, 0.45, 0.35, 0.25\}$ at $v_{x,\text{cmd}} = 2.5\text{ m/s}$ (**Figure 2B**), naive wheel odometry error grows to $0.143\text{ m/s}$, whereas the 10-frame Estimator holds MAE between **$0.0448\text{ m/s}$ and $0.0895\text{ m/s}$** by cross-checking wheel angular acceleration against IMU pitch/gravity evolution.
2. **Complete Lateral Blindness ($v_{y,\text{odom}} \equiv 0$):** Because the four wheels lack steering joints, wheel encoders cannot detect sideways motion. During $250\text{ N}$ lateral torso shoves (**Figure 2D**), true lateral velocity reaches $\pm 0.35\text{ m/s}$; the Estimator reconstructs $\hat{v}_y$ in real time by fusing hip abduction velocities $\dot{q}_{\text{hip}}$ and IMU roll rate $\omega_{x,\text{imu}}$.
3. **Airborne Curb Spin (**Figure 2A**, $t=30\text{--}36\text{ s}$):** When a wheel loses ground contact climbing a $10\text{ cm}$ step, closed-loop wheel torque spins the unloaded wheel up to $40\text{ rad/s}$ ($3.44\text{ m/s}$ equivalent) while the torso is moving at $1.5\text{ m/s}$. The Estimator suppresses this spike via the 10-frame leg kinematics and contact context.

---

## 4. Causal Counterfactual Proof & 10-Frame Horizon Ablation

![Figure 3: Causal Counterfactual Interventions and Horizon Ablation](figures/aux_ppo_v2_report/fig3_causal_actor_ablation.png)

### Table 2: Closed-Loop Counterfactual Interventions on Actor Input ($v_{x,\text{cmd}} = 1.80\text{ m/s}$)

| Condition | Intervention on Actor Input $\mathbf{x}_{\text{actor},t}$ | Achieved $\bar{v}_x$ | Tracking MAE | Physical Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| **Nominal** | Intact $\hat{\mathbf{v}}_t, \mathbf{z}_t$ from 10-Frame Estimator | **$1.732\text{ m/s}$** | **$0.088\text{ m/s}$** | Accurate closed-loop velocity regulation |
| **Blind Velocity** | $\hat{\mathbf{v}}_t \leftarrow \mathbf{0}$ (Zeroed before Actor) | $2.793\text{ m/s}$ | $0.993\text{ m/s}$ | Actor perceives $v_x = 0 < v_{\text{cmd}}$ and throttles to **+61.3% overspeed** |
| **False Overspeed** | $\hat{v}_x \leftarrow +3.20\text{ m/s}$ (Clamped high) | $0.546\text{ m/s}$ | $1.254\text{ m/s}$ | Actor perceives $v_x > v_{\text{cmd}}$ and brakes to **-68.5% stall** |
| **Wheel Odom on Ice** | $\hat{v}_x \leftarrow \bar{\omega} r_w$ on $\mu = 0.25$ | $1.653\text{ m/s}$ | $0.181\text{ m/s}$ | Wheel spin tricks Actor into under-throttling (**$2.06\times$ error**) |
| **Zeroed Latent** | $\mathbf{z}_t \leftarrow \mathbf{0}$ (Keep $\hat{\mathbf{v}}_t$ intact) | $1.630\text{ m/s}$ | $0.174\text{ m/s}$ | Loss of implicit terrain/friction compensation |

---

## 5. Multi-Task Auxiliary Heads & Hyperspherical Latent $\mathbf{z}_t \in \mathbb{S}^{15}$

![Figure 4: Multi-Task Auxiliary Head Readouts and Latent PCA](figures/aux_ppo_v2_report/fig4_auxiliary_heads_and_latent.png)

---

## 6. Policy Benchmark Compliance: Training Health, Hardware Factors & Stress Sweeps

### 6.1 Section 1: Training Health Diagnostics (5,000 Iterations / $4.91 \times 10^8$ Steps)
![Figure 5: Training Health Diagnostics](figures/aux_ppo_v2_report/fig5_training_health_diagnostics.png)

### 6.2 Section 2: 50 Hz Hardware Readiness Telemetry
![Figure 6: Hardware Factors Telemetry](figures/aux_ppo_v2_report/fig6_hardware_factors_telemetry.png)

### 6.3 Section 4 & 7: Stress-Axis Sweeps & Bilateral Equivariance Zero-Drift Proof
![Figure 7: Stress Sweeps and Bilateral Symmetry](figures/aux_ppo_v2_report/fig7_stress_and_symmetry.png)

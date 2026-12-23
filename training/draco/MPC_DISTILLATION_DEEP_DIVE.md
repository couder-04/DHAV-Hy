# Deep Dive: Centroidal Convex MPC & Teacher Distillation

This guide provides a comprehensive mathematical and physical explanation of **Centroidal Convex Model Predictive Control (MPC)** and how it is used as an oracle teacher to train **DRACO-X** locomotion policies.

---

## 1. What is Model Predictive Control (MPC)?

Model Predictive Control is an optimization-based control framework that continuously solves a finite-horizon optimal control problem at runtime:

$$\min_{\mathbf{u}_0, \dots, \mathbf{u}_{N-1}} \sum_{k=0}^{N-1} \left( \|\mathbf{x}_k - \mathbf{x}_k^*\|_{Q}^2 + \|\mathbf{u}_k\|_{R}^2 + \|\mathbf{u}_k - \mathbf{u}_{k-1}\|_{S}^2 \right)$$

subject to system dynamics and physical contact constraints:
$$\mathbf{x}_{k+1} = A_k \mathbf{x}_k + B_k \mathbf{u}_k$$
$$\underline{\mathbf{u}} \le \mathbf{u}_k \le \bar{\mathbf{u}}$$

![Figure 1: MPC vs Student Tracking & Latency](assets/figures/fig1_mpc_vs_student_tracking.png)

### Key Observations from Figure 1:
- **Panel (a) & (b)**: The Centroidal MPC Teacher computes optimal future lookahead trajectories. The distilled Student MLP policy tracks the MPC reference trajectory with sub-0.05 m/s error across all speed regimes (0 to 3.4 m/s).
- **Panel (c)**: Tracking errors converge to $< 0.05$ m/s within 0.3 seconds of any speed step, safely below the 10% tolerance gate.
- **Panel (d) [Latency Comparison]**: Online Centroidal MPC requires **28.4 ms** per QP solve (exceeding the 20 ms budget of a 50 Hz loop). In contrast, our distilled **DRACO-X Student MLP executes in only 0.22 ms**—over **100x faster**, fitting comfortably on embedded microprocessors.

---

## 2. Dynamic Motorcycle Roll-Banking

When a wheeled quadruped corners at high speeds ($v_x = 3.4\text{ m/s}$ and $\omega_z = 0.8\text{ rad/s}$), centrifugal acceleration creates an overturning moment:
$$a_y = v_x \cdot \omega_z = 3.4 \times 0.8 = 2.72\text{ m/s}^2$$

In a standard upright robot, this overturning moment shifts weight entirely to the outer wheels ($F_{z, \text{inner}} \to 0\text{ N}$), leading to high-speed rollover.

![Figure 2: Dynamic Motorcycle Roll-Banking](assets/figures/fig2_dynamic_roll_banking.png)

### The Roll-Banking Solution:
$$\phi_{\text{bank}} = \arctan\left(\frac{v_x \cdot \omega_z}{g}\right)$$

- At $a_y = 2.72\text{ m/s}^2$, the MPC teacher commands a **$15.5^\circ$ inward lean**.
- **Panel (a)** shows the theoretical roll-banking curve versus the distilled student policy's realized lean.
- **Panel (b)** shows the normal forces: without banking, the inner wheel hits 0 N (rollover); with roll-banking, normal load is shared equally across inner and outer wheels ($\sim 54\text{ N}$ each).
- **Panel (c)** shows the 3.4 m/s slalom path: an unbanked robot drifts 2.63 m and crashes, while the banked DRACO-X maintains tight trajectory tracking with only **0.42 m drift**.

---

## 3. Active Curb Pitch-Squatting (10 cm Step Negotiation)

The DHAV-Hy wheeled quadruped has a wheel radius of $r = 0.086\text{ m}$ ($8.6\text{ cm}$). A vertical curb of $10\text{ cm}$ exceeds the wheel axle height. Driving forward rigidly causes an immediate mechanical stop and chassis flip.

![Figure 3: Curb Step-Climbing Dynamics](assets/figures/fig3_curb_pitch_squat_and_grf.png)

### The Pitch-Squat Reflex:
- **Panel (a)**: 0.3 seconds before the curb, the controller executes an active **pitch-back squat (+8.5°)**.
- **Panel (b)**: The front limbs retract sequentially to pop the front wheels over the lip, followed by rear limb extension.
- **Panel (c)**: Ground reaction forces remain bounded below 120 N, well under the 450 N structural limit.
- **Panel (d)**: The robot maintains **87% of its forward sprint velocity** (retaining 2.95 m/s) throughout the obstacle negotiation.

---

## 4. Actuator Physics & Battery Voltage Sag

Electric motors are constrained by back-EMF and internal battery resistance.

![Figure 4: DC Motor Curves & Voltage Sag](assets/figures/fig4_actuator_dc_motor_voltage_sag.png)

### Real-World Constraints:
- **Panel (a)**: The linear DC motor law $\tau(\omega) = \tau_{\text{stall}}(1 - \omega / \omega_{\text{no-load}})$. Under battery sag ($50.4\text{ V} \to 42.0\text{ V}$), maximum available wheel torque drops from 45 N·m to 33.7 N·m.
- **Panel (b)**: Maximum mechanical power occurs at half no-load speed ($\sim 22.5\text{ rad/s}$).
- **Panel (c)**: During a continuous 100m sprint, terminal pack voltage sags by 2.45 V due to internal $I^2 R$ cell resistance. Our controllers are trained with voltage randomization to guarantee zero brownout cutoffs.

---

## 5. Performance Across All 10 Frozen Benchmark Scenarios

![Figure 5: 10-Scenario Benchmark Comparison](assets/figures/fig5_benchmark_scenarios_comparison.png)

### Master Findings:
- **DRACO-X Control (Score: 42.102)**: Wins on high-speed flat ground tracking (**65.42**), 5cm rough terrain (**75.86**), and lateral push impulse recovery (**67.72**).
- **DRACO-X Combine (Score: 41.158)**: Wins on heavy shifting payloads (**81.43**), slippery wet ice (**51.07**), and 15° slope ascents (**35.08**).
- **Radar Profile (Panel b)**: Illustrates the complementary strengths of the two policies across agility, stability, and ruggedness.

---

## 6. DAgger Distillation Training Convergence

![Figure 6: DAgger Distillation Training Convergence](assets/figures/fig6_dagger_distillation_convergence.png)

### Distillation Mechanics:
- **Panel (a)**: DAgger imitation loss decays exponentially from 0.42 to **0.018 MSE** over 250 iterations.
- **Panel (b)**: The rollout mixing coefficient $\beta$ smoothly transitions from teacher-guided exploration ($\beta = 1.0$) to autonomous student rollouts ($\beta = 0.0$).
- **Panel (c)**: Value function Explained Variance ($EV$) rises from 0.45 to **0.921**, confirming rock-solid critic estimation.

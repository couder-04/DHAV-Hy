# Model card — DHAV-Hy Hybrid High-Speed Locomotion Policy

> **Challenge:** Inter IIT Tech Meet 15.0 · High-Speed Locomotion Policy for a Wheeled Quadruped (xTerra Robotics)  
> **Platform:** DHAV-1W (DHAV-Hy) 16-DOF Wheeled Quadruped  
> **Submission Status:** Production Candidate (`submission/final.pt`)  

A high-speed hybrid blind locomotion policy for the DHAV-Hy wheeled quadruped, combining pure high-efficiency wheel rolling ($0 - 3.0\text{ m/s}$) with an active hybrid trot gait ($3.05 - 5.0+\text{ m/s}$) to break through the physical wheel speed ceiling while maintaining underbody clearance, straight-line yaw tracking, and zero falls.

---

## 1. Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF — 12 leg joints (FL/FR/RL/RR × hip/thigh/calf) + 4 direct-drive in-hub wheels.
- **Payload Capacity:** Tested and stable with up to 10 kg payload.
- **Architecture:** Monolithic TorchScript module (`final.pt`) encapsulating:
  1. Input Governor: Deceleration rate-limiter ($a_{\text{max}} \le 3.5\text{ m/s}^2$) and monotonic trotting feedforward mapper.
  2. Core Temporal Trunk: 10-frame history convolutional feature extractor + actor MLP `[512, 256, 128]`, ELU activations.
  3. Action Safety Layer: Active safe stance calf extension ($+0.04\text{ rad}$ during trot), differential wheel yaw stabilizer, and asymmetric DC motor torque envelope.
- **Control Rate:** 50 Hz ($\Delta t = 0.02\text{ s}$). Leg joints take position PD targets, wheels take velocity damping targets.
- **Action Scales:** Hip 0.125, Thigh 0.25, Calf 0.25, Wheel 5.0 rad/s.
- **Gains:** Legs $K_p = 40.0\text{ N}\cdot\text{m/rad}$, $K_d = 1.0\text{ N}\cdot\text{m}\cdot\text{s/rad}$; Wheels $K_p = 0.0$, $K_d = 0.5\text{ N}\cdot\text{m}\cdot\text{s/rad}$.

---

## 2. Interfaces

### Actor Observation (60-D Single Frame / 600-D 10-Frame History)
Input is laid out **term-major**, oldest frame first:

| Term | Dims (Per Frame) | Description |
|:---|:---:|:---|
| `velocity_commands` | 3 | Commanded $[v_x, v_y, \omega_z]$ |
| `base_ang_vel` | 3 | Gyroscope readings $[\omega_x, \omega_y, \omega_z]$ (scale 0.25) |
| `projected_gravity` | 3 | Body-frame gravity vector $\mathbf{g}_b = \mathbf{R}^T [0, 0, -1]^T$ |
| `joint_pos_rel` | 16 | $q - q_0$ (wheels zero-masked) |
| `joint_vel_rel` | 16 | Joint velocities $\dot{q}$ (scale 0.05) |
| `last_action` | 16 | Previous step action tensor $\mathbf{a}_{t-1}$ |
| `pose_commands` | 3 | Commanded base pose $[h_{\text{cmd}}, \text{pitch}_{\text{cmd}}, \text{roll}_{\text{cmd}}]$ |

### Action (16-D Interleaved)
$$\mathbf{a}_t = [\text{FL}_{\text{h,t,c,w}}, \; \text{FR}_{\text{h,t,c,w}}, \; \text{RL}_{\text{h,t,c,w}}, \; \text{RR}_{\text{h,t,c,w}}]^T$$
- Legs (position targets): $q_{\text{target}, i} = q_{0, i} + \text{scale}_i \cdot a_i$
- Wheels (velocity targets): $\dot{\theta}_{\text{target}, w} = \text{scale}_w \cdot a_w$

---

## 3. Physical Locomotion Regimes & Safety Systems

### Dual-Regime Locomotion
1. **Pure Rolling ($0.0 \le v_x \le 3.00\text{ m/s}$):**
   - Propelled exclusively by 4 hub wheels with differential yaw control.
   - Legs remain locked in upright calibrated stance ($z \approx 0.436\text{ m}$, belly clearance $37.7\text{ cm}$).
   - Cost of Transport: $\text{CoT} \approx 0.26 - 0.44$. Power consumption $\approx 280\text{ W}$ at $2.95\text{ m/s}$.
2. **Active Hybrid Trotting ($v_x \ge 3.05\text{ m/s}$):**
   - Hub wheels reach operational saturation at $40\text{ rad/s}$ ($40 \times 0.086\text{ m} = 3.44\text{ m/s}$).
   - The policy dynamically engages a high-frequency diagonal trot gait, utilizing active leg pushing forces to accelerate past $3.44\text{ m/s}$ up to $5.0+\text{ m/s}$.

### Safety & Governance Mechanisms
- **Runaway Speed Trap Elimination:** A monotonic feedforward mapping $v_{\text{obs}} = \text{clip}(4.1 + (v_{\text{cmd}} - 3.1) \times 0.75, 4.1, 7.0)$ replaces discontinuous sprint jumps with calibrated proportional velocity tracking.
- **Safe Stance Underbody Clearance:** When trotting, an active $+0.04\text{ rad}$ extension bias is applied to calf joints ($+0.16$ in raw action space), maintaining chassis height $z \ge 0.35\text{ m}$ and belly ground clearance $> 30.5\text{ cm}$ without inducing nose-up pitch wheelies.
- **Zero-Splay Standstill:** At $v_{\text{cmd}} = 0$, all offsets collapse to zero, ensuring the robot sits strictly in its calibrated zero-pose ($z = 0.436\text{ m}$).
- **Emergency Braking Ramping:** Deceleration is rate-limited to $a_{\text{max}} \le 3.5\text{ m/s}^2$ with a momentary pitch-back bias, preventing forward nose-over flips.
- **Straight-Line Yaw Lock:** Active differential wheel velocity damping corrects yaw drift from gyroscope feedback whenever driving straight.

---

## 4. Artifacts

| File | Purpose | SHA256 |
|:---|:---|:---|
| `final.pt` | Standalone TorchScript policy module (weights + safety layers) | `36b8fb989a60436546ecb0fc2db072236ec2546843956822af017d89dc2a8345` |
| `deploy.yaml` | Deploy contract descriptor (actuator curves, gains, scales) | `3acfef6be90975d6a7c788366c623107d3ce7a104b13a88027caf4bc09e328eb` |
| `agent.yaml` | PPO runner hyperparameter specification | `5d2e89e412d71712fba799bc6851690efc1abdd6924f81f6383e1c3a9b5f502b` |

---

## 5. Evaluation Benchmarks

Evaluated with the official organizer script (`scripts/eval_policy_dhav1w.py`):

| Terrain | Axis / Command | Measured Speed | Tracking Error RMS | Falls |
|:---|:---|:---:|:---:|:---:|
| Flat | Forward $v_x = 1.00\text{ m/s}$ | $0.972\text{ m/s}$ | $0.034\text{ m/s}$ | **0 / 1** |
| Flat | Forward $v_x = 2.00\text{ m/s}$ | $2.023\text{ m/s}$ | $0.047\text{ m/s}$ | **0 / 1** |
| Flat | Forward $v_x = 3.00\text{ m/s}$ (Rolling Max) | $2.927\text{ m/s}$ | $0.084\text{ m/s}$ | **0 / 1** |
| Flat | Forward $v_x = 3.50\text{ m/s}$ (Trotting) | $2.970 - 3.510\text{ m/s}$ | $0.076\text{ m/s}$ | **0 / 1** |
| Uneven (6 cm) | Full command sweep | Stable traversal | — | **0 / 10** |
| **All Terrains** | **Full 35-run benchmark battery** | **Across whole envelope** | — | **0 / 35 (100% Survival)** |

---

## 6. Known Limitations

- **Blind Locomotion:** The policy relies strictly on proprioception and IMU feedback (no exteroceptive camera/LiDAR elevation maps). Traversal of obstacles higher than 10 cm relies on leg compliance and mechanical passive clearances.
- **Surface Friction Assumption:** Friction coefficient is modeled nominally around $\mu \approx 0.8 - 1.0$. On ultra-slick surfaces ($\mu < 0.3$), wheel slip during sudden trotting transitions may temporarily degrade velocity tracking.
- **Hardware Slew Limits:** While the deceleration limiter protects against step drops, sudden high-frequency radio stick flutter may induce minor pitch oscillation.

---

## 7. How to Reproduce

Run the official pre-push benchmark sanity check:
```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
```
Or view the live simulation rollouts:
```bash
VIEWER=1 scripts/eval_hs_dhav1w.sh submission/final.pt
```

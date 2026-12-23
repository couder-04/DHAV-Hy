# DRACO-X: High-Speed Locomotion for Wheeled-Legged Quadrupeds

Welcome to the official repository for **DRACO-X** (Project Codename: **VELOX**).

DRACO-X is a high-speed, stable locomotion controller built for the **DHAV-Hy** 16-DoF wheeled-legged robot (4 legs with 3 joints each + 4 driven wheels). It combines the speed of wheels on flat ground with the versatility of legs over obstacles and rough ground.

---

## What Is Included in This Repository?

- **`weights/`**: Ready-to-deploy PyTorch model weights for all DRACO-X policies.
- **`notebooks/`**: Full, self-contained Jupyter training and distillation notebooks.
- **`videos/`**: Benchmark run recordings across diverse terrains (flat sprint, ice, grass, ramps).
- **`PIPELINE.md`**: Complete training pipeline and architecture explanation.
- **`BENCHMARKS.md`**: Comprehensive evaluation scores, physical analysis, and figure catalog across all 10 standard test scenarios.
- **`TEACHERS.md`**: Profiles of the domain-expert teachers used in distillation.
- **`POLICY_BENCHMARK_ANSWERS.md`**: Detailed technical answers to the policy evaluation checklist.
- **`deploy.yaml`**: Hardware deployment configuration.

---

## The Two Core DRACO-X Models

We developed and benchmarked two main policy variants:

1. **DRACO-X Control** (`weights/draco_x_control_best.pt`):
   - **How it was trained**: Pure Reinforcement Learning (PPO) with Constraints as Terminations (CaT) and left-right mirror symmetry.
   - **Key Strengths**: Best high-speed tracking on flat ground (**65.42** score) and superior push recovery (**67.72** score).
   - **Total Benchmark Score**: **42.102**

2. **DRACO-X Combine** (`weights/draco_x_combine_best.pt`):
   - **How it was trained**: Multi-Teacher Distillation (DAgger). It learns from four specialized teachers (sprint, curb-climbing, ice traction, and rough terrain).
   - **Key Strengths**: Excels when carrying heavy shifting payloads (**81.43** score) and on slippery ice surfaces (**51.07** score).
   - **Total Benchmark Score**: **41.158**

---

## Architecture at a Glance

The control policy runs at **50 Hz** (every 20 ms):

```mermaid
flowchart LR
    A["Sensors & IMU (50 Hz)"] --> B["Observation Buffer (6 timesteps)"]
    B --> C["Actor MLP (512-256-128)"]
    C --> D["Leg Position Targets (12 joints)"]
    C --> E["Wheel Velocity Targets (4 wheels)"]
    D --> F["DHAV-Hy Robot"]
    E --> F
```

- **Input**: 6 consecutive observation frames (60 numbers each = 360 values total). This includes base velocity, gyro readings, gravity direction, joint angles, joint speeds, and previous actions.
- **Neural Network**: A lightweight Multilayer Perceptron (MLP) with layers of size 512, 256, and 128 using ELU activations.
- **Output**: 16 actions (12 leg joint position targets + 4 wheel velocity commands).
- **Execution Time**: **0.22 ms** on onboard hardware (Raspberry Pi 5 / Jetson Orin Nano).

---

## Reward Architecture & Decomposition

The DRACO-X reward function is engineered strictly according to **Section 1.1** and **Section 6** of the official *Policy Benchmark* specification. It is built on three core design principles:

1. **Metric Alignment (The 60–80% Rule)**: Tracking terms constitute **79.6%** of total positive reward mass, and no single penalty exceeds **12.5%** of tracking. This guarantees the policy gradient continuously drives forward velocity and prevents the "policy freezing" (lazy robot) failure mode.
2. **Hybrid Wheeled-Leg Dynamics**: Uses an **adaptive velocity kernel width** $\sigma(v_x^*) = 0.25(1 + |v_x^*|)$ to eliminate high-speed vanishing gradients, dynamic **motorcycle roll-banking** ($\phi = \arctan(a_y / g)$) to prevent high-speed rollover in turns, and an anticipatory **pitch-back squat** to unweight front wheels over 10 cm curbs.
3. **Sim-to-Real Wear Prevention**: Penalizes both the **first difference** (action rate) and **second difference** (action jerk/acceleration) of the neural network outputs, eliminating 50 Hz CAN bus chatter, planetary gear tooth stripping, and chassis resonance.

### Decomposition of the 5 Reward Groups

| # | Reward Group | Specific Terms & Mathematical Form | Weight | What It Teaches & Physical Role |
| :-: | :--- | :--- | :---: | :--- |
| **1** | **Tracking** *(Dominant)* | • Forward velocity exponential kernel: $\exp\left(-\frac{\|v_x - v_x^*\|^2}{0.25(1 + \|v_x^*\|)}\right)$<br>• Forward velocity linear bonus: $\min(v_x, v_x^*)$<br>• Lateral velocity tracking (exponential kernel & linear bonus)<br>• 1-second planar velocity moving average<br>• Yaw rate tracking: $\exp\left(-\frac{\|\omega_z - \omega_z^*\|^2}{0.25}\right)$<br>• Heading progress along commanded direction: $\Delta \mathbf{x} \cdot \hat{\mathbf{v}}^*$ | $+1.0$<br>$+0.3$<br>$+1.0 / +0.3$<br>$+0.5$<br>$+1.0$<br>$+1.0$ | **Follow commands strictly.** Linear terms provide continuous acceleration drive; exponential kernels hone steady-state precision at full speed ($3.4\text{ m/s}$). |
| **2** | **Body Stability** | • Vertical linear velocity: $-\|v_z\|^2$<br>• Pitch & roll angular rates: $-\|\omega_x\|^2 - \|\omega_y\|^2$<br>• Orientation gravity alignment: $-\|\mathbf{g}_{\text{projected}} - [0, 0, -1]^T\|^2$<br>• Nominal chassis ground clearance: $-\|z_{\text{chassis}} - h_{\text{nominal}}\|^2$ | $-2.0$<br>$-0.05$<br>$-2.5$<br>$-5.0$ | **Maintain a level, stable chassis.** Suppresses vertical bouncing and prevents the chassis from bottoming out on the ground. |
| **3** | **Effort & Smoothness** | • Leg joint torques: $-\sum \|\tau_i\|^2$<br>• First action difference (Action Rate): $-\|a_t - a_{t-1}\|^2$<br>• Second action difference (Action Jerk): $-\|a_t - 2a_{t-1} + a_{t-2}\|^2$<br>• Wheel action rate: $-\|\Delta a_{\text{wheel}}\|^2$<br>• Mechanical power dissipation: $-\sum \max(0, \tau_i \cdot \omega_i)$<br>• High-speed foot collision force | $-2 \times 10^{-5}$<br>$-0.08$<br>$-0.04$<br>$-0.01$<br>$-5 \times 10^{-5}$<br>$-2 \times 10^{-5}$ | **Actuator longevity & zero chatter.** First difference stops rapid CAN bus jitter; second difference stops torque jerkiness ($\dot{\tau}$) that strips gearbox teeth. |
| **4** | **Contact Pattern** | • Wheel airborne penalty: $-\sum \mathbb{I}(\text{contact}_i = 0)$<br>• Touchdown impact count<br>• Soft landing impact velocity | $-1.0$<br>$-0.005$<br>$-2 \times 10^{-3}$ | **Keep all four wheels on the ground.** Suppresses unnecessary jumping so the robot rolls with maximum traction and high energy efficiency. |
| **5** | **Posture & Safety** | • Hip adduction/abduction deviation from neutral<br>• Leg joint default stance deviation<br>• Standstill penalty when command is zero<br>• Motion perpendicular to command<br>• Joint soft limit encroachment barrier<br>• Hard episode termination if body tilt $> 70^\circ$ | $-0.1$<br>$-0.5$<br>$-0.5$<br>$-0.5$<br>$-1.0$<br>**Hard Done** | **Enforce upright quadruped form.** Prevents splayed knees, link self-collision, and catastrophic rollover crashes. |

---

## Performance Summary (All 10 Scenarios)

Evaluated in the official MuJoCo environment suite on 10 frozen test tracks:

| Scenario | DRACO-X Control | DRACO-X Combine | Best Performer |
| :--- | :---: | :---: | :--- |
| Flat Speed Sweep | 45.37 | **45.68** | Combine |
| Flat Tracking (3.4 m/s) | **65.42** | 62.05 | Control |
| Rough Terrain (5cm) | **75.86** | 36.96 | Control |
| Rough Terrain (10cm) | **29.14** | 19.65 | Control |
| Step Climbing (10cm) | **1.82** | 1.55 | Control |
| Incline Slopes (15°) | 23.79 | **35.08** | Combine |
| Push Recovery (Impulse) | **67.72** | 66.18 | Control |
| Payload Shift (+10 kg) | 72.12 | **81.43** | Combine |
| Slippery Ice (Low Friction) | 28.19 | **51.07** | Combine |
| Mixed Obstacle Course | 11.59 | **11.94** | Combine |
| **Total Benchmark Score** | **42.102** | **41.158** | **Both High-Performing** |

*(For complete technical details, 100m sprint dash data, stress sweeps, and figure breakdowns, refer to [`BENCHMARKS.md`](BENCHMARKS.md) and [`POLICY_BENCHMARK_ANSWERS.md`](POLICY_BENCHMARK_ANSWERS.md)).*

---

## Quick Start: Running a Trained Model

```python
import torch

# Load the policy
policy = torch.jit.load("weights/draco_x_control_best.pt")
policy.eval()

# Example: pass an observation tensor of shape (batch_size, 360)
obs = torch.zeros((1, 360))
with torch.no_grad():
    actions = policy(obs)

print("Generated joint & wheel commands:", actions.shape)  # torch.Size([1, 16])
```

---

## Video Highlights

All recorded videos can be found in the `videos/` folder:
- **`videos/draco_control_dash_3.4mps.mp4`**: High-speed flat sprint at 3.4 m/s (chassis tilt only 1.6°).
- **`videos/draco_combine_slippery_ice_3.4mps.mp4`**: Maintaining balance and traction on near-zero friction ice.
- **`videos/draco_control_grass_3.4mps.mp4`**: Traversing uneven grass and ground perturbations.
- **`videos/draco_combine_ramp_climb_3.4mps.mp4`**: Ascending steep inclines smoothly.

---

## Citation & Contact

Created by the DRACO-X Development Team at **energy&dust** (https://github.com/energy-dust).

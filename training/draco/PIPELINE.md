# DRACO-X: Training & Distillation Pipeline

This guide explains how DRACO-X policies are trained and distilled from scratch.

---

## 1. High-Level Pipeline Overview

DRACO-X uses a two-pronged training strategy:

```mermaid
flowchart TD
    subgraph TrackA["Track A: Direct RL (DRACO-X Control)"]
        A1["DHAV-Hy MuJoCo Sim"] --> A2["PPO with CaT Constraints"]
        A2 --> A3["Bilateral Mirror Symmetry"]
        A3 --> A4["Model: draco_x_control_best.pt"]
    end

    subgraph TrackB["Track B: Teacher Distillation (DRACO-X Combine)"]
        B1["4 Specialized Teacher Policies"] --> B2["DAgger Student Rollout"]
        B2 --> B3["Cross-Teacher Knowledge Fusing"]
        B3 --> B4["Model: draco_x_combine_best.pt"]
    end
```

---

## 2. Track A: Direct RL (DRACO-X Control)

DRACO-X Control is trained using Proximal Policy Optimization (PPO) enhanced with two key techniques:

### A. Constraints as Terminations (CaT)
- Standard RL uses soft reward penalties when constraints are violated. Often, policies learn to accept small penalties to maximize speed, resulting in unsafe behavior.
- **CaT Approach**: Instead of penalties, severe violations (such as excessive body tilt $> 34^\circ$, knee hyperextension, or motor overheating) are treated as stochastic early terminations. This teaches the policy to naturally avoid boundary conditions.

### B. Bilateral Mirror Symmetry
- Locomotion is inherently symmetric: running forward or recovering from a left tilt uses mirror-image actions compared to a right tilt.
- During training, every observation is mirrored across the sagittal plane:
  $$\mathcal{L}_{\text{sym}} = \| \pi(S_{\text{obs}} o) - S_{\text{act}} \pi(o) \|^2$$
- This doubles effective sample efficiency and eliminates left/right steering bias.

---

## 3. Track B: Multi-Teacher Distillation (DRACO-X Combine)

Training a single policy to be world-class at both high-speed sprinting and rugged rock-climbing is challenging. DRACO-X Combine solves this by distilling 4 domain-expert teachers:

```mermaid
flowchart LR
    T1["Sprint Specialist"] --> DAgger["DAgger Student Aggregator"]
    T2["Curb Specialist"] --> DAgger
    T3["Ice Specialist"] --> DAgger
    T4["Rough Terrain Specialist"] --> DAgger
    DAgger --> Student["Unified Student MLP"]
```

### The DAgger (Dataset Aggregation) Algorithm
1. **Rollout**: The student policy interacts with the environment and gathers trajectories.
2. **Teacher Querying**: At each step, the relevant specialist teacher evaluates the student's observation and provides the optimal action $a_{\text{teacher}}$.
3. **Loss Minimization**: The student's weights are updated using a combined imitation loss:
   $$\mathcal{L}_{\text{DAgger}} = \| \pi_{\text{student}}(o) - a_{\text{teacher}} \|^2 + \lambda_{\text{smooth}} \| a_t - a_{t-1} \|^2$$
4. **Iterative Refinement**: Over multiple rounds, the student learns to handle situations encountered across all 4 domains.

---

## 4. Hardware Action Contract

The policy outputs 16 continuous action values in $[-1, 1]$:
- **Joints 0-11 (Legs)**: Converted to desired joint angles:
  $$q^* = q_{\text{default}} + 0.25 \cdot a_i$$
  Torque is computed via PD control: $\tau = K_p(q^* - q) - K_d \dot{q}$.
- **Joints 12-15 (Wheels)**: Converted to desired wheel angular velocity:
  $$\omega^* = 5.0 \cdot a_i \quad (\text{clipped to } [-45, +45] \text{ rad/s})$$
  Torque is computed via velocity damping: $\tau = K_d(\omega^* - \dot{q})$.

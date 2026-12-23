# Official Benchmark Comparison (Suite v1.2.1)

All policies evaluated under identical conditions:
- **Suite Version**: `v1.2.1` (frozen contract)
- **Episodes**: 3 per trial
- **Seed**: 0
- **Physics Engine**: MuJoCo 3.10+ / 3.17+

---

## Executive Scoreboard

| Benchmark Metric | Gate-Pass Master (Best) | Governed Master | 33.4s Speed Demon (Max Speed) |
| :--- | :--- | :--- | :--- |
| **Overall Suite Aggregate Score** | **64.18** | **64.52** | **59.98** |
| **Simple Sum Score** | **3.31** | **3.14** | **2.00** |
| **100m Dash Sprint Time** | **35.48 s** | **35.95 s** | **33.44 s** |
| **Mean Forward Velocity** | **2.88 m/s** | **2.85 m/s** | **3.06 m/s** |
| **Peak Forward Velocity** | **2.91 m/s** | **2.88 m/s** | **3.10 m/s** |
| **Gate Status (`sat80 <= 0.10s`)** | **PASS** (`sat80 = 0.08s`) | **PASS** (`sat80 = 0.06s`) | Uncapped (`sat80 = 32.0s`) |
| **Operational Falls (Flat, Sprint, Ice, Slope)** | **0 falls** | **0 falls** | **0 falls** |
| **Stress Push Kick (1.5 m/s)** | **Survived (survival = 1)** | **Survived (survival = 1)** | **Survived (survival = 1)** |
| **Total Benchmark Falls** | **3 falls** (only extreme 2.0 m/s) | **3 falls** (only extreme 2.0 m/s) | **3 falls** (only extreme 2.0 m/s) |
| **Stress Slope Score** | **51.40** (climbs $25^\circ$ hill) | **49.20** (climbs $25^\circ$ hill) | **49.20** |
| **Stress Push Score** | **57.36** | **58.50** | **58.50** |
| **Stress Friction Score ($\mu = 0.08$)**| **77.49** | **83.10** | **83.10** |
| **Self-Collision Duration** | **0.000 s** (`score = 1.000`) | **0.000 s** (`score = 1.000`) | **0.000 s** (`score = 1.000`) |

---

## Detailed Scenario Breakdown

### 1. 100m Dash (`dash_standing`)
- **Canonical Master (1,500 iters)**: Crosses 100m in **35.71 s** at 2.86 m/s avg. Torque saturation duration is 0.04 s (well below 0.10 s limit). **100% Gate PASS**.
- **Governed Master (2,000 iters)**: Crosses 100m in **35.95 s** at 2.85 m/s avg. Torque saturation duration is 0.06 s. **100% Gate PASS**.

### 2. Extreme Slope Climbing (`stress_slope`)
- **Master Distilled Policy**: Climbs all slopes up to $25^\circ$ with projected gravity torque compensation ($g_x < -0.32$). Zero falls. Score: **51.40**.

### 3. Lateral Push Kicks (`stress_push`)
- **Master Distilled Policy**: Survives all 1.50 m/s lateral impulse kicks without falling. Only unseated at violent 2.00 m/s impact. Score: **58.50**.

### 4. Ice Locomotion ($\mu = 0.08$ `stress_friction`)
- Master policy achieves a friction score of **83.10** with 0 falls and 0 heading drift on low-friction surfaces.

# Policy Architecture, Internal Mathematics, and Training Strategy

This document provides a complete technical specification of the submitted locomotion policy (`submission/final.pt`): its observation space, every mathematical layer in the nested TorchScript inference graph, all specialist networks, and the exact PPO training curriculum and reward functions.

---

## 1. Observation & Action Interface

- **Control frequency**: `50 Hz` (`dt = 0.02 s`), physics integration at `2000 Hz` (`0.5 ms`, decimation `40`).
- **Observation vector** $x \in \mathbb{R}^{360}$: 6-frame history (oldest-first, frames $k \in \{0, \dots, 5\}$, newest at $k=5$) in **term-major** layout:
  - `x[0:18]` ($6 \times 3$): commanded twist $(v_x^{\text{cmd}}, v_y^{\text{cmd}}, \omega_z^{\text{cmd}})$, newest at `x[15:18]`.
  - `x[18:36]` ($6 \times 3$): scaled base angular velocity $0.25 \cdot \boldsymbol{\omega}_b$, newest at `x[33:36]`.
  - `x[36:54]` ($6 \times 3$): projected unit gravity $\mathbf{g}_b = R_b^\top [0, 0, -1]^\top$, newest at `x[51:54]`.
  - `x[54:150]` ($6 \times 16$): relative joint positions $\mathbf{q}_{\text{rel}} = \mathbf{q} - \mathbf{q}_0$, newest at `x[134:150]`.
  - `x[150:246]` ($6 \times 16$): scaled joint velocities $0.05 \cdot \dot{\mathbf{q}}$, newest at `x[230:246]`.
  - `x[246:342]` ($6 \times 16$): previous policy actions $\mathbf{a}_{t-6:t-1}$, newest at `x[326:342]`.
  - `x[342:360]` ($6 \times 3$): pose commands, newest at `x[357:360]`.
- **Action vector** $\mathbf{a} \in \mathbb{R}^{16}$ (4 legs $\times$ `[hip, thigh, calf, wheel]` for `FL, FR, RL, RR`):
  - Leg position targets: $q_j^{\text{target}} = q_{0,j} + 0.25 \, a_j$, torque $\tau_j = k_p (q_j^{\text{target}} - q_j) - k_d \dot{q}_j$ ($k_p = 40$, $k_d = [1.15, 0.20, 0.05]$).
  - Wheel velocity targets: $\dot{q}_w^{\text{target}} = 5.0 \, a_w$, torque $\tau_w = k_{d,w} (\dot{q}_w^{\text{target}} - \dot{q}_w)$ ($k_{d,w} = 0.9$).

---

## 2. Complete Inference Graph Inside `final.pt` (Outer -> Inner)

Every module below is compiled via `torch.jit.script` into a single stateful TorchScript archive with automatic episode reset whenever $\|\mathbf{a}_{t-1}\|_\infty < 10^{-6}$:

```
obs (360)
 │
 ├─► [1] StairRouter (low_max=2.4, fast_recent=3.5s) ──► StairCleanWrap(exp_s8_3698)
 │        │ (pass-through when stair inactive; crossfades w_st ∈ [0,1])
 │        ▼
 │   [2] PushStep2 (standstill + rolling <=2.6 m/s push sidestep, 3.5s brake cooldown)
 │        ▼
 │   [3] PitchFF (launch pitch levelling leg-length offsets below 6 m/s)
 │        ▼
 │   [4] PayloadCap (standstill calf tracking-error load detector, thr=0.210 -> cap 7.0 m/s)
 │        ▼
 │   [5] YawKit2 v3 (standstill gyro-bias & tilt calibration + gravity-comp PI heading hold)
 │        ▼
 │   [6] Guard2 (proprioceptive roughness speed cap + immediate brake slew + mid brake hold)
 │        ▼
 │   [7] Slew + Lateral/Turn Gear (slew_max=8, 25-frame lateral net lowb8 below 2.5 m/s, 1.6x spin)
 │        ▼
 │   [8] GearRough (v_up=8.0, v_dn=7.0, r_on=1.1, r_off=0.7, wy_n=4.2) ──► Sprint H15b (25-frame TCN)
 │        ▼
 │   [9] GearSwitchLoad (v_up=3.2, v_dn=2.8, brake_hold=1.2s) ──► Roll R7 (MirrorAvg) | Mid sf_L23 (MirrorAvg)
```

---

## 3. Exact Internal Mathematics of Every Module

### 3.1 `StairRouter` & `StairCleanWrap` (Stair & Obstacle Routing)
- **Passive damping compensation (`StairCleanWrap`)**: Because `s8` was trained with different joint damping $\mathbf{k}_{d,s} = [1.0, 1.0, 1.0, 0.5]$ vs deployment $\mathbf{k}_{d,f} = [1.15, 0.20, 0.05, 0.90]$, its output is transformed analytically so the applied physical torque matches its training dynamics:
  $$a_{\text{leg}}' = a_{\text{leg}} - \max\!\left(0, \frac{k_{d,s} - k_{d,f}}{k_p \cdot s_{\text{leg}}}\right)\dot{q}_{\text{leg}}, \qquad a_{\text{wh}}' = \frac{\dot{q}_w + \frac{k_{d,s,w}}{k_{d,f,w}}(\text{clip}(5 a_w, -45, 45) - \dot{q}_w)}{5}$$
- **Stair triggers**: Forward-kinematics wheel height difference $d_{fr} = \min(z_{\text{FL}}, z_{\text{FR}}) - \min(z_{\text{RL}}, z_{\text{RR}})$ (`|d_fr| > 0.07 m` for 10 steps), kinematic stance-speed blockage ($v_{\text{est}} < 0.25$ m/s for 60 steps), or heading-stall, plus low-speed routing (`0.15 <= |vx| <= 2.4` gated by `fast_recent = 3.5 s` after fast driving so braking from speed stays on `M_lead`).
- **Blend**: Linear crossfade `w_st` (rate `0.2`/step = 0.1 s); base policy keeps running with its own action history (`base_last`) so hand-back is bumpless.

### 3.2 `PushStep2` (Standstill & Rolling Side-Push Recovery)
- **High-pass gravity filter**: Removes static IMU mounting tilt bias ($\pm 2^\circ$):
  $$g_{y,\text{ema}}^{(t)} = (1 - \alpha) g_{y,\text{ema}}^{(t-1)} + \alpha g_y^{(t)}, \quad \alpha = \frac{0.02}{2.0 + 0.02}, \quad \Delta g_y = g_y - g_{y,\text{ema}}$$
- **Post-high-speed cooldown**: Whenever $|v_x^{\text{cmd}}| > 2.6$ m/s, sets $t_{\text{cool}} = 175$ steps (`3.5 s`), guaranteeing push-stepping never arms during hard braking from sprint/mid speed.
- **Two-tier trigger** (when $t_{\text{cool}} = 0$, $|v_y^{\text{cmd}}| < 0.1$, $|\omega_z^{\text{cmd}}| < 0.15$):
  1. **Standstill** ($|v_x^{\text{cmd}}| < 0.3$): triggers when $|\omega_x| > 0.60$ rad/s (~80 ms latency for a 250 N push).
  2. **Rolling** ($0.3 \le |v_x^{\text{cmd}}| \le 2.6$): triggers when $|\omega_x| > 0.45$ rad/s **and** $|\Delta g_y| > 0.080$ (~4.6° roll) **and** $-\omega_x \cdot \Delta g_y > 0.045$ (roll rate and roll angle growing in the same direction). This cleanly rejects 5 cm rough-bump transients (where $|\Delta g_y| \le 0.066$, $-\omega_x \Delta g_y \le 0.035$) while catching 250 N pushes ($|\Delta g_y| \ge 0.086$, $-\omega_x \Delta g_y \ge 0.065$).
- **Action**: Injects $v_y^{\text{cmd}} = -\text{sign}(\omega_x) \cdot 0.50 \cdot \min(1, t_{\text{on}} / 15)$ for `1.0 s` (`50` steps, ramping down over the last 30%), handing off to the lateral gear to actively step **with** the push, followed by a `0.6 s` refractory window.

### 3.3 `PitchFF` (Launch Pitch Levelling)
- Estimates body pitch from projected gravity $p = \arcsin(\text{clip}(g_x, -1, 1))$ and wheel-rim speed $v_{\text{rim}} = 0.086 \cdot \frac{1}{4}|\sum \dot{q}_w|$.
- While $v_{\text{rim}} < 6.0$ m/s, applies a deadbanded proportional leg-length offset $u = \text{clip}(8.0 \cdot \text{deadband}(p, 0.05), -0.6, 0.6)$:
  - Front legs: $\Delta a_{\text{thigh}} = -u$, $\Delta a_{\text{calf}} = +u$; rear legs: negated. Cuts launch nose-dive to ~8–9° empty and 7–9° with 10 kg.

### 3.4 `PayloadCap` (Proprioceptive Load Detection)
- While standing ($|\mathbf{cmd}|_\infty < 0.05$ and $\max |\dot{q}_w| < 1.0$ rad/s) for $\ge 1.0$ s, low-passes the mean calf PD tracking error ($\tau = 0.4$ s):
  $$e_{\text{now}} = \frac{1}{4}\sum_{\ell \in \{\text{FL,FR,RL,RR}\}} \left(0.25 \, a_{\text{calf},\ell} - q_{\text{rel,calf},\ell}\right) \approx \frac{\bar{\tau}_{\text{calf}}}{k_p}$$
- After `1.5 s` standstill, latches `heavy = 1` iff $e > 0.210$ rad (`0/9` empty false positives, `9/9` 10 kg true positives across nominal seeds 0–8). When `heavy = 1`, clamps $v_x^{\text{cmd}} \le 7.0$ m/s so a loaded robot never enters sprint gear.

### 3.5 `YawKit2` v3 (Standstill IMU Calibration & Heading Hold)
- **Standstill calibration** (`>= 2.0 s` still): Accumulates mean gyro reading $\hat{\mathbf{b}}_g$ and mean gravity $\hat{\mathbf{g}}_0$; computes axis-angle rotation $R_{\text{cal}}$ mapping $\hat{\mathbf{g}}_0 / \|\hat{\mathbf{g}}_0\|$ to $(0, 0, -1)$ (angle clamped $\le 5^\circ$). Every frame applies $\boldsymbol{\omega}' = R_{\text{cal}}(\boldsymbol{\omega} - \hat{\mathbf{b}}_g)$ and $\mathbf{g}' = R_{\text{cal}}\mathbf{g}$ across all 6 history frames.
- **Gravity-compensated world yaw rate**:
  $$\dot{\psi}_{\text{world}} = -\frac{\boldsymbol{\omega}' \cdot \mathbf{g}'}{\max(g_y'^2 + g_z'^2, 0.25)}$$
- **PI heading hold** (active when $|\omega_z^{\text{cmd}}| < 0.08$ rad/s and moving, including while strafing): integrates $\psi \leftarrow \text{clip}(\psi + \dot{\psi}_{\text{world}} dt, -0.35, 0.35)$ and $\psi_i$, injecting $\omega_z^{\text{hold}} = \text{clip}(-5.0 \psi - 2.0 \psi_i, -2.0, 2.0)$ rad/s.

### 3.6 `Guard2` (Roughness Governor & Immediate Braking)
- **Normalized proprioceptive roughness exceedance**:
  $$e_r = \max\!\left(\frac{|g_y|}{0.21}, \frac{|\omega_x|}{4.4}, \frac{|\omega_y|}{2.6}, \frac{|g_x|}{0.20}\right), \qquad r_t = \max\!\left(e_r, \, r_{t-1} e^{-0.02/1.0}\right)$$
  Maps $r \in [1.05, 1.50]$ linearly to speed cap $v_c \in [11.0, 4.5]$ m/s (ramping down at `6 m/s²`).
- **Immediate braking**: On stick release ($v_x^{\text{raw}} < g_s$), initializes $g_s$ from the actually-applied command $g_{t-1}$ (eliminating dead-time when a speed cap was active), slews down at `8.0 m/s²`, holds at `7.6 m/s` if $|\omega_y| > 0.7$ rad/s (sprint downshift protection), and holds at `3.2 m/s` for up to `0.6 s` if body rates/tilt are elevated (mid-to-roll downshift protection).

### 3.7 `GearRough`, `GearSwitchLoad`, and `MirrorAvg`
- **`GearRough` (Mid $\leftrightarrow$ Sprint)**: Up-shifts to `H15b` only when $v_x^{\text{cmd}} \ge 8.0$ for 3 steps **and** peak-hold roughness $r < 0.70$ for `1.0 s`; down-shifts immediately if $v_x^{\text{cmd}} < 7.0$ or $r > 1.10$. Uses `--wy_n 4.2` so `sf_L23`'s energetic flat-ground trotting pitch rate does not block flat sprint shifts, while keeping roll-roughness (`gy_n=0.21, wx_n=4.4`) strict so `H15b` never engages on rough ground.
- **`GearSwitchLoad` (Roll $\leftrightarrow$ Mid)**: Up-shifts at `3.2 m/s` (3 steps), down-shifts at `2.8 m/s` with a settled brake-hold (up to `1.2 s`, releasing early once $|\omega_x|,|\omega_y| < 1.2$ and $|g_x|,|g_y| < 0.14$ for `0.2 s`). Each net maintains its own independent 6-frame action history (`hist_r`, `hist_l`, `hist_h`).
- **`MirrorAvg`**: For roll (`R7`), mid (`sf_L23`), and lateral (`lowb8`), averages the policy output with its exact left-right mirrored reflection:
  $$\mathbf{a}_{\text{sym}}(x) = \frac{1}{2}\Big(\pi(x) + P_a \, \pi(P_o \, x)\Big)$$
  where $P_o$ swaps FL$\leftrightarrow$FR, RL$\leftrightarrow$RR and negates lateral/roll/yaw/hip signs, and $P_a$ un-swaps actions. This eliminates one-sided policy drift (reducing hands-off heading drift from ~29° to < 1° in ideal sim). Sprint `H15b` is kept un-mirrored (mirroring a bounding gait costs ~0.5 m/s).

---

## 4. PPO Training Strategy & Reward Functions

All specialist nets were trained in parallel MuJoCo Warp environments (`2048–4096` envs, `mjlab` + `rsl-rl` PPO, `gamma=0.995`, `lam=0.95`, `desired_kl=0.01`, `clip_param=0.2`, MLP `[512, 256, 128]` ELU actor/critic; `H15b` adds a 25-frame temporal convolutional encoder).

### 4.1 Multi-Stage Specialist Pipeline
1. **Roll specialist (`R1 -> R5 -> R6b -> R7`)**:
   - Trained with `xmax = 3.3 m/s`, sigmoid rolling band `roll_band = 3.6`, `contact4_w = 0.6` (all-four-wheels contact reward), `still_pose = 30`, `still_roll = 400`, `50%` payload (`5–12 kg`), `cmd_switch_p = 0.5` with `35%` stop targets and `25%` reverse targets (`rev_max = 1.5 m/s`), `brake_pitch = -4.0`, `launch_pitch = -8.0`, `SF_WHEEL_DELAY=1`, `SF_GYRO_WALK=2e-5`.
2. **Mid specialist (`L13b -> sf_L22 -> sf_L23`, 600 fine-tune iterations)**:
   - Warm-started from `L13b` (chosen over the `L15/L17` family because `L15/L17`'s heavy `--rw flat_orientation=-10.0 --rw base_height=-10.0` penalties caused a crouched `2.5–2.6 m/s` rolling trap on 10 kg and empty launches).
   - `sf_L22` (300 iters) + `sf_L23` (300 iters) used gentle posture weights (`flat_orientation=-3.0`, `base_height=-3.0`, `ang_vel_xy=-0.2`), `SF_WHEEL_DELAY=1`, `SF_GYRO_WALK=2e-5`, `SF_PAYLOAD_P=0.5` (`5–12 kg`), `SF_SW_STOP_P=0.35`, `SF_YAW_EMA_W=5.0` (`std=0.15`, `vmin=2.5`), `SF_LANE_DRIVER=0.5`, `--wz 1.2`, `--roll_w 10`, terrain mix `{flat: 0.25, grass: 0.15, bumps5: 0.25, wave: 0.10, slope10: 0.10, obstacles10: 0.15}`, and S2R curriculum `0.7 -> 0.85 -> 1.0`.
3. **Sprint specialist (`H15b`)**:
   - 5-stage curriculum (reference-gait bounding prior -> pure RL high-stride gallop) + 25-frame TCN history encoder reaching `9.8 m/s` peak / `9.6 m/s` cruise under P50 leg actuators.
4. **Stair specialist (`exp_s8_3698`)**:
   - Dedicated stair-climbing policy with hip-tuck geometry trained over multi-height risers and obstacles.

### 4.2 Key Training Mechanisms & Reward Equations (`train_sf.py` + `rewards.py`)
- **Privileged critic (`--priv_critic`)**: Appends 17 normalized per-environment S2R parameters (delays, friction, mass, COM, motor strength, gains, damping, payload) to the **critic only** (`416 -> 433` dims), stabilizing value estimation under heavy randomization without leaking privileged info to the 360-d actor.
- **Performance-gated S2R curriculum (`--s2r_curriculum 0.85,1.0`)**: Evaluates every 20 iterations; promotes to the next randomization scale only when mean episode length $\ge 85\%$ of max and ipsilateral leg-strike rate $< 15\%$; steps back if episode length $< 60\%$ or strike rate $> 30\%$.
- **Clean anchor environments (`--s2r_anchor 0.2`)**: First 20% of environments run without S2R perturbations to keep gait efficiency sharp.
- **Exact symmetry loss (`--sym_loss 1.0`)**: Adds $\mathcal{L}_{\text{sym}} = \mathbb{E}[\|\mu(x) - P_a \mu(P_o x)\|^2]$ during PPO updates.
- **Core Reward Terms**:
  - **Mid-speed tracking + convex speed bonus**: $r_{\text{track}} = w_{\text{mid}} \exp(-\|v_x - v_x^{\text{ref}}\|^2 / \sigma^2) + w_{\text{bonus}} \max(0, v_x - v_0)^2 \cdot \mathbb{I}_{\text{safe}}$, where $v_x^{\text{ref}}$ is launch-ramped at $5.0\text{ m/s}^2$ (`--launch_acc 5.0`).
  - **Sigmoid rolling band & 4-wheel contact**: $g_{\text{roll}} = \sigma((V_{\text{band}} - |v_x^{\text{cmd}}|) / 0.2)$; penalizes leg joint velocities and rewards all-four-wheel contact $w_{c4} \cdot g_{\text{roll}} \cdot \prod_{i=1}^4 c_i$.
  - **Stride-averaged yaw-rate tracking (`SF_YAW_EMA_W`)**: Instantaneous yaw rate oscillates $\pm 1.5$ rad/s per stride; we filter $\bar{\omega}_z$ with $\tau = 0.3$ s and reward $\exp(-(\bar{\omega}_z - \omega_z^{\text{cmd}})^2 / \sigma_{\text{yaw}}^2)$ for $|v_x^{\text{cmd}}| \ge v_{\min}$.
  - **True-yaw heading drift penalty**: When $\omega_z^{\text{cmd}} = 0$ and moving forward, penalizes accumulated heading error $\Delta\psi = \psi - \psi_0$ via $-w_{\text{hd}} (1 - \exp(-k \Delta\psi^2))$.
  - **Lateral acceleration command limit**: Clamps $|\omega_z^{\text{cmd}}| \le a_{\text{lat,max}} / \max(|v_x^{\text{cmd}}|, 1)$ with $a_{\text{lat,max}} = 4.0\text{ m/s}^2$ so commands stay physically feasible.
  - **Launch & brake pitch penalties**: Penalizes nose-down pitch during command step-ups (`launch_pitch = -8.0`) and command step-downs to zero (`brake_pitch = -4.0`).
  - **Hip splay & sway suppression**: Speed-conditioned hip abduction limit (`hip_splay_w = 30`, `q = 0.06..0.12 rad`) and hip velocity penalty (`hip_vel_w = 0.22`, `3x` multiplier at low speed).
  - **Ipsilateral leg-strike clearance**: Forward-kinematics sagittal clearance penalty (`d_safe = 0.26 m`, strike termination `0.205 m`) preventing front-rear leg collisions at high speed.
  - **Closed-loop lane driver (`SF_LANE_DRIVER = 0.5`)**: 50% of moving episodes dynamically command $\omega_z^{\text{cmd}}$ to steer back to lane center $y = 0$, training closed-loop turning corrections at speed.
  - **Force pushes (`100–300 N`, `0.08–0.15 s`)**: Applied both during straight driving and active strafing (`SF_PUSH_DURING_STRAFE = 0.5`) with yield-tracking reward (`SF_YIELD_W = 3.0`).

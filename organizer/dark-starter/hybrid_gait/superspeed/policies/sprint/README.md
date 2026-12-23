# Sprint network: 9+ m/s gallop (`t27_gallop_s5_9plus/model_999`)

How the sprint network was trained, and why it is fast. This is the technical report of the 5-stage physics-guided Imitation-Relaxation RL (IRRL) pipeline and blind proprioceptive afterburner architecture (`v3d`) that broke past the 7.28–7.48 m/s locomotion plateau to **9.086 m/s dash peak** (**9.055 m/s** open-loop peak, **8.567 m/s** true sustained CoM velocity, **13.87 s** median 100 m dash) while passing **245/245** full-envelope verification runs with **0 falls** and **0 self-collisions**.

---

## 1. Executive Summary & Campaign Progression

All evaluation numbers below are measured in the exact **0.5 ms RK4 + elliptic friction cone + BLDC torque-speed droop** evaluator (`copykit.orgsim`, zero privileged state, stock deploy PD gains `kp=40`, `kd=[1.15, 0.20, 0.05, 0.90]` unless noted).

> The composite row (`f3_afterburner v3d`) in the table below is the **first** composite (v1 switch). The released
> composite is v3 (`final/final.pt`): same four networks, new switching. Its numbers and the full switching logic are
> in the release `README.md`.

| Stage / Policy | Architecture | Peak `vx` (m/s) | True CoM Mean (m/s) | 100 m Dash (s) | Base `z` (m) | Hip `q` Range (rad) | Min SC Clr (mm) | Falls / SC | Key Milestone |
|---|---|---:|---:|---:|---:|---|---:|---|---|
| `F3v11` (prior baseline) | CPG + MLP + lunge | 7.280 (`7.5`) | 6.521 | 16.04 | 0.484 | `[-0.28, +0.28]` | 91.3 | 0 / 0 | Prior benchmark submission |
| `F3v13` (prior best) | CPG + MLP + lunge | 7.460 (`7.5`, 6-win) | 6.560 | 15.95 | 0.483 | `[-0.28, +0.28]` | 86.0 | 0/358 / 0 | Fine-tuned CPG + extended lunge |
| `t26_scratch5/1900` | Plain MLP (`wheel_kd=0.311`) | 7.233 (`7.5`) | 6.833 | 15.40 | 0.501 | `[-0.26, +0.21]` | 74.2 | 0 / 0 | Pure-RL proof (non-stock `wheel_kd`) |
| **`t27_gallop_s1/899`** | Plain MLP (`wheel_kd=0.90`) | 7.942 (`9.0`) | 7.491 | 14.34 (`7.5`) | 0.322 | `[-0.76, +0.82]` | +6.49 (`9.0`) / -0.97 (`7.5`) | 0 / 0 (`9.0`), 20 (`7.5`) | Single-run IRRL gallop breaks 7.48 m/s |
| **`t27_gallop_s2/999`** | Plain MLP (`wheel_kd=0.90`) | 8.688 (`10.0`) | 8.148 (`9.5`) | 13.66 (`7.5`) | 0.333 | `[-0.91, +0.92]` | 9.64 | 0/27 / **0** | `fk_ipsilateral_strike` + wheel pre-spin |
| **`t27_gallop_s3_upright/799`** | Plain MLP (`wheel_kd=0.90`) | 8.812 (`10.0`) | 8.301 | 13.74 (`7.5`) | 0.366 | `[-0.67, +0.73]` | 16.07 | 0/27 / **0** | Hips pulled inside `±0.838` stops, `+33 mm` `z` |
| **`t27_gallop_s4_9ms/999`** | Plain MLP (`wheel_kd=0.90`) | 8.941 (`10.5`) | 8.433 | 13.78 (`7.5`) | 0.383 | `[-0.56, +0.53]` | 0.00 (graze) | 0/33 / **0** | Symmetric straight hips, `100.3 m` in 13 s |
| **`t27_gallop_s5_9plus/999`** | Plain MLP (`wheel_kd=0.90`) | **9.064** (`10.5`) / **9.059** (`11.0`) | **8.567** | **12.73** (`11.0`, combined) / 13.62 (`7.5`) | **0.402** | `[-0.57, +0.60]` | **17.49–17.90** | 0/39 / **0** | **>9.0 m/s** upright (`z>=0.40 m`), smoothest CoM jerk (`304.6 m/s³`) |
| **`f3_afterburner v3d`** (final composite) | Blind proprioceptive `F3v13` + `s5/999` + `lateral` + `stair` | **9.086** (dash) / **9.055** (probe) | 8.567 (afterburner) | **13.87** (median, 6 runs) | 0.402 (sprint) | `[-0.57, +0.60]` | **17.49** | **0/245 / 0** | Full-envelope pass (`0/78` push, `0/30` switches, `0/40` field dash falls) |

**Files (paths relative to the release folder):**
- This network: `policies/sprint/final.pt` (TorchScript, what the composite loads), `policies/sprint/final_weights.pt`
  (the PPO checkpoint `model_999.pt` of stage 5, actor and critic), `deploy.yaml`, `agent.yaml`
- Trainer: `training/train_highstride.py` (needs the private training package, see `training/README.md`)
- Reference gait generator and its verified gaits: `training/ref_gaits_8p5ms.py`, `training/ref_gaits_8p5ms.npz`
- Per-stage run settings: `training/stages/<stage>/agent.yaml`, `deploy.yaml`
- How this network is switched in and out of the composite: `README.md` at the release root

---

## 2. Why Previous Policies Plateaued & First-Principles Physics of 9+ m/s

A steady-state MuJoCo biomechanics audit (3–8 s window, exact 0.5 ms RK4 physics) of `F3v11`, `F3v13`, and `t26_scratch5` revealed **four concrete physical bottlenecks** trapping prior policies at 6.56–6.83 m/s true CoM speed (7.28–7.48 m/s body peak):

### 2.1 The Wheel Rolling Limit & BLDC Back-EMF Cliff
Each wheel ($R = 0.086\text{ m}$) is driven by a DC motor with stall torque $\tau_{\text{stall}} = 14\text{ N}\cdot\text{m}$ and no-load speed $\omega_{\text{nl}} = 45.0\text{ rad/s}$:
$$\tau_{\max}(\omega) = \tau_{\text{stall}}\left(1 - \frac{\omega}{\omega_{\text{nl}}}\right), \qquad \tau_{\text{passive}}(\omega) = 0.0339\,\omega + 0.2\text{ N}\cdot\text{m}$$
- At $\omega = 40.0\text{ rad/s}$ ($v_{\text{roll}} = \omega R = 3.44\text{ m/s}$), available motor torque ($+1.556\text{ N}\cdot\text{m}$) exactly cancels passive drag ($1.556\text{ N}\cdot\text{m}$) $\Rightarrow$ **0 N net wheel drag**.
- Above $\omega = 45.0\text{ rad/s}$ ($3.87\text{ m/s}$ effective rim speed), $\tau_{\max}(\omega) < 0$ creates a **hard back-EMF braking cliff** (`-49 N/wheel` at `4.5 m/s` effective roll, `-96 N/wheel` at `5.5 m/s`, `-201 N/wheel` at `7.74 m/s`).
- **Kinematic consequence:** To travel at $V_{\text{CoM}} > 8.5\text{ m/s}$ without triggering wheel back-EMF braking, the stance leg **must** retract its axle backward relative to the trunk at:
  $$v_{\text{axle,rel}} \le -(V_{\text{CoM}} - 3.6\text{ m/s}) \approx -4.5\text{ to }-5.5\text{ m/s}$$
  so the ground-relative rim speed stays $\le 40\text{ rad/s}$.

### 2.2 Severe Touchdown Wheel Under-Spin & Braking Loss
Prior pure-RL policies (`t26_scratch5` with `wheel_kd=0.311`) spun wheels to only `28.8 rad/s` (`2.47 m/s`) at touchdown (leaving `+0.97 m/s` of free wheel rolling unused). The resulting `+1.79 m/s` contact-patch slip caused **`-9.77 N` of braking force in the first 10 ms of stance**, destroying **72%** of its `+13.57 N` propulsive leg push-off.

### 2.3 Short, Slow Stance Leg Retraction & Knee-Stop Bounce
Both `F3v13` and `t26_scratch5` ran overly tall (`z = 0.483–0.515 m`), repeatedly bouncing off the `-0.86 rad` knee extension stop (`q_calf` up to `-0.77 rad`). This limited stance duration to `31–38 ms`, thigh sweep to only $\Delta q_{\text{thigh}} = +0.25\text{ to }+0.31\text{ rad}$, and stance thigh velocity to $+8.1\text{ to }+8.5\text{ rad/s}$ ($<45\%$ of $\omega_{\text{nl,thigh}} = 19.03\text{ rad/s}$), capping axle retraction at `v_axle_rel = -3.21 to -3.45 m/s`.

### 2.4 Calf Swing Saturation & Self-Collision Geometry
- The knee has a 2:1 gear reduction ($\tau_{\text{stall}} = 80\text{ N}\cdot\text{m}$, $\omega_{\text{nl,calf}} = 9.516\text{ rad/s}$). Prior policies spent `52–59%` of all steps above `0.8 v_nl` and `62–71%` torque-saturated during rapid swing recovery, while stance `dq_calf` was only `+2.2 to +3.4 rad/s`.
- **Self-collision geometry:** Hip-to-hip longitudinal span is `0.447 m` and wheel diameter is $2R = 0.172\text{ m}$. When a front leg sweeps rearward ($q_{\text{thigh}} \ge 1.2$) while the ipsilateral rear leg reaches forward ($q_{\text{thigh}} \le 0.4$) at $q_{\text{hip}} = 0$, `FL_wheel_collision | RL_wheel_collision` penetrates by up to `-54 mm`.

### 2.5 First-Principles Proof of >9.5 m/s Hardware Ceiling
Solving the exact MuJoCo single-leg Jacobian + BLDC torque-speed droop optimization at $F_z = 225\text{ N}$ with wheels rolling at `40 rad/s` (`3.44 m/s`, zero net drag) proved that the hardware supports **>9.5 m/s true CoM speed** well inside actuator limits:
- **8.5 m/s** ($v_{\text{ret}} = 5.06\text{ m/s}$): **`+95.8 N`** forward thrust (`q_th=0.70, q_cf=-1.04, dq_th=+10.1, dq_cf=+5.0 rad/s`)
- **9.0 m/s** ($v_{\text{ret}} = 5.56\text{ m/s}$): **`+89.8 N`** (`dq_th=+13.2, dq_cf=+4.1 rad/s`)
- **9.5 m/s** ($v_{\text{ret}} = 6.06\text{ m/s}$): **`+84.9 N`** (`dq_th=+13.3, dq_cf=+4.9 rad/s`)

---

## 3. Complete Training Pipeline (5-Stage IRRL + Curriculum)

### 3.1 Simulation & PPO Infrastructure
All 5 stages ran locally on a single 8 GB GPU (`1.18–1.59 GB` VRAM used, `3.14–3.29 s/iter`, ~52 min per 1000 iters) using `mjlab` + `rsl_rl` PPO (`training/train_highstride.py`):
- **Physics fidelity:** `dt = 0.001 s` (`decimation = 20`, `policy_dt = 0.02 s` = 50 Hz), `impratio = 100`, `iterations = 20`, infinite analytic plane (`--plane`, eliminating the 24 m tile world-edge cliff), `num_envs = 4096`, narrow evaluator-matched friction DR `{sliding: (0.7, 0.9), torsional: (0.015, 0.025), rolling: (0.008, 0.012)}`, `no_delay = True`, `condim = 6`.
- **PPO hyperparameters:** `num_steps_per_env = 24` (`98,304` transitions/iter), `num_learning_epochs = 5`, `num_mini_batches = 8`, `clip_param = 0.2`, `gamma = 0.995`, `lam = 0.95`, `desired_kl = 0.01`, `max_grad_norm = 1.0`, `schedule = "adaptive"`, `clip_actions = 100.0`, plain `MLPModel` `(512, 256, 128)` ELU for both actor and critic (`obs_normalization = False`).
- **Warm-start protocol (Stages 2–5):** `--full_warm` transfers **both** actor and critic weights from the previous stage's final checkpoint, resets the optimizer/iteration counter, clamps `std_param`, and freezes actor weights for `critic_warmup = 40` updates while the critic adapts to the updated reward scale (eliminating the iter-26 unfreeze collapse observed when warm-starting with a fresh critic at `lr=5e-4`).
- **Sprint-specialist environment (`--sprint_only`):** `rel_atcap_envs = 0.85`, `rel_standing_envs = 0.05`, `lin_vel_x = (0.0, xmax)`, `lin_vel_y = (-0.2, 0.2)`, `ang_vel_z = (-0.2, 0.2)`, `DARK_L_PROB = 0.25`, `DARK_L_VFRAC = 0.75`, `DARK_L_HOLD = 12.0 s`, `DARK_L_STOP_PROB = 0.0`, `DARK_ZERO_FRAC = 1.0` (nominal mass), `push_robot` disabled. This concentrates ~4x more gradient directly onto 8–11 m/s sprinting than the stock launch env.

### 3.2 Stage-1 Observable `(q, dq)` IRRL Reference Seeding
From `training/ref_gaits_8p5ms.py` + `training/ref_gaits_8p5ms.npz`, we used the MuJoCo-verified `transverse_gallop` $K=3$ $C^\infty$ Fourier reference gait (`freq = 2.90 Hz`, `duty = 0.19`, `v_target = 8.8 m/s`, `stride = 3.034 m`, `phase_offsets = [0.0, 0.14, 0.50, 0.64]`, `hip_bias = [+0.10, -0.10, -0.05, +0.05]`, `0` self-collision hits across 200 phase points, `min_clr = 37.3 mm`).
- **Why observable `(q, dq)` phase matching (`phase_free`) beat wall-clock phase (`clock`):** A stateless 6-frame MLP (`0.12 s` history) cannot observe an external episode clock; under `--ref_mode clock`, any 0.6% frequency drift over 87 strides put the policy $180^\circ$ out of phase and caused it to hedge near the mean pose (`directional_progress = 0.016` at iter 47). Switching to **joint `(q, dq)` nearest-bin phase matching** across $K=128$ bins uniquely disambiguated stance vs. swing while remaining 100% observable from the 6-frame proprioceptive history.
- **Single-run IRRL annealing:** `ref_w = 2.0` held constant for iters `0–300`, linearly annealed `300 -> 650` down to `0.0`, then pure RL for iters `650–900`.

### 3.3 Five-Stage Progression Summary

| Stage | Run Name | Donor | Iters | `lr` / `clamp_std` / `ent` | `xmax` (m/s) | Key Change vs. Prior Stage |
|---|---|---|---:|---|---:|---|
| **1** | `t27_gallop_s1` | Scratch | 900 | `1e-3` / `0.80` / `0.002` | 9.5 | Observable `(q, dq)` `transverse_gallop` IRRL (`300->650->0`), `--sprint_only`, convex CoM bonus, zeroed GRF/soft-landing/leg-barrier/hip-dev |
| **2** | `t27_gallop_s2` | `s1/899` | 1000 | `2e-4` / `0.55` / `0.001` | 10.0 | Added hard FK SC termination (`fk_sc_term=0.20 m`), `ipsilateral_clearance=-10`, boosted `prespin_w` (`2->5`) & `td_slip_w` (`0.8->1.8`) |
| **3** | `t27_gallop_s3_upright` | `s2/999` | 800 | `2e-4` / `0.50` / `0.001` | 10.0 | Added `low_z_floor=-100` (`z_min=0.41 m`), `hip_splay_guard=-20` (`q_max=0.25`), `joint_deviation_hip=-0.5`, `smooth=-0.025`, `flat_or=-3.0` |
| **4** | `t27_gallop_s4_9ms` | `s3/799` | 1000 | `1.5e-4` / `0.45` / `0.001` | 10.5 | Stronger posture (`hip_splay=-45`, `joint_dev_hip=-1.0`, `low_z=-150`), boosted speed/prespin (`prespin=7.5`, `td_slip=2.8`, `convex=3.5`, `prog=5.5`) |
| **5** | `t27_gallop_s5_9plus` | `s4/999` | 1000 | `1.5e-4` / `0.45` / `0.001` | 11.0 | Restored `>17 mm` SC buffer (`fk_sc_term=0.215 m`, `ipsilateral=-15`, `d_safe=0.28 m`), raised cap to `11.0`, `prespin=10.0`, `td_slip=3.5`, `convex=4.5` |

---

## 4. What Goes In & What Comes Out (Exact I/O & Hardware Contract)

The sprint policy `t27_gallop_s5_9plus/model_999.pt` is a **100% stateless plain MLP** (`360 -> 512 -> 256 -> 128 -> 16`, ELU activations, deterministic mean output at inference) strictly matching `deploy.yaml`.

### 4.1 Actor Input: 360-Dim Observation (`60 dims × 6 frames`, `term_major_oldest_first`)
Each term stores 6 consecutive 50 Hz frames (`0.12 s` window) contiguously from oldest (slot 0) to newest (slot 5):

| Slice (`0..359`) | Newest Frame (Slot 5) | Term Name | Per-Frame Dim | Scale / Units | Notes |
|---|---|---|---:|---|---|
| `0:18` | `15:18` | `command` | 3 | `[vx, vy, wz]` (m/s, rad/s) | Declared `lin_vel_x: [-0.5, 11.0]` |
| `18:36` | `33:36` | `base_ang_vel` | 3 | `× 0.25` (rad/s, body frame) | Realistic gyro noise (`sigma=0.015`, bias `±0.01`, walk `0.0003`) |
| `36:54` | `51:54` | `projected_gravity` | 3 | unit vector in body frame | `[0, 0, -1]` when level |
| `54:150` | `134:150` | `joint_pos` | 16 | `q - q_default` (rad) | **Wheel slots `[3, 7, 11, 15]` zeroed** |
| `150:246` | `230:246` | `joint_vel` | 16 | `× 0.05` (rad/s) | All 16 joints (legs + wheels) |
| `246:342` | `326:342` | `actions` (`last_action`) | 16 | raw previous action | Clipped to `[-100, 100]` |
| `342:360` | `357:360` | `pose_commands` | 3 | `[dh, pitch, roll]` | Default `(0, 0, 0)` at `z_default = 0.44049 m` |

*(The asymmetric critic receives 416 dims during training only: newest 60-dim noise-free frame + `base_lin_vel × 2.0` [3] + `height_scan` [187] + `foot_air_time` [4] + `foot_contact` [4] + `foot_contact_forces` [12] + `foot_terrain_history` [144] + `lane_state` [2].)*

### 4.2 Actor Output: 16-Dim Action & Hardware Actuator Contract
Interleaved per-leg order: `[FL_hip, FL_thigh, FL_calf, FL_wheel, FR_..., RL_..., RR_...]`.

| Joint Group | Control Mode | Action Scale | Default `q_0` (rad) | Stock PD Gains (`kp`, `kd`) | Effort Limit (N·m) | No-Load Speed `v_nl` (rad/s) | Joint Limits (rad) |
|---|---|---:|---:|---|---:|---:|---|
| `*_hip_joint` | Position PD | `0.125` | `0.0` | `kp = 40.0`, `kd = 1.15` | `40.0` | `19.0315` | `[-0.838, +0.838]` |
| `*_thigh_joint` | Position PD | `0.250` | `0.65` (F) / `0.87` (R) | `kp = 40.0`, `kd = 0.20` | `40.0` | `19.0315` | `[-1.717, +2.576]` |
| `*_calf_joint` | Position PD | `0.250` | `-1.44` (F) / `-1.37528` (R) | `kp = 40.0`, `kd = 0.05` | `80.0` | `9.51575` | `[-2.800, -0.860]` |
| `*_wheel_joint` | Velocity PD | `5.000` | `0.0` (vel target) | `kp = 0.0`, `kd = 0.90` | `14.0` | `45.0000` (clip `±45`) | unbounded |

---

## 5. Complete Reward Function & Terminations (All Terms)

Every active reward term and termination from `train_highstride.py` + `launch_env_cfg.py` is listed below. High-speed physics terms use the smooth command gate $g(v_{\text{cmd}}; v_{\text{lo}}, v_{\text{hi}}) = \text{clip}\!\left(\frac{v_{\text{cmd}} - v_{\text{lo}}}{v_{\text{hi}} - v_{\text{lo}}}, 0, 1\right)$ so standing and low-speed regimes remain unperturbed.

### 5.1 Breakthrough Custom Reward Terms (Highlights)

| Term | Exact Mathematical Formula | S1 | S2 | S3 | S4 | S5 | Role in Achieving 9+ m/s & 0 SC |
|---|---|---:|---:|---:|---:|---:|---|
| **`com_vx_convex_bonus`** | $\big[\text{clip}(\min(v_{\text{CoM},x}, v_{\text{cmd},x}) - 5.5,\; 0,\; 6.0)\big]^2$ | `+1.5` | `+2.0` | `+2.5` | `+3.5` | `+4.5` | **Key speed breakthrough:** Super-linear incentive on *true CoM* velocity (blocks pitch-surge cheating) that overcomes quadratic regularization above 7 m/s. |
| **`wheel_prespin_target`** | $g(v_{\text{cmd}};3.5,5.0)\cdot\frac{1}{4}\sum_i\!\left[0.5\,\text{clip}\!\left(\frac{\omega_i}{40},0,1\right) + 0.5\exp\!\left(-\frac{(\omega_i-40)^2}{8^2}\right)\right]$ | `+2.0` | `+5.0` | `+5.0` | `+7.5` | `+10.0` | **Key wheel breakthrough:** Linear ramp gives clean gradient from 0 rad/s; Gaussian peak pins wheels at 37–40 rad/s (recovered `+1.65 m/s` free rolling). |
| **`touchdown_slip_braking`** | $g(v_{\text{cmd}};3.0,4.5)\cdot\frac{1}{4}\sum_i w_{c,i}\!\left[\text{clip}(v_{\text{con},x,i}-0.15,0,4)^2 + 0.25\,\text{clip}(-v_{\text{con},x,i}-0.35,0,4)^2\right]$, $w_{c,i}=\mathbb{I}_{\text{con}}+2\mathbb{I}_{\text{first\_con}}$, $v_{\text{con}} = v_{\text{hub}} + \omega_w \times (0,0,-R)$ | `-0.8` | `-1.8` | `-1.8` | `-2.8` | `-3.5` | Directly penalizes positive contact-patch braking skid on touchdown (3× emphasis on `first_contact`), cutting first-10 ms TD braking from `-14.7 N` to `-9.7 N`. |
| **`stance_retract_vel`** | $g(v_{\text{cmd}};4.0,5.5)\cdot\frac{1}{4}\sum_i \text{clip}(\dot{q}_{\text{thigh},i}/14.0, 0, 1)\cdot \mathbb{I}_{\text{con},i}$ | `+1.5` | `+1.5` | `+1.5` | `+2.0` | `+2.5` | Drives fast backward stance leg sweep (`v_axle_rel` from `-3.2` to `-4.47 m/s`) without incentivizing swing thrashing. |
| **`ipsilateral_clearance`** | $\big[\max(0, d_{\text{safe}} - \|p_{\text{FL}}-p_{\text{RL}}\|)/s\big]^2 + \big[\max(0, d_{\text{safe}} - \|p_{\text{FR}}-p_{\text{RR}}\|)/s\big]^2$ | `-1.0` (`0.24/0.06`) | `-10.0` (`0.26/0.04`) | `-10.0` (`0.26/0.04`) | `-10.0` (`0.26/0.04`) | `-15.0` (`0.28/0.05`) | **Key SC fix:** Proactive wheel-to-wheel margin (`d_safe=0.28 m` vs `0.172 m` touch diameter = `108 mm` soft buffer). |
| **`low_z_floor`** | $\big[\max(0,\; 0.41 - z_{\text{base}})\big]^2$ | `0` | `0` | `-100.0` | `-150.0` | `-150.0` | **Key posture fix:** Eliminated Stage-2 belly-crawl (`z=0.333 -> 0.402 m`) while remaining identically zero above `0.41 m`. |
| **`hip_splay_guard`** | $\sum_{i=1}^4 \big[\max(0,\; |q_{\text{hip},i}| - 0.25)\big]^2$ | `0` | `0` | `-20.0` | `-45.0` | `-45.0` | **Key hardware fix:** Pulled spider-splayed hips from `±0.92 rad` (26.6% stop sat) back inside `±0.57–0.60 rad` (well inside `±0.838` hard stops). |
| **`high_z_ceiling`** | $\big[\max(0,\; z_{\text{base}} - 0.485)\big]^2$ | `-30.0` | `-30.0` | `-30.0` | `-30.0` | `-30.0` | Prevents vertical pogo-jumping into the `-0.86 rad` knee extension stop. |
| **`ref_gait_prior`** | $s(\text{iter})\cdot g(v_{\text{cmd}};3.5,5.0)\cdot\big(0.45 e^{-\|q-q^*\|^2/0.45^2} + 0.35 e^{-\|\dot{q}-\dot{q}^*\|^2/4.5^2} + 0.20(1-|c-c^*|_1)\big)$, $(q^*,\dot{q}^*,c^*)=\arg\min_k(\|q-q_k\|^2 + 0.01\|\dot{q}-\dot{q}_k\|^2)$ | `+2.0` (`300->650->0`) | `0` | `0` | `0` | `0` | Stage-1 observable `(q, dq)` IRRL basin seeding onto `transverse_gallop`, annealed smoothly to `0.0`. |
| **`highstride_air_time`** | $g(v_{\text{cmd}};3.5,5.0)\cdot\sum_i \max(-0.04,\; \min(t_{\text{air},i}, 0.28) - t_{\text{th}})\cdot \mathbb{I}_{\text{first\_con},i}$ | `+0.4` (`0.15s`) | `+0.3` (`0.14s`) | `+0.3` (`0.14s`) | `+0.3` (`0.14s`) | `+0.3` (`0.14s`) | Encourages ballistic flight (`60.8%` flight, `2.12 m` stride) without inducing pogoing. |
| **`wheel_backemf_penalty`** | $\sum_{i=1}^4 \big[\max(0,\; \omega_i - 44.0)\big]^2$ | `-0.05` | `-0.05` | `-0.05` | `-0.05` | `-0.05` | Keeps wheels strictly below the `45.0 rad/s` back-EMF cliff (`0.0%` steps `>45 rad/s`). |

### 5.2 Complete Base & Launch Reward Terms (Stages 1–5)

| Term | Description / Formula | S1 | S2 | S3 | S4 | S5 |
|---|---|---:|---:|---:|---:|---:|
| `directional_progress` | $\text{clip}(\vec{v}\cdot\hat{v}_{\text{cmd}}, 0, v_{\text{cmd}})$ | `+4.0` | `+4.5` | `+4.5` | `+5.5` | `+6.0` |
| `track_lin_vel_x_lin` | Linear forward velocity tracking (scaled by `xmax`) | `+2.0` | `+2.0` | `+2.0` | `+2.5` | `+2.5` |
| `track_lin_vel_x` | Per-command Gaussian $\exp(-e_x^2/\sigma_x^2)$, $\sigma_{\max}=0.4\,\text{xmax}$ | `+1.0` | `+1.0` | `+1.0` | `+1.0` | `+1.0` |
| `track_lin_vel_y` / `_lin` | Lateral velocity tracking (Gaussian / linear) | `+1.0 / +0.3` | `+1.0 / +0.3` | `+1.0 / +0.3` | `+1.0 / +0.3` | `+1.0 / +0.3` |
| `track_avg_lin_vel_xy` | 1.0 s windowed mean velocity tracking | `+0.5` | `+0.5` | `+0.5` | `+0.5` | `+0.5` |
| `track_ang_vel_z` | True heading-rate tracking (`DARK_YAW_TRUE=1`) | `+1.0` | `+1.0` | `+1.0` | `+1.0` | `+1.0` |
| `flat_orientation` | $\|g_{\text{proj},xy} - g_{\text{target},xy}\|^2$ | `-1.5` | `-2.0` | `-3.0` | `-3.0` | `-3.0` |
| `base_height` | $(z_{\text{base}} - 0.44049)^2$ | `-1.0` | `-0.5` | `-2.0` | `-2.0` | `-2.0` |
| `lin_vel_z` / `ang_vel_xy` | $v_z^2$ / $\|\omega_{xy}\|^2$ | `-0.3 / -0.05` | `-0.3 / -0.05` | `-0.4 / -0.05` | `-0.4 / -0.05` | `-0.4 / -0.05` |
| `action_rate` / `smoothness` | 1st-order $\|a_t-a_{t-1}\|^2$ / 2nd-order jerk $\|a_t-2a_{t-1}+a_{t-2}\|^2$ (legs) | `-0.003 / -0.006` | `-0.004 / -0.010` | `-0.005 / -0.025` | `-0.005 / -0.025` | `-0.005 / -0.025` |
| `wheel_action_rate` / `_smoothness` | 1st- & 2nd-order wheel action differences | `-0.002 / -0.001` | `-0.001 / -0.0005` | `-0.001 / -0.0005` | `-0.001 / -0.0005` | `-0.001 / -0.0005` |
| `joint_deviation_hip` | $\sum_i |q_{\text{hip},i}|$ | `0.0` | `0.0` | `-0.5` | `-1.0` | `-1.0` |
| `joint_pos_penalty` | Deviation from default leg pose (weighted 3× at rest) | `-0.01` | `-0.01` | `-0.01` | `-0.01` | `-0.01` |
| `stand_still` / `no_command_motion` | Zero-command leg motion / base+wheel creep | `-0.5 / -0.005` | `-0.5 / -0.005` | `-0.5 / -0.005` | `-0.5 / -0.005` | `-0.5 / -0.005` |
| `straight_yaw` / `x_lane` / `off_direction` | Straight-command $\dot{\psi}^2$ / cross-track lane keep / off-axis velocity | `-0.6 / -0.25 / -0.5` | `-0.8 / -0.25 / -0.5` | `-1.0 / -0.25 / -0.5` | `-1.0 / -0.25 / -0.5` | `-1.0 / -0.25 / -0.5` |
| `overspeed` | $\max(0, v_x - v_{\text{cmd}} - 0.1)^2$ | `-0.1` | `-0.1` | `-0.1` | `-0.1` | `-0.1` |
| `leg_track` / `self_collisions` | Nominal track width / contact sensor cost | `+1.0 / -1.0` | `+1.0 / -1.0` | `+1.0 / -1.0` | `+1.0 / -1.0` | `+1.0 / -1.0` |
| `launch_*` (10 terms, 1.5 s launch window) | `speed (+4)`, `stand_pose (+2)`, `support (-3)`, `front_load (-1.5)`, `grip_balance (-1.5)`, `pitch (-1)`, `slip (-1)`, `heading (-0.5)`, `jerk (-0.2)` | active | active | active | active | active |
| `termination` | Hard penalty on non-timeout episode termination | `-750.0` | `-750.0` | `-750.0` | `-750.0` | `-750.0` |

### 5.3 Stripped / Zeroed Legacy Terms (Why Removing Them Was Critical)
- **`wheel_air_dwell` & `wheel_contact_cycles` (popped):** Legacy rolling-only penalties that directly punished lifting wheels off the ground, making ballistic flight impossible.
- **`ground_reaction_force_moving = 0.0` & `soft_landing = 0.0`:** Legacy terms penalized wheel normal force `>100 N` and impact force; an 8.5–9.0 m/s flying gait with `13–14%` duty physically requires `600–800 N` single-wheel stance impulses (`792.4 N` peak measured in `s5/999`).
- **`leg_barrier = 0.0`:** Legacy CBF closing-velocity term racked up `-0.84 to -0.91/step` even at `>90 mm` clearance, choking fast leg swing. Replaced by `ipsilateral_clearance` + `fk_ipsilateral_strike`.
- **`joint_torques = 0.0`, `calf_vel_reserve = 0.0`, `calf_torque_reserve = 0.0`:** Removed artificial effort caps that choked thigh/calf propulsion (`-1.24/step` in early Stage 2).

### 5.4 Active Termination Conditions (Stages 1–5)
1. `time_out` (`30.0 s`, `Time Out = True`).
2. `base_contact`: trunk touches ground (`Time Out = False`).
3. `bad_root_state`: raw `qvel` divergence (`|lin_vel| > 14.0 m/s`, `|ang_vel| > 50 rad/s`, `|joint_vel| > 300 rad/s`, or any NaN/Inf).
4. `tilt`: body tilt exceeds `60 deg` (`70 deg` hardware cutoff minus `10 deg` margin).
5. `self_strike`: MuJoCo `self_collision` sensor force `> 1.0 N` (note: inactive under `mjlab`'s `conaffinity=0` collision filter).
6. **`fk_ipsilateral_strike` (added in Stages 2–5 — key SC breakthrough):** Hard termination (`-750` penalty) whenever `min(||p_FL_wheel - p_RL_wheel||, ||p_FR_wheel - p_RR_wheel||) < d_term`, where `d_term = 0.20 m` (`28 mm` surface gap) in Stages 2–4 and **`0.215 m` (`43 mm` surface gap)** in Stage 5. Closing the `conaffinity=0` blind spot dropped evaluator self-collisions from `40–137` steps in `s1/600` to **0 across every run** with `17.5–17.9 mm` real physical clearance.

---

## 6. Why This Policy Actually Reaches 9+ m/s (Measured Biomechanical Breakdown)

Exact steady-state (3–8 s, 0.5 ms RK4 evaluator) comparison from physics audits of each network (audit files not shipped):

| Steady-State Metric (3–8 s) | `F3v13` (`7.5`) | `t26_scratch5` (`7.5`) | **`t27_gallop_s5/999` (`11.0`)** | How `s5/999` Gains `+2.01 m/s` True CoM |
|---|---:|---:|---:|---|
| Body peak (8 s / 13 s) (m/s) | 7.363 / 7.524 | 7.169 / 7.233 | **9.009 / 9.059** (`9.064` @ `10.5`) | Genuine CoM speed, NOT pitch surge |
| **True CoM peak / mean (m/s)** | 6.911 / 6.560 | 7.039 / 6.833 | **8.864 / 8.567** | **`+2.007 m/s` sustained CoM over `F3v13`** |
| Peak `(body - CoM)` phantom offset | `+0.616 m/s` | `+0.189 m/s` | **`+0.292 m/s`** | Less than half `F3v13`'s lunge artifact |
| **Wheel TD speed (rad/s -> m/s)** | 38.8 (`3.34`) | 28.8 (`2.47`) | **37.4 (`3.22 m/s`)** | Near-optimal `40 rad/s` roll; **`0.0% > 45 rad/s`** |
| **Stance axle retraction `v_axle_rel` mean (p10)** | -3.21 (-3.63) | -3.45 (-4.11) | **-4.47 (-4.88) m/s** | **`+1.26 m/s` faster leg retraction** |
| **Speed budget (`v_wheel_TD + |v_axle_rel|`)** | `3.34 + 3.21 = 6.55` | `2.47 + 3.45 = 5.92` | **`3.22 + 4.47 = 7.69` (p10 `8.10`)** | Plus ballistic momentum conservation (`60.8%` flight) $\to$ **`8.57 m/s`** |
| Stance `dq_thigh` / `q_thigh` range (rad) | +8.46 / — | +8.12 / — | **p95 12.87 / `[0.503, 1.598]`** | `1.095 rad` full thigh stroke (`+238 W` pos) |
| **Stride length / Cadence / Flight %** | 1.651 m / 3.97 Hz / 51.7% | 1.877 m / 3.64 Hz / 53.2% | **2.120 m / 4.04 Hz / 60.8%** | `74.1 ms` mean (`94 ms` max) aerial flight bouts |
| Duty cycle / Stance duration (ms) | 0.12–0.15 / 31–37 ms | 0.13–0.14 / 37–38 ms | **0.126–0.142 / 30.6–35.1 ms** | Symmetric diagonals (`FL/FR/RL/RR` balanced) |
| **Base `z` mean `[min, max]` (m)** | 0.483 `[.442,.520]` | 0.501 `[.488,.511]` | **0.402 `[.385,.417]`** | Upright athletic stance, clears `-0.86` knee stop |
| Pitch / Roll range (deg) | `[-6.1,+5.6]` / `[-3.6,+7.2]` | `[-4.1,+3.6]` / `[-1.9,+7.8]` | **`[+0.9,+7.4]` / `[-10.1,+7.6]`** | `pitch_w = 0.95 rad/s` (ultra-level trunk) |
| **Calf `>0.8 v_nl` %** | 51.7% | 59.0% | **48.3%** | First policy `<50%` calf high-speed exposure |
| **CoM `jerk_x` RMS (m/s³)** | 203.8 | 324.8 | **306.5** (`304.6` @ `10.5`) | Smoother than `scratch5` while `+1.73 m/s` faster |
| **SC steps / Min clearance (mm)** | 0 / 86.0 | 0 / 74.2 | **0 / 17.49 mm** (`FL_calf1\|trunk`) | Zero wheel-wheel graze; **0 SC** on all 39 runs |

---

## 7. Use in the composite

On its own this network was trained only for straight sprinting: forward 0-11 m/s, |vy| <= 0.2, |wz| <= 0.2, nominal
mass, no pushes, no stops from speed (`DARK_L_STOP_PROB = 0`). In the composite it therefore drives only above
7.5 m/s command on clean flat ground without payload, and the base fast network handles everything else, including
braking. A stop from 9 m/s handed straight to the sprint net rolls 28-50 deg; handed to the base net as a zero command
it fell 4 of 14 times, which is why the composite ramps the forward command down (release `README.md`, "Braking").
Measured on its own with a 10 kg payload: about 5.8 m/s top speed, 20+ deg roll, 1 fall in 9 runs.

A full-domain-randomised version (250 N pushes, 10 kg payload, friction 0.3-1.2, `t27_gallop_s6_robust`) lost
1.24 m/s (9.08 to 7.84 m/s) and left the lane in 6 of 6 dashes, so it was not used; the switch keeps the specialist
pure instead.


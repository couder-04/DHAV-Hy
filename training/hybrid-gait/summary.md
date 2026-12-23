# DHAV-Hy (`16`-Joint Wheeled Quadruped) — Speed-Fixes, Round-C & Full `xfarm` Testing Summary

**Date:** Nov 22, 2026  
**Active Branches:** `speed-fixes` in `xfarm` and `hybrid_gait` (`dark`, `benchmarks`, `environments` untouched; **no submission or `git push` performed**) `[measured]`  
**Export Contract:** `360`-dim obs (`60 × 6`, `term_major_oldest_first`) $\to$ `16` joint commands at `50 Hz` (`policy_dt = 0.02 s`, `decimation = 4`, `sim_dt = 0.005 s`), self-contained TorchScript `final.pt` (`0` `.debug_pkl` files) `[code]` `[measured]`  
**Epistemic Tags:** `[code]`, `[computed]`, `[measured]`, `[assumed]`

---

## 1. Executive Summary

1. **Root-Cause Audit & Speed-Fixes Campaign (Stages 0–3):**
   - Verified all CPG / launch / smoothness / drift ceiling mechanisms in `xfarm` and `hybrid_gait` (`[code]`), implemented backward-compatible env-flag switches verified bit-identically by pytest (`tests/test_speed_fixes.py`, `[measured]`), and trained + separately evaluated `6` Stage-3 arms × `3` seeds = `18` policies (`A0`, `A1`, `A2a`, `A2b`, `A3`, `A123`, jobs `xterra_5016..5021`) `[measured]`.
   - Stage-3's `t18` base had an open-loop launch penalty conflict (`launch_*` active while CPG opened into gallop, plus `v_ref` outrunning wheel rim speed `v_wheel`), holding standing-start 100 m dashes around `~31.7–32.2 s` (`~3.1 m/s`) despite `4.55–5.38 m/s` top speeds; `A3_s1` was the strongest Stage-3 fallback (`score = 58.698`, `4` scored falls, `robust_speed = 1.831 m/s`, `nominal_top_speed = 4.551 m/s`, `3/3` empty & `+10 kg` dashes in `32.21 s` / `32.07 s`) `[code]` `[measured]`.

2. **Round-C Training & Separate Suite Evaluation (`b1..b3`, `9` policies):**
   - Trained `3` terrain arms × `3` seeds (`C_full`, `C_nostairs`, `C_field`, jobs `xterra_5025..5027`, `500/500` iterations each) combining **`A1 + A3`**, quadratic smoothness scaling (**`p = 2`**), **`lin_vel_x` up to `8.0 m/s`**, and the **two-part launch fix** (`DARK_LAUNCH_FIX=1` CPG-gated fade-out of 4-wheel rolling launch penalties + `DARK_CPG_WHEEL_LEAD=1.2` closed-loop `v_ref <= v_wheel + 1.2` launch pacing) `[code]` `[measured]`.
   - Evaluated all `9` exported Round-C policies in separate CPU-only `envsuite v1.2.2` jobs (`xterra_5028..5030`, `hybrid_gait/runs/round_c/round_c_summary.json`) `[measured]`:
     - **The launch fix restored standing-start 100 m dash speed from `32.21 s` down to `17.43–17.79 s` (`5.72–5.83 m/s` mean, `6.23–6.74 m/s` peak)** `[measured]`.
     - **`C_full` vs `C_nostairs`:** Training with stairs + drops (`C_full`) outperformed `C_nostairs` on nominal top speed (`5.343 ± 0.284` vs `4.797 ± 0.417 m/s`), robust speed (`0.857` vs `0.484 m/s`), and all-23 survival (`14.0` vs `20.3` non-survivals), achieving **`0` stair falls across both `terrain_sweep_stairs` and `stress_stairs`** on `C_full_s2` (`robust_speed = 1.940 m/s`, `nominal_top_speed = 5.653 m/s`, `17.427 s` 100 m dash) `[measured]`.
     - **`C_field_s0` (Selected for `hybrid_gait/submission/`):** Achieved **`3 / 3` survival & crossings on both `dash_standing` (`17.793 ± 0.114 s`, `0` lane exits) and `dash_standing_payload` (`31.873 ± 0.012 s`, `0` lane exits)**, with `score = 57.086` and `robust_speed = 1.747 m/s` `[measured]`.

3. **Full `xfarm-cli` & `xfarm` Multi-Farm Evaluation on Packaged `C_field_s0` (Zero Submission):**
   - **`farm_speed@3` (`30` envs, `xterra_5040`):** **`84.451` points**, **`15 / 15` 100 m course runs finished (`0` falls)** across `course_marble` (`100.80 pts`, `17.91 s`), `course_flat` (`99.74 pts`, `18.10 s`), `course_grass` (`87.03 pts`, `20.74 s`), `course_bumps_5cm` (`75.22 pts`, `24.01 s`), and `course_bumps_10cm` (`59.46 pts`, `30.37 s`) `[measured]`.
   - **`farm_real@3` (`24` sim-to-real envs, `xterra_5038`):** **`46.237`** (`0.5 * mean(59.488) + 0.5 * min(32.987)`), **`23 / 24` scenarios with `0` falls** (`264 / 267 = 98.88 %` trial survival), **`0.000 s` leg-collision across all 24 scenarios** `[measured]`.
   - **`farm_base@1` (`23` `v1.2.2` envs, `xterra_5031`):** **`57.086`**, `509 / 516` (`98.64 %`) scored points survived `[measured]`.
   - **`xfarm combined --sprint` (`3.0 m/s` sprint stress):** **`48 / 48` gated sprint-stress trials (`16 / 16` conditions × `3` seeds) survived with `0` falls** at `vx = 3.169 m/s` and `0.75°` yaw drift `[measured]`.
   - **Organiser `dark` Suite (`eval_hs_dhav1w.sh` + `+10 kg` payload + `0..8 m/s` sprint):** **`101 / 101` rollouts completed with `0` falls** (`31/31` flat + `51/51` multi-terrain + `10/10` `+10 kg` payload + `9/9` `0..8 m/s` sprint up to `5.491 m/s` steady-state) and `[OK] TorchScript loads. obs 360 -> action (1, 16)` `[measured]`.

---

## 2. Packaging & Checkpoint Format Verification

* **Organiser Contract (`dark/README.md` lines `73–84`, `dark/scripts/export_final.py` lines `86–93`):**
  - `submission/final.pt` **must be TorchScript**, not a raw `rsl_rl` `model_<N>.pt` checkpoint: `dark` does not import custom model/CPG code from external repositories, and `export_final.py --check` explicitly calls `torch.jit.load(...)` `[code]`.
  - Raw `model_499.pt` uses `actor.{0,2,4,6}.{weight,bias}` with input width `420` (`70 × 6` including internal 10-D `gait` obs), which `dark/scripts/sim2sim_mujoco_dhav1w.py` rejects as non-stock (`360`-dim `mlp.*` expected); training `params/*/deploy.yaml` likewise includes the internal 8th `gait` obs term (`num_one_step_obs: 70`), whereas `submission/deploy.yaml` exposes the external `60 × 6 = 360` hardware/command contract with `stateful:` and `gait:` metadata `[code]` `[measured]`.
  - `submission/final_weights.pt` holds the 8 raw actor weight tensors (`actor.{0,2,4,6}.{weight,bias}`, `381,840` params, `1,530,913 B`), matching `dark/submission/final_weights.pt` `[measured]`.
  - `submission/agent.yaml` is byte-for-byte identical (`0` diff lines) to `params/t18_C_fields0/agent.yaml` from training job `xterra_5025` `[measured]`.

### Current `hybrid_gait/submission/` Bundle (`C_field_s0`) (`[measured]`)

| File | Size (Bytes) | SHA-256 | Notes |
|---|---:|---|---|
| `final.pt` | `1,548,659` | `c6f12bae609add71eb72514b13fd799a0f44f88c2d247cfef99d30770d519487` | Self-contained TorchScript (`50` zip entries, `0` `.debug_pkl` files), `360 -> 16` |
| `final_weights.pt` | `1,530,913` | `397ee649b7f8ad9060981a16dc21bbb73fdfc4883d3f97aa86853aa9c32b500d` | Raw actor `state_dict` (`420 -> 512 -> 256 -> 128 -> 16` ELU, `381,840` params) |
| `deploy.yaml` | `5,111` | `b9c166ba141aa3c8f9a7fccd808b70f916fc50ee422949f6614d7988096b1ad3` | `schema_version: 2`, `policy_dt: 0.02`, `vx_max: 8.0`, `b_max: 5.0`, `wheel_lead: 1.2` |
| `agent.yaml` | `1,347` | `37a9d23e81cfe58addf164d4e4a82725ee87351a29b5e86e08a4fea0de729646` | Byte-identical to `xterra_5025` `params/t18_C_fields0/agent.yaml` |
| `MODEL_CARD.md` | `4,504` | — | Updated with `C_field_s0` hashes, metrics, latency, and known issues |

Preserved alternative candidates under `hybrid_gait/candidates/`:
* `hybrid_gait/candidates/C_field_s0/` (currently in `hybrid_gait/submission/`) `[measured]`
* `hybrid_gait/candidates/C_full_s2/` (Rank #1 on `selection.rank_key`, `robust_speed = 1.940 m/s`, `nominal_top_speed = 5.653 m/s`, `17.43 s` dash, `0` stair falls) `[measured]`
* `hybrid_gait/candidates/A3_s1/` (Stage-3 fallback, `score = 58.698`, `4` scored falls, `robust_speed = 1.831 m/s`, `32.21 s` dash) `[measured]`

---

## 3. Stage-3 & Round-C Training + `envsuite v1.2.2` Results (`[code]` `[measured]`)

### 3.1 Stage-3 Arm Summary (`3` seeds each, `xterra_5016..5021`, `[measured]`)

| Arm | Description | Score (`mean ± std`) | Scored Falls (`21`) | All-23 Non-Survivals | Robust Speed (`m/s`) | Nominal Top Speed (`m/s`) | Dash `t100` (`s`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `A0` | Baseline `t18` control | `55.897 ± 1.325` | `11.67 ± 6.35` | `19.33 ± 8.50` | `1.170 ± 1.018` | `4.749 ± 0.568` | `31.833` (`1/3` seeds) |
| `A1` | Speed/overshoot ceilings lifted (`B_MAX=5.0`, `vnorm=5.5`) | `55.098 ± 3.328` | `7.00 ± 2.65` | `16.00 ± 2.65` | `0.792 ± 0.701` | `4.372 ± 0.098` | `31.747` (`1/3` seeds) |
| `A2a` | Smoothness exponent `p = 1` | `51.440 ± 3.462` | `16.00 ± 5.57` | `22.33 ± 5.69` | `0.465 ± 0.806` | `3.910 ± 0.640` | `None` (`0/3` seeds) |
| `A2b` | Smoothness exponent `p = 2` | `54.445 ± 1.329` | `8.67 ± 2.08` | `17.33 ± 5.13` | `0.683 ± 1.182` | `4.084 ± 0.604` | `31.700` (`1/3` seeds) |
| `A3` | Merged straight-line drift penalty (`DARK_MERGED_DRIFT=1`) | `55.333 ± 3.134` | `11.00 ± 6.08` | `17.67 ± 4.51` | **`1.591 ± 0.214`** | `4.702 ± 0.261` | `32.030 ± 0.250` (`3/3` seeds) |
| `A123` | `A1 + A2b + A3` (without launch fix) | `52.633 ± 0.691` | `10.67 ± 3.79` | `21.00 ± 3.61` | `0.609 ± 1.055` | `4.552 ± 0.671` | `31.207` (`1/3` seeds) |

### 3.2 Round-C Configuration (`b1..b3`, `xterra_5025..5027`, `[code]`)

All 3 Round-C arms share:
* **`A1 + A3` + `p = 2`:** `DARK_B_MAX=5.0`, `DARK_L_VNORM=5.5`, `DARK_TRACK_K2=0.08`, `DARK_PROG_MARGIN=0.15`, `DARK_L_OVER=-1.0`, `DARK_L_OVER_MARGIN=0.25`, `DARK_MERGED_DRIFT=1`, `DARK_SMOOTH_P=2` `[code]`.
* **`lin_vel_x` up to `8.0 m/s`:** `DARK_XMAX=8.0`, `DARK_XMIN=8.0`, `DARK_X_LIN_SCALE=8.0`, `DARK_X_LIN_W=0.5` (`twist.ranges.lin_vel_x = (-0.5, 8.0)`) `[code]`.
* **Launch Fix:**
  1. `DARK_LAUNCH_FIX=1` (`gate_by_cpg = True` in `launch.py`): multiplies the rolling launch window by `(1.0 - gait_term.gate)` so 4-wheel contact/slip launch penalties fade out once CPG gallop engages `[code]`.
  2. `DARK_CPG_WHEEL_LEAD=1.2` (`cpg.py`): caps `v_ref <= v_wheel + 1.2` while `v_ref < v_release + 0.5` so `v_ref` never runs open-loop ahead of wheel speed during standing launch `[code]`.
* **Terrain Split Comparison:**
  * `C_full`: `flat 0.25, grass 0.20, bumps5 0.10, bumps10 0.10, obstacles10 0.10, stairs_up 0.08, stairs_steep 0.07, drop 0.10` (`DARK_CLIMB_CAP=2.2`, `DARK_DROP_MIN=0.05`, `DARK_DROP_MAX=0.30`) `[code]`.
  * `C_nostairs`: `flat 0.30, grass 0.25, bumps5 0.15, bumps10 0.10, obstacles10 0.10, drop 0.10` (drops, without stairs) `[code]`.
  * `C_field`: `flat 0.25, grass 0.30, bumps5 0.15, bumps10 0.10, obstacles10 0.20` (pure field, no stairs/drops) `[code]`.

### 3.3 Round-C Arm Summary (`3` seeds each, `xterra_5028..5030`, `[measured]`)

| Arm | Score (`mean ± std`) | Scored Falls (`21`) | All-23 Non-Survivals | Robust Speed (`m/s`) | Nominal Top Speed (`m/s`) | Max Peak `vx` (`m/s`) | Complete `3/3` Dash `t100` (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C_full` | `51.094 ± 1.820` | `9.00 ± 2.65` | **`14.00 ± 2.00`** | `0.857 ± 0.989` | **`5.343 ± 0.284`** | `6.043 ± 0.679` (`6.736` max) | **`17.427`** (`C_full_s2`) |
| `C_nostairs` | `50.837 ± 1.230` | `11.67 ± 4.04` | `20.33 ± 7.64` | `0.484 ± 0.839` | `4.797 ± 0.417` | `5.677 ± 0.238` | `None` |
| `C_field` | **`52.803 ± 4.106`** | **`7.67 ± 4.04`** | `17.00 ± 3.46` | **`0.889 ± 0.874`** | `4.979 ± 0.317` | **`6.301 ± 0.275`** | **`17.793`** (`C_field_s0`) |

### 3.4 Top Individual Candidates Head-to-Head (`v1.2.2`, `[measured]`)

| Candidate | Official `rank_key` | Suite Score | Scored Falls (`21`) | All-23 Non-Survivals | Stair Falls (`sweep` + `stress`) | Robust Speed (`m/s`) | Nominal Top Speed (`m/s`) | Empty 100 m Dash (`3` seeds) | `+10 kg` 100 m Dash (`3` seeds) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **`C_field_s0` (Packaged)** | `[0, 34, 0, -4, -36, -1, 4.6134, -0.7699]` | `57.086` | `7` | `15` | `4 + 5 = 9` | `1.747` | `4.613` (`6.23` dash peak) | **`3/3` surv & crossed, `17.793 ± 0.114 s`** | **`3/3` surv & crossed, `31.873 ± 0.012 s`** |
| **`C_full_s2`** | **`[0, 38, 0, -6, -35, -5, 5.6531, -0.6967]`** | `52.957` | `7` | **`12`** | **`0 + 0 = 0`** | **`1.940`** | **`5.653`** (`6.74` dash peak) | `3/3` crossed (`17.427 ± 0.046 s`), `s1` `-2.502 m` (`2 mm` lane graze) | `2/3` crossed (`18.54, 18.18 s`), `s1` `-2.504 m` (`4 mm` lane graze) |
| **`A3_s1`** | `[0, 36, 0, -4, -65, 0, 4.5507, -0.5738]` | **`58.698`** | **`4`** | `13` | `1 + 6 = 7` | `1.831` | `4.551` (`5.01` peak) | `3/3` surv & crossed, `32.207 ± 0.142 s` | `3/3` surv & crossed, `32.073 ± 0.115 s` |

---

## 4. Full Testing Suite Results on Packaged `C_field_s0` (`xfarm-cli`, `xfarm`, `dark`) (`[measured]`)

### 4.1 Toolchain, Deployability, Smoke & Collision Checks (`[measured]`)

* **`xterra doctor`:** `All good` across `git`, `GitHub access`, all 6 sibling repos, and `git identity` `[measured]`.
* **`dark/scripts/export_final.py --check hybrid_gait/submission/final.pt`:** `[OK] TorchScript loads. obs 360 -> action (1, 16)` (`exit: 0`) `[measured]`.
* **`xfarm check` (`policy_rate`, `network`, `latency`, `action_std`):**
  - `policy_rate`: `ok` (`50 Hz`, `policy_dt = 0.02`) `[measured]`
  - `network`: `ok` (`360 -> 16`, `4` linear layers `[512, 256, 128, 16]`, `381,840` params) `[measured]`
  - `latency`: `ok` (`p50 = 0.556 ms`, `p99 = 0.734 ms` on `1` CPU thread vs `5.0 ms` laptop budget / `20.0 ms` RPi budget) `[measured]`
  - `action_std`: `warn` (`mean = 1.605` in training checkpoint `distribution.std_param`; exported TorchScript runs deterministic mean) `[code]` `[measured]`
* **`xterra simulate --smoke-only` (`3 / 3` farms passed):**
  - `farm_base` (`terrain_sweep_flat`): `Smoke test passed` `[measured]`
  - `farm_real` (`low_friction`): `Smoke test passed` (`score = 69.434`, `falls = 0`, `vx = 2.029 m/s`, `cot = 0.682`, `gate = pass`) `[measured]`
  - `farm_speed` (`course_flat`): `Smoke test passed` (`score = 78.47`, `falls = 0`, `vx = 5.759 m/s`, `cot = 0.674`, `gate = pass`) `[measured]`
* **`xterra ship collisions` (`terrain_sweep_flat`, `top_speed_fine`, `turn_at_speed`):**
  - **`0.000 s` self-collision and `0.000 s` leg-collision** across all 3 scenarios `[measured]`.

### 4.2 Organiser `dark` Evaluation (`eval_hs_dhav1w.sh` + `+10 kg` Payload + `0..8 m/s` Sprint, `101 / 101` Rollouts) (`[measured]`)

| Pass | Terrains & Axes | Rollouts | Falls | `alive_frac` | `vx_err_rms` (`m/s`) | `yaw_err_rms` (`rad/s`) | `track_lin_exp` | `leg_tau_mean` (`N·m`) | `wheel_tau_mean` (`N·m`) | `cot_mean` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pass 1 (`flat`)** | `flat`: `forward, lateral, yaw, pose` (`vx ∈ [-2..3]`, `8 s`) | `31 / 31` | **`0`** | `1.000` | `0.1211` | `0.3542` | `0.7459` | `7.63` | `1.03` | `0.5773` |
| **Pass 2 (`terrain: flat`)** | `flat`: `forward, lateral, yaw` (`vx ∈ [-1.5..2]`, `6 s`) | `17 / 17` | **`0`** | `1.000` | `0.1141` | `0.2703` | `0.7308` | `8.03` | `1.09` | `0.6403` |
| **Pass 2 (`terrain: uneven`)** | `uneven`: `forward, lateral, yaw` (`vx ∈ [-1.5..2]`, `6 s`) | `17 / 17` | **`0`** | `1.000` | `0.1136` | `0.2830` | `0.7301` | `7.87` | `1.10` | `0.6782` |
| **Pass 2 (`terrain: stairs`)** | `stairs`: `forward, lateral, yaw` (`vx ∈ [-1.5..2]`, `6 s`) | `17 / 17` | **`0`** | `1.000` | `0.3387` | `0.3395` | `0.5303` | `6.79` | `1.47` | `2.4302` |
| **Pass 3 (`+10 kg` payload)** | `flat` (`32.91 kg` total): `forward` (`vx ∈ [-2..3]`, `8 s`) | `10 / 10` | **`0`** | `1.000` | `0.4288` | `0.0796` | `0.6542` | `14.62` | `1.77` | `0.4707` |
| **Pass 4 (`0..8 m/s` sprint)** | `flat`: `forward` (`vx ∈ [0..8]`, `8 s`, `5.491 m/s` steady) | `9 / 9` | **`0`** | `1.000` | `0.7055` | `0.2556` | `0.5363` | `13.44` | `1.85` | `0.7718` |
| **Total** | All Organiser `dark` Batteries | **`101 / 101`** | **`0`** | **`1.000`** | — | — | — | — | — | — |

### 4.3 `farm_speed@3` Reference Suite (`30` Environments × `3` Seeds, `xterra_5040`) (`[measured]`)

* **Official `farm_speed@3` Score (`scoring_v2.md`, `5.54 m/s = 100 pts`):** **`84.451` points**, **`15 / 15` 100 m runs finished (`0` falls)** `[measured]`:

| 100 m Course (Driver-Steered) | Surface | Finished | `t100` per Seed (`s`) | Mean `t100` (`s`) | Mean `vx` per Seed (`m/s`) | Final Lateral Offset (`m`) | Course Points |
|---|---|---:|---|---:|---|---|---:|
| `course_marble` | Friction `0.4` | **`3 / 3`** | `[17.88, 17.90, 17.94]` | **`17.907`** | `[5.833, 5.824, 5.812]` | `[-0.212, -0.285, -0.366]` | **`100.80`** |
| `course_flat` | Flat ground | **`3 / 3`** | `[17.94, 17.94, 18.42]` | **`18.100`** | `[5.778, 5.774, 5.622]` | `[-0.537, -0.570, -0.585]` | **`99.74`** |
| `course_grass` | Friction `0.6`, `1.5 cm` bumps | **`3 / 3`** | `[20.64, 20.72, 20.86]` | **`20.740`** | `[4.987, 4.964, 4.932]` | `[-0.132, -0.221, -0.096]` | **`87.03`** |
| `course_bumps_5cm` | `5 cm` random bumps (100 m) | **`3 / 3`** | `[24.78, 23.30, 23.96]` | **`24.013`** | `[4.110, 4.387, 4.256]` | `[+0.106, -0.035, -0.063]` | **`75.22`** |
| `course_bumps_10cm` | `10 cm` random bumps (100 m) | **`3 / 3`** | `[29.74, 30.10, 31.28]` | **`30.373`** | `[3.395, 3.353, 3.224]` | `[+0.201, -0.216, +0.164]` | **`59.46`** |

* Additional `@3` scenarios: `cross_slope_5deg` (`3/3` survived, `score = 67.212`), `hard_stop_flat` (`3/3` survived, `score = 61.483`) `[measured]`.
* 28-scenario `v1.2.2` aggregate on `farm_speed@3`: `score = 60.620`, `falls = 7`, `self_collision_s = 0.600 s`, `leg_collision_s = 0.013 s` `[measured]`.

### 4.4 `farm_real@3` Reference Suite (`24` Sim-to-Real Environments × `3` Seeds, `xterra_5038`) (`[measured]`)

* **Official `farm_real@3` Score (`0.5 * mean + 0.5 * min`):** **`46.237`** (`mean = 59.488`, `min = 32.987` on `stand_push_250n`) `[measured]`.
* **Survival:** **`23 / 24` scenarios with `0` falls** (**`264 / 267 = 98.88 %`** trial survival); only `stress_push` had `3` falls on the maximum `push_p2_00` impulse (`12 / 15` survived) `[measured]`.
* **Collisions:** **`leg_collision_s = 0.000 s` (`0` leg-collision steps across all 24 scenarios)**; `self_collision_s = 2.760 s` solely during `stand_push_250n` (`3/3` survived without falling) `[measured]`.
* **Sim-to-real additions (`100 %` survival on all 8):** `course_grass` (`80.07`), `course_marble` (`77.21`), `low_friction` (`69.43`), `cross_slope_5deg` (`67.21`), `hard_stop_flat` (`61.48`), `steps_10cm` (`50.61`), `lateral_shuffle` (`43.98`), `stand_push_250n` (`32.99`) `[measured]`.

### 4.5 `farm_base@1` Reference Suite (`23` Suite `v1.2.2` Environments × `3` Seeds, `xterra_5031`) (`[measured]`)

* **Official `farm_base@1` Score:** **`57.086`**, `robust_speed_mps = 1.747 m/s` (`6.65 %` stress degradation), `nominal_top_speed_mps = 4.613 m/s` `[measured]`.
* **Scored Trial Survival:** **`509 / 516` (`98.64 %`)** (`7` scored falls: `4` high-speed stair trials `vx >= 3.50 m/s` on seed `s0` + `3` extreme `push_p2_00` trials); unscored `stress_drop`: `12 / 15` survived (`0.05`–`0.50 m` all `3/3` passed; `2.0 m` fails); unscored `stress_stairs`: `7 / 12` survived `[measured]`.
* **Collisions:** `self_collision_s = 0.600 s`, `leg_collision_s = 0.013 s` (`2` leg-collision steps, confined strictly to the `terrain_sweep_stairs` fall; **`0.000 s` across all other 22 scenarios**) `[measured]`.

### 4.6 `xfarm combined --sprint` (`3.0 m/s` Sprint-Stress, `17` Points × `3` Seeds) (`[measured]`)

* **`48 / 48` gated trials (`16 / 16` conditions × `3` seeds) survived with `0` falls** at `R_sprint_vx = 3.169 m/s` and `R_yaw_drift_deg = 0.75°`:
  - `nominal` (`3.169 m/s`), `voltage_0.9` (`3.072 m/s`), `kt_0.9` (`3.169 m/s`), `cmd_delay_20ms` (`3.169 m/s`), `cmd_delay_40ms` (`3.168 m/s`), `obs_delay_20ms` (`3.169 m/s`), `friction_0.6` (`3.169 m/s`), `friction_0.3` (`3.169 m/s`), `push_0.75` (`3.172 m/s`), `push_1.1` (`3.191 m/s`), `payload_5kg` (`3.169 m/s`), `payload_10kg` (`3.170 m/s`), `rolling_0.03` (`3.169 m/s`), `wheel_kd_x0.5` (`2.952 m/s`), `wheel_kd_x2` (`3.281 m/s`), `leg_friction_0.5nm` (`3.169 m/s`) `[measured]`.
* Only the ungated simultaneous 6-way torture condition (`combined_worst`: `90 %` voltage + `30/15 ms` cmd delay + `20 ms` obs delay + `mu = 0.4` + `+10 kg` payload + three `1.1 m/s` lateral pushes at `3.0 m/s`) tipped at `t = 4.3–5.3 s` `[measured]`.

---

## 5. Inference Latency & Known Limitations

1. **Single-Thread CPU Latency (`10,000` timed steps after `500` warmups, `torch.set_num_threads(1)`):**
   - **Apple M4 (`[measured]`):** `mean = 0.5188 ms`, `p50 = 0.4997 ms`, `p95 = 0.6120 ms`, **`p99 = 0.7968 ms`**, `max = 3.7603 ms`.
   - **Estimated Raspberry Pi Cortex-A76 at `10×` slowdown (`[assumed]` $\to$ `[computed]`):** `mean ≈ 5.19 ms`, **`p99 ≈ 7.97 ms`** against the `20.0 ms` (`50 Hz`) budget.
   - **Action Remaining:** `~/.xterra/pi.yaml` was unreachable during testing (`ssh` exit `255` — Pi offline/different network) `[measured]`. Run `xterra simulate --policy hybrid_gait/submission/final.pt --deploy hybrid_gait/submission/deploy.yaml --farm farm_base --env terrain_sweep_flat` once the Pi is powered on to record `[measured]` hardware timing.
2. **Gate & Torque Envelope:** Joint torque exceeds `80 %` of available DC-motor torque for `> 0.1 s` at `>= 0.50 m/s` and during turns (`gate = False` on `envsuite v1.2.2`, vs `70.3–73.9` `gate = True` `31.78 s`-dash entries on `benchmarks/LEADERBOARD.csv`) `[measured]`.
3. **Zero-Forward-Speed Turn/Strafe Guard:** Pure stationary lateral (`vx = 0, vy != 0`) and in-place yaw (`vx = 0, wz != 0`) commands are held near `0` by the wrapper's turn/stop guard, whereas steering while moving (`turn_at_speed` and all 5 `farm_speed` courses) tracks cleanly `[code]` `[measured]`.
4. **High-Speed Stairs (`>= 3.5 m/s`):** `C_field_s0` handles stairs cleanly up to `3.25 m/s` (`17/17` in `dark` `<= 2.0 m/s`, `47/51` in `terrain_sweep_stairs`), while `C_full_s2` (`hybrid_gait/candidates/C_full_s2/`) trained on stairs + drops achieves `0` falls across both `terrain_sweep_stairs` (`51/51`) and `stress_stairs` (`18/18`) `[measured]`.

---

## 6. Artifact & Cluster Job Index

* **Packaged Bundle (not submitted):** `hybrid_gait/submission/{final.pt,final_weights.pt,deploy.yaml,agent.yaml,MODEL_CARD.md}`
* **Preserved Candidates:** `hybrid_gait/candidates/{C_field_s0,C_full_s2,A3_s1}/`
* **Summaries:**
  - `hybrid_gait/runs/stage3_speed_fixes/stage3_summary.json` (`xterra_5016..5018` train, `xterra_5019..5021` eval)
  - `hybrid_gait/runs/round_c/round_c_summary.json` (`xterra_5025..5027` train, `xterra_5028..5030` eval)
* **Official `xfarm-cli` Multi-Farm Reference Outputs & Plots:**
  - `results/farm_base_v1/` (`xterra_5031`, `farm_base@1`, `23` envs)
  - `results/farm_real_v3/` (`xterra_5038`, `farm_real@3`, `24` envs)
  - `results/farm_speed_v3/` (`xterra_5040`, `farm_speed@3`, `30` envs + `300` PNG plots)
* **Organiser `dark` & `xfarm combined` Outputs:** `results/dark_eval_hs/{flat,terrain,payload_10kg,vx8_sprint}/` (`101/101` zero-fall rollouts + `41` PNG plots) and `results/combined_sprint/combined_table.json`
* **Full Technical Report (`48` pages, `109` graphs, all rollout & scenario ledgers):** `Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.pdf` & `Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.tex`

# T22 · Mapping the Speed Frontier Beyond F3v8_halfbound — Results

Date: 2026-11-20
Control: `work/runs/T21_speed-levers/F3v8_halfbound/` (`t18_B3s2/model_499.pt`)
Promoted Winner: `work/runs/T22_speed-limit/F3v9_vkp_w09/` (`final.pt`, `deploy.yaml`, `agent.yaml`)
Companion `kp=40` Standstill Variant: `work/runs/T22_speed-limit/F3v9_vkp/`
Static-`kp` Boundary Artifacts: `work/runs/T22_speed-limit/F3v9_kpc/`, `work/runs/T22_speed-limit/F3v9_kpc_w11/`

## 1. Speed-vs-Stability Frontier (130 Single-Process Variants across Scans `f1`–`f6`, `work/runs/T22_speed-limit/frontier.csv`)

Every scan variant ran `probe_t22.py` at `cmd = 7.0` (2 runs: `suite` + `human` seed 0) logging `t_100`, `vx_peak`, `vx_sust` (`4.0..15.0 s`), peak pitch/roll, `min_z`, `self_col`, and non-wheel floor contact steps (`nw_floor`). Control `F3v8_halfbound` on the same probe scored `t_100 = 16.66 s`, `vx_peak = 7.012 / 6.989 m/s`, `vx_sust = 6.559 / 6.547 m/s`, `pitch = 9.34 / 12.11 deg`, `roll = 6.03 / 6.27 deg`, `min_z = 0.341 / 0.317 m`, `self_col = 0`, `nw_floor = 0`.

1. **Productive speed levers above `F3v8_halfbound`**:
   - **Calf PD stiffness `kp_calf`** (`40 -> 58..65`): Alone, raising `kp_calf = 60` (`f3_kpca60`) jumped `vx_peak` from `7.012 -> 7.264 m/s`, `vx_sust` from `6.553 -> 6.651 m/s`, and `t_100` from `16.66 -> 16.48..16.56 s` (`0/2` falls, `nw=0`). Raising thigh stiffness slightly (`kp_thigh = 43..44`, `f2_kpth44`) added peak thrust (`7.059 m/s`).
   - **High-speed calf flexion bias + front crouch (`zdrop_hi = 0.024..0.030`, `calf_bias_hi = -0.05..-0.06`)**: Lowering front nominal height and increasing knee bend during gallop cut `t_100` (`f1_zd30`: `16.50..16.52 s`; `f3_cabias_m10`: `16.56..16.56 s`).
   - **Earlier command remap (`cmd_lo = 4.0, cmd_k = 1.2, cmd_cap = 6.8`)**: Faster transition out of the mid-speed region (`f1_cmdlo40`: `16.60..16.60 s`, `pk = 7.028`, `sust = 6.588`), while staying much cleaner than `cmd_cap = 7.2` on lateral drift and floor clearance when stacked (`f3_syn_g` `nw=0`, `16.36..16.38 s` vs `f3_syn_b` `nw=6`).
   - **Hip + wheel damping balance (`kd_hip = 1.15..1.25`, `wheel_kd = 0.9..1.1`)**: Curbed high-speed lateral drift (`y_max = 0.248..0.304 m`) and kept stopping / payload contacts cleanly at `nw = 0` (`f5_c_wkd11` `16.16..16.22 s`, `sust = 6.768 m/s`; `f5_c_hip125` `16.18..16.22 s`, `pk = 7.411 m/s`; `f6_vkp58_w09_h115` `16.18..16.22 s`, `pk = 7.455 m/s`).
   - **Virtual speed-scheduled `kp_eff` inside TorchScript (`kp_calf_hi = 58`, `kp_thigh_hi = 43`, `v_kp_lo..hi = 4.0..5.2`)**: Preserves `deploy.yaml` `kp = [40, 40, 40, 0]` at standstill, during standing pushes, and below gallop, then adds proportional position feedback `a_out = (kp_eff / kp_dep) * a_nom - ((kp_eff - kp_dep) / (scale * kp_dep)) * q_rel` using `joint_pos_rel` in `obs` (with `ff_hist` updated by `out - raw` so `actor` sees exact `raw` in `last_action`).

2. **Exact Instability, Non-Wheel Scuff, Standing-Push, and Collapse Boundaries**:
   - **Standing-push (`push78`) & `devgate` stiffness wall (static `kp_calf = 58` in `deploy.yaml`)**: Both `F3v9_kpc` and `F3v9_kpc_w11` passed `fastkill` (`0/40`, `0` sc, `0` nw) and `battery` (`0/39`), yet **failed** `push78` (`1/78`, `15.38–19.38 deg` pitch vs `F3v8` `0/78`, `6.20 deg`) and had higher standing creep (`0.387–0.414 m` vs `0.127 m`) plus `devgate` falls (`1/80` and `2/80`). `@diag` single-factor revert on `F3v9_kpc` `('single','left',5)` confirmed `kp_calf = 58 -> 40` restores `fell = 0, pitch = 4.8 deg` (virtual `kp_eff` solves this completely: `F3v9_vkp_w09` passes `push78` `0/78` at `6.11 deg` and `creep = 0.140–0.142 m`).
   - **Hard roll/stall crash (`f4_brk_cap12`: `cmd_cap = 12.0, cmd_k = 7.0`)**: **`1/2` FALL (`roll = 73.65 deg`, `y_max = 2.023 m`)**; excessive command jump stalls launch handover at `3.435 m/s` (`sust = 2.763 m/s`).
   - **Non-wheel floor scuffs (`zdrop_hi` / `calf_bias_hi` / `kd_hip` / `kd_calf` limits)**: `zdrop_hi >= 0.06` (`f3_zd06` `nw=4`, `f3_zd09` `nw=14`), `zdrop_hi = 0.14` (`f4_brk_zd14` `nw=15`, `y_max = 2.298 m`, `pitch = 16.27 deg`, slows to `17.54–17.72 s`), combined `zdrop_hi = 0.027` (`f5_c_zd27` `nw=7`) or `calf_bias_hi = -0.07` (`f5_c_cb07` `nw=1`), `deploy_kd_hip = 0.0` (`f3_hipkd00` `nw=7`, `pitch = 15.37 deg, roll = 13.12 deg`, `16.92–17.14 s`), `deploy_kd_calf = 0.10` @ `kp=60` (`f4_cakd10_60` `nw=4`, `pitch = 15.87 deg`), and `kp_calf_hi = 64` (`f6_vkp64_f3v8kd` `nw=4`).
   - **PD overshoot / frequency / geometry collapse (`0/2` falls, severe slowdown)**: `kp_calf >= 80..140` (`f3_kpca80` `16.92–17.08 s`, `f3_kpca100` `17.40–17.62 s`, `f4_brk_kpca140` `19.78–19.84 s`, `sust = 5.376 m/s`), `kp_thigh = 60..80` (`17.16–17.92 s`), `freq_scale_hi = 1.5..1.8` (`18.14–20.08 s`, `sust = 5.268–5.864 m/s`), `zdrop_hi = -0.02` (`18.52–20.70 s`, `sust = 5.780 m/s`), `rl_rr_split = 0.48` (`17.66–17.74 s`), `hind_zdrop_hi = +0.03` (`17.84–17.88 s`), `thigh_bias_hi = -0.15` (`pitch = 18.70 deg`, `16.94–16.98 s`).

## 2. Verified Section 9 Progression (`copykit.orgsim`, `@verifier`)

| Candidate | `kp / kd` (`deploy.yaml` + TS) | `dash` 100 m (6r, no reset) | `vx_sust` (m/s) | `vx_peak` (m/s) | `y_max` (m) | `stops` (4r) / nw | `switches` (30r) | `battery` (39r) / `vx_max` | `push78` | `devgate` (`s300, n=40`) |
|---|---|---|---|---|---|---|---|---|---|---|
| `F3v7` (T20) | `kp=40`, `kd=[1,1,1,0.5]` | `0/6`, `17.74..17.90` (med `17.75`) | `6.042..6.052` | `6.599` | `0.620` | `0/4`, `0` | `0/30` | `0/39`, `5.9957` | `0/78` | `7/40` dash, `0/40` stand (`7/80`) |
| `F3v8_halfbound` (T21) | `kp=40`, `kd=[1.0,0.2,0.05,0.8]` | `0/6`, `16.62..16.68` (med `16.65`) | `6.481..6.510` | `7.018` | `0.330` | `0/4`, `0` | `0/30` (`12.97 deg`) | `0/39`, `6.3828` | `0/78` (`6.20 deg`) | `0/40` dash, `0/40` stand (`0/80`) |
| `F3v9_kpc` | `kp=[40,43,58,0]`, `kd=[1.25,0.2,0.05,0.9]` | `0/6`, `16.18..16.26` (med `16.21`) | `6.662..6.704` | `7.411` | `0.333` | `0/4`, `0` | `0/30` (`13.23 deg`) | `0/39`, `6.6181` | **FAIL `1/78`** (`15.38 deg`) | `1/40` dash (`300`), `0/40` stand (`1/80`, `creep 0.387 m`) |
| `F3v9_kpc_w11` | `kp=[40,43,58,0]`, `kd=[1.15,0.2,0.05,1.1]` | `0/6`, `16.16..16.36` (med `16.25`) | `6.600..6.714` | `7.325` | `0.317` | `0/4`, `0` | `0/30` (`14.19 deg`) | `0/39`, `6.6037` | **FAIL `1/78`** (`19.38 deg`) | `2/40` dash, `2/40` exits, `0/40` stand (`2/80`, `creep 0.414 m`) |
| `F3v9_vkp` | `kp=40`, `kd=[1.0,0.2,0.05,0.8]` + TS `vkp` (`3.8..5.0`) | `0/6`, `16.22..16.40` (med `16.31`) | `6.594..6.672` | `7.334` | - | `0/4`, `20` (`v6_10kg`) | `0/30` (`13.10 deg`) | `0/39`, `6.6096` | **`0/78`** (`6.20 deg`) | `1/40` dash (`335`), `0/40` exits (`39/40` fin), `0/40` stand (`1/80`, `creep 0.129 m`) |
| **`F3v9_vkp_w09`** | `kp=40`, `kd=[1.15,0.2,0.05,0.9]` + TS `vkp` (`4.0..5.2`) | **`0/6`, `16.18..16.32` (med `16.23`)** | **`6.628..6.692`** | **`7.455`** | **`0.343`** | **`0/4`, `0`** | **`0/30` (`11.51 deg`)** | **`0/39`, `6.6318`** | **`0/78` (`6.11 deg`)** | `1/40` dash (`307`), `2/40` exits (`37/40` fin), `0/40` stand (`1/80`, `creep 0.142 m`) |

Additional verified checks on **`F3v9_vkp_w09`**:
- Contract & guards: `test_module_guards.py ... 6.5` PASS (`0.00e+00`), `debug_pkl = 0`, `leak_hits = []`, `self_collision_steps = 0` across all `dash`, `stops`, and `switches`.
- `dash` `tau > 0.8`: `max_tot = 17.04 s` / `max_run = 16.62 s`; `switches` `tau > 0.8`: `max_tot = 10.00 s` / `max_run = 10.00 s`, `stop_7to0 = 2.800 m`.
- Hands-off 100 m (`F_handsoff`, single-process): 0 kg `16.32 s`, `y_100 = -1.69 m`; 10 kg `20.12 s`, `y_100 = +3.36 m` (`0` falls).
- 10 kg payload driven dash (2 runs, single-process): `0/2` falls/exits, `t_100 = 20.02..20.08 s`, `vx_peak = 5.746..5.748 m/s`, `vx_sust = 5.325..5.336 m/s`, `self_col = 0`, `nw_floor = 0` (vs `F3v8_halfbound` `20.46..20.50 s`, `vx_peak = 5.613 m/s`, `nw_floor = 3` on seed 1).
- **Final Hidden Gate Course (`seed0=100, n=60`, 6 workers, no reset per worker, `work/runs/T22_speed-limit/verify_F3v9_vkp_w09_gate/verify_summary.json`)**:
  - `dash` (60 runs, seeds `100..159`): falls **`0/60 (<=4.9 %)`** (vs `F3v8_halfbound` `1/60`, `F3v7` `4/60`), lane exits `1/60 (<=7.7 %)` (seed `115`, `lane_exit`), finished `59/60`, `t100_median = 24.54 s`, `stop_dist_median = 1.624 m`.
  - `stand` (60 runs, 4 x 250 N x 0.1 s): falls **`0/60 (<=4.9 %)`**, `creep_median_m = 0.140 m`.
  - Combined (`all`, 120 runs): falls **`0/120 (<=2.5 %)`** (vs `F3v8_halfbound` `1/120 (<=3.9 %)`).

## 3. Verdict
**PASS / PROMOTE `F3v9_vkp_w09`**: `0/120 (<=2.5 %)` falls on the final hidden gate course (`0/60` dash, `0/60` stand), `0/78 (<=3.8 %)` on `push78`, `0/39` on `battery`, `0/40` on `fastkill`, `1/80` on `devgate` (`1/357` total falls across all verified runs), improving 100 m dash median from `17.75 s` (`F3v7`) -> `16.65 s` (`F3v8_halfbound`) -> **`16.23 s`** (`F3v9_vkp_w09`), peak velocity `6.599 -> 7.018 -> 7.455 m/s` (`+0.437 m/s` over `F3v8_halfbound`, `+0.856 m/s` over `F3v7`), sustained velocity `6.05 -> 6.50 -> 6.69 m/s`, and battery `vx_max` `5.9957 -> 6.3828 -> 6.6318 m/s`, with `0` self-collisions and `0` stop non-wheel floor contacts.

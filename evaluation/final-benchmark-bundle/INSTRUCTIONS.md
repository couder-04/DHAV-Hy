# End-to-End Benchmarking & Edge-Case Validation Protocol (DHAV-Hy Finalist MLPs)

This bundle contains **two finalist blind 50 Hz locomotion policies** for the **DHAV-Hy 16-DoF wheeled-legged quadruped**. Both are **single stateless `768-512-256` ELU MLPs (`3.97 MB`, `~0.129 ms` x86 1-thread, `~3–5 ms` on Raspberry Pi 4)** with **zero internal state, zero `reset()` requirement, and zero handwritten mode-switching logic**.

- **`candidate_A_v30_ppo_it030/` (Primary for `33–35 rad/s` + Zero Self-Contacts):**
  - Trained specifically for the organizers' **`33–35 rad/s` actual max wheel speed** hardware change (both XML damping and lower `v_nl` models) + flipped dyno braking curve.
  - Pre-validated in MuJoCo: **`0 / 297` self-contacts** across `vnl_33`, `damp_33`, `base_40`, `dark-main`, and `G3b`; **`4/4` `B2` 250 N hip & brake pushes (`0` falls)** on `vnl_33` and `base_40`; **`12/12` `±25°` ramps**; **`0/69` `dark-main` eval falls**; **`6.09 m/s`** OB peak (`5.22–5.54 m/s` clean `0ms/0noise`).
- **`candidate_B_v27_r1/` (High-Speed Alternative):**
  - Pre-validated in MuJoCo: **`74/84` pass / `80/84` safe (`base_40`)**, **`77/83` pass / `82/83` safe / `1` fall / `0` SC (`damp_33`)**, **`6/6` `B6` yaw**, **`6.15–6.24 m/s` clean** (`5.47 m/s` at `33 rad/s`), `10/12` `±25°` ramps. *(Note: had `4` falls / `2` SC on `vnl_33` and `1/8` `dark-main` SC.)*

**Goal of this benchmark:** Evaluate **both** candidates identically on **Isaac Sim**, **MuJoCo**, and **Raspberry Pi 4** across every nominal, hardware-change, and edge-case condition to:
1. Verify **zero falls** and **zero self-collisions** across all realistic & edge-case scenarios.
2. Uncover **any remaining edge cases** (launch stalls, braking tip-over, hip splay, knee clearance, yaw tracking, latency sensitivity, payload/CoM shift, or clean-vs-noisy IMU discrepancies).
3. Produce a final side-by-side comparison table and clear winner recommendation.

---

## 1. Strict Runtime & Physics Contract (DO NOT MODIFY)

Before running any test, verify your simulator/runner matches `deploy.yaml` **bit-for-bit** (a single mismatch silently corrupts rollouts):

| Parameter | Exact Required Value |
|---|---|
| **Control Rate** | `50 Hz` (`policy_dt = 0.02 s`) |
| **Wheel Geometry** | **Cylindrical wheels** (`r = 0.086 m`, half-width `0.027 m`), **NOT** spheres |
| **Approved PD Gains** | `kp = [40.0, 40.0, 40.0, 0.0]`, `kd = [1.15, 0.2, 0.05, 0.9]` (per leg: hip, thigh, calf, wheel) |
| **Joint Order (16-D)** | `FL, FR, RL, RR` × `(hip, thigh, calf, wheel)` |
| **Default Joint Pos** | `FL/FR: [0.0, 0.65, -1.44, 0.0]`, `RL/RR: [0.0, 0.87, -1.37528, 0.0]`; spawn `z = 0.45 m` |
| **Action Mapping** | Legs: `q_target = default + [0.125, 0.25, 0.25] * a`; Wheels: `w_target = clip(5.0 * a, -60, 60)` rad/s |
| **Observation Shape** | `(1, 600)` = `10` frames × `60` dims, **`term_major_oldest_first`** (first frame backfilled `10×`) |
| **Single-Step Obs (60-D)** | `[vel_cmd(3), base_ang_vel*0.25(3), projected_gravity(3), joint_pos_rel(16, wheels=0), joint_vel*0.05(16), last_action(16), pose_cmd(3, zeros)]` |
| **Actuator Limits** | Hip/Thigh: `40 N·m, v_nl=19.0315`; Calf: `80 N·m, v_nl=9.51575`; Wheel: `14 N·m` |
| **Statefulness** | **Stateless** (`final.pt` is a folded TorchScript MLP; `final_rslrl.pt` is also provided if your runner loads RSL-RL format) |

> **Critical Check:** Confirm `history_layout == term_major_oldest_first` (NOT `step_major_newest_first`) and `joint_pos_rel[3::4] == 0.0` (wheel positions zeroed).

---

## 2. Organizers' Hardware Change (`33–35 rad/s` Actual Max Wheel Speed)

Test **every core suite** under **both** physical realizations of `33–35 rad/s` actual free-spin wheel speed (plus `40 rad/s` baseline for reference):
- **Model A (`damp_33` / `damp_35` — XML viscous damping formula):** `v_nl = 45.0 rad/s`, wheel joint viscous damping `b_w = 0.10707` (`33 rad/s`, `2.84 m/s` rolling ceiling) or `b_w = 0.08317` (`35 rad/s`, `3.01 m/s`).
- **Model B (`vnl_33` / `vnl_35` — lower motor KV / bus voltage):** `b_w = 0.03389`, wheel `v_nl = 36.43 rad/s` (`33 rad/s`) or `v_nl = 38.85 rad/s` (`35 rad/s`).
- **Braking curve:** Test with the organizers' **flipped dyno leg curve** (`org_p50`: plateau `38.71 N·m` hip/thigh, `77.42 N·m` knee) AND pessimistic `60–85%` braking (`org_p85_brk60`).

---

## 3. Complete Test Matrix (Run for BOTH Candidate A & Candidate B)

### Suite 1 — Clean Zero-Noise / Zero-Delay Speed & Tracking Sweep (Isaac Sim & Filtered-IMU Parity)
- **Settings:** `obs_noise = 0`, `delay = 0 ms`, flat ground, `mu = 0.8`.
- **Wheel models:** `vnl_33`, `damp_33`, `vnl_35`, `damp_35`, `base_40`.
- **Commands:** Step from standstill (`1.0 s` stand) to `vx_cmd ∈ {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0}` for `12 s` each.
- **Also run:** **100 m dash from standstill** (`vx_cmd = 7.0` and `8.0`), recording time to `100 m`, `peak_1s_vx`, `mean_ss_vx`, lateral lane drift `|y_max|`, `COT`, `knee_min`, `same_side_wheel_min`, `roll_max`, `pitch_max`, falls, and self-contacts.
- **Check specifically for:**
  - Any **stuck-in-rolling launch stall** at `cmd = 6, 7, 8` under `33 rad/s`.
  - **Standstill creep** at `vx_cmd = 0.0` (must be `< 0.05 m`).

### Suite 2 — Latency, Jitter & Sensor Noise / Filtered-IMU Sensitivity
- **Settings:** Flat ground, `vx_cmd ∈ {3.0, 5.0, 6.0, 7.0, 8.0}`, `vnl_33` & `damp_33`.
- **Cases:**
  1. `20 ms` cmd delay + `1.0×` uniform `deploy.yaml` noise.
  2. `30 ms` cmd delay + `1.0×` noise + `5–10 ms` jitter + `3%` frame drops.
  3. **Clean/filtered IMU with lag:** `0×` noise + `10 ms` / `20 ms` IMU filter lag (verifies clean/filtered hardware IMU works cleanly).
  4. IMU gyro bias `±0.04 rad/s` + gravity tilt bias `±0.02`.

### Suite 3 — `250 N` Lateral Pushes (`0.1 s`) & Repeated Disturbances
- **Settings:** `20 ms` delay, `1.0×` noise, `vnl_33`, `damp_33`, `base_40`.
- **Cases (both `+250 N` and `-250 N` lateral):**
  1. Cruise (`vx = 4.0–5.0 m/s`) push at **CoM**, **RL hip**, **RR hip**, **FL hip**, **FR hip**.
  2. **Braking push:** `vx = 5.0 → 0.0 m/s` with `250 N` push at **RL hip** and **RR hip** during deceleration.
  3. **Double push:** Two `250 N` pushes `2.0 s` apart (verify stance recovers after the 1st push and survives the 2nd).
  4. **Standing push:** `250 N` push at `vx = 0.0 m/s` (must step/recover without collapsing or drifting away).

### Suite 4 — Terrain, Slopes, Obstacles & Friction Extremes
- **Steep ramps (`updn`):** `±15°` and `±25°` pitch ramps — standstill hold (`5 s`), climb (`vx = 1.0–2.0 m/s`), descend (`vx = 1.0–2.0 m/s`), and stop on ramp.
- **Side slopes:** `8°` and `10°` lateral roll slopes while cruising (`3.0–5.0 m/s`) and braking.
- **Combined slope:** `-15°` downhill + `8°` side slope (`B4_slope_down15_side8`).
- **Rough ground / bumps / obstacles:** Random `2–6 cm` bumps, `10 cm` box obstacles, uneven terrain (`scene_uneven.xml`).
- **Friction sweep:** Wet/slippery grass (`mu = 0.35, 0.40`) and high friction (`mu = 1.2`) during sprint, hard stop, and yaw turns.

### Suite 5 — Payload & CoM Offset (`10 kg` Spec)
- **Cases:** `5 kg` and `10 kg` rigid payload on base with CoM offsets `(±0.07, ±0.07, +0.14) m`.
- **Commands:** Standstill, cruise (`2–4 m/s`), sprint (`6–8 m/s`), hard brake (`6 → 0 m/s`), and `200–250 N` push with `10 kg` payload.
- **Check:** No flip on acceleration/braking, `hip_abd` stays reasonable, `0` self-contacts.

### Suite 6 — Controllability, Yaw, Braking & Edge-Case Command Patterns
- **Yaw (`B6`):** Spin-in-place (`wz = ±0.5, ±1.0 rad/s`) at `mu = 0.4, 0.8, 1.2`; turning while moving (`vx = 3.0–5.0 m/s, wz = ±0.5 rad/s`); slalom (`wz` alternating `+0.5 / -0.5`).
- **Omni / Reverse:** Sideways (`vy = ±0.5 m/s`), reverse (`vx = -0.5 m/s`), reverse immediately after a `6 m/s` sprint.
- **Emergency stop:** `7.0 → 0.0 m/s` step command on `mu = 0.4` and `mu = 0.8` (check no nose-dive / pitch-over).
- **Command chatter & transition hover:** Rapidly toggling `vx_cmd` between `2.5 ↔ 5.5 m/s` every `0.5 s` and hovering right at the Roll→Trot boundary (`3.0, 3.5, 4.0, 4.5, 5.0 m/s`).
- **Long endurance (`90 s` mission):** Mixed stand / cruise / sprint / turn / stop with no reset (check zero drift accumulation or instability).

### Suite 7 — Onboard Compute Latency (Raspberry Pi 4)
- Benchmark `final.pt` (`torch.jit.load`, `torch.set_num_threads(1)` and `2`, `1,000` iterations after `100` warmup) on RPi-4.
- **Target:** `p99 ≤ 6.0 ms` (hard competition limit `< 20.0 ms`).

---

## 4. Hard Rejection Gates & Decision Rubric

Log **every** scenario with: `passed`, `fell`, `fell_at_s`, `self_contact_steps`, `self_pairs`, `min_clearance_m`, `knee_min_m`, `same_side_wheel_min_m`, `roll_max_deg`, `pitch_max_deg`, `hip_abs_max_rolling`, `peak_1s_vx`, `mean_ss_vx`, `yaw_ratio`, `lane_max_m`, `cot`.

### Hard Safety Gates (ANY failure = flagged critical edge case)
1. **Falls:** `0` falls (`pitch` or `roll` must NEVER approach the `70°` hardware safety trip; sim gate `roll ≤ 35°`, `pitch ≤ 30°`).
2. **Self-Collisions:** `0` self-contact steps across all body/wheel/calf pairs (`min_clearance_m > 0`).
3. **Knee Clearance:** `knee_min_m ≥ 0.08 m` (calf link above ground).
4. **Rolling Hip Abduction:** `hip_abs_max_rolling ≤ 0.15 rad` during straight low-speed rolling.

### Final Selection Rule (Candidate A vs Candidate B)
1. **Primary criterion:** Strictly fewer **falls** and **self-collisions** across Isaac Sim + `vnl_33` + `damp_33` + `250 N` pushes + `10 kg` payload.
2. **Secondary criterion:** Higher sustained **100 m dash speed** & lower **COT** under `33–35 rad/s` (`0 ms` clean & `20 ms` delayed).
3. **Edge-case report:** List every failed or marginal scenario (e.g., `knee < 0.09 m`, `roll > 25°`, `self_contact > 0`, launch stall, or `vx_ratio < 0.7`) with exact parameters so we can patch any remaining gap before final hardware deployment.

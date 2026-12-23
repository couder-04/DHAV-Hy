# Part B — Build jobs & physical factor sets

Frozen reference for robot/world conditions: registry ranges, resolver rules, and **50 named factor sets** (5 batches × 10).

Case selection is Part A: [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md). Part B never changes which case ids belong to a stage.

---

## 1. Manual vs random

| Mode | Physical parameters |
|---|---|
| Default bench (no `--randomize`) | **Not random.** Case + profile/realism + `--with` / `--without` |
| Named batch sets | **Manual** `--with` bundles |
| `--randomize N` | **Halton** draws from `rand` (fuzz only; N = valid samples) |
| Official case `world` | From the scenario (+ explicit overlays only if requested) |

**Operator path:** named batches 1→5 with Part A stages. Reserve `--randomize` for a separate fuzz night.

---

## 2. How a job is built

```text
resolved_job = case_spec + allowed_factor_overlays (+ valid Halton draw)
```

Never mutate `case_spec`. Never apply a full named-set CLI verbatim onto a case that already owns physics.

```text
① case structure (case-owned payload / push / ramp / friction stay here)
② --profile / --realism
③ --with / --without → allowed_factor_overlays
     + wheel implicit-mode pin if W set without mode
④ --randomize (fuzz only): Halton rows that have rand AND are not pinned
⑤ validate fully resolved configuration
⑥ write job.json
```

**`--with` / implicit pins always win over `--randomize`.**

### What lands in `job.json`

| Block | Content |
|---|---|
| `case` | id, backend, scorer, full spec |
| `seed` / `profile` / `realism` | replication knobs |
| `factors` / `plan` | concrete physical + timing values |
| `draw` | `null` or Halton list (`halton_convention: "1-based"`, `original_halton_index`) |
| `link` | Pi address, `--rig-mode` (default subtract), ports |
| `notes` | e.g. stripped official package timing keys |

---

## 3. Overlay rule (filtered bundle)

| Catalog | Allowed overlays | Must preserve case-defined |
|---|---|---|
| `rob`, `om`, official | motor, voltage, kp, delays, sensing, `wheel_max_speed` (+ mode) | payload, push, ramp, joint friction |
| Other drive cases | Full named set (ranges + product) | n/a |

Example: Batch 5 set 48 on an organiser ramp case keeps the case’s ramp/payload; only motor / lag / wheel pins overlay.

`rand` bounds `--randomize` and `--with` overlays only. Case catalogs may exceed those ranges (e.g. rob 20 kg / 300 N).

---

## 4. Registry ranges

Bare `--with NAME` uses **add** (only when the factor is **included** — not a global default). `--randomize` samples **rand**.

| Factor | add | remove | rand |
|---|---:|---:|---|
| motor_strength_global | 0.85× | 1.0 | **[0.80, 1.0]** |
| kp_scale | (set explicitly; bare rare) | — | **[0.80, 1.15]** |
| supply_voltage | — | — | **[0.85, 1.0]** |
| joint_friction | — | — | **[0.0, 0.45]** N·m |
| wheel_friction | — | — | **[0.0, 0.12]** N·m |
| backlash | 0.005 rad | 0.0 | [0.0, 0.01] |
| joint_compliance | 0.0005 rad/N·m | 0.0 | [0.0, 0.001] |
| payload | 10 kg @ (0,0,14) cm | none | kg[0,10], x/y±7 cm, z=14, p_on 0.5 |
| push | 250 N × 0.1 s | none | N[150,270], s=0.1 |
| air_drag | 0.5 | 0.0 | [0.0, 1.0] |
| cable_drag | 3.0 N | 0.0 | [0.0, 6.0] |
| cable_tug | 2.0 N std | 0.0 | [0.0, 4.0] |
| ramp_deg | 10° | 0° | case-driven |
| gyro_noise | — | — | [0.0, 0.1] rad/s |
| gyro_bias | — | — | [0.0, 0.02] rad/s |
| encoder_offset | — | — | [0.0, 0.02] rad |
| frame_drop | — | — | [0.0, 0.06] |
| action_filter | 0.2 | 0.0 | [0.0, 0.4] |
| can_write_ms | 2.0 | 0.0 | [1.0, 4.0] |
| act_lag_ms | — | — | [0.0, 20.0] |
| act_jitter_ms | — | — | [0.0, 4.0] |
| obs_delay_ms | 4.0 | 0.0 | [0.0, 8.0] |
| load_sim | hw | off | auto\|hw\|off |
| **wheel_max_speed** | **34** (when included) | unset → original model | **[33, 35]** rad/s |
| **wheel_speed_mode** | **damp** (when W included without mode) | with W | `{damp, v_nl}` @ 50/50 |

**Hard product constraint** (named sets, `--with`, and Halton — no exceptions):

```text
motor_strength_global × supply_voltage ≥ 0.72
```

Independent floors multiply to `0.80 × 0.85 = 0.68`, so the product rule is required. `0.80 × 0.90 = 0.720` is the minimum voltage that pairs with the motor floor. **0.90 is that pairing, not the BMS cutoff** — BMS UV (~0.83) is why voltage `rand` starts at **0.85**.

Defaults when unset: `motor_strength_global=1.0`, `supply_voltage=1.0`. Do **not** invent a default W.

`--realism eval` ≈ hardware-like preset; set bundles still override.

**RIG:** default `--rig-mode subtract` → physics = REAL + MODEL only; RIG measured, not applied.

---

## 5. Wheel speed (`wheel_max_speed` + `wheel_speed_mode`)

Two different numbers — never conflate them:

| Symbol | Meaning | Typical value |
|---|---|---|
| Motor no-load `v_nl` | Torque–speed intercept | **45** rad/s on Batches 1–2 and in `damp` mode |
| `wheel_max_speed` W | **Actual** free-spin max | **33–35** (organiser hardware change) |

Both modes solve `14 * (1 - W / v_nl) = 0.2 + b_w * W`:

- **`damp`:** keep `v_nl = 45`, raise `b_w = (14*(1 - W/45) - 0.2) / W`
- **`v_nl`:** keep `b_w = 0.03388889`, lower `v_nl = 14W / (13.8 - b_w*W)`

| W | damp `b_w` | v_nl mode `v_nl` |
|---:|---:|---:|
| 33 | ≈0.107 | ≈36.43 |
| 34 | ≈0.095 | ≈37.64 |
| 35 | ≈0.083 | ≈38.85 |

### Meaning of `add`

`add` applies only when the factor is **included**. Batches 1–2 leave W **unset** (original wheel model). Batches 3–5 pin W explicitly. Bare `--with wheel_max_speed` → W=34, mode=`damp`.

### Coupled group

| Operator input | Behaviour |
|---|---|
| Neither set | Leave original wheel model; exclude both from Halton |
| `--without wheel_max_speed` | Also exclude mode; randomize neither |
| `--without wheel_speed_mode` while W set | **Error** |
| `--with wheel_max_speed=W` only | Pin mode=`damp`; mode not redrawn |
| `--with wheel_speed_mode=M` only | **Error** (mode without W) |
| Both `--with` | Both pinned |
| W eligible for randomize | Draw W and mode together (two Halton dims) |

### Batch 3–5 pins

- Speed **33** on sets 41, 42, 50; **35** on 21, 30; **34** elsewhere  
- Mode by set number: **odd → `damp`**, **even → `v_nl`**

HIL rejects W outside `[33, 35]` before any helper clip.

---

## 6. Validation

Validate **resolved** values (after profile and `--with`), not CLI args in isolation.

| Check | `--with` | `--randomize` |
|---|---|---|
| Product &lt; 0.72 | Error; print both resolved numbers | Skip index; advance until valid |
| Outside registered range | Error | Same |
| `wheel_max_speed` ∉ [33, 35] when set | Error | Same |
| `wheel_speed_mode` ∉ {damp, v_nl} when set | Error | Same |
| Mode without W | Error | n/a |

### Halton (`--randomize N`)

N means **N valid** configurations. Index starts at **1** (not 0). Store `halton_convention: "1-based"` and `original_halton_index` in `job.json`.

When the wheel group is eligible:

```text
u_w    = Halton(index, dim_wheel_w)
u_mode = Halton(index, dim_wheel_mode)
W      = 33 + 2 * u_w          # [33, 35)
mode   = damp if u_mode < 0.5 else v_nl
```

---

## 7. Day plan (with Part A stages)

| Day | Cases | Factors | Jobs |
|---:|---|---|---:|
| 1 | `stage1_smoke` (8) | Batch 1 full | 80 |
| 2 | `stage2_core` (15) | Batch 2 full | 150 |
| 3 | `stage3_command` (39) | Batch 3 full | 390 |
| 4 | `stage4_plant` (63) | Batch 4 full | 630 |
| 5 | `stage5_tracks` (15) | Batch 4 full (other cases) | 150 |
| 6 | `stage6_gate6` (32) | Batch 5 full | 320 |
| 7a | `stage7_organiser` (78) | Batch 5 full | 780 |
| 7b | `official_min_1` | **none** | **1** |
| | | | **2501** |

Batches are reusable libraries. Same `(case_id, set_id)` is never run twice. Pre-gate = `stage1_smoke`, not `quick`.

### `official_min_1`

```text
scenario   = official pi_nominal
batch      = none
randomize  = none
overlays   = none   # unless operator explicitly passes --with …
```

| Layer | Behaviour |
|---|---|
| Official package timing fields | **Stripped** by rig adapter |
| Explicit HIL `--with act_lag_ms` / … | Applied **after** strip, only if requested |
| Batch 5 timing | **Never** on `official_min_1` |

Optional escalation: `ob-realistic` (25) then `ob-stress` (9).

```bash
# Example: Batch 3 set 25 on stage3_command
SET='--realism eval --with payload=10/0/0/14 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp'

$PY ops_kit/hil/hil.py bench --policy P.pt --suite stage3_command --seeds 0 \
  --gate stage1_smoke $SET
```

---

## 8. Fifty factor sets — 5 batches × 10

Notation: `payload=K/X/Y/Z`, `push=N/S`.  
`W#` below means `--with wheel_max_speed=… --with wheel_speed_mode=…` (Batches 3–5 only).

### Batch 1 — Ideal / smoke (sets 01–10)

No wheel helper (W unset). Use with `stage1_smoke`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 01 | ideal_clean | `--realism off --without model --without payload --without push` |
| 02 | ideal_lpf | `--realism off --with action_filter=0.1` |
| 03 | sense_whisper | `--realism off --with gyro_noise=0.01 --with gyro_bias=0.002` |
| 04 | sense_light | `--realism off --with gyro_noise=0.02 --with encoder_offset=0.002` |
| 05 | delay_tiny | `--realism off --with can_write_ms=1 --with act_lag_ms=2 --with obs_delay_ms=2` |
| 06 | delay_small | `--realism off --with can_write_ms=2 --with act_lag_ms=4 --with obs_delay_ms=3` |
| 07 | motor_nom | `--realism off --with motor_strength_global=1.0 --with kp_scale=1.0` |
| 08 | motor_slight | `--realism off --with motor_strength_global=0.95 --with kp_scale=0.95` |
| 09 | friction_light | `--realism off --with joint_friction=0.1 --with wheel_friction=0.02` |
| 10 | batch1_mix | `--realism off --with can_write_ms=2 --with act_lag_ms=3 --with gyro_noise=0.015 --with action_filter=0.15` |

### Batch 2 — Light hardware (sets 11–20)

No wheel helper. Use with `stage2_core`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 11 | hw_delay_base | `--realism off --with can_write_ms=2 --with act_lag_ms=6 --with obs_delay_ms=4` |
| 12 | hw_delay_jit | `--realism off --with can_write_ms=2 --with act_lag_ms=6 --with act_jitter_ms=1 --with obs_delay_ms=4` |
| 13 | hw_backlash | `--realism off --with can_write_ms=2 --with act_lag_ms=6 --with backlash --with joint_compliance` |
| 14 | hw_motor_085 | `--realism off --with motor_strength_global=0.85 --with kp_scale=0.9 --with act_lag_ms=6` |
| 15 | hw_friction | `--realism off --with joint_friction=0.3 --with wheel_friction=0.05 --with act_lag_ms=6` |
| 16 | hw_sense | `--realism off --with gyro_noise=0.04 --with gyro_bias=0.008 --with encoder_offset=0.005 --with obs_delay_ms=4` |
| 17 | hw_drop | `--realism off --with frame_drop=0.02 --with action_filter=0.2 --with act_lag_ms=6` |
| 18 | hw_payload_light | `--realism off --with payload=4/0/0/14 --with act_lag_ms=6 --with can_write_ms=2` |
| 19 | hw_payload_side | `--realism off --with payload=5/3/0/14 --with act_lag_ms=6 --with gyro_bias=0.005` |
| 20 | batch2_mix | `--realism off --with can_write_ms=2 --with act_lag_ms=8 --with obs_delay_ms=4 --with backlash --with motor_strength_global=0.9 --with gyro_noise=0.03 --with payload=5/0/0/14 --with load_sim` |

### Batch 3 — Eval / organiser-like (sets 21–30)

`--realism eval` + wheel pins. Use with `stage3_command`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 21 | eval_plain | `--realism eval --with load_sim --with wheel_max_speed=35 --with wheel_speed_mode=damp` |
| 22 | eval_no_radio | `--realism eval --without rc_link --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 23 | eval_lag15 | `--realism eval --with act_lag_ms=15 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 24 | eval_obs8 | `--realism eval --with obs_delay_ms=8 --with act_lag_ms=10 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 25 | eval_payload10 | `--realism eval --with payload=10/0/0/14 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 26 | eval_payload_com | `--realism eval --with payload=8/4/-3/14 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 27 | eval_push250 | `--realism eval --with push=250/0.1 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 28 | eval_motor_drag | `--realism eval --with motor_strength_global=0.85 --with air_drag --with cable_drag --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 29 | eval_sense_mid | `--realism eval --with gyro_noise=0.06 --with gyro_bias=0.012 --with frame_drop=0.03 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 30 | batch3_mix | `--realism eval --with act_lag_ms=12 --with obs_delay_ms=5 --with payload=8/2/0/14 --with push=200/0.1 --with backlash --with motor_strength_global=0.85 --with load_sim --with wheel_max_speed=35 --with wheel_speed_mode=v_nl` |

### Batch 4 — Harsh compound (sets 31–40)

Use with `stage4_plant` / `stage5_tracks`. Filtered overlay on `rob`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 31 | harsh_delay | `--realism eval --with act_lag_ms=18 --with act_jitter_ms=3 --with obs_delay_ms=7 --with can_write_ms=3 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 32 | harsh_motor | `--realism eval --with motor_strength_global=0.80 --with kp_scale=0.80 --with supply_voltage=0.90 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 33 | harsh_friction | `--realism eval --with joint_friction=0.45 --with wheel_friction=0.12 --with backlash=0.008 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 34 | harsh_payload | `--realism eval --with payload=10/5/5/14 --with motor_strength_global=0.85 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 35 | harsh_push270 | `--realism eval --with push=270/0.1 --with payload=6/0/0/14 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 36 | harsh_sense | `--realism eval --with gyro_noise=0.08 --with gyro_bias=0.018 --with encoder_offset=0.015 --with frame_drop=0.05 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 37 | harsh_cable | `--realism eval --with cable_drag=5 --with cable_tug=3 --with air_drag=0.8 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 38 | harsh_lpf_drop | `--realism eval --with action_filter=0.35 --with frame_drop=0.04 --with act_lag_ms=14 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 39 | harsh_ramp10 | `--realism eval --with ramp_deg=10 --with payload=7/0/0/14 --with act_lag_ms=12 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 40 | batch4_mix | `--realism eval --with act_lag_ms=16 --with obs_delay_ms=6 --with motor_strength_global=0.80 --with kp_scale=0.80 --with payload=10/3/0/14 --with push=250/0.1 --with gyro_noise=0.07 --with backlash=0.008 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |

Set 40: voltage unset → default 1.0 → product 0.80 (legal under default profile). A profile with voltage 0.85 makes `0.80×0.85` fail validation.

### Batch 5 — Stress / near-edge (sets 41–50)

Use with `stage6_gate6` / `stage7_organiser`. Filtered overlay on `om`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 41 | stress_delay_max | `--realism eval --with act_lag_ms=20 --with act_jitter_ms=4 --with obs_delay_ms=8 --with can_write_ms=4 --with load_sim --with wheel_max_speed=33 --with wheel_speed_mode=damp` |
| 42 | stress_motor_floor | `--realism eval --with motor_strength_global=0.80 --with kp_scale=0.80 --with supply_voltage=0.90 --with load_sim --with wheel_max_speed=33 --with wheel_speed_mode=v_nl` |
| 43 | stress_friction_max | `--realism eval --with joint_friction=0.45 --with wheel_friction=0.12 --with backlash=0.008 --with joint_compliance=0.0008 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 44 | stress_payload_edge | `--realism eval --with payload=10/7/-7/14 --with motor_strength_global=0.80 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 45 | stress_push_edge | `--realism eval --with push=270/0.1 --with payload=10/0/0/14 --with motor_strength_global=0.85 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 46 | stress_sense_max | `--realism eval --with gyro_noise=0.1 --with gyro_bias=0.02 --with encoder_offset=0.02 --with frame_drop=0.06 --with obs_delay_ms=8 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 47 | stress_tether | `--realism eval --with cable_drag=6 --with cable_tug=4 --with air_drag=1.0 --with act_lag_ms=15 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 48 | stress_ramp25 | `--realism eval --with ramp_deg=25 --with payload=5/0/0/14 --with motor_strength_global=0.85 --with act_lag_ms=15 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=v_nl` |
| 49 | stress_all_plant | `--realism eval --with motor_strength_global=0.80 --with joint_friction=0.45 --with backlash=0.01 --with payload=10/5/0/14 --with push=250/0.1 --with load_sim --with wheel_max_speed=34 --with wheel_speed_mode=damp` |
| 50 | batch5_nuke | `--realism eval --with act_lag_ms=20 --with obs_delay_ms=8 --with can_write_ms=4 --with act_jitter_ms=4 --with motor_strength_global=0.80 --with kp_scale=0.80 --with supply_voltage=0.90 --with payload=10/7/7/14 --with push=250/0.1 --with gyro_noise=0.1 --with gyro_bias=0.02 --with frame_drop=0.06 --with action_filter=0.4 --with backlash=0.008 --with cable_drag=6 --with load_sim --with wheel_max_speed=33 --with wheel_speed_mode=v_nl` |

Set 44: same default-voltage note as set 40. Set 49 keeps backlash **0.01** (edge); 43 and 50 use **0.008**.

---

## 9. Validation appendix — range sweep resolutions

| Set | Old violation | Resolution |
|---:|---|---|
| 32 | kp 0.75; motor×volt 0.80×0.85=0.68 | kp 0.80; supply 0.90 |
| 33 | joint_friction 0.6 | 0.45 |
| 42 | motor 0.75, kp 0.65, supply 0.75 → product 0.56 | motor 0.80, kp 0.80, supply 0.90 |
| 43 | joint 1.0, wheel 0.2, backlash 0.01, compliance 0.001 | 0.45 / 0.12 / 0.008 / 0.0008 |
| 48 | 25° + 10 kg + motor 0.80 | 25° + payload 5 + motor 0.85 |
| 49 | motor 0.75, joint 0.8 | motor 0.80, joint 0.45; backlash stays 0.01 |
| 50 | motor 0.75, kp 0.6, supply 0.75, push 270, backlash 0.01 | motor 0.80, kp 0.80, supply 0.90, push 250, backlash 0.008 |

No other set in 01–50 violates the new ranges under default profiles. `kp_scale=1.15` is randomize high side only.

---

## 10. Editing / regenerating sets

1. Keep **5 × 10** and increasing toughness.  
2. Stay inside §4 `rand` (or document out-of-range).  
3. Satisfy product ≥ 0.72 on every named set.  
4. Prefer manual `--with` for the ladder; Halton for fuzz only.  
5. Do not put factor bundles into Part A suite membership.

---

## 11. Randomize mode (optional, not the ladder)

```bash
$PY ops_kit/hil/hil.py bench --policy P.pt --suite stage3_command --randomize 40 --master-seed 7
```

Orthogonal to the 50 named sets. `--with` pins win; Halton fills unpinned eligible rows; N valid samples; 1-based indices.

---

## 12. Related

- Part A (stages / 250 / official_min_1): [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md)  
- Latency: REAL / MODEL / RIG; default RIG subtracted  
- Commands: [HIL_CMDS.md](../HIL_CMDS.md)

# Part B — Build jobs & physical factor sets

> **Current as of 6 Dec 2026.** Every set and range below is the code's (`factor_sets.py`, `factors.yaml`,
> `physical_limits.py`; `hil.py list --limits` prints the limits). All 50 sets sit inside the physical limits:
> MODEL delay sum up to 30 ms, jitter up to 10 ms, lost frames up to 3 %, leg torque not below 0.70, gains 0.8-1.2,
> payload up to 10 kg, push up to 250 N / 25 N.s, slope up to 25 deg, floor mu not below 0.30, wheel no-load
> 33-35 rad/s. A value outside a limit is refused unless `--allow-stress` is given, and then the run is a
> diagnostic. `--batch stage` gives each ladder case the ten sets of its own stage (2140 jobs, 0 stress); a factor
> a world does not model is listed under `not_applied` in the job file (633 of the 2140). What changed and why:
> [HIL_FULL_PIPELINE_AUDIT.md](HIL_FULL_PIPELINE_AUDIT.md).

Frozen reference for robot/world conditions: registry ranges, resolver rules, and **50 named factor sets** (5 batches × 10).

Case selection is Part A: [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md). Part B never changes which case ids belong to a stage.

---

## 1. Manual vs random

| Mode | Physical parameters |
|---|---|
| Default bench (no `--randomize`) | **Not random.** Case + profile/realism + `--with` / `--without` |
| Named batch sets | **Manual** `--with` bundles |
| `--randomize N` | **Scrambled Sobol** draws from `rand` (fuzz only; N = valid samples inside the physical limits) |
| Official case `world` | From the scenario (+ explicit overlays only if requested) |

**Operator path:** named batches 1→5 with Part A stages. Reserve `--randomize` for a separate fuzz night.

---

## 2. How a job is built

```text
resolved_job = case_spec + allowed_factor_overlays (+ valid Sobol draw)
```

Never mutate `case_spec`. Never apply a full named-set CLI verbatim onto a case that already owns physics.

```text
① case structure (case-owned payload / push / ramp / friction stay here)
② --profile / --realism
③ --with / --without → allowed_factor_overlays
     + the batch's wheel no-load pin (sets 21-50)
④ --randomize (fuzz only): Sobol rows that have rand AND are not pinned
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
| `draw` | `null` or the Sobol draw (`qmc: "sobol_scramble"`, `qmc_index` h, `master_seed`, valid index `i` from 1, drawn values) |
| `link` | Pi address, `--rig-mode` (default subtract), ports |
| `notes` | e.g. stripped official package timing keys |

---

## 3. Overlay rule (filtered bundle)

| Catalog | Allowed overlays | Must preserve case-defined |
|---|---|---|
| `rob`, `om`, official | motor, voltage, kp, delays, sensing, `wheel_max_speed` | payload, push, ramp, joint friction |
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
| push | 250 N × 0.1 s | none | N[150,250], s=0.1 |
| air_drag | 0.5 | 0.0 | [0.0, 1.0] |
| cable_drag | 3.0 N | 0.0 | [0.0, 6.0] |
| cable_tug | 2.0 N std | 0.0 | [0.0, 4.0] |
| ramp_deg | 10° | 0° | case-driven |
| gyro_noise | — | — | [0.0, 0.1] rad/s |
| gyro_bias | — | — | [0.0, 0.02] rad/s |
| encoder_offset | — | — | [0.0, 0.02] rad |
| frame_drop | — | — | [0.0, 0.03] |
| action_filter | 0.2 | 0.0 | [0.0, 0.4] |
| can_write_ms | 2.0 | 0.0 | [1.0, 4.0] |
| act_lag_ms | — | — | [0.0, 20.0] |
| act_jitter_ms | — | — | [0.0, 4.0] |
| obs_delay_ms | 4.0 | 0.0 | [0.0, 8.0] |
| load_sim | hw | off | auto\|hw\|off |
| **wheel_max_speed** | **34** | 34 (every world runs 34 when unset) | **[33, 35]** rad/s |

**Compulsory 20 ms command to motor** (every set, every mode): `can_write_ms` + the 2.5 ms motor-frame wait +
`act_lag_ms` is at least 20 ms. A lower `act_lag_ms` runs at `17.5 - can_write_ms` instead, and the job notes
say so; a fixed delay (`--fixed-delay-ms`) stands in for CAN write and the motor frame. That command delay +
`obs_delay_ms` is held to 30 ms, the team's cap (the policy's trained delay range; the organisers set none,
`imp.txt` line 42). A profile's drawn sensor age is clipped to fit; a pinned `obs_delay_ms` past it, or a Sobol
draw past it, is rejected and the next index is tried.

**Hard product constraint** (named sets, `--with`, and Sobol — no exceptions without `--allow-stress`):

```text
motor_strength_global × supply_voltage ≥ 0.72
```

Independent floors multiply to `0.80 × 0.85 = 0.68`, so the product rule is required. `0.80 × 0.90 = 0.720` is the minimum voltage that pairs with the motor floor. **0.90 is that pairing, not the BMS cutoff** — BMS UV (~0.83) is why voltage `rand` starts at **0.85**.

Defaults when unset: `motor_strength_global=1.0`, `supply_voltage=1.0`. Do **not** invent a default W.

`--realism eval` ≈ hardware-like preset; set bundles still override.

**RIG:** default `--rig-mode subtract` → physics = REAL + MODEL only; RIG measured, not applied.

---

## 5. Wheel speed (`wheel_max_speed`)

One number: the wheel motor's **no-load speed W**, measured at 33–35 rad/s, absolute. Every world runs the
measured law when it is not set:

```text
tau_wheel = clip(14 * (1 - v / W), -14, 14)  N·m     (W = 34 unless pinned; v is the wheel speed)
```

Supply voltage and motor strength scale the torque, never W: a tired battery gives less torque, not a lower
no-load speed. The rolling ceiling is W × 0.086 m = 2.92 m/s at 34. The old `wheel_speed_mode` (`damp` / `v_nl`,
which solved the deploy.yaml 45 rad/s law for W) is gone; so is any 45 rad/s wheel outside `--wheel-model legacy`,
kept only to replay logs recorded on it.

| Operator input | Behaviour |
|---|---|
| Not set | W = 34 |
| `--with wheel_max_speed=W` | W pinned; refused outside [33, 35] unless `--allow-stress` |
| `--randomize` | W drawn from [33, 35] when not pinned |

### Batch 3–5 pins

- **33** on sets 41, 42, 50; **35** on 21, 30; **34** on every other set from 21 (`factor_registry.batch_wheel_pin`)
- Sets 1–20 leave W unset, which is the same 34 rad/s motor

---

## 6. Validation

Validate **resolved** values (after profile and `--with`), not CLI args in isolation.

| Check | `--with` | `--randomize` |
|---|---|---|
| Product &lt; 0.72 | Error; print both resolved numbers | Skip index; advance until valid |
| Outside registered range or a physical limit | Error (stress run with `--allow-stress`) | Same skip |
| `wheel_max_speed` ∉ [33, 35] when set | Error | Same skip |
| MODEL delay sum above 30 ms | Error | Same skip |

### Sobol (`--randomize N`)

N means **N valid** configurations. The scrambled Sobol engine is seeded by `--master-seed`; the raw index h
advances on every reject, and the valid index `i` counts from 1. One dimension per eligible factor (sorted by
name); an auxiliary generator `[master_seed, 0xC9]` draws the discrete choices. Episode seeds are `[S, i]`.

---

## 7. Day plan (with Part A stages)

| Day | Cases | Factors | Jobs |
|---:|---|---|---:|
| 1 | `stage1_smoke` (7) | Batch 1 full | 70 |
| 2 | `stage2_core` (14) | Batch 2 full | 140 |
| 3 | `stage3_command` (39) | Batch 3 full | 390 |
| 4 | `stage4_plant` (50) | Batch 4 full | 500 |
| 5 | `stage5_tracks` (14) | Batch 4 full (other cases) | 140 |
| 6 | `stage6_gate6` (16) | Batch 5 full | 160 |
| 7a | `stage7_organiser` (74) | Batch 5 full | 740 |
| 7b | `official_min_1` | **none** | **1** |
| | | | **2141** |

Batches are reusable libraries. Same `(case_id, set_id)` is never run twice. Pre-gate = `stage1_smoke`, not `quick`.
`hil.py bench --suite ladder --batch stage` builds exactly this (`--dry-run`: 2140 runs, ≈736.8 min on one board).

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

Optional escalation: `ob-realistic` (25). `ob-stress` (9) is a diagnostic (`--allow-stress`), never a verdict.

```bash
# Example: Batch 3 set 25 on stage3_command
SET='--realism eval --with payload=10/0/0/14 --with load_sim --with wheel_max_speed=34'

$PY ops_kit/hil/hil.py bench --policy P.pt --suite stage3_command --seeds 0 \
  --gate stage1_smoke $SET
# the same, by number
$PY ops_kit/hil/hil.py bench --policy P.pt --suite stage3_command --seeds 0 --set 25
```

---

## 8. Fifty factor sets — 5 batches × 10

Generated from `factor_sets.py`. Notation: `payload=K/X/Y/Z`, `push=N/S`. Sets 21–50 pin `wheel_max_speed` (§5).

### Batch 1 — Nominal / smoke (sets 01–10)

The nominal robot with its normal modelled latency; there is no ideal set. Use with `stage1_smoke`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 01 | nominal_clean | `--realism off --without payload --without push` |
| 02 | nominal_lpf | `--realism off --with action_filter=0.1` |
| 03 | sense_whisper | `--realism off --with gyro_noise=0.01 --with gyro_bias=0.002` |
| 04 | sense_light | `--realism off --with gyro_noise=0.02 --with encoder_offset=0.002` |
| 05 | delay_tiny | `--realism off --with can_write_ms=1 --with act_lag_ms=2 --with obs_delay_ms=2` |
| 06 | delay_small | `--realism off --with can_write_ms=2 --with act_lag_ms=4 --with obs_delay_ms=3` |
| 07 | motor_nom | `--realism off --with motor_strength_global=1.0 --with kp_scale=1.0` |
| 08 | motor_slight | `--realism off --with motor_strength_global=0.95 --with kp_scale=0.95` |
| 09 | friction_light | `--realism off --with joint_friction=0.1 --with wheel_friction=0.02` |
| 10 | batch1_mix | `--realism off --with can_write_ms=2 --with act_lag_ms=3 --with gyro_noise=0.015 --with action_filter=0.15` |

### Batch 2 — Light hardware (sets 11–20)

Use with `stage2_core`.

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
| 21 | eval_plain | `--realism eval --with load_sim --with wheel_max_speed=35` |
| 22 | eval_no_radio | `--realism eval --with load_sim --with wheel_max_speed=34 --without rc_link` |
| 23 | eval_lag15 | `--realism eval --with act_lag_ms=15 --with load_sim --with wheel_max_speed=34` |
| 24 | eval_obs8 | `--realism eval --with obs_delay_ms=8 --with act_lag_ms=10 --with load_sim --with wheel_max_speed=34` |
| 25 | eval_payload10 | `--realism eval --with payload=10/0/0/14 --with load_sim --with wheel_max_speed=34` |
| 26 | eval_payload_com | `--realism eval --with payload=8/4/-3/14 --with load_sim --with wheel_max_speed=34` |
| 27 | eval_push250 | `--realism eval --with push=250/0.1 --with load_sim --with wheel_max_speed=34` |
| 28 | eval_motor_drag | `--realism eval --with motor_strength_global=0.85 --with air_drag --with cable_drag --with load_sim --with wheel_max_speed=34` |
| 29 | eval_sense_mid | `--realism eval --with gyro_noise=0.06 --with gyro_bias=0.012 --with frame_drop=0.03 --with load_sim --with wheel_max_speed=34` |
| 30 | batch3_mix | `--realism eval --with act_lag_ms=12 --with obs_delay_ms=5 --with payload=8/2/0/14 --with push=200/0.1 --with backlash --with motor_strength_global=0.85 --with load_sim --with wheel_max_speed=35` |

### Batch 4 — Harsh compound (sets 31–40)

Use with `stage4_plant` / `stage5_tracks`. Filtered overlay on `rob`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 31 | harsh_delay | `--realism eval --with act_lag_ms=17 --with act_jitter_ms=3 --with obs_delay_ms=7 --with can_write_ms=3 --with load_sim --with wheel_max_speed=34` |
| 32 | harsh_motor | `--realism eval --with motor_strength_global=0.80 --with kp_scale=0.80 --with supply_voltage=0.90 --with load_sim --with wheel_max_speed=34` |
| 33 | harsh_friction | `--realism eval --with joint_friction=0.45 --with wheel_friction=0.12 --with backlash=0.008 --with load_sim --with wheel_max_speed=34` |
| 34 | harsh_payload | `--realism eval --with payload=10/5/5/14 --with motor_strength_global=0.85 --with load_sim --with wheel_max_speed=34` |
| 35 | harsh_push250 | `--realism eval --with push=250/0.1 --with payload=6/0/0/14 --with load_sim --with wheel_max_speed=34` |
| 36 | harsh_sense | `--realism eval --with gyro_noise=0.08 --with gyro_bias=0.018 --with encoder_offset=0.015 --with frame_drop=0.03 --with load_sim --with wheel_max_speed=34` |
| 37 | harsh_cable | `--realism eval --with cable_drag=5 --with cable_tug=3 --with air_drag=0.8 --with load_sim --with wheel_max_speed=34` |
| 38 | harsh_lpf_drop | `--realism eval --with action_filter=0.35 --with frame_drop=0.03 --with act_lag_ms=14 --with load_sim --with wheel_max_speed=34` |
| 39 | harsh_ramp10 | `--realism eval --with ramp_deg=10 --with payload=7/0/0/14 --with act_lag_ms=12 --with load_sim --with wheel_max_speed=34` |
| 40 | batch4_mix | `--realism eval --with act_lag_ms=16 --with obs_delay_ms=6 --with motor_strength_global=0.80 --with kp_scale=0.80 --with payload=10/3/0/14 --with push=250/0.1 --with gyro_noise=0.07 --with backlash=0.008 --with load_sim --with wheel_max_speed=34` |

Set 40: voltage unset → default 1.0 → product 0.80 (legal under default profile). A profile with voltage 0.85 makes `0.80×0.85` fail validation.

### Batch 5 — On the limits (sets 41–50)

Every value ON a physical limit, none past it. Use with `stage6_gate6` / `stage7_organiser`. Filtered overlay on `om`.

| Set | Name | CLI factor fragment |
|---:|---|---|
| 41 | edge_delay_max | `--realism eval --with act_lag_ms=15 --with act_jitter_ms=4 --with obs_delay_ms=8 --with can_write_ms=4 --with load_sim --with wheel_max_speed=33` |
| 42 | edge_motor_floor | `--realism eval --with motor_strength_global=0.80 --with kp_scale=0.80 --with supply_voltage=0.90 --with load_sim --with wheel_max_speed=33` |
| 43 | edge_friction_max | `--realism eval --with joint_friction=0.45 --with wheel_friction=0.12 --with backlash=0.008 --with joint_compliance=0.0008 --with load_sim --with wheel_max_speed=34` |
| 44 | edge_payload | `--realism eval --with payload=10/7/-7/14 --with motor_strength_global=0.80 --with load_sim --with wheel_max_speed=34` |
| 45 | edge_push | `--realism eval --with push=250/0.1 --with payload=10/0/0/14 --with motor_strength_global=0.85 --with load_sim --with wheel_max_speed=34` |
| 46 | edge_sense_max | `--realism eval --with gyro_noise=0.1 --with gyro_bias=0.02 --with encoder_offset=0.02 --with frame_drop=0.03 --with obs_delay_ms=8 --with load_sim --with wheel_max_speed=34` |
| 47 | edge_tether | `--realism eval --with cable_drag=6 --with cable_tug=4 --with air_drag=1.0 --with act_lag_ms=15 --with load_sim --with wheel_max_speed=34` |
| 48 | edge_ramp25 | `--realism eval --with ramp_deg=25 --with payload=5/0/0/14 --with motor_strength_global=0.85 --with act_lag_ms=15 --with load_sim --with wheel_max_speed=34` |
| 49 | edge_all_plant | `--realism eval --with motor_strength_global=0.80 --with joint_friction=0.45 --with backlash=0.01 --with payload=10/5/0/14 --with push=250/0.1 --with load_sim --with wheel_max_speed=34` |
| 50 | batch5_edge_all | `--realism eval --with act_lag_ms=15 --with obs_delay_ms=8 --with can_write_ms=4 --with act_jitter_ms=4 --with motor_strength_global=0.80 --with kp_scale=0.80 --with supply_voltage=0.90 --with payload=10/7/7/14 --with push=250/0.1 --with gyro_noise=0.1 --with gyro_bias=0.02 --with frame_drop=0.03 --with action_filter=0.4 --with backlash=0.008 --with cable_drag=6 --with load_sim --with wheel_max_speed=33` |

Set 44: same default-voltage note as set 40. Set 49 keeps backlash **0.01** (edge); 43 and 50 use **0.008**.

---

## 9. Validation appendix — how the sets reached the limits

| Set | Old value | Now | Why |
|---:|---|---|---|
| 01, 02 | `ideal_clean`, `ideal_lpf` (`--without model`) | `nominal_clean`, `nominal_lpf` | an ideal robot is not a robot |
| 32 | kp 0.75; motor×volt 0.80×0.85=0.68 | kp 0.80; supply 0.90 | product floor |
| 33 | joint_friction 0.6 | 0.45 | friction cap |
| 35, 45 | push 270 N | 250 N (`harsh_push250`, `edge_push`) | the organisers' push |
| 36, 38, 46, 50 | frame_drop 0.04–0.06 | 0.03 | lost frames at most 3 % |
| 41, 50 | act_lag 20 ms (sum 32 ms) | 18 ms (sum 30 ms) | MODEL delay sum |
| 21–50 eval default | act_lag 20 ms (32.5 ms with the motor frame) | 17 ms (29.5 ms) | 6 Dec: the sum counts the 2.5 ms motor-frame wait |
| 31 | act_lag 18 ms (30.5 ms with the motor frame) | 17 ms (29.5 ms) | 6 Dec: the sum counts the motor-frame wait |
| 41, 50 | act_lag 18 ms (32.5 ms with the motor frame) | 15 ms (29.5 ms) | 6 Dec: the sum counts the motor-frame wait |
| 21–50 eval default | act_lag 17 ms | no lag of its own: the 20 ms minimum (15.5 ms lag with CAN 2, 28 ms with an 8 ms sensor age) | 6 Dec: command to motor is never under 20 ms |
| 5, 6, 10–15, 17–20, 23, 24, 30, 38, 39, 47, 48 | act_lag 2–15 ms as written | runs at `17.5 - can_write_ms` (15.5 ms with CAN 2, 16.5 on set 5) | 6 Dec: command to motor is never under 20 ms; 31, 40, 41, 50 already reach it |
| 42 | motor 0.75, kp 0.65, supply 0.75 → product 0.56 | motor 0.80, kp 0.80, supply 0.90 | product floor |
| 43 | joint 1.0, wheel 0.2, backlash 0.01, compliance 0.001 | 0.45 / 0.12 / 0.008 / 0.0008 | caps |
| 48 | 25° + 10 kg + motor 0.80 | 25° + payload 5 + motor 0.85 | |
| 49 | motor 0.75, joint 0.8 | motor 0.80, joint 0.45; backlash stays 0.01 | |
| 41–50 | `stress_*` names | `edge_*` | on the limits, not past them |
| 21–50 | `wheel_speed_mode=damp/v_nl` | gone | one absolute no-load speed (§5) |

`tests/test_physical_limits.py` checks all 50 sets against the limits. `kp_scale=1.15` is randomize high side only.

---

## 10. Editing / regenerating sets

1. Keep **5 × 10** and increasing toughness.  
2. Stay inside §4 `rand` (or document out-of-range).  
3. Satisfy product ≥ 0.72 on every named set.  
4. Prefer manual `--with` for the ladder; Sobol for fuzz only.
5. Stay inside `physical_limits.py` (the test above fails otherwise).  
6. Do not put factor bundles into Part A suite membership.

---

## 11. Randomize mode (optional, not the ladder)

```bash
$PY ops_kit/hil/hil.py bench --policy P.pt --suite stage3_command --randomize 40 --master-seed 7
```

Orthogonal to the 50 named sets. `--with` pins win; Sobol fills unpinned eligible rows; N valid samples; valid index from 1.

---

## 12. Related

- Part A (stages / 214 / official_min_1): [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md)  
- Latency: REAL / MODEL / RIG; default RIG subtracted  
- Commands: [HIL_CMDS.md](../HIL_CMDS.md)

# Part A — Select test cases

> **Current as of 6 Dec 2026** (`hil.py list`, `catalog.py check`). Every count below is the catalog after the
> realism pass: cases the real robot cannot meet are **stress** (64, `--allow-stress` only), ideal worlds and second
> copies are **removed** (48), stairs / drops run **unscored** (31). Why each changed:
> [HIL_FULL_PIPELINE_AUDIT.md](HIL_FULL_PIPELINE_AUDIT.md).

Operator ladder for HIL case selection. Counts checked against the xTerra tree (2026-12-06).  
Physical parameters are **not** chosen here — see [PART_B_PHYSICAL_FACTOR_SETS.md](PART_B_PHYSICAL_FACTOR_SETS.md).

---

## 1. What “select test cases” means

```text
suite name / filters
        │
        ▼
ordered list of case ids
        │  (optionally × seeds × profiles)
        │  (optionally + official picks)
        │  (optionally + --randomize episode slots — still case ids)
        ▼
hand off to Part B (build jobs)
```

**You choose which scenarios run.** Part A never sets motor friction, payload kg, etc.

---

## 2. Primary ladder — seven disjoint stages

| Stage | Suite id | N | Batch (Part B) | Role |
|---:|---|---:|---|---|
| 1 | `stage1_smoke` | **7** | Batch 1 | Cable + policy alive |
| 2 | `stage2_core` | **14** | Batch 2 | Rest of std + HIL ramps |
| 3 | `stage3_command` | **39** | Batch 3 | Command space + gate-only |
| 4 | `stage4_plant` | **50** | Batch 4 | Battery + robustness (known tracks) |
| 5 | `stage5_tracks` | **14** | Batch 4 (reuse) | Rand + terra (unseen / soft) |
| 6 | `stage6_gate6` | **16** | Batch 5 | Gate6 engineering only |
| 7 | `stage7_organiser` | **74** | Batch 5 (reuse) | Organiser bench only |
| | **Ladder total** | **214** | | |

```text
7 + 14 + 39 + 50 + 14 + 16 + 74 = 214
```

```mermaid
flowchart LR
  s1[stage1_smoke_7]
  s2[stage2_core_14]
  s3[stage3_command_39]
  s4[stage4_plant_50]
  s5[stage5_tracks_14]
  s6[stage6_gate6_16]
  s7[stage7_organiser_74]
  ob[official_min_1]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6 --> s7
  s7 --> ob
```

**Jobs (1 seed × 10 factor sets per batch):** `214 × 10 = 2140` drive jobs, plus **1** official nominal → **2141**.
`--dry-run` estimates 736.8 min (≈12.3 h) on one board; the two-board farm splits it, ≈6.1 h.

Toughness is **catalog order**, not case order. Stage 2 still holds `temple_*` and `ramp25_*` (longer than some stage 3 flats). Leave them in stage 2.

### 2.1 From 250 raw stage cases to 214

The raw catalogs held 250 stage cases. 48 of them are stress cases, ideal worlds or duplicates, and stage 6 gained
the 12 `combined` ground cases that take the place of the launcher's 12 `hard` ones: 250 − 48 + 12 = 214.

| Stage | Raw | Out | Why |
|---:|---:|---:|---|
| 1 | 8 | 1 | `std/slip_6`: ice mu 0.08–0.15 (floor below mu 0.30) |
| 2 | 15 | 1 | `std/slip_full`: the same ice |
| 3 | 39 | 0 | |
| 4 | 63 | 13 | `bat/gusts_4` (130 N gale), `bat/marble_6` (mu 0.12); 9 `rob` stress (mu 0.1–0.2, 15–20 kg, 300 N, 50 N·s); 2 `rob` duplicates |
| 5 | 15 | 1 | `terra/mixed_soft`: wet-marble patch mu 0.15 |
| 6 | 32 | 28, +12 | 4 `L_ideal` (a mathematical robot), 24 `S_hard` / `S_delay_x` (delay above 30 ms, torque to 0.68); + 12 `S_combined` |
| 7 | 78 | 4 | 3 duplicates (`ps_uneven10_vx+2`, `ps_uneven10_vx+4`, `dash_vx11`); `rw_cross15_vx0` (15° side slope, limit 10°) |

Ten names sit in both `std` and `gate`. The ladder keeps the **`std/`** copy and **drops** these `gate/` duplicates:

`push_5`, `hip_push_5`, `roll_flat_2`, `roll_rough_2`, `rough_6`, `rough_full`, `slip_6`, `slip_full`, `spin`, `turn_5`

Gate-only cases kept in stage 3 (**13**):  
`brake_full`, `hands_off_5`, `hands_off_7`, `hands_off_9`, `hip_push_6`, `peak_full`, `push_2`, `roll_flat_1`, `roll_flat_3`, `roll_rough_1`, `roll_rough_3`, `turn_2`, `turn_8`

**A stage runs the kept copy of a duplicate.** Since 6 Dec `sim2real_bench/bench_std.py` also has the 24-case stick
sweep and the two diag holds, with the same world, command and scorer as `sim2real_env`'s. The catalog keeps one
copy (`std/`) and removes the 26 `env/` ones; stage 3 then runs `std/ev_*`, `std/hold_5_t0` and `std/hold_5_nosteer`
(`catalog._kept_twin`). Before that fix stage 3 had silently shrunk to its 13 gate cases.

### 2.2 Stage membership (no overlaps)

| Stage | Case ids |
|---:|---|
| 1 | `std/hold_5`, `std/dash100`, `std/dash100_steer`, `std/regear_7`, `std/hold_7`, `std/push_5`, `std/rough_6` |
| 2 | `std/`: `pitch_full`, `rough_full`, `roll_flat_2`, `roll_rough_2`, `turn_5`, `spin`, `hip_push_5`, `obstacles_15`, `temple_1`, `temple_2`, `temple_24`, `temple_3`, `ramp25_stand`, `ramp25_hold` |
| 3 | All 24 `std/ev_*`; `std/hold_5_t0`, `std/hold_5_nosteer`; 13 gate-only (above) |
| 4 | 25 `bat/*` (27 − 2 stress); 25 `rob/*` (36 − 9 stress − 2 duplicates) — **no** rand, **no** terra |
| 5 | All 10 `env/rand_*` (`rand 01`…`rand 10`); 4 `terra/*` (soft turf, wet grass, dry sand, mud) |
| 6 | 4 `g6/L_realistic_flat_cmd{4,6,9,11}`; 12 `g6/S_combined_*` (6 grounds × 2) — **no** `om/*` |
| 7 | 74 `om/*` only — official is **not** in the 74 |

Unscored but run (stairs and drops; the course is not a speed test): `std/obstacles_15`, `std/temple_{1,2,24,3}`,
`bat/obst_1.5`, `bat/temple_2.4`, `om/rw_stairs8_vx1`.

### 2.3 Why plant vs tracks are separate

| Stage | Contents | Why separate |
|---|---|---|
| 4 plant | bat + rob | Known tracks; CoT / brake / push + payload / mu / push grids |
| 5 tracks | rand + terra | Long / soft / procedural; needs `--extra-tracks --terra`; isolate so a fail here does not bury plant results |

### 2.4 Track flags

| Stages | Flags | Why |
|---|---|---|
| 1–4 | **neither** | Default / std tracks only |
| 5 | **always** `--extra-tracks --terra` | rand 01–10 + terra soft grounds |
| 6 (16) | **both** | S grounds need tracks 13, 14, 25 |
| 7 (`om` 74) | **neither** | Organiser `scene` / ramp live in the case spec — not drive-world merge flags |
| 7 official append | **neither** | Official package scenes |

### 2.5 Batch pairing (Part B)

Batches are reusable condition libraries. Each stage gets **one full batch** (all 10 sets). Do not split a batch across stages. Same `(case_id, set_id)` is never run twice.

| Day | Cases | Factors | Drive jobs |
|---:|---|---|---:|
| 1 | `stage1_smoke` | Batch 1 | 70 |
| 2 | `stage2_core` | Batch 2 | 140 |
| 3 | `stage3_command` | Batch 3 | 390 |
| 4 | `stage4_plant` | Batch 4 | 500 |
| 5 | `stage5_tracks` | Batch 4 (other cases) | 140 |
| 6 | `stage6_gate6` | Batch 5 | 160 |
| 7a | `stage7_organiser` | Batch 5 (other cases) | 740 |
| 7b | `official_min_1` | **none** | **1** |
| | | | **2141** |

`--gate` before promoting = re-run `stage1_smoke` (7), not the old 4-case `quick`.

### 2.6 Official append (`official_min_1`)

Official is **outside** the 214 and **outside** the 74.

| Component | Count |
|---|---:|
| Organiser cases | 74 |
| Minimum official append | 1 (`--require-ob 1 --ob-pick pi_nominal`) |
| Stage 7 case/set grid | 740 (`74 ×` Batch 5) |
| Official nominal jobs | **1** (once; **not** ×10) |
| Stage 7 day minimum | 741 |

```text
scenario   = official pi_nominal
batch      = none
randomize  = none
overlays   = none   # unless operator explicitly passes --with …
```

Does **not** inherit Day 7a Batch 5. Optional escalation after the 74 pass: `ob-realistic` (25). `ob-stress` (9) runs
only with `--allow-stress` and is a diagnostic, never a readiness verdict.

---

## 3. Drive inventory (suite `everything` = 222 realistic cases)

| Catalog | Loaded | Stress | In `everything` | Removed | Source |
|---|---:|---:|---:|---:|---|
| `std` | 49 | 2 | **47** | 0 | `sim2real_bench/bench_std.py` (std-2 21 + stick sweep 24 + diag 2) + HIL extras `ramp25_stand`, `ramp25_hold` |
| `gate` | 23 | 2 | **21** | 0 | `sim2real_bench/gate_s2r.py` — ladder uses the 13 gate-only |
| `env` | 10 | 0 | **10** | 26 | `sim2real_env/bench_std.py`: rand 01–10; its stick sweep and diag are the `std/` copies |
| `bat` | 27 | 2 | **25** | 0 | `dark/sf28_full/bench/battery.py` (33 − 6 names already in std) |
| `om` | 75 | 1 | **74** | 3 | `ops_kit/bench/cases.py` |
| `rob` | 34 | 9 | **25** | 2 | `sim2real-policy/scripts/sweep_robustness.py` |
| `g6` | 40 | 24 | **16** | 4 | `gate6_s2r_launch.build_all_cases()` + 12 `combined` |
| `terra` | 5 | 1 | **4** | 0 | hybrid_gait terra soft tracks 25–29 |
| **Total** | **263** | **41** | **222** | **35** | official and envsuite are separate |

The stress suite is these 41 + 14 envsuite trials = 55; with `ob-stress` (9) that is the 64. Removed: these 35 +
13 envsuite trials = 48.

---

## 4. Catalog detail (appendix)

### 4.1 `std` (49 loaded, 47 realistic)

| Suite | N | Cases |
|---|---:|---|
| `quick` | 4 | `dash100`, `dash100_steer`, `hold_5`, `regear_7` |
| `standard` | 14 | quick + `hold_7`, `rough_full`, `pitch_full`, `rough_6`, `roll_flat_2`, `roll_rough_2`, `turn_5`, `spin`, `push_5`, `hip_push_5` |
| `stairs` | 5 | `obstacles_15`, `temple_1`, `temple_2`, `temple_24`, `temple_3` (unscored) |
| `full` | 21 | stage 1 + stage 2 |
| `evsweep` | 24 | `ev_vx_*` (10: −2…+3 m/s), `ev_vy_*` (6: ±0.5…±1.5), `ev_wz_*` (8: ±0.5…±2 rad/s); **noclip** required |
| `diag` | 2 | `hold_5_t0`, `hold_5_nosteer` |

`slip_6` and `slip_full` are stress (ice mu 0.08–0.15). HIL extras: `ramp25_stand`, `ramp25_hold`.

### 4.2 `gate` (23 loaded, 21 realistic)

| Kind | Cases |
|---|---|
| run | `rough_full`, `rough_6`, `slip_full`, `slip_6` (the two slips are stress) |
| peak | `peak_full` |
| roll | `roll_flat_1..3`, `roll_rough_1..3` |
| hands | `hands_off_5`, `hands_off_7`, `hands_off_9` |
| turn | `turn_2`, `turn_5`, `turn_8` |
| spin | `spin` |
| brake | `brake_full` |
| push | `push_2`, `push_5`, `hip_push_5`, `hip_push_6` |

Same *names* may exist in `std`; catalog id is `gate/<name>` — separate from `std/<name>`. Ladder drops the 10 duplicates listed in §2.1.

### 4.3 `env` (10)

| Subset | N | Cases / rule |
|---|---:|---|
| `rand` | 10 | tracks `rand 01`…`rand 10` (indices 15–24), cmd `1:2,0`, course scoring |

The 24 `ev_*` and the two diag holds are removed here as duplicates of the `std/` ones (§2.1).

**Track index map (merged drive world):**

| Index | Name |
|---:|---|
| 0–12 | std tracks |
| 13–14 | ramp 15, ramp 25 |
| 15–24 | `rand 01` … `rand 10` |
| 25–29 | terra soft grounds |

### 4.4 `bat` (27 loaded, 25 realistic)

Overlap with std (skipped in catalog): `push_5`, `rough_6`, `slip_6`, `temple_1`, `temple_2`, `temple_3`.

**Kept (27):**  
`brake_4`, `brake_7`, `brake_9`, `brake_9half`, `cot_1`, `cot_2`, `cot_3`, `cot_5`, `field_4`, `field_9`, `gusts_4`, `hills_4`, `hills_9`, `marble_6`, `obst_1.5`, `pitch_6`, `pitch_9`, `push_0`, `push_2`, `push_2r`, `push_9`, `rough_2`, `rough_4`, `rough_9`, `temple_2.4`, `wash_4`, `wash_9`.

Stress: `gusts_4` (side-wind pulses to 130 N), `marble_6` (wet spots mu 0.12). Unscored: `obst_1.5`, `temple_2.4`.

### 4.5 `om` (78 raw, 74 realistic)

| Group | Raw | Realistic |
|---|---:|---:|
| `om_flat` | 17 | 17 |
| `om_ramp` | 8 | 8 |
| `om_payload` | 7 | 7 |
| `om_push` | 2 | 2 |
| `rw` | 7 | 6 |
| `ps_friction` | 3 | 3 |
| `ps_payload` | 12 | 12 |
| `ps_push` | 6 | 6 |
| `ps_terrain` | 4 | 2 |
| `ps_yaw` | 5 | 5 |
| `dash` | 7 | 6 |
| **Total** | **78** | **74** |

Presets: `om-quick` 23, `om-organiser` 34, `om-ps` 28, `om-dash` 6, `om-all` 74.

### 4.6 `rob` (36 raw, 25 realistic)

| Family | N |
|---|---:|
| payload mass | 8 |
| com_offset | 7 |
| friction | 10 |
| push_force | 8 |
| push_duration | 3 |

Track 0, duration 6 s, push at t=2 s where applicable. Out of the ladder: 9 stress (`friction_mu0.1_cmd1`,
`friction_mu0.2_cmd1`, `friction_mu0.2_cmd1.5`, payload 15 and 20 kg at cmd 1 and 1.5, `push_dur0.2_f250` = 50 N·s,
`push_f300_cmd1`) and 2 duplicates (`com_kg10_x+0.00_y+0.00`, `push_dur0.1_f250`).

### 4.7 `g6` (16 realistic)

| Group | N | Grid |
|---|---:|---|
| L (launch) | 4 | realistic × cmd {4,6,9,11}; seed 0 |
| S (s2r) | 12 | `combined` × 6 grounds × 2 (cmd, seed); 10 s |

Grounds → track: flat→0, rough→2, ramp15_up→13, ramp25_up→14, small_bumps→10, soft_ground→25. Removed: the 4
`L_ideal` rows (neutral profile: no delay spread, noise or error). Stress: the 24 `S_hard` / `S_delay_x` rows
(delay 35 / 57.5 ms above 30 ms; torque down to 0.68 of nominal).

### 4.8 `terra` (5 loaded, 4 realistic)

Tracks 25–29: soft turf, wet grass, dry sand, mud, mixed soft. Default: 12 s, `cmd "1:2,0"`, steer, kind `run`.
`mixed_soft` is stress (a wet-marble patch mu 0.15).

---

## 5. Official catalog `ob` (not in `everything` / not in 214)

Package builds with `--include-uneven`:

| Mode | Package edges | After B1 drop + `pi_nominal` | Realistic |
|---|---:|---:|---:|
| full | **42** | **34** | **25** (+ 9 stress) |
| quick | **28** | **26** | **20** |

| Suite | N | Meaning |
|---|---:|---|
| `ob-realistic` | **25** | realistic non-B1 edges + `pi_nominal` |
| `ob-stress` | **9** | the edges outside `physical_limits.py` (`--allow-stress`) |
| `ob-edges` | **25** | all realistic collapsed edges |
| `ob-quick` | **20** | realistic collapsed quick |

B1_latency edges are Mac-only (dropped on the rig). Prefer `--ob-pick pi_nominal` for the minimum append.

---

## 6. Other named suites (legacy / source catalogs)

| Suite | Cases | Contents |
|---|---:|---|
| `quick` | 4 | std quick (subset of stage 1) |
| `standard` / `stairs` / `full` / `organizer` | 14 / 5 / 21 / 2 | std-2 + HIL ramps |
| `gate` / `gate-only` | 21 / 13 | gate (includes the 10 names std also has) / the 13 in stage 3 |
| `evsweep` / `diag` / `rand` | 24 / 2 / 10 | stage 3 sweep and holds (`std/`), stage 5 rand (`env/`) |
| `bat` / `rob` / `terra` | 25 / 25 / 4 | plant / soft |
| `g6` / `g6-L` / `g6-S` | 16 / 4 / 12 | gate6 |
| `om-*` | 6…74 | organiser presets |
| `ob-*` | 9…25 | official |
| `es` / `es-quick` | 157 / 15 | envsuite world |
| `everything` | **222** | all realistic drive cases |
| `stage1_smoke` … `stage7_organiser` | 7…74 | **operator ladder** |
| `ladder` | **214** | union of stages 1–7 |
| `stress` | **55** | everything the robot cannot meet (drive + envsuite); `--allow-stress` |

Prefer `stage*` / `ladder` over raw `gate` + `everything` for ordered HIL days.

---

## 7. Selection pipeline

```text
① Start with suite → list of case_id
② --budget-min M     (optional) seeded shuffle + greedy time pack
③ --require-ob K + --ob-pick TAG,...   (optional) append official ids
④ Expand × --seeds × --profiles       (respect case pin)
⑤ --randomize N      (optional) append N more (case, seed, draw-slot)
⑥ --gate stage1_smoke  (optional) mini-selection first; abort if fail
```

| Knob | Chooses | Manual / auto |
|---|---|---|
| `--suite` | Which named set | **Manual** |
| `--budget-min` | Subset by wall time | **Auto** (seeded) |
| `--ob-pick` | Official tags | **Manual** if `--require-ob` > 0 |
| `--seeds` / `--profiles` | Replications | **Manual** |
| `--randomize` | Extra episode slots | **Auto** case order; factors in Part B |
| `--gate` | Smoke before full | Prefer `stage1_smoke` |

`--require-ob` defaults to **0**. Stage 7 minimum: `--require-ob 1 --ob-pick pi_nominal`.

---

## 8. Example commands

```bash
# List stage suites / counts
$PY -m ops_kit.hil.catalog list

# Stage 1 smoke (Part B Batch 1 overlays come later)
$PY ops_kit/hil/hil.py bench --policy P.pt --suite stage1_smoke --seeds 0 --dry-run

# Full cleaned ladder membership
$PY ops_kit/hil/hil.py bench --policy P.pt --suite ladder --seeds 0 --dry-run

# Stage 7 + official nominal (official once, not × Batch 5)
$PY ops_kit/hil/hil.py bench --policy P.pt --suite stage7_organiser --seeds 0 \
  --require-ob 1 --ob-pick pi_nominal --dry-run
```

---

## 9. Related

- Part B (factors / jobs / 50 sets): [PART_B_PHYSICAL_FACTOR_SETS.md](PART_B_PHYSICAL_FACTOR_SETS.md)
- Commands: [HIL_CMDS.md](../HIL_CMDS.md)
- Stage membership code: [`catalog.py`](../catalog.py)

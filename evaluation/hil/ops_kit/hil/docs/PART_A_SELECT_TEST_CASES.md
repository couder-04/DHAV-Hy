# Part A — Select test cases

Operator ladder for HIL case selection. Counts checked against the xTerra tree (2026-12-04).  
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
| 1 | `stage1_smoke` | **8** | Batch 1 | Cable + policy alive |
| 2 | `stage2_core` | **15** | Batch 2 | Rest of std + HIL ramps |
| 3 | `stage3_command` | **39** | Batch 3 | Command space + gate-only |
| 4 | `stage4_plant` | **63** | Batch 4 | Battery + robustness (known tracks) |
| 5 | `stage5_tracks` | **15** | Batch 4 (reuse) | Rand + terra (unseen / soft) |
| 6 | `stage6_gate6` | **32** | Batch 5 | Gate6 engineering only |
| 7 | `stage7_organiser` | **78** | Batch 5 (reuse) | Organiser bench only |
| | **Ladder total** | **250** | | |

```text
8 + 15 + 39 + 63 + 15 + 32 + 78 = 250
```

```mermaid
flowchart LR
  s1[stage1_smoke_8]
  s2[stage2_core_15]
  s3[stage3_command_39]
  s4[stage4_plant_63]
  s5[stage5_tracks_15]
  s6[stage6_gate6_32]
  s7[stage7_organiser_78]
  ob[official_min_1]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6 --> s7
  s7 --> ob
```

**Jobs (1 seed × 10 factor sets per batch):** `250 × 10 = 2500` drive jobs, plus **1** official nominal → **2501** standard ladder total.

Toughness is **catalog order**, not case order. Stage 2 still holds `temple_*` and `ramp25_*` (longer than some stage 3 flats). Leave them in stage 2.

### 2.1 Dedup rule (260 raw → 250 ladder)

Raw drive catalogs sum to **260**. Ten names sit in both `std` and `gate`. The ladder keeps the **`std/`** copy and **drops** these `gate/` duplicates:

`push_5`, `hip_push_5`, `roll_flat_2`, `roll_rough_2`, `rough_6`, `rough_full`, `slip_6`, `slip_full`, `spin`, `turn_5`

Gate-only cases kept in stage 3 (**13**):  
`brake_full`, `hands_off_5`, `hands_off_7`, `hands_off_9`, `hip_push_6`, `peak_full`, `push_2`, `roll_flat_1`, `roll_flat_3`, `roll_rough_1`, `roll_rough_3`, `turn_2`, `turn_8`

Cleaned universe:

```text
23 (std) + 13 (gate-only) + 36 (env) + 27 (bat) + 78 (om) + 36 (rob) + 32 (g6) + 5 (terra) = 250
```

`everything` (raw catalog) remains **260** ids. The **operator ladder** uses the cleaned **250**.

### 2.2 Stage membership (no overlaps)

| Stage | Case ids |
|---:|---|
| 1 | `std/hold_5`, `std/dash100`, `std/dash100_steer`, `std/regear_7`, `std/hold_7`, `std/push_5`, `std/slip_6`, `std/rough_6` |
| 2 | Remaining `std/*`: `pitch_full`, `rough_full`, `slip_full`, `roll_flat_2`, `roll_rough_2`, `turn_5`, `spin`, `hip_push_5`, `obstacles_15`, `temple_1`, `temple_2`, `temple_24`, `temple_3`, `ramp25_stand`, `ramp25_hold` |
| 3 | All 24 `env/ev_*`; `env/hold_5_t0`, `env/hold_5_nosteer`; 13 gate-only (above) |
| 4 | All 27 `bat/*`; all 36 `rob/*` — **no** rand, **no** terra |
| 5 | All 10 `env/rand_*` (`rand 01`…`rand 10`); all 5 `terra/*` |
| 6 | All 32 `g6/*` only — **no** `om/*` |
| 7 | All 78 `om/*` only — official is **not** in the 78 |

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
| 6 (full 32) | **both** | S grounds need tracks 13, 14, 25 |
| 6 (flat/rough/small_bumps subset) | neither | tracks 0, 2, 10 only |
| 7 (`om` 78) | **neither** | Organiser `scene` / ramp live in the case spec — not drive-world merge flags |
| 7 official append | **neither** | Official package scenes |

### 2.5 Batch pairing (Part B)

Batches are reusable condition libraries. Each stage gets **one full batch** (all 10 sets). Do not split a batch across stages. Same `(case_id, set_id)` is never run twice.

| Day | Cases | Factors | Drive jobs |
|---:|---|---|---:|
| 1 | `stage1_smoke` | Batch 1 | 80 |
| 2 | `stage2_core` | Batch 2 | 150 |
| 3 | `stage3_command` | Batch 3 | 390 |
| 4 | `stage4_plant` | Batch 4 | 630 |
| 5 | `stage5_tracks` | Batch 4 (other cases) | 150 |
| 6 | `stage6_gate6` | Batch 5 | 320 |
| 7a | `stage7_organiser` | Batch 5 (other cases) | 780 |
| 7b | `official_min_1` | **none** | **1** |
| | | | **2501** |

`--gate` before promoting = re-run `stage1_smoke` (8), not the old 4-case `quick`.

### 2.6 Official append (`official_min_1`)

Official is **outside** the 250 and **outside** the 78.

| Component | Count |
|---|---:|
| Organiser cases | 78 |
| Minimum official append | 1 (`--require-ob 1 --ob-pick pi_nominal`) |
| Stage 7 case/set grid | 780 (`78 ×` Batch 5) |
| Official nominal jobs | **1** (once; **not** ×10) |
| Stage 7 day minimum | 781 |

```text
scenario   = official pi_nominal
batch      = none
randomize  = none
overlays   = none   # unless operator explicitly passes --with …
```

Does **not** inherit Day 7a Batch 5. Optional escalation after the 78 pass: `ob-realistic` (25) then `ob-stress` (9) — not required for stage 7 complete. Together they are the 34 rig edges (no shared tag).

---

## 3. Raw drive inventory (suite `everything` = 260)

| Catalog | Count | Source | Notes |
|---|---:|---|---|
| `std` | **23** | `sim2real_bench/bench_std.py` (21) + HIL extras (2) | Extras: `ramp25_stand`, `ramp25_hold` |
| `gate` | **23** | `sim2real_bench/gate_s2r.py` | All `cases()` — ladder uses 13 gate-only |
| `env` | **36** | `sim2real_env/bench_std.py` + new rand cases | 24 evsweep + 2 diag-only + 10 rand |
| `bat` | **27** | `dark/sf28_full/bench/battery.py` | 33 − 6 names already in std |
| `om` | **78** | `ops_kit/bench/cases.py` | Organiser-style |
| `rob` | **36** | `sim2real-policy/scripts/sweep_robustness.py` | Flat robustness rows |
| `g6` | **32** | `gate6_s2r_launch.build_all_cases()` | L=8 + S=24 |
| `terra` | **5** | hybrid_gait terra soft tracks | Tracks 25–29 |
| **Total drive** | **260** | | Official is separate |

```text
23 + 23 + 36 + 27 + 78 + 36 + 32 + 5 = 260
```

---

## 4. Catalog detail (appendix)

### 4.1 `std` (23) — std-2 + HIL ramps

**From `bench_std` (21):**

| Suite | N | Cases |
|---|---:|---|
| `quick` | 4 | `dash100`, `dash100_steer`, `hold_5`, `regear_7` |
| `standard` | 16 | quick + `hold_7`, `rough_full`, `pitch_full`, `slip_full`, `rough_6`, `slip_6`, `roll_flat_2`, `roll_rough_2`, `turn_5`, `spin`, `push_5`, `hip_push_5` |
| `stairs` | 5 | `obstacles_15`, `temple_1`, `temple_2`, `temple_24`, `temple_3` |
| `full` (bench_std) | 21 | standard + stairs |

**HIL extras (2):** `ramp25_stand`, `ramp25_hold`  
**HIL `std` = 23.** Suite `full` = 23 with ramps.

### 4.2 `gate` (23)

| Kind | Cases |
|---|---|
| run | `rough_full`, `rough_6`, `slip_full`, `slip_6` |
| peak | `peak_full` |
| roll | `roll_flat_1..3`, `roll_rough_1..3` |
| hands | `hands_off_5`, `hands_off_7`, `hands_off_9` |
| turn | `turn_2`, `turn_5`, `turn_8` |
| spin | `spin` |
| brake | `brake_full` |
| push | `push_2`, `push_5`, `hip_push_5`, `hip_push_6` |

Same *names* may exist in `std`; catalog id is `gate/<name>` — separate from `std/<name>`. Ladder drops the 10 duplicates listed in §2.1.

### 4.3 `env` (36)

| Subset | N | Cases / rule |
|---|---:|---|
| `evsweep` | 24 | `ev_vx_*` (10), `ev_vy_*` (6), `ev_wz_*` (8); **noclip** required |
| diag-only | 2 | `hold_5_t0`, `hold_5_nosteer` |
| `rand` | 10 | tracks `rand 01`…`rand 10` (indices 15–24), cmd `1:2,0`, course scoring |

**Track index map (merged drive world):**

| Index | Name |
|---:|---|
| 0–12 | std tracks |
| 13–14 | ramp 15, ramp 25 |
| 15–24 | `rand 01` … `rand 10` |
| 25–29 | terra soft grounds |

### 4.4 `bat` (27 unique)

Overlap with std (skipped in catalog): `push_5`, `rough_6`, `slip_6`, `temple_1`, `temple_2`, `temple_3`.

**Kept (27):**  
`brake_4`, `brake_7`, `brake_9`, `brake_9half`, `cot_1`, `cot_2`, `cot_3`, `cot_5`, `field_4`, `field_9`, `gusts_4`, `hills_4`, `hills_9`, `marble_6`, `obst_1.5`, `pitch_6`, `pitch_9`, `push_0`, `push_2`, `push_2r`, `push_9`, `rough_2`, `rough_4`, `rough_9`, `temple_2.4`, `wash_4`, `wash_9`.

### 4.5 `om` (78)

| Group | N |
|---|---:|
| `om_flat` | 17 |
| `om_ramp` | 8 |
| `om_payload` | 7 |
| `om_push` | 2 |
| `rw` | 7 |
| `ps_friction` | 3 |
| `ps_payload` | 12 |
| `ps_push` | 6 |
| `ps_terrain` | 4 |
| `ps_yaw` | 5 |
| `dash` | 7 |
| **Total** | **78** |

Presets: `om-quick` 23, `om-organiser` 34, `om-ps` 30, `om-dash` 7, `om-all` 78.

### 4.6 `rob` (36)

| Family | N |
|---|---:|
| payload mass | 8 |
| com_offset | 7 |
| friction | 10 |
| push_force | 8 |
| push_duration | 3 |

Track 0, duration 6 s, push at t=2 s where applicable. Case grids may exceed Part B factor `rand` (e.g. 20 kg / 300 N).

### 4.7 `g6` (32)

| Group | N | Grid |
|---|---:|---|
| L (launch) | 8 | ideal/realistic × cmd {4,6,9,11}; seed 0 |
| S (s2r) | 24 | hard/delay_x × 6 grounds × 2 (cmd,seed); 10 s |

Grounds → track: flat→0, rough→2, ramp15_up→13, ramp25_up→14, small_bumps→10, soft_ground→25.

### 4.8 `terra` (5)

Tracks 25–29: soft turf, wet grass, dry sand, mud, mixed soft. Default: 12 s, `cmd "1:2,0"`, steer, kind `run`.

---

## 5. Official catalog `ob` (not in `everything` / not in 250)

Package builds with `--include-uneven`:

| Mode | Package edges | After B1 drop + `pi_nominal` |
|---|---:|---:|
| full | **42** | **34** |
| quick | **28** | **26** |

| Suite | N | Meaning |
|---|---:|---|
| `ob-realistic` | **25** | 24 kept non-B1 + `pi_nominal` |
| `ob-stress` | **9** | complement of non-B1 |
| `ob-edges` | **34** | all collapsed edges |
| `ob-quick` | **26** | collapsed quick |

B1_latency edges are Mac-only (dropped on the rig). Prefer `--ob-pick pi_nominal` for the minimum append.

---

## 6. Other named suites (legacy / source catalogs)

| Suite | Cases | Contents |
|---|---:|---|
| `quick` | 4 | std quick (subset of stage 1) |
| `standard` / `stairs` / `full` / `organizer` | 16 / 5 / 23 / 2 | std-2 + HIL ramps |
| `gate` | 23 | raw gate (includes 10 dupes vs std) |
| `evsweep` / `diag` / `rand` | 24 / 2 / 10 | env |
| `bat` / `rob` / `terra` | 27 / 36 / 5 | plant / soft |
| `g6` / `g6-L` / `g6-S` | 32 / 8 / 24 | gate6 |
| `om-*` | 23…78 | organiser presets |
| `ob-*` | 9…34(+N) | official |
| `everything` | **260** | all raw drive catalogs |
| `stage1_smoke` … `stage7_organiser` | 8…78 | **operator ladder** |
| `ladder` | **250** | union of stages 1–7 (cleaned) |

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

# HIL pipeline from scratch — realism audit

> **Current as of 6 Dec 2026.** Counts are the catalog after the realism pass (`hil.py list`): `everything` 222,
> `ladder` 214, day plan 2141 jobs; 48 removed (ideal worlds and second copies), 64 kept apart as stress. Scoring:
> the torque-dwell rule runs in the drive world and the envsuite (torque over the larger limit at that speed), a
> standstill is judged by distance crept (0.25 m), a slope is tilted gravity with the IMU reading the slope and a
> grip floor of 1.3 x tan(slope), a harness error is void (RERUN NEEDED) and never a FAIL, the exit code is the
> verdict. All three worlds use the measured plant (P50 legs, 14 N.m / 34 rad/s wheel). Details:
> [HIL_FULL_PIPELINE_AUDIT.md](HIL_FULL_PIPELINE_AUDIT.md).

Single audit trail from “what is HIL” through frozen Part A/B and the combined implementation plan.
Authoritative contracts remain [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md) and
[PART_B_PHYSICAL_FACTOR_SETS.md](PART_B_PHYSICAL_FACTOR_SETS.md); this file inlines them for review.

**Status:** 2026-12-04. Landed code: `catalog.py` stages, `factor_registry.py`, `hil_factors.py` (Part B),
`factor_sets.py`, `job_build.py`, `hil.py`, `randomize.py`, `runtime.py`, scoring, catalog, official_hil, cockpit.
Items still tagged **Assumed** in the ledger need robot calibration; code for Tasks 0–12 is landed.

---

## 1. Purpose and how to audit

| Marker | Meaning |
|---|---|
| **Assumption** | Explicit modelling choice (number / formula / source / why) |
| **Formula** | Mathematical definition used by the rig or plan |
| **Audit flag** | Unverified on the real robot — treat as suspect until measured |

| Tag | Meaning |
|---|---|
| **Frozen** | Locked in Part A/B or review lock-ins; do not redesign |
| **Measured** | Observed on this Mac↔Pi rig (or documented organiser number) |
| **Assumed** | MODEL / placeholder until robot calibration |
| **Planned** | Spec exists; code not landed (Task N) |

---

## 2. System from scratch

**Assumption (Frozen):** Mac = robot body + world (MuJoCo physics, sensors, radio). Pi 4 = onboard brain only
(obs → policy → 16 targets). Physics never runs on the Pi.

**Assumption (Frozen):** Control rate = **50 Hz** (period **20 ms**). Motor/sensor latch on Mac often **200 Hz** (5 ms).

**Landed (Task 8):** UDP **wire v4** on `:47010` (sensors Mac→Pi) and `:47011` (targets Pi→Mac).
Handshake is its **own message** (`policy_sha256`, `threads`, `load_sim`). Sensor and target packet **bytes stay
identical to v3** so Task 2 parity tests still hold.

```text
  Mac (body/world)                         Pi (brain)
  ────────────────                         ──────────
  MuJoCo step 5 ms                         listen :47010
  sensors (+ noise, delay) ── UDP v4 ────► build obs + history
  apply newest targets     ◄── UDP v4 ──── final.pt → 16 targets
  radio / stick cmd        ── (in sensor packet / RC model)
  handshake message        ◄── v4 hello ── policy_sha / threads / load_sim
```

```mermaid
flowchart LR
  macPhys[Mac_MuJoCo]
  macSense[Mac_sensors_radio]
  wireHS[wire_v4_handshake]
  wireIO[wire_v3_identical_IO]
  piOn[Pi_onboard]
  piPol[Pi_policy]
  macPhys --> macSense
  macSense -->|UDP_47010| wireIO
  wireIO --> piOn
  piOn --> piPol
  piPol -->|UDP_47011| wireIO
  wireIO --> macPhys
  piOn --> wireHS
  wireHS --> macSense
```

---

## 3. Latency REAL / MODEL / RIG

Every latency report must split:

| Part | What | On real robot? |
|---|---|---|
| **REAL** | Pi compute; Pi wake-up + I/O | Yes (measured on Pi) |
| **MODEL** | CAN write, motor-controller cycle, wait for next 5 ms motor frame, fixed delay, sensor age (`obs_delay`) | Assumed until calibrated |
| **RIG** | Ethernet hop + Mac scheduling, Mac stalls, SD logging, wall-clock, held/lost replies | Never on robot |

**Formula (Frozen):** applied delay under default `--rig-mode subtract` =

```text
applied = REAL + MODEL
RIG measured separately; not applied to physics
```

**Assumption (Frozen lock #11):** `MODEL_ms` = **sum of applied MODEL rows** (can_write + act_lag + jitter mean +
obs_delay + motor-frame wait + …), never a hard-coded 4.5.

**Audit flag:** CAN = 2 ms, motor-frame wait ≈ 0–5 ms, default obs_delay = 4 ms are **Assumed** until robot
calibration.

If any RIG part reached the simulated robot → mark **RERUN NEEDED** / understates policy; never count against the
policy.

Sources: `[hil] latency` block, timing JSON, `*_latency.csv`, onboard “Pi time per tick”, `report.json` `pi.latency`.

---

## 4. Existing HIL stack today

| Module | Role | Key defaults |
|---|---|---|
| `onboard.py` | Pi loop 50 Hz | threads=1 (+cpu aarch64); safety: no sensors 0.1 s / no cmd 0.5 s |
| `controller.py` | sensors → obs → policy → targets | deploy.yaml history |
| `body.py` | envsuite world + radio | `--obs-delay-ms 4`, `--bus-delay-ms 2` |
| `s2r_hil.py` | drive-world HIL run/bench/cockpit | organiser profiles |
| `pacing.py` | PaceClock / SimClockDriver / LinkMonitor | lag re-anchor |
| `sensors.py` | noise, frame drops, HardwareIO | profile `standard` |
| `rclink.py` | modelled RC link | latency / dropout |
| `realism.py` | `--realism off\|eval` | eval turns on hardware-like stack |
| `hwload.py` | Pi cache contention daemons | `--load-sim hw\|off\|auto` |
| `hardware_limits.py` | kp derate, thermal, self-col | organiser claims |
| `envelope.py` | braking curves | mirror / plateau / brk60 |
| `wire.py` | packets | **v4 handshake landed** (Task 8); sensor/target payload v3-identical |

**Measured:** wheel stall **14 N·m**, no-load **34 rad/s** absolute (33–35 accepted); legs on the P50 curve, gear 2 on
the calf. CRR **0.116** (grass). The 45 rad/s deploy.yaml wheel survives only as `--wheel-model legacy`.
**Assumption (Assumed):** `--act-lag-ms` default under eval from trained `LAG_PROBS`.

---

## 5. Catalog universe from scratch

Drive catalogs as loaded (stress kept and tagged; removed cases gone):

```text
49 (std) + 23 (gate) + 10 (env) + 27 (bat) + 75 (om) + 34 (rob) + 40 (g6) + 5 (terra) = 263
263 − 41 stress = 222 realistic = `everything`
```

`std` has 49 since `sim2real_bench/bench_std.py` gained the stick sweep (24) and two diag holds; the same 26
`env/` cases are removed as duplicates and stage 3 runs the `std/` copies.

Official is a **third backend**, not in `everything` / `ladder`:

```text
package edges 42 (--include-uneven) → drop B1 → + pi_nominal → 34 rig edges → 25 realistic + 9 stress
ob-quick 20; ob-realistic 25; ob-edges 25; ob-stress 9
```

Envsuite (`es-*`) uses `body.py` / `EnvWorld`, separate from the drive catalogs: `es` 157, `es-quick` 15.

---

## 6. Part A — how test cases are chosen

Full membership tables: [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md). Summary algorithms:

### 6.1 Dedup and realism (250 raw stage cases → 214)

Keep `std/<name>`; drop these 10 `gate/` duplicates:
`push_5`, `hip_push_5`, `roll_flat_2`, `roll_rough_2`, `rough_6`, `rough_full`, `slip_6`, `slip_full`, `spin`, `turn_5`.
Then 48 stage cases go (stress, ideal worlds, duplicates) and stage 6 gains 12 `combined` grounds: 250 − 48 + 12 = 214.
A stage that names a removed duplicate runs the kept copy.

### 6.2 Seven stages (disjoint)

| Stage | Suite | N | Batch |
|---:|---|---:|---|
| 1 | `stage1_smoke` | 7 | B1 |
| 2 | `stage2_core` | 14 | B2 |
| 3 | `stage3_command` | 39 | B3 |
| 4 | `stage4_plant` | 50 | B4 |
| 5 | `stage5_tracks` | 14 | B4 reuse |
| 6 | `stage6_gate6` | 16 | B5 |
| 7 | `stage7_organiser` | 74 | B5 reuse |
| | **ladder** | **214** | |

Toughness is **catalog order**, not case duration.

### 6.3 Track flags

| Stages | Flags |
|---|---|
| 1–4, 7 | neither |
| 5 | always `--extra-tracks --terra` |
| 6 | both when case needs tracks 13/14/25 |

### 6.4 Day plan jobs

**Formula (Frozen):**

```text
214 cases × 10 factor sets = 2140 drive jobs   (≈736.8 min on one board, ≈6.1 h on two)
+ official_min_1 (once, overlays=none) = 2141
```

### 6.5 Selection pipeline

```text
① suite → case ids
② optional --budget-min (seeded shuffle, wall ≈ secs × 1.6, 10% margin)
③ optional --require-ob K + --ob-pick
④ × seeds × profiles (respect pin)
⑤ optional --randomize N episode slots
⑥ optional --gate stage1_smoke first
```

**Assumption (Assumed / Audit flag):** wall factor **1.6** is from finalists measurement — re-measure if Mac load changes.

### 6.6 `official_min_1`

```text
scenario = pi_nominal; batch = none; randomize = none; overlays = none
```

Package timing keys stripped on rig (**Landed Task 6b**).

---

## 7. Part B — physical assumptions (mathematical)

Full ranges and 50 sets: [PART_B_PHYSICAL_FACTOR_SETS.md](PART_B_PHYSICAL_FACTOR_SETS.md).

### 7.1 Precedence (Frozen lock)

```text
1. case_spec (payload / push / ramp / friction / surface / official world keys)
2. --with NAME=V  (last wins)
3. named batch / --set / --realism / --profile
4. Sobol --randomize  (never redraws case_spec or --with pins)
5. defaults
```

`--without payload|push` clears **draws only**; case-owned events stay.

### 7.2 Job composition

**Formula:**

```text
job = case_spec ⊕ allowed_factor_overlays ⊕ optional_valid_Sobol_draw
```

Plus `execution` block (**Landed Task 5/8**): delay_from, clock, ports, rig_mode, threads, load_sim, policy_sha.

### 7.3 Product floor

**Formula (Frozen):**

```text
motor_strength_global × supply_voltage ≥ 0.72
```

```text
0.80 × 0.85 = 0.68  → illegal
0.80 × 0.90 = 0.72  → minimum pairing at motor floor
```

**Assumption (Assumed):** BMS UV ≈ 0.83 → voltage rand lo **0.85**. **Audit flag:** confirm BMS cutoff on hardware.

### 7.4 Wheel solve

**Formula (Frozen):** both modes satisfy

```text
14 * (1 - W / v_nl) = 0.2 + b_w * W
```

- `damp`: fix `v_nl = 45`, solve `b_w`
- `v_nl`: fix `b_w ≈ 0.03388889`, solve `v_nl`

W ∈ **[33, 35]** rad/s when set. Batches 1–2 leave W unset.

**Landed (Task 4):** `resolve_wheel_after_factors` re-solves after `wheel_friction` so free-spin == W.

### 7.5 Sobol fuzz (**Landed Task 9**)

- Scrambled Sobol (`scipy.stats.qmc`), N = **valid** samples
- Seeds by valid index `i`; raw QMC index `h` advances on reject
- Aux stream `[S, 0xC9]`; attempt cap `max(1000, N*50)`
- Wheel 2-D may keep Part B Halton helper
- `--rand-cmd`: speeds **× s**, secs/t100/deadline **÷ s** for `s ∈ [0.6, 1]`

### 7.6 Fifty named sets

See Part B §8 (batches 1–5, sets 01–50). Operator path = stages × batches; Sobol is a separate fuzz night.

### 7.7 Overlay filter

| Catalog | Overlays | Preserve case |
|---|---|---|
| rob, om, official | motor, voltage, kp, delays, sensing, wheel | payload, push, ramp, joint friction |
| other drive | full named set | n/a |

### 7.8 Named sets (inline reference)

The fifty CLI fragments are frozen in Part B §8. Batches:

| Batch | Sets | Character | Stage pairing |
|---:|---|---|---|
| 1 | 01–10 | Ideal / smoke, no W | stage1 |
| 2 | 11–20 | Light hardware, no W | stage2 |
| 3 | 21–30 | Eval + W pins | stage3 |
| 4 | 31–40 | Harsh compound | stage4–5 |
| 5 | 41–50 | Stress / near-edge | stage6–7a |

---

## 8. Scoring and verdict

**Landed (Task 7)** — om adapter scores the 74 realistic om cases on the ladder.

| Rule | Spec |
|---|---|
| Torque dwell | fail if any joint > **80%** available torque for > **0.1 s** (`gate_score.py`) |
| Random Wilson gate | only if `N_rand ≥ 16`; else informational |
| Sensitivity | observational; Fisher + Holm; flags only if `N ≥ 100` |
| Rig fault | rerun **that job** ≤ 2×; bench RERUN if unresolved or faults > `max(3, 0.05 n_jobs)` |
| Fixed PASS | rate ≥ `--pass-fixed` (0.9), stairs excluded |
| MODEL in reports | sum of applied MODEL parts |

`pass` = scorer + HIL valid + self-col + not torque_dwell fail. `pass_std2` omits torque dwell for legacy compare.

---

## 9. Operator day plan

```mermaid
flowchart LR
  s1[stage1_B1]
  s2[stage2_B2]
  s3[stage3_B3]
  s4[stage4_B4]
  s5[stage5_B4]
  s6[stage6_B5]
  s7a[stage7_B5]
  ob[official_min_1]
  gate[gate_stage1_smoke]
  s1 --> s2 --> s3 --> s4 --> s5 --> s6 --> s7a --> ob
  gate -.-> s1
  gate -.-> s4
```

Pre-gate = `stage1_smoke` (inherits profile/realism/link; **no** batch overlays; **no** parent `--with`).
Needs a fresh `*_threads.json` from `hil.py runtime pi --threads-sweep …` (P0-06); `--gate off` bypasses.

Optional escalation after stage 7: `ob-realistic` (25); `ob-stress` (9) only as a diagnostic (`--allow-stress`).

---

## 10. Tasks 0–12 (landed vs planned)

| Task | Status |
|---|---|
| D audit MD | **Landed** (this file; refreshed Task 12) |
| 0 baseline / fixtures | **Landed** |
| 1 s2r overrides + neutral | **Landed** |
| 2 track merge / terra | **Landed** |
| 3 world events / payload precedence | **Landed** |
| 4 factors.yaml + wheel | **Landed** (YAML + Part B); the wheel re-solve was replaced by the measured 34 rad/s law |
| 5 job apply + execution | **Landed** |
| 6b official vendor | **Landed** |
| 6 catalog Case.load | **Landed** (now 222 / ladder 214 / day 2141 after the realism pass) |
| 7 scoring + om adapter | **Landed** |
| 8 hil.py + wire v4 | **Landed** |
| 9 Sobol randomize | **Landed** (Wilson N≥16; Fisher N≥100) |
| 10 cockpit HUD | **Landed** (merged tracks + F7) |
| 11 runtime threads report | **Landed** (sha + deploy_sha + created_at) |
| 12 docs / Pi acceptance | **Landed** (Mac docs); Pi smoke = operator / Terminal.app |

---

## 11. Assumption ledger

| Item | Value | Tag | Audit |
|---|---|---|---|
| Policy rate | 50 Hz / 20 ms | Frozen | |
| Motor latch | 5 ms | Assumed | flag: confirm on robot MCU |
| CAN write | 2 ms | Assumed | flag |
| obs_delay default | 4 ms | Assumed | flag |
| act_lag eval | LAG_PROBS / up to 20 ms | Assumed | flag |
| Product floor | 0.72 | Frozen | |
| Motor rand floor | 0.80 | Frozen | |
| Voltage rand floor | 0.85 | Frozen | flag: BMS UV |
| Voltage @ motor floor | 0.90 | Frozen | pairing, not BMS |
| W range | [33, 35] rad/s | Frozen | flag: measure free-spin |
| Wheel no-load | 34 rad/s, absolute | Measured | 45 only under `--wheel-model legacy` |
| Wheel stall torque | 14 N·m | Measured | |
| Fixed friction in wheel eq | gone | — | the measured law has none; `wheel_friction` is the factor |
| CRR | 0.116 | Measured (organiser grass) | |
| Wall factor | secs × 1.6 | Assumed | flag: re-time |
| Wilson N min | 16 | Frozen | |
| Sensitivity N min | 100 | Frozen | |
| Torque dwell | 0.8 × 0.1 s | Measured (gate_score) | |
| SAFE p99 | < 0.60 × 20 ms | Frozen | |
| Threads default | 1 | Measured (+cpu Pi) | |
| Ladder cases | 214 | Frozen | `catalog.LADDER_COUNTS` |
| Day jobs | 2141 | Frozen | |
| Realistic drive (`everything`) | 222 | Frozen | |
| Rig fault rerun | ≤2 / job | Frozen | |
| Threads report fresh | <24 h + sha + deploy_sha | Frozen | **Landed** Task 11 |
| Handshake | wire v4 own msg | Frozen | **Landed** Task 8 |
| Fuzz QMC | Sobol scramble | Frozen | **Landed** Task 9 |
| Batch overlays on official_min_1 | never | Frozen | |
| Gate inherits | profile/realism/link only | Frozen | **Landed** Task 8 |

---

## 12. Sources

- [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md)
- [PART_B_PHYSICAL_FACTOR_SETS.md](PART_B_PHYSICAL_FACTOR_SETS.md)
- [../README.md](../README.md)
- [../HIL_CMDS.md](../HIL_CMDS.md)
- [RPI4_COMMANDS.md](RPI4_COMMANDS.md)
- [`../catalog.py`](../catalog.py)
- [`../factor_registry.py`](../factor_registry.py)
- Combined plan: `hil_bench_modes_4707dcf3.plan.md` (Cursor plans; do not treat as runtime docs)

---

## Appendix — Part A / Part B contracts (pointers)

Do not fork the contracts. When auditing stage membership or set CLIs, open:

1. Part A §2 (stages), §2.1 (dedup), §2.5 (day plan), §4 (catalog detail)
2. Part B §4 (ranges), §5 (wheel), §8 (50 sets), §9 (validation appendix)

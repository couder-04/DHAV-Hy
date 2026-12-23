Below is the review of the draft v1 task graph against `02-s2-test-plan.md` (sections 0–21) and the approved build plan (phases 1–7).

---

## 1. Wrong or Missing Dependencies

* **[DEP-1] Severity: HIGH — `C2` (CPU baselines N9 + L1.16) needlessly waits on GPU check `G0` and needlessly blocks `E1` via `GATE3`.**
  * **Why:** `C2` is pure CPU work (`N9` baselines and `L1.16` null calibration on fake runs). Routing `G0 --> GATE1 --> C2` blocks CPU baselines if GPU setup fails or is still running. Routing `C2 --> GATE3 --> E1` forces the 10-arm GPU screen (`E1`) to wait for CPU ridge/hand-store runs and 1,000 null-bootstrap iterations, even though `E1` training needs neither (`C2` only provides reference floors for `SC` and the calibrated win rule for `GATE4`).
  * **Exact change:**
    * **Node:** Split `GATE1` into `GATE1_CPU` and `GATE1_GPU`; split `C2` into `C2_BASE` (`N9`/`L4.4` baselines on real data) and `C3_NULL` (`L1.16` 1,000 fake-run null calibration).
    * **Edge:** `C1 --> C3_NULL`; `C1 & D1 --> GATE1_CPU --> C2_BASE`; `C2_BASE --> SC`; `C3_NULL --> GATE4`. Remove `GATE1 --> C2` and `C2 --> GATE3`.

* **[DEP-2] Severity: HIGH — `K4` (synthetic memory probe) waits on real data (`D0`, `D1`, `G1`, `PK`) and needlessly blocks `E1` via `GATE3`.**
  * **Why:** Per Test Plan `L4.5`, `K4` uses a purely synthetic channel (±1 pulse at 4 s / 8 s with identical suffixes). It reads nothing from `D0`/`G1`. Moreover, `K4` is a diagnostic retention curve for `SC` / theory-vs-outcome (`GATE3` pass rule only requires `K1–K3` + `K5` ceilings), so failing or slow `K4` runs must not block `E1` from starting.
  * **Exact change:**
    * **Edge:** Run `K4` after `S1_LR` (so each arm uses its checked LR, or after `GATE_SYNTH` with nominal LR); wire `K4 --> SC` instead of `K4 --> GATE3`.

* **[DEP-3] Severity: CRITICAL — `L7` and `L8` branch directly from `GATE4` in parallel with `L6`, bypassing `L6` changes.**
  * **Why:** `L6` modifies heads, losses, and input channels (two-part head, episode weighting, dropout, extra inputs, or `16.4(c)` composite modules). Wiring `GATE4 --> L6 & L7 & L8` means `L7` (stress scoring) and `L8` (export, parity, contract `N11`, latency proxy) evaluate the un-switched `E1` winners and miss every `L6` modification (violating Test Plan 13 and 15.5: `L5 -> L6 -> L7 -> L8`).
  * **Exact change:**
    * **Edge:** Replace `GATE4 --> L7 & L8` with `GATE4 --> L6 --> L7 & L8` (add `L8_EARLY` after `GATE_SYNTH` for early base-architecture latency/export screening per 15.1 #2).

* **[DEP-4] Severity: HIGH — `PK` (packing) and `K5` (full-attention ceiling) wait for all of `S1` when they have narrower dependencies.**
  * **Why:** `PK` only measures GPU concurrency slowdown per architecture/tensor shape `(8, 600, 60)` — it does not read real data values or tuned LRs. Meanwhile, `K1–K3` (oracle/shuffled/overfit) only need 1 working arm, not all 10 arms, and `K5` only needs the attention arm's smoke/LR check.
  * **Exact change:**
    * **Node:** Split `S1` into `S1_LR` (3-point LR check per arm) and per-arm `S1_SMK` (short smoke, `N6`, real parity, `L3.4` calibration).
    * **Edge:** Move `PK` to `GATE_SYNTH --> PK --> GATE2` (synthetic tensors on GPU while `D0+D1` runs on CPU).

* **[DEP-5] Severity: MEDIUM — Redundant `D0 --> G1` edge risks bypassing `GATE1` conceptually.**
  * **Why:** `G1` already depends on `GATE1` (which waits on `D1` after `D0`). Keeping `D0 --> G1` implies `G1` could load unvalidated data before `D1` passes.
  * **Exact change:**
    * **Edge:** Remove `D0 --> G1`; keep `GATE1_GPU --> G1`.
    * **Rule:** `G1` copies only training tensors (~7–8 GB: seen frames, active labels, masks, offsets) to both GPUs; clean frames and analysis columns stay in CPU RAM (per 20.1 #4).

* **[DEP-6] Severity: MEDIUM — `D1` does not wait for `C1` (or share a post-`C1` gate before `D1` results are trusted).**
  * **Why:** `D1` invokes label, loader, and accounting code tested by `C1`. Parallel execution (`C1 || D0 -> D1`) is fine for wall time only if `GATE1_CPU` requires both `C1` and `D1` before `C2_BASE` or `G1` trusts `D1`'s outputs.
  * **Exact change:**
    * **Rule:** Explicitly document on `GATE1_CPU` that `D1` outputs are invalid if `C1` fails on loader/label code.

---

## 2. Lost Parallelism, Critical Path, and Wall-Time Estimate

### Critical Path (Draft v1 vs Corrected)
* **Draft v1 critical path:**
  `P0` → `D0 + D1` → `GATE1` → `G1` → `S1` (all 10 arms + LR serial) → `PK` → `GATE2` → `max(K1..K5, C2)` → `GATE3` → `E1` → `SC` → `GATE4` → `max(L6, L7, L8)` → `R`
* **Corrected critical path:**
  `P0` → `D0 + D1` → `GATE1_GPU` → `G1` → `S1_LR` → `S1_SMK` → `GATE2` → `max(K1, K2, K3, K5)` → `GATE3` → `E1` → `SC (final agg)` → `GATE4` → `L6` → `max(L7, L8)` → `R`

### Tasks Setting Wall Time (Estimated Breakdown)
1. **`E1` (~50–70% of GPU wall time, multi-hour):** 10 arms × ≥ 3 matched seeds = 30+ full 32k-episode runs plus spare-GPU data-curve runs/extra seeds. Dominated by the slowest sequence arms (`full-attention`, `D` fused attention ~12×/tick, `C` fp32 associative scan).
2. **`L6` + `L7` (~15–25% of wall time):** `L6` switch runs (~8–16 configs × 2–3 seeds) followed by `L7` stress inference (60 s episodes, 800 combined `N8` episodes, 200 `L7.6` patches).
3. **Pre-screen setup (`D0 + D1` + `S1` + `K1–K3, K5`, ~10–20% of wall time):** `D0 + D1` on CPU (if packing from raw `.npz` on the node rather than verifying pre-packed data from garuda), plus `S1` + `K5` full-attention ceiling.

### Lost Parallelism Findings
* **[PAR-1] Severity: HIGH — `PK` and `L8_EARLY` serialize behind `D0 + D1 + G1 + S1`.**
  * **Exact change:** Run `PK` (synthetic tensor throughput test) and `L8_EARLY` (export/determinism/contract/batch-1 CPU latency proxy of the 10 base architectures) directly off `GATE_SYNTH` (`C1 & G0`) in parallel with `D0 + D1`.
* **[PAR-2] Severity: HIGH — `E1` stalls behind `C2`, `C3_NULL`, and `K4` at `GATE3`.**
  * **Exact change:** Move `C2_BASE` and `K4` to feed `SC` (not `GATE3`), and `C3_NULL` (`L1.16`) to start after `C1` and feed `GATE4`.
* **[PAR-3] Severity: MEDIUM — `E1 --> SC` models scoring as a post-`E1` batch barrier.**
  * **Why:** Even though the table notes `(streaming)`, `SC` waits in the DAG as one step after `E1`.
  * **Exact change:**
    * **Node/Rule:** Split `SC` into `SC_STREAM` (per-run CPU evaluation of val + held-out-driver + `N5` + `N7` triggered as each `E1` run finishes) and `SC_AGG` (cross-arm paired bootstrap + theory-vs-outcome table once `E1`, `C2_BASE`, and `K4` finish).

---

## 3. Deadlocks, Gate Blocking, and Failure Scopes

* **[GATE-1] Severity: CRITICAL — `R` (`Needs: all`) deadlocks / prevents report generation whenever any gate or task fails.**
  * **Why:** Test Plan Section 17 requires that when a gate fails, dependent GPU work stops *and the job still writes its report*. With `Needs: all`, any failure in `P0`, `C1`, `D1`, `G0`, `K1–K3`, `L6`, `L7`, or `L8` leaves `R` unrunnable.
  * **Exact change:**
    * **Edge/Rule:** Change `R`'s trigger rule from `Needs: all (PASSED)` to `ON_TERMINAL (all upstream tasks in {PASSED, FAILED, BLOCKED})`.

* **[GATE-2] Severity: CRITICAL — `GATE2` pass rule (`>= 1 arm passed`) blocks too little.**
  * **Why:** If 9 of 10 arms fail `S1` (e.g., only the 5-frame baseline survives), `GATE2` still passes and wastes hours running a 1-arm "screen", or crashes `K5` if `full-attention` failed.
  * **Exact change:**
    * **Rule:** `GATE2` requires `N6` shared parity passed, `full-attention` passed (for `K5`), `>= 1` baseline passed, and `>= 2` candidate arms passed (or configurable minimum); single-arm failures quarantine only that `ARM`, while shared `N6`/trainer failures block `ALL`.

* **[GATE-3] Severity: HIGH — Monolithic `S1` and `E1` nodes break `ARM` failure isolation.**
  * **Why:** Both nodes list `Blocks on failure = ARM`, yet each is a single node in the DAG. In a strict DAG, one failed arm fails the single node and blocks all other arms from reaching `PK`/`GATE2` or `SC`.
  * **Exact change:**
    * **Rule:** Parameterize `S1_SMK[arm]`, `K4[arm]`, `E1[arm, seed]`, and `L6[switch, seed]` as per-arm/per-run tasks so an `ARM` failure quarantines only downstream tasks for that `arm`, while healthy arms proceed.

* **[GATE-4] Severity: HIGH — `L7` failure scope is `HEAD`, which is wrong.**
  * **Why:** `L7` tests model/arm robustness (`60 s` state blow-up, `bad input` NaN recovery, `N10` false reset, `L7.1` held-out gait). Those failures disqualify or flag an **arm** (candidate model), not a target head.
  * **Exact change:**
    * **Rule:** Change `L7` `Blocks on failure` from `HEAD` to `ARM` (with optional `HEAD` sub-flag only if a single head fails a ladder threshold).

* **[GATE-5] Severity: HIGH — `PK` (`Blocks on failure: -`) and `C2` (`-`) lack fallback/gating rules on failure.**
  * **Why:** If `PK` crashes, `E1` has no packing factor and risks OOM. If `C2`'s `L1.16` null calibration fails (`false-winner rate > 6.5%`), `GATE4` would select winners with an uncalibrated rule.
  * **Exact change:**
    * **Rule:** On `PK` failure, fall back to conservative packing (`pack = 1` or `<= 75% VRAM`, keeping `>= 8 GiB` free per 20.2). On `C3_NULL` (`L1.16`) failure, block `GATE4` (`ALL` for selection, still run `R`).

* **[GATE-6] Severity: MEDIUM — `K1` and `K5` failure scopes are under-specified.**
  * **Why:** In `K5`, a **causal cue** failure indicates a causality/pipeline defect (`ALL`), whereas a ~0 ceiling on one constant only masks that `HEAD`. Similarly, `K4` has no failure scope listed in the table.
  * **Exact change:**
    * **Rule:** `K5`: `ALL` (causal cue fail) / `HEAD` (ceiling ~ 0 masks head from `SC`/`GATE4`). `K4`: `NONE / DIAGNOSTIC` (logs failure to `SC`/`R`, does not block `E1`).

* **[GATE-7] Severity: MEDIUM — `G0` transient failure / `E1` OOM retry rules missing from graph notes.**
  * **Exact change:**
    * **Rule:** Add 20.1 #5 retry policy: 1 transient retry on `G0`/`S1`/`E1` (`compile failure -> eager fp32`; `OOM -> smaller micro-batch with gradient accumulation` preserving exact logical batch = 8 whole episodes).

---

## 4. Missing Tasks from the Test Plan or Build Plan

*(Excluding Job 2 `L10`, Stage 4 `L9`, Stage 5 `N13`, real-robot `N12`, and real Pi hardware `L1b`/`L8.2` per scope.)*

* **[MISS-1] Severity: CRITICAL — `N4` (driver-cap leak test) is missing.**
  * **Why:** Plan 15.3 & 20.1 #9 explicitly require keeping `motor` out of `GATE4` ranking until `N4` (paired world-cap vs fixed-cap test) measures whether `last_action` leaks motor strength.
  * **Exact change:**
    * **Node:** Add `N4` (`CPU` / `GPU` paired fixed-cap vs world-cap evaluation).
    * **Edge:** `GATE1_CPU --> N4 --> GATE4` (gates `motor` head eligibility in `GATE4`, does not block `E1`).

* **[MISS-2] Severity: HIGH — `L8.4` / Stage 1 Check 1a (evaluator frame parity) is missing from `L0`/`P0`.**
  * **Why:** Plan 15.1 #1 moved evaluator frame parity from `L8` to `L0`.
  * **Exact change:**
    * **Node:** Add `L8.4` frame parity check into `C1` (or `P0` if evaluator binary/script is present).

* **[MISS-3] Severity: HIGH — `N5` (survivor cohort) and `N7` (full 50 Hz event-head scoring + chatter) are missing from `SC`.**
  * **Why:** Without `N5`, late-horizon constant gains may be survivor selection; without `N7`, stride-4 scoring misses bad event ticks and output chatter.
  * **Exact change:**
    * **Node:** Add `N5` (against `driver × age × alive` prior from `C2_BASE`) and `N7` (stride phases 0–3 + chatter) explicitly inside `SC_STREAM` / `SC_AGG`.

* **[MISS-4] Severity: HIGH — `L3.4` (validation calibration check) and `L3.5` (L0 traceability fields) are missing from `S1`.**
  * **Why:** `S1` only checks finite, reproducible, parity, and ticks/updates, skipping `p` slope/intercept (±0.2) and 1-σ/95% coverage (`63–73%`, `90–98%`) per cell (≥ 100 episodes).
  * **Exact change:**
    * **Node:** Add `L3.4` (calibration sanity) and `L3.5` (L0 fields in smoke report) to `S1_SMK`.

* **[MISS-5] Severity: HIGH — `L0.2` split-disjointness (incl. held-out-driver & held-out-gait slices), `L0.3` `LOADER_VERSION`, poisoned-test-payload invariance test, and frozen Phase 4 theory cards check are incomplete/missing.**
  * **Exact change:**
    * **Node:** Expand `P0` to check git commit hash + frozen `02-theory-cards.md`, `L0.2` (zero episode-id and world-seed overlap across train/val/test + held-out-driver 1-of-8 + held-out-gait slice), and `L0.3` (`LOADER_VERSION`). Expand `C1` to include the poisoned-test-payload identical-checkpoint-hash test (Build Plan 1.5).

* **[MISS-6] Severity: MEDIUM — `L7.1` (held-out gait family), `L7.3` (edge/beyond-range), `L7.4` (inference stress: 10% drops, 40 ms delay jitter, ±30% loop jitter), and `L8.3` (exact determinism) are omitted from `L7` and `L8`.**
  * **Exact change:**
    * **Node:** Add `L7.1` (held-out gait), `L7.3`, and `L7.4` to `L7`; add `L8.3` (determinism) to `L8_EARLY` and `L8`.

* **[MISS-7] Severity: MEDIUM — Early-kill monitor and 5 s telemetry (`telemetry.py`) are missing from graph rules.**
  * **Exact change:**
    * **Rule:** Add `telemetry.py` (5 s GPU mem/load/updates-per-s) and 20.1 #12 early-kill rule (NaN or zero gain over prior at 25% updates) to `E1`/`L6`.

---

## 5. Idle GPU / CPU Periods and How to Fill Them

* **[IDLE-1] Severity: HIGH — Both A100s sit idle during `D0 + D1` (10–40 min if packing on node).**
  * **Fill with:** Right after `GATE_SYNTH` (`C1 & G0`), run `PK` (synthetic packing benchmark on `(8, 600, 60)` tensors), `G0`'s 256-update fp32-vs-bf16 matmul parity + `torch.compile` warmup, and `L8_EARLY` (TorchScript/ONNX export + GPU/CPU parity check on the 10 base architectures).

* **[IDLE-2] Severity: MEDIUM — CPUs sit mostly under-utilized during `S1_LR -> S1_SMK -> K1–K3, K5`.**
  * **Fill with:** Run `C3_NULL` (`L1.16` 1,000 null bootstrap fixtures) immediately after `C1`, and run `C2_BASE` (`N9` prior, driver×age prior, alive prior, kinematic, ridge, hand store), `N4` prep/eval, `L8_EARLY` batch=1 CPU latency proxy, and pre-generation of `L7` stress datasets (`N8` combined cells, `L7.6` 100 patches, `L7.4` jittered traces) while GPUs run `S1` and `K1–K5`.

* **[IDLE-3] Severity: HIGH — GPUs are under-utilized during `K1–K3, K5` (only a few small/ceiling runs across 160 GB VRAM) and during the slow-arm straggler tail of `E1`.**
  * **Fill with:**
    * During `K1–K5`: Pack `K1`, `K2` (multiple seeds), `K3`, `K5` (full-attention + causal cue), and `K4` (memory probe across all 10 arms × multiple pulse lags 2/4/8/12 s) concurrently on both A100s.
    * During `E1` spare slots & straggler tail (as slow `D` / `full-attention` runs finish last, without delaying `GATE4`): schedule 4th/5th seeds on fast/medium arms, 25%/50% data-curve runs, extra `K4` pulse lengths, and **speculative read-only `L7` stress inference** on already-completed `E1` arm checkpoints.

* **[IDLE-4] Severity: MEDIUM — GPUs idle during CPU-heavy `L8` / `SC_AGG` / `R`, and CPUs idle during `L6` training.**
  * **Fill with:** Run `L7` GPU stress inference (60 s rollouts, `N8` 800 combined episodes, `L7.6` patches) across both A100s in parallel with CPU `L8` export/latency/contract checks (`N11`) and `SC` bootstrap aggregation. Any remaining GPU capacity during `L6` runs switches on top-2/3 per-group leaders, 3rd/4th `L6` seeds, and paired switch combinations (or `16.4(c)` composite trunk+memory modules).

---

## 6. Comparison Fairness Hazards

* **[FAIR-1] Severity: CRITICAL — OOM retry with smaller micro-batch without gradient accumulation breaks `N6` and effective batch size.**
  * **Why:** Rule 20.1 #5 allows an OOM retry with a smaller micro-batch; if gradient accumulation is not enforced to keep logical batch = 8 whole episodes per optimizer step, heavy arms (`D`, `full-attention`) train with different gradient noise and LR dynamics.
  * **Exact change:**
    * **Rule:** Enforce on `S1`, `E1`, and `L6` that any OOM micro-batch retry must use exact gradient accumulation so logical batch = 8 whole episodes, supervised ticks, and total updates remain identical within `N6` (≤ 1%).

* **[FAIR-2] Severity: CRITICAL — Shared dynamic queue (`slowest-first`) + extra spare-GPU seeds break paired seed comparison.**
  * **Why:**
    1. If episode sampling uses worker/GPU-order RNG instead of a deterministic key per `(arm, seed)`, arms scheduled on different GPUs or packing slots see different episode orders, breaking paired world-block bootstrap (`L1.16`).
    2. If fast arms accumulate 6–8 spare-GPU seeds while slow arms have 3 seeds, pooling all seeds gives fast arms artificial bootstrap power or selection bias.
  * **Exact change:**
    * **Rule:** (a) Seed model init and episode sampler deterministically by `(seed, step)` independent of GPU/packing slot; (b) `SC_AGG` / `GATE4` must compute primary paired rankings strictly on the **matched seed set** (e.g., seeds `0, 1, 2` common to all arms), reporting extra seeds (`3+`) separately; (c) early-killed seeds remain in the matched denominator as failed/zero-gain runs (never dropped).

* **[FAIR-3] Severity: HIGH — `S1` 3-point LR check ("per family") can bias variants and leak validation.**
  * **Why:** Tuning LR on the validation split overfits selection; tuning LR only for a base "family" (e.g. `B` vs `B_spread_tau`, `C` vs `C_wide_gate`, `A` vs `A+store`) can mismatch variants.
  * **Exact change:**
    * **Rule:** Run `S1_LR` (3-point LR check) **per arm** on a small fixed train-only holdout (not the `E1` validation split) under equal update budget.

* **[FAIR-4] Severity: HIGH — Held-out-driver slice in `E1` without explicit train-split exclusion causes train-driver leakage.**
  * **Why:** Test Plan 20.1 #8 notes that a random 64/16/20 split puts every driver in train.
  * **Exact change:**
    * **Rule:** `D0` must construct the `E1` train split with 1 of 8 drivers physically excluded (keeping all 4 gait families in train), and expose both in-distribution val and held-out-driver val to `SC_STREAM` identically for all arms.

* **[FAIR-5] Severity: HIGH — Missing `N4`, `N5`, `N7`, and `K5` ceiling mask in `SC`/`GATE4` allow invalid wins.**
  * **Why:** Without `N4` gating `motor`, `N5` checking survivor selection, `N7` scoring event heads at 50 Hz, and `K5` masking zero-ceiling heads, arms can win on `last_action` driver-cap leakage, survivor bias, stride-4 chatter, or piled-head `σ`-floor artifacts.
  * **Exact change:**
    * **Rule:** `GATE4` ranks only heads read by S3/S4/S5 with `K5` ceiling > 0, keeps `motor` excluded unless `N4` passes, requires physical `σ` floor + `N5` + `N7` checks, and enforces `≥ 100` episodes per scored cell.

* **[FAIR-6] Severity: MEDIUM — `PK` packing or `bf16` matmul asymmetry could subtly alter arm behavior.**
  * **Exact change:**
    * **Rule:** `PK` never changes batch size or update count; `G0` enables `bf16` matmuls only on architectures that pass the 256-update `fp32` paired equivalence check (recurrences, averages, `log σ`, losses, and reductions remain `fp32` for all arms).

---

## Corrected Task Graph

```mermaid
flowchart TD
  P0["P0 pre-flight: env, 2 GPUs, git+frozen theory cards, L0.1 manifests, L0.2 disjoint splits incl. held-out driver/gait & test seal, L0.3 LOADER_VERSION, contract, clocks"] --> C1 & D0 & G0

  C1["C1 CPU unit+mutation tests L1 (incl. poisoned-test seal, L1.1-L1.16) + L8.4 evaluator frame parity"] --> GATE1_CPU & GATE_SYNTH & C3_NULL
  D0["D0 pack/verify memmap (train+val+held-out slices; clean in RAM; hashes)"] --> D1
  D1["D1 data tests L2.1-L2.7, N1 wheel fixtures, N2 accounting, N3 fingerprints"] --> GATE1_CPU & GATE1_GPU
  G0["G0 GPU capability: synthetic, fp32 vs bf16 256-upd parity, scan/attn kernels, compile warmup"] --> GATE_SYNTH & GATE1_GPU

  GATE_SYNTH{{"GATE_SYNTH: C1 + G0 OK (runs during D0+D1)"}} --> PK & L8_EARLY
  PK["PK synthetic packing benchmark (8,600,60): max runs/GPU before slowdown; fallback <=75% VRAM"] --> GATE2
  L8_EARLY["L8_EARLY base-arm export, L8.1 parity, L8.3 determinism, N11 contract, batch-1 CPU latency proxy"] --> R

  C3_NULL["C3_NULL L1.16 win-rule null calibration (1,000 fake runs <=6.5% false wins)"] --> GATE4

  GATE1_CPU{{"GATE1_CPU: C1 + D1 OK (C1 validates D1 code)"}} --> C2_BASE & N4 & GATE1_GPU
  C2_BASE["C2_BASE CPU baselines N9/L4.4 (priors, driver x age x alive, kinematic, ridge, hand store) + L7 stress-data prep"] --> SC_AGG
  N4["N4 driver-cap leak test (world-cap vs fixed-cap paired)"] --> GATE4

  GATE1_GPU{{"GATE1_GPU: C1 + D1 + G0 OK"}} --> G1
  G1["G1 load train tensors once to both GPUs (~7-8 GB)"] --> S1_LR
  S1_LR["S1_LR 3-pt LR check per arm on train-subset (equal budget)"] --> S1_SMK & K4
  S1_SMK["S1_SMK[arm] short smoke, N6 ticks/updates, real parity, L3.4 val calibration, L3.5 L0 fields"] --> GATE2

  GATE2{{"GATE2: N6 shared OK, K5 attn + >=1 baseline + >=2 arms passed (ARM quarantine)"}} --> K1 & K2 & K3 & K5

  K1["K1 oracle input (R2 > 0.95)"] --> GATE3
  K2["K2 shuffled labels across episodes (gain ~ 0)"] --> GATE3
  K3["K3 overfit 50 episodes"] --> GATE3
  K5["K5 full-attention ceiling + causal cue (outputs head mask)"] --> GATE3
  K4["K4[arm] synthetic memory probe +-1 pulse 4s/8s/12s (diagnostic, non-blocking)"] --> SC_AGG

  GATE3{{"GATE3: K1-K3 + K5 causal cue pass; per-head ceiling mask"}} --> E1
  E1["E1[arm,seed] shared slowest-first GPU queue (PK pack, determ. RNG, grad-accum on OOM retry, 25% early-kill, telemetry); >=3 matched seeds + spare-GPU extra seeds/curves"] --> SC_STREAM

  SC_STREAM["SC_STREAM live CPU scoring per finished run: val + held-out-driver, sigma floor, N5 survivor, N7 50Hz event+chatter"] --> SC_AGG
  SC_AGG["SC_AGG paired world-block bootstrap (matched seeds separate from extra seeds) + theory vs outcome (C2_BASE, K4, K5)"] --> GATE4

  GATE4{{"GATE4: C3_NULL <=6.5%, K5 head mask, N4 motor gate, >=100 eps/cell -> winners per group"}} --> L6
  L6["L6[switch,seed] one-switch-at-a-time on winner set (beta-NLL, 2-part head, ep-wt, dropout, inputs, 16.4c composite); >=2-3 matched seeds"] --> L7 & L8

  L7["L7[arm] stress on L6+E1 winners (GPU+CPU): L7.1 held-out gait, L7.2 ladders, L7.3 edge, L7.4 drops/jitter, L7.5 60s, L7.6 100 patches, L7.7 NaN/spikes, N8 combined, N10 false reset"] --> R
  L8["L8[arm] final export, L8.1 parity, L8.3 determinism, N11 contract, L8.2 batch-1 CPU latency proxy"] --> R

  R["R report (ON_TERMINAL: runs even on gate fail): L0/L3.5 metadata, all gates/tests, guess x arm, theory vs outcome, GPU-h used vs idle"]
```

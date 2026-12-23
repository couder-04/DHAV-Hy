Here is a full audit of the S2 Job 1 task graph against the test plan (`02-s2-test-plan.md`, sections 0–21) and build plan (phases 1–7). Every finding has an **ID**, **severity** (`CRITICAL` / `HIGH` / `MEDIUM`), and the **exact graph change** (node, edge, or rule).

---

### 1. Wrong or Missing Dependencies

* **`F1.1` [CRITICAL] — `L1.16` (win-rule null calibration) is trapped inside non-blocking `C2`, has wrong inputs, and doesn't gate `GATE4` or `GATE1`.**
  * **Problem:** `L1.16` uses synthetic fake runs (1,000 null fixtures), so it does not need `D0`/`D1`/`G0`. Placing it in `C2` (`Blocks on failure: -`) violates Gate L1 (Test Plan §2) and lets `GATE4` pick winners even if the false-winner rate exceeds 6.5%.
  * **Change:** Move `L1.16` into `C1_shared` (needs `P0`, scope `ALL`, feeds `GATE1` and `SC_agg`). Remove it from `C2`.

* **`F1.2` [CRITICAL] — `C2` (CPU baselines) waits on `G0` (GPU) and blocks `GATE3` → `E1`.**
  * **Problem:** `C2` depends on `GATE1` (hence waits on GPU capability `G0` and per-arm unit tests) and feeds `GATE3`, delaying `E1` GPU training until heavy CPU ridge regression and hand-store baselines finish. `E1` training only needs the cheap trivial prior (for early-kill, §20.1 #12); ridge, kinematic, and hand-store references are only needed at scoring (`SC_agg`).
  * **Change:** Split `C2` into `C2_priors` (trivial prior, driver×age prior, N5 driver×age×alive prior; needs `D1, C1_shared`; scope `ALL` for `SC`; feeds `E1_core` and `SC_run`) and `C2_refs` (N9 kinematic, L4.4 ridge, hand store; needs `D1, C1_shared`; scope `NONE`; feeds `SC_agg` only). Remove edge `C2 --> GATE3`.

* **`F1.3` [CRITICAL] — `SC` misses direct dependencies on `C2`, `K5`, `N4`, `L1.16`, and Theory Cards; `E1 --> SC` contradicts streaming.**
  * **Problem:** `SC` needs priors (`C2_priors`), references (`C2_refs`), per-head ceilings (`K5`), motor-leak mask (`N4`), calibrated win rule (`L1.16`), and frozen theory cards (`P0`). Moreover, a single edge `E1 --> SC` forces `SC` to wait for all `E1` runs to finish, contradicting the table ("streaming").
  * **Change:** Replace `E1 --> SC --> GATE4` with per-run `E1_core[a,s] --> SC_run[a,s]` (streaming CPU scoring as each run finishes, also needing `C2_priors`) and a single `SC_agg` node (needs all required `SC_run`, `C2_priors`, `C2_refs`, `K4`, `K5`, `N4`, `L1.16`, `L8_early`) feeding `GATE4`.

* **`F1.4` [CRITICAL] — `L6` connects straight to `R` with no scoring/comparison node, and `L7`/`L8` never test `L6` winners.**
  * **Problem:** `L6` trains switch variants (β-NLL, two-part head, episode weight, dropout, new inputs) and feeds `R` directly—nothing scores or bootstraps `L6` runs against the `GATE4` baseline. Because `L7` and `L8` run in parallel with `L6`, winning `L6` architectures (including two-part heads and new input channels that alter the export graph and contract `N11`) are never stress-tested (`L7`) or exported/contract-checked (`L8`).
  * **Change:** Add `SC_L6` (CPU streaming scoring + paired bootstrap vs `GATE4` winner; needs `L6, C2_priors`). Split `L7` into `L7_base` (needs `GATE4, D_stress`) and `L7_L6` (needs `SC_L6, D_stress`). Make `L8_final` depend on both `GATE4` and `SC_L6` (streaming per winner).

* **`F1.5` [CRITICAL] — `L7` reads stress/60 s/patch/beyond-range/N8/N10 datasets that no upstream task produces or validates.**
  * **Problem:** The 32k dataset consists of 12 s (600-tick) constant-world episodes (§16.2). `L7` requires 60 s episodes (`L7.5`), 100×2 mid-run grip-patch episodes (`L7.6`), beyond-range worlds (`L7.3`), combined stress cells (`N8`), and standstill episodes (`N10`), yet neither `P0`, `D0`, nor `D1` checks, packs, or simulates them.
  * **Change:** Add node `D_stress` (CPU: verify/pack pre-staged stress fixtures or generate them in MuJoCo; needs `GATE1`; feeds `L7_base` and `L7_L6`).

* **`F1.6` [HIGH] — `D0 --> G1` is redundant with `GATE1 --> G1`, while `N1`/`N2`/`L2.1` unnecessarily wait on `D0`.**
  * **Problem:** `D0 --> D1 --> GATE1 --> G1` already enforces `D0` before `G1`. Meanwhile, bundling `N1` (MuJoCo per-wheel fixtures), `N2` (world accounting on raw worlds), and `L2.1` (`validate.py` on raw folders) inside `D1` makes them wait for `D0` packing to finish.
  * **Change:** Split `D1` into `D1_pre` (`N1, N2, L2.1`; needs `P0`; runs in parallel with `D0`) and `D1` (`L2.2–L2.7, N3` on packed memmaps + split-leak checks; needs `D0, C1_shared`). Both feed `GATE1`.

* **`F1.7` [HIGH] — `PK` runs *after* `S1`, preventing `S1` from using measured packing.**
  * **Problem:** `S1` includes 10 arms × 3-point LR checks + 2× reproducibility runs (~30–40 GPU runs). Running `PK` after `S1` forces `S1` to run either unpacked (slow, idle GPU) or with a guessed packing count (OOM/slowdown risk).
  * **Change:** Replace `S1 --> PK --> GATE2` with `PK_synth` (needs `C1_shared, C1_arm, G0`; measures compile + 1/2/4-run packing limits on synthetic tensors of identical shape `(8, 600, 60)`) feeding `S1` (which runs packed and confirms throughput via telemetry).

* **`F1.8` [HIGH] — `K4` (synthetic memory probe) unnecessarily waits on `D0`/`D1`/`G1`/`S1`/`GATE2`.**
  * **Problem:** `K4` uses a 100% synthetic pulse stream (`±1` pulse at 4 s / 8 s + no-pulse); it never reads real data.
  * **Change:** Rewire `K4` to depend only on `C1_arm, G0, PK_synth` (running on GPUs while `D0`/`D1` pack and validate real data) and feed `SC_agg` (not `GATE3`).

* **`F1.9` [HIGH] — `R` (Report) has hard dependencies on `all` (`L6, L7, L8`), so it never runs when an upstream gate fails.**
  * **Problem:** Violates Test Plan §17 ("a failed gate stops the GPU work that depends on it... and the job still writes its report").
  * **Change:** Change `R`'s incoming edges to **`ALWAYS / FINALIZER` soft dependencies** (`-.->` in Mermaid) from `P0`, `GATE1–GATE4`, `E1_extra`, `SC_L6`, `L7_base`, `L7_L6`, `L8_final`, and `Telemetry`. Rule: `R` runs once every runnable task is `DONE`, `FAILED`, or `BLOCKED/SKIPPED`.

* **`F1.10` [HIGH] — Held-out-driver and held-out-gait splits have no producer or validator before `E1` / `L7.1`.**
  * **Problem:** Per §20.1 #8, a random 64/16/20 split puts all 8 drivers in train, making a held-out-driver slice impossible without a dedicated split (and `L7.1` needs a held-out-gait split).
  * **Change:** Extend `D0` to write the held-out-driver split (1/8 drivers held out, all 4 gait families in train) and held-out-gait split (plus any `L6` input-switch channels), and extend `D1` (`N3`) to assert zero driver/gait/episode/world-seed leakage across all splits.

---

### 2. Lost Parallelism and Critical Path

**Current Critical Path:**
`P0` → `D0` → `D1` → `GATE1` → `G1` → `S1` (unpacked) → `PK` → `GATE2` → `K5` → `GATE3` → `E1` (including backfill!) → `SC` → `GATE4` → `L6`/`L7` → `R`

**Estimated Wall-Time Drivers (on 2 × A100 80 GB + all CPUs):**
1. **`E1_core` (~55–70% of wall time):** 10 arms × 3 matched seeds + held-out-driver runs. Wall time is set by the slowest arms (`full-attention`, `D`, `C_wide`, `C`), which have lower throughput and smaller packing counts.
2. **`L6` (~15–25% of wall time):** Switches (β-NLL, two-part head, episode weight, dropout, inputs) × 2–3 seeds on the winning arm(s)—especially costly if `D` or `C` wins a guess group.
3. **`K5` (~5–10% of wall time):** Full-attention offline ceiling + causal cue on 32k data (mitigated by reusing `K5` as an `E1` arm).
4. **Startup `P0 → D0 → D1 → S1` (~5–10% of wall time):** Packing 15–20 GB raw files + SHA-256 + 17.4M-tick validation + 30+ smoke/LR runs.

**Lost Parallelism Findings:**

* **`F2.1` [CRITICAL] — Optional backfill runs inside monolithic `E1` delay `GATE4`, `L6`, `L7`, and `L8`.**
  * **Problem:** `E1` combines mandatory runs ("10 arms × ≥ 3 seeds") with optional backfill ("fill spare GPU with seeds/curve runs") in one node gating `SC → GATE4`.
  * **Change:** Split `E1` into `E1_core` (finite mandatory set: 10 arms × 3 seeds + held-out-driver runs; gates `GATE4`) and `E1_extra` (low-priority backfill: extra complete seed waves 4+ and 25%/50% data-curve runs; feeds `SC_run` → `R` only, never blocks `GATE4`).

* **`F2.2` [HIGH] — Duplicate full-attention training in `K5` and `E1`.**
  * **Problem:** Test Plan §5 (`L4.6`) explicitly notes full-attention offline IS one of the 10 `E1` arms. Running it in `K5` and again in `E1` doubles one of the slowest runs on the critical path.
  * **Change:** Rule on `K5` and `E1_core`: run `K5`'s full-attention offline under identical `E1` hyperparameters/splits/seeds (e.g., seeds 0–2 packed alongside `K1–K3` and causal cue) and **reuse its checkpoints directly as the `E1_core` full-attention arm**.

* **`F2.3` [HIGH] — `GATE2` blocks `K1–K3` and `K5` behind every slow arm finishing `S1`.**
  * **Problem:** `K1–K3` (oracle, shuffled, overfit 50) only need one fast reference arm to pass `S1`; `K5` only needs `full-attention` (and causal ref) to pass `S1`. Waiting for all 10 arms to finish `S1` + `PK` stalls the GPUs.
  * **Change:** Keep `GATE2` for `E1_core`, or allow `K1–K3` to launch as soon as the fast reference arm passes `S1[ref]` and `K5` as soon as `S1[full_attn]` passes (still requiring `N6` cross-arm audit before `E1_core` starts).

* **`F2.4` [HIGH] — `GATE3` needlessly waits on `K4` and `C2`.**
  * **Problem:** Neither `K4` (memory probe) nor `C2_refs` (ridge/hand store) gates `E1` (Test Plan §5: "Gate L4: L4.1–L4.3 pass. L4.4–L4.6 give reference numbers").
  * **Change:** Remove `K4` and `C2_refs` from `GATE3`'s inputs; wire both directly to `SC_agg`.

* **`F2.5` [MEDIUM] — `L8` (export/parity/contract/CPU latency proxy) waits until the very end of the job.**
  * **Problem:** Test Plan §15.1 #2 moves latency/export checks early so non-exportable or contract-breaking architectures are caught before hours of `E1` training.
  * **Change:** Split `L8` into `L8_early` (CPU: all 10 candidate architectures after `C1_shared, C1_arm`, catching export/determinism/contract/latency issues before or during `E1`) and `L8_final` (verifying trained `GATE4` + winning `L6` checkpoints).

---

### 3. Deadlocks, Gate Granularity, and Failure Scopes

* **`F3.1` [CRITICAL] — `GATE1` breaks `ARM` and `HEAD` failure isolation (blocks too much).**
  * **Problem:** `C1` declares `ALL / ARM` failure scope and `D1` declares `ALL / HEAD`, yet `GATE1` requires "all above" before `G1` and `C2`. A single arm's unit test failure or a single head's data anomaly kills the entire job.
  * **Change:** Split `C1` into `C1_shared` (`ALL`) and `C1_arm[a]` (`ARM`). `GATE1` requires `C1_shared`, `D1_pre`/`D1` shared checks (`ALL`), and `G0` CUDA health (`ALL`), while emitting a `head_mask` for any `HEAD`-scoped `D1` failure. Wire `C1_arm[a]` directly into `S1[a]` (and `K4[a]`, `L8_early[a]`), not `GATE1`.

* **`F3.2` [CRITICAL] — Backfill rule inside `E1` creates a starvation/livelock hazard for `GATE4`.**
  * **Problem:** "Fill spare GPU with seeds/curve runs" inside `E1` without a hard boundary can starve `GATE4` → `L6`/`L7`/`L8` until SLURM wall time expires.
  * **Change:** Scheduler priority rule: `Priority(P0..GATE3) > Priority(E1_core) > Priority(L6, L7) > Priority(E1_extra)`. `E1_extra` only pulls from the queue when no higher-priority task is runnable, and stops scheduling new tasks once `remaining_wall_time < margin_for_R`.

* **`F3.3` [CRITICAL] — `GATE2` pass rule (`>= 1 arm passed`) blocks too little; `N6` cross-arm failure scope is wrong.**
  * **Problem:** If 9 arms fail `S1`, a 1-arm "screen" is meaningless. If `N6` (tick/update parity across arms) fails globally due to a trainer bug, `S1`'s `ARM` scope cannot decide which arm to quarantine.
  * **Change:** Add explicit `N6` cross-arm audit node after `S1[a]`. Scope: `ALL` if systemic tick/update mismatch or systemic `L3.4` calibration failure across all arms; `ARM` if a single arm diverges. Update `GATE2` pass rule to: `N6 passed AND >= 2 causal arms passed AND ref arm passed` (plus `full-attn` passed for `K5`).

* **`F3.4` [HIGH] — `G0` failure scope (`ALL`) over-blocks on bf16/scan-kernel failures.**
  * **Problem:** If the 256-update bf16 vs fp32 parity check fails (e.g., slow recurrences, §20.1 #1) or a fused scan kernel fails, aborting `ALL` contradicts §20.1 #1 and #5 ("bf16 only where it matches fp32"; "compile failure -> eager fp32").
  * **Change:** Split `G0` failure rule: CUDA/2-GPU failure → `ALL`; bf16 parity failure → `FALLBACK` (force fp32 for failing ops/arms); scan kernel failure → `FALLBACK` to reference loop or `ARM` quarantine.

* **`F3.5` [HIGH] — `GATE3` pass rule (`K1-K3 pass`) blocks too little on `K5` failure; `K4` has no failure scope.**
  * **Problem:** If `K5` crashes or yields ceiling ≈ 0 for *every* S3/S4/S5-consumed head, `GATE3` still launches the full `E1` screen on unlearnable targets. Meanwhile, `K4` has no scope listed; failing RMSE ≤ 0.2 on a 5-frame baseline is expected (matches theory card) and must not fail the arm.
  * **Change:** Update `GATE3` pass rule: `K1–K3 pass (ALL) AND K5 completes with >= 1 S3/S4/S5 head above ceiling` (per-head ceiling ≈ 0 → `HEAD` mask; crash or 0 passing heads → `ALL`). Set `K4` failure scope to `NONE` (diagnostic curve) except NaN/crash → `ARM`.

* **`F3.6` [HIGH] — `PK` has `Blocks on failure: -` despite a hard edge to `GATE2`.**
  * **Problem:** Contradictory rule: if `PK` crashes or OOMs, a hard edge stalls `GATE2`.
  * **Change:** Add explicit fallback rule on `PK_synth`: transient OOM retries with smaller pack count (max 1 retry, §20.1 #5); persistent failure falls back to `pack = 1` run/GPU with a warning, never blocking `GATE2`.

* **`F3.7` [MEDIUM] — `L7` failure scope (`HEAD`) is wrong; `GATE4` tie-set can blow up `L6`.**
  * **Problem:** `L7` failures (60 s blow-up, NaN on spike, false reset, held-out gait cliff) are model/arm-specific (`ARM × HEAD`), not global `HEAD` failures across all arms. Also, if `GATE4` emits a large tie-set, running all `L6` switches on every tied arm explodes compute.
  * **Change:** Change `L7` failure scope to `ARM × HEAD` (advisory disqualification flag in `R`). Add `GATE4` rule: apply §19.3 tie-breaker (theory card match → cost/tick → fewer failure modes) to cap `L6` candidates (e.g., top 1–2 per guess group); if zero arms beat `C2` baselines on any active head, skip `L6`/`L7` and go directly to `R`.

* **`F3.8` [MEDIUM] — `L7` resource (`CPU+GPU`) risks VRAM OOM / co-scheduling deadlock.**
  * **Problem:** Holding GPU slots while waiting on CPU MuJoCo workers or loading extra stress datasets into VRAM alongside the resident 7–8 GB training set + packed `L6` runs can OOM.
  * **Change:** Decouple `L7` into `D_stress` (CPU), GPU inference tasks submitted to the shared `gpu_worker` queue (enforcing ≥ 8 GiB VRAM headroom, §20.2), and CPU scoring (`L7_sc`).

---

### 4. Missing Tasks from Test Plan or Build Plan

* **`F4.1` [CRITICAL] — `N4` (driver-cap leak test for `motor`) is completely absent.**
  * **Source:** Test Plan §15.3 `N4`, §15.5, §20.1 #9, Build Plan Phase 1 #7 ("motor out of ranking until N4").
  * **Change:** Add node `N4` (CPU/sim paired world-cap vs fixed-cap check; needs `P0, C1_shared`; scope `HEAD: motor`; feeds `SC_agg`). Rule: if `N4` is absent or fails, `motor` is forcibly masked out of `GATE4` ranking.

* **`F4.2` [CRITICAL] — `L3.2` (reproducibility), `L3.4` (`p` calibration & uncertainty coverage), and `L3.5` (L0 report fields) are missing from `S1`.**
  * **Source:** Test Plan §4 (`L3.2, L3.4, L3.5`), §15.2 (slope/logit intercept ±0.2 per cell, 1-σ coverage 63–73%, 95% interval 90–98%, ≥ 100 episodes/cell).
  * **Change:** Add `L3.2` (2× same-seed check ≤ 1e-3), `L3.4` (cell-wise `p` calibration & coverage), and `L3.5` (traceability fields) explicitly into `S1[a]`.

* **`F4.3` [CRITICAL] — `N5` (survivor cohort + driver×age×alive prior) and `N7` (50 Hz event scoring + output chatter) are missing from `C2` and `SC`.**
  * **Source:** Test Plan §15.3 `N5, N7`, §20.1 #7.
  * **Change:** Add `driver × age × alive` prior to `C2_priors`; add `N5` survivor-cohort scoring (+1 s / +6 s) and `N7` full-rate 50 Hz event-head scoring (phases 0–3) + chatter metric to `SC_run` and `SC_L6`.

* **`F4.4` [HIGH] — `L0.2` (split file check), `L8.4` (Stage 1 check 1a evaluator frame parity), frozen Theory Cards check, and `L0.3`/`L0.4` metadata checks are missing from `P0`.**
  * **Source:** Test Plan §1, §15.1 #1 (moved `L8.4` to L0), §19.1, Build Plan Phase 4.
  * **Change:** Expand `P0` to verify: `L0.2` split file (zero episode/world-seed overlap), `L8.4` evaluator frame parity, frozen `02-theory-cards.md` presence/commit hash, `git commit` + `LOADER_VERSION` + `nproc` affinity.

* **`F4.5` [HIGH] — `L7.1` (held-out gait family finalist training), `L7.3` (edge/beyond-range worlds), and `L7.4` (inference stress: drops/delay jitter/loop jitter) are missing from `L7`.**
  * **Source:** Test Plan §8, §20.1 #8.
  * **Change:** Add `L7.1` (GPU finalist training on held-out-gait split + scoring), `L7.3` (friction 0.03, delay 80 ms), and `L7.4` (10% frame drops, 40 ms delay jitter, ±30% loop jitter) explicitly into `L7_base` (and `L7.3`/`L7.4` into `L7_L6`).

* **`F4.6` [HIGH] — Poisoned-test-payload seal test, R9 piled-head σ-floor check, and strengthened `L1.5`/`L1.8`/param-count tests are missing from `C1`.**
  * **Source:** Build Plan Phase 1 #5, #7; Phase 2 Verify; Test Plan §15.1 #1, #3; §15.2.
  * **Change:** Explicitly include poisoned-test-payload hash-equality test and R9 σ-floor/S3-S5 head-filter checks in `C1_shared`, and loader+export causality (`L1.5`), `torch.where` NaN-backward (`L1.8`), and ±5% param-count checks in `C1_arm[a]`.

* **`F4.7` [MEDIUM] — `L8.3` (exact determinism), `telemetry.py` (5 s monitor), and `checkpoint.py` resume/retry rules are missing as graph elements.**
  * **Source:** Test Plan §9 (`L8.3`), §20.1 #5–#6, Build Plan Phase 3.
  * **Change:** Add `L8.3` determinism to `L8_early` and `L8_final`; add background node `Telemetry` (needs `P0`, feeds scheduler & `R`); codify atomic 2-generation checkpointing (key = `config+code+data+split+seed+precision`) and 1-retry transient fault handling (`OOM -> reduce pack`, `compile -> eager fp32`) as global scheduler rules.

---

### 5. Idle GPU / CPU Periods and How to Fill Them

* **`F5.1` [HIGH] — Idle GPU Window 1: After `G0` finishes while `D0` + `D1` run on CPUs (~5–15 min).**
  * **Fix:** Launch `PK_synth` (compile warmup + synthetic packing benchmark), GPU-side `C1_arm` checks (`L1.5, L1.6, L1.8`), and `K4` (synthetic memory probe for all passing arms) on both A100s immediately after `G0` + `C1_arm` pass. (Also, per §20.1 #10, staging pre-packed data from garuda turns `D0` into a <1 min hash check.)

* **`F5.2` [HIGH] — Idle GPU Window 2: Tail of `S1` and `K5` waiting behind `GATE2`/`GATE3`.**
  * **Fix:** Run `S1` packed (using `PK_synth`); start `K1–K3` as soon as the fast reference arm passes `S1`, and pack `K5` (full-attention seeds 0–2 + causal cue) alongside `K1–K3` as soon as `full-attention` passes `S1`, reusing `K5`'s runs as `E1_core`.

* **`F5.3` [HIGH] — Idle GPU Window 3: `E1` tail, `E1 → SC → GATE4` serialization, and `L6`/`L7` tails.**
  * **Fix:** Stream `SC_run` on CPUs as each `E1_core` run completes so `SC_agg` takes ~1–2 min after the last run. Immediately backfill idle GPU slots during `E1_core` tail, `SC_agg`, and `L6`/`L7` tails with `E1_extra` (complete seed waves 4+, 25%/50% data-curve runs) and `L7.1` held-out-gait finalist training.

* **`F5.4` [MEDIUM] — Idle CPU Window: During `K5` and early `E1` (after `D1` finishes, before first `E1` checkpoints complete).**
  * **Fix:** Run `C2_refs` (ridge, hand store), `L8_early` (all 10 architectures' export/determinism/contract/isolated-core latency proxy), `N4` (driver-cap check), and `D_stress` (MuJoCo generation/packing of 60 s, patch, beyond-range, `N8`, `N10` stress datasets) on CPU cores during `S1`/`K5`/`E1`.

---

### 6. Fairness Hazards

* **`F6.1` [CRITICAL] — Unequal seed counts from greedy GPU backfill bias the paired win rule and "every seed" criterion.**
  * **Problem:** Filling spare GPU slots with extra seeds lets fast arms (`5-frame`, `H1`, `A`) accumulate 6–8 seeds while slow arms (`D`, `C`) finish 3 seeds. This breaks paired seed comparison and penalizes fast arms under "must hold on every seed" (§0 Rule 8).
  * **Change:** Add `SC_agg` / `GATE4` rule: primary ranking uses the **exact matched seed set** completed by *every* surviving arm (e.g., seeds `{0, 1, 2}` with identical per-seed RNG/episode order). Schedule `E1_extra` in **complete seed waves** (all arms get seed 3 slowest-first before any arm gets seed 4), or report unpaired extra seeds strictly as stability diagnostics in `R`.

* **`F6.2` [CRITICAL] — Evaluating a "held-out-driver slice" on random-split models leaks the held-out driver.**
  * **Problem:** Random 64/16/20 puts every driver in train (§20.1 #8).
  * **Change:** Require dedicated `E1_ho_driver` runs inside `E1_core` trained on the `D0`/`D1`-verified held-out-driver split with identical budget, seeds, and updates for every arm.

* **`F6.3` [CRITICAL] — Missing active-head masking (`K5`, `N4`, R9, S3/S4/S5) biases `GATE4` toward "always normal" or leaked features.**
  * **Problem:** Without enforcing head masks in `SC_agg`, arms can win on unlearnable noise, piled heads dominated by σ-floor, unused heads, or the `last_action`→`motor` leak.
  * **Change:** Add explicit `head_mask` rule to `SC_agg` and `GATE4`: rank ONLY on heads that are (1) read by S3/S4/S5, (2) above `K5` ceiling, (3) free of `D1` HEAD failures, (4) using R9 physical σ-floor + nominal/off-nominal splits, and (5) excluding `motor` unless `N4` passes.

* **`F6.4` [HIGH] — `S1` 3-point LR tuning can introduce unequal tuning budgets or validation overfitting.**
  * **Problem:** If some arms share a family LR while others get individual 3-pt sweeps, or if LRs are picked on the full ranking validation set, arms receive unequal tuning or overfit val.
  * **Change:** Freeze exact LR-family groupings before submission; give every family an identical short-budget 3-point grid scored on a fixed selection criterion (train or held-out LR-subset, never full ranking val); freeze chosen LRs at `GATE2` for `E1_core`, `K5`, and `L6`.

* **`F6.5` [HIGH] — `N6` parity is only checked in `S1`, not on finished `E1`/`L6` checkpoints; precision/TF32 asymmetry.**
  * **Problem:** Packing, early-kill, or selective `bf16`/TF32 could silently change update counts, batch size, or numerics during `E1` or `L6`.
  * **Change:** Enforce `TF32 = off` in fp32 reference (§20.1 #1), enforce identical `precision` policy recorded in checkpoint keys, and run an exact `N6` audit (identical supervised ticks, update count, logical batch = 8 whole episodes, H5 = off) inside `SC_run` and `SC_L6` on every finished checkpoint. Early-kill (§20.1 #12) applies only to NaN or gain ≤ 0 after 25% updates and records the run as failed/0-gain (never silently drops a seed).

* **`F6.6` [HIGH] — Unmatched seeds/budgets in `L6`, missing `L6` input-channel scaling, and noisy CPU latency measurements.**
  * **Problem:** Comparing 2-seed `L6` runs against 3-seed `GATE4` baselines breaks paired bootstrap; `L6` input switches reading unscaled/RAM-only channels distort speed/fairness; running `L8` CPU latency proxy under heavy CPU load (`SC`/`D_stress`) gives arm-unfair timings.
  * **Change:** Require `L6` to run the exact matched seed set and update budget as its `GATE4` baseline (`SC_L6` paired bootstrap); pack/scale `L6` switch channels in `D0`/`D1` (`L1.13` train-only scalers); pin `L8_early`/`L8_final` latency proxies to dedicated isolated CPU cores (same pinning + deterministic FLOPs for every arm).

---

### Key Rule Summary for the Corrected Graph

* **Scopes:** `ALL` stops everything except `R`; `ARM` quarantines only that arm; `HEAD` masks only that head in `SC_agg`/`GATE4`; `FALLBACK` degrades safely (e.g., bf16 → fp32, `PK_synth` → `pack=1`); `NONE` is diagnostic/reference only.
* **Scheduling:** Shared slowest-first GPU queue across both A100s with strict priority `P0..GATE3 > E1_core > L6, L7 > E1_extra`; atomic 2-gen checkpoints (`config+code+data+split+seed+precision`); 1 retry on transient OOM/compile error; `R` is a terminal `ALWAYS` finalizer (`-.->`).

### Corrected Task Graph

```mermaid
flowchart TD
  P0["P0 Pre-flight (CPU, ALL): env, 2xA100, nproc, git/LOADER_VERSION, manifest+L0.2 splits SHA-256, test-seal absent, contract, clocks, L8.4 eval-frame parity, frozen theory cards"]

  P0 --> C1S["C1_shared (CPU, ALL): L1 unit+mutation (comparator, events, honest p, cache, scalers, R9 sigma-floor, poisoned-test-seal, L1.16 null-cal <=6.5%)"]
  P0 --> C1A["C1_arm[a] (CPU, ARM): per-arm L1 (causality loader+export, streaming parity >600t, reset, NaN-backward torch.where, params +-5%)"]
  P0 --> D0["D0 Pack data (CPU, ALL): memmap train+val, held-out-driver & held-out-gait splits, L6 switch channels, hashes"]
  P0 --> D1P["D1_pre (CPU, ALL/HEAD): L2.1 raw validate, N1 sim wheel fixtures, N2 world accounting"]
  P0 --> G0["G0 GPU cap (GPU, ALL CUDA / FALLBACK bf16+scan): 2xA100 health, fp32 ref (TF32 off), 256-upd bf16 check, scan kernels"]
  P0 --> TEL["Telemetry (bg, 5s): GPU mem/util, upd/s, ETA -> scheduler & R"]

  %% Early CPU & GPU work while D0/D1 run (no real data needed)
  C1S & C1A & G0 --> PK["PK_synth (GPU, FALLBACK pack=1): compile warmup + 1/2/4-run packing limit per family on synthetic shape"]
  C1A & G0 & PK --> K4["K4 Memory probe (GPU, NONE / ARM on NaN): synthetic +-1 pulse 4s/8s + no-pulse per arm"]
  C1S & C1A --> L8E["L8_early (CPU, ARM): per-arm export, parity, L8.3 determinism, N11 contract, isolated-core CPU latency proxy"]
  P0 & C1S --> N4["N4 Driver-cap leak (CPU/sim, HEAD motor): paired cap vs fixed-cap (absent/fail -> mask motor)"]

  %% Data validation & Gate 1
  D0 & C1S --> D1["D1 Data tests (CPU, ALL/HEAD): L2.2-L2.7 packed checks, N3 fingerprints + zero driver/gait split leak"]
  C1S & D1P & D1 & G0 --> GATE1{{"GATE 1: C1_shared + D1_pre + D1 + G0(CUDA) + L1.16 pass; emit data head_mask & precision policy"}}

  %% Priors, baselines, stress data prep (parallel with GPU work)
  D1 & C1S --> C2P["C2_priors (CPU, ALL for SC): trivial prior, driver x age prior, N5 driver x age x alive prior"]
  D1 & C1S --> C2R["C2_refs (CPU, NONE): N9 kinematic, L4.4 ridge, hand evidence store"]
  GATE1 --> DSTR["D_stress (CPU during E1): prep/sim L7.3 beyond-range, L7.5 60s, L7.6 100x2 patches, N8 combined, N10 standstill"]

  %% GPU data load, packed smoke, cross-arm audit & Gate 2
  GATE1 --> G1["G1 GPU load (GPU, ALL): load seen frames, active labels, masks (~7-8 GB) once onto both GPUs"]
  G1 & C1A & PK --> S1["S1[a] Smoke (GPU packed, ARM): L3.1 short run, equal-budget 3-pt LR/family, L3.2 2x repro, L3.3 real parity, L3.4 p-cal+cov, L3.5 L0 fields"]
  S1 --> N6["N6 Cross-arm audit (CPU, ALL systemic / ARM outlier): tick+update parity <=1%, batch=8, H5=off"]
  N6 & PK --> GATE2{{"GATE 2: N6 pass + >=2 causal arms & ref pass S1; LRs & packing frozen"}}

  %% Controls & Ceilings (K5 reuses full-attention for E1)
  GATE2 --> K1["K1 Oracle input (GPU, ALL): ref arm, R2 > 0.95"]
  GATE2 --> K2["K2 Shuffled labels (GPU, ALL): ref arm, gain ~ 0"]
  GATE2 --> K3["K3 Overfit 50 ep (GPU, ALL): ref arm, train loss near floor"]
  GATE2 --> K5["K5 Ceilings (GPU, HEAD mask / ALL if 0 active): full-attn offline (E1-identical, reused) + causal cue"]
  K1 & K2 & K3 & K5 --> GATE3{{"GATE 3: K1-K3 pass; K5 emits ceiling head_mask (>=1 S3/S4/S5 head > 0)"}}

  %% Screen (core vs non-blocking backfill) & streaming scoring
  GATE3 & C2P --> E1C["E1_core[a,s] (GPU slowest-first, ARM): 10 arms x matched 3 seeds (reusing K5 full-attn) + held-out-driver runs; early-kill"]
  GATE3 --> E1X["E1_extra (GPU low-priority backfill, non-blocking): complete seed waves 4+ & 25%/50% data curves"]
  E1C & C2P --> SCR["SC_run[a,s] (CPU streaming): per-cell, N5 survivor, N7 50Hz+chatter, exact N6 checkpoint audit"]
  E1X & C2P --> SCRX["SC_extra (CPU streaming): score backfill runs for diagnostics"]
  SCR & C2P & C2R & K4 & K5 & N4 & L8E & C1S --> SCA["SC_agg (CPU): matched-seed world-block bootstrap (L1.16), head_mask (S3/4/5 + K5 + N4 + R9), theory-vs-outcome"]
  SCA --> GATE4{{"GATE 4: winners per guess group (L1.16 + Sec 19.3 theory tie-break; >=1 beats C2)"}}

  %% Post-screen: L6 switches + scoring, L7 stress (base + L6), L8 final (base + L6)
  GATE4 --> L6["L6[w,sw,s] Switches (GPU, ARM/SWITCH): beta-NLL, 2-part head, ep-weight, dropout, inputs on GATE4 winners (matched seeds)"]
  L6 & C2P --> SCL6["SC_L6 (CPU streaming): paired bootstrap vs GATE4 winner + N5/N7/N6 audit"]
  GATE4 & DSTR --> L7B["L7_base (CPU+GPU, ARMxHEAD): L7.1 held-out-gait finalists + L7.2-L7.7 + N8 + N10 on GATE4 winners"]
  SCL6 & DSTR --> L7L6["L7_L6 (CPU+GPU, ARMxHEAD): L7.2-L7.7 + N8 + N10 on winning L6 switches"]
  GATE4 & SCL6 --> L8F["L8_final (CPU, ARM): export, parity, L8.3 determinism, N11 contract, isolated-core latency on GATE4 + L6 winners"]

  %% Terminal ALWAYS-RUN finalizer report (dashed edges = soft/always)
  P0 -.-> R["R Report (CPU, ALWAYS/FINALIZER): gates, tests, theory-vs-outcome, guess x arm tables, E1_extra, GPU-h used vs idle, Sec 12 pointers"]
  GATE1 -.-> R
  GATE2 -.-> R
  GATE3 -.-> R
  GATE4 -.-> R
  SCRX -.-> R
  SCL6 -.-> R
  L7B -.-> R
  L7L6 -.-> R
  L8F -.-> R
  TEL -.-> R
```

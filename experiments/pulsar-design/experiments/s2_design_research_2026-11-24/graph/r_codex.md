**Job 1 needs a dependency graph keyed by run, arm, and head.** The four global gates in the draft can hold successful work behind an unrelated failure, and the report can wait on tasks that will never run. The current checkout also reads test data on every training path, uses different training budgets for H1 and A–D, and launches static batches of processes. The corrected graph is a target for the build-plan implementation. I reviewed checkout `a8fcbe4` read-only. I did not run training or measure cluster throughput.

## Findings and exact graph changes

| ID | Severity | Finding and graph change |
|---|---|---|
| **S2-01** | **Critical** | **Enforce the test seal before packing or training.** Split `P0` into a launch check and `FREEZE`, which verifies the signed-off source manifest, immutable episode/world-seed split, contract, frame/label clocks within 1 ms, evaluator frame parity, config, and theory-card commit. Publish train/validation payloads only. If raw parts contain mixed splits, verify the 16 raw folders and cross-split fingerprints before staging, then verify the attestation and staged hashes in Job 1. Add `SEAL` to shared L1 with an isolated **synthetic** poisoned-test fixture and a deterministic checkpoint-state hash. Gate real-data training on `SEAL`. The current loader reads whole parts before splitting, the guard and both trainer paths use test, and the CLI has no `--final`. [dataset.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/dataset.py:54) · [train.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/train.py:340) |
| **S2-02** | **Critical** | **Make failure propagation follow artifact dependencies.** Delete `GATE1`, `GATE2`, and `GATE3` as global joins. Use shared checks for the pipeline invariants, an `ARM_READY[a]` check for each arm, and head/control status keyed by the affected head and arm. A shared loader, seal, or leakage fault blocks the consumers of that shared code or data. An arm-specific unit, precision, or parity failure quarantines that arm. A failed label or head check masks that head only if the trainer can exclude it consistently before fitting. If the bad head already affected shared gradients or checkpoint selection, invalidate those runs and require a clean fit. A failed GPU capability check attaches to that device or kernel unless it proves a shared defect. |
| **S2-03** | **High** | **Separate staging, validation, and smoke.** The draft gives `G1` inconsistent prerequisites and makes `C2` wait for a GPU check it never uses. Split `G1` into `RESIDENT[gpu]` and real-data run admission. `D0` publishes immutable, hash-verified shards to `RESIDENT` and to `D1` in parallel. GPU workers can stage bytes and warm up on synthetic data while `D1` checks semantics. Admit real-data runs only after the relevant `D1`, shared L1, and per-arm checks pass. Start raw accounting and fingerprint work from verified source metadata while packing runs. Fit each CPU baseline once its split, cuts, labels, and feature code are valid. Start null fixtures as soon as the frozen comparator, metrics, and win procedure are available. |
| **S2-04** | **Critical** | **Make the comparator and scoring policy upstream dependencies.** Add `SCORE_SPEC` and `NULL` as explicit nodes. Require production comparator fixtures with interleaved heads, the known ln 2/ln 9 gains, and hard failures on missing or duplicate keys, changed truth, or unexpected NaNs. Write explicitly named columns and integer tick keys, and validate every bundle against a frozen expected `(episode, tick, head)` index before scoring. Distinguish predeclared censored labels from unexpected NaNs. Freeze physical-unit σ floors, the downstream reader list, and the ranking rules before runs. Require the 1,000-fixture, ≤6.5% false-winner calibration of the actual world-block, simultaneous decision procedure before declaring winners. A failed null check blocks winners and winner-dependent work. Descriptive tables and independent tests still finish. Today `compare()` reads `test_pred.npz`, intersects rows, and maps truth columns through report order. [experiments.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/experiments.py:144) |
| **S2-05** | **Critical** | **Give E1 a real held-out-driver fit.** Add `SPLITS` before packing, fitting scalers, baselines, and training. My proposed layout is one common fitting split excluding one of eight drivers, with all four gait families represented in training. Evaluate every arm on both an in-domain validation slice and the excluded-driver slice, preserving the sealed test assignment and disjoint world seeds. For the finalist gait-transfer experiment, create a separate fit excluding the entire predeclared gait family. Fit scalers, priors, calibration, and LR choices without access to the corresponding held-out scoring slice. The current split shuffles episode IDs, and IDs depend on directory order. [dataset.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/dataset.py:54) · [dataset.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/dataset.py:103) |
| **S2-06** | **Critical** | **Make N6 an admission check and a per-run receipt.** Expand `S1` into per-arm plumbing, per-family equal-budget three-point LR checks, and paired 256-update precision checks. Freeze the logical batch of eight whole episodes, sampled episode order per seed, supervised tick and mask ledgers, updates, warm-up/cosine schedule, H5 off, and parameter-count check. Separate tuning and calibration rows from ranking rows. Verify the ledger at smoke and at each E1/L6 completion. A microbatch retry must preserve logical batches, loss denominators, and updates. Apply the same precision policy to paired comparisons, with fp32 recurrences, averages, log σ, losses, and reductions. Today H1 trains on shuffled stride-4 rows in batches of 1,024, A–D train on whole episodes at full rate, the scheduler uses validation-driven decay and early stopping, and the stock H1 config enables H5. [train.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/train.py:83) · [train.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/train.py:130) · [experiments.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/experiments.py:29) |
| **S2-07** | **High** | **Give the L3 checks individual results.** Add real-data repeat runs, trained streaming/reset parity, calibration, and provenance checks to `S1[a]`. Enforce the L3 reproducibility tolerance of `1e-3`, real-data parity at `1e-4`, and the stronger synthetic tail/reset, small-σ, and rare-logit checks. Use the frozen nominal/off-nominal and pre/post-evidence cells for calibration. Report cells with fewer than 100 episodes as insufficient and schedule predeclared validation top-ups where available. Keep honest-p checks on prediction and export paths. Today `to_units()` applies sigmoid to the weighted-BCE logit and only the test prediction path corrects it. [guesser.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/guesser.py:217) · [train.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/train.py:215) |
| **S2-08** | **High** | **Release L4 controls as soon as their own inputs pass.** Split `K2` into shuffled-label leakage and linear/ridge references, and split `K5` into the offline ceiling and causal cue. Start oracle, shuffle, and overfit on the validated harness and relevant smoke path. The affected screen waits for these three hard controls and the relevant ceiling/cue. A shared leakage failure blocks all affected comparisons, while a localized oracle or overfit failure blocks its head or arm. Give each arm its own `MEMORY[a]` task with identical suffixes, ±pulse, no-pulse uncertainty, and 4/8 s retention. Memory, ridge, and hand-store results feed diagnostics and the report. A failed reference blocks only metrics that require it. Start the offline ceiling from its frozen reference config, upstream of E1. Reuse its checkpoints as the offline E1 entry only when split, objective, budget, seed, and scoring provenance match. Keep offline attention in the comparison table with deployable-winner eligibility disabled. |
| **S2-09** | **High** | **Add the missing data and leakage work as producers.** Make `D1` publish L2.1–L2.7 checks, N1 per-wheel simulator fixtures, N2 requested-world/outcome accounting, N3 stable IDs and prefix fingerprints, and the frozen label, censoring, and cut rules. Include both fall horizons, both physical/world views of the moving quantities, and the `push_recent` count check. Add `N4_DATA → N4_MOTOR` for paired world-cap and fixed-cap worlds plus matched estimator evaluation. Start generating those pairs while the GPUs run smoke. Only motor eligibility waits on N4. A weak fixed-cap result masks motor from selection and preserves the other head results. Changing `--cmd-mode` alone still uses `v_max(w)` for the driver cap. [worlds.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/worlds.py:286) · [dataset.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/dataset.py:112) |
| **S2-10** | **High** | **Score each verified run immediately and select per group.** Replace `E1 → SC → GATE4` with `RUN_DONE[a,seed,split] → PRED → SCORE[a,seed,head,cell] → PICK[group]`. Preserve common stride-4 keys for the main table and add N7’s four stride phases and chatter at 50 Hz for event heads. Add N5’s event-by-3-s and alive-to-event+8-s common cohort, one weight per world, and matched driver×age×alive prior. Include driver, age, evidence and fall-distance cells, late post-event gain, calibration and coverage. Generate tags at full rate before subsampling. Currently the sequence bundle writes zero event flags, and the feature path subsamples event flags before the evaluator accumulates them. [train.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/train.py:296) · [dataset.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/dataset.py:189) · [evaluate.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/evaluate.py:20) |
| **S2-11** | **High** | **Require three common seeds and define how extras enter the analysis.** Reserve three predeclared seed IDs per admitted E1 arm and use the same validation worlds and sampler schedule per seed. `PICK[group]` waits for the required eligible competitors to finish scoring or reach an explicit terminal exclusion. A missing required seed makes that arm incomplete for that comparison. Freeze coverage of optional work and its cutoff in advance. Include extra seeds in the primary rule only as complete matched cohorts under the calibrated procedure. Publish partial cohorts and 25%/50% curves separately. Join each pick to its frozen theory card. Flag unexplained contradictions for that group and release ties or unavailable results explicitly. |
| **S2-12** | **High** | **Connect L6 to the checkpoints L7 and L8 actually evaluate.** For each selected group, run the approved single switches against a fixed, matched E1 baseline and score them on the same seeds and protocol. Include β-NLL, two-part heads, episode weights, dropout, and any input switches frozen before launch. Run independent switches in parallel. Start L7/L8 on selected base checkpoints while L6 runs, then run the applicable checks on surviving variants using `L6_SCORE → VARIANT_CHECKS`. Baseline checkpoint reuse requires matching provenance and seed. Where a threshold or switch remains OPEN, report measurements or the unresolved choice and keep its qualification undecided. |
| **S2-13** | **High** | **Put L7 inputs in the graph.** Add CPU `STRESS_DATA[cell]` tasks from the frozen recipes, then require both a validated stress cell and a ready checkpoint for `STRESS[checkpoint,cell]`. Include held-out gait fits, ladders, beyond-range worlds, drop/delay/loop jitter, N8’s eight cells × 100 paired seeds, 60 s streams, N10 false reset, recovery patches in both directions, and NaN/spikes. Share immutable paired streams across arms. Make timeouts and dropped worlds visible in the denominator. Localize a failed cell to its consumers. `collect.py` has a duration flag, but its CLI draws worlds and does not provide the full paired stress recipe. The existing trainer’s 600-tick cap cannot exercise a 60 s stream. [collect.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/collect.py:766) · [train.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/train.py:30) |
| **S2-14** | **High** | **Split export qualification from the latency proxy.** Run an early export/proxy per deployable candidate at planned width once its model interface is verified. Then run checkpoint-specific export parity, exact determinism, N11 consumer integration against S3/S4/S5, and the timed CPU proxy on selected models and applicable L6 variants. Gate each check on its actual checkpoint and consumer dependencies. The launch checks cover evaluator frame parity. Record Pi-with-actor latency as pending hardware, along with N12; Stage 4 policy value, S5 guard tests, and final training/test belong to their planned later stages. Current `nets.py` registers four A–D models and lacks `reset()`/`step()`. The stock screen generates six configurations, including both H1 variants. The four additional E1 designs and the export/streaming interfaces need implementation. [nets.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/nets.py:222) · [experiments.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/experiments.py:107) |
| **S2-15** | **High** | **Make packing an admission rule, not a barrier.** Start required runs in solo slots as soon as eligible. Publish safe packing mixes incrementally from solo and mixed smoke throughput, under the user’s no-slowdown rule, with measured VRAM and cgroup RAM headroom. Schedule the longest ready required runs first across both GPUs. Fill safe gaps with matched seed cohorts, nested curves, probes, and ready stress inference. Reserve capacity for near-ready critical work. Use spare CPU cores for sharded validation, stress generation, scoring, bootstrap and report prep, with bounded BLAS threads and cores reserved for GPU dispatch. Keep telemetry every 5 s and use projected completion and idle reasons. The current script requests 48 CPUs and two GPUs, starts one subprocess per run round-robin, and polls global free RAM. Each trainer loads its own data and allocates its own device tensors. Replace that launch path with `s2_node.sbatch` and the planned scheduler and resident workers. [param/train.sbatch](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/param/train.sbatch:9) · [param/train.sbatch](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/param/train.sbatch:71) · [train.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/train.py:94) |
| **S2-16** | **Critical** | **Guarantee queue progress, valid resume, and a report after failure.** Register tasks with terminal states for pass, fail, blocked, and skipped, including generated children and explicit reasons. Give resource admission and workers bounded waits and classify permanent versus retryable faults. Checkpoint atomically with two generations and verify config, code, data, split, seed, and precision keys. Save optimizer, scaler, scheduler, RNG and sampler state. Skip only a verified `DONE` task with all required artifacts, and resume interrupted work only from a verified compatible generation. Publish predictions separately so scoring can retry without retraining. Make `R` a terminal-state join that also receives scheduler and telemetry events. Add a before-submission synthetic dry run with a killed-and-resumed run and planted failure. Today `train.py` directly saves a single end-of-training checkpoint and produces predictions and reports in the trainer process. [train.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/train.py:237) · [train.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/train.py:375) |
| **S2-17** | **High** | **Measure the real hot paths before trusting the wall-time forecast.** Add Phase 1–3 release verification as a submission prerequisite, including the old and new tests, requested reviews, retired-path removal, and the scheduler dry run. Benchmark end-to-end training and validation inference in `S1/PK`, including compiled and fp32 fallback paths. Today C executes a Python recurrence loop in each of three blocks, A/D use a sequence-length convolution for fades, D’s token-attention path has no verified fused-kernel result, the loss synchronizes through `float()` per batch, and sequence prediction transfers one episode at a time. These paths can leave the GPU underfed or make the slow arms dominate. [nets.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/nets.py:31) · [nets.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/nets.py:143) · [nets.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/nets.py:193) · [guesser.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/guesser.py:333) · [train.py](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/train.py:284) |

## Critical path and allocation estimate

The likely main chain is **verified staging and shared data checks → slowest required smoke or L4 ceiling/cue → last required seed for a live guess group → that group’s scores and pick → longest L6 variant or finalist stress/export branch**. C, D, and full offline attention are the first suspects for the GPU tail. The scan and attention changes can alter their ordering. N4 can independently set the motor decision time. Stress collection can independently set the L7 finish time if paired simulations and 60 s streams start late.

The plan’s **rough two hours to the screen** is a planning guess. The checked-in script requests **six hours total**. At that assumed screen start, about four hours remain for E1 and every later branch. For scale, 29,022 usable episodes × 64% ÷ 8 is about **2,322 updates per full-data pass**, before the held-out-driver adjustment. Thirty full-budget E1 entries would therefore require about **69,700 updates per pass** before any ceiling reuse. At a hypothetical aggregate 100 updates/s across both GPUs, ten passes take about **1 h 56 min** for training alone. That example excludes validation inference, switches, stress, and export. There is no verified fit within six hours. Use the measured per-arm train and inference rates, tested packing mixes, remaining updates, and CPU stress rates to forecast completion before admitting extras. [param/train.sbatch](${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline/param/train.sbatch:15)

The startup GPU gap is useful for synthetic capability checks, compile warm-up, and verified staging. During training, the CPU pool can produce paired stress inputs, fit baselines, and score finished batches. During the final GPU tail, fill safe capacity with already eligible matched seeds, curves, probes, or inference. If every remaining candidate still needs an upstream result, the resulting idle interval is a dependency cost and belongs in the report.

## Corrected graph

Solid arrows require a usable upstream artifact. Dotted arrows carry resource advice, optional results, or terminal status. Arm, head, seed, split, cell, and checkpoint nodes expand by key. Group picks resolve terminal exclusions explicitly. Within Job 1, the report opens at launch and finalizes after all registered tasks reach terminal states.

```mermaid
flowchart TD
  PRE["Before submission · Phase 1–3 tests and reviews, dry run, source validation and sealed staging"] --> P0["P0 · Launch scheduler, report and telemetry"]

  P0 --> FREEZE["FREEZE · Manifest and split attestations, configs, theory cards, contract, clocks and frame parity"]
  P0 --> C1["C1 shared · Unit and mutation tests, honest p and synthetic poison seal"]
  P0 --> C1A["C1 arm · Production causality, reset, backward safety and parameter count"]
  P0 --> G0["G0 per GPU · Synthetic capability checks and warm-up"]

  FREEZE --> SPLITS["SPLITS · World-disjoint fitting, tuning, calibration and scoring keys"]
  FREEZE --> SPEC["SCORE_SPEC · Comparator, head and cell rules, floors and win procedure"]
  C1 --> SPEC
  SPEC --> NULL["NULL · Calibrate simultaneous world-block win rule"]

  SPLITS --> D0["D0 · Pack and publish verified train and validation shards"]
  FREEZE --> RAW["L2 raw · Source attestations, N1 fixtures, N2 accounting and N3 fingerprints"]
  D0 --> D1["D1 packed · Labels, tags, cuts, coverage and usable head masks"]
  RAW --> D1
  D0 --> RES["RESIDENT per GPU · One verified data copy"]
  G0 --> RES

  D1 --> BASE["N9 and L4 references · Priors, kinematic, ridge and hand store on matched keys"]
  SPEC --> BASE
  FREEZE --> MOTOR_DATA["N4 data · Paired world-cap and fixed-cap worlds"]
  FREEZE --> STRESS_DATA["L7 inputs · Frozen paired stress recipes and gait split"]
  RAW --> STRESS_DATA

  C1 --> ADMIT["Validated real-data harness"]
  D1 --> ADMIT
  RES --> ADMIT

  ADMIT --> SMOKE["S1 per arm and family · Repeats, parity, calibration, N6, LR and paired precision"]
  C1A --> SMOKE
  FREEZE --> SMOKE
  SMOKE --> PACK["PK · Incremental solo and mixed throughput, RAM and VRAM limits"]
  SMOKE --> EARLY["Early planned-width export and cluster latency proxy"]
  SMOKE --> MEMORY["K4 per arm · Pulse and no-pulse retention"]
  SMOKE --> ORACLE["K1 per applicable head · Oracle"]
  SMOKE --> SHUFFLE["K2 per applicable head · Shuffled labels"]
  SMOKE --> OVERFIT["K3 per applicable arm and head · Overfit"]
  SMOKE --> CUE["K5 causal cue per head"]
  SMOKE --> CEILING["K5 offline reference and per-head ceiling"]
  SMOKE --> MOTOR["N4 motor · Matched estimator evaluation"]
  MOTOR_DATA --> MOTOR

  SMOKE --> READY["E1 admission per arm · Shared controls and applicable head results"]
  ORACLE --> READY
  SHUFFLE --> READY
  OVERFIT --> READY
  CUE --> READY
  CEILING --> READY

  READY --> RUN["E1 run per arm and seed · Three common seeds, verified checkpoint and N6 receipt"]
  CEILING -.-> RUN
  PACK -.-> RUN
  READY --> EXTRA["Spare slots · Matched seeds, nested curves and extra controls"]
  PACK -.-> EXTRA

  RUN --> PRED["PRED per run · Validation artifacts with verified keys"]
  PRED --> SCORE["SCORE per seed, head and cell · N5 cohort and N7 full-rate events"]
  SPEC --> SCORE
  BASE --> SCORE
  EXTRA -.-> SCORE

  SCORE --> PICK["PICK per guess group · Eligible complete cohorts, theory check and winner or tie"]
  NULL --> PICK
  MOTOR --> ELIG["Motor eligibility only"]
  ELIG --> PICK

  PICK --> L6["L6 · Each approved single switch and matched baseline"]
  L6 --> L6_SCORE["L6 score · Same protocol and seed pairs"]
  L6_SCORE --> VARIANT["Surviving variant checkpoints"]
  PICK --> BASE_CHECK["Selected base checkpoints"]

  BASE_CHECK --> STRESS["L7 per checkpoint and cell · Paired robustness, N8, recovery and N10"]
  VARIANT --> STRESS
  STRESS_DATA --> STRESS
  BASE_CHECK --> EXPORT["L8 per checkpoint · Export, parity, determinism, N11 and CPU proxy"]
  VARIANT --> EXPORT
  STRESS_DATA --> GAIT["L7 held-out gait fits and paired scores"]
  PICK --> GAIT

  P0 -.-> TERM["Scheduler ledger · All required and optional tasks terminal"]
  EARLY -.-> TERM
  MEMORY -.-> TERM
  EXTRA -.-> TERM
  PICK -.-> TERM
  L6_SCORE -.-> TERM
  STRESS -.-> TERM
  GAIT -.-> TERM
  EXPORT -.-> TERM
  TERM --> R["R · Results and provenance, failed and blocked tasks, theory versus outcome, GPU-hours and idle reasons"]
```
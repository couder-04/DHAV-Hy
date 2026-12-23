# S2 job 1 task graph: merged review (25 Nov 2026)

Inputs: four reviews of `design/stages/02-s2-job-graph.md` (draft v1). None was empty.
- Cx = Codex (`r_codex.md`, 24 KB), Ne = agy neon (`r_neon.md`, 30 KB), Hy = agy hydrogen (`r_hydrogen.md`, 23 KB),
  Cl = Claude (`r_claude.md`, 34 KB).
- Plans: `02-s2-test-plan.md` (sections 0-22) and the build plan `idempotent-gathering-giraffe.md` (phases 1-7).

How I checked: each point against the graph, the two plans and the code. The reviewers read commit `a8fcbe4`.
Since then the working tree changed (uncommitted, Phase 1 in progress): full-file SHA-256 and the cache key
(`dataset.py:59-96`), full-rate event tags and the push relabel (`dataset.py`), honest p inside `to_units`
(`guesser.py:229-235`), and a comparator keyed by name with hard errors and `--split val` (`experiments.py:190-263`).
`train.py` and `nets.py` are unchanged. So code citations below are for `a8fcbe4`, and I note where the working tree
already fixes a point.

Verdicts: CONFIRMED = I found it true in the source. REFUTED = the source says otherwise. UNCLEAR = reviewers
disagree, or the plans do not settle it. USER = a choice for the user. I picked none of the USER items.

Fixed rules kept everywhere: one node, one job; dependency scheduling; independent tasks in parallel; spare GPU goes
to more seeds and tests; a failed task blocks only its dependents; fp32 recurrences; same batch and updates per arm;
no test split in job 1.

---

## 1. Findings

### 1a. Graph shape: gates, scopes, the report

| ID | Finding | Raised by | Verdict | Evidence | Fix |
|---|---|---|---|---|---|
| M01 | R needs "all", so one failed task stops the report. Plan 17 says the job still writes its report. | Cx Ne Hy Cl | CONFIRMED | graph table row R; plan 17 | R becomes a finally node: it runs when every task is PASS, FAIL, BLOCKED or SKIPPED. Dotted edges. Also a partial R on the walltime signal. |
| M02 | GATE1 "all above" ignores the ARM and HEAD scopes of C1 and D1. One arm's unit test or one head's label kills everything. | Cx Ne Hy Cl | CONFIRMED | graph rows C1, D1, GATE1 | Gates give a verdict from ALL-scope checks only, plus `masks.json` (quarantined arms, masked heads). Arm checks feed that arm's tasks. |
| M03 | S1, E1, L6 are single nodes with ARM scope. In a DAG one failed arm fails the node. | Cx Ne Hy Cl | CONFIRMED | graph rows S1, E1, L6 | One task per arm, per arm x seed, per switch x seed. |
| M04 | GATE2 "at least 1 arm passed" lets a one-arm screen run with nothing to compare. | Ne Hy Cl, Cx implied | CONFIRMED | graph row GATE2 | Per-arm readiness plus a minimum arm set written before the job. GATE4 = INCOMPLETE below it. Size of the set: USER. |
| M05 | C2 (CPU baselines) waits on the GPU check G0 through GATE1, and E1 waits on C2 through GATE3. E1 reads neither. | Cx Ne Hy Cl | CONFIRMED | graph edges; plan 5 "L4.4-L4.6 give reference numbers" | C2 needs only checked data and code. C2 feeds SC, not GATE3. |
| M06 | The win-rule null calibration L1.16 sits in C2 with scope "-". So winners can be named with an uncalibrated rule. | Cx Ne Hy Cl | CONFIRMED | graph row C2; plan 15.2 L1.16 | Own task WNULL after C1 shared. A fail blocks GATE4 only. |
| M06b | Should WNULL also gate GATE1? Ne says yes; Cx, Hy, Cl say only GATE4. Plan 2 lists L1.16 inside "Gate L1". | Ne vs Cx Hy Cl | UNCLEAR | plan 2 vs plan 21 "blocks only dependents" | v2 draws GATE4 only, following plan 21. USER confirm. |
| M07 | K4 (memory probe) gives reference curves but gates E1. | Cx Ne Hy Cl | CONFIRMED | plan 5 | K4 feeds SC and R only. Scope NONE (crash or NaN: ARM). |
| M07b | Does K4 need real data? Ne, Hy: purely synthetic, can start early. Cx, Cl: per arm after smoke. Plan L4.5 says "synthetic channel" but not whether it rides on real frames. | Ne Hy vs Cx Cl | UNCLEAR | plan L4.5, 15.2 | v2 runs K4[arm] after S1[arm] (needs the arm's LR). It is off the critical path either way. |
| M08 | K1-K3 wait for every arm's smoke and for packing. They need one working reference arm. | Cx Ne Hy Cl | CONFIRMED | graph edges S1 -> PK -> GATE2 -> K | S1R = smoke of H1_noH5 alone. K1-K3 need S1R only. |
| M09 | Does K5 (full-attention ceiling, causal cue) gate E1, or only the score? Cl: score only. Cx, Ne, Hy: before E1. | Cl vs Cx Ne Hy | UNCLEAR | plan 15.1#4 "ceilings gate the screen"; build plan 1.7 "selection only on heads above the L4 ceiling"; `train.py:186-197` picks the checkpoint on all labelled heads | The approved build plan makes E1's checkpoint pick read the ceiling, so v2 keeps K5 -> GATE3. Cl's option (fixed head list and final weights, then K5 -> SC only, K5 off the critical path) is a USER change. |
| M10 | The full-attention offline arm fails streaming parity by design and gets quarantined. Training it in K5 and again in E1 costs the slowest run twice. | Cl Cx Ne | CONFIRMED | non-causal by plan L4.6; no `reset()`/`step()` in `nets.py` | Tag `offline_ref`: no streaming parity, no export, never a winner. K5 seed 0 = the ceiling. K5 seeds 1..S-1 under the E1 config are its E1 row. |
| M11 | L6 runs reach R unscored. L7 and L8 never see an L6 variant. | Cx Ne Hy Cl | CONFIRMED | graph `L6 --> R` | Add SC6 (same scoring). Fix shape: Cx, Ne, Cl run L7/L8 on base picks in parallel with L6, then a second wave on L6 winners. Hy runs L6 then L7/L8 in series. v2 uses the two-wave form, because L7 on base picks does not depend on L6 (parallel rule). |
| M12 | Hidden human decisions: "best arms" for L6, the LR pick, the L6 switch list, the L7 thresholds ("open"). The job would wait for a person, or pick for the user. | Cl Cx, Ne partly | CONFIRMED | graph rows L6, L7; plan 7, 14, 20.2; memory "decide after experiment" | `rules.json`, hashed in P0: LR pick rule, L6 arm rule (or a fixed arm list), switch list, L7 thresholds or "report only". Contents: USER. Ne's "top 1-2 per group" cap is one USER option. |
| M13 | L7 scope HEAD is wrong. 60 s blow-up, NaN recovery, false reset fail a model. | Ne Hy Cl | CONFIRMED | graph row L7 | ARM, with a HEAD sub-flag for one-head ladder fails. |
| M14 | K1-K3 scope "ALL" is too wide? Cl, Cx: K1 per head, K2 ALL, K3 per arm. Ne keeps ALL on the reference arm. | Cl Cx vs Ne | UNCLEAR | plan L4.2 "R2 > 0.95 for that head"; plan 12 | v2 uses K1 HEAD (ALL if most heads fail), K2 ALL, K3 ARM. USER confirm. |
| M15 | PK has scope "-" but a hard edge into GATE2. A PK crash stalls GATE2. | Ne Hy Cl | CONFIRMED | graph row PK | Fallback: 1 process, 1 run per GPU, with a warning. Never blocks. |
| M16 | G0 failure scope ALL is too wide. A bf16 or scan-kernel fail should fall back, not stop. A dead card should only lose that card. | Ne Hy Cx Cl | CONFIRMED | plan 20.1#1, #5 | CUDA fail: DEVICE. bf16 fail: fp32 for that arm. Scan fail: loop reference or ARM. |
| M17 | One process per GPU with many runs on CUDA streams: one sticky CUDA error kills every run on the card, and one Python thread launches all kernels. So "ARM" is really "DEVICE". | Cl | CONFIRMED (fact) | build plan phase 3 `gpu_worker.py`; `param/train.sbatch:51-63` already uses MPS for this; plan 20.2 (agy: 2-4 MPS workers) | Add a PROCESS scope: a dead worker's runs resume from checkpoint in a new worker, one retry. Option: 2-4 MPS workers per GPU, each holding the data once. Changes the build plan: USER. |

### 1b. Inputs read before they are checked

| ID | Finding | Raised by | Verdict | Evidence | Fix |
|---|---|---|---|---|---|
| M18 | Raw part files mix train, val and test episodes. Packing on the node puts test episodes on the node. That breaks "test split never on the node". | Cl Cx | CONFIRMED | `dataset.py:71-78` reads every part; build plan phase 5 copies "the 16 collect folders" to param_iuac; graph notes; plan 17 | USER: (a) pack train+val on garuda from `split.json`, copy only those, and D0 on the node only verifies; or (b) pack on the node and re-word the rule to "test episodes are never read", enforced by an open-file audit. Cl's quote "packed data garuda -> param_iuac" from phase 5 is REFUTED: phase 5 copies the raw folders. That makes the clash stronger, not weaker. |
| M19 | The split is computed from the episode ids present, and ids depend on folder order. Drop the test episodes or reorder folders and the code silently makes a new split. | Cl Cx | CONFIRMED | `dataset.py:70,78` (`di * 10**7`), `:103-109`; `train.py:354`; still random in the working tree (`dataset.py:150`) | Task SP before packing writes `split.json`: stable ids, train, val_fit, val_score, held-out driver, gait fold, test ids hashed only. The loader reads it and never calls `split`. Mutation test: drop a folder, the loader must fail. |
| M20 | Test seal: every run builds a test bundle and writes `test_pred.npz`. There is no `--final`. | Cx Ne Hy Cl | CONFIRMED | `train.py:96,106-108,317,332,390`; `train.py` unchanged in the working tree | Build plan 1.5 before submission. P0 checks that no test id is readable. |
| M21 | The poisoned-test seal test needs bit-identical checkpoints, which GPU kernels do not give by default. | Cl Cx | CONFIRMED | cuDNN GRU / conv backward are non-deterministic by default | Run it in C1 on CPU, synthetic, with deterministic algorithms on. |
| M22 | P0 checks things that do not exist yet: the packed manifest (D0 writes it later), label-vs-frame clocks (a data property), evaluator frame parity (needs the organisers' evaluator). | Cl Cx | CONFIRMED | graph P0 -> D0; plan 15.1#1 | P0 checks the raw or staged manifest. D1 checks the packed hashes and the clocks. Frame parity: a CPU task if the evaluator is on the node, else "done before the job" with its result hash checked in P0. |
| M23 | Theory cards, the score spec and the S3-S5 contract must be frozen and hash-checked before runs. | Cx Ne Hy Cl | CONFIRMED | build plan phase 4; plan 0.3, 19.1; `design/stages/02-theory-cards.md` does not exist yet | FRZ before submission; P0 checks the hashes. |
| M24 | Score spec upstream of scoring: comparator by head name, keyed rows, hard fail on missing or duplicate keys; physical sigma floors; reader list; head-mask rule. | Cx Ne Hy Cl | CONFIRMED | `experiments.py:144-162` at `a8fcbe4` (reads `test_pred.npz`, columns by report order) | Mostly fixed in the working tree (`experiments.py:190-263`). Keep its fixtures in C1. |
| M25 | E1 output contract: SC needs val predictions at full 50 Hz, keyed (episode, tick, head), with real events and honest p, and no test file. Today sequence bundles write zero events. | Cl Cx | CONFIRMED | `train.py:296-301` zeros; `train.py:390` test file | E1 pass rule includes the contract. Note: `to_units` now adds `logit_shift` (`guesser.py:234`) while `train.py:233-236` still undoes log w on test p. When `train.py` starts setting the buffer, the old block must go, or p is shifted twice. |
| M26 | L7 reads data no task makes: 60 s episodes, ladders to the edge and beyond, N8 combined cells, grip patches, standstills. The 32k data are 12 s episodes. | Cx Ne Hy Cl | CONFIRMED | `param/train.sbatch:47` `--duration 12`; `train.py:31` `max_len=600`; `collect.py:768-789` has `--duration` but no paired stress recipes | XC (collect on CPU cores from P0) then XV (L2-style checks). L7.4 drops/jitter and L7.7 NaN/spikes can be built from val episodes. Collect on the node or on garuda first: USER. |
| M27 | N4 (driver-cap leak for motor) is missing. Motor must stay out of ranking until N4 passes. | Cx Ne Hy Cl | CONFIRMED | plan 15.3, 20.1#9; build plan 1.7; the driver cap is `u = clip(c, -2, v_max(w))` in every cmd mode (`worlds.py:166-168,316`) | N4 needs XV (paired-cap worlds) and trained checkpoints. It masks motor in GATE4 only. |
| M27b | What N4 runs: evaluate trained arms on fixed-cap worlds (Cx), or train an arm on fixed-cap data (plan wording "motor gain must survive on the fixed-cap arm")? Reviewers differ. | Cx Ne Hy Cl differ | UNCLEAR | plan 15.3 N4 | USER. v2 draws the evaluation form (cheaper; needs E1 checkpoints). |
| M28 | Raw checks L2.1, N1, N2 do not need D0. N1 is a simulator test, not a data test. | Ne Cl Cx | CONFIRMED | plan 15.3 N1 "in sim" | DRAW and N1 run from P0, in parallel with packing. N1 fail masks the wheel heads. |
| M29 | D1 results are only valid if the shared loader and label code passed C1. | Hy Ne | CONFIRMED | D1 runs C1-tested code | D1 needs C1S. |
| M30 | `D0 --> G1` is inconsistent with `GATE1 --> G1`. | Ne Hy Cx | CONFIRMED | graph | Cx form: RES copies verified bytes to each GPU while D1 runs; no real-data run starts before GATE1. Uses the GPUs earlier and trains nothing early. |
| M31 | GPU tasks need data the resident copy lacks: oracle channel (K1), shuffle index (K2), probe channel (K4), held-out slice, full-rate tags. | Cl | CONFIRMED | build plan phase 3 lists only seen frames, active labels, masks, offsets | RES builds these views once; its pass rule lists each size. |

### 1c. Fair comparison

| ID | Finding | Raised by | Verdict | Evidence | Fix |
|---|---|---|---|---|---|
| M32 | Today H1 trains on random stride-4 rows, 1,024 per batch. A-D train on 8 whole episodes at every tick. Both stop early and cut LR on plateau, so update counts differ. The stock H1 has H5 on. | Cx Cl | CONFIRMED | `train.py:31,132,152,168,209`; `experiments.py:29-30,112` | Build plan 2.1 is a hard prerequisite. C1 adds a static N6 count per config. H1 arm = H1_noH5; H5 is an L6 switch. |
| M33 | Validation is used for c_k, the best epoch, the LR pick and the ranking. c_k = sqrt(mean z^2) on val makes val coverage near 68 % by construction. | Cl, Hy Ne for LR | CONFIRMED | `train.py:186-226` | Split val by episode into val_fit (c_k, logit shift, LR pick) and val_score (ranking, coverage). With fixed updates and cosine, keep final weights. Sizes: USER. |
| M34 | Spare-GPU seeds give fast arms more seeds; stopping when the fill stops is optional stopping. | Cx Ne Hy Cl | CONFIRMED | graph E1; plan 0.3, 0.8, 21 | Seeds in complete rounds. GATE4 uses rounds 0..S-1 only. Extras and curve points are report-only unless every arm has them. S (at least 3): USER. |
| M35 | The episode order must not depend on which GPU or slot runs a job. | Hy Cx | CONFIRMED | paired bootstrap needs matched sampling | Sampler and init seeded by (arm, seed) only. |
| M36 | An OOM retry with a smaller micro-batch must keep the logical batch of 8 episodes and the update count. An early-killed run must count as FAILED, not vanish. | Hy Cx Cl Ne | CONFIRMED | plan 20.1#5, #12 | Gradient accumulation; flag the retry in the report row; killed run stays in the denominator. |
| M37 | The LR check per family can be unfair between variants of one family. Hy wants it per arm. The approved plan says per family. | Hy vs Ne, plan | UNCLEAR | build plan 2.1; plan 20.1#2 | USER. Either way it runs on val_fit at equal budget. |
| M38 | "Packing never changes a result" is assumed, not tested. cuDNN picks kernels by free workspace. | Cl | CONFIRMED (untested claim) | plan 21 | PK checks one arm alone vs packed within 1e-3. `cudnn.benchmark` off and deterministic flags in the run key. |
| M39 | bf16 cannot be certified on synthetic tensors: slow fades with T >= 10.3 s round to a = 1.0 only with real learned rates. Ne, Hy put the 256-update bf16 branch in G0; Cx, Cl put it per arm on real data. | Cl Cx vs Ne Hy | UNCLEAR (placement) | plan 20, 20.1#1 | v2: every arm runs fp32 until its real-data branch in S1[arm] passes. fp32 is always safe, so this keeps the fixed rule either way. TF32 off in the reference (Ne). |
| M40 | L6 must use the same seed set and budget as its baseline; new input channels need train-only scalers. | Ne Cx | CONFIRMED | plan 0.7; L1.13 | In `rules.json` and the L6 pass rule. |
| M41 | Latency proxies on shared, busy cores are unfair between arms. | Ne Cl | CONFIRMED | | L8E/L8 timing on reserved cores, same pinning for all. |
| M42 | Head masks for ranking: only heads read by S3-S5, above the K5 ceiling, no D1 HEAD fail, physical sigma floor, motor out until N4, at least 100 episodes per cell. Today slices are skipped below 50 samples, not episodes. | Ne Hy Cl Cx | CONFIRMED | `evaluate.py:54,67`; plan 15.2, 20.1#9 | GATE4 reads `masks.json` and the score spec. |
| M43 | N5 survivor cohort and N7 full-rate event scoring with chatter are missing from SC. | Cx Ne Hy Cl | CONFIRMED | plan 15.3 | Part of SC and SC6. |
| M44 | L3.2 repeatability, L3.4 calibration per cell, L3.5 report fields are missing from S1. | Ne Hy Cx Cl | CONFIRMED | plan 4, 15.2 | Part of S1[arm] (L3.4 cells may lack 100 episodes at smoke size: then "insufficient", not fail). |
| M45 | L7.1 held-out gait, L7.3 edge worlds, L7.4 inference stress, L8.3 determinism are missing. | Ne Hy Cx | CONFIRMED | plan 8, 9 | GAIT task (training), L7 cells, L8. |
| M46 | Ne: E1 needs C2 priors for the early-kill rule. | Ne | REFUTED | the trainer builds its own train-mean prior (`train.py:125-129`) | No C2 -> E1 edge. |

### 1d. Time, resources, resume

| ID | Finding | Raised by | Verdict | Evidence | Fix |
|---|---|---|---|---|---|
| M47 | The GPUs idle while D0 and D1 run on CPUs. | Cx Ne Hy Cl | CONFIRMED | graph path P0 -> D0 -> D1 -> GATE1 | During packing: G0, C1A, PK0, L8E, RES copy. If packing moves to garuda (M18 a), this window nearly disappears. |
| M48 | PK placement. Ne, Hy: synthetic PK before S1, so S1 runs packed. Cl: exclusive GPU after S1, real arms. Cx: incremental from solo and mixed smoke. | all four differ | UNCLEAR | plan 21 "during the smoke stage" | v2: PK0 = first guess on synthetic shapes (dotted, advice only); PK = confirm on real runs under CPU load, with re-packing from telemetry in the E1 tail. |
| M49 | L8 export and latency proxy come last, but they do not need trained weights. | Cx Ne Hy Cl | CONFIRMED | plan 15.1#2 | L8E per arm after C1A. Needs `step()` (build plan 2.4; not in `nets.py` yet). Whether it can quarantine an arm: USER (budget P5 open). |
| M50 | Telemetry is not a node; idle time is not split by cause. | Ne Hy Cl | CONFIRMED | build plan phase 3 telemetry | TEL from P0, every 5 s. R splits idle into "waiting on a gate" and "nothing ready". |
| M51 | Walltime: the template has 6 h and no `--signal`. Gate verdicts and masks are not stored for a resume. A code hash over every file means a report fix skips nothing. | Cl Cx | CONFIRMED | `param/train.sbatch:15`, no signal line | `--signal=B:USR1@900`: checkpoint all, write partial R. Store verdicts and masks with their input keys. Code key = hash of the modules a run imports. |
| M52 | No priority rule; extras could starve GATE4 and later tasks. | Ne Cx Hy | CONFIRMED | graph E1 "fill spare GPU" | Priority: gates and required runs > E1 rounds 0..S-1 > L6, L7, L8 > extras. Stop new extras when the remaining walltime is short. |
| M53 | RAM is not a scheduled resource. Ridge at full rate needs about 83 GB of features. | Cl Cx | CONFIRMED | `dataset.py:248` comment; `param/train.sbatch:73` | Each task declares RAM; admit only if it fits. C2 uses stride 4. |
| M54 | CPU tasks can starve the GPU workers' launch threads. | Cl Cx | CONFIRMED | small nets are launch-bound | Reserve k cores per GPU worker; measure PK with the CPU pool loaded. |
| M55 | Hot paths can leave the GPUs underfed: C's Python loop, the fade convolution, a host sync per batch, one-episode-at-a-time prediction. | Cx Cl | CONFIRMED | `nets.py:150-152`, `nets.py:40`, `guesser.py:364`, `train.py:284-289` | Build plan 2.3 is a hard prerequisite of S1. |
| M56 | The wall-time forecast is a guess. 29,022 x 0.64 / 8 = about 2,322 updates per data pass; 30 runs x 10 passes at 100 updates/s in total = about 1 h 56 min of training only. | Cx | CONFIRMED (arithmetic) | `param/train.sbatch:15` | Forecast only from S1/PK numbers; the scheduler projects finish before admitting extras. |
| M57 | Option: start E1 round 0 at GATE2 at low priority, cancel if GATE3 fails. | Cl | USER | spends GPU time a failed GATE3 wastes | Not drawn in v2. |

---

## 2. Corrected graph v2

Solid arrow = needs PASS (for its own arm or head). Dotted arrow = advice, or "finished in any state".
`[arm]`, `[arm x seed]` and `[ckpt x cell]` tasks run once per key and skip keys masked in `masks.json`.
The PRE block is the staging task the build plan already has (phase 5). It uses no A100 time.

```mermaid
flowchart TD
  subgraph PRE [before submission - no A100 time]
    B0[B0 build verified: Phase 1-3 tests, Codex + agy review, synthetic dry run with kill, resume, planted failure]
    SP[SP split.json: stable ids, train, val_fit, val_score, held-out driver, gait fold, test ids hashed only]
    FRZ[FRZ frozen: theory cards, rules.json, score spec, S3-S5 contract, all hashed]
    STG[STG staging: copy and SHA-256 check, raw folders or packed train+val - USER]
    SP --> STG
  end
  B0 --> P0
  FRZ --> P0
  STG --> P0
  P0[P0 launch: env, 2 GPUs, cores, RAM, code snapshot hash, frozen hashes, no test id readable, walltime trap]
  P0 --> TEL[TEL telemetry every 5 s]
  P0 --> C1S[C1S shared unit + mutation tests, comparator fixtures, synthetic seal test, static N6 counts]
  P0 --> C1A[C1A per arm: causality via loader, reset, NaN backward, param count]
  P0 --> G0[G0 per GPU: kernels, scan equals loop, compile warm-up, synthetic]
  P0 --> DP[DP pack or verify train+val, packed manifest]
  P0 --> DRAW[DRAW raw checks: L2.1, N2 accounting, N3 fingerprints]
  P0 --> N1[N1 per-wheel sim fixtures]
  P0 --> XC[XC collect stress sets and N4 paired-cap worlds on CPU cores]
  XC --> XV[XV validate stress sets: manifest, NaN, labels, counts per cell]
  C1S --> WNULL[WNULL win-rule null calibration, 1000 fixtures]
  C1A --> L8E[L8E per arm: export, determinism, batch-1 step latency on reserved cores]
  C1A --> PK0[PK0 first packing guess on synthetic shapes]
  G0 --> PK0
  DP --> D1[D1 packed checks: L2.2-L2.7, clocks within 1 ms, full-rate tags, coverage]
  C1S --> D1
  DP --> RES[RES per GPU: data copy once plus views: oracle, shuffle index, probe, held-out slice]
  G0 --> RES
  C1S --> GATE1{{GATE1 ALL-scope verdict, writes masks.json}}
  D1 --> GATE1
  DRAW --> GATE1
  N1 -.-> GATE1
  GATE1 --> C2[C2 baselines: priors incl driver x age x alive, kinematic, ridge at stride 4, hand store]
  GATE1 --> S1R[S1R reference arm H1_noH5 smoke: finite, repeatable]
  RES --> S1R
  GATE1 --> S1A[S1A per arm smoke: L3.1-L3.5, LR check on val_fit, fp32 vs bf16 branch, N6, parity except offline_ref]
  RES --> S1A
  C1A --> S1A
  PK0 -.-> S1A
  S1R --> K1[K1 oracle input per head]
  S1R --> K2[K2 shuffled labels]
  S1R --> K3[K3 overfit 50 episodes per arm]
  S1A --> PK[PK confirm on real runs: processes x runs, packed equals alone, CPU pool loaded]
  S1A --> AUD[AUD cross-arm N6 audit]
  AUD --> GATE2{{GATE2 per arm plus minimum arm set}}
  S1A --> GATE2
  S1A --> K4[K4 per arm memory probe, report only]
  S1A --> K5[K5 offline_ref seed 0: per-head ceiling and causal cue]
  K1 --> GATE3{{GATE3 K2 pass, K1 head masks, K3 arm masks, K5 ceiling masks}}
  K2 --> GATE3
  K3 --> GATE3
  K5 --> GATE3
  GATE2 --> E1[E1 per arm x seed, rounds 0 to S-1, slowest first, val predictions keyed at 50 Hz]
  GATE3 --> E1
  PK -.-> E1
  GATE2 --> EX[EX extra seed rounds, data-curve points, extra probes - lowest priority, report only]
  GATE3 --> EX
  E1 --> SC[SC per run, live: val_score cells, N5, N7, calibration, N6 receipt]
  C2 --> SC
  K4 -.-> SC
  EX -.-> SC
  XV --> N4[N4 motor leak check on paired-cap worlds]
  E1 --> N4
  SC --> GATE4{{GATE4 per guess group: complete rounds, win rule, masks, theory check - winner, tie or INCOMPLETE}}
  WNULL --> GATE4
  N4 --> GATE4
  GATE4 --> L6[L6 per switch x seed on arms named by rules.json, matched baseline]
  L6 --> SC6[SC6 score L6 runs with the same rule]
  GATE4 --> L7[L7 per checkpoint x cell: ladders, edge, drops and jitter, 60 s, recovery, bad input, N8, N10]
  XV --> L7
  GATE4 --> GAIT[GAIT held-out gait fits of picked arms]
  GATE4 --> L8[L8 per checkpoint: export parity, determinism, N11 contract, latency proxy]
  SC6 --> L78B[L78B L7 and L8 on L6 variants that beat their base]
  XV --> L78B
  TEL -.-> R
  L8E -.-> R
  GATE1 -.-> R
  GATE2 -.-> R
  GATE3 -.-> R
  GATE4 -.-> R
  L7 -.-> R
  GAIT -.-> R
  L8 -.-> R
  L78B -.-> R
  R[R report: finally node, also on walltime signal, GPU-hours used and idle by cause]
```

### Task table v2

Scopes: ALL = stops all real-data work (R still runs). DEVICE = that GPU only; its runs move to the other card.
PROCESS = that worker's runs restart from checkpoint, one retry. ARM = that arm only. HEAD = masks a head in scoring
and selection. FALLBACK = degrade safely and continue. NONE = report only.

| ID | Resource | Needs | Blocks on failure | Pass rule |
|---|---|---|---|---|
| B0 | laptop / any | - | ALL (no submission) | all old + new tests pass; reviews done; synthetic dry run passes incl. kill-resume and planted failure |
| SP | garuda CPU | - | ALL | `split.json` written; ids stable under folder reorder; no shared episode id or world seed; 1 of 8 drivers held out with all 4 gait families in train (which driver: USER) |
| FRZ | laptop | - | ALL | theory cards, `rules.json`, score spec, contract committed and hashed |
| STG | garuda -> param_iuac | SP | ALL | every staged file matches the garuda SHA-256 |
| P0 | CPU | B0, FRZ, STG | ALL | env versions; 2 GPUs; cores and RAM read; all hashes match; no test id readable; walltime trap set |
| TEL | CPU, background | P0 | NONE | samples every 5 s |
| C1S | CPU | P0 | ALL | L1 shared + mutation tests; comparator fixtures (ln 2 / ln 9 to 1e-6, planted faults fail); seal test gives identical hashes; static N6 within 1 % |
| C1A[arm] | CPU | P0 | ARM | prefix outputs change by at most 1e-6; reset; NaN backward finite; params within 5 % |
| G0[gpu] | GPU | P0 | DEVICE; scan fail -> FALLBACK loop | kernels run; scan equals loop on synthetic |
| DP | CPU | P0 | ALL | packed train+val only; packed manifest written (or verified, option a) |
| DRAW | CPU | P0 | ALL / HEAD | L2.1 VALID; N2 at least 95 % usable per driver x delay-quartile cell or reported apart; N3 no cross-split prefix copies |
| N1 | CPU sim | P0 | HEAD (wheel heads) | per-wheel error at most 0.02 m/s, right wheel id |
| XC | CPU sim | P0 | HEAD for L7 / N4 cells only | episodes per cell as in the recipe |
| XV | CPU | XC | per cell | manifest, NaN scan, labels vs world table, counts per cell |
| WNULL | CPU | C1S | blocks GATE4 only | false winners at most 6.5 % over 1,000 null fixtures |
| L8E[arm] | CPU reserved cores | C1A[arm] | NONE (quarantine only if USER says so) | export runs; exact determinism; latency numbers written |
| PK0 | GPU | G0, C1A | FALLBACK (1 run per GPU) | first mix number |
| D1 | CPU | DP, C1S | ALL / HEAD | L2.2-L2.7; clocks within 1 ms; tags at full rate; push counts 512 + 921 |
| RES[gpu] | GPU | DP, G0[gpu] | DEVICE | hashes of mapped files match; each view listed with its size, inside the per-process budget |
| GATE1 | - | C1S, D1, DRAW, N1 result | - | ALL-scope checks pass; `masks.json` written |
| C2 | CPU | GATE1 | NONE (a missing baseline blocks only metrics that use it) | numbers written; held-out driver uses the age-only prior |
| S1R | GPU | GATE1, RES | ALL | H1_noH5 finite; loss falls; same seed twice within 1e-3 |
| S1A[arm] | GPU | GATE1, RES, C1A[arm] | ARM | L3.1-L3.5; LR by the `rules.json` rule on val_fit; bf16 only if the 256-update branch matches fp32; parity 1e-4 (not offline_ref) |
| PK | GPU, one card exclusive | S1A | FALLBACK (1 process, 1 run per GPU) | mix per arm; packed = alone within 1e-3 |
| AUD | CPU | S1A | ALL if systemic, ARM if one arm | supervised ticks and updates within 1 %; batch 8 episodes; H5 off |
| GATE2[arm] | - | S1A[arm], AUD | - | arm passed; minimum arm set met (size: USER) |
| K1 | GPU | S1R | HEAD; ALL if most heads fail (UNCLEAR M14) | R2 above 0.95 per head |
| K2 | GPU | S1R | ALL | gain over prior within 2 SE of 0 |
| K3[arm] | GPU | S1R (and S1A[arm] for other arms) | ARM | train loss near its floor |
| K4[arm] | GPU | S1A[arm] | NONE (crash or NaN: ARM) | RMSE at most 0.2 at 4 s and 8 s reported; no-pulse mu near 0, sigma near 1 |
| K5 | GPU | S1A[offline_ref] | HEAD (ceiling near 0); ALL if no read head is learnable | ceiling per head written; causal cue result |
| GATE3 | - | K1, K2, K3, K5 | - | K2 pass; masks updated (K5 here only while build plan 1.7 stands, M09) |
| E1[arm x seed] | GPU | GATE2[arm], GATE3 | ARM (killed = FAILED, stays in the count) | fixed updates; checkpoint verified; output contract M25; N6 receipt |
| EX | GPU, lowest priority | GATE2, GATE3 | NONE | only complete rounds may enter a comparison |
| SC[run] | CPU | E1 run, C2 | NONE | per-cell tables; cells under 100 episodes marked insufficient |
| N4 | CPU + GPU inference | XV, E1 checkpoints | HEAD (motor) | motor gain survives the fixed cap (form: UNCLEAR M27b) |
| GATE4[group] | - | SC on rounds 0..S-1, WNULL, N4 | - | winner, tie set or INCOMPLETE per guess group; theory-card check |
| L6[switch x seed] | GPU | GATE4 (or a fixed arm list: USER) | ARM / switch | same seeds and budget as the baseline |
| SC6 | CPU | L6 runs | NONE | same scoring and rule as SC |
| L7[ckpt x cell] | GPU inference + CPU scoring | GATE4, XV | ARM, HEAD sub-flag | thresholds from `rules.json`, or report only |
| GAIT | GPU | GATE4, gait fold in SP | ARM | gain drop within the `rules.json` share, or report only |
| L8[ckpt] | CPU | GATE4 | ARM | export max error 1e-4; exact determinism; N11 contract |
| L78B | GPU + CPU | SC6, XV | ARM | as L7 and L8 |
| R | CPU | finally (all others terminal) | - | report written, also partial on the walltime signal |

---

## 3. Critical path and what sets the wall time

Critical path in v2 (with K5 gating E1, as the approved build plan has it):

P0 -> DP -> D1 -> GATE1 -> S1A[offline_ref] -> K5 (one full-attention run to its ceiling) -> GATE3 ->
E1 rounds 0..S-1 of the slowest arm -> its SC -> GATE4 -> the longest of {L6 on a slow winner -> SC6 -> L78B,
GAIT fits, L7 cells} -> R.

Tasks that set the wall time:
1. **E1, the slowest arm.** C (scan, fp32) and D (about 12x cost per tick) are the suspects. With slowest-first
   packing, E1 time is about max(one slow run, total E1 work / packed throughput of both GPUs).
2. **K5.** One whole-episode attention run must finish before E1 starts. If the user takes option M09 (K5 scores
   only), K5 leaves the critical path and E1 starts right after GATE2.
3. **The tail after GATE4.** L6 on a slow winner, then SC6 and L78B, or the GAIT fits (new training runs).
4. **XC, if slow.** 60 s stress episodes and N8's 8 cells x 100 paired seeds on CPU cores. XC starts at P0, so it only
   matters if it runs past GATE4. N4 also waits on XC.
5. **DP + D1 on the node.** Only with packing option (b). Option (a) moves it before submission.

Wall-time guess (Cx arithmetic, not a measurement): about 2,322 updates per data pass per run; 30 runs x 10 passes at
an assumed 100 updates/s in total = about 2 h of E1 training alone. The template walltime is 6 h. No fit is shown.

---

## 4. Still unknown until the smoke stage measures it

1. Updates per second per arm, solo and packed, after the Phase 2.3 speed fixes.
2. The packing mix (processes x runs per GPU) where runs stop slowing, and whether packed = alone within 1e-3.
3. VRAM and RAM per run and per worker process, with the GPU views added.
4. Which arms pass the real-data bf16 branch; the rest stay fp32.
5. The LR each family picks, and whether the 3-point check lands on an edge value.
6. How long K5 takes to reach its ceiling.
7. Validation prediction time at full 50 Hz per run, and SC time per run with the bootstrap.
8. XC collect rate on the node's free cores for 60 s and stress episodes, after reserving cores for the GPU workers.
9. Whether every scored cell reaches 100 episodes on val_score.
10. The partition's real walltime limit, and the projected finish from items 1-8.
11. Packing time and D1 time on the node, if option (b) is chosen.

## 5. Choices left to the user

M18 packing place (a / b); M19 val_fit / val_score sizes and the held-out driver; M04 minimum arm set; M34 S, the
number of ranking rounds (at least 3); M12 contents of `rules.json` (LR rule, L6 arm rule or fixed list, switch list,
L7 thresholds or report only); M09 K5 gates E1 or the score only; M06b WNULL in GATE1; M14 K1-K3 scopes; M17 MPS
workers; M26 collect stress sets on the node or on garuda; M27b form of N4; M37 LR per family or per arm; M49 whether
latency can quarantine an arm; M57 speculative E1 start.

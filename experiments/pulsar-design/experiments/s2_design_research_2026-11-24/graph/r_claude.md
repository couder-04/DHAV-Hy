# Adversarial review of the S2 job-1 task graph (Claude, 24 Nov 2026)

Inputs read: `design/stages/02-s2-job-graph.md` (graph draft v1), `design/stages/02-s2-test-plan.md` (sections 0-21),
`~/.claude/plans/idempotent-gathering-giraffe.md` (build plan), and read-only: `design/pipeline/{train.py, nets.py,
dataset.py, guesser.py, evaluate.py, experiments.py, param/train.sbatch}`. Line numbers are for the current files
(the build plan's Phase 1-3 fixes are not written yet, so code citations show what the graph must not take for granted).

Severity: **C** = the job gives a wrong or unreadable result, or never ends / never reports. **H** = an unfair
comparison, a wrong failure scope, or a lot of idle GPU time. **M** = a missing task or edge that a later step needs.
**L** = clarity.

Items marked **USER** are choices the user makes. The fix gives the options and does not pick one.

---

## A. Correctness of the graph itself (edges, gates, deadlocks)

### G-01 (C) The report R can never run after any failure
- Evidence: graph table row `R | CPU | all`, plus the header rule "A failed task blocks only its dependents". R depends on
  everything, so one failed task blocks R. Test plan 17 says "a failed gate stops the GPU work ... and the job still
  writes its report".
- Fix: make R a *finally* node. Its rule is "every other task is in a final state (PASS, FAIL, BLOCKED, SKIPPED)", not
  "every other task passed". The scheduler also writes a partial R on SIGTERM / walltime (see G-14). Draw R with
  dotted edges (`-.->`) from every terminal task.

### G-02 (C) Single gates contradict the ARM and HEAD failure scopes
- Evidence: the C1 row says "ALL (shared code) / ARM (arm code)" and the D1 row says "ALL or HEAD", but GATE1's rule is
  "all above". So one arm's failed causality test, or one head's label mismatch, blocks G1 and C2 for everything.
  GATE2 is "≥ 1 arm passed" (too weak, see G-03). GATE3 is "K1-K3 pass" with no arm or head split.
- Fix: a gate gets two outputs: (1) a verdict that only ALL-scope checks decide, and (2) a mask set
  `{quarantined arms, masked heads}` that every downstream task reads from one file, `masks.json`, written only by gates.
  Every task writes its own scope tag. A task for arm X is ready when its gate passed AND X is not quarantined.
  Head masks never stop training, because all heads share one Heads layer (`guesser.py:67-96`, `nets.py:73`). They
  only remove the head from SC ranking and from checkpoint selection.

### G-03 (H) GATE2 "≥ 1 arm passed" lets the screen run with no real comparison
- Evidence: graph table row `GATE2 ... >= 1 arm passed`. If only H1 passes, E1 trains one arm, and GATE4 "winners per
  guess group" has nothing to compare.
- Fix: per-arm readiness (G-02), plus a minimum set for GATE4 that is written before the job: the reference arm
  (H1_noH5) plus at least N candidate arms. N is a **USER** choice. Below that, GATE4 = INCOMPLETE. E1 still runs the
  arms that passed, but no winner is declared.

### G-04 (C) The full-attention offline arm fails S1 by design and then disappears
- Evidence: the S1 pass rule includes "tick+update parity N6, streaming parity on real data". Full attention over the
  whole episode is non-causal and cannot stream (plan L4.6, E1 arm list in 6). With ARM scope, it gets quarantined
  before K5 and E1. Also, no net has `reset()`/`step()` today (grep: none in `nets.py` or `guesser.py`; Phase 2.4 adds
  them), so streaming parity can only be checked after Phase 2.
- Fix: tag the arm `offline_ref`. It is exempt from streaming parity, from L8 export and latency, and from GATE4's
  winner set. It is the K5 ceiling run itself, so E1 must not train it a second time (otherwise it costs GPU time
  twice and is counted twice among the "10 arms"). E1 = 9 causal arms + the K5 result reused as a reference row.

### G-05 (H) Reference-only tasks sit on the critical path to E1
- Evidence: GATE3 "Needs K1-K5, C2", but its pass rule is only "K1-K3 pass". K4 (memory probe) is reference only. K5
  (full-attention ceiling) is the slowest pre-E1 run (whole-episode attention, trained to a ceiling). C2 (ridge on hand
  features, hand store, 1,000-fixture null calibration) can be slow. While these run, most of both GPUs sits idle,
  because K has only about 6 runs.
- Fix: GATE3 needs only K1-K3. K5 → SC (ceilings remove heads from the *score*). K4 → SC and R (theory vs outcome).
  C2 baselines → SC. C2 null calibration → GATE4 (it is the win rule). This is only valid if training never reads the
  ceiling. Today the per-guess checkpoint score averages over all labelled heads (`train.py:190-197`). Build plan 1.7
  says "selection only on heads ... above the L4 ceiling". That would make E1 training depend on K5. To remove the
  edge: (a) make the selection head list a fixed, pre-written list (heads read by S3/S4/S5), and apply the ceiling
  only in SC; or (b) with the fixed budget from Phase 2.1, keep the final weights and do no best-epoch selection at all
  (also fixes F-04). Test plan 15.1#4 ("ceilings gate the screen") must be re-worded to "ceilings gate the screen's
  *score*". The user agreed to the original wording, so the re-wording is a **USER** confirm.

### G-06 (H) K1-K3 wait for the whole smoke stage and packing, though they need neither
- Evidence: the edges `GATE2 --> K1..K5` and `S1 --> PK --> GATE2`. K1-K3 are short pipeline checks on one reference
  arm (plan 5: "cheap, decisive"). They need data on the GPU and a working reference arm. They do not need the LR
  check of every family or the packing numbers.
- Fix: S1 splits into S1a (smoke of the reference arm H1_noH5: finite, reproducible) and S1b (all other arms, LR
  check, bf16 branch, N6, streaming parity). Then K1-K3 need G1 + S1a only, and run at the same time as S1b and PK.
  GATE3 = K1-K3 (ALL scope; see F-08 for the per-head and per-arm parts).

### G-07 (C) A hidden human decision makes the job either wait forever or decide for the user
- Evidence: L6 is "switches on best arms" after GATE4. Section 21 puts L6 in job 1 with "everything not needing a
  human pick". Picking "best arms" IS a pick (memory `decide-after-experiment`: Claude decides nothing; test plan 20.2:
  one allocation can do this only if the selection rule is frozen before submission). The same holds for S1's "LR
  check 3 values/family": someone must choose the LR that E1 uses. L6 "inputs" join only "if the user adds them"
  (plan 7). L7 thresholds are "(open)" (graph table, plan 8/14), so L7 has no pass rule.
- Fix: before submission, P0 checks that a hashed file `rules.json` exists, holding: (1) the LR pick rule per family
  (e.g. lowest val score at equal budget, ties to the middle value), (2) the arm-pick rule for L6 (e.g. the GATE4
  winner per guess group, plus H1_noH5 always), (3) the list of L6 switches, inputs included, (4) the L7 thresholds,
  or the statement "L7 = report only, no pass/fail". Every rule in it is a **USER** choice. If the user does not want
  to freeze (2), then L6 runs on a fixed arm set named before the job (also **USER**) and does not depend on GATE4.
  Either way, no task waits for a person.

### G-08 (M) L6 runs are never scored, and L7/L8 never see L6 results
- Evidence: graph `L6 --> R` directly, and SC is defined only over "E1 runs". The build plan's order is L6 → L7 → L8
  (plan Phase 3, lines 69-71), but the graph runs them side by side. That is fine for E1 winners, but then L6 variants
  reach the report unscored and untested.
- Fix: add SC6 (same SC code, same cells, same paired rule) after L6, and a second, small wave L7b/L8b on any L6 run
  that SC6 marks as beating its base (rule from `rules.json`). Scored the same way, so this stays fair.

### G-09 (C) Packing on the node contradicts the test seal and the build plan
- Evidence: graph `D0 pack data: memmap train+val` on the node's CPUs (build plan Phase 3 `pack_data.py`: "on the
  node's CPUs; test split not copied into the job"). To pack on the node, the raw part files must be on the node, and
  the raw parts hold train, val and test episodes mixed together (`dataset.py:71-78` reads every `part_*.npz`). That
  breaks "Test split never on the node in job 1" (graph notes, plan 17, 20.1#4). Build plan Phase 5 says the opposite:
  "Packed data garuda → param_iuac". Test plan 20.1#10 also put packing, L2 and N1-N4 on garuda.
- Fix (**USER**, two options): (a) pack on garuda (a PBS job, CPU only) from the frozen split file. Only the packed
  train+val files and their manifest go to param_iuac. On the node, D0 becomes `DV`: verify the packed manifest and
  that no test episode id appears. This also removes all packing time from the A100 allocation (G-15). (b) Pack on the
  node, and accept that raw test episodes sit on the node's disk. Then section 17's rule must be re-worded to "test
  episodes are never read", enforced by an open-file audit. Option (a) keeps the rule as written.

### G-10 (C) Removing the test episodes changes the split computed by today's code
- Evidence: `train.py:354` computes `DS.split(data.epi, seed)`. `dataset.py:103-109` shuffles `np.unique` of the episode
  ids that are *present* and cuts them 64/16/20. If the test episodes are removed (G-09), the code silently makes a new
  split: 20 % of the old train+val becomes "test", and train/val no longer match the frozen L0.2 split. Episode ids are
  also position-based (`dataset.py:70,78`: `di * 10**7` by folder order). So a different folder order or folder list
  gives different ids, which N3 ("reversed folder order changes no split") forbids.
- Fix: task SP (first in the graph, before packing) writes `split.json`: a stable id per episode (folder name + local
  index, or world seed), train/val ids, test ids hashed only, and the held-out driver (F-06). The loader reads
  `split.json` and never calls `DS.split`. D1/DV asserts: packed ids = train ∪ val, no test id, folder order changes
  nothing. C1 gets a mutation test: drop one folder → the loader fails hard instead of re-splitting.

### G-11 (H) One process per GPU with many runs on CUDA streams makes one bad run kill the whole card
- Evidence: build plan Phase 3 `gpu_worker.py`: "one process per GPU ... many runs side by side on CUDA streams". A
  sticky CUDA error (illegal address, device-side assert, some OOMs inside cuDNN) poisons the whole CUDA context. Every
  run in that process dies. So the "ARM" scope given to S1, E1 and L6 is really a "DEVICE" scope. One Python thread
  also launches every kernel for every run (GIL). The C arm's per-step Python loop (`nets.py:150-152`, 600 steps × 3
  blocks, forward + backward) and the per-batch host sync (`guesser.py:364`, `float(v.detach())` on every loss part,
  called from `train.py:174`) make packed runs take turns instead of overlapping. `param/train.sbatch:51-63` already
  uses MPS with one process per run for this reason.
- Fix: 2-4 worker processes per GPU under MPS. Each holds the GPU-resident data once (about 7-8 GB, plan 20.1#4), so
  4 processes use about 32 GB of 80. Each process runs a few runs. Add a failure scope `DEVICE/PROCESS`: a crashed
  worker's runs resume from their last checkpoint in a new worker, with one retry (plan 20.1#5). PK measures
  (processes × runs per process), not only runs per GPU. Phase 2.3 (scan for C, remove host syncs) is a hard
  dependency of S1b for packing to help at all.

### G-12 (M) GPU tasks need data the resident copy does not hold
- Evidence: G1 loads "seen frames, active labels, masks, offsets" (build plan Phase 3). K1 needs the true constant as
  an extra input channel. K2 needs labels shuffled across episodes. K4 needs a synthetic pulse channel and its
  label. K5 needs whole episodes. E1/SC need the held-out-driver slice, full-rate event tags (N7), and val predictions
  at full rate. L7 needs stress sets (G-13). If these are not planned, each K task reloads from disk (against plan
  16.3, "no disk or CPU data loader in the training loop"), or builds a second copy (OOM risk next to packed runs).
- Fix: G1 also builds *views* on the GPU from the resident copy: an oracle channel gathered from the label tensor, a
  label permutation index (per-episode shuffle with a fixed seed), and the probe channel generated on the GPU from a
  seed. The pass rule of G1 lists each view with its size, and the total stays inside the per-process budget from G-11.

### G-13 (C) L7 and N4 read data that no task makes or checks
- Evidence: L7 = "ladders, combined cells N8, recovery, 60 s runs, bad input, false reset N10". The 32k data are 12 s
  episodes (`param/train.sbatch:47`, `--duration 12`) from the training world ranges. Ladders to the edge and beyond
  (L7.2/L7.3), N8 grip × delay × drops with 100 paired seeds, 60 s episodes (L7.5), mid-run grip patches (L7.6), long
  standstills (N10), and N4's paired worlds with a fixed driver cap all need NEW MuJoCo episodes. The graph has no
  collect task and no check of these sets before L7 reads them ("a task reading unvalidated inputs"). N4 is absent from
  the graph altogether, although build plan 1.7 keeps motor out of ranking "until N4".
- Fix: add XC (CPU, MuJoCo collect on the node's cores, `collect.py` as in `param/train.sbatch:34-49`). It needs only
  P0 plus a sim-env check. It runs from the start and fills CPU time that is idle today (A100 wait). Then XV (L2-style
  checks on the new sets: manifest, NaN scan, labels vs world table, counts per cell). Edges: XV → L7, XV → N4 → SC
  (motor head unmasked only if N4 passes). L7.4 (frame drops, jitter) and L7.7 (NaN or spike frames) can be made on
  the CPU from val episodes and need no collect. Option (**USER**): collect the stress sets on garuda before the job
  instead.

### G-14 (C) Walltime, resume and gate state are not in the graph
- Evidence: the template has `#SBATCH --time=06:00:00` and no `--signal` (`param/train.sbatch:15`). The graph notes say
  only "resume skips DONE runs by key". The work (≥ 27-30 E1 runs + K + L6 + L7) has unknown hours per run (plan 13:
  "not measured yet"). On a resume, the gates' verdicts and `masks.json` are not stored, so a resumed job either
  re-runs K1-K5 (and may get different verdicts) or has no masks. The DONE key includes "code" (build plan Phase 3).
  So a one-line fix in `report.py` changes every key and nothing is skipped.
- Fix: `#SBATCH --signal=B:USR1@900`. The trap checkpoints every run, writes a partial R and exits cleanly. Gate
  verdicts and `masks.json` are stored with the key of their inputs, and a resume re-uses them when the keys match.
  The code part of the run key = a hash of only the modules a run imports (train/nets/guesser/dataset/targets/sense/
  metrics), not of the report or scheduler code.

---

## B. Inputs read before they are checked

### V-01 (H) P0 checks a manifest that D0 has not written yet
- Evidence: P0 = "manifest hashes", P0 → D0, and "D0 pack data ... manifest". If the manifest is the packed one, P0
  reads a file a later task makes. If it is the raw L0.1 manifest, nothing checks the packed files' hashes before G1
  loads them. The loader digest today hashes only the first 1 MiB of each part (`dataset.py:73`; Phase 1.4 fixes it).
- Fix: with G-09(a), P0 checks the full SHA-256 of the packed files against the packed manifest, and the packed
  manifest against the frozen L0.1 raw manifest and `split.json`. G1 checks the hashes of exactly the files it maps.
  With G-09(b), split it: P0 checks raw, D0 writes the packed manifest, DV checks packed, and G1 needs DV.

### V-02 (M) G0 cannot certify bf16
- Evidence: G0 = "synthetic, fp32/bf16 check" before GATE1. Plan 20.1#1 says bf16 is allowed only where "a 256-update
  paired branch matches fp32", per arm, on real training. Synthetic tensors do not show the real scales, e.g. slow
  fades with T ≥ 10.3 s round to a = 1.0 in bf16 (plan 20, CONFIRMED).
- Fix: G0 checks only that kernels run and that the scan matches the loop on synthetic data. A precision task PR[arm]
  in S1b (256 updates of fp32 vs bf16 on real data) decides bf16 per arm. Every arm runs fp32 until its PR passes.
  Precision is already part of the run key, so E1 configs are written after PR.

### V-03 (M) Some P0 items need things P0 does not have
- Evidence: "clocks" (label age vs frame age within 1 ms, plan 15.1#1) is a property of the data, so it needs the
  packed data. "Test seal" (build plan 1.5: a poisoned test payload must give identical checkpoint hashes) needs two
  training runs. On a GPU, bit-identical hashes need deterministic kernels, which cuDNN GRU and conv backward are not
  by default, so it would fail falsely. Evaluator frame parity (Stage 1 check 1a, moved to L0 in 15.1#1) is not in
  P0 at all and needs the organisers' evaluator.
- Fix: clocks → DV. The seal test → C1, on CPU, synthetic, with a fake "poisoned" file at the test path (no real test
  data needed), `torch.use_deterministic_algorithms(True)`. Frame parity → either a CPU task after P0 if the evaluator
  code is on the node, or mark it "done before the job" with the result's hash checked in P0.

### V-04 (M) N1 is a simulator test, not a data test
- Evidence: D1 holds "N1 label fixtures" (plan 15.3: "in sim: one wheel slipping +0.5 m/s"). That needs MuJoCo, the
  stack and the drivers, not the packed data, and so does not depend on D0. If it fails (swapped FL/FR), the per-wheel
  heads in the data are wrong.
- Fix: N1 is its own CPU task after P0 (sim-env check in P0). On failure it masks the per-wheel heads (HEAD scope) for SC.

### V-05 (H) SC scores from a file that today holds test, not validation, predictions
- Evidence: `train.py:227-232` and `:390` write `test_pred.npz` from the test bundle. `experiments.py:149` compares on
  `test_pred.npz`. The sequence path writes events as zeros (`train.py:301`). Honest p is applied only to the test
  predictions (`train.py:233-236`). The comparator maps truth columns by the report's dict order, not the head's name
  (`experiments.py:158-162` vs `evaluate.py:50-73`: defect 1).
- Fix: E1's output contract (checked in its pass rule, not only "runs finish; checkpoints verified") is: `val_pred` at
  full 50 Hz for every head, keyed (episode, tick, head); events at full rate; honest p from the `logit_shift` buffer
  inside `predict()`; the held-out-driver slice in its own file; no test file anywhere. C1's L1.1 test runs on exactly
  this file format, so SC never reads an unchecked format.

---

## C. Unfair comparisons

### F-01 (C) Opportunistic "fill spare GPU with seeds" gives arms different seed counts and a data-dependent stop
- Evidence: graph E1 "fill spare GPU with seeds/curve runs", plan 21 "as many seeds as the node can fit, at least 3".
  Fast arms fit into gaps, so they get more seeds. More seeds give a tighter SE (more power to win), and also more
  chances to fail "a win must hold on every seed" (plan 0.8). If GATE4 opens whenever the fill stops, the stopping
  point depends on what has finished: optional stopping, against rule 0.3.
- Fix: seeds go in complete rounds. Round r = every non-quarantined arm with seed r. GATE4 uses exactly seeds 0..S-1,
  with S fixed in `rules.json` (≥ 3; **USER**). Extra rounds and curve points are reported in R but not used for
  ranking. Only a complete round enters any comparison. The same rule applies to curve points: a fraction is used only
  if every arm has it.

### F-02 (H) Today's trainer trains H1 and A-D on different things
- Evidence: H1 (feature path) trains on every 4th tick (`dataset.py:203`, stride 4), 1,024 random samples per batch
  (`train.py:31,152`). A-D train on every tick (`train.py:107`, `score_stride=0` for train), 8 whole episodes per
  batch (`train.py:168`). Both use epochs + patience early stopping (`train.py:187-210`) and ReduceLROnPlateau
  (`train.py:132`), so update counts differ by arm and seed. `net_screen` keeps H1 *with* H5 as an arm
  (`experiments.py:114`), but plan 20.1#2 says "H5 off in trunk comparisons".
- Fix: Phase 2.1 is a hard dependency of S1b, not "nice to have". C1 adds a static N6 check (no GPU): for each arm's
  config, count supervised ticks per update and total updates; within 1 %. In E1, the H1 arm is H1_noH5; H1+H5 is an
  L6 switch. S1b's N6 then checks the same counts on real data.

### F-03 (C) c_k is fitted on validation and coverage is scored on the same validation
- Evidence: `train.py:215-226` sets c_k = sqrt(mean z²) on the validation episodes. So the mean z² on validation is 1 by
  construction, and the 1-sigma coverage on validation is pushed toward the 68 % target. SC's coverage (plan 6 "target
  68 %", L3.4 "1-sigma coverage 63-73 %") is then circular. It is not equally circular for all arms: arms whose z has
  heavier tails look different after the same rescale.
- Fix: split validation by episode into `val_fit` (c_k, the logit shift if fitted, any stopping) and `val_score`
  (ranking, coverage, calibration). Both lists go in `split.json` (G-10). The held-out-driver slice is never in
  `val_fit`. Sizes are a **USER** choice (e.g. 25 / 75 % of val).

### F-04 (H) Validation is used three times: best epoch, LR pick, and ranking
- Evidence: best epoch by val score (`train.py:204-206`), the LR check in S1 on val, and E1 ranked on val. Selecting
  on noise inflates scores, and the inflation grows with the number of looks. An arm with a noisier val curve or more
  epochs gains more.
- Fix: with Phase 2.1's fixed update count and cosine schedule, keep the final weights (no best-epoch pick), and run the
  LR check on `val_fit` only. The ranking uses `val_score` once.

### F-05 (H) "Packing never changes a result" is assumed, not tested
- Evidence: plan 21: "Every run keeps the same batch and update count, so packing never changes a result". But cuDNN
  picks kernels by free workspace (with `cudnn.benchmark`), and GPU atomics are not deterministic. So a run packed with
  3 others can differ from the same run alone. L3.2 only checks "same config twice".
- Fix: PK's pass rule adds: one arm, same seed, alone vs packed at the chosen mix, metrics within the L3.2 tolerance
  (1e-3). Record `cudnn.benchmark=False` and the deterministic flags in the run key.

### F-06 (M) The held-out driver slice has no task that makes it, and C2's driver prior cannot see it
- Evidence: graph E1 "held-out-driver slice". Plan 20.1#8: a random 64/16/20 split puts every driver in train, so it
  needs its own split (hold out 1 of 8 drivers, keep all 4 gait families in train). No task writes this. C2's "driver x
  age prior" (N9) has no row for a driver it never saw.
- Fix: SP (G-10) writes the held-out driver. Which driver is a **USER** choice. The same `train` set is used by every
  arm, every K control and every C2 baseline. C2's driver × age prior falls back to the age-only prior on the held-out
  driver, and this is written in `rules.json`.

### F-07 (M) Early kill and retry can bias the screen
- Evidence: plan 20.1#12 ("early kill: NaN, or no gain over prior after 25 % of updates") and 20.1#5 ("one retry";
  OOM → smaller micro-batch) are not in the graph. A smaller micro-batch with gradient accumulation keeps the logical
  batch, but changes the numerics a little.
- Fix: E1/L6 pass rules state the early-kill rule (a killed run counts as FAILED for that arm-seed, not as missing),
  and that a retry with a changed micro-batch is flagged in the report row.

### F-08 (M) The K1-K3 scope "ALL" is too wide for some outcomes
- Evidence: graph table `K1-K5 ... ALL (K1-K3)`. The oracle pass rule is "R² > 0.95 *for that head*" (plan L4.2). An
  overfit failure on one arm (K3) is about that arm's capacity or plumbing.
- Fix: K1 failure for head h → HEAD mask (the pipeline is suspect for that head: loss, head, scaling; plan 12). A K1
  failure on most heads → ALL. K2 gain on shuffled labels → ALL (a leak in split, scalers or cache). K3 runs per arm
  (cheap, 50 episodes) → ARM scope.

---

## D. Resources, idle time, critical path

### R-01 (H) The GPUs sit idle until GATE1
- Evidence: the critical path today is P0 → D0 (read ~15-20 GB of raw parts, SHA-256, write the memmap) → D1 (L2.1-L2.7,
  N1-N3) → GATE1 → G1 → S1 → PK → GATE2 → K → GATE3 → E1. Only G0 (minutes) uses a GPU before GATE1.
- Fix: G-09(a) moves packing and data tests off the node, so the node's path starts with P0 (1-2 min, plan 20.1#10).
  Together with G-05 and G-06, the path becomes P0 → C1 ∥ G0 ∥ DV → GATE1 → G1 → S1a → K1-K3 → GATE3, with S1b/PK
  running alongside → E1.

### R-02 (H) Optional speculative start of E1 at GATE2
- Evidence: between GATE2 and GATE3, the GPU queue holds only K runs (about 6).
- Fix (**USER**, because it spends GPU time that a failed GATE3 would waste): E1 round 0 may start at GATE2 at a lower
  queue priority than K. If GATE3 fails with ALL scope, those runs are cancelled and marked BLOCKED. The cost is
  bounded by the K duration. Without this option, the queue is idle in that window.

### R-03 (M) The scheduler has no RAM resource
- Evidence: graph resources are CPU or GPU only. 180 GB RAM must hold the packed data plus pinned buffers, while C2's
  ridge on hand features could build full-rate f12 (about 83 GB at 32k episodes, `dataset.py:248` comment). D0/DV,
  SC bootstraps and the XC collect workers all run at once. `param/train.sbatch:73-76` already found that RAM, not
  VRAM, limits a node.
- Fix: every task declares a RAM budget. The CPU pool admits a task only if its budget fits in free RAM minus a margin
  (as `MIN_FREE_GB`). C2 uses stride-4 rows (as H1), not full rate.

### R-04 (M) CPU tasks can starve the GPU workers' launch threads
- Evidence: plan 21 runs CPU tasks "on the CPU cores, in parallel ... with GPU work". GPU workers for small nets are
  bound by kernel launches (G-11). If SC bootstraps or XC MuJoCo take every core, the GPU runs slow down and PK's
  numbers stop being true.
- Fix: P0 reads the affinity and reserves k cores per GPU worker process (e.g. 2 per process). The CPU pool gets the
  rest. PK is measured with the CPU pool loaded as it will be in E1, not on an idle node.

### R-05 (M) S1 speed and PK need the GPU alone, and the measured mix goes stale
- Evidence: PK measures "runs per GPU before each slows". If K runs or other S1 runs share the card, the number is
  wrong. During E1 the mix changes as slow arms finish (slowest first), so one packing number does not fit the tail.
- Fix: PK holds an exclusive lock on one GPU while it measures (the other GPU keeps running K). E1 re-packs from
  telemetry (updates/s per run, build plan `telemetry.py`) when a run's speed drops more than X % below its PK value.
  X is in `rules.json`.

### R-06 (M) The latency proxy comes at the end, but it can prune arms early
- Evidence: L8 "latency proxy" after GATE4. Plan 15.1#2 asks for latency early ("before the screen"). Latency of a
  batch-1 `step()` does not depend on trained weights.
- Fix: task LAT after C1 (needs Phase 2.4 `step()`): single-thread batch-1 `step()` timing for every arm at its
  planned width, on reserved cores with no other CPU load, reported next to the theory cards. Real Pi timing stays
  "not in this job" (build plan). Whether LAT can quarantine an arm is a **USER** choice (budget P5 OPEN).

### R-07 (L) The telemetry and GPU-hours accounting is not a node
- Fix: TEL (always on, from P0, no dependents, a failure only logs) samples every 5 s. R reads it for "GPU-hours used vs
  idle", with idle split into "waiting on a gate" and "nothing ready", so the report shows which edge cost time.

---

## E. Missing tasks from the plans

| ID | Missing | Source | Where in the corrected graph |
|---|---|---|---|
| M-01 | Theory cards frozen and hashed before the job | build plan Phase 4; plan 19.1 | P0 checks the hash; SC reads it |
| M-02 | Win rule + selection rules frozen | plan 0.3, 20.2 | `rules.json` hash in P0 (G-07) |
| M-03 | N4 driver-cap leak | plan 15.3; build plan 1.7 | XC → XV → N4 → SC (G-13) |
| M-04 | N5 survivor cohort scoring | plan 15.3 | part of SC |
| M-05 | N7 full-rate event-head scoring + chatter | plan 15.3, 20.1#7 | part of SC; needs V-05 |
| M-06 | L3.4 calibration per cell (≥ 100 episodes per cell) | plan 15.2 | SC on `val_score`. `evaluate.py:54,66` skips a slice by < 50 *samples*, not episodes, so SC needs an episode count |
| M-07 | Evaluator frame parity | plan 15.1#1 | V-03 |
| M-08 | Code snapshot: tasks run from a read-only copy whose hash is in every key | plan 0.5; `train.py:376-383` | P0 |
| M-09 | Scoring of L6 runs | — | SC6 (G-08) |
| M-10 | Early kill and retry rules | plan 20.1#5, #12 | F-07 |
| M-11 | GATE4 also needs the null calibration of the win rule (L1.16) | plan 15.2 | NULL → GATE4 (G-05) |

---

## F. Corrected graph

Legend: solid = needs PASS. Dotted = "finished in any state" (finally). `[arm]` = a task per arm, which runs only for
arms not quarantined in `masks.json`. Gates write verdicts + masks. Options marked USER are drawn in the form that
keeps the current rules (pack off-node; no speculative E1).

```mermaid
flowchart TD
  subgraph PRE["before the job (garuda PBS, CPU) - USER option G-09a"]
    SP["SP freeze split.json: stable ids, train / val_fit / val_score, held-out driver, test ids hashed only"] --> PD["PD pack train+val only + packed manifest SHA-256"]
    PD --> DT["DT data tests L2.1-L2.7, N2, N3 on packed files"]
  end
  DT --> P0["P0 pre-flight: env, 2 GPUs, cores + affinity, code snapshot hash, packed manifest = split.json, no test id, contract + theory cards + rules.json hashes, sim env, walltime trap"]
  P0 --> TEL["TEL telemetry every 5 s (no dependents)"]
  P0 --> C1["C1 unit + mutation + seal test (CPU, deterministic) + static N6 counts"]
  P0 --> G0["G0 GPU kernels + scan = loop (synthetic)"]
  P0 --> DV["DV clocks + re-hash packed files"]
  P0 --> N1["N1 per-wheel sim fixtures"]
  P0 --> XC["XC collect stress sets: ladders, N8, 60 s, patches, standstill, N4 paired caps"]
  XC --> XV["XV validate stress sets"]
  C1 --> LAT["LAT batch-1 step() latency per arm (reserved cores)"]
  C1 & G0 & DV --> GATE1{{"GATE1: ALL-scope verdict + masks.json"}}
  N1 --> MASKS[("masks.json")]
  GATE1 --> G1["G1 per GPU: 2-4 MPS workers, data resident once each, views: oracle, shuffle, probe"]
  GATE1 --> C2["C2 baselines N9 (stride 4, RAM budget)"]
  GATE1 --> NULL["NULL win-rule null calibration L1.16"]
  G1 --> S1a["S1a reference arm H1_noH5 smoke: finite, reproducible"]
  S1a --> K123["K1 oracle (HEAD) / K2 shuffled (ALL) / K3 overfit (per arm)"]
  K123 --> GATE3{{"GATE3: K1-K3 only"}}
  G1 --> S1b["S1b[arm] smoke, LR check on val_fit, PR fp32 vs bf16, N6, streaming parity (offline_ref exempt)"]
  S1b --> PK["PK exclusive GPU: processes x runs, packed = alone check"]
  PK --> GATE2{{"GATE2[arm] + minimum arm set"}}
  S1b --> K4["K4[arm] memory probe"]
  S1b --> K5["K5 offline_ref full-attention ceiling + causal cue"]
  GATE2 & GATE3 --> E1["E1[arm x seed] complete seed rounds 0..S-1, then fill rounds (report only); output: val_pred full rate, keyed"]
  E1 --> SC["SC per run, live: val_score cells, N5, N7, calibration"]
  K5 --> SC
  K4 --> SC
  C2 --> SC
  XV --> N4["N4 driver-cap leak"] --> SC
  SC & NULL --> GATE4{{"GATE4: paired rule on seeds 0..S-1, ceiling + N4 masks, theory vs outcome"}}
  GATE4 --> L6["L6 switches on arms picked by rules.json"]
  GATE4 --> L7["L7 stress scoring of GATE4 arms (thresholds from rules.json or report-only)"]
  XV --> L7
  GATE4 --> L8["L8 export + parity + contract N11"]
  L6 --> SC6["SC6 score L6 runs, same rule"]
  SC6 --> L78b["L7b / L8b on L6 runs that beat their base"]
  XV --> L78b
  TEL -.-> R
  LAT -.-> R
  L7 -.-> R
  L8 -.-> R
  L78b -.-> R
  GATE1 -.-> R
  GATE2 -.-> R
  GATE3 -.-> R
  GATE4 -.-> R
  R["R report (finally node; also written on walltime signal): gates, masks, tests, guess x arm, theory vs outcome, GPU-hours used / idle by cause"]
```

Task-table changes to go with it (only the rows that change):

| ID | Resource | Needs | Blocks on failure | Pass rule |
|---|---|---|---|---|
| SP, PD, DT | garuda CPU | — | ALL | split.json frozen; packed = train ∪ val; L2, N2, N3 |
| P0 | CPU | DT | ALL | as drawn; all hashes match; `rules.json` present |
| DV | CPU | P0 | ALL / HEAD | packed hashes, clocks ≤ 1 ms |
| N1 | CPU (sim) | P0 | HEAD (wheel heads) | plan 15.3 |
| XC, XV | CPU (sim) | P0 | HEAD for L7/N4 only | counts per cell, L2-style checks |
| G1 | GPU | GATE1 | DEVICE (that GPU; runs move to the other) | resident + views, size within budget |
| S1a | GPU | G1 | ALL | finite, reproducible (L3.2) |
| S1b[arm] | GPU | G1 | ARM | parity (except offline_ref), N6 ≤ 1 %, PR, LR pick by rule |
| PK | GPU (exclusive) | S1b | — (fallback: 1 process, 1 run per GPU) | mix number; packed = alone |
| K1-K3 | GPU | S1a | HEAD / ALL / ARM | plan 5 + 15.2 |
| K4, K5 | GPU | S1b | — / HEAD (score only) | curves; ceilings |
| GATE3 | — | K1-K3 | — | K2 pass, K1 on enough heads |
| E1[arm, seed] | GPU | GATE2[arm], GATE3 | ARM (killed = FAILED) | finishes; output contract V-05 |
| SC | CPU | E1 runs, K4, K5, C2, N4 | — | per-cell tables, ≥ 100 episodes per cell |
| GATE4 | — | SC on complete rounds, NULL | — | winners or ties per guess group, or INCOMPLETE |
| L6 / SC6 / L7 / L8 / L7b / L8b | as drawn | as drawn | ARM / HEAD | rules from `rules.json` |
| R | CPU | finally | — | written |

## G. Choices this review leaves to the user

G-09 (where packing happens), G-07 (the contents of `rules.json`: LR rule, L6 arm rule, L6 switch list, L7 thresholds or
report-only), G-03 (minimum arm set), F-01 (S, the number of seeds that rank), F-03 (val_fit / val_score sizes), F-06
(which driver is held out), G-05 (re-wording "ceilings gate the screen" to "... the score"), R-02 (speculative E1),
R-06 (whether latency can quarantine an arm), G-13 (stress sets collected on the node or on garuda).

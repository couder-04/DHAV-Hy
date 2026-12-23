# Stage 2: the test plan (v2 after Codex + agy review, 24 Nov 2026)

Goal set by the user: "test every thing" and deal with all of it in the most robust way possible.
This plan covers S2 from the raw data to the robot. It decides nothing. Every choice marked OPEN is the user's.
Short form on the Pulsar Pipeline page, Stage 2, page R11. Sources: `experiments/s2_design_research_2026-11-24/`
(verify/train.md lists defects 1-32), `experiments/s2_data_quality_32k/`, DISCUSSION_LOG 24 Nov.

## 0. Rules that hold for every layer

1. **Fail first.** Every fix gets a test that fails on today's code and passes after the fix. A test that never failed
   proves nothing.
2. **Gate, then go.** A layer starts only when the layer before it passes. A failed gate stops the line, and its
   failure path (section 12) says where to look.
3. **Written before run.** Metrics, splits, the win rule and the stop rule are written into the config before a run
   starts. They are not changed after looking at results.
4. **Validation decides, test confirms.** Runs are ranked on validation only. The test split is opened once, for the
   frozen final picks (L10).
5. **Every result is traceable.** Each report stores the git commit, the data manifest hash, the split seed, the
   config, the seed and the cache key. A result without them doesn't count.
6. **Two-model review.** Every code change is reviewed by Codex and agy before it runs on a cluster. Claude checks
   their points against the code. Two reviewers that disagree mean "unclear", not "fine".
7. **Same scoring for all.** Every arm is scored on the same ticks (stride 4, same episode list), with the same
   metric code, through the same comparator.
8. **Seeds.** At least 2 training seeds per arm in a screen and 3 for finalists. A win must hold on every seed.
9. **No laptop training or simulation.** Laptop: unit tests on tiny synthetic tensors and numpy analysis of saved
   files only. Data and training jobs run on garuda (PBS) or the A100s.

## 1. L0 · Freeze what we have (see section 15 for the review additions, which change the order)

| ID | Test | Pass |
|---|---|---|
| L0.1 | Data manifest: for each of the 16 folders, list parts, episode count, SHA-256 of every file | written once, stored in repo, checked by every loader run |
| L0.2 | Split file: episode ids and world seeds for train/val/test (seed 0, 64/16/20) saved as a file | train, val and test share no episode id and no world seed |
| L0.3 | Code version: one LOADER_VERSION string; bump on any loader change | cache key = hash(full files + LOADER_VERSION + config) |
| L0.4 | Environment: torch, numpy, mujoco versions written into each report | present in every report.json |

## 2. L1 · Unit tests (laptop, tiny synthetic tensors, no simulation)

One test per confirmed defect in verify/train.md (1-32), plus these core properties:

| ID | Test | How | Pass |
|---|---|---|---|
| L1.1 | Comparator columns (defect 1) | fake run with known Y; compare a run with itself; then swap two heads | self-compare gives Δ = 0 for every head; swapped heads are caught |
| L1.2 | Event slices (defect 2) | synthetic episode with a slip at tick 1; stride 4 | slice "after first slip" starts at tick 4, not later; A-D bundles carry the real events |
| L1.3 | Honest p (defect 5) | head trained to logit(0.1)+log 9 | predict() returns 0.10 ± 0.01 everywhere it is read |
| L1.4 | Cache key (defect 7) | change one byte past 1 MiB of a part; bump LOADER_VERSION | both give a new key |
| L1.5 | Causality, every net | perturb frames from tick 50 on | every output before tick 50 unchanged (|Δ| = 0) |
| L1.6 | Streaming = batch, every net | run step() tick by tick vs the whole episode | max |Δ| < 1e-5 float32 over 600 ticks, incl. after reset() |
| L1.7 | Reset | two episodes back to back through step() | second episode's outputs equal a fresh run |
| L1.8 | NaN safety | NaN rows after a fall, NaN labels | loss and gradients finite; masked rows have zero gradient |
| L1.9 | Fill and mask | start of episode | fill is exactly 0 after scaling (if chosen); mask = 0 on fake rows; seeded on the robot path |
| L1.10 | Bias-corrected averages | constant input | average equals the input from tick 1 |
| L1.11 | Labels: push relabel | world table with push_dv = 0 | push_recent = 0 there; counts 512 + 921 on the 32k table |
| L1.12 | Labels: fall within H | episodes ending by fall, by time limit, by blow-up | 1 / 0 / NaN by the censoring rule; blow-ups give no fall label |
| L1.13 | Scalers | fit on a split | uses train rows before the cut only; finite |
| L1.14 | Loss maths | known μ, σ, y | NLL, BCE, gain over prior match hand values |
| L1.15 | Metrics maths | known predictions | R², AUC, Brier, coverage, calibration slope match sklearn / hand values |
| L1.16 | Win rule | two fake runs with a known difference | paired bootstrap finds it; finds nothing for identical runs (false-win rate ≤ 5 % over 100 fakes) |

Gate L1: all pass, plus the 14 existing tests.

## 3. L2 · Data tests (garuda PBS, numpy only)

| ID | Test | Pass |
|---|---|---|
| L2.1 | validate.py on all 16 folders with the manifest | VALID; counts match L0.1 |
| L2.2 | Labels agree with the world table: payload, grip, motor, delays, … equal worlds.npz per episode | max error 0 (or the known per-tick rule) |
| L2.3 | Per-label ICC; the 4 moving "constants" handled by the chosen rule (OPEN R8) | table written; each head has a rule |
| L2.4 | NaN/Inf scan before the cut | 0 in frames; labels only where defined |
| L2.5 | Event tags at full rate: first slip, first saturation, time to fall, time since start | present for every row |
| L2.6 | Physical sanity per world family: e.g. high payload → higher knee torque; low grip → more slip | each expected sign holds, with a number |
| L2.7 | Coverage report (done 24 Nov) re-run after relabel | no empty bins; push/drop counts as expected |

Gate L2: all pass.

## 4. L3 · Plumbing run (E0, GPU, 2k episodes)

| ID | Test | Pass |
|---|---|---|
| L3.1 | H1_noH5 and B train for a short budget | finite loss, loss falls, memory fits |
| L3.2 | Same config, same seed, twice | same metrics within 1e-3 |
| L3.3 | Streaming parity on the trained models (L1.6 on real data) | max |Δ| < 1e-4 |
| L3.4 | p on validation | calibration slope 0.8–1.2 per yes/no head |
| L3.5 | Report has every L0 field | yes |

## 5. L4 · Can it learn at all? Controls and ceilings (cheap, decisive)

| ID | Test | What it tells | Pass |
|---|---|---|---|
| L4.1 | Overfit 50 episodes | capacity and plumbing | train loss near its floor |
| L4.2 | Oracle input: feed the true constant as an extra channel | the head and loss can express it | R² > 0.95 for that head |
| L4.3 | Shuffled labels across episodes | no leakage | gain over prior ≈ 0 (within 2 SE) |
| L4.4 | Linear/ridge on hand features; hand-made evidence store | the floor any net must beat | numbers written |
| L4.5 | Memory probe: synthetic channel that shows a constant only in one short pulse at a random time; label = that constant | how long each net keeps evidence | retention curve per net vs time since the pulse |
| L4.6 | Full attention over the whole episode, offline (E1 arm) | what is learnable from the 60 numbers at all | per-constant ceiling |

Gate L4: L4.1–L4.3 pass. L4.4–L4.6 give reference numbers.

## 6. L5 · The screen (E1, decided 24 Nov: 10 arms × 2 seeds = 20 runs)

Arms: H1, A, B, C, D, A + evidence store, C with a wider gate, B with spread slow units (0.2–20 s), 5-frame
baseline, full attention offline. 32k data, same split, same scored ticks.

Scores per guess, all on validation, each split by:
- time since start (0–1, 1–3, 3–6, 6–12 s),
- evidence (before / after the first slip or saturation),
- distance to a fall (> 1 s / ≤ 1 s),
- driver.

Measures: gain over prior, R², coverage of |y − μ| < σ (target 68 %), calibration slope, AUC and Brier for yes/no,
and, for constants, the gain 4–8 s after the first event.
Win rule (OPEN R10.2): paired bootstrap over episodes, Δ > 2 SE on both seeds.

## 7. L6 · One switch at a time (E2–E5)

Loss (β-NLL), piled heads (two-part head), episode weight, dropout. Each changes one thing against the best arm so far,
2 seeds each. The input ideas (whole-run average, filtered thinning, zero fill, hip/thigh torques, delay lags) join
here as single switches, if the user adds them.

## 8. L7 · Robustness (S2 alone)

| ID | Test | Pass (OPEN thresholds) |
|---|---|---|
| L7.1 | Held-out driver or gait family (E6) | gain drops by less than a set share |
| L7.2 | Ladders per axis: friction, payload, delay, slope, push, sensor error, from nominal to the edge | no cliff; spread grows where accuracy drops (coverage stays near 68 %) |
| L7.3 | Edge and beyond-range worlds (e.g. friction 0.03, delay 80 ms) | spread grows; no confident wrong guesses |
| L7.4 | Inference stress: 10 % frame drops, delay jitter 40 ms, loop jitter ±30 % at run time | gain drop within a set share |
| L7.5 | Long runs: 60 s episodes | no drift or blow-up of the state; age input stays in range |
| L7.6 | Mid-run world change (patch of new grip) | the guess moves to the new value within a set time |
| L7.7 | Bad input: one frame of NaN or spikes | output stays finite; recovers within a set time |

## 9. L8 · On the robot's terms

| ID | Test | Pass |
|---|---|---|
| L8.1 | Export (TorchScript or ONNX) gives the same outputs | max |Δ| < 1e-4 |
| L8.2 | Latency on a Pi-class CPU, batch 1, with the actor | worst case well under the 20 ms tick (budget OPEN P5) |
| L8.3 | Determinism: same input, same output | exact |
| L8.4 | The evaluator's own frame (check 1a from Stage 1) | our frame equals the evaluator's, number by number |

## 10. L9 · Does S2 help the policy? (with Stage 4)

Policy with the true hidden values / with S2's belief / with no belief, in the same worlds.
S2 is worth keeping only if "with belief" beats "no belief". Measured in falls, leg hits and speed (the rule:
zero falls and zero leg hits first, then speed).

## 11. L10 · Final

Frozen picks, test split opened once, 3 seeds, full report with every L0 field.

## 12. When a gate fails: where to look

| Failure | Look at |
|---|---|
| L4.2 fails (oracle can't be learned) | loss, head, scaling: the pipeline, not the memory |
| L4.3 shows gain on shuffled labels | leakage: split, scalers, cache |
| L4.5: no net keeps evidence | memory design (R2–R4): stores, whole-run average |
| L4.6 ceiling is 0 for a constant | not in the 60 numbers: drop the guess, relabel (M2/M3), or change data |
| E1: constants flat although L4.6 > 0 | memory or training length (sequence length, gradient reach) |
| L7 cliffs | data coverage at that axis: collect more there |
| L8.2 too slow | smaller net or a cheaper family |

## 13. Order and size

L0 → L1 (laptop) → L2 (garuda) → L3 (GPU, 2 runs) → L4 (GPU, about 6 runs) → L5 (20 runs) → L6 (about 10) →
L7 (scoring plus about 4 runs) → L8 → L9 (Stage 4) → L10 (about 6).
About 50 GPU runs in all. Hours per run are not measured yet; L3 measures them.

## 14. OPEN for the user

Thresholds in L7 and L8; the win rule; which input switches join L6; the cluster per layer; P1–P6 from T1.

## 15. Review (24 Nov): Codex (12 KB) and agy neon (30 KB) attacked v1

Raw reports: `experiments/s2_design_research_2026-11-24/out/plan_codex.md`, `plan_agy.md`. Claude checked the critical ones
against the code: train.py builds test bundles and writes test_pred on every run (train.py:390) -> the "test opened
once" rule is not enforced (CONFIRMED); the driver is told u = min(c, v_max(w)), v_max = 8 x min(1, V/kt) (worlds.py,
D22 thread) -> last_action can carry motor strength (CONFIRMED mechanism; size unmeasured). Points both reviewers made
are marked (both).

### 15.1 Order changes (v2 order)

1. **L0 grows** (both): seal the test split physically (test payload absent from training jobs; a run with a
   poisoned test payload must give identical checkpoint hashes); freeze the S2 -> S3/S4/S5 output contract (names,
   units, label mode, honest p) and the clocks (label age vs frame age within 1 ms); evaluator frame parity
   (Stage 1 check 1a) moves here from L8.
2. **Latency early** (both): export each candidate at its planned width and time it on Pi-class hardware with the
   actor before the screen; p99.9 <= 18 ms, zero deadline misses over 180,000 ticks (Codex). Needs hardware: OPEN.
3. **Scoring fix before the screen** (both): the piled-head problem (gain set by the sigma floor) must be fixed or
   neutralised in the selection rule before ranking any arm (R9 choice), else E1 ranks by "always normal".
4. **Ceilings gate the screen** (both): the full-attention offline ceiling and a causal cue test run before E1; a
   constant with ceiling ~0 leaves the screen's score.
5. **All arms smoke-tested in L3** (agy), not only H1_noH5 and B.
6. **Held-out driver inside the screen** (agy), not after it.

### 15.2 Stronger pass rules

| Was | Now |
|---|---|
| L1.1 comparator self-compare | two bundles with interleaved heads and known gains ln 2 and ln 9 (to 1e-6); a missing tick, duplicate key, changed truth, NaN each must fail hard (Codex W1) |
| L1.5 causality at tick 50 | through the production loader and exported predictor: replace suffix, episode id, world table, event flags; prefix outputs change by <= 1e-6; also in train mode and across batch members (both) |
| L1.6 parity abs < 1e-5 | also relative error on small sigma and rare p (logit space), and past 600 ticks (agy WC-6) |
| L1.8 NaN safety | also backward pass through torch.where with NaN in the unused branch (agy WC-3) |
| L1.16 win rule | calibrated on 1,000 null fixtures with 10 exchangeable arms and correlated seeds: <= 6.5 % false winners; world-block bootstrap, simultaneous bounds over all comparisons (both) |
| "every test fails today" | mutation tests: each check must catch an injected fault (future read, skipped reset, dropped row) and pass on clean code (Codex E3) |
| L3.4 p slope 0.8-1.2 | slope and logit intercept within ±0.2, per cell (nominal / off-nominal, before / after evidence); 1-sigma coverage 63-73 %, 95 % interval 90-98 %; cells with < 100 episodes give no pass (both) |
| L4.5 memory probe | ±1 pulse at the same time with identical suffixes; RMSE <= 0.2 at 4 s and 8 s after; no-pulse streams give mu ~ 0, sigma ~ 1 (Codex W4) |
| L7.6 recovery | 100 patches each way, enter |mu - truth| <= 0.10 within 0.5 s and stay 25 ticks; misses count (Codex W5) |
| L9 value of S2 | full stack on 300 paired worlds per course class: true belief / S2 / same-budget prior-only actor; zero falls and leg hits; paired lower bound on distance per second (both) |

### 15.3 New tests

| ID | Test | Why |
|---|---|---|
| N1 | Per-wheel label fixtures in sim: one wheel slipping +0.5 m/s, forward/reverse, yaw 0/90 deg; error <= 0.02 m/s, right wheel id | swapped FL/FR labels pass every population check (Codex F2) |
| N2 | World accounting: every requested world joined to its outcome; per driver x delay-quartile cell >= 95 % usable or reported apart | dropped hard worlds bias the data (Codex C3) |
| N3 | Duplicate fingerprints: identical 50-tick prefixes across splits; reversed folder order changes no split | copies leak across splits (both) |
| N4 | Driver-cap leak: paired worlds with the world-based cap vs a fixed cap; motor gain must survive on the fixed-cap arm | last_action may carry motor (Codex C1) |
| N5 | Survivor cohort: worlds with an event by 3 s and alive to event + 8 s, scored at +1 s and +6 s, one weight per world, against a driver x age x alive prior | late gains can be survivor selection (both) |
| N6 | Same supervised ticks and update counts across arms (within 1 %); H5 off in trunk comparisons | the screen compares unlike training (both) |
| N7 | Full-rate scoring for event heads (stride phases 0-3), output chatter measure | stride 4 can skip every bad tick (both) |
| N8 | Combined stress cells: grip {0.15, 0.6} x obs delay {0, 40 ms} x drops {none, 5 held frames}, 100 paired seeds each | single-axis ladders hide joint failures (both) |
| N9 | Trivial prior, driver x age prior and a kinematic baseline (v = wheel speed x r) | the floor any net must beat (agy MC-5) |
| N10 | False episode reset during a long standstill | episode_started can fire mid-run (agy FM-8) |
| N11 | Contract test: exported outputs read by S3/S4/S5 code; names, units and honest p asserted | interface mismatch (agy FM-3) |
| N12 | Real-robot tracked runs (vx error, coverage) | sim and robot can agree on a wrong estimate (Codex F1); needs hardware, later |
| N13 | For S5 later: stale-result guard and joint risk of several p heads | (Codex F3, F4); noted for Stage 5 |

### 15.4 Not taken, or for the user

- agy W-1: 20 screen runs are wasteful. The user decided the 10 arms (24 Nov). Option: run E1 on 8k episodes first,
  then the top 4 on 32k. OPEN.
- agy W-2: three-model review on every change is too costly. Option: two-model review for changes to data, loss,
  scoring and nets; Claude alone for plumbing. OPEN.
- agy W-3 / Codex E3: skip fail-first tests for retired paths (legacy sequence path, rival_mdn3, fade method A), or
  delete those paths. OPEN.
- agy W-4: train only heads that a later stage reads and that pass the L4 ceiling. OPEN (ties to P1).

### 15.5 v2 order in one line

L0 (freeze, seal test, contract, clocks, frame parity) -> L1 (unit + mutation tests) -> L1b latency on Pi (hardware
OPEN) -> L2 (data + N1-N4) -> fix scoring (R9 choice) -> L3 (all arms smoke, N6) -> L4 (controls, ceilings, probe;
gate) -> L5 screen with the held-out driver and the new statistics -> L6 switches -> L7 robustness + N8 -> L8 export
and contract (N11) -> L9 value of S2 -> L10 final. N12 and N13 wait for the robot and Stage 5.

## 16. Where it runs, and how to fill the machine (24 Nov, user: param_iuac, both GPUs and all 180 GB RAM maxed, shortest time)

### 16.1 Machines
- **garuda (mech_cpu): no usable GPU.** Compute nodes node1-4 are CPU only (128 threads, 126 GB each). The login node's
  NVIDIA T400 (4 GB) is on the login node, where nothing may run. So garuda does the CPU work: L2 data tests, the
  loader fixes and building one packed dataset file, ridge/kinematic baselines (N9), world accounting (N2).
- **param_iuac: 2 x A100 80 GB, 180 GB RAM.** All training layers (L3-L7, L10) run here, through the user's tmux.
  Moving the data garuda -> param_iuac: route is the user's (open since 24 Nov).

### 16.2 Sizes (estimate from counts, measured in L3)
17.4 M ticks (29,022 episodes x 600). Float32: frames 60 ch 4.2 GB (two copies, seen + clean: 8.4 GB),
~80 channels with physics 5.6 GB, 67 labels 4.7 GB. Whole dataset about 15-20 GB: it fits in RAM many times and
fits on EACH GPU at once.

### 16.3 How to fill both GPUs without unfair comparisons
- Load the packed dataset once into RAM (180 GB holds it with room for pinned buffers), then copy it once onto each
  GPU. No disk or CPU data loader in the training loop.
- The nets are small (~0.4 M weights), so one run uses a few GB at most. Filling VRAM with a bigger batch would change
  the training itself (batch size and learning rate interact) and make arms unequal. So VRAM is filled with MORE RUNS,
  not bigger ones: every run keeps the same batch and the same number of updates (N6).
- One process per GPU holds the data once and trains many runs side by side (separate CUDA streams, or several
  models stacked into one forward with torch.func / grouped weights). Mixed precision (bf16) and torch.compile where
  parity tests (L1.6) still pass.
- E1 layout: GPU 0 = the 10 arms with seed 0, GPU 1 = the same 10 arms with seed 1. One job, 20 runs, both cards full,
  paired by construction. If VRAM is still free, add the 3rd seed or the 25 %/50 % data-curve points to fill it.
- Slow arms set the wall clock: C loops 600 steps in Python (needs the parallel scan), D costs ~12x per tick. Option:
  start them first, and put the fast arms in the remaining space.
- RAM: besides the dataset, workers prepare the next block's configs and score finished runs on the CPU cores while
  the GPUs train.
- Each job writes GPU memory and utilisation every minute (nvidia-smi log); a job below ~90 % memory or ~80 %
  utilisation on either card is flagged and repacked (standing rule: underused jobs are cancelled and requeued).

### 16.4 "Some nets win some heads"
Every run is scored per guess, so the result table is guess x arm. Likely outcome: different arms win different
groups (e.g. a short window for speed and contact, a store or slow memory for grip and motor). Options (user's choice,
after E1): (a) one net for all, the best average; (b) one trunk per group (fast / constants / events / effort), each
from its winning arm, run side by side on the robot (latency adds up: check L8.2); (c) one shared fast trunk plus
small per-group memory modules (a store, a slow recurrence) trained together, tested as an L6 switch.

## 17. One job does everything (24 Nov, user: the param_iuac node also has CPUs; all tests in one job, proper outcome, GPUs maxed, least time and waste)

One job on one param_iuac node: 2 x A100 80 GB, 180 GB RAM, all its CPU cores (count read with nproc at start).
An orchestrator script runs everything inside it. The gates become checkpoints inside the job: a failed gate stops
the GPU work that depends on it, so no GPU hour is spent on a broken pipeline, and the job still writes its report.

| Time | CPU cores | GPU 0 | GPU 1 | Gate at the end |
|---|---|---|---|---|
| 0-10 min | L0 checks (manifest, seal, contract), L1 unit + mutation tests, L1.16 null calibration | load data, warm up, compile | same | G1: all CPU tests pass, data hashes match |
| 10-40 min | L2 data tests, N2/N3 accounting and fingerprints, N9 ridge/kinematic baselines | L3 smoke: 5 arms short | L3 smoke: other 5 arms + full-attention | G2: finite, reproducible, parity on real data, tick/budget parity (N6); measures speed per arm |
| 40 min - ~2 h | score smoke runs; prepare E1 configs from measured speeds | L4: oracle, shuffled, memory probe, overfit (packed together) | L4: full-attention ceiling, causal cue test | G3: oracle learns, shuffled gives 0, ceilings written |
| ~2 h - end | score finished runs live (per guess, per cell), build the report | E1: 10 arms, seed 0, packed | E1: 10 arms, seed 1, packed | G4: win table with the corrected rule |

Rules inside the job:
- Data enters RAM once (packed file), then one copy per GPU. Each GPU runs one process that trains many runs side by
  side; batch and update count are the same for every run (fairness); VRAM is filled by adding runs (3rd seed,
  data-curve points), not by bigger batches.
- Slow arms (C, D, full attention) start first; fast arms fill around them.
- Every run saves a checkpoint every few minutes. If the job hits its wall time, the next job resumes and skips
  everything finished (by config hash).
- GPU memory and load are logged every minute. Below ~90 % memory or ~80 % load on a card, the scheduler inside the
  job starts the next queued run there.
- The test split is not on the node at all until L10.
- Output: one folder per job with report.html/json: each gate's result, every test's pass/fail with numbers, the
  guess x arm table, GPU use, and cost (GPU-hours used vs idle).
- Estimates above are guesses; G2 measures real speed and the job re-plans E1 from it.

## 18. Experiments vs proper training (user question, 24 Nov)

- **Job 1 (sections 1-17) = experiments.** Every arm trains fully on the 32k data, but its job is to compare designs
  under identical conditions (same batch, updates, ticks, split). No model from job 1 is the final S2.
- **Job 2 = proper training (L10)**, after the user picks from job 1's table: the chosen design (or per-group
  composite, 16.4), trained to convergence with the final settings (longer schedule, learning-rate decay, 3 seeds,
  possibly the 25 % of train data held for selection folded back in), exported, parity- and latency-checked, then
  scored once on the sealed test split. That checkpoint goes to Stage 4.

## 19. Choosing by maths AND by outcome (user, 24 Nov)

A design is chosen on two legs: what theory says it can do, and what the runs show it did. Neither alone.

### 19.1 Before any run: a theory card per arm (written into the repo, then frozen)

| Field | What it states | Example (B, slow GRU at keep 0.99) |
|---|---|---|
| Memory reach | how much of a tick n back survives: a^n | 0.99^500 = 0.0066 at 10 s |
| Gradient reach | can a late error train an early write? | fades like a^n: weak past ~2 s |
| Write strength | how much one event enters the memory | 1 - z = 0.01 per tick |
| Best-possible form | does it contain the Bayes-optimal statistic for the target? (constant with Gaussian evidence: running sum of weighted readings b/P; fast state: short-window filter) | no explicit sum; must learn to approximate it |
| Cost per tick | multiply-adds, state size, streaming? | ~0.40 M, streaming yes |
| Failure modes | where theory says it breaks | evidence older than ~2 s lost |
| Prediction | per guess group, before vs after evidence, at 1/3/6/12 s | constants: gain falls 4-8 s after the first slip |

### 19.2 After the runs: theory vs outcome

| Theory says | Outcome says | Reading |
|---|---|---|
| can | does | strong: choose on cost and margin |
| can | does not | training, data or scoring problem: look at L4 controls before blaming the design |
| cannot | does not | confirmed: drop for that guess |
| cannot | does | suspicious: check for a leak (L4.3, N4, N5) before believing it |

### 19.3 How the two combine in the choice
- A win must clear the statistical rule (L1.16) AND not contradict its theory card unexplained.
- Inside the noise (|delta| < 2 SE), theory decides: prefer the design whose maths matches the target
  (e.g. an explicit evidence sum for constants), the lower cost per tick, and the one with fewer failure modes.
- The final choice page shows, per guess group: theory card, measured numbers, the agreement row above, cost.
  The user chooses from that page.

## 20. Review of every decision (24 Nov): Codex sol (42 KB) and agy neon (26 KB)

Raw: `experiments/s2_design_research_2026-11-24/out/rev_codex.md`, `rev_agy.md`. Checked by Claude: bf16 rounds
a = exp(-0.02/T) to exactly 1.0 for T >= 10.3 s (torch check: T = 10 -> 0.9961, T = 10.3 / 15 / 20 -> 1.0), so slow
memories freeze under blanket bf16. CONFIRMED.

### 20.1 Proposed changes (both reviewers agree; draft, user can veto)
1. **Precision:** float32 for recurrences, averages, log-sigma, losses and reductions; bf16 only for plain
   matmuls/convolutions, and only if a 256-update paired branch matches fp32. TF32 off in the reference.
2. **Fair training before fair scoring:** same episodes, ticks and update count for every arm; H5 off in trunk
   comparisons; same logical batch (8 whole episodes per update) for all; warm-up + cosine decay for every arm;
   a small equal-budget learning-rate check per family (3 values) so E1 doesn't just reward the MLP's learning rate
   (agy; Codex: same idea via common first rung).
3. **Fix the slow code first:** C as a parallel scan (fp32), the EMA as a scan not an O(T^2) convolution, D with fused
   attention; remove per-batch host syncs (loss parts read as Python floats) and per-episode transfers in scoring.
4. **Data on the GPU = only what training reads:** seen frames, active labels, masks, offsets (~7-8 GB, not 15-20);
   clean frames and analysis data stay in RAM. Test data not on the node at all.
5. **Gates as a dependency graph,** not fixed time slots; three outcomes per failure: stop all / quarantine one arm /
   mask one head. One retry for a transient failure (OOM -> smaller micro-batch; compile failure -> eager fp32).
6. **Checkpoints:** atomic, two generations, checksum, full RNG and sampler state; resume only runs marked DONE with
   all files present; key = config + code + data + split + seed + precision. (Codex every 5 min; agy 15-20 min.)
7. **Statistics:** score validation at full 50 Hz for event heads; world-block bootstrap with simultaneous bounds over
   all comparisons, calibrated on null runs; a 3rd seed for the top arms is planned from the start.
8. **Held-out driver needs its own split:** a random 64/16/20 split puts every driver in train, so "held-out driver
   inside E1" is impossible as written. Hold out 1 of 8 drivers (keeping all 4 gait families in train) as a separate
   validation slice; a held-out gait family for the finalists.
9. **Selection only on heads that a later stage reads and that pass the L4 ceiling;** motor kept out of ranking until
   N4 (driver-cap leak) is measured.
10. **Before the GPU job:** L2 data tests, N1-N4, dataset packing and baselines run on garuda (CPU), so no A100 time
    is spent on CPU work. The GPU job starts with a 1-2 min pre-flight gate.
11. **Delete dead code paths** (legacy sequence, rival_mdn3, fade method A) instead of writing tests for them.
12. **Early-kill only for dead runs:** NaN, or no gain over the prior after 25 % of updates.

### 20.2 For the user to decide (reviewers disagree with a standing rule or with each other)
- **"Max out VRAM" (user rule) vs "max out useful work".** Both reviewers advise against filling memory as a goal:
  packing many tiny runs per GPU can make each slower (shared compute, GIL, L2 cache), so the job finishes later.
  Codex: start with 1 run per GPU, measure 1/2/4 runs per GPU in the smoke stage, keep the smallest mix that cuts the
  projected finish time by >= 5 %, keep >= 8 GiB free. agy: 2-4 worker processes (MPS), <= 75 % VRAM. Judge the job
  by updates per second and finish time, sampled every 5 s, not by % memory. OPEN: keep the 90 % rule, or switch the
  rule to "both GPUs always busy, fastest finish".
- **Seeds per GPU vs one shared queue.** Plan: GPU 0 = seed 0, GPU 1 = seed 1 (paired by construction). agy: one
  shared longest-first queue over both GPUs (less idle tail). Codex keeps pairing. OPEN.
- **How many jobs.** The user wants one job. Codex: one allocation can do screen + final only if the selection rule
  is frozen before submission (then no human pick in between). agy: 3 jobs (screen; switches + robustness + Pi;
  final + test). Since the user chooses after the screen (section 19), the final training is at least a second job.
  OPEN: (a) 2 jobs: [screen + controls + L6 switches + L7 robustness] then [final]; (b) 3 jobs as agy; (c) 1 job with
  a pre-frozen selection rule.
- **Final training data:** fold validation back in, or keep a 5 % hold-out for early stop and calibration (agy). OPEN.

## 21. DECIDED by the user (24 Nov): one node, used fully, scheduled by dependency

Replaces the open items in 20.2 and the time-slot table in 17.

- **One param_iuac node, one job, everything in it:** all tests and all experiments. Both A100s, all CPU cores, all RAM.
- **Dependency scheduling:** the job holds a graph of tasks. A task starts as soon as the tasks it needs have passed.
  Independent tasks run at the same time; dependent ones wait. No fixed time slots.
  - CPU tasks (code tests, mutation tests, data tests, accounting, fingerprints, baselines, null calibration of the
    win rule, scoring, bootstrap, reports) run on the CPU cores, in parallel with each other and with GPU work.
  - GPU tasks (smoke runs, controls, ceilings, memory probe, the 10-arm screen, switches, stress scoring) go into one
    shared queue over both GPUs, slowest first.
- **Full use without slowing runs:** during the smoke stage the job measures how many runs fit on one GPU before each
  run slows down. It packs exactly that many. Any capacity still free is filled with useful work: more seeds of the
  screen arms (better accuracy of the comparison), the data-curve runs (25 %, 50 %), the extra controls, and stress
  scoring. Every run keeps the same batch and update count, so packing never changes a result.
- **Seeds:** the queue runs every arm with as many seeds as the node can fit in the job, at least 3, so each
  comparison has a seed spread.
- **Gates** are dependencies in the graph: a failed test blocks only the tasks that depend on it (one arm, one head,
  or everything for a shared fault); all other tasks keep running.
- **Everything not needing a human pick runs in this job:** tests, controls, screen, switches (L6), robustness (L7),
  export and contract checks (L8). The final training of the chosen design runs as the next job on the same node,
  with the same scheduler.
- Precision, fairness and data-on-GPU rules from 20.1 stay.

## 22. Data staging and human-readable reporting (user, 24 Nov)
- **Staging task (before the job):** route check (garuda -> param_iuac direct, else via the laptop), rsync of the 16
  folders (~10.5 GB, resumable), SHA-256 check against the garuda manifest, then submit. Through the user's tmux.
- **Graphs and metrics:** live status page (graph coloured by task state, GPU memory/load per card, updates/s,
  projected finish); per-run curves (loss, per-head gain, LR, grad norm); results (guess x arm heatmaps per cell,
  gain vs time since start, before/after first event, calibration, memory-probe retention, ceilings, seed spread,
  theory vs outcome); cost (GPU-hours used vs idle, run timeline). All also as CSV/JSON. Build plan phase 3b.

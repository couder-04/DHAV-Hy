Below is a decision-by-decision audit of the entire plan, organized around your 9 focus areas plus remaining layer/rule decisions, followed by the **10 most important changes, ranked**.

---

## 1. Packing VRAM vs Bigger Batches & Concurrency Mechanism (§16.3, §17)

* **Keep batch size and update count fixed across arms instead of scaling batch size to fill VRAM:** **KEEP** — Changing batch size alters gradient noise, effective LR, and convergence differently per architecture, breaking N6 fairness.
* **Fill VRAM to ~90% (and ~80% `nvidia-smi` util) by spawning more runs; cancel/requeue below threshold:** **CHANGE** — VRAM capacity is not compute utilization; packing 0.4M-param models to 72 GB (~15–25 concurrent runs) thrashes the A100’s 40 MB L2 cache and HBM bandwidth, *increasing* wall time and OOM risk, while `nvidia-smi` `utilization.gpu` falsely reads 100% for a 1-SM kernel. **Replacement:** In L3/G2, sweep concurrency $k \in \{1, 2, 3, 4\}$ workers/GPU and lock $k^*$ where marginal aggregate `episodes/sec` drops below `+10%` **and** peak VRAM stays `≤ 75%` (60 GB ceiling, 20 GB headroom for cuDNN/attention workspaces and eval). Monitor aggregate throughput and NVML/DCGM SM efficiency instead of `utilization.gpu`; drop the 90%-VRAM cancel/requeue rule.
* **One process per GPU running heterogeneous arms on separate CUDA streams:** **CHANGE** — One Python process driving many tiny-kernel streams hits the GIL, breaks `torch.compile` CUDA Graphs, complicates RNG isolation, and lets one OOM kill every co-resident run. **Replacement:** Run **`k* = 2–4` separate OS worker processes per GPU under user-space NVIDIA MPS** (`nvidia-cuda-mps-control -d`, falling back to standard multi-process CUDA if MPS is blocked on `param_iuac`), giving fault isolation, GIL-free kernel dispatch, and clean `torch.compile`.
* **`torch.func` / `vmap` stacking of multiple models into one forward:** **CHANGE** — `vmap` cannot stack heterogeneous architectures (A/B/C/D) and breaks or falls back to slow unfused kernels on cuDNN `nn.GRU`. **Replacement:** Use `vmap` / batched `bmm` stacking **only** to co-run `S = 2–3` seeds of the *same* non-cuDNN-blocked arm (H1, A, C, D) if L3 benchmarks show `≥ 1.25×` aggregate throughput gain over `k*` separate MPS processes.
* **MIG partitioning:** **DROP** — Requires admin privileges, statically slices SMs/VRAM, and starves heavy arms (D, full-attention L4.6) that need all 108 SMs.
* **Fill spare VRAM with 3rd seed or 25%/50% data-curve runs:** **CHANGE** — Adding runs while SMs are saturated slows the critical path and wastes GPU-hours, and unplanned data curves don’t answer the E1 design question. **Replacement:** Use only *idle tail capacity* (when the E1 queue has `< k*` runs left) to auto-run a **3rd seed for the top-4 arms** (highest value for ranking confidence); drop speculative 25%/50% data curves from Job 1.

---

## 2. In-Job Gate Design & Failure Handling (§0, §12, §15, §17)

* **Running L0/L1/L1.16 (0–10 min) and L2/N2/N3/N9 (10–40 min) on the 2× A100 node in parallel with GPU compile and L3 smoke:** **CHANGE** — Directly violates Rule 2 ("Gate, then go"): if L2 finds NaN frames, label bugs, or N3 split leakage, L3 has already burned 30 min of 2× A100s on corrupt data, and CPU-only data validation/packing wastes expensive GPU allocation. **Replacement:** Run full L1, L2, N1–N4, N9, and dataset packing on `garuda` CPU nodes *before* submitting Job 1, emitting a signed `data_cert.json`. Inside the A100 job, run a **60–90 s pre-flight gate G1** (verify manifest/packed-file SHA-256, confirm zero test-split files on disk, run fast L1 core + GPU parity/causality unit checks); only *after* G1 passes start `torch.compile` and L3.
* **Single binary "failed gate stops dependent GPU work":** **CHANGE** — Doesn't distinguish a pipeline-fatal bug from one broken architecture or one unlearnable target, risking either wasted hours or aborting 9 healthy arms because 1 arm failed parity. **Replacement:** Implement a **3-tier gate policy**:
  1. **HARD-ABORT** (G1 fail; G2 core NaN/non-determinism/N6 mismatch; G3 L4.1 overfit fail, L4.2 oracle `R² < 0.95`, or L4.3 shuffled-label gain `> 2 SE`): kill GPU workers, dump minimal repro + `report.json`, and **exit the batch job immediately** to release the A100 node.
  2. **ARM-QUARANTINE** (G2 single arm fails L3.3 parity, causality, OOM, or `> 5×` GRU step-time ceiling): log trace, mark arm `FAILED_GATE`, drop *only* that arm from E1, and repack remaining arms.
  3. **HEAD-MASK** (G3 L4.6 offline ceiling NLL gain `≤ 0.005` or `R² < 0.02` on a constant): tag head `UNLEARNABLE_CEILING`, exclude from E1 selection aggregate (still logged), continue job.
* **Running Job 1 inside `tmux` (§16.1):** **CHANGE** — If a hard-abort or early completion happens overnight in an interactive `tmux` session, the A100 node sits idle burning budget until wall-time expires. **Replacement:** Submit via the cluster batch scheduler (or wrap the orchestrator so completion/hard-abort explicitly releases the allocation via `scancel`/`qdel` after writing `report.json`).
* **Strict calibration gate (`slope/intercept ±0.2`, `63–73%` coverage per cell) in L3 smoke (§15.2):** **CHANGE** — An undertrained 2k-episode smoke model won’t meet converged calibration bounds, causing false aborts. **Replacement:** Gate L3.4 on **coarse calibration sanity** (honest-`p` mean within `±50%` of base rate, no collapsed `σ`, finite NLL decreasing) and apply the strict `±0.2` / `63–73%` / `90–98%` bounds at E1/L6/L10.
* **Missing R9 piled-head scoring fix between L2 and L3 in §17:** **CHANGE** — §15.1 #3 mandated fixing it before E1, yet §17 omitted it. **Replacement:** Freeze the R9 scoring rule in L0 config and enforce a G1 assertion that the comparator uses it before L3 begins.

---

## 3. Scheduling, Resume by Config Hash & Checkpointing (§16.3, §17)

* **Slow arms first (LPT scheduling) using G2 measured speeds:** **KEEP** — Longest-processing-time-first minimizes makespan once speeds are measured in L3/G2.
* **Running arm C (LRU) as a 600-step Python loop:** **CHANGE** — Launches ~3,000 tiny kernels/step, running 20–50× slower than cuDNN GRU and dominating total node wall time. **Replacement:** Implement an **associative parallel scan** (log₂(600)=10 stages or chunked scan, chunk size `32–64`, in PyTorch/`torch.compile` or Triton) for C, and **FlashAttention (`F.scaled_dot_product_attention`)** for D, *before* submitting Job 1; auto-quarantine any arm exceeding `5×` GRU step time in G2.
* **Static GPU 0 = seed 0, GPU 1 = seed 1 layout:** **CHANGE** — Breaks load balance if any arm is quarantined, if a 3rd seed is added, or during asymmetric L4 work, and confounds seed with physical GPU. **Replacement:** Use a **single shared dynamic LPT work queue** feeding all `2 × k*` worker slots across both GPUs (putting seed 0 and seed 1 of the slowest arm first automatically balances them on GPU 0 and GPU 1 without stranding tail capacity).
* **Resume by "config hash":** **CHANGE** — Config hash alone silently reuses stale checkpoints after code, loader, precision, or split edits. **Replacement:** Key every run by `SHA256(canonical_config + git_code_hash + LOADER_VERSION + data_manifest_hash + split_hash + seed + precision_mode + torch_version)` and skip only when an atomically written (`os.replace`) `DONE.json` verifies schema + hash.
* **Save a checkpoint every few minutes for every run:** **CHANGE** — Causes I/O storms across concurrent workers and risks corrupt files on crash. **Replacement:** Each checkpoint is only **~5 MB** (`0.4M × 12 B`), so write atomic rolling `latest.pt` + `best_val.pt` every **15–20 min** (or every `25%` of updates) with full resume state (weights, optimizer, scheduler, all RNG states, step counter), plus a **`SIGTERM`/`SIGUSR1` preemption handler** triggered `180 s` before wall-time limit; verify stop/resume equivalence (`|Δ| < 1e-4`) in L3.

---

## 4. Data Resident on GPU (15–20 GB) & RAM Layout (§16.2, §16.3, §17)

* **Keep training dataset resident on GPU (no disk/CPU DataLoader in loop):** **KEEP** — Eliminates PCIe and DataLoader bottlenecks for 0.4M nets on 80 GB A100s.
* **15–20 GB GPU layout (all 29,022 eps, seen + clean frames, 80 physics channels, 67 labels):** **CHANGE** — Leaks the 20% sealed test split onto the node, wastes >50% of VRAM on unused `x_clean` and derivable physics channels, and risks NaN propagation after the fall cut. **Replacement:** Pack **train+val only (80% = 23,218 eps = 13.93M ticks)** as a single memory-mapped contiguous `.npy`/`.safetensors` bundle on disk. Place on GPU only:
  * `x_seen`: `[23218, 600, 60]` float32 = **3.34 GB** (unnormalized raw; apply train-only scaler fused in forward so L1.13 is guaranteed; replace post-cut NaNs with `0.0` + explicit `valid_mask`),
  * `y_targets`: `[23218, 600, 53]` (or 67) float32 = **2.95–3.73 GB** (must stay fp32 for NLL/rare `p`),
  * `valid_mask`, `event_flags`, `lengths`, `world_ids`: `uint8`/`int32` = **< 0.25 GB**.
  * **Total = ~6.5–7.3 GB/GPU** (fits easily per process for `k* = 2–3`, or shared once across workers via CUDA IPC `torch.multiprocessing` if `k* ≥ 4`). Keep `x_clean` / extra diagnostic channels in **CPU RAM only**.
* **Pinned host buffers in 180 GB RAM:** **DROP** — Unused when training data is 100% GPU-resident. **Replacement:** Use the 180 GB RAM for raw/val CPU arrays, N9/L4.4 baselines, and an in-RAM validation prediction cache (`~1.2 GB` per arm for 4,644 val eps × 600 × 53 × 2 in fp32) so async CPU scoring and bootstrapping never touch disk.

---

## 5. `bf16` / `torch.compile` vs Parity Tests (§16.3, L1.6, L3.3, L8.1, §15.2)

* **Blanket `bf16` mixed precision where parity passes:** **CHANGE (CRITICAL BUG)** — `bf16` has only 7 mantissa bits (spacing `0.00390625` below `1.0`). At `dt = 0.02 s`, slow EMA/LRU decays `a = exp(-dt/T)` for **`T ≥ 10.3 s` (`a ≥ 0.99805`) round to exact `1.0` in `bf16`** (zero decay!), and `T = 6.4 s` suffers ~25% time-constant error—silently destroying arms A, B-slow, and C while leaving MLP/5-frame untouched! **Replacement:** Use **selective AMP** (`autocast(bf16)` ONLY on `Linear`/`Conv1d`/SDPA) while **hard-forcing `float32`** for all recurrence states & decays (EMA bank, bias-correction counters, LRU scan, GRU states, evidence stores), output heads (`σ`, rare-`p` logits), losses (NLL/BCE), and master/AdamW states. In L3, benchmark **TF32 (`float32_matmul_precision('high')`, 10 mantissa bits)** vs selective-bf16; keep selective-bf16 only if speedup `≥ 1.25×` **and** `|val_loss(bf16) - val_loss(fp32)| < 1e-3`.
* **Running streaming parity tests (L1.6, L3.3) in training precision:** **CHANGE** — Deployment on Pi-class CPU is `float32`, whereas `bf16` accumulation over 600 ticks fails `1e-4`. **Replacement:** Run all streaming-vs-batch parity and export tests (L1.6, L3.3, L8.1) in **`eval()` mode in `float32`** (`max |Δ| < 1e-5` synthetic, `< 1e-4` trained, plus relative error on small `σ` and logit-space rare `p` past 600 ticks), plus add a unit test **L1.17** asserting `T = 20 s` decays do not round to `1.0` under training precision.
* **Blanket `torch.compile`:** **CHANGE** — Dynamic shapes or val-vs-train batch shape changes trigger minute-long recompiles, and CUDA Graphs conflict across streams. **Replacement:** Pad/fix batch shapes, set persistent `TORCHINDUCTOR_CACHE_DIR` on disk, compile **only** the training forward/backward step (never the exported eval path, checking `|compiled - eager| < 1e-4` in L3), and skip `compile` for any arm taking `> 90 s` to compile without `≥ 1.2×` speedup.
* **L3.2 GPU reproducibility `≤ 1e-3` & L8.3 exact CPU export determinism:** **KEEP** — Avoids the 20–50% `use_deterministic_algorithms` tax on A100 while preserving bit-exact single-thread CPU inference on the Pi.

---

## 6. What CPU Cores Should Do While GPUs Train (§16.3, §17)

* **Live async scoring of finished runs + live report building on CPU cores:** **KEEP** — Hides evaluation/bootstrap latency completely behind GPU training.
* **Running L2 / N2 / N3 / L1.16 on CPU cores inside the A100 job:** **CHANGE** — Belongs on `garuda` prior to GPU allocation (for L1.16, vectorize and cache verified null calibration per commit hash).
* **Uncapped CPU worker threads competing with GPU workers:** **CHANGE** — Unconstrained OpenMP/NumPy threads starve GPU kernel launch. **Replacement:** Set `OMP_NUM_THREADS=1` inside GPU workers, pin `2–4` cores per GPU worker, and run async CPU scoring/reporting on the remaining `nproc - 4*(2*k*) - 2` cores at `nice -n 10`.
* **Under-utilizing CPU cores during L3/L4/E1:** **CHANGE** — Add four high-value async CPU tasks while GPUs train:
  1. Run **N9 / L4.4 baselines** (trivial, driver×age, kinematic `v = ωr`, ridge + hand-made evidence store) without blocking L3;
  2. Run **L3.3 streaming parity + L1.5 causality + ONNX/TorchScript export + single-thread CPU batch-1 latency proxy** immediately after each arm finishes;
  3. Run **incremental world-block bootstrap** and overwrite `report.html/json` atomically after every finished arm;
  4. Handle async checkpoint checksum/cleanup.

---

## 7. Statistics: Bootstrap, Multi-Arm Win Rule & 2-Seed Split (§0, §6, §15.2, §17)

* **World-block bootstrap (§15.2):** **KEEP** — Respects within-episode/world autocorrelation. **Mechanism:** Pre-aggregate one score per world `s[world, arm, seed]` (equal world weight per N5), stratify resamples by driver/gait family, and use **identical resample indices across all arms** (`B = 2,000` replicates; takes `< 0.5 s` vectorized).
* **Contradiction between L5 (`Δ > 2 SE on both seeds`) and §15.2 (`simultaneous bounds, null-calibrated ≤ 6.5%`):** **CHANGE** — `2 SE` ignores multiplicity across 10 arms (45 pairs) and ignores between-seed variance (2 seeds have only 1 df!). **Replacement:**
  * Rank on the **seed-averaged per-world score** $\bar{s}_{w,a} = \frac{1}{S}\sum_r s_{w,a,r}$ across **4 pre-registered group aggregates** (fast states, learnable constants post-event, events, effort) + 1 overall weighted score (keep the 53×10 per-head table as secondary diagnostics so 2,385 tests don't destroy power).
  * Compute **studentized max-T simultaneous bootstrap bounds** $q_{0.95}$ (typically `~2.7–3.1` for 10 arms) calibrated on 1,000 null fixtures that **include realistic training-seed variance $\sigma^2_{\text{seed}}$** to hold FWER `≤ 5%`.
  * Require **both** (i) seed-averaged $\bar{\Delta}_{a,b} > q_{0.95}\widehat{\text{SE}}$ **and** (ii) every individual seed of $a$ beats the mean (or paired seed) of $b$ by `> 0` (no sign flip).
* **2 seeds in E1, 3 for finalists:** **CHANGE** — 2 seeds leave borderline winners unresolved until another job. **Replacement:** Run 2 seeds for all E1 arms, and **automatically queue a 3rd seed for the top-4 arms** (or any arm within the simultaneous CI of #1) inside Job 1 using tail capacity.
* **Stride-4 scoring on validation (Rule 7, L5):** **CHANGE** — Scoring all 4,644 val episodes at **stride 1 (full 50 Hz)** on an A100 takes `< 5 s` per arm; stride 4 risks defect-2 aliasing on events for near-zero savings. **Replacement:** Score all heads at **stride 1 (full 50 Hz)** on the exact same episode list for every arm (satisfies Rule 7 and N7 simultaneously).

---

## 8. GPU-Hour Waste & Unfair Comparison Traps

* **No per-architecture learning-rate tuning (implied fixed LR across MLP/TCN/GRU/LRU/Transformer):** **CHANGE (MAJOR FAIRNESS TRAP)** — Transformers need warmup + lower LR (`~3e-4–1e-3`), MLPs/GRUs peak higher (`~1e-3–3e-3`), and LRU decay params need no weight decay and often `0.1–0.3×` LR; one fixed LR measures "tolerance to H1's LR," not architecture quality. **Replacement:** Run an equal-budget **3-point log-spaced LR check** (`{3e-4, 1e-3, 3e-3}`, `10%` of update budget, `5%` linear warmup, cosine decay, grad-clip `1.0`, weight decay excluded from norms/biases/recurrence decays) per family in L3/G2 and lock each family's best LR into the E1 config *before* E1 starts.
* **Duplicate `full attention offline` in both L4.6 and E1 (20 runs):** **DROP** the duplicate from E1 — Run 2 seeds of L4.6 once in L4 and reuse its checkpoints/scores in the E1 comparison table (saves 2 of the slowest runs on the node).
* **Unmatched parameter counts across arms (`A + store`, `C wider gate`, `B spread slow units`):** **CHANGE** — Enforce **`0.40M ± 5%` (`0.38M–0.42M`)** trainable parameters on all causal arms (except the 5-frame baseline) via a G1 assertion so "wider gate" can't win by parameter inflation.
* **Unresolved R9 piled-head NLL scoring & tick vs episode loss weighting:** **CHANGE** — With 77–98% nominal piles and 38.5% falls (median 4.0 s), unweighted NLL rewards collapsing `σ` on nominal rows and weights non-falling episodes `~3×` heavier than falling ones. **Replacement:** Before Job 1, lock (a) a shared normalized **`σ` floor** (e.g. `1e-3`) across all arms, (b) **equal per-episode (or explicit stratified) weighting**, and (c) **50/50 nominal vs off-nominal post-event NLL gain** for ranking slow constants.
* **Conflict between L0.2 (random 64/16/20 episode split) and §15.1 #6 (held-out driver inside E1):** **CHANGE** — A random episode split puts all 8 drivers in both train and val, making held-out-driver scoring impossible! **Replacement:** Hold out **1 of the 8 drivers** (~12.5% of episodes, keeping all 4 gait families represented in train) as a dedicated held-out-driver validation slice inside E1, and test full held-out *gait family* on the top-3 finalists in L7.1.
* **Unresolved `train.py:390` test-bundle bug & N4 driver-cap motor leak:** **CHANGE (BLOCKERS)** — Fix `train.py:390` (verified by poisoned-test-payload hash equality) and run N4 on `garuda` *before* Job 1; if `last_action` leaks `motor`, mask `motor` out of E1's primary selection aggregate so arms aren't ranked on simulator-driver leakage.
* **No early-kill for truly dead runs (while avoiding Hyperband on slow memory):** **CHANGE** — Don't use aggressive 8k-episode truncation (too few off-nominal post-event episodes for slow constants), but DO abort any individual run whose val loss is NaN or fails to beat the trivial prior by `> 0` after `25%` of updates.
* **Training all 53 heads vs only downstream-read learnable heads (§15.4 W-4):** **CHANGE** — Train on all learnable heads in E1 (preserving potential multi-task transfer; test dropping unread heads as an L6 switch), but **rank E1 strictly on S3/S4/S5-read heads that pass the L4.6 ceiling**.

---

## 9. Experiments vs Proper Training Split (§18, §16.4)

* **Separating experiments (Job 1) from final training + test unlock (Job 2):** **KEEP** the separation principle, **CHANGE** from 2 jobs to **3 jobs** — §18 currently jumps straight from Job 1 (E1 screen) to Job 2 (L10 proper training + opening the sealed test split once), **orphaning L6 (single switches), L7 (robustness + N8), L8 (real Pi latency + N11), and L9 (policy value)**!
  * **Exact replacement:**
    * **Job 1 (Screen):** G1 pre-flight → L3 (smoke, LR-cal, concurrency sweep) → L4 (controls, ceilings, probe) → E1 (9 causal arms × 2 seeds + auto 3rd seed for top-4). Sealed test absent.
    * **Job 2 (Refinement & Stress):** L6 switches (β-NLL, two-part piled head, dropout, episode weight, input features, and **§16.4(c) shared fast trunk + per-group memory**—prefer this over §16.4(b) multiple independent trunks which blow the 18 ms Pi latency budget) → L7 robustness (ladders, N8 combined stress, 60 s drift, L7.6 grip patches, held-out gait) → L8 export + **real Pi-class hardware latency (`p99.9 ≤ 18 ms`)** + N11 contract test. Sealed test **still absent**.
    * **Job 3 (Final Training & Single Test Unlock):** Freeze final architecture + switches → train **3 seeds** to full convergence (`2×` schedule, cosine decay, weight EMA) → export/parity/latency check → **unlock sealed test split ONCE (L10)** → hand frozen checkpoint to Stage 4 (L9).
* **Using constant LR in Job 1 and adding LR decay only in Job 2 (§18 wording):** **CHANGE** — Constant LR unfairly penalizes Transformers and deep TCNs in E1. **Replacement:** Use `5%` warmup + cosine decay to `0.05 × lr_max` in **both** Job 1 and Job 2/3; Job 3 extends total updates (`1.5–2×`) and adds weight EMA.
* **"Possibly folding the 25% of train data held for selection back in" in final training:** **CHANGE** — (Note: 16% val is `20%` of train+val, `+25%` relative to train.) Folding *all* of val into final training eliminates your holdout for early stopping and post-hoc calibration—tempting accidental test-set tuning. **Replacement:** Either (a) keep a **5% calibration/early-stop holdout** (folding 11% of the 16% val into train, still `+17%` more data while keeping calibration 100% test-blind), or (b) fold all 16% ONLY if you lock a fixed step count (`1.25×` Job 2's optimal val-stop step) + cosine decay to `0` + weight EMA with zero test-set tuning.

---

## 10. Remaining Plan Decisions (L0–L10, Rules & Review Additions)

* **L0 additions (§15.1 #1: manifest, physical test seal, frozen contract, clocks ≤ 1 ms, check 1a parity):** **KEEP** — Plus freeze all 5 OPEN spec choices (`R8`, `R9`, `H`, `M1/M2/M3`, `R10.2`) in L0 before Job 1.
* **L1 unit tests + §15.2 upgrades (interleaved comparator, train-mode/cross-batch causality, `torch.where` NaN backward, mutation tests):** **KEEP**.
* **Fail-first tests for retired paths (`legacy sequence`, `rival_mdn3`, `fade A`, §15.4 W-3):** **DROP** — Delete the dead code paths instead.
* **Rule 6 (two-model review on every code change, §15.4 W-2):** **CHANGE** — Require two-model review for data/labels, loss/scoring, nets, and gates; single-reviewer + automated tests for orchestration/plumbing.
* **L1b early Pi latency gate (§15.1 #2, hardware OPEN):** **CHANGE** — Don't stall Job 1 waiting for Pi hardware; gate Job 1 on a **single-thread CPU latency + MACs proxy** (flagging/shrinking any arm projecting `> 10 ms` on Pi), and enforce real Pi hardware `p99.9 ≤ 18 ms` over 180,000 ticks before Job 3 (L10).
* **L4.5 synthetic memory pulse probe:** **KEEP** — Run on all candidate families (`< 2 min` GPU time), but treat as a **diagnostic/flag** rather than a job-abort gate (fast baselines like 5-frame/H1 are expected to fail an 8 s pulse).
* **N1–N8, N10–N13 new tests (§15.3):** **KEEP** — Run N1–N4 before Job 1 (`garuda`), N5–N7 inside Job 1, N8/N10/N11 in Job 2, N12/N13 deferred to robot/Stage 5.

---

## The 10 Most Important Changes, Ranked

1. **Force `float32` on all recurrences, EMA/LRU decays, heads, and losses under selective AMP (never blanket `bf16`).** In `bf16` (7 mantissa bits), `exp(-0.02/T)` rounds to exact `1.0` for `T ≥ 10.3 s`, silently lobotomizing slow-memory arms (A, B-slow, C) and invalidating the entire screen.
2. **Replace "pack to 90% VRAM via single-process CUDA streams" with `k* = 2–4` MPS worker processes sized by L3 throughput sweep (`≤ 75%` VRAM cap).** Packing 0.4M nets to 72 GB thrashes L2/HBM, hits the Python GIL, risks multi-run OOMs, and increases wall time.
3. **Move L2, N1–N4, N9, and dataset packing onto `garuda` before Job 1; replace Job 1's 40-min parallel L0–L2 race with a 60–90 s pre-flight gate G1 + 3-tier failure policy (`HARD-ABORT` with auto node release / `ARM-QUARANTINE` / `HEAD-MASK`).** Fixes the Rule 2 violation, stops A100 waste on CPU work or idle `tmux` sessions, and prevents one bad arm from killing nine good ones.
4. **Add an equal-budget 3-point per-family LR calibration + warmup/cosine schedule + `±5%` parameter parity before E1.** Without per-family LR tuning and warmup/cosine decay, E1 measures which architecture tolerates MLP's LR rather than which architecture is best.
5. **Implement the associative parallel scan for arm C (LRU) and FlashAttention SDPA for arm D *before* Job 1, and drop the duplicate L4.6 full-attention arm from E1.** Eliminates the 20–50× Python-loop bottleneck and saves 2 of the slowest runs on the node.
6. **Shrink GPU-resident data from 15–20 GB to ~6.5–7.3 GB (train+val 80% only—physically zero test data on node, `x_seen` + `y` in fp32, drop `x_clean`/80 derived channels from GPU, pre-zero post-cut NaNs + `valid_mask`).** Enforces physical test sealing, cuts memory footprint in half, and prevents NaN-backward explosions.
7. **Fix the statistical win rule & scoring before Job 1: lock R9 piled-head scoring (shared `σ` floor + nominal/off-nominal stratified post-event NLL), score validation at full 50 Hz (stride 1), use seed-averaged max-T simultaneous bootstrap bounds (null-calibrated with seed variance to FWER `≤ 5%`) + no-sign-flip guard, and auto-run a 3rd seed for the top-4 arms.** Resolves the L5 vs §15.2 contradiction, prevents nominal-pile gaming, and removes stride-4 event aliasing.
8. **Split the lifecycle into 3 jobs instead of 2 (Job 1: E1 screen → Job 2: L6 switches + L7 robustness + L8 real Pi latency, still test-sealed → Job 3: L10 final 3-seed training + single test unlock + L9).** Prevents L6–L9 from being skipped or forcing a premature test-set leak; retain a 5% holdout (or fixed step + cosine-to-0 + EMA) if folding val into Job 3.
9. **Fix the blocking pre-Job-1 leaks & contradictions: patch `train.py:390`, freeze all 5 OPEN choices (`R8`, `R9`, `H`, `M1–M3`, `R10.2`), resolve L0.2 vs §15.1 #6 held-out-driver split, and gate `motor` scoring on N4 driver-cap leak results.** Prevents running an entire 2× A100 screen on an ambiguous or leaky target/split spec.
10. **Replace static GPU0/GPU1 seed split + frequent checkpointing + bare config-hash resume with a shared dynamic LPT queue across both GPUs, full-provenance hash + atomic `DONE.json`, and 15–20 min rolling `latest`/`best` checkpoints + `SIGTERM` wall-limit flush.** Eliminates tail idle time, I/O storms, and stale-resume bugs.

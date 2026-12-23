### Findings

#### F1 — Critical — `s2job/gpu_worker.py:34-47` (`default_loader`), `trainer.py:981-996` (`train_run`)
**Hard crash on every GPU run (`PackedView` vs `PackedSource`/`Prepared` mismatch, missing `trainer.resident`).**
- **Detail**: `default_loader` opens a `PackedView` via `PK.open_packed(...)` and checks `hasattr(tr, "resident")`. `trainer.py` defines no `resident()` function, so `default_loader` returns the raw `PackedView`. `train_run` treats any non-`Prepared` `data_view` as a `Source` and passes it to `run() -> prepare()`, which expects `.fit_set`, `.score_sets`, `.sets`, `.data_id`, `.split_id`, `.stride`, and `.episode(s, e)`.
- **Worked example**: `s2job` submits an arm via `ProcWorker` -> `default_loader` returns `PackedView` -> `train_run` sets `prep = None, src = PackedView` -> `prepare()` line 290 reads `src.fit_set` -> immediate `AttributeError: 'PackedView' object has no attribute 'fit_set'`.
- **Why tests pass while broken**: `gpu_worker` tests inject a stub trainer/loader, while `trainer` tests call `trainer.run(PackedSource(...), ...)` directly; the default `S2_TRAINER="trainer:train_run"` + `S2_LOADER="s2job.gpu_worker:default_loader"` wire-up is never exercised together.
- **Smallest fix**: Add `PackedSource.from_view(view, ...)` (or accept `PackedView` in `train_run` by wrapping it in `PackedSource`) AND implement `trainer.resident(view, device)` with a thread-safe cache keyed by `(features, frame, guesses, modes, max_len)` (see F2).

---

#### F2 — Critical — `trainer.py:282-374` (`prepare`), `trainer.py:943` (`run`)
**Host RAM / GPU VRAM blow-up at 29k episodes × 600 ticks, plus silent wrong-input bug if `Prepared` is shared across arms.**
- **Detail**:
  1. `prepare()` materializes `raw[s]` for *all* sets simultaneously (`x` f32, `fill` bool, `y` f32, plus per-episode `ep` dicts), never frees `raw[s]`, and then allocates both a list `X` of float32 copies (via `np.where` with float64 `ch_m`, temporarily upcasting to float64) and `np.concatenate(X)` before moving to GPU.
  2. Because `trainer.resident` does not exist (F1), every concurrent run on every CUDA stream calls `prepare()` independently, duplicating both host RAM and GPU VRAM.
  3. Conversely, if a shared `Prepared` *is* passed to `run(..., prep=prep)`, line 943 (`prep = prep or prepare(...)`) never checks that `prep` matches `cfg`'s `features`, `frame`, `guesses`, `modes`, `max_len`, or `device` — silently training arms with different feature groups (e.g. `tcn_store` vs `tcn`) on the wrong channels!
- **Worked example**: At 29k episodes × 600 ticks = 17.4M rows and `C = 150` channels (60 frame + features), one `prepare()` holds `raw` (~10.4 GB `x` + 2.6 GB `fill` + 1.0 GB `y` + 0.6 GB meta ≈ 14.6 GB) + `X` list for train (~8.3 GB) + `np.concatenate(X)` (~8.3 GB) ≈ **31–40 GB host RAM** (plus ~8.3 GB GPU VRAM for resident train+val_fit). With 2 GPUs × 4 concurrent runs = 8 runs preparing simultaneously, peak host RAM hits **~250 GB > 180 GB** -> Linux OOM kill (and ~33 GB VRAM/card wasted on duplicate data). Tiny synthetic dry-run tests (~20 episodes) use <50 MB and pass silently.
- **Smallest fix**:
  1. Compute `ch_m`/`ch_s`/`y_m`/`y_s` in a streaming pass over `train` episodes without storing `raw`, then pre-allocate one flat `(N+1, C)` float32 `X` and `(N+1, K)` float32 `Y` per set and fill episode-by-episode (drops peak RAM from ~3.5× to ~1×).
  2. Cache `Prepared` per `(device, input_spec_hash)` in `trainer.resident` (with a `threading.Lock`), and validate `prep`'s config signature inside `run()`.

---

#### F3 — Critical — `trainer.py:633-647, 671, 797` (`_rng_state`, `_set_rng`, `fit`, `_log_step`), `s2job/gpu_worker.py:86, 127`
**Process-global RNG & CUDA stats race across concurrent CUDA streams (breaks fairness, reproducibility, and resume exactness) + multi-GPU resume crash.**
- **Detail**: `gpu_worker` runs concurrent arms as Python threads inside one process sharing a GPU. Every thread mutates process-global state: `torch.manual_seed(tr["seed"])`, `torch.get_rng_state()`, `torch.set_rng_state()`, `torch.cuda.get_rng_state_all()`, `torch.cuda.set_rng_state_all()`, `np.random.set_state()`, `random.setstate()`, and reads process-global `torch.cuda.max_memory_allocated(dev)`. In addition, `set_rng_state_all()` asserts `len(st["cuda"]) == torch.cuda.device_count()`.
- **Worked example**:
  - Arm A and Arm B start concurrently on GPU 0 streams. While Arm A is halfway through `build_model()`, Arm B executes `torch.manual_seed(0)` -> Arm A's remaining layers get re-seeded mid-init, and any dropout draws interleave nondeterministically across threads. If Arm A later resumes and calls `_set_rng()`, it overwrites Arm B's live RNG.
  - If a run checkpoints under `CUDA_VISIBLE_DEVICES=0` (1 device) and resumes under 2 visible GPUs (or vice versa), `torch.cuda.set_rng_state_all()` crashes with `IndexError`/`RuntimeError`.
  - Single-run tests pass because only one thread runs at a time.
- **Smallest fix**: Guard `torch.manual_seed` + `build_model` with a process-wide init lock (or use per-model `torch.Generator` if arms use dropout; if arms have no stochastic ops in forward, lock init and don't call global `set_rng_state` from concurrent stream threads — or isolate runs per process via MPS when `packing > 1`). Replace `get_rng_state_all()` / `set_rng_state_all()` with single-device `torch.cuda.get_rng_state(dev)` / `torch.cuda.set_rng_state(st["cuda"], dev)`.

---

#### F4 — Critical — `param/s2_node.sbatch:15-18, 12, 20`
**Invalid inline `#` comments on `#SBATCH` directives reject job submission; `--ntasks=1` risks 1-core CPU affinity; missing `-e` masks setup failures.**
- **Detail**:
  1. Lines 15, 16, 18 have trailing `# ...` comments on `#SBATCH` lines (`--exclusive # ...`, `--mem=0 # ...`, `--signal=B:TERM@900 # ...`). Slurm's `sbatch` directive parser does **not** treat `#` after `#SBATCH` as a comment; it passes `#` and the comment words to `getopt_long`, causing submission rejection or ignored directives.
  2. `--ntasks=1` + `--exclusive` without `--cpus-per-task` (or checking `SLURM_CPUS_ON_NODE`) can pin the process cgroup affinity to 1 CPU core on `cons_tres` clusters, starving `s2job`'s CPU pool (which sizes itself from `os.sched_getaffinity(0)`).
  3. `set -uo pipefail` omits `-e`, so a failed `cd`, `mkdir`, or broken `$PY` import on line 30 prints an error and continues anyway.
- **Worked example**: Submitting `sbatch param/s2_node.sbatch` fails immediately with `sbatch: error: Invalid directive found in batch script` (or unexpected trailing arguments on `--exclusive` / `--mem=0` / `--signal=B:TERM@900`). Local dry runs never invoke `sbatch`, so tests pass.
- **Smallest fix**: Put all comments on separate lines above `#SBATCH`; fail fast on setup (`"$PY" -c ... || exit 1`, `cd ... || exit 1`); verify CPU affinity in the 1-minute smoke job and pass `--cpus-per-task` (or `srun --cpu-bind=none`) if `sched_getaffinity(0)` returns 1.

---

#### F5 — High — `trainer.py:532, 556, 823` (`accumulate`, `head_eval`, `predict`)
**`_autocast(store.x.device, precision)` silently disables CUDA `bf16` on `val_score` and `val_heldout`.**
- **Detail**: In `prepare()` (line 365), only `train` and `val_fit` are `resident=True` (`store.x.device == cuda:0`). For `val_score` and `val_heldout`, `resident=False`, so `store.x.device` is `cpu` while `store.device` is `cuda:0`. `store.gather()` moves `x` to `store.device` (`cuda:0`), and then `predict()` enters `torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True)`, which has **zero effect** on CUDA tensors.
- **Worked example**: A `bf16` arm trains in `bf16`, fits calibration `c_k` on `val_fit` in `bf16`, and then silently evaluates calibration `before`/`after` and writes `val_score_pred.npz` & `val_heldout_pred.npz` in `fp32`! CPU tests and `val_fit`-only tests never catch it.
- **Smallest fix**: Change `_autocast(store.x.device, precision)` to `_autocast(store.device, precision)` at all three call sites (`accumulate`, `head_eval`, `predict`).

---

#### F6 — High — `trainer.py:709, 713-717, 785-786` (`fit`, `snapshot`, `_log_step`)
**Checkpoint resume forgets `u_log`, inflating logged `loss`, `nll`, `ce`, and `grad_norm` by up to `log_every`× on the first post-resume log step.**
- **Detail**: `snapshot()` saves `acc` (the running sums since the last log step) and `u`, but does **not** save `u_log` (or the count of updates accumulated in `acc`). On resume, line 709 sets `u_log = u`. At the next log step, `_log_step` computes `k = max(u - u_log, 1)` and divides `acc` by `k` — dividing the sum of `u - prev_log_u` updates by only `u - resumed_u`.
- **Worked example**: `log_every = 50`, time-based checkpoint (`ckpt_every_s = 300`) fires at `u = 49` (`acc` holds 49 updates' loss sums). Job is killed and resumed from `u = 49`. `u_log` is set to `49`. After update 50, `acc` holds 50 updates' sums, but `k = 50 - 49 = 1` -> `metrics.jsonl` records `loss`, `nll`, `ce`, and `grad_norm` **50× too large**!
- **Why tests pass while broken**: Any kill-and-resume test using `ckpt_every == log_every` (or killing right after a log step) checkpoints when `acc == 0` and `u == u_log`, hiding the bug completely.
- **Smallest fix**: Store `acc_n` (initialized to 0, incremented on each update, reset to 0 on log) in `acc` / `snapshot()`, divide `v[0..2]` by `max(acc_n, 1)` in `_log_step`, and keep `u - u_log` only for `updates_per_s`.

---

#### F7 — High — `trainer.py:604-625` (`load_checkpoint`), `trainer.py:740, 763-772` (`fit`, `_trim_metrics`), `s2job/gpu_worker.py:183-190, 221-222`
**Hard-kill during first checkpoint or mid-write of `metrics.jsonl` permanently breaks resume.**
- **Detail**:
  1. If a process is killed during its *first* checkpoint after `_atomic_torch(slot0.pt)` and before `_atomic_json(slot0.json)`, `slot0` is added to `rejected` and `found` is empty (`slot1` does not exist yet). `load_checkpoint` raises `RuntimeError("every checkpoint generation is corrupt")`, refusing to restart from `u = 0`.
  2. `fit()` appends to `metrics.jsonl` non-atomically (`open(..., "a")` without fsync), and `Pool.run` / `ProcWorker.close` immediately exits the worker on `stop` without waiting for daemon threads to finish their write. If the last line of `metrics.jsonl` is truncated, `_trim_metrics()` calls `json.loads(ln)` without catching `json.JSONDecodeError`, crashing every resume attempt even when checkpoints are intact.
- **Worked example**: Walltime trap fires 4 min into a run while `slot0.pt` was just written or a log line is half-flushed -> resubmitting the job with the same `OUT` crashes immediately on `load_checkpoint` or `_trim_metrics`. `_kill_at` tests never trigger this because `_kill_at` raises cleanly at the top of the loop.
- **Smallest fix**: In `_trim_metrics`, ignore trailing unparseable JSON lines (`try: json.loads(ln)` / drop invalid lines with a warning). In `load_checkpoint`, if only `slot0` exists with a missing sidecar (first-checkpoint partial write, `slot1` absent), log a warning and return `(None, None, rejected)` to restart cleanly from `u = 0`.

---

#### F8 — High — `trainer.py:959-960` (`run`), `trainer.py:966, 991-994` (`train_run`)
**Contract naming/status discrepancies: `{set}_pred.npz` vs `val_pred.npz`, and `DONE.json` `"DONE"` vs `"done"`.**
- **Detail**:
  1. Contract C and `s2job/gpu_worker.py:5` specify `val_pred.npz`; `run()` writes `val_score_pred.npz` and `val_heldout_pred.npz` (and never `val_pred.npz`). Verify whether `s2job/tasks.py` and `report.py` look for `val_pred.npz` or `val_score_pred.npz`.
  2. `run()` writes `status="DONE"`, then `train_run()` reopens and overwrites `DONE.json` with `status="done"`. A crash between the two (or any run invoked via `train.py`) leaves `"DONE"`, failing case-sensitive `"done"` checks in `s2job`.
- **Worked example**: Run finishes via `train.py` or dies between `run()` line 975 and `train_run()` line 994 -> `DONE.json` has `"status": "DONE"`, while `s2job` checks `status == "done"`.
- **Smallest fix**: Write `status="done"` directly in `run()` (remove the rewrite in `train_run()`), and align the prediction filename contract across `trainer.py` and `s2job`/`report.py` (or keep `{s}_pred.npz` and confirm `tasks.py`/`report.py` read `val_score_pred.npz`).

---

#### F9 — Medium — `trainer.py:874-878` (`calibrate`)
**`+inf` in `z**2` overflows `np.nan_to_num` -> `float32` `+inf` in `model.sc.calib`.**
- **Detail**: `ck = np.maximum(np.nan_to_num(np.asarray(ck, np.float64), nan=1.0), 1e-6)` does not specify `posinf=1.0`. In NumPy, `np.nan_to_num(np.inf)` returns `1.7976931348623157e+308` (max float64), which overflows to `+inf` when cast to `torch.float32` on line 878.
- **Worked example**: One outlier episode on `val_fit` causes `z = 1e160` -> `z**2 = inf` -> `ck = inf` -> `nan_to_num` yields `1.8e308` -> `torch.as_tensor(cal, dtype=torch.float32)` writes `inf` into `model.sc.calib`, turning every calibrated `sigma` in `val_score_pred.npz` and `final.pt` into `inf`.
- **Smallest fix**: Replace line 875 with `ck = np.maximum(np.where(np.isfinite(ck), ck, 1.0), 1e-6)` (or `np.nan_to_num(..., nan=1.0, posinf=1.0, neginf=1.0)`).

---

#### F10 — Medium — `trainer.py:195` (`LegacySource`)
**Calibration leakage on `LegacySource` (`val` used as both `fit_set` and `score_sets`).**
- **Detail**: `PackedSource` is clean (`fit_set="val_fit"`, `score_sets=("val_score", "val_heldout")`, and `test` is never opened). However, `LegacySource` sets `self.fit_set = "val"` and `self.score_sets = ("val", ...)`, so `calibrate()` fits `c_k` on `"val"` and reports post-calibration metrics on `"val"`.
- **Worked example**: Any run using `LegacySource` reports post-calibration `mean_z2 == 1.0000` on `"val"` by construction, overstating calibration quality.
- **Smallest fix**: Split `LegacySource`'s `val` episodes 50/50 into `val_fit` and `val_score` (or warn and skip self-scoring `fit_set` in `calibrate()`).

---

#### F11 — Medium — `trainer.py:883-885, 958` (`calibrate`, `run`)
**3× redundant full-dataset inference on `val_score` and `val_heldout` at the end of every run.**
- **Detail**: `calibrate()` calls `predict(model, st, ..., calib=False)` and then `predict(model, st, ..., calib=True)` on every score set; `run()` then calls `predict(model, st, ...)` a **third** time on the exact same frozen model to write `{s}_pred.npz`.
- **Worked example**: On 29k episodes, `val_score + val_heldout` is ~3,500 episodes × 600 ticks (~2.1M ticks). For `attn_full` (O(T²) causal attention), running 3 full passes instead of 1 triples post-training inference cost per run and holds the GIL during `np.savez_compressed` of ~1.4M Python string `epi_key`s.
- **Smallest fix**: Have `calibrate()` return the `after` predictions (or compute `before` once and derive `after` by scaling `sigma` by `c_k` when `stride == 1`) and pass them directly to `write_pred()` in `run()`.

---

#### F12 — Medium — `trainer.py:484-490` (`lr_at`)
**LR schedule off-by-one: two consecutive updates at peak `lr`, and the final update never reaches `lr_end * lr`.**
- **Detail**: Warm-up hits `1.0 * lr` at `u = W - 1` (`lr * W / W`), then at `u = W` cosine starts at `q = (W - W) / (U - W) = 0.0` (also `1.0 * lr`). On the last update `u = U - 1`, `q = (U - 1 - W) / (U - W) < 1.0`.
- **Worked example**: With `U = 100, warmup = 0.05` (`W = 5`), both `u = 4` and `u = 5` get `1.0 * lr`, and `u = 99` ends at `q = 94/95` (`0.05026 * lr`). With `U = 2, warmup = 0.0` (`W = 1`), `u = 0` gets `lr` and `u = 1` gets `q = 0/1 = 0` -> `lr` (no decay at all).
- **Smallest fix**: For `u >= W`, set `q = (u - W + 1) / max(1, U - W)` so `u = W - 1` is `lr`, `u = W` begins decaying, and `u = U - 1` lands exactly on `lr_end * lr`.

---

#### F13 — Medium — `s2job/gpu_worker.py:141-143, 151-175` (`ProcWorker`)
**Unlocked `self.futs` dict race on worker death + blind `CUDA_VISIBLE_DEVICES` overwrite.**
- **Detail**:
  1. `_route` iterates `for f in self.futs.values():` on worker exit while scheduler threads mutate `self.futs[i] = f` in `_send()` without a lock (`RuntimeError: dictionary changed size during iteration`, and any `_send()` after `_route` exits hangs forever).
  2. `env.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))` ignores any parent `CUDA_VISIBLE_DEVICES` assigned by Slurm (e.g. `"2,3"` on a 4-GPU node), causing CUDA device-unavailable errors or stealing unallocated GPUs.
- **Worked example**: On a 4-GPU node where Slurm grants GPUs `2,3` (`CUDA_VISIBLE_DEVICES=2,3`), `--gpus 0,1` overwrites `CUDA_VISIBLE_DEVICES` to `"0"` and `"1"`, failing CUDA init inside the cgroup.
- **Smallest fix**: Protect `self.futs` and a `_dead` flag with a `threading.Lock` (fail fast in `_send` if `_dead`), and map `gpu` through `os.environ.get("CUDA_VISIBLE_DEVICES")` when present (`parent_devs[int(gpu)]`).

---

#### F14 — Low — `trainer.py:514-518` (`loss_sums`), `trainer.py:367-368` (`prepare`), `param/s2_node.sbatch:27, 37`
**Secondary NaN, zero-length episode, and node-hygiene hazards.**
- **Detail**:
  1. `loss_sums`: `torch.where(ok, ce, 0)` multiplies `0 * grad` on masked positions; if `o["logit"]` is ever `NaN` on a padded row, `0 * NaN = NaN` corrupts the whole batch's gradients. Indexing `o["logit"][ok]` directly avoids this and skips padded compute.
  2. `prepare`: `np.add.reduceat(fg, st.off[:-1])` miscounts (or raises `IndexError` on the last episode) if any episode has `len == 0`.
  3. `s2_node.sbatch`: `OMP_NUM_THREADS=4` / `MKL_NUM_THREADS=4` oversubscribes cores by 4× when `s2job` runs a full-node CPU pool; MPS shutdown (`trap_mps`) is not in an `EXIT` trap, so an early exit or hard kill orphans the MPS daemon.
- **Smallest fix**: Index `o["logit"].float()[ok]` in `loss_sums`; compute `cnt_g`/`cnt_b` per episode (`[int(np.isfinite(y[:, g_i]).sum()) ...]`); default `OMP_NUM_THREADS=1` and attach MPS cleanup to `trap ... EXIT`.

---

### Notes on Things Checked and Found Sound
- **Causality in `trainer.py`**: `hold_last` is causal; post-cut zero-after-norm (`x[(last[-1]+1):] = ch_m`) only touches rows strictly after the last supervised tick; `H1Seq` masks future rows causally.
- **Test-data isolation (`PackedSource`)**: Opens only `SP.SETS` via `PK.open_packed`, never touching `test_sealed/`.
- **Exact micro-batch accumulation & arm fairness (single-stream)**: Logical-batch `Ng`/`Nb` normalization and shared padding to `L = max(lens[mem])` make `micro ∈ {1,2,4,8}` mathematically exact; `Sampler` is deterministic by `(sorted_keys, seed, update)` with SHA-256 receipt; TF32 is disabled on CUDA; no early stopping in E1.

---

### Verdict

**Not ready to submit.** Submitting now will fail immediately at `sbatch` parse time (F4), immediately crash on the first GPU task (F1), and OOM host RAM at 29k episodes under concurrent runs (F2).

**Must fix before submitting:**
1. **F4**: Strip inline `#` comments from `#SBATCH` lines in `param/s2_node.sbatch` (and verify CPU affinity in a 1-min test job).
2. **F1 + F2**: Wire `trainer.resident(view, device)` / `train_run` cleanly to `PackedView`, make `prepare()` single-copy (no `raw` + `X` + `concat` triplication), and validate/key cached `Prepared` objects by `(device, features, frame, guesses, modes, max_len)`.
3. **F3**: Eliminate process-global RNG races across concurrent CUDA streams (and switch `_rng_state`/`_set_rng` to single-device CUDA RNG).
4. **F5**: Fix `_autocast(store.device, precision)` so `bf16` actually applies to `val_score` and `val_heldout`.
5. **F6 + F7**: Persist `acc_n` (or `u_log`) in checkpoints, tolerate truncated trailing lines in `_trim_metrics`, and handle interrupted first checkpoints without bricking `--out`.
6. **F8**: Unify `DONE.json` `"done"` status and verify the `val_pred.npz` vs `val_score_pred.npz` filename expected by `s2job`/`report.py`.

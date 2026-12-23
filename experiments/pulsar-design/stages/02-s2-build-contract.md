# S2 build contract (25 Nov 2026): what each module provides, so agents can code in parallel

Sources: test plan `02-s2-test-plan.md` (0-22), job graph `02-s2-job-graph.md` (v2), build plan phases 1-7,
Phase 1 contract (val_pred.npz keys, event_tags, cache_key, logit_shift, SIGMA_FLOOR, compare by name).
All code in `design/pipeline/`. numpy/torch style as in the existing files. Every module has a test file in
`tests/` with a `run()` returning (name, status, note) and is hooked into `tests/run_tests.py`.

## A. Data: `s2data/`
- `split.py` (task SP): `make_split(dirs, out_json, seed=0)` -> split.json with stable episode keys
  `"<folder_name>/<part>/<local_idx>"` (independent of folder order), world seeds, sets `train`, `val_fit`,
  `val_score` (val split in half by episode), `test` (stored as SHA-256 of keys only), `heldout_driver`,
  `gait_family` map. Rule for the held-out driver: among drivers whose gait family has >= 2 drivers, the one with the
  median fall rate; its episodes leave train and form `val_heldout`. Proportions of the rest 64/16/20 by episode,
  grouped by world seed (a world seed never crosses sets). `load_split(path)`.
- `pack.py` (task DP): `pack(dirs, split_json, out_dir)` -> memmap arrays for train+val only: `seen` (N,60) f32,
  `clean` (N,60) f32, `truth` (N,67) f32, `act` (N,16) f32, `t` f32, `tick` i32, `epi_offsets` (E+1) i64, `epi_key`,
  `world` table, `events` (N,4) from `dataset.event_tags`, `derived` labels (fall_h05, fall_h10, relabelled
  push_recent), `manifest.json` (SHA-256 per array, LOADER_VERSION, split hash). Test episodes go to
  `out_dir/test_sealed/` (separate files; job 1 never opens them). `open_packed(dir, sets)` returns a light view.
- `clean.py` (tasks DRAW, D1): `checks(dirs or packed)` -> dict of L2.1-L2.7, N2 accounting, N3 prefix fingerprints,
  NaN/Inf scan before the cut, labels vs world table, ICC per label, clocks within 1 ms, push counts, physical-sign
  sanity (payload -> knee torque, grip -> slip); `filters`: cut at first bad step (`dataset._bad`), drop blow-up
  episodes from training (keep in accounting), mask non-finite rows; returns `masks.json` entries for heads that
  fail. Reuse `experiments/s2_data_quality_32k/analyse.py` maths where it exists.
- `analysis.py`: distribution summaries, entropy, coverage, per-label autocorrelation time, feature-target mutual
  information, used by the report.

## B. Features: `features.py` (feature engineering, R1-R3)
Channels built from frames, causal, with a batch form (whole episode, numpy and torch) and a streaming form
(`reset()`, `step(frame)`), equal to 1e-6. Each group can be switched on/off by config `features: {...}`:
- `phys_plus`: torques for all 16 joints from the PD law (hip, thigh, calf) + wheel force; roll by atan2.
- `run_mean`: whole-run average (T = inf) of chosen channels.
- `stores`: evidence stores for grip (gated by slip evidence), motor (by saturation), payload (by knee torque vs
  load): P, b, b/P, 1/sqrt(P), count by event not by frame.
- `events`: peak, count, time since last event, for slip and saturation.
- `delay_lags`: EMA of a_(t-k) * d(qdot)_t, k = 0..5, pooled per leg.
- `thin_filter`: 5-box average before taking every 5th frame (H1 path).
- `fill`: `zero_after_norm` (fill rows are exactly 0 after scaling) + mask.
- `age`: log(1 + t) and t (no cap).
Plus `importance.py`: per feature group, ridge and mutual-information gain over the prior per guess on val_fit (CPU),
for the report and for the theory cards.

## C. Training: `trainer.py` (Phase 2.1-2.2), used by every arm
- Same sampler for all arms: logical batch = 8 whole episodes (micro-batches 1/2/4/8 with exact accumulation),
  identical ordered episode lists per (seed), same number of updates per arm (config `updates`), warm-up 5 % +
  cosine to 0.05 x lr; AdamW; grad clip once per update; no early stopping inside E1 (fixed budget), best-of-val_fit
  checkpoint kept only for reporting.
- fp32 for recurrences, averages, log sigma, losses, reductions; optional bf16 autocast for matmul/conv only.
- No per-batch host sync; loss parts summed on device, read once per log interval.
- Checkpoint (atomic, two generations, SHA-256, full RNG + sampler state) every 5 min and at the end; resume key =
  hash(config, code snapshot, data manifest, split, seed, precision).
- Outputs: `val_pred.npz` (Phase 1 keys) on val_score and val_heldout at full 50 Hz, `metrics.jsonl` (per log step:
  loss parts, per-head gain on val_fit subset, lr, grad norm, updates/s, GPU mem), `checkpoint/`, `DONE.json`.
- `train.py` keeps its CLI and calls the trainer.

## D. Networks: `nets.py` (Phase 2.3-2.5)
Every arm: `forward(batch)` over whole episodes AND `reset(B)` + `step(x_t)`; parity to 1e-5. C: associative scan
(fp32, loop kept as `_loop_ref`); EMA bank as a scan; D: `scaled_dot_product_attention`. New arms: `tcn_store`
(A + evidence stores), `lru_wide` (C with gate range doubled), `mtgru_spread` (slow tau log-uniform 0.2-20 s),
`mlp5` (5-frame MLP baseline), `attn_full` (offline whole-episode causal attention reference, no streaming parity).
Registry `ARCHS` with weight counts within 5 % of 0.40 M (except `mlp5`, `attn_full`: listed apart).

## E. The job: `s2job/` + `param/`
- `tasks.py`: graph v2 tasks (IDs as in `02-s2-job-graph.md`), each with `needs`, `resource` (cpu, gpu, sim),
  `scope` (ALL, DEVICE, PROCESS, ARM, HEAD, FALLBACK, NONE), a callable, and a pass rule; `rules.json` loader.
- `scheduler.py`: dependency scheduler; CPU pool sized from affinity; GPU queue shared by both GPUs, slowest-first;
  packing number from PK; complete seed rounds; masks.json; R as a finally node and on SIGTERM / walltime trap.
- `gpu_worker.py`: one process per GPU (or MPS clients), data resident once, runs on CUDA streams with own state.
- `telemetry.py`: nvidia-smi / torch memory every 5 s, updates/s, projected finish -> `telemetry.csv`.
- `report.py` + `plots.py` additions (Phase 3b): live `status.html` (graph coloured by state, GPU timelines),
  per-run curves, guess x arm heatmaps per cell, gain vs time since start, before/after evidence, calibration,
  memory-probe retention, ceilings, seed error bars, theory-vs-outcome table, GPU-hours used vs idle. All numbers
  also CSV/JSON.
- `param/s2_node.sbatch`: 1 node, `--gres=gpu:2`, all CPUs, `--mem` as the user's rule allows on param_iuac
  (check the cluster's allowed form; never `--mem=<size>` where the rule forbids it), walltime trap; runs
  `python -m s2job.run --rules rules.json --data <packed or raw> --out <job dir>`.
- `param/stage_data.sh`: route check, rsync, SHA-256 verify (run through the user's tmux; deletes nothing).
- `rules.json` defaults from graph section 5.
- `design/stages/02-theory-cards.md`: one card per arm (Phase 4).

## F. Done means
`tests/run_tests.py` passes everything; a synthetic dry run of the whole job (tiny data, CPU, a few updates) passes,
including a killed-and-resumed run and a planted failure that blocks only its dependents; Codex + agy reviews
answered; the design-conformance review (code vs these docs, the discussion log and the Pulsar Pipeline pages)
answered.

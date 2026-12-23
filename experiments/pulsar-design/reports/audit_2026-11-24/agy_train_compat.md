### Findings (ranked by severity)

#### 1. CRITICAL — `SequenceGuesser` (H3 GRU / fade C) OOMs on 16k episodes
- **Where**: `dataset.py:205-229` (`sequences`), `train.py:103-127` (`train_nn`), `train.py:179-189` (`_pad`)
- **CERTAIN**:
  1. `sequences()` only sets `valid[fell[0]:] = False` instead of truncating `fr`/`tr` at `fell[0]`, so all 16,000 episodes stay length `max_len=600` (even if they fell at tick 10). With `n_ch=60` (`1,218` feature inputs = `(10 + 8 + 2)*60 + 18`), `n_f12 = 1080`: `st + sv + ste` holds `16,000 * 600 * (1080 + 60 + 103) * 4 B ≈ 47.7 GB` in CPU RAM.
  2. `_pad(st, device)` and `_pad(sv, device)` allocate dense `(N_ep, 600, ...)` tensors and move all of `train` (`10,240` eps → `30.5 GB`) + `val` (`2,560` eps → `7.6 GB`) = **`38.1 GB`** permanently onto `device` before the first batch.
- **Concrete failure scenario**: Any `--config` with `temporal="gru"` or `fade_method="C"` (`temporal="ema"`) on the 16k dataset crashes with CUDA/CPU OOM.
- **Minimal fix**: Truncate at `fell[0]` in `sequences()` and pad per mini-batch on `device` instead of pre-padding the whole split:
```python
# dataset.py:sequences
        fell = np.flatnonzero(_bad(tr))
        if cfg.drop_after_fall and len(fell):
            end = int(fell[0])
            fr, tr = fr[:end], tr[:end]
            if end == 0:
                continue
```
```python
# train.py: replace PT/PV device pre-padding with per-batch padding
            for i in range(0, len(eps), tr["seq_batch"]):
                k = order[i:i + tr["seq_batch"]]
                f12, chs, y, nx, hn, act = _pad([eps[idx] for idx in k], device)
```

---

#### 2. CRITICAL — `load()` 3× memory spike + `features()` / `train_nn()` RAM & VRAM pressure at 16k episodes
- **Where**: `dataset.py:72-86` (`load`), `dataset.py:173-199` (`features`), `train.py:99-100` (`train_nn`), `train.py:218-247` (`main`)
- **CERTAIN**:
  1. At 16k × 12s (`9.6M` raw steps), `load()` holds `parts` lists + unsorted `cat` + sorted `cat` simultaneously (~3× raw size: `~24 GB` if `float32`, `~48 GB` if `float64`), and unconditionally loads `clean` even when `cfg.seen == "seen"`.
  2. In `features()`, `Xc = np.concatenate(X)` creates a full intermediate array before `Xc[:, keep_cols].astype(np.float32)` (which also double-allocates if `sense.history_features` returns `float64`).
  3. In `main()`/`train_nn()`, `data` (`~8–16 GB`), `bt/bv/bte` (`~6.8 GB` at ~80 samples/ep, up to `~12.8 GB` if no falls), and `T/V` (`~5.4 GB` CPU or GPU) all stay resident simultaneously (`~20–30+ GB` CPU RAM; `~5.4–10 GB` VRAM).
- **Concrete failure scenario**: On a 16–32 GB worker/GPU node, `load()` or `train_nn()` OOMs even for the non-sequence MLP, or `T/V` exceeds 8–12 GB GPU VRAM.
- **Minimal fix**: In-place / pre-allocated merge in `load()`, cast to `float32` per episode inside `features()`, and release `data` before `train_nn()` when `seq=False`:
```python
# dataset.py:features (cast & slice per episode to avoid float64 concatenate spike)
        X.append(F[keep][:, keep_cols].astype(np.float32))
# and replace Xc[:, keep_cols].astype(np.float32) with np.concatenate(X)
```
```python
# train.py:main (build/cache features or load, and free data.seen/clean once bundles are built if not needed by EV.report)
# Also in train.py:run_batches, stream mini-batches from CPU -> device instead of keeping all of T, V on GPU.
```

---

#### 3. HIGH — H5 next-frame loss (`h5_summary > 0`) turns into `NaN` on blow-up / `NaN` boundary frames
- **Where**: `dataset.py:186-189` (`features`), `dataset.py:224-227` (`sequences`), `guesser.py:332-336` (`loss`)
- **CERTAIN**:
  1. When an episode ends on a blow-up (`|v| > 20` or non-finite) at `fell[0]`, `keep[-1]` can equal `fell[0] - 1`. Both `features()` and `sequences()` set `nxt[fell[0] - 1] = fr[fell[0], NEXT_COLS]` (the blown-up/NaN frame) and leave `has_nxt[fell[0] - 1] = True` (`sequences()` sets `has = valid.copy()`, and `valid[fell[0]-1]` is `True`).
  2. In `guesser.py:335`, `((pred - tgt) ** 2) * m` does **not** zero out `NaN`/`Inf` in `tgt` before multiplying by `m` (`NaN * 0.0 == NaN` in IEEE-754). Even one `NaN` in `nxt` (including masked steps) turns `parts["next"]` and all model gradients into `NaN`.
  3. On CPU/GPU, if all epochs produce `lv = NaN`, `train.py:157` keeps `best_state = None` and `model.load_state_dict(best_state)` (`train.py:160`) crashes with `TypeError`.
- **Concrete failure scenario**: Training an H5 ablation (`h5_summary > 0`) hits a single episode where `fr[fell[0]]` has `NaN` in `q/qdot/gyro`, producing `NaN` loss at epoch 0 and crashing at `load_state_dict(None)`.
- **Minimal fix**:
```python
# dataset.py:features & sequences (invalidate nxt across fell[0])
        if cfg.drop_after_fall and len(fell):
            has[fell[0] - 1:] = False
```
```python
# guesser.py:loss
    if c.h5_summary and nxt is not None and "next" in o:
        tgt = (nxt - sc.nx_m) / sc.nx_s
        ok = torch.isfinite(tgt) & has_nxt.unsqueeze(-1)
        tgt = torch.where(ok, tgt, torch.zeros_like(tgt))
        pred = o["next"].reshape(tgt.shape)
        parts["next"] = c.h5_weight * (((pred - tgt) ** 2) * ok).sum() / ok.sum().clamp_min(1)
```

---

#### 4. HIGH — `load()` crashes on multi-directory `--data dir1,dir2` if `worlds.npz` columns differ (e.g. `k_hard`), or on empty `part_*.npz`
- **Where**: `dataset.py:67-78` (`load`)
- **CERTAIN**:
  1. `load()` maps `truth` columns by name (`col_of`), but appends `wz["worlds"]` raw (`wrows.append(wz["worlds"])`), overwrites `names = list(wz["names"])`, and runs `np.concatenate(wrows)`. Mixing an older collect (without `k_hard` or different world columns) and a new 16k collect (with `k_hard`) raises `ValueError` on shape mismatch (or silently mislabels columns if counts happen to match).
  2. If any `part_*.npz` has `0` rows (`len(v) == 0`) from an older collect with fewer truth columns, `if k == "truth" and len(v):` skips column-padding, so `np.concatenate(parts["truth"])` crashes with `ValueError`.
- **Concrete failure scenario**: User passes `--data old_dir,new_16k_dir` to compare or combine data; `load()` crashes immediately on `np.concatenate(wrows)`.
- **Minimal fix**:
```python
# dataset.py:load — align worlds by column name across dirs (union of names, missing -> NaN)
        wz = np.load(Path(d) / "worlds.npz")
        wnames = list(wz["names"])
        w_per_dir.append((wnames, wz["worlds"]))
        wepi.append(np.arange(len(wz["worlds"])) + di * 10 ** 7)
# after loop:
    names = list(dict.fromkeys(n for wn, _ in w_per_dir for n in wn))
    wrows = [np.column_stack([w[:, wn.index(n)] if n in wn else np.full(len(w), np.nan) for n in names])
             for wn, w in w_per_dir]
```
```python
# dataset.py:load line 76 — handle len(v) == 0 for truth
                if k == "truth":
                    v = np.stack([v[:, c] if c >= 0 else np.full(len(v), np.nan, v.dtype) for c in col_of], axis=1) if len(v) else np.empty((0, len(TG.NAMES)), v.dtype)
```

---

#### 5. HIGH — Feature cache key can serve stale `.pkl` files (`data.digest` only hashes `part_*.npz[:1 MiB]`, and key omits `phys`)
- **Where**: `dataset.py:73` (`load`), `train.py:49-64` (`features`)
- **CERTAIN**:
  1. `h.update(Path(p).read_bytes()[:1 << 20])` only hashes the first `1 MiB` of each `part_*.npz` ZIP archive. Because `seen` and `clean` come first in the archive and exceed `1 MiB` for ~143 eps/worker (`~19 MB` uncompressed each), `truth`, `t`, and `epi` are beyond the hashed prefix; `collect.json`, `worlds.npz`, and `part_*.json` (`phys`) are not hashed at all.
  2. `train.py:55-58` hashes `data.digest`, `fc`, `guesses`, `modes`, `USE_*`, `ids`, `stats`, but **omits `data.phys`** (used when `fc.physics=True`), `BLOWUP_MS`, and `sense.py` version/code.
- **Concrete failure scenario**: Re-collecting with duplicate seeds (known open issue), patching `truth`/`worlds.npz`/`phys` on an existing dir, or toggling `phys` in `part_*.json` with `S2_FEATURE_CACHE` set yields an identical cache filename and silently trains on stale cached features.
- **Minimal fix**: Hash full `part_*.npz`, `part_*.json`, `worlds.npz`, and `collect.json` (or file sizes + mtimes + full content / `phys`) in `load()`, and include `data.phys` + `BLOWUP_MS` in `train.py:features`:
```python
# dataset.py:load — hash metadata + full part files in chunks
        for meta_p in (Path(d) / "collect.json", Path(d) / "worlds.npz"):
            h.update(meta_p.read_bytes())
        for p in sorted(glob.glob(f"{d}/part_*.npz")):
            ...
            with open(p, "rb") as fp:
                while chunk := fp.read(1 << 20):
                    h.update(chunk)
            h.update(Path(p.replace(".npz", ".json")).read_bytes())
```
```python
# train.py:features
    h = hashlib.sha256(json.dumps({"data": data.digest, "phys": data.phys, "blowup": DS.BLOWUP_MS,
                                   "fc": asdict(fc), "guesses": list(guesses), "modes": modes,
                                   "use": [DS.USE_UNDEFINED, DS.USE_CLIP]}, sort_keys=True, default=str).encode())
```

---

#### 6. HIGH — `guard()` crashes on all-NaN `use_*`, and `resolve()` / `Scalers.fit` / `c_k` / `pos_weight` leak `NaN` when a guess has no kept labels
- **Where**: `train.py:41-46` (`resolve`), `train.py:117-118` (`pos_weight`), `train.py:162-165` (`calib`), `train.py:197-210` (`guard`), `train.py:233-234` (`main`), `guesser.py:139-148` (`Scalers.fit`)
- **CERTAIN**:
  1. `guard()` runs *before* `resolve()` and hardcodes `TG.JOINTS` and `TG.DEFAULT_GUESSES`. If any `use_{j}` has `0` finite rows (`f.sum() == 0`), `u[f].max()` at `train.py:204` crashes with `ValueError: zero-size array`. If any `DEFAULT_GUESSES` column is all-NaN (e.g. `vx_com` on old data), `guard()` emits `RuntimeWarning`s.
  2. `resolve()` checks `np.isfinite(...).any(0)` on raw `data.truth[tr]` *before* `drop_after_fall` and `stride`. If a guess only had finite labels after `fell[0]` (or on non-strided rows), `resolve()` keeps it, and then `Scalers.fit` (`np.nanmean`/`np.nanstd`), `pos_weight` (`np.nanmean(Yb, 0)`), and `prior` receive an all-NaN column → `NaN` in `sc.y_m`, `sc.y_s`, `pos_weight`, and `loss()`.
  3. Similarly, if a guess has labels in `train` but `0` finite labels in `val`, `ck = np.sqrt(np.nanmean(z ** 2, 0))` sets `sc.calib[g] = NaN`.
- **Concrete failure scenario**: Running on an older/partial collect or small `train_frac` where one `use_*` or `vx_com` has finite values only post-fall or none in `val` crashes in `guard()` or produces `NaN` predictions/sigmas.
- **Minimal fix**:
```python
# train.py:guard (skip empty use_*, guard all-NaN gauss cols)
        if not f.any():
            LOG.warning("use_%s: 0 finite labels", j)
            continue
# and guard nanmax/nanmean only on cols with np.isfinite(Y[tr]).any(0)
```
```python
# train.py:resolve (check keep mask matching features(), or check again after bt/bv construction)
# train.py:163 (calib)
    ck = np.nan_to_num(np.sqrt(np.nanmean(z ** 2, 0)), nan=1.0)
# guesser.py:Scalers.fit
        ym[g] = np.nan_to_num(np.nanmean(Y[:, g], 0), nan=0.0)
        ys[g] = np.maximum(np.nan_to_num(np.nanstd(Y[:, g], 0), nan=1.0), 1e-6)
```

---

#### 7. MEDIUM — `fill_stats()` and `SequenceGuesser` (`ch_m`/`ch_s`) include post-fall/blow-up rows, ignore `phys`, and are not NaN-safe
- **Where**: `dataset.py:150-155` (`fill_stats`), `train.py:113-115` (`train_nn`)
- **CERTAIN**:
  1. `fill_stats()` selects `rows = np.isin(data.epi, list(ids))` without removing `_bad(data.truth[rows])` (or truncating each training episode at `fell[0]`), uses `.mean(0)`/`.std(0)` instead of `nanmean`/`nanstd`, and calls `sense.frame_channels(frames, cfg.use_cmd, cfg.physics)` without per-driver `phys`. Post-fall blow-ups or sensor `NaN`s poison `fill_stats` for every episode's start fill (`fill="random"`).
  2. `train.py:113-115` computes `ch.mean(0)` and `ch.std(0)` without `nanmean`/`nanstd`; any non-`v` `NaN` in `seen` bricks `SequenceGuesser`. Also `Guesser.norm_x` (`guesser.py:173`) does `.clamp(-10, 10)`, which preserves `NaN` if `seen` has any `NaN`.
- **Concrete failure scenario**: A single training episode blows up in `q`/`qdot`/`gyro` after `fall=1` (e.g. `1e8` or `NaN`), corrupting `fill_stats` (`stats[0], stats[1]`) used to initialize every episode's `F1`/`F2`/`F3` buffer.
- **Minimal fix**:
```python
# dataset.py:fill_stats — filter each train episode up to fell[0], pass phys, use nanmean/nanstd
def fill_stats(data, cfg, ids):
    frames_all = data.seen if cfg.seen == "seen" else data.clean
    chs = []
    for a, b in episode_slices(data.epi):
        e = int(data.epi[a])
        if e not in ids:
            continue
        end = b
        if cfg.drop_after_fall:
            fell = np.flatnonzero(_bad(data.truth[a:b]))
            if len(fell):
                end = a + int(fell[0])
        if end > a:
            phys = data.phys.get(_driver_of(data, e), sense.PHYS)
            chs.append(sense.frame_channels(frames_all[a:end], cfg.use_cmd, cfg.physics, phys))
    ch = np.concatenate(chs)
    return np.nan_to_num(np.nanmean(ch, 0), nan=0.0), np.maximum(np.nan_to_num(np.nanstd(ch, 0), nan=1.0), 1e-6)
```

---

#### 8. MEDIUM — Measured-actuator `use_*` handling: negative ratios unfiltered, post-fall stats pollute `guard()`, and `(1.0, 2.0]` step-lag bias
- **Where**: `dataset.py:120-126` (`use_label`), `train.py:199-205` (`guard`)
- **CERTAIN**:
  1. Because `collect.py` reads torque and `limit(qdot)` at different moments and the measured curve drops to `0` at `24.33 rad/s` (knee `12.165 rad/s`), `use_*` frequently exceeds `1.0` and blows up near no-load speed (`> 5.0` → `NaN`, `(1.0, 5.0]` → clipped to `2.0`).
  2. `use_label()` only filters `u > USE_UNDEFINED`; if `collect.py` ever records `u < 0` (e.g. unclipped `limit(qdot) < 0` above no-load speed — **GUESS** since `collect.py` is not shown), `use_label()` passes negative values straight through as valid labels.
  3. `guard()` computes `> 5 -> NaN %` and `raw max` across *all* rows including post-fall/blow-up ticks, obscuring true pre-fall label loss.
- **Concrete failure scenario**: Fast leg swings near no-load speed push `use_*` into `(1.0, 2.0]` (teaching the network >100% torque usage) or drop high-speed samples as `NaN` (`> 5.0`), biasing `use_*` toward low-speed ticks.
- **Minimal fix** (in `dataset.py`, paired with fixing the `collect.py` moment mismatch):
```python
# dataset.py:use_label
def use_label(u):
    u = np.where((u < 0) | (u > USE_UNDEFINED), np.nan, u)
    return np.minimum(u, USE_CLIP)
```
*(Note: lowering `USE_CLIP` from `2.0` to `1.0` is recommended once `collect.py` reads `tau` and `limit(qdot)` at the same moment.)*

---

#### 9. MEDIUM — `M2` label mode (`grip` / `motor`) crosses episode boundaries in `prior` and `resolve`
- **Where**: `train.py:42` (`resolve`), `train.py:243-246` (`main`)
- **CERTAIN**: `DS.labels()` runs `np.maximum.accumulate(truth_ep[:, event] > 0.5)`, assuming a single episode. `main()` calls `DS.labels(data.truth[tr_rows], [g], cfg.get("modes"))` on all training rows concatenated. After the first training episode with `event_slip=1` or `event_saturation=1`, every subsequent episode in `tr_rows` uses the M1 true value instead of the M2 bound when computing `prior` (corrupting the prior baseline for M2 evaluations).
- **Concrete failure scenario**: Any run with `modes={"grip": "M2", "motor": "M2"}` gets a biased `prior` in `report.json`.
- **Minimal fix**: Compute `M2` labels per episode slice in `main()` (and `resolve()`):
```python
# helper in dataset.py or train.py
def labels_many(data, ids, guesses, modes=None):
    return np.concatenate([DS.labels(data.truth[a:b], guesses, modes)
                           for a, b in DS.episode_slices(data.epi) if int(data.epi[a]) in ids])
```

---

#### 10. LOW — Duplicate `collect.py` seeds across runs break episode-level train/val/test isolation
- **Where**: `dataset.py:95-100` (`split`)
- **CERTAIN** (in `dataset.py`) / **GUESS** (duplicate severity in `collect.py`): `split()` deduplicates strictly by integer `epi` ID. If `collect.py` reuses world/rollout seeds across workers/runs (known open issue), identical episodes get distinct `epi` IDs and leak across `train`/`val`/`test`.
- **Minimal fix**: Fix seed generation in `collect.py`; optionally add a duplicate-world check in `dataset.py:load` (`np.unique(worlds, axis=0)` check).

---

### Slice Checklist Summary (`dataset.py` → `train.py` → `guesser.py`)
| Check | Status | Notes |
|---|---|---|
| New truths (`vx_com`, `vy_com`) | **OK (single dir)** | Present in `targets.py`; mapped by name in `dataset.py:load` (`NaN` on old data). |
| Derived world col `k_hard` | **BREAKS multi-dir** | Single dir OK; `--data old,new` crashes in `np.concatenate(wrows)` (`dataset.py:80`). |
| Measured `use_*` labels | **PARTIAL BREAK** | `u < 0` not rejected; `(1.0, 2.0]` step-lag bias; `guard()` crashes if all-NaN and mixes post-fall rows. |
| NaN handling | **BREAKS** | `H5` `nxt` loss (`NaN*0=NaN`), `fill_stats`, `SequenceGuesser.ch_m/s`, `Scalers.fit`, `pos_weight`, `calib`, `best_state=None`. |
| Feature cache keys | **STALE RISK** | `digest` hashes only `part_*.npz[:1 MiB]`; omits `worlds.npz`, `collect.json`, `part_*.json` (`phys`), `BLOWUP_MS`. |
| Splits by episode | **OK (unless dup seeds)** | `split()` is strictly by `epi`; vulnerable only if `collect.py` emits duplicate seeds. |
| Normalisation train-only | **MOSTLY OK** | `Scalers.fit`, `fill_stats`, `ch_m/s`, `pos_weight`, `prior` use `sp["train"]`, `c_k` uses `val`; `fill_stats` & `SequenceGuesser.nxt` include bad/dummy boundary steps; `M2` `prior` crosses episodes. |
| Guesses with no labels | **BREAKS** | `guard()` crashes before `resolve()`; `resolve()` checks pre-fall/unstrided rows; `val`-empty guesses give `calib=NaN`. |
| Memory (16k eps, 1,218 f32) | **BREAKS seq / TIGHT mlp** | MLP: `~24–48 GB` peak in `load()`, `~6.8–12.8 GB` `Bundle`s (`~20–30+ GB` total CPU RAM). Sequence path: **OOM (`~48 GB` CPU + `~38 GB` VRAM)**. |

---

### GO / NO-GO for Launching the 16k

**Phase 1 (`collect.py` 16k launch on PBS)** — *from prompt context (files not shown):*
- **NO-GO** until `collect.py` fixes are in for:
  1. **Duplicate seeds across runs** (will cause silent train/val/test leakage and potential cache-key collisions).
  2. **`use_*` reading force and limit at different moments** (recording 16k × 12s with lag-corrupted `(1.0, 2.0]` and blown-up `>5.0 -> NaN` `use_*` labels cannot be repaired offline in `dataset.py`).
  3. **Measured-limit cost per call** (3× slowdown per episode on 112 cores × 16k eps; check walltime against PBS limits) & **fall flag mixing falls/blow-ups/short clearance** (needed if you want clean fall labels).

**Phase 2 (`dataset.py` → `train.py` → `guesser.py` training on 16k)**:
- **GO (feature-path H1 MLP only, single collect dir, no H5, no `S2_FEATURE_CACHE`, ≥32–64 GB RAM machine)** once `guard()` empty-`use_*` and `NaN` guards are patched.
- **NO-GO** for:
  - **H3 GRU / fade C (`SequenceGuesser`)**: guaranteed OOM (`~48 GB` CPU + `~38 GB` GPU VRAM) until per-batch padding + `fell[0]` truncation are fixed.
  - **H5 (`h5_summary > 0`)**: `NaN` crash risk on blow-up boundary frames until `has_nxt` + `torch.isfinite(tgt)` masking are fixed.
  - **Combining old + new collects (`--data old,new`)**: crashes on `worlds.npz` (`k_hard`) mismatch.
  - **Shared `S2_FEATURE_CACHE` across updated/patched collects**: stale cache risk until full-file + `phys` + `worlds.npz` hashing is fixed.

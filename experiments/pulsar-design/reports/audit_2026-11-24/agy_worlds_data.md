### Findings (Ranked by Severity)

---

#### 1. [P0 — CRITICAL] Budget pool starves coupled/gated features to 0.35%–2% & makes `k_hard` mostly no-ops (`CERTAIN`)
* **Where:** `worlds.py:41-110, 223, 233-242`
* **Scenario:** With `--budget 16` (`k ~ U{0..16}`, `E[k]=8`) and `--delays-always`, `pool` has **63** independent entries (60 non-delay `cont` + 3 `SWITCHES`), so each entry is picked with `p = 8/63 = 12.7%`, a pair with `E[k(k-1)]/(63·62) = 2.05%`, and a triple with `0.35%`. Because parent switches/counts and their child parameters occupy separate budget slots (and `soil_share`/`errors_share`/`drop_share` are ignored when `budget > 0`):
  * **Pushes (`push_count` + `push_dv`)**: active in only `(1 - e^-2)·2.05% = 1.77%` (~283 / 16k eps) — starves `push_recent` target.
  * **Stairs / obstacles / waves / grip patches** (`*_count` + `*_m`/`patch_depth`): each active in only **1.5%–1.8%** (~245–290 / 16k eps); stairs with non-nominal tread/randomness: **0.31%**.
  * **Drops (`drop_on` + `drop_m`)**: `drop_on=1` in 12.7%, but 87.3% of those keep nominal `drop_m=0.01 m` (1 cm); real drops occur in **2.05%**.
  * **Soil & grass (`soil_on`, `grass`, `turf_bump_m`)**: `soil_on=1` in 12.7% (most frozen at one single nominal soil because `soil_n..soil_phi_deg` stay nominal); active grass in **2.05%**; turf bumps in **0.35%** (~56 / 16k eps).
  * **Sensor errors (`errors_on` + `gyro_bias`/`grav_bias`/`joint_zero`/`play`/`flex`)**: each error active in **2.05%**.
  * **Dead slots explain flat fall rate vs `k_hard`**: ~30/63 pool slots are no-ops whenever their parent is off/0, and integer/Poisson params (`start`, `*_count`, `push_count`) still draw `0` (nominal) 11%–25% of the time when picked. Combined with `--delays-always` putting full-range latency (mean `30+20+20 = 70 ms`, 0% nominal-delay worlds) on every episode including `k_hard=0`, `k_hard` barely tracks effective difficulty (`GUESS` for the 43% baseline fall rate; `CERTAIN` for the budget math and 0% zero-delay worlds).
* **Minimal fix (`worlds.py`):** Group coupled parameters into **features** so picking a feature draws its full parameter group (with count/non-zero `lo >= 1` when active), and either cap `budget` to the feature count (~25–30 features, e.g. `k ~ U{0..8}`) or re-include a nominal share for delays if clean-latency coverage is wanted:
```python
GROUPS = {
    "soil": ("soil_on", "soil_n", "soil_kc", "soil_kphi", "soil_c_kpa", "soil_phi_deg"),
    "grass": ("soil_on", "grass", "grass_mu", "grass_cr", "turf_bump_m"),
    "patches": ("patch_count", "patch_depth", "patch_len_m"),
    "bumps": ("bump_m", "bump_spacing_m"),
    "steps": ("step_m", "step_tread_m", "step_count", "step_random"),
    "obstacles": ("obstacle_m", "obstacle_count"),
    "drop": ("drop_on", "drop_m"),
    "smooth": ("smooth_noise_m", "smooth_len_m"),
    "waves": ("wave_m", "wave_count", "wave_len_m"),
    "payload": ("payload_kg", "payload_x", "payload_y", "payload_z"),
    "pushes": ("push_count", "push_dv"),
    "errors": ("errors_on", "gyro_bias", "grav_bias", "grav_lag_s", "joint_zero", "rounding", "play", "flex"),
}
NONZERO_WHEN_HARD = {"patch_count": 1, "step_count": 1, "obstacle_count": 1, "wave_count": 1, "start": 1}
# Build `pool` from group keys + ungrouped cont params; expand `hard` groups -> param names.
# When drawing a param in NONZERO_WHEN_HARD, use lo=1 (and for push_count draw truncated Poisson >= 1).
```

---

#### 2. [P0 — CRITICAL] `has_nxt` stays `True` on the step immediately before a blow-up/fall (`CERTAIN` — known open)
* **Where:** `dataset.py:199-209` (`features`), `dataset.py:241-248` (`sequences`)
* **Scenario:** Episode blows up at step `fell[0]` with `NaN`, `Inf`, or `1e8` in `fr[fell[0], NEXT_COLS]`. Step `fell[0] - 1` is `< fell[0]` so it is kept (`valid[fell[0]-1] = True`), its `nxt` is copied from `fr[fell[0], NEXT_COLS]`, and `has` only clears `has[-1]`, leaving `has_nxt[fell[0]-1] == True`. One blown-up episode in 16k injects `NaN`/huge targets into H5 next-frame loss and explodes training.
* **Minimal fix (`dataset.py`):**
```python
# In features() (replace lines 199-207):
valid = np.ones(b - a, bool)
if cfg.drop_after_fall:
    fell = np.flatnonzero(_bad(tr, fr))
    if len(fell):
        valid[fell[0]:] = False
keep = np.arange(0, b - a, cfg.stride)
keep = keep[valid[keep]]
nxt = np.zeros((b - a, len(NEXT_COLS)))
nxt[:-1] = fr[1:, NEXT_COLS]
has = np.zeros(b - a, bool)
has[:-1] = valid[:-1] & valid[1:] & np.isfinite(nxt[:-1]).all(1)

# In sequences() (replace lines 245-248):
nxt = np.zeros((len(fr), len(NEXT_COLS)))
nxt[:-1] = fr[1:, NEXT_COLS]
has = np.zeros(len(fr), bool)
has[:-1] = valid[:-1] & valid[1:] & np.isfinite(nxt[:-1]).all(1)
```

---

#### 3. [P0 — CRITICAL] `fill_stats()` includes blown-up/post-fall frames, poisoning `random` fill across all episodes (`CERTAIN`)
* **Where:** `dataset.py:163-168`
* **Scenario:** `cfg.fill == "random"` is the default. `fill_stats()` computes `ch.mean(0)` and `ch.std(0)` over **all** rows of training episodes without filtering `_bad(tr)` (and without per-driver `phys`). A single physics blow-up (`NaN`/`Inf` or `1e8` `qdot`/`gyro` after `fell[0]`) in 16k episodes makes `stats` `NaN` or `1e6`, corrupting the start fill of **100% of episodes** in train, val, and test.
* **Minimal fix (`dataset.py:163-168`):**
```python
def fill_stats(data, cfg, ids):
    frames_all = data.seen if cfg.seen == "seen" else data.clean
    chunks = []
    for a, b in episode_slices(data.epi):
        e = int(data.epi[a])
        if e not in ids:
            continue
        fr, tr = frames_all[a:b], data.truth[a:b]
        if cfg.drop_after_fall:
            fell = np.flatnonzero(_bad(tr, fr))
            if len(fell):
                fr = fr[:fell[0]]
        if not len(fr):
            continue
        phys = data.phys.get(_driver_of(data, e), sense.PHYS)
        ch = sense.frame_channels(fr, cfg.use_cmd, cfg.physics, phys)
        ch = ch[np.isfinite(ch).all(1)]
        if len(ch):
            chunks.append(ch)
    ch = np.concatenate(chunks)
    return ch.mean(0), np.maximum(ch.std(0), 1e-6)
```

---

#### 4. [P0 — CRITICAL] Duplicate seeds / worlds across runs leak across train/val/test & duplicate `epi` in one dir interleaves episodes (`CERTAIN` — known open)
* **Where:** `worlds.py:207, 219-221, 255, 271-279`; `dataset.py:54-86, 103-109`
* **Scenario:**
  1. `draw(n, seed=0)` starts Sobol and `rng` at the same state every run; two runs with `seed=0` (or overlapping prefix sizes) generate identical worlds and `w["seed"]`. Worse, `to_matrix()` (`worlds.py:277`) **drops `w["seed"]`**, so `worlds.npz` does not even record the seed.
  2. `dataset.load(dirs)` offsets `epi` by `di * 10**7` (`dataset.py:70, 78`) without deduplicating worlds/seeds, so `split()` puts identical episodes into both `train` and `val`/`test` (silent leakage).
  3. Within a single directory, if two `part_*.npz` files share an `epi` id (e.g. retried PBS worker), `lexsort((t, epi))` (`dataset.py:83`) silently **interleaves** their timesteps `(t=0, 0, 0.02, 0.02, ...)` into one corrupted episode.
* **Minimal fix:**
  * In `worlds.py:273-278`: save `"seed"` in `to_matrix`:
    ```python
    derived = ["surf_mu", "surf_c_r", "surf_sink_m", "surf_stick_n", "surf_turf_m", "v_max", "k_hard", "seed"]
    # append float(w.get("seed", -1)) (or store integer seeds array in worlds.npz alongside worlds)
    ```
  * In `worlds.py:draw`: add `run_id` or require explicit unique `seed` per run; for distributed PBS workers, draw the full 16k world list **once** with one seed and shard `worlds[worker_start:worker_end]` rather than calling `draw()` per worker (this also preserves global Sobol balance).
  * In `dataset.py:load`: assert no duplicate `(epi, t)` within a directory, and reject/deduplicate identical `(world_row, seed)` across directories before returning (or group `split()` by a hash of the world row + seed so duplicates can never straddle train/val/test):
    ```python
    # In load(), after reading each part within dir d:
    seen_epi = set()  # per directory
    ep_u = set(np.unique(z["epi"]).tolist())
    if seen_epi & ep_u:
        raise ValueError(f"{d}: duplicate episode ids across parts: {sorted(seen_epi & ep_u)[:5]}")
    seen_epi |= ep_u
    ```

---

#### 5. [P1 — HIGH] `driver = len(worlds) % n_drivers` aliases with Sobol dim 0 (`mu`) when `n_drivers = 8` (`CERTAIN`)
* **Where:** `worlds.py:221, 229, 254`
* **Scenario:** `n_drivers = 8 = 2^3` is a power of 2, and Sobol uses Gray code `g(i) = i ^ (i >> 1)`. For `i = 8k + r`, the low 2 bits of `g(i)` (`r0^r1`, `r1^r2`) are **strictly independent of `k`**, which (even under SciPy's LMS `scramble=True`) locks the top 2 MSBs of dim 0 (`mu`) to `r = i % 8`. Because rejection rate under `budget=16` is low, each driver gets locked into a single quarter of the `mu` range for long stretches between rejections, confounding driver identity with surface friction.
* **Minimal fix (`worlds.py:254`):** Assign drivers in shuffled round-robin blocks of `n_drivers` (exact equal counts, zero Sobol correlation):
```python
drv_buf = []
# inside if all(ok.values()):
if not drv_buf:
    drv_buf = rng.permutation(n_drivers).tolist()
w["driver"] = float(drv_buf.pop())
```

---

#### 6. [P1 — HIGH] `use_*` labels misaligned in time & `use_label()` introduces survival bias + impossible `> 1` targets (`CERTAIN` — known open)
* **Where:** `targets.py:28`; `dataset.py:133-141`
* **Scenario:** Reading `tau` and `limit(qdot)` at different moments causes both upward spikes (`2.8e6` on acceleration toward no-load speed) and **undetected downward bias** (on deceleration/impact when `limit(qdot_after) > limit(qdot_before)`). `use_label()` drops `u > 5.0` to `NaN` (selectively removing high-speed saturation frames that S3/S5 need most) and clips the rest at `USE_CLIP = 2.0` (teaching impossible `use > 1.0`).
* **Minimal fix:**
  * **Before 16k (in `collect.py`):** Compute and store `tau_lim` inside the actuator step from the exact `(qdot, bus_sag)` used to clip `tau`, then record `use_j = min(1.0, abs(tau_j) / max(tau_lim_j, 1e-6))` (and `0.0` when `tau_lim_j == 0` and `tau_j == 0`).
  * **In `dataset.py:139-141` (guard for legacy/new data):**
    ```python
    def use_label(u):
        bad = ~np.isfinite(u) | (u < 0.0) | (u > USE_UNDEFINED)
        return np.where(bad, np.nan, np.minimum(u, 1.0))
    ```

---

#### 7. [P1 — HIGH] Single `fall` column irreversibly conflates falls, short clearance, and blow-ups (`CERTAIN` — known open)
* **Where:** `targets.py:33`; `dataset.py:92-95`
* **Scenario:** `TRUTHS` records only one `fall` scalar. Once 16k episodes are saved, you cannot distinguish true upside-down/tilt falls from transient low-clearance triggers (e.g. stepping over stairs/bumps) or solver blow-ups, nor can you tune the clearance threshold without re-simulating all 16k episodes.
* **Minimal fix (`targets.py:33` + `collect.py`):** Split/augment `fall` into separate aux columns (keeping `fall` for backward compatibility):
```python
("fall", "aux", ""), ("fall_tilt", "aux", ""), ("fall_clear", "aux", ""), ("fall_blowup", "aux", ""),
```
And in `dataset.py:_bad(tr, fr=None)` also flag non-finite/extreme frames (`|qdot| > 200` or `|gyro| > 50` or `~np.isfinite(fr).all(1)`) so joint-only blow-ups are caught even before base `|v| > 20 m/s`:
```python
def _bad(tr, fr=None):
    v = tr[:, [TG.INDEX["vx"], TG.INDEX["vy"], TG.INDEX["vz"]]]
    bad = (tr[:, TG.INDEX["fall"]] > 0.5) | ~np.isfinite(v).all(1) | (np.abs(v) > BLOWUP_MS).any(1)
    if fr is not None:
        bad |= ~np.isfinite(fr).all(1)
    return bad
```

---

#### 8. [P1 — HIGH] `dataset.load()` crashes on empty `part_*.npz` or mismatched `worlds.npz` schemas across dirs (`CERTAIN`)
* **Where:** `dataset.py:67-85`
* **Scenario:**
  1. Line 76 `if k == "truth" and len(v):` skips remapping when a worker produced 0 steps (`len(v) == 0`, e.g. all episodes timed out). If `len(old) != len(TG.NAMES)`, `np.concatenate(v)` crashes with a shape mismatch.
  2. Lines 68-70 & 85 concatenate `wz["worlds"]` directly without aligning by `wz["names"]` and overwrite `names` with only the last dir's names. Loading an older collect (without `k_hard`) alongside a newer one crashes `np.concatenate(wrows)` (or silently mislabels columns if counts match in different order).
  3. Lines 80-81 overwrite `phys[i] = c` across dirs, corrupting `cfg.physics=True` if driver sets differ across dirs.
* **Minimal fix (`dataset.py`):**
```python
# Line 76-77:
if k == "truth":
    v = (np.stack([v[:, c] if c >= 0 else np.full(len(v), np.nan, v.dtype) for c in col_of], axis=1)
         if len(v) else np.empty((0, len(TG.NAMES)), dtype=v.dtype))

# Align worlds by name across dirs:
all_wnames = list(dict.fromkeys(n for wn in wnames_per_dir for n in wn))
aligned_w = [np.stack([w[:, wn.index(n)] if n in wn else np.full(len(w), np.nan)
                       for n in all_wnames], axis=1)
             for w, wn in zip(wrows, wnames_per_dir)]
```

---

#### 9. [P1 — HIGH] `sequences()` strips `use_mask` from `f12` while filling with random Gaussian noise (`CERTAIN`)
* **Where:** `dataset.py:239-240`
* **Scenario:** With default `cfg.fill == "random"` and `cfg.use_mask == True`, `sequences()` calls `sense.history_features(..., (1.0,), False, _fill(...))` (omitting `cfg.use_mask`) and slices `f12 = F[:, :cfg.n_ch() * (cfg.n_raw + cfg.n_thin)]`. The GRU receives unmasked Gaussian noise in its initial `f12` window with no indicator telling it which slots are fake vs real frames.
* **Minimal fix (`dataset.py:239-240`):** Pass `cfg.use_mask` and include the mask columns (using `sense.layer_columns(...)["mask"]`) in `f12` (or return `mask` separately in the episode dict).

---

#### 10. [P2 — MEDIUM] `payload_kg` double-zeroing corrupts `k_hard`, and `payload_z` target is unobservable on ~90% of episodes (`CERTAIN`)
* **Where:** `worlds.py:77, 80, 153, 178, 250-251`; `targets.py:21`
* **Scenario:**
  1. `worlds.py:250-251` resets `payload_kg = 0.0` with 20% probability **after** `k_hard` is recorded (so `k_hard` counts a nominal episode as hard) and **on top of** `nominal_share=0.2` (giving 36% zeros when `budget=0`, and 89.8% zeros when `budget=16`).
  2. When `payload_kg <= 0.0` (~90% of episodes), `payload_z` has zero physical effect yet stays at nominal `0.10`. Training a Gaussian NLL head on `payload_z` (`NEW_CANDIDATES`) with 90% constant unobservable `0.10` collapses sigma around `0.10` and drowns out the ~1.6% of episodes with an actual payload at varied height.
  3. Minor: `surface()` (`worlds.py:153`) and `checks()` (`worlds.py:178`) clamp `max(w["payload_kg"], 0.0)`, ignoring `-1.0 kg` lighter base.
* **Minimal fix:**
  * In `worlds.py`: remove lines 250-251 when `budget > 0` (the budget already controls nominal share), and only apply it once when `budget == 0`.
  * In `dataset.py:labels()` (or `collect.py`): mask `payload_z` to `NaN` whenever `payload <= 0`:
    ```python
    if g == "payload_z":
        cols[-1] = np.where(truth_ep[:, TG.INDEX["payload"]] > 0.0, cols[-1], np.nan)
    ```

---

#### 11. [P2 — MEDIUM] Minor loader / truth / feasibility edge cases (`CERTAIN` / `GUESS`)
* **`obs_delay_ms` continuous vs discrete mismatch (`worlds.py:96`, `GUESS`):** `obs_delay_ms` is drawn `U[0, 40]` continuous, while the note says `whole frames (0, 20, 40 ms)`. If `collect.py` rounds/floors to whole frames but records the continuous draw in `truth`, the label is biased (`20 ms` gets 50% mass, `0`/`40 ms` 25% each, or `40 ms` 0% if floored). Fix: draw `obs_delay_ms` as discrete `{0, 20, 40}` (`int` 0..2 × 20) or record the actually applied delay in `truth`.
* **`M2` `grip` label stays unlocked across grip patches (`dataset.py:122-125`, `CERTAIN`):** `np.maximum.accumulate(event_slip > 0.5)` switches `grip` from `grip_bound` to true `grip` for the rest of the episode even after entering a new grip patch where no slip has occurred yet.
* **`checks(w)` dead check & slight `k_hard` rejection skew (`worlds.py:180-185`, `CERTAIN`):** `knees_hold_load` (`max 10.5 Nm <= min 39.2 Nm`) never triggers (and `KNEE_EFFORT=80.0` vs measured knee stall `77.42 Nm` is a minor discrepancy). `grip_holds_slope` rejects only coupled steep-slope + low-mu draws.
* **`digest` only hashes first 1 MiB per part (`dataset.py:73`, `CERTAIN`):** Part files at 16k scale (~50 MB each) will have ~98% of bytes unhashed; hash full file (streaming chunks) or file size + sha256.
* **`_driver_of()` silent fallback & $O(E^2)$ lookup (`dataset.py:255-263`, `CERTAIN`):** Build `{int(e): i for i, e in enumerate(data.world_epi)}` once per `features()`/`sequences()` call and raise on missing episode instead of silently returning driver `0`.

---

### GO / NO-GO Checklist for Launching the 16k Collection

**NO-GO (MUST fix before launching 16k — directly corrupts/biases the saved `.npz` dataset):**
1. **NO-GO — Grouped budget (`worlds.py`):** Fix `--budget 16` parameter starvation so pushes, stairs, obstacles, waves, grip patches, drops, soil/grass, and sensor errors are grouped features (currently 0.35%–2% coverage each) and confirm whether 0% nominal-delay worlds (`--delays-always`) is intentional after running the delay ablation arm.
2. **NO-GO — Shuffled driver assignment (`worlds.py:254`):** Replace `len(worlds) % n_drivers` with shuffled round-robin so `driver` doesn't alias with Sobol `mu`.
3. **NO-GO — Single global world draw + saved seeds (`worlds.py:255, 273`):** Generate the 16k worlds once with a fixed unique seed and shard across PBS workers (no duplicate seeds across runs/workers), and store `seed` in `worlds.npz`.
4. **NO-GO — `use_*` alignment (`collect.py`):** Compute `use_j` using the exact `tau_lim` at torque-clip time (removes `2.8e6` blow-ups and silent deceleration under-estimation).
5. **NO-GO — Split `fall` columns (`targets.py:33` + `collect.py`):** Record `fall_tilt`, `fall_clear`, `fall_blowup` separately so post-hoc filtering doesn't require re-simulating 16k episodes.
6. **NO-GO — Carry-over outside this slice (`collect.py`):** Fix measured-actuator limit per-call overhead (3× slowdown = ~3× cluster wall-time on 16k) and run the missing delay-arm smoke test first to confirm whether delays explain the 43% fall rate.

**GO to defer until Phase 2 training (loader-only fixes in `dataset.py` — do not affect collected files):**
* Fix `has_nxt` at `fell[0] - 1` in `features()` and `sequences()`.
* Filter `_bad(tr, fr)` and pass `phys` in `fill_stats()`, and add `~np.isfinite(fr)` check to `_bad()`.
* Fix `load()` for empty parts, `worlds.npz` schema alignment, cross-part duplicate `epi` checks, and world/seed dedup before `split()`.
* Fix `sequences()` dropping `use_mask` from `f12`, mask `payload_z` when `payload <= 0`, and clip `use_label` to `1.0`.

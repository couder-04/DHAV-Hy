### F1 [MEDIUM] `folder_episodes` counts errored/dropped episodes as collected episodes
- Where: `deep/jobs/round2/collection.py:43-52` (used by `collected_episodes` at `:55-57`, `_is_target_reached` at `:131-134`, and `_write_batch` at `:141-153`)
- What happens: `part_*.json` `"episodes"` lists both saved episodes and dropped/timed-out entries containing `"error"` (as handled in `deep/data/validate.py:24,62-64`). `folder_episodes` sums `len(json.load(file)["episodes"])` without filtering out `"error"` entries. Example: a batch requesting 200 episodes where 50 hit `EpisodeTimeout` (or 200 fail per-episode while exiting 0) writes 200 entries to `part_*.json`; `folder_episodes` returns `200` instead of `150` (or `0`), inflating `episodes`, `episodes_per_hour`, and `total_episodes` in `collection.jsonl` and potentially stopping collection early once `collected_episodes >= target_episodes`.
- Evidence:
```python
    for path in folder.glob("part_*.json"):
        try:
            with open(path) as file:
                count += len(json.load(file)["episodes"])
```
- How to confirm: Call `folder_episodes(tmp_dir)` on a folder with `part_0000.json` containing `{"episodes": [{"episode": 0}, {"episode": 1, "error": "EpisodeTimeout"}]}`; it returns `2` instead of `1`.
- Confidence: high

### F2 [MEDIUM] `CollectionRunner` leaks `_is_paused` across batches and has `stop()`/`_loop()` shutdown races
- Where: `deep/jobs/round2/collection.py:82-124` (specifically `:84-89`, `:95-110`, `:119-124`)
- What happens:
  1. `_is_paused` is never reset to `False` when starting a new batch at `:104`. If batch `k` is OOM-killed while paused at `ram_share = 0.88` (`_is_paused == True`), batch `k+1` starts running with `_is_paused == True`; while RAM stays above `0.80` (`ceiling - RAM_RESUME_GAP`), `if not self._is_paused and share > ceiling:` stays `False` and the RAM guard never sends `SIGSTOP` to batch `k+1` even if RAM climbs back to `0.90`.
  2. No lock guards `_process` / `_is_paused` between `stop()` and `_loop()`. If `stop()` sends `SIGCONT` + `SIGTERM` while `_guard_ram()` is between `:119` and `:120`, the subsequent `SIGSTOP` freezes the process group before it handles `SIGTERM`, deadlocking `_loop()` in `self._process.wait()` (`:110`) until `stop()` hits its 120 s timeout. Similarly, if `stop()` runs between `:95` (`not self._stop.is_set()`) and `:104` (`Popen`), `stop()` signals the already-exited prior process, `_loop()` spawns a fresh `start_new_session=True` batch that never receives `SIGTERM`, skips the inner loop, and blocks in `wait()` (or orphans the process group after the 120 s join timeout).
- Evidence:
```python
            self._process = subprocess.Popen(
                niced, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            while self._process.poll() is None and not self._stop.is_set():
                self._guard_ram()
                time.sleep(GUARD_PERIOD_S)
            code = self._process.wait()
```
```python
        if not self._is_paused and share > ceiling:
            self._signal(signal.SIGSTOP)
            self._is_paused = True
```
- How to confirm: Unit-test `CollectionRunner` with a stub `NodeMonitor` at `ram_share = 0.90`: kill batch 0 after it is paused, keep `ram_share = 0.90` when batch 1 starts, and assert whether `os.killpg(..., SIGSTOP)` is called for batch 1 (it is not).
- Confidence: high

### F3 [MEDIUM] `CollectionRunner` restart `batch_index` uses folder count instead of max index + 1, risking folder overwrite and duplicate seeds
- Where: `deep/jobs/round2/collection.py:93` (feeds `batch_command` at `:33,39`)
- What happens: `batch_index` is initialized to `len(list(out_dir.glob("s2_round3_batch_*")))`. If batch `0` failed before creating `s2_round3_batch_0000` (e.g., CLI/import error) and batch `1` succeeded creating `s2_round3_batch_0001`—or if a bad earlier batch folder was removed—restarting into the same `out_dir` computes `len(...) == 1`, launching `--out .../s2_round3_batch_0001 --seed <first_seed + 10_000>`. That overwrites/mixes into the existing `s2_round3_batch_0001` folder and duplicates its world seed stream.
- Evidence:
```python
        batch_index = len(list(self.settings.out_dir.glob("s2_round3_batch_*")))
```
- How to confirm: Create only `s2_round3_batch_0001` in a temp `out_dir`, start `CollectionRunner` with a dry-run prefix, and observe `--out .../s2_round3_batch_0001` and `--seed first_seed + 10000` in the spawned command.
- Confidence: high

### F4 [MEDIUM] `validate.py` flags shared world seeds as `INVALID (duplicate world)`, conflicting with round 3 matched worlds
- Where: `deep/data/validate.py:65-71` (and `_settings_signature` at `:75-84`)
- What happens: Brief A.3 specifies matched worlds for round 3 ("each world seed driven by K drivers, K = 3"), and `World` stores `"seed"` per world (`deep/s0/sampler.py:183`). If the round 3 collector (not in the pasted files) records the shared world seed in each matched episode's `entry["seed"]` in `part_*.json`, `_collect_outcomes` hits `if seed in seeds:` on the 2nd and 3rd driver of every matched world and marks the dataset `INVALID` (exit code 1). Example: 100 matched worlds × 3 drivers = 300 episodes with 100 distinct world seeds -> 200 `"duplicate world"` failures and exit code `1`. Additionally, `_settings_signature` (`:75-84`) does not include the new round 3 collection flags (`patch_changes`, matched worlds, exciting segments, OU noise), so mixed round 2 and round 3 folders are not rejected as differing settings.
- Evidence:
```python
            elif "seed" in entry:
                seed = entry["seed"]
                if seed in seeds:
                    problems.append(
                        f"{directory}: world seed {seed} also in {seeds[seed]} (duplicate world)"
                    )
                seeds[seed] = f"{directory}#{entry['episode']}"
```
- How to confirm: Run `python -m deep.data.validate <round3_batch_dir>` on a collected matched-world batch (or check whether `entry["seed"]` repeats across the K drivers in `part_0000.json`).
- Confidence: medium (depends on whether the unseen collector code writes the shared world seed into `entry["seed"]`)

### F5 [MEDIUM] `param/fetch_drivers.sh` exits 0 silently when any driver except the last is missing `deploy.yaml` or `*.pt`
- Where: `param/fetch_drivers.sh:32` (under `set -euo pipefail` at `:6`)
- What happens: Because `ls "$dest"/deploy.yaml "$dest"/*.pt >/dev/null` is on the left-hand side of `&&`, Bash suppresses `set -e` when `ls` fails. Example: with 8 drivers in `drivers.json`, if driver #2 is missing `*.pt` or `deploy.yaml` and driver #8 is intact, `ls` prints an error to stderr for driver #2, skips the `echo`, continues through driver #8, and exits with status `0`, leaving a broken driver directory unnoticed by callers checking exit status. (Also at `:30-31`, when reusing an existing `$tmp`, `git checkout -q "$ref" -- "$path"` does not remove files deleted from `$path` in a newer `$ref`, so stale `.pt` files can be copied into `$dest`.)
- Evidence:
```bash
    g -C "$tmp" checkout -q "$ref" -- "$path"          # lazy blob download: needs the token header too
    rm -rf "$dest" && cp -r "$tmp/$path" "$dest"
    ls "$dest"/deploy.yaml "$dest"/*.pt >/dev/null && echo "driver ok: $name ($repo@$(git -C "$tmp" rev-parse --short "$ref"):$path)"
```
- How to confirm: Run `bash -c 'set -euo pipefail; for d in /nonexistent /tmp; do ls "$d" >/dev/null && echo ok; done'; echo "exit=$?"` — prints `exit=0`.
- Confidence: high

### F6 [LOW] `CollectionRunner` does not pin BLAS/OpenMP thread environment variables for collector batches
- Where: `deep/jobs/round2/collection.py:104-106`
- What happens: Collector batches are launched via `subprocess.Popen(niced, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)` inheriting the parent environment without setting `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, or `NUMEXPR_NUM_THREADS=1`. If neither the job script nor the collector (`deep/data/collection/cli.py`, not in the pasted files) pins these to 1, running ~32 collector workers alongside GPU DataLoaders on a 48-core node can oversubscribe CPUs (e.g., 32 workers × 48 threads) and push training runs below the 70% speed threshold.
- Evidence:
```python
            self._process = subprocess.Popen(
                niced, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
```
- How to confirm: Inspect the unseen job launcher and `deep/data/collection/cli.py`, or run `tr '\0' '\n' < /proc/<worker_pid>/environ | grep THREADS` and `ls /proc/<worker_pid>/task | wc -l` on a live collector worker.
- Confidence: low (depends on unseen job launcher and collector code)

## Checked and fine
- `deep/data/collection/sensor_wrapper.py`: `timing_on` resets all 13 sensing/timing parameters when `errors_on < 0.5` while preserving `DELAY_PARAMETER_NAMES` when `is_delay_always_enabled=True`; `Sensors` preserves wheel positions and frame dtype; `Delays.action` linear sub-tick interpolation (`newer`/`older` indices, 64-entry deque vs max ~7.1 ticks) and `Delays.frame` delay/drop logic are mathematically consistent; `PolicyHistoryLayout.newest` and `rebuild` are exact inverses for both term-major and frame-major layouts.
- `deep/data/collection/terrain.py`: `terrain_rotation` pitch/roll signs match the docstring (+pitch raises +x, +roll raises +y) and `rotation_quaternion` passes `(w, x, y, z)` to MuJoCo XML; sphere cap radius, stair risers/landing, deck edge at `x = 3.0 m`, and positive geom dimensions are consistent.
- `deep/s0/physics.py`: Bekker sinkage, compaction rolling resistance, Mohr-Coulomb grip, adhesion units (`kN`/`kPa`/`m`), `cap_radius_m`, `bus_sag_factor`, `max_speed_m_s`, and `feasibility_checks` are dimensionally and algebraically consistent and match `deep/s0/worlds.py`.
- `deep/s0/parameters.py`, `deep/s0/sampler.py`, `deep/s0/commands.py`, `deep/s0/worlds.py`: All 68 parameters, bounds, distributions, nominals, inverse-CDF transforms (including `poisson.ppf(0.0)` clamped to `0.0`), feasibility rejection ordering (including `_override_patch_count` applied before feasibility checks), Sobol block sampling, and command clamping match between the refactored `s0` modules and legacy `worlds.py`.
- `param/stage_data.sh`: Manifest generation writes atomically via `.tmp` + `mv`, refuses to overwrite existing manifests, `copy` uses resumable `--partial --append-verify` without `--delete`, and `verify` propagates non-zero exit status from `sha256sum -c`.

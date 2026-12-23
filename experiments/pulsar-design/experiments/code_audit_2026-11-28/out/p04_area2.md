### F1 [MEDIUM] `raw_checks` L2.1 marks round 3 matched-world folders `INVALID` and truncates real errors
- Where: `deep/data/cleaning/raw.py:112-119`, `deep/data/cleaning/raw.py:235-244`
- What happens: `_RawMeasurements._add_part` flags any repeated `episode_record["seed"]` as a `"duplicate world"` problem in `self.problems`. Round 3 collection (brief A.3) deliberately runs matched worlds with each world seed driven by `K = 3` drivers. For 100 matched worlds (`300` episodes, each world seed appearing 3 times across 3 drivers), the 2nd and 3rd episodes per world emit `200` duplicate-world errors, setting `L2.1.status = "FAIL"`, `L2.1.verdict = "INVALID"`, and filling `problems[:40]` with false duplicate-world entries so genuine shape/ordering/missing-json failures after the first 40 are hidden. Depends on unseen collector/check code: only triggers if the round 3 collector records the shared world seed in `part_*.json`'s `episodes[*]["seed"]` and `raw_checks` is run on the round 3 folder (brief C asks for collection checks). Does not affect round 2 training on existing data.
- Evidence:
```python
            elif "seed" in episode_record:
                seed = episode_record["seed"]
                if seed in self.seeds:
                    self.problems.append(
                        f"{directory}: world seed {seed} also in {self.seeds[seed]} "
                        "(duplicate world)"
                    )
                self.seeds[seed] = f"{name}#{episode_record['episode']}"
```
- How to confirm: Run `python -c "from deep.data.cleaning.raw import raw_checks; print(raw_checks(['<round3_collect_dir>'])['L2.1'])"` on a matched-worlds collect folder.
- Confidence: medium

### F2 [MEDIUM] `FeatureBuilder._build` hardcodes uncapped `[age_s, log1p(age_s)]` with no `age_mode` (W5) branch
- Where: `deep/s2/features/batch.py:102-107`
- What happens: While W6 (`config.physics_inputs`) is wired directly into `FeatureBuilder._build`, `config.age` always emits two uncapped channels `[t, log(1 + t)]` with `t = tick_indices * 0.02` (up to `[59.98, 4.11]` on a 60 s stitched sequence) and never reads an `age_mode` option (`capped_12s` -> `log(1 + min(t, 12))` or `none`). If W5 relies on `FeatureBuilder` (and does not override/construct age channels in unseen `config.py`, `streaming.py`, dataset, or model code), `W5` runs with `age_mode="capped_12s"` will silently feed uncapped age features identical to the base config. Depends on unseen `deep/s2/features/config.py`, `streaming.py`, and the round 2 dataset/model code.
- Evidence:
```python
        if config.age:
            tick_indices = backend.float_range(frames.shape[-2], frames)
            age_s = (tick_indices * FRAME_PERIOD_S)[:, None] + 0 * frames[..., :1]
            append(backend.concatenate([age_s, backend.log_one_plus(age_s)]))
        if config.physics_inputs:
            append(physics_inputs(frames, backend))
```
- How to confirm: Check `rg "age_mode" deep/` and inspect whether `FeatureBuilder(FeatureConfig(age=True, ...)).batch(np.zeros((3000, 60)))` caps the age feature at `12.0 s` (`log1p(12) ≈ 2.5649`) or outputs `59.98` / `4.1105` at tick `2999`.
- Confidence: low

### F3 [MEDIUM] `TorchBackend.exponential_moving_sum` executes a Python per-tick loop on GPU (up to 3,000 steps per call)
- Where: `deep/s2/features/backends.py:263-269`
- What happens: On a GPU batch of 8 stitched 60 s sequences (`values.shape == (8, 3000, C)`), `exponential_moving_sum` runs a 3,000-iteration Python `for` loop, dispatching ~9,000 tiny sequential CUDA kernels per EMA call and retaining 3,000 intermediate tensors in `rows` before copying them in `torch.stack(rows, -2)`. This leaves the A100 launch-bound/underutilized and amplifies CPU/CUDA launch contention under 3-way MPS packing. Depends on unseen training/feature-config code: only impacts cluster throughput if `FeatureBuilder.batch_torch` is called inside the training/eval loop with EMA-based feature groups (`run_mean`, `stores`, `events`, or `thin_filter`) enabled; if features are precomputed on CPU via `NumpyBackend` (`scipy.signal.lfilter`) or none of those groups are enabled, this path is not hit.
- Evidence:
```python
    def exponential_moving_sum(self, values: FeatureArray, decay: float) -> FeatureArray:
        running_sum = self._torch.zeros_like(values[..., 0, :])
        rows = []
        for tick_index in range(values.shape[-2]):
            running_sum = decay * running_sum + (1 - decay) * values[..., tick_index, :]
            rows.append(running_sum)
        return self._torch.stack(rows, -2)
```
- How to confirm: Time `TorchBackend(torch.float32, "cuda").exponential_moving_sum(torch.zeros((8, 3000, 32), device="cuda"), 0.99)` vs CPU `lfilter`, and check `rg "batch_torch" deep/` to see if it is called per batch in training.
- Confidence: medium

### F4 [LOW] `episodes.episode_slices` returns `[(0, 0)]` on an empty array, crashing callers with `IndexError`
- Where: `deep/data/episodes.py:216-221` (callers at `deep/data/cleaning/raw.py:161-162`, `deep/data/labels.py:139-142`, `deep/data/bundles.py:117-118`, `deep/data/bundles.py:194-195`)
- What happens: For `episode_ids = np.array([], dtype=np.int64)`, `np.r_[0, np.flatnonzero(np.diff(episode_ids)) + 1, 0]` produces `array([0, 0])`, returning `[(0, 0)]` instead of `[]`. Every caller immediately indexes `epi[start]` (or `row_mask[start]`) and raises `IndexError: index 0 is out of bounds for axis 0 with size 0`. In `raw_checks`, if a collection shard produces a 0-row `part_*.npz` (all episodes in that shard failed with errors), the check crashes instead of accounting for the dropped episodes.
- Evidence:
```python
def episode_slices(episode_ids: NDArray) -> list[tuple[int, int]]:
    """Return half-open row bounds from a (row_count,) integer ID array."""
    boundaries = np.r_[0, np.flatnonzero(np.diff(episode_ids)) + 1, len(episode_ids)]
    return [
        (int(start), int(stop)) for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]
```
- How to confirm: Run `python -c "import numpy as np; from deep.data.episodes import episode_slices; assert episode_slices(np.array([], dtype=np.int64)) == []"`.
- Confidence: high

### F5 [LOW] `bundles.fill_stats` omits per-driver `PhysicsCalibration` when `config.physics=True`
- Where: `deep/data/bundles.py:123-125` (compare `deep/data/bundles.py:180-186`)
- What happens: `_Episode.channels` passes each episode's driver calibration (`data.phys.get(driver_of(data, episode_id), {})`) to `frame_channels`, but `fill_stats` calls `frame_channels(frames, include_commands=config.use_cmd, include_physics=config.physics)` without `calibration`, so it computes mean/std using default `PhysicsCalibration` constants for all drivers. If drivers in `data.phys` have different gains/scales/wheel radius and `config.physics=True`, `RandomFill` and `MeanFill` draw from mismatched statistics. Depends on unseen caller code: `deep/data/bundles.py` is the Phase 1/S1 path and may not be invoked by round 2 S2 training.
- Evidence:
```python
    frames = (data.seen if config.seen == "seen" else data.clean)[row_mask]
    channels = frame_channels(
        frames, include_commands=config.use_cmd, include_physics=config.physics
    )
    return FillStatistics(channels.mean(0), np.maximum(channels.std(0), 1e-6))
```
- How to confirm: Build a `Data` object with a non-default `phys` entry (e.g. `knee_kp=100.0`), run `fill_stats(data, FeatureConfig(physics=True), epi_ids)`, and compare its mean against the mean of `episode.channels(config)` across the same usable rows.
- Confidence: high

### F6 [LOW] `_episode_sequence` slices `time_s` and `actions` to the wrong length when `options.max_ticks < 0`
- Where: `deep/data/sequence_bundles.py:56-68`
- What happens: With two 600-tick episodes (`source_time_s` length 1200) and `max_ticks = -10`: `frames[:-10]` and `truth[:-10]` have length `590`, while `stop_row = episode.start_row + min(600, -10) = episode.start_row - 10`. For episode 0 (`start_row = 0`), `source_time_s[0:-10]` has length `1190` (spilling into episode 1) instead of `590`; for episode 1 (`start_row = 600`), `source_time_s[600:590]` has length `0` instead of `590`. Positive `max_ticks` and `None` are unaffected.
- Evidence:
```python
    if options.max_ticks:
        limit = options.max_ticks
        # Keep the original upper bound even when a caller supplies a
        # negative limit and the slice drops ticks from the end.
        stop_row = episode.start_row + min(len(episode.frames), limit)
        episode = replace(
            episode,
            frames=episode.frames[:limit],
            truth=episode.truth[:limit],
            time_s=episode.source_time_s[episode.start_row : stop_row],
            actions=episode.source_actions[episode.start_row : stop_row],
        )
```
- How to confirm: Call `sequences(data, FeatureConfig(), guess_names, [epi0, epi1], options=SequenceOptions(max_ticks=-10))` on two 600-tick episodes and assert `len(seq["t"]) == len(seq["ch"])` and `len(seq["act"]) == len(seq["ch"])`.
- Confidence: high

### F7 [LOW] `_sequence_inputs` leaves unzeroed post-blowup frame values in `nxt`
- Where: `deep/data/sequence_bundles.py:32-42`
- What happens: When `config.drop_after_fall` is True and `bad_ticks` is non-empty, `_sequence_inputs` zeroes `channels[bad_ticks[0]:]` and `actions[bad_ticks[0]:]` specifically so masked exploding values cannot poison backward passes, but line 41 computes `next_frames` from raw `episode.frames[1:, NEXT_COLS]` without zeroing `next_frames[bad_ticks[0] - 1:]`. If a blowup writes `NaN`/`Inf` at `episode.frames[bad_ticks[0], 3:41]`, `nxt[bad_ticks[0] - 1]` contains `NaN`/`Inf` while `has_nxt[bad_ticks[0] - 1]` is `False`. Depends on unseen training/loss code: only causes NaN gradients if `sequence_bundles` is used AND the next-frame loss uses multiplicative masking (`loss * has_nxt`) rather than `torch.where` or boolean indexing.
- Evidence:
```python
    if config.drop_after_fall and len(bad_ticks):
        # Masked exploding values can still poison the backward pass.
        channels = channels.copy()
        channels[bad_ticks[0] :] = 0.0
        actions = actions.copy()
        actions[bad_ticks[0] :] = 0.0
        valid[bad_ticks[0] :] = False
    ...
    next_frames, has_next = _next_targets(episode.frames, bad_mask, valid)
```
- How to confirm: Pass an episode with `frames[50, 3] = np.nan` and `truth[50, vx] = np.nan` into `sequences(..., FeatureConfig(drop_after_fall=True), ...)` and check `np.isfinite(seq["nxt"]).all()` (returns `False` at tick `49`).
- Confidence: medium

## Checked and fine
- `deep/data/labels.py`: `fall_within` properly censors trailing `horizon_s` ticks on non-fall episodes, censors blowup episodes to `NaN`, and computes labels per-episode (preventing fall labels from leaking across stitched seams); `_recorded_label` M2 uses causal `np.maximum.accumulate`; `push_label` and `use_label` bounds/NaN handling are correct.
- `deep/data/episodes.py`: `load` assigns non-overlapping episode IDs across folders (`directory_index * 10**7`), aligns legacy truth columns with `NaN` padding, lex-sorts rows by `(epi, t)`, enforces consistent driver `phys` across parts, and detects concurrent on-disk modification via `cache_key`; `bad_tick_mask` and `first_bad` correctly flag falls, non-finite velocities, and `|v| > 20 m/s`.
- `deep/data/bundles.py`: `_next_targets` aligns `t -> t+1` without off-by-one error and sets `has_next=False` on the final tick and immediately before any bad tick; `_episode_fill` seeds `RandomFill` deterministically per episode ID; `_episode_features` drops post-bad ticks consistently.
- `deep/data/sequence_bundles.py`: derives `labels` and `event_tags` before `max_ticks` truncation so future fall horizons are not falsely censored when `max_ticks > 0`.
- `deep/data/cleaning/report.py` & `rules.py`: `prefix_copies` checks cross-split overlap and hashes test keys; `accounting` quartile binning and `USABLE_MIN` cells are consistent; `world_rules` units/formulas (`cmd_delay_ms`, `obs_delay_ms`, `motor`, `payload_z`) and `sign_check` Spearman logic are sound.
- `deep/s2/features/array_backend.py` & `backends.py`: `shift_ticks` is strictly causal (zero-pads prefix, never reads future ticks); `NumpyBackend` and `TorchBackend` match numerically across all ops including `exponential_moving_sum` (`y[t] = decay * y[t-1] + (1 - decay) * x[t]`).
- `deep/s2/features/batch.py` & `calibration.py`: `FeatureNormaliser.fit` excludes filled entries via `NaN`, floors `std` at `1e-6`, and `normalise` zeroes masked fill positions; `FeatureCalibration.from_saved` merges defaults/sidecar constants and stacks per-episode batch calibrations cleanly.

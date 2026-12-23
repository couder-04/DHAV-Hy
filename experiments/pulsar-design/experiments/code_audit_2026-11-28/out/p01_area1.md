No HIGH-severity bugs were found in the pasted Area 1 data-collection files. Below are the MEDIUM and LOW issues identified, noting where verification depends on unseen files.

### F1 [MEDIUM] Unbounded BLAS/OMP/interop threads across 32 forked collector workers (depends on launcher env)
- Where: `deep/data/collection/cli.py:19`, `deep/data/collection/cli.py:98`, `deep/data/collection/cli.py:300`
- What happens: `cli.py` imports `numpy` and runs `WorldSampler`, `np.savez_compressed`, and `plots.plot_worlds` in the parent process before spawning `worker_count` (32) workers with `get_context("fork")`, and inside each worker only calls `torch.set_num_threads(1)`. It does not set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, or `torch.set_num_interop_threads(1)`. On a 48-CPU node running 32 collection workers alongside GPU training loaders, unless the unseen job launcher script exports thread caps before starting `deep.data.collect`, NumPy/OpenBLAS/MKL calls in 32 forked workers can spawn up to `32 x 48 = 1536` threads (and forking after parent NumPy/matplotlib calls risks OpenBLAS thread-pool stalls), risking loader starvation below the 70% training-speed target. Additionally, `cli.py:338-340` calls `episodes.load([str(config.output_dir)])` in one process at the end of collection to plot, which can spike RAM near the 85% node cap on large runs (exact footprint depends on unseen `deep/data/episodes.py`).
- Evidence:
```python
# cli.py:19, 98, 300
import numpy as np
...
    torch.set_num_threads(1)
...
    with ProcessPoolExecutor(worker_count, mp_context=get_context("fork")) as pool:
```
- How to confirm: Check the running worker processes' environment and thread counts on the node: `ps -eLf | grep -E 'deep\.data\.collect|python' | wc -l` and `tr '\0' '\n' < /proc/<worker_pid>/environ | grep -E 'OMP|BLAS|MKL'`.
- Confidence: high (missing in `cli.py`); medium on runtime impact (depends on unseen job launcher env).

### F2 [MEDIUM] Systematic per-episode failures are swallowed and exit with code 0
- Where: `deep/data/collection/cli.py:124-152`, `deep/data/collection/cli.py:300-341`
- What happens: `_record_episode` catches every `Exception` raised by `runner.run()`, writes an `"error"` metadata entry, prints a single line, and returns normally. `worker()` returns its index without tracking dropped-episode counts, so `_run_workers` gets `failed_count == 0`. For example, if a bad config or scene/driver error drops 90% (or 100%) of episodes, `main()` prints no dropped-episode summary and exits with status 0 (for 100% failure, unless unseen `deep/data/episodes.py` / `deep/s2/plots.py` happens to raise on an empty dataset).
- Evidence:
```python
# cli.py:132-149, 341-342
    except Exception as error:
        recording.truncate(first_tick)
        ...
        recording.episodes.append({"episode": episode_index, "error": ...})
...
    if failed_count:
        sys.exit(3)
```
- How to confirm: Run `deep.data.collect` with a forced episode failure (e.g., `--patch-changes 999` on `--duration 12`, which raises `ValueError` in `EpisodeWorld.use_timed_patches`) and check `$?` plus `"error"` counts in `part_*.json`.
- Confidence: high.

### F3 [MEDIUM] Exciting segments have fixed identical timestamps in every episode, may silently omit `STANDSTILL` in 12 s runs, and use an `ACTION_STEP` below `ACTION_STEP_THRESHOLD`
- Where: `deep/data/collection/excitation.py:29-35`, `deep/data/collection/excitation.py:57-68`, `deep/data/collection/episode_truth.py:19,101-103`
- What happens:
  1. `ExcitingSegments.active(elapsed_s)` takes no RNG, so every non-probe episode gets the exact same segment order (`HARD_BRAKE`, `WHEEL_SPIN`, `ACTION_STEP`, `STANDSTILL`) at identical episode timestamps `slot_index * UNIFORM_HOLD_RANGE_S[0]`. Models receiving episode age (`age_mode`) can correlate excitation events with fixed wall-clock times.
  2. `STANDSTILL` is slot 4 (`end_s = 4 * interval_s + 1.5`) and requires `end_s <= duration_s`. For `duration_s = 12.0`, if `UNIFORM_HOLD_RANGE_S[0] > 2.625` s (in unseen `deep/s0/commands.py`), `STANDSTILL` never fires in any 12 s episode (e.g., `interval_s = 3.0` -> `end_s = 13.5 > 12.0` -> returns `NONE`), because `__post_init__` only checks each duration against `interval_s`, not episode duration.
  3. `placeholder_action_step = 0.3` (`excitation.py:34`) is smaller than `ACTION_STEP_THRESHOLD = 0.5` (`episode_truth.py:19`), so `ACTION_STEP` alone does not set the `event_action_step` truth column (unless the policy/OU noise adds another `> 0.2` on the same tick).
- Evidence:
```python
# excitation.py:29, 34, 60-68
    placeholder_interval_s: float = UNIFORM_HOLD_RANGE_S[0]
    placeholder_action_step: float = 0.3
...
        slot_index = int(elapsed_s // interval_s)
        if slot_index == 0:
            return ExcitingSegment.NONE
        segment = self._segment_order[(slot_index - 1) % len(self._segment_order)]
        end_s = slot_index * interval_s + self._durations_s[segment]
        if elapsed_s < end_s <= self.duration_s:
            return segment
        return ExcitingSegment.NONE
```
- How to confirm: Run `python -c "from deep.data.collection.excitation import ExcitingSegments, ExcitingSegmentOptions; e = ExcitingSegments(ExcitingSegmentOptions(), 12.0); print({e.active(i * 0.02) for i in range(600)})"` and verify whether `ExcitingSegment.STANDSTILL` appears.
- Confidence: high for points 1 and 3; medium for point 2 (depends on `UNIFORM_HOLD_RANGE_S[0]` in unseen `deep/s0/commands.py`).

### F4 [LOW] Carried `bus_sag_end_factor` is captured before `update_sag`, creating a 1-tick lag at matched seams
- Where: `deep/data/collection/episode_runner.py:219-222`
- What happens: On the final tick `T-1` of episode `m`, `self._bus_sag_end_factor = self._actuator.sag` runs before `self._actuator.update_sag(...)`. Thus it records the sag from tick `T-2`'s power draw (already stored in `truth[T-1]["bus_sag"]`) and discards the post-tick-`T-1` sag that would apply to tick `T` (= tick 0 of episode `m+1`). For example, if tick `T-2` drew 0 W (`sag = 1.0`) and tick `T-1` drew high motoring power (`update_sag` -> `sag = 0.92`), episode `m+1` starts with `initial_bus_sag_factor = 1.0` instead of `0.92`. Impact is small because tick 0 of episode `m+1` immediately recomputes `sag` via `update_sag` (and this ordering may be intentional if a test asserts `ep_m.truth[-1]["bus_sag"] == ep_{m+1}.truth[0]["bus_sag"]`).
- Evidence:
```python
# episode_runner.py:219-222
        assert self._actuator is not None
        if self.config.is_carry_robot_values_enabled:
            self._bus_sag_end_factor = self._actuator.sag
        self._actuator.update_sag(joint_torque_nm, self._scene.joint_speed_rad_s())
```
- How to confirm: In a unit test with `--matched-worlds 2 --carry-robot-values`, apply nonzero torque/speed on the final tick of episode 0 and compare `runner._actuator.sag` after `run()` against `metadata["bus_sag_end_factor"]`.
- Confidence: high.

### F5 [LOW] `Sensors` and `Delays` reuse the shared `world_seed` RNG across matched episodes (depends on `sensor_wrapper.py`)
- Where: `deep/data/collection/episode_runner.py:117`, `deep/data/collection/episode_runner.py:147-148`
- What happens: For `--matched-worlds K`, `command_rng` and `action_noise_rng` are seeded from `episode_seed`, but `Sensors` and `Delays` receive `self._rng` seeded from the shared `world_parameters["seed"]`. Because `scene_xml`, `Sensors.__init__`, `Delays.__init__`, and `EpisodeWorld.__init__` consume identical RNG draws for all `K` episodes in a `world_group`, all `K` matched episodes enter tick 0 with identical `self._rng` state. If `Sensors.__call__` or `Delays` draws per-tick sensor noise, dropouts, or delay jitter from `self._rng` (cannot verify without unseen `deep/data/collection/sensor_wrapper.py`), all `K` drivers on a matched world receive identical per-tick noise/dropout/jitter realizations rather than independent ones.
- Evidence:
```python
# episode_runner.py:117, 147-148
        self._rng = np.random.default_rng(int(world_parameters["seed"]))
...
        self._sensors = Sensors(self._parameters, self._rng, self._period_s)
        self._delays = Delays(self._parameters, self._rng, self._period_s)
```
- How to confirm: Inspect `deep/data/collection/sensor_wrapper.py` to see whether `Sensors.__call__` / `Delays.action` draw per-tick randomness from the passed `rng`, or compare `seen - clean` on tick 0 across two matched episodes with the same `world_group`.
- Confidence: medium (depends on unseen `sensor_wrapper.py`).

## Checked and fine
- `action_noise.py`: exact stationary OU discretization (`exp(-dt/tau)`, `sigma * sqrt(-expm1(-2*dt/tau))`, stationary `N(0, sigma)` init, defaults `sigma=0.1`, `tau=0.2 s`).
- `actuators.py`: `leg_curve` and `measured_limits` motoring/braking signs, 2:1 knee torque/speed scaling, live `effort`/`v_nl` lookup for bus sag, and `EpisodeActuator.configure`/`restore`/`nominal_limits` cleanup.
- `episode_plan.py`: `world_count` divisibility check, `expand_matched_worlds` distinct driver rotation, `worker_episode_indices` keeping whole matched groups intact on one worker without overlap or gaps, and separated `command_rng`/`action_noise_rng` streams.
- `episode_parts.py` & `cli.py:atomic_write`: atomic `.tmp` + `os.replace` writes with `.json` published before `.npz`, per-worker filenames avoiding parallel overwrite, array copying on `append`, and `truncate(first_tick)` rollback on failed episodes.
- `episode_truth.py`: right-hand-rule wheel slip sign (`xaxis x terrain_normal`), terrain slope/side-slope projections, contact friction ratio (`hypot(ft1, ft2) / |fn|`), NaN-safe torque ratio/headroom and low-clearance checks, resistance formula, and unit conversions (`obs_delay_ms`, `payload_z` zeroing when `payload_kg <= 0`).
- `episode_world.py` & `scene.py`: MuJoCo `mj_setConst` after mass/inertia/joint edits, push impulse `m * dv / 0.1`, aerodynamic drag and wheel adhesion force signs, alternating-sign timed patch updates aligned with `next_tick_index`, and policy reset / `EpisodeRunner` history isolation between episodes.

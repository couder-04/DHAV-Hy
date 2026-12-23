### F1 [MEDIUM] Constant-head variance check in `head_masks` is defeated by `float32` rounding and one-pass cancellation
- Where: `deep/data/cleaning/masks.py:60-70`
- What happens: `truth` and `derived` are stored as `np.float32` (`deep/data/pack/format.py:25,30`). Unless `head_label` (in unseen `deep/data/analysis/information.py`) upcasts to `float64`, `label_values` stays `float32`, so both `label_values.sum()` and `(label_values**2).sum()` execute in `float32` before converting to Python `float`, and variance is then computed with the uncentered formula `E[X^2] - E[X]^2` against a tight threshold of `1e-12 * max(1.0, mean**2)`. Because `float32` squaring and summation have relative error `~1e-7` (five orders of magnitude above `1e-12`), the check can fail in both directions:
  - Constant head escapes masking: for 512 ticks all equal to `np.float32(0.02)` (`0.019999999552965164`), `float32(x**2) = 0.00039999998989515007` while `float64(x)**2 = 0.0003999999821186066`, yielding `squared_sum / count - (value_sum / count)**2 = +7.78e-12 > 1e-12` (and for `np.float32(1.3)`, `+6.20e-8 > 1.69e-12`), so a dead/constant head is not masked.
  - Non-constant head falsely masked: for a varying head with large mean and small spread (e.g., `mean = 50.0`, `std = 0.005`, true variance `2.5e-5`), `float32` summation of 600 ticks of `x**2 ~ 2500` has per-tick rounding error `~2e-4`, which can flip `squared_sum / count - (value_sum / count)**2` negative (`<= 2.5e-9`) and mask a live head as constant.
- Evidence:
```python
            totals[2] += float(label_values.sum())
            totals[3] += float((label_values**2).sum())
...
        elif targets.HEAD_BY_NAME[head_name].kind == "gauss" and squared_sum / count - (
            value_sum / count
        ) ** 2 <= 1e-12 * max(1.0, (value_sum / count) ** 2):
            add(head_name, "train_rows", f"constant on {count} training rows")
```
- How to confirm: `python -c "import numpy as np; v = np.full(512, np.float32(0.02)); s, s2 = float(v.sum()), float((v**2).sum()); var = s2/512 - (s/512)**2; print(var, var <= 1e-12 * max(1.0, (s/512)**2))"` (and check `head_label` dtype in `deep/data/analysis/information.py`; if it returns `float64`, only extreme `std/|mean| < 1e-8` is affected).
- Confidence: medium (exact `float32` failure depends on unseen `head_label` in `deep/data/analysis/information.py` returning `float32` without casting to `float64`).

### F2 [MEDIUM] `NaN` in `tick_s` or `t` silently passes the `clocks` check and hides clock jumps in the same episode
- Where: `deep/data/cleaning/measurements.py:151-186` (evaluated in `deep/data/cleaning/checks.py:95-102`)
- What happens: `_measure_clock` computes `max_t_vs_tick`, `max_dt_vs_tick`, and `max_tag_vs_t` with `np.max` (which propagates `NaN`), then updates the running maximum with `if deviation_s > self.clock_errors[key]:`. In Python, `nan > x` is always `False`, so any `NaN` causes the episode's clock error to be silently ignored instead of failing the check. Worked example: a 600-tick episode has a 1.0 s timestamp jump at tick 10 (`t[10] - t[9] = 1.02` vs `tick_s = 0.02`) and a single `NaN` at `truth[500, tick_s]`.
  - `L2.4` (`measurements.py:109`) checks only `np.isinf(truth)`, not `np.isnan`, so it passes.
  - `L2.2` (`measurements.py:126`) and `max_period_vs_tick` (`measurements.py:173`) use `np.nanmax`, skipping tick 500, so they pass.
  - `L2.5` (`measurements.py:189`) checks `events[:, 0]` against `t - t[0]`, which is finite, so `nonfinite_age == 0` and it passes.
  - `_measure_clock`: `np.diff(time_s) - truth[:-1, tick_s]` contains both `1.0` (at index 9) and `NaN` (at index 500), so `np.max(...)` returns `nan`; `nan > 0.0` is `False`; `self.clock_errors["max_dt_vs_tick"]` stays `0.0`, and `checks.py:96-99` reports `"clocks": {"status": "pass"}`.
- Evidence:
```python
                        np.max(
                            np.abs(
                                np.diff(time_s)
                                - truth[:-1, targets.RECORDED_COLUMN_BY_NAME["tick_s"]]
                            )
                        )
...
            for key, deviation_s in zip(
                ("max_t_vs_tick", "max_dt_vs_tick", "max_tag_vs_t", "max_period_vs_tick"),
                deviations_s,
                strict=False,
            ):
                if deviation_s > self.clock_errors[key]:
                    self.clock_errors[key] = deviation_s
```
- How to confirm: Run `packed_checks` on a synthetic 1-episode pack where `t[10:] += 1.0`, `events[:, 0]` is recomputed from `t`, and `truth[500, tick_s_col] = np.nan`; inspect `report["clocks"]` (reports `status == "pass"` and `max_dt_vs_tick == 0.0`).
- Confidence: high (for `max_dt_vs_tick` and `max_tag_vs_t` directly from the pasted code; `max_t_vs_tick` also depends on unseen `labels._clock_s` propagating `NaN`).

## Checked and fine
- Split leakage & world grouping (`deep/data/split/groups.py`, `builder.py`): transitive union-find by both `seed` (including `seed == 0`) and `world_id` (excluding `driver`) keeps all matched worlds in one group; groups never cross `train`/`val_fit`/`val_score`/`test`; any non-heldout episode sharing a world group with `heldout_driver` is moved to `excluded` rather than training/val/test.
- Sealed test isolation (`deep/data/split/builder.py`, `deep/data/pack/writer.py`, `view.py`): test episode keys are stored only as SHA-256 hashes, excluded from `world_group`/`world_seed`, written to a separate `test_sealed` shard, and blocked by `open_packed` (which rejects `test` and non-`main` shards).
- Pack integrity & atomic writes (`deep/data/pack/format.py`, `shard.py`, `writer.py`, `cli.py`, `deep/data/split/cli.py`, `deep/data/cleaning/cli.py`): memmaps and `.npy`/JSON outputs use `.tmp` + `os.replace`, `manifest.json` is written last after SHA-256 hashing all arrays, and `split`/`clean` CLIs use `TemporaryDirectory` + `os.link` so existing files are not clobbered.
- Pack/view indexing & driver remapping (`deep/data/pack/writer.py`, `view.py`): `epi_offsets`, `rows()`, `row_episode()`, `world_epi`, and global driver remapping (`driver` vs `driver_local`, `phys` calibration map) align consistently across multi-folder packs and subset views; `open_packed` memory-maps row arrays read-only (`mmap_mode="r"`).
- Episode ordering & cleaning filters (`deep/data/split/keys.py`, `deep/data/cleaning/filters.py`): `np.lexsort((time_s, episode_ids))` sorts episodes and ticks deterministically; `row_ok` excludes post-cut ticks and pre-cut nonfinite `seen`/`clean`/`act` rows; `train_rows` additionally excludes entire `blowup` training episodes, and filter counts partition `rows_view` cleanly.
- CLI exit codes (`deep/data/pack/cli.py`, `deep/data/split/cli.py`, `deep/data/cleaning/cli.py`): errors and `FAIL` verdicts return non-zero exit codes, and `warn` vs `FAIL` propagation between `DRAW` and `D1` preserves failures.

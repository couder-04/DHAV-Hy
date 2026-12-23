### F1 [MEDIUM] `StitchedSampler._sequence_end` rounds durations up past `target_s`, eliminating 24 s sequences, shifting mean length from 42 s to 48 s, and exceeding 60 s for < 12 s episodes
- Where: `deep/training/stitched_sampler.py:40-48`
- What happens: `target_s` is drawn from `U[24, 60)` and episodes are appended while `duration_s < target_s`. Because episodes are added whole and the loop only stops once `duration_s >= target_s`, it always rounds **up** to the next episode boundary:
  - Worked example 1 (exact 12.0 s episodes, `min_length_s=24.0`, `max_length_s=60.0`): for `target_s = 24.5`, 2 episodes give `duration_s = 24.0 < 24.5`, so a 3rd episode is added → **36.0 s**. Every draw in `(24, 36]`, `(36, 48]`, `(48, 60)` produces 3, 4, or 5 episodes respectively. 2-episode (24 s) sequences occur with probability 0; mean sequence length is **48.0 s** (4.0 episodes) instead of **42.0 s** (3.5 episodes), increasing per-update compute/padding by ~14%.
  - Worked example 2 (slightly shorter episodes, e.g. five 11.8 s episodes summing to 59.0 s when `tick_s < 0.02` or episode length < 600 ticks): for `target_s = 59.5`, `59.0 < 59.5` appends a **6th episode → 70.8 s**, overshooting `max_length_s = 60.0` (and landing outside the brief's `48-60 s` scoring slice).
- Evidence:
```python
        target_s = rng.uniform(self.settings.min_length_s, self.settings.max_length_s)
        duration_s = 0.0
        position = start
        while duration_s < target_s and (stop is None or position < stop):
            duration_s += self.durations_s[self._episode_at(position)]
            position += 1
        return position
```
- How to confirm:
```bash
python -c "import numpy as np; from deep.training.run_config import StitchSettings; from deep.training.stitched_sampler import StitchedSampler; s = StitchedSampler(np.full(1000, 12.0), 0, StitchSettings(True, 24.0, 60.0, 12.0, 8, None, 0, True)); lens = [len(seq.episode_indices)*12 for u in range(200) for seq in s.batch_at(u)]; print({k: lens.count(k) for k in sorted(set(lens))}, 'mean:', np.mean(lens))"
```
- Confidence: high

### F2 [HIGH] `RunTrainer` never re-enables `model.train()` after `head_eval` in `_log()`, risking silent disabling of W9 dropout after the first log step (depends on unseen `deep/training/prediction.py:head_eval`)
- Where: `deep/training/trainer.py:327-336` and `deep/training/trainer_logging.py:46-50`
- What happens: `RunTrainer.train()` calls `self.model.train()` once before the training loop and never again. On every `log_every` update, `_log()` calls `_log_record()` → `head_eval(self.model, self.fit_store, self.fit_members, settings["precision"])`. Neither `trainer.py` nor `trainer_logging.py` toggles `eval()`/`train()` around `head_eval`. Because `deep/training/prediction.py` is not in the pasted files, there are two failure modes depending on `head_eval`'s implementation:
  - If `head_eval` calls `model.eval()` without restoring `model.training` (matching the pattern in `deep/training/stitched_prediction.py:66`), then on update `log_every` (e.g., update 500 of 69,660), `model.training` flips to `False` permanently. Every subsequent `model.dropout_mask(...)` call in W9 runs with `self.training == False`, silently turning W9 into a no-op for ~99% of training (earlier round-1/golden runs had no dropout, so nothing would have caught this).
  - Conversely, if `head_eval` does not call `model.eval()`, `val_fit` evaluation and `best.pt` selection run in `train()` mode with W9 dropout active.
  - Only if `head_eval` saves `was_training = model.training`, calls `model.eval()`, and restores `model.train(was_training)` is this safe.
- Evidence:
```python
# deep/training/trainer.py:327-336
        self.model.train()
        while self.update < self.update_count:
            ...
            self._step(batch_table)
            is_log_step = self.update % self.settings["log_every"] == 0
            if is_log_step or self.update == self.update_count:
                self._log()
            self._checkpoint_if_due()
        self.model.eval()

# deep/training/trainer_logging.py:46-50
        if len(self.fit_members):
            loss_sum, count = head_eval(
                self.model, self.fit_store, self.fit_members, settings["precision"]
            )
```
- How to confirm:
```bash
python -c "import inspect; from deep.training.prediction import head_eval; print(inspect.getsource(head_eval))"
```
- Confidence: medium (depends on unseen `deep/training/prediction.py:head_eval`)

### F3 [LOW] Resuming from a mid-interval checkpoint inflates the next logged `loss`, `nll`, `ce`, and `grad_norm` in `metrics.jsonl`
- Where: `deep/training/trainer.py:143`, `deep/training/trainer.py:211`, `deep/training/trainer.py:224-238`, and `deep/training/trainer_logging.py:52-57`
- What happens: `_snapshot()` saves the partial log-interval sums `self.acc` (`nll`, `ce`, `gn`), and `_restore()` reloads them, but `self.update_at_log` is never saved in `_snapshot()` and is unconditionally reset to `self.update` in `__init__`. On the next log step after a resume from a time-based checkpoint (`ckpt_every_s = 300`), `_log_record()` divides the full-interval sum by only the post-resume update count.
  - Worked example: `log_every = 1000`. Last log at update 1000 (`acc = 0`). Checkpoint saved at update 1900 (`acc` holds 900 updates' sum). Run restarts at update 1900 (`acc` restored with 900 updates; `update_at_log` set to 1900). At update 2000, `acc` holds 1000 updates' sum, but `interval_updates = 2000 - 1900 = 100`, so logged `nll`, `ce`, `loss`, and `grad_norm` are **10x too large** (weights, optimizer state, `val_fit_score`, and predictions are unaffected).
- Evidence:
```python
# deep/training/trainer.py:138-143
        if self.state is not None:
            self._restore(self.state, slot)
        trim_metrics(self.out / "metrics.jsonl", self.update)
        self.n_saves = 0 if self.state is None else int(self.state.get("n_saves", 0))
        self.time_at_checkpoint = self.time_at_log = time.time()
        self.update_at_log = self.update

# deep/training/trainer_logging.py:52-57
        interval_updates = max(self.update - self.update_at_log, 1)
        nll, ce, grad_norm = (
            values[0] / interval_updates,
            values[1] / interval_updates,
            values[2] / interval_updates,
        )
```
- How to confirm: Run a trainer with `log_every=10`, `ckpt_every=9`, `_kill_at=9`, resume to update 10, and compare `metrics.jsonl` `loss` at update 10 (~10x higher) against an uninterrupted run.
- Confidence: high

### F4 [LOW] `StitchedSampler._sequence_end` collides with `EpisodeSampler.order` on the same `[seed, k]` RNG seed
- Where: `deep/training/stitched_sampler.py:41` and `deep/training/sampler.py:28`
- What happens: Both `EpisodeSampler.order(epoch)` and `StitchedSampler._sequence_end(sequence_id)` initialize `np.random.default_rng([seed, k])` with no domain tag. Whenever `sequence_id == epoch` (notably `k = 0`, including validation), the exact same initial PCG64 stream generates both `target_s` for sequence `k` and the permutation for epoch `k` (e.g. `target_s` of sequence 0 and the first Fisher–Yates draw of epoch 0 come from the same 64-bit output). Seeds 0, 1, and 2 remain mutually independent, so impact is negligible, but adding a distinct domain tag (e.g. `[seed, 1, sequence_id]`) avoids the coupling.
- Evidence:
```python
# deep/training/sampler.py:28
            self._orders[epoch] = np.random.default_rng([self.seed, epoch]).permutation(self.n)
# deep/training/stitched_sampler.py:41
        rng = np.random.default_rng([self.episodes.seed, sequence_id])
```
- How to confirm:
```bash
python -c "import numpy as np; print(np.random.default_rng([0, 0]).bit_generator.random_raw() == np.random.default_rng([0, 0]).bit_generator.random_raw())"
```
- Confidence: high

## Checked and fine
- **Padding and loss/adversary masking in stitched batching** (`stitched_batch.py`, `stitched_training.py`, `store.py`): padding is placed strictly at the end of each sequence, maps to `store.pad_row` (mean inputs, NaN labels, 0.0 tick period), and sets `drivers = -1` via `NO_EPISODE`, so padded ticks cannot affect causal states of real ticks or enter NLL/CE/driver losses.
- **Exact gradient accumulation across chunks and micro-batches** (`stitched_training.py:55-112`): every chunk and micro-batch normalizes NLL by logical-batch `gauss_count`, CE by `bern_count`, and W7 `driver_loss` by logical-batch `tick_count`, summing to the exact full-batch mean gradient; `dropout_mask` (W9) is drawn once per sequence and shared across all its chunks.
- **Stitched validation alignment and metadata** (`stitched_prediction.py`, `stitched_sequence.py`): `validation_sequences()` traverses epoch 0 once without duplicating episodes; `sequence_rows` computes per-episode `seam_age_s = t - t[0]` and cumulative `sequence_time_s`; `predict_stitched` slices outputs back per episode and applies the same `prediction_mask` to both predictions and stitched metadata; `ROBOT_VALUE_

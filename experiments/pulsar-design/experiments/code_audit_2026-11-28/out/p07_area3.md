### F1 [HIGH] W1 and W3 leak `clock.periods_s` into store decay; if populated from ground-truth `tick_s`, this leaks a hidden target head
- Where: `deep/s2/networks/tcn.py:178-181`, `deep/s2/networks/store_updates.py:81-84`
- What happens: `TCN.trunk_chunk` passes `clock.periods_s` into `self.store.updated_chunk`, where `evidence_sums` computes `keep = torch.exp(-periods_s.unsqueeze(-1) / settings.leak_s)`. Unlike `fades_chunk` (`tcn.py:170`) and `Tokens._encode` (`tokens.py:72`), which use nominal `TICK_PERIOD_S`, `store_updates.py:83` explicitly requires *"recorded tick periods"* (`periods_s: Tensor | None`). However, `tick_s` is one of the 53 hidden robot target heads S2 predicts from the 60-number frames only (`CONSTANT_HEADS` in `store_updates.py:26`, D30, W8). If `clock.periods_s` carries the episode's true `tick_s` rather than constant `0.02`, the leaky store features (`1/sqrt(P)`, `log(P)`) encode `tick_s` noiselessly. Worked example: in W3 (`fast_s = 2.0 s`) with constant store weight `w = 1.0`, steady-state precision is `P = 1 / (1 - exp(-tick_s / 2.0))`: `tick_s = 0.018 s -> P = 111.6 (log P = 4.715)` vs `tick_s = 0.022 s -> P = 91.4 (log P = 4.515)`, leaking `tick_s` into `self.fuse` and all heads. *(Depends on unseen `deep/s2/networks/chunk.py` and the dataloader: no leak if `clock.periods_s` is constant `0.02` or an observed input channel.)*
- Evidence:
  ```python
  # deep/s2/networks/tcn.py:178-181
  if self.store.has_updated_rule:
      reading, updated_evidence = self.store.updated_chunk(
          features, state.updated_evidence, clock.periods_s
      )
  ```
  ```python
  # deep/s2/networks/store_updates.py:81-84
  if settings.leak_s is not None:
      if periods_s is None:
          raise ValueError("recorded tick periods are required for store decay")
      keep = torch.exp(-periods_s.unsqueeze(-1) / settings.leak_s)
  ```
- How to confirm: Inspect how `ChunkClock.periods_s` is populated in `deep/s2/networks/chunk.py` and the training/eval loops; verify whether `periods_s` equals the `tick_s` label column or constant `0.02`, and compare `tick_s` head gain on W1/W3 vs `tcn_store` base.
- Confidence: medium

### F2 [HIGH] `TCN.trunk_step` passes `periods_s=None` (and `TCN.trunk` omits `periods_s`), crashing W1/W3 streaming or silently mismatching chunked decay
- Where: `deep/s2/networks/tcn.py:140-145`, `deep/s2/networks/tcn.py:100-101`, `deep/s2/networks/store_updates.py:81-84`
- What happens: `TCN.trunk_chunk` supplies `clock.periods_s` to `self.store.updated_chunk`, but `TCN.trunk_step` hardcodes `None` as the third argument and `TCN.trunk` calls `self.store(features)` without `periods_s`. Whenever W1 (`store_leak_s`) or W3 (`store_fast_s`) is active, `evidence_sums` requires `periods_s is not None`. Worked example: running streaming parity (`ARCHS["tcn_store"].requires_parity = True` in `registry.py:34`) or B3 fill item 4 (streaming finished checkpoints over 60 s stitched `val_score`) on a W1 or W3 `tcn_store` model calls `trunk_step` -> `updated_chunk(..., None)`:
  - If unseen `EvidenceStore.updated_chunk` forwards `None` to `evidence_sums`, it immediately raises `ValueError: recorded tick periods are required for store decay`.
  - If unseen `EvidenceStore.updated_chunk` substitutes constant `0.02 s` when `periods_s is None`, streaming/unstitched inference uses `exp(-0.02 / tau)` while chunked training/eval uses `exp(-clock.periods_s / tau)`, silently diverging whenever `tick_s != 0.02` (e.g., at `tick_s = 0.022 s`, `tau = 2 s`, over 600 ticks: `exp(-600 * 0.02 / 2) = 2.48e-3` vs `exp(-600 * 0.022 / 2) = 1.36e-3`). *(Exact failure mode depends on unseen `deep/s2/networks/evidence.py`.)*
- Evidence:
  ```python
  # deep/s2/networks/tcn.py:140-145
  if self.store is not None:
      if self.store.has_updated_rule:
          reading, updated_evidence = self.store.updated_chunk(
              features.unsqueeze(1), state.updated_evidence, None
          )
          reading = reading.squeeze(1)
  ```
  ```python
  # deep/s2/networks/tcn.py:100-101
  if self.store is not None:
      return self._fuse(parts, self.store(features))
  ```
- How to confirm: Build `TCNStore` with `store_leak_s=12.0` (W1) or `store_fast_s=2.0` (W3) and run `model.trunk_step(x[:, 0], model.zero_state(B, x), 0)` and `model.trunk(x)` against `model.trunk_chunk(x, state, clock)` (including with `clock.periods_s != 0.02`).
- Confidence: high

### F3 [MEDIUM] W1 cannot be scoped to ground heads without W4, and even with W4 three of the seven `GROUND_HEADS` never receive a store
- Where: `deep/s2/networks/store_updates.py:14-28`, `deep/s2/networks/store_updates.py:48-58`, `deep/s2/networks/tcn.py:61-65`, `deep/s2/networks/tcn.py:207-215`
- What happens: The brief specifies W1 as store leak `lam = e^(-dt / 12 s)` *on stores feeding ground heads (`grip, rolling, resistance, sinkage, slope, side_slope, stickiness`)*, with switches run one per run in round 2 (`tcn_store + W1` without W4). When `store_per_constant` (W4) is off, `store_head_indices(config)` returns `{}` (`store_names = []`), and `StoreUpdates.from_options` rejects `store_leak_scope="ground_heads"` with `ValueError`. Worked example:
  1. `tcn_store` + W1 alone (`store_per_constant=False`, `store_leak_s=12.0`): `store_leak_scope="ground_heads"` raises `ValueError("net.store_leak_scope must be all, or ground_heads with W4")`; `store_leak_scope="all"` sets `leak_columns=()` and leaks all 16 shared stores, decaying robot-constant evidence (`payload`, `motor`, `battery_r`, `cmd_delay_ms`, `obs_delay_ms`, `tick_s`, `air_drag`) alongside ground heads. *(Which happens depends on the unseen round 2 W1 config.)*
  2. Even with W4 enabled (`store_per_constant=True`) + `store_leak_scope="ground_heads"`, `store_head_indices` filters by `CONSTANT_HEADS`, which omits `sinkage`, `slope`, and `side_slope`; those three entries in `GROUND_HEADS` can never match `store_names` and receive neither a dedicated store nor ground-head store leak.
- Evidence:
  ```python
  # deep/s2/networks/store_updates.py:28, 50-57
  GROUND_HEADS = ("grip", "rolling", "resistance", "sinkage", "slope", "side_slope", "stickiness")
  ...
  scope = extra.get("store_leak_scope", "all")
  if scope not in ("all", "ground_heads") or (scope == "ground_heads" and not store_names):
      raise ValueError("net.store_leak_scope must be all, or ground_heads with W4")
  ...
  tuple(name in GROUND_HEADS for name in store_names) if scope == "ground_heads" else (),
  ```
  ```python
  # deep/s2/networks/tcn.py:61-65
  store_heads = store_head_indices(config) if store_count else {}
  store_names = list(store_heads)
  ...
  settings = StoreUpdates.from_options(config.extra, store_names)
  ```
- How to confirm: Check `store_leak_scope` in the round 2 W1 config for `tcn_store`, and evaluate `set(GROUND_HEADS) - set(CONSTANT_HEADS)` (`{'sinkage', 'slope', 'side_slope'}`).
- Confidence: high

### F4 [MEDIUM] `Tokens` (`tok`) does not implement `supports_chunks` / `trunk_chunk`, risking D29 violation, OOM, or failure in B3 fill item 2
- Where: `deep/s2/networks/tokens.py:32-112` (contrast `deep/s2/networks/tcn.py:152-190`)
- What happens: Brief B3 fill item 2 runs `tok` (base only, 3 seeds) on stitched 24–60 s sequences, which under D29 require 12 s truncated BPTT chunks with detached state carried across chunks. `Tokens` defines only `trunk`, `zero_state`, and `trunk_step`—it never overrides `supports_chunks` or implements `trunk_chunk`. Worked example: on a stitched batch of 8 sequences x 60 s (3000 ticks), depending on how unseen `deep/s2/networks/base.py` and the stitched trainer handle `supports_chunks == False`:
  - If chunked training requires `supports_chunks`, `tok` fails on launch.
  - If it falls back to whole-sequence `Tokens.trunk(channels)`, backprop is untruncated (violating D29) and `Tokens.trunk` flattens `8 * 3000 = 24,000` token windows of length 22 into a single 2-layer Transformer + cross-attention pass (`(24000, 22, width)`), causing a large VRAM spike that can OOM under 3-run MPS packing.
  - If it falls back to looping `trunk_step` for 3000 Python ticks per update, step time collapses below the 70% packing threshold. *(Exact behavior depends on unseen `base.py` / stitched trainer.)*
- Evidence:
  ```python
  # deep/s2/networks/tokens.py:81-93
  def trunk(self, channels: Tensor) -> Tensor:
      ...
      features = self._encode(
          rows.reshape(episode_count * tick_count, -1, channel_count),
          slow.reshape(episode_count * tick_count, -1, channel_count),
          ticks,
      )
      return features.reshape(episode_count, tick_count, -1)
  ```
- How to confirm: Inspect `Base.supports_chunks` and the stitched trainer's fallback when `model.supports_chunks` is False, or dry-run `tok` for 1 stitched batch of `8 x 3000` ticks.
- Confidence: high

### F5 [LOW] Leaky store recurrence decays the initial prior precision `P_0 = 1` toward zero over 60 s sequences
- Where: `deep/s2/networks/store_updates.py:69-96`
- What happens: `evidence_sums` initializes `(P_0, b_0) = (1.0, 0.0)` and applies `P_t = lam * P_{t-1} + w_t` directly to `P` (decaying the prior precision `1.0` as well as accumulated weights). Without decay, `P_t >= 1` always. Under W3's fast store (`fast_s = 2.0 s`), over a 60 s stitched sequence (`3000` ticks at `0.02 s`), `lam^3000 = exp(-30) = 9.36e-14`. Worked example: if a store gates off (`w_t ≈ 0`, e.g. during a standstill or uninformative segment), `P_t` collapses from `1.0` to `9.36e-14`; if unseen `deep/s2/networks/evidence.py` computes `1/sqrt(P)` and `log(P)` without clamping `P` to a safe positive floor (note `surprise_sums` at `store_updates.py:101` clamps only at `finfo(float32).tiny = 1.18e-38`), `1/sqrt(P)` blows up to `3.27e6` and `log(P)` drops to `-30.0`, destabilizing gradients in long sequences. *(Matches the brief's written recurrence `P <- lam P + w`; whether it causes numerical instability depends on `evidence.py`'s weight lower bound and read clamping.)*
- Evidence:
  ```python
  # deep/s2/networks/store_updates.py:69-73, 90-96
  initial = (
      state
      if state is not None
      else (torch.ones_like(weight[:, 0]), torch.zeros_like(weight[:, 0]))
  )
  ...
  joint = recurrence(
      torch.cat([keep, keep], -1),
      torch.cat([weight, weighted_reading], -1),
      torch.cat(initial, -1),
  )
  ```
- How to confirm: Check `deep/s2/networks/evidence.py` for how `b/P`, `1/sqrt(P)`, and `log(P)` are computed and whether `P` or `w` is floored; inspect store read norms over 60 s stitched sequences on W3 checkpoints.
- Confidence: medium

## Checked and fine
- `deep/s2/losses.py`: Single-Gaussian and MDN NLL formulas, `masked_bce`, and `_next_frame_loss` all mask non-finite/padded targets before residual/BCE evaluation and zero invalid losses so padded or D30-masked ticks cannot leak into loss or gradients; `clamp_min(1)` avoids `0/0` NaNs.
- `deep/s2/losses.py`: Physical `sigma_floor` conversion (`log(floor) - log(y_s)`) in `logsig_lo`/`_floored` is unit-consistent, caches by `(device, dtype, values)`, uses `logsig_raw` so configured floors can go below `LOG_SIGMA_RANGE[0]`, and prevents inverted clamp bounds.
- `deep/s2/losses.py`: `head_losses` and `prior_losses` match in head ordering (Gaussian then Bernoulli) and standardised Gaussian NLL / Bernoulli CE math, with `logit_shift` applied to Bernoulli evaluation logits.
- `deep/s2/networks/tcn.py`: `TCN.trunk_chunk` carries and detaches convolution histories, derivative history, and slow fades across chunks, and uses `clock.log_age` / `clock.start_tick` rather than resetting time at chunk boundaries *(detachment of `evidence`/`updated_evidence` depends on unseen `evidence.py`)*.
- `deep/s2/networks/tcn.py`: `store_head_indices` maps `CONSTANT_HEADS` to their Gaussian-only projection indices (`enumerate(gauss_names)`), matching `losses.py` head indexing and `TCN.__init__`'s `read_width = 3 * store_count * (1 or 2)`.
- `deep/s2/networks/store_updates.py`: Non-leaky `evidence_sums` cumsum recurrence is exact across chunk boundaries from `(P_0=1, b_0=0)`, and `positive_option` rejects booleans, non-finite values, and `<= 0`.
- `deep/s2/networks/registry.py`: `_solve` uses a 40-step binary search on the `meta` device with `"scale"` stripped from the cache key, `build` writes resolved `scale` back without mutating aliased `extra` dicts, and `attn_full`/`mlp5` stay at `scale=1.0`.
- `deep/s2/networks/mlp.py` and `deep/s2/networks/tokens.py`: `MLP5` and `Tokens` match between `trunk` and `trunk_step` on frame history (`row_age`), `age_mode`, fade reshaping, and causal visibility masks (`ages_ticks <= ticks`).
- `deep/training/label_controls.py`: `oracle_columns` zeroes non-finite entries and appends explicit missingness flags; `donor_indices` produces a seeded derangement with no fixed points (`donors != recipients`); `donor_labels` aligns to `receiver_length` with `NaN`/`False` padding beyond donor length.
- `deep/training/driver_targets.py`: `driver_classes` deterministically maps sorted `epi_driver` IDs and rejects missing values; `driver_loss` computes float32 CE sum with `ignore_index=-1` divided by logical-batch `tick_count` (exact under chunked accumulation and safe on all-`-1` chunks); `padded_targets` masks padded ticks to `-1` *(note: `padded_targets` assumes one driver per batch row, so stitched multi-episode sequences must build per-tick targets in the unseen trainer rather than calling `padded_targets`)*.

### F1 [MEDIUM] `MTGRU` does not implement chunked/stitched training (`supports_chunks` / `trunk_chunk`), so `mtgru` fill runs will fail
- Where: `deep/s2/networks/gru.py:34-97` and `deep/s2/networks/base.py:139-145`
- What happens: Brief B3 (fill item 2) schedules `mtgru` on the stitched data (3 seeds). Unlike `LRU` and `AttnFull`, `MTGRU` (and `MTGRUSpread`) never overrides `supports_chunks` (inherits `False` from `Base`) or `trunk_chunk` (inherits `raise NotImplementedError`). Any stitched training/validation call into `forward_chunk` on `MTGRU` raises `NotImplementedError: MTGRU does not support stitched training` (e.g., `model = MTGRU(cfg, 0); model.forward_chunk(ch, model.zero_state(B, ch), ChunkClock())` -> `NotImplementedError`). Whether this aborts the fill worker cleanly or is silently swallowed depends on the unseen runner/trainer code.
- Evidence:
```python
# deep/s2/networks/base.py:139-145
@property
def supports_chunks(self) -> bool:
    return False

def trunk_chunk(self, channels: Tensor, state: StreamState, clock: ChunkClock) -> tuple[Tensor, StreamState]:
    raise NotImplementedError(f"{type(self).__name__} does not support stitched training")
```
(`deep/s2/networks/gru.py` defines only `trunk`, `zero_state`, and `trunk_step`.)
- How to confirm: `python -c "from deep.s2.networks.gru import MTGRU; print(MTGRU.supports_chunks.fget(None))"` (prints `False`; calling `trunk_chunk` raises `NotImplementedError`).
- Confidence: high

### F2 [MEDIUM] `LRU` W1 (`lru_keep_cap_s`) caps decay on all units of all 3 blocks, not only units feeding ground heads
- Where: `deep/s2/networks/lru.py:70-73` and `deep/s2/networks/lru.py:149-152`
- What happens: Brief A2 specifies W1 for `tcn_store` as a 12 s leak on stores feeding the 7 ground heads (`grip, rolling, resistance, sinkage, slope, side_slope, stickiness`), and for `lru` as `a_t <= e^(-dt / 12 s)` *on units feeding those heads* (marked "design note: proposed mapping"). In `LRU.__init__`, `keep_cap_s` is passed uniformly to all 3 `LRUBlock`s, and `LRUBlock.log_coeffs` clamps `log_keep` on every unit in all 3 blocks (all 53 heads share one trunk). Example: with `lru_keep_cap_s=12.0` and `dt=0.02 s`, a unit initialized at `fade=20 s` (`log_keep=-0.001`) or trained to integrate an episode-constant robot parameter over 12 s is clamped to `log_keep <= -0.02/12 = -0.00167`, decaying an initial reading by `e^-1 ≈ 0.368` within a single 12 s episode. This silently changes `lru` W1 from ground-only forgetting to global forgetting across all 53 heads (verify whether this was an intentional simplification of the "proposed mapping").
- Evidence:
```python
# deep/s2/networks/lru.py:70-73
if self.keep_cap_s is not None:
    if periods_s is None:
        raise ValueError("recorded tick periods are required for the LRU keep cap")
    log_keep = torch.minimum(log_keep, -periods_s.unsqueeze(-1) / self.keep_cap_s)

# deep/s2/networks/lru.py:149-152
keep_cap_s = positive_option(config.extra.get("lru_keep_cap_s"), "lru_keep_cap_s")
self.blocks = nn.ModuleList(
    LRUBlock(width, feedforward_width, gate, keep_cap_s=keep_cap_s) for _ in range(3)
)
```
- How to confirm: Instantiate `LRU` with `extra={"lru_keep_cap_s": 12.0}` and check `(block.log_coeffs(x, periods_s=dt)[0] <= -dt[..., None] / 12.0 + 1e-7).all()` across all 3 blocks — every unit is capped, not a ground-head subset.
- Confidence: high (on the code behaviour; medium on intent given the "proposed mapping" note)

### F3 [MEDIUM] `Base.step()` omits `elapsed_s` when calling `normalise_channels()`, causing streaming stitched sequences to disagree with `forward_chunk()` when `age_columns` is set
- Where: `deep/s2/networks/base.py:164-182` (compare `base.py:150-153`) and `deep/s2/networks/age.py:52-77`
- What happens: In `Base.forward_chunk`, `elapsed_s = clock.times_s(channels)` is passed to `normalise_channels`, so `update_age_columns` replaces raw per-episode age columns in `channels` with the monotonic stitched sequence clock (`0..60 s` for `default`, clamped at `12 s` for `capped_12s`). In `Base.step()`, `normalise_channels(channels)` is called with `elapsed_s=None` (even when `needs_tick_periods` is True and `ChunkClock(self._tick_index, ...)` is built on the next line). When streaming concatenated stitched episodes via `reset()` + `step()` / `predict_step()` (such as B3 fill item 4: 60 s stitched `val_score` stress check), if `config.extra["age_columns"]` is non-empty and the caller does not manually overwrite the raw age columns first:
  - Example (`age_columns=[c_s, c_log]`, `age_mode="capped_12s"`, two stitched 12 s episodes): at tick 600 (start of episode 2), raw channel values are `(0.0, 0.0)`. `forward_chunk` overwrites them with `(12.0, log1p(12.0))` before normalising, whereas `step()` clamps `0.0 <= 12.0` and leaves them at `(0.0, 0.0)` while simultaneously feeding `age_step(tick_index=600) = log1p(12.0)` into the trunk. With `age_mode="default"`, `step()` likewise resets the age channel columns to `(0.0, 0.0)` at every 12 s seam instead of advancing through `12..60 s`.
  - Depends on unseen config/caller code: only triggers if `config.extra["age_columns"]` is populated and the streaming script passes raw stitched channels without pre-rewriting age columns.
- Evidence:
```python
# deep/s2/networks/base.py:150-153 (forward_chunk)
elapsed_s = clock.times_s(channels) if self.age_columns else None
features, next_state = self.trunk_chunk(
    self.normalise_channels(channels, elapsed_s=elapsed_s), state, clock
)

# deep/s2/networks/base.py:170-177 (step)
normalised = self.normalise_channels(channels)
if self.needs_tick_periods:
    ...
    clock = ChunkClock(self._tick_index, periods_s=periods_s.unsqueeze(-1))
```
- How to confirm: Build an `LRU` or `AttnFull` with `extra={"age_columns": [0, 1], "age_mode": "capped_12s"}` and non-zero `ch_m`/`ch_s`, feed a 2-episode stitched sequence (channel 0 resetting to `0.0` at tick 600) through `forward_chunk` vs `reset()` + `step()`, and assert outputs differ starting at tick 600.
- Confidence: medium (exact divergence in `base.py` is certain; whether it fires depends on unseen config and streaming caller)

### F4 [LOW] `mha()` silently drops causal masking if both `is_visible` and `is_causal=True` are passed
- Where: `deep/s2/networks/blocks.py:242-269`
- What happens: When `is_visible` is provided, `mask` is non-`None` and `is_causal=is_causal and mask is None` evaluates to `False`. Instead of combining the key-visibility mask with a causal triangular mask (or raising), `scaled_dot_product_attention` runs non-causally, letting earlier queries attend to future visible keys.
  - Example: 4 ticks with `is_visible = [[True, True, True, False]]` and `is_causal=True`. Tick 0 should attend only to tick 0, but actually attends to ticks 0, 1, and 2 (future leak).
  - Depends on unseen code: no caller in the pasted files passes both `is_visible` and `is_causal=True` (`AttnFull.trunk` passes `is_visible=None`; `PreNormLayer.chunk` does not call `mha`), so round-2/fill impact depends on whether unseen `deep/s2/networks/tokens.py` (`tok`, fill item 2) calls `Encoder`/`PreNormLayer`/`mha` with both arguments.
- Evidence:
```python
# deep/s2/networks/blocks.py:264-267
mask = None if is_visible is None else is_visible.view(episode_count, 1, 1, key_count)
attended = functional.scaled_dot_product_attention(
    query, key, value, attn_mask=mask, is_causal=is_causal and mask is None
)
```
- How to confirm: Call `mha(attn, x, x, is_visible=torch.ones(1, 4, dtype=torch.bool), is_causal=True)`, perturb `x[:, 3]` only, and observe `out[:, 0]` changes.
- Confidence: high (for the bug in `mha`), low (for whether round 2 / fill triggers it, since `tokens.py` is not in the pasted files)

## Checked and fine
- `blocks.py` `linear_scan` / `linear_scan_loop` / `recurrence`: associative scan matches sequential recurrence in both `keep` and `log_keep` modes, handles `initial` state and `T=1`, runs in float32 under `no_amp`.
- `blocks.py` `fades_chunk` / `fades_step`: bias-correction exponent matches `start_tick + 1 .. start_tick + tick_count` and sequential stepping.
- `blocks.py` `CausalConv`: `forward`, `step`, and `chunk` maintain identical causal left-padding and history length `padding_ticks` (including when `tick_count < padding_ticks`).
- `blocks.py` `PreNormLayer.chunk` and `_cached_attention_mask`: rectangular causal mask aligns queries with newest keys for both dense boolean mask and `causal_lower_right`; `AttnFull.trunk_chunk` detaches cached K/V cleanly between chunks.
- `attention.py` `AttnFull._embed`: supports both 1D `(tick,)` and 2D `(episode, tick)` clocks, computes sinusoidal phase in float32 before casting, and zeroes sinusoidal `cos(0)=1` features when `age_mode="none"`.
- `lru.py` `LRUBlock` / `LRU` / `LRUWide`: log-uniform initial fade scaling, `expm1`-stabilised drive and step updates, and detached outgoing `LRUState` across chunks are mathematically consistent; `LRUWide` inherits chunk support cleanly.
- `driver_judge.py` `ReverseGradient` & `DriverJudge`: `.view_as(features)` attaches autograd properly, reverses and scales trunk gradients by `-lambda` while leaving judge gradients positive, and `Base._apply_heads` restricts `driver_logits` to training mode only.
- `base.py` W9 trunk dropout: `dropout_mask` generates one inverted-dropout mask `(episode, 1, trunk_width)` per sequence, enforces `clock.dropout_mask` during chunked training, and disables dropout in eval/`predict`/`step`.
- `h1_parts.py` `Heads._project` (W4 store routing): `reads.reshape(*reads.shape[:-1], -1, store_count)` correctly demultiplexes 3-feature (slow) and 6-feature (slow+fast) `EvidenceStore._read` outputs per store and adds them out-of-place to the target Gaussian `mu`/`logsig` columns (assuming unseen `tcn.py` passes `0..len(gauss_indices)-1` indices).
- `h1_parts.py` `Scalers.fit` & `to_units`: keeps Bernoulli labels unscaled (`mean=0, std=1`), applies calibration before physical sigma floor, and applies `logit_shift` on Bernoulli logits.
- `gru.py` `MTGRU._initialise_slow_gate`: positive bias on slice `[H:2H]` matches PyTorch `nn.GRU`'s `h_t = (1 - z_t) * n_t + z_t * h_{t-1}` convention and splits evenly across `bias_ih_l0` and `bias_hh_l0`.
- `evidence.py` `EvidenceStore`: float32 accumulation under `no_amp`, prior `P_0 = 1.0`, detached carried states across chunks, and fast-store `replace(self.settings, leak_s=fast_s, leak_columns=())` wiring (exact update maths in unseen `store_updates.py` cannot be audited here).

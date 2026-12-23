### 1. Real Bugs (Correctness & Numerical)

1. **D (`Tokens`): the 4 slow-average tokens are completely indistinguishable — `nets.py:193-197` [CERTAIN]**
   - **Failure scenario:** `slow_fades(x)` produces 4 EMAs (`0.25, 1.0, 2.5, 5.0 s`), all projected by the same `self.tok`, all given the same `self.kind[2]`, and all assigned `age = 0` (`torch.zeros(4)`). Because Transformer self-attention and cross-attention are permutation-equivariant/invariant over keys and values, the model receives the 4 slow EMAs as an unlabelled bag and cannot tell which token is `0.25 s` vs `5.0 s`.
   - **Fix:** Give each slow fade its own embedding (e.g. `self.kind = nn.Parameter(torch.zeros(6, d))` using `self.kind[2:]` for the 4 slow tokens), and/or feed their fade constants in frames (`[f / DT for f in (0.25, 1.0, 2.5, 5.0)]`) into `age_emb` while keeping `pad` computed *only* from `self.row_age > t` concatenated with 4 `False`s (so slow tokens aren't masked out for `t < 250`).

2. **C (`LRUBlock`): `lam` init ignores `c_gate * sigmoid(0) = 4`, making memory 4× shorter and skewed fast — `nets.py:130-132, 139` [CERTAIN]**
   - **Failure scenario:** At init, `sigmoid(gate_a(u)) ≈ 0.5`, so `a_t = lam^(c_gate * r_t) ≈ lam^4`. With `lam ~ U(0.9, 0.999)`, initial `a_t ∈ (0.656, 0.996)` gives fade times `0.047 s – 5.0 s` instead of the intended `0.2 s – 20 s`. Worse, sampling `lam` linearly in `(0.9, 0.999)` puts ~90% of units in `lam ≤ 0.99` (`fade ≤ 0.5 s`) and only ~1% at `fade ≥ 5 s`.
   - **Fix:** Sample target fade times log-uniformly `tau = exp(U(log(0.2), log(20.0)))`, set `a0 = exp(-DT / tau)`, then invert `c_gate * 0.5`: `lam = a0 ** (1.0 / (0.5 * c_gate))` (clamped `< 1 - 1e-6`), `log_lam = log(lam / (1 - lam))` — or parameterize `log_a = -c_gate * sigmoid(gate_a(u)) * F.softplus(raw_nu)` initialized so `0.5 * c_gate * softplus(raw_nu) = DT / tau`.

3. **C (`LRUBlock`): catastrophic cancellation in `1 - a ** 2` near `a = 1` — `nets.py:141` [CERTAIN]**
   - **Failure scenario:** When a unit learns long memory (`log_a → 0`, `a → 1`), `1 - a ** 2` loses precision in fp32 and eventually rounds to `0` (`log_a ≈ -3e-8`), hitting `.clamp_min(1e-6)` and zeroing gradients to `log_lam` and `gate_a`.
   - **Fix:** Replace `(1 - a ** 2).clamp_min(1e-6)` with `(-torch.expm1(2.0 * log_a)).clamp_min(1e-6)`.

4. **D (`Tokens`): reads `f12.shape` and `f12.device` instead of `ch` — `nets.py:186, 196, 200` [CERTAIN]**
   - **Failure scenario:** Despite the docstring ("read only `ch`; `f12` may be empty"), calling `model(None, ch)` at inference/rollout crashes with `AttributeError` (or device mismatch if a dummy CPU `f12` is passed).
   - **Fix:** Use `B, T = ch.shape[:2]` and `ch.device` everywhere in `Tokens.forward`.

5. **Post-fall blow-up frames with `NaN` in `ch` will poison the whole batch loss/grad — `guesser.py:loss` (`nll * ok`, `ce * ok`) + `nets.py:71` [CERTAIN in `loss`, GUESS on whether blow-up frames contain `NaN`]**
   - **Failure scenario:** `dataset.sequences` notes blow-up frames after a fall (`valid == False`). If any post-fall frame has `NaN` in `ch`, `Base.chn`'s `.clamp(-10, 10)` preserves `NaN`, propagating it into `o` from that step onward. In `guesser.loss`, `(nll * ok).sum()` and `(ce * ok).sum()` compute `NaN * False = NaN` (unlike `head_losses`, which uses `torch.where`), poisoning the entire batch loss and gradients even though `y` is `NaN` there.
   - **Fix:** Replace `nll * ok` and `ce * ok` in `guesser.loss` with `torch.where(ok, nll, 0.0)` (and sanitize `ch` with `torch.nan_to_num` or zero out `ch[~valid]` in `_pad` if blow-ups can emit `NaN`).
   - **Also verify in `_pad` [GUESS]:** `dataset.sequences` does *not* set `y[~valid] = np.nan` itself. If `_pad` only pads `NaN`s *after* `len(ep)` and doesn't mask `y[~valid] = np.nan`, post-fall steps leak into both `loss` and `head_losses`.

6. **`log_age` hardcodes `dtype=torch.float32` — `nets.py:42` [CERTAIN]**
   - **Failure scenario:** Breaks under non-fp32 casts (e.g. `.half()` / `.bfloat16()` / `.double()` without `autocast`), because `torch.cat([x, log_age(...)])` promotes to fp32 and mismatches linear weights.
   - **Fix:** Pass `dtype=x.dtype` into `log_age(B, T, x.device, x.dtype)`.

---

### 2. Performance & Memory Issues

7. **C (`LRUBlock`): 1,800-step Python autograd loop over `T=600` — `nets.py:143-145` [CERTAIN]**
   - **Failure scenario:** 3 blocks × 600 steps builds a 1,800-step autograd graph in Python (~15k tiny GPU kernel launches per batch for fwd+bwd), making C roughly **10–50× slower** than B (`nn.GRU`, fused cuDNN) and A. VRAM is small (~50–100 MB at `B=8, T=600`), so it won't OOM, just crawl.
   - **Fix:** Replace the `for t` loop with a Blelloch parallel associative scan (10 parallel steps for `T=600`) or a `torch.compile`/Triton fused scan.

8. **A & D (`slow_fades`): 600-step Python loop for a fixed linear filter — `nets.py:33-36` [CERTAIN]**
   - **Failure scenario:** Even though `x = self.chn(ch)` has `requires_grad=False`, looping `t in range(600)` launches ~3,000 tiny CUDA kernels per batch, dominating `TCN` wall time.
   - **Fix:** Compute all 4 EMAs in one parallel depthwise `F.conv1d` with causal exponential kernels `k[tau] = (1 - a) * a^tau` (divided by `1 - a^(t+1)`).

9. **`dataset.sequences` still computes `sense.history_features` when `with_f12=False` — `dataset.py:sequences` [CERTAIN]**
   - **Failure scenario:** `F = sense.history_features(...)` runs for every episode and is immediately discarded when `with_f12=False`, wasting CPU time and allocating/GC'ing ~83 GB across 32k episodes.
   - **Fix:** Guard `history_features` with `if with_f12:` and use `np.zeros((len(ch), 0), np.float32)` in the `else` branch.

10. **D (`Tokens`) memory & MHA overhead at `B=8, T=600` — `nets.py:198-205` [CERTAIN]**
    - `B * T = 4800` sequences of length 22 with `d=96` takes roughly ~0.8–1.5 GB activations in fp32 (safe at `seq_batch=8` on ≥8 GB GPUs, scales linearly if batch grows). Passing `need_weights=False` to `self.cross(q, h, h, key_padding_mask=pad, need_weights=False)` avoids allocating and averaging unused `(4800, 8, 22)` attention weights.

---

### 3. Comparison Fairness vs H1 & Integration Traps

11. **`max_len` truncates `val` and `test` for `seq` models, not H1 — `train.py:train_nn` [CERTAIN if any episode > `max_len`, GUESS otherwise]**
    - **Failure scenario:** `DS.sequences(..., max_len=tr["max_len"])` truncates `train`, `val`, and `test`. `features(...)` (H1) has no `max_len`. If any episode exceeds `max_len`, H1 and A–D are evaluated on different val/test frames and different `prior_losses`.
    - **Fix:** Apply `max_len` only to `train` (or apply the same cap to `features()` as well).

12. **Optimizer steps per epoch & batch correlation — `train.py:train_nn` [CERTAIN]**
    - **Failure scenario:** H1 trains on i.i.d. shuffled frames (`N_frames / batch` updates/epoch); A–D train on `N_eps / seq_batch` updates/epoch of `8 × 600 = 4,800` correlated frames/step. Under shared `lr` / `epochs` / `patience`, A–D may get far fewer gradient steps per epoch and noisier/more correlated gradients. (Also `run_batches` weights `lt`/`lv` equally across batches including the short last batch, though `select="per_guess"` uses exact sums/counts via `head_losses`.)
    - **Fix:** Compare at matched budget / tune `lr` and `epochs` (or `patience`) per path, and weight `total` by valid frame count or `len(k)`.

13. **Minor integration/fairness items:**
    - **D lacks `log_age` — `nets.py:185-206` [CERTAIN]:** A, B, and C receive `log_age(B, T)`, whereas D does not (after `t ≥ 45` all 22 tokens are unmasked, giving D no explicit episode-age signal).
    - **Checkpoint metadata — `train.py:train_nn` [GUESS]:** For `seq_arch`, `ckpt["cfg"]` has `arch="mlp"`, `temporal=""`, `n_in=0`, and a reversed `slices["F2"] = (600, 0)`. Any loader dispatching on `cfg["temporal"]` instead of `cfg["extra"].get("arch")` will misload A–D checkpoints.
    - **Unseeded episode shuffle — `train.py:train_nn` [CERTAIN]:** `seq` uses `np.random.permutation` (not seeded by `torch.manual_seed(tr["seed"])`), unlike H1's `torch.randperm`.

---

### 4. Clean Areas (No Bugs)

- **Causality (A, B, C, D):** No bugs. `CausalConv` left-pads `(k - 1) * dilation` and right-pads `0`; `slow_fades`, `nn.GRU` (unidirectional), and `LRUBlock` are strictly causal; `Tokens` gathers `t - row_age ≤ t` and runs attention strictly within each step `(B*T, 22, d)`; all norms are per-step `LayerNorm` (no `BatchNorm` or time-axis stats). Padded steps after episode end cannot leak backwards into valid steps.
- **B (`MTGRU`) slow-memory gate init (`nets.py:110-113`):** No bugs. PyTorch `nn.GRU` uses gate order `(r, z, n)` and `h' = (1 - z) n + z h`, so `[hs:2*hs]` is `z` and `+bz / 2` in both `bias_ih_l0` and `bias_hh_l0` gives `z = sigmoid(log(99)) = 0.99` (~100-step / 2 s memory). *(Minor design note: all 152 units share one initial timescale rather than a spread.)*
- **D (`Tokens`) F1/F2 row gathering & all-masked check (`nets.py:190-191, 200-204`):** No bugs. `row_age` matches `sense.ages`, indexing `x[:, idx.clamp_min(0)] * (idx >= 0)` is right, and `pad` can **never** mask all tokens (at `t = 0`, the age-0 F1 row and 4 slow tokens all have `age <= 0`, leaving ≥ 5 unmasked keys → no NaN softmax).
- **Normalisation & `Scalers` (`train.py`, `nets.py:63-71`, `guesser.py:Scalers.fit`):** No bugs. `ch_m`/`ch_s` are fitted on valid training steps in `train.py` for all A–D and clamped to `[-10, 10]` in `Base.chn`. `Scalers.fit` handles empty `(N, 0)` `f12` cleanly without errors. `Base.predict` / `to_units` / `Heads` (both single-Gaussian and MDN) match `SequenceGuesser`.

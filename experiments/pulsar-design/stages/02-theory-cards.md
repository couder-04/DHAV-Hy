# S2 theory cards, one per arm (test plan 19.1, build plan Phase 4) - DRAFT for the user, 25 Nov 2026

Status: draft. The user reviews it. FRZ then hashes it (rules.json "frozen"), before any real run.
The job reads the JSON block at the end (claims per arm and guess group) for the theory-vs-outcome table (19.2).

How to read the numbers. One tick = 0.02 s (50 Hz). A fade with time constant T keeps a = exp(-0.02 / T) per tick.
After n ticks a reading has weight a^n = exp(-t / T), t = 0.02 n seconds. "Reach" below is that weight at 4, 8 and
12 s. A weight under about 0.05 means the reading is almost gone.

| fade T | a per tick | weight after 1 s | 4 s | 8 s | 12 s |
|---|---|---|---|---|---|
| 1 s | 0.9802 | 0.37 | 0.018 | 0.0003 | 0 |
| 2 s (keep 0.99) | 0.9900 | 0.61 | 0.135 | 0.018 | 0.0025 |
| 3 s | 0.9934 | 0.72 | 0.264 | 0.070 | 0.018 |
| 5 s | 0.9960 | 0.82 | 0.449 | 0.202 | 0.091 |
| 20 s (keep 0.999) | 0.9990 | 0.95 | 0.819 | 0.670 | 0.549 |

The best possible statistic. For a constant (grip, motor, payload) seen through Gaussian evidence that comes only at
some ticks (a slip, a saturation), the Bayes answer is a weighted running sum: P = 1 + sum w_t, b = sum w_t z_t,
estimate b / P, spread 1 / sqrt(P), with w_t > 0 only at evidence ticks. It never forgets inside the episode, and one
event counts the same however many quiet frames follow it. A plain average over frames is not this: quiet frames
dilute the event (one slip in a 3 s average weighs 1/150). For fast states (speed, contact, slope) the best form is a
short-window filter. For events within 0.7 s (push_recent) the window must reach 0.7 s back.

Guess groups (rules.json, user to confirm): fast, constants, events, effort.

---

## H1_noH5 (reference): layered history + MLP, H5 off

- Memory reach: F1 = 10 raw frames (0.2 s), F2 = 8 rows every 5 frames (to 0.9 s), F3 = averages with T = 1 s and
  3 s. Weight of a reading: 0.264 at 4 s, 0.070 at 8 s, 0.018 at 12 s (3 s fade); the 1 s fade is gone by 4 s.
- Gradient reach: no recurrence. The averages are fixed filters on the inputs, so no gradient has to travel back in
  time. Reach is set by the filters, not by training.
- Write strength: 1 - a = 0.0066 per tick (3 s fade), bias-corrected at the start (1 / n for the first n ticks).
- Best-possible form: not contained. The averages are not gated by events. One slip is diluted by the quiet frames.
- Cost per tick: ~0.345 M weights (core), about the same multiply-adds; feature build 60 x 20 numbers; streams.
- Failure modes: evidence older than ~6 s is lost; a single event inside a long average is weak.
- Predictions: fast - full gain from ~0.2 s. Constants - after the first slip the gain rises, then falls back over
  4-8 s with no new event. Events - push_recent covered (0.9 s rows). Effort - like fast, plus the constant part.

## mlp5 (baseline): the 5 newest frames -> MLP

- Memory reach: 5 frames = 0.1 s. Nothing older.
- Gradient reach: none in time (no state).
- Write strength: not defined (no memory).
- Best-possible form: not contained for constants. For fast states it has the short window.
- Cost per tick: about 5 x 60 inputs into the MLP (c.hidden), the cheapest arm; streams.
- Failure modes: anything that needs more than 0.1 s: grip and motor after an event, slope averaging, push_recent
  later than 0.1 s after the kick.
- Predictions: fast - close to the others (it is the floor for fast states). Constants - gain flat in time, about 0
  for grip and motor; only constants visible in one frame (payload through knee torque at rest) show a gain.
  Events - partial (the kick itself only). Effort - close to the others for the instant part.

## tcn (A): dilated causal convs + 4 slow averages

- Memory reach: convs see 31 ticks = 0.62 s exactly. Averages of the raw frames with T = 0.25, 1, 2.5, 5 s:
  weight 0.449 at 4 s, 0.202 at 8 s, 0.091 at 12 s (5 s fade).
- Gradient reach: the averages are fixed filters of the input, so no gradient travels in time; the convs see 0.62 s.
- Write strength: 1 - a = 0.0040 per tick for the 5 s average (0.08 per 20 ticks of an event).
- Best-possible form: not contained. Averages are not gated; the net can only read diluted event evidence.
- Cost per tick: ~0.40 M weights; 4 convs of 144 x 144 x 3; streaming state = 4 small ring buffers + 4 x 60 averages.
- Failure modes: a slip more than ~8 s ago; a constant that needs many events summed.
- Predictions: fast - full gain from ~0.6 s. Constants - gain after the first slip, decaying over 5-10 s. Events -
  push_recent partly (0.62 s convs, 0.7 s label), helped by the 0.25 s and 1 s averages. Effort - like fast.

## tcn_store (A+): A + 16 learned evidence stores

- Memory reach: P = 1 + sum w, b = sum w z are plain sums: weight 1 at every age inside the episode (no decay).
- Gradient reach: the sum passes gradient to every earlier write unchanged (no a^n factor).
- Write strength: w = softplus(.) learned per tick, starting at softplus(-4) = 0.018 per tick (~0.9 per second). It
  can learn to spike at events and stay near 0 on quiet frames.
- Best-possible form: contained in form (b / P, 1 / sqrt(P), log P are the store reads).
- Cost per tick: A plus 2 x 144 x 16 multiply-adds and 48 reads; streaming state + 32 numbers.
- Failure modes: if w does not learn to gate, the store is a frame average with no forgetting; a store cannot drop
  bad evidence once written.
- Predictions: constants - gain rises with each event and holds to 12 s; above tcn at 6 and 12 s after the first
  slip. Fast, events, effort - like tcn.

## mtgru (B): fast GRU -> slow GRU, slow keep 0.99 at the start

- Memory reach: keep z = 0.99 per tick at the start (2 s): 0.134 at 4 s, 0.018 at 8 s, 0.0024 at 12 s. Training can
  move z.
- Gradient reach: back-propagation through z^n, so it fades like the memory: weak past ~2-4 s. Learning a longer
  keep needs gradients that are already small.
- Write strength: 1 - z = 0.01 per tick at the start.
- Best-possible form: not explicit. A GRU can gate (z -> 1 on quiet frames, lower at events) and so approximate the
  gated sum, but it must learn this through the weak long gradient.
- Cost per tick: ~0.40 M weights; GRU steps about 0.3 M multiply-adds; sequential in time (cuDNN), streams.
- Failure modes: evidence older than ~2-4 s; slow learning of long keeps.
- Predictions: constants - gain after the first slip falls back within 2-4 s with no new event (below tcn at 6 s).
  Fast, events, effort - full.

## mtgru_spread (B+): B with slow fades log-uniform 0.2-20 s at the start

- Memory reach: per unit; the 20 s units keep 0.999 per tick: 0.819 at 4 s, 0.670 at 8 s, 0.549 at 12 s. About 15 %
  of the slow units start above 10 s (ln 2 / ln 100).
- Gradient reach: through z^n per unit: long for the slow units (0.999^n), short for the fast ones.
- Write strength: 1 - z = 0.001 per tick for the slowest units, 0.1 for the fastest.
- Best-possible form: not explicit; slow units can hold evidence; gating must be learned.
- Cost per tick: as B.
- Failure modes: slow units write weakly (0.001 per tick), so one short event enters them faintly.
- Predictions: constants - gain holds to 8-12 s after the first slip (above mtgru at 6 and 12 s). Fast, events,
  effort - full.

## lru (C): 3 gated diagonal recurrences (RG-LRU style), gate range 2x

- Memory reach: start fades log-uniform 0.2-20 s per unit (the 20 s units: 0.549 at 12 s). The gate can slow a fade
  without limit (r -> 0 gives a -> 1: hold), or speed it up to 2x its start.
- Gradient reach: through the product of a_t; a held unit (a near 1) passes gradient back almost unchanged. Trained by
  a parallel scan in float32.
- Write strength: sqrt(1 - a_t^2) x input gate: near 0 while holding, larger when the gate opens at an event.
- Best-possible form: close. A gated fade with a_t = 1 - w_t / P_t is exactly the running weighted mean; the block can
  approximate it (hold on quiet frames, write at events) but has no explicit count P.
- Cost per tick: ~0.40 M weights, about 0.35 M multiply-adds; state 3 x 150 numbers + conv buffers; streams.
- Failure modes: the 2x range limits how fast a unit can replace old evidence; the spread 1 / sqrt(P) must be learned.
- Predictions: constants - gain rises at events and holds to 12 s. Fast, events, effort - full.

## lru_wide (C+): C with the gate range doubled (4x)

- As C, but the gate can make a fade up to 4x faster than its start (c = 16, r0 = 0.25), same start fades.
- Expected difference: faster writes at events (stronger one-event evidence), quicker reset of fast units; the same
  hold.
- Predictions: constants - like C, slightly higher right after the first event (1-3 s). Others - like C.

## tok (D): 22 tokens per step -> 2 attention layers -> 8 group queries

- Memory reach: exact rows to 0.9 s back (10 F1 rows, 8 F2 rows), then 4 averages (0.25-5 s): 0.449 at 4 s, 0.202 at
  8 s, 0.091 at 12 s.
- Gradient reach: no recurrence; fixed averages.
- Write strength: as tcn's averages (0.0040 per tick at 5 s).
- Best-possible form: not contained for constants (ungated averages); attention can pick the event row while it is
  inside 0.9 s.
- Cost per tick: about 12x the others (two self-attention layers over 22 tokens, d = 96, plus 8 queries): ~3 M
  multiply-adds per tick; streams with a 46-frame ring.
- Failure modes: constants after the event leaves the 0.9 s window decay like tcn; the slowest arm per tick.
- Predictions: events - best or tied for push_recent and slip flags (exact rows to 0.9 s). Constants - like tcn.
  Fast, effort - full.

## attn_full (offline reference): causal self-attention over the whole episode

- Memory reach: every earlier tick is a key: weight 1 at any age (no decay).
- Gradient reach: direct to every earlier tick (one attention step).
- Write strength: content-chosen weights per key (softmax over all earlier ticks).
- Best-possible form: a softmax-weighted mean over the past is the b / P form; the count P (and so the spread) is not
  kept by the softmax, so the confidence must be learned from other cues.
- Cost per tick: grows with t (600 keys at 12 s, 3 layers): offline only, never a robot candidate.
- Failure modes: cost; it is a ceiling, not a design.
- Predictions: the highest gain on every group; the gap to the best streaming arm is what the streaming arms leave.

---

## Machine-readable claims

"can" = the arm's form contains what the group needs; "partly" = only some heads, or only for a short time;
"cannot" = its form cannot reach it. Reading after the runs (19.2): can + does = strong; can + does not = look at
training, data or scoring; cannot + does not = confirmed; cannot + does = suspect a leak (L4.3, N4, N5).

```json
{
 "version": "theory-cards-draft-2026-11-25",
 "claims": {
  "H1_noH5":      {"fast": "can", "constants": "partly", "events": "can",    "effort": "can"},
  "mlp5":         {"fast": "can", "constants": "cannot", "events": "partly", "effort": "partly"},
  "tcn":          {"fast": "can", "constants": "partly", "events": "can",    "effort": "can"},
  "tcn_store":    {"fast": "can", "constants": "can",    "events": "can",    "effort": "can"},
  "mtgru":        {"fast": "can", "constants": "partly", "events": "can",    "effort": "can"},
  "mtgru_spread": {"fast": "can", "constants": "can",    "events": "can",    "effort": "can"},
  "lru":          {"fast": "can", "constants": "can",    "events": "can",    "effort": "can"},
  "lru_wide":     {"fast": "can", "constants": "can",    "events": "can",    "effort": "can"},
  "tok":          {"fast": "can", "constants": "partly", "events": "can",    "effort": "can"},
  "attn_full":    {"fast": "can", "constants": "can",    "events": "can",    "effort": "can"}
 },
 "predictions_time_s": {
  "constants": "after the first slip: tcn_store, lru, lru_wide, mtgru_spread, attn_full hold the gain at 6 and 12 s; H1_noH5, tcn, tok fall 4-8 s after the last event; mtgru falls within 2-4 s; mlp5 flat near 0 (grip, motor)",
  "fast": "every arm reaches its full gain within 0.2-0.6 s; mlp5 within a few % of the best",
  "events": "push_recent needs >= 0.7 s of exact history: tok and H1_noH5 (0.9 s rows) and the recurrent arms; mlp5 only at the kick",
  "effort": "instant part like fast; the motor and bus_sag part follows constants"
 }
}
```

# Memory carried between episodes (recurrent / stateful networks) — proposal, 29 Nov 2026 (nothing decided)

Finding (implementer, REPORTS.md 29 Nov 17:10): deepak_him_ppo is stateful (GRU 256, `reset_required: false`, no
reset()). S3 workers load it once, so each episode starts with the memory of a random earlier episode: 146 of 160
sampled traces differ between v5 and v6, one T2 limit moved by a cell. User then: mark it, leave it. The organisers'
evaluator also loads once and never resets (eval_policy_dhav1w.py:1218), in a fixed order. Our own S2 candidates
(tcn_store, lru stores) and any recurrent S4 have the same exposure.

## Two separate problems
1. Test harness (S3 tests): results must not depend on the episode order.
2. Our own policy: it must behave the same whatever memory it starts with, because the evaluator and the robot
   never promise a reset (P10 / B15).

## 1. Harness fix (options)
- H1 Fresh copy per episode: keep one loaded module as a template; each episode runs on a fresh copy
  (torch.jit.load from bytes in memory, ~ms). Works for any policy, with or without reset(). Deterministic.
- H2 Call reset() when the module has one; H1 for those that do not.
- H3 Plus one explicit carry-over test: a fixed back-to-back sequence (sprint, then standstill, then push...) with no
  reset, like the organisers' battery. That measures the risk instead of hiding it.
Cost to redo deepak_him_ppo: ~1,500 episodes, ~15 min (implementer's estimate).

## 2. Design rule for our networks (options, can combine)
- M1 Bounded memory by construction (contraction): the state forgets old inputs at a known rate. For a linear
  recurrence h_t = A h_(t-1) + B x_t with spectral radius rho(A) = lambda < 1, two starts differ by
  ||h_t - h'_t|| <= lambda^t ||h_0 - h'_0||. Washout time to shrink an error by a factor e: t_w = ln(e) / (-ln lambda)
  ticks. Example: lambda = 0.95 per 20 ms tick, e = 100 -> t_w = 90 ticks = 1.8 s. Our LRU heads already have
  |lambda| < 1; the W1 leak (12 s) and W5 age cap are the same idea. Literature: echo-state property (Jaeger 2001),
  "Stable Recurrent Models" (Miller and Hardt, ICLR 2019: stable RNNs behave like truncated feed-forward models).
- M2 Train with unknown start states: at a share of episode starts, do not reset the memory (continue from the
  previous episode, other worlds, other commands) or start from a random stored state. S2 round 2/3 already trains on
  stitched 24-60 s sequences, which is this idea for S2; S4 would need it too. Literature: R2D2 burn-in
  (Kapturowski et al., ICLR 2019) on stale stored states; recurrent PPO implementations reset only on done.
- M3 In-file reset detector (soft): when the history looks like a fresh start (all frames identical AND last action
  ~0), decay the memory instead of a hard wipe. Weak alone: team reviews show exact-equality detectors break with
  noise, zero-fill vs back-fill, or a still robot; and it must not look like detecting the test setup.
- M4 Washout window: use the standing seconds before the dash (robot handed over standing, zero-calibrated) as the
  time M1 needs; t_w must be shorter than the shortest guaranteed standstill.

## Test that would decide it (proposal)
Washout test: run the same episode from K start states (zero, random, the state after an 8 m/s sprint, after a push,
after 10 kg payload). Measure max |a_k(t) - a_zero(t)| over time. Pass if it falls below epsilon (e.g. 1 % of the
action range) within t_w (e.g. 1-2 s) and every outcome (fall, edge cell, dash time) is the same.
Applies to S2 memory (on mu, sigma) and S4 (on actions); run it in the S3 harness for stateful policies.

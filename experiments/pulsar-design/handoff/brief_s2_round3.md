# Brief: S2 round 3 — the final comparison (N1, N2, N3), after the fixes (decision D54, 29 Nov 2026)

From the design session. Why: `design/stages/02-s2-final-design.md`, "Round 2 analysis by the design session, and the
round 3 plan"; numbers in `design/experiments/s2_round2_2026-11-27/analysis_design_2026-11-29.txt`. Page: Pulsar
Pipeline, Stage 2, "R3". User (29 Nov): "N1, N2, N3". Code rules: `deep/STYLE.md`; every change behind a config value,
golden tests equal on old paths, a test for every new piece. Ask the user before submitting any job.

## 0. Before this brief (must be done first)
- Task 11 (D53, mass bug): `resistance` relabelled, wrong-mass pushed episodes dropped, on s2_32k and round 3 data.
- Task 7 (fall heads `fall_h05`, `fall_h10`) and task 8 (actuators) — task 8 is done.
- Task 10 (terrain labels check): if the labels can be built, add the G2 heads (section 2, F6); if not, skip G2 and say so.

## 1. What round 2 got wrong (the reason for each fix)
1. Every run peaked at 30-70 % of its updates and then got much worse (lru best -1.18 -> final +1.59 nats/tick).
2. Cause: spike labels with a Gaussian head. payload 90 % at 0, payload_z 90 %, stickiness 87.5 % at 0, air_drag 88 %,
   battery_r 88 % at 0.02, tick_s 98 % at 0.02. Sigma shrinks onto the spike; rare off-spike values give huge NLL
   (final stickiness +114 nats on lru). Payload ended worse than the prior.
3. `report/job/head_gains.csv` and the dashboard's per-head view used the final checkpoint, not the best.

## 2. Fixes (all in the round 3 code; each with a test)
- **F1 Two-part heads for spike labels.** A label is a spike label if >= 50 % of its training ticks sit at one value
  (list today: payload, payload_z, stickiness, air_drag, battery_r, tick_s; recompute from the round 3 training set
  and report the list). Head outputs: logit p (P(at the spike)), mu, sigma (for off-spike ticks). Loss per tick:
  `-[ 1(y = s) log p + 1(y != s) (log(1 - p) + NLL_gauss(y | mu, sigma)) ]`, with `y = s` meaning |y - s| < 1e-6 x
  the label's training std. For S3 (named guesses): mean = p s + (1 - p) mu and the mixture spread; p is exposed too.
  The prior for the gain is the same two-part form fitted on train (spike share + Gaussian of the off-spike values).
- **F2 Sigma floor** on every Gaussian head: sigma >= 1 % of the label's training std (after F1, on the off-spike part).
- **F3 Loss clip for the gradient:** per head and tick, the NLL used for the gradient is clipped at 20 nats (Huber-style
  above it); report the unclipped loss.
- **F4 Schedule and early stop:** warm-up 2 % of the cap, cosine decay to 10 % of the peak LR at the cap (69,660 updates);
  stop when val_fit has not improved for 20 % of the cap; keep and score the best checkpoint.
- **F5 Report at the best checkpoint:** per-head gains, c_k and every table from the best checkpoint; final-checkpoint
  numbers in separate columns marked `final_`. Fix the dashboard data the same way.
- **F6 Heads:** G1 `cmd_delay_ms`, `obs_delay_ms` marked read_by S3; G4 `grip_margin`, `torque_headroom` as Gaussian heads
  (labels already in the truth); `fall_h05`, `fall_h10` with D39 scoring (ensemble spread over seeds, low-tail
  reliability below 5 %, PR-AUC, lead time); G2 terrain heads only if task 10 allows.
- **F7 Data:** train on s2_32k + round 3 data after D53 (~85k episodes); keep the held-out driver out; new split hash;
  sealed test stays sealed (count only).

## 3. Step 0: two check runs (automatic go / stop)
tcn_store base AND lru + W5b, each with F1-F7, seed 0, on the new data, same budget (D55: lru gets a second chance). Pass if: best val_fit at > 70 % of updates OR early
stop fired after the best; final within 0.1 nats of best; payload and stickiness gains < 0 (better than prior); every
head finite; no NaN. Pass for tcn_store -> step 1 starts in the same job; fail -> stop, write the report, ask. lru is judged on the same rule
separately: pass -> N4 joins step 1; fail -> N4 is skipped (reported), N1-N3 still run.

## 4. Step 1: the three configurations, 3 seeds each
| Config | Base | Switches (as in round 2, plus the fixes) |
|---|---|---|
| N1 | tcn_store | W4 (one store per named constant) |
| N2 | tcn | W9 (dropout 0.1 on trunk features, one mask per sequence) |
| N3 | tcn_store | W4 + W2 with the fixed test `abs(z - b/P) > 3 sqrt(1/w + 1/P)`, then `P <- P/4, b <- b/4` (D34) |
| N4 | lru | W5b (age input off), only if lru passes step 0 (D55); its c_k must also be <= 1.5 at p90 to count as honest |
- W2 needs the fused fast version, tested equal to the per-tick loop to 1e-6; report its speed (round 2 loop: 1.1 upd/s)
  and, on no-change stretches, resets per second (expected ~0.13) and mean P. If it stays below 5 upd/s, report before
  running N3 at full budget.
- Same sampler order per seed for all configs; stitched 24-60 s, truncated BPTT 12 s, 8 sequences per update batched.
- Controls (D26; the guess set changed): K2 (shuffled labels) 1 seed per config; K1 (truth in) 1 seed on N1. 13 runs
  in total with step 1, 17 with N4 (3 seeds + K2).
- Job: one node, both A100s, MPS, 3 runs per GPU as in round 2; no data collection in this job; reports on their own
  reserved cores with 4 BLAS threads (round 2's reports starved). Stop rules and atomic outputs as in round 2.
- Time (rough): ~16-18 upd/s per run with 3 per GPU -> ~1.2 h per run; 13 runs + step 0 ~ 4-5 h. lru runs at ~7-10
  upd/s (~2.5 h per run): with N4, ~6-7 h in all. Schedule lru runs first (slowest first). W2 may add time.

## 5. Scoring (standard report, D26, at the best checkpoint)
- Per config and seed: val_score and val_heldout gains per head and mean; seam, grip-change and sequence-time slices;
  60 s long-run blocks and state norms; c_k per head; two-part heads: spike log-loss and off-spike NLL separately.
- Fall heads: D39 metrics. Delays: per-head gains vs lru round 2 (-0.57 cmd, -0.80 obs) as a reference line.
- Comparisons on 3 seeds (2-SE rule): N2, N3 and N4 vs N1, overall and on the S3-critical heads: grip, motor,
  cmd_delay_ms, obs_delay_ms, payload, slope, side_slope, vx, vy, fall_h05, fall_h10, grip_margin, torque_headroom.
- Prior, baselines (ridge, kinematic, hand stores) on the new data; K1, K2 results.

## 6. Report (REPORTS.md, facts only, no verdicts)
Job ids, node, wall time, updates/s, best-at fraction and early-stop point per run, the spike-label list, step 0
result, the tables above, W2 speed and reset checks, data counts per split, split hash, code hash. Small tables to
`design/experiments/s2_round3_<date>/`; dashboard data at the best checkpoint.

## 7. Not in scope
Job 2 (the final S2: winner ensemble, conformal k, sealed test, TorchScript export, D33) gets its own brief after the
user picks from this report; with N4 in, job 2 may combine at the output (per-head selection, e.g. lru's delay heads,
or a cross-architecture ensemble; D55). For that, save every config's best-checkpoint predictions on val_score and
val_heldout (mu, sigma / p per head per tick) so job 2 can test both without retraining.

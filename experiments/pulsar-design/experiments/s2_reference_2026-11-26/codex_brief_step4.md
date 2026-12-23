# Codex brief 2: S2 step 4, re-predict the 30 screen networks locally and score them with slices (26 Nov 2026)

Same rules as `codex_brief.md`: ANALYSIS scripts only, never edit ${PULSAR_LOCAL}/deep (import it),
write into this folder, follow deep/STYLE.md, python ${PULSAR_LOCAL}/deep/.venv/bin/python, laptop
limits (8 cores, 7 GB RAM, ~11 GB free disk, CPU only, no GPU), stream, no run longer than 2 minutes while you test.
Reuse `reference_data.py` and the other modules you wrote earlier in this folder.

## Inputs
- Checkpoints (copied read-only from param, SHA-256 checked against DONE.json):
  ${PULSAR_LOCAL}/data_s2/screen_812102/runs/<arm>_s<seed>/{checkpoint/final.pt, calibration.json,
  DONE.json, metrics.jsonl}; arms: mlp5 h1 tcn tok mtgru mtgru_spread lru lru_wide tcn_store attn_full; seeds 0-2.
  They were trained with deep commit 6423590; the refactored deep loads them (tests/golden s2b checkpoints).
- Raw data and split as before (./split.json, hash f3282695...). Priors: reuse priors.py (the trainer's prior).

## 1. `repredict.py`: the trainer's own prediction path
Find how the trainer writes val_score_pred.npz / val_heldout_pred.npz (deep/training/prediction.py and where the
run calls it) and reproduce it for one checkpoint on the CPU: same features, fills, scalers, streaming or batch
form, logit shift, sigma floor, c_k. Do not save full predictions (they would be 37 GB). Instead, per episode and
head, return the per-tick loss (Gaussian NLL / cross-entropy, as the trainer scores), mu, sigma or p, and the label,
and hand them to the scorer below. **Correctness check:** recompute whatever calibration.json is computed from and
compare with the stored calibration.json (and with the run's last metrics.jsonl head_gain if you can rebuild its
val_fit subset); print the largest difference. Stop and report if they do not match.

## 2. `slices_score.py`: per guess, arm, seed and slice
For val_score and val_heldout, per head: mean loss minus the prior's mean loss (gain, nats per tick), R2 and 1-sigma
coverage for amounts, PR-AUC for yes/no; n episodes, n ticks. Keep per-episode sums (episodes x heads x slices) so
the bootstrap is cheap; 1000 bootstrap draws over episodes for 95 % intervals.
Slices (per tick):
- time since the episode start: 0-1, 1-3, 3-6, 6-12 s, >12 s;
- before / after the first event of the head's kind in the episode: slip (event_slip) for grip, saturation
  (event_saturation) for motor, action step (event_action_step) for cmd_delay_ms and obs_delay_ms; "none" for others;
- within 1 s before a fall vs not (from the fall column / fall_h10);
- time since the last change of the true value of grip and motor (0-1, 1-3, 3-6, >6 s, never changed).
Pairwise: gain(arm) - gain(h1 same seed) and gain(arm) - gain(best arm of that head, same seed), paired by episode,
bootstrap SE; the 2-SE rule: a win only if delta < -2 SE on every one of the 3 seeds.

## 3. `events_score.py`: push_recent and drop_recent by event
An event starts where the label goes 0 -> 1. Threshold per arm at a 1 % false-alarm rate on ticks with label 0;
per event: detected or not inside its label window, delay from the start to the first tick above the threshold;
report detection rate, median delay, PR-AUC, and the event count.

## Order and time
Test on one run (h1_s0) and one folder first; print the estimated full time for all 30 runs on this laptop (tok and
attn_full are the slowest). Write README sections and the exact full-run commands. Outputs under `out/step4/`.

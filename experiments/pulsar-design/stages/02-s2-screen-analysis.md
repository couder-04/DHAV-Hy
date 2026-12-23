# S2 screen (job 812102): first analysis (26 Nov 2026, design session)

Status: first reading, nothing decided. Data: the implementer's raw copy (deep session scratchpad
`oop/job812102/raw.txt`: 30 DONE.json + last metrics.jsonl line). Table built by
`scratchpad/s2screen/parse.py` (this session), mean over 3 seeds.

**What the number is.** `head_gain` = mean loss of the head minus the prior's loss, nats per sample, on the val_fit
subset at the final update (`deep/training/trainer_logging.py:18`). Negative = better than the prior.
Amount heads: Gaussian NLL; yes/no heads: cross-entropy. NOT yet looked at: val_score with the episode bootstrap,
the held-out driver set, slices by time since start and by evidence. So differences under about 0.1 nat are not read.

## 1. The table by guess group (gain, nats; lower is better)

| Group | Head | mlp5 | h1 | tcn | tok | mtgru | mtgru_spread | lru | lru_wide | tcn_store | attn_full |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fast | vx | -2.17 | -2.48 | -2.78 | -2.77 | -2.81 | -2.83 | -2.92 | -2.93 | -2.78 | -2.79 |
| fast | slip_FL | -1.71 | -1.90 | -2.11 | -2.12 | -1.93 | -1.95 | -2.19 | -2.20 | -2.08 | -2.16 |
| fast | height | -2.19 | -2.17 | -2.34 | -2.29 | -2.08 | -2.09 | -2.21 | -2.21 | -2.25 | -2.23 |
| fast | contact_FL (CE) | -0.25 | -0.25 | -0.26 | -0.26 | -0.25 | -0.25 | -0.26 | -0.26 | -0.26 | -0.27 |
| effort | use_* (16 heads) | ~-1.3 | ~-1.3 | ~-1.3 | ~-1.3 | ~-1.3 | ~-1.3 | ~-1.3 | ~-1.3 | ~-1.35 | ~-1.3 |
| constant | grip | -0.39 | -0.58 | -0.66 | -0.73 | -1.43 | -1.44 | -1.37 | -1.38 | -1.31 | -1.31 |
| constant | slope | -2.39 | -2.63 | -3.14 | -3.21 | -3.57 | -3.54 | -3.57 | -3.55 | -3.59 | -3.58 |
| constant | side_slope | -2.02 | -2.25 | -2.54 | -2.57 | -3.42 | -3.39 | -3.42 | -3.36 | -3.45 | -3.45 |
| constant | rolling | -0.09 | -0.09 | -0.13 | -0.15 | -1.06 | -1.00 | -0.92 | -0.93 | -1.04 | -0.85 |
| constant | motor | -0.01 | -0.08 | -0.09 | -0.14 | -0.37 | -0.55 | -0.30 | -0.27 | -0.31 | -0.24 |
| constant | cmd_delay_ms | -0.07 | -0.09 | -0.12 | -0.10 | -0.37 | -0.27 | -0.58 | -0.67 | -0.89 | -0.82 |
| constant | obs_delay_ms | -0.09 | -0.10 | -0.14 | -0.13 | -1.07 | -1.10 | -2.12 | -2.47 | **-2.93** | -2.85 |
| piled | payload | **-1.12** | -0.90 | -0.77 | +4.30 | +1.58 | +0.71 | -0.90 | +0.71 | +1.39 | -0.94 |
| piled | stickiness | -0.06 | -0.12 | -0.18 | -0.25 | +87.9 | +103.3 | +1.16 | +3.13 | +93.9 | +50.9 |
| no signal | air_drag, battery_r, push_recent, drop_recent | ~0 | ~0 | ~0 | ~0 | ~0 | ~0 | ~0 | ~0 | ~0 | ~0 |
| broken | tick_s | +0.75 | +0.75 | +0.75 | +0.75 | +0.75 | +0.75 | +0.75 | +0.75 | +0.75 | +0.75 |

Cost (updates/s on an A100, from REPORTS): mlp5 90-250, tcn 75-100, tcn_store 70-105, h1 47-175, lru 37-48,
lru_wide 29-48, attn_full 39-46 (offline only), mtgru_spread 24-34, tok 13-17, mtgru 15.

## 2. What it says, group by group, against the maths (theory cards, 25 Nov)

1. **Fast states (speed, slip, height, contact) need only a short window.** Every arm gains a lot. Convolutions or
   recurrence add about 0.3 nat over h1 on vx and slip. Theory: the best form is a short-window filter (can, does).
2. **Effort (use_*) and contacts are the same in every arm.** They are read from the newest frames.
3. **Constants with rare evidence split the arms in two.** Arms whose memory is gated or never fades (lru, lru_wide,
   mtgru, mtgru_spread, tcn_store, attn_full) gain about 1 nat more on grip, rolling, slope; up to 2.8 nats more on
   obs_delay. Arms with fixed averages (h1, tcn, tok) are close to the 0.1 s baseline mlp5.
   - **The clean test is tcn against tcn_store**: the same network, plus 16 learned stores. Fast heads equal
     (vx -2.78 both); obs_delay -0.14 -> -2.93, rolling -0.13 -> -1.04, grip -0.66 -> -1.31.
   - Theory card: "one slip in a 3 s average weighs 1/150" (dilution); the Bayes form is the gated sum b / P.
     tcn has a 5 s average and still ~0 on obs_delay: the dilution, confirmed. tcn_store contains b / P: confirmed.
   - mtgru (keep 0.99, theory reach 2-4 s) still gains on rolling and obs_delay: partly against its card
     (the gate may have learned longer keeps; check with the time slices).
4. **Payload and stickiness are "piled" targets, and long memory makes them worse than the prior.**
   - Both are drawn with a spike: payload 20 % at exactly 0 kg; stickiness 0 except on soft ground.
   - A Gaussian head on a spike + spread target learns a tiny sigma at the spike. Then one off-spike sample costs
     (y - mu)^2 / (2 sigma^2), which is huge. Long-memory arms are more sure of themselves, so they blow up more
     (stickiness +88 to +103 nats). Short arms stay humble and win.
   - h1's calibration factor for payload is c_k = 1.78: its sigma is 1.78x too small. Same sign.
   - This is R9 ("the loss rewards the wrong heads") and test plan E3 (two-part head), now seen in data.
   - Payload also has the trap from the team (H-c): braking and strafing load the knees like a payload.
5. **No signal in any arm:** air_drag, battery_r, push_recent, drop_recent (gain ~0). Either not in the 60 numbers,
   or too rare (push and drop are events of a few ticks).
6. **tick_s is broken:** +0.75 in every arm, equal to 3 decimals. The prior beats every network by the same amount,
   which points to the head (a near-constant target with a sigma floor above its real spread), not to the networks.
   c_k = 0.46 for tick_s agrees. To check in the targets code.
7. **The mean score hides all of this.** mtgru's mean is +0.63 and tcn_store's +0.64 only because of stickiness.
   One head can flip the ranking, so selection must be per guess (already the plan).

## 3. Open before any choice

- Re-score on val_score with the paired episode bootstrap, per head; and on the held-out driver (val_heldout).
- Time slices (0-1, 1-3, 3-6, 6-12 s) and evidence slices (before / after the first slip) for the constants:
  these test the cards' "holds to 12 s" claims directly.
- Look at the payload and stickiness targets: share at the spike; refit with a two-part head (E3) or a wider floor.
- tick_s: check the label and the sigma floor.
All of these read the saved val_pred files: an implementer job, not a design-session run.

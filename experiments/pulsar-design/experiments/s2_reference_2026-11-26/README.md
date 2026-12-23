# S2 reference analysis

The scripts read the 16 local `s2_collect_*_full` folders under
`${PULSAR_LOCAL}/data_s2/s2_32k` and this directory’s `split.json`.
They stream one collect part at a time and process episodes with `deep`’s
label, cleaning and prediction-row code. Each script prints the resolved counts
and writes its CSVs and one `<script>_summary.json` under `out/`.

| Script | Inputs and calculation | CSV outputs |
| --- | --- | --- |
| `label_stats.py` | Supervised train labels for 53 screen heads, two fall heads and four auxiliary heads. Audits the tick period and mass metadata for every split episode, including dropped train episodes. | `label_stats.csv`, `label_stats_episodes.csv` |
| `priors.py` | Train scaler means, standard deviations and base rates. Scores the trainer prior and the floor-adjusted Gaussian prior on both score splits. | `priors.csv` |
| `kinematic_baselines.py` | Seen frames, frame scales and robot geometry. Scores wheel-lock and leg-Jacobian estimates for `vx`, `vx_com` and each wheel’s slip. | `kinematic_baselines.csv` |
| `hand_stores.py` | Seen frames and driver PD settings. Fits the standstill payload calibration on train and scores it alongside the causal grip bound. | `hand_stores.csv` |
| `ridge_baseline.py` | The trainer’s normalized H1 pre-MLP inputs, including the 18 history availability indicators. Fits ridge at train stride 4 and logistic regression on up to 300,000 uniformly sampled stride-4 rows. | `ridge_baseline.csv` |
| `time_scales.py` | Train labels and collector event flags. Computes pooled within-episode variance share, episode-demeaned lag-1 correlation, decay time, and mean absolute derivative. Reports event counts and times from the first recorded tick. | `time_scales.csv`, `time_scales_episodes.csv` |

## Full-run commands

Run from this experiment directory. Ridge defaults to four worker processes
and accepts `--workers 1` through `--workers 6`. Its score CSV records the
lambda picked by minimum `val_fit` MSE for each Gaussian head. Lambda applies
to the sum-of-squares normal equations, with an unpenalized intercept.

```bash
${PULSAR_LOCAL}/deep/.venv/bin/python -B label_stats.py
${PULSAR_LOCAL}/deep/.venv/bin/python -B priors.py
${PULSAR_LOCAL}/deep/.venv/bin/python -B kinematic_baselines.py
${PULSAR_LOCAL}/deep/.venv/bin/python -B hand_stores.py
${PULSAR_LOCAL}/deep/.venv/bin/python -B ridge_baseline.py
${PULSAR_LOCAL}/deep/.venv/bin/python -B time_scales.py
```

For the one-folder test, append
`--dirs ${PULSAR_LOCAL}/data_s2/s2_32k/s2_collect_5399_full --out out/smoke`.
The full count audit matched screen job 812102. Train had 16,738 retained
episodes and 81 blow-up drops. The score sets had 2,102 episodes and 969,563
rows for `val_score`, and 3,755 episodes and 1,752,465 rows for `val_heldout`.
The label statistics and ridge scripts use temporary spill files under their
output directory and remove them on normal exit.

## Scoring and conventions

- Gains are baseline loss minus prior loss, in nats per tick. A negative gain
  favors the baseline. Gaussian gains use physical units with the prior’s head
  floor. `nll_gain_trainer_prior` uses the trainer’s prior spread in physical
  units, which gives the same difference as comparing both losses in normalized
  units. The raw trainer prior loss in `priors.csv` is in normalized units.
  Each baseline fits its Gaussian RMS on `val_fit`. Score CSVs report matched
  prediction counts and the available finite-label counts.
- The wheel-lock rule selects the largest group whose rim speeds span at most
  0.3 m/s. Ties favor the group mean closest to the four-wheel median. The
  median is the fallback if no pair locks. Both speed methods use their
  longitudinal estimate for both velocity heads and subtract it from each rim
  speed for slip.
- The grip bound uses the recorded per-driver `kd_wheel` and `scale_wheel`,
  0.086 m wheel radius and 22.9 kg nominal mass. Wheel torque is the
  unclipped PD request. The payload store averages signed knee torques
  computed from the previous action and the recorded `kp_calf`, `kd_calf`
  and `scale_calf`. It keeps the last completed 1.5 s standstill estimate.
  Standstill requires wheel rim speeds below 0.3 m/s and command components
  below 0.05 m/s or 0.05 rad/s in magnitude.
- Payload is the signed world parameter `payload_kg` copied into every tick.
  The sidecar’s `mass_kg` is the MuJoCo total model mass, including terrain
  geoms. The audit flags offsets from nominal robot mass plus world payload
  over 5 kg and tick-period differences over 1 µs.
- The time-scale analysis uses consecutive finite supervised ticks. For lag-1
  correlation `rho` between 0 and 1, the decay time is
  `-mean_tick_period / log(rho)`. It reports zero for nonpositive `rho` and
  leaves the decay time blank when `rho` is 1 or undefined.

## Step 4. Screen checkpoints

`repredict.py` reads the 30 completed job 812102 runs under
`${PULSAR_LOCAL}/data_s2/screen_812102/runs` and reuses the
train prior in `out/priors.csv`. It checks SHA-256 against `DONE.json` and
uses the trainer’s features, filling, masks, checkpoint scalers and
prediction transforms. Runs are sequential on CPU with four threads by
default. Batches contain at most 32 episodes, capped at four for `tok`
and eight for `attn_full`. The scripts retain episode sums and keep the
current run’s Bernoulli scores in RAM for ranking.

The full-screen check rebuilds `c_k` on all `val_fit` episodes and
recomputes the before/after calibration diagnostics on both score splits.
It also rebuilds the trainer’s deterministic 64-episode fit subset to check
the uncalibrated gain when the logged update matches the checkpoint.
Counts must agree exactly. The floating tolerances are absolute 1e-5 for
calibration and 2e-5 nats per tick for logged gain, plus relative 2e-5 for
both. A discrepancy outside tolerance aborts before publishing that run’s
scores. On `h1_s0` the largest calibration difference was 2.06e-6
and the largest fit gain difference was 4.94e-6 nats per tick.

| Output under `out/step4/` | Contents |
| --- | --- |
| `<run>/repredict_summary.json` | Input identity, split counts, calibration and fit comparisons |
| `<run>/slices_score.csv` | Per head and slice counts, gain, R² and 1-sigma coverage or PR-AUC, with episode bootstrap intervals |
| `<run>/<split>_episode_sums.npz` | Sorted episode keys, head/slice axes, tick counts and sufficient sums for paired scoring |
| `<run>/events_score.csv`, `<run>/event_windows.csv` | Push and drop summaries and event-level detection and delay on each split |
| `pairwise.csv`, `wins.csv` | Paired gain deltas and the three-seed decision |

The full command runs both scorers, `slices_score.py` and
`events_score.py`, from `repredict.py` and then writes the paired
comparisons. Run it from this directory after generating the full-screen
prior with `priors.py`.

```bash
${PULSAR_LOCAL}/deep/.venv/bin/python -B repredict.py
```

The four-thread sample puts all 30 runs at roughly 6.4 hours. The forward
and data-loading benchmark extrapolates to 5.56 hours. Adding the measured
`h1_s0` scoring and output overhead from one folder gives about 50 more
minutes across the screen. The forward sample puts `tok` at about
31 minutes per seed and `attn_full` at about 10 minutes per seed, before
that overhead. These estimates depend on episode lengths and padding.
The `h1_s0` smoke took 34.7 seconds wall time and peaked at about 1 GiB
resident memory. At the smoke’s output size per scored tick, the whole
sweep would write about 2.6 GiB.

The bounded one-folder smoke test and timing sample are reproducible with
these commands. The one-folder calibration summary covers the selected
folder. The full-screen comparison uses all 16 folders.

```bash
timeout 112 ${PULSAR_LOCAL}/deep/.venv/bin/python -B repredict.py --runs h1_s0 --dirs s2_collect_5399_full --out out/step4/smoke
timeout 112 ${PULSAR_LOCAL}/deep/.venv/bin/python -B repredict.py --estimate --dirs s2_collect_5399_full --out out/step4/timing
```

To finish the runs in groups, pass their names to `--runs`, using the
same full split and output directory for each invocation. After all 30
are scored, rebuild the combined comparisons without forwarding again.

```bash
${PULSAR_LOCAL}/deep/.venv/bin/python -B repredict.py --pairwise-only
```

### Slice and event conventions

- Gain is the mean model loss minus the mean trainer prior loss over the
  same finite labels. Negative values indicate lower loss than the prior.
  Gaussian loss uses the calibrated, floor-clamped predictive sigma and the
  trainer’s normalized target scale. R² uses pooled within-slice label
  variance. Coverage counts absolute errors at or below the predicted sigma.
- Episode time is measured from the first recorded tick. Bins are
  `[0,1)`, `[1,3)`, `[3,6)`, `[6,12]` and `>12` seconds.
  First-event slices use the first slip for grip, first saturation for
  motor and first action step for both delays. The event tick is in
  `after`. Episodes with no matching event use `no_event`. Other heads
  have a `none` slice covering all scored ticks.
- The fall slices use the trainer’s `fall_h10` label. Censored ticks are
  excluded from this slice family. Ages of true grip and motor changes
  use consecutive finite values on the recorded timeline. A change tick
  has age zero. The bins are `[0,1)`, `[1,3)`, `[3,6]`, `>6`
  seconds and `never_changed`. Both age axes apply to each head.
- The 95% percentile intervals use 1,000 draws of whole episodes.
  Each draw pools over the sampled ticks. PR-AUC is exact, tie-aware
  average precision. Its intervals use up to 256 score bins, retaining
  every distinct positive threshold in sparse slices. The CSV gives
  the absolute difference between binned and exact point estimates.
  Undefined metrics are blank.
- Comparisons use the same draws and ticks for each pair. The best
  reference is the arm with the lowest overall gain for that head,
  split and seed, selected across all ten arms and held fixed across
  slices. A win requires delta below `-2 × bootstrap SE` on all three
  seeds. One-folder comparisons do not produce a three-seed decision.
- Event windows start at observed `0 → 1` transitions. An episode
  starting positive has no observed onset for that initial window.
  Each run, split and event head fits its own threshold on negative
  scored ticks. A strict exceedance gives at most 1% empirical
  false alarms, including when scores tie. The first exceedance inside
  the positive window sets the delay from onset in recorded seconds.
  Median delay is over detected events.

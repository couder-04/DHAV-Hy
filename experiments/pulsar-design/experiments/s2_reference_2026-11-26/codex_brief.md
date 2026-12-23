# Codex brief: S2 reference analysis on local data (steps 1-3 of the S2 design), 26 Nov 2026

You write ANALYSIS scripts only. Never edit anything under ${PULSAR_LOCAL}/deep (read and import it
only). Write all files into the current folder:
${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/s2_reference_2026-11-26/
Code style: follow ${PULSAR_LOCAL}/deep/STYLE.md (full names with units, one purpose per file,
~40-line functions, NumPy docstrings, Black 100). Python: ${PULSAR_LOCAL}/deep/.venv/bin/python
(import deep.* from there). Do not run anything that takes longer than 2 minutes; test on ONE collect folder with a
`--dirs` option, and print the exact command for the full run.

Machine limits (laptop): 8 cores, 7 GB RAM, 11 GB free disk. Stream episode by episode, use at most 6 worker
processes, never load all data into memory, never write a pack. Outputs: CSV + one summary JSON per script under
`out/`.

## Data
- Raw collect folders: ${PULSAR_LOCAL}/data_s2/s2_32k/s2_collect_*_full/ (16 folders, part_*.npz +
  part_*.json, collect.json).
- Split: ./split.json (rebuilt locally; split_hash f3282695..., equal to the screen job 812102).
- Use deep's own code for everything the training used, so the ticks and labels are the same as in the screen:
  episode loading and labels (deep/data/episodes.py, deep/data/labels.py), the cleaning cut and blow-up drops
  (deep/data/cleaning/), targets and floors (deep/s2/targets/), H1 features (deep/s1/history.py,
  deep/s2/features/), and the trainer's prior and scored-row selection (deep/training/, find where `self.prior`
  and the val_score rows are built). Read the code; do not reimplement what exists.
- Check: the scored row counts must equal the screen's DONE.json: val_score 2,102 episodes, 969,563 rows;
  val_heldout 3,755 episodes, 1,752,465 rows; train 16,738 episodes after blow-up drops (81 dropped). Print them.

## Scripts to write (one file each)
1. `label_stats.py` (step 1): per head (all 53 screen heads + fall_h05, fall_h10 + aux grip_margin, torque_headroom,
   grip_bound, motor_bound) on train: n, NaN share, mean, std, min, p1, p50, p99, max, share at the most common value
   (spike share; for payload the share at exactly 0 kg, for stickiness at 0 N), positive share for yes/no heads.
   Also `tick_s` per episode against collect metadata `period_s`, and `payload` against `mass_kg` (one part file
   shows mass_kg 502.9 with deck_m 0.01: report how payload is defined and any episodes with odd mass).
2. `priors.py` (step 2): the trainer's prior per head (mu_0, sigma_0 with the head's floor, or base rate p_0) fitted on
   train, and its mean loss per tick on val_score and val_heldout (Gaussian NLL / cross-entropy, as the trainer
   computes it), plus H(p_0) for yes/no heads.
3. `kinematic_baselines.py` (step 2): no training; from the 60 frame numbers only (unscale with deep's frame layout):
   vx from wheels `r * mean(omega over wheels in contact)` (r = 0.086 m; contact from the wheel-speed lock rule you
   define and document); vx from legs `max over legs of R dq_w + L1 cos(q_t) dq_t + L2 cos(q_t + q_c)(dq_t + dq_c)`
   (R 0.086, L1 0.25, L2 0.221; joint angles are relative to the default pose: add the default joint positions from
   the robot constants in deep); slip per wheel = r omega - v. Sigma = RMS error on val_fit. Report the Gaussian NLL
   gain over the prior on val_score and val_heldout for vx, vx_com, slip_*.
4. `hand_stores.py` (step 2): grip floor `mu_lb(t) = max over past ticks of |F_x| / F_z`, `F_x = tau_w / r`,
   `tau_w = kd_wheel (omega_target - omega)` (wheel kd and action scale from the driver/robot constants in deep;
   document what you use), `F_z = m g / 4` with nominal mass; payload from the mean knee torque (PD law on the
   previous action) over standstill windows (all commands ~0 and wheel speed below 0.3 m/s for 1.5 s), linear fit
   `m_hat = (tau - tau_empty) / s` on train. Sigma per head from val_fit residuals. Gain over the prior per tick.
5. `ridge_baseline.py` (step 2): inputs = the H1 features exactly as the trainer builds them for the h1 arm (F1, F2, F3,
   with the same fill and scaling); train ticks at stride 4; accumulate X^T X and X^T y per worker and sum (do not
   hold X); lambda from a grid scored on val_fit; mu = w^T x; sigma per head = RMS residual on val_fit; yes/no heads:
   logistic regression on a 300k-row train sample. Gain over the prior on val_score and val_heldout for all heads.
   Estimate the full-run time on this laptop from the one-folder test and print it.
6. `time_scales.py` (step 3): per head on train: within-episode variance share (1 - ICC), lag-1 autocorrelation
   and the autocorrelation time in seconds, mean |dy/dt|; per episode: time of the first slip, number of
   saturations, number of action steps, number of true grip changes (from the grip label) and their times.

Write a short `README.md` listing each script, its inputs, outputs and the commands for the full run.

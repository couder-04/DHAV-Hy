# Brief: S2 ceilings, baselines, controls and the standard report (design session, 26 Nov 2026)

For the implementer in `deep`. Follow deep/STYLE.md. Design decisions are not yours: report numbers, ask if unclear.
Data: the packed set and split of job 812102 (`pulsar_runs/s2_full_20261126_r2/inputs/`, split hash f3282695...),
read only. Score on val_score (2,102 episodes) and val_heldout (3,755) with the paired episode bootstrap
(`experiments.compare`), 3 seeds where a model is trained. Placement (param_iuac rpgpu009 or another node) is the
user's call: ask before submitting.

> **Status (26 Nov, 22:40, design session):** tasks 1 (prior per head), 2 (ridge, kinematic and hand-store
> baselines) and 4 (tick_s check) are DONE by the design session on local data:
> `design/experiments/s2_reference_2026-11-26/out/` (priors.csv, ridge_baseline.csv, kinematic_baselines.csv,
> hand_stores.csv, label_stats.csv). Do not redo them. Still open for you: task 3 (K1, K2, K5: GPU training) and
> task 5 (the reusable report module, which must reproduce those CSVs).

## Tasks
1. **Prior per head**, saved as a file: amount heads mu_prior, sigma_prior, prior NLL; yes/no heads base rate p,
   share of positive ticks, ceiling H(p) = -p ln p - (1-p) ln(1-p); per head the share of ticks at the spike value
   (payload 0 kg, stickiness 0 N).
2. **C2 baselines** on the same split and ticks, as gain over the prior per head:
   - ridge on the H1 features (F1, F2, F3) at stride 4 (as planned in the job graph, C2);
   - kinematic: vx from wheel odometry r * omega over wheels in contact; vx from leg kinematics
     `R dq_w + L1 cos(q_t) dq_t + L2 cos(q_t + q_c)(dq_t + dq_c)` (hybrid_gait superspeed, R 0.086, L1 0.25, L2 0.221);
     slip from odometry; contact from wheel-speed lock;
   - hand evidence stores: grip `mu_lb = max |F_x| / F_z` over the episode; payload from mean knee torque (PD law
     on the previous action) while standing still (all commands ~0, speed < 0.3 m/s for 1.5 s).
3. **Controls** (as in the job graph): K1 oracle input per head (the head's truth fed as an extra input; gain must
   reach close to the label's own floor, else the head, scaler or loss is broken); K2 shuffled labels (gain must be
   ~0, else a leak); K5 attn_full trained to convergence (3x the screen's 23,220 updates, 3 seeds) as the ceiling.
4. **tick_s check** (user decided 26 Nov, D27: keep tick_s and record the real period): label mean, spread and
   range in the pack, per episode and within episodes; whether it equals the period actually used
   (`policy_dt x (1 + loop_rate)`, actuators.py:155) for the data version collected; whether the head is masked,
   scaled, floored or cut by the cleaning rule (cleaning/rules.py:103) so that its loss cannot move; why every arm
   gives +0.75 nats. If the label is not the period actually used per tick, record that period in collection (a
   change for future data; report, do not re-collect without the user).
5. **Standard report code** (user's rule, 26 Nov: the same tables after every training, reusing the code): a
   module in deep that writes `runs.csv` (one row per run) and `head_gains.csv` (run x head: gain, loss type, c_k)
   from any screen or training folder, plus the per-head val_score bootstrap table. Layout to copy: the design
   session's scratchpad scripts `s2screen/parse.py` and `make_csv.py` and the "S2 Screen Results" page.

## Report back (REPORTS.md)
One table per head: prior NLL, ridge gain, best kinematic gain, hand-store gain, K1, K2, K5 (mean and seed spread),
best screen arm (val_score, bootstrap 95 % interval); n episodes for each; the tick_s finding; job IDs and times.
No verdicts.

## How each reference number is computed (design session, 26 Nov; added on the user's question)

All on the same split and scored ticks; fitted on train (or val_fit where a spread is fitted), scored on val_score
(and val_heldout), mean loss per tick, paired episode bootstrap for intervals. Gain = L(method) - L(prior).

**Prior.** Amount head: mu_0, sigma_0 = mean and std of y over train ticks;
`L_prior = mean[ 0.5 ln(2 pi sigma_0^2) + (y - mu_0)^2 / (2 sigma_0^2) ]`.
Yes/no head: p_0 = share of 1s on train; `L_prior = mean[ -(y ln p_0 + (1 - y) ln(1 - p_0)) ]` (= H(p_0) when the
shares match).

**Ridge (C2).** Inputs x = the H1 features (F1 raw 10 frames, F2 thinned 8, F3 averages: 1,200 numbers), standardised
on train. Train ticks at stride 4. `w = (X^T X + lambda I)^-1 X^T y`, lambda by val_fit. mu = w^T x;
sigma = RMS of the residual on val_fit (one per head). Yes/no: logistic regression with the same inputs.

**Kinematic (no training).** vx from wheels: `v = r mean(omega_w over wheels in contact)`, r = 0.086 m.
vx from legs: `v = max over legs of R dq_w + L1 cos(q_t) dq_t + L2 cos(q_t + q_c)(dq_t + dq_c)` (R 0.086, L1 0.25,
L2 0.221 m). slip = r omega_w - v. contact = wheel speed locked to v within a tolerance. sigma = RMS error on val_fit.

**Hand evidence stores (no network).**
- Grip floor: wheel torque `tau_w = k_d (omega* - omega)`, push `F_x = tau_w / r`, load `F_z = m g / 4`;
  `mu_lb(t) = max over ticks <= t of |F_x| / F_z`. Worked: tau_w 1.2 N m -> F_x 14 N; F_z 56 N -> mu_lb 0.25.
- Payload: knee torque `tau_k = k_p (q* - q) - k_d qdot` (PD law on the previous action), averaged only while
  standing still (commands ~0, speed < 0.3 m/s for 1.5 s); `m_hat = (tau_k - tau_empty) / s`, tau_empty and slope s
  fitted on train (Ajhithesh: about 0.4 N m per kg).

**K1, oracle input.** The same network, with the head's own truth (standardised) added as an input at every tick.
Best possible gain for an amount head is set by its floor: `log(sigma_floor / sigma_0)`; e.g. sigma_0 = 2 m/s,
floor 0.01 m/s -> -5.3 nats. If K1 stays far from this, the head, scaler, mask or loss is broken.

**K2, shuffled labels.** Labels moved to another training episode (episodes permuted), inputs unchanged; scored on
real validation labels. Expected gain about 0 or above. A gain below about -0.05 nats means the network can spot the
episode or the world from the inputs in a way that leaks into the score.

**K5, ceiling.** attn_full (whole episode visible) trained 3x longer (69,660 updates), 3 seeds.

**Share captured.** `share = (L_baseline - L_best) / (L_baseline - L_ceiling)`, with the best of ridge, kinematic
and hand store as the baseline. Worked (made-up numbers): baseline -0.10, best -2.93, ceiling -3.20 -> 2.83 / 3.10 = 91 %.

## Standing rule (user, 26 Nov, ledger D26)
Make prior + baselines + K2 part of every training job's standard report (task 5's module), so they run each time.
K1 and K5 run only when the guess set or the architecture changes.

# Brief: full per-guess scoring of the S2 screen (job 812102), with slices (design session, 26 Nov 2026)

For the implementer in `deep`; deep/STYLE.md; read only on the run folders; numbers, no verdicts. This is analysis
of saved predictions, but it reads 30 runs x 2 prediction files (val_score 969,563 rows, val_heldout 1,752,465 rows
per run), so it runs as a job (no work on login nodes). Placement: ask the user.
Input: `pulsar_runs/s2_full_20261126_r2/screen/runs/<arm>_s<seed>/{val_score_pred,val_heldout_pred}.npz`, the pack
and split in `inputs/` (split hash f3282695...). Use the existing comparator (`experiments.compare`, paired episode
bootstrap) and `evaluate.slice_masks`.

## Tasks
1. Per guess x arm x seed, on val_score and on val_heldout: gain over the prior (NLL for amounts, cross-entropy for
   yes/no), R2, 1-sigma coverage, c_k; 95 % bootstrap interval over episodes; n episodes and n ticks.
2. Pairwise against h1 and against the best arm of each guess: the 2-SE rule on all 3 seeds (a win only if
   delta > 2 SE on every seed).
3. Slices for every guess: time since the start (0-1, 1-3, 3-6, 6-12 s); before / after the first event of its
   kind (slip for grip, saturation for motor, an action step for the delays); within 1 s of a fall or not;
   held-out driver (val_heldout); **time since the last change of the true value** (grip and motor; bins 0-1, 1-3,
   3-6, >6 s; user's point on forgetting, 26 Nov).
4. Events by event (user agreed, 26 Nov): for push_recent and drop_recent, detection rate and delay per event against
   delta-v or drop height, PR-AUC, share of positive ticks and the ceiling H(p).
5. Write the results through the standard report module (brief_s2_ceilings.md task 5) so the same tables come out of
   every later job: runs.csv, head_gains.csv, plus head_slices.csv (run x guess x slice).

## Report back (REPORTS.md)
Per guess group: the winning arm by the 2-SE rule (or "tie"), with intervals; the slice tables; job IDs and times.

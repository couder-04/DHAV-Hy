# Brief: S2 step 4, seeds 1-2 of the screen on a GPU (design session, 26 Nov 2026, user chose the implementer)

The design session runs seed 0 of all 10 arms on the laptop CPU now (results in its own folder). You run the other
20 runs (seeds 1 and 2) with the SAME analysis scripts, on param_iuac rpgpu009 (reservation iitp), and bring the
small outputs back. Numbers only, no verdicts. Ask the user before submitting.

## Scripts (written by Codex for the design session, checked there)
`pulsar-design-wt/design/experiments/s2_reference_2026-11-26/` — README.md, `repredict.py` (re-predicts a screen
checkpoint with the trainer's own path, then runs `slices_score.py` and `events_score.py`), `priors.py`, the shared
modules (`reference_data.py`, `step4_*.py`, ...), `split.json` (rebuilt from the 16 raw folders, hash
f3282695..., equal to job 812102), `out/priors.csv` (the train prior; copy it, do not refit).
Check on h1_s0 (laptop): c_k within 7.5e-8 of calibration.json, logged fit gain within 4.9e-6 nats.

## What to do
1. Copy that folder to a NEW folder in your scope on param (e.g. `pulsar_runs/s2_step4_20261126/`); never into a
   folder a running job uses.
2. Point it at param's data: raw folders `pulsar_data/s2_32k/s2_collect_*_full` (`--dirs`), checkpoints in
   `pulsar_runs/s2_full_20261126_r2/screen/runs/<run>/` (the script reads the laptop path
   `~/InterIIT26/data_s2/screen_812102/runs`; add a `--runs-dir` option in your copy, nothing else).
3. Add a device option (`--device cuda`) in your copy if the forward is CPU-only; keep every scoring line the same.
   Re-run the h1_s0 check (`--check-only --runs h1_s0`) first on the GPU: it must match the laptop numbers above.
4. Run `--runs` = all *_s1 and *_s2 (20 runs), as one sbatch job, both A100s, in parallel processes.
5. Bring back per run: `out/step4/<run>/` (repredict_summary.json, slices_score.csv, *_episode_sums.npz,
   events_score.csv, event_windows.csv) into the same path in the design folder on the laptop
   (`design/experiments/s2_reference_2026-11-26/out/step4/`). The design session then runs `--pairwise-only` for the
   3-seed 2-SE rule.

## Report back (REPORTS.md)
Job ID, elapsed, GPU memory, runs done/failed, the h1_s0 GPU check numbers, and the copy-back path.

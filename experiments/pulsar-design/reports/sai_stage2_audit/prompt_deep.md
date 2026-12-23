You are auditing a teammate's ML repo in the current folder (stage2-policy). It trains a "state guesser":
from a history of 60-number robot observation frames (50 Hz) it predicts 18 hidden physical quantities
(vx, vy, vz, height, 4 contacts, 4 wheel slips, grip, payload, slope, motor_strength, push_x, push_y) with a
Gaussian mean+sigma head trained by NLL. Robot: wheeled quadruped, 16 joints, wheel radius 0.086 m.
Read ALL .py files, README.md, evaluation_report.md, evaluation_summary.json, checkpoints/*.json, data/*.json.
Report as an engineering audit, terse, every claim with file:line. No praise. Sections:
1. Data generation (collect_rollouts.py): driver policy, command ranges, randomisation ranges and when resampled,
   exactly how EACH of the 18 targets is computed (formula + line). Flag any target that is wrong, leaks from the
   inputs, is constant within an episode, or has impossible values (metadata: height up to 1.87 m, vx up to 4.74).
2. Train/val split (dataset.py, train.py, collect_rollouts.py): by episode or by window? leakage? episode count.
3. Model + loss: exact architecture, parameter count, sigma parametrisation and clamps.
4. Metrics: R2, coverage, ECE definitions; which split they are computed on; checkpoint selection.
5. Inconsistencies between README tables, evaluation_report.md tables and the JSON files.
6. guesser_v2.py: what it does; is it used in training/eval.
7. Tests: what they test and what they do not.
8. Top 8 bugs/risks ranked by how much they change the conclusions. Quote numbers exactly. Mark guesses.

# Review: stage2-policy (Sai): Stage 2 privileged-state guesser

Reviewer: Claude (Opus), read-only, 29 Nov 2026. No network, nothing run except reading JSON files.
This repo is an estimator, not a policy. Sections 3-5 are adapted: graph, training, loss.

Labels: **FACT** = seen in code or logs. **CLAIM** = only in a README or report. **GUESS** = my inference.

## 1. Summary

- FACT: a supervised network maps a history of 60-number frames to 18 targets, each with a mean and a sigma
  (`constants.py:19-38`, `models.py:323-398`). It is trained with Gaussian NLL (`loss.py:20-66`).
- FACT: the data is 40 episodes and 7,800 samples, recorded in MuJoCo by driving one fixed policy
  `A_1106_FAST_cap3.5` (`collect_rollouts.py:388`, `data/dataset_metadata.json`).
- CLAIM (`README.md:29-46`): mean R² 0.548, 1-sigma coverage 74.3 %, "honest and safely conservative".
- FACT: these numbers match `checkpoints/guesser_multiscale_50_multiscale_metrics.json`. They are NOT on held-out episodes.
  The train/val split is a random split of overlapping windows from the same 40 episodes (`collect_rollouts.py:510-513`).
  The best epoch is picked on that same val set (`train.py:198-218`). So the per-episode constants (grip, payload,
  motor strength) leak, and every number is optimistic.
- FACT: the height label is wrong on slopes and stairs. The recorded height range is −0.064 to 1.871 m
  (`data/dataset_metadata.json`) for a robot that stands at 0.44 m (section 9).
- FACT: no model weights are in the repo, only metric JSON files. No observation noise is added during collection.
  `guesser_v2.py` is never trained or evaluated.

## 2. Map of the repo

| Role | Files |
|---|---|
| Data | `collect_rollouts.py` (needs `/home/USER/Desktop/RL/recurrent/...`, not in the repo: `:50-60`, `:74`, `:388`), `dataset.py` |
| Model | `models.py` (`Stage2Guesser`, multi-scale and single-scale), `guesser_v2.py` (V2 with wheel odometry and optional GRU; only in tests) |
| Loss and metrics | `loss.py` |
| Train | `train.py`, `train_all.py` (4 configs) |
| Evaluate | `evaluate.py`, `run_evaluation.py`, outputs `evaluation_report.md`, `evaluation_summary.json`, `calibration_plot.png` |
| Tests | `tests/*.py`, `test_implementation.py` |
| Docs | `docs/sota_wheeled_quadruped_synthesis.md` (literature) |

Checkpoints: FACT, none. `checkpoints/` holds only `*_metrics.json` and `training_suite_summary.json`. These point to
`/home/USER/Desktop/RL/stage2/checkpoints/guesser_*_best.pt`, which is not included. There is no deployed file. Data: only
`data/dataset_metadata.json`. The `.npz` files are not included.

## 3. Inference graph (multi-scale, the headline model)

- Input: (B, 50, 60), step-major, oldest first (`collect_rollouts.py:489-497`, `models.py:228-256`). No input normalisation.
  The obs scales are the deploy scales (gyro ×0.25, joint velocity ×0.05; `collect_rollouts.py:297-305`).
- Branch 1, recent: the last 6 frames → Conv1d(60→64, k3) → Conv1d(64→32, k3) → Linear(192→128) (`models.py:187-195`, `:238`).
- Branch 2, thinned: frames 0, 5, …, 45 of the 50, so the newest frame 49 is not included (`models.py:243`). Then the same conv stack → Linear(320→128).
- Branch 3, stats: means over the last 10, 25 and 50 frames plus the 50-frame std → MLP 240→128→64 (`models.py:247-252`).
- Fusion: Linear(320→256), ELU, LayerNorm (`models.py:221-226`).
- Head: separate mu and sigma MLPs 256→128→18. log σ is hard-clamped to [−6, 3] (`models.py:282-312`).
- Output in raw units: m/s, m, 0/1, N, kg. No target normalisation.
- Parameter count: needs running code; not computed.
- No state is kept between calls. With fewer than 50 frames, the oldest frame is repeated (`models.py:231-235`).
- `Stage2GuesserV2` (`guesser_v2.py:141-299`) adds 4 wheel-odometry features and an optional GRUCell. It is untrained.

## 4. Training

FACT (`train.py:107-218`, `train_all.py:22-59`):
- AdamW, lr 1e-3, weight decay 1e-4, cosine schedule to 5 % over 25 epochs.
- Batch 128 in `train_all`, 256 by default. Gradient clip 1.0. Seed 42.
- Best checkpoint by val NLL.
- Four runs: multi-scale 50, single-scale 6 / 25 / 50.
- CLAIM `README.md:145` says `--epochs 50 --history-len 50`. The argparse flag is `--history_len` and `--data_path` is required
  (`train.py:263-267`), so the README command fails as written.

Data collection (FACT, `collect_rollouts.py:195-374`, `:403-475`):
- MuJoCo, policy dt from the deploy file, a PD loop computed in Python, the starter-kit `ActuatorModel` clip.
- Then `ctrl = tau × motor_strength` (`:356`), so motor strength scales torque after the clip.
- 4 s episodes (3 s on stairs), 6 command profiles. vx up to 4.0 m/s commanded; up to 4.74 m/s measured.

## 5. Loss

| Term | Formula | Weight | Where |
|---|---|---|---|
| Gaussian NLL per target | 0.5 (y−μ)² e^(−2 log σ) + log σ | 1, summed over 18 targets, mean over batch | `loss.py:47-66`, `train.py:165` |

- Every target uses the same Gaussian. The 4 contacts are 0/1 labels. A Gaussian fits them badly, and their "coverage"
  has no meaning (FACT: labels at `collect_rollouts.py:144-145`).
- Push is zero in most samples (only 40 % of episodes have one burst of 0.1-0.3 s: `:453-459`). The net predicts about 0
  with a wide σ. R² is −0.000 / −0.002, yet "coverage" is 88.8 % / 81.1 %. High coverage here means no skill, not honesty.
- The hard clamp on log σ gives zero gradient outside [−6, 3] (`models.py:311`). This is a minor risk.
- The sum over targets with raw units is fine for NLL in principle. But no target is normalised, so the mu head
  must output values from 0.004 rad (slope error) up to tens of N (push). GUESS: this slows learning of the small targets.

## 6. Domain randomisation in the data

FACT (`collect_rollouts.py:434-461`):

| Parameter | Range |
|---|---|
| friction | U(0.4, 1.2), floor and wheels both set (MuJoCo uses the max of the pair) |
| payload | {0, 1, 3, 5, 8} kg, base mass only, no CoM shift |
| motor strength | U(0.85, 1.15). The docstring says 0.8-1.2 (`:11`, `constants.py:35`) |
| slope | U(−0.15, 0.15) rad, only in profile 4 (1/6 of episodes) |
| stairs | half of profile 5 |
| push | p = 0.4, ±35 N, 0.1-0.3 s, once |
| pose command | h [−0.10, 0.04], pitch ±0.15, roll ±0.10 |

Missing for the rules or for S2's needs:
- observation noise (none is added; README `:15-21` lists "contract noise", but the collector does not apply it)
- latency or delay
- payload ≥ 10 kg with CoM ±7 / +14 cm
- 250 N push
- soft ground
- speeds above 4 m/s
- more than one policy (all data comes from one driver policy)
- more than 40 episodes

## 7. Evaluation evidence

- FACT: `run_evaluation.py:30-66` evaluates on `data/val.npz`. That is the same random-window split used to pick the best epoch.
  It is the only "held-out" set. `evaluation_report.md:5` calls it "held-out episode rollouts". That is not true.
- FACT: N val = 1,560 windows (20 % of 7,800), from the same 40 episodes as train. There is effectively 1 seed (42).
- FACT, numbers (`checkpoints/guesser_multiscale_50_multiscale_metrics.json`):
  - vx R² 0.979, slope 0.907, slips 0.77-0.85, grip 0.667, motor strength 0.721
  - payload 0.296, contacts 0.22-0.36, push about 0
  - These agree with the README table.
- GUESS: with the window leakage, grip, payload, motor strength and slope (constant per episode) are partly memorised. Their
  true held-out R² is unknown and likely lower. Needs an episode-level split to measure.
- FACT: "best history layer" (README column) comes from the single-scale ablation (`evaluate.py:276-324`). The R² values in the same
  table come from the multi-scale model. The labels "Running avg (50f)" and "Thinned (25f)" (`README.md:33-41`) do not match what
  the ablation compared (single-scale conv at 6 / 25 / 50).
- Not tested at all: the organiser actuator settings or physics code, and noise.

## 8. Rule check

- It is training-time and estimation only. It uses privileged labels for supervision, which is allowed.
- No policy, no switching, no gain changes.
- Reproducibility: FACT, it cannot be rebuilt from the repo. The collector imports `sim2sim_mujoco_dhav1w`, `_actuator`, `_contacts`
  and the XML scenes from `/home/USER/Desktop/RL/recurrent` (`collect_rollouts.py:50-74`). It uses a policy file
  `SUBMISSION_READY/A_1106_FAST_cap3.5` (`:388`). Data and weights are absent.
- Licences: none declared. No LICENSE file. `guesser_v2.py:4` cites arXiv:1805.10410 (Kumar et al.).

## 9. Bugs and risks

1. **Train/val leakage.** `collect_rollouts.py:510-513`, `dataset.py:186-205`. Random split over sliding windows, which overlap by 49 of 50
   frames. Failing scenario: a val window at step t and a train window at step t+1 of the same episode share 98 % of their input and
   the same grip label, so val R² measures memory, not generalisation. Fix: split by episode, and add a separate test set.
2. **Selection on the test set.** `train.py:198-218` plus `run_evaluation.py:45`. The best epoch is chosen on the reported set.
3. **Height label sign error on slopes.** `collect_rollouts.py:97-99`, `:134-138`.
   - The floor is rotated by quaternion (cos θ/2, 0, sin θ/2, 0), a rotation by θ about y. Its normal is R_y(θ)·ẑ = (sin θ, 0, cos θ).
   - The code uses n = (−sin θ, 0, cos θ). So the label error is about 2·x·sin θ and grows with distance travelled.
   - Example: θ = 0.15 rad, x = 8 m (2 m/s for 4 s): error ≈ 2.4 m.
   - FACT check: the dataset height range reaches 1.871 m and −0.064 m (`data/dataset_metadata.json`).
4. **Height label on stairs is world z.** `collect_rollouts.py:139-140`: `base_pos[2]` on the stairs scene. It is not height above the local terrain.
5. **No observation noise.** `collect_rollouts.py:280-306` builds clean observations. A guesser trained on clean data and run on
   noisy real data (gyro bias, ±0.5 joint-velocity noise) has unknown error. Its σ was never calibrated under noise.
6. **Slip label uses body vx for every wheel.** `collect_rollouts.py:148-156`.
   - In a turn in place, vx ≈ 0 but the wheels spin, so the slip label is 1 with no real slip.
   - Lateral motion and the yaw-induced wheel speed (±ω·track/2) are ignored.
   - The wheel joint speed is relative to the calf, so leg swing adds to it.
   - The slip R² of 0.77-0.85 partly learns this artefact. GUESS.
7. **Slope target is world-fixed while the robot yaws.** `collect_rollouts.py:423-426`: wz up to ±0.5 rad/s on slopes, so over 4 s the heading
   can change by up to 2 rad. The felt pitch changes, but the label stays θ. The label is ambiguous. GUESS.
8. **Push target is the instantaneous force** (`collect_rollouts.py:264-270`, `:318-319`). It is labelled at the same step the push starts.
   No history can show it before its effect, so R² ≈ 0 is expected.
9. **History padding fraction.** The first 49 windows of each episode are partly padded with a repeated first frame (`collect_rollouts.py:491-492`).
   With 200-step episodes, about 25 % of samples have padded history. This biases the "slow" features. FACT for the count, GUESS for the effect.
10. **The V2 FIR filter is not causal.** `guesser_v2.py:136-138`: `conv1d(padding=5)` with length 10, then the last output. The last output averages
    5 real frames and 5 zero pads. The "latest bias" is shrunk toward 0 by about half. Hann smoothing is not a notch (the docstring at
    `:56` says notch). The wheel yaw rate (`:102-106`) assumes the wheel joint speed is ground speed and that the left/right axis
    signs match. Not checked against the XML (assets not in the repo).
11. **Doc and range drift.** Motor strength is 0.85-1.15 in the code (`:441`) but 0.8-1.2 in the docstrings (`:11`, `constants.py:35`). Payload
    max 8 kg is below the rules' ≥ 10 kg.
12. **Pi latency:** small convs and MLPs. GUESS: fine. Not measured.

## 10. Sim-to-real

- Present: friction, payload mass, motor strength, slope and small pushes in the data. The starter-kit actuator clip.
- Missing:
  - noise, delay, gyro bias
  - CoM shift and payload ≥ 10 kg
  - soft ground
  - the organisers' exact physics code path (the collector writes its own PD loop: `:342-356`)
  - more than one driving policy

  An estimator trained on one policy's state distribution will shift when S4's policy differs. GUESS, but this is standard.

## 11. For S4

Reuse:
- The multi-scale encoder idea: recent conv, thinned, and running mean/std (`models.py:162-256`). It is a cheap way to give slow constants a 1 s view.
- Separate mu and sigma heads with a clamped log σ (`models.py:259-320`).
- The calibration report across many nominal levels with ECE (`evaluate.py:172-231`). Reuse it, but per target and on held-out episodes.
- The parsimony rule for choosing history depth (`evaluate.py:276-324`).

Avoid:
- Window-level random splits.
- Selecting the epoch on the report set.
- Gaussian NLL for binary contacts (use a Bernoulli head).
- Labelling instantaneous pushes.
- World-z or wrong-sign height labels.
- Clean, noise-free training data.
- Data from a single driver policy.
- Reading "high coverage" as honesty when R² ≈ 0.

S4 consumes S2's μ and σ, so these label and leakage bugs would pass straight into the policy's inputs.

## 12. Coverage

- **Read fully line by line:**
  - `collect_rollouts.py`, `dataset.py`, `loss.py`, `models.py`, `train.py`, `train_all.py`, `guesser_v2.py`
  - `constants.py`, `__init__.py`, `requirements.txt`, `README.md`
  - `evaluate.py` lines 1-396 (the report-writing tail after that was skimmed)
- **Read in part:** `run_evaluation.py` (grep of paths and flow), `evaluation_report.md` (first 40 lines),
  `data/dataset_metadata.json`, `checkpoints/*multiscale_metrics.json`, `checkpoints/training_suite_summary.json`, the keys of `evaluation_summary.json`
- **Not opened:**
  - `tests/*.py`, `test_implementation.py`
  - `docs/sota_wheeled_quadruped_synthesis.md`
  - `calibration_plot.png`
  - the single-scale metric JSONs other than the suite summary

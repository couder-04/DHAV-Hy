### 1. Data Generation (`collect_rollouts.py`)

* **Driver policy**: Single frozen policy `/home/USER/Desktop/RL/SUBMISSION_READY/A_1106_FAST_cap3.5/final.pt` with `deploy.yaml` (`collect_rollouts.py:388-389`), loaded via `PolicyRunner` (`169-193, 394`). Runs every `decimation` physics steps (`228, 279`). PD torques (`350-356`) are computed and written to `data.ctrl[:]` only at the 50 Hz policy step rather than every physics substep (`279, 356, 358`). No fall/flip termination exists (`261-358`).
* **Command ranges & resampling**: Sampled **once per episode** and held constant for the entire episode (`403-437, 466-467`). Cyclic `cmd_profile = ep_i % 6` (`406`):
  * `0` (pure forward, `407-410`): `vx ~ U(0.5, 3.5)`, `vy = 0`, `wz = 0`
  * `1` (med + steer, `411-414`): `vx ~ U(0.8, 2.5)`, `vy ~ U(-0.3, 0.3)`, `wz ~ U(-1.0, 1.0)`
  * `2` (sprint, `415-418`): `vx ~ U(2.5, 4.0)`, `vy ~ U(-0.1, 0.1)`, `wz ~ U(-0.3, 0.3)` (exceeds `cap3.5` policy & docstring `[-1.0, 3.5]` at `5`)
  * `3` (low speed, `419-422`): `vx ~ U(-0.5, 1.0)`, `vy ~ U(-0.4, 0.4)`, `wz ~ U(-1.5, 1.5)` (docstring `5` claims `vy [-0.5, 0.5]`)
  * `4` (slope, `423-426`): `vx ~ U(0.5, 2.0)`, `vy ~ U(-0.2, 0.2)`, `wz ~ U(-0.5, 0.5)`
  * `5` (stairs/flat, `427-430`): `vx ~ U(0.5, 1.5)`, `vy = 0`, `wz ~ U(-0.3, 0.3)`
  * `cmd_pose` (`434-437`): `pose_h ~ U(-0.10, 0.04)`, `pose_p ~ U(-0.15, 0.15)`, `pose_r ~ U(-0.10, 0.10)`.
* **Randomisation ranges & resampling**: All physical parameters sampled **once per episode** (`439-461`):
  * `grip ~ U(0.4, 1.2)` (`439`), written to `geom_friction[...][0]` for `"floor"` and 4 wheel geoms (`220-226`). *(Guess: stair step geoms in `scene_stairs.xml` are not named `"floor"`, so stair surface friction is not updated.)*
  * `payload_kg` (`440`): discrete choice `{0.0, 1.0, 3.0, 5.0, 8.0}` with `p=[0.3, 0.2, 0.2, 0.15, 0.15]`, added to `model.body_mass[base_id]` (`217-218`).
  * `motor_strength ~ U(0.85, 1.15)` (`441`; narrower than `[0.8, 1.2]` in `collect_rollouts.py:11` and `constants.py:35`), multiplies post-clipped `tau` (`355-356`).
  * `slope_rad`: `U(-0.15, 0.15)` (`444`; narrower than docstring `[-0.2, 0.2]` at `10`) **only** when `cmd_profile == 4` (6/40 episodes); `0.0` otherwise (`447, 450`, 34/40 = 85% of episodes). XML filename quantizes slope to `round(slope_rad * 1000)` (`90-91`).
  * `scene_xml`: `scene_slope_*.xml` for profile 4 (`445`), `scene_stairs.xml` for profile 5 with `p=0.5` (`446-448`), else `scene_flat.xml` (`451`). Duration `3.0 s` on stairs, `4.0 s` otherwise (`461`).
  * `push_events` (`453-459`): `p=0.4` per episode of one burst: `start ~ U(1.0, 2.5)` s, `duration ~ U(0.1, 0.3)` s, `fx, fy ~ U(-35, 35)` N (docstring `12` says `[-40, 40]`), applied in body frame rotated to world via `rot_now @ [cur_push_x, cur_push_y, 0]` (`273-275`). Active in only ~`0.4 * 0.2 / 4.0 = 2%` of timesteps.

* **Exact computation of all 18 targets** (`extract_ground_truth_targets`, `collect_rollouts.py:110-166`):

| Idx | Target | Formula & Line (`collect_rollouts.py`) | Flags |
| :-: | :--- | :--- | :--- |
| 0 | `vx` | `drv.root_link_lin_vel_b(data, base_id, rot)[0]` (`127-128`) | **Impossible/extreme value**: `dataset_metadata.json` max `4.7419 m/s` (commanded up to `4.0` on a `cap3.5` policy, no fall termination; *guess: downhill + push or post-fall divergence*). Strong correlation with constant `obs[0]` (`cmd_vx`). |
| 1 | `vy` | `lin_vel_b[1]` (`127, 129`) | Metadata `[-0.5423, 0.4605]`. |
| 2 | `vz` | `lin_vel_b[2]` (`127, 130`) | Metadata `[-0.8862, 1.0032]`. |
| 3 | `height` | If `abs(slope_rad) > 1e-4`: `dot(data.xpos[base_id], [-sin(slope_rad), 0, cos(slope_rad)])` (`133-138`); else `data.xpos[base_id][2]` (`139-140`) | **WRONG FORMULA + IMPOSSIBLE VALUES** (`[-0.0645, 1.8712] m` in `dataset_metadata.json`). `get_scene_path_for_slope` rotates the floor by `+slope_rad` about `+Y` via `quat=(cos(th/2), 0, sin(th/2), 0)` (`97-99`), whose true normal is `[+sin(th), 0, cos(th)]`. Using `-sin(th)` (`136`) yields `h_0 - 2*x*sin(th)`: at `x ≈ 5 m, slope = -0.1478`, `0.42 + 1.48 = 1.90 m`; at `x ≈ 1.7 m, slope = +0.1415`, `0.42 - 0.48 = -0.06 m`. On `scene_stairs.xml`, `slope_rad=0.0` (`447`) records **world Z**, not relative height above stairs. |
| 4–7 | `contact_FL..RR` | `1.0 if probe.read(model, data)[0][i] > 1.0 else 0.0` (`143-145`) | Binary `{0, 1}` modeled by Gaussian NLL (`loss.py:48`). |
| 8–11 | `slip_FL..RR` | `vx = abs(lin_vel_b[0])`; `wheel_surf = abs(qvel[wheel_dof]) * 0.086`; `clip(abs(wheel_surf - vx) / max(vx, wheel_surf, 0.1), 0, 1)` (`148-156`) | **WRONG FORMULA**: (1) `abs()` on both terms reports `0` slip when wheel spins opposite to motion; (2) uses base `|vx|` for all 4 wheels, ignoring yaw rate `wz` (`±1.5 rad/s * 0.3952/2 = ±0.296 m/s`, `constants.py:64`), `vy`, and leg swing; (3) not gated by `contact == 1` (nonsense when airborne). Partial input overlap: `qvel` is in `obs[25:41]` (`302`). |
| 12 | `grip` | `float(grip)` (`159`) | **Constant within episode** (`439`). Leaks via episode fingerprint `(cmd_vel, cmd_pose)` under window split. |
| 13 | `payload` | `float(payload_kg)` (`160`) | **Constant within episode** (`440`), only **5 discrete values** `{0, 1, 3, 5, 8}`. Leaks via window split. |
| 14 | `slope` | `float(slope_rad)` (`161`) | **Constant within episode** (`443-451`), **exact `0.0` in 34/40 (85%) episodes**. Leaks via window split; also directly observable from `obs[6:9]` (`gravity`) + `obs[58]` (`pose_p`). |
| 15 | `motor_strength` | `float(motor_strength)` (`162`) | **Constant within episode** (`441`). Leaks via window split. |
| 16 | `push_x` | `float(cur_push_x)` (`163, 318`) | **~98% exact `0.0`**. **Acausal on onset**: `xfrc_applied` is set (`272-275`) and `targets[16]` recorded (`308-320`) *before* `mj_step` (`358`), so `current_obs` has zero physical response on the first step of every push. |
| 17 | `push_y` | `float(cur_push_y)` (`164, 319`) | Same as `push_x`: ~98% exact `0.0`, acausal at onset (`272-320, 358`). |

---

### 2. Train/Val Split (`dataset.py`, `train.py`, `collect_rollouts.py`)

* **Split unit**: **By individual sliding window (frame), NOT by episode.**
  * `collect_rollouts.py:489-518`: expands all episodes into `7800` overlapping 50-frame windows (`489-500`), then permutes individual samples (`indices = rng.permutation(total_samples)`, `510`) and splits 80/20 into `train.npz` (`6240`) and `val.npz` (`1560`) (`511-518`).
  * `dataset.py:204-205` (`create_dataloaders`): also performs sample-level `torch.utils.data.random_split`.
  * `train.py:140-153`: either loads pre-split `train.npz`/`val.npz` (`141-142`) or calls `create_dataloaders` (`146`). Both split by window.
* **Leakage (severe, dual mechanism)**:
  1. **98% temporal overlap**: Adjacent frames `t` and `t±1` share `49/50` frames (`5/6` at depth 6). Under an 80/20 random split, `1 - 0.2^2 = 96%` of validation windows have at least one immediate neighbor (`t-1` or `t+1`) in `train.npz`.
  2. **Episode fingerprinting**: Each of the 40 episodes has a unique constant 6-float signature `(cmd_vel, cmd_pose)` in `obs[0:3]` and `obs[57:60]` (`collect_rollouts.py:298, 304, 406-437`). Because every episode appears in both train (~160 frames) and val (~40 frames), the network can memorize a 40-row lookup table for `grip`, `payload`, `slope`, `motor_strength`.
  3. **No held-out test set**: `run_evaluation.py:30, 45, 66` evaluates on `data/val.npz`, the same set used for checkpoint selection (`train.py:198`).
* **Episode count**: `40` episodes total (`collect_rollouts.py:379, 583`; `data/dataset_metadata.json`: `"num_episodes": 40, "num_samples": 7800`). At 50 Hz (`200` steps for 4.0 s flat/slope, `150` steps for 3.0 s stairs, `collect_rollouts.py:461`), `7800 = 36*200 + 4*150` -> 30 flat, 6 sloped (`ep_i % 6 == 4`), 4 stairs episodes. **0 held-out episodes.**

---

### 3. Model + Loss (`models.py`, `loss.py`, `train.py`)

* **Architecture** (`Stage2Guesser`, `models.py:323-415`):
  * Input normalized to `(B, T, 60)` (`normalize_to_step_major_3d`, `88-116, 391-396`).
  * **`MultiScaleHistoryEncoder`** (`models.py:162-256`, default `max_history=50, obs_dim=60, recent_frames=6, thin_step=5, out_dim=256`):
    * `recent_encoder` (`187-195`): last 6 frames `(B, 60, 6)` -> `Conv1d(60, 64, k=3, p=1) -> ELU -> Conv1d(64, 32, k=3, p=1) -> ELU -> Flatten(192) -> Linear(192, 128) -> ELU`.
    * `thinned_encoder` (`198-207`): `window[:, ::5, :]` (10 frames: indices `0, 5, ..., 45`; drops frames `46..49`, `243`) -> `Conv1d(60, 64, k=3, p=1) -> ELU -> Conv1d(64, 32, k=3, p=1) -> ELU -> Flatten(320) -> Linear(320, 128) -> ELU`.
    * `stat_encoder` (`212-218, 247-252`): `[mean_10, mean_25, mean_50, std_50 + 1e-6]` (`240`-d) -> `Linear(240, 128) -> ELU -> Linear(128, 64) -> ELU`.
    * `fusion` (`221-226`): concat `320`-d -> `Linear(320, 256) -> ELU -> LayerNorm(256)`.
  * **`SingleScaleHistoryEncoder`** (`models.py:119-160`, `obs_dim=60, hidden_dim=128, out_dim=256`):
    * `conv` (`138-144`): `Conv1d(60, 64, k=3, p=1) -> ELU -> Conv1d(64, 64, k=3, p=1) -> ELU -> AdaptiveAvgPool1d(min(8, history_len))`.
    * `mlp` (`146-151`): `Linear(64 * min(8, history_len), 128) -> ELU -> Linear(128, 256) -> ELU` (no `LayerNorm`).
  * **`HeteroscedasticGaussianHead`** (`models.py:259-320`, `in_dim=256, num_targets=18`):
    * `mu_head` (`282-286`): `Linear(256, 128) -> ELU -> Linear(128, 18)`.
    * `sigma_head` (`287-291`): `Linear(256, 128) -> ELU -> Linear(128, 18)` (final bias zero-init, `294`).
* **Exact parameter counts**:
  * `HeteroscedasticGaussianHead`: `2 * ((256*128 + 128) + (128*18 + 18)) = 2 * (32,896 + 2,322) = 70,436`.
  * **`Stage2Guesser(mode="multiscale", history_len=50)`**:
    * `recent_encoder`: `(60*64*3+64) + (64*32*3+32) + (192*128+128) = 11,584 + 6,176 + 24,704 = 42,464`
    * `thinned_encoder`: `11,584 + 6,176 + (320*128+128) = 58,848`
    * `stat_encoder`: `(240*128+128) + (128*64+64) = 30,848 + 8,256 = 39,104`
    * `fusion`: `(320*256+256) + 2*256 = 82,176 + 512 = 82,688`
    * Encoder subtotal: `223,104` -> **Total = `293,540`**.
  * **`Stage2Guesser(mode="singlescale", history_len=6)`**:
    * `conv`: `11,584 + (64*64*3+64) = 23,936`; `mlp`: `(384*128+128) + (128*256+256) = 49,280 + 33,024 = 82,304`
    * Encoder subtotal: `106,240` -> **Total = `176,676`**.
  * **`Stage2Guesser(mode="singlescale", history_len=25 or 50)`**:
    * `conv`: `23,936`; `mlp`: `(512*128+128) + 33,024 = 65,664 + 33,024 = 98,688`
    * Encoder subtotal: `122,624` -> **Total = `193,060`**.
* **Sigma parametrisation & clamps** (`models.py:269-272, 310-318`):
  * Default (and only mode exposed by `train.py:157-161`): `sigma_activation="exp"` (`340`). `log_sigma = clamp(raw_sigma, -6.0, 3.0)` (`311`), `sigma = exp(log_sigma)` (`312`) -> `sigma in [0.002479, 20.0855]`.
  * Unused `"softplus"` option (`313-316`): `clamped_raw = clamp(raw_sigma, -10.0, 10.0)`, `sigma = softplus(clamped_raw) + 1e-4` -> `sigma in [1.454e-4, 10.0001]`, `log_sigma = log(sigma)`.
* **Loss** (`loss.py:43-66`, `train.py:165`):
  * `GaussianNLLLoss(reduction="mean", target_reduction="sum")`: $\frac{1}{B} \sum_{i=1}^B \sum_{k=1}^{18} \left[\frac{1}{2}(y_{i,k} - \mu_{i,k})^2 e^{-2\log\sigma_{i,k}} + \log\sigma_{i,k}\right]$ (`loss.py:47-60`). Omits the $+\frac{1}{2}\ln(2\pi)$ constant (unlike `evaluate.py:141`).
  * Optimizer: `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=25, eta_min=5e-5)`, `clip_grad_norm_(1.0)` (`train.py:57, 114-117, 163-164`). Unnormalized inputs and unnormalized, unweighted targets.

---

### 4. Metrics (`loss.py`, `evaluate.py`, `train.py`, `run_evaluation.py`)

* **Definitions**:
  * **$R^2$** (`loss.py:135-140`, `evaluate.py:123-128`): `1 - sum((yt - yp)^2) / sum((yt - mean(yt))^2)` if `ss_tot > 1e-12`, else `1.0` if `ss_res < 1e-12` else `0.0`. `mean_r2` (`train.py:194`, `evaluate.py:154`) is the unweighted mean across all 18 targets. (`mean_rmse` at `train.py:195`, `evaluate.py:155` averages RMSE across incompatible units: m/s, m, binary, kg, rad, N.)
  * **Coverage**:
    * `coverage_68` (`loss.py:143-144`, `evaluate.py:131-132`): `mean((yt >= yp - sp) & (yt <= yp + sp)) * 100.0` (exact `±1.0 * sigma`).
    * `coverage_95` (`evaluate.py:134-135`): `±1.96 * sigma`.
    * Calibration curve (`evaluate.py:176, 184, 197-200`): empirical coverage at 12 nominal levels `(0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.6827, 0.70, 0.80, 0.90, 0.95, 0.99)` with `z = norm.ppf(0.5 + p / 2)`.
  * **ECE** (`evaluate.py:204-205, 230`): per-target `mean(|emp_cov(p) - p|)` unweighted over the 12 non-uniformly spaced nominal levels (`0.6827` and `0.70` adjacent; `0.95` and `0.99` clustered at tail). `mean_ece` is the unweighted mean over 18 targets (fraction in JSON, `* 100` in markdown/stdout). Measures marginal coverage only, not conditional calibration.
* **Split evaluated**: Both training validation (`train.py:184-190`) and final evaluation/ablation (`run_evaluation.py:30, 45, 66`) run on **`data/val.npz`** (the 1560 leaked frames from the 40 training episodes), despite text claiming `"held-out episode rollouts"` (`evaluate.py:4, 403`).
* **Checkpoint selection**: Lowest summed 18-target Gaussian NLL `val_loss` on `val_loader` (`train.py:198-218`). Selecting on unnormalized summed NLL lets `log_sigma -> -6.0` on binary/constant/zero-inflated targets dominate checkpoint choice even if `mu` accuracy degrades elsewhere.

---

### 5. Inconsistencies Between README, `evaluation_report.md`, and JSON Files

* **Missing files**: `README.md`, `evaluation_report.md`, `evaluation_summary.json`, and `checkpoints/*_metrics.json` were **omitted from the prompt**; exact numeric mismatches across those artifacts cannot be audited directly.
* **Verifiable structural / code-to-artifact inconsistencies from provided files**:
  1. **Mixed architectures in `evaluation_report.md` Table 1 vs Table 2**: `run_evaluation.py:45, 52-70, 92-100` feeds `multiscale` (50f) metrics into `generate_team_findings_table` alongside `Best History Layer` computed from `singlescale` (6/25/50f) checkpoints (`evaluate.py:367`). Meanwhile, Section 2's ablation table (`evaluate.py:370-383`) reports `singlescale` 50f metrics — guaranteeing Table 1 and Table 2 `50 frames` R²/RMSE values disagree without disclosing they are different models.
  2. **Hardcoded report prose**: `evaluate.py:416-418` hardcodes which targets belong to 6 / 25 / 50 frames (`vx, vy, vz, contact_*, push_*` = 6f; `slip_*, height, slope` = 25f; `grip, payload, motor_strength` = 50f) and `430` hardcodes `E[sigma_k] ≈ std(y_k - mu_k)` irrespective of actual `ablation_results` or `evaluation_summary.json`.
  3. **NLL definition mismatch**: `train.py:237` (`*_metrics.json` `best_val_loss`) sums NLL across 18 targets without `+0.5*log(2*pi)` (`loss.py:48-51`); `evaluate.py:141` (`evaluation_summary.json` `per_target_metrics[k]["nll"]`) computes per-target mean NLL *with* `+0.5*log(2*pi)`.
  4. **Unit/formatting differences**: `evaluation_summary.json` stores `mean_ece` as a `[0, 1]` fraction (`run_evaluation.py:111`), while `evaluation_report.md` renders `mean_ece * 100.0` (`evaluate.py:410`).
  5. **Spec/docstring vs `collect_rollouts.py` vs `data/dataset_metadata.json`**:
     * `vx`: docstring `[-1.0, 3.5]` (`collect_rollouts.py:5`) vs commanded `[-0.5, 4.0]` (`416, 420`) vs metadata `[-0.5059, 4.7419]`.
     * `vy`: docstring `[-0.5, 0.5]` (`5`) vs commanded `[-0.4, 0.4]` (`421`) vs metadata `[-0.5423, 0.4605]`.
     * `slope`: docstring `[-0.2, 0.2]` (`10`) vs sampled `[-0.15, 0.15]` (`444`) vs metadata `[-0.1478, 0.1415]`.
     * `motor_strength`: `constants.py:35` & docstring `11` `[0.8, 1.2]` vs sampled `[0.85, 1.15]` (`441`) vs metadata `[0.8620, 1.1460]`.
     * `push_x/y`: docstring `[-40, 40]` (`12`) vs sampled `[-35, 35]` (`457-458`); omitted from `dataset_metadata.json` `target_ranges` (`547-556`), as are `contact_*` and `slip_*`.

---

### 6. `guesser_v2.py`

* **Contents**: File was **not included** in the prompt; cannot report what it implements.
* **Used in training/eval?**: **No.** Neither `train.py` (`29, 157`), `evaluate.py` (`48, 460, 487`), `run_evaluation.py` (`25, 60`), nor `dataset.py` (`23`) imports or references `guesser_v2`. All training and evaluation use `Stage2Guesser` from `stage2.models`.

---

### 7. Tests

* **Test files were omitted from the prompt**, so existing test coverage cannot be inspected directly.
* **Verified gaps (defects present in core code that tests fail to catch)**:
  * Episode-disjoint train/val splitting (`collect_rollouts.py:510-518`, `dataset.py:205`).
  * Physical/geometric invariants on targets: slope normal sign (`collect_rollouts.py:136`), stairs relative height (`140`), signed/per-wheel slip (`148-156`), push onset causality (`265-320, 358`).
  * `MultiScaleHistoryEncoder` shape crash when `max_history % thin_step != 0` (`models.py:198, 205, 243`: e.g. `history_len=6, thin_step=5` computes `num_thinned = 6 // 5 = 1` for `Linear(32, 128)`, but `window[:, ::5, :]` returns 2 frames -> `64` features -> runtime crash).
  * `GuesserDataset._init_from_arrays` (`dataset.py:76-79`) shape ambiguity when `T == obs_dim == 60`.
  * `evaluate.py` CLI entrypoint (`506-516`) is a no-op stub that parses args, prints one line, and exits.
  * Consistency between hardcoded report prose (`evaluate.py:416-418`) and actual ablation outputs, and between docstrings/constants and sampled ranges.

---

### 8. Top 8 Bugs / Risks (Ranked by Impact on Conclusions)

1. **Window-level random train/val split across 40 episodes (`collect_rollouts.py:489-518`, `dataset.py:205`, `run_evaluation.py:30`)**
   * Invalidates all headline $R^2$, RMSE, coverage, and ablation conclusions. `7800` 50-frame sliding windows (`6240` train / `1560` val) have `49/50` (`98%`) overlap between adjacent steps (`96%` of val samples have `t±1` in train), and constant 6-float `(cmd_vel, cmd_pose)` fingerprints in `obs[0:3]`/`obs[57:60]` allow memorizing all 40 episodes' constant targets (`grip`, `payload`, `slope`, `motor_strength`).

2. **Wrong plane normal sign on slopes + world-Z on stairs (`collect_rollouts.py:97-99, 133-140`)**
   * Corrupts `height` targets to `[-0.06449634581804276, 1.8712146282196045]` m (`dataset_metadata.json`). Floor rotation `quat=(cos(th/2), 0, sin(th/2), 0)` has normal `[+sin(th), 0, cos(th)]`, not `[-sin(th), 0, cos(th)]` (`136`), yielding `h_0 - 2*x*sin(th)`. Stairs episodes (`4/40`, `slope_rad=0.0`) record raw world `base_pos[2]` (`140`).

3. **No held-out test split, mixed-model findings table, and hardcoded report narrative (`train.py:198-218`, `run_evaluation.py:30, 45, 52-70, 92-100`, `evaluate.py:367, 416-418, 430`)**
   * Checkpoints selected on `val.npz` are re-evaluated on `val.npz` (selection bias; 0 unseen episodes). Table 1 pairs `multiscale` (50f) accuracy with `singlescale` `Best History Layer`, while prose (`416-418, 430`) hardcodes the intended scientific takeaways regardless of measured results.

4. **Physically invalid wheel slip target (`collect_rollouts.py:148-156`)**
   * Taking `abs()` on both `lin_vel_b[0]` and `qvel[wheel_dof]` (`148, 151`) scores opposite-direction wheel spin as `0` slip; ignoring `wz` (`±1.5 rad/s` across `TRACK_WIDTH = 0.3952 m`, `constants.py:64`) creates up to `±0.296 m/s` false slip during every turn; airborne wheels (`contact == 0`) are not masked.

5. **Unweighted Gaussian NLL on mismatched target distributions/scales with `log_sigma in [-6, 3]` (`models.py:270-271, 311-312`, `loss.py:47-51`, `train.py:57, 165, 198`)**
   * Binary contacts (`{0, 1}`), 98%-zero pushes (`[-35, 35]` N), 85%-zero slope (`[-0.15, 0.15]` rad), and 5-level discrete payload (`{0, 1, 3, 5, 8}` kg) violate Gaussianity. `sigma` upper clamp `e^3 = 20.09` is smaller than `35 N` pushes, while `sigma` collapsing to `e^-6 = 0.00248` on constant/zero targets drives summed NLL checkpoint selection (`train.py:198`) and yields `0.5 * 35^2 * e^12 ≈ 1.0e8` loss/gradient spikes on unexpected pushes (clipped to `1.0` at `train.py:57`, suppressing gradients for the other 17 targets).

6. **Tiny, unrepresentative, noiseless dataset with no fall termination (`collect_rollouts.py:261-358, 388-461`, `dataset_metadata.json`)**
   * Only `40` episodes (`7800` steps = `156 s` total), `1` policy (`A_1106_FAST_cap3.5`), constant per-episode commands, zero observation noise, `6` sloped episodes, `4` stairs episodes, `~2%` non-zero push frames, `5` discrete payloads, narrower `motor_strength` (`[0.85, 1.15]` vs `[0.8, 1.2]`), and no fall check (`vx` reaches `4.7419 m/s`; *guess: includes falls/instability or downhill overspeed*). Also `data.ctrl` updates only at 50 Hz (`279, 356`) and stair friction is likely unrandomized (`220-222`, *guess*).

7. **Acausal push onset labels & heavy frame-0 padding (`collect_rollouts.py:265-320, 358, 491`, `dataset.py:172`)**
   * Push force is written to `data.xfrc_applied` (`275`) and stored in `targets[16:18]` (`318-319`) before `mj_step` (`358`), so the observation on push onset contains zero physical effect of the push. Repeating frame 0 to fill 50-frame history (`491`) makes the first `49` of `200` steps (`24.5%` of each episode) contain artificial static prefixes.

8. **Encoder/ablation bottlenecks & broken tooling (`models.py:143, 198, 243, 250`, `evaluate.py:176, 204, 506-516`)**
   * `SingleScaleHistoryEncoder` (`143`) pools `T=50` into `8` bins (`AdaptiveAvgPool1d(8)`), averaging ~6.25 frames per bin and handicapping depth-50 on fast dynamics in the ablation. `MultiScaleHistoryEncoder` thinned branch (`243`) omits the 4 most recent frames (`46..49`) and crashes if `max_history % thin_step != 0`; `std_50` (`250`) adds `1e-6` outside `torch.std`. `ECE` (`176, 204`) weights non-uniform nominal levels (`0.6827`/`0.70`, `0.95`/`0.99`) equally; `mean_rmse` averages incompatible units; `evaluate.py` CLI (`506-516`) is a stub.

# xTerra End-Term Submission: DHAV-Hy composite locomotion policy

xTerra High-Speed Locomotion Challenge. The layout follows the end-term submission
guidelines: `final.pt` at the root, `runners/`, `train/` and `configs/`, `logs/`,
`report/`, `media/`.

**Submitted policy:** `final.pt` = `BT2_20_R6_CBF_WIN35_WTX`
(sha256 `b66ab62864bcc4ee3f1f3ddfca85a9666c70b0490804bcc6a7215b9185b50a31`).

All evaluations below used the exported checkpoint with sha256 `8351fa2d3e1d09f30a53e2599af9384cff7f562fcdd91ccd5941e8fb89fa59ed`.
The committed file differs from it only in that every TorchScript debug record (`*.debug_pkl`, which held the
build machine's source paths) was removed; see `checkpoints/CLEANED_HASHES.md`. `runners/verify_rebuild.py`
confirms that all 162 tensors, all 270 supervisor settings and the actions are identical.

## What the policy is

`final.pt` is one TorchScript module: a single checkpoint, used as a single policy
for the whole run, with proprioception only. The observation is a 6-frame history of
a 60-value frame: velocity command, body angular velocity, projected gravity, joint
positions, joint velocities and the last action, for 360 inputs (layout in
`deploy.yaml`). The output is 16 joint targets at 50 Hz: 12 leg position targets and
4 wheel velocity targets. Inference takes about 1.2 ms per call at the median (1.5-1.9 ms mean) on one x86 CPU thread.
Batch-1 weights are stored column-major ("WTX"), a layout that measured 7.1 ms p50 on
a Raspberry Pi 4.

A deterministic supervisor compiled into the same module blends four expert networks
by commanded speed and measured state. The driver never switches policies.

| expert | role | weights from |
|---|---|---|
| ROLL | wheeled rolling, 0-2.4 m/s | `checkpoints/composite_source/V5_MID100_WTX_final.pt` |
| CLIMB | steps, steep slopes | `checkpoints/composite_source/V5_MID100_WTX_final.pt` |
| MID | gallop, 2.2-7.5 m/s | `checkpoints/lineage/wsA_ULTRA_MID_BT2_model_20.pt` |
| HIGH | sprint gallop, >= 5.5 m/s | `checkpoints/lineage/wsD_ULTRA_HIGH_BT2_model_20.pt` |

Supervisor features:

- standstill gyro-bias calibration and straight-line heading hold;
- speed-dependent cross-fades between experts;
- payload detection that keeps heavy loads in the payload-trained MID expert;
- an ipsilateral wheel-wheel self-collision barrier with a closing-velocity
  look-ahead. The WIN35 tuning is `sc_cbf_tau=1.5`, `sc_cbf_gate=0.3`,
  `sc_crit_cap=3.5` and `sc_k_lo=6.0`.

## Quick start (inference)

```bash
pip install "torch<2.16" numpy pyyaml  # 2.16 removed torch.jit.load
python runners/run_policy.py --policy final.pt --ticks 500
```

## Reproduce `final.pt`

```bash
bash runners/reproduce_final.sh   # writes rebuilt/final.pt and checks it against final.pt
```

`runners/export_neon_v5.py` assembles the module from the expert checkpoints and the
supervisor code in `runners/build_neon_v5_sup.py`, using the settings in
`configs/supervisor_settings.txt`. `runners/verify_rebuild.py` then checks network
weights, every supervisor setting and the actions.

Expected output, last checked by running the script from a clean copy of this
repository:

```
state dict: 162 tensors, same keys: True, differing tensors: []
settings: 270 compared, differing: []
settings only in rebuild: {'rc_damp_high': 0.0, 'rc_fold_lim': 0.0, 'sc_hi38': 0.0, 'sc_raw_dq': 0.0, 'tau_p50_dwell': 0.0}
seed 0: max |action diff| over 2000 ticks = 0.0
seed 1: max |action diff| over 2000 ticks = 0.0
EQUIVALENT
```

The packaged builder is a later revision than the one that exported `final.pt`. It
adds the five optional features listed above, all switched off (0.0). Because the
rebuilt policy has identical tensors, settings and actions, every closed-loop result
below applies to it unchanged.

## Training

The training code is in `train/mid_ws` (MID expert) and `train/high_ws` (HIGH expert).
Both are built on mjlab / MuJoCo-Warp with PPO:

- `training_envs/train_sf.py` and `training_envs/train_rt10.py`;
- rewards in `training_envs/rewards.py`;
- sim-to-real randomisation in `training_envs/s2r_mix.py` and
  `training_envs/commands_dr.py`;
- the P50 actuator model in `training_envs/actuator_p50.py`.

Launch scripts are `train/launch_ultra_mid.sh` and `train/launch_ultra_high.sh`.
Randomisation covers friction (mu >= 0.35), payload 0-10 kg with CoM shifts, motor strength,
latency and observation delay, pushes, terrain, and the wheel velocity limit
(32.5-38 rad/s).

Each expert was trained by warm-starting from the previous stage. For every run in
the chain, the following are packaged:

- the checkpoint;
- the exact command line, in `configs/runs/<run>/sf_args.json` and `rt10_args.json`;
- the environment and agent configs, in `configs/runs/<run>/params/`;
- TensorBoard event files and text logs, in `logs/train/<run>/`.

The chain is also listed in `configs/lineage.json`:

- **MID:** `ULTRA_MID_BT2/model_20` <- `ULTRA_MID_KXB/model_60` <- `MID_XC/model_50`
- **HIGH:** `ULTRA_HIGH_BT2/model_20` <- `ULTRA_HIGH_KXB/model_60` <- `ULTRA_HIGH_TERM_SC/model_50`
  <- `ULTRA_HIGH_KEXT5_HARDEN/model_100` <- `ULTRA_HIGH_KEXT4/model_300` <-
  `ULTRA_HIGH_KEXT3/model_100` <- `warm_high_v4_fast.pt`

The BT2 stage trained only the critic. Its actor weights are bit-identical to
`ULTRA_*_KXB/model_60`, so rebuilding from the KXB checkpoints gives the same
`final.pt`.

**Known gap:** the earliest ancestors (`MID_XC/model_50`, `warm_high_v4_fast.pt`) and
the ROLL/CLIMB source `V5_MID100_WTX` come from earlier project stages. Their
checkpoints are included, but those earlier training stages are not fully
re-documented here.

**Policy action std:** every expert checkpoint in the chain has a mean action std
between 0.134 and 0.140 (`distribution.std_param`). The training logs end at
0.13-0.15. The std follows a schedule (`SF_STD_SCHED`, `init_std_override`). The
deployed policy is deterministic: it outputs the mean action.

## Actuator / torque-speed model

The P50 torque-speed curves are identical in three places:

- the training code (`actuator_p50.py`, `rlpkg/mjlab/assets/robot/robot_constants.py`);
- the supervisor's internal model (used only by optional features that are off in
  `final.pt`);
- the Isaac Sim evaluator configuration.

The curves are:

- **hip and thigh:** `min(38.71, 53.34 - 0.9759 w - 0.04997 w^2)` N.m, zero above
  24.33 rad/s;
- **calf (2:1):** `2 * hip(2 w)`, with a 77.42 N.m plateau;
- **wheels:** linear DC, 14 N.m stall, no-load speed 45 rad/s.

The training and Isaac wheel model (no-load 45 rad/s) is more optimistic than the
real 33-35 rad/s wheel limit. All MuJoCo results below therefore use the organisers'
P50 plant with 33-35 rad/s wheels, and the Isaac speeds should be read as optimistic.

In the six Isaac runs of `final.pt` (`win35_w35_dash_*` and `bt2_cbf_win35_*`), peak
logged torques were:

| joint | peak logged torque | limit |
|---|---|---|
| thigh | 39.3-39.7 N.m | 38.71 N.m plateau |
| calf | <= 69.4 N.m | 77.42 N.m plateau |
| wheel | <= 13.5 N.m | 14 N.m stall |

The rear-left thigh sits at 98 % or more of its limit for 22-24 % of ticks. Joint
velocities are not logged, so the logs could not confirm tick by tick that every
torque stays under the curve.

## Evaluation results (`logs/eval/`)

### Matched MuJoCo audit (`logs/eval/mujoco_matched_audit/`)

This audit uses the organisers' MuJoCo evaluation engine with the P50 actuator plant
and the real 33-35 rad/s wheel limit. The bench is 86 scenarios per repetition, and
repetitions differ only by spawn yaw. `KXB_R6` has the same networks without the
WIN35 barrier tuning.

| metric | `final.pt` (WIN35) | KXB_R6 (same nets) |
|---|---|---|
| bench, 3 reps: pass / falls / self-contact runs | 215/258, 15, 20 | 219/258, 10, 14 |
| per rep | 72/4/6, 72/5/6, 71/6/8 | 74/4/4, 73/4/3, 72/2/7 |
| dash grid (w33/34/35 x cmd 4/7/11 x nominal/medium HW): falls / SC cells | 0 / 3 | 0 / 2 |
| 100 m time at cmd 4 / 7 / 11 (mean) | 28.27 / 22.54 / 18.53 s (max 21.18) | 28.48 / 22.39 / 18.34 s |
| peak 1 s speed | 7.52 m/s | 7.37 m/s |
| payload, 40 runs: 7/10/12 kg, CoM x,y in {-7,0,+7} cm, z +10/+14 cm | 0 falls, 0 SC | 0 falls, 0 SC |
| lateral drift, 16 moving cells: mean abs(y) at 100 m / max | 11.88 m / 30.23 m | 11.92 m / 30.23 m |
| derating proxy, cmd 11 for 60 s, torque scale s | falls only at s=0.55 on w33 (1 fall, 1 SC) | same |

Bench by category for `final.pt`, summed over 3 repetitions (runs, falls, runs with
self-contact):

- **No falls and no self-contact:** latency (6), compound payload/slope/delay (9),
  slopes up to 25 deg (15), e-stop (3), yaw/spin at mu 0.4-1.2 (18), rough roll (3),
  90 s mission (3), kicked/tilted starts and 6 cm uneven ground (9).
- **250 N pushes for 0.1 s (12 runs), 6 falls:**
  - push at the CoM: 3/3 passed;
  - push at the rear-right hip: 3/3 passed;
  - **push at the rear-left hip: 3/3 fell;**
  - **push at the rear-left hip while braking: 3/3 fell, with self-contact.**
- **Monte-Carlo medium-severity worlds (180 runs):** 9 falls, 17 runs with
  self-contact, 160 clean.

**Known weaknesses:**

- the rear-left-hip 250 N push during gallop and braking;
- lateral drift without heading correction from the driver;
- self-contact events in medium-severity Monte-Carlo worlds;
- a fall in the derating proxy at 55 % torque.

### Isaac Sim (`logs/eval/isaac_sim/`)

These runs used an Isaac Sim evaluator with the `rpi4+nominal` noise/delay profile
and thermal and battery derating on. The `win35_w35_dash_*` runs had a 35 rad/s wheel
limit (logged peaks 35.6-36.8 rad/s) and rigid ground contact. The `bt2_cbf_win35_*`
runs allowed 45 rad/s (logged peaks 40.6-44.3 rad/s) and added the compliant-contact
and sinkage ground models; their folders do not record the policy hash. Self-contact is
measured by an offline 50 Hz kinematic replay (`steplogs/*.selfcontact.json`).

| run | 100 m time | peak vx | falls | self-contact steps | max lateral deviation | CoT |
|---|---|---|---|---|---|---|
| `win35_w35_dash_dry` | 18.64 s | 6.45 m/s | 0 | 0 | 3.11 m | 0.515 |
| `win35_w35_dash_marble` | 18.96 s | 6.44 m/s | 0 | 0 | 3.29 m | 0.504 |
| `win35_w35_dash_wet` | 18.90 s | 6.37 m/s | 0 | 0 | 5.38 m | 0.524 |
| `bt2_cbf_win35_amateur_pitch_dry` | 19.22 s | 6.79 m/s | 0 | 1 (-46.7 mm, body and FL thigh) | 5.70 m | 0.533 |
| `bt2_cbf_win35_amateur_pitch_wet` | 19.54 s | 6.53 m/s | 0 | 0 | 5.40 m | 0.540 |
| `bt2_cbf_win35_indoor_marble` | 20.16 s | 6.35 m/s | 0 | 2 (-16.4 mm, FL and RL wheels) | 6.60 m | 0.527 |

Lateral deviation of 3-6.6 m over 100 m means the driver has to steer.
`logs/eval/isaac_sim/` also holds every other Isaac run made during development: the
KXB, BT2, CBF variants and WIN38 runs, plus a smoke check.

### Raspberry Pi 4 hardware-in-the-loop (`logs/eval/hil_pi4/`)

The HIL stage-1 report was measured on `KXB_R6`, which has the same networks and
code with different supervisor settings. It recorded:

- inference p50 7.1 ms and p99 8.1-8.3 ms;
- a smoke gate passed 2/7. Failures: dash100 and dash100_steer with self-contact and
  FL-thigh torque dwell; regear_7, hold_7 and rough_6 with bench failures.

### Earlier evaluations

- `logs/eval/mujoco_engine_earlier/`: probes, payload and drift runs of earlier
  candidates.
- `logs/eval/mujoco_matched_audit/board*.txt`: the same matched audit for every
  candidate.
- `logs/eval/mujoco_matched_audit/xray.json`: settings and weight hashes of every
  candidate.
- `logs/eval/reports/`: earlier-stage decision and fall/self-collision reports.

## Checkpoints

- `checkpoints/lineage/`: every training checkpoint in the chain of `final.pt`.
- `checkpoints/composite_source/`: the source of the ROLL and CLIMB experts.
- `checkpoints/candidates/`: every policy packaged and evaluated during the final
  week, each with its `deploy.yaml` and, where available, a README with its evidence.
  The sha256 values recorded at export time are in `SHA256SUMS_as_exported.txt`. Debug
  path metadata was scrubbed in the same way as `final.pt`. Absolute paths of the training and
  evaluation machines in logs and script defaults were made relative (`./work`, `./workspace`).
- `checkpoints/other_runs/`: `ULTRA_HIGH_BT5/model_30`, used by the BT5 candidates
  (not by `final.pt`).

## Code style

`pyproject.toml` configures ruff with pycodestyle, pyflakes, bugbear, isort,
pep8-naming and pydocstyle (Google convention). The inherited training and builder
code still has lint findings, mostly missing docstrings and naming; see
`logs/ruff_check_report.txt`. They were left unchanged here because this code
produced the shipped checkpoints.

## Report and media

- `report/5709_technical_report.pdf`: technical report.
- `media/policy_movie.mp4`: 2 min 45 s simulation showcase (organisers' MuJoCo physics, 50 Hz policy), extra material. It films `checkpoints/candidates/primary_BT2_20_R6_WTX` (the same four experts as the submitted file, without its self-collision barrier).

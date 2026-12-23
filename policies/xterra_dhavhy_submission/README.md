# xTerra End-Term Submission — DHAV-Hy composite locomotion policy

Inter IIT Tech Meet 15.0, xTerra High-Speed Locomotion Challenge. Layout follows the end-term submission guidelines
(`final.pt` at the root, `runners/`, `train/` + `configs/`, `logs/`, `report/`, `presentation/`).

**Submitted policy:** `final.pt` = `BT2_20_R6_CBF_WTX`
(sha256 `60ea812115fae7b0d7e4b460f6815b9757b2e8ed8e735c69fa8807c6df160eab`).

## What the policy is

One TorchScript module (single checkpoint, single policy for the whole run, proprioception only). The
observation is a 6-frame history of a 60-value frame (velocity command, body angular velocity, projected gravity,
joint positions, joint velocities, last action), 360 inputs. The output is 16 joint targets at 50 Hz: 12 leg
position targets and 4 wheel velocity targets. Inference on one x86 CPU thread: 1.23 ms median, 1.99 ms p99
(2,000 calls).

Inside the module, a hand-written supervisor blends four expert networks by commanded speed and measured state:

| expert | role | source checkpoint (in `checkpoints/`) |
|---|---|---|
| ROLL | wheeled rolling, 0-2.4 m/s | `composite_source/V5_MID100_WTX_final.pt` |
| CLIMB | steps / steep slopes | `composite_source/V5_MID100_WTX_final.pt` |
| MID | gallop, 2.2-7.5 m/s | `lineage/wsA_ULTRA_MID_BT2_model_20.pt` |
| HIGH | sprint gallop, >= 5.5 m/s | `lineage/wsD_ULTRA_HIGH_BT2_model_20.pt` |

Supervisor features include standstill gyro-bias calibration and straight-line heading hold, speed-dependent
cross-fades between experts, push-recovery pauses of the heading hold, and an ipsilateral wheel-wheel
self-collision barrier with a one-tick closing-velocity look-ahead (`sc_cbf_tau=1`).

## Architecture

```mermaid
flowchart LR
    obs["6 frames x 60 values<br/>(360 inputs)"] --> vest["speed estimator<br/>(body speed v_hat)"]
    obs --> sup["supervisor<br/>command, v_hat, slope, tilt"]
    vest --> sup
    obs --> roll["ROLL<br/>0-2.4 m/s"] & mid["MID gallop<br/>2.2-7.5 m/s"] & high["HIGH sprint<br/>5.5-11 m/s"] & climb["CLIMB<br/>steps, slopes"]
    roll & mid & high & climb --> fade["cross-fade<br/>0.2-0.8 s"]
    sup -. "which experts, weights" .-> fade
    fade --> cbf["self-collision<br/>barrier"] --> out["16 joint targets"]
```

Switching rules (read from the code in `final.pt`; each condition must hold for several 20 ms steps, entering MID or
HIGH needs at least 25 steps in the current expert, every switch is a cubic cross-fade):

```mermaid
stateDiagram-v2
    direction LR
    CLIMB --> ROLL: flat ground for 2 s
    ROLL --> CLIMB: wheels < 1 m/s and a step, block or slope > 12 deg
    ROLL --> MID: command >= 2.8 m/s, wheels >= 1.8 m/s
    MID --> ROLL: command < 2.3 m/s or gallop stalls
    MID --> HIGH: command >= 7.5 m/s, v_hat >= 4.6 m/s, small tilt
    HIGH --> MID: command < 6.5 m/s, v_hat < 4.0 m/s or body wobble
```

From training to the submitted file:

```mermaid
flowchart LR
    m["MID chain<br/>3 PPO stages"] --> e["runners/export_neon_v5.py<br/>experts + supervisor + settings"]
    h["HIGH chain<br/>6 PPO stages"] --> e
    v["earlier V5 composite<br/>ROLL, CLIMB, speed estimator"] --> e
    e --> f["final.pt"]
    f --> r["verify_rebuild.py<br/>identical actions"]
    f --> b["organiser engine<br/>bench, dash, payload"]
    f --> t["timing, 1 CPU thread"]
```

## Quick start

```bash
pip install torch pyyaml numpy          # inference only
python runners/run_policy.py --policy final.pt --ticks 500
```

## Reproduce `final.pt`

`final.pt` is assembled from the packaged expert checkpoints by `runners/export_neon_v5.py`; the supervisor code is
`runners/build_neon_v5_sup.py`.

```bash
bash runners/reproduce_final.sh          # writes rebuilt/final.pt and compares it with final.pt
```

The supervisor settings were recovered from the attributes stored in the shipped `final.pt` (see
`configs/supervisor_settings.txt`). Rebuilding with them gives **identical actions** to the shipped checkpoint
(`runners/verify_rebuild.py`: max |action difference| = 0.0 over 2 x 2000 ticks with the command ramped to 11 m/s,
checked both with the original and the ruff-formatted runner code).

## Training

Training code is in `train/mid_ws` (MID expert) and `train/high_ws` (HIGH expert), both built on
mjlab / MuJoCo-Warp with PPO (`training_envs/train_sf.py`, `training_envs/train_rt10.py`, rewards in
`training_envs/rewards.py`, sim-to-real domain randomisation in `training_envs/s2r_mix.py` and
`training_envs/commands_dr.py`, actuator model `training_envs/actuator_p50.py`). Launch scripts:
`train/launch_ultra_mid.sh`, `train/launch_ultra_high.sh`.

Every expert was trained by warm-starting from the previous stage. The full chain (checkpoint, exact command-line
arguments in `configs/runs/<run>/sf_args.json` / `rt10_args.json`, environment and agent configs in
`configs/runs/<run>/params/`, TensorBoard event files and logs in `logs/train/<run>/`) is listed in
`configs/lineage.json`:

- MID: `ULTRA_MID_BT2/model_20` <- `ULTRA_MID_KXB/model_60` <- `MID_XC/model_50`
- HIGH: `ULTRA_HIGH_BT2/model_20` <- `ULTRA_HIGH_KXB/model_60` <- `ULTRA_HIGH_TERM_SC/model_50` <-
  `ULTRA_HIGH_KEXT5_HARDEN/model_100` <- `ULTRA_HIGH_KEXT4/model_300` <- `ULTRA_HIGH_KEXT3/model_100` <-
  `warm_high_v4_fast.pt`

Example (final MID stage; arguments from `configs/runs/wsA_ULTRA_MID_BT2/sf_args.json`):

```bash
cd train/mid_ws/training_envs
python train_sf.py --run_name ULTRA_MID_BT2 \
  --warm_start ../../../checkpoints/lineage/wsA_ULTRA_MID_KXB_model_60.pt \
  --num_envs 6144 --lr 1.5e-4 --max_iter 80 --save_interval 20 --xmin 2.2 --xmax 7.5 --vy 0.4 --wz 1.0 ...
```

Known gap: the earliest ancestors (`MID_XC/model_50`, `warm_high_v4_fast.pt`) and the ROLL/CLIMB source
`V5_MID100_WTX` come from earlier project stages; their checkpoints are included, but not every earlier training
stage is re-documented here.

## Evaluation results (`logs/eval/`)

All numbers come from our runs of the organiser-provided MuJoCo evaluation engine (p50 actuator plant, wheel limit
33-35 rad/s). The bench is 86 scenarios per repetition; repetitions differ only by spawn yaw, and repetitions 3-5
were held out until the end. Per-scenario rows (including cost of transport) are in `bench_r*/results.json`.

| policy | bench passed, reps 0-2 | held-out reps 3-5 | 250 N push cases | median cost of transport | 100 m at cmd 11 |
|---|---|---|---|---|---|
| R10 (`checkpoints/candidates/candidate_H15_R10_LANEFIX_WTX`, `omid_mujoco/XC50_AL4`) | 224/258 | 223/258 | 12/12 | 1.00 | 15.8-19.6 s |
| Rolling only (`candidates/candidate_VR28_ROLL_ONLY_WTX`, `omid_mujoco/XC50_VR28`) | 239/258 | - | 12/12 | 0.49 | ~41.7 s (never gallops) |

- **Speed** (`XC50_AL4/summary.json`, `limits`): straight-run speed 3.2 / 4.1 / 4.7 / 5.3 m/s at commands
  3 / 4 / 5 / 6.5 m/s (MID expert), 5.9 / 7.5 m/s at 8 / 11 m/s (HIGH expert), nominal world.
- **100 m dash** (`XC50_AL4/dash/dash100.json`): 26.1-29.9 s at cmd 4, 20.0-23.2 s at cmd 7, 15.8-19.6 s at cmd 11.
- **Payload** (`payload/`): 3.5-12 kg on top, centre of mass shifted up to +-7 cm in x / y and +10 / +14 cm in z,
  cmd 11, 68 runs: the robot keeps galloping at 3.7-5.2 m/s.
- The remaining bench failures are on task criteria in a few families (rough-ground wheel bounce, standstill drift in
  the 90 s mission, hip splay in one compound case) and in Monte-Carlo medium worlds.
- `R9` (`XC50_D11`) is bench-identical to R10; `C_XCSOFT160`, `XC50_V4`, `XC50_V7`, `XC50_VR`, `XC50_VR26` are other
  final-week variants, kept for completeness.

**`final.pt` itself.** `final.pt` uses the same supervisor design as R10 with newer experts from the same chains (MID
after `KXB` + `BT2`, HIGH after `KXB` + `BT2`) and adds the closing-velocity self-collision barrier
(`sc_cbf_tau=1`); it does not carry R10's lane fix (`yk_al_high`). Its own full bench run is not in this
repository yet.

Isaac Sim dash results of an earlier candidate (KXB_R6) are in `logs/eval/isaac_sim_KXB_R6/` (marble / dry / wet):
lane deviation up to 4-10.5 m and a 2-step wheel-wheel overlap (5.8-38 mm), which motivated the closing-velocity
barrier in `final.pt` and the lane fix in R10.

`checkpoints/candidates/` holds every candidate we packaged during the final week (each with its `deploy.yaml`
and, where available, a README with its evidence).

## Code style

`pyproject.toml` configures ruff (pycodestyle, pyflakes, bugbear, isort, pep8-naming, pydocstyle with the Google
convention). All Python files are `ruff format`-ed.

- `runners/` passes `ruff check` with no findings. After the clean-up, `runners/reproduce_final.sh` rebuilds a
  `final.pt` whose actions equal the shipped one exactly (max |difference| 0.0 over 2 x 2000 ticks).
- `train/` (two near-identical workspaces, `mid_ws` and `high_ws`, plus the vendored mjlab package under
  `training_envs/rlpkg/`) still has lint findings, mostly missing docstrings and upper-case maths names; the list is
  in `logs/ruff_check_report.txt`. Only fixes that provably do not change behaviour were applied (docstring
  formatting, checked by comparing the code's syntax tree before and after).

## Report and presentation

- `report/5709_technical_report.pdf`: technical report (current draft).
- `presentation/`: placeholder for `5709_novelty_presentation.pdf`.

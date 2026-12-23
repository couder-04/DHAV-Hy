# Sprint network training files

These are the files used to train the sprint network (`policies/sprint/`). The method, rewards and results are in
`policies/sprint/README.md`.

| File | What |
|---|---|
| `train_highstride.py` | PPO trainer (mjlab + rsl_rl) with the sprint rewards, the reference-gait prior, FK self-collision termination and the warm-start protocol |
| `ref_gaits_8p5ms.py` | Fourier reference gait generator and its MuJoCo check (forward kinematics, Jacobians, motor droop, self-contact) |
| `ref_gaits_8p5ms.npz` | the verified reference gaits; stage 1 used `transverse_gallop` |
| `stages/<stage>/agent.yaml`, `deploy.yaml` | the saved PPO and deploy settings of each of the 5 stages |

## Stages

Each stage warm-starts from the last checkpoint of the one before it (`--full_warm`: actor and critic, fresh optimiser,
40 critic-only updates). The per-stage changes are listed in `policies/sprint/README.md`, section 3.3.

| Stage | Run | From | Iterations | Top command |
|---|---|---|---:|---:|
| 1 | `t27_gallop_s1` | scratch | 900 | 9.5 |
| 2 | `t27_gallop_s2` | s1 / 899 | 1000 | 10.0 |
| 3 | `t27_gallop_s3_upright` | s2 / 999 | 800 | 10.0 |
| 4 | `t27_gallop_s4_9ms` | s3 / 799 | 1000 | 10.5 |
| 5 | `t27_gallop_s5_9plus` | s4 / 999 | 1000 | 11.0 |

The shipped network is stage 5, iteration 999 (`policies/sprint/final_weights.pt` is that checkpoint).
The exact launch command lines were not saved with the runs. `python train_highstride.py --help` lists the options.
The values that changed per stage are in the table in section 3.3.

## What is not included

- **The training package.** The trainer needs the team's private training package (the mjlab task, robot assets,
  base rewards and runner), which is not shipped. Point the trainer at it with these settings in `sim/local.env`:
  `TEACHER_SRC` (source folder), `TEACHER_PKG` (import name), `TEACHER_ROBOT_MOD` (robot asset module),
  `TEACHER_RUNNER` (on-policy runner class), `TEACHER_TASK` (registered launch task id) and `TEACHER_WARM_ENV`
  (the environment variable its runner reads the warm-start checkpoint from).
- **The organisers' starter-kit scripts.** Running `ref_gaits_8p5ms.py` (it builds and checks the gaits) loads them from `ORG_STARTER` /
  `ORG_ROBOT_TAG`, along with the scene and contact helpers that sit beside them.
- **The full environment configs** (`env.yaml` of each run), because they name the private package and robot.

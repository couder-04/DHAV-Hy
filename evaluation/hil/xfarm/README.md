# xfarm

All commands: [INSTR.md](INSTR.md)

Team farm for training and evaluating PPO locomotion policies for the **DHAV-Hy** wheeled-legged
quadruped (blind: joint states + IMU). You write an experiment, then xfarm:

- trains it on **Kaggle** (a shared, encrypted account pool), **Colab** or **PARAM** (SLURM)
- scores it with the frozen eval suite, [`envsuite`](https://github.com/energy-dust/environments) `v1.2.2` (suite **v1.2.2**)
- ranks it on one combined robust table (`xfarm combined`: envsuite + starter-kit sweep + sprint stress, see [docs/v2.md](docs/v2.md))
- publishes the score to the shared **benchmarks** repo and its `LEADERBOARD.md`; `farm_speed` runs also go to the separate speed board, `LEADERBOARD_SPEED.md` (speed points, higher is better, 5.54 m/s = 100; needs a dhav-envsuite with `farm_speed@2`)

```
experiments/<name>/  →  queue branch  →  worker (any laptop)  →  Kaggle | Colab | PARAM
                                                                      ↓
              LEADERBOARD.md  ←  benchmarks repo  ←  envsuite results.json (+ Drive links)
```

## Install

Needs Python 3.10–3.13, [uv](https://docs.astral.sh/uv/) and git.

```bash
git clone https://github.com/energy-dust/xfarm && cd xfarm
uv sync --extra train --extra kaggle      # envsuite comes pinned from the environments repo, tag v1.2.2
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
```

- Gamepad for `xfarm teleop`: add `--extra teleop` (pygame). Keyboard works without it.
- Private repos: run `gh auth login && gh auth setup-git` first.
- Hacking on envsuite: `uv pip install -e ../environments` (it overrides the pin; go back with `uv sync`).
- Using plain pip: install envsuite first (`pip install "dhav-envsuite[onnx,torch] @ git+https://github.com/energy-dust/environments@v1.2.1"`), then run `pip install -e ".[train,kaggle]"`.

### macOS, Windows and Linux

xfarm runs the same on all three. Local commands work on each OS: `submit`, `status`, `worker`/`collect`, `publish`, `render --target kaggle`, CPU eval, the leaderboard build and `pool check`.

- **Training (mjlab) needs Linux and CUDA only.** Run it remotely (Kaggle or the HPC targets) through `xfarm queue`. Don't run it on a laptop.
- MuJoCo GL is chosen per OS: macOS uses `glfw`/`cgl`, Windows uses `glfw`/`wgl`, Linux uses `egl` and then `osmesa`. Set `MUJOCO_GL` to override it.
- `xfarm orgcheck` runs a bash script. On Windows it needs Git Bash or WSL on PATH; without bash it is skipped with a warning.
- Windows: turn on long paths (`git config --global core.longpaths true`, plus the `LongPathsEnabled` registry setting) if a checkout fails.

PowerShell equivalents:

```powershell
git clone https://github.com/energy-dust/xfarm; cd xfarm
uv sync --extra train --extra kaggle
.venv\Scripts\Activate.ps1
$env:MUJOCO_GL = "glfw"          # bash: export MUJOCO_GL=glfw
uv run python -m xfarm status
```

Teammates: start with [docs/TEAM.md](docs/TEAM.md) (setup and new-policy prompts for your AI agent).

## Policy lifecycle

1. `xfarm new <name> --from baseline` scaffolds `experiments/<name>/` (`config.yaml` + `policy.py`).
2. Change the policy: YAML in `config.yaml`; `configure_env` / `configure_agent` hooks or your own `train(env, exp, log_dir, device) -> torch.nn.Module` in `policy.py`; extra pip packages in `requirements: [...]`.
3. The contract: one PyTorch actor, obs → 16 joint targets at 50 Hz, exportable to TorchScript (`final.pt`), with its own obs normalisation.
4. `xfarm smoke <name>` runs a ~1 min local check (2 CPU iterations + 2 eval scenarios).
5. Commit and push `experiments/<name>`, then `xfarm submit <name>` queues the job on the `queue` branch.
6. A worker laptop (`xfarm worker`, or `xfarm worker --once` for one tick) claims it and runs it on Kaggle or Colab within the session limit (12 h on Kaggle). Videos and checkpoints go to the shared artifacts folder.
7. The run is scored on the frozen suite v1.2.1: 21 scenarios × seeds 0, 1, 2. Stress extras and the starter-kit sweep (`orgcheck`) are reported but unscored.
8. `xfarm results <name>` compares it with the leaderboard.
9. `xfarm publish <run> --push` (or worker auto-publish) adds it to the benchmarks repo. It syncs with origin first and retries a rejected push up to 3 times, never forcing.
10. The leaderboard website redeploys on that push. `xfarm promote <name>` sends a run that passes the gate and ranks first to a full HPC run.

## One-time setup

| Who | Steps |
|---|---|
| **Everyone** | `cp config/xfarm.example.yaml config/xfarm.yaml`, then fill in `paths.assets_dir`, `paths.starter_dir`, `train.task_id`, `train.task_module` and `worker.name`<br>`git clone https://github.com/energy-dust/benchmarks ../benchmarks`<br>`xfarm doctor` (fix anything marked FAIL) |
| **Workers** (laptops that dispatch jobs) | get the pool password from the admin, out of band<br>`export XFARM_POOL_PASSWORD=...`, then `xfarm worker` |
| **Admin** | see [docs/ADMIN.md](docs/ADMIN.md): pool, starter dataset, Drive, PARAM |

The robot assets and starter kit are never committed. xfarm finds them through `DHAV_ASSETS_DIR` / `XFARM_STARTER_DIR` or `config/xfarm.yaml`.

## Test a new policy in 6 commands

```bash
xfarm new wide-net --from baseline        # 1. copy the baseline
$EDITOR experiments/wide-net/config.yaml  # 2. change ONE thing (rewards, nets, curriculum, ...)
xfarm smoke wide-net                      # 3. 2 CPU iterations + 2 eval scenarios (~1 min)
git add experiments/wide-net && git commit -m "exp: wide-net" && git push
xfarm submit wide-net                     # 4. queue it (default target: compute.target)
xfarm status                              # 5. follow it
xfarm results wide-net                    # 6. score vs leaderboard; `xfarm promote wide-net` if it wins
```

- `config.yaml`: PPO, network, curriculum, domain randomization, reward weights, plus `overrides` for any dotted cfg field.
- `policy.py`: optional `configure_env` / `configure_agent` hooks for changes that YAML can't express.
- `policy.py` `train(env, exp, log_dir, device) -> torch.nn.Module` (optional): your own trainer (SAC, ...) instead of rsl_rl PPO. xfarm builds the env (hooks, history init, `RslRlVecEnvWrapper`), calls it, and exports the returned actor like PPO (`final.pt`/`policy.pt`, ONNX best-effort, `deploy.yaml`, `agent.yaml`). The actor maps obs `[N, obs_dim]` → actions `[N, 16]` and **must include its own obs normalisation**. Budget: `exp["algo"]["max_iterations"]` and `exp["algo"]["time_limit_min"]` (minutes or null); the trainer stops itself. `train_summary.json` records `trainer: custom` (PPO: `rsl_rl`). Extra packages: `requirements: [...]` in config.yaml, pip-installed by run-job before training.

## Deployability: check, export, teleop

The suite scores policies the way the robot runs them, so check these before you submit.

```bash
xfarm check runs/<exp>/<job>             # one 16-output net, 50 Hz, CPU latency, action std
xfarm export runs/<exp>/<job> --out submission/ --name wide-net
xfarm teleop runs/<exp>/<job>            # drive it yourself in the MuJoCo viewer
```

**`xfarm check`** takes a run folder, a policy folder, `final.pt` or `policy.pt`. It never trains anything.

| Check | Rule | Fails when |
|---|---|---|
| `policy_rate` | `deploy.yaml` `policy_dt` = 0.02 s (50 Hz) | another rate (no deploy.yaml → warn) |
| `network` | one TorchScript net, obs → 16 actions (12 joints + 4 wheels), no recurrent state, one output tensor | wrong dims, several outputs, GRU/LSTM |
| `latency` | p99 of batch-1 inference on **one CPU thread** ≤ `checks.laptop_budget_ms` (5 ms) | warn only (laptop timing is a proxy) |
| `action_std` | mean PPO action std from the newest `model_*.pt` ≤ `checks.max_action_std` (0.5) | warn: a noisy policy shakes on hardware |

Every training job runs the checks too (`job_result.json` → `checks`); they never fail a job.

**`xfarm export`** writes a submission folder: `final.pt` (TorchScript; `policy.pt` is a byte-identical alias), `deploy.yaml` (with
`commands: vx_max/vy_max/wz_max`, `policy_dt`, `history_init` and `history_backfill_first_frame`),
`architecture.json` + `architecture.py`, `actor_weights.npz`, a numpy-only `runner.py` (verified
against TorchScript on random inputs), an auto-filled `model.card` and `SHA256SUMS`. Fill in the
`<team>` contact (`--contact`) and anything marked TODO in the card.

**`xfarm ship <run>`** saves a trained and evaluated run in the organiser repo's `submission/`
layout, under `ship/<exp>__<run_id>/` (gitignored; `--out` to change):

```
ship/<exp>__<run_id>/
  SHIP.json               sha256 of every file, run id, iteration, suite, score, xfarm/envsuite versions, checks
  submission/
    final.pt              byte copy of train/model_<N>.pt, the iteration that was exported and evaluated
    deploy.yaml           train/params/deploy.yaml (schema v2, as the task runner wrote it)
    agent.yaml            train/params/agent.yaml
    MODEL_CARD.md         filled from the run's records; "Known limitations" has a TODO for the team
```

It fetches the run first if it is not local, and refuses (non-zero exit, one-line reason) unless:
the run was evaluated on the current suite (`--force` overrides); all files come from that run and
the checkpoint's actor weights match the evaluated TorchScript `policy/final.pt` (≤ 1e-6, plus a
forward-pass check on a zero and random 360-dim obs); weights are finite; `deploy.yaml` lists the 16
joints in organiser order (FL, FR, RL, RR × hip, thigh, calf, wheel); the actor rebuilds the way the
organiser eval does (flat `nn.Sequential` from `mlp.<i>.*`, strict load; also rsl_rl `MLPModel` from
`agent.yaml` when rsl_rl is installed); the activation is elu (the organiser eval reads it from
`params/agent.yaml` next to the checkpoint and otherwise assumes elu); no obs normalisation (its
buffers are dropped by the organiser loader); and `deploy.yaml` `twist_command` equals the trained
velocity limits (speed curriculum ceiling, else the env command ranges). The runner writes
`twist_command` before the curriculum widens it, so most runs need `--fix-velocity`, which rewrites
only those three ranges and records it in `SHIP.json`. Eval command limits that differ from the
trained ones are a warning. Custom architectures (e.g. `him-ppo`) are refused with the list of code
to port into the organiser fork's runner package first.

`--dark <repo>` runs `scripts/eval_hs_dhav1w.sh submission/final.pt` in a clean copy of the
organiser repo (`git archive HEAD`, 1 h timeout). `--into-dark` also copies the folder into
`<repo>/submission/` on a new local branch `submission/<run_id>` and commits it (author `xfarm dev`);
it refuses if `submission/` has uncommitted changes and never pushes.

Training keeps the exported checkpoint plus the newest one (`train.keep_checkpoints`, default 1)
and records `exported_checkpoint`, `exported_iteration` and their sha256 in `train_summary.json`.

**`xfarm teleop <policy>`** drives the policy in the same simulation the suite scores (hardware
limits, DC-motor clip, observation history, reset rule). Commands are stick fractions: vx 0..1 of
`vx_max`, vy and yaw −1..1 of `vy_max` / `wz_max`.

| Input | Does |
|---|---|
| Up / Down | vx ± 10 % |
| Left / Right | yaw ± 10 % (left = counter-clockwise) |
| `,` / `.` | vy ± 10 % (`,` = left) |
| End / Delete | stop |
| Home | reset to the start pose (also automatic after a fall) |
| gamepad (`--extra teleop`) | left stick vx/vy, right stick X yaw, button 0 stop, button 1 reset; `XFARM_PAD_YAW_AXIS=<n>` if yaw sits on another axis |

- `--env slopes_25deg` (any suite scenario) picks the terrain; `--vx-max/--vy-max/--wz-max` override the limits.
- **macOS:** the viewer needs `mjpython`; teleop re-launches itself under it (or run `mjpython -m xfarm teleop ...`).
- **Windows / Linux:** plain `xfarm teleop`. With no display (SSH, CI) it falls back to `--headless`: a scripted
  drive (`--script "2:0,0,0;5:0.5,0,0;3:0,0,0.5"`) that prints telemetry and can record `--video out.mp4`.

## Unscored extras: organiser sweep and stress scenarios

None of this changes `score`, `rank_key`, the gate or `promote`; it is shown next to the score.

**`xfarm orgcheck <run|policy>`** runs the organiser starter kit's own eval script
(`orgcheck.script`, relative to `paths.starter_dir`) on the TorchScript policy in a
subprocess: forward sweep up to `vx_max` (deploy.yaml `commands.vx_max`, else 5.0), no viewer,
no video, MUJOCO_GL tried in the same order as the suite eval, killed after `timeout_min`. The
starter folder is only read: the script runs in a temporary shadow copy. Outputs land in
`<run>/orgcheck/` (`flat/`, `terrain/`, `orgcheck.json`), and the `org_*` fields plus a status go
to `job_result.json` and `eval/results.json` under `orgcheck`. It runs automatically after
eval in `run-job` (not for the `smoke` profile) and after a full-suite `xfarm eval`
(`--no-orgcheck` skips it). A missing script or a failure is a warning; the job continues.

```yaml
orgcheck:
  enabled: true      # run after eval (needs paths.starter_dir)
  terrain: false     # also run the organiser terrain pass
  timeout_min: 30
  vx_max: null       # null -> deploy.yaml commands.vx_max -> 5.0
```

Fields: `org_status`, `org_vx_max_cmd`, `org_vx_max_achieved`, `org_vx_err_rms`, `org_vy_err_rms`,
`org_yaw_err_rms`, `org_track_lin_exp`, `org_cot`, `org_alive_frac`, `org_falls`, `org_runs`,
and with `terrain: true` `org_terrain_falls`, `org_terrain_runs`, `org_terrain_alive_frac`,
`org_terrain_vx_err_rms`. `xfarm results` shows `org`, `org_vx`, `org_falls`; the leaderboard
CSV gets every `org_*` column and the markdown report two reported-only tables.

**Stress scenarios** (envsuite v1.2.1 group `stress_unscored`): `stress_stairs` (step rise
0 / 0.05 / 0.08 / 0.10 m) and `stress_drop` (drop 0 / 0.05 / 0.10 m in range, 0.20 / 2.0 m out of
range). They run with the full suite and report pass, falls, `max_value_passed`, progress,
`rmse_vx` and CoT per scenario (`<env>_<field>` leaderboard columns), but are never scored.

## xfarm 2.0: suite v1.2.2 and `xfarm combined`

Python 3.12+. Pins envsuite `v1.2.2`: the wheel motor curve keeps its 45 rad/s no-load speed (v1.2.1
used the 40 rad/s reached speed as the zero-torque point, so the wheel topped out at 3.09 m/s
instead of 3.44 m/s and the torque gate tripped while cruising). `xfarm combined RUN... [--sprint]`
merges the envsuite eval, the starter-kit sweep and new sprint-speed stress points into one gate,
one 0-100 score and a list of recomputed checks. Formulas and open choices: [docs/v2.md](docs/v2.md).

## Suite v1.2.1 (xfarm 0.3.1)

xfarm 0.3.1 pins envsuite `v1.2.1` (suite **v1.2.1**: the v1.2 scenarios, unchanged). What changed:

- **RC full stick = 5.0 m/s:** `curriculum.speed.x_max: 5.0` in the template and baseline, so `deploy.yaml`
  `commands.vx_max` is 5.0. The export fallback is 5.0 too. Only the cap moved: reaching it may need
  `curriculum.speed_first` and more iterations. The wheel no-slip limit (~3.4 m/s) still bounds the real speed.
- **History starts standing:** `obs.history_init: standing` (new default). After every reset the 6-frame
  history holds 5 standing frames (all zero, gravity [0, 0, -1]) and then the first real frame, in training
  (mjlab history buffers), in `deploy.yaml` (`history_init: standing`), in `runner.py` and in the suite.
  `current` and `zeros` still work, in training as well.
- **Dash score:** the suite normalises the dash speed term by 5.0 m/s instead of 3.5, so dash scores are lower
  than under v1.2. Compare runs only within one suite; v1.2 results stay in their own leaderboard section
  (`xfarm eval <policy> --suite v1.2` re-scores on the old suite).

## Suite v1.2 (xfarm 0.3)

See [docs/v0_3.md](docs/v0_3.md) for the details. In short:

- **Training metrics:** each iteration appends a line to `train/metrics.jsonl` (reward terms, critic, KL/clip, achieved speed/tilt/CoT, wheel saturation). `train/health.json` flags values outside the healthy bands, NaN events and early instability (episode-length collapse, fall spikes).
- **NaN guard:** `train.nan_guard` (default on) sanitises and resets envs with NaN/Inf obs, rewards or dones, and stops early (exporting the last healthy policy) when more than 5 % of env-steps are bad for 3 iterations in a row. See INSTR.md.
- **Rewards:** `reward_preset: section6` (default) uses the spec section 6 weights. Override them in `rewards:` with either the section 6 or the task name.
- **Termination:** `termination.tilt_deg: 70`. A fall is tilt ≥ 70° and there is no recovery.
- **Randomisation:** `domain_rand.section7: true` applies the spec section 7 ranges the task supports and warns about the rest. `section7_overrides` changes or skips an item.
- **Payload:** the ≥ 10 kg payload is an evaluation stress only. Training keeps ±5 mm COM and adds no mass (`payload: false`).
- **Leaderboard:** v1.2 runs are ranked lexicographically in section 5 order (gate, robust speed, max reliable speed, degradation, dash, hardware load, top speed, CoT). Each row shows the criterion that decided it, plus domain subscores, per-scenario scores and the `simple_sum`. `LEADERBOARD.csv` adds the raw metrics. The ranking is **not** weighted by the judging weights (25/60/5/10) and not dash-weighted.
- **Promotion:** the run must pass the suite gate and rank strictly above the best other entry (`--force` overrides).
- **Export:** `final.pt` is the file to keep in the repo. `policy.pt` is an alias.

## Suite v1.1 rules and defaults (still apply)

| Rule | What xfarm does |
|---|---|
| Speed is scored (`dash_100m`) | leaderboard shows a **Dash 100 m** column; `curriculum.speed_first` (off by default) holds terrain levels until the speed cap reaches `terrain_after_vx` m/s |
| Slopes up to 25° | `terrain.max_slope_deg: 25` in the template and baseline |
| A few mm of COM / load offset | `domain_rand.com_offset_m: 0.005` (±5 mm on x/y/z); with `payload: false` (default since 0.3) no payload mass is added |
| PD gains are fixed | `pd_gains: unchanged`; `overrides.env` keys with stiffness/damping/actuator are rejected |
| History starts from the current frame (v1.1/v1.2; v1.2.1 starts standing) | `obs.history_init: current` (exported as `history_init: current`, `history_backfill_first_frame: true`) |
| Suites are ranked separately | `results`/`leaderboard --suite v1.2.1`; v1, v1.1, v1.2 and v1.2.1 runs never share a table |

Assumptions (also written into each `model.card`):

- **Command limits** (what stick = 1.0 means): `deploy.yaml` `commands:` > the training speed curriculum
  (`speed_levels` `x_max`, `y_cap`, `yaw_cap`) > the suite default of 5.0 m/s (suite v1.2.1; 3.0 m/s in v1.1/v1.2), 0.5 m/s, 1.0 rad/s.
- **Latency:** the robot computer (Raspberry Pi 4B) has a 20 ms policy tick. Assuming it is about 4× slower
  than a laptop core, the laptop budget is 5 ms p99 on one thread.
- **Friction** comes from the suite scenarios (e.g. grass, marble); xfarm does not change it.

## Compute targets

| Target | Best for | How it runs | Limits |
|---|---|---|---|
| `kaggle` | default experiments | worker pushes a private GPU kernel on the pool account with the most hours left | 30 GPU h/week per account, 2 running GPU sessions per account (busy accounts are skipped), about 12 h per session (xfarm caps a run at 11.5 h) |
| `colab` | quick personal runs | worker writes `run.ipynb` to Drive; you open it and click **Run all** | your own Colab quota; manual start |
| `param` | promoted full runs (`xfarm promote`) | ssh/rsync to the login node, venv staged there, `sbatch` | compute nodes are offline; needs `config/param.yaml` |
| `local` | debugging | `xfarm train <name>` or `submit --target local` | your machine |

`xfarm submit <name> --target param --dry-run` renders the kernel, notebook or sbatch file without queuing anything.

**Code shipping (no GitHub access remotely).** With `remote.code_source: archive` (the default) the worker builds two wheels on the laptop, envsuite at the tag pinned in `pyproject.toml` (checked against `uv.lock`) and xfarm at the job's commit, and ships them with the job:

| Target | How the wheels travel |
|---|---|
| Kaggle | a private dataset `<pool user>/xfarm-code-<xfarm sha>-<envsuite sha>`, created once per account and commit pair and attached to the kernel (`kaggle.code_transport: inline` embeds them in `run.py` instead) |
| Colab | `jobs/<id>/code/` in the Drive job folder, next to `run.ipynb` (embedded in the notebook if `drive.local_path` is unset) |
| PARAM | uploaded to `<remote_workdir>/code/<key>/` and installed from `file://` |

The worker finds envsuite in `XFARM_ENVSUITE_REPO`, `paths.envsuite_repo` (default `../environments`) or the editable install. Failing that, it clones once into `runs/_code/` (the laptop's own GitHub access). Packs are cached in `runs/_code/`. `remote.code_source: git` is the old path, where the remote host pip-installs from GitHub and needs a `GITHUB_TOKEN` secret.

**Kaggle session limit.** Kaggle runs at most 2 GPU sessions per account. Before claiming, the worker lists each pool account's running or queued kernels with the Kaggle API and skips accounts at `kaggle.max_running_kernels` (2), falling through to the next account. A push the API didn't predict (for example a notebook open by hand in the web UI, which the API can't see) sends the job back to the queue for another account. If every account is busy, the worker prints `all N kaggle pool accounts are busy ...` and leaves the jobs queued.

**Starter dataset sharing.** The starter kit is a private Kaggle dataset, so it must be shared (Viewer) with every pool account. `xfarm pool check` (and `xfarm doctor` when `XFARM_POOL_PASSWORD` is set) asks the Kaggle API, with each account's own credentials, whether that account can see `kaggle.starter_dataset`. Workers skip accounts that can't (`[worker] kaggle: skipping accN: cannot see starter dataset ...`, re-checked every `kaggle.starter_check_ttl_min` minutes). A kernel that starts without the dataset stops right away with the exact fix and a listing of `/kaggle/input`.

## Queue

- Jobs are JSON files on this repo's **`queue` branch**. You don't need a server or a shared token, and git history doubles as the audit log.
- A claim is a git commit plus a push, so a rejected push means another worker won and the job is retried. Two workers can never run the same job.
- The Kaggle quota ledger (`ledger/usage.json`) changes in the same commit as the claim.
- Claims that go stale (the worker died) return to the queue after `queue.stale_claim_min`.
- Job JSON holds only the experiment files, commit and budget. Task id, module and paths come from each worker's config.

| Command | Does |
|---|---|
| `xfarm status [--all]` | jobs, state, worker, account, score |
| `xfarm logs <id> [--live\|--follow] [--tail N] [--out FILE]` | print the log; a running Kaggle kernel is read live from the log stream (stops after `--idle-timeout` s without output; `--follow` reconnects until it ends) |
| `xfarm cancel <id>` | cancel in the queue; Kaggle sessions can't be stopped from the API, so it prints the kernel URL to stop it there |
| `xfarm retry <id> [--force]` | requeue (refuses while the remote session still runs; frees the reserved quota) |
| `xfarm worker [--targets kaggle,colab] [--once]` | claim, submit, poll, fetch, publish |
| `xfarm collect <id> --from DIR` | finish a job from a folder you downloaded |
| `xfarm pool usage` | GPU hours per account this week |

## Train job, then eval job (`train.mode: split`, the default)

A queued run is two jobs:

1. **Train job.** Trains, exports `policy/final.pt` (+ checkpoints, `train_summary.json`,
   `train/health.json`, `train/metrics.jsonl`, `deploy.yaml`), fsyncs everything and leaves with
   `os._exit(0)` without `env.close()`. A simulator teardown that hangs can no longer keep a
   Kaggle session busy until its time limit; the kernel ends COMPLETE (a crash after the fallback
   export ends the same way). `job_result.json` says `eval_status: deferred`.
2. **Eval job** (`kind: eval`, `parent: <train id>`). The worker queues it once the train
   outputs are fetched and `final.pt` is there; a failed train job gets none. `final.pt` travels
   inside the job JSON (base64 tar.gz, as for render jobs), so nothing is uploaded anywhere. It
   runs the frozen suite with the experiment's eval settings (seeds 0..2), on the train job's
   Kaggle account when it is free (else any), prints `[xfarm][eval] i/N scenarios done: <name>`
   as it goes, and exits hard after writing its results. The worker merges `eval/` and the scores
   into `runs/<exp>/<train id>` and publishes that run, so the leaderboard row is the same as a
   combined job's.

Cost: one more kernel start (install + starter kit, a few minutes) and one more queue slot per run;
the train job no longer keeps 90 minutes of its session for the eval.

```bash
xfarm status <exp>                         # shows "train -> eval" links
xfarm eval <train-job-id>                  # (re)queue an eval: any finished train job, also combined ones
xfarm eval <train-job-id> --local          # or score the fetched run folder here
xfarm eval path/to/final.pt --target kaggle --experiment <exp>
xfarm retry <id> / xfarm cancel <id>       # either kind
```

`train.mode: combined` keeps train + eval in one job; `env.close()` then gets
`train.env_close_timeout_s` (60 s) and is abandoned with a warning. `eval_job.budget_h` (2.0) is
the GPU-hour reservation of an eval job. Jobs queued by an older xfarm run combined.

## Remote eval and `job_result.json`

`xfarm run-job` (what a Kaggle/Colab kernel runs) trains and exports in-process, then evaluates in a
**child process** (`python -m xfarm.safe_eval`), so a crash in MuJoCo rendering can't take the job down:

1. `MUJOCO_GL=egl` with videos; 2. if that crashed with a render error, `MUJOCO_GL=osmesa` with videos;
3. if both failed (or a video attempt hit `eval.timeout_min`), the eval again **without videos**.

`job_result.json` is written right after training (`eval_status: pending`) and again at the end:

| field | values |
|---|---|
| `status` | `done` (policy trained and exported) / `failed` (training or export failed) |
| `eval_status` | `ok` / `no_video` (scored, videos failed) / `failed` (not scored) / `skipped` (`--no-eval`) |
| `artifacts` | `policy_files`, `train_summary`, `checkpoints`, ... |
| `warnings`, `eval_attempts`, `local_eval` | what went wrong per attempt; the command to score it locally |

The worker marks any `status: done` job **done**, with `done with warnings: eval <status>` when the eval
was not `ok`. A run whose result is missing or failed but which has a policy and `train_summary.json` is
collected the same way (`recovered: true`). For an unscored run it prints the local command:

```bash
uv run xfarm eval runs/<exp>/<run> --suite v1.2.1      # writes runs/<exp>/<run>/eval/, updates job_result.json
```

`xfarm eval` accepts a policy file, a `policy/` folder, a run folder (`runs/<exp>/<run>`) or its `out/`.
After that, `xfarm results`, `publish` and `promote` treat the run like any other.

## Videos on demand: `xfarm render`

The eval films only the dash scenarios (`eval.video_scenarios: dash`; `xfarm eval --video-all` films
all). To film others for a finished run later, without re-scoring it:

```bash
uv run xfarm render --list                                    # scenario names of the frozen suite
uv run xfarm render <exp>/<run> --scenarios stress_push,terrain_sweep_stairs [--seed 1]
uv run xfarm render <exp>/<run> --scenarios all --target kaggle   # small queued GPU job (0.5 h budget)
```

- Uses the policy the eval scored and the run's suite; one episode per scenario with that seed (the eval scores seeds 0, 1, 2).
- Writes `<run>/renders/<scenario>_s<seed>.mp4` and `renders/index.json`. Never touches `eval/` or `job_result.json`.
- Copies the videos to the shared Drive at `runs/<exp>/<run>/renders/` (via `drive.local_path`, or the mounted `drive.colab_root` on Colab). Use `--no-upload` to keep them local.
- `--target kaggle|colab` sends the policy inside the job; a worker collects the videos. The commit you're on must include `xfarm/render.py`, so push it first.

## Results & leaderboard

- Each run ends with `runs/<exp>/<job>/eval/results.json` from envsuite. Score is 0–100, higher is better, and falls are counted. Suites v1.2 and v1.2.1 add a `selection` block (gate, robust speed, …, domain subscores, `simple_sum`, per-scenario scores). `xfarm leaderboard` also writes `LEADERBOARD.csv`.
- Each suite version has its own leaderboard section. `xfarm results <exp> --suite v1.2.1` and `xfarm leaderboard --suite v1.2.1` filter to one; `xfarm eval <policy> --suite v1` re-scores on an older suite.
- Workers auto-publish full-suite runs to `../benchmarks/runs/<exp>/<run>/` and regenerate `LEADERBOARD.md`. Commits stay local unless `worker.auto_push: true`. To publish by hand, run `xfarm publish <run> [--push]`.
- Smoke, partial or time-budget-cut (`incomplete`) runs and runs with fewer than 3 seeds are never ranked (`publish --allow-partial` forces it).
- Videos and checkpoints go to the shared Drive folder. The benchmarks repo stores only links, and xfarm refuses to commit anything over 50 MB.
- `xfarm promote <exp>` gates the run against the best other entry. Suites v1.2/v1.2.1: the suite gate must pass and the run must rank strictly above it. v1/v1.1: score ≥ best × 1.02 with no extra falls. If it passes, a full PARAM run is queued (`gate:` in the config).

## Secrets

| What | Where | Committed? |
|---|---|---|
| Kaggle accounts | `secrets/pool.enc` (Fernet + scrypt) via `xfarm pool add` | encrypted only |
| Pool password | `XFARM_POOL_PASSWORD` or a prompt; shared out of band | never |
| GitHub token (remote) | **not needed** with `remote.code_source: archive` (default). Only for `code_source: git`, as a Kaggle Secret or Colab `userdata` `GITHUB_TOKEN` attached to the notebook | never |
| PARAM ssh key | `config/param.yaml` holds only the key's *path* | never (git-ignored) |

`secrets/*` is git-ignored except `pool.enc`, `pool.example.json` (fake) and `README.md`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `train.task_id is not set` | fill in `config/xfarm.yaml` → `train` (or set `XFARM_TASK_ID`) |
| `robot assets not found` | set `DHAV_ASSETS_DIR` or `paths.assets_dir` |
| `envsuite x != pinned v1.2.1` / `not the pinned v1.2.1` | `uv sync` (drop the editable override) |
| `xfarm teleop` viewer won't open | macOS: `mjpython -m xfarm teleop ...`; no display: `--headless [--video out.mp4]` |
| `check` warns about latency | shrink the hidden layers; time it on the robot if you can |
| remote log: `git clone ... exit status 128` during pip install | the job used `remote.code_source: git` with no token. Switch to `archive` (default) and resubmit |
| `cannot find envsuite <tag>` / `does not match uv.lock` | point `paths.envsuite_repo` / `XFARM_ENVSUITE_REPO` at an environments clone that has the pinned tag, run `git fetch --tags`, or run `uv lock` after changing the pin |
| `all N kaggle pool accounts are busy` | every account already has 2 running kernels. Jobs stay queued and start when a session ends. Stop stale sessions on kaggle.com |
| mujoco render FAIL (headless) | `export MUJOCO_GL=egl` (or `osmesa`) |
| remote job: `run-job` segfault (-11) after export, no `job_result.json` | fixed in 0.3.1: run-job evaluates in a subprocess (EGL, then OSMesa, then no video) and always writes `job_result.json`. For an older run: `xfarm collect <id> --from runs/<exp>/<run>`, then `uv run xfarm eval runs/<exp>/<run> --suite v1.2.1` |
| `done with warnings (eval failed)` | the policy trained and was collected but not scored. Run the printed `uv run xfarm eval runs/<exp>/<run> --suite ...` locally |
| `decryption failed` | wrong pool password |
| job stuck in `claimed` | the worker died; the job requeues after 45 min, or run `xfarm retry <id>` |
| Kaggle `push` 401/403 | the account key is stale: `xfarm pool add <name>` again, or `pool disable <name>` |
| Colab job never finishes | open `jobs/<id>/run.ipynb` from Drive and **Run all**; set `drive.local_path` so the worker sees `DONE` |
| remote run ignores my code change | commit and push first; remote runs install xfarm at the job's commit |

Run `xfarm <command> -h` for every flag. Tests: `uv run pytest` (offline); `XFARM_E2E=1 uv run pytest -m slow` for a real CPU smoke.

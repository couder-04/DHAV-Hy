# xfarm-cli design

The team's one tool for testing, training, simulating and shipping DHAV-Hy locomotion policies. Approved in conversation on 2026-11-07.

## Goal

A teammate clones one repo, runs a one-time setup, and can then train and test policies on the team's GPU servers, check a policy on a Raspberry Pi, and prepare a submission for xTerra, without needing server logins.

## Rules for building

- Ask the owner before any new system design choice.
- Ask before any push. Nothing is pushed without approval.
- Never touch other people's jobs or existing files on the servers. Use only `~/IITM15/xterra`.
- No private, institute or company names in anything the pipeline publishes.

## Repos

`xfarm-cli` is the main repo and holds the flows. The other five keep the logic. They are cloned side by side, at versions pinned in `repos.lock`.

| Repo | Owns |
|---|---|
| `xfarm-cli` | `xterra` command, the 5 modules' flows, setup, compatible versions, team guide |
| `environments` | Farms, environments, physics, metrics, scoring |
| `xfarm` | Experiments, train cards, training, evaluation, teleop, submissions, Kaggle |
| `GPU_Runner` | Job cards, bridge, server discovery, estimates, scheduling, logs, results |
| `benchmarks` | Published results, leaderboard, website |
| `dark` | Official code, `submission/`, xTerra's evaluation pipeline |

Teammate setup: clone `xfarm-cli`, run `python setup.py`, run `xterra doctor`. The CLI offers both a menu and plain commands.

## Compute

| Server | GPUs | Jobs start | Free memory from | Limit |
|---|---|---|---|---|
| A100 | 5 × 40 GB, shared | Directly, with a locked re-check | `nvidia-smi` | None |
| H100 | MIG 10, 20, 40 GB | SLURM slice | SLURM plus real slice memory | 36 h |
| Rudra | 2 × 80 GB per node | SLURM, idle nodes first | SLURM and account quota | 96 h |
| Kaggle T4 | Free tier | Through `xfarm`, estimates and smoke checks only | Estimate | Smoke only |

- **Bridge:** runs on the A100, under its account. Teammates push job cards to GitHub, and the bridge assigns and runs them, then publishes the board and results. It keeps working when laptops are closed. It restarts itself if the server allows it.
- **Rudra access:** the bridge uses its own key, restricted to the A100's address. The owner's fingerprint login on their Mac stays.
- **Job names:** `xterra_####`, in `~/IITM15/xterra/xterra_####/`.
- **Fit:** a job that cannot fit does not start, and the user is told the largest safe bot count. Out-of-memory ends in state `oom` with a clear note.
- **Defaults:** default bots and iterations are measured on all 3 servers, not guessed.

## Farms

`environments/farms/` holds `farm_base`, `farm_speed` and `farm_real`. Each has `farm.yaml`, one folder per environment, `scoring/scoring_vN.md` and locked `releases/`.

- An environment's `env.yaml` may point to a shared scenario, so farms do not duplicate code.
- Formula blocks in `scoring_vN.md` are what actually runs. `scoring.py` is allowed only for logic a formula cannot express.
- `xterra farm` provides `new-env`, `new-scoring`, `check`, `release` and `rescore`.
- Any change creates the next release, `farm@N`. Raw metrics are stored, so old runs can be re-scored. A new environment with no data shows "needs rerun". Every leaderboard row shows the farm, release and scoring version.
- `farm_base@1` is today's suite `v1.2.2`, with its digests unchanged.
- `farm_speed` has all of `farm_base`'s environments, plus five 100 m courses: flat ground, grass-like ground, marble-like low friction, 5 cm bumps and 10 cm bumps. Its score is the average 100 m time across those five courses, lower is better. A fall or an unfinished run on any course gives no score for the farm. Other environments run and are reported, but are not scored.
- `farm_real` holds the owner's sim2real environments, added later.

## Module 1: Test

1. Choose farm, environments, policy, bots and bot split.
2. Plan: VRAM needed and time on each server. Refuse unsafe bot counts.
3. Create the job.
4. GPU screen: many bots, fast, not leaderboard-grade. Weak policies stop here.
5. Reference score: `RK4` on server CPU cores, in parallel, seeds 0, 1, 2. This goes on the leaderboard.
6. Live logs, stored continuously.
7. After the run or on request, render videos of chosen environments.
8. Store every metric in the Policy Benchmark Doc, upload to Drive with `rclone`, compute the score.
9. Publish to `benchmarks`. Keep the lab-server hosting, add farm tabs and lazy loading, and fix the `raw_rmse_vy` column that hides lateral weakness.

## Module 2: Train

1. Create the experiment and ask which environments to train on.
2. Fill in `train_card.yaml`, required before training: policy name, paper links, architecture, rewards, losses, hyperparameters, simulator, training script (optional), bots, bots per environment, target speeds, checkpoint and video rules, GPU choice.
3. Validate the card and run a smoke test.
4. Measure VRAM at small bot counts and predict the full run. Suggest bots and a server once; if the user overrides, use theirs.
5. Create the job and show the time in queue, the training time, and when the final checkpoint and logs should be ready.
6. Run with the built-in mjlab PPO or the user's own script. Log metrics each iteration, flag saturation and save a checkpoint when it happens, save periodic checkpoints.
7. Live logs. Save graphs, `LOSSES_AND_REWARDS.md` and `ARCHITECTURE.md`.
8. Render chosen runs and upload to Drive.

Also: warm start, resume and run comparison. Farm environments convert to mjlab terrains where the geometry fits. Isaac is a placeholder. Defaults: checkpoints every 100 iterations and on saturation, video at the end.

## Module 3: Simulate

1. Choose environment and policy.
2. CPU smoke test on the laptop. If it fails, stop.
3. SSH to the Pi, copy `final.pt` and `deploy.yaml`, verify the checksum.
4. Live loop over Wi-Fi: MuJoCo and live frames on the laptop, policy on the Pi at 50 Hz, USB gamepad plugged into the Pi. Physics waits for each action, so Wi-Fi delay cannot change the robot's behaviour. Delay tests use a controlled delay added in the simulator.
5. PASS or FAIL: file intact, loads, no crash, no NaN, the Pi's own computing keeps 50 Hz, finishes. No sensor or performance reports.

## Module 4: Ship

1. Show the leaderboard. The user names the policy; nothing is auto-picked.
2. Strict check using only `dark`: a clean copy of its current commit, sent as a job to a server's CPU, running `scripts/eval_hs_dhav1w.sh` with `TERRAIN=1`, plus `--payload-kg 10`. No `xfarm` or `envsuite` scoring. Fail on any fall or self-collision, and report speed and tracking.
3. On pass and the user's approval, replace the files in `dark/submission`: `final.pt`, `final_weights.pt`, `deploy.yaml`, `agent.yaml`, `MODEL_CARD.md`, plus the architecture and runner code. Verify with `export_final.py --check`, and repeat the check on the generated `final.pt`.
4. Commit architecture and weights together.
5. Ask before pushing. Then push and run the Checkpoint workflow: dry run, then real.

## Module 5: `gpu_bench`

`xterra gpu_bench [--watch]` shows free GPUs, running jobs, queued jobs and finished jobs in one view, with elapsed time, time left, queue position and estimated start. Teammates see what the bridge last published.

## Run record

Each `results/xterra_####/` holds the job and result files, log tail, docs, plots, Doc metrics, score, the exact commit of all 6 repos, and links to videos on Drive.

## Access and safety

- Passwords and keys only in `~/.xterra/` on the A100 and the owner's Mac.
- Teammates need GitHub access to all 6 repos, and nothing else for server jobs. Pi login details stay local to whoever runs Simulate.
- Redaction: a local list of names is applied to everything the pipeline publishes. It matches whole names, case-insensitively, treating `_` and `-` as separators. The files `dark` requires stay as they must be. Existing run names and git history are left unchanged.
- Files over 50 MB never go into git.
- The old `paramfarm` stays while its dispatchers run.

## Operating systems

`xfarm-cli`, Simulate's laptop side and CPU evaluation work on macOS, Windows and Linux. GitHub Actions checks all three. The bridge and training run on the Linux servers.

## Already built and to be connected

`GPU_Runner`'s runner, and `xfarm`'s train card, own-script option, saturation flags, graphs and bot split. All of this is uncommitted in the local repos.

## Known risks

- The A100's disk is 98% full. The bridge is cut off during a campus network outage or A100 reboot, though running jobs continue.
- Rudra's manual describes captcha and password logins and says nothing about unattended keys or several people's jobs on one account. The owner has accepted this.
- Rudra's `/scratch` has about 128 GB left in its quota, and files unused for 3 months are deleted.
- `dark`'s check may not include the 250 N push, depending on what its scripts support.
- `dark`'s current policy barely tracks lateral commands. This needs retraining and is not a pipeline task.

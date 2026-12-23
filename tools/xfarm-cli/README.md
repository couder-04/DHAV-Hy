# xfarm-cli

One command for testing, training, simulating and shipping DHAV-Hy locomotion policies. This is the main repo, and it uses the other five: `dark`, `environments`, `xfarm`, `GPU_Runner` and `benchmarks`.

## Set up once

You need Python 3.12 or 3.13, Git, and GitHub access to all 6 repos. If you run the setup with another version, it looks for 3.12 or 3.13 itself.

```bash
gh auth login && gh auth setup-git
git clone https://github.com/energy-dust/xfarm-cli
cd xfarm-cli
python bootstrap.py
```

This clones the other repos next to `xfarm-cli`, leaves any you already have alone, and runs the checks. If something is wrong, it tells you how to fix it.

Using an AI agent? Ready-to-paste prompts for setting up again, putting up a training job and putting up a testing job are in [docs/AGENT_PROMPTS.md](docs/AGENT_PROMPTS.md).

Then run `.venv/bin/xterra` for the menu (on Windows, `.venv\Scripts\xterra`), or use the commands below. Leave a flag out and the command asks. Press Enter to take the bracketed default. Where a list is printed, a number picks that line.

## Git identity (once per teammate, in every repo you push from)

GitHub rejects a push whose commits carry a private email, and `GPU_Runner` has a privacy scrub (`farm-param scrub`) that reads the staged files and your Git `user.name` and `user.email`, and blocks the commit on a personal email or a forbidden word. A noreply address passes both. `xterra doctor` warns for each repo that isn't set up.

1. On GitHub, open Settings → Emails.
2. Turn on **Keep my email addresses private**.
3. Copy your own noreply address. It looks like `<id>+<username>@users.noreply.github.com`.
4. Set it in each repo you commit to. They sit next to `xfarm-cli`: `GPU_Runner` (every job), `benchmarks` (`test publish`), `dark` (`ship`), plus `xfarm` and `environments` if you edit them.

```bash
for repo in . ../GPU_Runner ../benchmarks ../dark ../xfarm ../environments; do
  git -C $repo config user.email "<id>+<username>@users.noreply.github.com"
  git -C $repo config user.name "<your-github-username>"
done
```

5. Install the scrub hook in `GPU_Runner` (once per clone):

```bash
cd ../GPU_Runner && ../xfarm-cli/.venv/bin/farm-param scrub --install-hook
```

Notes:

- Use your own identity. If you borrow a teammate's, GitHub credits your commits to their account.
- Run it once per clone. You don't repeat it for each job.
- It changes only those repos' commit identity. Your GitHub login, SSH keys and account email settings stay as they are.
- Leave `farm-param scrub` on. Check by hand with `.venv/bin/farm-param scrub --staged` from inside `GPU_Runner`; it prints `scrub: clean` or lists what it blocked.

## Menu

```bash
xterra
```

```text
xterra
  1. test       score a policy on a farm
  2. train      train a policy on the GPU servers
  3. simulate   smoke test, then run a policy on the Pi with the gamepad
  4. ship       check a policy with dark, then prepare the submission
  5. gpu_bench  free GPUs, running and queued jobs
  6. cpu_bench  free CPU cores, running and queued CPU jobs
Choose a number, or q to quit:
```

| Choice | Runs | What you are asked |
|---|---|---|
| `1` | `xterra test` | Policy file, farm, environments, then `Start this? (y/n)` (Enter means yes) |
| `2` | `xterra train --help` | Nothing. Train needs a subcommand, so use the commands below |
| `3` | `xterra simulate` | Policy file, farm, environment. Then the smoke test, then the Pi |
| `4` | `xterra ship` | Nothing. Prints the leaderboard and how to name a policy |
| `5` | `xterra gpu_bench` | Nothing. One snapshot, then it exits |
| `6` | `xterra cpu_bench` | Nothing. One snapshot, then it exits |
| `q` | | Quit |

`xterra doctor` and `xterra farm` are not in the menu.

If the plan says a job can't run anywhere (for example too many bots for any free GPU), `test` and `train` stop there, remove the files they just made, and exit with a non-zero code. Every command that asks a question can also take the answer as a flag. With no terminal to ask on, it tells you which one is missing.

`--plan-only` prints the fit and starts nothing. It still writes a local card under `GPU_Runner/jobs/` and a copy under `GPU_Runner/release-src/`. Those files are not pushed. Drop `--plan-only` only when you want the job submitted. `--yes` skips the start question and does submit. `--now` starts the job from the bridge machine instead of pushing the card for the bridge.

## 1. Test

A fast GPU screen with many robots runs first. If you leave the screen on, the reference score runs on CPU afterwards (`RK4`, 16 cores, seeds 0, 1, 2). That CPU score is the one that can go on the leaderboard. `xterra test` with no subcommand is `xterra test run`.

```bash
xterra test run \
  --policy final.pt \
  --deploy deploy.yaml \
  --farm farm_speed \
  --envs course_flat,course_grass \
  --bots 64 \
  --split '{"course_flat": 0.5, "course_grass": 0.5}' \
  --server a100 \
  --plan-only
```

| Flag | Meaning |
|---|---|
| `--policy` | `final.pt`. Asked if omitted. The file must exist |
| `--deploy` | Defaults to `deploy.yaml` next to the policy |
| `--farm` | `farm_base`, `farm_speed`, or `farm_real`. Default when asked: `farm_base` |
| `--envs` | Comma-separated names or numbers from the list, or `all`. A name typed twice runs once. When asked, the farm's environments are listed first, and a mistyped one is asked again. Default when asked: `all` |
| `--bots` | `auto` (default), or a whole number above 0. `auto` uses the most that fit |
| `--split` | JSON shares of bots per environment, for the GPU screen only. Each name must be one of the chosen environments, and each share above 0 |
| `--server` | `auto` (default), `a100`, `h100`, or `rudra` |
| `--no-screen` | Skip the GPU screen and run only the CPU reference score |
| `--plan-only` | Show fit and time. Nothing is submitted |
| `--yes` | Submit without asking `Start this?` |
| `--now` | Start from the bridge machine instead of pushing |

Same run with the short form, which is what the old examples use:

```bash
xterra test --policy final.pt --farm farm_speed --envs course_flat,course_grass
```

After a finished test, publish the CPU score (local commit in `benchmarks`, not pushed) or film environments. `video` needs a GPU and submits immediately. `CODE` is the bundle name, like `test-final-20261107-120000`, under `GPU_Runner/release-src/`.

```bash
xterra test publish xterra_1234 --experiment my-policy
xterra test video test-final-20261107-120000 --farm farm_speed --envs course_flat --server a100
xterra test video test-final-20261107-120000 --farm farm_speed --envs course_flat --now
```

Videos are not copied into git: they stay on the server in `~/IITM15/xterra/<job>/out/video/`, and the job's number is in `xterra gpu_bench`. `publish` only accepts a full suite of the farm, so a one-environment test is refused as a partial suite. `publish` reads `GPU_Runner/results/xterra_1234/out/reference/results.json`. If it is missing: `git -C ../GPU_Runner pull`.

## 2. Train

Training needs a complete card in `xfarm/experiments/<name>/train_card.yaml`: policy name, summary, paper links (or `papers: none`), architecture, rewards, losses, and hyperparameters. `bots: auto` uses the most bots that fit the chosen GPU. The default is 2,000 iterations. Numbers you pass on the command line override the card. Set `entry` to your own training script in that folder. Set `resume` to a checkpoint in that folder to continue a run.

```bash
xterra train new my-policy --from baseline
xterra train card my-policy
xterra train terrains my-policy
xterra train run my-policy --bots 64 --iterations 100 --server a100 --plan-only
xterra train run my-policy --yes
xterra train run my-policy --now
xterra train compare xterra_1234 xterra_1235
```

| Command | What it does |
|---|---|
| `new NAME` | Creates `xfarm/experiments/NAME/` with `config.yaml`, `policy.py`, and an empty `train_card.yaml` |
| `new NAME --from BASE` | Copies `BASE`'s config and policy. The card still starts empty |
| `card NAME` | Prints whether the card is complete, and every missing field |
| `terrains NAME` | The terrains this task trains on, and how many bots each gets. Needs `mjlab`, which isn't installed by default because it is large: `.venv/bin/python -m pip install -e ".[terrains]"` (or `pip install mjlab==1.5.3`) |
| `run NAME` | Checks the card, shows which GPU fits and when it should finish, then asks `Start this? (y/n)` (Enter means yes) |
| `compare JOB ...` | Last-iteration metrics from each job's `metrics.jsonl` |

### Rudra: reserve one GPU or both

A Rudra node has 2 GPUs. `train run --server rudra` asks how many to reserve (or pass `--gpus 1` or `--gpus 2`):

| Choice | What happens |
|---|---|
| **1 GPU** | Nothing more to decide. Rudra gives every job **all of a node's memory**, so Slurm will not start another job on the node's other GPU: it stays idle. |
| **2 GPUs** | The job gets the whole node and **both GPUs must be used**. You say how with `--gpu-mode`: **`pair`** = two trainings side by side (this experiment on GPU 0, `--pair OTHER` on GPU 1, each with its own output `out/pipe_a`, `out/pipe_b`; the log tags lines `[a]` and `[b]`; the job fails if either fails), or **`parallel`** = one training across both GPUs (`CUDA_VISIBLE_DEVICES=0,1`, `XTERRA_NUM_GPUS=2`; your trainer has to use them, for example dark's trainer with `--distributed`; it needs an `entry` script, because xfarm's built-in trainer runs on one GPU). |

```bash
xterra train run my-policy --server rudra --gpus 1 --plan-only
xterra train run my-policy --server rudra --gpus 2 --gpu-mode pair --pair my-other-policy --plan-only
xterra train run my-policy --server rudra --gpus 2 --gpu-mode parallel --plan-only   # with an entry script
```

With a mode but no `--gpus`, 2 is assumed. Other servers give one GPU and need no choice. While a 2-GPU job runs, both GPUs are sampled every 30 s into `gpu_usage.csv`; `result.json` gets each GPU's mean utilization, and a GPU under 5 % busy for about 5 minutes gets a warning line in `train.log`. `xterra train compare JOB` shows each pipeline of a pair in its own column. `gpu_bench` marks a node where a 1-GPU job leaves the other GPU idle.

`run` flags: `--bots` (`auto` or a whole number above 0), `--iterations` (a whole number above 0), `--server` (`auto`, `a100`, `h100`, `rudra`), `--plan-only`, `--yes`, `--now`. A very small run is fine: its estimate never shows below 0.01 h.

## 3. Simulate

If there is no Pi set (`--pi` or `~/.xterra/pi.yaml`), or `deploy.yaml` doesn't say the history length, it stops at once, before any test runs. A CPU smoke test then runs on this machine. If it fails, nothing is sent to the Pi. If it passes, `final.pt`, `deploy.yaml`, and the Pi agent are copied over SSH, checksums are checked, and the policy runs on the Pi at 50 Hz with a USB gamepad. MuJoCo and the live frames stay on the laptop. Physics waits for each action. It ends in PASS or FAIL. The Pi needs Python, PyTorch, and `pygame`. `deploy.yaml` must say the observation history length (`history_size`, `obs_history_length`, or `history_length`).

```bash
xterra simulate \
  --policy final.pt \
  --deploy deploy.yaml \
  --farm farm_base \
  --env terrain_sweep_flat \
  --pi user@raspberrypi \
  --seconds 60 \
  --delay-ms 0 \
  --smoke-only
```

| Flag | Meaning |
|---|---|
| `--policy` | `final.pt`. Asked if omitted |
| `--deploy` | Defaults to `deploy.yaml` next to the policy |
| `--farm` | Asked if omitted. Default: `farm_base` |
| `--env` | One environment. Asked if omitted. Default: the first environment in that farm |
| `--pi` | `user@host`. Or set it once in `~/.xterra/pi.yaml` as `dest: user@host` |
| `--seconds` | How long the Pi run lasts. Default 60 |
| `--delay-ms` | Extra delay added in the simulator, for a delay test. Default 0 |
| `--smoke-only` | Stop after the laptop smoke test. Nothing is copied to the Pi |

`farm_real` has 18 environments (see `farm_real`'s `scoring_v2.md`). A farm with none tells you to run `xterra farm new-env`.

## 4. Ship

`xterra ship` with no subcommand shows the leaderboard (`benchmarks/LEADERBOARD.csv`, top 10) and tells you how to name a policy. You name it. Nothing is auto-picked.

```bash
xterra ship
xterra ship board
xterra ship check --job xterra_1234 --server a100
xterra ship check --policy ../path/to/export --now
xterra ship generate --check xterra_1240 --job xterra_1234 --message "Update the submission"
xterra ship generate --check xterra_1240 --policy ../path/to/export --yes
xterra ship push
xterra ship collisions --policy ../path/to/export
```

| Command | What it does |
|---|---|
| `ship` / `ship board` | Leaderboard. No job is started |
| `ship check` | Strict check using only `dark`, on a server CPU (8 cores, about 1 h). Submits immediately. There is no `--plan-only` |
| `ship generate` | After a passed check: show a `FLAG:` line if the robot's parts touched each other in MuJoCo (about a minute; `--no-collisions` skips it; it never blocks), replace `dark/submission`, verify, commit. Asks before replacing (Enter means no) and asks again before any push |
| `ship push` | Push `dark`. Asks first (Enter means no) |
| `ship collisions` | A report of how long the robot's own parts touch (self-collision) and how long two legs touch (leg-collision), from MuJoCo contacts in `envsuite`, on this machine. It runs three short scenarios by default (`--envs` to change, `--farm`, `--policy FOLDER` with `final.pt` and `deploy.yaml`). It only reports: it never blocks `check`, `generate` or `push`. `dark`'s own evaluator does not report this, which is why `check` can't judge it |

`check` also refuses a `final.pt` that isn't TorchScript before submitting anything, because the check uses an hour of server time. `check` and `generate` need either `--job` (reads `GPU_Runner/results/<job>/out/export/`) or `--policy` (a folder). The folder must contain `final.pt`, `final_weights.pt`, `deploy.yaml`, and `agent.yaml`. `dark` must have a clean git status. `final.pt` must be TorchScript, not a raw checkpoint, and it must be the same file the check job ran. `--yes` skips only the replace question, never the push question. `--no-verify` skips `scripts/export_final.py --check`. `--server` and `--now` apply to `check` only.

A pass means every dark run finished and none fell. The check also reports top speed. Dark's evaluator does not report self-collision, so this check cannot judge it.

After a push, the Checkpoint workflow copies it to the IIT fork:

```bash
gh workflow run checkpoint.yml -R energy-dust/dark -f dry_run=true
gh workflow run checkpoint.yml -R energy-dust/dark -f message="Update solution"
```

## 5. gpu_bench

Free GPUs, running jobs, queued jobs, and jobs that finished recently.

```bash
xterra gpu_bench
xterra gpu_bench --watch
xterra gpu_bench --watch --every 30
```

`--watch` refreshes until you stop it. `--every` is the pause in seconds (1 or more, default 30). Rudra shows as unreachable until `gpu-runner connect rudra`.

## 6. cpu_bench

The same view as `gpu_bench`, for CPU cores: free cores per server, then the CPU jobs (cards with `gpus: 0`, like the reference score of `xterra test`) that are running, queued, or finished recently.

```bash
xterra cpu_bench
xterra cpu_bench --watch
xterra cpu_bench --watch --every 30
```

`--watch` and `--every` work as in `gpu_bench`. With server access it reads the cores live. Without it, it shows what the bridge last published, and `FREE CPU CORES` says `not published yet` until the bridge's next update after this change.

## Doctor

```bash
xterra doctor
```

Checks git, GitHub access, and that `dark`, `benchmarks`, `environments`, `GPU_Runner`, and `xfarm` sit next to this repo. A repo on a different commit than `repos.lock` is a warning, not a failure. The line under the warning is the checkout that matches the lock.

## Farms

Not in the numbered menu. `xterra farm` with no subcommand lists the farms and their releases.

```bash
xterra farm
xterra farm list
xterra farm new-env farm_real my_course
xterra farm new-scoring farm_base
xterra farm check farm_real
xterra farm release farm_real
xterra farm rescore farm_base ../benchmarks/runs
```

| Command | What it does |
|---|---|
| `list` | Name, release, environment count, scoring file |
| `new-env FARM NAME` | Creates that environment's `env.yaml`. Then edit it |
| `new-scoring FARM` | Copies the newest scoring file to the next `scoring_vN.md`. It is not active until `release` |
| `check FARM` | Problems that would block a release |
| `release FARM` | Locks environments and the newest scoring as the next `farm@N` |
| `rescore FARM DIR` | Scores each stored `results.json` under `DIR` with the farm's current scoring |

Current farms: `farm_base` (the v1.2.2 suite), `farm_speed` (those environments plus five 100 m courses: `course_flat`, `course_grass`, `course_marble`, `course_bumps_5cm`, `course_bumps_10cm`), and `farm_real@2` (18 sim-to-real environments copied unchanged from the other farms: motor and gain mismatch, latency, contact, payload, surfaces. Its score is half the mean and half the worst scenario). `farm_speed`'s score is the average 100 m time on those five courses. A fall or an unfinished course gives the farm no score.

## How jobs run

Jobs are named `xterra_####` and run in `~/IITM15/xterra/`. You push a job card to GitHub, and the bridge on the A100 assigns it to a server and publishes the results. So you only need GitHub access, and you can close your laptop. The details are in `GPU_Runner`'s README.

`repos.lock` lists the versions of the 5 repos tested together. `xterra doctor` warns if a repo is on a different commit, so you can still work in them.

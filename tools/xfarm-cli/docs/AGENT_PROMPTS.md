# Prompts to hand to an AI agent

Three prompts to paste into an agent (Claude Code or another) running on your own machine. Each follows the rules in
[AGENTS.md](../AGENTS.md). Where a prompt says `XFARM_CLI`, put the absolute path of your `xfarm-cli` checkout. The tool is
`$XFARM_CLI/.venv/bin/xterra` (on Windows, `%XFARM_CLI%\.venv\Scripts\xterra`).

1. [Set up again on a device](#1-set-up-again-on-a-device)
2. [Put up a training job](#2-put-up-a-training-job)
3. [Put up a testing job](#3-put-up-a-testing-job)

Each prompt is followed by a table of what **you** decide and what the tool decides. An agent must ask you for anything in your column.

---

## 1. Set up again on a device

Run it from anywhere. It brings an existing setup up to date without throwing away your work, or sets up a fresh one.

```
You are helping me set up the team's xterra tools again on this machine.
Set once: XFARM_CLI = <absolute path to my xfarm-cli checkout; if there is none, tell me and we clone it>.

RULES (from AGENTS.md in xfarm-cli; read it first):
- Never run `git reset --hard`, `git checkout <commit>`, `git clean`, `git stash` or `git push --force`. Never delete a folder.
- Do not touch ~/.xterra, ~/.ssh, or anything inside xfarm/experiments, GPU_Runner/results or my own files.
- Never run `xterra ship check`, `ship push`, or submit any job. This task changes nothing on the servers.
- If a repo has local changes, is not on `main`, or has commits GitHub does not, STOP and ask me. Do not fix it yourself.
- Show me each command's result. If a step fails, say so plainly and stop; do not carry on.

STEPS
1. Check the basics and report each: `git --version`, `gh auth status` (if not logged in, tell me to run `gh auth login && gh auth setup-git` myself), and Python 3.12 or 3.13.
2. The six repos sit next to each other: xfarm-cli, GPU_Runner, environments, xfarm, benchmarks, dark. For each one that exists: `git fetch`, then report its branch, whether it is clean, and how many commits it is behind or ahead of origin/main.
   - clean, on main, only behind: run `git pull --ff-only`.
   - anything else: list it for me and wait.
   - GPU_Runner must be on `main`. Job submissions are pushed to the current branch, and the bridge only reads main. If it is not on main and is clean, tell me; do not switch it without asking.
3. From xfarm-cli run `python bootstrap.py`. It clones any missing repo at the tested commit, leaves existing repos as they are, remakes `.venv` if its Python is wrong, installs everything and runs the checks.
4. Git identity. For each of the six repos run `git -C <repo> config user.email` and `user.name`. GitHub rejects a push whose email is private. If any is not a `...@users.noreply.github.com` address, ask me for my GitHub noreply address and username (GitHub Settings -> Emails), then set them with `git -C <repo> config user.email ...` and `user.name ...`.
5. Run `$XFARM_CLI/.venv/bin/xterra doctor`. It must end with "All good" and show every repo and "git identity" line as ok. Report any warning.
6. Prove it works without changing anything: `xterra gpu_bench` and `xterra cpu_bench`. Both should print free GPUs and cores.
7. Tell me what I need to do myself, if anything (GitHub login, a Pi, Rudra access), and that I can now use the training and testing prompts.

MY DECISIONS (ask if needed): which repos with local changes to leave alone or update; my GitHub noreply address and username; whether to set up Rudra, a Raspberry Pi or the optional `mjlab` (`pip install -e ".[terrains]"`, only needed for `xterra train terrains`).
```

| You decide | The tool or agent handles |
|---|---|
| Your GitHub noreply address and username | Cloning missing repos at the tested commits (`bootstrap.py`) |
| What to do with a repo that has local changes or is off `main` | Fast-forward pulls of clean repos on `main` |
| Whether to set up Rudra, a Pi, or the optional `mjlab` | Rebuilding `.venv` with the right Python, installing, running `xterra doctor` |

---

## 2. Put up a training job

Run it from the folder that holds your policy code. The job reads its code from `<xfarm>/experiments/<name>/`, which sits next to
`xfarm-cli`, so the agent copies your code there. That folder is not committed; the tool pushes the job itself.

```
You are helping me start a training job on the team's GPU farm. My policy code is in the current folder.
Set once: XFARM_CLI = <absolute path to my xfarm-cli checkout>. The tool is $XFARM_CLI/.venv/bin/xterra.

RULES (from AGENTS.md in xfarm-cli; read it first):
- If the shell is zsh: quote variables, use ${=VAR} to split.
- Never run `xterra ship check`, `ship push`, or anything that publishes. Never push to main. Never touch ~/.xterra.
- Always run `train run` with --plan-only first. Add --yes ONLY after I say "go" about the plan you showed me.
- Stage nothing in git yourself. Do not commit anything in xfarm. The tool pushes the job card itself.
- Keep GPU_Runner on `main`. Delete only files you made, by exact name (the tool prints them).
- Do not guess my decisions. If a value in the list below is mine and I haven't said it, ASK me. Draft text from my code, but show it to me.

STEPS
1. Run `xterra doctor`. Stop and tell me if anything fails.
2. Ask me for the decisions below that I haven't given.
3. Create the experiment: `xterra train new NAME [--from BASE]`. It makes <xfarm>/experiments/NAME/ (xfarm is the folder next to xfarm-cli) with config.yaml, policy.py and train_card.yaml.
4. Port my code from this folder into that experiment folder (policy.py, config.yaml, any entry script). Show me what you changed.
5. Fill train_card.yaml: policy_name, summary, papers, architecture, rewards, losses, plus my other choices. Draft the text from my code and show it to me.
6. Run `xterra train card NAME`. Fix every missing field it lists, until it says complete.
7. Run `xterra train run NAME --plan-only` with my bots, iterations and server choices. Show me the table (which GPU fits, the estimate, the finish time) and wait for "go".
8. On "go": `xterra train run NAME --yes` with the same flags. Report the job number it prints.
9. Tell me how to follow it: `xterra gpu_bench`, `git -C <GPU_Runner> pull && gpu-runner status`, `gpu-runner logs xterra_####`, `xterra train compare xterra_####`, `gpu-runner cancel xterra_####`.

MY DECISIONS (ask if missing):
name; start from BASE or from scratch; policy code and hyperparameters; summary; papers (links or `none`); architecture; every reward term and weight; every loss and weight; simulator and entry script; bots (auto or number); iterations; bot_distribution; target_speed_mps; checkpoints; resume or warm_start; which GPU (auto, a100, h100, rudra); and if rudra: 1 GPU or both (ask me), and if both, how: pair (give me the second experiment) or parallel (needs an entry script).
```

| You decide | Options and default |
|---|---|
| Experiment name | `a-z 0-9 - _`, at most 40 characters |
| Starting point | `--from BASE` copies another experiment's config and policy, or start empty. The card always starts empty. |
| Policy code and hyperparameters | `policy.py` and `config.yaml` |
| **Card text (required)** | `policy_name`, `summary`, `papers` (links, or `papers: none`), `architecture`, `rewards` (every term and weight), `losses` (every term and weight) |
| Simulator and entry | `simulator: mjlab` (default) uses the built-in PPO loop. `mujoco` or `isaac` need your own `entry` script. |
| Bots | `auto` (the most that fit the chosen GPU) or a positive number. Overridable with `--bots`. |
| Iterations | Default 2000. Overridable with `--iterations`. |
| Terrain split | `bot_distribution`: shares adding to 1, or counts adding to `bots`. Empty means the task's default. |
| Target speed | `target_speed_mps`, default 3.5 |
| Checkpoints | `every_iterations` (default 100), `on_saturation`, and the `saturation` window |
| Continue a run | `resume: <checkpoint in the experiment folder>`, or `warm_start` in `config.yaml` |
| Where to run | `gpu: auto, a100, h100, rudra`, or `--server` at run time |
| **On Rudra: 1 GPU or both** | `--gpus 1` (the node's other GPU stays idle) or `--gpus 2`, and with 2 the person must also say how both are used: `--gpu-mode pair --pair OTHER` (two trainings side by side) or `--gpu-mode parallel` (one training across both; needs an `entry` script). Never pick for them; ask. |
| Go or no-go | after the plan, `--yes` |

The tool decides the GPU slot, the bot count when `auto`, the time estimate and finish time, the job number, and when the job
starts. If the card is incomplete it refuses and lists every missing field.

---

## 3. Put up a testing job

Run it from the folder that holds `final.pt` and `deploy.yaml`.

```
You are helping me score a policy on the team's farm. My policy is in the current folder: final.pt and deploy.yaml.
Set once: XFARM_CLI = <absolute path to my xfarm-cli checkout>. The tool is $XFARM_CLI/.venv/bin/xterra.

RULES (from AGENTS.md in xfarm-cli; read it first):
- If the shell is zsh: quote variables.
- Never run `xterra ship check` or `ship push`, and never `test publish` unless I ask. Never push to main. Never touch ~/.xterra.
- Always run with --plan-only first. Add --yes ONLY after I say "go" about the plan you showed me.
- Keep GPU_Runner on `main`. A plan-only run leaves a job card and a bundle in GPU_Runner; delete only those, by the exact names the tool printed.
- Do not guess my decisions. If a value in the list below is mine and I haven't said it, ASK me.

STEPS
1. Check this folder has final.pt and deploy.yaml. Run `xterra doctor`. Stop and tell me if anything fails.
2. Ask me for the decisions below that I haven't given. `xterra test` lists a farm's environments when asked.
3. Run `xterra test --policy ./final.pt --deploy ./deploy.yaml --farm FARM --envs ENVS --bots BOTS --server SERVER --plan-only` (add `--split '{...}'` or `--no-screen` only if I chose them). Show me the plan: it runs a GPU screen first, then a CPU reference score (16 cores, seeds 0, 1, 2). Wait for "go".
4. On "go": the same command with --yes instead of --plan-only. Report the job numbers.
5. Tell me how to follow it: `xterra gpu_bench`, `xterra cpu_bench`, `git -C <GPU_Runner> pull && gpu-runner status`, `gpu-runner logs xterra_####`. Results land in GPU_Runner/results/<job>/out/reference/results.json.

MY DECISIONS (ask if missing):
policy and deploy files; farm (farm_base, farm_speed or farm_real); environments (all, names or numbers); bots for the GPU screen (auto or a number); screen split; server (auto, a100, h100, rudra); screen or CPU score only; go or no-go; afterwards, whether to publish to the leaderboard or film environments.
```

| You decide | Options and default |
|---|---|
| Policy files | `final.pt`, plus `deploy.yaml` (defaults to the one next to the policy) |
| Farm | `farm_base` (default, 23 scenarios), `farm_speed` (adds five 100 m courses, scored on speed), or `farm_real` (18 sim-to-real scenarios) |
| Environments | `all`, or names or numbers from the list. A name typed twice runs once. |
| Bots for the screen | `auto` (default, the most that fit) or a number. This affects the GPU screen only. |
| Screen split | `--split '{"env": share}'`, shares above 0, for the screen only |
| Server | `auto` (default), `a100`, `h100`, `rudra`. A server you name is never swapped for another. |
| Screen or not | `--no-screen` skips the GPU screen and runs only the CPU score |
| Go or no-go | after the plan, `--yes` |
| After it finishes | `test publish JOB --experiment NAME` adds it to the leaderboard (a full suite only, a local commit you push yourself). `test video CODE --farm --envs` films environments. |

The tool decides that the screen runs before the score, the CPU settings (16 cores, seeds 0, 1, 2), which slot or node, the estimate,
and the job numbers. The CPU score is the one that can go on the leaderboard.

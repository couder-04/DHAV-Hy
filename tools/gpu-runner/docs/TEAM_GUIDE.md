# Team guide: run a job on the GPU_Runner queue

You push a small job card to this repo. The queue runs it on the cluster and posts the result here. You never log in to a server, and you never need anyone's password.

## How it works

```
you push a card -> GitHub -> bridge -> dispatcher on the cluster -> SLURM job
results and MASTER.md on GitHub <- bridge <- dispatcher
```

The bridge runs on the team leader's laptop. If that laptop is off, cards and results wait. Running jobs keep going.

## Set up once

```bash
git clone https://github.com/energy-dust/GPU_Runner.git
cd GPU_Runner
python -m venv .venv && . .venv/bin/activate
pip install -e .
farm-param scrub --install-hook
git config user.name "<your alias>"
git config user.email "<your alias>@users.noreply.github.com"
```

Ask the team leader for an alias such as `worker-02`. Use the alias on every card, never your real name.

The two `git config` lines are needed. The privacy check blocks any commit that carries a college or personal email.

## Step 1: make your code fit the queue

Put your code in its own folder, `release-src/<your-folder>/`. It needs a `run.py` that starts like this:

```
python run.py --config job.json --out OUTPUT_FOLDER
```

- Read your settings from `job.json`, under the key `config`.
- Write everything to `OUTPUT_FOLDER`.
- At the end, write `metrics.json` (`{"name": number}`) and `result.json`.
- Compute nodes have no internet. List anything you need under `downloads:` in the card.

Copy `release-src/gpu-check/run.py` as your starting point. It is a complete small example, and it shows every field `result.json` needs.

## Step 2: register your code

Work from a clean checkout of `main`.

```bash
git add release-src/<your-folder>
git commit -m "Add <your-folder>"
farm-param release release-src/<your-folder> <new-release-name> --about "one line about it"
git add releases.yaml
git commit -m "Register <new-release-name>"
git push origin main
```

A release can never be overwritten. To change your code, commit it and register a new name.

## Step 3: write a card

```bash
farm-param new-normal MY-JOB-1
```

Edit `normal/MY-JOB-1.yaml`:

```yaml
id: MY-JOB-1
goal: "One plain sentence: what this run is for."
target: benchmark
config: {learning_rate: 0.001}
seeds: [0]
est_gpu_h: 0.5
gpus: 1
code_release: <new-release-name>
datasets: []
downloads: []
submitter: worker-02
```

### Choose CPU or GPU

| You want | Set |
|---|---|
| CPU job | `gpus: 0`, and optionally `cpus: 8` (1 to 48 cores) |
| One GPU | `gpus: 1` |
| Two GPUs | `gpus: 2` |

`est_gpu_h` is your time estimate in hours per job, for CPU jobs too. The time limit is about 3 times this plus 15 minutes, so do not set it too low.

Start with a CPU job or a very short run. Prove your code works first.

## Step 4: check and submit

```bash
farm-param check normal/MY-JOB-1.yaml    # repeat until it says ready
farm-param submit normal/MY-JOB-1.yaml
```

The bridge picks it up within a few minutes.

## Step 5: watch it

```bash
git pull
farm-param status
```

Or open `MASTER.md` on GitHub. Your files appear in `results/<job>/`. Read `train.log` there if something fails.

To stop a job:

```bash
farm-param cancel <job-id>
```

## Why a job waits

| Message | Meaning |
|---|---|
| `waiting for an idle node` | Each GPU job takes a whole node. It starts when one is free. |
| `CPU job limit full` | Other CPU jobs are running. Yours is next. |
| `code release ... is not on PARAM yet` | The bridge has not delivered it yet. |
| `disk: under ... GB free` | Storage is low. Tell the team leader. |

## Rules

- Never put a password, token, key, server name, account or real name in this repo.
- Keep outputs small. Never write large checkpoints unless you need them.
- Do not edit `MASTER.md`, `master.csv`, `status.json`, `registry.jsonl` or `results/`.
- Everything runs under the team leader's account, so only run code you understand.

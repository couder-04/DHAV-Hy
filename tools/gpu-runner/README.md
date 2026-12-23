# GPU_Runner

Turns train and test code into named GPU jobs (`xterra_####`) on the team's servers. It shows how much of each GPU is free, estimates time and memory before a run, picks a server, and keeps logs and results.

```
teammate (any OS)        GitHub                    bridge (one machine)         servers
gpu-runner submit  --->  jobs/my-run.yaml  ----->  checks memory and time  -->  A100, H100, PARAM Rudra
gpu-runner status  <---  BOARD.md, results/  <---  follows, collects       <--  ~/IITM15/xterra/xterra_####/
```

Teammates need only GitHub access. Passwords stay on the bridge machine.

## For teammates

One-time setup, on macOS, Windows or Linux:

```bash
git clone https://github.com/energy-dust/GPU_Runner.git
cd GPU_Runner
python -m venv .venv
.venv/bin/pip install -e .         # Windows: .venv\Scripts\pip install -e .
```

Then for each job:

```bash
gpu-runner new my-run                 # writes jobs/my-run.yaml
# put your code in release-src/my-run/, then fill in the card
gpu-runner plan jobs/my-run.yaml      # will it fit, how long on each server
gpu-runner submit jobs/my-run.yaml    # pushes it; the bridge starts it
git pull && gpu-runner status         # the board
git pull && gpu-runner gpus           # free VRAM per GPU, as last published
gpu-runner cancel xterra_1234
```

Results appear in `results/xterra_####/`: the last lines of the log, `result.json` and everything your job wrote to `$XTERRA_OUT`.

**Estimates are rough** until a run has been measured. After a run, its measured peak VRAM replaces your estimate for later runs of the same code and bot count.

### If a job will not fit

A job that cannot fit does not start. The board says why, and how many bots would fit:

```
Nothing can take this job right now (it needs 18.0 GiB per GPU).
  a100: needs 18.0 GiB + 3 margin, best free is 11.3
Change it: at most 2048 bots fit in the largest free space (11.3 GiB). Set `bots: 2048`.
```

If a job still runs out of memory, for example because someone else's job grew, it ends with state `oom` and a clear note. Save checkpoints to `$XTERRA_OUT` so a run can continue from one.

## How each server works

| Server | GPUs | How jobs start | Time limit |
|---|---|---|---|
| `a100` | 5 × A100 40 GB, shared | Directly, on the GPU that fits, after a locked re-check of free VRAM | None |
| `h100` | H100 split into 10, 20 and 40 GB MIG slices | SLURM, requesting a slice | 36 h |
| `rudra` | 2 × A100 80 GB per node | SLURM, on fully idle nodes first | 96 h |

- Other people's jobs are never touched. Only free VRAM and free slots are used.
- If a GPU fills up between the check and the launch, the job moves to the next one, or waits in the queue.
- A job only writes inside its own `xterra_####` folder.

## For the bridge owner

One machine runs the bridge (macOS or Linux, with `git`, `ssh` and `rsync`). **Never run two bridges.**

```bash
mkdir -p ~/.xterra && chmod 700 ~/.xterra
cp templates/servers.example.yaml ~/.xterra/servers.yaml      # fill it in; never commit it
printf '%s\n' '<password>' > ~/.xterra/a100.pw                # one file per password server
chmod 600 ~/.xterra/*

gpu-runner connect                    # logs in; Rudra asks for the fingerprint, then lasts 8 hours
gpu-runner install-server             # once per server, and again when dark, environments or xfarm change
gpu-runner gpus
tmux new -s bridge 'gpu-runner bridge'
```

You can also start a job right away and watch its log, with `gpu-runner run <card> --follow`. If Rudra's connection expires, run `gpu-runner connect rudra`. Until then its jobs wait, and the other servers carry on.

## Connection reliability and job safety

Rudra has about ten login nodes behind one address, and any one can refuse a login or time out. The bridge copes with that instead of marking the server offline.

- **Connections.** A key login tries up to 6 times (each try may reach another login node) and keeps a pool of 2 connections to different login nodes. A command whose connection drops moves to the next connection and runs again, up to 3 times. A lost connection is re-opened later. Set `pool:` under a server's `ssh:` to change the size.
- **No hammering.** When a whole round of logins fails, the bridge waits 30 s before logging in again, then 1, 2, 4 ... up to 15 minutes (a success resets it); status checks during the wait fail at once without touching the network, and `gpu-runner connect` still tries immediately. If the network gives no answer at all ("connect to host ... timed out") it stops after 2 tries instead of 6, because another try cannot reach another login node. An open connection keeps working throughout.
- **No duplicate or lost jobs.** Before anything is sent, the ledger records the intent (state `submitting`, with a token) and the Slurm job is tagged with it. The submit script looks for a job with that token first, so repeating it never makes a second job. After a lost connection or a bridge restart, the bridge asks Slurm: only a successful "no such job" puts the job back in the queue, and a failing `squeue` or `sacct` is never taken for "no such job". Results that failed to download are fetched on a later cycle. The ledger keeps two current copies on disk and reads the other if one is damaged.
- **Server health on the board and in `gpu_bench`.** *Healthy*: the last check worked and at least 8 of the last 10 did. *Degraded*: it answers but flakily, or the last check failed while an answer came in the last 3 minutes (the last known GPUs stay on the board, marked "last known"). *Stale*: no answer for 3 to 15 minutes. *Unreachable*: no answer for 15 minutes. One failed check never shows a server as offline, and a job is never started from the older view.
- **Check a connection:** `gpu-runner probe rudra --count 100 --churn 5` asks 100 questions and forces a fresh login every 5, then reports how many were answered, the login nodes used, and how many attempts were retried.

## What is here

| Path | What |
|---|---|
| `gpu_runner/` | The code |
| `jobs/` | Job cards |
| `BOARD.md`, `gpus.json` | What is free and running, written by the bridge |
| `results/` | Each job's results, written by the bridge |
| `templates/` | The job card and the private server settings |
| `examples/` | Small check jobs |
| `paramfarm/`, `legacy/` | The old queue, built for another project. Still running on Rudra, so kept until it is stopped |

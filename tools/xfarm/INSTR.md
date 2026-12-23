# xfarm commands

Commands only. Prefix with `uv run` (or activate the venv). `<exp>` = folder in `experiments/`, `<id>` = job id, `<run>` = `runs/<exp>/<run-id>`.

## Setup

macOS / Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --extra train --extra kaggle
uv run xfarm doctor          # toolchain + config + specs
uv run xfarm specs           # hardware + local train/eval verdicts
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv sync --extra train --extra kaggle
uv run xfarm doctor
uv run xfarm specs
```

## Doctor / specs

```bash
xfarm doctor                          # tools, config, benchmarks clone, specs rows
xfarm specs                           # OS, cores, RAM, disk, GPU/VRAM/CUDA, MPS + verdicts
xfarm specs --exp <exp> --profile full   # shows num_envs scaling for that experiment
xfarm specs --json                    # machine-readable
```

Use: before `train --local`; local training needs Linux + CUDA GPU with >= 8 GB VRAM.

## Pool (Kaggle accounts, encrypted)

```bash
xfarm pool init                       # new pool file
xfarm pool add <name> --hours 30      # add an account (prompts for username + key, hidden)
xfarm pool import <src>               # import a JSON of accounts, then delete <src>
xfarm pool list
xfarm pool check                      # can each account see the starter dataset
xfarm pool usage [--week YYYY-Www]    # GPU hours per account
xfarm pool disable <name>
xfarm pool enable <name>
xfarm pool remove <name>
xfarm pool --file <path> list         # another pool file
```

## Experiments

```bash
xfarm new <exp> [--from <other-exp>]
xfarm card <exp>                      # is train_card.yaml complete? Training refuses until it is
xfarm smoke <exp>                     # a few CPU iterations + eval on 2 scenarios
xfarm terrains <exp>                  # the terrains it trains on and the bots on each
xfarm plots runs/<exp>/<run>          # graphs and flat-curve flags from a run's metrics.jsonl
```

Each experiment needs `train_card.yaml`: policy name, papers, architecture, rewards, losses, hyperparameters,
simulator and bots, plus optionally how many bots go on each terrain. Set `entry` to train with your own script instead of xfarm's PPO loop.

## Queue / train: remote

```bash
xfarm submit <exp> --target kaggle [--profile smoke|default|full]
xfarm submit <exp> --target colab
xfarm submit <exp> --target param
xfarm submit <exp> --target kaggle --dry-run   # print the job, queue nothing
xfarm worker [--targets kaggle,colab] [--once] # claim, submit, poll, fetch, publish
xfarm promote <exp> [--run <run>] [--dry-run]  # gate vs baseline, then queue a full PARAM run
xfarm param check
xfarm param wheelhouse [--python 3.12]
xfarm run-job <job.json> --out <dir>           # what a remote kernel runs (split/eval jobs end with os._exit)
xfarm run-job <job.json> --out <dir> --no-hard-exit   # return normally instead (debugging)
```

## Queue / train: local

```bash
xfarm train <exp> --local [--profile default] [--budget-h 4]   # direct, spec-gated
xfarm train <exp> --local --force                              # skip the spec gate
xfarm train <exp> --local --no-eval
xfarm submit <exp> --target local [--force]                    # via the queue; a worker runs it
```

Use: only on Linux + CUDA. Under 16 GB VRAM `num_envs` is scaled down (warned). macOS (MPS) / Windows / no GPU: refused, use `--target kaggle`.
Output: `runs/<exp>/<run-id>/` with `job_result.json`, `policy/`, `eval/` (same as remote).

## Train and eval as separate jobs (`train.mode`)

`train.mode: split` (default): the train job trains, exports `policy/final.pt` (+ checkpoints,
`train_summary.json`, `train/health.json`, `train/metrics.jsonl`, `deploy.yaml`), syncs to disk and
leaves with `os._exit(0)`, never calling `env.close()`, so the kernel ends COMPLETE. When the worker
has fetched it, it queues a `kind: eval` job (`parent` = the train job) that carries `final.pt`
inside the job JSON (base64 tar.gz, like a render job), runs the frozen suite (seeds 0..2) on the
same Kaggle account when free (else any), and merges `eval/` + scores into `runs/<exp>/<train id>`,
so publish and the leaderboard see one run. A failed train job queues no eval.
`train.mode: combined`: train + eval in one job (as before); `env.close()` is given
`train.env_close_timeout_s` (60) and then abandoned with a warning. `eval_job.budget_h` (2.0): the
GPU hours reserved for an eval job. Jobs queued before this setting existed run combined.

```bash
xfarm eval <train-job-id>                    # queue an eval of a finished train job (its target)
xfarm eval <train-job-id> --target colab     # elsewhere; same flags as a local eval
xfarm eval <train-job-id> --local            # evaluate its fetched run folder here
xfarm eval <run>/policy/final.pt --target kaggle [--experiment <exp>]   # a local policy file
xfarm eval <train-job-id> --dry-run          # show the job, queue nothing
xfarm status <exp>                           # also lists train -> eval links
xfarm retry <id> / xfarm cancel <id>         # either kind
```

The eval prints `[xfarm][eval] i/N scenarios done: <name>` as scenarios finish (parallel workers
included). `xfarm train --local` in split mode trains in a child process and then evaluates here.

## Test / eval: remote

```bash
xfarm submit <exp> --target kaggle    # split: a train job, then its eval job (queued by the worker)
xfarm render <run> --scenarios all --target kaggle   # videos only, queued
```

## Test / eval: local (any OS)

```bash
xfarm eval <run> --local                         # frozen suite v1.2.1, workers sized to cores/RAM
xfarm eval <run> --no-video --workers 4
xfarm eval <run> --time-limit-min 60
xfarm eval <policy.pt> --out <dir> --scenarios <a,b> --seed 0 --episodes 3   # partial: not publishable
xfarm eval <run> --video                         # opt-in videos (off by default); dash scenarios only
xfarm eval <run> --video --video-all --suite v1.2.2
xfarm combined <run> [<run> ...] [--full] [--workers 2] [--csv out.csv]
xfarm orgcheck <policy> [--no-terrain]          # unscored extra sweep (--terrain is the default)
xfarm check <policy> [--json]                    # deployability checks
xfarm teleop <policy> [--headless --script <file> --video <out.mp4>]
xfarm export <run> --out <dir>                   # submission folder
```

## Ship (organiser `submission/` layout)

```bash
xfarm ship <run|job-id|exp/id>                   # -> ship/<exp>__<run_id>/submission/ + SHIP.json
xfarm ship <run> --fix-velocity                  # set deploy.yaml twist_command to the trained limits
xfarm ship <run> --dark <organiser-repo>         # + scripts/eval_hs_dhav1w.sh in a clean copy
xfarm ship <run> --dark <organiser-repo> --into-dark   # + commit on local branch submission/<run_id> (never pushed)
xfarm ship <run> --force                         # not evaluated on the current suite; overwrite
xfarm ship <run> --dark <repo> --no-check        # skip the organiser eval run
```

`submission/` = `final.pt` (byte copy of the exported `train/model_<N>.pt`), `deploy.yaml` and
`agent.yaml` (`train/params/`), `MODEL_CARD.md`. Refuses: other suite, files from different runs,
checkpoint != evaluated TorchScript, non-finite weights, joint order, dims, velocity limits,
non-elu activation, obs normalisation, custom architectures / trainers (HIM).
Training keeps the exported checkpoint + the newest (`train.keep_checkpoints`, default 1) and records
`exported_checkpoint` / `exported_iteration` in `train_summary.json`.

## Status / logs / metrics

```bash
xfarm status [--all]                  # jobs, state, worker, account, score (polls running remote jobs first)
xfarm status --no-refresh             # list the queue only, no remote polling
xfarm status <exp>
xfarm results [<exp>] [--top 15] [--suite v1.2.1]   # local runs + scores
```

Logs/metrics: `runs/<exp>/<run-id>/job_result.json`, `train_summary.json`, `eval/`.
`xfarm status` finishes a job whose Kaggle kernel already ended (ERROR/COMPLETE) when this machine
claimed it; for another worker's job it prints the remote state.

NaN guard (`train.nan_guard`, default on): envs with NaN/Inf obs, reward or done are zeroed, marked
done and reset; NaN actions become 0. `train/metrics.jsonl` gets `nan_envs` / `nan_env_frac` per
iteration. More than `train.nan_guard_max_frac` (0.05) of env-steps for `train.nan_guard_patience` (3)
iterations in a row stops training early (`stop_reason: "unstable: NaN in X% of envs"`); the last
healthy policy is exported and eval still runs. Non-finite weights are never saved or exported.
A crash before any usable policy fails the job with `train_error`. `train/health.json` flags NaN
events, episode-length collapse and fall spikes. Set per experiment with `train: {nan_guard: false}`.

## Fetch

```bash
xfarm worker --once                   # polls and downloads finished outputs
xfarm collect <id> --from <dir>       # finish a job from a downloaded / Drive folder
```

## Publish / leaderboard

```bash
xfarm publish <run>                   # needs 3 seeds (0,1,2)
xfarm publish <run> --push
xfarm publish <run> --allow-partial
xfarm leaderboard [--suite v1.2.1]
```

## Render

```bash
xfarm render --list
xfarm render <run> --scenarios stress_push,terrain_sweep_stairs [--seed 1]
xfarm render <run> --scenarios all --target kaggle|colab [--no-upload] [--dry-run]
```

## Logs

```bash
xfarm logs <id>                       # finished: the saved log; running Kaggle kernel: read live (same as --live)
xfarm logs <id> --live                # live stream until no new output for --idle-timeout s (default 15)
xfarm logs <id> --follow              # reconnect until the kernel ends, no repeated lines
xfarm logs <id> --tail 50 --out run.log   # last 50 lines of the first read; also save (UTF-8)
xfarm logs <id> --connect-timeout 10 --max-time 3600   # every read is time-limited; Ctrl-C stops (exit 130)
```

`kaggle kernels logs` is empty while a kernel runs; `xfarm logs` reads Kaggle's live log stream with the
pool account that claimed the job (Bearer for `KGAT_` tokens, else username/key; never printed). A pause
ends with `no new output for Ns (stream paused at latest line)`. Local jobs print `runs/_local/<id>/log.txt`;
Colab and PARAM jobs say where their log is. Network errors exit 1 with a one-line message.

## Cancel / retry / requeue

```bash
xfarm cancel <id>
xfarm retry <id>                      # requeue
xfarm retry <id> --force              # requeue even while the remote session may still run
```

Stale claims requeue on their own after `queue.stale_claim_min`.

<!-- BEGIN GENERATED: python -m xfarm.instr --write -->

## Reference (every command and flag, generated from the CLI)

```text
xfarm [--version] [--config CONFIG] COMMAND ...
xfarm new NAME [--from FROM_EXP] [--force]
    # scaffold experiments/<name>/
xfarm card NAME
    # check that an experiment's train_card.yaml is complete
xfarm terrains NAME
    # the terrains an experiment trains on and the bots on each
xfarm plots RUN
    # graphs and flat-curve flags from a run's metrics.jsonl
xfarm smoke NAME [--iterations ITERATIONS] [--scenarios SCENARIOS] [--device DEVICE]
    # few CPU iterations + eval on 2 scenarios
xfarm train NAME [--profile {default,smoke,full}] [--local] [--force] [--budget-h BUDGET_H] [--device DEVICE] [--no-eval]
    # train + eval on this machine (needs Linux + CUDA GPU; see xfarm specs)
xfarm eval POLICY [--out OUT] [--scenarios SCENARIOS] [--seed SEED] [--episodes EPISODES] [--workers WORKERS] [--video] [--video-all] [--no-video] [--suite SUITE] [--local] [--force] [--time-limit-min TIME_LIMIT_MIN] [--target {local,kaggle,colab}] [--experiment EXPERIMENT] [--dry-run] [--no-orgcheck]
    # evaluate a policy (file, folder, run folder) here, or queue an eval of a job
xfarm render [RUN] [--scenarios SCENARIOS] [--seed SEED] [--list] [--target {local,kaggle,colab}] [--no-upload] [--workers WORKERS] [--timeout-min TIMEOUT_MIN] [--dry-run]
    # film chosen scenarios of a finished run (videos only, scores untouched)
xfarm orgcheck POLICY [--out OUT] [--no-terrain] [--vx-max VX_MAX] [--timeout-min TIMEOUT_MIN]
    # organiser starter-kit sweep on a policy (unscored extra check)
xfarm combined TARGETS [--sprint] [--full] [--workers WORKERS] [--vx VX] [--suite SUITE] [--csv CSV] [--json JSON]
    # combined robust table: envsuite + orgcheck + sprint stress (v2)
xfarm check POLICY [--deploy DEPLOY] [--checkpoint CHECKPOINT] [--json]
    # deployability checks: one 16-output net, 50 Hz, CPU latency, action std
xfarm export SRC --out OUT [--name NAME] [--checkpoint CHECKPOINT] [--deploy DEPLOY] [--contact CONTACT] [--force]
    # submission folder: TorchScript + architecture/runner + model.card
xfarm ship RUN [--out OUT] [--dark DARK] [--into-dark] [--fix-velocity] [--force] [--no-check]
    # save a trained+evaluated run in the organiser repo's submission/ layout
xfarm teleop POLICY [--env ENV] [--headless] [--script SCRIPT] [--video VIDEO] [--seconds SECONDS] [--suite SUITE] [--deploy DEPLOY] [--history-init {standing,current,zeros,deploy}] [--vx-max VX_MAX] [--vy-max VY_MAX] [--wz-max WZ_MAX]
    # drive a policy by keyboard/gamepad in the MuJoCo viewer
xfarm run-job JOB --out OUT [--device DEVICE] [--no-isolate] [--no-hard-exit]
    # (remote entrypoint) run one job JSON
xfarm submit NAME [--target {kaggle,colab,param,local}] [--profile {default,smoke,full}] [--dry-run] [--force]
    # queue a job for kaggle|colab|param|local
xfarm status [NAME] [--no-refresh] [--all]
    # list jobs
xfarm logs JOB [--live] [--follow] [--idle-timeout IDLE_TIMEOUT] [--connect-timeout CONNECT_TIMEOUT] [--max-time MAX_TIME] [--tail TAIL] [--out OUT]
    # print a job's log; a running Kaggle kernel is read live
xfarm cancel JOB
xfarm retry JOB [--force]
xfarm collect JOB [--from SRC]
    # finish a job from a downloaded/Drive output folder
xfarm worker [--targets TARGETS] [--once]
    # claim + run queued jobs from this laptop
xfarm results [NAME] [--top TOP] [--suite SUITE]
    # local runs + leaderboard
xfarm publish RUN [--push] [--allow-partial]
    # add a run to the benchmarks clone + regenerate LEADERBOARD.md
xfarm leaderboard [--suite SUITE]
    # regenerate LEADERBOARD.md/.csv (one section per suite version) and LEADERBOARD_SPEED.md/.csv
xfarm promote NAME [--run RUN] [--dry-run] [--force]
    # gate vs baseline, then queue a full PARAM run
xfarm pool [--file FILE] {init,add,import,list,check,usage,remove,enable,disable} ...
    # encrypted Kaggle account pool
xfarm pool init [--force]
xfarm pool add [NAME] [--hours HOURS]
xfarm pool import SRC
xfarm pool list
xfarm pool check
    # can each enabled account see kaggle.starter_dataset? (Kaggle API)
xfarm pool usage [--week WEEK]
xfarm pool remove NAME
xfarm pool enable NAME
xfarm pool disable NAME
xfarm param {check,wheelhouse} ...
    # PARAM helpers
xfarm param check
xfarm param wheelhouse [--python PYTHON] [--dry-run]
    # download linux wheels for an offline login node
xfarm doctor
    # check toolchain + config + local specs
xfarm specs [--json] [--exp EXP] [--profile {default,smoke,full}]
    # hardware (OS, CPU, RAM, disk, GPU/CUDA/MPS) + local train/eval verdicts
```

<!-- END GENERATED -->

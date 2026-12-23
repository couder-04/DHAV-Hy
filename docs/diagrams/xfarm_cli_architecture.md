# xfarm-cli architecture

`xterra` is the one command. It lives in `xfarm-cli` and calls the five repos cloned beside it. Jobs are cards pushed to GitHub; the bridge on the A100 runs them under `~/IITM15/xterra/`.

## Layout

```mermaid
flowchart LR
  laptop["Laptop: xterra"]
  cli["xfarm-cli<br/>flows, setup, repos.lock"]
  env["environments<br/>farms, physics, scoring"]
  xf["xfarm<br/>experiments, train, eval"]
  gpu["GPU_Runner<br/>cards, bridge, results"]
  bench["benchmarks<br/>leaderboard"]
  dark["dark<br/>official code, submission"]
  laptop --> cli
  cli --> env
  cli --> xf
  cli --> gpu
  cli --> bench
  cli --> dark
  gpu -->|"job card on GitHub"| bridge["Bridge on A100"]
  bridge --> a100["A100"]
  bridge --> h100["H100"]
  bridge --> rudra["Rudra"]
```

`xterra doctor` checks git, GitHub, the five checkouts against `repos.lock`, and a noreply commit email. A wrong commit warns. A missing repo fails.

## Commands

```mermaid
flowchart TD
  xterra["xterra"]
  xterra --> menu["no args: menu 1–6"]
  xterra --> doctor["doctor"]
  xterra --> farm["farm → envsuite farm"]
  xterra --> test["test"]
  xterra --> train["train"]
  xterra --> sim["simulate"]
  xterra --> ship["ship"]
  xterra --> gb["gpu_bench → gpu_runner.cli"]
  xterra --> cb["cpu_bench → gpu_runner.cli"]
  test --> trun["run"]
  test --> tvid["video"]
  test --> tpub["publish"]
  train --> tnew["new / card / terrains"]
  train --> trun2["run"]
  train --> tcmp["compare"]
  ship --> board["board"]
  ship --> check["check"]
  ship --> gen["generate"]
  ship --> push["push"]
  ship --> col["collisions"]
```

Menu items are test, train, simulate, ship, gpu_bench, cpu_bench. `doctor` and `farm` are commands only.

## How a server job starts

`test run`, `train run`, `test video`, and `ship check` share this path in `modules/common.py`.

```mermaid
flowchart TD
  bundle["Copy code into GPU_Runner/release-src/<br/>refused if over 50 MB"]
  card["Write jobs/&lt;name&gt;.yaml"]
  plan["gpu-runner plan"]
  ask{"plan-only, or Start this?"}
  drop["discard card and bundle"]
  now{"--now?"}
  submit["gpu-runner submit<br/>push the card"]
  follow["gpu-runner run --follow<br/>from the bridge machine"]
  bridge["Bridge assigns xterra_####"]
  out["results/xterra_####/"]
  bundle --> card --> plan
  plan -->|cannot fit| drop
  plan --> ask
  ask -->|plan-only or no| drop
  ask -->|yes| now
  now -->|no| submit --> bridge --> out
  now -->|yes| follow --> out
```

`--plan-only` still writes the local card and bundle. Those files are not pushed. A plan that cannot fit deletes them and exits non-zero.

## Test

A fast GPU screen, then the leaderboard score on CPU. Bare `xterra test` is `test run`.

```mermaid
flowchart TD
  in["final.pt + deploy.yaml<br/>farm, envs, bots, split, server"]
  bundle["release-src/test-&lt;policy&gt;-&lt;stamp&gt;"]
  screen["jobs/…-screen<br/>envsuite screen, 1 GPU, ~0.3 h"]
  score["jobs/…-score<br/>envsuite run, 0 GPU, 16 cores<br/>RK4, seeds via the farm<br/>after: the screen card"]
  plan["plan both, then submit"]
  video["test video CODE<br/>envsuite run, 1 GPU<br/>stays on the server in out/video/"]
  pub["test publish JOB<br/>results/…/out/reference/results.json<br/>commit in benchmarks, not pushed"]
  in --> bundle --> screen --> score --> plan
  plan --> video
  plan --> pub
```

`--no-screen` writes only the CPU score card. `publish` accepts a full farm suite. A one-environment test is refused as partial.

## Train

`new`, `card`, and `terrains` call `python -m xfarm` in the `xfarm` repo. `run` stays in the CLI until the server starts `train_job.py`.

```mermaid
flowchart TD
  exp["xfarm/experiments/NAME/<br/>config.yaml, policy.py, train_card.yaml"]
  check["xfarm intake.validate_card"]
  rudra{"server is rudra?"}
  one["1 GPU<br/>other GPU of the node stays idle"]
  both{"--gpus 2"}
  pair["pair: two trainings<br/>GPU 0 this exp, GPU 1 --pair"]
  par["parallel: one training<br/>needs an entry script<br/>CUDA_VISIBLE_DEVICES=0,1"]
  bundle["release-src/train-NAME-stamp<br/>experiment + config/xfarm.yaml + train_job.py"]
  job["one job card<br/>est from measured s/iter<br/>default 2000 iterations"]
  server["On the GPU: python -m xfarm train<br/>--no-eval --force"]
  keep["out/export:<br/>final.pt, final_weights.pt,<br/>deploy.yaml, agent.yaml"]
  cmp["train compare<br/>last row of metrics.jsonl"]
  exp --> check --> rudra
  rudra -->|no| bundle
  rudra -->|yes| one --> bundle
  rudra -->|yes| both
  both --> pair --> bundle
  both --> par --> bundle
  bundle --> job --> server --> keep
  keep --> cmp
```

The built-in trainer is one GPU. `parallel` is refused unless the card has an `entry` script. A pair job logs `[a]` and `[b]` and fails if either side fails.

## Simulate

Physics stays on the laptop. The policy and the USB gamepad stay on the Pi. Each physics step waits for the Pi, so Wi-Fi delay does not change the motion. `--delay-ms` inserts delay inside the simulator.

```mermaid
flowchart TD
  pre["Need --pi or ~/.xterra/pi.yaml<br/>and history length in deploy.yaml"]
  smoke["Laptop CPU: envsuite run<br/>1 episode, no video"]
  copy["scp final.pt, deploy.yaml, pi_agent.py<br/>sha256 must match"]
  pi["Pi: torch.jit policy, port 7641<br/>pygame pad, 20 ms budget"]
  lap["Laptop: pi_client<br/>MuJoCo viewer, physics waits"]
  pass["PASS: files intact, no NaN,<br/>Pi compute holds 50 Hz, run finishes"]
  pre --> smoke
  smoke -->|fail or --smoke-only| stop["stop, nothing sent"]
  smoke -->|pass| copy --> pi
  pi <-->|"TCP, port 7641"| lap
  lap --> pass
```

One exchange, after a first message of stick limits:

| Laptop sends | Pi answers |
|---|---|
| observation, float32 | 16 actions, vx/vy/yaw, reset, compute ms |

The Pi overwrites the velocity commands in the observation with the gamepad, scaled by those limits. A zero-length message ends the run. The Pi then returns a JSON summary. A fall is reported and is not a link failure.

## Ship

Nothing is auto-picked. You name the policy.

```mermaid
flowchart TD
  board["ship / ship board<br/>benchmarks/LEADERBOARD.csv, top 10"]
  src["--job → results/JOB/out/export<br/>or --policy folder"]
  files["final.pt, final_weights.pt,<br/>deploy.yaml, agent.yaml<br/>final.pt must be TorchScript<br/>dark working tree clean"]
  check["CPU job, 8 cores, ~1 h<br/>ship_check.py"]
  darkeval["Copy of dark on the server<br/>eval_hs_dhav1w.sh TERRAIN=1<br/>plus --payload-kg 10"]
  report["out/ship_report.json<br/>pass = every run finished, no falls"]
  gen["ship generate --check JOB"]
  same{"same final.pt sha256<br/>and report.pass?"}
  flag["MuJoCo collision flag<br/>prints only, never blocks"]
  replace["replace dark/submission<br/>MODEL_CARD.md<br/>export_final.py --check"]
  commit["commit in dark"]
  push["ship push, asked again<br/>then print the Checkpoint workflow"]
  board --> src --> files --> check --> darkeval --> report --> gen
  gen --> same
  same -->|no| halt["nothing replaced"]
  same -->|yes| flag --> replace --> commit --> push
```

`ship collisions` is a local MuJoCo report of self-contact and leg-contact time. It never blocks check, generate, or push. Dark's own evaluator does not report self-collision, and the check says so in the report.

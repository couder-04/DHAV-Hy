# D09 — Ops, farm & compute infrastructure

How jobs got from a laptop to a GPU and back. Two job systems: `xfarm` (git `queue` branch → laptop worker → Kaggle
pool, Colab, PARAM or local) and `GPU_Runner` (card on GitHub → one bridge → `a100`, `h100`, `rudra`); `xfarm-cli`
is a menu over both. `GPU_Runner` carried the late-November work; xfarm's queue holds only Kaggle jobs and its PARAM
target was never configured. `a100` and `h100` are separate servers, not PARAM Rudra partitions. Secrets: names only.

## 1. What is here and which copy is current

| Path | Origin | State in workspace | Role |
|---|---|---|---|
| `xfarm/` | `energy-dust/xfarm` | v2.0.0, branch `speed-fixes`, HEAD `ca4dafc` (6 Dec), 88 commits, tags v0.1.0–v0.3.0; 4 modules modified, uncommitted | farm: queue, worker, runners, eval, publish; also the PPO trainer |
| `GPU_Runner/` | `energy-dust/GPU_Runner` | v1.0.0, 31,631 commits (438 besides bridge board updates), 6 Nov – 6 Dec | `gpu_runner` (team servers) + `paramfarm` (older queue) |
| `xfarm-cli/` | `energy-dust/xfarm-cli` | v0.1.0, 36 commits, 7–8 Nov | `xterra` menu over xfarm, GPU_Runner, benchmarks, dark |
| `benchmarks/site/` | `energy-dust/benchmarks` | 99 commits; site commits 4–7 Nov | leaderboard website: deploy and lock §10, data D05 |
| `ops_kit/` | `energy-dust/ops_kit` | 26 commits, 3–6 Dec, 677 MB (mostly `runs/`) | umbrella kit; only `README.md` and `isaac/` are D09 (§11) |
| `deep/param/`, `deep_arch/param/` | copies | 15 vs 24 scripts | SLURM scripts of the pulsar S2/S3/S4 pipeline (§8) |
| `claude-supervisor-router/` | `energy-dust/claude-supervisor-router` | 19 commits, 10–13 Nov, 97 files | AI coding-agent router (§12) |
| `PARAM_Rudra_User's_Manual-IIT-Patna copy.pdf` | C-DAC | 104 pages, `cd16166ee0d9`, dated 30 Apr 2025 | cluster manual (§9) |

Code (`.py` files / lines): `xfarm/xfarm` 60 / 13,897; `gpu_runner` 16 / 2,628; `paramfarm` 23 / 5,988; `xfarm_cli`
16 / 1,775. `xfarm-cli/repos.lock` pins: dark `cf024e5`, benchmarks `2b69e40`, environments `fa1fc67`, GPU_Runner
`05b3902`, xfarm `746ba92`.

## 2. Compute targets

| Target | Hardware | Start | Limits | Driven by | Use on record |
|---|---|---|---|---|---|
| Kaggle pool | T4 or P100 (`kaggle.accelerator`); defaults sized for 16 GB | private script kernel per job, pushed by a worker | 30 GPU h/week/account; 2 live GPU sessions/account; ~12 h session, xfarm caps 11.5 h | xfarm | 39 jobs on `origin/queue` |
| Colab | personal | worker writes `jobs/<id>/run.ipynb` to Drive; a person clicks **Run all** | own quota | xfarm | none on the queue branch |
| PARAM (xfarm) | SLURM GPU node | ssh/rsync, venv on login node, `sbatch` | 24:00:00 default | xfarm | never configured: no `config/param.yaml`, "no PARAM credentials" (conv log p. 37) |
| local | Linux + NVIDIA CUDA | `xfarm train --local`, spec-gated | refuse < 8 GB VRAM, RAM or < 5 GB disk; `num_envs` scaled linearly below 16 GB (step 256) | xfarm | — |
| `a100` | 5 × A100 40 GB, shared | direct, after a locked re-check of free VRAM; margin 3 GiB | none | GPU_Runner | 189 jobs |
| `h100` | H100 MIG slices 10 / 20 / 40 GB (speed 0.2 / 0.4 / 0.6 × A100) | SLURM slice | 36 h | GPU_Runner | 21 jobs, 7–23 Nov |
| `rudra` | 2 × A100 80 GB per node | SLURM, idle nodes first; `mem: "0"`, 22 CPUs/GPU | 96 h; 10 jobs at once | GPU_Runner | 92 jobs 7–16 Nov + 13 jobs 21–22 Nov |
| vast.ai | rented RTX 4090 / L40S / RTX 6000Ada | manual rent, ssh | per hour | `ops_kit/isaac` | none: no Isaac output in the workspace |

Kaggle pool: 14 accounts planned (`acc01`–`acc14`, conv log p. 31), 6 enabled by p. 42, 8 passing `pool check` by
p. 84–88. Ledger `origin/queue:ledger/usage.json`: 2026-W45 6 accounts, 15.44 GPU h; 2026-W47 9 accounts
(`acc01`–`acc09`), 2.37 GPU h. Kaggle's own counter is authoritative (`scheduler.py`). `pool.enc` was not decrypted.

"PARAM Rudra (a100/h100)" (conv) is wrong: PARAM's GPU partition is A100 only (§9). `cm-rudra`, `cm-a100`, `cm-h100`
are SSH ControlMaster sockets in `~/.xterra/` (`ControlPersist=8h`, p. 230); Rudra logins need password/OTP.

## 3. xfarm job flow

```
experiments/<name>/ → xfarm submit → queue branch jobs/<id>.json → xfarm worker (any laptop)
  → Kaggle kernel | Colab notebook | PARAM sbatch | local process   (all run: xfarm run-job job.json --out DIR)
  → worker fetches out/ → eval job (split mode) → runs/<exp>/<id>/eval/results.json
  → publish → ../benchmarks/runs/<exp>/<run>/ + LEADERBOARD.md/.csv (+ LEADERBOARD_SPEED.md) → site rebuild
  → xfarm promote <exp> → gate passes → full PARAM run queued
```

- **Queue** (`queue.py`): JSON on an orphan `queue` branch; every change is fetch → reset → edit → commit → push and
  only fast-forwards win (no double claims; git history is the audit log). Stale claims requeue after 45 min.
- **Job JSON**: `id` (`YYYYMMDD-HHMMSS-<exp>-<4 hex>`), `experiment, target, profile` (smoke/default/full), `mode`
  (split/combined), `commit, files, budget_h, time_limit_min, state, heartbeat, history, submitted_by, claimed_by,
  kaggle`; eval jobs add `kind: eval, parent, prefer_account, eval, auto`. Kaggle limit if unset:
  `max(10, budget_h·60 − 20 − reserve)` min, reserve 0 split / 90 combined.
- **Accounts**: most `quota − used − reserved` that fits, reserved and claimed in one commit; skip accounts with 2
  live kernels or no starter-dataset access (re-checked every 30 min).
- **Code** (`codepack.py`, `remote.code_source: archive`): envsuite and xfarm wheels from committed sources, sent as a
  private Kaggle dataset, Drive folder or PARAM dir; no GitHub token on remote hosts (first worked p. 70–71).
- **Split mode** (default): train exports `final.pt` and exits `os._exit(0)`; the eval job (2.0 h) carries it as
  base64 tar.gz and evaluates in a child process (`safe_eval.py`: EGL, then OSMesa, then no video).
- **Publish / promote**: only full-suite 3-seed runs rank; files > 50 MB refused; push ≤ 3 tries, never forced.
  Promote: suite gate + strictly higher rank (v1.2+), or ≥ best × 1.02 with no extra falls (v1/v1.1).
- **History**: 39 jobs, created 3 Nov (12), 4 Nov (2), 19 Nov (25), all Kaggle: done 9, failed 21 (3 eval), cancelled 9.

Secrets (names only): `xfarm/secrets/pool.enc` (2,031 bytes; Fernet, key = scrypt N 2^15, r 8, p 1 of the team
password in `XFARM_POOL_PASSWORD`); `pool.example.json` is fake. The chat notes the password is shorter than the
10-character prompt minimum (p. 88) and that Kaggle tokens and the pool password sat in the team doc, "to be moved
and changed" (p. 214).

## 4. xfarm commands, config and experiment schema

| Group | Commands |
|---|---|
| Setup | `doctor`, `specs`, `pool {init,add,import,list,check,usage,remove,enable,disable}`, `param {check,wheelhouse}` |
| Experiments | `new NAME [--from]`, `card`, `terrains`, `smoke` (2 CPU iterations + 2 scenarios, ~1 min), `plots` |
| Queue | `submit NAME --target {kaggle,colab,param,local} [--profile] [--dry-run]`, `worker [--targets] [--once]`, `status`, `logs ID [--live --follow]`, `cancel`, `retry`, `collect ID --from DIR`, `run-job` |
| Train / eval | `train NAME --local`, `eval`, `combined`, `orgcheck`, `render [--list --scenarios --target]` |
| Results | `results`, `publish RUN [--push --allow-partial]`, `leaderboard`, `promote NAME [--dry-run --force]` |
| Deploy | `check`, `export`, `ship [--fix-velocity --dark --into-dark]`, `teleop` |

Config: defaults < `config/xfarm.yaml` (git-ignored) < env `XFARM_<SECTION>__<KEY>`. Example sections: `github,
envsuite` (v1.2.2), `queue, worker` (kaggle+colab, poll 120 s, max 4 active, auto_publish on, auto_push off),
`paths, train` (split), `eval_job, remote, drive` (Colab `/content/drive/MyDrive/xfarm`), `kaggle, param, gate,
orgcheck, checks`. The local `config/xfarm.yaml` (worker `couder-04`) predates `orgcheck`, `checks`, `train.mode`,
`eval_job`. Experiment `config.yaml`: `name, paper, notes, task, algo, model, curriculum, terrain, domain_rand,
pd_gains` (unchanged), `requirements, obs, rewards, overrides, compute, budget, smoke, full_run, eval`, plus a
complete `train_card.yaml`. Docs lag code (code is in force): `pyproject.toml` pins envsuite v1.2.2 and Python
`>=3.12,<3.14`; the README says 3.10–3.13 and suite v1.2.1; seven modules say "xfarm 3.0", the package is 2.0.0.

## 5. Modules by use (dual-use split)

| Use | xfarm modules |
|---|---|
| Infra (D09) | `cli, config, doctor, specs, queue, worker, scheduler, pool, jobs, codepack, gitutil, osutil, artifacts, kaggle_logs, runjob, publish, results, speedboard, instr, runners/*`, `templates/{param.sbatch,bootstrap.py}` |
| Eval, dual-use (harness D04) | `evaluate, evaljob, safe_eval, orgcheck, render, combined, checks, smoke` |
| Ship / deploy (D08; `ship` → D13) | `export, ship, teleop, deploy_wrap`, `templates/{export_runner.py,export_architecture.py,model.card}` |
| Training only (D19) | `train, him_ppo, cat, nan_guard, rewards_map, gate_terms, randomisation, realism, slew, terrain_hf, terrain_set, history_init, train_metrics, trainplots, saturation, experiment, intake`, `templates/{config.yaml,policy.py,train_card.yaml}` |

`realism.py` and `randomisation.py` are imported only by `train.py` (mjlab event terms: section-7 DR, motor
voltage/kt, delays, IMU bias, rolling resistance, optional −1…+12 kg payload). `deploy_wrap.py` (governor `w_cap
38.5`, `a_max 1.6`, `w_slope 17.5`; opt-in CPG) is imported only by `slew.py` and its test: neither `export` nor
`ship` applies it. GPU_Runner: `gpu_runner/` is infra; `jobs/` cards are infra metadata (147 of 302 are `train-*`);
`release-src/` (1.5 GB job code) is D19/D20; `results/` (6.0 GB) is D05. xfarm-cli: `train.py`, `train_job.py` are
training; `pi_agent.py`, `pi_client.py`, `simulate.py` are D07.

## 6. GPU_Runner

A teammate pushes a card; one bridge (`flock` on `~/.xterra/bridge.lock`) pulls GitHub every 60 s, checks fit, starts
the job in `~/IITM15/xterra/xterra_####/` and pushes `BOARD.md`, `gpus.json`, `results/xterra_####/`. `deploy.py` runs
the bridge on the A100 in tmux with a 5-minute cron watchdog and its own ed25519 Rudra key limited by `from="<ip>"`;
passwords in `~/.xterra/*.pw` (mode 600), token in `~/.xterra/git-credentials`, a redaction list for published
files. CLI `gpu-runner`: `new, plan, submit, run, status, logs, cancel, gpus, gpu_bench, cpu_bench, probe, connect,
install-server, deploy-bridge, rudra-key, bridge`.

Cards (302): required `goal, submitter, code, command, est_hours, gpus, cpus, server` (`server` a100 178, rudra 105,
h100 11, auto 8); `bots` 239 (`XTERRA_BOTS`); memory model `vram_base_gib` + `vram_per_bot_mib` 209 or fixed
`est_vram_gib` 75; `gpu_mode` `parallel` 24 / `pair` 36 (needs `command2`, 36); `setup` 31; `after` 3. Fit
(`plan.py`): `vram_base_gib + bots · vram_per_bot_mib / 1024 ≤ free − margin`; hours = `est_hours / speed`. Measured
defaults (same on A100 40 and 80 GB): 1.04 GiB + 1.22 MiB/bot, `bots: auto` in 256–16,384 (measured to 4,096), 2,000
iterations. A 1-GPU Rudra job idles the node's other GPU (nodes declare 1 MB to Slurm; `twogpu.py`). Sbatch:
`--job-name=xterra_####`, `--signal=B:TERM@120`, `--gres=gpu:N` or MIG slice, `--nodelist`, `--exclusive` for 2 GPUs,
optional `--reservation`, `--mem`, `--comment=<submit token>` (resubmits find the job, no duplicate). Rudra ssh: ≤ 6
login tries over ~10 login nodes, pool of 2, retry ×3, back-off 30 s → 15 min; health Healthy (≥ 8 of last 10),
Degraded, Stale (3–15 min), Unreachable (> 15 min).

Usage: `gpus.json` lists `xterra_1001`–`1329` (7–30 Nov): done 198, cancelled 69, failed 52, refused 4, oom 3,
queued 3. `results/xterra_5015`–`5040` (24 folders, 21–22 Nov) is not in `gpus.json`; it holds the Stage-3
`t18-sf-b1` 2-GPU run on `rpgpu017` (5,117 s, peak 36.2 GiB, both GPUs 95.8 % busy). Rudra records name 14 hosts,
`rpgpu005`–`rpgpu030`. `BOARD.md` 6 Dec 08:49 IST: all servers Unreachable, last a100 answer 1,599 min earlier.
`examples/`: `gpu-check`, `gpu-stack`, `gpu-oom` (empty h100 MIG slice), `measure-defaults`.

`paramfarm/` and `legacy/` are "the old queue, built for another project" (a photo-geolocation scorer, R@K over map
tiles); `MASTER.md` (5 Nov): four test cards, `rpgpu014`/`rpgpu015`, reservation to 15 Nov, disk 999/1,024 GB. Its
`scrub` pre-commit hook (event, institute, account names, email) is still required by `xfarm-cli`.

## 7. xfarm-cli

`xterra` menu: `test` (GPU screen, then the CPU reference score, 16 cores, seeds 0–2, the only publishable score),
`train` (card → GPU_Runner), `simulate` (policy on the Pi at 50 Hz, USB gamepad, laptop physics), `ship` (dark-only
check on a server CPU, ~1 h; ask before push), `gpu_bench`, `cpu_bench`, `doctor`, `farm`. Farms `farm_base`,
`farm_speed`, `farm_real` (18 envs per README; 24 in the 22 Nov run, p. 247). `test` writes two cards, e.g.
`test-final-20261122-021225-screen.yaml` (a100, 1 GPU, 64 bots, 30 scenarios) and `-score.yaml` (`gpus: 0`, 16 CPUs, 1.3 h).

## 8. PARAM sbatch scripts: `deep/param` vs `deep_arch/param`

`diff -rq` confirms the nine scripts only in the 6 Dec archive: `s2_floor_diagnostic`, `s2_grip_compare`,
`s2_heldout_choice`, `s2_round4`, `s2_round4_collect`, `s2_streaming_export` (`.sbatch`), `s4_physics_profile.sh`,
`s4_smoke_steps.sh`, `s4_train.sbatch`. Six shared files are byte-identical (`fetch.sh`, `fetch_drivers.sh`,
`full.sbatch`, `smoke.sbatch`, `stage_data.sh`, `train.sbatch`); nine differ:

| File | Difference in `deep_arch` |
|---|---|
| `s2_mass_fix`, `s2_pack`, `s2_round2`, `s2_round2_reports`, `s2_round3`, `s3_on_round3.sh` | rename only: `pulsar` → `robot`, `TEAM/` → `IITM15/` |
| `s2_node`, `s2_screen` | rename, and the `CLUSTER_USER` placeholder replaced by a real cluster username (not copied) |
| `s3_tests` | rename plus logic: `S3_OUT`, `S3_FLAGS` for both stages; pilot judged on exceptions and episodes/min, not falls; `PILOT_WALL_S` |

The rename is incomplete (`s2_floor_diagnostic`, `s2_round4`, `s4_smoke_steps` keep `pulsar_*` job names). Team
conventions (not in the manual): `--mem=0` ("nodes register no memory size"), `--exclusive`, `--signal=B:TERM@900`,
`gpu` with `--gres=gpu:2`, `cpu` with 48 CPUs, up to `--time=4-00:00:00`. Clusters: own PARAM, `param_iuac` (second
PARAM login) and `garuda` (PBS; `stage_data.sh` copies S2 data to param_iuac with SHA-256 manifests). `fetch.sh`
takes `GH_TOKEN` from the shell only. `pulsar-design/pipeline/param/` is an earlier 7-script generation (all differ).

## 9. PARAM Rudra manual: key facts (PDF pages)

| Item | Manual says |
|---|---|
| Issue | "Last Updated: 30th April 2025"; support `rudrasupport@iitp.ac.in` (p. 1, 3) |
| Nodes | 172 = 4 login + 6 management + 122 CPU + 8 GPU + 32 high-memory; Xeon Gold 6240R; 838 TFLOPS (p. 7–8) |
| Node types | login, CPU, GPU: 2 × 6240R, 48 cores 2.4 GHz, 192 GB; HM 768 GB; compute nodes 800 GB local SSD (p. 8–10); login nodes capped, jobs there killed (p. 8, 18) |
| GPU node | 2 × NVIDIA A100 80 GB HBM2e, 13,824 CUDA cores per node (p. 10); no H100 or MIG in the manual |
| Storage, quota | Lustre 1.0 PiB usable, 25 GB/s (p. 10); `/home` 50 GB soft / 60 hard, `/scratch` 200 / 220 GB, 7-day grace (p. 40); scratch untouched 3 months deleted (p. 18) |
| Network, OS, access | IB HDR 100 Gbps, 10 GbE (p. 12); AlmaLinux 8.9 (p. 11); `paramrudra.iitp.ac.in` port 22 IITP / 4422 external, captcha + password, 90-day password (p. 16–18) |
| Scheduler, partitions | SLURM, backfill, multifactor priority (p. 24–26); `standard` (default, 154 CPU+HM nodes), `cpu` (122), `gpu` (8), `hm` (32) (p. 24–25) |
| QoS | ≤ 10 simultaneous jobs; 8 nodes × 4 days, 16 × 2, 32 × 1; max walltime 4 days, default 2 h; more by ticket (p. 25) |
| GPU use, software | `#SBATCH --gres=gpu:1/2` (p. 40); `salloc --nodes=1 --time=1:00:00 --partition=gpu` (p. 81); Spack; `mldl/Miniconda`, `mldl/Pytorch` (PyTorch 2.2.0, GPU 2.2.1; TF 2.15.0) (p. 41, 78–79) |

The manual says nothing on compute-node internet; "compute nodes are offline" is xfarm's premise
(`param.example.yaml`). Conflict: the manual has 8 GPU nodes (example host `gpu007`); team job records name 14 GPU
hosts `rpgpu005`–`rpgpu030`. Either the April 2025 manual is out of date or `rudra` reaches another PARAM system;
the workspace does not settle it. GPU_Runner's 96 h `rudra` limit matches the manual's 4 days.

## 10. Leaderboard site: deploy and campus-network lock

| When (2026) | Event | Source |
|---|---|---|
| 4 Nov 03:43 | password-protected site for Vercel (`site/vercel.json`, deploy workflow) | `benchmarks` `04a0978` |
| 4 Nov 03:52 | `ALLOWED_IPS` network lock | `412e7ae` |
| 4 Nov | live at `xterra-leaderboard.vercel.app`, locks tested from campus Wi-Fi; campus leaves by two public addresses, both allowed after a phone was blocked, a /24 tried later; renamed `dark-leaderboard.vercel.app` | conv log p. 140, 145–147, 157, 166 |
| 4 Nov 12:01 | blocked page (HTTP 403) reads only "Not Authorised to use this" | `5df3f04`, PR #4; p. 168, 171 |
| 4 Nov 15:24 | Vercel dropped (`vercel.json`, `deploy.yml` deleted); self-hosted | `e41245f` |
| 6–7 Nov | sync and submission buttons (server cron scripts), farm boards | `0273a2d`, `453e4cd`, `2b69e40` |

Now (`benchmarks/README.md`): `build.mjs` turns `LEADERBOARD.csv` and `runs/*/*/{results,meta}.json` into
`site/dist/data.json`. On the lab server cron runs `~/apps/xterra-update.sh` every minute: on a new `origin/main` it
pulls, runs `npm test && npm run build` (a failing test blocks the rebuild) and restarts pm2 process `xterra`
(`dev.mjs`). `middleware.js` guards every path, `data.json` included: outside `ALLOWED_IPS` → 403 (unset = refuse
all); else a cookie (expiry + HMAC-SHA256 keyed by `LEADERBOARD_PASSWORD`; HttpOnly, Secure, SameSite=Lax, 30 days)
except on `/login`, `/api/login|logout`. Values live only in `~/apps/xterra/.env`; the chat holds them, not copied.
The asked-for rename of `xterra-update.sh` (p. 196, 215) was not done. Team board, not the organiser's (D05).

## 11. `ops_kit` layout

| Folder | One line | Division |
|---|---|---|
| `README.md` | 1 Dec kit map; says no simulation was run where it was written | D09 |
| `isaac/` | Isaac Sim 5.1.0 + Isaac Lab v2.3.2 (Python 3.11, torch 2.7.0 cu128) on vast.ai, driven from the Mac | D09 |
| `hil/` | combined HIL bench, cockpit, runtime | D06 |
| `rpi4/` | headless Pi 4 MuJoCo, latency check, live service | D07 |
| `bench/`, `official_bench_package/` | 78-case MuJoCo suite; packaged official contract | D04 |
| `rewards/` | reward analysis and fixes | D20 |
| `runs/` | 3,306 files, 647 MB of outputs | D05 |
| `docs/superpowers/` | HIL plans and spec, 2–5 Dec | D12 |

`isaac/` (9 files, 942 lines): ssh entry with tunnels 8081/8080/6006, ~45 MB push, ~30 min setup (~15 GB), URDF →
USD, `run_play.sh {headless,watch,video,suite,stream}`, obs/actions/DC-motor law rebuilt from `deploy.yaml`, MuJoCo
vs PhysX table. Offers of 1 Dec: RTX 4090 $0.541/h, L40S $0.805/h, RTX 6000Ada $0.875/h; avoid A100/H100 (no RT
cores); credit $48.60 (~80 GPU-h). The vast.ai password was posted in a chat and must be changed. Written without a
GPU; no Isaac output exists.

## 12. `claude-supervisor-router`

Claude Code as a supervising router on free model tiers: LiteLLM gateway `127.0.0.1:4000`, tiers `t-code`, `t-fast`,
`t-reason`, `t-long`, 24 role-bound subagents (8 sonnet, 10 haiku, 6 opus), guard hooks, a 5-task golden harness.
"Unsupported configuration" per its README; no file mentions xTerra, DHAV, mjlab or xfarm.

## 13. Measured, assumed, missing

- **Measured**: queue history, Kaggle ledger hours, GPU_Runner job states, wall time and peak VRAM per
  `result.json`, the VRAM model to 4,096 bots. **Assumed**: speed factors (h100 0.2–0.6, Kaggle 0.2), every
  `est_hours`, the 16 GB Kaggle reference, vast.ai prices of 1 Dec. **Missing**: `config/param.yaml`, any xfarm
  PARAM or Colab run, any Isaac run, `site/vercel.json` (git history only), `kaggle.json`, the decrypted pool size.
- **Latency**: `xfarm check` only warns when batch-1 p99 on one laptop CPU thread exceeds 5 ms: a laptop proxy for
  the REAL compute part alone (Pi 4B assumed ~4× slower, 20 ms tick); no Pi I/O, MODEL or RIG part; split not
  available. `xterra simulate --delay-ms` (default 0) is a MODEL assumption; physics waits for each Pi action, so the
  laptop–Pi hop (RIG) does not reach the simulated robot. No other latency figures in D09 sources (see D06/D07).

## 14. Consequences

- What ran on Rudra, a100 and h100 is in `GPU_Runner` (`results/`, `gpus.json`); xfarm's queue is Kaggle only. Do not
  write "PARAM Rudra a100/h100": PARAM's GPU partition is A100 80 GB; `a100` (40 GB) and `h100` (MIG) differ.
- Reusing `rudra`: open an ssh master (`gpu-runner connect rudra`, 8 h); `--mem=0`; use both GPUs or accept one
  idle; `--time` ≤ 4 days; 200 GB scratch quota, 3-month purge.
- Rotate the pool password, Kaggle tokens and vast.ai password; remove the real username from
  `deep_arch/param/s2_node.sbatch`, `s2_screen.sbatch` before sharing.
- The leaderboard is self-hosted since 4 Nov 15:24; `*.vercel.app` URLs are history. `xfarm export`/`ship` do not
  apply `deploy_wrap.py`. `paramfarm` scores nothing for DHAV.

## 15. Corrections to D09 membership

| Entry | Problem | Moved to |
|---|---|---|
| `ops_kit/` (whole) | only `README.md` and `isaac/` are compute infra | `hil/` D06, `rpi4/` D07, `bench/` + `official_bench_package/` D04, `rewards/` D20, `runs/` D05, `docs/` D12 |
| `xfarm/xfarm/realism.py`, `randomisation.py`; `deploy_wrap.py` | training event terms (only `train.py` imports them); deploy wrapper used only by `slew.py` | D19; D08 (wrapper) |
| `xfarm/xfarm/evaluate.py`, `orgcheck.py` | harness logic, already in D04 (conv) | D04; `evaljob.py`, `render.py` stay as queued-job plumbing |
| `xfarm-cli/.../simulate.py`; `ship.py`, `ship_check.py`; `collisions.py` | Pi run path; submission packaging; self-collision report | D07; D13 (packaging; schema checks cross-ref D08); D04 |
| `claude-supervisor-router/` | AI coding-agent tooling, no project content | D18 |
| `GPU_Runner/paramfarm/`, conv `GPU_Runner/MASTER.md` | another project's queue (photo geolocation) | D09, labelled foreign |
| conv `cm-rudra`, `cm-a100`, `cm-h100`; "PARAM Rudra (a100/h100)" | ssh sockets, not machines; a100/h100 are separate servers | — |
| conv `config/xfarm.yaml`, `config/*.example.yaml`, `docs/TEAM.md`, `docs/ADMIN.md`, `INSTR.md`, `xfarm/cli.py`, `xfarm/runjob.py`, `secrets/pool.enc`, `pool.example.json`, `TEAM.md`; `GPU_Runner/jobs/train-t18-sf-b{1,2,3}.yaml`, `jobs/test-final-…-screen.yaml`; `site/scripts/xterra-update.sh` | exist under `xfarm/` (`TEAM.md` = `docs/TEAM.md`, p. 149–152), `GPU_Runner/jobs/`, `benchmarks/site/scripts/` | D09 |
| conv `.github/workflows/ci.yml`; `site/vercel.json` | first in `xfarm`, `xfarm-cli`, `benchmarks`, `environments`, `sim2real-bench`; second deleted 4 Nov (`git -C benchmarks show e41245f^:site/vercel.json`) | D09 (xfarm, site), D18 (other CI) |
| conv `config/param.yaml`, `yourconfig/xfarm.yaml`, `kaggle.json` | never in the workspace (PARAM never filled; teammate-local copy, p. 95–97; token files) | — |
| added: `benchmarks/site/`; `pulsar-design/pipeline/param/`; `xfarm/xfarm/{queue,worker,scheduler,pool,codepack}.py`, `runners/`, `templates/param.sbatch`; `GPU_Runner/{BOARD.md,gpus.json,jobs/}` | leaderboard deploy and lock; earlier PARAM scripts; the unlisted job-flow core | D09 (site data D05) |
| added: `GPU_Runner/results/`, `release-src/` | outputs (6.0 GB); job code (1.5 GB) | D05; D19/D20 |

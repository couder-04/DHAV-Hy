# D09 TLDR — ops, farm & compute

Source: `D09_ops_infra_writeup.md`. `a100` and `h100` are separate servers, not PARAM Rudra partitions;
everything that ran on them and on Rudra is recorded in `GPU_Runner`, while xfarm's queue holds only Kaggle jobs.

## Repos

| Path | State | Role |
|---|---|---|
| `xfarm/` | v2.0.0, `speed-fixes`, HEAD `ca4dafc` (6 Dec), 88 commits, tags v0.1.0–v0.3.0; 4 modules uncommitted | queue, worker, runners, eval, publish; also PPO trainer |
| `GPU_Runner/` | v1.0.0, 31,631 commits (438 non-board), 6 Nov – 6 Dec | `gpu_runner` + foreign `paramfarm` |
| `xfarm-cli/` | v0.1.0, 36 commits, 7–8 Nov | `xterra` menu over xfarm, GPU_Runner, benchmarks, dark |
| `benchmarks/site/` | 99 commits; site 4–7 Nov | leaderboard site (data D05) |
| `ops_kit/` | `energy-dust/ops_kit`, 26 commits, 3–6 Dec, 677 MB | only `README.md`, `isaac/` are D09 |
| `deep/param/` vs `deep_arch/param/` | 15 vs 24 scripts | pulsar S2/S3/S4 SLURM scripts |
| `claude-supervisor-router/` | 19 commits, 10–13 Nov, 97 files | AI coding-agent router |
| PARAM Rudra manual | 104 pages, `cd16166ee0d9`, 30 Apr 2025 | cluster manual |

Code (`.py` files / lines): `xfarm/xfarm` 60 / 13,897; `gpu_runner` 16 / 2,628; `paramfarm` 23 / 5,988; `xfarm_cli`
16 / 1,775. `repos.lock`: dark `cf024e5`, benchmarks `2b69e40`, environments `fa1fc67`, GPU_Runner `05b3902`, xfarm `746ba92`.

## Compute targets

| Target | Hardware | Limits | Driver | Use on record |
|---|---|---|---|---|
| Kaggle pool | T4/P100, defaults for 16 GB | 30 GPU h/week/acct; 2 sessions/acct; ~12 h, capped 11.5 h | xfarm | 39 jobs |
| Colab | personal; person clicks Run all on Drive notebook | own quota | xfarm | none |
| PARAM (xfarm) | SLURM GPU node, 24:00:00 default | — | xfarm | never configured (no `config/param.yaml`, p. 37) |
| local | Linux + CUDA | refuse < 8 GB VRAM/RAM, < 5 GB disk; `num_envs` scaled below 16 GB (step 256) | xfarm | — |
| `a100` | 5 × A100 40 GB, margin 3 GiB | none | GPU_Runner | 189 jobs |
| `h100` | MIG 10/20/40 GB (speed 0.2/0.4/0.6) | 36 h | GPU_Runner | 21 jobs, 7–23 Nov |
| `rudra` | 2 × A100 80 GB/node, `mem: "0"`, 22 CPUs/GPU | 96 h, 10 jobs | GPU_Runner | 92 (7–16 Nov) + 13 (21–22 Nov) |
| vast.ai | RTX 4090 / L40S / RTX 6000Ada | per hour | `ops_kit/isaac` | none |

| Kaggle pool | Value |
|---|---|
| Accounts | 14 planned (p. 31), 6 by p. 42, 8 passing check by p. 84–88; `pool.enc` not decrypted |
| Ledger | W45 6 accts 15.44 GPU h; W47 9 accts (`acc01`–`acc09`) 2.37 GPU h; Kaggle's counter authoritative |
| Queue history | created 3 Nov 12, 4 Nov 2, 19 Nov 25; done 9, failed 21 (3 eval), cancelled 9 |

## xfarm job flow

`submit` → `queue` branch `jobs/<id>.json` → laptop `worker` → Kaggle / Colab / PARAM / local (`run-job`) → eval job
→ `publish` to `../benchmarks` (`LEADERBOARD.md/.csv`, `_SPEED.md`) → site rebuild → `promote` → full PARAM run.

| Piece | Rule |
|---|---|
| Queue | orphan branch, fetch → reset → edit → commit → push, fast-forward wins; stale claim 45 min |
| Job id / keys | `YYYYMMDD-HHMMSS-<exp>-<4 hex>`; `experiment, target, profile, mode, commit, files, budget_h, time_limit_min, state, heartbeat, history, submitted_by, claimed_by, kaggle`; eval adds `kind, parent, prefer_account, eval, auto` |
| Kaggle limit | `max(10, budget_h·60 − 20 − reserve)` min; reserve 0 split / 90 combined |
| Account | most `quota − used − reserved`; skip 2 live kernels or no starter access (30 min recheck) |
| Code | wheels (`code_source: archive`), no GitHub token on hosts (p. 70–71) |
| Split mode | train exits `os._exit(0)`; eval job 2.0 h carries `final.pt` base64; EGL → OSMesa → no video |
| Publish / promote | full suite, 3 seeds; > 50 MB refused; ≤ 3 push tries; rank (v1.2+) or ≥ best × 1.02 (v1/v1.1) |
| Config | worker poll 120 s, max 4 active, auto_push off; envsuite v1.2.2; Python `>=3.12,<3.14` (README lags) |
| Secrets (names) | `pool.enc` 2,031 B, Fernet + scrypt N 2^15 r 8 p 1, `XFARM_POOL_PASSWORD`; short password (p. 88), tokens in team doc (p. 214) |

| Command group | Commands |
|---|---|
| Setup | `doctor, specs, pool {…}, param {check,wheelhouse}` |
| Experiments | `new, card, terrains, smoke` (~1 min), `plots` |
| Queue | `submit --target {kaggle,colab,param,local}, worker, status, logs, cancel, retry, collect, run-job` |
| Train / eval / results | `train --local, eval, combined, orgcheck, render, results, publish, leaderboard, promote` |
| Deploy | `check, export, ship, teleop` |

## Dual-use split (xfarm)

| Use | Modules |
|---|---|
| Infra D09 | `cli, config, doctor, specs, queue, worker, scheduler, pool, jobs, codepack, runjob, publish, results, runners/*`, … |
| Eval dual-use (D04) | `evaluate, evaljob, safe_eval, orgcheck, render, combined, checks, smoke` |
| Ship (D08; `ship` → D13) | `export, ship, teleop, deploy_wrap` (`w_cap 38.5, a_max 1.6, w_slope 17.5`; not applied by export/ship) |
| Training (D19) | `train, him_ppo, nan_guard, randomisation, realism, slew, gate_terms, terrain_*`, … |
| Elsewhere | GPU_Runner `release-src/` 1.5 GB D19/D20, `results/` 6.0 GB D05; xfarm-cli `simulate, pi_*` D07 |

## GPU_Runner

| Item | Value |
|---|---|
| Bridge | one (`flock`), pulls every 60 s, tmux + 5-min cron watchdog, own Rudra key `from="<ip>"` |
| Cards | 302: server a100 178 / rudra 105 / h100 11 / auto 8; bots 239; VRAM model 209 / fixed 75; parallel 24 / pair 36 |
| Fit | `base + bots · per_bot / 1024 ≤ free − margin`; defaults 1.04 GiB + 1.22 MiB/bot, bots 256–16,384 (measured 4,096), 2,000 iters |
| Sbatch | `--signal=B:TERM@120`, `--exclusive` for 2 GPUs, `--comment=<submit token>`; 1-GPU Rudra job idles the other |
| ssh | ≤ 6 login tries, pool 2, retry ×3, back-off 30 s → 15 min; Stale 3–15 min, Unreachable > 15 min |
| Jobs 1001–1329 | 7–30 Nov: done 198, cancelled 69, failed 52, refused 4, oom 3, queued 3 |
| Jobs 5015–5040 | not in `gpus.json`; `t18-sf-b1` on `rpgpu017`: 5,117 s, 36.2 GiB peak, 95.8 % both GPUs |
| Hosts / board | 14 Rudra hosts `rpgpu005`–`rpgpu030`; 6 Dec 08:49 IST all Unreachable (a100 1,599 min) |
| `paramfarm/` | another project (photo geolocation, R@K); `MASTER.md` 5 Nov: `rpgpu014/015`, disk 999/1,024 GB |
| xfarm-cli | `test` = GPU screen + CPU score (16 cores, seeds 0–2); `farm_real` 18 envs (README) vs 24 (22 Nov run) |

## PARAM sbatch scripts

| Check | Result |
|---|---|
| Extra in `deep_arch` | 9 confirmed by `diff -rq` |
| Identical | 6 (`fetch.sh, fetch_drivers.sh, full, smoke, stage_data.sh, train`) |
| Rename only | 6 (`pulsar` → `robot`, `TEAM/` → `IITM15/`; incomplete in 3 new scripts) |
| Real username | `s2_node`, `s2_screen` (not copied) |
| Logic change | `s3_tests` (`S3_OUT`, `S3_FLAGS`, pilot on exceptions/episodes, `PILOT_WALL_S`) |
| Team conventions | `--mem=0`, `--exclusive`, `TERM@900`, `gpu:2`, 48 CPUs, ≤ 4 days; clusters PARAM, `param_iuac`, `garuda` (PBS) |

## PARAM Rudra manual

| Item | Manual (pages) |
|---|---|
| Nodes | 172 = 4 login + 6 mgmt + 122 CPU + 8 GPU + 32 HM; 6240R; 838 TFLOPS (7–8) |
| Node | 48 cores 2.4 GHz, 192 GB; HM 768 GB; 800 GB SSD; GPU node 2 × A100 80 GB, 13,824 CUDA cores (8–10) |
| Storage | Lustre 1.0 PiB, 25 GB/s; `/home` 50/60 GB, `/scratch` 200/220 GB, 7-day grace; scratch purge 3 months (10, 18, 40) |
| Access, OS | port 22 IITP / 4422 external, captcha, 90-day password; AlmaLinux 8.9; IB HDR 100 Gbps (11–18) |
| SLURM | backfill, multifactor; partitions `standard` 154, `cpu` 122, `gpu` 8, `hm` 32 (24–26) |
| QoS | ≤ 10 jobs; 8 nodes × 4 d / 16 × 2 d / 32 × 1 d; max 4 days, default 2 h (25) |
| GPU, software | `--gres=gpu:1/2` (40); `salloc … --partition=gpu` (81); Spack; PyTorch 2.2.0 / 2.2.1, TF 2.15.0 (41, 78–79) |
| Not in manual | H100, MIG, compute-node internet; manual has 8 GPU nodes (`gpu007`) vs team's 14 `rpgpu` hosts: unresolved |

## Leaderboard site

| When | Event |
|---|---|
| 4 Nov 03:43 / 03:52 | Vercel site with password (`04a0978`), `ALLOWED_IPS` lock (`412e7ae`) |
| 4 Nov | `xterra-leaderboard.vercel.app` → `dark-leaderboard.vercel.app`; two campus egress addresses, /24 tried (p. 140–166) |
| 4 Nov 12:01 | 403 page "Not Authorised to use this" (`5df3f04`, PR #4) |
| 4 Nov 15:24 | Vercel dropped (`e41245f`); lab server, cron every minute, `npm test && npm run build`, pm2 `xterra` |
| Lock now | outside `ALLOWED_IPS` → 403; cookie HMAC-SHA256 (`LEADERBOARD_PASSWORD`), 30 days; values in `~/apps/xterra/.env` |

## ops_kit, router, latency

| Item | Value |
|---|---|
| `ops_kit` map | `isaac/` D09; `hil/` D06; `rpi4/` D07; `bench/`, `official_bench_package/` D04; `rewards/` D20; `runs/` (3,306 files, 647 MB) D05; `docs/` D12 |
| `isaac/` | Isaac Sim 5.1.0 + Lab v2.3.2; 9 files / 942 lines; ~30 min, ~15 GB setup; $0.541–0.875/h; credit $48.60 (~80 GPU-h); never run |
| Router | LiteLLM `127.0.0.1:4000`, 4 tiers, 24 subagents (8 sonnet, 10 haiku, 6 opus), 5 golden tasks; no project content |
| Latency | `xfarm check` batch-1 p99 > 5 ms warns: laptop proxy for REAL compute only; no Pi I/O, MODEL or RIG; split not available. `simulate --delay-ms` (0) is MODEL; RIG hop does not reach the simulated robot |

## Membership corrections

| Entry | Move |
|---|---|
| `ops_kit/` subfolders | `hil/` D06, `rpi4/` D07, `bench/` + package D04, `rewards/` D20, `runs/` D05, `docs/` D12 |
| `realism.py`, `randomisation.py`; `deploy_wrap.py` | D19; D08 |
| `evaluate.py`, `orgcheck.py` | D04 (keep `evaljob`, `render`) |
| xfarm-cli `simulate.py`; `ship*.py`; `collisions.py` | D07; D13; D04 |
| `claude-supervisor-router/` | D18 |
| `paramfarm/`, `MASTER.md` | D09, foreign |
| `cm-*`; "PARAM Rudra (a100/h100)" | ssh sockets; wrong |
| conv config/docs/jobs/`xterra-update.sh` | exist (`TEAM.md` = `docs/TEAM.md`) |
| `ci.yml` (5 repos); `site/vercel.json` | D09 xfarm, D18 others; deleted (`e41245f`) |
| `config/param.yaml`, `yourconfig/xfarm.yaml`, `kaggle.json` | not in workspace |
| added `benchmarks/site/`, `pulsar-design/pipeline/param/`, xfarm queue core, GPU_Runner board/jobs | D09 |
| added GPU_Runner `results/`; `release-src/` | D05; D19/D20 |

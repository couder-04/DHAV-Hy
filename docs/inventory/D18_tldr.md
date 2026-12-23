# D18 TLDR — project setup & manifests

Source: `D18_project_setup_writeup.md`. There is no single environment: MuJoCo is pinned at 3.10.0, 3.17.0 and 4.x,
torch at 2.7.0, 2.13.0, 2.14.1 and 2.15.0; `dhav-envsuite 1.2.2` names several trees; the committed `xfarm/uv.lock` is stale.

## Manifests that matter

| Manifest | Distribution | Python | Backend | Key pins | Lock / notes |
|---|---|---|---|---|---|
| `xfarm/pyproject.toml` | `xfarm` 2.0.0, MIT | `>=3.12,<3.14` | `setuptools>=69` | `dhav-envsuite[onnx,torch]` git tag `v1.2.2`; `pyyaml>=6.0`, `cryptography>=42`, `six>=1.17.0`; `train`: `mjlab==1.5.3`, `torch>=2.4` | 174 pkgs |
| `environments/pyproject.toml` | `dhav-envsuite` 1.2.2, MIT | `>=3.10,<3.14` | `setuptools>=69` | `mujoco==3.10.0`, `numpy>=1.26,<3`, `pillow>=10.4,<14` | 194 pkgs |
| `sim2real-bench/pyproject.toml` | `dhav-envsuite` **1.2.3** | `>=3.10,<3.14` | `setuptools>=69` | = envsuite `v1.2.2` manifest | 194 pkgs; `5ece72f` (10 Nov) → 1.2.3 `0b50094` (6 Dec, measured motors) → relock `1167c37`; "30 real-world factors" vs 44 in `a6d752f` |
| `xfarm-cli/pyproject.toml` | `xfarm-cli` 0.1.0 | `>=3.12,<3.14` | `setuptools>=61` | `pyyaml>=6`; `terrains`: `mjlab==1.5.3` | none; `repos.lock` (5 repos) |
| `GPU_Runner/pyproject.toml` | `gpu-runner` 1.0.0 | `>=3.10` | `setuptools>=61` | `pyyaml>=6` | none |
| `dark/pyproject.toml` | `xterra_loco` 0.1.0, Apache-2.0 | `>=3.11` | `setuptools>=68.0` + `wheel` | `mjlab==1.5.3`, `torch>=2.7`, `tensorboard>=2.18`; `dev`: `wandb>=0.19`, `pytest>=8.0` | `sim2real-policy/uv.lock` 152 pkgs; = organiser kit, unchanged since `b1f047f` (1 Nov) |
| `dark/requirements.txt` | organiser "known-good set", "Python 3.12.13" | — | — | `torch==2.13.0` (CUDA 12.8), `mujoco==3.10.0`, `mujoco-warp==3.10.0.3`, `warp-lang==1.15.0`, `mjlab==1.5.3`, `rsl-rl-lib==5.4.0`, `numpy==2.4.6`, `scipy==1.18.0` | organiser runs dev build `3.10.1.devNNNNNNNNN` |
| `official_bench_package/requirements.txt` | floors, team-built | — | — | `torch>=2.0`, `mujoco>=3.0`, `numpy>=1.24`, `pyyaml>=6.0` | — |
| `isaac-policy-bench/requirements-laptop.txt` | laptop checks | — | — | unpinned `numpy`, `pyyaml`, `torch`, `pytest`, `usd-core`, `pillow`; `mujoco>=3.2` | — |
| root `requirements.txt` | MuJoCo Playground (JAX/MJX/Brax), 30 Oct | 3.12, macOS arm64 (M4), CPU JAX | — | 23 pins: `playground==0.2.0`, `mujoco==3.17.0`, `mujoco-mjx==3.17.0`, `brax==0.14.2`, `jax==0.12.0.1`, `warp-lang==1.18.0`, `numpy==2.5.4`, … | **No live project**: nothing imports `mujoco_playground`/`brax`; nearest `Aux-PPO`, `dark/aux_ppo` (no playground/brax/flax) |

Root `.mujoco-venv`: 20/23 pins match (mujoco 3.10.0, numpy 2.4.6, etils 1.15.0 differ); reused 4 Nov for xfarm 0.3.0
(torch 2.15.0, envsuite `c55f6b8`); `uv pip check`: mjx 3.17.0 needs mujoco>=3.17.0.dev0. Top-level `.venv/` is empty.

## Inventory (excludes KADO_ES_UNIHELP and Menagerie)

| Type | Files | Distinct | Main copies (SHA-256 prefix) |
|---|---|---|---|
| `pyproject.toml` | 96 | 11 | 73× `xterra_loco` `68e02c1a7120` (57 `GPU_Runner/release-src`, 6 `emin_job-`, 3 `xfarm`, 1 each `dark`, organiser kit, `train_fast`, `dark-horse`, `himloco-train`, `sim2real-policy`, `thou_shall_move_laterally`); 12× envsuite `1d848eac3a9a` |
| `uv.lock` | 19 | 6 | 12× envsuite `1bf288a491e4` (696,542 B); `deep` = `deep_arch` `3fd9075b278d`; `sim2real-policy` = `thou_shall_move_laterally` `e4a176fa5734` |
| `requirements*.txt` | 44 | 16 | 12× organiser `15f4e7b2842d`; 8× Go1/SB3 `b70f1d9f0677`; 6× `official_bench_package` `0d9a303387ab`; 4× `requirements_collect.txt` |
| `constraints_collect.txt` / `requirements.lock` | 4 / 4 | 1 / 1 | `d928cc91ae12` 127 lines / `ea7709b8630f` 121 lines (speedv7…v9) |
| `*.example.yaml` / `.json` | 20 | 8 | 13× `config.example.yaml` `8d5589a2486b` |
| `package.json` / `vercel.json` / `repos.lock` | 1 / 0 / 1 | — | `benchmarks/site/package.json`; vercel.json deleted in `e41245f`; `xfarm-cli/repos.lock` |
| `*.sbatch` | 135 | 119 | 82 `GPU_Runner/results`, 18 `deep_arch/param`, 11 `deep/param`, 14 `pulsar-design`, 4 `release-src`, 6 other; 45 use an existing `.venv/bin/python`, 4 install packages |
| none | 0 | — | `setup.cfg`, `environment*.yml`, `Pipfile`, `Dockerfile`, team `Makefile`; `deep*/deep/s4/toy/setup.py` (2) are toy-PPO modules |

## Training-only manifests (D19, version comparison only)

| Manifest | Pins |
|---|---|
| `deep` (= `deep_arch`), `==3.12.*` | torch 2.13.0 (`pytorch-cu126` index), numpy 2.4.6, scipy 1.18.0, scikit-learn 1.8.0; `collect` mujoco 3.10.0; `dev` ruff 0.17.4, black 26.10.1, pyright 1.1.414; lock 61 |
| `deep*/envs/s4` (`9d8290b7fb40`), `deep_arch/vast/direct` | `>=3.12,<3.13`, `package = false`; torch 2.13.0, mjlab 1.5.3, rsl-rl-lib 5.4.0; s4 no lock; vast/direct `pytorch-cu130`, `mujoco==3.10.*`, warp-lang 1.19.0, excludes `mujoco-core` |
| `him-policies/code` (`pulsar`, `==3.12.*`), `RMA` (`rma4-training`, `>=3.11,<3.14`) | mujoco 3.10.0, mujoco-warp 3.10.0.3, warp-lang 1.15.0, mjlab 1.5.3, rsl-rl-lib 5.4.0; pulsar torch 2.13.0 cu126, `tpu` extra (`mujoco-mjx==3.10.0`), lock 153; RMA `torch>=2.7` cu128 |
| `Aux-PPO`, `dark/aux_ppo` (= `dark-horse`), `fast_aux` | jax 0.12.0.1, mujoco/mjx 3.17.0, numpy 2.5.4; Aux-PPO torch 2.15.0; fast_aux `torch>=2.4,<2.16` |
| `combined_v2` (= `stable_mk7`), `rarl-mk7` | mujoco/mjx 4.0.1 / `>=4.0.0,<5`, jax 0.12.0.1, numpy 2.5.4, torch 2.14.1 cu126 |
| speedv7…v9 | mjlab 1.5.3, mujoco 3.10.0, warp-lang 1.15.0, numpy 2.4.6, torch 2.14.1+cu126 |
| Extreme-S2-S3 / draco, stage2, Single_Network / Go1 / garuda | torch 2.14.1, numpy 2.4.6 / floors (draco `mjlab>=1.5.0`, `mujoco>=3.10.0`) / `gymnasium>=1.0.0`, SB3 `>=2.5.0`, `mujoco>=3.2.0` / torch 2.13.0 CPU, mjlab 1.5.3, warp-lang 1.15.0 |

## Versions across stacks

| Package | Organiser | uv locks (xfarm, environments, sim2real-bench, sim2real-policy) | deep, him | JAX-MJX 3.17 | MJX 4.x | Isaac | Pi (3–4 Dec) |
|---|---|---|---|---|---|---|---|
| Python | 3.12.13 | `>=3.10`/`>=3.11`/`>=3.12`; xfarm venv 3.13.15 | `==3.12.*` | 3.12 | 3.12 | 3.11 | **3.14.8** |
| torch | 2.13.0 (CUDA 12.8) | 2.15.0 (2.14.1 on Python < 3.11) | 2.13.0+cu126 | 2.15.0 (Aux-PPO) | 2.14.1 cu126 | 2.7.0 cu128 | 2.15.0+cu132 |
| mujoco | 3.10.0 (runs 3.10.1.dev) | 3.10.0 | 3.10.0 | 3.17.0 | 4.0.1 / `>=4,<5` | 3.10.0 | 4.1.0 |
| mujoco-warp / mjlab / rsl-rl-lib | 3.10.0.3 / 1.5.3 / 5.4.0 | same | same | — | — | — | — |
| warp-lang | 1.15.0 | **1.19.0** | 1.15.0 (vast/direct 1.19.0) | 1.18.0 (root) | — | — | — |
| numpy | 2.4.6 | 2.4.6 (2.2.6 on Python < 3.11) | 2.4.6 | 2.5.4 | 2.5.4 | 1.26.0 | 2.5.5 |
| onnx / onnxruntime | — | 1.23.2 / 1.31.1 (envsuite also 1.23.2; none in sim2real-policy) | onnx 1.23.2 (him only) | — | — | — | — |

| Conflict | Detail |
|---|---|
| warp-lang | 1.15.0 (organiser, RMA, him, speedv) vs 1.19.0 (every free uv resolve) |
| torch | 2.13.0+cu126 `deep` (PARAM), `him` (Kaggle T4); 2.14.1+cu126 speedv (Rudra), combined_v2, rarl-mk7 (a100); 2.15.0 farm locks + Pi; 2.7.0 Isaac. TorchScript 2.13–2.15 → 2.7.0 not verified. |
| MuJoCo | Only 3.10.0 matches the evaluator (envsuite pin = mjlab 1.5.3's release); draco uses floors |
| `mujoco-core` | s4 comment says `mjviser` installs mujoco-core 4.0.1; 0 of 6 locks contain it (`mjviser` 0.0.14/0.0.16) |
| Name collision | `environments` and `sim2real-bench` both publish `dhav-envsuite` (1.2.2, 1.2.3) |
| Isaac / gymnasium | Isaac Sim 5.1.0 + Lab `v2.3.2` only in `setup_isaac.sh`; numpy 1.26.0 = isaacsim-kernel pin. gymnasium only in Go1. |

## Extras and install commands

| Project / command | Contents / when (conv log page) |
|---|---|
| `xfarm` extras | `train` (`mjlab==1.5.3`, `torch>=2.4`, `onnx>=1.16`, `tensorboard>=2.18`), `kaggle` (`>=1.6`), `colab` (`gdown>=5.0`), `teleop` (`pygame>=2.5`), `dev` (`pytest>=8.0`, `matplotlib>=3.8`) |
| `dhav-envsuite` extras | `torch` (`>=2.4,<2.16`), `onnx` (`onnxruntime>=1.18,<1.32`), `mjlab` (`==1.5.3` + torch), `plots` (`matplotlib>=3.7`), `dev` (`pytest>=8`) |
| Other extras / scripts | `xfarm-cli` `dev`, `terrains` (`xterra train terrains`); `xterra_loco` `dev`; `deep` `collect`+`dev`; `pulsar` `tpu`. Scripts `xfarm`, `envsuite`, `xterra`, `gpu-runner`, `farm-param` |
| `uv sync --extra train --extra kaggle` | README; 3 Nov, Python 3.13.15 (p. 34) |
| `uv sync --extra train --extra dev` | xfarm 0.2.0 (p. 58–59) |
| `uv sync --extra train --extra kaggle --extra dev` | from 4 Nov, "All 207 tests pass" (p. 165); setup prompts (p. 179, 192) |
| `uv pip install -e ../environments` | dev override; `uv sync` restores the pin |
| `uv lock`; `git checkout --ours uv.lock && uv lock` | after a pin change or lock conflict (p. 59, 72, 100) |
| `uv lock --upgrade-package envsuite && uv sync` | moved `v1.2.1` tag (p. 114–119) |
| CI | environments + sim2real-bench: `uv sync --locked --extra dev`, Python 3.10–3.13. xfarm: ignores lock, Python 3.12/3.13, CPU torch, `-e . --no-deps`. `six` added for Kaggle 2.2.5 (p. 34, `a6a9457`). |

## Envsuite pins, locks and venvs

`v1.1.0` and `v1.2.1` were re-pointed (p. 118); `v1.2.1-1` `1d2963c` was a Kaggle backup (p. 156, 163); `v1.2.2` was pinned before it existed (p. 164).

| xfarm | Python | Tag | Locked commit | Lock |
|---|---|---|---|---|
| 0.1.0 `76a4a07` (+ six `a6a9457`) | `>=3.10,<3.14` | `v1.0.0` | `b134ea9` | 742,372 / 742,440 B |
| 0.2.0 `913e192` | same | `v1.1.0` | `162c39f` (sandbox) | 751,915 B |
| `1d3d7b5`; 0.2.1 `f43486d` | same | `v1.1.0` | `6518bfe` | 751,915 B |
| 0.3.0 `20dce1e` / `9e6e91d` | same | `v1.2.0` | `c55f6b8` | 751,915 B |
| 0.3.1 `05d4a40` / `251cdc2`; `a7d8fd7` | same | `v1.2.1` | `dcc234d` → `bd8a903` | 751,915 B |
| 2.0.0 `a6a60c2` / `ab0e946` | `>=3.12,<3.14` | `v1.2.2` | `6f6b09a` | 382,106 B |

| Item | State |
|---|---|
| `6f6b09a` (= tag) | xfarm example config, code pack (`git archive` of the pinned tag), `setup_envsuite.sh` |
| `fa1fc67` = `v1.2.2-5` | `xfarm-cli/repos.lock` (8 Nov); adds `farms/` (80 files) |
| `5dab05d` = `v1.2.2-15` | local clone (15 Nov); 122 files changed, `farms/` 92, version still `1.2.2` |
| `repos.lock` vs HEAD | `dark` `cf024e5` +51, `benchmarks` `2b69e40` +3, `environments` +10, `GPU_Runner` `05b3902` +30,729, `xfarm` `746ba92` +9; `xterra doctor` warns |
| Lock checks | All 6 pass `uv lock --check` (`uv 0.13.8`, offline); xfarm only with its uncommitted lock (mtime 20 Nov) |
| Committed `xfarm/uv.lock` `ab0e946` | Lacks `matplotlib` dev extra (in pyproject since `cc4c2f4`, 8 Nov); working copy revision 3 → 5. `--locked` refusal is inferred. |
| `xfarm/.venv` | 3.13.15; torch 2.15.0, mujoco 3.10.0, mjlab 1.5.3, warp-lang 1.19.0, mujoco-warp 3.10.0.3, rsl-rl-lib 5.4.0, numpy 2.4.6, envsuite 1.2.2, xfarm 2.0.0; compatible (149) |
| `xfarm-cli/.venv` | 3.12.13; torch 2.15.0, mujoco 3.10.0, numpy **2.5.4**, envsuite 1.2.2, xfarm 2.0.0, xfarm-cli 0.1.0, gpu-runner 1.0.0; compatible (42) |
| `environments/.venv` / `.mujoco-venv` | 3.13.15, envsuite **1.2.1**, compatible (19) / 3.12.13, mjx/mujoco mismatch (101) |

## Pi, Isaac and setup scripts

| Item | Facts |
|---|---|
| Pi (D07) | Pi 4 Model B Rev 1.5, Ubuntu 26.10 `7.3.0-1004-raspi` aarch64, `~/xterra-venv`: Python 3.14.8 (outside every `<3.14`), torch 2.15.0+cu132, numpy 2.5.5, mujoco 4.1.0 |
| `setup_rpi4.sh` | Unpinned `numpy pyyaml mujoco pillow imageio imageio-ffmpeg PyOpenGL`; torch `+cpu` force-reinstall (`+cu132` ~17% faster at 1 thread, SIGILL at ≥ 2). `~/.xterra_env`: `MUJOCO_GL`, `OMP/MKL_NUM_THREADS=1`, `DARK_REPO`; 2 GB swap below 6 GB RAM. Logged board not built by it. |
| Latency effect | REAL policy compute only; `latency_check.py` ×1.40 assumed (1.17 wheel × 1800/1500 MHz). MODEL and RIG untouched; numbers in D07. |
| `setup_isaac.sh` | uv Python 3.11 `~/isaac-env`; `isaacsim[all,extscache]==5.1.0`, torch 2.7.0 + torchvision 0.22.0 cu128, Isaac Lab `v2.3.2`; pins numpy 1.26.0, pillow 11.3.0, psutil 5.9.8, typing_extensions 4.12.2, websockets 12.0 twice; removes `mujoco-studio`, `-wasm`, `mujoco-core`; then `mujoco==3.10.0`; GLIBC ≥ 2.35 |
| `param.sbatch` | `HF_HUB_OFFLINE=1 PIP_NO_INDEX=1`; venv from login node |
| `deep_arch/vast/install_torch.sh` | `TORCH_CUDA` swap to cu126/cu128 (auto at capability ≥ 12); `--no-sync` after |
| speedv `setup.sh` (3) | `UV_NO_CACHE=1`, `--no-deps -r requirements.lock`, shared torch 2.14.1 `.pth` (job `xterra_1150` quota) |
| `setup_envsuite.sh` / `setup_instance.sh` / `dark/README.md` §2 | checkout `6f6b09a` / `uv sync --project envs/s4` / conda Python 3.12 recipe |

## Leaderboard site and example configs

| Item | Value |
|---|---|
| `package.json` | `benchmarks-leaderboard-site`, private, ESM, Node `>=18`, no dependencies, plain HTML/CSS/JS; `build` (`src/` → `dist/` + `data.json` from `LEADERBOARD.csv`, `runs/*/*/{results,meta}.json`) / `dev` (also production server) / `test` (`run-tests.mjs`, `58e32a2`, webcrypto flag on Node 18) |
| CI | `npm test` + `npm run build`, ubuntu/macos/windows × Node 18/20/22 |
| `vercel.json` | `04a0978` (4 Nov 03:43) → deleted `e41245f` (15:24): `framework null`, `npm run build`, `dist`, `cleanUrls`, `noindex, nofollow` / `DENY` / `no-referrer` headers (now in `dev.mjs`) |
| `deploy.yml` (`8cb8c1a`) | `npx vercel@latest deploy --prod`; secrets named `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID` |
| Env vars | `middleware.js` reads `ALLOWED_IPS`, `LEADERBOARD_PASSWORD` (values not copied); `.vercel/project.json` git-ignored |
| `xfarm/config/xfarm.example.yaml` | `envsuite.tag v1.2.2`, `code_source archive`, `env_close_timeout_s 60`, `budget_h 2.0`, `kaggle` (30 h/week, 11.5 h session, 2 kernels), `gate` (`margin_rel 0.02`), `checks` (`act_dim 16`, 50 Hz, `target_budget_ms 20`, `laptop_budget_ms 5` assumed, std 0.5, 300 iters); 8 `<FILL_ME>`; `XFARM_<SECTION>__<KEY>` |
| `param.example.yaml` / `pool.example.json` | `port 22`, `time_limit 24:00:00`, `login_node_internet true` (false: laptop-built wheelhouse), `mujoco_gl egl` / "FAKE", `accounts[]{name, username, key, weekly_gpu_hours 30, notes}`, 2 dummies |
| `config.example.yaml` (13) / `ranges.example.yaml` | video 640×360 @ 25 fps, `vx_max 5.0`, `vy_max 0.5`, `wz_max 1.0` / `cmd_delay_leg`, `battery_sag` |
| `servers.example.yaml` | a100 40GB, h100 MIG 10/20/40, rudra 80GB (10 jobs, 96 h), kaggle T4 |

## D18 membership corrections

| Entry | Problem | Moved to |
|---|---|---|
| `requirements.txt` | Orphaned Playground stack, broken venv | Stays, labelled |
| `pyproject.toml`, `uv.lock`, `package.json`, `config.example.yaml`, xfarm examples | Bare names | D18 with full paths (examples also D09) |
| `vercel.json` | Not on disk; git history `04a0978` | D18 / D09 |
| KADO_ES_UNIHELP files (7) | Unrelated FastAPI/OpenAI project | Exclude |
| Menagerie manifests (4) | Vendored | D02 |
| Training manifests, `toy/setup.py`, s4 `*.example.json` | Training-only | D19 |
| 135 `*.sbatch` | Job scripts | D09 / D05 |
| Add | `xfarm-cli`, `environments`, `sim2real-bench`, `GPU_Runner`, `dark` manifests; `official_bench_package` and `isaac-policy-bench` requirements; s4 pyproject (from D03); `setup_isaac.sh`, `setup_rpi4.sh`, `setup_envsuite.sh`, `param.sbatch`, `benchmarks` `ci.yml` | D18 |

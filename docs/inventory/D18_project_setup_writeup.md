# D18 — Project setup & dependency manifests

Every file in the workspace that says how a project is installed: `pyproject.toml`, `uv.lock`, `requirements*.txt`,
constraint and lock files, example configs, the leaderboard `package.json`, and the environment setup scripts. The
current team set is `xfarm` 2.0.0 on `dhav-envsuite` 1.2.2 (environments tag `v1.2.2`, commit `6f6b09a`), plus
`xfarm-cli`, `GPU_Runner` and the organiser-derived `xterra_loco` manifest in `dark`. Most other files are snapshot
copies or training-only stacks. Most important caveat: there is no single environment. Different stacks pin MuJoCo at
3.10.0, 3.17.0 and 4.x and torch at 2.7.0, 2.13.0, 2.14.1 and 2.15.0; the label `dhav-envsuite 1.2.2` covers several
trees; and the committed `xfarm/uv.lock` is behind its own `pyproject.toml`.

## 1. Inventory and which copy is current

Hashes are SHA-256 prefixes of the file bytes. Counts exclude the unrelated `.claude/worktrees/.../KADO_ES_UNIHELP/`
project and the vendored DeepMind Menagerie in `go1_velocity_rl/mujoco_menagerie/` (§12).

| Type | Files | Distinct | Copies |
|---|---|---|---|
| `pyproject.toml` | 96 | 11 | 73× `xterra_loco` 0.1.0 (`68e02c1a7120`: `dark`, organiser kit, 57 in `GPU_Runner/release-src`, 6 `emin_job-`, 3 in `xfarm` runs/experiments, `train_fast`, `dark-horse`, `himloco-train`, `sim2real-policy`, `thou_shall_move_laterally`); 12× `dhav-envsuite` 1.2.2 (`1d848eac3a9a`) |
| `uv.lock` | 19 | 6 | 12× envsuite 1.2.2 lock (`1bf288a491e4`, 696,542 B); `deep` = `deep_arch` (`3fd9075b278d`); `sim2real-policy` = `thou_shall_move_laterally` (`e4a176fa5734`) |
| `requirements*.txt` | 44 | 16 | 12× organiser starter set (`15f4e7b2842d`); 8× Go1/SB3 set (`b70f1d9f0677`; `go1_velocity_rl`, `submit`, `kaggle_xterra_unified_slip_ppo`); 6× `official_bench_package` (`0d9a303387ab`); 4× `requirements_collect.txt` |
| `constraints_collect.txt` | 4 | 1 | `d928cc91ae12`, 127 lines (`deep*/garuda`, `pulsar-design`, `GPU_Runner/release-src/pulsar-s2-s3`) |
| `requirements.lock` | 4 | 1 | `ea7709b8630f`, 121 lines (`GPU_Runner/release-src/train-speedv7…v9`) |
| `repos.lock` | 1 | 1 | `xfarm-cli/repos.lock` |
| `*.example.yaml` / `*.example.json` | 20 | 8 | 13× `config.example.yaml` (`8d5589a2486b`: `environments`, 11 `farm_suite/environments_latest`, `sim2real-bench`) |
| `package.json` | 1 | 1 | `benchmarks/site/package.json` |
| `vercel.json` | 0 | — | xTerra's was deleted in `benchmarks` `e41245f` (§8) |
| `*.sbatch` | 135 | 119 | job scripts; 82 are `GPU_Runner/results/*/job.sbatch` run records (§10) |

No `setup.cfg`, `environment*.yml`, `Pipfile`, `Dockerfile` or team `Makefile` exists. The two `setup.py` files
(`deep*/deep/s4/toy/setup.py`) are Python modules for a toy PPO run, not packaging scripts.

| Manifest | Distribution | Python | Build backend | Key pins | Lock |
|---|---|---|---|---|---|
| `xfarm/pyproject.toml` | `xfarm` 2.0.0, MIT | `>=3.12,<3.14` | `setuptools>=69` | `dhav-envsuite[onnx,torch]` from git tag `v1.2.2`; `pyyaml>=6.0`, `cryptography>=42`, `six>=1.17.0`; `train`: `mjlab==1.5.3`, `torch>=2.4` | `xfarm/uv.lock`, 174 pkgs |
| `environments/pyproject.toml` | `dhav-envsuite` 1.2.2, MIT | `>=3.10,<3.14` | `setuptools>=69` | `mujoco==3.10.0`, `numpy>=1.26,<3`, `pillow>=10.4,<14`; extras `torch>=2.4,<2.16`, `onnxruntime>=1.18,<1.32`, `mjlab==1.5.3` | `environments/uv.lock`, 194 pkgs |
| `sim2real-bench/pyproject.toml` | `dhav-envsuite` **1.2.3** | `>=3.10,<3.14` | `setuptools>=69` | same as the envsuite `v1.2.2` tag manifest | `sim2real-bench/uv.lock`, 194 pkgs |
| `xfarm-cli/pyproject.toml` | `xfarm-cli` 0.1.0 | `>=3.12,<3.14` | `setuptools>=61` | `pyyaml>=6`; `terrains`: `mjlab==1.5.3` | none; `repos.lock` pins 5 repos |
| `GPU_Runner/pyproject.toml` | `gpu-runner` 1.0.0 | `>=3.10` | `setuptools>=61` | `pyyaml>=6` only | none |
| `dark/pyproject.toml` | `xterra_loco` 0.1.0, Apache-2.0 | `>=3.11` | `setuptools>=68.0` + `wheel` | `mjlab==1.5.3`, `torch>=2.7`, `tensorboard>=2.18`; `dev`: `wandb>=0.19`, `pytest>=8.0` | none in `dark`; `sim2real-policy/uv.lock`, 152 pkgs |
| `dark/requirements.txt` | organiser "known-good set" | "Python 3.12.13" | — | `torch==2.13.0` (CUDA 12.8 build), `mujoco==3.10.0`, `mujoco-warp==3.10.0.3`, `warp-lang==1.15.0`, `mjlab==1.5.3`, `rsl-rl-lib==5.4.0`, `numpy==2.4.6`, `scipy==1.18.0` | — |
| `official_bench_package/requirements.txt` | floors (team-built despite the name) | — | — | `torch>=2.0`, `mujoco>=3.0`, `numpy>=1.24`, `pyyaml>=6.0` | — |
| `isaac-policy-bench/requirements-laptop.txt` | laptop checks, no Isaac | — | — | unpinned `numpy`, `pyyaml`, `torch`, `pytest`, `usd-core`, `pillow`; `mujoco>=3.2` | — |
| `requirements.txt` (root) | MuJoCo Playground stack | 3.12 | — | 23 pins: `playground==0.2.0`, `mujoco==3.17.0`, `mujoco-mjx==3.17.0`, `brax==0.14.2`, `jax==0.12.0.1`, `warp-lang==1.18.0`, `numpy==2.5.4`, … | `.mujoco-venv` (§2) |

`dark/pyproject.toml` and `dark/requirements.txt` are byte-identical to the organiser kit and unchanged since `dark`'s
initial commit `b1f047f` (1 Nov). The organiser's own MuJoCo is a dev build `3.10.1.devNNNNNNNNN`, with 3.10.0 as the
public match. `sim2real-bench` began on 10 Nov (`5ece72f`) as the envsuite `v1.2.2` manifest. It was bumped to 1.2.3
on 6 Dec (`0b50094`, measured motors) and relocked (`1167c37`); its description says "30 real-world factors", while
commit `a6d752f` says 44.

Training-only manifests (D19), cited for the version comparison in §3:

| Manifest | Distribution / Python | Pins |
|---|---|---|
| `deep/pyproject.toml` (= `deep_arch`) | `deep` 0.1.0, `==3.12.*` | `torch==2.13.0` from explicit index `pytorch-cu126`, `numpy==2.4.6`, `scipy==1.18.0`, `scikit-learn==1.8.0`; `collect`: `mujoco==3.10.0`; `dev`: `ruff==0.17.4`, `black==26.10.1`, `pyright==1.1.414`; lock 61 pkgs |
| `deep*/envs/s4/pyproject.toml` (`9d8290b7fb40`); `deep_arch/vast/direct/pyproject.toml` | `deep-s4-env` / `deep-s4-vast`, `>=3.12,<3.13`, `package = false` | torch 2.13.0, numpy 2.4.6, scipy 1.18.0, mjlab 1.5.3, rsl-rl-lib 5.4.0; `s4` "No lock file yet"; `vast/direct` adds the `pytorch-cu130` index, `mujoco==3.10.*`, `warp-lang==1.19.0`, `exclude-dependencies = ["mujoco-core"]` |
| `him-policies/code/pyproject.toml`; `RMA/pyproject.toml` + `requirements.txt` | `pulsar` 0.1.0 `==3.12.*` (no build system); `rma4-training` 0.1.0 `>=3.11,<3.14` | mujoco 3.10.0, mujoco-warp 3.10.0.3, warp-lang 1.15.0, mjlab 1.5.3, rsl-rl-lib 5.4.0; pulsar torch 2.13.0 cu126 + `tpu` extra (`jax[tpu]`, `mujoco-mjx==3.10.0`), lock 153 pkgs; RMA `torch>=2.7` (cu128) |
| `Aux-PPO`, `dark/aux_ppo` (= `dark-horse`), `fast_aux` | Python 3.12 | jax/jaxlib/jax-cuda12 0.12.0.1, `mujoco==3.17.0` (+ `mujoco-mjx`), `numpy==2.5.4`; Aux-PPO `torch==2.15.0`; fast_aux `torch>=2.4,<2.16` |
| `dark/combined_v2/scripts` (= `stable_mk7`), `GPU_Runner/release-src/train-rarl-mk7-*` | Python 3.12 | `mujoco==4.0.1` / `>=4.0.0,<5` (+ `mujoco-mjx`), `jax 0.12.0.1`, `numpy==2.5.4`, torch 2.14.1 cu126 |
| `train-speedv7…v9` `requirements.lock` + `setup.sh` | Python 3.12 | mjlab 1.5.3, mujoco 3.10.0, mujoco-warp 3.10.0.3, warp-lang 1.15.0, numpy 2.4.6; torch 2.14.1+cu126 |
| `Extreme-S2-S3`, `draco-multi-teacher`, `stage2-policy`, `dark/Single_Network`, Go1, `deep*/garuda` collect files | — | Extreme torch 2.14.1, numpy 2.4.6; draco, stage2 and Single_Network floors only (draco `mjlab>=1.5.0`, `mujoco>=3.10.0`); Go1 `gymnasium>=1.0.0`, `stable-baselines3>=2.5.0`, `mujoco>=3.2.0`; garuda torch 2.13.0 CPU, constraints mjlab 1.5.3 + warp-lang 1.15.0 |

## 2. Root `requirements.txt`: which project

It is the MuJoCo Playground (JAX/MJX/Brax) stack for `.mujoco-venv`: Python 3.12, macOS arm64 (Apple M4), CPU JAX,
written 30 Oct, before the chat log starts (3 Nov). It belongs to no project here: no Python file outside the venvs
imports `mujoco_playground` or `brax`. Its nearest relatives, `Aux-PPO` and `dark/aux_ppo`, share its jax, mujoco/mjx
and numpy pins but have no playground, brax or flax.

The venv no longer matches the file: 20 of 23 pins match, while `mujoco` (3.10.0), `numpy` (2.4.6) and `etils`
(1.15.0) differ. On 4 Nov it was reused for xfarm 0.3.0 (torch 2.15.0, `dhav-envsuite @ c55f6b8` = `v1.2.0`, editable
`xfarm`). `uv pip check` reports `mujoco-mjx 3.17.0 requires mujoco>=3.17.0.dev0, but 3.10.0 is installed`, so the
Playground stack is broken in its own venv. The top-level `.venv/` is an empty folder.

## 3. Key package versions across stacks

| Package | Organiser (`dark/requirements.txt`) | uv locks: `xfarm`, `environments`, `sim2real-bench`, `sim2real-policy` | `deep`, `him-policies` | JAX-MJX 3.17 (root, `Aux-PPO`, `aux_ppo`, `fast_aux`) | MJX 4.x (`combined_v2`, `rarl-mk7`) | Isaac (`setup_isaac.sh`) | Pi (logged 3–4 Dec) |
|---|---|---|---|---|---|---|---|
| Python | 3.12.13 | `>=3.10` / `>=3.11` / `>=3.12`; `xfarm/.venv` 3.13.15 | `==3.12.*` | 3.12 | 3.12 | 3.11 | **3.14.8** |
| torch | 2.13.0 (CUDA 12.8) | 2.15.0 (2.14.1 for Python < 3.11 in envsuite locks) | 2.13.0+cu126 | 2.15.0 (Aux-PPO) | 2.14.1 cu126 | 2.7.0 cu128 | 2.15.0+cu132 |
| mujoco | 3.10.0 (organiser runs 3.10.1.dev) | 3.10.0 | 3.10.0 | 3.17.0 | 4.0.1 / `>=4,<5` | 3.10.0 | 4.1.0 |
| mujoco-warp | 3.10.0.3 | 3.10.0.3 | 3.10.0.3 | — | — | — | — |
| mjlab | 1.5.3 | 1.5.3 | 1.5.3 | — | — | — | — |
| warp-lang | 1.15.0 | **1.19.0** | 1.15.0 (`vast/direct` 1.19.0) | 1.18.0 (root) | — | — | — |
| rsl-rl-lib | 5.4.0 | 5.4.0 | 5.4.0 | — | — | — | — |
| numpy | 2.4.6 | 2.4.6 (2.2.6 for Python < 3.11) | 2.4.6 | 2.5.4 | 2.5.4 | 1.26.0 | 2.5.5 |
| onnx / onnxruntime | — | 1.23.2 / 1.31.1 (envsuite locks also 1.23.2; no onnxruntime in `sim2real-policy`) | onnx 1.23.2 (`him-policies` only) | — | — | — | — |

`gymnasium` appears only in the Go1/SB3 stack. Isaac Sim 5.1.0 and Isaac Lab `v2.3.2` appear only in
`ops_kit/isaac/setup_isaac.sh`; no manifest pins `isaacsim` or `isaaclab`.

- **The mjlab track agrees on physics.** Every exact-pinned mjlab manifest and lock uses mjlab 1.5.3, mujoco 3.10.0,
  mujoco-warp 3.10.0.3 and rsl-rl-lib 5.4.0 (`draco-multi-teacher` uses floors only). Envsuite pins mujoco "to the
  release mjlab 1.5.3 ships with, so the reference evaluator and the mjlab adapter run the same physics engine".
- **warp-lang 1.15.0 vs 1.19.0.** The organiser set, RMA, `him-policies` and the speedv locks pin 1.15.0. Every uv lock
  that resolves mjlab freely gets 1.19.0. The organiser calls its file a known-good set, not a requirement.
- **torch.** 2.13.0+cu126 in `deep` (PARAM) and `him-policies` (Kaggle T4); 2.14.1+cu126 in speedv (Rudra),
  combined_v2 and rarl-mk7 (a100); 2.15.0 in the farm locks and on the Pi; 2.7.0 in Isaac (held by Isaac Sim 5.1).
  Whether TorchScript saved on 2.13–2.15 loads in torch 2.7.0 is not verified here. Isaac's numpy 1.26.0 is
  isaacsim-kernel's pin.
- **`mujoco-core`.** `deep/envs/s4/pyproject.toml` says mjlab's `mjviser` "installs mujoco-core 4.0.1 over MuJoCo
  3.10". None of the six locks contains `mujoco-core` (`mjviser` 0.0.14/0.0.16), so the claim is not reproduced.
- **Name collision.** `environments` and `sim2real-bench` both publish `dhav-envsuite` (1.2.2 and 1.2.3); installing
  one replaces the other.

## 4. Optional-dependency groups and install commands

| Project | Extras |
|---|---|
| `xfarm` | `train` = `mjlab==1.5.3`, `torch>=2.4`, `onnx>=1.16`, `tensorboard>=2.18`; `kaggle` = `kaggle>=1.6`; `colab` = `gdown>=5.0`; `teleop` = `pygame>=2.5` (gamepad only); `dev` = `pytest>=8.0`, `matplotlib>=3.8` |
| `dhav-envsuite` (both) | `torch` = `torch>=2.4,<2.16`; `onnx` = `onnxruntime>=1.18,<1.32`; `mjlab` = `mjlab==1.5.3` + torch; `plots` = `matplotlib>=3.7`; `dev` = `pytest>=8` |
| `xfarm-cli` | `dev` = `pytest>=8`; `terrains` = `mjlab==1.5.3` (only `xterra train terrains`) |
| `xterra_loco` / `deep` / `pulsar` | `dev` / `collect`, `dev` / `tpu` |
| Console scripts | `xfarm` → `xfarm.cli:main`, `envsuite` → `envsuite.cli:main`, `xterra` → `xfarm_cli.cli:main`, `gpu-runner`, `farm-param` |

| Command | Where / when |
|---|---|
| `uv sync --extra train --extra kaggle` | xfarm README; the first setup on 3 Nov built `xfarm/.venv` on Python 3.13.15 (conv log p. 34) |
| `uv sync --extra train --extra dev` | xfarm 0.2.0 era (conv log p. 58–59) |
| `uv sync --extra train --extra kaggle --extra dev` | from 4 Nov with xfarm 2.0.0 + envsuite v1.2.2, "All 207 tests pass" (p. 165); in the agent setup prompts (p. 179, 192) |
| `uv pip install -e ../environments` | dev override of the pin; `uv sync` restores it (xfarm README) |
| `uv lock`; `git checkout --ours uv.lock && uv lock` | relock after a pin change or a patch conflict on the lock (p. 59, 72, 100) |
| `uv lock --upgrade-package envsuite && uv sync` | used for the moved `v1.2.1` tag (p. 114–119); the distribution is `dhav-envsuite` |
| `uv sync --extra dev` (+ `torch`/`onnx`/`plots`) | environments and sim2real-bench; their CI runs `uv sync --locked --extra dev` on Python 3.10–3.13 |

`six>=1.17.0` is an xfarm base dependency because Kaggle 2.2.5 imports `six` undeclared and its CLI crashed (conv log
p. 34; commit `a6a9457`). The xfarm CI ignores the lock: on Python 3.12 and 3.13 it installs
`pyyaml cryptography pytest numpy`, CPU torch, then `-e . --no-deps`.

## 5. The envsuite pin chain

`xfarm/pyproject.toml` `[tool.uv.sources]` pins `dhav-envsuite` to a git tag of `energy-dust/environments`, and
`uv.lock` records the commit that tag pointed to at lock time.

| xfarm (commit, date) | `requires-python` | Tag | Locked commit | Lock size |
|---|---|---|---|---|
| 0.1.0 (`76a4a07`, 3 Nov; tag `v0.1.0`); + six (`a6a9457`) | `>=3.10,<3.14` | `v1.0.0` | `b134ea9` | 742,372 / 742,440 B |
| 0.2.0 (`913e192`, 3 Nov) | same | `v1.1.0` | `162c39f` (sandbox build) | 751,915 B |
| relock `1d3d7b5` (tag `v0.2.0`); 0.2.1 `f43486d` (tag `v0.2.1`) | same | `v1.1.0` | `6518bfe` (published) | 751,915 B |
| 0.3.0 (`20dce1e`, lock `9e6e91d`, 3 Nov; tag `v0.3.0`) | same | `v1.2.0` | `c55f6b8` | 751,915 B |
| 0.3.1 (`05d4a40`, lock `251cdc2`, 4 Nov); relock `a7d8fd7` | same | `v1.2.1` | `dcc234d`, then `bd8a903` | 751,915 B |
| 2.0.0 (`a6a60c2`, lock `ab0e946`, 4 Nov) | `>=3.12,<3.14` | `v1.2.2` | `6f6b09a` | 382,106 B |

Environments tags: `v1.0.0` `b134ea9`, `v1.1.0` `6518bfe`, `v1.2.0` `c55f6b8` (3 Nov); `v1.2.1` `bd8a903`, `v1.2.1-1`
`1d2963c`, `v1.2.2` `6f6b09a` (4 Nov). `v1.1.0` (built `162c39f`, published `6518bfe`) and `v1.2.1` (`dcc234d` →
`bd8a903`, "moves the tag", conv log p. 118) were re-pointed after first use. `v1.2.1-1` was a Kaggle backup tag for
parallel eval (p. 156, 163). xfarm was pinned to `v1.2.2` before that tag existed, so `uv sync` and Kaggle jobs failed
until it was pushed (p. 164). Python `>=3.12` in 2.0.0 halved the lock. The clone has no `v0.3.1` or `v2.0.0` tags.

| Other pin on environments | Points at | Same code as tag `v1.2.2`? |
|---|---|---|
| `xfarm/config/xfarm.example.yaml` `envsuite.tag` / `suite_version` | `v1.2.2` / `v1.2.2` ("must match pyproject pin") | yes |
| xfarm remote code pack (`remote.code_source: archive`) | `git archive` of the tag in the job commit's pyproject, cross-checked against its `uv.lock`, from `paths.envsuite_repo` | yes |
| `sim2real-policy/tools/setup_envsuite.sh` | clone, then `git checkout 6f6b09a…` | yes |
| `xfarm-cli/repos.lock` (8 Nov) | `fa1fc67` = `v1.2.2-5`, the `farm_real` merge | no: adds `envsuite/farms/` (80 files) |
| local `environments` clone | HEAD `5dab05d` = `v1.2.2-15` (15 Nov) | no: 122 files changed, `farms/` 92 files, version still `1.2.2` |

The farm code (`farm_base`, `farm_real`, `farm_speed`; 0 files at the tag) exists only after `v1.2.2`. A result
labelled "envsuite 1.2.2" is the tagged suite if xfarm packed it, or a later tree if it ran from the side-by-side clone
(`repos.lock` / GPU_Runner). Only the commit tells them apart. `repos.lock` pins five repos, each an ancestor of local
HEAD: `dark` `cf024e5` (+51), `benchmarks` `2b69e40` (+3), `environments` `fa1fc67` (+10), `GPU_Runner` `05b3902`
(+30,729), `xfarm` `746ba92` (+9). `xterra doctor` treats a mismatch as a warning.

## 6. Lock and installed-environment state

All six distinct locks pass `uv lock --check` (`uv 0.13.8`, `--offline`, writes nothing): `xfarm` 174 resolved,
`environments` 194, `sim2real-bench` 194, `deep` 61, `him-policies/code` 153, `sim2real-policy` 152. xfarm passes only
on an uncommitted working-tree lock (mtime 20 Nov). The committed lock (`ab0e946`) lacks `matplotlib` under the `dev`
extra, which `pyproject.toml` has declared since `cc4c2f4` (8 Nov). The working copy adds it and moves the lock
revision from 3 to 5. A fresh clone gets the stale lock. That `uv sync --locked` would refuse it is an inference: the
offline check could not fetch the private git source.

| Venv | Python | Installed (key) | `uv pip check` |
|---|---|---|---|
| `xfarm/.venv` | 3.13.15 | torch 2.15.0, mujoco 3.10.0, mjlab 1.5.3, warp-lang 1.19.0, mujoco-warp 3.10.0.3, rsl-rl-lib 5.4.0, numpy 2.4.6, envsuite 1.2.2, xfarm 2.0.0 | compatible (149 pkgs) |
| `xfarm-cli/.venv` | 3.12.13 | torch 2.15.0, mujoco 3.10.0, numpy **2.5.4**, envsuite 1.2.2, xfarm 2.0.0, xfarm-cli 0.1.0, gpu-runner 1.0.0 | compatible (42) |
| `environments/.venv` | 3.13.15 | mujoco 3.10.0, numpy 2.4.6, envsuite **1.2.1** | compatible (19) |
| `.mujoco-venv` | 3.12.13 | see §2 | **mjx/mujoco mismatch** (101) |

## 7. Pi and Isaac stacks

The Pi is not a uv project; D07 owns the runtime. As logged in `DHAV-Hy_project_knowledge.md` (3–4 Dec), it is a
Raspberry Pi 4 Model B Rev 1.5 running Ubuntu 26.10 (`7.3.0-1004-raspi`, aarch64), with venv `~/xterra-venv`: Python
3.14.8, `torch 2.15.0+cu132`, `numpy 2.5.5`, `mujoco 4.1.0`. Python 3.14.8 is outside `requires-python` `<3.14` of
xfarm, envsuite, xfarm-cli and RMA (and, per the `him-policies` comment, mjlab 1.5.3), so none installs there as declared.

`ops_kit/rpi4/setup_rpi4.sh` pins nothing: it installs the latest `numpy pyyaml mujoco pillow imageio imageio-ffmpeg
PyOpenGL`, then force-reinstalls `torch` from the PyTorch CPU index, because the default aarch64 wheel (`+cu132`) is
"~17% faster at 1 thread than stock `+cpu`" and "crashes with SIGILL at `threads >= 2`". The logged board still runs
`+cu132`, so this version of the script did not build it. The wheel affects only the REAL policy-compute part of
latency; `latency_check.py` rescales by an assumed ×1.40 (wheel penalty 1.17 × the board's 1800 MHz vs stock
1500 MHz). MODEL and RIG parts are untouched; numbers are in D07. The script writes `~/.xterra_env` (`MUJOCO_GL`,
`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `DARK_REPO`) and adds 2 GB swap below 6 GB RAM.

`ops_kit/isaac/setup_isaac.sh` (vast.ai) builds a uv Python 3.11 venv at `~/isaac-env`: `isaacsim[all,extscache]==5.1.0`
from `pypi.nvidia.com`, `torch==2.7.0 torchvision==0.22.0` (cu128) and Isaac Lab `v2.3.2` from source. It pins
`numpy==1.26.0 pillow==11.3.0 psutil==5.9.8 typing_extensions==4.12.2 websockets==12.0` twice, uninstalls
`mujoco-studio`, `mujoco-studio-wasm` and `mujoco-core` ("mujoco 4.x pulls mujoco-studio, which requires websockets>=13
and breaks isaacsim-kernel"), then installs `mujoco==3.10.0`, `pyyaml`, `imageio`, `imageio-ffmpeg`. `ISAACSIM_VER` and
`ISAACLAB_TAG` override the pair; it needs GLIBC ≥ 2.35. `isaac-policy-bench/configs/environment.yaml` is a sim config.

## 8. Leaderboard site: `package.json` and `vercel.json`

`benchmarks/site/package.json`: `benchmarks-leaderboard-site`, `private`, `"type": "module"`, `engines.node >=18`,
**no dependencies**, no framework (plain HTML/CSS/JS). `build` = `node scripts/build.mjs` (copies `src/` to `dist/`
and writes `data.json` from `LEADERBOARD.csv` and `runs/*/*/{results,meta}.json`); `dev` = `node scripts/dev.mjs`,
also the production server on the self-hosted box; `test` = `node scripts/run-tests.mjs`, which replaced
`node --test test/` in `58e32a2` (no shell globs across OSes) and adds `--experimental-global-webcrypto` on Node 18.
CI runs `npm test` and `npm run build` on ubuntu/macos/windows × Node 18/20/22.

`site/vercel.json` lived from `04a0978` (4 Nov 03:43) to `e41245f` (4 Nov 15:24): `framework: null`,
`buildCommand: npm run build`, `outputDirectory: dist`, `cleanUrls: true`, headers `X-Robots-Tag: noindex, nofollow`,
`X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`. Recover it with `git -C benchmarks show 04a0978:site/vercel.json`.
`e41245f` also deleted `.github/workflows/deploy.yml` (from `8cb8c1a`: `git archive` copy, then
`npx vercel@latest deploy --prod`; secrets `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`) and moved the headers
into `dev.mjs`. `middleware.js` keeps the Vercel Routing Middleware file convention and reads `ALLOWED_IPS` and
`LEADERBOARD_PASSWORD` from the environment; the chat log holds their values, not copied here. The git-ignored
`benchmarks/.vercel/project.json` (`projectId`, `orgId`, `projectName`) is left from the link. Timeline: D09.

## 9. Example config files: keys

No secret values are present. Placeholders are `<FILL_ME>`, `<host>` and `<account>`.

| File | Keys |
|---|---|
| `xfarm/config/xfarm.example.yaml` | `github{org, xfarm_repo, environments_repo, benchmarks_repo}`, `envsuite{git, tag v1.2.2, suite_version v1.2.2}`, `queue`, `worker`, `paths{assets_dir, starter_dir, benchmarks_clone, envsuite_repo, runs_dir}`, `train{task_id, task_module, device, mode split, env_close_timeout_s 60}`, `eval_job{budget_h 2.0}`, `remote{assets_subdir, code_source archive}`, `drive`, `kaggle{pool_file secrets/pool.enc, weekly_gpu_hours 30, max_session_hours 11.5, max_running_kernels 2, …}`, `param{config_file}`, `gate{metric score, margin_rel 0.02, require_suite_gate true, …}`, `orgcheck`, `checks{act_dim 16, policy_hz 50, target_budget_ms 20, laptop_budget_ms 5, max_action_std 0.5, latency_iters 300}`; 8 `<FILL_ME>`; env overrides `XFARM_<SECTION>__<KEY>`. The `*_budget_ms` values are thresholds, not measurements; the 5 ms laptop figure is labelled an assumption ("RPi 4B ~4x slower than one laptop core"). |
| `xfarm/config/param.example.yaml` | `host, user, port 22, ssh_key, partition, account, qos, gres, max_cores, time_limit "24:00:00", remote_workdir, module_loads, python, login_node_internet true` (false: xfarm uploads a laptop-built wheelhouse), `mujoco_gl egl` |
| `xfarm/secrets/pool.example.json` | `_comment` ("FAKE example. Real accounts go ONLY into secrets/pool.enc"), `accounts[]{name, username, key, weekly_gpu_hours 30, notes}`, 2 dummy accounts |
| `environments/config.example.yaml` (13 copies) | `robot{assets_dir, xml}`, `video{width 640, height 360, fps 25}`, `commands{vx_max 5.0, vy_max 0.5, wz_max 1.0}`, `eval{history_init}` (commented) |
| `sim2real-bench/ranges.example.yaml` | per factor `levels` (mild → severe) and `source`; 2 example factors (`cmd_delay_leg`, `battery_sag`) |
| `GPU_Runner/templates/servers.example.yaml` | `servers.{a100 (direct, A100 40GB), h100 (slurm, MIG slices 10/20/40 GB), rudra (slurm, A100 80GB, max_jobs 10, max_hours 96), kaggle (estimate, T4)}` with `kind, gpu, ssh, speed, partition, max_hours, mem, cpus_per_gpu, vram_gib, …`; a100/h100 use `password_file` under `~/.xterra/`, rudra an ssh agent |
| `deep_arch/deep/s4/configs/{b0,checkpoint_test}.example.json` | S4 training configs (D19) |

Filled files are named only: `xfarm/config/xfarm.yaml` (git-ignored, envsuite tag v1.2.2) and `xfarm/secrets/pool.enc`.

## 10. Environment setup scripts

| Script | What it sets up |
|---|---|
| `xfarm/xfarm/templates/param.sbatch` | PARAM job: `$module_loads`, `HF_HUB_OFFLINE=1 PIP_NO_INDEX=1` ("Compute nodes have no internet"), venv made on the login node |
| `deep_arch/vast/install_torch.sh` | after `uv sync`, `TORCH_CUDA` swaps torch (`TORCH_VERSION` 2.13.0) to `cu126`/`cu128`; `auto` = cu128 at compute capability ≥ 12; later `uv run` needs `--no-sync` |
| `deep*/deep/jobs/vast/setup_instance.sh` (copies differ) | `uv sync --project <repo>/envs/s4` |
| `GPU_Runner/release-src/train-speedv7b…v9/setup.sh` (3, differ) | Rudra: `UV_NO_CACHE=1`, `uv pip install --no-deps -r requirements.lock`, reuses an earlier job's torch 2.14.1+cu126 via a `.pth` file because job `xterra_1150` hit the disk quota |
| `sim2real-policy/tools/setup_envsuite.sh` | clones environments and checks out `6f6b09a` |
| `dark/README.md` §2 (same recipe in organiser kit, `dark-horse`, `himloco-train`) | only conda recipe: `conda create -n dhav -c conda-forge python=3.12`, `pip install -e .`, `pip install -r requirements.txt` |

The 135 `*.sbatch` files are 82 in `GPU_Runner/results`, 18 in `deep_arch/param`, 11 in `deep/param`, 14 in
`pulsar-design`, 4 in `GPU_Runner/release-src` and 6 elsewhere. 45 run an existing `.venv/bin/python`; only 4
(`deep/param` 1, `deep_arch/param` 2, `pulsar-design` 1) contain a `uv sync`, `uv venv` or `pip install` step.

## 11. Consequences

- **Install xfarm with `uv sync --extra train --extra kaggle --extra dev`** after committing the working-tree lock;
  the committed one misses the `matplotlib` dev extra.
- **Report envsuite by commit, not version** (`6f6b09a`, `fa1fc67` or `5dab05d`); give `sim2real-bench` its own venv.
- **Only MuJoCo 3.10.0 matches the evaluator.** The 3.17 JAX stacks, the 4.x MJX stacks and the Pi's 4.1.0 differ.
- **warp-lang differs from the organiser set** (1.19.0 vs 1.15.0); the organiser says to pin its set first when a
  behaviour difference cannot be explained.
- **The Pi stack is unpinned and outside every project's Python range.** Rebuild the board venv with the current
  `setup_rpi4.sh` (`+cpu`) before timing claims; logged `+cu132` compute is optimistic (D07).
- **Root `requirements.txt` describes no live project** and its venv is broken; do not reproduce from it.
- **`vercel.json` is history.** The site is self-hosted, and `package.json` has nothing to install.

## 12. Corrections to D18 membership

| Entry | Problem | Moved to |
|---|---|---|
| `requirements.txt` | Exists. Pre-challenge Playground/JAX pins for `.mujoco-venv`; no consumer code; venv drifted and broken | Stays in D18, labelled orphaned |
| `pyproject.toml`, `uv.lock`, `package.json` (conv) | Bare names | D18 as `xfarm/pyproject.toml`, `xfarm/uv.lock` (committed copy stale), `benchmarks/site/package.json` |
| `vercel.json` (conv) | Not on disk; deleted in `benchmarks` `e41245f`, recoverable from `04a0978`; D09 lists it as `site/vercel.json` | D18 / D09 (git history only) |
| `config/xfarm.example.yaml`, `config/param.example.yaml`, `pool.example.json` (conv) | Exist under `xfarm/config/` and `xfarm/secrets/`; also in D09 | D18 (keys), D09 (ops use) |
| `config.example.yaml` (conv) | Exists: `environments/` plus 12 byte-identical copies | D18 |
| `.claude/worktrees/hil-sim2real-rpi4-benchmarks-a8e48b/KADO_ES_UNIHELP/codebase/{pyproject.toml, uv.lock, requirements.txt, vercel.json, .python-version, .env.example, iit_mandi.env.example}` | Unrelated FastAPI/OpenAI project (`app` 0.1.0); holds the only `vercel.json` on disk | Exclude (not xTerra) |
| `go1_velocity_rl/mujoco_menagerie/{pyproject.toml, python/pyproject.toml, Makefile, test/requirements.txt}` | Vendored DeepMind Menagerie | D02 |
| `deep*/deep/s4/toy/setup.py`, `deep_arch/deep/s4/configs/*.example.json` | Training code and configs | D19 |
| Training-stack manifests (`RMA`, `him-policies`, `deep*`, `Aux-PPO`, `combined_v2`, `rarl-mk7`, speedv, `fast_aux`, `draco-multi-teacher`, `stage2-policy`, `Extreme-S2-S3`, Go1) | Training-only; cited in §1/§3 | D19 |
| 135 `*.sbatch` | Job scripts and run records | D09 / D05 |
| Add | `xfarm-cli/pyproject.toml`, `xfarm-cli/repos.lock`, `environments/pyproject.toml`, `environments/uv.lock`, `sim2real-bench/{pyproject.toml, uv.lock, config.example.yaml, ranges.example.yaml}`, `GPU_Runner/pyproject.toml`, `GPU_Runner/templates/servers.example.yaml` (also D09), `dark/pyproject.toml`, `dark/requirements.txt`, `official_bench_package/requirements.txt`, `isaac-policy-bench/requirements-laptop.txt`, `deep*/envs/s4/pyproject.toml` (from D03), `ops_kit/isaac/setup_isaac.sh`, `ops_kit/rpi4/setup_rpi4.sh` (detail D07), `sim2real-policy/tools/setup_envsuite.sh`, `xfarm/xfarm/templates/param.sbatch`, `benchmarks/.github/workflows/ci.yml` | D18 |

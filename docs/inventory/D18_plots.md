# D18 plots — project setup & manifests

Figures for `D18_project_setup_writeup.md`. Source: `figures_src/d16_d20.py`.

## 1. There is no single environment

![Version matrix](figures/d18_version_matrix.png)

Python, torch, mujoco, numpy and warp-lang across the seven stacks in the workspace. Blue matches the
organiser's pin, orange does not.

Only MuJoCo 3.10.0 matches the evaluator. The sharpest conflicts: `warp-lang` 1.15.0 (organiser)
against 1.19.0 (every free `uv` resolve), and a Pi running Python 3.14.8, which is outside every
`<3.14` pin in the project. TorchScript written by torch 2.13–2.15 has never been verified against
Isaac's 2.7.0.

## 2. Most manifests are copies

![Manifest inventory](figures/d18_manifest_inventory.png)

Files on disk against distinct files by content hash, per manifest type. 96 `pyproject.toml` files
collapse to 11 distinct ones.

73 of those 96 are the same `xterra_loco` manifest, 57 of them under `GPU_Runner/release-src`.
Nothing in the workspace uses `setup.cfg`, `environment.yml`, `Pipfile`, `Dockerfile` or a team
`Makefile`. The root `requirements.txt` pins a MuJoCo Playground stack that no live project imports.

## 3. Three of six envsuite pins point at a moved tag

![Envsuite pins](figures/d18_envsuite_pins.png)

Each xfarm version, the envsuite tag it pins and the commit that tag resolved to. `v1.1.0` and
`v1.2.1` were both re-pointed, so three pins name a tag whose meaning later changed.

`v1.2.2` was pinned before it existed; `v1.2.1-1` (`1d2963c`) was a Kaggle backup. Separately, the
committed `xfarm/uv.lock` is stale — it predates the `matplotlib` dev extra added on 8 Nov — so
`uv sync --locked` would refuse it, and the working copy is three revisions ahead.

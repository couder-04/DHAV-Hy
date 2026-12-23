# Applying the suite v1.1 update (environments v1.1.0, xfarm v0.2.0)

These were built on the box from `environments@v1.0.0` (b134ea9) and `xfarm@5536e2d`.
They are plain commits, so `git am -3` replays them on top of your newer local commits.
Untracked files (config/xfarm.yaml, secrets, ...) are not touched. Nothing here force-pushes.

Copy `patches/` (and `bundles/` if you want them) to the Mac first, e.g. to `~/xterra_v11/`.

## 1. environments -> v1.1.0 (push this FIRST: xfarm's uv.lock pins its tag)

```bash
cd ~/code_playground/<...>/xTerra/environments
git status                                   # commit or stash tracked edits first
git fetch origin && git pull --ff-only       # if you track a remote branch
git am -3 ~/xterra_v11/patches/environments/*.patch
git tag -a v1.1.0 -m "envsuite 1.1.0: suite v1.1"      # tags are not carried by patches
uv sync --extra dev && DHAV_ASSETS_DIR=<your assets dir> uv run pytest -q     # 84 passed on the box
git push origin HEAD
git push origin v1.1.0
```

## 2. xfarm -> v0.2.0

```bash
cd ~/code_playground/<...>/xTerra/xfarm
git status
git log --oneline -1 --grep "xfarm_repo config key"   # empty? apply the prereq first:
#   git am -3 ~/xterra_v11/patches/xfarm-prereq/*.patch
git am -3 ~/xterra_v11/patches/xfarm/*.patch
git tag -a v0.2.0 -m "xfarm 0.2.0 (envsuite v1.1.0, suite v1.1)"
uv sync --extra train --extra dev            # needs the environments v1.1.0 tag on GitHub (step 1)
uv run pytest -q                             # 39 passed, 1 deselected on the box
uv run xfarm doctor                          # the "eval suite" line should be OK
git push origin HEAD
git push origin v0.2.0
```

Optional: `uv sync --extra teleop` for gamepad support in `xfarm teleop`.

### If `git am -3` stops on a conflict

- Fix the files, `git add` them, then `git am --continue` (or `git am --abort` to undo everything).
- `uv.lock` conflict: take your side (`git checkout --ours uv.lock`), then run `uv lock` once
  the v1.1.0 tag is on GitHub, `git add uv.lock`, `git am --continue`.
- `config/xfarm.example.yaml` / `experiments/baseline/config.yaml` conflicts: keep both sides' keys.
  The new ones are `envsuite.tag: v1.1.0`, `envsuite.suite_version: v1.1`, `checks:`,
  `curriculum.speed_first`, `terrain.max_slope_deg`, `domain_rand.com_offset_m/mass_alpha`,
  `pd_gains: unchanged` and `obs.history_init: current`.
- Your own `config/xfarm.yaml` (untracked) may still say `tag: v1.0.0`. Change it to
  `tag: v1.1.0` and add `suite_version: v1.1` under `envsuite:`.

## Bundles (alternative to patches)

`bundles/*.bundle` contain the same commits plus the tags, but they are based on the box's
history (environments v1.0.0, xfarm v0.1.0). Use them only to inspect or cherry-pick:

```bash
git fetch ~/xterra_v11/bundles/xfarm-v0.2.0.bundle 'refs/tags/*:refs/tags/box/*'
git log box/v0.2.0 -1
```

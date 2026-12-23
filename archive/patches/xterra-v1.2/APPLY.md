# Applying suite v1.2 (environments v1.2.0, xfarm v0.3.0)

This was built on the box. Nothing here was pushed, and nothing below force-pushes.

| repo | patches | box base | published base | box result |
|---|---|---|---|---|
| environments | `patches/environments/0001-*.patch` (1 commit) | v1.1.0 = 162c39f | v1.1.0 = 6518bfe | v1.2.0 = 5d197b0 |
| xfarm | `patches/xfarm/0001-*.patch` (0.3.0 main work), `0002-*.patch` (Kaggle starter-dataset access, its own small commit) | v0.2.1 = 908138a | v0.2.1 = bbf52a2 / f43486d, plus your c5a40e8, 7fc1592, 5e4143d | v0.3.0 = 8d2c3f2 |

The patches are plain commits, so `git am -3` replays them on top of your newer commits. Tags are not carried by patches, so the steps below create them.
Untracked files (`config/xfarm.yaml`, `secrets/pool.enc`, ...) are not touched.

Copy `patches/` to the Mac first, for example to `~/xterra_v12/`.

## 1. environments -> v1.2.0 (push this FIRST: xfarm's uv.lock pins its tag)

```bash
cd ~/code_playground/<...>/xTerra/environments
git status                                    # clean tree, on main at v1.1.0 (6518bfe)
git pull --ff-only
git am -3 ~/xterra_v12/patches/environments/*.patch
git tag -a v1.2.0 -m "envsuite 1.2.0: suite v1.2"
uv sync --extra dev && DHAV_ASSETS_DIR=<your assets dir> uv run pytest -q    # 157 passed on the box
git push origin HEAD
git push origin v1.2.0
```

## 2. xfarm -> v0.3.0 (on top of your main, which includes the HIM-PPO commits)

The patches don't touch `experiments/him-ppo/` or `xfarm/him_ppo.py`.
The 0.3 work does edit `xfarm/train.py`, `xfarm/cli.py`, `xfarm/export.py`, `xfarm/evaluate.py`, `xfarm/config.py`, `xfarm/worker.py`, `xfarm/runners/kaggle.py`, `xfarm/doctor.py`, `xfarm/templates/bootstrap.py`, `pyproject.toml` and `uv.lock`.
I couldn't read c5a40e8, 7fc1592 or 5e4143d from the box, so if they also edit any of those files, `git am -3` will merge them or stop on a conflict (see below).

I tested this on a copy of the published v0.2.1 that had a different envsuite sha in uv.lock and extra HIM files.
`uv.lock` was the only conflict, and after "take ours" the tree matched the box's v0.3.0 except for uv.lock.

```bash
cd ~/code_playground/<...>/xTerra/xfarm
git status                                    # clean tree, on main (contains bbf52a2/f43486d + c5a40e8, 7fc1592, 5e4143d)
git pull --ff-only
git am -3 ~/xterra_v12/patches/xfarm/*.patch
#   expected stop on uv.lock in 0001:
#   git checkout --ours uv.lock && git add uv.lock && git am --continue
uv lock                                       # needs the v1.2.0 environments tag on GitHub (step 1)
git add uv.lock && git commit -m "uv.lock: envsuite v1.2.0"
git tag -a v0.3.0 -m "xfarm 0.3.0 (envsuite v1.2.0, suite v1.2)"
uv sync --extra train --extra dev
uv run pytest -q                              # 69 passed, 1 deselected on the box (plus your HIM tests)
uv run xfarm doctor
uv run xfarm pool check                       # every enabled Kaggle account must see kaggle.starter_dataset
git push origin HEAD
git push origin v0.3.0
```

### If `git am -3` stops on a conflict

- Fix the files, `git add` them, then `git am --continue` (or `git am --abort` to undo everything).
- `uv.lock`: take your side as above, then run `uv lock` once the v1.2.0 tag is on GitHub.
- `pyproject.toml`: keep any dependencies your HIM commits added, set `version = "0.3.0"`, and pin envsuite to `tag = "v1.2.0"`.
- `xfarm/cli.py`, `xfarm/train.py`: keep both sides. The 0.3 changes are additive: new subcommands and flags, the metrics hooks, and `final.pt`.
- Your own `config/xfarm.yaml` (untracked) should say `envsuite.tag: v1.2.0`, `suite_version: v1.2`.

## 3. Share the starter dataset with every pool account

For each enabled pool account, go to kaggle.com/datasets/<owner>/<slug>, then Settings, then Sharing, and add the account's Kaggle username as Viewer.
`xfarm pool check` lists any account that still fails. Workers skip those accounts and log `[worker] kaggle: skipping <acct>: cannot see starter dataset ...`, so the bootstrap no longer crashes at `starter.iterdir()`.

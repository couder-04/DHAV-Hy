# Admin guide

One person (or two) owns these. Everything here is one-time unless noted.

## 1. Repos

| Repo | Purpose |
|---|---|
| `energy-dust/xfarm` | this code + `queue` branch (created automatically by the first `xfarm submit`) |
| `energy-dust/environments` | envsuite; tags `v1.0.0`, `v1.1.0`, `v1.2.0` and `v1.2.1` must exist (pinned in `pyproject.toml` / `uv.lock`) |
| `energy-dust/benchmarks` | published `runs/` + `LEADERBOARD.md`; workers need write access to push |

Branch protection: protect `main`. Leave `queue` unprotected (workers push to it constantly).

## 2. Kaggle pool

```bash
export XFARM_POOL_PASSWORD='long random passphrase'   # share via a password manager, never chat
xfarm pool init                      # creates secrets/pool.enc
xfarm pool add acct01                # prompts (hidden) for username + API key / KGAT_ token
xfarm pool import accounts.json      # bulk: same shape as secrets/pool.example.json, then delete the file
xfarm pool list && xfarm pool usage && xfarm pool check   # check: every account sees the starter dataset
git add secrets/pool.enc && git commit -m "pool: update" && git push
```

- One Kaggle account per contributor, phone-verified (GPU + internet need it). Quota: 30 GPU h/week each, reset weekly.
- The ledger is an estimate (wall time + 0.1 h). Kaggle's own counter wins: `xfarm pool disable acctNN` when one runs dry.
- Kaggle allows 2 running GPU sessions per account. Workers check this with the API and skip full accounts (`kaggle.max_running_kernels`). Don't keep interactive GPU notebooks open on pool accounts: the API can't see them.
- Code datasets `xfarm-code-*` (private, a few hundred KB each) pile up on pool accounts, one per commit pair. Delete old ones on kaggle.com whenever you like; they are recreated on demand.
- Rotate the password: decrypt with old, `pool init --force` with new, re-add (or re-import), push.

## 3. Starter kit + assets (never in git)

| Target | Put the starter kit (task module + robot assets) at |
|---|---|
| Kaggle | a **private dataset** shared with every pool account (Viewer); set `kaggle.starter_dataset: owner/slug`. Check with `xfarm pool check`: an account that cannot see it is skipped by workers, and a kernel without it stops at bootstrap with `starter dataset <slug> not mounted; share it with Kaggle user <username> as Viewer` |
| Colab | `starter.zip` in the shared Drive folder (`drive.colab_root`) |
| PARAM | uploaded by xfarm from `paths.starter_dir` on first submit |

Set `remote.assets_subdir` to the assets path *inside* the kit, and share `train.task_id` / `train.task_module` with the team (they live only in local configs).

Private repos need **no** token on Kaggle/Colab/PARAM. The worker ships envsuite + xfarm as wheels with each job (`remote.code_source: archive`, the default; see README "Code shipping"). Each worker laptop needs an environments clone with the pinned tag at `paths.envsuite_repo` (default `../environments`), or its own GitHub access so it can clone one. A `GITHUB_TOKEN` Kaggle/Colab secret is optional and only used with `remote.code_source: git`. Kaggle attaches secrets only to notebooks ticked in the UI, so it does not work for API-pushed kernels.

## 4. Drive

Create one shared folder (`xfarm/`, with `jobs/` inside). Put its link + id in `drive:`. Workers that run Colab jobs set `drive.local_path` to the synced folder (Google Drive for desktop).

## 5. PARAM (when credentials arrive)

```bash
cp config/param.example.yaml config/param.yaml   # fill every <FILL_ME>
xfarm param check
xfarm submit baseline --target param --dry-run   # review sbatch + transfer plan
```

- No internet on the login node: set `login_node_internet: false`, run `xfarm param wheelhouse`, and the wheels get uploaded.
- Add `param` to `worker.targets` only on the one laptop that has the ssh key.

## 6. Releases

- Bump `xfarm/__init__.py` + `pyproject.toml`, then `git tag vX.Y.Z`.
- A new envsuite tag means a new suite version and a new leaderboard section. Update `tool.uv.sources`, run `uv lock`, and set `envsuite.tag` + `envsuite.suite_version`.
- Push the **environments** tag before the xfarm commit that pins it, or `uv sync` can't resolve it.
- Test a pin before the tag is on GitHub: point git at the local clone for one command only
  (`GIT_CONFIG_GLOBAL=<tmp file with url."../environments".insteadOf=https://github.com/energy-dust/environments> uv lock`).
  The lock still records the GitHub URL.

## 7. Suite versions

| xfarm | envsuite | Suite | Notes |
|---|---|---|---|
| 0.1.x | 1.0.0 | v1 | 10 scenarios |
| 0.2.x | 1.1.0 | v1.1 | 16 scenarios: v1 + `dash_100m` (+ `_grass`, `_marble`), `stand_push_250n`, `slopes_25deg`, `lateral_shuffle`; hardware torque/velocity limits, 50 Hz required, history starts from the current frame, leg-collision penalty. xfarm adds `check`, `export`, `teleop` |
| 0.3.0 | 1.2.0 | v1.2 | 21 scenarios, seeds 0/1/2, lexicographic selection (see `docs/v0_3.md`) |
| 0.3.1 | 1.2.1 | v1.2.1 | the v1.2 scenarios with RC full stick vx_max 5.0 m/s, dash speed normalised by 5.0 m/s, history starts standing (`obs.history_init: standing`) |

- envsuite 1.1 still evaluates `v1` (`xfarm eval <policy> --suite v1`), so old runs can be re-scored for comparison.
- Leaderboard sections are per suite. Never mix them; `promote` compares within the run's suite only.
- Changing a scenario, a score weight or a limit inside a released suite is not allowed. Cut a new envsuite tag and suite version instead.
- After a bump, every worker runs `uv sync` and `xfarm doctor` (the "eval suite" line must say OK).

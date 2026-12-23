# Applying suite v1.2.1 (envsuite 1.2.1 + xfarm 0.3.1, with orgcheck, stress scenarios and custom trainers)

The order matters: xfarm 0.3.1 pins envsuite tag v1.2.1, so that tag has to exist on the remote before you lock xfarm.

## 1. environments (base 5d197b0 = v1.2.0)

    cd environments
    git checkout main && git pull
Two patches: 0001 (suite v1.2.1) and 0002 (unscored stress scenarios `stress_stairs` / `stress_drop`).

    git am /path/to/xterra_v121/environments/*.patch
    PYTHONPATH=. python -m pytest -q          # needs DHAV_ASSETS_DIR; expect 177 passed, 1 skipped
    git push origin main
    git tag v1.2.1 && git push origin v1.2.1

## 2. xfarm (base 940d8e4), after the v1.2.1 tag is pushed

Three patches, applied together: 0001 (suite v1.2.1, vx_max 5.0, standing history), 0002 (crash-safe remote eval) and 0003 (`xfarm orgcheck`, custom `train()` hook in policy.py, experiment `requirements`).

    cd xfarm
    git checkout main && git pull
    git am /path/to/xterra_v121/xfarm/*.patch
    uv lock                                   # re-resolves dhav-envsuite to the v1.2.1 commit
    git add uv.lock && git commit -m "uv.lock: envsuite v1.2.1"
    PYTHONPATH=.:../environments python -m pytest -q   # expect 110 passed, 1 deselected
    git push origin main

The patches do not change `uv.lock`, because the v1.2.1 commit sha only exists once you apply and push it. If `git am` or a rebase ever conflicts on `uv.lock` (either repo), keep your lock (`git checkout --ours uv.lock` or your version), then run `uv lock` and commit it.

## Notes
- v1.2 stays frozen. Old results stay comparable under `--suite v1.2`. v1.2.1 scores are a new board, so only compare within one suite.
- `history_init: standing` is the new default in training, deploy.yaml and runner.py. To keep the old behaviour in an experiment, set `obs.history_init: current`.

## 3. The him-ppo job that segfaulted (run 20261103-182909-him-ppo-a3ba)

Training and export finished; run-job died (-11) in the eval/video stage, so the old worker marked it failed. After patch 0002:

    uv run xfarm collect 20261103-182909-him-ppo-a3ba --from runs/him-ppo/20261103-182909-him-ppo-a3ba
    # -> done with warnings (eval failed); out/ is moved up to runs/him-ppo/<id>/, used GPU hours kept
    uv run xfarm eval runs/him-ppo/20261103-182909-him-ppo-a3ba --suite v1.2.1
    # -> runs/him-ppo/<id>/eval/results.json (+ videos), job_result.json updated; then xfarm results / publish as usual

(Use the job id from `xfarm status --all` if it differs from the folder name. Add `--no-video` to skip rendering, or `--suite v1.2` to score on the old board.)

Without patch 0002, the equivalent is:

    uv run xfarm eval runs/him-ppo/20261103-182909-him-ppo-a3ba/out/policy --out runs/him-ppo/20261103-182909-him-ppo-a3ba/out/eval --suite v1.2.1

New remote jobs: eval runs in a subprocess (EGL, then OSMesa after a render crash, then no video; `eval.timeout_min`, default 120 min per attempt, `null` = no limit). `job_result.json` is always written and a trained policy is never marked failed because of the eval.

## 4. What the new patches add (all unscored or opt-in)

None of this changes `score`, `rank_key`, the gate or promote. Existing v1.2 / v1.2.1 scores and environment digests are unchanged.

### environments 0002: stress scenarios (suite v1.2.1 only, group `stress_unscored`)

| scenario | levels | course | command |
|---|---|---|---|
| `stress_stairs` | rise 0 (nominal), 0.05, 0.08, 0.10 m | 64 solid steps, 0.20 m treads, 2 m wide, from x = 1 m; 10 m top landing | 1 s stand, 2 s ramp to 1.0 m/s, 6 s at 2.0 m/s |
| `stress_drop` | drop 0 (nominal), 0.05, 0.10, 0.20, 2.0 m | deck 8 m wide ending at a lip 3 m ahead; ground beyond at -h | 1 s stand, 2 s ramp, 10 s at 2.0 m/s |

They run with the full v1.2.1 suite (now 23 scenarios), but never enter `score`, the domain subscores, the gate or the ranking. The 21 scored scenarios keep their digests. Results go to `results.json["selection"]["unscored_stress"]` and to `results.csv` as `stress_stairs_<field>` / `stress_drop_<field>`. `xfarm results` shows them in a separate unscored section.

### xfarm 0003: `xfarm orgcheck <run|policy>`

This runs the organiser starter kit's own evaluation sweep (`paths.starter_dir`, or `XFARM_STARTER_DIR`) on our TorchScript policy. It runs in a subprocess with a timeout, uses the same GL fallback as eval (EGL, then OSMesa) and never opens a viewer. The starter kit is only read, never modified or copied. It runs automatically after eval in `run-job` (not for the smoke profile) and in local `xfarm eval`. To turn it off, use `--no-orgcheck` or set `orgcheck.enabled: false`.

Config (`orgcheck:` in xfarm.yaml):
- `enabled` (default true)
- `terrain` (false): also run the slower all-terrain pass
- `timeout_min` (30)
- `vx_max` (null): the top of the forward sweep. If null, it comes from deploy.yaml `commands.vx_max`, else 5.0.
- `script` / `eval_script`: paths relative to the starter dir

CLI flags: `--out`, `--terrain/--no-terrain`, `--vx-max`, `--timeout-min`.

Outputs go to `<run>/orgcheck/` (orgcheck.json, the sweep CSVs and figures). An `orgcheck` block is added to `job_result.json` and `eval/results.json`. Its fields are:
- `org_status`: ok, failed (including a timeout) or skipped
- `org_runs`, `org_falls`, `org_alive_frac`
- `org_vx_max_cmd`, `org_vx_max_achieved`
- `org_vx_err_rms`, `org_vy_err_rms`, `org_yaw_err_rms`
- `org_track_lin_exp`, `org_cot`
- with terrain on: `org_terrain_runs`, `org_terrain_falls`, `org_terrain_alive_frac`, `org_terrain_vx_err_rms`

`xfarm results` shows `org_*` columns, and the published leaderboard gets an unscored "Organiser sweep" section. If the script is missing, fails or times out, xfarm logs a warning and the job continues; a job is never marked failed because of orgcheck.

Smoke check (box, EGL, dummy policy, deploy.yaml vx_max 3.5): org_status ok, 42/42 runs, 0 falls, 135 s, 11 figures written, and the starter kit was untouched.

### xfarm 0003: custom trainers (`train()` in policy.py)

If an experiment's `policy.py` defines

    def train(env, exp, log_dir, device) -> torch.nn.Module

xfarm calls it instead of the rsl_rl PPO loop. The arguments are:
- `env`: the same wrapped mjlab vec env (with obs normalisation config)
- `exp`: the experiment config; `exp['algo']` carries the budget as `time_limit_min` and `max_iterations`
- `log_dir`, `device`

The function returns the actor module (obs -> 16 actions). **That module must include its own obs normalisation**, because it is exported as-is. Export is the same as for PPO: `policy.pt` (TorchScript, script with a fallback to trace), `final.pt`, best-effort `policy.onnx`, deploy.yaml, and the contract check. `train_summary.json` gets `trainer: custom` (PPO runs: `trainer: rsl_rl`). Without `train()`, the PPO path is unchanged.

Extra pip packages go in an optional `requirements:` list in config.yaml. run-job pip-installs them before training (on every target, since all of them run `run-job`). The templates and baseline policy.py now list the four hooks (`configure_env`, `configure_agent`, `make_policy`, `train`) and include a commented SAC-style skeleton.

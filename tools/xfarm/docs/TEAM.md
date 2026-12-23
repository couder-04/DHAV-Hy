# Team guide

Two prompts to paste into your AI coding agent (or follow by hand).
You need read access to the `dark`, `environments`, `benchmarks` and `xfarm` repos in the org,
and the pool password and Drive folder link from the admin (sent privately).

## 1. One-time setup

```text
Set up xfarm (our team's RL training/eval pipeline) on this machine. Ask me for the pool password and the
Drive folder link when needed; never write the password to any file, commit or log.

Requirements: Python 3.10–3.13, git, uv (install uv if missing), GitHub CLI.

1. Run `gh auth login && gh auth setup-git` (the repos are private). Ask me to finish the browser login if needed.
2. In one parent folder (ROOT), clone side by side:
   git clone https://github.com/energy-dust/dark
   git clone https://github.com/energy-dust/environments
   git clone https://github.com/energy-dust/benchmarks
   git clone https://github.com/energy-dust/xfarm
3. cd xfarm && uv sync --extra train --extra kaggle
   (uv fetches envsuite from the private environments repo over git. If it fails with
   "Authentication failed" or "could not read Username", run `gh auth status` and `gh auth setup-git`,
   then retry. Never put a token in a URL or a file.)
4. cp config/xfarm.example.yaml config/xfarm.yaml and set (absolute paths for ROOT):
   envsuite.tag: v1.2.2
   envsuite.suite_version: v1.2.2
   worker.name: <my nickname, lowercase>
   paths.assets_dir: ROOT/dark/xterra_loco/mjlab/assets/dhav1w
   paths.starter_dir: ROOT/dark
   paths.benchmarks_clone: ../benchmarks
   paths.envsuite_repo: ../environments
   train.task_id: xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1
   train.task_module: xterra_loco.mjlab.tasks.velocity.config.dhav1w
   remote.assets_subdir: xterra_loco/mjlab/assets/dhav1w
   drive.folder_link: <Drive folder link from admin>
   drive.folder_id: <the id at the end of that link>
   kaggle.starter_dataset: parth04pt/xfarm-starter
   Leave every other key at its default.
5. Ask me for the pool password, then `export XFARM_POOL_PASSWORD=<it>` in this shell only (not in dotfiles).
6. Run `uv run xfarm doctor` and `uv run xfarm pool check`; fix anything marked FAIL until both pass.
7. Run `uv run xfarm smoke baseline` to confirm training and eval work end to end.
8. Optional (Colab): add the shared Drive folder to My Drive as a shortcut named `xfarm`.

Rules: never push to main or force-push; never commit config/xfarm.yaml, secrets, tokens or anything
from dark/ (robot assets); never edit dark/ or environments/.
Report: each step's result, the doctor and pool check output, and the smoke result.
```

## 2. Test a new policy

```text
In my xfarm clone, test a new policy idea: <describe the idea>. Name the experiment <short-kebab-name>.
Read README.md sections "Test a new policy in 6 commands" and "Results & leaderboard" first.

1. Make sure XFARM_POOL_PASSWORD is set in the shell (ask me if not; never store it).
   `git pull` in xfarm, environments and benchmarks, then `uv sync --extra train --extra kaggle`
   (a plain `uv sync` removes the training extras).
2. uv run xfarm new <name> --from baseline
3. Implement the idea, changing as little as possible:
   - PPO tweaks (rewards, network, curriculum, randomisation, PPO settings): experiments/<name>/config.yaml,
     or the configure_env / configure_agent hooks in policy.py if YAML can't express it.
   - Another PyTorch algorithm (SAC, TD3, offline RL, imitation, ...): policy.py
     `train(env, exp, log_dir, device) -> torch.nn.Module`. Respect exp["algo"]["max_iterations"] and
     exp["algo"]["time_limit_min"]; include obs normalisation in the module; map obs [N, obs_dim] to
     16 joint-position actions at 50 Hz; it must export with TorchScript. Extra pip packages go under
     `requirements:` in config.yaml.
   - Don't change the observation layout, action size, or anything in environments/ or dark/.
4. uv run xfarm smoke <name>; fix errors until it passes.
5. git checkout -b exp/<name>; commit only experiments/<name>/; git push -u origin exp/<name>.
   Branch names: `exp/<name>` for an experiment, `fix/<topic>` for a pipeline change (lowercase kebab-case).
6. uv run xfarm submit <name> (Kaggle by default; --target colab if Kaggle is busy), then
   uv run xfarm worker --once and uv run xfarm status <name> to follow it.
7. When done: uv run xfarm results <name> --suite v1.2.2, then uv run xfarm publish <run folder> --push.
   Publish needs the full suite with 3 seeds and a complete eval. If it refuses, say why.
8. Optional videos: the eval films only the dash scenarios. For others, run
   uv run xfarm render <run folder> --scenarios <a,b> (names: uv run xfarm render --list). The videos land in
   <run>/renders/ and the Drive run folder. Scores don't change.

Rules: never push to main or force-push; never commit secrets, tokens or robot assets; compare scores
only within suite v1.2.2. Older v1.2.1 runs stay on the v1.2.1 leaderboard.
Report: what changed, the smoke result, the job id, and the final score, falls, gate, top speed,
simple sum and the orgcheck fields.
```

## How runs are ranked (suite v1.2.2)

Lexicographic, each step only decides outside its tolerance: gate pass → robust speed (0.05 m/s)
→ max reliable speed (0.1 m/s) → degradation (0.02, lower) → 100 m dash time (0.5 s, lower)
→ hardware load (5 %, lower) → nominal top speed → CoT. The 0–100 score and the 0–7 simple sum
are shown for comparison only. Stairs/drop stress scenarios and orgcheck are reported, never scored.

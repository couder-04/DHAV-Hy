# Rules for agents and teammates

These repos sit side by side: `xfarm-cli` (this one), `GPU_Runner`, `environments`, `xfarm`, `benchmarks`, `dark`.
Ready-made prompts for setup, training and testing are in [docs/AGENT_PROMPTS.md](docs/AGENT_PROMPTS.md).
Keep this file short. If a rule here is wrong or out of date, fix the file in a PR.

## Safe, and not
- Safe to run any time: `xterra doctor`, `xterra gpu_bench`, `xterra cpu_bench`, `xterra ship board`, `xterra ship collisions`,
  `xterra test|train run ... --plan-only`, and the tests.
- **Submits a job at once, so never run it to "try" something:** `xterra ship check` (no `--plan-only`; about 1 hour on 8 cores),
  `xterra test video`, and `test` or `train run` without `--plan-only`. Use `--plan-only` first.
- **Ask first (visible to others, hard to undo):** `ship push`, the real Checkpoint workflow (it publishes to the IIT fork;
  `dry_run=true` is the safe form), merging a PR, deleting anything in a shared repo, restarting the bridge.

## Git
- Use a branch and a PR. Do not push to `main`. The one exception is job cards and cancel files (`gpu-runner submit`, `cancel`),
  which is how the system works.
- **Keep `GPU_Runner` checked out on `main`.** Submit pushes the current branch, and the bridge only reads `main`.
- Commit with your GitHub noreply address, or GitHub rejects the push (`xterra doctor` warns; setup is in the README).
- Stage files by name. Never `git add -A` in `xfarm`: `experiments/` holds other people's work.
- Change `repos.lock` only in its own PR, after the repos it pins are merged.

## Do not touch
- `~/.xterra/` (server settings, passwords, bridge files). `gpu-runner deploy-bridge` re-uploads them; do not run it to restart the bridge.
  To restart: stop the bridge's Python process on the a100; cron brings it back within 5 minutes and it pulls `main` on start.
- Jobs, bundles and results that you did not create.

## Testing
- Run the suite of every repo you changed before opening a PR: `.venv/bin/python -m pytest tests -q`
  (`pip install -e ".[dev]"` first). `xfarm` needs `matplotlib` and has a slow marker (`-m "not slow"`).
- Say so when a test fails. Do not commit with a failing test and mention it later.

## Cleanup
- Delete only files you made, by exact name. Never glob across `test-final-*` or `train-*`: your own run and a teammate's look alike.

## Shell
- The shell is zsh. An unquoted `$VAR` is not split into words. Use `${=VAR}` or an array when looping over a list.

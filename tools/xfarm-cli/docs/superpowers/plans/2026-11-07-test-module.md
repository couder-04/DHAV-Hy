# Test Module Implementation Plan

**Goal:** `xterra test` runs a policy on chosen farm environments: a many-bot GPU screen, then reference scoring on CPU, with live logs, Doc metrics, videos, Drive upload and leaderboard publishing.

**Spec:** `docs/superpowers/specs/2026-11-07-xfarm-cli-design.md`, Module 1.

## Global Constraints
No commits or pushes without approval. Reference scores use `RK4` on CPU. The screen is never leaderboard-grade.

## Review Focus
1. A screen fails: the reference job is refused with the reason, not run.
2. A policy file is missing: refused before any job exists.
3. Unknown farm or environment: names the real ones.
4. Rudra at its job limit: the job waits and says why.
5. Drive isn't connected: results are kept and the job still counts as done.

## Tasks
1. **CPU jobs and chaining in `GPU_Runner`.** Cards take `gpus: 0` and `after: <card path>`. A job waits for the job it follows, and is refused if that one failed.
2. **Screen, `envsuite/gpu_screen.py`.** Bots split across environments, varied commands and pushes per robot, verdict by survival. Pure helpers are unit-tested; the whole thing is run on a real GPU.
3. **Drive, `gpu_runner/drive.py`.** Uploads a finished job with `rclone` when `~/.xterra/rclone.conf` exists.
4. **`xterra test`.** Menu and flags. Bundles the policy, writes the two cards, shows the plan, submits, publishes.
5. **Real run.** Screen on a GPU and reference on CPU on a server, for `dark`'s policy.

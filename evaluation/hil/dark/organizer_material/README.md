# Organizer-provided baseline, rules, and environment

This part indexes the challenge material and starter kit supplied by the organizers. These files remain at the repository root because our training, simulation, and evaluation scripts import them using their existing paths.

## Challenge and submission rules

- [`../xTerra Robotics.pdf`](../xTerra%20Robotics.pdf) — challenge brief and problem statement.
- [`../README.md`](../README.md) — starter-kit guide, evaluation/submission contract, setup, and challenge context. The leaderboard and later team-specific notes are maintained in this repository.
- [`../.github/workflows/`](../.github/workflows/) — repository automation, including checkpoint and upstream sync workflows.

## Baseline environment and simulator

- [`../xterra_loco/`](../xterra_loco/) — locomotion package, robot configuration, tasks, environment/reward definitions, terrains, and deployment support.
- [`../scripts/`](../scripts/) — starter train/evaluation entry points, simulator helpers, and export tooling. Some files have team additions; see their headers and Git history where provenance is unclear.
- [`../requirements.txt`](../requirements.txt) and [`../pyproject.toml`](../pyproject.toml) — runtime dependencies and package configuration.
- [`../licenses/`](../licenses/) and [`../LICENSE`](../LICENSE) — license information for the starter stack and dependencies.

## Baseline submission and contract

- [`../submission/`](../submission/) contains the current team submission, not the organizer baseline. Use the baseline policy only if separately identified in the challenge assets or Git history.
- Each policy family may include its own `submission/` directory; those are team-produced artifacts. Deployment YAML files describe the policy/evaluator interface and should be kept with the matching checkpoint.

## Provenance

The repository has upstream sync history. Root starter files are grouped here based on the project README and sync history. Some root scripts and environment definitions may have been modified by our team; this index classifies their role, not the authorship of every individual line. Check Git history before treating a modified file as pristine organizer code.

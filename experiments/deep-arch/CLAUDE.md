# Working in deep

`deep` is the one standard code base for the pipeline (stages s0, s1, s2, data, training, jobs). It runs the
same everywhere (laptop tests, param, garuda, Kaggle). Keep it clean, modular and reproducible.

## Your role here

Sessions in this repo are the **implementers** (Claude Code in VS Code, started with `bili claude`). You write
code, run tests and jobs, and orchestrate Codex and agy (through bili) as coders, reviewers and researchers.
Design questions are not decided here: they come from the design session (`pulsar-design-wt`) through the user.
Read the current handover before anything else; report back in `REPORTS.md` next to it.

@/home/noblehalogen/InterIIT26/pulsar-design-wt/design/handoff/IMPLEMENTER.md

## Research integrity

@DO_NOT_SABOTAGE.md

## Before writing code

Read `STYLE.md`. It is the rule book for every change, by Claude, Codex or agy. In short:

- Full, self-explaining names with units as suffix: `wheel_speed_rad_s`, `delay_s`, `episode_frames`.
  No one-letter or cryptic names (`x`, `c`, `a`, `cfg2`) and no cryptic import aliases (`as TK`, `as GS`).
  Booleans read as predicates: `is_valid`, `has_contact`, `include_commands`.
- Domain words: episode, tick, frame, world, head, guess, arm, seed.
- One purpose per file (aim <= 300 lines), one job per function (review past ~40 lines), <= 5 arguments
  (group options in a frozen dataclass), keyword-only flags.
- Frozen dataclasses for configs and records; classes for state; `nn.Module` state via `register_buffer`.
- NumPy docstrings with array shapes, units and dtype; comments say why, not what.
- Black at 100 characters; `ruff check` clean on changed files.

## Rules for the repo

- No scratch scripts, outputs, logs or run folders in this repo. Those go to the session scratchpad or to
  `pulsar-design-wt/design/` (docs and logs live there too).
- A behaviour-preserving refactor keeps the golden tests (`tests/golden/`) equal.
- Every change passes `python -m tests.run_all` and comes with a test.
- Commit only when the user asks; commits are by the user, with no AI attribution.
- Code on a cluster is never edited there: change it here, then sync.

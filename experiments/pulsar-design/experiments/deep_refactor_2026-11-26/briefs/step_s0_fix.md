STEP s0-fix: apply the review fixes to the s0 refactor that is already in the working tree (uncommitted).
Read ${PULSAR_LOCAL}/deep/STYLE.md and CLAUDE.md first; every change follows them.
Scratch dir for outputs: /tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/17fb7747-5cfc-4165-8b4f-d185b8538edc/scratchpad/oop/s0fix

Behaviour must not change: tests/golden hashes stay equal, same RNG order, same Sobol stream, same 75 columns,
same saved keys. The design stays CLASS based (the user's choice): keep WorldSampler, World, WorldSamplerConfig,
CommandSchedule as classes. Do not turn them into module functions.

Fixes (each was found by a review and checked against the code):
1. Picklable World: `World` wraps a `MappingProxyType`, which cannot be pickled (spawned workers, multiprocessing)
   and makes the frozen dataclass unhashable. Store the values so World pickles and round-trips:
   e.g. a tuple of (name, value) pairs or a plain dict field with `field(compare=True, hash=False)`; keep
   attribute / mapping access the same for callers. Add a test: pickle.loads(pickle.dumps(world)) == world, and
   copy through a spawn ProcessPool of 1 worker returns an equal World.
2. Methods that do not use `self`: `WorldSampler.checks` and `WorldSampler.hard_setting_count` move to
   physics.py (or a small checks module) as functions with job names: `feasibility_checks` already exists, so
   name them `world_feasibility_checks(world)` and `count_hard_settings(world)`; update callers. This also brings
   sampler.py under 300 lines.
3. Names with jobs: `CommandSchedule._bounds` -> `_resolve_bounds`. `build` docstring: give the (3,) command
   vector shape and units (m/s, m/s, rad/s) in Returns.
4. Errors with context: sampler.py `raise ValueError(parameter.distribution)` ->
   `ValueError(f"Unsupported distribution {parameter.distribution!r} for {parameter.name}")`.
5. Explicit units at conversions: physics.py adhesion: assign `adhesion_n = 1000.0 * soil.cohesion_kpa *
   contact_area_m2` before returning. `feasibility_checks`: NumPy Parameters/Returns naming its three keys; name the
   boolean `has_patches = world_parameters["patch_count"] > 0` instead of inline.
6. Docstring for `WorldSampler.draw_many`: Parameters, Returns `(list[World], WorldSamplingReport)`, Raises
   RuntimeError (too many rejections).
7. Imports (ruff I001, absolute imports): deep/s2/plots.py (deep.* imports after third-party matplotlib block,
   keeping `matplotlib.use("Agg")` before pyplot), deep/data/clean.py, pack.py, split.py (deep.s0 before deep.s2),
   deep/data/analysis.py (`from .pack import ...` -> `from deep.data.pack import ...` in the deep group).
8. deep/data/analysis.py `coverage`: type annotations, rename single-letter `c`, `if values.size > 0` instead of
   `if len(values)`.
9. deep/training/trainer.py `CODE`: add "s0/__init__.py" to the hashed source list.
10. Note only (no change): scipy `qmc.Sobol(seed=...)` is deprecated in newer SciPy; scipy is pinned at 1.18.0 in
   pyproject. Add one comment at that line saying the stream is tied to the pinned SciPy.

Checks before you finish (report the numbers):
- `.venv/bin/python -m tests.run_all <scratch>/run`: 176 + your new tests, 0 FAIL; golden equal.
- `.venv/bin/python -m tests.e2e_dry <scratch>/e2e`: E2E OK and LOADER PATH OK.
- `.venv/bin/ruff check` and `.venv/bin/black --check -l 100` clean on deep/s0, tests/s0, tests/golden and on every
  file you touched (report pre-existing findings in other files, do not fix them now).
- `git status --short --untracked-files=all`: only intended files. Do not commit. No files outside the repo
  except in the scratch dir.
Report: what changed per fix (file:line), test counts, golden equal yes/no, anything you could not do.

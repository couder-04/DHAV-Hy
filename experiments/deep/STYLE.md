# Python style for deep

Follow PEP 8 for Python layout and NumPy style for scientific docstrings.
Apply this guide to new and changed code.

## Names

- Use searchable domain words. Good `episode_frames`. Bad `x`.
- Name functions for their job. Good `sample_worlds`. Bad `_r`.
- Use `snake_case` for functions, variables, modules, and packages. Good `frame_channels`. Bad `frameChannels`.
- Use CapWords for classes and `Error` for exception classes. Good `WorldParameterError`. Bad `world_parameter_error`.
- Prefix internal helpers with `_` and give them a descriptive name. Good `_validate_fill`. Bad `_r`.
- Keep standard abbreviations and documented math symbols in narrow scopes. Good `rng` or `x, y, z` for coordinates. Bad `cfg2` for a specific run configuration.
- Name booleans as affirmative predicates or options. Good `has_contact` or `include_commands`. Bad `flag` or `no_noisy_frames`.
- Test scalar booleans directly and arrays explicitly. Good `if is_valid:` or `if frames.size == 0:`. Bad `if is_valid == True:` or `if frames:`.
- Name module constants in `UPPER_CASE`. Good `FRAME_PERIOD_S = 0.02`. Bad `DT = 0.02`.
- Use unit suffixes for physical quantities. Good `elapsed_s`, `wheel_radius_m`, `pitch_rad`, `sample_rate_hz`. Bad `elapsed`, `radius`, `angle`, `rate`.
- Use compound suffixes when needed. Good `speed_m_s`, `wheel_speed_rad_s`, `torque_nm`. Bad `speed_value`.
- Keep units explicit at conversion boundaries. Good `delay_s = delay_ms / 1000`. Bad `delay /= 1000`.

## Domain vocabulary

- An episode is a full rollout. Good `episode_key`. Bad `sample_id` for a rollout.
- A tick is one policy step. Good `tick_index`. Bad `time` for an integer index.
- A frame is one observation vector. Good `first_frame`. Bad `x0`.
- Name coordinate frames explicitly. Good `gravity_body_frame`. Bad `gravity_local`.
- A world is a sampled environment and robot configuration. Good `world_parameters`. Bad `w`.
- A head is a model output for a target. Good `contact_head`. Bad `output_a`.
- A guess is a selected target or its estimate. Good `guess_names` or `height_guess_m`. Bad `stuff_to_predict`.
- An arm is an experiment variant. Good `arm_name`. Bad `model_id` for the full experiment variant.
- A seed initializes a random stream. Good `run_seed` or `world_seed`. Bad `s`.
- Name axes and identifiers for what they represent. Good `tick_count`, `episode_index`, `episode_key`. Bad `T`, `i`, `id` at an API boundary.

## Packages and modules

- Put each pipeline concern in its owning package. Good `s0` worlds, `s1` sensing, `s2` models and targets, `data` packs, `training` learning, `training/job` orchestration. Bad a world sampler in a scheduler.
- Give each module one coherent purpose. Good `checkpoint_io.py` for checkpoint persistence. Bad `utils.py` for persistence and model scoring.
- Aim for at most 300 physical lines and review the module boundary above 400. Good split checkpoint I/O from the trainer. Bad add another unrelated section to a 1,000-line file.
- Start with sibling modules and use a subpackage when a concept needs several modules with one public entry point. Good `jobs/` with scheduling, workers, and reporting. Bad a directory for one tiny helper.
- Keep command entry points thin and guard `main()`. Good `python -m deep.training.job.screen`. Bad start workers during import.
- Group imports as standard library, third-party, then first-party. Good `pathlib`, then `numpy`, then `deep.s1`. Bad interleaving the groups.
- Use absolute imports within `deep` and standard library aliases where conventional. Good `from deep.s2 import guesser` and `import numpy as np`. Bad `from deep.s2 import guesser as GS`.

## Functions, data, and models

- Give each function one job and review it past about 40 lines. Good `load_run_config`. Bad `load_config_and_train_and_report`.
- Keep signatures small and group options that share a purpose. Good `draw_worlds(world_count, sampling_options)`. Bad an unrelated bag of settings.
- Use keyword-only flags in new Python APIs. Good `score(run, include_baseline=True)`. Bad `score(run, True)`.
- Use functions for standalone transforms and classes for stateful behavior. Good `normalize_frames` and `LayeredHistory.push`. Bad a class that only wraps normalization.
- Use typed dataclasses for named records. Good `WorldParameter` with `frozen=True`. Bad a tuple whose fifth slot means nominal value.
- Use a factory for per-instance mutable defaults. Good `field(default_factory=list)`. Bad a shared default list.
- Annotate new production parameters and returns. Good `def load_split(path: Path) -> Split:`. Bad `def load_split(p):`.
- Use Python 3.12 type syntax. Good `list[str]` and `Path | None`. Bad `list` when the element type is known.
- Document arrays with axis order and applicable units, dtype, device, and mask meaning. Good `float32 tensor (batch_size, tick_count, channel_count)`. Bad `features: tensor`.
- Implement `nn.Module.forward` and call the module. Good `model(frames)`. Bad `model.forward(frames)` at a normal call site.
- Register model tensor state as a buffer when it should move with the model. Good `self.register_buffer("channel_mean", mean)`. Bad `self.channel_mean = mean` for such state.

## Writing code

- Let Black set layout at 100 characters. Good `gain = baseline_loss - model_loss`. Bad `gain=baseline_loss-model_loss`.
- Use four spaces and blank lines between logical steps. Good two blank lines between top-level definitions. Bad adjacent top-level definitions with no blank line.
- Give meaningful intermediate results a name. Good `is_motoring = torque_nm * speed_rad_s > 0`. Bad bury the calculation inside a long `np.where`.
- Document public modules, classes, and functions with a short summary. Good `"""Build the initial episode history."""`. Bad `"""history()"""`.
- Use NumPy sections for nontrivial contracts. Good `Returns` with shape and order. Bad `Returns an array` with no axis meaning.
- Wrap prose comments and docstrings around 72 characters when practical. Good two short prose lines. Bad a dense paragraph on one line.
- Explain a reason or invariant in comments. Good `# Keep the RNG sequence stable across arms.` Bad `# Draw a random number.`
- Manage files with `with` and specify text encoding. Good `with path.open(encoding="utf-8") as config_file:`. Bad `json.load(open(path))`.
- Raise a specific exception with context. Good `ValueError("batch_episodes must be positive")`. Bad `Exception("bad config")`.
- Keep catches narrow and chain translated errors. Good `raise ConfigError(path) from error`. Bad silently using an empty config after a parse error.
- Record tracebacks at job isolation boundaries. Good `logger.exception("Run %s failed", run_name)`. Bad `except Exception: pass`.

## Tests and checks

- Test observable behavior with focused names. Good `test_resume_restores_sampler_order`. Bad `test_resume_stuff`.
- Cover numerical and persisted contracts affected by the change. Good compare streaming and batch features with a fixed seed. Bad assert only the output length.
- Use the repo runners for integration coverage. Good `.venv/bin/python -m tests.run_all <scratch_dir>`. Bad rely on a manual cluster run as the only check.
- Use Ruff for lint and Black for formatting. Good `ruff check deep tests` and `black --check --line-length 100 deep tests`. Bad apply two formatters to the same files.
- Use Pyright in basic mode for changed production code. Good check a `Path | None` caller. Bad use a broad type suppression to silence it.
- Pin the same Ruff and Black versions in pre-commit and CI. Good the same lint result in both. Bad unpinned hook revisions.
- Keep test docstrings and annotations optional. Good a descriptive `test_` name. Bad a one-line docstring that repeats its name.
- Review Ruff fixes before applying them. Good run `ruff check --fix` on owned edits and inspect the diff. Bad blanket unsafe fixes.

## Review checklist for every Codex and agy change

- [ ] Check that every new name reads in context. For example, distinguish a tick index from elapsed seconds.
- [ ] Check that every changed module and function still has a coherent job. For example, keep checkpoint I/O out of the fit loop.
- [ ] Check representative calls and failure paths. For example, a bad pack should identify the pack that failed.
- [ ] Check array axes, units, order, dtype, device, and masks where relevant. For example, keep padding out of supervised loss.
- [ ] Check public imports, CLI flags, config keys, data columns, and checkpoint state. For example, check the source hash before resuming a run.
- [ ] Run lint, formatting, type checks, and relevant tests. Report any skipped check. For example, name the unavailable GPU test.
- [ ] Read the final diff for scope and behavior. For example, keep a rename from moving an RNG draw.

## Enforcement

- Ruff can fix import sorting and some lint findings. Example `I001` can sort import groups.
- Ruff can flag naming patterns, banned aliases, missing docs or hints, and oversized signatures. Example `ICN002` flags `tasks as TK`.
- Black controls layout and Pyright checks type consistency. Example Pyright flags an unchecked `None` passed where a `Path` is required.
- Review meaning, ownership, and numerical contracts. Example a linter cannot tell whether a tensor axis is ticks or channels.

## Sources

PEP 8 (layout, names, imports): https://peps.python.org/pep-0008/ ·
PEP 257 (docstrings): https://peps.python.org/pep-0257/ ·
Google Python Style Guide: https://google.github.io/styleguide/pyguide.html ·
NumPy docstring guide: https://numpydoc.readthedocs.io/en/stable/format.html ·
PyTorch nn.Module: https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html ·
Ruff rules: https://docs.astral.sh/ruff/rules/ ·
ROS REP 103 (SI units): https://github.com/ros-infrastructure/rep/blob/master/rep-0103.rst
File and function size targets, unit suffixes and the domain vocabulary are this repo's own choices.

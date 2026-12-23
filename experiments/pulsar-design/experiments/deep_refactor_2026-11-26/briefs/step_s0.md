FIRST RULE: read ${PULSAR_LOCAL}/deep/STYLE.md and follow it for every line you write. Apply its
review checklist to your own diff before you finish.

Repo: ${PULSAR_LOCAL}/deep (local git; never commit, never push). Python: .venv/bin/python (uv venv).
Long-lived team code, not a scratch pad: no outputs/logs inside the repo. Scratch dir for every test output:
/tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/17fb7747-5cfc-4165-8b4f-d185b8538edc/scratchpad/oop/s0
Behaviour must not change: same maths, same numbers, same random draws for the same seed.

STEP 0 (tooling):
- Add to pyproject.toml an optional extra `dev = ["ruff==<a current release>", "black==<a current release>",
  "pyright==<a current release>"]` (pick versions released at least 2 weeks ago) and the [tool.ruff] / [tool.black]
  config below (line-length 100, numpy docstrings). Install with `uv pip install --python .venv/bin/python -e ".[collect,dev]"`
  and update uv.lock with `uv lock`.
- Write a baseline report to the scratch dir: `ruff check deep tests --statistics` and `black --check` counts.
  Do NOT reformat the whole repo in this step; only the files this step touches get ruff+black clean.

STEP 1 (stage s0 = deep/s0/worlds.py, 319 lines, the world standard):
1. Golden first: tests/golden/test_s0_golden.py (run(out) -> [(name, status, note)] like the other suites,
   registered in tests/run_all.py). Using the CURRENT code: draw 200 worlds on 3 seeds with every public draw
   function, their command schedules, checks(), n_hard(), to_matrix(), and the physics helpers (bekker, cap_radius,
   bus_sag, surface, v_max) on a fixed grid; store SHA-256 of every array / canonical JSON in tests/golden/s0.json.
   Run it: it must pass on the old code BEFORE you change anything.
2. Split worlds.py into deep/s0/: parameters.py (the parameter table: class `WorldParameter` frozen dataclass with
   full field names, the table of all parameters), physics.py (soil / battery sag / speed-bound helpers with unit
   suffixes in names and NumPy docstrings), sampler.py (`WorldSamplerConfig` frozen dataclass holding every
   number the sampler uses, `World` frozen dataclass of one drawn world with to_dict()/to_matrix(), `WorldSampler`
   with draw(seed)/checks(world)/hard_setting_count(world)), commands.py (`CommandSchedule` / the command schedule
   logic). Each file <= ~300 lines, functions <= ~40 lines where the logic allows without changing behaviour.
   Remove deep/s0/worlds.py (no duplicate old API) and update EVERY caller in deep/, tests/, kaggle/ (grep for
   `worlds`, `W.`); keep saved data keys (dict keys / column names stored in collect folders and packs) EXACTLY
   as they are, because old data must still load.
3. The golden test now calls the new API and must match the SAME stored hashes. Add class tests: config to_dict/
   from_dict round trip; same seed -> same World twice; a sampler built from a JSON-loaded config draws the same.
4. `.venv/bin/python -m tests.run_all <scratch>/run` all pass (160 + new); `.venv/bin/python -m tests.e2e_dry
   <scratch>/e2e` prints E2E OK and LOADER PATH OK; `ruff check` and `black --check` clean on deep/s0/ and the
   new tests; `git status --short --untracked-files=all` shows only intended files.
5. Update deep/s0/__init__.py docstring (input, output, main class, 3-line usage) and README's s0 section.
Report: files and line counts, the public API (classes + methods), test counts before/after, golden equal yes/no,
the old -> new name table for the main renames, anything you could not convert without a behaviour change.

Ruff/Black config to use:
## 4. `pyproject.toml` Ruff block

The test exception covers docstrings and annotation requirements. Import checks and correctness rules still apply in tests. `PLR2004` is disabled because a blanket check for numeric values in comparisons would also flag ordinary mathematical bounds. Review unexplained domain thresholds. The proposal will surface existing violations, so establish a baseline before making it a repo-wide gate. Python 3.12 parsed the TOML successfully. Ruff and Black were unavailable in the workspace, so I did not run them against the draft. [Ruff configuration](https://docs.astral.sh/ruff/configuration/) · [Ruff settings](https://docs.astral.sh/ruff/settings/) · [Ruff `PLR2004`](https://docs.astral.sh/ruff/rules/magic-value-comparison/)

```toml
[tool.ruff]
target-version = "py312"
line-length = 100

[tool.ruff.lint]
select = ["E", "W", "F", "I", "N", "D", "B", "SIM", "PL", "ANN", "ICN002", "RUF100"]
ignore = ["PLR2004"]

[tool.ruff.lint.pydocstyle]
convention = "numpy"

[tool.ruff.lint.pylint]
max-args = 5
max-statements = 50

[tool.ruff.lint.per-file-ignores]
"tests/**/*.py" = ["D", "ANN"]

[tool.ruff.lint.flake8-import-conventions.banned-aliases]
"deep.data.dataset" = ["DS"]
"deep.s2.features" = ["FE"]
"deep.s2.guesser" = ["GS"]
"deep.s2.targets" = ["TG"]
"deep.training.experiments" = ["XP"]
"deep.training.job.tasks" = ["TK"]
"deep.training.trainer" = ["TRN"]
```

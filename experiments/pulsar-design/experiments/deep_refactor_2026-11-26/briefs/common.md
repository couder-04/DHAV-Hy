Repo: ${PULSAR_LOCAL}/deep (local git, never commit). Python: ${PULSAR_LOCAL}/deep/.venv/bin/python.
This repo is the team's long-lived code: NOT a scratch pad. No scratch files, logs or outputs inside it (use the
scratch dir given below). Plain, short comments in the style already used in the files.

Goal of the whole series (approved plan): every stage follows one OOP pattern: a frozen `Config` dataclass holding
every number of the stage (saved as JSON with outputs: `to_dict()` / `from_dict()`), one main class with a small
public interface, private helpers (leading underscore). Stages talk only through these classes. Behaviour must not
change: same maths, same numbers, same random draws for the same seed.

Rules for THIS step (one stage only):
1. Before editing, write a golden test: tests/golden/test_<stage>_golden.py with run(out) returning
   [(name, status, note)] like the other suites; it runs the CURRENT public functions of the stage on fixed seeds /
   fixed small inputs and compares SHA-256 of the output arrays (numpy .tobytes() of float64/float32 as produced)
   and JSON dumps against values stored in tests/golden/<stage>.json. Generate that json from the current code
   first, then check it passes, THEN convert. Register the suite in tests/run_all.py.
2. Convert the stage to the class API described below. Move the logic into methods unchanged. Remove the module-
   level public functions that the classes replace (no duplicate API); keep pure maths helpers as private module
   functions where a class adds nothing. Update every caller in the repo (deep/, tests/, kaggle/, param/, garuda/)
   and the golden test (it must now call the class API and still match the SAME stored hashes).
3. Add tests for the classes: Config round-trip (from_dict(to_dict()) equal), and the class-specific checks below.
4. `.venv/bin/python -m tests.run_all <scratch>/run` must pass everything (all previous checks + new ones);
   `.venv/bin/python -m tests.e2e_dry <scratch>/e2e` must print E2E OK and LOADER PATH OK.
5. Update the stage's package __init__.py docstring (what goes in, what comes out, main class, 3-line usage
   example) and export the public classes there. Update README.md's section for the stage the same way.
6. `git status --short --untracked-files=all` must show only intended source/test files (no outputs, no caches).
Report: files changed, the public API now (class + methods), test counts before/after, golden hashes equal yes/no,
anything you could not convert without a behaviour change (do NOT change behaviour to make it fit: report it).

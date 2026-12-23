1. **Blocker** — `deep/training/job/tasks.py` (lines 615–623), affecting `param/s2_node.sbatch`
   - **Issue**: `c1s` changed from running test files by path (which did `sys.path.insert`) to `[py, "-m", "tests.run_tests", ...]` and `[py, "-m", SUITE_MODULE[...], ...]`. Under isolated Python (`-I`, which `README.md` confirms `c1s` uses), `PYTHONPATH` and `cwd` are ignored—so `c1s` now requires an editable install and will fail with `ModuleNotFoundError: No module named 'tests'` on any cluster run that passes an existing/offline venv via `PY=...` (e.g., `param_iuac`) or built with `--no-install-project` (`garuda/envtest.pbs`).
   - **Fix**: Inject `PIPE` via `-c` + `runpy` so `c1s` works under `-I` without requiring `pip install -e .`:
     ```python
     boot = ("import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
             "m = sys.argv.pop(1); sys.argv[0] = m; "
             "runpy.run_module(m, run_name='__main__', alter_sys=True)")
     cmds = [[py, "-c", boot, str(PIPE), "tests.run_tests", str(out / "rt")]]
     cmds += [[py, "-c", boot, str(PIPE), SUITE_MODULE.get(s, f"tests.{s}"), str(out / s)]
              for s in call.ctx.rules.get("c1s_suites", [])]
     ```
     and change `suite = c[2].rsplit(".", 1)[-1]` to `suite = c[4].rsplit(".", 1)[-1]`.

2. **Blocker** — `kaggle/run.py` (line 183) vs `param/fetch.sh` (line 23) & `garuda/envtest.pbs` (line 20)
   - **Issue**: `param/fetch.sh` and `garuda/envtest.pbs` dropped `--frozen` from `uv sync` (and `README.md` uses `uv pip install`), while `kaggle/run.py` still runs `uv sync --frozen --extra collect`. If the new repo has no matching `uv.lock` for the refactored `pyproject.toml` (`name = "deep"`, `collect` extra), Kaggle will fail immediately; conversely, if `uv.lock` is tracked, dropping `--frozen` in `param/fetch.sh` can mutate `uv.lock` and dirty `$SRC` before future `git checkout -q FETCH_HEAD`.
   - **Fix**: Either commit an updated `uv.lock` and restore `--frozen` in `param/fetch.sh` (`uv sync --frozen --extra collect`) and `garuda/envtest.pbs` (`uv sync --frozen --no-install-project --extra collect`), **or** remove `"--frozen"` in `kaggle/run.py` line 183 (`sh([uv, "sync", "--extra", "collect"], cwd=pulsar)`).

3. **High** — `param/fetch.sh` (lines 16–26) & `kaggle/run.py` (lines 99–102)
   - **Issue**:
     - `param/fetch.sh` defaults `PULSAR_REPO` / `PULSAR_REF` to `Jayinaksha/pulsar.git` (`design/redesign`), then reads `$SRC/deep/data/drivers.json`. Running with defaults against the old repo/branch fails with `FileNotFoundError`.
     - `kaggle/run.py` copies `"commit": "branch"` drivers from `pulsar / d["path"]` inside the standalone `PULSAR_REPO` (now holding `deep/` at root, separate from `pulsar-design-wt/design`). If `deep/data/drivers.json` still has a `"branch"` entry pointing to a path outside the new repo root, driver staging fails on Kaggle (and in `fetch*.sh`).
   - **Fix**: Update `PULSAR_REPO`/`PULSAR_REF` defaults in `param/fetch.sh` to the repo/branch containing `deep/` at root, and ensure every `"commit": "branch"` entry in `deep/data/drivers.json` either exists at `d["path"]` in that repo or is pinned to a repo/commit.

4. **High** — `deep/training/job/tasks.py` (lines 19, 554–556) & `deep/training/trainer.py` (lines 38–39, 59)
   - **Issue**:
     - **Resume key invalidation**: Both `tasks.py` (`code_hash`, now including new `__init__.py`, `tests/run_all.py`, `tests/e2e_dry.py`, and new paths) and `trainer.py` (`CODE` paths + rewritten imports) produce different hashes than pre-refactor runs; resuming any pre-refactor `$OUT` directory will miss cached keys / re-run.
     - **Install-mode hash divergence**: In `tasks.py`, `PIPE = HERE.parents[2]`. Under a non-editable wheel install, `PIPE` becomes `site-packages` where `param/`, `garuda/`, `kaggle/` do not exist, producing a different `code_hash` than editable/`PYTHONPATH` runs on the same commit.
   - **Fix**: Treat pre-refactor `$OUT` dirs as non-resumable, and restrict `tasks.py` lines 554–555 to installed packages only (`for folder in ("deep", "tests")`, or `("deep",)` so cluster/Kaggle script edits don't invalidate GPU training resume keys).

5. **Low** — `param/s2_node.sbatch`, `param/train.sbatch`, `param/full.sbatch`, `param/smoke.sbatch`
   - **Issue**: If a relative `SRC` is passed (now possible in all four scripts), `PY`, `RULES`, and `export PYTHONPATH="$SRC..."` remain relative and break after `cd "$SRC"` (or in subprocesses with a different `cwd`). Previously `s2job` inserted `Path(__file__).resolve()` into `sys.path`.
   - **Fix**: Canonicalize `SRC="$(cd "$SRC" && pwd)"` immediately after `SRC` is defaulted/checked and before defining `PY`, `RULES`, `DRIVERS`, or `PYTHONPATH`.

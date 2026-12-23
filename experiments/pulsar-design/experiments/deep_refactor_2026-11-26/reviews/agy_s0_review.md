### 1. STYLE.md violations

- `deep/s2/plots.py:19-24`: First-party `deep.s0` imports are interleaved before `matplotlib.use("Agg")` and third-party `matplotlib.pyplot`/`matplotlib.ticker`. Move lines 19–20 below `import matplotlib.ticker`.
- `deep/data/clean.py:35-36`, `deep/data/pack.py:29-30`, `deep/data/split.py:29-30`: Unsorted first-party imports (`deep.s2` before `deep.s0`, flagged by Ruff `I001`). Place `deep.s0.*` before `deep.s2`.
- `deep/data/analysis.py:16-21`: Relative import `from .pack import DERIVED_NAMES` is mixed above absolute `deep.*` imports (violates absolute-import rule and `I001`). Change to `from deep.data.pack import DERIVED_NAMES` sorted in the `deep` group.
- `deep/s0/sampler.py:155-204`: `WorldSampler` has no mutable state (holds only frozen `WorldSamplerConfig`; every draw creates fresh RNG/Sobol streams), and `checks` (`:198`, also a noun name) and `hard_setting_count` (`:202`) do not use `self`. Violates "Use functions for standalone transforms and classes for stateful behavior." Replace with standalone functions (`draw_world`, `draw_worlds(world_count, config=..., *, seed=0)`) and remove the two forwarding methods; this also brings `sampler.py` (303 lines) within the 300-line target.
- `deep/s0/commands.py:24-90`: `CommandSchedule` is a frozen config record wrapping one stateless transform `build(...)`, and `_bounds` (`:81`) is a noun instead of a job name. Prefer a config dataclass + standalone `build_command_schedule(...)` function (or at least rename `_bounds` to `_resolve_bounds`), and add the `(3,)` vector shape to `build`'s `Returns` docstring (`:53-58`).
- `deep/s0/sampler.py:303`: `raise ValueError(parameter.distribution)` has no context message. Use `raise ValueError(f"Unsupported distribution {parameter.distribution!r} for {parameter.name}")`.
- `deep/s0/physics.py:78`: Inline unit conversion `1000.0 * soil.cohesion_kpa * contact_area_m2` in `return` violates explicit conversion boundaries and named intermediates. Assign `adhesion_n = 1000.0 * soil.cohesion_kpa * contact_area_m2` first.
- `deep/s0/physics.py:182-189`: `feasibility_checks` lacks NumPy `Parameters`/`Returns` sections documenting its three returned check keys, and `:189` embeds `(world_parameters["patch_count"] > 0)` in arithmetic instead of a named boolean (`has_patches = world_parameters["patch_count"] > 0`).
- `deep/s0/sampler.py:166-169`: `draw_many` has a nontrivial contract (returns `(list[World], WorldSamplingReport)`, raises `RuntimeError` on excessive rejection) with only a one-line docstring; add `Parameters`, `Returns`, and `Raises`.
- `deep/data/analysis.py:158-181`: Heavily edited `coverage` still lacks parameter/return type annotations (`:158`), retains single-letter `c` (`:175`), and checks array emptiness via `if len(values)` (`:179`) instead of `if values.size > 0`.

### 2. Behaviour-change risks

- **RNG order, Sobol draws, numbers, column order**: No divergence found. All 68 `WORLD_PARAMETERS` (order, bounds, distributions, nominals, statuses), `_RANGE_PARAMETERS` Sobol coordinate order, `qmc.Sobol(..., scramble=True, seed=seed)` with block size 1024, `rng` interleaving between `_candidates` and `draw_many` (including `always_draw_delays` consuming `rng.random()`, `payload_kg` zeroing, and accepted-world seed draws), `CommandSchedule.build` RNG draws, physics formulas/operation order, and the 75-column `worlds_to_matrix` layout match `deep/s0/worlds.py`.
- **Trainer checkpoint resume hash (`deep/training/trainer.py:59-74`)**: Replacing `"s0/worlds.py"` with the four split files in `CODE` changes the source hash, so pre-refactor checkpoints will not match the resume key.
- **Return type change (`World` vs `dict`)**: `WorldSampler.draw_many` returns `list[World]` backed by `MappingProxyType` rather than mutable `dict`s. `World` is not mutable, not JSON-serializable, not picklable (which is why `collect.py:833` calls `.to_dict()`), and raises `TypeError: unhashable type: 'mappingproxy'` if hashed despite `@dataclass(frozen=True)`.
- **`WORLD_PARAMETER_NAMES` tuple vs old `NAMES` list**: Breaks any caller concatenating with `+ [...]` (handled in `pack.py:63`; verify `_push_counts` in `pack.py:235-236` does not assume `list`).
- **SciPy `qmc.Sobol(seed=seed)` (`deep/s0/sampler.py:208-212`)**: Keeps the exact current scramble stream, but `seed=` is deprecated in newer SciPy (`rng=` replacement) and will break on a future SciPy upgrade unless pinned or verified for stream equivalence.

### 3. Caller updates missed

- **No compatibility shim**: Deleting `deep/s0/worlds.py` without a shim or re-exports in `deep/s0/__init__.py` breaks any un-updated caller immediately.
- **Repo areas absent from the diff**:
  - `kaggle/` (collection kernel and parallel-session generator referenced in `README.md`) — verify and update any `deep.s0.worlds` imports or `s0/worlds.py` paths.
  - `tests/` (unit tests, `tests.run_all`, `tests.e2e_dry`) — `README.md` updated 160 → 176 checks, but no test diffs are included here; confirm no remaining `deep.s0.worlds` or old `P`/`PARAMS`/`NAMES`/`W.*` references.
  - `deep/training/job/*` (e.g., `screen`) and any packaging/hash scripts that list `s0/worlds.py` by path.
- **`deep/training/trainer.py:59-74`**: `CODE` omits `"s0/__init__.py"` (harmless while docstring-only, but will miss changes if re-exports are added).
- **`deep/data/analysis.py:147`**: `to_unit` renamed parameters `(p, x)` → `(parameter, values)` and switched to `WorldParameter` attributes (`lower_bound`/`upper_bound`/`distribution`); check for any external callers using keyword arguments or old `P` records.

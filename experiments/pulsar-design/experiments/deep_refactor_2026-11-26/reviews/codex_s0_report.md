Completed the S0 split and migrated every caller of `deep.s0.worlds`. **Golden equality: yes.** All 13 golden checks passed against the original code before the split and matched the same stored hashes afterward. The aggregate suite went from **160 to 176 passing checks**, with zero failures. The dry run printed `E2E OK` and `LOADER PATH OK`.

### S0 files and API

| Module | Lines | Public API |
| --- | ---: | --- |
| [parameters.py](${PULSAR_LOCAL}/deep/deep/s0/parameters.py) | 265 | Frozen `WorldParameter` and the ordered parameter table and lookups |
| [physics.py](${PULSAR_LOCAL}/deep/deep/s0/physics.py) | 204 | Frozen `BekkerSoil`, wheel response, cap radius, bus sag, surface properties, speed limit, and feasibility checks |
| [sampler.py](${PULSAR_LOCAL}/deep/deep/s0/sampler.py) | 303 | `WorldSampler.draw`, `draw_many`, `checks`, `hard_setting_count`; frozen `WorldSamplerConfig.to_dict` and `from_dict`; frozen `World.to_dict` and `to_matrix`; `worlds_to_matrix` |
| [commands.py](${PULSAR_LOCAL}/deep/deep/s0/commands.py) | 103 | Frozen `CommandSchedule` with `build(world, duration_s, rng)` |

Removed the 319-line `worlds.py` and updated the package docstring and README. The [full file inventory](/tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/17fb7747-5cfc-4165-8b4f-d185b8538edc/scratchpad/oop/s0/file-inventory.md) includes every changed file and its before and after line counts.

| Old name | New name |
| --- | --- |
| `P`, `PARAMS`, `NAMES`, `INDEX` | `WorldParameter`, `WORLD_PARAMETERS`, `WORLD_PARAMETER_NAMES`, `WORLD_PARAMETERS_BY_NAME` |
| `draw` | `WorldSampler.draw_many` for batches and `WorldSampler.draw` for one world |
| `checks`, `n_hard` | `WorldSampler.checks`, `WorldSampler.hard_setting_count` |
| `to_matrix` | `worlds_to_matrix` for batches and `World.to_matrix` for one world |
| `command_schedule` | `CommandSchedule.build` |
| `bekker`, `cap_radius`, `bus_sag`, `surface`, `v_max` | `bekker_wheel_response`, `cap_radius_m`, `bus_sag_factor`, `surface_properties`, `max_speed_m_s` |

### Tooling and compatibility

- Installed the `collect` and `dev` extras, pinned Ruff 0.17.4, Black 26.10.1, and Pyright 1.1.414, and verified `uv.lock`. The [tooling baseline](/tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/17fb7747-5cfc-4165-8b4f-d185b8538edc/scratchpad/oop/s0/tooling-baseline.txt) recorded 6,334 Ruff findings and 46 files Black would reformat. Ruff and Black passed on S0, the new tests, and `tests/run_all.py`. Pyright basic reported zero S0 diagnostics and zero new diagnostics in the migrated production files.
- Compared 3,300 additional draws across Sobol block boundaries and matched world values, matrix bytes, and command RNG state. The new loaders read three pre-refactor collect folders and verified all array hashes in their 34-episode pack. A full MuJoCo rollout was outside the dry-run verification.
- **Checkpoint compatibility:** The trainer’s existing source-hash gate rejects pre-refactor resume keys because the tracked source files changed. Collect folders and packs preserve their existing keys and column order.

Reviewed the final diff against `STYLE.md`. Git status showed the intended changes plus the pre-existing untracked `STYLE.md`. No commits or pushes.
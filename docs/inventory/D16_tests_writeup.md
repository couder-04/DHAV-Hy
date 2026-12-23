# D16 — Tests (non-training)

Automated tests for the farm, runner, CLI, benchmark, HIL and plant code. The inventory lists four suites;
the workspace holds 35 `tests/` directories and 513 `test_*.py` / `*_test.py` / `conftest.py` files. The
original non-training sources (§1) hold 142 Python test files with 1,491 test functions, plus 2 conftests,
5 script-style files and 3 Node files with 13 tests. Everything else is a snapshot copy, a training-only
test (D19), a dual-use pipeline (D20) or another project. Caveat: this audit collected only `environments`
and `xfarm` and executed nothing; the one executed suite is `ops_kit/hil`, run in the D06 audit (§5). Every pass/fail count below other than those two collections is a chat
claim.

Counts are `rg -c '^\s*(async\s+)?def test_'` per file. "Collected" is `pytest --collect-only`, which expands
`@pytest.mark.parametrize`. Hashes are SHA-256 prefixes. `__pycache__` and `.venv` are ignored.

## 1. Every original non-training suite

Copies are in §3.6. Training and foreign trees are in §8.

| Suite | Files | `def test_` | Runner, config | Last test commit | Repo HEAD |
|---|---|---|---|---|---|
| `xfarm/tests/` | 36 + `conftest.py` | 315 | pytest; `-m 'not slow'` | 2026-11-20 `5f7dfdc` (+1 untracked) | `ca4dafc`, v0.3.0-71 |
| `xfarm-cli/tests/` | 9 | 143 | pytest | 2026-11-08 `212ba51` | `72b2d16` |
| `GPU_Runner/tests/` | 13 | 164 | pytest, `testpaths = ["tests"]` | 2026-11-08 `63ea446d7` | `35a37363b` |
| `GPU_Runner/legacy/` | 2 | 66 | pytest, outside `testpaths` | 2026-11-07 | same |
| `stage2-policy/tests/` (+ `test_implementation.py`) | 4 (+1) | 12 (+3) | pytest, no config | 2026-11-20 `89f05d8` | `89f05d8` |
| `environments/tests/` | 15 | 144 | pytest | 2026-11-15 `bc72021` | `5dab05d`, v1.2.2-15 |
| `sim2real-bench/tests/` | 14 | 137 | pytest | 2026-12-06 `0b50094` | `1167c37` (envsuite 1.2.3) |
| `ops_kit/hil/tests/` | 34 + `conftest.py` | 313 | pytest, no config | 2026-12-06 `7e8e83d` (3 modified) | `bf6a910` |
| `isaac-policy-bench/tests/` | 8 | 96 | pytest, no config | 2026-12-05 `aec053d` | `841dd7e` |
| `isaac-policy-bench/scripts/*_test.py`, `core/wheel_test.py` | 4 | 5 | scripts; `obs_parity_test.py` is pytest-style | — | same |
| `sim2real_bench/test_s2r_*.py` | 2 | 6 | pytest | 2026-12-06 `11e4c18` | `11e4c18` |
| `dark/scripts/tests/` | 1 | 7 | pytest | 2026-12-06 `2c0aeb7` | `2c0aeb7` |
| `hybrid_gait/tests/` | 2 | 6 + 1 script | pytest + CLI script | 2026-11-16 `d36ca39` | `b467275` |
| `claude-supervisor-router/tests/` | 2 | 82 | `unittest` | 2026-11-13 `c239e66` | `1808b6c` |
| `benchmarks/site/test/*.test.mjs` | 3 | 13 `test(` | `node --test` via `scripts/run-tests.mjs` | 2026-11-07 `2b69e40` | `1e80e8a` |

Only `xfarm`, `environments`, `sim2real-bench`, `xfarm-cli` and `benchmarks` have CI (`.github/workflows/ci.yml`).

## 2. The four listed suites

### 2.1 `xfarm/tests/` — farm, queue, eval and ship

`pyproject.toml` sets `testpaths = ["tests"]`, marker `slow` ("real mjlab training (needs the starter kit +
assets)") and `addopts = "-m 'not slow'"`. That addopts produces the "1 deselected" in every chat count;
chat p169 left the source unconfirmed. The only `slow` test is `test_e2e_slow.py`, which also needs
`XFARM_E2E=1`, mjlab and envsuite.

`conftest.py` (130 lines) defines `repo` (a throwaway xfarm root with `XFARM_*`, `DHAV_ASSETS_DIR`,
`GITHUB_TOKEN` and `GH_TOKEN` cleared), `bare_remote` (a local bare git repo), `fake_envsuite` (a stub:
envsuite 1.2.2, suites v1–v1.2.2, `OBS_DIM 360`, `ACT_DIM 16`, writes `results.json`) and `code_repos` (an
envsuite clone tagged v1.2.2 plus an xfarm repo with a matching `uv.lock`). Helpers `make_results` /
`make_run` build results over the 16 v1.1 scenarios. The suite has 18 `@pytest.fixture` definitions.
Files using `importorskip`: torch 9, mjlab 2, envsuite 2, requests 1, rsl_rl 1.

| Group | Files (`def test_`, collected where different) | Covers |
|---|---|---|
| Queue, pool, compute | `test_pool` 7, `test_queue` 5, `test_worker` 5, `test_runners` 4, `test_starter_check` 9, `test_local_specs` 19/31, `test_os_agnostic` 13/23, `test_codepack` 10, `test_pipeline_fixes` 21, `test_split` 13, `test_logs` 19, `test_nan_guard` 11 | Encrypted pool, atomic claim races, Kaggle/Colab/PARAM runners, starter-dataset visibility, local spec gate, OS-simulated helpers, code shipped as archive (no GitHub on Kaggle/Colab/PARAM), submit/fetch/retry fixes, train/eval split, live Kaggle SSE logs, NaN/Inf guard |
| Eval and boards | `test_eval_isolation` 19/22, `test_combined` 7, `test_farm_board` 8, `test_speed_board` 11, `test_publish` 4, `test_publish_sync` 5, `test_orgcheck` 8, `test_render` 8 | Eval in a subprocess (segfault, video timeout, EGL → OSMesa → no video), combined robust table checked against hand calculations, provenance per board row, concurrent publishers, organiser sweep (unscored), on-demand videos |
| Suite pins | `test_v11` 12, `test_v12` 10, `test_v121` 6/8 | Suite v1.1 / v1.2 / v1.2.1 rules, export, `final.pt`, `vx_max 5.0`, standing history init |
| Ship and deploy | `test_ship` 21, `test_deploy_wrap` 3 | `xfarm ship` organiser `submission/`; governor, slew and CPG clock inside the exported policy |
| CLI, docs, intake | `test_cli_config` 7, `test_instr` 4, `test_intake` 21 | Config layers, `INSTR.md` lists every command, `train_card.yaml` intake and graphs |
| Training-side (D19-leaning) | `test_cat` 2, `test_custom_train` 3, `test_gate_terms` 3, `test_slew` 3, `test_terrain_warm` 2, `test_realism` 2, `test_speed_fixes` 9, `test_e2e_slow` 1 | CaT termination, custom `train()` hook, gate terms, training-time wheel slew, terrain warm start, section-7 randomisation, reward/flag fixes, real CPU train |

`test_speed_fixes.py` (853 lines, untracked) tests reward terms and env flags of `xfarm/experiments/t18-speed-fixes/code`,
including a 40-step bit-identical trajectory against `GPU_Runner/release-src/train-t18-bt-20261116-124936/experiments/t18-bt`.

CI runs on Ubuntu, macOS and Windows with Python 3.12 and 3.13. It installs `pyyaml cryptography pytest
numpy` and CPU torch, then runs `pytest -q -rs`. It does not install matplotlib, mjlab or envsuite. The two
graph tests in `test_intake.py` (lines 166, 176, through `xfarm/trainplots.py`) are the only ones that
reach matplotlib, which fits chat p205 ("2 tests fail with CI's install line").

### 2.2 `xfarm-cli/tests/` — team CLI

`test_bootstrap` 8 and `test_repos` 8 clone and find the five repos at their tested commits and never change
an existing one. `test_cli` 14 and `test_doctor` 6 check missing tools, repos and GitHub access, and the
no-argument menu. `test_module_train` 31 estimates run time from measured points and queue wait.
`test_module_simulate` 29 covers gamepad commands in real units, a controlled delay and failing NaN actions.
`test_module_test` 18 covers farm selection and the screen job before the score. `test_module_ship` 21: any
fall fails and top speed comes from standing runs. `test_module_collisions` 8: self-collision is reported
but never changes the exit code. The suite has 4 fixtures and uses `importorskip` for torch and pygame. CI
runs on three OSes: `pip install -e . pytest torch` (CPU), then `pytest -q`.

### 2.3 `GPU_Runner/tests/` — PARAM Rudra / A100 job runner

No servers, GPUs or network are needed. `test_runner` 34 replays outputs "copied from the real servers".
`test_ssh_pool` 18 uses a fake `ssh` that "behaves like Rudra" (refused or timed-out logins, different login
nodes). `test_submission_recovery` 11 runs fake `sbatch`/`squeue`/`sacct` in real bash and drops the
connection before or after a command; a job must never be lost or submitted twice. `test_transport` 20
covers the bridge on the A100 without SSH, restarts and rejected pushes; one test needs `flock` and
`setsid`. The rest: status board (`test_bench` 10), health states (`test_health` 12), CPU jobs (`test_cpu`
2, `test_cpu_jobs` 13), memory fit base + per bot (`test_defaults` 17), requested server (4), card submits
racing bridge pushes (`test_submit` 4, `test_submit_concurrency` 3), one or both Rudra GPUs (`test_two_gpus`
16, 2 parametrised).

`GPU_Runner/legacy/test_param.py` (65 tests, 1,543 lines) is the older PARAM queue suite: cards, SLURM
parsing, a dispatcher on a fake cluster, and a bridge against a local remote. It moved to `legacy/` on 7 Nov
and is outside `testpaths`, so plain `pytest` does not run it. `legacy/test_dev_eval.py` targets
`release-src/ft-heading/dev_eval.py` (UTM map tile matching). That file is absent and is not xTerra.

### 2.4 `stage2-policy/tests/` — Stage 2 guesser (learned state estimator)

The guesser infers 18 privileged variables from 60-number histories and is trained with Gaussian NLL
outside the RL reward (`README.md`). Tests need torch and numpy only. Non-training:
`test_calibration_metrics` 2 (calibration and metrics) and `test_differential_odometry` 3 (wheel odometry,
FIR stride notch filter). Estimator model/training: `test_encoders_and_layouts` 4 (history encoders,
`step_major` ↔ `term_major`), `test_gaussian_nll_loss` 3 (NLL loss, head bounds) and the script
`../test_implementation.py` 3 (encoder depths 6/25/50). That script is byte-identical (`a52aa10f4f2e`) in
five `GPU_Runner/release-src/s2-*/stage2/` folders.

## 3. Non-training suites missing from the inventory

### 3.1 `environments/tests/` — envsuite (dhav-envsuite 1.2.2)

| File | `def test_` / collected | Covers |
|---|---|---|
| `test_api.py` | 12 | Version, scenarios, contract dims, TorchScript/ONNX loaders, `evaluate` schema |
| `test_smoke.py` | 5 / 85 | Frozen manifests (v1 10 envs, v1.1 16, v1.2 21); every env loads and steps (needs robot assets) |
| `test_v11.py`, `test_v12.py`, `test_v121.py`, `test_v122.py` | 14/19, 10, 14/15, 4 | Per-suite rules: hardware limits, RC, dash, stand push, 50 Hz, stress, `vx_max 5.0`, wheel curve |
| `test_farms.py`, `test_farm_tools.py`, `test_xterra.py` | 15, 15, 8/10 | Farm folders, add/lock/re-score, `hard_stop_flat` and `cross_slope_5deg` digests |
| `test_scoring_md.py`, `test_speed_scoring.py` | 16/22, 11 | Formula block in `.md` is what runs; `farm_speed` scoring_v2 |
| `test_eval_speed.py`, `test_gpu_screen.py`, `test_os_agnostic.py` | 4, 7, 6/15 | Deadlines, worker/serial parity, bot split, GL backend per OS |
| `test_mjlab_adapter.py` | 3 | Terrain through mjlab's `TerrainGenerator` (skipped without mjlab) |

Asset-dependent tests skip without `DHAV_ASSETS_DIR`. `test_scoring_md.py` skips unless the `benchmarks`
repo sits beside this one. CI runs three OSes × Python 3.10–3.13: `uv sync --locked --extra dev`, then
`pytest -q -rs`.

### 3.2 `sim2real-bench/tests/` — envsuite fork 1.2.3, measured plant

`test_eval_speed`, `test_mjlab_adapter` and `test_os_agnostic` are byte-identical to `environments`;
`test_api`, `test_smoke` and `test_v11`–`test_v122` are modified forks with the same counts. New:
`test_plant` 12 (v1.2.3 measured plant: P50 legs, 14 N·m / 34 rad/s wheel), `test_real_bench` 18
(hardware-readiness benchmark), `test_realism` 19 (off by default, deterministic, every factor acts),
`test_judge` 8 (`envsuite judge` verdict), `test_viz` 8 (ideal-vs-real graphs). `importorskip`: matplotlib
(`test_judge`, `test_viz`), torch/onnx/onnxruntime (`test_api`), mjlab.

### 3.3 `ops_kit/hil/tests/` — HIL rig, onboard loop, plant layers (313 tests)

`conftest.py` adds `ops_kit/hil`, `dark/scripts`, `ops_kit/bench`, `ops_kit/rpi4` and `sim2real_bench` to
`sys.path`. Its `local_pi` fixture starts `onboard.py` on 127.0.0.1 with `dark/submission/final.pt`
(present, 3,970,560 bytes) on two free UDP ports. It waits up to 60 s for "listening". The suite therefore
runs only inside the full xTerra tree. Six files call `importorskip("mujoco")`.

| Group | Files (`def test_`) | Covers |
|---|---|---|
| Pi loop and timing | `test_wire` 10, `test_onboard_loop` 13, `test_tick_cache` 1, `test_pacing` 12, `test_latency_breakdown` 10, `test_runtime` 7, `test_hwload` 4, `test_controller` 7 | Wire protocol, onboard loopback, idempotent ticks, sim-clock pacing, latency ledger, Pi checks, CAN/IMU/RC load daemons, controller = sim2sim replay |
| Body and plant | `test_body_smoke` 3, `test_envworld` 5, `test_envelope` 19, `test_hardware_limits` 14, `test_rolling_resistance` 12, `test_surfaces` 6, `test_world_events` 9, `test_track_merge` 3, `test_rz_adapter` 5 | Headless walk end to end, brake models, kp/torque derate, single rolling-resistance model, eval-day surfaces, payload/push/slope |
| Sensors and commands | `test_sensors` 22, `test_rclink` 6, `test_joystick` 3, `test_realism` 6, `test_s2r_hil` 9, `test_s2r_overrides` 4 | Noise inside deploy ranges, 11-bit RC frames after RF latency, realism presets, s2r dropouts |
| Catalog, gates, scoring | `test_catalog` 12, `test_catalog_stages` 8, `test_hil_factors` 13, `test_hil_factors_part_b` 22, `test_physical_limits` 11, `test_gates_cockpit` 9, `test_randomize` 4, `test_scoring` 15, `test_hil_cli` 12, `test_official_hil` 9, `test_organizer_parity` 8 | Case catalog and seven-stage ladder, factor registry, stress-vs-verdict, Wilson gate (N ≥ 16, lower bound ≥ 0.8), CLI dry runs, published endpoints |

`test_latency_breakdown.py` encodes the workspace latency rule. Its replies are synthetic inputs, not
measurements: 5 ms compute, 6 ms Pi dwell and a 30 ms round trip, under `--delay-from pi`. It asserts:

```
applied median 10.0 ms = REAL 6.0 (compute 5.0 + Pi I/O 1.0) + MODEL 4.0 (CAN 2.0 + wait for 5 ms motor frame 2.0) + RIG 0.0
RIG Ethernet + Mac 24.0 ms: measured, not applied ("no rig latency reached the simulated robot")
```

In `rtt` mode the same 24 ms is applied, and the report must print "RIG LATENCY REACHED THE SIMULATED
ROBOT". Each slow tick is put down to `pi_compute`, `pi_io`, `model` or `rig`. Drops are split into held by
the rig, Pi late, and never answered. Three test files have uncommitted edits: `test_physical_limits.py`,
`test_realism.py`, `test_s2r_hil.py`.

### 3.4 `isaac-policy-bench/tests/` (96) and scripts

`test_environment` 33 (terrain, surface field, drag, mud, battery, thermal; laptop only), `test_core` 23
(robot YAML, configs, P50 curve, limits), `test_benchmark` 9 (one-factor profiles), `test_field_usd` 8 (dash
track exactly 100 m, colliders), `test_deployment_fixes` 7, `test_recorder` 7 (flag file, localhost HTTP
trigger), `test_vast` 5 (renting needs an explicit `y`, price shown first, secrets never echoed),
`test_rolling` 4 (analytic = MuJoCo condim 6 = explicit axle drag). `importorskip`: mujoco (7 calls in
`test_environment.py`), pxr (`test_environment.py`, `test_field_usd.py`). Scripts: `obs_parity_test.py` (5)
checks observation/action/actuator parity to 1e-5 on the laptop; `pd_hold_test.py` and
`isaac_rolling_test.py` run only in Isaac Sim; `core/wheel_test.py` is the reference for `test_rolling`.

### 3.5 Small suites

| Path | Tests | Covers |
|---|---|---|
| `sim2real_bench/test_s2r_plant.py`, `test_s2r_slope_imu.py` | 3 + 3 | Measured motors of a sim2real run; slope benches keep gravity world-down and IMU = body quaternion |
| `dark/scripts/tests/test_actuator_curve.py` | 7 | Leg limits follow the organiser P50 curve, mirrored (the D01 fixtures) |
| `hybrid_gait/tests/test_handwritten_layer.py` | 6 | Forward remap/cap, input guards, yaw hold, heading rate of the non-learned layer inside the submitted TorchScript |
| `hybrid_gait/tests/test_module_guards.py` | script | `python … <final.pt> [cap]`: two copies of the real module must match when commands differ only beyond a guard |
| `claude-supervisor-router/tests/` | 55 + 27 | Claude Code hook exit codes (0 allow, 2 block); LiteLLM `pool_guard.py` and gateway configs |
| `benchmarks/site/test/` | 6 + 5 + 2 | Auth (token, cookie, CIDR allowlist), CSV/board build, submit refuses without password |

### 3.6 Copies (non-training, not current)

| Copy | Files / tests | Relation |
|---|---|---|
| `saipipeline1/farm_suite/environments_latest/tests/` | 12 / 110 | 10 files byte-identical to `environments`; older `test_farms` and `test_smoke`; no `test_farm_tools`, `test_speed_scoring`, `test_xterra` |
| `xfarm/experiments/stride-single-v4-6h/bundle/farm_suite/environments_latest/tests/` | 13 / 123 | As above, plus an older `test_farm_tools` (13 tests) |
| `dark/hybrid_gait/tests/`, `ops_kit/runs/org_shadow/hybrid_gait/tests/` | 2 / 6 each | Byte-identical to `hybrid_gait/tests` (`68e74306dcd8`, `a6c91d01ce83`) |
| `part_train/tests/` | 3 / 16 | Same handwritten-layer test; `test_module_guards` variant (default cap 8.0, 1 test); `test_speed_fixes` with retargeted paths (`6a262b8251d6`) |
| `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/s2r_bench/test_plant.py` (+ `diag/clip_test.py`) | 1 / 6 | Older s2r plant test (`c7b2aa5ed9e3`); the clip script asks whether the stale ±45 rad/s wheel clip still matters |

## 4. Regression fixtures with physical numbers

| Value | Meaning | Test files |
|---|---|---|
| 13.834 N·m at 20 rad/s; 27.668 N·m knee at 10 rad/s, both signs | P50 drive = brake (D01) | `dark/scripts/tests/test_actuator_curve.py`, `deep/tests/data/test_actuator_braking.py`, `deep_arch/tests/data/test_actuator_braking.py` (same bytes, `d9fa5bb897d1`) |
| 38.71 / 77.42 N·m plateaus; zero torque 24.3349 / 12.1674 rad/s | P50 envelope | `test_actuator_curve.py`, `sim2real_bench/test_s2r_plant.py`, `sim2real-bench/tests/test_plant.py`, `isaac-policy-bench/tests/test_core.py` |
| 16.76 N·m at 19 rad/s | P50 droop | `sim2real-bench/tests/test_plant.py`, `ops_kit/hil/tests/test_envelope.py` |
| 0.6 × 38.71 / 0.6 × 77.42; brk60 23.23 N·m | Continuous derate (assumed); brake cap | `ops_kit/hil/tests/test_hardware_limits.py`, `test_envelope.py` |
| Wheel 14.0 N·m stall, no-load 34 rad/s (v1.2.3) | Measured plant | `sim2real-bench/tests/test_plant.py`, `sim2real_bench/test_s2r_plant.py`; `test_envelope.py` derates to 34 × 0.85 and 14 × 0.6 |
| Wheel no-load 45 rad/s kept, targets capped at 40 rad/s; free spin 40.0 (v1.2.2) vs 35.9 (v1.2.1); 3.14 vs 1.79 N·m left at 3 m/s | envsuite v1.2.2 wheel law | `environments/tests/test_v122.py` and fork; `HW_VELOCITY_RADS = (19.0, 19.0, 9.5, 40.0)` in `envsuite/suites.py` |
| Strength 0.72 (0.9 V × 0.8 kt); sag 0.765 (0.85 × 0.9) | Supply and motor scaling | `sim2real-bench/tests/test_plant.py` |
| 5.54 m/s = 100 points, no cap | `farm_speed` scoring_v2 | `environments/tests/test_speed_scoring.py` |
| 22.914 kg; wheel r 0.086 m | Body, wheel | `isaac-policy-bench/tests/test_environment.py`, `test_v122.py`, `test_plant.py` |
| Dash track 100 m | Isaac field | `isaac-policy-bench/tests/test_field_usd.py` |

The wheel no-load speed differs by suite: 45 rad/s (deploy, v1.2.2), 40 rad/s (v1.2.2 hardware cap), 34 rad/s
(v1.2.3 measured plant, sim2real benches). D01 gives 33–35 rad/s as the later hardware number.

## 5. Collection run in this audit

The audit used only project-local venvs, installed nothing and ran no tests.

| Suite | Venv | Result |
|---|---|---|
| `environments` | `.venv` (mujoco yes; mjlab, torch, onnx no) | **244 collected** in 0.57 s; `test_mjlab_adapter.py` (3) skipped at import; 247 defined |
| `xfarm` | `.venv` (mjlab, torch, rsl_rl, envsuite, requests, matplotlib yes), `PYTHONPATH=.:../environments` | **341/342 collected (1 deselected)** in 2.61 s; no collection errors |
| `xfarm-cli` | `.venv` without pytest | not collected |
| All others | no project venv | not collected here; root `.venv` / `.mujoco-venv` deliberately not used |
| `ops_kit/hil` (run in the D06 audit, `.mujoco-venv`) | working tree, 6 Dec | **328 collected, 326 passed, 2 failed** (202 s): `test_hil_cli.py::test_g6_delay_is_a_model_fixed_delay` and `test_track_merge.py::test_merged_world_matches_reference_when_flags_are_off`, both caused by the uncommitted 20 ms command-to-motor floor in `physical_limits.py` (D06 §3). Docs claim 310 passed |

## 6. Conversation-log test files

| Entry (`# conv`) | Exists? | Where, current count |
|---|---|---|
| `tests/test_v11.py` | yes, two different files | `xfarm/tests` 12; `environments/tests` 14 (19 collected); copies §3.6, fork in `sim2real-bench` |
| `tests/test_v12.py` | yes, two | `xfarm/tests` 10; `environments/tests` 10. The p122/p124 run (3 failed, 99 passed, 1 skipped, 1 deselected) was xfarm's. The failures were `test_tilt_termination`, `test_section7_layer` and `test_apply_experiment_payload_off_and_report`. Cause: mjlab missing from the venv (p123), then Homebrew Python 3.11 pytest (p125). Not a code fault |
| `tests/test_v121.py` | yes, two | `xfarm/tests` 6 (8 collected); `environments/tests` 14 (15). Added in envsuite 1.2.1 (p92) |
| `tests/test_smoke.py` | yes | `environments/tests` 5 (85 collected) + fork + copies (p22, p26; merge clash p164). `deep_arch/tests/s4/test_smoke.py` is unrelated |
| `tests/test_api.py` | yes | `environments/tests` 12 + fork + copies (p26) |
| `tests/test_ship.py`, `test_nan_guard.py`, `test_logs.py`, `test_local_specs.py` + `test_instr.py` | yes, `xfarm/tests` only | 21, 11, 19, 31 + 4 collected. Chat: p186 "21 new", p169 11, p175 19, p162 "35 of the new tests" — all match |
| `tests/test_eval_isolation.py`, `test_codepack.py` | yes, `xfarm/tests` | 19 (22 collected), chat p101 says 20; 10 (p163 patch list) |
| `tests/test_speed_fixes.py`, `xfarm/tests/test_speed_fixes.py` | yes, untracked | `xfarm/tests` 9; fork `part_train/tests` 9. Training-only (§2.1). p231, p246 |
| `tests/test_mjlab_adapter.py` | yes | `environments/tests` 3, skipped without mjlab; identical in `sim2real-bench` and the copies (p22, p26) |
| `hybrid_gait/tests/test_handwritten_layer.py` | yes | 6; four identical copies. Chat p231 reports "13/13 passed" for this file plus `xfarm/tests/test_speed_fixes.py`; the current files hold 6 + 9 = 15 |
| `hybrid_gait/tests/test_module_guards.py` | yes | Script. Chat p231: `… hybrid_gait/submission/final.pt 8.0: ALL OK (max \|diff\| = 0.00e+00)` |
| `conftest.py` | no ROOT-level file | `xfarm/tests/conftest.py` (p28 "8 test modules + conftest"; p163), `ops_kit/hil/tests/conftest.py` |

## 7. Chat-cited suite counts versus now

All chat figures are claims. They come from different machines and extras (mjlab, torch, robot assets),
so they do not rise steadily.

| Suite | Chat (page: passed + skipped) | Now |
|---|---|---|
| `environments` | p22–23 v1.0: 23 + 1, 33 with mjlab; p57 v1.1 `162c39f`: 84 with assets; p61 v1.1.0 `6518bfe`: 64 + 3; p72 v1.2 box: 157; p75 v1.2.0 `c55f6b8`: 116 + 3; p92/p101 v1.2.1 `33af338`: 164 + 1; p113 `dcc234d`: 165; p111–120: 177 + 1; p150: 83; p156: 182; p159: 139 + 58 (15 new OS tests) | 144 functions, 244 collected + 3 skipped |
| `xfarm` (+1 deselected each) | p28 v0.1.0: 27; p58/p61 v0.2.0: 39; p70: 51; p72/p75 v0.3.0: 69; p99–100: 97; p111: 110 (8 orgcheck, 3 custom trainer, 2 orgcheck-in-execute); p133/p150: 115; p156: 144; p159: 167 full / 151 + 9 CI; p162: 202 / 186 + 9; p164–165: 207; p169–170: 218 full on macOS / 202 + 9 CI; p175: 237 / 219 + 11; p184: 250; p186–187: 271 full / 252 + 12 CI | 315 functions, 342 collected (341 + 1 deselected); 333 without the untracked file |
| `benchmarks` site | p142, p162: 10 | 13 `test(` in the local copy (8 Nov, `1e80e8a`) |
| others | none cited | §1 |

The inventory note "environments 64 / 84 / 116 / 165; xfarm 97, then 115, then 218 on macOS" is a subset of
these figures. Current xfarm is 71 tests above the last chat figure (271, p187).

## 8. Training, dual-use and foreign test trees (not D16)

| Tree | Files / `def test_` | Why |
|---|---|---|
| `pulsar-design/pipeline/tests/` + `GPU_Runner/release-src/pulsar-s2-s3/pipeline/tests/` | 11 + 11, script-style | Guesser/nets/trainer checks; the copies match except `test_nets.py` → D19 |
| `GPU_Runner/release-src/` (rma6 ×3, rarl-mk7 ×2, pulsar_policy, pulsar pipeline copy, s2-* `recurrent/scripts` and `stage2` ×5, sprint ×8, dhav-r6-s-f12, speedv9) | 62 test files / 173 | Training release snapshots → D19 |
| Repeated training tests | rma6 `test_phase.py` ×5 (`490a18603c43`, 6 each); sprint `test_recovery.py` ×11 (`843140ce64f9`, 7 each); `test_brake_ref.py` ×4 (`746f6e02b298`, script); `training_envs/test_knee_safety.py` ×4 (`772cf594e387`, 3 each) | Gait phase, recovery schedule, `mdp/brake.py` rewards, `sf28/train/knee_safety.py` → D19 |
| `dark-horse/tests/` | 2 scripts | CPG math; exported module = training env + actor → D19 |
| `xfarm/tests/test_speed_fixes.py`, `part_train/tests/test_speed_fixes.py` | 9 each | Reward/flag fixes → D19 |
| `deep/tests/` (77 files, 253), `deep_arch/tests/` (120, 559), `deep_arch/deep/s4/checkpoint_test.py` | — | Estimator and S4 policy pipeline → D20. Non-training parts: `data/test_actuator_braking.py`, `standard_report/`, `infra/`, `s0/` |
| `go1_velocity_rl/mujoco_menagerie/python/tests`, `…/test` | 10 / 40 | Vendor DeepMind Menagerie |
| `.claude/worktrees/hil-sim2real-rpi4-benchmarks-a8e48b/KADO_ES_UNIHELP/codebase/tests/` | 21 / 211 | UniHelp IIT Patna campus assistant; not xTerra |
| `claude-supervisor-router/harness/golden-tasks/*` | 6 / 21 | Deliberately broken toy repos for the router harness |

## 9. Consequences

- **Nothing here shows the robot works.** No CI job runs physics or checks Pi timing, torque-time, actor
  size or wheel kd (chat p205). The HIL and plant suites test the rig's own accounting, and they need the
  full xTerra tree plus `dark/submission/final.pt`.
- **Run each suite from where it expects to sit.** `xfarm` needs `PYTHONPATH=.:../environments`.
  `ops_kit/hil` reaches into `dark/scripts`, `ops_kit/bench`, `ops_kit/rpi4` and `sim2real_bench`. xfarm's
  `test_speed_fixes.py` needs `GPU_Runner/release-src/train-t18-bt-…`. `test_scoring_md.py` needs `benchmarks`.
- **Missing optional dependencies cause silent skips.** CI lacks mjlab, envsuite and assets. At the last
  chat count (p186) the CI venv passed 252 of xfarm's 271 tests and skipped 12. A Homebrew pytest outside
  the venv caused the three false failures on p122/p124.
- **Check which wheel no-load speed a pass used.** It is 45, 40 or 34 rad/s depending on the suite.
- **`test_latency_breakdown.py` is the reference for the REAL/MODEL/RIG split.** Its inputs are synthetic.
  It proves only that no RIG part reaches the simulated robot in `pi` and `fixed` modes.
- **xfarm's `test_speed_fixes.py` is untracked.** Its 9 tests are missing from every clone.

## 10. Corrections to D16 membership

| Entry | Problem | Moved to |
|---|---|---|
| `stage2-policy/tests/` | Dual-use: the NLL-loss and encoder tests cover estimator training; the odometry and calibration tests do not | Keep in D16; flag D20 |
| `tests/test_speed_fixes.py`, `xfarm/tests/test_speed_fixes.py` (conv) | Training reward/flag tests; untracked | D19 (reference) |
| `conftest.py` (conv) | No ROOT-level file | Keep, as `xfarm/tests/conftest.py` |
| `hybrid_gait/tests/*` (conv) | D19 calls `dark/hybrid_gait/tactics/handwritten_layer.py` a "training-time gait switch". Its docstring says it is the non-learned layer inside the submitted TorchScript | Keep in D16; the D19 note is wrong |
| Add: `environments/tests/`, `sim2real-bench/tests/`, `ops_kit/hil/tests/`, `isaac-policy-bench/tests/` (+ `scripts/*_test.py`, `core/wheel_test.py`), `sim2real_bench/test_s2r_*.py`, `dark/scripts/tests/`, `hybrid_gait/tests/`, `claude-supervisor-router/tests/`, `benchmarks/site/test/`, `GPU_Runner/legacy/test_param.py` | Non-training suites missing from the inventory | D16 |
| Add as copies: both `environments_latest/tests/` snapshots, `dark/hybrid_gait/tests/`, `ops_kit/runs/org_shadow/hybrid_gait/tests/`, `light-matter/…/s2r_bench/test_plant.py` | Snapshot duplicates | D16 (copies) |
| Training trees in §8; `deep/tests/`, `deep_arch/tests/` | Training-only; dual-use pipeline | D19; D20 |
| `GPU_Runner/legacy/test_dev_eval.py`, UniHelp tests, Menagerie tests, router golden tasks | Not xTerra, or vendor | Exclude |

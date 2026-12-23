# D16 TLDR — Tests (non-training)

Source: `D16_tests_writeup.md`. Only `environments` and `xfarm` were collected here; the only executed suite is
`ops_kit/hil` (D06 audit: 326/328 pass). Every other pass/fail count is a chat claim.

## Scope

| Item | Count |
|---|---|
| `tests/` directories / `test_*.py`, `*_test.py`, `conftest.py` files in ROOT | 35 / 513 |
| Original non-training Python test files | 142, holding **1,491** test functions |
| Also in those suites | 2 conftests, 5 script-style files, 3 Node files with 13 tests |
| Counting rule | `rg -c '^\s*(async\s+)?def test_'`; "collected" adds parametrize expansion; hashes are SHA-256 prefixes |

## Original non-training suites

Only `xfarm`, `environments`, `sim2real-bench`, `xfarm-cli` and `benchmarks` have CI.

| Suite | Files | `def test_` | Runner | Last test commit / HEAD |
|---|---|---|---|---|
| `xfarm/tests/` | 36 + conftest | 315 (342 collected) | pytest, `-m 'not slow'` | 2026-11-20 `5f7dfdc` (+1 untracked) / `ca4dafc` v0.3.0-71 |
| `xfarm-cli/tests/` | 9 | 143 | pytest | 2026-11-08 `212ba51` / `72b2d16` |
| `GPU_Runner/tests/` | 13 | 164 | pytest | 2026-11-08 `63ea446d7` / `35a37363b` |
| `GPU_Runner/legacy/` | 2 | 66 | outside `testpaths` | 2026-11-07 |
| `stage2-policy/tests/` (+ `test_implementation.py`) | 4 (+1) | 12 (+3) | pytest | 2026-11-20 `89f05d8` |
| `environments/tests/` | 15 | 144 (244 collected + 3 skipped) | pytest | 2026-11-15 `bc72021` / `5dab05d` v1.2.2-15 |
| `sim2real-bench/tests/` | 14 | 137 | pytest | 2026-12-06 `0b50094` / `1167c37` (envsuite 1.2.3) |
| `ops_kit/hil/tests/` | 34 + conftest | 313 | pytest | 2026-12-06 `7e8e83d` / `bf6a910`; 3 files modified |
| `isaac-policy-bench/tests/` (+ 4 scripts) | 8 | 96 (+5) | pytest | 2026-12-05 `aec053d` / `841dd7e` |
| `sim2real_bench/test_s2r_*.py` | 2 | 6 | pytest | 2026-12-06 `11e4c18` |
| `dark/scripts/tests/` | 1 | 7 | pytest | 2026-12-06 `2c0aeb7` |
| `hybrid_gait/tests/` | 2 | 6 + 1 script | pytest + CLI | 2026-11-16 `d36ca39` / `b467275` |
| `claude-supervisor-router/tests/` | 2 | 82 | `unittest` | 2026-11-13 `c239e66` / `1808b6c` |
| `benchmarks/site/test/` | 3 | 13 | `node --test` | 2026-11-07 `2b69e40` / `1e80e8a` |

## Per-file counts and needs

Numbers are `def test_` / collected, where they differ.

| Suite, group | Files | Needs, notes |
|---|---|---|
| xfarm queue, pool, compute | pool 7, queue 5, worker 5, runners 4, starter_check 9, local_specs 19/31, os_agnostic 13/23, codepack 10, pipeline_fixes 21, split 13, logs 19, nan_guard 11 | `PYTHONPATH=.:../environments`; 18 fixtures; `importorskip` torch 9 files, mjlab 2, envsuite 2, requests 1, rsl_rl 1 |
| xfarm eval, boards | eval_isolation 19/22, combined 7, farm_board 8, speed_board 11, publish 4, publish_sync 5, orgcheck 8, render 8 | Eval in subprocess (EGL → OSMesa → no video) |
| xfarm pins, ship, CLI | v11 12, v12 10, v121 6/8; ship 21, deploy_wrap 3; cli_config 7, instr 4, intake 21 | CI: 3 OSes × py3.12/3.13, no matplotlib/mjlab/envsuite; 2 `test_intake` graph tests hit matplotlib (p205) |
| xfarm training-side | cat 2, custom_train 3, gate_terms 3, slew 3, terrain_warm 2, realism 2, speed_fixes 9, e2e_slow 1 (`slow`, `XFARM_E2E=1`) | D19-leaning |
| `xfarm-cli` | bootstrap 8, repos 8, cli 14, doctor 6, module_train 31, module_simulate 29, module_test 18, module_ship 21, module_collisions 8 | 4 fixtures; torch, pygame skip; CI `pip install -e . pytest torch` |
| `GPU_Runner` | runner 34, ssh_pool 18, submission_recovery 11, transport 20, bench 10, health 12, cpu 2, cpu_jobs 13, defaults 17, requested_server 4, submit 4, submit_concurrency 3, two_gpus 16 (2 parametrised) | No servers/GPU/network; 1 transport test needs `flock` + `setsid` |
| `GPU_Runner/legacy` | test_param 65 (1,543 lines), test_dev_eval 1 | dev_eval target absent, not xTerra |
| `stage2-policy` | calibration_metrics 2, differential_odometry 3 (non-training); encoders_and_layouts 4, gaussian_nll_loss 3, test_implementation 3 (estimator) | torch, numpy; `test_implementation` ×5 in `release-src/s2-*` (`a52aa10f4f2e`) |
| `environments` | api 12, smoke 5/85, v11 14/19, v12 10, v121 14/15, v122 4, farms 15, farm_tools 15, xterra 8/10, scoring_md 16/22, speed_scoring 11, eval_speed 4, gpu_screen 7, os_agnostic 6/15, mjlab_adapter 3 | `DHAV_ASSETS_DIR`; scoring_md needs `benchmarks` beside; manifests v1 10, v1.1 16, v1.2 21 envs; CI 3 OSes × py3.10–3.13 |
| `sim2real-bench` | Identical: eval_speed, mjlab_adapter, os_agnostic. Forked: api, smoke, v11–v122. New: plant 12, real_bench 18, realism 19, judge 8, viz 8 | matplotlib (judge, viz), torch/onnx/onnxruntime (api), mjlab |
| HIL Pi loop, timing | wire 10, onboard_loop 13, tick_cache 1, pacing 12, latency_breakdown 10, runtime 7, hwload 4, controller 7 | `local_pi`: `onboard.py` on 127.0.0.1, `final.pt` (3,970,560 B), 2 UDP ports, ≤ 60 s |
| HIL body, plant | body_smoke 3, envworld 5, envelope 19, hardware_limits 14, rolling_resistance 12, surfaces 6, world_events 9, track_merge 3, rz_adapter 5 | mujoco in 6 files; needs `dark/scripts`, `ops_kit/bench`, `ops_kit/rpi4`, `sim2real_bench` |
| HIL sensors, commands | sensors 22, rclink 6, joystick 3, realism 6, s2r_hil 9, s2r_overrides 4 | Modified: physical_limits, realism, s2r_hil |
| HIL catalog, gates | catalog 12, catalog_stages 8, hil_factors 13, part_b 22, physical_limits 11, gates_cockpit 9, randomize 4, scoring 15, hil_cli 12, official_hil 9, organizer_parity 8 | Wilson gate N ≥ 16, lower bound ≥ 0.8 |
| `isaac-policy-bench` | environment 33, core 23, benchmark 9, field_usd 8, deployment_fixes 7, recorder 7, vast 5, rolling 4; scripts obs_parity_test 5 (1e-5), pd_hold_test, isaac_rolling_test (Isaac Sim only), core/wheel_test | mujoco (7 calls), pxr |
| Small suites | s2r_plant 3 + slope_imu 3; actuator_curve 7; handwritten_layer 6 + module_guards script; router 55 + 27 (hook exits 0/2, pool guard); site 6 + 5 + 2 | — |

## Latency test (synthetic inputs, not measurements)

`test_latency_breakdown.py`, `--delay-from pi`, replies: 5 ms compute, 6 ms Pi dwell, 30 ms round trip.

```
applied median 10.0 ms = REAL 6.0 (compute 5.0 + Pi I/O 1.0) + MODEL 4.0 (CAN 2.0 + wait for 5 ms motor frame 2.0) + RIG 0.0
RIG Ethernet + Mac 24.0 ms: measured, not applied
```

| Mode | Did RIG reach the simulated robot? |
|---|---|
| `pi`, `fixed` | No (asserted) |
| `rtt` | Yes, 24 ms; report must print "RIG LATENCY REACHED THE SIMULATED ROBOT" |

Slow ticks: `pi_compute` / `pi_io` / `model` / `rig`. Drops: held by rig, Pi late, never answered.

## Physical regression fixtures

| Value | Files |
|---|---|
| 13.834 N·m at 20 rad/s; knee 27.668 N·m at 10 rad/s, both signs | `dark/scripts/tests/test_actuator_curve.py`, `deep/` and `deep_arch/tests/data/test_actuator_braking.py` (`d9fa5bb897d1`) |
| 38.71 / 77.42 N·m; zero torque 24.3349 / 12.1674 rad/s | `test_actuator_curve.py`, `test_s2r_plant.py`, `sim2real-bench/tests/test_plant.py`, isaac `test_core.py` |
| 16.76 N·m at 19 rad/s (droop) | `sim2real-bench/tests/test_plant.py`, `ops_kit/hil/tests/test_envelope.py` |
| 0.6 × 38.71 / 0.6 × 77.42 (derate, assumed); brk60 23.23 N·m | `test_hardware_limits.py`, `test_envelope.py` |
| Wheel 14.0 N·m, no-load 34 rad/s (v1.2.3); envelope derate 34 × 0.85, 14 × 0.6 | `test_plant.py`, `test_s2r_plant.py`; `test_envelope.py` |
| No-load 45 kept, cap 40 rad/s; free spin 40.0 vs 35.9; 3.14 vs 1.79 N·m at 3 m/s | `environments/tests/test_v122.py`; `HW_VELOCITY_RADS = (19.0, 19.0, 9.5, 40.0)` |
| Strength 0.72 (0.9 V × 0.8 kt); sag 0.765 (0.85 × 0.9) | `sim2real-bench/tests/test_plant.py` |
| 5.54 m/s = 100 points, no cap; 22.914 kg; wheel r 0.086 m; dash 100 m | `test_speed_scoring.py`; isaac `test_environment.py`, `test_v122.py`, `test_plant.py`; `test_field_usd.py` |

Wheel no-load speed is 45 / 40 / 34 rad/s depending on suite; D01 gives 33–35 rad/s.

## Collection run (project venvs only, nothing installed)

| Suite | Result |
|---|---|
| `environments/.venv` (mujoco; no mjlab, torch, onnx) | 244 collected, 0.57 s; `test_mjlab_adapter.py` (3) skipped; 247 defined |
| `xfarm/.venv` (mjlab, torch, rsl_rl, envsuite, requests, matplotlib) | 341/342 collected, 1 deselected, 2.61 s, no errors |
| `xfarm-cli/.venv`; all others | no pytest / no project venv; not collected |
| `ops_kit/hil` (D06 audit, `.mujoco-venv`) | 328 collected, 326 pass, 2 fail (202 s), both from the uncommitted 20 ms floor (D06) |

## Conv-named files

| Entry | Status |
|---|---|
| `test_v11/v12/v121.py` | Two different files each: `xfarm` 12, 10, 6/8; `environments` 14/19, 10, 14/15 |
| p122/p124 failures (3 failed, 99 passed) | `test_tilt_termination`, `test_section7_layer`, `test_apply_experiment_payload_off_and_report`; venv lacked mjlab (p123), then Homebrew pytest (p125); not a code fault |
| `test_smoke`, `test_api`, `test_mjlab_adapter` | `environments` 5/85, 12, 3 + fork + copies |
| `test_ship`, `test_nan_guard`, `test_logs`, `test_local_specs` + `test_instr` | `xfarm` 21, 11, 19, 31 + 4: match chat |
| `test_eval_isolation`, `test_codepack` | `xfarm` 19/22 (chat p101: 20), 10 |
| `test_speed_fixes.py` (both entries) | `xfarm` 9, **untracked**; `part_train` fork 9; training-only |
| `hybrid_gait` handwritten_layer / module_guards | 6, four copies / script; chat p231 "13/13" vs 6 + 9 = 15 now; "ALL OK" at cap 8.0 |
| `conftest.py` | No ROOT file; `xfarm/tests/`, `ops_kit/hil/tests/` |

## Chat counts vs now (claims, mixed machines; not monotonic)

| Suite | Chat, page order | Now |
|---|---|---|
| `environments` | 23 + 1 / 33 → 84 → 64 + 3 → 157 → 116 + 3 → 164 + 1 → 165 → 177 + 1 → 83 → 182 → 139 + 58 | 244 + 3 skipped |
| `xfarm` | 27 → 39 → 51 → 69 → 97 → 110 → 115 → 144 → 167 → 202 → 207 → 218 → 237 → 250 → 271 (p187; CI 252 + 12) | 342 (333 tracked); +71 |
| `benchmarks` site | 10 | 13 |

## Copies and trees outside D16

| Tree | Files / tests | Home |
|---|---|---|
| `saipipeline1/…/environments_latest/tests`; `xfarm/experiments/stride-single-v4-6h/…/tests` | 12 / 110; 13 / 123 | D16 copies |
| `dark/hybrid_gait/tests`, `ops_kit/runs/org_shadow/hybrid_gait/tests`; `part_train/tests`; light-matter `test_plant.py` | 2 / 6 each; 3 / 16; 1 / 6 | D16 copies |
| Pulsar pipeline (11 + 11 scripts); `GPU_Runner/release-src` | 62 / 173 | D19 |
| rma6 `test_phase` ×5; sprint `test_recovery` ×11; `test_brake_ref` ×4; `test_knee_safety` ×4; `dark-horse` 2 scripts | 6, 7, script, 3 each | D19 |
| `deep/tests`; `deep_arch/tests` | 77 / 253; 120 / 559 | D20 |
| Menagerie; UniHelp (`.claude/worktrees/…`); router golden tasks | 10 / 40; 21 / 211; 6 / 21 | Exclude |

## Consequences

| Point | Detail |
|---|---|
| Nothing proves the robot works | No CI runs physics, Pi timing, torque-time, actor size or wheel kd (p205) |
| Run suites in place | xfarm `PYTHONPATH`; HIL paths + `final.pt`; speed_fixes needs `release-src/train-t18-bt-…`; scoring_md needs `benchmarks` |
| Silent skips | CI lacks mjlab, envsuite, assets |
| Check the wheel speed | 45 / 40 / 34 rad/s by suite |
| Latency reference | Synthetic; proves only no RIG in `pi` / `fixed` |
| Untracked | xfarm `test_speed_fixes.py` (9) missing from clones |

## D16 membership corrections

| Entry | Problem | Moved to |
|---|---|---|
| `stage2-policy/tests/` | Half estimator training | Keep; flag D20 |
| `test_speed_fixes.py` (conv, both) | Training; untracked | D19 |
| `conftest.py` (conv) | No ROOT file | `xfarm/tests/conftest.py` |
| `hybrid_gait/tests/*` | D19 calls the layer training-time; its docstring says submitted non-learned layer | Keep in D16 |
| `environments`, `sim2real-bench`, `ops_kit/hil`, isaac, `sim2real_bench`, `dark/scripts/tests`, `hybrid_gait`, router, site, `legacy/test_param.py` | Missing | Add to D16 |
| Snapshot copies above | Duplicates | D16 (copies) |
| `legacy/test_dev_eval.py`, UniHelp, Menagerie, golden tasks | Not xTerra / vendor | Exclude |

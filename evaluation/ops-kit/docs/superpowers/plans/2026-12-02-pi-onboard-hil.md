# Pi Onboard HIL Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Pi runs only the robot's onboard loop (sensors in, 16 targets out, own 50 Hz clock); the Mac runs real-time physics, sensors (with noise) and the viewer; they talk over UDP.

**Architecture:** `ops_kit/hil/` holds `wire.py` (packets), `controller.py` (pure obs→policy→targets step, reusing the organisers' sim2sim helpers), `sensors.py` (noise models), `onboard.py` (Pi loop), `body.py` (Mac loop, reusing `sim2sim.build_context` and `bench/run_case.py` scene builders).

**Tech Stack:** Python 3.12+ (Mac `.mujoco-venv`), Python 3.14 on the Pi (`~/xterra-venv`), numpy, torch, pyyaml, mujoco (Mac only at runtime), pytest.

**Spec:** `ops_kit/docs/superpowers/specs/2026-12-02-pi-onboard-hil-design.md`

## Global Constraints

- Pi rate = `deploy.yaml policy_dt` (0.02 s); sensor packets every 0.005 s (200 Hz) of sim time.
- Pi never reads anything but SENSORS / RADIO packets (and a local joystick). Mac never waits for the Pi.
- Pi obs/targets must equal sim2sim's for the same raw sensors (float tolerance 1e-5 abs).
- Pi safety: no SENSORS for 0.1 s → send nothing; no command for 0.5 s → command 0 0 0.
- Default noise = policy's `deploy.yaml` training noise; `--sensor-profile clean|train|nominal|hard`.
- Until first TARGETS: Mac holds `default_joint_pos` (wheels 0). New run id → Pi clears history + policy state.
- **Deviation from spec (recorded):** `controller.py` imports the organisers' `sim2sim_mujoco_dhav1w` helpers so obs logic cannot drift; that module imports `mujoco` at load time. The controller never touches MuJoCo objects; its only inputs are packet arrays (enforced by its signature and the equivalence test).

## Review Focus

1. Packets arriving out of order or duplicated → older sequence numbers ignored (wire test).
2. Pi started before the Mac, or Mac restarted mid-run → Pi idles, then resets on the new run id (onboard loopback test).
3. Mac falls behind real time (slow machine) → reported as physics lag, not blamed on the Pi (body report field `physics_lag_ms`).
4. Policy with pose command (60-d) vs without (57-d) → controller handles both (equivalence test runs on `dark/submission`, 60-d; 57-d covered by building a controller config with `has_pose_cmd=False` path through sim2sim's own validation).
5. Non-finite policy output → zeros, like sim2sim (controller test).

---

### Task 1: Wire format (`wire.py`)

**Files:** Create `ops_kit/hil/__init__.py`, `ops_kit/hil/wire.py`; Test `ops_kit/hil/tests/test_wire.py`

**Interfaces — Produces:**
- `PROTO = 1`; `SENSOR_PORT = 47010` (Pi listens), `TARGET_PORT = 47011` (Mac listens).
- `Sensors(run_id:int, seq:int, t_send:float, q:np.ndarray[16], dq:np.ndarray[16], quat_wxyz:np.ndarray[4], gyro:np.ndarray[3])`
- `Targets(run_id:int, seq:int, sensor_seq:int, compute_ms:float, t_echo:float, targets:np.ndarray[16])` (`t_echo` = the Sensors `t_send` it was computed from, for Mac-side round trip)
- `Radio(run_id:int, seq:int, cmd:np.ndarray[6])` (vx, vy, wz, pose_h, pose_pitch, pose_roll)
- `pack(msg) -> bytes`, `unpack(b: bytes) -> Sensors|Targets|Radio|None` (None on wrong proto/size). Little-endian `struct`, 1-byte kind tag.
- `class Newest: accept(msg) -> bool` keeps the highest `(run_id change resets, seq)`; returns False for stale/duplicate.

- [ ] Test: `test_roundtrip_each_kind` (pack→unpack equal, float32 tolerance); `test_bad_bytes_return_none` (truncated, wrong proto); `test_newest_drops_stale_and_duplicates` (seq 5,3,5,6 → True,False,False,True); `test_newest_new_run_resets` (run 1 seq 9, run 2 seq 1 → True).
- [ ] Run `pytest ops_kit/hil/tests/test_wire.py` → FAIL; implement; → PASS.

### Task 2: Onboard controller (`controller.py`)

**Files:** Create `ops_kit/hil/controller.py`; Test `ops_kit/hil/tests/test_controller.py`

**Interfaces:**
- Consumes: sim2sim helpers `_resolve_deploy_cfg, _detect_legacy_jvel_split, _resolve_action_layout, _parse_obs_terms, resolve_history_layout, _build_torch_policy, _policy_input, _rot_from_quat`, constants `NUM_JOINTS, WHEEL_COLUMN_IDX, DEFAULT_JOINT_POS, ANG_VEL_SCALE, JOINT_VEL_SCALE, NUM_ONE_STEP_OBS_POSE` (import with `dark/scripts` on `sys.path`).
- Produces: `class OnboardController(policy_path:str, deploy_path:str|None=None, threads:int=1)` with
  `.default_targets() -> np.ndarray[16]`, `.has_pose_cmd: bool`, `.nominal_pose: np.ndarray[3]`, `.policy_dt: float`,
  `.reset()`, `.step(q, dq, quat_wxyz, gyro, cmd_vel[3], cmd_pose[3]) -> StepOut(obs, history, actions, targets)`.
  Body of `step` mirrors `sim2sim_mujoco_dhav1w._rollout` lines "if step % decimation == 0" through the target update, with `gyro` used directly as `ang_vel` and `proj_grav = R(quat).T @ [0,0,-1]`. Same config resolution as `build_context` (default_joint_pos, raw_action_clip, backfill, is_v2 global clip, estimator reset on first frame, non-finite → zeros).
- [ ] Fixture: generate once in the test (session fixture, skipped if mujoco missing) by running sim2sim on flat ground for 2 s with `--replay-out tmp/replay.csv --policy dark/submission/final.pt --cmd-vel 1 0 0` via `ops_kit/bench/run_case.py`.
- [ ] Test `test_matches_sim2sim_replay`: feed each row's quat/gyro/q/dq/cmd into a fresh controller (reset on rows with reset=1); assert `obs`, `history` (newest-first), `actions`, `targets` all `allclose(atol=1e-5)` to the recorded columns.
- [ ] Test `test_nonfinite_actions_become_zero` (monkeypatch policy to return NaN → actions zeros, targets = default/0 per kind).
- [ ] Test `test_reset_clears_history` (step, reset, step → history equals backfilled first frame again).
- [ ] FAIL → implement → PASS.

### Task 3: Sensor models (`sensors.py`)

**Files:** Create `ops_kit/hil/sensors.py`; Test `ops_kit/hil/tests/test_sensors.py`

**Interfaces — Produces:** `class SensorModel(profile:str, deploy_cfg:dict, seed:int|None, encoder_bias:float=0.0)` with `.new_run()` (redraws per-run offsets) and `.apply(q, dq, quat_wxyz, gyro) -> (q, dq, quat_wxyz, gyro)` (all copies). Profiles:
- `clean`: identity.
- `train` (default): uniform noise from `deploy_cfg["observations"][name]["noise"]` (`n_min`,`n_max`) per packet: `base_ang_vel`→gyro, `joint_pos_rel`→q, `joint_vel_rel`→dq; `projected_gravity` ±a → random roll/pitch tilt of the quaternion with angle ~U(−asin(a), asin(a)) per axis; per-run constant per-joint q offset U(±encoder_bias) when `joint_pos_rel.params.biased`.
- `nominal`/`hard`: from `dark/sf28_full/bench/s2r.py RANGES[profile]` use only `gyro_noise, gyro_bias, gyro_walk, tilt_bias_deg, jpos_noise, jpos_quant, jvel_noise, obs_dropout` (dropout = repeat previous output). Delays are NOT applied.
- [ ] Tests: `test_clean_is_identity`; `test_train_noise_within_deploy_ranges` (10k samples: gyro error within ±0.2, q within ±0.01+bias, dq within ±0.5; mean ≈ 0); `test_train_tilt_changes_gravity_within_0p05` (|Δ projected gravity| per axis ≤ 0.05+1e-6); `test_encoder_bias_constant_within_run_and_redrawn_on_new_run`; `test_nominal_dropout_repeats_frame` (force dropout prob 1 after first frame → identical outputs).
- [ ] FAIL → implement → PASS.

### Task 4: Pi loop (`onboard.py`)

**Files:** Create `ops_kit/hil/onboard.py`; Test `ops_kit/hil/tests/test_onboard_loop.py`

**Interfaces:** Consumes Tasks 1–2; reuses `ops_kit/rpi4/pi_live.py`'s `map_axes` / joystick reading (import, not copy). CLI: `--policy`, `--deploy`, `--listen 0.0.0.0`, `--sensor-port 47010`, `--threads 1`, `--js` (device; default first `/dev/input/js*`, `none` to disable), `--log runs/onboard.csv`, `--duration` (s, for tests).
- Loop: `next_t += policy_dt` absolute schedule (`time.monotonic`); each tick drain socket (`Newest`), track Mac address from last Sensors; if newest Sensors older than 0.1 s → skip send; command = joystick if present else newest Radio (age > 0.5 s → zeros; pose → controller nominal when radio absent); new `run_id` → `controller.reset()`; send `Targets(sensor_seq, compute_ms, t_echo)` to `(mac_ip, TARGET_PORT)`; on overrun, count miss and set `next_t = now` (no catch-up burst). Prints a 1 Hz summary line; writes per-tick CSV `tick,run_id,sensor_seq,sensor_age_ms,compute_ms,overrun`.
- [ ] Test `test_loopback_rate_and_echo` (localhost, fake body thread sends Sensors at 200 Hz for 2 s → onboard returns 90–110 Targets, each `sensor_seq` within 4 of latest sent, `t_echo` matches a sent `t_send`).
- [ ] Test `test_silence_stops_output` (stop sensors → no Targets after 0.15 s).
- [ ] Test `test_new_run_resets_controller` (switch run_id → controller.reset called once).
- [ ] FAIL → implement → PASS. Then run the same tests on the Pi via ssh.

### Task 5: Mac loop (`body.py`)

**Files:** Create `ops_kit/hil/body.py`; Test `ops_kit/hil/tests/test_body_smoke.py`

**Interfaces:** Consumes Tasks 1, 3; `bench/run_case.py` (`build_scene, _patch_payload, _patch_spawn, RAMP_X0, RAMP_SPAWN_DX`) and sim2sim (`_build_parser`, `build_context`). CLI (ours): `--pi xterra.local`, `--scene/--ramp-deg/--friction/--payload` (as run_case), `--sensor-profile train`, `--encoder-bias 0.0`, `--seed`, `--cmd-vel vx vy wz` (virtual radio), `--no-radio` (stick on Pi), `--headless`, `--report runs/hil/<name>`; everything after `--` goes to sim2sim's parser (`--policy` required, `--duration`, pushes, `--cmd-pose`).
- Loop per physics step (`model.opt.timestep`): every `round(0.005/dt)` steps send noisy Sensors (raw: q, dq from qpos/qvel, `xquat[base]`, gyro = `R.T @ cvel[base][:3]`); non-blocking read Targets via `Newest`, apply newest (initially `default_joint_pos`, wheels 0); PD + `actuator.clip` + pushes exactly as sim2sim; `mj_step`; pace to wall clock (`wall_start + sim_time`); if behind by >1 step, accumulate `physics_lag_ms`. Radio at 50 Hz with `--cmd-vel` (+ nominal pose). Viewer via `launch_passive` (requires `mjpython` on macOS) unless `--headless`.
- Report (stdout + `report.json` + `timing.csv`): Pi compute ms median/p99/max and count >20 ms (from Targets), round trip ms (now − t_echo) median/p99, target age at apply, steps on stale targets (> policy_dt old), physics_lag_ms, survival (base z > 0.15 m whole run), displacement, mean forward speed.
- [ ] Test `test_headless_loopback_walks` (spawn `onboard.py --js none` on localhost subprocess, run `body.py --pi 127.0.0.1 --headless -- --policy dark/submission/final.pt --duration 5 --cmd-vel 1 0 0`; assert report: survived, forward displacement > 2 m, Pi ticks ≥ 200).
- [ ] FAIL → implement → PASS.

### Task 6: Docs, Pi deployment, real run

**Files:** Create `ops_kit/hil/README.md`; Modify `ops_kit/README.md` (one line linking it).
- [ ] README: what runs where, 3-command quick start, any-policy steps, flags, reading the report.
- [ ] `bash ops_kit/rpi4/push_to_pi.sh`; run Pi tests (`ssh xterra-pi '. ~/.xterra_env && cd ~/xterra && python -m pytest ops_kit/hil/tests -k "wire or onboard or sensors"'`).
- [ ] Real run for `dark/submission`: Pi `onboard.py --policy ~/xterra/dark/submission/final.pt`, Mac `body.py --pi xterra.local -- --policy dark/submission/final.pt --duration 30 --cmd-vel 1 0 0` headless; record report numbers. Then the viewer run for the user.

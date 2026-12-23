STEP s1: class-level refactor of stage s1 (deep/s1/sense.py, 272 lines) under STYLE.md.
Run this only after step s0-fix is finished and its checks pass (they are in the same working tree).
Read ${PULSAR_LOCAL}/deep/STYLE.md and CLAUDE.md first; every line you write follows them.
Scratch dir for outputs: /tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/17fb7747-5cfc-4165-8b4f-d185b8538edc/scratchpad/oop/s1

1. GOLDEN FIRST: tests/golden/test_s1_golden.py + tests/golden/s1.json from the CURRENT code, registered in
   tests/run_all.py. Cover on fixed seeds / fixed inputs: frame_channels (use_cmd on/off, physics on/off),
   physics_channels, roll_atan2, history_features with every fill (copies, zeros, zero_after_norm, the default
   random fill after set_fill_stats(mean, std, seed=7)), use_count and use_mask on/off, the streaming
   LayeredHistory reset/push/features over 70 ticks (equal to the batch form), layer_columns, ages,
   episode_started. Check it passes on the current code, THEN convert.

2. TARGET (one topic per file, <= ~300 lines, functions ~40 lines, full names with units):
   deep/s1/frame_layout.py
     FRAME_PERIOD_S = 0.02 (was DT), FRAME_SIZE = 60 (was FRAME), FRAME_SLICES with full names (command,
     body_rate, gravity_body_frame, joint_positions, joint_speeds, last_action, pose_command), COMMAND_COLUMNS,
     KNEE_JOINTS / WHEEL_JOINTS (were KNEE, WHEEL), the per-part scale factors as named constants
     (JOINT_SPEED_SCALE = 0.05 etc.), FADE_BANK_S.
   deep/s1/physics_channels.py
     `PhysicsCalibration` frozen dataclass replacing the PHYS dict (fields with units: knee_kp, knee_kd,
     knee_action_scale, wheel_kd, wheel_action_scale, wheel_radius_m, wheel_stall_torque_nm,
     wheel_no_load_speed_rad_s), to_dict()/from_dict() that read and write the OLD dict keys too (collect.py stores
     the old keys with the data: old data must still load). `PHYSICS_CHANNEL_COUNT = 14`.
     `physics_channels(frames, calibration)`, `roll_from_gravity_rad(gravity)` (was roll_atan2),
     `frame_channels(frames, *, include_commands=True, include_physics=False, calibration=...)`,
     `channel_count(*, include_commands, include_physics)` (was n_channels).
   deep/s1/fills.py  (start-of-episode fills; this removes the hidden global FILL_STATS)
     `FillStatistics` frozen dataclass (mean, std arrays; to_dict/from_dict as saved in the checkpoint).
     A small `HistoryFill` interface: `fill(first_frame, depth) -> (depth, C)` with the newest row = first frame,
     and classes `CopyFill`, `ZeroFill`, `RandomFill(statistics, seed)` (owns its rng: same draws as
     set_fill_stats(..., seed) + raw_fill today), `MeanFill(mean)` (zero_after_norm). `FILLS` registry keeps the
     SAME saved names ("copies", "zeros", "zero_after_norm", and whatever name the default random fill is stored
     under in configs). The module-level FILL_STATS / set_fill_stats / raw_fill go away: callers (features.py,
     trainer.py, train.py, evaluate.py, fades.py, baselines.py, experiments.py, dataset.py, analysis.py, tests)
     create a fill object and pass it in. If some caller relies on the global being set elsewhere, make that
     explicit with an argument; do not keep a hidden global. Report every such place.
   deep/s1/history.py
     `HistoryConfig` frozen dataclass (raw_frame_count=10, thinned_frame_count=8, thin_every_ticks=5,
     fade_times_s=(1.0, 3.0), include_count=False, include_mask=False; derived properties depth_frames,
     fade_per_tick, feature_size, frame_ages). `LayeredHistory(config, channel_count, fill)` streaming with
     reset(first_frame) / push(frame) / features() (full attribute names: buffer, running_sums, frames_seen).
     The batch form as `history_features(channels, config, fill)` (or a classmethod), exact equal to streaming.
     `layer_columns(channel_count, config)`, `episode_started(policy_history, *, tolerance=1e-6)`.
   Remove deep/s1/sense.py (no duplicate old API). Update EVERY caller in deep/, tests/, kaggle/, param/, garuda/.
   Keep saved data keys and config keys EXACTLY (stored in checkpoints, packs and run configs): if a config uses
   keys like n_raw / n_thin / thin_every / fades_s / use_count / use_mask / fill, HistoryConfig.from_dict reads
   them. The trainer's hashed CODE list gets the new file paths.

3. Tests: golden equal (same stored hashes, new API); config round trips (PhysicsCalibration with old keys,
   HistoryConfig, FillStatistics); streaming == batch for every fill; RandomFill with the same seed gives the same
   frames twice and a different seed different frames; a fill that breaks the contract (newest row != first frame)
   raises ValueError with a clear message.
4. Checks (report the numbers): `.venv/bin/python -m tests.run_all <scratch>/run` all pass (previous + new);
   `.venv/bin/python -m tests.e2e_dry <scratch>/e2e` prints E2E OK and LOADER PATH OK; `.venv/bin/ruff check` and
   `.venv/bin/black --check -l 100` clean on deep/s1, the new tests and every file you touched (list pre-existing
   findings elsewhere, do not fix them); `git status --short --untracked-files=all` only intended files.
5. deep/s1/__init__.py docstring (input, output, main classes, 3-line usage) exporting the public names;
   README.md's s1 section the same way.
Do not commit. No files outside the repo except the scratch dir.
Report: files and line counts, public API, old -> new name table, test counts before/after, golden equal yes/no,
the callers that relied on the global fill, anything you could not convert without a behaviour change.

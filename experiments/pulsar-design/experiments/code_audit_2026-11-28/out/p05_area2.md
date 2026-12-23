### F1 [HIGH] W6 leg-FK speed omits rest joint angles, evaluating cosines at relative offsets instead of absolute angles
- Where: `deep/s2/features/kinematics.py:33-44`
- What happens: Frame `joint_positions` are offsets relative to the default/rest pose (confirmed by `_wheel_down_m` in the same file at lines 63–64 adding `THIGH_REST_ANGLES_RAD` and `CALF_REST_ANGLES_RAD`, by `FramePhysics._leg_torques_nm` at `deep/s2/features/physics.py:110-112`, and by the brief for W6). `physics_inputs` passes the raw offsets `poses_rad[..., 1]` and `poses_rad[..., 2]` directly into `cos(thigh_rad)` and `cos(thigh_rad + calf_rad)` when computing `leg_m_s`, which also corrupts `slip_m_s` on line 45 (8 of the 10 W6 channels). Worked example (exact magnitude depends on `THIGH_REST_ANGLES_RAD`, `CALF_REST_ANGLES_RAD`, `THIGH_LENGTH_M`, `CALF_LENGTH_M` in `deep/s2/baselines.py`, not pasted): at nominal stance (`poses_rad = 0`, `thigh_speed = 1.0 rad/s`, `calf_speed = 0`, `wheel_speed = 0`), with representative quadruped rest angles `(thigh_rest = 0.8 rad, calf_rest = -1.5 rad)` and `L_t = L_c = 0.22 m`, the code computes `0.22*cos(0) + 0.22*cos(0) = +0.440 m/s` instead of `0.22*cos(0.8) + 0.22*cos(-0.7) = +0.322 m/s` (+37% error at rest); for a deflected thigh where `thigh_rest + delta_thigh = 1.8 rad` (`delta_thigh = 1.0 rad`), `cos(1.0) = +0.54` has the opposite sign from the true `cos(1.8) = -0.23`.
- Evidence:
```python
# deep/s2/features/kinematics.py:33-44
thigh_rad, calf_rad = poses_rad[..., 1], poses_rad[..., 2]
...
leg_m_s = (
    rim_m_s
    + THIGH_LENGTH_M * backend.cosine(thigh_rad) * thigh_speed_rad_s
    + CALF_LENGTH_M
    * backend.cosine(thigh_rad + calf_rad)
    * (thigh_speed_rad_s + calf_speed_rad_s)
)
# Compare deep/s2/features/kinematics.py:63-64:
thigh_rad = poses_rad[..., 1] + backend.constant_like(THIGH_REST_ANGLES_RAD, poses_rad)
calf_rad = poses_rad[..., 2] + backend.constant_like(CALF_REST_ANGLES_RAD, poses_rad)
```
- How to confirm: Run a finite-difference check comparing `physics_inputs` leg velocity term `(leg_m_s - rim_m_s)` against `-d(leg_forward_m)/dt` computed from `_wheel_down_m`'s `leg_forward_m` at `poses_rad = 0` with nonzero `thigh_speed_rad_s`:
  `python -c "import numpy as np; from deep.s2.baselines import THIGH_REST_ANGLES_RAD, CALF_REST_ANGLES_RAD; print(THIGH_REST_ANGLES_RAD, CALF_REST_ANGLES_RAD)"` (any nonzero rest angle immediately breaks `leg_m_s` vs `-d(leg_forward_m)/dt`).
- Confidence: high

### F2 [MEDIUM] W6 wheel slip uses `max_channel(leg_m_s)` as body speed, assigning 0 slip to a forward-spinning wheel and negative slip to gripping wheels
- Where: `deep/s2/features/kinematics.py:45`
- What happens: `slip_m_s` estimates body longitudinal speed `v` as the maximum of the four `leg_m_s` channels rather than a robust aggregate such as the median (cf. `deep/s2/features/physics.py:203-207`, which uses the median of the four wheel speeds). During forward wheel spin on low grip—with stationary legs (`leg_m_s == rim_m_s`), body speed `1.0 m/s`, FL spinning at `3.0 m/s`, and FR/RL/RR gripping at `1.0 m/s`—`max_channel(leg_m_s)` picks `3.0 m/s`, producing `slip_m_s = [0.0, -2.0, -2.0, -2.0] m/s` instead of `[+2.0, 0.0, 0.0, 0.0] m/s`. Likewise, when reversing at `-1.0 m/s` with FL locked (`rim_m_s = [0.0, -1.0, -1.0, -1.0]`), `max_channel` picks `0.0 m/s`, producing `[0.0, -1.0, -1.0, -1.0] m/s` instead of `[+1.0, 0.0, 0.0, 0.0] m/s`. With stationary legs, `fk_slip_*` is forced `<= 0` on all wheels and can never report positive spin slip. (Depends on `design/stages/02-s2-final-design.md` step 2, which is not pasted: if `max` was written in the step 2 spec, the bug originates there; either way the resulting feature is physically inverted on wheel spin.)
- Evidence:
```python
# deep/s2/features/kinematics.py:45
slip_m_s = rim_m_s - backend.max_channel(leg_m_s)[..., None]
```
- How to confirm: Pass a single held frame with zero leg joint speeds and wheel speeds giving `rim_m_s = [3.0, 1.0, 1.0, 1.0]` to `physics_inputs(frame, NumpyBackend())` and inspect columns `4:8` (`fk_slip_*`), which will equal `[0.0, -2.0, -2.0, -2.0]` rather than `[+2.0, 0.0, 0.0, 0.0]`.
- Confidence: high (that the output is inverted on forward wheel spin / reverse lockup); medium (on whether `max_channel` deviated from `02-s2-final-design.md`, which is not pasted).

## Checked and fine
- `deep/s2/features/kinematics.py:46-77`: `_wheel_down_m` adds `THIGH_REST_ANGLES_RAD`/`CALF_REST_ANGLES_RAD`, uses right-handed hip/pitch rotations consistent with `gravity = (0, 0, -1)` upright, and computes `rear_m - front_m` / `right_m - left_m` matching front-minus-rear and left-minus-right height differences (assuming `HIP_REST_ANGLES_RAD` is 0 and `CALF_LENGTH_M` matches `WHEEL_BELOW_CALF_M`, which depend on unpasted `deep/s2/baselines.py`).
- `deep/s2/features/config.py`: `FeatureConfig` group ordering matches `FeatureStream.step`, `to_dict()` drops `physics_inputs` when `False` to preserve legacy configs, `frame_channel_names()` (60) and `physics_channel_names()` (26) match layouts; note `FeatureConfig`/`FeatureStream` only emit uncapped `(age_t, age_log1p_t)` and do not implement W5 `age_mode` (assumed handled outside these files).
- `deep/s2/features/physics.py`: `hold_last_array` is causal and matches `FeatureStream.step` on leading/interior non-finite entries without GPU host sync; `_constant` broadcasting handles shared and per-episode calibrations for both `time_axes=1` and `time_axes=0`; leg/wheel torque reconstruction, motor speed-torque cap, tilt angles, median slip, saturation, and quiet-payload gates are unit- and sign-consistent.
- `deep/s2/features/evidence_stores.py`: batch `_store_batch` and streaming `EvidenceStore` match in both `frame` and `event` modes (including `t=0` rising edges, multi-tick events, and gaps) and are strictly causal.
- `deep/s2/features/events.py`: batch `_event_batch` and streaming `EventHistory` match on peak (including decayed log-space max), rising-edge count, and `since_s` before/after first event, and are strictly causal.
- `deep/s2/features/delay_lags.py` & `running_means.py`: batch and streaming paths match on `t=0` zeroing, lag shifts, EMA bias correction `1 - decay**tick_count`, and cumulative means, with no off-by-one errors.
- `deep/s2/features/thin_filter.py`: batch `thin_filter` and streaming `ThinnedHistory` match on partial-window box averages, fill masks, optional `thin_mask` columns, and deque depth `max(ages) + thin_box`, and are strictly causal.
- `deep/s2/targets/heads.py` & `groups.py`: `DEFAULT_GUESSES` has all 53 heads (42 `gauss`, 11 `bern`), every Gaussian head has a unit-consistent `SIGMA_FLOOR` entry (with default `tick_s = 0.001` leaving W8 behind a flag outside these files), and `LABEL_MODES`/`DERIVED_HEADS` align with `RECORDED_HEADS`.

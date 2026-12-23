# Sim2real bench (drive world + gate + standard benchmark)

## Setup
This folder is the benchmark code only. It needs the simulator kit (the `copykit` package, the robot model and the scene),
which is not in this repository. Point `S2R_RELEASE` at the kit folder; it must contain `sim/local.env` (sets `PY`, the
Python interpreter with MuJoCo and torch, plus the kit's private simulator settings) and `sim/copykit/`.
```
export S2R_RELEASE=/path/to/kit
./drive_gui.sh                                   # GUI: drive / headless test / benchmark
python3 bench_std.py POLICY.pt --suite standard --profiles standard --seeds 0,1,2 --workers 3
```
Results are written to `runs/` (ignored by git).

## HIL on the Pi (merged world)

Run scored benches and the cockpit through `ops_kit/hil/hil.py` (Pi as the policy). Tracks in this folder are the std-2 base of the merged drive world; extras/terra come from flags. See `ops_kit/hil/HIL_CMDS.md`.

Test world and driving GUI with a sim2real layer, so a policy that passes here is more likely to work on the real robot.
Nothing here trains anything. Physics is the organisers' MuJoCo loop (0.5 ms step, policy 50 Hz, mirrored `measured_p50` leg
curve: `LEG_ACTUATOR_MODEL` stays at its default). The policy only receives what its deploy.yaml declares.

## Files
| file | what |
|---|---|
| `s2r.py` | profiles `off`/`nominal`/`hard`, the range table `RANGES` (edit only there), sampling and hooks |
| `s2r_rollout.py` | copy of the kit rollout loop with the hooks (the kit and release folders are untouched) |
| `drive_world_s2r.py` | copy of the instrumented drive world (13 tracks, `--test` headless mode, `--test-cmd`, `--test-log`) plus `--s2r`, `--s2r-seed`, wheel-contact log columns, command clipping in test mode |
| `drive_gui_s2r.py`, `drive_gui.sh` | launcher window with a sim2real dropdown and seed box |
| `run_world.sh` | headless runner (`ORIG=1` runs the previous instrumented world, for comparison) |
| `gate_s2r.py` | the gate |
| `bench_std.py` | standard benchmark (`--suite standard|stairs|evsweep|diag|full`), now also the evaluator flat sweep and the self-collision check |
| `random_tracks.py` | 10 unseen procedural random tracks (`rand 01 .. rand 10`, world tracks 15..24) |
| `multi_run.py` | up to 3 parallel headless runs of `run_world.sh`, one log file per job |
| `proof.sh` | bit-identical check of `--s2r off` against the original world |
| `res/` | smoke results and the proof logs |

All paths come from the release `sim/local.env` (private simulator settings); nothing here contains them.

## GUI
```
./drive_gui.sh
```
Pick the policy, track and top speed as before. New row **sim2real**: profile `off | nominal | hard` and a seed. They are
passed to the world on Drive (and Run test). While driving, **Apply now** sends the chosen profile and seed to the running world
(stdin `s2r hard 3`), which restarts the current track as a new episode. Every restart (B / Home / track change) samples a new
episode of the same profile (episode counter, deterministic for a given seed). The HUD line **sim2real** shows profile, seed,
episode, action and observation delay, gyro bias, tilt bias; the log pane prints the full sampled set as `[s2r] ...`. The lap
board's mode column carries the profile. Tracks, payload, pushes, laps and cameras are unchanged.
Not linked to the GUI but available on the world's command line: `--s2r nominal --s2r-seed 3`.

## Gate
```
python gate_s2r.py POLICY.pt OUT.txt [--profiles nominal,hard] [--seeds 0,1,2] [--workers 1] [--only prefix,prefix] [--vxmax V]
```
Default profiles `nominal,hard`, seeds `0,1,2`; `off` is also accepted. One simulation process per worker; keep `--workers 1`
on the shared laptop (the runner is niced, one thread). Writes OUT (text rows, PASS/FAIL per row, summary) and OUT.json (all metrics).
The forward top speed is the deploy.yaml `lin_vel_x` maximum (full stick), the command is clipped to the deploy.yaml
ranges exactly like the GUI. Cases (21 runs per profile and seed):

| case | what | pass criteria (thresholds in `GATE`, provisional) |
|---|---|---|
| `rough_full`, `rough_6` | track 2 at full stick and cmd 6, driver steers | no fall; roll max <= 15 deg, roll rms <= 5 deg, yaw-rate rms <= 0.5 rad/s, lane error <= 0.5 m (0-100 m stretch); speed reported |
| `slip_full`, `slip_6` | track 1 | no fall, no lane exit (|offset| <= 2 m); speed reported |
| `peak_full` | track 6 (300 m flat), full stick from standstill | no fall, peak instantaneous body vx >= 9.0, 100 m reached; reports 100 m time from standstill (cmd at t = 1 s to x = 98.5 m, the start point is x = -1.5), lap time 0-100 m, cruise speed 60-100 m, time to 5 m/s, launch roll/pitch max (<= 20 / 30 deg) |
| `roll_{flat,rough}_{1,2,3}` | pure rolling at cmd 1, 2, 3 | no fall; all four wheels down in >= 99 % of policy steps (t > 4 s); a wheel is down if it touches a world geom in >= 50 % of the 40 physics substeps of the step or its mean normal force exceeds 5 % of its static load; reports leg joint speed rms, COT (battery.py definition, 22.9 kg), speed, per-wheel down fraction, wheel-centre clearance above the ground (ray cast) |
| `hands_off_{5,7,9}` | 4 s standstill, then 30 s straight run, no steering, track 6 | no fall (lateral offset reported as info since 28 Nov: crab drift from lateral velocity is not observable to a gyro-based hold; a driver steers in real use); reports heading error, speed; hip ab/ad joint velocity rms and body roll-rate rms (hip sway, info) |
| `turn_{2,5,8}` | constant wz = -0.8 x deploy limit at forward speed 2, 5, 8 | no fall, measured wz / commanded in 0.7 .. 1.3 (t >= 5 s) |
| `spin` | in-place spin at the full wz limit | tracking ratio 0.7 .. 1.3, drift <= 1.5 m |
| `brake_full` | full stick for 10 s, then cmd 0 | no fall, pitch max <= 30 deg in 4 s, end speed <= 0.5 m/s; reports stop distance (4 s) |
| `push_{2,5}` | 250 N side push (0.1 s) at cmd 2 / 5 | no fall, roll max <= 35 deg |

Commands above the policy's declared range are clipped (a policy declared to 7.5 m/s runs "cmd 9" at 7.5); the row text
shows the real speed. Episode seeds: the sim2real seed also seeds the start offsets (`--test-jitter`).

## Proof that profile off is bit-identical
`./proof.sh [POLICY]` runs the original instrumented world (`ORIG=1`) and this world with `--s2r off` on the same inputs
(rough track, 8 s, scheduled commands, a push, start jitter) and compares the per-step logs: the first 50 columns
(everything the original logs) must be equal with `np.array_equal`. Result in `res/proof.txt`. The `off` code path is the
original rollout arithmetic: every added line is guarded by `s2r.active`.

## What is perturbed and the ranges (provisional, one dict `RANGES` in `s2r.py`)
Sampled once per episode (per joint where noted) from a seed; the same seed and episode give the same values.
| parameter | nominal | hard | meaning |
|---|---|---|---|
| `act_delay_ms` | 0 .. 20 | 0 .. 30 | action (joint target) delay, ms, physics-step granularity (0.5 ms) |
| `act_jitter_ms` | 2 (fixed) | 4 (fixed) | per policy step, delay += uniform(-j, +j), ms |
| `obs_delay_ms` | 0 .. 10 | 0 .. 20 | age of the sensor snapshot the policy sees, ms |
| `gyro_noise` | 0.01 (fixed) | 0.02 (fixed) | gyro white noise std per policy step, rad/s |
| `gyro_bias` | -0.02 .. 0.02 | -0.04 .. 0.04 | gyro constant bias per axis, rad/s |
| `gyro_walk` | 0.0005 (fixed) | 0.001 (fixed) | bias random walk, rad/s per sqrt(policy step) |
| `tilt_bias_deg` | -2 .. 2 | -4 .. 4 | roll and pitch mounting misalignment, deg (rotates gravity and gyro) |
| `jpos_noise` | 0.001 (fixed) | 0.003 (fixed) | joint position white noise std, rad |
| `jpos_quant` | 0.0005 (fixed) | 0.001 (fixed) | encoder quantisation, rad |
| `jvel_noise` | 0.05 (fixed) | 0.15 (fixed) | joint velocity noise std, rad/s |
| `obs_dropout` | 0.01 (fixed) | 0.03 (fixed) | probability per policy step that the whole sensor frame repeats |
| `motor_strength` | 0.85 .. 1.05 | 0.8 .. 1.05 | per-joint scale of the torque limit curve |
| `kp_scale` | 0.9 .. 1.1 | 0.85 .. 1.15 | per-joint true kp / policy kp |
| `kd_scale` | 0.9 .. 1.1 | 0.85 .. 1.15 | per-joint true kd / policy kd |
| `leg_damping` | 0 .. 0.3 | 0 .. 0.6 | extra joint damping, legs, N m s/rad |
| `leg_friction` | 0 .. 0.3 | 0 .. 0.6 | extra friction loss, legs, N m |
| `wheel_damping` | 0 .. 0.05 | 0 .. 0.1 | extra joint damping, wheels, N m s/rad |
| `wheel_friction` | 0 .. 0.1 | 0 .. 0.2 | extra friction loss, wheels, N m |
| `friction_scale` | 0.85 .. 1.1 | 0.7 .. 1.1 | sliding friction of wheels and all world geoms (one factor per episode) |
| `rolling_scale` | 0.5 .. 1.5 | 0.5 .. 2.5 | rolling friction (kit 0.01) of wheels and priority-2 ground geoms |
| `battery_drop` | 0 .. 0.1 | 0 .. 0.15 | torque limit scale falls 1.0 -> 1 - drop |
| `battery_ramp_s` | 60 (fixed) | 60 (fixed) | ... linearly over this many s, then holds |
| `mass_kg` | -1.5 .. 1.5 | -2.5 .. 2.5 | added to the base body, kg |
| `com_cm` | -2 .. 2 | -3 .. 3 | base COM offset per axis, cm |

Where each acts: delays and sensor errors sit at the policy I/O boundary in `s2r_rollout.py` (the policy sees delayed,
noisy, tilted sensor values; the logs and the fall check use the true state). Strength, kp/kd error and battery sag act in the
physics-rate torque law: the torque limits from the actuator model are scaled by `strength x sag`, kp and kd by their scale
errors. Damping, friction loss, friction, rolling friction, base mass (inertia scaled with it) and COM offset are model
parameters, saved before and restored at the next episode.

## Known gaps / not checked
- Ranges are provisional guesses, not measured on hardware.
- Wheel rolling resistance: the kit gives the wheel condim 6 with rolling friction 0.01, which is only a scale of the existing
  term; no tyre deformation, no slip-angle model. Friction scale also multiplies the ground friction patches (HUD numbers show the unscaled value).
- Action delay is a pure transport delay of the joint targets; the motor/driver bandwidth and the real controller update rate are not modelled.
- Observation delay shifts all declared sensors together; observation dropout repeats the whole frame (no per-sensor loss).
- No terrain randomisation (the tracks are fixed), no contact-model parameters (solref/solimp), no payload slip.
- Test mode now clips scheduled commands to the deploy.yaml range (the original did not); `--test-noclip` restores that.
- Gate thresholds other than those in the task text are my provisional choices.

- Wheel contact is measured over all physics substeps of each policy step (log columns 50-53 contact fraction, 54-57 mean normal force, 58-61 clearance). Validation: standstill, wheels read down 1.0 with 54-58 N each (static share 56 N) and clearance ~0 mm; `res/val_*`.


## Changes 28 Nov (evening)
- nominal `gyro_walk` 5e-4 -> 2e-5 rad/s per sqrt(policy step) (the old value gave ~0.019 rad/s bias after 30 s, ~1000x a MEMS-class bias drift); `hard` keeps 1e-3 as a stress case.
- hands-off rows: lateral drift is info only; falls still fail the row. Hands-off and peak runs stand 4 s first.
- diagnosis env vars: `S2R_NEUTRAL=keys`, `S2R_SCALE=x`.

## Changes 30 Nov: standard benchmark, timing effects, GUI benchmark mode
**One standard tool for every policy.** `drive_gui.sh` is the single launcher: pick any `.pt` (with its deploy.yaml), then
- **Drive** (live, gamepad/keyboard, any sim2real profile, live pushes / payload),
- **Run test** (headless, one or all tracks),
- **Benchmark** (new): suite + profiles + seeds + sims (max 3), or **100 m dash** for the dash alone. Results stream into the
  log (green PASS / red FAIL) and open as a table; files in `runs/bench/<policy>_<suite>_<profiles>_<time>.{md,json}`.
  Same seeds + profile = same episodes for every policy, so result files compare directly. CLI: `python bench_std.py POLICY.pt --suite standard --profiles standard --seeds 0,1,2 --workers 3`.

**Timing effects (s2r.py, optional keys; profiles without them are unchanged, checked bit-identical for `off` (proof.sh) and `nominal`):**
| # | effect | key | standard | delay_x |
|---|---|---|---|---|
| 1 | command delay (targets reach the motors late) | `act_delay_ms` | 4..14 | 20..45 |
| 1b | its per-step jitter | `act_jitter_ms` | +-2 | +-5 |
| 2 | observation delay (the frame the network gets is old) | `obs_delay_ms` | 2..8 | 10..25 |
| 3 | observation delay jitter (changes every step) | `obs_jitter_ms` | +-2 | +-4 |
| 4 | frame drop (previous frame again, bursts of 1..N steps) | `obs_dropout`, `obs_drop_burst` | 1 %, N=2 | 4 %, N=3 |
| 5 | loop-rate jitter (each policy period 20 ms +- j, e.g. 18..22 ms) | `loop_jitter_ms` | 2 | 3 |
Unit check (30 Nov): loop period 18.0 / 20.01 / 22.0 ms min/mean/max; obs age = delay +- jitter; drops come in bursts.
Note: a burst can be followed directly by a new burst, so the repeated-frame share is about p x (1 + burst) / 2 / (1 - p ...), e.g. 7.7 % for delay_x.

**Profiles for the benchmark:** `standard` = `realistic` + moderate timing (the headline profile; deliberately not every
worst case stacked), `delay_x` = extreme timing ONLY (all sensor/actuator/physics faults neutral, isolates delay),
`combined`/`hard` stay as stress profiles.

**Suites (bench_std.py, version `std-1`):** `quick` = dash100, dash100_steer, hold_5, regear_7; `standard` = quick + hold_7,
rough_full, pitch_full, slip_full, rough_6, slip_6, roll_flat_2, roll_rough_2, turn_5, spin, push_5, hip_push_5;
`stairs` = obstacles_15, temple_1 (stair entry/exit, reports how far it gets); `full` = standard + stairs.
Dash metrics: t100, average speed, peak vx, time to 5 m/s, drift at 100 m (lateral + heading; dash100 hands-off, dash100_steer
with the driver), stopping distance and time (command 0 at the 100 m mark, until |vx| < 0.1 for 0.5 s), peak roll/pitch while
running and while braking, COT (positive joint mechanical work / m g d, m = simulated mass; no electrical losses).
Speed hold: longest dwell below 60 % of the command after 4 s ("stuck in low rolling"); regear_7: 7 -> 2 -> 7 m/s recovery time.
Runs that leave the 4 m lane by > 4 m (into a neighbouring track) are cut there and counted as lane exits, not falls
(the old gate's OOD-hard hands_off_7 "falls" happened after 7-9.5 m of sideways drift, i.e. probably on a neighbouring track's ground; not checked which).
Router probe: test logs now carry the policy's scalar router buffers (`probe`, `probe_names` in the npz; `gear_share` in the json).

## Updates (2 Dec)
- **Random worlds.** `random_tracks.py` builds 10 procedural tracks of 110-140 m: non-uniform rough terrain up to 10 cm
  (multi-scale noise plus random mounds and ruts), smooth sprint corridors (24-38 m) in random smooth/rough orders, random ramps
  (8-15 deg up, platform, down) on half of them and random surface friction (0.45-1.00). Seeds are fixed (`BASE_SEED`), so a
  track is the same on every run. They appear in the GUI track list and as world tracks 15..24.
- **Long ramps.** Tracks 13 and 14: a 15 deg and a 25 deg ramp (3 m run-up, ramp up, 5 m platform, ramp down).
- **Self-collision is counted the way the evaluator counts it.** Any robot-to-robot contact is a self-collision, no force
  threshold. The test log has two extra columns: 62 = peak contact force (N) and 63 = number of contacts in the policy step.
  `bench_std.py` fails a run with any self-contact and reports `SELF-COLLISION` in its summary. `S2R_SELF_DEBUG=1` prints each contact pair.
- **Evaluator flat sweep** (`--suite evsweep`, also part of `full`): vx -2..3, vy +-1.5, wz +-2, 26 runs of 8 s, commands not
  clipped (`--test-noclip`). Pass = no fall and no self-contact; tracking is reported as info.
- **Video.** `--test-video out.mp4` records a headless test run (side chase camera, 50 fps, overlay); `--test-video-size WxH`.
- **Diagnosis suite.** `--suite diag` holds 5 m/s from different command timings (rolling-trap diagnosis); not part of `standard`.

## Changes 3 Dec: self-collision fails a run (bench version `std-2`)
Organisers: "even if it falls once / self collides once, it's a fail". `drive_world_s2r.py --test-log` now records, per log
row, how many physics substeps had a contact between two different robot bodies and the peak normal force (`selfcol`,
N x 2 in the npz), plus the colliding body pairs over the run (`selfcol_pairs`, json). World geoms (body 0) never count;
the drive world's only other body, `drive_payload`, has contype/conaffinity 0 and cannot touch anything.
`bench_std.check_self_collision` adds a `no self-collision` check to every case: one contact before the run is cut (fall,
lane exit) fails it; contacts after the cut are counted (`selfcol_after_cut`) but not scored. The table has a new
`self-coll.` column (`-` = log from before std-2) and the total line counts self-collisions. Physics and the policy are
untouched, so std-1 numbers other than pass/fail are unchanged. Check on v23_s0, quick suite, `standard`, seeds 0-2:
dash100_steer s0 (passed std-1) now fails, FL_wheel / RL_wheel from t = 21.9 s.

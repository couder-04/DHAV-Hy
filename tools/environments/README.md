# DHAV-Hy evaluation suite (`envsuite`)

A frozen, seeded set of evaluation scenarios for the DHAV-Hy wheeled-legged
quadruped (blind: joint states + IMU): suite **v1.1** (16 scenarios, the default)
and the original suite **v1** (10 scenarios, still reproducible with `--suite v1`). Plain MuJoCo on the CPU; runs on macOS,
Windows and Linux. One call evaluates a policy on every scenario and writes a
`results.json` plus one video per scenario.

- **Frozen:** terrain, command schedules, pushes, payloads and (from v1.1) the
  physics rules hash to `envsuite/manifest_v1_1.json` (and `manifest_v1.json` for
  v1); a test fails if they change. Changes need a new suite version.
- **Deterministic:** fixed seeds, single-threaded, no noise or randomisation.
- **Robot not included:** its license restricts redistribution; you point the suite at your copy.

## Install

Python 3.10–3.13. With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/energy-dust/environments && cd environments
uv sync --extra dev                    # add --extra torch / --extra onnx as needed
```

Or into an existing environment:

```bash
pip install "dhav-envsuite[torch,onnx] @ git+https://github.com/energy-dust/environments@v1.1.0"
```

| Extra | Adds | For |
|---|---|---|
| `torch` | torch | `.pt` (TorchScript or rsl_rl checkpoint) policies |
| `onnx` | onnxruntime | `.onnx` policies |
| `mjlab` | mjlab 1.5.3 + torch | `envsuite.mjlab_adapter` (training-side terrains) |
| `dev` | pytest | tests |

## Set the robot assets

Point the suite at the folder that contains `xmls/dhav1w.xml` and `meshes/`.
There is no default. First match wins:

1. `--assets-dir DIR` (CLI) or `assets_dir=` (Python)
2. `DHAV_ASSETS_DIR` environment variable
3. `robot.assets_dir` in `config.yaml` (copy `config.example.yaml`; git-ignored)

```bash
export DHAV_ASSETS_DIR=/path/to/dhav1w            # macOS / Linux
$env:DHAV_ASSETS_DIR = "C:\path\to\dhav1w"        # Windows PowerShell
envsuite check                                     # assets, MuJoCo, rendering
```

Rendering: native GL on macOS/Windows/desktop Linux. On headless Linux the
suite picks `MUJOCO_GL=egl` (or `osmesa` if only OSMesa is present). If
rendering is unavailable, `evaluate` continues without video (or pass `--no-video`).
An explicit `MUJOCO_GL` that this OS can't use is dropped with a warning. For example, `egl` on
macOS or Windows falls back to the native `cgl`/`wgl`.

PowerShell (Windows) equivalents:

```powershell
git clone https://github.com/energy-dust/environments; cd environments
uv sync --extra dev
.venv\Scripts\Activate.ps1
uv run envsuite check
```

Everything in this repo (evaluation, rendering, tests) runs on macOS, Windows and Linux.
The optional `mjlab` extra (training-side terrains) is Linux/CUDA only; use it on the remote
training machines.

## Run

```bash
envsuite list                                   # suite v1.2.2; `--suite v1.1` / `--suite v1` for the old lists
envsuite run --policy examples/zero_policy.py --out results
envsuite run --policy model.onnx --out results --scenarios rough_10cm,steps_10cm --no-video --seed 1
envsuite run --policy model.pt --out results --scenarios dash_100m --suite v1.1 --vx-max 3.0 --no-video
envsuite run --policy model.pt --out results_v1 --suite v1   # reproduce suite v1 numbers
```

Options: `--suite v1.2.2|v1.2.1|v1.2|v1.1|v1`, `--history-init standing|current|zeros|deploy`,
`--deploy PATH` (deploy.yaml for the command limits), `--vx-max/--vy-max/--wz-max`.

`--policy` accepts a Python file or module with `make_policy()`, a
`module:attr` / `file.py:attr` spec, a `.pt` file, an `.onnx` file, or the
baselines `zero` / `random`. Also `--episodes K` and `--assets-dir DIR`.
A full run with video takes ~15 min on a laptop-class CPU; `--no-video` is
much faster.

## Python API

```python
import envsuite

envsuite.__version__        # "1.2.1"
envsuite.SUITE_VERSION      # "v1.2.2" (default); envsuite.SUITES == ("v1", "v1.1", "v1.2", "v1.2.1", "v1.2.2")
envsuite.list_scenarios()   # the 23 v1.2.1 names (21 v1.2 + 2 unscored); list_scenarios("v1.1") -> 16, ("v1") -> 10

policy = envsuite.load_policy("my_policy.py")   # or "pkg.mod:attr", "model.pt", "model.onnx"
res = envsuite.evaluate(policy, scenarios=None, out_dir="results", seed=0, video=True, episodes=1,
                        suite=None,             # "v1.2.2" (default), "v1.2.1", "v1.2", "v1.1" or "v1"
                        history_init=None,      # suite default: "standing" (v1.2.1) / "current" (v1.1, v1.2)
                                                # | "zeros" | "deploy"
                        vx_max=None, vy_max=None, wz_max=None)   # RC full-stick overrides
res["aggregate"]["score"]
```

A policy is any object with `act(obs) -> action` and an optional `reset()`:

```python
import numpy as np
from envsuite.contract import OBS_DIM, ACT_DIM   # 360, 16

class MyPolicy:
    def reset(self): ...
    def act(self, obs: np.ndarray) -> np.ndarray:  # obs: (360,) float32
        return np.zeros(ACT_DIM)                   # (16,)

def make_policy():
    return MyPolicy()
```

**Observation (360):** 6 frames x 60 terms, term-major, oldest first, clipped
to ±100. At reset (v1.2.1 default, `history_init="standing"`) the 5 older
frames hold the nominal standing observation (zero command, gyro, joint offsets,
joint velocities, last action and pose command; projected gravity (0, 0, -1))
and the newest frame is the first real observation. `"current"` (v1.1 / v1.2
default) fills every frame with the first observation, `"zeros"` zero-fills,
`"deploy"` follows the deploy.yaml (`history_init: standing|current|zeros`, else
the flag `history_backfill_first_frame`, which is what v1 does). Terms: velocity command (3), gyro x 0.25 (3), projected
gravity (3), joint pos − default (16, wheels 0), joint vel x 0.05 (16), last
action (16), pose command (3, always 0).
**Action (16):** joints FL, FR, RL, RR x (hip, thigh, calf, wheel). Legs:
position target `default + {0.125, 0.25, 0.25} * a` (kp 40, kd 1). Wheels:
velocity target `clip(5 * a, ±45)` rad/s (kd 0.5). Raw actions clipped to ±100;
DC-motor torque–speed limits apply. Policy rate 50 Hz (required in v1.1), physics 0.5 ms.
Full machine-readable layout: `envsuite.contract.obs_spec()` / `action_spec()`.
A `deploy.yaml` next to a `.pt`/`.onnx` file (or in `params/`) overrides gains and scales.

## Scenarios

The native DHAV-Hy scenarios in this suite are enumerated below and in
[`external_catalog.yaml`](external_catalog.yaml). The catalog also records the
wheel-legged tasks found in QUADRRL, robot_lab, Wheel-Legged-Lab,
Wheel-Legged-Gym, go2w_rl_gym, and wheel_quadruped_genesis. Those upstream IDs
are references, not drop-in DHAV-Hy tasks: they use different robot models,
simulators, and control interfaces. `dhav_scenario` in the catalog identifies
the closest existing DHAV-Hy analogue where one exists; it does not claim a
port. In particular, the two-leg jump tasks need a separate feasibility and
hardware review before adapting them to this four-legged wheeled robot.

See the [external environment gallery](docs/external-environment-gallery.md)
for the upstream robot renders and simulation previews.

For evaluation, choose any native subset directly:

```bash
envsuite run --policy model.pt --suite v1.2.2 \
  --scenarios terrain_sweep_flat,terrain_sweep_stairs,stress_obstacle
```

For an MJLab training/evaluation config, choose one native scenario per run:

```python
from envsuite import mjlab_adapter

env_cfg = mjlab_adapter.apply_to_env_cfg(env_cfg, "terrain_sweep_stairs")
```

To train on several scenarios, create a run for each selected scenario and
continue from the preceding checkpoint if sequential fine-tuning is intended.
The adapter does not currently randomize among different frozen courses inside
one vectorized training run.

| | Scenario | What it tests |
|---|---|---|
| ![](docs/images/flat_speed_sweep.png) | `flat_speed_sweep` | Flat; forward command steps 0.5 → 5.0 m/s (4 s each). Max stable speed. 42 s |
| ![](docs/images/flat_tracking.png) | `flat_tracking` | Flat; forward, yaw, lateral, spin, diagonal, fast arc, reverse, stop. Main tracking test. 44 s |
| ![](docs/images/rough_5cm.png) | `rough_5cm` | 40 m strip of random bumps up to 5 cm at 2 m/s. Finish 43 m |
| ![](docs/images/rough_10cm.png) | `rough_10cm` | Same with bumps up to 10 cm. Finish 43 m |
| ![](docs/images/steps_10cm.png) | `steps_10cm` | 10 cm square risers up and down at 1.5 m/s. Finish 33.2 m |
| ![](docs/images/slopes_15deg.png) | `slopes_15deg` | Ramps of 5°, 10° and 15° up and down at 1.5 m/s. Finish 41.5 m |
| ![](docs/images/push_recovery.png) | `push_recovery` | 3 m/s cruise and 2 m/s arc; eight 250 N x 0.1 s pushes. 26 s |
| ![](docs/images/payload_shift.png) | `payload_shift` | 10 kg payload at six CoM offsets (6 trials x 11 s) |
| ![](docs/images/low_friction.png) | `low_friction` | Patches with friction 0.5 / 0.4 / 0.3 at 2 m/s with S-turns. Finish 49 m |
| ![](docs/images/mixed_course.png) | `mixed_course` | 100 m: bumps, 10° hill, steps, 10 cm bumps, 3 pushes, at 3 m/s |
| ![](docs/images/dash_100m.png) | `dash_100m` *(v1.1)* | Stand 1 s, then full stick forward (RC 1.0 × `vx_max`) for 100 m on flat ground, then stop (0, 0, 0) for 6 s. 5 m lane |
| ![](docs/images/dash_100m_grass.png) | `dash_100m_grass` *(v1.1)* | Same on grass-like ground: friction 0.6, random bumps ≤ 1.5 cm |
| ![](docs/images/dash_100m_marble.png) | `dash_100m_marble` *(v1.1)* | Same on a smooth marble-like floor, friction 0.4 |
| ![](docs/images/stand_push_250n.png) | `stand_push_250n` *(v1.1)* | Standing, zero command; four 250 N × 0.1 s lateral pushes (±y), 2.5 s apart. 13 s |
| ![](docs/images/slopes_25deg.png) | `slopes_25deg` *(v1.1)* | Ramps of 10°, 20° and 25° up and down at 1.5 m/s. Finish 39 m |
| ![](docs/images/lateral_shuffle.png) | `lateral_shuffle` *(v1.1)* | RC lateral commands (±`vy_max`, with yaw, with creep, quick flicks); counts leg–leg contacts. 27 s |

The robot starts standing at the origin facing +x. A trial ends early on a fall
(tilt > 70°, trunk < 0.15 m above ground, trunk contact, NaN), on crossing the
finish line, or on leaving the course corridor. The dash scenarios end when
the stop phase is over, on leaving the lane (`lane_exit`), when the robot makes
< 0.5 m progress in 5 s after the first 10 s of the go phase (`stalled`), or
after 100 s of go command without reaching 100 m. Exact definitions live in
`envsuite/scenarios.py`; regenerate the images with `python -m envsuite.render_images`.

### farm_real additions

`farm_real` (see `envsuite/farms/farm_real/`) also runs these. The first four
are the v1 / v1.1 scenarios above, unchanged; the last two are farm-only
scenarios from `envsuite/scenarios_xterra.py` that belong to no frozen suite
and are also in `farm_speed` (where they are reported but not scored).
Run them with `envsuite run --farm farm_real --scenarios <name>`.

| | Scenario | What it tests |
|---|---|---|
| ![](docs/images/steps_10cm.png) | `steps_10cm` | Square-edged 10 cm risers, up and down: a two-step pyramid, single ledges, short 0.4-0.6 m blocks, and a second pyramid with a 1 m top. Cruise command 1.5 m/s |
| ![](docs/images/low_friction.png) | `low_friction` | Three 15 m patches with friction 0.5, 0.4 and 0.3 (the contact uses the patch value, not the wheel's 0.8). Cruise at 2.0 m/s with gentle S-turns |
| ![](docs/images/lateral_shuffle.png) | `lateral_shuffle` | Flat ground. RC-style lateral commands (fractions of `vy_max`): full left and right, lateral with yaw, lateral while creeping forward, and quick left/right flicks. Tracks vy and counts leg-leg contacts |
| ![](docs/images/stand_push_250n.png) | `stand_push_250n` | Standing still with a zero command, the trunk takes four 250 N x 0.1 s lateral pushes (+y, -y, +y, -y) 2.5 s apart. Scores survival, recovery time and drift |
| ![](docs/images/hard_stop_flat.png) | `hard_stop_flat` *(farm)* | Flat ground. Stand 1 s, ramp 2 s, cruise 4 s at 3.0 m/s, then a step command to (0, 0, 0) held for 4 s with no settle window, so the speed error during the stop is what is scored. 11 s |
| ![](docs/images/cross_slope_5deg.png) | `cross_slope_5deg` *(farm)* | A 40 m strip tilted 5 deg across the direction of travel (left side high), the tilt ramping in over 2 m after a flat start pad. Cruise command 2.0 m/s straight ahead; yaw and lateral tracking error show the camber drift. Finish 40 m |

## Suite v1.2.2

The v1.2.1 scenarios unchanged; one physics fix. Older suites put the 40 rad/s
hardware wheel speed into the wheel motor curve as its zero-torque point, so a
free wheel stopped at 35.9 rad/s (3.09 m/s) and at 3 m/s only 1.79 N·m drive
torque was left (the torque gate trips above 80 % of that, 1.43 N·m, for
more than 0.1 s). v1.2.2 keeps the 45 rad/s no-load speed in the curve (the
starter robot's wheel damping is derived from it); the wheel then reaches
40 rad/s (3.44 m/s) as the robot model intends. The 40 rad/s cap still clips the
wheel velocity targets and the overspeed check. Scores are not comparable with
v1.2.1 (`--suite v1.2.1` reproduces the old numbers).

## Suite v1.2.1

Default suite from package 1.2.1: the v1.2 scenarios and physics (same 21
environment digests) with three changed defaults, plus two unscored stress scenarios. `v1.2` stays runnable and
reproducible with `--suite v1.2`.

| Default | v1.2.1 | v1.2 / v1.1 |
|---|---|---|
| `vx_max` (RC full stick, used when deploy.yaml / config.yaml do not set one) | 5.0 m/s | 3.0 m/s |
| Dash speed reference (`speed = min(1, avg_speed / ref)`) | 5.0 m/s (= `vx_max` default) | 3.5 m/s |
| History at reset (`history_init`) | `standing` | `current` |

`vx_max` 5.0 is the RC full stick (provisional). It is above the wheel no-slip
speed at the 40 rad/s cap (about 3.4 m/s), so it is a command ceiling, not a
reachable speed; on the dash the speed term therefore tops out below 1.
The v1.2.1 dash runs at the MRS like v1.2 (`vx_max` only when no MRS exists).

v1.2.1 also adds two **unscored** stress scenarios (`stress_stairs`,
`stress_drop`; group `stress_unscored`) that mirror the common starter's
stairs / drop terrains. They run with the suite (23 scenarios) but never enter
the aggregate `score`, `scenario_scores`, the domain subscores, `simple_sum`,
the gate or the ranking; their 21 scored siblings keep their v1.2 digests and
numbers. Results go to `results.json["selection"]["unscored_stress"]` and the
`results.csv` columns `stress_stairs_<field>` / `stress_drop_<field>`
(`pass`, `falls`, `runs`, `max_value_passed`, `progress`, `rmse_vx`, `cot`).
Details: `docs/v1_2.md`.

## Suite v1.2

Suite of package 1.2.0: 21 benchmark scenarios (command sweep,
terrain sweeps, fine top-speed sweep, standing-start dash with and without a
10 kg payload, turning at speed, a 60 s composite run, 12 stress axes), seeds
0 / 1 / 2, 50 Hz per-step logs and plots, the ordered selection block, domain
subscores and raw metrics in `results.json` / `results.csv`. Falls at |roll| or
|pitch| >= 70 deg. CoT = E / (m g d) = P / (m g v), m includes the payload.
Full description, metric definitions, the reward-term table and the
deviations: [docs/v1_2.md](docs/v1_2.md).

The scenarios below are the v1 / v1.1 ones (`--suite v1.1`).

## Suite v1.1 rules

These apply to every scenario when `suite="v1.1"` (and, with the v1.2 changes, to v1.2 / v1.2.1); `suite="v1"`
keeps the v1 behaviour bit for bit.

| Rule | v1.1 | v1 |
|---|---|---|
| Joint torque cap (hip, thigh, knee, wheel) | 40, 40, 80, 40 N·m, and never above the deploy.yaml `effort_limit` | deploy.yaml only |
| Joint speed cap (hip, thigh, knee, wheel) | 19, 19, 9.5, 40 rad/s (no torque past it; wheel targets clipped; v1.2.2: the wheel motor curve keeps its 45 rad/s no-load speed, the wheel reaches 40) | deploy.yaml only |
| Policy rate | must be 50 Hz (`policy_dt` 0.02 s), otherwise `ValueError` | any |
| History at reset | filled with the current observation (v1.2.1: standing frames, see above) | deploy.yaml flag |
| Terrain friction | terrain friction wins over the wheel's (contact priority 2) | priority 1, see below |
| Leg–leg contacts | counted; reduce the score (below) | counted, no effect |

The caps are enforced on every physics step: in the PD / velocity law and the
DC-motor torque–speed clip, and as the MuJoCo actuator `ctrlrange` and joint
`actuatorfrcrange`. Details record `max_abs_torque_nm` and
`max_abs_joint_speed_rads` per joint, `torque_within_limits` and
`overspeed_frac` (fraction of steps where a joint ran > 5 % past its speed cap).
Note: the starter MJCF / deploy.yaml cap the wheel at 14 N·m; the effective
cap is the lower of the two, so with the starter files the wheel stays at 14 N·m.

**RC commands.** Scenarios marked `command_mode: rc` (the dash and
`lateral_shuffle`) give commands as stick fractions in [-1, 1] that are scaled
by the full-stick limits `vx_max`, `vy_max`, `wz_max`. For each key the first
found wins: explicit (`--vx-max`, `evaluate(vx_max=…)`), the policy's
deploy.yaml (top level or under `rc:` / `command_limits:` / `commands:` /
`teleop:`, keys `vx_max`, `vy_max`, `wz_max` and a few aliases), `commands:` in
`config.yaml`, then the suite defaults **3.0 m/s, 0.5 m/s, 1.0 rad/s** (v1.1 /
v1.2; v1.2.1: `vx_max` **5.0 m/s**). The values used are written to
`results.json` under `suite_config.command_limits` with their source. The
v1.1 / v1.2 default 3.0 is below the wheel no-slip ceiling of about 3.4 m/s at
40 rad/s × 0.086 m; the v1.2.1 default 5.0 is the RC full stick (provisional)
and lies above it. Set it to your robot's real full-stick speed.

**Friction.** v1 gave the terrain geoms the same contact priority as the
wheels (1), so MuJoCo used the larger of the two frictions (wheel 0.8) and the
low-friction patches in `low_friction` had no effect. v1.1 uses priority 2 so
the terrain value applies: grass-like 0.6, marble-like 0.4 (assumed values,
typical for rubber on grass / polished stone). v1 keeps priority 1 so its
results do not change.

## Results

```
results/
  results.json            summary (schema below)
  videos/<scenario>.mp4   chase camera, first episode
  details/<scenario>.json full per-trial / per-segment / per-push metrics
```

```jsonc
{
  "schema_version": 1, "suite_version": "v1.1", "envsuite_version": "1.1.0",
  "manifest_sha256": "…", "seed": 0, "episodes": 1, "created_utc": "2026-01-01T00:00:00Z",
  "platform": {"system": "…", "machine": "…", "python": "…", "mujoco": "3.10.0", "numpy": "…"},
  "policy": {"path": "my_policy.py", "sha256": "…"},
  "scenarios": {
    "flat_tracking": {"fell": false, "falls": 0, "trials": 1, "episodes": 1,
      "mean_vx": 1.2, "rmse_vx": 0.3, "rmse_vy": 0.1, "rmse_yaw": 0.2, "cot": 0.8,
      "progress": 0.9, "duration_s": 44.0, "max_vx": 3.0, "termination_reason": "timeout",
      "score": 61.2}
  },
  "aggregate": {"score": 61.2, "falls": 0, "mean_rmse_vx": 0.3, "mean_cot": 0.8,
                "scenarios_run": 1, "complete_suite": false},
  "videos": {"flat_tracking": "videos/flat_tracking.mp4"},
  "suite_config": {"command_limits": {"vx_max": 3.0, "vy_max": 0.5, "wz_max": 1.0,
                   "source": "suite default"}, "history_init": "current", "policy_hz": 50.0,
                   "hw_torque_nm": [40, 40, 80, 40], "hw_velocity_rads": [19, 19, 9.5, 40],
                   "friction_priority": 2}   // v1.1 and later (v1.2.1 default: vx_max 5.0, history_init "standing")
}
```

| Metric | Definition |
|---|---|
| `fell`, `falls` | any / number of trials that ended in a fall |
| `mean_vx` | mean body vx [m/s] while the command vx > 0 (settle windows excluded) |
| `rmse_vx`, `rmse_vy`, `rmse_yaw` | RMS tracking error of vx, vy [m/s] and yaw rate [rad/s] (settle windows excluded); `null` if never measured |
| `cot` | cost of transport E / (m g d), E = ∫ Σ\|τ q̇\| dt; `null` if d < 1 m |
| `progress` | course scenarios: fraction of the course covered; others: path length / commanded path length, clipped to [0, 1] |
| `duration_s` | simulated seconds actually run (all trials) |
| `max_vx`, `max_stable_vx` | best 1 s mean vx; best held sweep step (`flat_speed_sweep`) |
| `leg_collision_s` | seconds with a contact between bodies of two different legs (also `_steps`, `_frac`, `_frac_under_vy` in details) |
| `dash` | dash scenarios: `time_to_distance_s` (go start → trunk at 100 m), `avg_speed_mps`, `peak_speed_mps`, `speed_tracking_err_frac` (RMS vx error / command), `rmse_vy`, `rmse_yaw_rate`, `yaw_drift_deg` (heading change at the mark), `lateral_offset_m` (y at the mark), `stop_time_s` / `stop_distance_m` (stop command → speed < 0.1 m/s for 0.5 s), `lane_exit`, `stalled`, `crossed` |
| `max_drift_m` | `stand_push_250n`: largest horizontal distance from where the robot stood |

With `episodes > 1` the numbers are means over episodes (`falls` is summed).

### Score

Per scenario, 0–100:

```
tracking   = exp(-(rmse_vx + rmse_vy + 0.5 * rmse_yaw))      # 0 if null
efficiency = 1 / (1 + cot)                                     # 0 if null
score      = 100 * progress * (1 - 0.5 * falls / trials) * (0.6 * tracking + 0.4 * efficiency)
```

Dash scenarios (`dash_100m*`, `dash_standing*`):

```
completion = 1 if the trunk crossed 100 m else 0.5 * progress
speed      = min(1, avg_speed / ref)                 # 0 if not crossed
             # ref = 5.0 m/s in v1.2.1 (the default vx_max), 3.5 m/s in v1.1 / v1.2
quality    = exp(-(rmse_vy + 0.5 * rmse_yaw + 2 * |yaw_drift_rad| + |lateral_offset| / 2.5))
stop       = exp(-stop_time / 2)                     # 0 if it never stopped
score      = 100 * completion * (1 - 0.5 * falls / trials) * (0.6 * speed + 0.25 * quality + 0.15 * stop)
```

`stand_push_250n`:

```
score = 100 * survived_frac * (1 - 0.5 * falls / trials)
            * (0.5 * mean(exp(-recovery_time / 1.0)) + 0.5 * exp(-max_drift / 0.5))
```

v1.1 multiplies every scenario score by `1 - 0.5 * min(1, leg_collision_s / 1.0)`
(one second of leg–leg contact halves it).

`aggregate.score` is the mean over the scenarios run; compare only full-suite
runs (`complete_suite: true`) with the same `suite_version` and `manifest_sha256`.
`aggregate.falls` sums falls; `mean_rmse_vx` / `mean_cot` average the non-null values.

## mjlab adapter (optional)

`envsuite.mjlab_adapter` builds the same terrains inside an mjlab environment
for training or GPU batch evaluation (`apply_to_env_cfg(cfg, name)`,
`ScheduleDriver`). Heights match the reference terrain within 5 mm. Pass
`suite="v1"` to `apply_to_env_cfg` / `terrain_generator_cfg` for v1 friction
priority, and `ScheduleDriver(cmd_scale=(vx_max, vy_max, wz_max))` for the RC
envs (default: the `suite=` defaults, else the latest suite that has the env); the dash envs switch to the stop command after 100 m as in the reference. mjlab uses
its own timestep and actuators, so official numbers always come from
`envsuite.evaluate` / `envsuite run`. Payloads are not injected by the adapter.

## Versioning

- Package `1.2.2` (tag `v1.2.2`): suites `v1.2.2` (default), `v1.2.1`, `v1.2`, `v1.1` and `v1`. Pin the tag when installing.
- Package `1.2.1` (tag `v1.2.1`): suites `v1.2.1` (default), `v1.2`, `v1.1` and `v1`.
- Package `1.2.0` (tag `v1.2.0`): suites `v1.2` (default), `v1.1` and `v1`.
- Every suite version keeps its own frozen manifest (`manifest_v1.json`,
  `manifest_v1_1.json`, `manifest_v1_2.json`, `manifest_v1_2_1.json`, `manifest_v1_2_2.json`) and stays runnable with `--suite`. The v1 envs keep
  their v1 digests inside v1.1; their *results* differ under v1.1 because the
  physics rules above changed.
- Bug fixes that do not change episodes: patch release, same suite version.
- Any change to scenarios, physics or metrics: new suite version and manifest.
  Results are comparable only within a suite version (`suite_version` +
  `manifest_sha256` in results.json).

## Development

```bash
uv sync --extra dev --extra plots && uv run pytest -q    # asset-dependent tests skip without DHAV_ASSETS_DIR
```

License: MIT (code only; the robot model is not included).

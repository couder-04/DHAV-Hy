# isaac-policy-bench

> **Cost:** a rented GPU bills until you **destroy** (or stop) it. Pull results first (`vast/pull.sh`), then destroy it (`vast/destroy.sh`).

Test a locomotion policy for the **DHAV-Hy wheeled-legged quadruped** in **NVIDIA Isaac Sim 5.1.0** with real-life ground, weather and hardware imperfections, and record a 100 m dash video with speed and tracking metrics.
The PhysX solver is left at its defaults (never tuned to make a policy stable). Results are evidence, not a guarantee of hardware behaviour: most environment values are assumptions (see `docs/ENVIRONMENT_EVIDENCE.md`).

## 1. Reproduce and run

You need: a GPU machine with Isaac Sim 5.1.0 (`/isaac-sim/python.sh`, RT-core GPU such as RTX 4090) and `ffmpeg`; a laptop with `pip install -r requirements-laptop.txt`; the DHAV-Hy robot files; your policy (`final.pt` + its `deploy.yaml`).

```bash
# 1. robot description (own license, not in this repo; docs/ROBOT_ASSETS.md). Copies from a folder you already have:
bash scripts/fetch_robot_assets.sh /path/to/xterra_loco/mjlab/assets/dhav1w

# 2. register your policy: copies it and builds assets/policies/<name>/robot.yaml from ITS deploy.yaml
#    (obs history, kp/kd, wheel limit, command range; physics step 1 ms, policy rate kept)
python scripts/policy_add.py --src /path/to/submission --name mypolicy

# 3. on the GPU machine (bash vast/push.sh uploads the project; see vast/ for Vast.ai helpers), inside the Isaac container:
export ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES
bash vast/on_instance_setup.sh
/isaac-sim/python.sh scripts/convert_robot.py
/isaac-sim/python.sh scripts/build_field.py --env amateur_pitch_dry --no-mdl
/isaac-sim/python.sh scripts/build_field.py --env amateur_pitch_wet --no-mdl

# 4. 100 m dash with video (policy folder, environment, ideal|nominal, seed, record|norecord)
bash vast/record_dash.sh mypolicy amateur_pitch_dry ideal 0
bash vast/record_dash.sh mypolicy amateur_pitch_wet nominal 0

# 5. any scenario / several seeds / no video
/isaac-sim/python.sh scripts/run_policy.py --backend isaac --policy-dir assets/policies/mypolicy \
    --scenarios dash_100m,factor_probe --profiles ideal,nominal --seeds 3 --env amateur_pitch_wet --out results/mypolicy_wet

# 6. pull results to the laptop (before destroying the machine)
bash vast/pull.sh
```

Outputs: `results/dash_<policy>_<env>_<profile>_s<seed>/` with `metrics.jsonl` (peak and mean speed, rmse of vx, distance, finish time, fall report), `steplogs/` (speed vs command over time) and `videos/*.mp4`.
Speed table (command, peak, mean, sustained 2 s, tracking error): `python scripts/dash_report.py results/dash_*`.
Recording never stops at the event: 5 s after a fall; after the finish line until the robot has stopped. Every fall also stores the exact hardware draw and the ground state where it fell.
Optional benchmark with a scorecard (which parameter makes the policy fall, and at what value): `bash vast/bench.sh assets/policies/mypolicy mypolicy`, details in `docs/BENCHMARK.md`.

## 2. Environment model (`configs/environment.yaml`, presets `lab_flat`, `amateur_pitch_dry`, `amateur_pitch_wet`)

Each wheel feels the ground under it at its position (x, y). Symbols: w = moisture (0 dry to 1 soaked), m = mud amount (0 to 1), N = wheel load, v = wheel velocity.

| What | Formulation (defaults) |
|---|---|
| **Uneven terrain** | z(x,y) = swell + bumps + divots + crown. Swell and bumps: random-phase sum of plane waves, log-uniform wavelength, rms-scaled (swell 8-25 m, 15 mm; bumps 1-3 m, 6 mm). Divots: Gaussians, 1-4 cm deep, radius 0.25-0.6 m, 5 per 100 m². Crown: 5 cm x (1 - (y/half_width)²). Height grid 0.25 m, same grid for Isaac collider and visual mesh. Scaled to the FIFA 3 m straightedge test. |
| **Friction** | mu = mu_dry (1 + 0.10 n(x,y)) (1 - 0.35 w), blended to mu_mud = 0.25 by m, clipped to [0.10, 1.0]. mu_dry = 0.65; n = unit-variance noise, correlation length 3 m. |
| **Slip-dependent friction** | slip s = (omega r - v_fwd) / max(abs(omega r), abs(v_fwd), 0.3); mu scaled by 0.85 + 0.15 exp(-abs(s)/0.15). |
| **Rolling resistance** | Wheel torque tau = rr N tanh(omega/omega0), rr in metres (unitless = rr/0.086): dry 0.0043 x (1 + 0.6 w), blended to 0.0172 by m, plus 0.004 per kg of carried mud. |
| **Soft ground** | Spring-damper contact per wheel: stiffness k = 28000 (dry) / 7000 (wet) / 2200 (mud) N/m blended by w and m, damping 2 x 0.3 x sqrt(k m_eff). Plus compaction resistance R = b k_s z^(n+1)/(n+1) with p = N/(b L) = k_s z^n (b wheel width, L patch length, k_s 4e6 / 2e6 / 8e5 Pa, z capped 1 / 1.5 / 3 cm), opposing motion. |
| **Wet and mud patches** | Gaussian blobs of moisture (radius 2-6 m, 0.6-1) and mud (radius 1.5-4 m); the wet preset also places fixed patches on the dash lane; weather moisture 0.5 in the wet preset. |
| **Mud on the wheel** | Drag F = -20 m v N s/m, capped at 0.3 N. Suction F = -25 m (1 - e^(-t/1.5 s)) v/max(abs(v), 0.1) N. Carried mud: dk/dt = 0.02 abs(v) m (1 - k/0.25) - 0.15 min(abs(omega)/30, 1)(1 + 2(1 - m)) k kg per wheel. |
| **Air drag and wind** | F = -0.5 rho Cd A abs(v - u)(v - u), rho 1.225, Cd 1.05, A 0.087 m² (projected from the robot's shapes); wind u = steady (0-3 m/s, random direction) + Ornstein-Uhlenbeck gusts (sigma 1 m/s, tau 3 s). |
| **Battery sag** | P_el = max(P_mech, 0)/0.85 + copper loss (0.04 tau² per joint); sag = 0.04 per kW; charge 300 Wh from 90 %; torque scale = (1 - 0.12 (1 - soc)²)(1 - sag). |
| **Motor heating** | C dT/dt = P_loss - (T - 25 C)/R per joint (C 60 J/K, R 3 K/W); torque scale falls linearly from 1 at 100 C to 0.5 at 150 C. |

The torque envelope of every joint is multiplied by (battery scale) x (heat scale) x (profile strength). `amateur_pitch_dry` turns on terrain, friction field, air drag and slip friction. `amateur_pitch_wet` adds moisture 0.5, puddles and mud on the lane, mud on the wheels, battery and heating.
Each value is tagged SOURCED / ANCHORED / COMPUTED / ASSUMPTION in the YAML; `docs/ENVIRONMENT_EVIDENCE.md` says which. Isaac Sim has no rolling-friction parameter, so rolling resistance is an explicit wheel torque; soft contact is written to the wheel material once per policy step.

## 3. Ideal and nominal hardware (`--profiles`)

**`ideal`**: no imperfection. Commands and sensors are exact, no delay, nominal motor torque envelope, no extra joint losses, no mass error.

**`nominal`**: one random hardware realisation per seed (seeded, reproducible). Ranges are the policy authors' own sim2real estimates (`core/perturb.py`), not measurements of your robot:

| Knob | Draw | Applied as |
|---|---|---|
| Action delay / jitter | U(0, 20) ms / +-2 ms | targets reach the motors after the delay, 1 ms resolution |
| Observation delay | U(0, 10) ms | the whole sensor frame is older |
| Frame dropout | 1 % per step | previous reading repeats |
| Gyro noise / bias / drift | N(0, 0.01) rad/s / U(+-0.02) rad/s per axis / 2e-5 rad/s per sqrt(step) | added to angular velocity |
| IMU mounting tilt | U(+-2 deg) per axis | rotates gyro and gravity vectors |
| Joint sensors | position N(0, 0.001) rad, quantised 0.0005 rad; velocity N(0, 0.05) rad/s | added to observations |
| Motor strength | per joint U(0.85, 1.05) | scales the torque envelope |
| kp, kd error | per joint 1 + U(+-0.10) | scales the PD gains |
| Battery sag | U(0, 10 %) of torque, linear over 60 s | scales the torque envelope |
| Joint losses | leg damping U(0, 0.3), leg friction U(0, 0.3), wheel damping U(0, 0.05), wheel friction U(0, 0.10) | tau -= d dq + f tanh(dq/0.05) |
| Ground friction / rolling scale | U(0.85, 1.10) / U(0.5, 1.5) | multiplies mu / rolling resistance |
| Mass / centre of mass | U(+-1.5) kg / U(+-2 cm) per axis | changes the trunk mass and COM |

Other profiles: `one:key=value;...` (ideal with only these knobs, exact values, e.g. `one:action_delay_ms=40`), `one:deploy_noise=1` (the uniform observation noise declared in the policy's `deploy.yaml`, which policies are often trained with), `nomdrop:group` and `nomonly:group` (the nominal draw with a group removed or alone). Separate several profiles with `|`.

## 4. Prompt for your coding agent

Paste this into your agent (Claude Code or similar) in a clone of this repository, and fill in the three paths.

```text
Set up and run the Isaac Sim policy pipeline in this repository, using README.md as the only source of instructions. Inputs:
- POLICY_DIR: <folder with my final.pt and deploy.yaml>
- ROBOT_DIR: <my copy of the DHAV-Hy robot description: xmls/, urdf/, meshes/, LICENSE>
- GPU access: <ssh host and port of my Isaac Sim 5.1.0 machine, or "none yet">

Do this, and stop and report if a step fails:
1. pip install -r requirements-laptop.txt and run pytest tests (skips need the robot files).
2. bash scripts/fetch_robot_assets.sh ROBOT_DIR, then python scripts/policy_add.py --src POLICY_DIR --name mypolicy.
3. Push the project to the GPU machine (vast/push.sh with SSH_HOST and SSH_PORT), then run setup, convert_robot.py and build_field.py for amateur_pitch_dry and amateur_pitch_wet as in README section 1. Install ffmpeg if missing.
4. Record the 100 m dash with video (vast/record_dash.sh) for ideal and nominal on both pitches (nominal: also seeds 1 and 2 without video), then pull the results.
5. Report per run: finished or fell, time of fall and where, the table from `python scripts/dash_report.py results/dash_*` (command, peak, mean and sustained speed, rmse of vx), and for each nominal fall the hardware draw and ground state from fall_report. Give the video paths. Say which runs you did not do.
Rules: never write keys or tokens into files (use environment variables); never rent, stop or destroy a machine without asking me; do not commit assets/ (robot files have their own license); do not change PhysX solver settings to make the policy stable; use the policy's own deploy.yaml for kp/kd; report failures and falls as they are; do not claim something ran on Isaac Sim unless it did.
```

## 5. License

Code: no license chosen yet (add a `LICENSE` file). The DHAV-Hy robot description is not part of this repository and has its own license (`docs/ROBOT_ASSETS.md`); publications using it must name DHAV-Hy and credit xTerra Robotics.

# DHAV-Hy Sim-to-Real Benchmark

A benchmark that answers one question for a locomotion policy of the **DHAV-Hy wheeled-legged quadruped**:

> *Before this policy goes on the real robot, how much real-world imperfection can it take?*

You give it a policy. It runs that policy in plain MuJoCo (CPU, no GPU needed) under 44 real-world
factors (weak battery, hot motors, sensor delay, gear slack, wind, slippery wheels, a sloppy simulator, ...), each at
four strengths, plus all of them at once, plus a search for the worst combination. You get a per-factor
**margin** ("this policy still works up to 40 ms delay"), pass/fail **gates**, and an HTML report.

It works on **any** policy that speaks the benchmark's input/output contract (a `.pt` / `.onnx` file, or a small
Python wrapper), and on **any environment of the upstream evaluation suite** (`rough_10cm`, `mixed_course`,
`stress_voltage`, `turn_at_speed`, ... 39 in total) as well as four built-in scenarios, so it can be used to compare
policies or to check a new one.

> **Read this first.** Every factor range in this repo is an **assumed value**. There was no real robot to measure.
> A PASS means *the policy tolerates those assumed ranges in simulation*. It is not proof the policy will work on hardware.
> The ranges are meant to be replaced with measured ones (see [Replace the guessed ranges](#replace-the-guessed-ranges)),
> and hardware should still be brought up in stages (see [Using this before hardware](#using-this-before-hardware)).

---

## Contents

1. [Quick start](#quick-start)
   - [Judge a policy (start here)](#judge-a-policy-start-here)
2. [What is and is not in this repo](#what-is-and-is-not-in-this-repo)
3. [The policy contract (what your policy must accept and return)](#the-policy-contract)
4. [Testing your policy](#testing-your-policy)
5. [Command-line reference](#command-line-reference)
6. [What the benchmark does](#what-the-benchmark-does)
7. [The 44 real-world factors](#the-44-real-world-factors)
8. [Scoring, margins and gates](#scoring-margins-and-gates)
9. [Output files and how to read the report](#output-files-and-how-to-read-the-report)
10. [Replace the guessed ranges](#replace-the-guessed-ranges)
11. [Python API](#python-api)
12. [Everything that is taken care of](#everything-that-is-taken-care-of)
13. [Known limitations](#known-limitations)
14. [Using this before hardware](#using-this-before-hardware)
15. [Repository layout](#repository-layout)
16. [Tests and CI](#tests-and-ci)
17. [Troubleshooting](#troubleshooting)
18. [The frozen evaluation suites underneath](#the-frozen-evaluation-suites-underneath)
19. [What changed compared to the upstream suite](#what-changed-compared-to-the-upstream-suite)
20. [Mathematics](#mathematics)
21. [License and attribution](#license-and-attribution)

---

## Quick start

Python 3.10 – 3.13. With [uv](https://docs.astral.sh/uv/):

```bash
unzip dhav-sim2real-bench.zip && cd dhav-sim2real-bench
uv sync --extra dev --extra torch          # add --extra onnx for .onnx policies
```

or with pip: `pip install -e ".[dev,torch]"`.

**Point it at the robot model.** The robot files are *not* shipped (their license restricts redistribution).
You need the folder that contains `xmls/dhav1w.xml` and `meshes/`:

```bash
export DHAV_ASSETS_DIR=/path/to/dhav1w                 # Linux / macOS
$env:DHAV_ASSETS_DIR = "C:\path\to\dhav1w"             # Windows PowerShell
```

(or `--assets-dir DIR`, or copy `config.example.yaml` to `config.yaml` and set `robot.assets_dir`).

**Check the setup, then run:**

```bash
uv run envsuite check                                   # assets, MuJoCo, rendering
uv run python -m envsuite real --policy zero --out report_zero --scenarios quick --factors cmd_delay_leg --combined 0 --adversarial 0
                                                       # ~1 minute smoke test (a policy that never moves: expect NOT READY)
uv run python -m envsuite real --policy path/to/policy.pt --dry-run --workers 4        # what would run + a rough time estimate
uv run python -m envsuite real --policy path/to/policy.pt --out report --workers 4     # the default run (~40 min with 4 workers)
```

Open `report/report.html`. The process exit code is `0` for PASS, `1` for NOT READY, `2` for an error.

---

## Judge a policy (start here)

One command takes any policy and writes a judgement with graphs showing what fails and where:

```bash
uv sync --extra torch --extra plots                    # once (add --extra onnx for .onnx policies)
export DHAV_ASSETS_DIR=/path/to/dhav1w                 # once per shell (folder with xmls/dhav1w.xml)
uv run envsuite check                                  # 1. assets, MuJoCo and rendering are found
uv run envsuite judge --policy path/to/policy.pt --profile quick --workers 4 --out judge_out   # 2. a few minutes
uv run envsuite judge --policy path/to/policy.pt --profile standard --workers 4 --out judge_out # 3. the real run
```

`policy.pt` is an exported TorchScript or rsl_rl checkpoint (or `.onnx`). Put its `deploy.yaml` next to it, or pass
`--deploy FILE`. Open `judge_out/judgement.html` (or read `judgement.md`). Exit code `0` = PASS, `1` = CONDITIONAL or
NOT READY.

| Profile | What runs | Time (4 workers) |
|---|---|---|
| `quick` | 4 performance scenarios + 2 robustness scenarios, small combined and worst-case budgets | minutes |
| `standard` | 11 performance scenarios (speed sweep, top speed, standing dash with and without payload, slopes, payload centre of mass, push, friction, voltage, delay, turning) + the 6-scenario robustness run | about an hour |
| `full` | every scenario of the suite + the robustness run | hours |

Run `uv run envsuite real --policy P --dry-run` to see the exact robustness plan and a time estimate first.

**What you get in `judge_out/`**

| File | Content |
|---|---|
| `judgement.md` / `judgement.html` | The verdict (PASS / CONDITIONAL / NOT READY) with reasons, where it fell (scenario, trial, time, peak tilt), fastest clean run, speed response and where it collapses, self-collision rows, weakest real-world factors, gates, combined stress, worst case. The HTML has the graphs embedded. |
| `judgement.json` | Every number quoted in the text. |
| `graphs/where_it_fell.png` | Peak tilt for every trial of every scenario; red = fell, with the time of the fall. |
| `graphs/speed_response.png` | Commanded vs delivered speed. |
| `graphs/self_collision.png` | Seconds of leg-on-leg contact per trial (only if any). |
| `graphs/factor_margin.png`, `graphs/factor_by_scenario.png` | Levels passed per factor; which scenario each weak factor breaks. |
| `performance/results.json` | Raw per-trial results of stage 1 (`envsuite run`). |
| `robustness/report.html`, `robustness/bench.json` | Stage 2 (`envsuite real`), including its ideal-vs-real graph for each factor. |

How to read it: **PASS** = no falls and every gate passed in the scenarios run. **CONDITIONAL** = falls outside the
stated operating range, leg-on-leg contact, or a failed robustness gate. **NOT READY** = a fall in a nominal trial or a
failed baseline / parity / start gate. These are simulation results under the **assumed** ranges in
[`docs/RANGE_EVIDENCE.md`](docs/RANGE_EVIDENCE.md); they are not proof for the real robot. The suite does not log
minimum leg clearance, so near misses without contact are not reported.

`--skip-performance` / `--skip-robustness` rebuild the judgement from an earlier run's files in the same `--out` folder.
The individual stages stay available as `envsuite run` and `envsuite real`.

**Check that the tool itself works** (no policy needed): `uv run pytest -q` (set `DHAV_ASSETS_DIR` so the robot tests are
not skipped), then the smoke test above with `--policy zero`, which must report NOT READY because a policy that never
moves cannot pass.

---

## What is and is not in this repo

**In:**

| Part | What it is |
|---|---|
| `envsuite/real_bench.py` | The benchmark runner (sweeps, combined stress, worst-case search, parity check, report). |
| `envsuite/factors.py` | The registry of the 44 real-world factors, their levels and where each range comes from. |
| `envsuite/realism.py` | The simulation of those effects (`Realism`, `RealismState`). |
| `envsuite/bench_scenarios.py` | The four scenarios the benchmark runs. |
| `envsuite/sim.py`, `contract.py`, ... | The frozen DHAV-Hy evaluator (physics loop, motor model, observation builder) with small opt-in hooks. |
| `docs/MATH.pdf` (+ `.tex`) | Every equation in the benchmark. |
| `tests/` | ~230 tests, including the frozen-suite hash tests. |
| `examples/` | A policy template and a trivial example policy. |

**Not in:**

* **The robot model** (`dhav1w.xml` and meshes). Supply your own copy (see above).
* **Any policy weights.** Bring your own.
* **Training code.** This repo only *evaluates*.

---

## The policy contract

The benchmark feeds your policy an observation vector every **20 ms (50 Hz)** and expects 16 numbers back.
This is the same contract the DHAV-Hy starter kit uses for sim2sim deployment.

**Joints** (order everywhere): `FL, FR, RL, RR` legs, each `(hip, thigh, calf, wheel)` → 16 joints.

**Action** `a` (16 floats, per joint in the order above), clipped to ±100:

| Joint | Meaning | Target |
|---|---|---|
| hip | position | `default + 0.125 · a` |
| thigh, calf | position | `default + 0.25 · a` |
| wheel | velocity | `5.0 · a` rad/s (clipped to the hardware cap) |

**Observation, one frame (60 floats):**

| Term | Size | Notes |
|---|---|---|
| velocity command (vx, vy, wz) | 3 | |
| base angular velocity × 0.25 | 3 | body frame |
| projected gravity | 3 | gravity direction in the body frame |
| joint position relative to default | 16 | wheels zeroed |
| joint velocity × 0.05 | 16 | |
| last action | 16 | the raw action returned last step |
| pose command (height, pitch, roll) | 3 | (57-float frame if the policy has no pose command) |

**History:** by default 6 frames, laid out *term-major, oldest first* (all history of term 1, then term 2, ...): 360 floats.
**If your policy ships a `deploy.yaml`** next to its weights, that file overrides the layout (history length, joint order, scales, limits).
For example several RMA-style policies use a 25-frame history (1500 floats).
`python examples/custom_policy_template.py` prints the exact layout.

**Physics each step:** legs follow a position PD law, wheels a velocity law, then a DC-motor torque–speed limit
(and the organiser's hardware caps 40/40/80/40 N·m, 19/19/9.5/40 rad/s) clips the torque. Details: `docs/MATH.pdf`, section 2.

---

## Testing your policy

`--policy` accepts:

| You give | Example | Notes |
|---|---|---|
| TorchScript / rsl_rl checkpoint | `model.pt` | needs `--extra torch`; picks up `deploy.yaml` (and `agent.yaml`) next to it |
| ONNX | `model.onnx` | needs `--extra onnx` |
| Python file | `my_policy.py` | must define `make_policy()` returning an object with `act(obs)` |
| Module / attribute | `my_pkg.pol:make_policy` or `file.py:attr` | |
| Baselines | `zero`, `random` | `zero` holds the stance and never moves, so it must **fail** the baseline gate |

**If your policy's input layout differs** (other history length, a gait phase, internal state) you get a clear error such as
`actor expects 76 inputs; contract gives 1500`. Write a thin wrapper that rebuilds your policy's input from the benchmark's
observation: copy `examples/custom_policy_template.py`, fill in `act`, and pass the file as `--policy`.
Clear any internal state in `reset(seed)`, which is called at the start of every trial.

**Pass the exported file, not the training checkpoint.** The benchmark's parity check compares the policy's actions in
float32 vs float64 on a recorded rollout; pass `--reference TRAINING_CHECKPOINT` to also compare against the original.

---

## Command-line reference

```
python -m envsuite real --policy SPEC [--out DIR] [options]
```

| Option | Default | Meaning |
|---|---|---|
| `--policy SPEC` | required | policy (see above) |
| `--out DIR` | `real_report` | output folder |
| `--scenarios` | `default` | a preset, a built-in scenario, **any original environment id**, or `env_id:trial_name`; comma-separated (see [Scenarios](#scenarios-presets-and-any-original-environment)) |
| `--max-trials N` | 3 | environments made of many trials (`cmd_sweep_flat`: 41, `terrain_sweep_*`: 17, ...) are sampled: first, middle, last; `0` runs all |
| `--include-dash` | off | include the ~107 s dash environments in presets (they are skipped otherwise) |
| `--vx-max / --vy-max / --wz-max` | from `deploy.yaml`, else suite default | full-stick speeds that convert fractional commands (RC-mode environments) to m/s |
| `--mrs M` | `vx_max` | top speed that converts the fractional forward commands of dash / turn environments |
| `--dry-run` | off | print the scenarios, the number of trials and a rough time estimate, run nothing |
| `--factors a,b,c` | all 44 | only these factors (names in the table below) |
| `--seeds N` | 1 | seeds per case (more seeds = finer success rates, slower) |
| `--workers N` | 1 | parallel processes (each loads the policy; use ≈ number of CPU cores) |
| `--combined N` | 24 | points of the combined-stress set (0 = skip) |
| `--adversarial B` | 24 | budget of the worst-case search (0 = skip) |
| `--ranges FILE` | built-in | YAML overriding factor levels (see below) |
| `--reference SPEC` | none | second policy for the parity comparison |
| `--deploy FILE` | auto | `deploy.yaml` (default: found next to the weights) |
| `--assets-dir DIR` | env var | robot asset folder |
| `--suite V` | latest | frozen physics profile (`v1.2.3` default: the measured P50 legs and 34 rad/s wheel; `v1.2.2` and older keep the deploy.yaml DC law) |

Other commands (the upstream frozen suite): `envsuite list`, `envsuite run`, `envsuite plot`, `envsuite check`.

**How long does it take?** Roughly 0.4 s of CPU per simulated second (measured 0.37 on a laptop with a GPU policy; it depends on your policy and machine).
Each scenario needs about 169 trials (44 factors × 4 levels + baseline + 24 combined + 24 worst-case). Estimates with `--workers 4`:

| Preset | Scenarios | Rough time |
|---|---|---|
| `quick` | 2 | ~10 min |
| `default` (default) | 6 | ~40 min |
| `core` | 12 | ~100 min |
| `full` | 80 (every original environment, trials sampled, dash off) | ~6 h |

Use `--dry-run` for the exact numbers for your selection. To go faster: `--factors a,b,c`, `--combined 0 --adversarial 0` (saves ~28%),
more `--workers`. Keep the machine plugged in and awake: sleeping freezes the run.

---

## What the benchmark does

Five stages, all on top of the same simulator:

1. **Parity check.** Runs the policy once on a nominal trial, records every observation, and replays them as float32 and float64 (and against `--reference`).
   Catches export bugs and non-finite actions.
2. **One-at-a-time sweep.** Each factor alone, at its four levels (mild → severe), on every scenario, plus a no-factor baseline.
   Result: a **margin** per factor.
3. **Combined stress.** All 44 factors at once. `N` points from a low-discrepancy (Halton) sequence, each factor drawn between nominal and the second level.
   Result: a success rate with a 95% Wilson interval.
4. **Worst-case search.** Random search followed by local refinement at the third level, looking for the factor mix that hurts the most.
   Result: the worst combination found, and whether it made the policy fall.
5. **Report + gates.** `bench.json` and `report.html`.

### Scenarios: presets and any original environment

A *scenario* is one environment trial; the real-world factors are switched on while the policy runs in it.
`--scenarios` takes any mix of:

* **a preset**

  | Preset | Contents |
  |---|---|
  | `quick` | `flat_cruise`, `ripples` |
  | `default` | `quick` + `push`, `rough_10cm`, `steps_10cm`, `slopes_15deg` (flat, bumps, pushes, stairs, slopes) |
  | `core` | the 4 built-in scenarios + `rough_5cm`, `rough_10cm`, `steps_10cm`, `slopes_15deg`, `push_recovery`, `low_friction`, `flat_tracking`, `mixed_course` |
  | `bench` | the 4 built-in scenarios only |
  | `full` | the 4 built-in scenarios + **every** original environment (long) |

* **a built-in scenario** (each starts with a 1 s stand; the lane is 3 m to each side, leaving it ends the trial as `off_course`):

  | Scenario | What | Speed |
  |---|---|---|
  | `flat_cruise` | flat ground, 8 s | 2.0 m/s |
  | `ripples` | sinusoidal ripples, 4 cm amplitude, 0.9 m wavelength, x = 2–24 m | 1.0 m/s |
  | `curbs` | five 8 cm full-width curbs, 1.5 m deep, every 3 m | 1.0 m/s |
  | `push` | three alternating sideways velocity kicks of 1.0 m/s at t = 5, 9, 13 s | 1.0 m/s |

* **any original environment** of the upstream suite, by its id (`envsuite list` prints them): `rough_10cm`, `mixed_course`,
  `slopes_15deg`, `flat_tracking`, `push_recovery`, `payload_shift`, `cmd_sweep_flat`, `terrain_sweep_stairs`, `top_speed_fine`,
  `stress_voltage`, `stress_kt`, `turn_at_speed`, `dash_standing`, ... (39 ids).
* **one trial of an environment**: `env_id:trial_name`, e.g. `terrain_sweep_uneven:vx2.0`.

**How the different kinds of environment are handled**

| Kind of environment | What happens |
|---|---|
| Several trials in one environment (`cmd_sweep_flat` 41, `terrain_sweep_*` 17, `top_speed_fine` 21, `stress_*` 3–8, `payload_shift` 6) | Sampled: `--max-trials N` (default 3) picks evenly spaced trials including the first and last. `--max-trials 0` runs all. The report lists what was sampled. |
| The environment already defines a stress (`stress_voltage`, `stress_kt`, `stress_kp`, `stress_cmd_delay`, `stress_obs_delay`) | **Kept, never overwritten.** A factor on the same field is combined with it: multiplied for gains (voltage, torque constant, kp), added for delays. Fields the factor does not touch stay as the environment has them. |
| Commands given as fractions of a max speed (`rc` mode) | Converted to m/s with the full-stick speeds (`--vx-max` etc., else the policy's `deploy.yaml`, else the suite default). |
| Commands as fractions of the top reliable speed (`mrs` mode: `dash_*`, `turn_at_speed`) | Converted with `--mrs`; if not given, `vx_max` is used (the same fallback the upstream evaluation uses when no top speed was measured). |
| Dash environments (~107 s per trial) | Left out of presets unless `--include-dash`; kept if you name them yourself. |
| Payloads, per-trial terrain, position-triggered pushes | Built per trial; handled by the evaluator as in the frozen suite. |

The success rule is the same everywhere (finish or time out, and cover at least half the commanded forward speed), so on environments
whose commands are beyond what your policy can do (for example `flat_speed_sweep`, which asks for up to 5 m/s) the **baseline fails and the scenario is excluded from the
margins and reported as a baseline problem**; it does not make every factor look fatal.

---

## The 44 real-world factors

All ranges are **assumed** (`source: assumed`). Levels run mild → severe.

A check of every range against sources I opened and read (named papers, a public config and one datasheet comparison), with what is and is not supported, is in [`docs/RANGE_EVIDENCE.md`](docs/RANGE_EVIDENCE.md). It is evidence, not proof.

**Actuation**

| Factor | Simulates | Levels |
|---|---|---|
| `supply_voltage` | battery below nominal | 0.95, 0.85, 0.75, 0.65 × |
| `torque_constant` | weaker motors | 0.95, 0.85, 0.75, 0.65 × |
| `leg_kp` | softer leg control gain | 0.9, 0.75, 0.6, 0.5 × |
| `strength_mismatch` | each joint a bit different (std of a per-joint torque scale) | 0.03, 0.06, 0.10, 0.15 |
| `joint_friction` | sticky joints (Coulomb, legs) | 0.2, 0.5, 1.0, 2.0 N·m |
| `battery_sag` | voltage drops with mechanical power | 0.02, 0.05, 0.10, 0.15 per kW |
| `backlash` | gear play: encoder lags the real angle by up to half the play | 0.002, 0.005, 0.01, 0.02 rad |
| `joint_compliance` | transmission flex: encoder reads angle + c·torque | 0.0002 – 0.002 rad/(N·m) |
| `thermal_derating` | hot motors lose torque (start temperature; heating with torque²) | 85, 95, 105, 115 °C |

**Timing**

| Factor | Simulates | Levels |
|---|---|---|
| `cmd_delay_leg`, `cmd_delay_wheel` | motors respond late | 10, 20, 40, 60 ms |
| `obs_delay` | sensor data arrives late | 10, 20, 40, 60 ms |
| `cmd_jitter` | delay varies each step (uniform 0..x) | 5, 10, 20, 40 ms |
| `frame_drop` | policy sees a stale observation | 1, 3, 6, 10 % of steps |
| `action_filter` | smoothing between policy and motors | 0.2, 0.4, 0.6, 0.8 |
| `control_rate_jitter` | policy period varies ±x | 5, 10, 20, 30 % |

**Sensing**

| Factor | Simulates | Levels |
|---|---|---|
| `gyro_bias` | gyroscope offset (per trial) | 0.005, 0.01, 0.02, 0.04 rad/s |
| `gravity_bias` | tilt-sensor offset | 0.005 – 0.04 |
| `encoder_offset` | joint zero set wrongly (per leg joint) | 0.005, 0.01, 0.02, 0.04 rad |
| `encoder_quant` | coarse angle steps | 0.0005, 0.001, 0.003, 0.006 rad |

**Dynamics**

| Factor | Simulates | Levels |
|---|---|---|
| `air_drag` | quadratic drag on the trunk (wind optional in the API) | 0.2, 0.5, 1.0, 2.0 N/(m/s)² |
| `trunk_mass_error` | real robot heavier / lighter (std of scale) | 0.03, 0.06, 0.10, 0.15 |
| `trunk_com_error` | centre of mass in the wrong place | 0.005, 0.01, 0.02, 0.03 m |
| `cable_drag` | constant force against motion | 1, 3, 6, 10 N |
| `cable_tug` | random, time-correlated sideways pull | 1, 2, 4, 8 N std |

**Contact**

| Factor | Simulates | Levels |
|---|---|---|
| `wheel_slip` | less grip (fraction of sliding friction lost) | 0.2, 0.4, 0.55, 0.7 |
| `rolling_resistance` | wheel harder to roll (MuJoCo rolling-friction coefficient) | 0.001, 0.003, 0.006, 0.012 |
| `tyre_softness` | squashier tyre/ground contact (solver time-constant grows by 1+x) | 0.5, 1, 2, 4 |

**Simulator sensitivity** (these perturb the *simulator*, to check the policy isn't overfit to one physics setting)

| Factor | Simulates | Levels |
|---|---|---|
| `sim_timestep` | physics step × s (policy period stays an exact multiple) | 0.5, 2, 4, 8 × |
| `solver_iterations` | contact solver iterations × s | 0.5, 0.25, 0.1, 0.05 × |

**Added for the "Sim-to-real cases" checklist (14 factors; all ranges assumed)**

| Factor | Simulates | Levels |
|---|---|---|
| `compute_time` | network compute time (Pi 4) added to every command delay (T7) | 5, 10, 20, 30 ms |
| `cmd_jitter_sticky` | delay (0 to 20 ms) redrawn only now and then, otherwise held (T3) | hold prob 0.5, 0.8, 0.9, 0.95 |
| `gyro_noise` | extra gyro white noise, on top of the suite's fixed 0.02 (S1) | 0.02, 0.05, 0.1, 0.2 rad/s |
| `gyro_drift` | random-walk drift of the gyro bias (S2) | 0.0005, 0.001, 0.002, 0.005 rad/s/√s |
| `gravity_lag` | IMU filter lag on the gravity direction (S4) | 20, 40, 70, 100 ms |
| `joint_vel_noise` | extra joint-speed noise, on top of the suite's fixed 0.05 (S6) | 0.1, 0.25, 0.5, 1.0 rad/s |
| `joint_vel_from_angles` | leg speed worked out from the noisy, coarse angle (S6) | blend 0.25, 0.5, 0.75, 1.0 |
| `leg_kp_stiff` | stiffer leg gain (`leg_kp` only goes softer) | 1.1, 1.2, 1.4, 1.6 × |
| `leg_kd`, `wheel_kd` | damping gain differs | 0.8, 1.2, 1.5, 2.0 × |
| `joint_damping` | gearbox viscous drag (MuJoCo joint damping) | 0.5, 2, 4, 8 × |
| `wheel_friction` | sticky wheel joints (Coulomb) | 0.05, 0.1, 0.2, 0.4 N·m |
| `wheel_clip` | wheel speed clip below the suite's 40 (a higher 45 is not modelled) | 38, 35, 30, 25 rad/s |
| `torsional_friction` | tyre spin resistance (evaluator builds differ) | 0.005, 0.01, 0.03, 0.05 m |

`compute_time` above 20 ms is only approximated by the extra delay; a real loop would also overrun its period.

**Start and format checks (F1, F3)**: `envsuite real` also runs `history_start` (starts the policy with each history
fill: copies of the first frame, standing frames, zeros; passes if there is no fall and no leg collision in the first
2 s) and `history_layout` (feeds the same observations term-major and step-major and reports how much the actions
change; if they change, `deploy.yaml` must declare `history_layout: term_major_oldest_first`). Both are gates.

**Simplifications to be aware of:**

* Backlash and compliance change what the **encoder reports**; the torque that reaches the output is not delayed through the gap.
* Contact effects (`wheel_slip`, `rolling_resistance`, `tyre_softness`) are applied to the **ground** geometry (tyre and ground lumped),
  because the terrain's contact parameters take priority over the wheel's. `rolling_resistance` switches on a higher MuJoCo contact
  dimension and sets torsional friction to zero so that **only rolling resistance** changes, not turning resistance.
* The thermal model is first-order with **assumed** constants (25 °C ambient, derating 80 → 120 °C to 50 % torque, RC = 96 s).
* Current limit is the peak-torque term of the DC-motor curve, which is always on.

Exact equations for every effect: [`docs/MATH.pdf`](docs/MATH.pdf).

---

## Scoring, margins and gates

**A trial succeeds** if it ends with `timeout` or `completed` **and** its progress ratio is at least 0.5
(mean forward speed ÷ mean commanded speed over the measured steps). Surviving while standing still is **not** a success.
**It fell** if it ended with `tilt` (≥ 70°), `base_height`, `trunk_contact` or `sim_unstable`.

**Baseline-aware margins.** A scenario only counts toward the margins if the policy passes it with **no factor** applied
(≥ 90 %). Scenarios failed at baseline are listed separately as baseline problems. Otherwise a policy that already fails a
scenario would make every factor look fatal.

**Margin** of a factor = the number of consecutive levels, counted from the mildest, whose success rate is ≥ 0.9.

**Gates** (fixed in `real_bench.py` before any result is seen):

| Gate | Condition | Threshold |
|---|---|---|
| `baseline` | success rate with no factor applied | ≥ 0.9 |
| `margin` | every factor passes its first N levels | N = 2 |
| `combined` | success rate of the combined set | ≥ 0.8 |
| `parity` | max |action float32 − float64| | ≤ 1e-3 |

Overall **PASS** only if all gates pass. The worst-case search is reported but not gated.

**Reading small numbers:** with `--seeds 1` and 3 scored scenarios a rate can only be 0, 33, 67 or 100 %.
Treat a single odd cell as a lead; use `--seeds 3` for firmer numbers.

---

## Output files and how to read the report

`--out DIR` gets:

| File | Content |
|---|---|
| `report.html` | Overall verdict, gate table, margins per factor (weakest first), worst case found. |
| `bench.json` | Everything: parity, per-factor per-level success rates, terminations, per-scenario outcomes, combined, worst case, gates. |
| `bench_partial.json` | Written after the sweep and again after the combined phase, so a crash or shutdown cannot lose finished work. |

In `bench.json` → `sweep.factors.<name>.levels[i]`: `success_rate` (scored scenarios), `success_rate_all_scenarios`,
`worst_tilt_deg`, `mean_sat_frac` (fraction of steps at torque saturation), `limit_hits` (joint-limit violations),
`terminations`, `per_scenario` (e.g. `"curbs": "off_course (fail)"`).

**Typical reading:** *"strength_mismatch 1/4 levels, tolerates 3 %"* means the policy breaks when joint strengths differ by more than ~3 % —
check the actuators' consistency on the real robot. *"All timing factors 4/4"* means latency and jitter are not the problem.
Failures of type `off_course` are drifts out of the 3 m lane; `tilt`, `trunk_contact` are real falls.

---

## Replace the guessed ranges

Copy `ranges.example.yaml` to `ranges.yaml`, list only what you measured, and pass `--ranges ranges.yaml`:

```yaml
cmd_delay_leg:
  levels: [0.008, 0.015, 0.03, 0.05]     # ordered mild -> severe
  source: measured
battery_sag:
  levels: [0.03, 0.06, 0.1]
  source: datasheet
```

Any number of levels is allowed; unknown factor names raise an error. The report shows each factor's `source`.
Without a real robot, start with datasheet values (battery internal resistance, motor winding temperature limits, encoder resolution).

---

## Python API

```python
from envsuite import real_bench as rb

doc = rb.run_benchmark(
    "path/to/policy.pt", "report",
    scenarios="core",                           # preset, env ids, or "rough_10cm,mixed_course"
    seeds=3, workers=4,
    n_combined=24, n_adversarial=24,
    ranges="ranges.yaml",                       # optional
)
print(doc["gates"]["overall"], doc["sweep"]["factors"]["backlash"]["margin"])
```

Use a single factor yourself:

```python
from envsuite import factors as F
from envsuite.realism import Realism
from envsuite.sim import run_trial

log = run_trial(model, env, trial, policy, contract, realism=Realism(cmd_jitter_s=0.02, drag_coeff=1.0))
```

Get the plan and a rough cost without running anything: `rb.run_benchmark(spec, "x", scenarios="full", dry_run=True)`.
`Realism()` with everything off is **bit-identical** to a run without it (tested).

---

### Graphs in the report

After every run the benchmark draws ideal-vs-real graphs into `report.html` (needs matplotlib: `uv sync --extra plots`
or `pip install -e ".[plots]"`; without it the run still works and skips them):

1. a pass/fail grid of every factor x level,
2. a ranking of how much each factor hurts the policy on its own,
3. the ideal simulator vs all tested factors on at once vs the worst mix the search found,
4. one card per factor: ideal vs that factor alone, at the signal where it acts (for example `cmd_delay_leg`: leg
   command vs actual joint angle) plus speed, tilt and sideways drift.

Each factor is drawn at its first failing level, on a scenario where the benchmark saw it fail (the strongest level on
`ripples` if it never failed). Each curve is **one seeded run**: an illustration, not a statistic; pass/fail rates stay in
`bench.json`. PNG copies go to `<out>/graphs/` and the report without graphs is kept as `report.orig.html`.
Cost: about one extra trial per factor plus a few combined runs (`--dry-run` shows the number; `--no-graphs` skips them).
The worst-mix curve appears only if the worst-case search ran (`--adversarial` above 0), and only the tested factors
(`--factors`) are drawn. A graph error or missing matplotlib never changes the verdict, `bench.json` or the exit code.
Add the graphs to an older report: `python -m envsuite.viz --policy P.pt --report-dir DIR`.

## Everything that is taken care of

**Correctness of the physics layer**
* Real-world effects are **opt-in** hooks in the frozen evaluator; with them off the results are bit-identical to the upstream suite (test).
* The caller's MuJoCo model is **never modified**: model-level effects (mass, COM, contact, timestep, solver) act on a private copy (test).
* The simulator timestep is snapped so the 20 ms policy period is always an exact multiple of the physics step.
* Hardware torque and speed caps and the DC-motor curve stay in force under every factor.

**Reproducibility**
* Every random draw (biases, offsets, jitter, tugs, search points) comes from a generator seeded from the trial seed; same seed → identical result (test).
* Parallel workers use the `spawn` start method; each loads its own policy.
* The upstream frozen suites are protected by hashed manifests; a test fails if terrain, schedules or physics rules change.

**Works with the whole upstream suite**
* Any original environment id (39) or `env_id:trial_name` is accepted; fractional commands (`rc`, `mrs`) are converted to m/s; many-trial environments are sampled; dash environments are opt-in.
* An environment's own stress is **combined with** a factor's, never overwritten (test).
* Every original environment resolves and compiles, and short runs on each kind (plain, own-stress, fractional-command, multi-trial, payload, dash) pass (tests).
* `--dry-run` shows the scenarios, trial count and a rough time estimate before anything runs.
* Nothing in the upstream scenario files was changed; the frozen manifests still hold.

**Scoring honesty**
* A policy that survives but does not move **fails** (progress criterion). The `zero` policy must fail the baseline gate (test).
* Margins are baseline-aware (see above) and a scenario failed at baseline is reported, not hidden.
* Level success rates that mix scored and unscored scenarios are kept separately (`success_rate_all_scenarios`).
* Wilson confidence intervals on the combined set.
* The parity check catches non-finite actions and float-precision sensitivity.

**Robustness of the tooling**
* Results are checkpointed after each phase (`bench_partial.json`).
* The combined sampler supports any number of factors (no fixed table).
* Range overrides are validated (unknown factor → error).
* Clear errors for a missing policy file and for an input-size mismatch.
* `agent.yaml` files written by mjlab (which contain `!!python/tuple`) load safely.

**Known pitfalls that were found and fixed while building this**
* Turning on MuJoCo's rolling friction also turns on torsional (spin) friction, which made the robot drift and made the first rolling-resistance result meaningless; torsional friction is now zeroed so only rolling changes.
* With a policy that already fails one scenario at baseline, every factor looked fatal; the margins are now relative to the baseline.

---

## Known limitations

* **All ranges are assumed.** No real-robot calibration was possible. This is the most important limitation.
* **Blind policies only** (joint states + IMU). No camera / LiDAR modelling.
* **MuJoCo only.** No second-engine cross-check (e.g. Isaac).
* The built-in scenarios use a 3 m-half-width lane; a policy that drifts sideways fails with `off_course` even if it is otherwise fine.
* The success rule is one generic rule (finish or time out, at least half the commanded forward speed), not each original environment's own score.
* `mrs`-mode environments use `vx_max` (or `--mrs`) as the top speed, not a measured one.
* Multi-trial environments are **sampled** (default 3 trials); the full set is available with `--max-trials 0` but is long.
* Backlash / compliance affect measurements only (see above). Contact effects are lumped on the ground. Thermal constants are assumed.
* Wind is constant and only available through the Python API (`Realism(wind=...)`), not the factor sweep.
* One seed by default; use `--seeds 3` for firmer rates.
* A PASS is not a hardware safety certificate.

---

## Using this before hardware

1. Run the benchmark on the exported policy file; fix the weakest factors (retrain with those factors randomised wider than the test range).
2. Replace guessed ranges with datasheet values, then with measured values as soon as logs exist.
3. Bring hardware up in stages: robot hung in the air → standing → slow flat driving → the benchmark scenarios; log everything.
4. Compare real logs to the simulated ones (speed tracking, torque, delay), fit the factor ranges, re-run.

---

## Repository layout

```
dhav-sim2real-bench/
├── README.md                     this file
├── LICENSE                       MIT (energy-dust contributors)
├── CHANGELOG.md
├── pyproject.toml, uv.lock       dependencies (MuJoCo 3.10.0 pinned)
├── config.example.yaml           robot asset path template
├── ranges.example.yaml           factor range override template
├── envsuite/
│   ├── real_bench.py             benchmark runner and report
│   ├── factors.py                the 44 factors, levels and sources
│   ├── realism.py                simulation of the real-world effects
│   ├── bench_scenarios.py        the four scenarios
│   ├── sim.py                    frozen physics loop (+ opt-in realism hooks)
│   ├── contract.py               policy contract, motor model, observation builder
│   ├── policy.py                 policy loading (.pt / .onnx / python)
│   ├── terrain.py                terrain primitives
│   ├── scenarios.py, scenarios_v12.py, suites.py, manifest_*.json   frozen suites
│   ├── cli.py, api.py, run.py, metrics*.py, selection.py, steplog.py, plots.py, render*.py, ...
│   └── mjlab_adapter.py          optional training-side adapter
├── examples/
│   ├── custom_policy_template.py plug in any policy
│   └── zero_policy.py            trivial example
├── tests/                        pytest suite
└── docs/
    ├── MATH.pdf, MATH.tex        every equation
    ├── FROZEN_SUITES.md          upstream documentation of the frozen suites
    └── v1_2.md, images/
```

---

## Tests and CI

```bash
uv run pytest -q -rs            # ~3-4 minutes
```

Tests that need the robot model skip themselves when `DHAV_ASSETS_DIR` is not set (that is how CI runs); set it to run all of them.
`tests/test_realism.py` covers each effect (behaviour and "off = identical"); `tests/test_real_bench.py` covers sampler, margin,
gates, range overrides and an end-to-end run. `.github/workflows/ci.yml` runs the suite on Linux, macOS and Windows.

---

## Troubleshooting

| Message / symptom | Cause and fix |
|---|---|
| `The robot model is not shipped with this suite ...` | Set `DHAV_ASSETS_DIR` (see Quick start). |
| `actor expects N inputs; contract gives M` | Your policy's input layout differs from the contract. Use a wrapper (see `examples/custom_policy_template.py`) or a `deploy.yaml`. |
| `policy file X not found` | Wrong path. |
| `unknown scenario 'x'` | Use a preset (`quick default core bench full`), a built-in scenario, an id from `envsuite list`, or `env_id:trial_name`. |
| Baseline gate fails | The policy fails a scenario even with no factors; the report names the scenario. Fix that first. |
| Run is very slow or stalls | Laptop on battery / asleep. Plug in, disable sleep, use `--workers`. |
| `offscreen rendering` fails in `envsuite check` | Only affects videos; the benchmark does not render. Set `MUJOCO_GL=egl` or `osmesa` on a headless machine if you need videos. |

---

## The frozen evaluation suites underneath

The benchmark sits on the upstream DHAV-Hy evaluation suite: frozen, seeded scenarios (suites v1 to v1.2.3) with hashed manifests,
plain MuJoCo, one video per scenario, a score and a selection block. Its documentation is in
[`docs/FROZEN_SUITES.md`](docs/FROZEN_SUITES.md) and [`docs/v1_2.md`](docs/v1_2.md). Use it with
`python -m envsuite run --policy P --out DIR`. (Paths in that older document refer to the upstream repository layout.)

---

## What changed compared to the upstream suite

Only three existing files were touched; everything else in `envsuite/` is upstream unchanged except for the new files.

| File | Change |
|---|---|
| `envsuite/sim.py` | `run_trial(..., realism=None)`: optional guarded hooks for encoder (backlash/compliance), sensing, action filter, control-rate jitter, torque effects, external forces, battery sag. All inactive when `realism` is `None` or all-zero. |
| `envsuite/policy.py` | `agent.yaml` is read with a loader that also accepts mjlab's `!!python/tuple` tag (still a safe loader). |
| `envsuite/cli.py` | New subcommand `envsuite real`. |

New files: `real_bench.py`, `factors.py`, `realism.py`, `bench_scenarios.py` (built-in scenarios and the resolver for the original environments),
`ranges.example.yaml`, `docs/MATH.*`, `examples/custom_policy_template.py`, `tests/test_realism.py`, `tests/test_real_bench.py`.
The original scenario files (`scenarios.py`, `scenarios_v12.py`, `terrain.py`, the manifests) are untouched.

---

## Mathematics

All equations (motor model, every real-world effect, success criterion, margins, Halton sampling, Wilson interval, worst-case search, gates,
and the full factor table) are in [`docs/MATH.pdf`](docs/MATH.pdf) (source: [`docs/MATH.tex`](docs/MATH.tex), build with `pdflatex`).

---

## License and attribution

MIT. This repository builds on the DHAV-Hy evaluation suite by the *energy-dust contributors*
(<https://github.com/energy-dust/environments>), whose copyright notice is kept in `LICENSE`.
The additions (realism layer, factor registry, benchmark runner, scenarios, documentation) are released under the same license.
The DHAV-Hy robot model is **not** included and has its own license.

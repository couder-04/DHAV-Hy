# fast_AUX

One end-to-end recurrent neural network that drives a 16-joint wheeled-legged quadruped (4 legs, each with
hip, thigh, calf and a driven wheel): 600 observations in, 16 joint commands out, run 50 times a second. It
has no switching between policies, no scripted gait or oscillator, and no hand-written rules.

It was built by distilling an earlier hybrid controller (several networks, scripted gaits and hand-written
rules, which is no longer allowed) into a single network with DAgger. This repository holds:

- the network (`policy/final.pt`, version **v5**),
- the full training pipeline,
- every result we measured,
- and an honest account of its weaknesses and the eight further attempts to fix them, none of which worked.

**Status: v5 is our best rule-compliant policy, and it is not finished.** It matches the old hybrid's speed
and climbs stairs. But it drifts sideways on long hands-off straights, still falls in 4 of the official
script's 121 runs, and **tips over when steered at sprint speed**, so it gets no `farm_speed` score. See [Weaknesses](#4-weaknesses) and [What we tried](#5-what-we-tried-to-fix-them-and-why-it-did-not-work).

**Update: a submission candidate exists.** `policy_ff/` is one plain feed-forward network (no state, no wrapper)
that finishes all 15 `farm_speed` course runs (score 33.98 s), passes the suite v1.2.2 gate with 0 reasons, passes the
strict farm check, keeps the torque rule, and finishes 24 of 24 hands-off 100 m dashes (with and without 10 kg). It
is slow (about 3.2 m/s). Details, method and weaknesses: [`results/ff/SUMMARY.md`](results/ff/SUMMARY.md).

---

## Contents

1. [Results](#1-results)
2. [How the pipeline works](#2-how-the-pipeline-works)
3. [Setup and reproduction](#3-setup-and-reproduction)
4. [Weaknesses](#4-weaknesses)
5. [What we tried to fix them, and why it did not work](#5-what-we-tried-to-fix-them-and-why-it-did-not-work)
6. [Lessons](#6-lessons)
7. [Repository layout](#7-repository-layout)

---

## 1. Results

All numbers are from simulation. The robot has never run on hardware with this policy.

### 1.1 Official evaluation script

This is the organisers' evaluation script: a flat battery of 46 runs (forward -2 to 8 m/s, sidestep up to +-1.5,
turning up to +-2 rad/s, body height, pitch and roll sweeps), plus a terrain pass of 75 runs on flat, uneven
and stairs terrain. It keeps one policy loaded and runs every command back to back **without resetting it**.
Raw rows are in `results/official_eval/*_runs.csv`. The table is produced by `tools/summarize_official.py`.

| Policy | Falls flat / terrain | Top speed flat / uneven | At a 4 m/s command | Yaw-rate error at 5 to 8 m/s | Stairs climbed (avg) | Peak torque leg / wheel |
|---|---|---|---|---|---|---|
| **v5 (this repo)** | **0 / 4** | 5.87 / 5.22 m/s | 2.96 m/s | 0.81 rad/s | 0.91 m | 76.5 / 9.9 N m |
| Old hybrid (teacher, not allowed) | 0 / 0 | 5.91 / 5.23 m/s | 3.67 m/s | 0.81 rad/s | 1.02 m | 76.7 / 10.9 N m |
| v1 (first DAgger round) | 3 / 8 | 5.92 / 5.26 m/s | 2.66 m/s | 0.82 rad/s | 0.90 m | 76.3 / 11.2 N m |

v5's four falls are all into stairs: sidestep on stairs at vy = -1.0, -0.5 and +0.5, and a 5 m/s run into stairs.

The organisers' export check passes: `export_final.py --check policy/final.pt` gives
`[OK] TorchScript loads. obs 600 -> action (1, 16)`.

### 1.2 Farm score (the team's farm-scoring CLI)

The team scores policies on "farms" with the test-suite repository at the version pinned by the farm-scoring
CLI. `farm_speed@1` (`scoring_v1.md`) scores **the mean 100 m time over five courses** (flat, grass, marble,
5 cm bumps, 10 cm bumps), at full stick from standing, 3 seeds each. **Lower is better.** A simulated driver
steers to hold the lane centre. **Any fall or unfinished run on any seed voids the score.** Run locally with
`python -m envsuite run --farm farm_speed` on 12 workers. Output: `results/farm/`.

| Course | v5, 3 seeds |
|---|---|
| Flat | 2 finished in about 22 s (6.9 m/s); **1 tipped over at 9 s** |
| Grass (friction 0.6, 1.5 cm bumps) | 2 finished in about 31 s; 1 tipped over |
| Marble (friction 0.4) | 1 tipped over, 2 left the lane |
| 5 cm bumps | 1 finished in 38 s; 2 tipped over |
| 10 cm bumps | 1 finished in 48 s; 1 tipped over, 1 left the lane |
| **Farm score** | **none: falls on every course** |

For comparison, the only leaderboard entry on `farm_speed@1` is the original single-network submission at
**33.455 s**. It is slower (about 3 m/s) but finishes every course.

The same run also reports the full suite (`v1.2.2`): **gate FAIL, 27 falls**, suite score 51.645. Domains:
speed 0.13, tracking 0.80, controllability 0.57, stability 0.92, efficiency 0.83, robustness 0.91. Its
"maximum reliable speed" comes out at only 0.5 m/s because of a tracking overshoot at 0.75 m/s, so the suite's
own dashes run at that speed. Turning at speed also falls.

**This is v5's most serious weakness: it tips over when it is steered at sprint speed.** The farm's driver keeps
correcting the heading, and those yaw commands at 5 to 7 m/s are what topple it. The official script never
combines sprint speed with steering, so it did not show this.

#### Why v5 fails on the farm-scoring pipeline (detailed breakdown)

v5 fails across four distinct stages of the farm-scoring pipeline (`results/farm/farm_speed_v5_results.json` and `farm_speed_v5_summary.txt`):

1. **Static deployability check (`check` subcommand): recurrent module rejected**
   - While `policy_rate` (50 Hz) and inference latency (`p50 = 0.262 ms`, `p99 = 1.433 ms` <= `5.0 ms`) pass, the static network check scans `model.named_modules()` for recurrent class names (`LSTM`, `GRU`, `RNN`, `Memory`) and fails immediately:
     `[FAIL] network: recurrent modules ['GRUCell']: the robot runs one feed-forward network`
   - Because `DeployPolicy` embeds a `torch.nn.GRUCell(384, 256)` with a persistent `register_buffer("h", ...)`, it is rejected by the strict single-feed-forward check before submission packaging unless the recurrent check is bypassed or the policy is distilled into a temporal MLP / 1D-TCN over the 10-step history window (`10 x 60 = 600` dims).

2. **`farm_speed@1` course disqualification (`score = None`, `note = "fell on course_flat"`)**
   - Unlike open-loop dashes (`wz = 0`), `farm_speed@1` attaches a closed-loop lane-keeping driver (`driver_yaw_rate` in `envsuite/sim.py`: `kp_lateral = 0.3`, `kp_heading = 1.5`, `max_correction = 0.35 rad/s`) that injects continuous `wz` steering commands while holding full forward stick (`vx = 8.0 m/s`).
   - Because v5's training distribution never combined sprint speeds (`5-8 m/s`) with non-zero `wz`, steering inputs at `6.9 m/s` excite lateral roll instability:

   | Course (`farm_speed@1`) | Seed 0 | Seed 1 | Seed 2 | Failure mechanism |
   |---|---|---|---|---|
   | `course_flat` | **22.02 s** (100 m) | **FAIL** (`tilt` at 9.12 s, 50.8 m) | **22.64 s** (100 m) | Driver `wz` correction at ~6.9 m/s rolls the robot past 70 deg |
   | `course_grass` | **30.50 s** (100 m) | **FAIL** (`tilt` at 4.02 s, 10.6 m) | **30.76 s** (100 m) | Reduced friction (0.6) + 1.5 cm bumps + steering causes early roll |
   | `course_marble` | **FAIL** (`tilt` at 3.24 s, 11.7 m) | **FAIL** (`lane` at 9.10 s, 26.8 m) | **FAIL** (`lane` at 8.70 s, 21.6 m) | Low friction (0.4): wheels slip laterally under steering and slide out of the +-2.5 m lane |
   | `course_bumps_5cm` | **38.08 s** (100 m) | **FAIL** (`tilt` at 7.50 s, 22.8 m) | **FAIL** (`tilt` at 5.76 s, 14.4 m) | 5 cm bump impacts coupled with driver yaw commands pitch/roll the trunk |
   | `course_bumps_10cm` | **FAIL** (`tilt` at 9.60 s, 21.8 m) | **48.40 s** (100 m) | **FAIL** (`lane` at 9.48 s, 19.6 m) | 10 cm impacts deflect heading faster than the 0.35 rad/s driver cap can recover |

3. **Maximum Reliable Speed (MRS) chain collapse (`mrs_mps = 0.50 m/s`)**
   - In suite `v1.2.2`, MRS is computed as the highest **unbroken chain** of forward speeds (walking upward from `0.25 m/s` across `cmd_sweep_flat` `< 2.0 m/s` and `top_speed_fine` `2.0..4.0 m/s`) where every seed survives (`falls == 0`) **and** tracks within **10% relative error** (`|mean_vx - cmd| / cmd <= 0.10`):
     - `0.25 m/s` -> `mean_vx = 0.2597 m/s` (`rel_err = 3.9%`, **PASS**)
     - `0.50 m/s` -> `mean_vx = 0.5443 m/s` (`rel_err = 8.9%`, **PASS**)
     - **`0.75 m/s` -> `mean_vx = 0.8567 m/s` (`rel_err = 14.2% > 10%`, FAIL — chain breaks here)**
     - `1.00 .. 2.60 m/s` -> all **PASS** (`rel_err = 1.6% .. 9.6%`, zero falls)
     - `2.70 .. 2.80 m/s` -> **FAIL** (`rel_err = 12.1% .. 14.1%` overshoot to ~3.08 m/s)
     - `2.90 .. 3.50 m/s` -> **PASS** (realized speed plateaus around `3.15-3.22 m/s`, staying within 10% of `2.9-3.5`)
     - `>= 3.60 m/s` -> **FAIL** (`top_speed_fine` caps `vx` around `3.2 m/s`, plus 1 fall at `3.70 m/s`)
   - Because the contiguous chain breaks at `0.75 m/s`, `mrs_mps` is locked to **`0.50 m/s`**. Every downstream scenario configured with `command_mode="mrs"` is then starved of speed:
     - `dash_standing` runs at `0.50 m/s` (`mean_vx = 0.548 m/s`), timing out at `54.8 m` after 100 s instead of sprinting (`score = 9.05`).
     - `dash_standing_payload` runs at `0.50 m/s` (`mean_vx = 0.418 m/s`), timing out at `41.8 m` (`score = 6.90`).
     - `turn_at_speed` runs at `0.8 * MRS = 0.40 m/s` with sinusoidal yaw (`wz_amp = 0.5, 1.0, 1.5 rad/s`), where v5 still falls (`survival = 0.25`, `score = 12.01`).
     - Together these collapse the **speed domain score to `0.1302`** (the highest-weighted domain at `0.25`).

4. **Suite `v1.2.2` strict gate failures (`22` failure reasons across `125` gate points)**
   - **In-place yaw turns in `cmd_sweep_flat` (`11` gate reasons, `11` falls across `123` trials)**:
     - At `vx = 0, vy = 0` with `wz = -0.5, +1.0, -1.0 rad/s` (`vxp0_00_vyp0_00_wzm0_50`, `wzp1_00`, `wzm1_00`), v5 fails `survival < 1`, `tilt >= 70 deg`, `self-collision/trunk contact`, and `torque > 80% of available for > 0.1 s` (on `wzm0_50` and `wzm1_00`).
     - While flailing on the ground during these spin falls, the legs collide with the trunk for **`6.78 s` total**, crushing the `self_collision` metric to `0.0011` and dragging `controllability` down to `0.5738`.
   - **80% torque saturation gate (`sat80_max_run_s > 0.10 s`, `11` gate reasons)**:
     - **`terrain_sweep_stairs` (5 gate failures)**: At `vx = 2.50, 2.75, 3.00, 3.25, 3.50 m/s`, v5 survives all 3 seeds (`falls = 0`), but rapid knee extension when stepping up stairs drives calf joint velocity $|\dot{q}|$ toward $v_{\text{nl}} = 9.52\text{ rad/s}$, shrinking available torque $\tau_{\text{avail}}(\dot{q})$ so $|\tau|/\tau_{\text{avail}} > 0.80$ continuously for $> 0.10\text{ s}$.
     - **`terrain_sweep_uneven` (6 gate failures)**: At `vx = 2.75, 3.00, 3.25, 3.50, 4.00, 4.25 m/s`, high-speed impacts on 10 cm uneven bumps push calf torque past 80% of available torque for $> 0.10\text{ s}$ (plus 1 fall at `3.00 m/s` and 1 fall at `4.25 m/s`).
   - **Stress & unscored axes**:
     - `stress_push`: fails under strong lateral velocity impulses (`survival = 0.60`, `score = 42.80`).
     - `stress_drop` (unscored): passes `0.05, 0.10, 0.20 m` drops (`falls = 0`), falls on the `2.0 m` cliff drop (`drop_p2_00`, 3/3 falls).
     - `stress_stairs` (unscored, `2.0 m/s` command): 1 fall on 5 cm stairs (`stairs_p0_05`), stalls at the base of 10 cm stairs (`stairs_p0_10`, `mean_vx = 0.078 m/s`, `progress = 0.164`).

### 1.3 100 m dash and payload stops

The dash starts from standing, holds the stick at full forward (8 m/s) with no steering, crosses the 100 m line,
then releases the stick and must stop. The robot has to stay inside a 5 m lane (+-2.5 m) the whole time.
Raw tables: `results/dashes/`.

| Test | v5 | Old hybrid (teacher) |
|---|---|---|
| 100 m dash, unloaded, 12 seeds | **0 of 12 finish.** All leave the lane to the right at 36 to 70 m (median 45 m). Torque within the rule in 11 of 12 (one 0.12 s run against the 0.10 s limit). | 8 of 8 finish, 15.96 s |
| 100 m dash, 10 kg, 12 seeds | **0 of 12 finish.** All leave the lane to the left at 34 to 52 m (median 40 m). Torque within the rule in all 12. | 12 of 12 finish, 20.06 s |
| 10 kg stop after a full-stick run, payload 7 cm forward | stops in 4.12 s / 11.5 m, no fall | stops in 4.08 s / 11.1 m |
| 10 kg stop, payload centred | stops in 4.00 s / 11.6 m, no fall | 4.08 s / 11.9 m |
| 10 kg stop, payload 7 cm back | stops in 4.00 s / 11.8 m, no fall | 4.08 s / 12.0 m |

The torque rule: no joint may stay above 80 % of its available torque for more than 0.1 s.

### 1.4 Obstacle courses (videos in `results/videos/`)

| Course | Result |
|---|---|
| 2 m flat, five 8 cm stairs (20 cm treads), landing, 12 deg ramp, landing, four 10 cm stairs, top landing; driven at a constant 2 m/s | Climbs all 1.12 m without falling: 8 cm stairs by about 4 s, the ramp by 8 s, the 10 cm stairs by 12 s (`mixed_course_2ms.mp4`) |
| The same course after a 40 m flat run-up at full stick | At about 6 m/s it cannot climb: it hits the first riser, rears up, twists and backs off, but stays upright (`runup_full_stick_into_stairs.mp4`). The old hybrid falls here. |
| The same run-up, but the driver eases to 2 m/s 7 m before the stairs | Climbs everything, then drifts sideways off the 6 m wide top landing about 7 s later (`runup_full_stick_then_2ms.mp4`) |

The courses are made with `tools/make_courses.py` and rendered with `tools/render_course.py`. Rendering uses the
organisers' own evaluation harness for the physics; only the camera is ours.

---

## 2. How the pipeline works

```
 old hybrid controller (teacher, training only)            fast_AUX network (deployed)
 ┌───────────────────────────────────────────┐           ┌──────────────────────────────────┐
 │ 4 networks + scripted gaits + rules       │  labels   │ conv encoder -> GRU -> MLP actor │
 │ exposes 24 internal states (heading, gait │ ────────► │ (+ training-only auxiliary head  │
 │ phase, speed ramp, load filter, ...)      │  DAgger   │  predicting those 24 states)     │
 └───────────────────────────────────────────┘           └──────────────────────────────────┘
```

### 2.1 The network (`fast_aux/model.py`, `DeployPolicy`)

| Stage | Shape | Parameters |
|---|---|---|
| Input: 10 history frames of 60 values, oldest first | (600,) | |
| Conv encoder: `Conv1d(60,128,3) - ELU - Conv1d(128,128,3) - ELU - Linear(1280,256) - ELU` | 256 | 400 k |
| GRU cell: input = encoder features + current frame (316), hidden 256 | 256 | 441 k |
| Actor: `Linear(572,512) - ELU - Linear(512,512) - ELU - Linear(512,256) - ELU - Linear(256,16)` | 16 | 691 k |
| Total in `final.pt` | | 1.55 M |

Each 60-value frame is: velocity command (3), gyro x 0.25 (3), projected gravity (3), joint positions relative
to default, wheels zeroed (16), joint velocities x 0.05 (16), last action (16), body-pose command (3). This is the
contract in `policy/deploy.yaml`. Legs are position-controlled (Kp 40, Kd 1). Wheels are velocity-controlled
(Kd 0.5, scale 5 rad/s per unit, no extra clip). The GRU keeps its state inside the TorchScript module between
calls. It is trained to clear that state by itself at the start of a run, because the official script never
resets it.

`final.pt` also contains two inert pieces, kept by the export code: a 20 k-parameter integrator stub with zero
output width (attempt 3 below), and a 488-weight steer layer whose weights are all zero (attempt 5).

### 2.2 The teacher

The teacher is the old hybrid: a low-speed network, a tracking specialist, a sprint specialist and a stair-stepping
network, routed by speed thresholds and a stall detector. Its gaits are scripted, and it holds heading with a
hand-written rule (it adds up the gyro and steers back). It runs only during training, to provide action labels,
and to provide 24 internal states as auxiliary targets: gait phases, heading and sideways-drift totals, speed
ramp, mode blends, load filter, stall timers and so on. Nothing of it ships. It is not included here.

### 2.3 Data collection (`fast_aux/collector.py`)

Each DAgger round runs about 300 to 450 simulated rollouts on CPU workers, in two simulators. Both use the
official robot model and actuator curve:

- **Test-suite scenarios** (`envsuite`): 100 m dashes with and without 10 kg, the 60 s composite course, turning
  at speed, payload mass and centre-of-mass sweeps, stairs, slopes, obstacles, pushes, low friction, and speed
  and command sweeps.
- **Official-harness scenes**: 10 kg stop tests with the payload at -8 to +8 cm, stairs of 5, 8 and 10 cm at
  0.5 to 8 m/s, multi-segment climbs, flat, uneven and drop speed sweeps, sidestep and turn on the spot (also
  followed by a sprint), reversing on flat and into stairs, and 5 to 10 cm bars.
- **The official script's whole command battery** (`--evalbox`, added for v5): every forward, sideways and yaw
  command it sweeps, on flat, uneven and stairs, aimed into the terrain as the script does.

The student and teacher take turns driving in short bursts (`beta`, the teacher's share, falls each round), and
the teacher labels every step. So the student is trained on the states its own mistakes lead to.

### 2.4 Training (`fast_aux/train_dagger.py`, `fast_aux/stateful_tbptt.py`)

- **Stateful truncated backpropagation through time:** 1,200-step streams (24 s). Every stream starts at the
  true start of an episode, so totals such as heading are well defined. Further episodes follow back to back
  inside the same stream, and gradients are cut every 300 steps while the GRU state carries on. 60 % of streams
  start from the previous stream's leftover state, which teaches the network to clear its memory at a new start.
- **Loss:** a joint-weighted mix of Huber and MSE on the actions, plus the auxiliary loss on the 24 teacher
  states. The heading target is scaled x25 and given extra weight. Steps are weighted more at episode start,
  during stair climbing, braking and reverse locks, and for dashes and the official battery.
- **Speed:** the dataset lives on the GPU in half precision and streams are built with one gather. The GRU uses
  the fused cuDNN kernel, which is 2.2x faster and identical to the per-step cell (checked to 3e-8).
- **Export** (`fast_aux/export_student.py`): the training-only heads are dropped and the network is scripted to
  TorchScript.

**How v5 was made:** v1 (one DAgger round on top of behaviour cloning) plus one more round in which the official
script's battery was added to the data. The buffer held 1,200 rollouts (636 k steps). Training ran 24 min on an
8 GB laptop GPU at batch 280, and the action loss fell from 0.21 to 0.086. That single change took the official
script's falls from 11 to 4, and removed every flat sidestep fall.

---

## 3. Setup and reproduction

fast_AUX needs two repositories that are not included:

- **`SIM_REPO`**: the organisers' repository (robot model, official evaluation script and harness).
- **`SUITE_REPO`**: the test-suite repository (`envsuite`: scenarios, farms, scoring).

Set them as environment variables, or clone them next to this repository as `../dark` and `../environments`.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
export SIM_REPO=/path/to/organisers/repo SUITE_REPO=/path/to/test-suite/repo
```

Evaluate the shipped policy:

| What | Command |
|---|---|
| Official script, flat and terrain | `cd $SIM_REPO && TERRAIN=1 PY=python scripts/eval_hs_*.sh /path/to/fast_AUX/policy/final.pt --vx -2 -1 -0.5 0 0.5 1 1.5 2 2.5 3 4 5 6 7 8` |
| Summarise it | copy the two `runs.csv` files to `results/official_eval/<name>_{flat,terrain}_runs.csv`, then `python tools/summarize_official.py` |
| Farm score | `cd $SUITE_REPO && python -m envsuite run --policy /path/to/policy/final.pt --deploy /path/to/policy/deploy.yaml --farm farm_speed --no-video --workers 12` |
| 100 m dashes | `python tools/probe.py policy dash_standing --mrs 8.0 --seeds 0,1,2,3,4,5,6,7,8,9,10,11` (or `dash_standing_payload`) |
| 10 kg stop, payload 7 cm forward | `python tools/stoptest.py policy/final.pt 10 0.07` |
| One run with a time series | `python tools/evalts.py policy/final.pt flat 8 8` |
| Courses and video | `python tools/make_courses.py`, then `python tools/render_course.py policy/final.pt <xmls>/scene_runup_track.xml 8 24 out.mp4 --slow-at 33 --slow-vx 2` |

Train (needs a teacher TorchScript file at `teacher/final.pt` that exposes `get_latent_state()`):

```bash
python -m fast_aux.train_dagger --rounds 6 --start-round 5 --resume policy/model_r5.pt \
    --student policy/final.pt --integ-dim 0 --evalbox --batch-size 280 --budget-min 40
```

`policy/model_r5.pt` is the full training checkpoint of v5, including the auxiliary head.

---

## 4. Weaknesses

| Weakness | Evidence |
|---|---|
| **Falls when steered at sprint speed.** | On the farm courses a driver steers to hold the lane, and v5 tips over on every course in at least one of 3 seeds, so it gets no farm score. Turning at speed also falls. The full suite gate fails with 27 falls. |
| **Drifts sideways on hands-off straights.** | At full stick with no steering it leaves the 5 m lane in every dash: unloaded to the right at 36 to 70 m, with 10 kg to the left at 34 to 52 m. The old hybrid finishes 8 of 8 unloaded and 12 of 12 loaded. On the course run it drifted off a 6 m wide landing. |
| **4 falls in the official script.** | Sidestep on stairs (vy -1.0, -0.5, +0.5) and a 5 m/s run into stairs. The old hybrid has none. |
| **Cannot climb stairs it hits at sprint speed.** | It has no vision, so it only feels a riser on impact. It backs off safely, and it climbs at about 2 m/s. The old hybrid falls in the same test. |
| **Yaw wobble at sprint.** | 0.81 rad/s yaw-rate error at 5 to 8 m/s commands. This is copied from the teacher's scripted sprint gait, which has the same 0.81. |
| **Speed dip at a 4 m/s command.** | 2.96 m/s, against the teacher's 3.67 (the teacher hands over between two networks there). |
| **Never tested on hardware.** | Simulation only. |

**Why drift is hard for this network.** On flat ground nothing the robot senses tells it which way it faces: the
gravity direction is the same for every heading. Holding a line therefore means adding up the gyro 50 times a
second for 20 s or more, to within about 1 degree; 1.3 degrees on average is enough to leave the lane over
110 m. The teacher does this with a few lines of hand-written code. The student has to learn it inside a GRU,
from action labels alone. On the teacher's own clean runs v5 tracks heading to about 0.006 rad. On its own runs
it sees only about half of its real deviation, so it under-steers. The teacher also applies a yaw trim only when
it is not carrying a payload, and the student must guess the load, which is why loaded and unloaded runs drift
opposite ways.

---

## 5. What we tried to fix them, and why it did not work

Each attempt was judged on the official script and the dash tests, the same as v5.

| # | Attempt | Result | Why it failed |
|---|---|---|---|
| 1 | **More DAgger rounds** with stronger heading supervision, yaw-pushed dashes, and dashes driven only by the student | Rounds 2, 3, 4: unloaded dashes failing 6, 8, 8 of 8; loaded 8, 10, 12 of 12. Stops always passed. | **The drift direction flipped every round.** Each round learned the opposite average bias from the previous round's drift instead of learning to hold heading, because the teacher's corrections depend on a heading total the student cannot see. |
| 2 | The same rounds on an H100 with a 3x larger batch | No better than v1 | More compute amplifies what a method does; it does not fix a method that cannot work. |
| 3 | **A learned linear integrator layer** next to the GRU (a gated linear recurrence that can hold exact sums) | No better on dashes. In the official script: 22 flat falls and a top speed of 1.95 m/s, while a single fresh run showed 5.89 m/s. | The official script never resets the policy between runs. The integrator carried state from one run into the next and never learned to clear it. |
| 4 | Averaging the weights of rounds 3 and 4, which drift opposite ways | Both mixes drifted the same way and left the lane earlier (39 to 82 m) | Opposite biases in weights do not cancel the way they look like they should. |
| 5 | **Evolution strategies on a small steer layer** (488 weights after the actor, everything else frozen, closed-loop reward for staying in the lane), on laptop and on 120 server cores | The best version halved the drift: 6 of 12 held-out dashes crossed 100 m in the lane. But it fell twice in the official script's standing pose sweeps, uneven speed dropped to 4.91 m/s, stairs to 0.73 m, and it fell on the run-up course. It also overshot after about 5 generations. | ES only improves what its scenarios contain, and the pose sweeps were missing. A memoryless layer can cancel a bias but cannot hold heading. |
| 6 | **Mirror averaging** (run the network on the observation and on its left-right mirror, each with its own GRU state, and average) | 5 of 6 loaded dashes crossed 100 m in the lane. But the unloaded sprint tipped over at 80 to 89 m, and the 100 m time rose from 15.9 to 16.8 s. | Averaging blends the two diagonals of the trot into an unstable gait. |
| 7 | **Training through the mirror average**, so the gait is learned to survive averaging | It could no longer turn on the spot: 17 falls in the official script, mostly while turning. Loaded dashes 4 of 12 finished, unloaded 1. | Turning on the spot uses a phase-shifted stepping pattern. The mirrored copy's memory drifts to a different phase, so the average is useless. |
| 8 | **PPO in GPU physics** (MJX, thousands of robots) | Not trained. Even after fixing several physics mismatches (wheel velocity clip, wheel contact softness 23 mm against 1 mm), the network was still much slower in MJX at 4 to 5 m/s and fell there. | We could not make MJX match the official physics closely enough, and drift is about very small steering differences. |
| 9 | **PPO on the official physics** (CPU workers with the test-suite harness, privileged critic seeing true heading and lane offset, anchor to v5), on the laptop and on 120 server cores, with drift weighted 6x more in the second run | Both server runs reduced falls (about 40 down to about 30 per 200 episodes) but not drift: dashes stayed at 40 to 43 m with 0 to 3 % finished, and heading error crept up from 0.041 to 0.060. | PPO learns what the current observation shows, such as how not to fall. It did not discover how to keep a precise heading total in memory. The early laptop "improvement" was noise from too few dashes per iteration. |

**The common thread:** every method either could not give the network a reliable sense of heading (1, 2, 5, 9)
or bought straightness at the cost of something else the official script checks (3, 5, 6, 7).

**What we would try next:** an explicit heading-memory path inside the single network, trained with privileged
heading supervision, and **trained on back-to-back episodes with no reset**, exactly as the official script runs
them, so it learns to clear itself. It must be checked on the official script before any dash test. Only after
that would PPO fine-tuning be worth running again. See [`drift_fix_proposed.md`](drift_fix_proposed.md) for a
detailed failure post-mortem of all 9 attempts and concrete architectural solutions.

---

## 6. Lessons

- **Judge only with the official script.** It runs everything on one policy object without resetting it. Our own
  single-run tools started fresh each run and hid a collapse (attempt 3).
- **Every change must be checked on the whole battery**: pose sweeps, turning on the spot, sidestep at +-1.5 and
  stairs, not only on the metric being fixed. Each failed fix broke one of these.
- **One change per experiment.** When several changes went into one round, we could not tell which helped.
- **More compute does not rescue a method that cannot work** (attempts 2 and 9).
- **Measure on enough episodes.** With 7 to 16 dashes per measurement, a 10 m change in dash distance is noise.

---

## 7. Repository layout

| Path | What |
|---|---|
| `policy/final.pt`, `policy/deploy.yaml` | v5, the deployable network and its contract |
| `policy/model_r5.pt` | v5's training checkpoint, with the auxiliary head |
| `fast_aux/model.py` | network, deploy module, optional integrator and steer layers, checkpoint loader |
| `fast_aux/collector.py` | DAgger rollouts in both simulators, including the official battery |
| `fast_aux/train_dagger.py`, `fast_aux/stateful_tbptt.py` | DAgger rounds, stateful TBPTT, GPU data bank |
| `fast_aux/export_student.py`, `fast_aux/deploy_template.yaml` | TorchScript export |
| `fast_aux/mirror_wrap.py` | mirror averaging (attempts 6 and 7) |
| `fast_aux/es_finetune.py` | evolution strategies on the steer layer (attempt 5) |
| `fast_aux/ppo_cpu.py` | PPO on the official physics (attempt 9) |
| `fast_aux/paths.py` | where `SIM_REPO` and `SUITE_REPO` are |
| `tools/` | dash and stop tests, single runs, course builder, video renderer, official-script summary |
| `results/official_eval/` | official-script rows for v5, v1 and the teacher, plus `SUMMARY.md` |
| `results/farm/` | farm-score output for v5 |
| `results/dashes/` | 100 m dash and stop-test tables for v5 |
| `results/videos/` | course videos |
| `drift_fix_proposed.md` | root-cause post-mortem of the 9 drift attempts and proposed fixes |

<p align="center"><img src=".github/banner.svg" width="100%" alt="DHAV-Hy: A robot dog on wheels that gallops blind" /></p>

# DHAV-Hy Locomotion

**A blind, high-speed locomotion controller for the DHAV-Hy wheeled quadruped.**

**4th of 23 IITs** at **Inter IIT Tech Meet 15.0**, xTerra high-speed locomotion challenge.

[![Inter IIT Tech Meet 15.0](https://img.shields.io/badge/Inter%20IIT%20Tech%20Meet%2015.0-4th%20of%2023%20IITs-gold)](#)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](#quick-start)
[![Control](https://img.shields.io/badge/control-50%20Hz-green)](#how-it-works)
[![Simulator](https://img.shields.io/badge/simulator-MuJoCo%20%7C%20Isaac%20Sim-orange)](#evaluation)
[![Policy](https://img.shields.io/badge/policy-TorchScript-red)](submission/final.pt)
[![Onboard](https://img.shields.io/badge/onboard-Raspberry%20Pi%204-c51a4a)](#hardware-in-the-loop)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Demos](#demos) · [Training](#training) · [Evaluation](#evaluation) · [Hardware-in-the-loop](#hardware-in-the-loop) · [Repository layout](#repository-layout) · [License](#license)

[Policy package](submission/README.md) · [Deploy contract](submission/deploy.yaml) · [Technical report](docs/reports/5709-technical-report.pdf) · [Benchmark kit](evaluation/ops-kit/README.md) · [Hardware-in-the-loop](evaluation/ops-kit/hil/README.md)

**Sprint at 7 m/s in simulation**

https://github.com/user-attachments/assets/14644624-01d4-437e-9519-20cb0f755ab4

**Policy movie**

https://github.com/user-attachments/assets/8e98621c-a9a2-4c7d-afd3-e38b40e4adf6

The policy movie shows the four experts in simulation. The same clip is also in [`media/videos/demos/policy-showcase.mp4`](media/videos/demos/policy-showcase.mp4).

**Real hardware deployment**

https://github.com/user-attachments/assets/f27a6395-557b-4e8e-8b62-895c73575746

![DHAV-Hy galloping on a flat track in simulation](media/images/robot/dash-100m-poster.jpg)

DHAV-Hy is a 22.9 kg wheeled quadruped with 16 joints. Each of its four legs has a hip, a thigh, a calf and a wheel. This repository holds the controller built for the xTerra high-speed locomotion challenge at Inter IIT Tech Meet 15.0, together with the training code, evaluation harnesses and records behind it.

The controller is **blind**. It sees only joint readings, the IMU and a velocity command. It has no camera and no terrain map. Every 20 ms it outputs 12 leg position targets and 4 wheel speed targets. It is designed to run on a Raspberry Pi 4.

The wheels alone top out at about 3 m/s, so anything faster needs the legs to push. One exported policy, [`submission/final.pt`](submission/final.pt), covers rolling, climbing, galloping and sprinting.

| | |
|---|---|
| Submitted policy | [`submission/final.pt`](submission/final.pt), `BT2_20_R6_CBF_WIN35_WTX` |
| 100 m dash | 16.2–21.2 s at full stick, 0 falls in 18 MuJoCo runs |
| Payload | 0 falls and 0 self-contacts in 40 runs with 7–12 kg |
| Pi 4 inference | **REAL** 7.1 ms median policy compute, measured on the board |

## Contents

1. [Quick start](#quick-start)
2. [How it works](#how-it-works)
3. [Demos](#demos)
4. [Training](#training)
5. [Evaluation](#evaluation)
6. [Hardware-in-the-loop](#hardware-in-the-loop)
7. [Repository layout](#repository-layout)
8. [License](#license)

## Quick start

### 1. Install

Python 3.10 or newer is required. To run the policy on its own:

```bash
python -m venv .venv
source .venv/bin/activate
pip install "torch<2.16" numpy pyyaml  # 2.16 removed torch.jit.load
```

For closed-loop simulation, also install the MuJoCo stack in [`requirements.txt`](requirements.txt).

### 2. Run the policy

```bash
cd submission
python runners/run_policy.py --policy final.pt --ticks 500 --cmd_vx 2.0
```

This loads `final.pt`, runs 500 control ticks on one CPU thread, and prints the mean inference time per tick. `final.pt` is a self-contained TorchScript module. The four expert networks and the supervisor are compiled into it.

### 3. Simulate the robot

From the repository root, with MuJoCo installed:

```bash
python organizer/dark-starter/scripts/sim2sim_mujoco_dhav1w.py \
  --model organizer/dark-starter/xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
  --policy submission/final.pt --deploy-cfg submission/deploy.yaml \
  --cmd-vel 2.0 0 0 --duration 10 --actuator-model p50
```

To run the 78-scenario benchmark:

```bash
cd evaluation/ops-kit/bench
python suite.py --policy ../../../submission/final.pt --dark ../../../organizer/dark-starter --cases quick
python suite.py --policy ../../../submission/final.pt --dark ../../../organizer/dark-starter --cases all
```

### 4. Rebuild the checkpoint

From `submission/`:

```bash
bash runners/reproduce_final.sh
```

This rebuilds `final.pt` from its training checkpoints and checks that the weights, supervisor settings and actions match the shipped file.

## How it works

```
 IMU + joint state + velocity command
            │
            ▼
 60-value frame, 6-frame history (360 inputs)
            │
            ▼
 ┌──────────────────────── final.pt ─────────────────────────┐
 │                                                           │
 │   ROLL   rolling, 0–2.4 m/s                               │
 │   CLIMB  steps and steep slopes                           │
 │   MID    gallop, 2.2–7.5 m/s, payload                     │
 │   HIGH   sprint gallop, from 5.5 m/s                      │
 │                                                           │
 │   supervisor: picks experts, cross-fades them,            │
 │   holds heading, guards against self-collision            │
 └────────────────────────────┬──────────────────────────────┘
                              │
                              ▼
 12 leg position targets + 4 wheel speed targets, 50 Hz
```

| Part | What it does |
|---|---|
| Observation | One 60-value frame holds the velocity command, body angular velocity, projected gravity, joint positions, joint velocities, the last action and the base-pose command. Six frames are stacked oldest first, term by term. The layout is in [`deploy.yaml`](submission/deploy.yaml). |
| Experts | Each expert is trained for one regime. ROLL keeps leg use low at walking speed. MID and HIGH gallop above the wheel-only speed limit. CLIMB handles steps and steep slopes. |
| Supervisor | A deterministic router inside the same module. It selects an expert from commanded and estimated speed, waits before switching again so the gait does not chatter, and blends the old and new targets over a short window. It also calibrates gyro bias at standstill and holds a straight heading. |
| Self-collision barrier | Looks 30 ms ahead for wheel-to-wheel contact on the same side and limits the closing speed before the wheels meet. |
| Payload handling | When the robot is carrying a heavy load, the supervisor keeps it on the payload-trained MID expert. |

The driver never switches policies. Every mode lives inside the one checkpoint.

### Robot

| | |
|---|---|
| Mass | 22.91 kg |
| Wheel radius | 0.086 m |
| Joints | 16 = 4 × (hip, thigh, calf, wheel) |
| Control rate | 50 Hz (`policy_dt = 0.02`) |
| Leg gains | kp 40; kd 1.15 / 0.20 / 0.05 (hip / thigh / calf) |
| Wheel gains | kp 0, kd 0.90 |
| Wheel speed limit | 33–35 rad/s |
| Wheel-only speed | 2.84–3.01 m/s |
| Command range | vx −1.5 to 11 m/s, vy ±0.5 m/s, yaw rate ±0.5 rad/s |
| Onboard computer | Raspberry Pi 4 |

Leg motors follow a measured torque-speed curve. Hip and thigh torque is `min(38.71, 53.34 − 0.9759 ω − 0.04997 ω²)` N·m. The calf has twice the torque at half the speed.

![Measured leg torque-speed curves and the wheel motor model](docs/report/figures/fig2_actuator_physics.png)

## Demos

Click a still to open the clip.

| 100 m flat dash | Rough terrain | 10 kg payload |
|---|---|---|
| [![100 m dash](media/images/robot/dash-100m-poster.jpg)](media/videos/demos/100m-flat-out.mp4) | [![Rough terrain](media/images/robot/rough-terrain-poster.jpg)](media/videos/demos/rough-terrain.mp4) | [![Payload](media/images/robot/payload-poster.jpg)](media/videos/demos/payload-10kg-100m.mp4) |

| Stairs | Slippery terrain | Soft turf |
|---|---|---|
| [![Stairs](media/images/robot/climbing-stairs-poster.jpg)](media/videos/demos/climbing-stairs.mp4) | [![Slippery terrain](media/images/robot/slippery-terrain-poster.jpg)](media/videos/demos/slippery-terrain.mp4) | [![Soft turf](media/images/robot/soft-turf-poster.jpg)](media/videos/demos/soft-turf.mp4) |

| Policy movie | Push recovery | Standing dash |
|---|---|---|
| [![Policy movie](media/images/robot/policy-showcase-poster.jpg)](media/videos/demos/policy-showcase.mp4) | [![Push recovery](media/images/robot/push-recovery-poster.jpg)](media/videos/demos/push-recovery.mp4) | [![Standing dash](media/images/robot/dash-standing-poster.jpg)](media/videos/demos/dash-standing.mp4) |

More clips are in [`media/videos/`](media/videos/). The policy movie uses the same four experts without the self-collision barrier. Several of the other clips were recorded with ideal physics, so use the evaluation numbers below for measured performance.

## Training

The MID and HIGH experts were trained with PPO in MuJoCo and mjlab. The training code is in [`submission/train/`](submission/train/).

- [`submission/train/launch_ultra_mid.sh`](submission/train/launch_ultra_mid.sh) launches the MID expert. Set `WARM` to a MID checkpoint.
- [`submission/train/launch_ultra_high.sh`](submission/train/launch_ultra_high.sh) launches the HIGH expert.
- [`submission/configs/lineage.json`](submission/configs/lineage.json) lists the warm-start chain for each expert.
- [`submission/checkpoints/lineage/`](submission/checkpoints/lineage/) holds the checkpoints in that chain.

Training randomises friction, payload from 0 to 10 kg with centre-of-mass shifts, motor strength, latency, observation delay, pushes, terrain and the wheel speed limit.

Each expert was warm-started from the previous stage:

- **MID:** `ULTRA_MID_BT2/model_20` ← `ULTRA_MID_KXB/model_60` ← `MID_XC/model_50`
- **HIGH:** `ULTRA_HIGH_BT2/model_20` ← `ULTRA_HIGH_KXB/model_60` ← `ULTRA_HIGH_TERM_SC/model_50` ← earlier HIGH stages

Earlier policy families are kept in [`training/`](training/) and [`experiments/`](experiments/). They include a hybrid gait with a central pattern generator, HIM-PPO, RMA, and multi-teacher distillation.

## Evaluation

Closed-loop results for `final.pt` on the MuJoCo plant with the measured leg torque curve and 33–35 rad/s wheels:

| Check | Result |
|---|---|
| 100 m dash, 18 runs | 16.2–21.2 s at command 11 m/s, peak 7.5 m/s, 0 falls |
| Mean 100 m time at command 4 / 7 / 11 m/s | 28.3 / 22.5 / 18.5 s |
| Payload 7–12 kg with shifted centre of mass, 40 runs | 0 falls, 0 self-contacts |
| 86-scenario bench, 3 repetitions | 215 / 258 passed |
| Isaac Sim 100 m dash | 18.64–20.16 s, 0 falls |

Known weak cases are a 250 N push on the rear-left hip during gallop or braking, and lateral drift when nobody steers. The driver has to steer.

### Benchmarks

- [`evaluation/ops-kit/bench/`](evaluation/ops-kit/bench/) runs 78 scenarios: flat speed sweeps, ramps, pushes, payloads, friction and the 100 m dash.
- [`evaluation/isaac-policy-bench/`](evaluation/isaac-policy-bench/) checks the policy in Isaac Sim.
- [`evaluation/sim2real-bench/`](evaluation/sim2real-bench/) sweeps sim-to-real factors.
- [`submission/logs/eval/`](submission/logs/eval/) stores the evaluation logs for the exported policy.

The Mac-only benches are **MODEL**: their delays are assumed robot hardware. The result header of each bench lists the delays of each profile.

## Hardware-in-the-loop

![Hardware-in-the-loop setup: physics on the Mac, policy on the Raspberry Pi](media/images/figures/hil-architecture.png)

The Raspberry Pi runs the policy. A Mac runs the MuJoCo body. Start from [`evaluation/ops-kit/hil/README.md`](evaluation/ops-kit/hil/README.md).

Latency is reported in three parts:

- **REAL**: measured on the Pi, and the robot has it too. Policy compute, and Pi wake-up plus I/O.
- **MODEL**: robot hardware the rig cannot measure. CAN write, the motor-controller cycle and the wait for the next 5 ms motor frame. These are assumptions until they are calibrated on the robot.
- **RIG**: only this bench has it. The Ethernet hop and Mac scheduling.

The Pi 4 hardware-in-the-loop stage-1 report was measured on `KXB_R6`, which has the same networks as `final.pt` with earlier supervisor settings. On the seven-case smoke gate:

```
applied mean 30.3 ms = REAL 10.3 (compute 9.6 + Pi I/O 0.7) + MODEL 20.0 (CAN 2.0 + motor frame / controller ≈ 18.0) + RIG 0.0
RIG Ethernet + Mac p99 typically 1.7–2.4 ms: measured, not applied. Dropped ticks 0.
```

No **RIG** part reached the simulated robot. The MODEL delays are assumptions until they are calibrated on the robot. Policy compute alone on the Pi 4 is **REAL** 7.1 ms at the median, measured on the board. Details are in [`HIL_stage1_KXB_R6.md`](submission/logs/eval/hil_pi4/HIL_stage1_KXB_R6.md).

## Repository layout

| Path | What |
|---|---|
| [`submission/`](submission/) | The exported policy `final.pt`, its runners, training code, configs and evaluation logs |
| [`policies/`](policies/) | Other exported candidate policies |
| [`training/`](training/) | Training code for earlier policy families |
| [`experiments/`](experiments/) | Later experiments on speed, stability and terrain |
| [`evaluation/`](evaluation/) | Benchmarks, Isaac Sim, sim-to-real sweeps and the Raspberry Pi hardware-in-the-loop rig |
| [`tools/`](tools/) | Training farm, GPU job runner and simulation environments |
| [`results/`](results/) | Recorded benchmark and onboard timing runs |
| [`docs/`](docs/) | Design notes, diagrams and reports |
| [`media/`](media/) | Demo videos and stills |
| [`organizer/`](organizer/) | The DHAV-Hy robot model and simulation starter kit |
| [`archive/`](archive/) | Older packages and patches |

[`FOLDER_MAP.md`](FOLDER_MAP.md) maps the old working-tree names to these paths. Large historical weights, training dumps and private team material are kept locally and are not stored in this repository.

### Documentation

- [Technical report](docs/reports/5709-technical-report.pdf)
- [Master technical report](docs/report/xterra_technical_report.pdf)
- [Project knowledge base](docs/notes/dhav-hy-project-knowledge.md)
- [Project story](docs/notes/dhav-hy-story.md)
- [Novelty presentation](docs/presentation/5709-novelty-presentation.html)

See [CONTRIBUTING.md](CONTRIBUTING.md) for the checks to run before changing the policy.

## License

This repository is under the [Apache License 2.0](LICENSE). The DHAV-Hy robot model has its own [licence](organizer/DHAV-Hy-LICENSE). See [NOTICE](NOTICE).

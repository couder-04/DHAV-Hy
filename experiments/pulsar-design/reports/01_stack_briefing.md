# Briefing 01: a MuJoCo-first stack for the wheeled-quadruped speed policy

Date: 2026-10-29. Status: for discussion. Nothing has been installed or run yet.
(Local only. This stays out of git until you say so.)

## 1. The target (compressed from the PS)

| Thing | Value | What it means for us |
|---|---|---|
| Robot | 16 DoF: 12 leg joints (position PD) + 4 wheels (velocity control) | Action = 12 leg position offsets + 4 wheel velocity targets, each with its own scale |
| Policy | 50 Hz; input = joint states + IMU (or a history of them); output is 16-dim | It's blind, so it has to *estimate* base velocity internally |
| Compute | Raspberry-Pi class (public info says quad Cortex-A76, so Pi 5 class) | Small MLP or tiny GRU; export to TorchScript/ONNX |
| Score | Real 100 m dash 60%, hidden sim eval 25%, report 10%, novelty 5% | Sim-to-real is the main event |
| Robustness | ~10 cm obstacles, 10 kg payload, COM ±7 cm xy / +14 cm z, 250 N × 0.1 s side push, unknown friction | Each of these becomes a domain randomization range |
| Fail | 70° pitch or roll; no re-run if the policy falls | Play it conservative on the real run instead of chasing a record |
| Deliverable | `final.pt` in a private fork of *their* repo (probably Isaac Lab or legged_gym style) | Whatever we train in, the output has to load in their runner |
| Public info on the robot | Claimed top speed ~5 m/s, 10 kg payload | Realistic target: 4–6 m/s if the actuators allow it |

## 2. Main technical finding: MJX-JAX vs MuJoCo Warp

MuJoCo now has **two GPU backends**:

| | MJX-JAX (the "classic" MJX) | MuJoCo Warp (MJX-Warp) |
|---|---|---|
| Hardware | Any JAX device (NVIDIA, AMD, TPU, Apple) | NVIDIA only |
| Collisions | **cylinder ↔ hfield / mesh / box are NOT supported** | All geom pairs |
| Many contacts | Slower (dense Jacobians, CG/Newton solvers only) | Built for many contacts |
| Gradients | Yes (differentiable) | No |

**Why this matters:** wheels are naturally modeled as cylinders, and rough
terrain is usually a heightfield. In MJX-JAX, a cylinder wheel would pass
straight through a heightfield. There are workarounds (model the wheel as a
sphere or a ring of spheres, or build terrain from boxes), but they change the
contact physics right where it matters most: rolling at speed. MuJoCo Warp
handles the cylinder-on-heightfield case natively.

→ My recommendation: use **MuJoCo Warp as the physics backend** and plain
MuJoCo (CPU) for sim-to-sim checks and visualization. Use MJX-JAX only if we
need gradients or end up on non-NVIDIA hardware.

## 3. Options for "the lab"

| Option | What it is | Fit for us |
|---|---|---|
| **mjlab** (mujocolab/mjlab, Apache-2.0) | Isaac Lab's manager-based API (obs/reward/event/curriculum managers) running on MuJoCo Warp. Ships velocity-tracking tasks (G1 humanoid example). Installs with `uv`; needs an NVIDIA GPU to train. | **Best match** for "MuJoCo + a lab". It uses the same mental model as Isaac Lab, so porting reward and DR code to or from the organizer repo is cheap. It ships no wheeled robot, so we add one. |
| MuJoCo Playground (google-deepmind) | Monolithic JAX envs (Go1, Barkour, Berkeley humanoid…) with Brax PPO; the Warp backend is also available at HEAD | Good for learning and Colab; its quadruped joystick env is a useful reference. Less modular, and no wheeled env. |
| robot_lab (fan-ziqi), on Isaac Lab | Has Go2W, B2W, M20, Tita, ZSL1W and MagicDog-W rough-terrain velocity tasks, and now lists a `newton_mjwarp` physics option | The best *reference* for wheeled reward and action design, even if we never run Isaac |
| Isaac Lab directly | Probably what the organizer repo uses | We'll have to read it anyway once their repo is out |

Proposed split: **mjlab is our training lab**, **robot_lab is a reference
implementation we read**, **MuJoCo CPU is the sim-to-sim gate**, and we adapt
to whatever runner the organizer repo ships.

## 4. Picking "the best robot"

The competition robot is fixed (we get their URDF later). Until then we need
the closest possible **proxy**:

| Proxy | DoF | Why |
|---|---|---|
| **Unitree Go2-W** | 12 legs + 4 wheels = 16 | Same action layout as ours, ~18 kg, and the most public RL work (robot_lab, Go2-W papers). `unitree_mujoco` lists `go2w` in its config, and robot_lab has the URDF. **My pick.** |
| Unitree B2-W | 16 | Heavier and bigger; also in robot_lab |
| Deep Robotics M20 | 16 | Industrial robot; size class may be closer, but I haven't checked |

Plan: build the whole pipeline on Go2-W, and design it so that swapping in the
real URDF is just a config change (joint names, PD gains, default pose, wheel
radius).

## 5. The method stack (same as the Cowork syllabus)

1. PPO (rsl_rl style) with an **asymmetric actor-critic**: the critic sees the
   true velocity, friction, payload and COM; the actor sees only
   proprioception.
2. A **velocity estimator** inside the policy (concurrent estimator from
   Ji 2022, HIMLoco or DreamWaQ), because a blind robot still needs to know
   how fast it is going.
3. **Domain randomization** on exactly the PS ranges: friction, +10 kg payload,
   COM shift, 250 N pushes, motor strength, PD gains, action latency and
   observation noise.
4. A **velocity curriculum** (grid or adaptive over vx and yaw, Margolis 2022)
   plus **adaptive command scheduling** for the launch from standstill
   (Tao 2026: 11.65 m/s outdoors on BlackPanther2. That robot isn't wheeled,
   but the actuator-envelope and ACS ideas carry over).
5. **Actuator realism**: put the torque–speed envelope in sim so the policy
   can't use torques the motors can't produce at speed. Ask the organizers
   for motor curves.
6. **Cost of transport (CoT)**: a joint-power penalty so the policy prefers
   rolling over stepping on flat ground (ATRos style).

## 6. Where we differ from the Cowork report

The Cowork report said to train in whatever the organizer repo uses and use
MuJoCo only for sim-to-sim checks. You chose MuJoCo first. That works **if**
we keep one rule: *our env must match their observation ordering, action
scaling, PD gains and 50 Hz decimation exactly*, so `final.pt` drops straight
into their runner. mjlab's Isaac-Lab-shaped API makes that matching much
cheaper. The risk is physics differences between PhysX and MuJoCo. That's
also a free robustness check, and the hidden sim eval may run in either
simulator.

## 7. Proposed first steps (each needs your OK)

1. **Learn**: I walk you through mjlab's manager structure using its G1
   velocity task (read only, no install).
2. **Check hardware**: run `nvidia-smi` to see your GPU (this decides Warp vs
   JAX).
3. **Install** mjlab in an isolated `uv` env, only after you approve.
4. **Port Go2-W** (URDF → MJCF, wheel geoms, PD and velocity actuators) and
   check that it stands and rolls in the plain MuJoCo viewer.
5. **First flat-ground velocity task** for Go2-W in mjlab.
6. **Add a `.gitignore`** to the repo so `claude_reports/`, `mock/`,
   `something_nothing/`, logs and checkpoints can't be committed by accident.
   The repo has no `.gitignore` right now.

## 8. Open questions for you

- What GPU(s) do you have locally? Is there a cloud GPU we're allowed to use
  privately?
- Has the organizer repo/URDF been released yet, and which framework does it
  use?
- Experiment tracking: TensorBoard (local, so no link risk) or W&B (would have
  to stay private)? I'd default to TensorBoard so there's no URL at all.

## Sources

- mjlab: https://github.com/mujocolab/mjlab · paper arXiv 2601.22074
- MJX docs (collision table, Warp vs JAX): https://mujoco.readthedocs.io/en/stable/mjx.html
- MuJoCo Playground: https://github.com/google-deepmind/mujoco_playground · arXiv 2502.08844
- robot_lab: https://github.com/fan-ziqi/robot_lab
- unitree_mujoco: https://github.com/unitreerobotics/unitree_mujoco
- Tao et al., speed limit / ACS: arXiv 2609.13289
- Go2-W long-distance RL navigation: arXiv 2606.21387
- Wheeled-quadruped racing with load-transfer MPC: arXiv 2606.26313
- Lee et al., wheeled-legged navigation & locomotion: arXiv 2405.01792
- Go2-W specs: https://m.unitree.com/go2-w
- Public robot specs (news): idrw.org, thedefensenews.com

# D02 TLDR — robot models and simulation assets

Source: `D02_robot_models_writeup.md`. One robot, DHAV-1W, copied into many
`xterra_loco` trees in two generations; `dark/xterra_loco/mjlab/assets/dhav1w/` is the
current description, and `draco-multi-teacher` mixes the two. Actuator law: see D01.

## Which copy is current

Hashes are SHA-256 prefixes of the file bytes.

| Generation | MJCF | URDF | Constants | Total mass |
|---|---|---|---|---|
| Current (`dark`) | `bf8c277906ab` | `9da58451ad0a` | `44cffcf0c7a7` | **22.91382 kg** (MJCF and URDF agree) |
| Older | `a034dea90833` | `b04a0418bba5` | `822600c66f6b` | MJCF 22.91382 kg; URDF **20.74621 kg** (pre-scale masses) |

| Tree | Generation | What it holds |
|---|---|---|
| `dark/xterra_loco` | current | MJCF, URDF, constants, meshes, 3 scenes. **Use this.** |
| `dark-horse/xterra_loco` | current | robot files only, no scenes |
| `himloco-train/xterra_loco` | current | identical to dark-horse |
| `_whatsapp_xterra_extract/organizer_kit/…/xterra_loco` | current | robot files identical to dark-horse; the kit is the team's fork at `fe9cca4` (9 Nov), not the organiser's starter (D13) |
| `saipipeline1/xterra_loco` | current | robot files + `scene_flat.xml`; no `LICENSE` |
| `light-matter/FINAL_V3_ORIG_STAIR{,_V2}_BUNDLE/…/vendor_dark_main` | current | MJCF, meshes, 3 scenes; no constants, URDF or `LICENSE`; the two bundles are byte-identical |
| `emin_job-/experiments/*/dark/xterra_loco` (6 trees) | current | constants + `__init__.py` only; cannot be simulated |
| `RMA/xterra_loco` | older | stairs 10 cm; uneven 4 / 8 / 10 cm |
| `sim2real-policy/xterra_loco` | older | same, plus uneven 2 cm |
| `thou_shall_move_laterally/xterra_loco` | older | asset tree identical to sim2real-policy |
| `draco-multi-teacher/train/xterra_loco` | **mixed** | current constants, older MJCF + URDF: two different robots |

Every mesh-complete copy has 17 STLs. The 4 wheel STLs are one file (906,584 bytes, `51c95e80dcd4`).

## The body (current MJCF / URDF)

17 links, 16 actuated joints, DHAV 1.3 body on 0.086 m wheels.

| Link | Count | Mass each (kg) | Inertia (ixx, iyy, izz) |
|---|---|---|---|
| base | 1 | 8.07906075 | 0.03695430, 0.09728527, 0.11921838 |
| hip | 4 | 0.954 | 0.00054667, 0.00114266, 0.00083708 |
| thigh | 4 | 1.456 | 0.00861805, 0.00864128, 0.00136507 |
| calf | 4 | 0.73669 | 0.00447114, 0.00467138, 0.00031981 (rear differ in 5th digit) |
| wheel | 4 | 0.562 | 0.0007, 0.0012, 0.0007 (diagonal, round values) |

Base and legs: CAD tensor × mass ratio, nonzero mirrored products of inertia. Wheel row does
not follow the header: the scaled tensor (older MJCF) is `0.00120080, 0.00220646, 0.00120080`.

| Kinematics | Value |
|---|---|
| Hips on base | `(±0.2235, ±0.0535, 0)`; hip-axis wheelbase 0.447 m |
| Thigh joint | 0.09815 m outboard of hip |
| Calf joint | 0.25 m below thigh |
| Axle | 0.04596966 m outboard, 0.22088353 m below calf joint |
| Body-frame axle | `y = ±0.19762` m; track 0.3952 m |
| Wheel collision | cylinder r 0.086 m, width 0.054 m (half-width 0.027), not the STL |
| IMU site | `(0.07623, 0.00875, 0.00705)` |

| Joint class | Joints | Axis | Range (rad) | Motor range |
|---|---|---|---|---|
| abduction | `*_hip_joint` | x | ±0.8378 | ±40 N·m |
| hip | `*_thigh_joint` | y | −1.7169 to 2.5758 | ±40 N·m |
| knee | `*_calf_joint` | y | −2.80 to −0.86 | ±80 N·m |
| wheel | `*_wheel_joint` | y | unlimited | ±14 N·m |

| Shared parameter | Value |
|---|---|
| Leg damping / armature | 0.1 / 0.013841 |
| Wheel damping / armature | 0.03388889 / 0.01 |
| Frictionloss | 0.2, all classes |
| Compiler | radians, `timestep 0.0005` (2 kHz, inherited by every scene), RK4, elliptic cones, `impratio 100` |
| Sensors | joint pos (noise 0.01), vel (0.1), actuator force (0.1); gyro, velocimeter, accelerometer at IMU (plain + `imu_ang_vel`, `imu_lin_vel`, `imu_lin_acc`); `root_angmom`; base frame |
| Collision | primitives: trunk box half `0.1781 0.10 0.057` (356.2 × 200 × 114 mm), 4 under-trunk boxes, hip cylinders, 2 boxes/thigh, 3 cylinders/calf, wheel cylinders |
| Raw MJCF contact | default `contype 1, conaffinity 1` (self-collides); wheels `condim 6`, friction `0.8 0.02 0.01`, priority 1 |
| Wheel visual | STL is 50.76426 mm off its origin; current MJCF `refpos="0 -0.05076426 0"` + matching URDF visual origin; older URDF leaves it at 0 (mesh beside the cylinder) |

Both MJCF and URDF cite `../NOTES.md`; that file is in no tree.

## Older vs current generation

| Item | Older | Current |
|---|---|---|
| URDF masses | base 7.87906075, hip 0.81144848, thigh 1.38185132, calf 0.65370687, wheel 0.36977 (sum 20.74621 kg) | MJCF masses (22.91382 kg) |
| Wheel inertia | scaled CAD tensor | round triple |
| URDF wheel visual origin | 0 (drawn 50.8 mm off) | corrected |
| `FULL_COLLISION.conaffinity` | `1` (self-collision on) | `0` (robot geoms still hit a `conaffinity 1` floor, not each other) |
| `dhav1w_constants.py` size | 5,961 bytes | 5,961 bytes; only `conaffinity` differs |

URDF source: SolidWorks export `XTR_Dummy_Wheeled_DHAV_1.3_4 - V1.1`, calf inertia pose and
thigh L/R symmetry corrected.

| Load path | Wheel contact | Other `*_collision` geoms | Self-collision |
|---|---|---|---|
| Raw `dhav1w.xml` | `condim 6`, friction 0.8 | MJCF default | on |
| `get_dhav1w_robot_cfg()` (`CollisionCfg`) | `condim 3`, friction 0.6 | `condim 1` | off (current constants) |

## Two stances

| Pose | Hips | Front thigh / calf | Rear thigh / calf | Base height | Notes |
|---|---|---|---|---|---|
| `INIT_STATE` (constants + MJCF header) | 0 | 0.65 / −1.44 | 0.87 / −1.37528 | stands 0.44049 m, spawns 0.45 m | 4 wheels level, 8 contacts within 1.7 µm of `dist = 0` |
| MJCF keyframe `stand` | ±0.1 | all calves −1.33 | — | 0.4341 m | nose-down, rear wheels 12 mm high; solved for old abduction tilt |
| MJCF keyframe `sleep` | — | calves on −2.8 stop | — | 0.1075 m | parked |

Design choice: train and ship on `INIT_STATE` (level spawn, matches `get_dhav1w_robot_cfg()`,
written to `deploy.yaml` by `mjlab_writer.py`). Default joint positions may change; the wheel
`kd` ≤ 1.5 limit comes from the team's Discord summary, not the raw organiser capture (D13).

| Evidence | Count |
|---|---|
| `deploy.yaml` matching `INIT_STATE` | 759 of 760 at the D02 count; D08 counts 767 (89 distinct) on 6 Dec (incl. `dark/submission`, V4 / FINAL_V3, finalist A/B, RARL MODEL_A/B, `hybrid_gait/submission`) |
| `stand`-keyframe deploy | 1: `policies/pulsar_s3off_stage1f/deploy.yaml` |
| Playback still resetting to `stand` | e.g. pulsar `a100_s2_s3_suite.py` (not the mjlab training path) |

## Scene wrappers (include `dhav1w.xml`, add a floor)

| File | Where | Contents |
|---|---|---|
| `scene_flat.xml` | dark and any copy with scenes | infinite plane |
| `scene_stairs.xml` | dark, light-matter | 64 risers × 8 cm, tops 0.08–5.12 m |
| `scene_uneven.xml` | dark, light-matter | 833 buried spheres, 2.1–6.0 cm (mean 4.0 cm) |
| `scene_stairs_h10.xml` | RMA, sim2real-policy, thou_shall | 64 risers × 10 cm |
| `scene_uneven_h02.xml` | sim2real-policy, thou_shall | ≤ 2.0 cm |
| `scene_uneven_h04.xml` | RMA, sim2real-policy, thou_shall | ≤ 4.0 cm |
| `scene_uneven_h08.xml` | RMA, sim2real-policy, thou_shall | 2.8–8.0 cm |
| `scene_uneven_h10.xml` | RMA, sim2real-policy, thou_shall | ≤ 10.0 cm |

13 `hfield_lrough*.png` in `meshes/` (indices 03, 07–12, 14, 16–20; 1,797,038 bytes) are
referenced by nothing.

## Other robots (not DHAV)

| File | Robot | Key numbers |
|---|---|---|
| `go1_velocity_rl/models/go1_wheeled.xml` (+ `_scene`) | Unitree Go1 + foot wheels | wheel r 0.055 m, half-width 0.025, 0.35 kg; position `kp 100`; ±23.7 N·m hip/thigh, ±35.55 knee |
| `go1_velocity_rl/models/wheeled_quad_scene.xml` | primitive quad | 8 kg box + 4 × 0.3 kg capsules + 4 × 0.5 kg wheels (r 0.07) = 11.2 kg; velocity actuators ±30 N·m, ctrl ±25 |
| `go1_velocity_rl/mujoco_menagerie/` | DeepMind Menagerie snapshot | 74 models, Apache; Go1 changelog latest 2026-11-01; 73 unused |

DHAV license: `mjlab/assets/dhav1w/LICENSE` (Inter IIT Tech Meet 15.0 participation,
non-commercial research). Missing in `saipipeline1` and both light-matter snapshots.

## Consequences

| Claim | Detail |
|---|---|
| Use `dark/.../dhav1w/` | MJCF = URDF = 22.91382 kg, wheel mesh on axle |
| RMA, sim2real-policy, thou_shall | 20.74621 kg URDF, scaled wheel inertia, self-collision on, mesh 50.8 mm off |
| `draco-multi-teacher` | disagrees with itself (current constants, older geometry) |
| `emin_job-` trees | constants only; not simulatable |
| Raw MJCF vs cfg loader | raw: self-collision, friction 0.8; loader: no self-collision, friction 0.6 |
| Stance | `INIT_STATE` (0.44049 m, level) is the training and ship pose; `stand` is a different, nose-down pose |
| Go1 / primitive quad runs | a different machine: 0.055 / 0.07 m wheels vs DHAV 0.086 m and 40/80/14 N·m |

## D02 membership corrections

| Entry | Problem | Moved to |
|---|---|---|
| sibling `tasks/`, `rl/`, training scripts in each `xterra_loco` | training stack, not the robot description | D19 |
| organiser kit `licenses/`, `docs/`, `submission/*.yaml` | organiser material / docs / contracts | D13, D12, D08 |
| `scene_*.xml` | terrain wrappers that live beside the robot | D03 |

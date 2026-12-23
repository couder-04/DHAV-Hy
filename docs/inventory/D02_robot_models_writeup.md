# D02 — Robot models & simulation assets

The competition robot is one description, DHAV-1W: a DHAV 1.3 body on 0.086 m
wheels, 17 links, 16 actuated joints. It is copied under many `xterra_loco`
trees. Those copies are two generations, and one tree mixes them. Actuator
numbers that sit on top of this body are in `D01_hardware_actuators_writeup.md`.

Hashes below are SHA-256 prefixes of the file bytes. `__pycache__` is ignored.

## 1. Which copy is current

`dark/xterra_loco/mjlab/assets/dhav1w/` is the current description: MJCF, URDF,
constants and meshes agree with each other.

Same bytes as `dark` on the robot files (MJCF `bf8c277906ab`, URDF
`9da58451ad0a`, constants `44cffcf0c7a7`, every mesh):

| Tree | What it actually holds |
|---|---|
| `dark-horse/xterra_loco` | robot files only; no scene wrappers |
| `himloco-train/xterra_loco` | identical to dark-horse |
| `_whatsapp_xterra_extract/organizer_kit/.../xterra_loco` | robot files identical to dark-horse; the kit is a filtered zip of the team's own fork at `fe9cca4` (9 Nov), not the organiser's original starter (D13 §5) |
| `saipipeline1/xterra_loco` | robot files plus `scene_flat.xml`; no `LICENSE`, no stair or uneven scene |
| `light-matter/FINAL_V3_ORIG_STAIR_BUNDLE/.../vendor_dark_main` | current MJCF, meshes and the three scenes; no constants, no URDF, no `LICENSE` |
| `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/.../vendor_dark_main` | byte-identical to the bundle above |
| `emin_job-/experiments/*/dark/xterra_loco` (6 trees) | current `dhav1w_constants.py` and `__init__.py` only; no MJCF, URDF or mesh |

Older generation, MJCF `a034dea90833` and URDF `b04a0418bba5`:

| Tree | Constants | Extra scenes |
|---|---|---|
| `RMA/xterra_loco` | old, `822600c66f6b` | stairs 10 cm; uneven 4 / 8 / 10 cm |
| `sim2real-policy/xterra_loco` | old, same hash | those, plus uneven 2 cm |
| `thou_shall_move_laterally/xterra_loco` | old, same hash | identical asset tree to sim2real-policy |
| `draco-multi-teacher/train/xterra_loco` | **current** | `scene_flat.xml` only |

`draco-multi-teacher` is the mixed tree: current constants, older MJCF and
older URDF. Loading its URDF and its MJCF is two different robots.

Every mesh-complete copy has the same 17 STLs. The four wheel STLs are one
file repeated (906,584 bytes, `51c95e80dcd4`).

## 2. The body

Seventeen links. Sum of the `<inertial>` masses in the current MJCF and the
current URDF is **22.91382 kg**, the 22.914 kg quoted in the file header.

| Link | Count | Mass each (kg) | Current inertia (ixx, iyy, izz) |
|---|---|---|---|
| base | 1 | 8.07906075 | 0.03695430, 0.09728527, 0.11921838 |
| hip | 4 | 0.954 | 0.00054667, 0.00114266, 0.00083708 |
| thigh | 4 | 1.456 | 0.00861805, 0.00864128, 0.00136507 |
| calf | 4 | 0.73669 | 0.00447114, 0.00467138, 0.00031981 (rear calves differ in the 5th digit) |
| wheel | 4 | 0.562 | 0.0007, 0.0012, 0.0007 |

Products of inertia are nonzero on the base, hips, thighs and calves, and
mirrored left/right. Wheel inertia is diagonal.

The header states that each `fullinertia` is the CAD tensor scaled by that
link's mass ratio, added mass treated as a uniform density increase. That is
true for the base and the legs. It is how the older MJCF treats the wheels
too. The current wheel row does not follow it: scaling the older URDF wheel
tensor by `0.562 / 0.36977` gives `0.00120080, 0.00220646, 0.00120080`, which
is exactly the older MJCF. The current files replace that with the round
triple above. The header comment still describes the scaled tensor.

Kinematics, from the MJCF joint origins:

- Hips at `(±0.2235, ±0.0535, 0)` on the base. Hip-axis wheelbase 0.447 m.
- Thigh joint 0.09815 m outboard of the hip, calf joint 0.25 m below the thigh.
- Axle 0.04596966 m outboard and 0.22088353 m below the calf joint.
- Body-frame axle at `y = ±0.19762 m`, track 0.3952 m. Tread half-width 0.027 m,
  so the collision cylinder is 0.054 m wide.
- Wheel collision is a cylinder, radius 0.086 m, not the STL.

Joint ranges in the MJCF default classes:

| Class | Joints | Axis | Range (rad) | Motor range |
|---|---|---|---|---|
| abduction | `*_hip_joint` | x | ±0.8378 | ±40 N·m |
| hip | `*_thigh_joint` | y | −1.7169 to 2.5758 | ±40 N·m |
| knee | `*_calf_joint` | y | −2.80 to −0.86 | ±80 N·m |
| wheel | `*_wheel_joint` | y | unlimited | ±14 N·m |

Shared joint parameters: leg damping 0.1, leg armature 0.013841, wheel damping
`0.03388889`, wheel armature 0.01, frictionloss 0.2 on all four classes.
Compiler: radians, `timestep 0.0005`, RK4, elliptic cones, `impratio 100`.
That integrator step is inside `dhav1w.xml`, so every scene that includes it
inherits 2 kHz.

IMU site at `(0.07623, 0.00875, 0.00705)`. Sensors on the MJCF: joint position
(noise 0.01), joint velocity (0.1), actuator force (0.1), gyro, velocimeter
and accelerometer at the IMU under both the plain names and the MJLab names
`imu_ang_vel`, `imu_lin_vel`, `imu_lin_acc`, plus `root_angmom` and the base
frame sensors.

Collision is primitive, separate from the visual meshes: a trunk box
(half-size `0.1781 0.10 0.057`, full `356.2 × 200 × 114 mm`), four small
under-trunk boxes, hip cylinders, two boxes per thigh, three cylinders per
calf, and the wheel cylinders. The default collision class is `contype 1`,
`conaffinity 1`, so a raw load of the MJCF self-collides. Wheel geoms in the
MJCF are `condim 6`, friction `0.8 0.02 0.01`, priority 1.

The wheel STL is authored 50.76426 mm off its own origin along y. All four
files are that one mesh. The current MJCF sets `refpos="0 -0.05076426 0"` and
the current URDF sets a matching visual origin, so the rendered tyre sits on
the collision cylinder. The older URDF leaves the visual origin at zero, so
the mesh draws beside the cylinder. Mass and collision do not move with it.

Both the MJCF and the URDF cite `../NOTES.md`. That file is not in any of
these trees.

## 3. URDF versus MJCF

The URDF header says it was generated from the SolidWorks export
`XTR_Dummy_Wheeled_DHAV_1.3_4 - V1.1`, with the calf inertia pose and the
left/right thigh symmetry corrected.

The older URDF still has the pre-scale masses. Seventeen links sum to
**20.74621 kg**: base 7.87906075, hip 0.81144848, thigh 1.38185132, calf
0.65370687, wheel 0.36977. The current URDF was rewritten to the MJCF masses
and the round wheel inertia, and gained the visual-origin correction. The
older MJCF had already taken the new masses; its only numerical difference
from the current MJCF is the four wheel `fullinertia` rows.

`dhav1w_constants.py` is the same length in both generations (5,961 bytes).
The only change is `FULL_COLLISION.conaffinity`: `1` in the older file, `0`
in the current file. With `conaffinity 0` and `contype 1`, robot geoms still
collide with a floor of `conaffinity 1` and stop colliding with each other.
The older constants leave self-collision on. Everything else in the constants
file matches, including the stance, the actuator configs and the wheel law
covered in D01.

`CollisionCfg` also overrides the MJCF contact at load time: wheel `condim 3`
and friction `(0.6,)`, every other `*_collision` geom `condim 1`. A playback
that compiles `dhav1w.xml` directly keeps `condim 6` and friction 0.8.

## 4. Two stances in the current model

The constants `INIT_STATE`, and the MJCF header, describe one pose: hips 0,
front thigh 0.65 and calf −1.44, rear thigh 0.87 and calf −1.37528. The
header says that pose stands at 0.44049 m with all four wheels level, eight
wheel/floor contacts inside 1.7 µm of `dist = 0`. The spawned base height in
`INIT_STATE` is 0.45 m.

The MJCF keyframe `stand` is a different pose: hips ±0.1, every calf −1.33,
base height 0.4341 m. Its own comment says this pose is nose-down, the rear
wheels 12 mm higher than the front, and that the keyframe heights were solved
for the old hip-abduction tilt. Keyframe `sleep` parks the calves on the
−2.8 rad stop at base height 0.1075 m.

Both poses shipped in the organiser starter from the first commit; the later
“Updated robot model” commit did not change either. Teams may change default
joint positions (the team's Discord summary and knowledge file §13.1 add wheel
`kd` ≤ 1.5; that limit is not in the raw organiser capture, see D13 §6); the
rules do not require using only these two stances.

### Design choice: train and ship on `INIT_STATE`

We use `INIT_STATE`, not the MJCF `stand` keyframe, for mjlab training resets
and for shipped `deploy.yaml` `default_joint_pos`.

Reasons:

- Level contact at spawn: all four wheels on the floor, no nose-down pitch to
  settle out of before the first policy step.
- Matches `get_dhav1w_robot_cfg()` → `init_state=INIT_STATE`, so rewards and
  observations that subtract `default_joint_pos` stay consistent with reset.
- Export writes that same pose into `deploy.yaml` via `mjlab_writer.py`.

Evidence in this workspace: 759 of 760 `deploy.yaml` files match `INIT_STATE`
(count taken before D08's 6 Dec census of 767 files, 89 distinct),
including the latest `dark/submission/deploy.yaml`, V4 / FINAL_V3 candidates,
finalist A/B, RARL MODEL_A/B, and `hybrid_gait/submission`. The only
`stand`-keyframe deploy found is `policies/pulsar_s3off_stage1f/deploy.yaml`.
A few MuJoCo playback paths (e.g. pulsar `a100_s2_s3_suite.py`) still call
`mj_resetDataKeyframe(..., "stand")`; that is not the mjlab training path.

We did not treat `stand` as a speed stance. Top speed comes from gait and hip
swing after launch; the nose-down keyframe mainly adds a bad standing start.

## 5. Scene wrappers and the unused heightfields

These files include `dhav1w.xml` and add a floor. They are playback terrain
stored in the asset directory.

| File | Where | Contents |
|---|---|---|
| `scene_flat.xml` | dark, and any copy that has scenes | infinite plane |
| `scene_stairs.xml` | dark, light-matter | 64 risers of 8 cm, tops 0.08 m to 5.12 m |
| `scene_uneven.xml` | dark, light-matter | 833 buried spheres, protrusion 2.1–6.0 cm (mean 4.0 cm); model name says 6 cm |
| `scene_stairs_h10.xml` | RMA, sim2real-policy, thou_shall | 64 risers of 10 cm |
| `scene_uneven_h02.xml` | sim2real-policy, thou_shall | same 833 spheres, protrusion up to 2.0 cm |
| `scene_uneven_h04.xml` | RMA, sim2real-policy, thou_shall | up to 4.0 cm |
| `scene_uneven_h08.xml` | RMA, sim2real-policy, thou_shall | same 833 spheres, protrusion 2.8–8.0 cm |
| `scene_uneven_h10.xml` | RMA, sim2real-policy, thou_shall | up to 10.0 cm |

Thirteen `hfield_lrough*.png` files sit in `meshes/` (indices 03, 07–12, 14,
16–20; 1,797,038 bytes). No MJCF, URDF, Python, YAML or markdown in the
workspace references them.

## 6. The other robots

`go1_velocity_rl/models/` is three files, and none of them is DHAV.

- `go1_wheeled.xml` is the Unitree Go1 description with a cylinder wheel
  grafted at each foot: radius 0.055 m, half-width 0.025 m, mass 0.35 kg.
  Position actuators, `kp 100`, effort ±23.7 N·m on hip and thigh and ±35.55
  N·m on the knee. `meshdir` points at
  `go1_velocity_rl/mujoco_menagerie/unitree_go1/assets` (5 files).
  `go1_wheeled_scene.xml` includes it and adds a floor.
- `wheeled_quad_scene.xml` is a primitive: chassis box mass 8 kg, four
  capsules of 0.3 kg, four cylinders of radius 0.07 m and mass 0.5 kg.
  Total 11.2 kg. Four velocity actuators, default force range ±30 N·m,
  control range ±25. No mesh.

`go1_velocity_rl/mujoco_menagerie/` is a Google DeepMind Menagerie snapshot,
74 model directories, Apache-licensed, unrelated to the DHAV license. The Go1
changelog's latest entry is 2026-11-01. The wheeled-Go1 file is the only local
reference into it; the other 73 models are unused by the DHAV trees.

The DHAV description has its own license, `mjlab/assets/dhav1w/LICENSE`,
separate from the repo Apache-2.0: Inter IIT Tech Meet 15.0 participation,
and non-commercial research. `saipipeline1` and both light-matter vendor
snapshots omit that file.

## 7. Consequences

- Treat `dark/xterra_loco/mjlab/assets/dhav1w/` as the description. Its MJCF
  and URDF are the same 22.91382 kg robot, with the wheel mesh on the axle.
- `RMA`, `sim2real-policy` and `thou_shall_move_laterally` still ship the
  20.74621 kg URDF, the scaled wheel inertia, self-collision left on, and the
  wheel mesh drawn 50.8 mm off the cylinder.
- `draco-multi-teacher` will disagree with itself: constants from the current
  generation, geometry from the older one.
- The six `emin_job-` trees cannot be simulated from the files they contain.
- A raw MJCF load self-collides at wheel friction 0.8. Loading through the
  current `get_dhav1w_robot_cfg()` turns self-collision off and sets wheel
  friction to 0.6.
- The `stand` keyframe and `INIT_STATE` are different poses. The level stance
  at 0.44049 m is the constants pose, and it is our design choice for training
  and the latest shipped policies (§4).
- The heightfield PNGs and the 73 unused Menagerie models do not describe
  DHAV. A run on `go1_wheeled.xml` or `wheeled_quad_scene.xml` is a different
  machine: 0.055 m or 0.07 m wheels, Go1 effort limits or a ±30 N·m velocity
  wheel, against DHAV's 0.086 m wheel and 40/80/14 N·m motors.

## 8. Corrections to D02 membership

The inventory lists whole trees. The robot description inside each
`xterra_loco` is `mjlab/assets/dhav1w/`. Sibling `tasks/`, `rl/` and training
scripts are the training stack (D19). The organiser kit is also listed under
D13; its `licenses/`, `docs/` and `submission/*.yaml` belong with D13, D12 and
D08. The `scene_*.xml` files are terrain wrappers (D03) that happen to live
beside the robot.

# D02 plots — robot models

Figures for `D02_robot_models_writeup.md`. Source: `figures_src/d01_d05.py`.

## 1. Two robot generations, 2.168 kg apart

![Mass breakdown](figures/d02_mass_breakdown.png)

Per-group mass for the current `dhav1w` description (22.91382 kg, MJCF and URDF in agreement) and for
the older pre-scale URDF still carried by `RMA`, `sim2real-policy` and `thou_shall_move_laterally`
(20.74621 kg). Every group differs, with the wheels differing most in relative terms. Any result you
compare across trees needs the tree named.

**Measured** from the description files. `draco-multi-teacher` is the dangerous case: it mixes current
constants with older geometry, so it disagrees with itself.

## 2. Joint ranges and effort limits

![Joint ranges](figures/d02_joint_ranges.png)

The current description: 17 links, 16 actuated joints (12 position-controlled leg joints plus
4 velocity-controlled wheels), wheel radius 0.086 m. The wheel row is unlimited in position and is
drawn clipped. The effort limits are locked by the evaluator, which is why the D01 curve — not these
numbers — is what actually binds.

**Measured** from `dark/xterra_loco/mjlab/assets/dhav1w/`.

## 3. Which stance is trained and shipped

![Stances](figures/d02_stances.png)

Three candidate starting poses and their base heights. `INIT_STATE` puts all four wheels level with
eight contacts inside 1.7 µm; the MJCF `stand` keyframe is nose-down with the rear wheels 12 mm high.
The right panel settles the question empirically: 759 of the 760 counted `deploy.yaml` files use
`INIT_STATE`.

**Measured** from the description and from the deploy files. The single `stand` deploy is
`policies/pulsar_s3off_stage1f/deploy.yaml`; pulsar playback also still resets to `stand`.

## 4. One robot, many copies

![Tree generations](figures/d02_tree_generations.png)

The `xterra_loco` copies sorted by how usable they are. Only one tree is current and complete — use
`dark/xterra_loco`. Six copies carry constants only and cannot be simulated at all, and one tree
(`draco-multi-teacher/train/xterra_loco`) mixes generations.

**Counted** from the D02 copy table. Every mesh-complete copy carries the same 17 STLs.

# Isaac-based wheel-legged terrain projects

## What terrains and scenarios are implemented in the primary projects?

### Takeaway

The public code spans several different task families, and the terrain menu is not uniform. The clearest explicit procedural terrain implementation among the reviewed repos is `Wheel-Legged-Gym` (Isaac Gym): flat/platform, slopes, rough slope, stairs, discrete obstacles, stepping stones, gaps, and pits. QUADRRL and robot_lab expose wheeled-quadruped rough/flat locomotion IDs but their top-level docs do not promise a named terrain taxonomy. Wheel-Legged-Lab has extensive jumping, obstacle, recovery, and terrain-reactive tasks for a different two-wheel/two-leg morphology.

### Cited Findings

- **QUADRRL (Isaac Lab / Isaac Sim)**: README describes locomotion on flat and rough terrain. Its wheeled robot rough velocity IDs are `Quadrrl-Velocity-Rough-Unitree-Go2W-v0`, `...Unitree-B2W-v0`, `...Deeprobotics-M20-v0`, and `...ZSIBot-ZSL1W-v0`. It names no specific rough-terrain classes at README level. [README](https://github.com/lbnmahs/quadrrl/blob/main/README.md) · [wheeled task configs](https://github.com/lbnmahs/quadrrl/tree/main/source/quadrrl/quadrrl/tasks/manager_based/locomotion/wheeled)
- **SJTU-MKH/robot_lab (Isaac Lab)**: README lists rough velocity IDs for Unitree Go2W, Unitree B2W, Deeprobotics M20, DDT Tita, Zsibot ZSL1W, and MagicLab Dog-W: `RobotLab-Isaac-Velocity-Rough-{model}-v0`. No individual procedural terrain classes or obstacle tasks are identified by that overview table. [README and environment table](https://github.com/SJTU-MKH/robot_lab)
- **Wheel-Legged-Gym (Isaac Gym Preview 4)**: implements a heightfield-to-trimesh curriculum/randomized terrain generator in [`terrain.py`](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/utils/terrain.py). Its generator includes:
  - flat central platform (`pyramid_sloped_terrain` with slope 0; platform 3 m), positive/negative pyramid slopes (difficulty × 0.5), and rough slopes combined with uniform height noise (±(0.05 + difficulty×0.05) m, 5 mm quantization, 0.2 m downsample scale);
  - pyramid stairs up/down (0.7 m tread width; step height 0.05 + 0.18×difficulty m; 4 m platform);
  - 20 discrete rectangular obstacles, 1–2 m footprint, height 0.05 + 0.1×difficulty m, 3 m platform;
  - stepping stones with size 1.5×(1.05−difficulty) m and 0.05 m gap at zero difficulty or 0.1 m otherwise, 4 m platform;
  - gaps up to 1 m and pits up to 1 m deep as difficulty reaches 1 (the code computes gap size/depth as difficulty×1 m).
  The generator supports selected terrain, randomized terrain, and curriculum modes. The default config has 8 m terrain tiles, a 10×20 grid, 0.1 m horizontal and 0.005 m vertical scale, 25 m border, trimesh, curriculum enabled. The config's terrain proportion array and its terrain function's eight threshold branches should be checked together before reusing proportions; the generator includes more classes than the README's short comment enumerates. [terrain config](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/envs/base/legged_robot_config.py) · [README/task overview](https://github.com/clearlab-sustech/Wheel-Legged-Gym)
- **Wheel-Legged-Lab (Isaac Lab / Isaac Sim)**: robot is a two-leg, two-wheel open-chain platform, not a wheeled quadruped. Task IDs include `Wheel-Legged-Flat-v0`, several `Wheel-Legged-Jump-*` variants, `Wheel-Legged-Recovery-Flat-v0`, and `Wheel-Legged-Terrain-Reactive-v0` / `Wheel-Legged-Terrain-Perceptive-v0`. Terrain-reactive training covers gentle slopes, steps 1.5–4.5 cm, and roughness 0–3.5 cm. Perceptive terrain adds 15 local height-scan inputs (5 forward × 3 lateral). Evaluation scenes include flat, slope, stairs, and mixed regions, difficulty 0–1. Obstacle jump tasks include oracle/perceptive variants with staged obstacle heights up to 8 cm and a raycast perception variant. The README warns the staged jump pipeline returns to flat terrain after the reactive-terrain checkpoint, so later jump training is not evidence of a single policy retaining all terrain skills. [README](https://github.com/zyicome/Wheel-Legged-Lab)

### Inferences

- A repository's `Rough` environment ID is not a reproducible terrain catalog: without config/source details it does not tell a user whether the terrain has slopes, stairs, noise, obstacles, or a curriculum.
- Wheel-Legged-Gym's terrain primitives are good inspiration for selectable scenario presets, but the task policies and geometry are designed around an open-chain two-wheel robot and need adaptation for DHAV-1W.
- Terrain-reactive/perceptive splits are useful design patterns for DHAV-1W: train with privileged height information or terrain curriculum, then explicitly add onboard-observable terrain sensing for deployment.

### Gaps

- QUADRRL's README and task tree support flat/rough claims; this survey does not establish a complete list of its low-level terrain generator primitives or parameter ranges.
- robot_lab's overview lists rough IDs, but does not itself disclose the exact terrain distribution/config parameters. Do not claim the Wheel-Legged-Gym taxonomy applies to it.
- Wheel-Legged-Lab's terrain/jump results concern a distinct morphology, and the paper/repo's complete low-level terrain generator parameters were not independently audited here.
- These lists are what the reviewed public repositories expose, not an exhaustive enumeration of all wheel-legged robotics terrains in research or simulators.

## What can transfer to DHAV-1W in xTerra?

### Takeaway

Treat terrain geometry, task objective, and observation mode as separate selectable axes. Start with a modest library of explicit terrain presets and parameter ranges, then combine them into curricula. For DHAV-1W, begin with terrain classes that preserve wheeled contact and are measurable: flat, ramps, cross-slope, low sinusoidal/rough heightfields, shallow steps, discrete low obstacles, and short gaps. Leave high steps, large gaps, deep pits, and narrow stepping stones as optional stress tests pending wheel size, ground clearance, suspension, and stability limits.

### Cited Findings

- Wheel-Legged-Gym has code-backed generators for slopes, noisy roughness, stairs, discrete obstacles, stepping stones, gaps, and pits, with curriculum difficulty control. [generator](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/utils/terrain.py)
- Wheel-Legged-Lab distinguishes reactive from perceptive terrain locomotion and uses local height scans for the latter. [README](https://github.com/zyicome/Wheel-Legged-Lab)
- QUADRRL and robot_lab establish that rough-terrain velocity tracking is being trained for multiple quadrupedal wheeled-leg robot models, but their top-level environment IDs alone do not specify the individual terrain types. [QUADRRL](https://github.com/lbnmahs/quadrrl) · [robot_lab](https://github.com/SJTU-MKH/robot_lab)

### Inferences

Suggested independent selectors for an xTerra scenario catalog:

1. **Surface**: plane; smooth ramp; cross-slope; sinusoidal undulation; bounded random heightfield; loose/low-friction surface (if physics model supports it).
2. **Discrete geometry**: shallow step-up/down; stair flight; low blocks; curb; shallow trench/gap; scattered stones. Parameterize height/depth, spacing, width, and density rather than making each value a new code path.
3. **Course layout**: isolated patch, straight traversal lane, mixed sequence, or randomized tile/curriculum.
4. **Task**: velocity tracking, point-to-point navigation, stop/turn, recovery, obstacle crossing. Keep task choice independent of terrain selection.
5. **Observation**: proprioception-only vs exteroceptive height map/depth. Only advertise perceptive tasks if the observations are actually wired into policy inputs.

Initially expose conservative parameter ranges based on DHAV-1W geometry, and validate wheel traction, chassis clearance, tip/stability, and reward termination behavior before scaling difficulty. The cited research repos provide implementation examples, not safe DHAV-1W parameter limits.

### Gaps

- DHAV-1W wheel diameter, wheelbase/track, ground clearance, suspension limits, actuator limits, contact/friction model, and xTerra environment API were not assessed in this note; these determine feasible terrain parameters.
- This is a transfer recommendation, not a claim that all listed terrain modes already exist in `/xTerra/environments`.

## Which runnable IDs/tasks are evidenced?

### Takeaway

Named task IDs are repository-specific. The runnable IDs listed below are documented by their own repositories; names such as `Rough` should not be treated as individual terrain variants.

### Cited Findings

- QUADRRL wheeled rough velocity IDs: `Quadrrl-Velocity-Rough-Unitree-Go2W-v0`, `Quadrrl-Velocity-Rough-Unitree-B2W-v0`, `Quadrrl-Velocity-Rough-Deeprobotics-M20-v0`, `Quadrrl-Velocity-Rough-ZSIBot-ZSL1W-v0`. [Repo](https://github.com/lbnmahs/quadrrl)
- robot_lab rough velocity IDs: `RobotLab-Isaac-Velocity-Rough-Unitree-Go2W-v0`, `...Unitree-B2W-v0`, `...Deeprobotics-M20-v0`, `...DDTRobot-Tita-v0`, `...Zsibot-ZSL1W-v0`, `...MagicLab-Dog-W-v0`. [Repo](https://github.com/SJTU-MKH/robot_lab)
- Wheel-Legged-Gym README task names: `wheel_legged`, `wheel_legged_vmc`, `wheel_legged_vmc_flat`. This is an open-chain wheel-legged morphology, and not a set of separate named tasks for every terrain type. [Repo](https://github.com/clearlab-sustech/Wheel-Legged-Gym)
- Wheel-Legged-Lab documented tasks: `Wheel-Legged-Flat-v0`, `Wheel-Legged-Jump-Flat-v0`, `Wheel-Legged-Jump-High-Landing-Flat-v0`, `Wheel-Legged-Jump-Clearance-Flat-v0`, `Wheel-Legged-Jump-Moving-Flat-v0`, `Wheel-Legged-Jump-Moving-Curriculum-Flat-v0`, `Wheel-Legged-Jump-Target-Landing-Flat-v0`, `Wheel-Legged-Jump-Obstacle-Oracle-Flat-v0`, `Wheel-Legged-Jump-Obstacle-Perceptive-Flat-v0`, `Wheel-Legged-Recovery-Flat-v0`, `Wheel-Legged-Terrain-Reactive-v0`, `Wheel-Legged-Terrain-Perceptive-v0`. [Repo](https://github.com/zyicome/Wheel-Legged-Lab)

### Inferences

Use public IDs as provenance and examples, not as xTerra IDs. DHAV-1W should get its own stable environment IDs that identify robot/task and allow terrain parameters or a terrain preset to be selected explicitly.

### Gaps

- Installation/runtime compatibility was not verified; this is a source and documentation survey, not an execution audit.
- IDs and defaults may change upstream; pin upstream revisions before implementing or comparing configurations.

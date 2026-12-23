# Terrain taxonomy for wheel-legged robots

## Taxonomy and benchmark terrain families

### Takeaway

For wheel-legged locomotion, terrain coverage should be built along separate axes: geometry, contact/material properties, and external disturbances. A named “environment” often combines several of these; recording the axes separately makes scenarios reusable and lets training select a subset.

### Cited Findings

- The Isaac Lab terrain generator supports seeded, difficulty-scaled, tiled procedural terrains, allowing repeatable terrain curricula and randomized terrain selection. [Isaac Lab terrain API](https://isaac-sim.github.io/IsaacLab/v2.0.0/source/api/lab/isaaclab.terrains.html)
- Legged Gym’s terrain generator provides reproducible implementations for slopes, rough slopes, stairs up/down, discrete obstacles, stepping stones, gaps, and pits. Its task difficulty scales step height, obstacle height, stone spacing, gap width, and pit depth. [Legged Gym terrain source](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/utils/terrain.py) and [a maintained implementation with the terrain selection code visible](https://github.com/engineai-robotics/engineai_legged_gym/blob/master/legged_gym/utils/terrain.py)
- A wheel-legged RL study trains across smooth and rough slopes, upward and downward stairs, discrete terrain, and random-height flat surfaces, with difficulty varied across terrain tiles. This is direct evidence these geometry families have been used for wheel-legged training, though the paper’s robot morphology and terrain scale may differ from DHAV-1W. [ReMAR wheel-legged RL paper](https://bionicdl.ancorasir.com/wp-content/uploads/2024/08/2024-C-ReMAR2024-BennettWheelLegRL.pdf)
- A blind stair-climbing study evaluates several legged/wheel-legged platforms, including Ascento, with goal-based stair and terrain tasks; it reports real-world 15 cm stair climbing by Ascento. [Blind stair-climbing paper](https://arxiv.org/abs/2402.06143)
- Soft contact can be modeled with spring-damper normal response and Stribeck-Coulomb tangential friction, with stiffness, damping, and friction randomized to represent soft surfaces. This is materially different from adding height noise to a rigid floor. [Soft Contact Model paper](https://iscicra25.github.io/papers/2025-Lee-4_Soft_Contact_Model_for_Robus.pdf)
- A public MuJoCo implementation models granular terrain and sinkage using spatial stiffness fields, including uniform, two-zone, gradient, and patchy fields. It is a reproducible code example, but is not an out-of-the-box Isaac Lab/xTerra scene. [Granular terrain repository](https://github.com/JunfengLin07/granular_terrain)

### Inferences

- **Geometry families:** (1) flat baseline; (2) roughness at multiple spatial scales; (3) ramps and cross-slopes; (4) isolated steps, stair ascent/descent; (5) discrete blocks/curbs; (6) stepping stones and gaps; (7) pits/drop-offs; (8) mixed courses with transitions between these features.
- **Material/contact families:** friction coefficients and spatial friction patches; compliant surfaces via contact stiffness/damping; deformable soil/sand with sinkage and shear. Friction randomization alone is not a sand model because it omits sinkage and surface deformation.
- **Robustness factors that should be tracked separately from terrain:** pushes, payload/mass changes, and command changes. These can be crossed with terrain families, but are not themselves terrain classes.
- Terrain height, slope, step size, gap width, wheel radius, chassis clearance, wheel contact geometry, and sensing range should be parameterized rather than hard-coded as one scenario per ID.

### Gaps

- The cited wheel-legged stair paper is not a DHAV-1W-specific benchmark; morphology-specific safe step/gap limits need to be measured or derived from the DHAV-1W model.
- The soft-contact study and granular repository establish feasible modeling approaches, not validated xTerra/Isaac Lab assets. Contact solver behavior and sim-to-real fidelity need separate validation before using them as training claims.
- The literature does not define a universal “all terrains” list. Scenarios should be scoped to the deployment domain and robot geometry.

## Availability in reproducible simulators

### Takeaway

Rigid heightfield and mesh terrains are the easiest reproducible additions. Compliant and deformable surfaces require contact-model support and should be marked as a separate implementation tier. Published evaluation imagery or a paper result is not equivalent to downloadable scene code.

### Cited Findings

- **Isaac Lab:** documents a procedural terrain generator with seeded generation, difficulty ranges, tiled subterrain configuration, and height-field terrain functions including pyramid stairs and slopes. This is a simulator-side API, not proof that every desired terrain preset is already configured in xTerra. [Isaac Lab terrain API](https://isaac-sim.github.io/IsaacLab/v2.0.0/source/api/lab/isaaclab.terrains.html)
- **Legged Gym family:** source code implements the common slope, roughness, stair, obstacle, stepping-stone, gap, and pit recipes and their parameterization. These are portable recipe references, not directly importable Isaac Lab assets. [Legged Gym terrain source](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/utils/terrain.py)
- **Wheel-legged research:** the ReMAR paper gives a concrete multi-terrain grid and training mix for wheel-legged locomotion, including smooth/rough slopes, stairs up/down, and discrete terrain. It supports the benchmark design but should not be treated as an asset package. [ReMAR paper](https://bionicdl.ancorasir.com/wp-content/uploads/2024/08/2024-C-ReMAR2024-BennettWheelLegRL.pdf)
- **Compliant contact:** the cited soft-contact paper describes an implemented contact model in RaiSim and its randomizable parameters; it is not evidence of a ready-made xTerra terrain. [Soft contact paper](https://iscicra25.github.io/papers/2025-Lee-4_Soft_Contact_Model_for_Robus.pdf)
- **Granular terrain:** the JunfengLin07 repository provides code and examples for heterogeneous sand stiffness and sinkage in MuJoCo. Porting it to another simulator or coupling it to DHAV-1W would be additional engineering. [Repository](https://github.com/JunfengLin07/granular_terrain)
- **Wheel-legged stair transfer:** the stair paper reports simulated and real robot evaluation; the paper supplies experimental evidence, not a reusable simulator environment package. [Paper](https://arxiv.org/abs/2402.06143)

### Inferences

- **Ready or low-effort scene recipes:** flat plane; seeded rough heightfields; positive/negative ramps; stairs up/down; discrete blocks; stepping-stone layouts; gap and pit heightfields; deterministic mixed terrain tiles. Keep terrain seed and full parameters in each run record.
- **Requires explicit material handling:** low/high friction and friction patches. Use per-material or per-geometry surface assignments supported by the simulator; validate wheel rolling/sliding behavior because friction changes can alter traction and turning sharply.
- **Requires contact-model work:** compliant foam/mud and deformable sand/snow. A spring-damper material is a compliant approximation; granular sinkage needs a model with stateful deformation or an equivalent validated approximation.
- **Conceptual/evaluated-only until scene/code is located:** natural grass, gravel, snow, mud, and field imagery in papers. A photograph, video, or reported real-world traversal does not provide a reproducible simulation asset.

### Gaps

- This survey did not verify the current xTerra checkout’s complete environment inventory or whether every terrain function is wired into its current configuration; that should be reconciled before implementation.
- Simulator APIs change. Pin the Isaac Lab version and confirm terrain function names/parameters against the installed version before coding.
- The cited granular repository is a narrow research implementation and may not be actively maintained or suitable for batched GPU training.

## Practical prioritized catalog for DHAV-1W

### Takeaway

Build a selectable scenario library, then train from explicit subsets. Start with reproducible rigid geometries and domain randomization; add contact complexity only after the baseline policy and terrain bounds are stable.

### Cited Findings

- Seeded terrain generation and difficulty curricula are supported by Isaac Lab’s terrain generator. [Isaac Lab terrain API](https://isaac-sim.github.io/IsaacLab/v2.0.0/source/api/lab/isaaclab.terrains.html)
- Established legged terrain recipes already include slopes, roughness, stairs, discrete obstacles, stepping stones, gaps, and pits. [Legged Gym source](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/utils/terrain.py)
- A wheel-legged RL study uses smooth/rough slopes, stairs, and discrete terrain in a tiled multi-terrain setup. [ReMAR wheel-legged paper](https://bionicdl.ancorasir.com/wp-content/uploads/2024/08/2024-C-ReMAR2024-BennettWheelLegRL.pdf)
- Wheel-legged stair climbing has both simulation and real-robot precedent, but transfer is sensitive to contact assumptions and terrain-specific behavior. [Stair-climbing paper](https://arxiv.org/abs/2402.06143)

### Inferences

1. **Tier 1 — core locomotion:** flat floor; bounded random roughness at fine and coarse scales; uphill/downhill ramps; cross-slope; low stair/step up and down; low discrete blocks; terrain transitions. Use a curriculum that increases amplitude/height gradually.
2. **Tier 2 — robustness combinations:** friction variation and spatial patches; randomized payload/mass/inertia; external pushes; mixed-course combinations; stepping stones and narrow gaps; curb/stair descent. Keep geometry and material randomization independently configurable to diagnose failures.
3. **Tier 3 — specialist contact:** compliant foam/rubber-like surface; granular sand with sinkage; deformable mud/snow approximations. Activate only when the simulator contact model is implemented and checked against expected penetration, slip, and energy behavior.
4. **Scenario record fields:** scenario name; geometry family; dimensions/scales; terrain seed; curriculum level; friction/material parameters; payload/disturbance parameters; sensor/observation mode; supported robot morphology; and source/license.
5. **DHAV-1W scaling:** derive maximum step height, gap width, obstacle width, and slope from wheel radius, wheel track, center-of-mass height, torque limits, and stability tests. Start below theoretical limits and use separate ascent/descent ranges; a single symmetric step parameter hides different failure modes.
6. **Selection workflow:** maintain a master catalog of scenarios and expose named training profiles (for example, `flat_baseline`, `rough_and_slopes`, `stairs_and_curbs`, `mixed_robustness`). Training should select profile IDs without editing terrain-generation code.

### Gaps

- No DHAV-1W model dimensions or actuator limits were checked for this survey, so numerical terrain limits are intentionally not prescribed.
- Before adding scenarios, compare this catalog with xTerra’s existing configs; the parent project may already implement some terrain families, including steep drops or low-friction sweeps.
- Do not infer that all listed categories are equally useful. Choose profiles from target deployment requirements and maintain held-out tests for generalization.

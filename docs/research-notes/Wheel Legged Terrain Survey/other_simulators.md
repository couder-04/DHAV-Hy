# Wheel-Legged Terrain Availability Outside Isaac Lab

Scope: public code and repository documentation for wheel-legged locomotion. “Supported” below means a terrain generator/configuration is present in code or a runnable terrain option is documented; a demo clip alone is not treated as terrain coverage. Project task names are quoted as published, and not all are Gym registration IDs.

## Terrain families with direct code or runnable configuration

### Wheel-Legged-Gym (Isaac Gym / legged_gym)

- **Robot:** five-bar, two-leg/two-wheel open-chain wheel-legged robot (the repository's wheel-legged morphology), not a conventional four-legged robot with four powered wheels.
- **Task names:** `wheel_legged`, `wheel_legged_vmc`, and `wheel_legged_vmc_flat`. The README describes general wheel-legged locomotion, VMC control, and a flat-only low-VRAM VMC option; these are repo task/config names, not necessarily Gymnasium IDs.
- **Terrain code/config:** the base terrain config uses a trimesh heightfield, 8 m × 8 m tiles, 10 rows × 20 columns, terrain curriculum, and `terrain_proportions=[0.2, 0.2, 0.2, 0.1, 0.2, 0.1]`. Code-supported families include flat, smooth positive/inverted pyramidal slopes, rough slopes with random heightfields, stairs up/down, discrete obstacles, stepping stones, gaps, and pits. The generator scales difficulty by row: slope up to 0.5; random-heightfield amplitude `0.05 + 0.05*difficulty` m; stair height `0.05 + 0.18*difficulty` m; discrete obstacle height `0.05 + 0.1*difficulty` m; stepping-stone size `1.5*(1.05-difficulty)` m; gap size and pit depth `1*difficulty` m. The config's brief comment names only a subset; the terrain generator contains more subtypes. Verify any desired subtype against the current branch before treating it as a selectable dedicated task.
- **Source:** [repository and README](https://github.com/clearlab-sustech/Wheel-Legged-Gym), [terrain configuration](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/envs/base/legged_robot_config.py), [terrain generator](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/utils/terrain.py).

### wheel_legged_genesis (Albusgive; Genesis)

- **Robot:** two-legged, two-wheeled wheel-legged biped.
- **Runnable terrain choices documented in README:** `agent_train_gym` (rough roads and continuous slopes), `agent_eval_gym` (lighter evaluation version of train terrain), and `circular` (continuous circular slopes). README directs users to custom terrains in `assets/terrain`; the directory also contains a `stairs.py` module, but README does not establish it as a named runnable train/eval mode. Treat that module as a code asset, not a published benchmark/task.
- **Task entrypoints:** `locomotion/wheel_legged_train.py` and `locomotion/wheel_legged_eval.py`; terrain names are configuration choices, not Gym IDs. Changelog says terrain training/custom terrain arrived in v0.0.5. README also links demo videos, but terrain claims above come from its terrain table and asset tree, not the videos.
- **Source:** [repository README](https://github.com/Albusgive/wheel_legged_genesis), [terrain assets](https://github.com/Albusgive/wheel_legged_genesis/tree/main/assets/terrain), [training entrypoint](https://github.com/Albusgive/wheel_legged_genesis/blob/main/locomotion/wheel_legged_train.py).

### wheeled_quadruped_robot (Isaac Lab training; MuJoCo sim-to-sim)

- **Robot morphology:** technically a four-legged frame repurposed as a two-wheel self-balancer: only rear left/right wheels and front thighs actuate; front wheels are fixed. This is a specialized balancing robot, so its terrain choices should not be generalized to four-wheel wheel-legged platforms.
- **Supported terrain:** generated wheel-traversable rough ground combining low-amplitude random roughness (about 1–6 cm) and gentle slopes up to about 11 degrees. The author explicitly excludes stairs and boxes because the two-wheel balancer cannot climb them. The velocity-rough task advances/demotes terrain levels according to command-tracking performance.
- **Task IDs:** `Wheeled-Quadruped-Balance-Rough-v0`, `Wheeled-Quadruped-Velocity-Rough-v0`, plus rough play/eval variants; flat balance/velocity tasks also exist. The README lists all registrations and training commands.
- **Simulator distinction:** trained in Isaac Lab/Isaac Sim; a separate `sim2sim_mujoco/` folder runs exported policies in MuJoCo. MuJoCo is a validation backend here, not evidence that this terrain is generated or trained natively in MuJoCo.
- **Source:** [repository README (terrain, task IDs, morphology, MuJoCo validation)](https://github.com/MickyasTA/wheeled_quadruped_robot), [terrain generator directory](https://github.com/MickyasTA/wheeled_quadruped_robot/tree/main/source/wheeled_quadruped/wheeled_quadruped/terrains), [MuJoCo validation](https://github.com/MickyasTA/wheeled_quadruped_robot/tree/main/sim2sim_mujoco).

## Repositories with locomotion simulation but no established terrain menu

### go2w_rl_gym (Isaac Gym / legged_gym)

- **Robot:** Unitree Go2W, quadruped with a wheel at each leg end.
- **Task interface:** README trains with `python legged_gym/scripts/train.py --task=...` and documents task argument values inherited from the wider framework (`go2`, `g1`, `h1`, `h1_2`); it does not publish distinct terrain-specific Go2W task IDs or a terrain menu. Its README’s Go2W train/play/sim-to-real support and videos establish simulation functionality, not particular terrain families.
- **Terrain conclusion:** it is a legged_gym fork, but the repository documentation reviewed here does not establish which base terrain generator/config is enabled for Go2W. Do not assume every generic legged_gym terrain is wired to its Go2W task without inspecting the checked-out config and registration. No specific terrain list is claimed here.
- **Source:** [repository README and code tree](https://github.com/kjzju/go2w_rl_gym), [Go2W robot assets](https://github.com/kjzju/go2w_rl_gym/tree/master/resources/robots/go2w), [terrain utility tree](https://github.com/kjzju/go2w_rl_gym/tree/master/legged_gym/legged_gym/utils).

### wheel_quadruped_genesis (Genesis)

- **Robot:** Unitree B2W and GO2W quadruped wheel-legged robot models; environment class `WheelLeggedEnv`.
- **Task/config interface:** custom `WheelLeggedEnv` constructed by YAML training config; entrypoints include `locomotion/wheel_legged_train.py` and `locomotion/wheel_legged_eval.py`. No published Gym-style terrain/task IDs were found in its README.
- **Terrain conclusion:** the README describes the simulator, robot assets, training, and evaluation, but does not name terrain families or document a terrain generator. It therefore supports a public locomotion simulation, but this survey cannot substantiate rough, stairs, gaps, etc. from README or demo alone. Inspect `locomotion/` configs and Genesis scene construction before adding terrain claims.
- **Source:** [repository README](https://github.com/EmberLuo/wheel_quadruped_genesis), [training configs](https://github.com/EmberLuo/wheel_quadruped_genesis/tree/main/locomotion/config), [environment/training code](https://github.com/EmberLuo/wheel_quadruped_genesis/tree/main/locomotion).

## What this means for a selectable terrain library

- **Directly reusable families:** flat; smooth slope (including inverted/downhill); rough heightfield; stairs up/down; discrete blocks; stepping stones; gaps; pits; continuous/circular slope; wheel-friendly low roughness plus gentle slopes.
- **Coverage varies by morphology.** The five-bar wheel-legged robot and Go2W/B2W-style wheel quadrupeds can potentially use a broader terrain set than the rear-wheel balancing robot. Stairs/boxes are explicitly inappropriate to that balancer. A single global “all terrains” curriculum would obscure such mechanical constraints.
- **A practical manifest should separate terrain geometry from compatibility and task.** Record each terrain as a generator/config family with parameters and supported robot morphologies; then let the user select terrain families per robot/task. Repo task names frequently identify control objectives (`velocity`, `VMC`, `balance`) rather than one terrain apiece.

## Evidence and limitations

- Terrain types and numeric parameters above are taken from repository config/generator code or the repository's explicit terrain table. Demo videos are not used as sole evidence for generator support.
- `go2w_rl_gym` and `wheel_quadruped_genesis` remain unresolved for exact terrain wiring. Their public README evidence is insufficient; their full source configurations should be inspected before asserting support.
- `wheel_legged_genesis`'s stairs asset filename is not enough to say `stairs` is a standard training option; the documented terrain names are the three listed above.
- Terrain implementations are branch-sensitive. The survey cites current public repository paths, and exact values/IDs should be confirmed against the pinned commit used for integration.

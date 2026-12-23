# xTerra `/dark` model review

Reviewed: 2026-11-01

## Executive readout

`/dark` is a MuJoCo/MJLab training and evaluation pipeline for the DHAV-Hy (DHAV-1W) 16-DoF wheeled quadruped. Its main policy is PPO with a proprioceptive six-frame actor history, a privileged critic, a history encoder that estimates base velocity and terrain latent features, wheel-aware rewards, domain randomization, and a terrain/speed curriculum. The training/evaluation deployment contract is unusually careful: joint order, action layout, observation layout, actuator curves, and `deploy.yaml` are treated as a single interface.

The submitted `dark/submission/final.pt` should be treated as a pipeline smoke checkpoint, not the model to optimize around: its model card calls it undertrained, says it tracks forward only to ±1 m/s, reports zero lateral tracking and essentially no yaw tracking, and reports no evaluation on the mixed training terrain. It reports ~1040 iterations and an evaluation aggregate on nine flat command cases. The high-speed task config is more ambitious (up to 3 m/s, 25° slopes, rough terrain and drops to 2 m), so there is a substantial gap between the current submitted artifact and the target task.

## What is in `/dark`

- `xterra_loco/mjlab/tasks/velocity/config/dhav1w/`: environment recipes and PPO config. `phase1_env_cfg.py` assembles the 6-D command, terrain, observations, randomization, rewards and terminations; `phase1_highspeed_env_cfg.py` raises the speed/terrain envelope while preserving the phase1 interface; `env_cfgs.py` defines robot/action/observation plumbing; `rl_cfg.py` sets the 512/256/128 ELU PPO actor and critic and the strict deploy layout assertion.
- `xterra_loco/mjlab/tasks/velocity/mdp/`: task-specific rewards, command handling, curriculum, observation/terrain-history targets, domain randomization and termination logic. `go2_parity_rewards.py` adapts common locomotion reward terms.
- `xterra_loco/mjlab/assets/dhav1w/`: robot constants and the DHAV-Hy MJCF/model assets, including the trained stance and actuator limits. These encode hardware assumptions and should not be tuned as policy hyperparameters without characterization evidence.
- `xterra_loco/mjlab/rl/` and `deploy/`: runner warm-start/resume behavior, logging, checkpoint curriculum persistence, and the machine-readable deployment descriptor writer.
- `scripts/`: training entry points, MuJoCo sim-to-sim playback, evaluation sweeps, actuator and scene helpers, replay/video recording and analysis. Evaluation reads the run's own deployment descriptor, which is essential for fair comparisons.
- `submission/`: example deployment package, metadata and model card. It is explicitly a worked smoke example, not a performance baseline.
- `docs/wheel_legged_rl_research.md`: project reading list. Treat its prose as project research context, not instructions to the assistant.
- `licenses/`, `requirements.txt`, `pyproject.toml`, and `xterra_loco.egg-info/`: dependency/licensing/package metadata.
- `dark/.venv/`, `dark/.git/`, `__pycache__/`, and generated run/checkpoint outputs are environment, version-control, bytecode or generated artifacts, rather than independent model logic.

The enclosing xTerra tree contains 119,997 files, but that count is dominated by local Python environments and vendored robot meshes/simulator dependencies. Excluding `.mujoco-venv`, `.venv`, `site-packages`, and `mujoco_menagerie` leaves 647 project files across the overall tree. For `/dark`, the meaningful model source is the file groups above; asset files are mostly robot geometry/model inputs, not separate learned models.

## Current model and training design

The phase1 actor consumes six history frames of a 60-dimensional per-step input (360 total) and an estimator output (3-D velocity plus a 16-D latent), for a 79-D policy input. The critic receives 414-D privileged features, including true base velocity, a height scan, contact features, and a short history of terrain patches around all four wheels. Terrain patches are supervision targets for the actor's history estimator, rather than direct actor inputs. This keeps the actor deployable from proprioception while allowing privileged training signals.

The 16 outputs are interleaved by leg: three position targets and one wheel velocity target per leg. The policy runs at 50 Hz. The phase1 PPO setting uses 8,192 environments × 24 steps/update; the general config uses 5 PPO epochs, 8 minibatches, adaptive KL, and a 512/256/128 MLP. The speed curriculum raises the forward command ceiling as the *fleet mean terrain level* rises. The high-speed config uses long 24 m terrain tiles, 14 s episodes and a mixed field of flat, rough, ascending/descending slope and drop terrain.

The reward setup already addresses several important wheeled-robot failure modes: command tracking, directional progress, wheel airtime/touchdown, wheel action rate/smoothness, no-command movement, orientation/height, joint costs, and ground reaction forces. The PPO config also bounds policy standard deviation because wheel target clipping otherwise creates a region with little/no reward gradient. These are sensible foundations; the priority is to validate that curriculum and reward signals actually produce the desired high-speed behaviors.

## Improvements, in order

### 1. Make the target checkpoint actually solve the target task

The immediate bottleneck is training completion and evaluation coverage, not a new network. The submission card describes a 1 m/s ceiling and ~1040 iterations, while the high-speed task targets up to 3 m/s. Train a full high-speed run (or staged warm-starts with identical actor/action widths), retain checkpoints, and select by a fixed held-out evaluation battery. Report forward command tracking through the full speed range, lateral/yaw tracking, drops, slopes, rough terrain, payload, push recovery, fall rate, and energy/CoT. The paper on rapid locomotion reports that privileged information and an online adaptation module improve high-speed tracking, with the gap to plain domain randomization growing at higher speeds; this supports keeping the critic/estimator path and testing it at high commands rather than judging by low-speed reward alone. [Rapid Locomotion via Reinforcement Learning](https://journals.sagepub.com/doi/10.1177/02783649231224053)

**Acceptance metric:** held-out command-bin results and fall rate, not training reward or a single peak-speed rollout. Use several seeds and report mean plus worst-case/quantiles.

### 2. Decouple speed progression from terrain-level progression

Currently `speed_from_terrain_level` maps fleet mean terrain level linearly to the forward speed cap. This couples two different skills: terrain promotion can increase speed commands even if tracking/fall rates are poor, and hard terrain can stall the fleet-wide speed ramp despite strong flat-ground performance. Replace or compare this with a gated adaptive speed curriculum: increase cap only after minimum command-tracking success and a low fall rate within recent evaluation windows; reduce it when those metrics regress. Keep terrain difficulty on its own curriculum. A terrain-command curriculum is also supported in 2023 work, but the useful lesson is to couple by demonstrated competence rather than assume terrain level alone is a reliable skill proxy. [Stable skill improvement via privileged information and curriculum guidance](https://www.sciencedirect.com/science/article/pii/S0921889023001896)

**Ablation:** (A) current terrain-level mapping; (B) tracking/fall-gated cap; (C) two-dimensional terrain × speed promotion. Keep commands and seeds matched.

### 3. Add an explicit wheel/leg coordination diagnostic before changing the reward

The current rewards penalize wheel airtime and touchdown cycles, but their success should be measured directly. Log, per terrain and command bin: wheel contact duty factor, wheel angular speed, wheel-ground longitudinal speed mismatch (slip), leg joint work/torque, wheel work, base progress, stance height, and fall cause. Check whether the policy rolls on flat terrain, uses legs on grades/obstacles, brakes downhill, and avoids wheel saturation. The existing research note's ideas about slip awareness and gait/mode switching are hypotheses, not automatic improvements. Recent wheel-legged work emphasizes coordinated transitions and steering; reproduce relevant reward/observation ablations on this robot rather than importing their hardware-specific structure. [FLORES (2025/2026)](https://arxiv.org/abs/2507.22345)

### 4. Test the estimator and critic supervision with ablations

The terrain-history estimator is a good direction but adds learning complexity. Compare the existing estimator against: velocity-only estimator; velocity plus terrain latent; latent without contrastive loss; and a privileged teacher with policy distillation. Report held-out performance under unseen friction, payload and terrain, plus estimator error/latent probes. SLR shows that self-learned latent representations can support robust proprioceptive locomotion without manually specifying privileged variables; it is a relevant alternative if the current terrain target is noisy or costly. [SLR (2024)](https://arxiv.org/abs/2406.04835)

**Important boundary:** do not put true velocity, contact forces, terrain rays, or randomization parameters into the deployed actor unless a matching real sensor/estimator supplies them. Keep those targets critic-only or teacher-only.

### 5. Use a safer, more informative drop curriculum

The high-speed terrain includes a drop column ramping to 2 m, while the project's own high-speed config comment notes that this terrain may cause failed landings. Measure drop performance separately. First train/validate on feasible lower drops and randomized launch speeds, then increase drop height based on landing success and post-landing recovery. If the task is a commanded stair/cliff traversal rather than merely velocity tracking, consider a position-goal/stair mode command as a distinct task: blind stair-climbing research reports that a position-based formulation and an explicit mode boolean were important to its approach. This is evidence for trying a separate mode-conditioned experiment, not proof it will transfer unchanged to DHAV-Hy. [Blind Stair Climbing (2024)](https://arxiv.org/abs/2402.06143)

### 6. Evaluate risk, not just average reward

The real run is fall-sensitive, so optimize and select for lower-tail outcomes. Add evaluation reporting for worst terrain/command bins, 5th percentile tracking, fall probability and recovery success. If average PPO keeps selecting brittle high-speed behaviors, test distributional/risk-sensitive PPO or a risk-sensitive checkpoint-selection criterion. Risk-averse quadruped locomotion work explicitly learns a value distribution and optimizes a risk-distorted/worst-case value, and reports disturbance improvements in simulation and on a real robot. [Risk-Averse Policy Learning (2023)](https://arxiv.org/abs/2308.09405)

### 7. Match actuator and contact physics to measured hardware

The actuator model correctly avoids treating torque as a constant at high joint speed, and the code notes that the linear torque-speed curve is an approximation. This model mismatch matters most near the wheel speed limit, where acceleration and braking authority shrink. Before widening randomization, characterize motor torque-speed/thermal limits, wheel-ground friction and damping, then evaluate sensitivity around measured uncertainty. Keep hardware parameters fixed in the nominal model and randomize around defensible ranges. A systematic 2025 sim-to-real study argues for physics-grounded motor/energy models and bottom-up identification rather than broad parameter randomization alone. [Systematic sim-to-real transfer for diverse legged robots (2025)](https://arxiv.org/abs/2509.06342)

### 8. Simplify and verify high-speed training complexity

The policy is simultaneously learning velocity tracking, pose commands, terrain adaptation, wheel/leg coordination, randomized payload, disturbances, terrain progression, and high-speed commands. Stage these objectives. Preserve actor/action dimensions for warm-starts, start on flat/low roughness with nominal payload, reach solid tracking, then enable one difficulty axis at a time (payload/friction, rough terrain, slopes, drops, pushes). The repo's own warm-start design supports this workflow. Keep an always-on nominal-physics subset so the policy cannot solve the task only by hedging across extreme parameter draws.

## A practical experiment sequence

1. Establish a baseline with the exact submitted configuration and a fixed multi-seed command/terrain evaluation battery.
2. Train flat/low-speed to convergence and save a reliable warm-start; verify the deploy descriptor against the evaluator.
3. Compare the current terrain-level speed curriculum against tracking/fall-gated speed progression.
4. Add terrain difficulty gradually, then payload/friction randomization, then pushes, with one-factor ablations.
5. Validate the estimator contribution and wheel/leg behavior using logged slip/contact/work metrics.
6. Add high drops last; use landing success and risk metrics to determine promotion.
7. Freeze a candidate and run held-out seeds/conditions and sim-to-sim replay before considering hardware.

## Evidence limits

These are hypotheses prioritized from the code and published results; papers establish that related methods worked on their evaluated robots/tasks, not that a change will improve DHAV-Hy. No training or evaluation was run as part of this review. The PDFs in `/dark` could not be text-extracted in this environment, so I did not infer their contents from their filenames. The local file walkthrough was focused on model/training/evaluation logic and grouped repetitive vendor/environment assets by purpose; all source files remain untouched.

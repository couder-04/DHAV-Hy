You are reviewing one team member's locomotion policy repository, read-only, from scratch. The current directory is
the repository (organiser robot model files, meshes and the organiser evaluator were removed on purpose; do not ask
for them). Read the code yourself. Do not modify anything. Do not use the network.

REPOSITORY: s2r_beta8    OWNER: Sai (saitejo)    NOTE: branch beta8 of sim2real-or-real2sim, in development: RMA driving net + stair net + CPG dash + command shaping + estimator; see IMPLEMENTATION_PLAN.md and beta8/NOTES.md

## Context
- Robot: DHAV-1W style wheeled-legged quadruped, ~22.9 kg, 16 joints (12 leg joints position-controlled with fixed PD
  gains, 4 wheels velocity-controlled). Policy runs at 50 Hz, blind (proprioception only: gyro, projected gravity,
  joint positions and velocities, last action, the stick command; 60 numbers per frame, maybe with history). One
  TorchScript final.pt, must run on a Raspberry Pi class CPU.
- Final evaluation: 25 % hidden simulation safety/score test, 60 % real-robot 100 m dash from standing on a football
  field (driver with a radio transmitter, 2 attempts, cut-off at 70 deg pitch/roll, a fall = no re-run), 10 % report,
  5 % novelty talk. Measured: top forward speed first, low cost of transport, lateral and yaw tracking, no falls, no
  self-collision (leg hits), recover from a 250 N lateral push for 0.1 s, yaw at high speed, payload >= 10 kg with CoM
  shifted +-7 cm in x/y and +14 cm in z, unknown friction.
- Rules: any algorithm/architecture; privileged info only in training; DR allowed. NOT allowed: switching policies
  during a run (a single policy is expected), assuming fixed friction, detecting or reverse-engineering the hidden
  evaluation, changing robot model / controller gains / the 16-output 50 Hz interface. final.pt must be reproducible
  from the repo (training scripts, env, rewards, curriculum, DR, configs, seeds, logs); every paper/codebase/licence
  declared.
- Our team is designing a new pipeline: S1 sense (history) -> S2 world guesser (mu, sigma of hidden values) -> S3 safe
  limits (caps on the command) -> S4 the learned policy -> S5 guard. This review feeds S4: what to reuse, what to avoid.

## Write the review in plain, short sentences, in Markdown, with these sections (do not skip any; write "not found
in the repo" when something is missing). Cite file:line for every claim. Separate FACT (seen in code/logs) from
CLAIM (only in README/docs) from GUESS.

1. Summary (5-8 lines): what the policy does, the deployed file, the headline claims and whether the repo backs them.
2. Map of the repo: which files build the deployed final.pt (export path), which train it, which evaluate it,
   which are dead/old. List every checkpoint and which one is deployed.
3. Deployed inference graph, step by step: inputs (exact order, scaling, history length, normalisation), every
   network (type, layers, sizes, parameter count if you can compute it), every hand-written part, every switch or
   mode change (what triggers it, thresholds, hysteresis), command shaping, output processing (clips, scales,
   default pose offsets, wheel handling). Note any state kept between calls and how reset is detected.
4. Training: algorithm (PPO / AuxPPO / RMA / HIM / teacher-student / distillation / other) and every hyperparameter;
   actor and critic inputs (privileged?), sizes; stages and warm starts; simulator and its settings (timestep,
   decimation, actuator model, wheel torque-speed curve, delays).
5. Rewards: a table of EVERY reward/penalty term with its exact formula, weight, and any gating/scheduling. Then:
   which terms fight each other (e.g. speed vs smoothness vs posture vs energy), terms that can be gamed, terms whose
   scale dwarfs others (estimate typical magnitude per step), terminations and their effect.
6. Domain randomisation and curriculum: every parameter with its range (friction, mass, CoM, payload, motor
   strength, latency, noise, pushes, terrain types and sizes, command ranges); what is NOT randomised but should be
   for the rules above (payload with CoM shift, 250 N push, soft ground like grass/mud/sand, unknown friction).
7. Evaluation evidence: what tests exist, sample sizes, seeds, the numbers in logs vs README claims; is any claim
   unsupported; are tests at the organiser actuator settings.
8. Rule check: single policy vs internal switching (describe exactly); gains / model / interface unchanged; anything
   that could look like detecting the evaluation; reproducibility (could final.pt be rebuilt from this repo? what is
   missing: seeds, configs, logs, teacher checkpoints); external code/papers and licences.
9. Bugs and risks, line by line in the files that build or train the deployed policy: real bugs (wrong index, wrong
   order, unit errors, sign errors, train/deploy mismatch in observation order or scaling, clipping that hides
   failures, wrong frame), numerical risks, latency on a Pi. Give file:line and a concrete failing scenario each.
10. Sim-to-real: what measures exist (noise, delay, actuator model, friction), what is missing for a real 100 m dash
    from standing on grass.
11. What S4 can reuse (ideas, code, reward terms, DR settings, networks) and what S4 must avoid, with reasons.
12. Coverage statement: list the files you read fully line by line, the files you skimmed, and files you did not open.

Be exact. Do not invent numbers. If a number needs running code, say so and do not guess it.

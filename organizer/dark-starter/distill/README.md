# distill

How `submission/final.pt` was trained, end to end. Everything runs in the evaluator's own CPU MuJoCo physics.

Requirements: this repository (`SIM_REPO`) and the test-suite repository that provides the `envsuite` package
(`SUITE_REPO`), plus torch and mujoco as in `requirements.txt`.

## The three steps

1. **Sprint network.** Start from the conv + GRU policy, then tune its last actor layer and the biases before it
   with evolution strategies, scored in `scripts/eval_policy_dhav1w.py`:

   ```bash
   python sprint_router/es_speed.py --pol <base final.pt> --dep <base deploy.yaml> --out runs/es \
       --workers 47 --sigma 0.03 --lr 0.02 --pairs 23 --hours 11.5      # keep generation 375
   ```

2. **Teacher.** Put the tuned sprint network and the low-speed Aux-PPO policy (`aux_ppo/`, iteration 1700) behind
   one command-selected module:

   ```bash
   python sprint_router/router.py runs/es/best_final.pt <low-speed final.pt> teacher/final.pt
   cp submission/deploy.yaml teacher/deploy.yaml
   ```

3. **Student.** DAgger into a single conv + GRU network. Student and teacher take turns driving in short bursts; the
   teacher labels every step; streams of 1,200 steps are trained with truncated back-propagation through time; the
   loss is the action error plus a torque barrier shaped like the 80 % / 0.1 s rule.

   ```bash
   export SIM_REPO=$PWD SUITE_REPO=<test-suite repository> PYTHONPATH=distill
   export RAND_FRICTION=1 TORQUE_MODE=run SMOOTH_W=1.5 BRAKE_W=2 SWEEP_W=4 CORE_REPS=1
   python -c "import torch; torch.save({'model': dict(torch.jit.load('runs/es/best_final.pt').state_dict())}, 'init.pt')"
   python -m fast_aux.train_dagger --teacher teacher/final.pt --student runs/es/best_final.pt --resume init.pt \
       --start-round 1 --rounds 3 --integ-dim 0 --evalbox --evalbox-weight 2.0 --torque-w 1.0 \
       --workers 30 --batch-size 0 --budget-min 260 --work-dir runs/dagger --out-dir runs/best
   ```

   Then a second stage from the round-2 student with the final teacher, three more rounds; the submission is round 1
   of that stage (`runs/candidates/r1/final.pt`).

Hardware used: 32 CPU workers for data collection and one 20 GB GPU slice for training; each round is about 2 min
of collection and 25 to 80 min of training.

## Files

| file | what it does |
|---|---|
| `fast_aux/collector.py` | rollouts in the evaluator's physics with student/teacher bursts; the evaluator's command battery, suite scenarios, dashes, turns, reversing, obstacles |
| `fast_aux/train_dagger.py` | the DAgger loop: collect, train, export, per round |
| `fast_aux/stateful_tbptt.py` | sequence training with the GRU state carried across chunks |
| `fast_aux/model.py` | the network (`StudentPolicy`, exported as `DeployPolicy`) |
| `fast_aux/export_student.py` | TorchScript export |
| `fast_aux/paths.py` | where the simulator and test-suite repositories are (`SIM_REPO`, `SUITE_REPO`) |

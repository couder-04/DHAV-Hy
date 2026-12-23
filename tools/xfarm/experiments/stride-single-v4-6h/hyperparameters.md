# Hyperparameters

- PPO: 24 steps per rollout, 5 epochs, 4 minibatches, gamma 0.99, lambda 0.95, adaptive KL (target 0.015), grad clip 1.0.
- Learning rate 1e-5 (range 5e-6 to 2e-5), estimator 3e-5, phase head 1e-4.
- Bots 32,768 (4x the bundle's 8,192, to fill an A100 80 GB); falls back to 24,576 if that fails before the smoke test.
- PyTorch VRAM cap 0.90 (the bundle used 0.22 for a 20 GB slice). Teacher labels per rollout 131,072 (32,768 scaled by bots).
- Iterations: set from the measured smoke speed so all three stages (1/7, 4/7, 2/7) fit in 3.5 h of smoke + training.
  The card's `iterations: 464` only sets the scheduler's 6 h limit (3 x est_hours + 15 min).
- Checkpoint every 50 iterations; closed-loop phase ramp over min(250, half a stage).
- Domain randomisation: friction 0.45 to 1.0, lateral pushes up to 1.0, curbs 10% in stages 1 and 2, stairs at low commands.
- Sprint episodes: 60% with a lane-keeping driver, 20% then 40% with stops, downshifts and turns; wheel braking bound 0.2.
- Code: `bundle/` (stride_single_final_v4), launched by `xfarm_entry.py`.

# Losses and weights (sprint/ppo.py)

| loss | weight |
|---|---|
| PPO clipped surrogate (clip 0.2) | 1.0 |
| value MSE | 1.0 |
| entropy | -0.005 |
| mirror symmetry (left/right, phase flipped) | 2.0 |
| parent anchor (command < 2.6 m/s, settled, slow) | 2.0 |
| distillation of the low-speed network `g3_low.pt` (command < 4.02 m/s, actual <= 4.5 m/s) | 1.0 / 0.7 / 0.5 by stage, fading to 40% over each stage |
| distillation of the frozen base network (settled straight sprints) | 1.0 / 0.7 / 0.5 by stage, fading to 40% |
| estimator (separate optimizer): vel 1.0, slip 0.5, contact 0.5, env 0.5, terrain 0.5, phase 2.0, plus their mirrored copies | 0.5 x sum |

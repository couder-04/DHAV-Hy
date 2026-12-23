# DHAV-Hy round 6 s-f12: losses and rewards

## Rewards

Round 4 reward terms that produced r8, plus the DARK_* overrides in plan.json. Family X: wheel torque reserve ((u-0.70)/0.30)^2 per wheel with u = |tau| / (14 (1 - w/45)) (xfarm's 80 % gate), wheel target cap, leg reserve 0.3, relative tracking 2.0, lane 0.1, farm-course terrains. Family S: round 4 terms only, 6 m/s command, CPG frequency scale. See docs/round6_plan.md.

## Losses

PPO (rsl_rl): clipped surrogate 0.2, value loss 1.0, entropy 0.01, adaptive LR (desired KL 0.01). No extra losses.

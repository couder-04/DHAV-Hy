# Wheel-legged quadruped RL — reading list

A starting bibliography for training wheel-legged (hybrid wheel + leg)
quadrupeds with model-free RL. These are pointers, not instructions — what you
do with them is the interesting part of the problem.

Prefer recent work. The field moved substantially after 2023, and several of
the older entries below are here for context rather than as something to
reimplement. Where two papers address the same problem, read the newer one
first.

## Papers

| Reference | Robot / contribution | Why it's relevant |
|---|---|---|
| Bjelonic et al., **"Whole-Body MPC and Online Gait Sequence Generation for Wheeled-Legged Robots"** (IROS 2021), [arXiv:2010.06322](https://arxiv.org/abs/2010.06322) | ANYmal-on-wheels, MPC. | Canonical reference for the *leg position + wheel angular-velocity* action split, which is the interface this robot uses. Aperiodic gait emerges purely from a "kinematic leg utility" reward. |
| Chamorro et al., **"Reinforcement Learning for Blind Stair Climbing with Legged and Wheeled-Legged Robots"** (ICRA 2024), [arXiv:2402.06143](https://arxiv.org/html/2402.06143v1) | Blind locomotion, position-goal task. | Blind, like this problem. Introduces a stall penalty for the case where a velocity is commanded but the robot is not moving, and a game-style terrain curriculum keyed on progress toward a moving goal. |
| Liu et al., **"FLORES: Learning Reconfigurable Wheel-Legged Locomotion"** (2025), [arXiv:2507.22345](https://arxiv.org/html/2507.22345v1) | Wheel-legged quadruped. | Useful for its observation-history treatment, its hip-anchor posture terms, and for reporting a concrete training budget and a MuJoCo validation step before hardware deployment. |
| Wang et al., **"Learning to Recover: Dynamic Reward Shaping with Wheel-Leg Coordination for Fallen Robots"** (2025), [arXiv:2506.05516](https://arxiv.org/html/2506.05516v2) | Unitree Go2-W and KYON. | Documents an anti-oscillation recipe for wheel actions — reducing the wheel action scale and scoping action-rate penalties away from the wheels — plus a much heavier wheel-velocity penalty than most baselines. |

## Repositories

| Repo | What's in it |
|---|---|
| [clearlab-sustech/Wheel-Legged-Gym](https://github.com/clearlab-sustech/Wheel-Legged-Gym) | Bipedal wheel-legged with Virtual Model Control to fold parallel kinematics. Mainly useful for the observation-split convention. |
| [DDTRobot/Col_DIABLO_Issac_RL](https://github.com/DDTRobot/Col_DIABLO_Issac_RL) | Bipedal-wheel with sparse-MoE PPO, framed as resolving gradient conflict between the rolling and stepping subtasks. Relevant if your policy shows that conflict. |
| [unitreerobotics/unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) | Includes B2-W; a stylistic reference for a wheeled quadruped RL pipeline. |
| [leggedrobotics/legged_gym](https://github.com/leggedrobotics/legged_gym) | The reward decomposition most of this literature is written against — `joint_deviation_hip`, `feet_air_time`, hip scale reduction, and so on. Useful as a vocabulary. |

## References

* arXiv:2010.06322 — <https://arxiv.org/abs/2010.06322>
* arXiv:2402.06143 — <https://arxiv.org/html/2402.06143v1>
* arXiv:2507.22345 — <https://arxiv.org/html/2507.22345v1>
* Wheel-Legged-Gym — <https://github.com/clearlab-sustech/Wheel-Legged-Gym>
* DIABLO RL — <https://github.com/DDTRobot/Col_DIABLO_Issac_RL>
* unitree_rl_lab — <https://github.com/unitreerobotics/unitree_rl_lab>
* legged_gym — <https://github.com/leggedrobotics/legged_gym>
* IsaacLab #2620 — <https://github.com/isaac-sim/IsaacLab/discussions/2620>
* IsaacLab #969 — <https://github.com/isaac-sim/IsaacLab/issues/969>
* legged-loco DeepWiki — <https://deepwiki.com/yang-zj1026/legged-loco/4.1-go1-and-go2-robots>


If you think you will implement any of this and call it a day, you would be doing the same
as everyone else.
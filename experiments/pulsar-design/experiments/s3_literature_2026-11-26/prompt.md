Do not use any tools or run any commands unless you are Codex with web search enabled. Everything you need is in this message. Answer directly.

# Task: literature search for "Stage 3: safe limits" of a blind, fast wheeled-legged robot

## The robot and the problem
- A 16-joint wheeled quadruped (4 legs x hip, thigh, knee, driven wheel), about 23 kg, wheel radius 0.086 m.
- Blind: the policy sees only proprioception at 50 Hz (gyro, gravity direction, joint angles and speeds, last action,
  the velocity command). No camera, no lidar, no foot-force sensors.
- Goal: as fast as possible (6-9 m/s) on unknown ground (grip 0.04-1.6, slopes, steps, sand/mud/grass, payload to
  20 kg, pushes, actuator delay 0-60 ms), with a hard rule: ONE fall or ONE self-collision in any test = fail.
- The pipeline inside the policy: S1 sense (history) -> S2 estimator (for each hidden quantity, a mean mu and a
  spread sigma, e.g. grip, slope, payload, motor strength, delay, fall-risk within 0.5 / 1 s) -> S3 safe limits ->
  S4 locomotion policy (RL, PPO) -> S5 output guard.
- S3's job: take the joystick command c and S2's belief, and return the command u the robot really follows,
  u = min(c, v_safe(belief)), plus possibly limits on acceleration/braking, turn rate, sideways speed, torque margin.
- Three candidate forms: (F-a) hand formulas fed by the belief (e.g. use mu - k sigma); (F-b) a learned fall-risk
  score with u = max{v <= c : p_fall(history, v) <= eps}; (F-c) limits only shape training commands, the RL policy
  learns to respect them itself.
- It must run in under ~2 ms on a Raspberry Pi 4 CPU, inside one TorchScript file.

## What I need
1. **The names of the ideas.** A list of the technical terms used in the literature for this kind of module
   (for example: reference governor, command governor, safety filter, control barrier function, viability kernel,
   reachability, shielding, safety critic, recovery policy, chance constraint, risk-aware planning, conformal
   prediction, ...). For each term: one line on what it means and how it would apply to S3. Rank by how well it
   fits S3. A teammate used one specific term for this idea and the user forgot it, so be complete.
2. **Papers**, 15 to 25, grouped by the terms above. Prefer legged / wheeled-legged / mobile robots and
   learned locomotion; include the foundational paper for each term. For each paper give: title, authors, year,
   venue, arXiv ID or DOI, the key idea in 2 lines, the key equation, and how it maps to our S3 (which form F-a,
   F-b or F-c, and what we would copy). Say clearly if you are not sure a paper exists or of its details.
3. **Uncertainty-aware limits:** papers that set speed or action limits from an estimator's uncertainty
   (mean and variance of friction, terrain), e.g. friction-aware speed limits, risk-aware MPC, chance-constrained
   control, calibrated uncertainty for safety.
4. **Learned failure / fall prediction used as a safety layer** (safety critics, fall predictors, recovery RL,
   safe exploration in locomotion).
5. **How to prove safety with zero failures** in finite tests (statistical verification, rare-event estimation,
   rule of three, scenario approach).
6. A short closing table: term -> best 1-2 papers -> fits F-a / F-b / F-c -> cost at run time.

Write in plain English, short sentences. No marketing words.

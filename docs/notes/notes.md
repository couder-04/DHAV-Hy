## Methods / papers
- Parallel PPO, multi-terrain training
- Gradual target-speed increase
- Student–teacher RL (critic fully trained)
- 2024: COT; high-level walk/roll choice
- 2026 max ~13.2 m/s; actuator model + voltage coupling
- PPO + actor–critic
- MPC/WBC as teachers
- Domain randomization + velocity curriculum

## Proposals
1. Adaptive walk / step / roll switching
2. Speed limiting
3. Slip awareness
4. Adaptive velocity curriculum (up if good, down if struggling)
5. Sys ID (friction, mass, motors) → adapt policy
6. Payload Waltz: move 0–12 kg on trunk; IMU + joints only → learn CoM shifts
7. MPC for CoM balance; WBC → joint commands

## Reward pitfalls (avoid)
- Speed-only → diving
- Huge alive bonus → standing still
- COT-only → doing nothing
- Sparse 100 m alone → no learning signal

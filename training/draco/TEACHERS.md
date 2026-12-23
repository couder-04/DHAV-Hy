# DRACO-X: Distillation Teacher Profiles

DRACO-X Combine uses four domain-expert teacher policies during training. Each teacher specializes in a particular operational domain.

---

## 1. Teacher 1: Sprint-Dash Specialist
- **Focus Area**: Maximum flat acceleration and high-speed directional steering.
- **Top Speed**: 3.8 m/s on flat asphalt.
- **Role in Distillation**: Teaches the student how to coordinate high-speed wheel drive with active leg suspension to minimize chassis pitch at top speed.

---

## 2. Teacher 2: Curb-Impact Specialist
- **Focus Area**: Discrete obstacles, step climbs, and curb traversal.
- **Capability**: Handles 10 cm vertical steps without chassis grounding.
- **Role in Distillation**: Teaches the student to lift front limbs ahead of an obstacle impact and use leg flexion to absorb ground reactions.

---

## 3. Teacher 3: Ice-Traction Specialist
- **Focus Area**: Low-friction surfaces and slip recovery.
- **Capability**: Traverses surfaces with friction coefficients down to $\mu = 0.10$.
- **Role in Distillation**: Teaches the student to modulate wheel wheelspin, bank into turns, and distribute normal forces evenly across all four contact patches.

---

## 4. Teacher 4: Rough-Terrain Specialist
- **Focus Area**: Continuous irregular terrain, rocky ground, and shifting payloads.
- **Capability**: Handles +10 kg asymmetric payload shifts across continuous 10 cm bumps.
- **Role in Distillation**: Teaches the student continuous compliance and reactive posture rebalancing when external loads shift.

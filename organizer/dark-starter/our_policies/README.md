# Our policies and experiments

This part is an index to the policies, checkpoints, training code, and evaluation work created by our team. The source folders stay in their current locations because scripts rely on those paths and on the shared starter kit at the repository root.

## Policy families

- [`../hybrid_gait/`](../hybrid_gait/README.md) — multi-policy gait system, tactics, experiments, and results.
- [`../sf28_full/`](../sf28_full/README.md) — full submitted policy, training, composition, simulation, and benchmark work.
- [`../gear_composite/`](../gear_composite/README.md) — gear-composite policy build and release artifacts.
- [`../combined_v2/`](../combined_v2/submission/MODEL_CARD.md) — combined v2 policy and build scripts.
- [`../aux_ppo/`](../aux_ppo/README.md) — auxiliary PPO policy, its custom MJX environment, training code, and checkpoints.
- [`../sprint_router/`](../sprint_router/README.md) — sprint policy architecture and routing code.
- [`../distill/`](../distill/README.md) — policy distillation and student-policy training.
- [`../submission/`](../submission/MODEL_CARD.md) — current top-level submission package.

## Notes

The policy families may share code and assets. In particular, the starter environment, robot description, and evaluation contract are in the organizer material index. Keep this index updated when adding a new policy family.

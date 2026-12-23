# combined_v1: robust base + fast trot, one policy file

* `submission/`: the policy, ready to deploy: `model.pt`, `deploy.yaml`, `action.yaml`, `MODEL_CARD.md`. **Read the
  model card first.** It requires the PD gains in `deploy.yaml`, a 2–3 s standstill at start-up, and an inference-time
  check on the robot computer.
* `scripts/`: the code that defines the base training (architecture, rewards, randomisation), the routers, and the
  combined policy. See `scripts/README.md`.
* `docs/reward_final.md`: history and equations of every reward change.

Summary:

| | value |
|---|---|
| speed, measured leg-motor curve, 20 / 30 ms delay | ~6.2 / 5.1 m/s |
| behaviour below 3 m/s | equal to the base policy |
| falls in our in-spec stress tests (0–30 ms delay) | 0 |
| falls on an independent 120-run field course with pushes and payload | 0 |

Not included: the organisers' robot model and evaluation scripts (organiser licence), training checkpoints, logs.

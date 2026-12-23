# Earlier training families

Training code and records for the policy families that came before the submitted policy. The training code for the submitted MID and HIGH experts is in [`../submission/train/`](../submission/train/).

Historical weight files (`.pt`, `.pth`) in this folder are kept locally and in the original team repositories, but are not stored here. Code, configs and logs are.

| Folder | Family |
|---|---|
| [`aux-ppo/`](aux-ppo/) | Aux-PPO: auxiliary-supervised PPO |
| [`fast-aux/`](fast-aux/) | Single-network speed policies distilled from Aux-PPO |
| [`him-ppo/`](him-ppo/) | HIM-inspired PPO experiment |
| [`him-ppo-deepak/`](him-ppo-deepak/) | HIM-PPO submission |
| [`himloco/`](himloco/) | HIM locomotion training |
| [`him-policies/`](him-policies/) | Best HIM policies |
| [`rma/`](rma/) | RMA4: two-phase RMA with a diagonal phase clock and CPG prior |
| [`hybrid-gait/`](hybrid-gait/) | Sprint gait with a central pattern generator and a hand-written layer |
| [`part-train/`](part-train/) | Hybrid CPG-RL sprint and multi-terrain policy (`C_field_s0` / Round-C) |
| [`draco/`](draco/) | DRACO-X high-speed controller |
| [`draco-multi-teacher/`](draco-multi-teacher/) | Multi-teacher distillation |
| [`stage2-policy/`](stage2-policy/) | Privileged state guesser and uncertainty estimator |
| [`sai-pipeline/`](sai-pipeline/) | Single feed-forward network training bundle |
| [`train-fast/`](train-fast/) | Round-6 `s-f12` CPG speed policy |
| [`runs/`](runs/) | Index of the finished cluster runs `1151` and `1154` |

# Part C — Optional bonus notes

## C1. High-speed / wheeled-legged papers (≥2021)

| Paper | Year | Speed reported | Trick that made it possible |
|---|---|---|---|
| [Rapid Locomotion via RL (Margolis et al.)](https://arxiv.org/abs/2205.02824) | 2022 | **3.9 m/s** sustained (MIT Mini Cheetah) | Adaptive **velocity-command curriculum** + **teacher–student / online system ID** for sim-to-real |
| [Learning to Walk in Minutes (Rudin et al.)](https://arxiv.org/abs/2109.11978) | 2021/22 | Focus is train-time (flat in ~4 min), not peak sprint | **Massively parallel Isaac Gym** + game-inspired terrain curriculum; open-sourced `legged_gym` |
| [Concurrent Policy + State Estimator (Ji et al.)](https://arxiv.org/abs/2202.05481) | 2022 | **3.75 m/s** outdoor; **3.54 m/s** on μ=0.22 slippery plate | Train **policy and proprioceptive estimator together** (body vel / foot height / contact) |
| [CTS: Concurrent Teacher–Student (Wang et al.)](https://arxiv.org/html/2405.10830v2) | 2024 | Robust agile locomotion across A1 / Aliengo / biped (qualitative hardware) | **Concurrent** teacher–student RL (privileged teacher + student from proprioception) |
| [Wheeled-legged navigation & locomotion (Lee et al.)](https://www.science.org/doi/10.1126/scirobotics.adi9641) | 2024 | Avg **1.68 m/s**, COT **0.16**; peak **5.0 m/s** flat | Hybrid **wheel + leg** RL controller + mobility-aware planning / HRL for urban routes |
| [Extending the Speed Limit… (Tao et al.)](https://arxiv.org/abs/2609.13289) | 2026 | **13.2 m/s** treadmill / **11.65 m/s** outdoor (BP2) | **Refined actuator model** (voltage coupling, magnetic saturation) + **adaptive command scheduling** |

### How I would train for a fastest safe 100 m dash (wheeled quadruped)

1. **Mode curriculum:** stand → roll (wheels dominate) → accelerate → hold near peak → controlled brake. Never sample top speed first ([Margolis curriculum lesson](https://arxiv.org/abs/2205.02824)).
2. **Hybrid actions:** leg joint offsets + wheel velocity targets; reward forward progress, uprightness, low CoT, and soft limits on torque/heat.
3. **Actuator-faithful sim:** include torque–speed envelope / saturation so the policy cannot cheat with non-physical torque ([Tao](https://arxiv.org/abs/2609.13289)).
4. **Disturbances:** random lateral pushes, friction, and a shifting payload mass during training (100 m dash realism).
5. **Privileged teacher → student:** teacher sees true contact/friction/payload; student gets IMU + joints only ([Ji](https://arxiv.org/abs/2202.05481), [Wang CTS](https://arxiv.org/html/2405.10830v2)).
6. **Dash-specific eval:** time to 100 m with fall = fail; report mean finish time and fall rate, not only peak instantaneous speed.

## C2. Simulation demo (this repo)

Isaac Lab / `robot_lab` Go2W was the suggested stack, but the shared A100 node was already near capacity (all 5 GPUs busy) and had **no Isaac Sim / Isaac Lab install**. We instead built a **true wheeled quadruped in MuJoCo**: Unitree Go1 (articulated 12-DoF legs) + **4 driven foot wheels** (Go2W-style hybrid).

- Model: `models/go1_wheeled_scene.xml` / `models/go1_wheeled.xml`
- Env: `go1rl/wheeled_env.py` — legs held in standing pose; PPO commands the 4 wheel velocities to track forward speed
- Train: `scripts/train_wheeled.py` → `artifacts_partc/go1_wheeled_ppo.zip`
- Video: `artifacts_partc/demo_wheeled_forward.mp4`

This matches Part C’s “wheeled quadruped” ask (legged body + wheels), not a car-only chassis.

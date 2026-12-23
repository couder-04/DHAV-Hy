# him-policies

Our best HIM (Hybrid Internal Model) policy for the wheeled quadruped, ready to benchmark.
There are two files to test:

| Policy | File | What it is |
|---|---|---|
| `him_s3` | `policies/him_s3/policy.jit.pt` | HIM, seed 3, 2,000 iterations |
| `him_s3_mirror` | `policies/him_s3_mirror/policy.jit.pt` | The same network, made exactly left-right symmetric at run time |

Both are TorchScript and follow the standard deploy contract: 360 inputs (6 frames × 60), 16 outputs,
50 Hz. Each has its `params/deploy.yaml` beside it, where envsuite and the stack's evaluator look for it.

SHA-256:

```
3e31f3c019e00ba29f49215e5017902fb58ab0f1c48017f361c6673744eee97b  policies/him_s3/policy.jit.pt
ded6cf8a08e17aad5b9470cd94d44f6a40fe2bb68f6080a1c24e461cd3ac3c71  policies/him_s3_mirror/policy.jit.pt
```

## Benchmark it

With envsuite installed (the org's `environments` repo):

```sh
tools/bench.sh <robot_assets_dir> v1.2.1          # both policies, results in runs/v1.2.1/
tools/bench.sh <robot_assets_dir> v1.1 him_s3     # one policy, one suite
```

or directly:

```sh
envsuite run --suite v1.2.1 --policy policies/him_s3_mirror/policy.jit.pt \
  --assets-dir <robot_assets_dir> --workers 2 --no-video --out runs/v1.2.1/him_s3_mirror
```

On the stack's own evaluator (from the stack checkout):

```sh
TERRAIN=1 bash scripts/<the high-speed eval script>.sh /path/to/policies/him_s3/policy.jit.pt
```

Watch memory. Each envsuite worker takes about 1 GB of RAM. Running about eight at once on a 7 GB
laptop crashed it.

## Scores so far

All runs use the same seeds and the same machine. Scores from different suite versions are not comparable.

| Suite | `him_s3` | `him_s3_mirror` |
|---|---|---|
| v1 (10 scenarios) | 45.4, 0 falls | **53.2**, 1 fall |
| v1.1 (16 scenarios) | 37.6, 0 falls | pending |
| v1.2.1 (21 scenarios × 3 seeds) | pending | pending |

For reference, other team policies on the same machine:

| Policy | v1 | v1.1 | v1.2.1 |
|---|---|---|---|
| Aux-PPO stageA | 49.6 | 40.3 | 61.8 |
| Aux-PPO v2 | 36.1 | 45.1 | — |
| DRACO control | 39.3 | 31.5 | — |

Other checks on `him_s3`:
- Stack's flat evaluator: speed error 0.037 m/s RMS, yaw-rate error 0.085 rad/s RMS.
- 100 m dash in 39.3 s, drifting 13 m sideways; with 10 kg payload, 38.8 s.
- Survives 40 ms observation and command delay.
- Survival on a 20° slope: 0.84.

Known weaknesses:
- It does not pass the reliability gate of our speed sweep (max reliable speed 0).
- The main failure is sideways drift. The mirror wrapper fixes most of it on rough ground, slopes and
  steps, but costs a few points on flat, push and payload scenarios.
- The mirror version has not yet been run on the stack's evaluator.

## How it was trained

- **Task:** the stack's high-speed task (its robot, rewards, observations and actuator model), plus
  our `target` recipe:
  - grid speed curriculum to 3.5 m/s forward, ±1.5 m/s sideways, ±2 rad/s yaw;
  - terrains: flat, rough, slopes, 2–10 cm obstacles;
  - payload −1 to +12 kg with centre-of-mass offsets;
  - sideways pushes, self-collisions, a power penalty, a 70° tilt limit.
- **Scale:** 4,096 robots, 2,000 PPO iterations (about 200 M steps), from scratch, seed 3, one Kaggle GPU.
- **HIM, as in the official HIMLoco code:**
  - An encoder (512-256-128) reads the 6-frame history and outputs base velocity (3) and a
    normalised 16-d latent. The history includes the last 6 actions.
  - The velocity is regressed on the true velocity.
  - The latent is matched to an encoder (128-64) of the next step's privileged state with a
    SwAV-style swapped prediction: 32 prototypes, Sinkhorn assignments, temperature 3.0.
  - The encoder has its own optimiser (lr 1e-3, 5 epochs). PPO never updates it; the policy gets
    its output detached.
  - The policy MLP (512-256-128) sees the newest frame, the estimated velocity and the latent
    (79 inputs).
- **Mirror wrapper:** `a = ½ (π(o) + M·π(M·o))`, where M swaps left and right legs and flips the
  lateral and yaw signs. It is exactly equivariant, and the script checks this when it builds the
  file. The mirror maps are the same as in Aux-PPO's equivariant deploy policy.

## Reproduce

`code/` holds the training code at the commit that trained `him_s3`: the `adapt` package,
`script/adapt_train.py` and the `uv` project. Training needs the stack checkout, named by
environment variables, never in this repo:

```sh
cd code && uv sync
export PULSAR_STACK_DIR=/path/to/stack PULSAR_TASK_MODULE=<stack task module> PULSAR_BASE_TASK=<high-speed task id>
uv run python script/adapt_train.py --method him --recipe target --vx_max 3.5 --vy_max 1.5 \
  --vx_curriculum --num_envs 4096 --max_iterations 2000 --seed 3 \
  --run_name train_target_vxc_him_s3_n4096 --logger tensorboard --headless

# mirror wrapper around any exported 360 -> 16 TorchScript policy
uv run python script/symmetrize_policy.py <model.jit.pt>
```

Other methods share the same code (`--method estimator | dreamwaq | cts | rma_teacher | ...`; see
`adapt/methods.py`).

## References

- Long et al., *Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot
  Response*, ICLR 2024, and the official HIMLoco code.
- Caron et al., *Unsupervised Learning of Visual Features by Contrasting Cluster Assignments*
  (SwAV), NeurIPS 2020.

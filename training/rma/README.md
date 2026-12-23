# RMA4: DHAV-Hy high-speed wheel-leg training

Training package for **RMA4**, a two-phase RMA wheel-leg policy with a
**diagonal phase clock + CPG action prior**.

The CPG adds a phase-locked diagonal reference to the leg position targets:

\[
q_i^{cmd} = q_i^{def} + K_i a_i + g_v A_i(v)\sin(\phi+\psi_i)
\]

with diagonal offsets

\[
\psi_{FL}=\psi_{RR}=0,\qquad \psi_{FR}=\psi_{RL}=\pi.
\]

The policy learns a residual around this reference. The wheel target is clipped
to the realistic 36 rad/s rolling envelope. The CPG metadata is written into
`deploy.yaml` so evaluation/viewer reconstructs the same reference.

This training package adds the high-speed stability layer:

- speed-gated **lateral velocity error** penalty;
- **excess wheel-slip** penalty above a controlled-slip deadband;
- high-speed **CoM support-margin** penalty;
- **phase-conditioned contact** reward using the same internal phase clock;
- stronger lateral/yaw/attitude weights;
- speed curriculum extended to **5.0 m/s** with probe commands above the cap. The actor observation remains the 60-d contract to preserve clean
warm-start compatibility; the phase clock is used by the CPG and the
phase-conditioned reward. Adding `sin(phi), cos(phi)` to the actor is a separate
contract change and is not done here.

## Default training run

The default script is deliberately larger than the original 1024-env run:

| Setting | Default |
|---|---:|
| Parallel bots per iteration | **4096** |
| Control steps per bot per iteration | **24** |
| Transitions per iteration | **98,304** |
| PPO iterations | **16,000** |
| Total transitions | **~1.57 billion** |

The task speed curriculum is now **3.0 -> 5.0 m/s**, with 10% probe commands
above the cap reaching about **5.5 m/s**. The wheel target remains clipped to
36 rad/s; above the rolling limit the CPG/leg contribution must carry the
difference.

Here “16,000 steps” is interpreted as **16,000 PPO iterations**. If you meant a
different total-step budget, override `MAX_ITERS` or `NUM_STEPS_PER_ENV`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "torch>=2.7" --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip install -r requirements.txt

# Warm start from the included RMA3 Phase-1 checkpoint (recommended)
./train_rma4.sh

# Or train from scratch
WARM_START=none ./train_rma4.sh

# Smaller GPU / OOM fallback
NUM_ENVS=2048 MAX_ITERS=16000 ./train_rma4.sh
```

The script sets:

```text
task        = xTerra-Mjlab-Velocity-RMA4-Dhav1w
experiment  = mjlab/dhav1w/rma4
logger      = tensorboard
device      = cuda:0
```

The recommended **clean start** is the included RMA3 Phase-1 checkpoint
(`WARM_START` default). The included RMA4-2000 checkpoint is for playback and
comparison; it was trained before the new stability rewards and is not the
default warm start.

Override with `NUM_ENVS`, `MAX_ITERS`, `NUM_STEPS_PER_ENV`, `DEVICE`, `RUN_NAME`,
`EXPERIMENT`, or `WARM_START`.

## Phase 2: adaptation module

After Phase 1, train the history adaptation module:

```bash
./train_rma4_phase2.sh
```

It finds the newest RMA4 Phase-1 checkpoint automatically and writes:

```text
submission_rma4_16000/final.pt
submission_rma4_16000/deploy.yaml
```

Defaults: 512 envs, 48 steps/env, 3000 iterations. Override with `PHASE2_ITERS`,
`PHASE2_ENVS`, `PHASE1`, or `OUT`.

## Play / verify

The included Phase-2 checkpoint can be run in the live viewer:

```bash
./play_rma4.sh
```

Or with a specific command sweep:

```bash
python scripts/eval_policy_dhav1w.py \
  --policy checkpoints/rma4_2000/final.pt \
  --terrain flat --axes forward --vx 3.0 4.0 4.5 \
  --duration 8 --transient 2.5 --viewer
```

## What is in the repo

```text
train_rma4.sh              Phase-1 training (16,000 iters, 4096 envs)
train_rma4_phase2.sh       Phase-2 adaptation
play_rma4.sh               live viewer with the included checkpoint
scripts/mjlab/train.py     mjlab/rsl_rl training entry point
scripts/train_rma4_phase2.py
scripts/eval_policy_dhav1w.py
xterra_loco/               training tasks, rewards, CPG, RMA models, assets
checkpoints/               warm-start and deployable checkpoints
```

## Important hardware limits

The robot uses a 0.086 m wheel. The realistic pure-rolling limit is about:

- asphalt: **36.0 rad/s -> 3.096 m/s**
- grass/turf: **29.5 rad/s -> 2.537 m/s**
- deep sag: **34.2 rad/s -> 2.941 m/s**

The RMA4 task clips wheel targets to 36 rad/s. Speeds above ~3.1 m/s must use
the CPG/leg-sweep contribution; the current policy is a leg-assisted running
gait, not a clean symmetric diagonal trot.

## License

Code is Apache-2.0. The DHAV-Hy robot description under
`xterra_loco/mjlab/assets/dhav1w/` has a separate, non-commercial
research/education license. See `NOTICE` and
`xterra_loco/mjlab/assets/dhav1w/LICENSE` before publishing or redistributing.

## Checkpoint selection for the long run

Do not select only the final checkpoint. Evaluate at roughly **4k, 8k, 12k,
16k** iterations and keep the best one by the following order:

1. **Pass/fail gate** — no falls at any evaluated point, no self-collision,
   no trunk contact, no tilt above 70 degrees, no sustained torque above 80%
   of the available torque.
2. **Maximum reliable speed** — highest command with forward-speed error at
   most 10%.
3. **Lateral drift** — 100 m dash heading and lateral displacement.
4. **Robustness retention** — speed × survival under payload, low friction,
   pushes, voltage sag, torque-constant variation, wheel-loop gain variation,
   and command/observation delay.
5. **Cost of transport and hardware load** — torque rate, action rate, slip,
   peak contact force.

The existing `checkpoints/rma4_2000` is the earlier speed-only policy. It is
useful as a playback reference, but it is not the target of the new
stability-aware run.

## Known limitations of this package

- The actor observation remains the 60-d contract. The phase clock is used by
  the CPG action prior and the phase-conditioned reward, but it is **not** an
  actor input. Adding `sin(phi), cos(phi)` to the actor is a follow-up contract
  change; it would require expanding the actor first layer and retraining.
- The current CPG is joint-space (thigh/calf sinusoids). A task-space foot
  trajectory with inverse kinematics is not implemented here.
- Wheel radius ±2%, rolling resistance, command delay and observation delay
  are not yet first-class training randomizations in this task. The task does
  include payload/COM, friction, push, motor-gain, supply-voltage, torque-
  constant and wheel-velocity-loop randomization.
- The 100 m dash and sinusoidal turning checks are available in
  `scripts/eval_dash_turn.py` for post-training evaluation.

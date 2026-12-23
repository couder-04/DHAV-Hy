# Scripts: how `submission/model.pt` was built

These are the files that define the RL setup and the rewards. The robot model itself (organiser package) is not
included; training expects it under `$ROBOT_ROOT` (see `mk9/constants.py`).

| file | what it is |
|---|---|
| `mk9/constants.py` | **every number in one place**: observation layout, network sizes, PPO hyperparameters, domain-randomisation ranges and **all reward weights**, each with the reason for its value |
| `mk9/env.py` | the MJX (JAX) training environment: resets, command generator, pushes, motor torque–speed law and derating, delays, terrain, and **every reward term** (the `r[...]` dictionary inside `_step_one`, from about line 650) |
| `mk9/model.py` | networks: history estimator (1-D conv) with aux heads, actor and critic MLPs, mirror averaging, and the exported `DeployPolicy` (governor, slew, wheel limiter, stepping reference) |
| `mk9/ppo.py` | PPO update (clipped surrogate, adaptive LR on KL, separate estimator losses, optional anchor loss) |
| `mk9/train.py` | training loop, checkpointing, curriculum and reward-weight ramps |
| `mk9/stepgait.py` | in-place stepping reference (sidestepping, stance-recovery steps) used by the base |
| `mk9/terrain.py`, `mk9/mjx_model.py` | terrain heightfield and MJX model loading |
| `mk9/distill.py` | DAgger distillation used to seed the sprint network from recorded reference gaits (`mk9/refs/`) |
| `mk9/export_release.py`, `mk9/deploy_template.yaml` | export a checkpoint to TorchScript + deploy.yaml |
| `mk9/set_hardware.py` | write a measured latency / motor profile into an exported network (no retraining) |
| `mk9/selftest.py`, `mk9/reward_check.py` | consistency tests (training env vs exported policy, motor law, symmetry) and a reward-scale check |
| `merged/router.py` | the router that combines base + sprint (arming, speed tracking, hand-back, heading and line hold, payload block) |
| `merged/kd_shim.py`, `merged/mirror_alt.py` | damping shim and mirror-lead wrapper for the sprint network |
| `merged/configure.py` | change router settings or the hardware descriptor inside an exported `model.pt` |
| `configs/*.json` | the training stages (overrides of `constants.py`), each with a `_why`. Base: `stage1` → `stage2` → `adapt*` → `adapt8`. Sprint: `distill` → `sprint_s2a` → `sprint_h1` → `sprint_h2` |
| `validation/gate_check.py` | the 314 deployability checks used to judge every candidate |

Train a stage (needs a GPU and the robot model):

```bash
cd scripts/mk9
MK9_CFG=../configs/adapt8.json python train.py --run_name adapt8 --logdir ../../logs --num_envs 4096 \
    --max_iterations 500 --warm_start <previous stage checkpoint>
```

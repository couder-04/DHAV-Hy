# Extreme S2 + S3

**Energy Dust · Pulsar locomotion · Simulation candidate**

Extreme S2 + S3 combines a frozen AuxPPO locomotion policy with command bounds and recurrent terrain diagnostics. The controller enforces the driver's declared velocity limits on every frame of its input history. S2 separately reports velocity, grip, payload, motor strength and torque headroom.

In fresh matched MuJoCo tests, the command bounds removed **8 of 8 falls on out-of-range flat commands**. The selected policy matched AuxPPO on all 22 composite, push and drop trials. Hardware release remains blocked by torque, contact, joint-limit and severe-disturbance results.

## Run the bundled policy

The exported TorchScript policy and matching deployment config are under [`policy/`](policy/). The verification script checks the export and config hashes, loads the policy, checks both interfaces and verifies rejection of malformed inputs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
```

The reference environment used Python 3.12.16, PyTorch 2.14.1 CPU and MuJoCo 3.10.0. MuJoCo is needed for closed-loop evaluation. The export verification runs with PyTorch on CPU.

```python
import torch

policy = torch.jit.load("policy/final.pt", map_location="cpu").eval()

with torch.inference_mode():
    # Substitute actual runtime inputs for these smoke-test tensors.
    actions = policy(torch.zeros(1, 600))
    estimates = policy.diagnose(torch.zeros(1, 50, 60))

assert actions.shape == (1, 16)
print(estimates["claude_grip_lower"], estimates["agy_torque_headroom_mean"])
```

## Runtime contract

| Interface | Contract |
|---|---|
| `forward(observation)` | Accepts `(batch, 600)` at 50 Hz. History is ten oldest-first frames grouped by observation term with widths `3, 3, 3, 16, 16, 16, 3`. The result is `(batch, 16)` in the original driver's action order. Apply the scales and actuator settings in [the deployment config](policy/deploy.yaml). |
| Command bounds | Forward `[-0.5, 4.5]` m/s, lateral `[-0.5, 0.5]` m/s, yaw `[-1.0, 1.0]` rad/s. Clipping is componentwise on the velocity-command history. |
| Invalid input or output | A row containing a nonfinite observation or driver output returns a zero action row. The deployment config maps the action to actuator commands. |
| `diagnose(frames)` | Accepts a finite, contiguous `(batch, ticks, 60)` prefix at 50 Hz and reports estimates for the newest tick. Start the prefix at the episode reset. |
| `claude_mean`, `claude_member_spread` | Mean and across-member standard deviation, in head order `vx, vy, grip, payload, motor_strength`. |
| `claude_grip_lower` | Calibrated lower quantile of the ensemble's Student-t mixture. Its measured coverage is per tick. |
| `agy_torque_headroom_mean` | Physics-residual torque-headroom estimate. |

The action path is stateless. S2 diagnostics use the caller-supplied prefix independently of the action path. The export contains 591,650 parameters. The action path measured **8.30 ms p99** on a single x86 CPU thread. This excludes the diagnostic prefix computation. [Export verification](policy/verification.json)

## What each contribution earned

- **Claude's recurrent estimator.** The three-member GRU reached grip RMSE **0.191** on 32 untouched Hybrid worlds. The lower bound covered **92.32%** of all ticks and **85.19%** in the first second after a grip change. Monitoring is the demonstrated use for these estimates. [Calibration rescore](policy/claude-calibration.json)
- **Agy's observer and governor experiments.** The ESIKF head improved pooled Dark Stair OOD torque-headroom RMSE from **0.2868 to 0.2534** in Agy's experiment. The governor's 12 flat-sweep saves came from requests above the driver's lateral or yaw limits. That result motivated enforcing the declared limits directly. [Agy S2 report](benchmarks/upstream/agy-s2-s3-report.json) · [Agy historical suite](benchmarks/upstream/agy-fixed-suite.json)
- **Matched selection.** A recovery residual saved two earlier falls but caused a new fall on a fresh 1.5 m/s push trial. The selected export uses the original driver with command clipping. [Recovery comparison](benchmarks/matched/combined/results.json)

## Fresh matched results

MuJoCo 3.10.0 and envsuite v1.2.2. Entries count falls over trials. The flat-boundary test used seeds 71201 and 71202 with eight trials per seed. The other scenarios used seeds 71001 and 71002. Drops are counted directly from trial data even though the suite removes them from its aggregate fall count.

| Scenario | Frozen AuxPPO | Agy fixed prior | Extreme S2 + S3 |
|---|---:|---:|---:|
| Flat command boundary | 8/16 | 0/16 | **0/16** |
| Composite course | 0/2 | 0/2 | **0/2** |
| Push | 1/10 | 2/10 | **1/10** |
| Drop | 2/10 | 2/10 | **2/10** |

Both composite courses completed. The selected model's in-range scenario and selection metrics matched AuxPPO exactly on the 22 composite, push and drop trials. The selected export had zero leg-collision steps across all 38 trials. Flat yaw tests recorded hip-limit overshoot up to **0.0031 rad**. Both 2 m drops fell, one of the two largest pushes fell, and the suite gate failed on sustained torque and self-contact.

[Selected suite results](benchmarks/matched/selected/results.json) · [AuxPPO suite results](benchmarks/matched/auxppo/results.json) · [Agy suite results](benchmarks/matched/agy-fixed/results.json) · [Flat probe trial data](benchmarks/flat-probe/)

## Relationship to Pulsar

Pulsar's S2 design calls for calibration across held-out drivers and gait families, with recovery of calibration after grip changes. Extreme S2 + S3 provides a causal diagnostic baseline whose grip score was measured on held-out worlds from the Hybrid driver family. The Dark Stair torque score comes from a separate dataset.

Pulsar's S3 design seeks the largest admissible command under grip, braking, slope, rollover and actuator constraints and targets 1% episode risk after calibration. Extreme S2 + S3 enforces static limits. The matched trials quantify the benefit of that baseline. A direct benchmark against the full adaptive design and target robot validation remain open.

[Pulsar S2 design](https://github.com/energy-dust/pulsar-design/blob/0cdfe95aa712df8d12458eaf651c1601edcfc9d1/stages/02-s2-final-design.md) · [Pulsar S3 design](https://github.com/energy-dust/pulsar-design/blob/0cdfe95aa712df8d12458eaf651c1601edcfc9d1/stages/03-s3-design.md)

## Rebuild from the original checkpoints

The bundled export runs directly. A source rebuild additionally requires the frozen AuxPPO driver and its `deploy.yaml`, the three Claude checkpoints and Agy's ESIKF state dict. Use [the build manifest](policy/BUILD.json) to identify the original inputs by SHA-256. Keep the training inputs in a local `inputs/` directory.

```bash
python -m pulsar_policy.combined_s2_s3 \
  --active inputs/auxppo \
  --claude inputs/s2_hl400_s{0,1,2}.pt \
  --agy inputs/s2_esikf_nll.pt \
  --calibration policy/claude-calibration.json \
  --out rebuild --limit-declared-commands
```

The rebuild writes a fresh manifest. Export archive hashes can vary with serialization, so compare rebuilt actions and diagnostics when checking equivalence. The published `final.pt` is the exact file evaluated in the selected arm.

## Repository layout

| Path | Contents |
|---|---|
| [`policy/`](policy/) | Evaluated policy, matched deployment config, calibration, checksums and export verification |
| [`pulsar_policy/`](pulsar_policy/) | Exporter, observation contracts and S2 estimator source |
| [`benchmarks/`](benchmarks/) | Trial-level comparisons and upstream evidence. Local absolute workspace paths in JSON are represented as `$WORKSPACE/`. |
| [`verify.py`](verify.py) | Standalone export integrity and interface smoke checks |

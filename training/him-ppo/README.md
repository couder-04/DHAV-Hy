# HIM-PPO experiment

A runnable xfarm experiment for the DHAV-Hy robot. It uses proprioceptive history, PPO, an asymmetric critic, and lightweight HIM-inspired auxiliary training losses. Its deployed policy remains one feed-forward network that maps the repo's observation vector to 16 actions at 50 Hz.

## What is implemented

`policy.py` selects `HIMActor` and `HIMPPO` from `xfarm/xfarm/him_ppo.py`. The actor's first hidden representation receives auxiliary supervision to predict the privileged base velocity and match a fixed projection of privileged response/context features (velocity, contacts, and terrain history) with an in-batch contrastive loss. The privileged signals train the representation only; the exported TorchScript actor uses the ordinary MLP forward path over the 360-D observation history. The training hook does not alter the observation/action layout or PD gains.

This is a compact HIM-inspired objective for xfarm's shuffled PPO rollout batches. It is not an exact reproduction of HIM's successor-state HIO implementation.

## Train and evaluate

The experiment must be present at `xfarm/experiments/him-ppo/` because xfarm accepts lowercase experiment names. From the xfarm repo:

```bash
uv run xfarm smoke him-ppo
uv run xfarm submit him-ppo --target kaggle
uv run xfarm status
uv run xfarm results him-ppo --suite v1.1
```

The Kaggle worker installs xfarm at the queued commit and uses the configured private starter dataset for robot assets/task registration. The robot assets are never bundled here. Before submission, the xfarm commit containing `xfarm/xfarm/him_ppo.py` must be pushed to the configured GitHub remote; otherwise the remote job cannot import the implementation.

The default full evaluation uses envsuite v1.1 (pinned in xfarm) and all 16 scenarios. For quick local diagnosis, include `flat_speed_sweep`, `flat_tracking`, `dash_100m`, `dash_100m_grass`, and `dash_100m_marble`; use the full suite for published comparisons.

## Deploy and publish

A finished run can be checked, exported, and teleop-tested with xfarm:

```bash
uv run xfarm check runs/him-ppo/<job>
uv run xfarm export runs/him-ppo/<job> --out submission/him-ppo --name him-ppo --contact <team>
uv run xfarm teleop runs/him-ppo/<job>
uv run xfarm publish runs/him-ppo/<job>
```

Full-suite results publish to the configured benchmarks clone (`../benchmarks`) with the suite version and manifest hash. Add `--push` to publish upstream only after the benchmark result and credentials are ready.

## Training design

- PPO: 5,000 iterations, 4,096 environments, 10 GPU-hour reservation (the Kaggle session cap may stop it earlier).
- Actor and critic: baseline 512/256/128 ELU networks; asymmetric critic enabled.
- Speed-first curriculum: raise the speed cap toward 3 m/s on easier terrain before terrain promotion; retain terrain and disturbance randomization.
- Actor history: six 60-D frames; reset history is initialized by repeating the current observation, matching envsuite v1.1.
- Deployment constraints: one 16-output TorchScript MLP, 50 Hz, no PD gain changes. `xfarm check` verifies dimensions, latency, and action standard deviation.

The auxiliary loss coefficients are deliberately small to limit policy drift from the PPO rollout. Compare the resulting full-suite results and dash metrics against the xfarm baseline before promoting or changing coefficients.

# Architecture (unchanged from the base checkpoint)

One stateless network at deploy: 600 observations in (10 frames x 60), 16 joint commands out, 50 Hz.

- Estimator (supervised): 10-frame history -> body velocity (3), latent z, stride phase (sin, cos), plus heads for slip, contact, env and terrain.
- Actor: `a = (1 - alpha) * pi_roll(x) + alpha * pi_stride(x) + FF(phase, alpha, frame)`
  - pi_roll: MLP [512, 256, 128] on 81 inputs (frame, v_hat, z, phase)
  - pi_stride: MLP [256, 128] on the same inputs (high-speed correction)
  - FF: fixed stride geometry from `sprint/gait.py`, no weights
- Critic: MLP [512, 256, 128] on privileged observations + phase and alpha.
- Warm start: `bundle/sprint/pipeline/recovery_assets/d2m_model_1500.pt` (3,000 PPO iterations so far).

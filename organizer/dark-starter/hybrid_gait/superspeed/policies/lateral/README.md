# Lateral policy (strafing and turning in place)

`final.pt`, `deploy.yaml`: a velocity-tracking policy that strafes and spins on the spot, which the fast policy cannot do.
In the combined submission it only drives the robot during slow sideways or turning commands.

## How it works

- **Network.** Trained with PPO in two phases (rapid motor adaptation). In phase 1 the policy saw 10 privileged
  environment values (payload, friction, motor strength and so on). In phase 2 an adaptation module, a CNN over a 25-frame
  history, learned to estimate them from proprioception alone. The deployed actor is that 16-value estimate plus the newest
  60-value frame, through an MLP 512-256-128-16. Input: 1500 values (25 frames x 60, term-major, oldest first).
- **Training.** A chain of fine-tunes from a base velocity policy: self-collision avoidance, stronger tracking, then a
  lateral stage. Sideways reward x3, yaw reward x2.5, a track-width reward, a leg-crossing termination, and heavy domain
  randomisation (payload, centre of mass, voltage, gains, delays, friction, pushes, terrain). Checkpoint at iteration 1200.
- **Gains in its own `deploy.yaml`.** They differ from the submission's. Inside the combined file the network is wrapped:
  it rebuilds its own 25-frame history from the 6-frame input, sees its own previous action, and its outputs are corrected
  for the damping difference (see `../../tactics/lateral_switch.py`).

## When it runs inside the combined file

Lateral mode is on when (|vy| > 0.15 and |vx| < 2 m/s) or (|wz| > 0.15 and |vx| < 0.5 m/s). It can only start while the
robot is slow: a conservative speed bound and the wheel rim speed must both be below 1.5 m/s. It holds for 0.3 s and
crossfades over 0.2 s.

## Measured inside the combined file (flat, organisers' physics, 10 s, mean from 4 s)

| Command | Achieved | Fast policy alone |
|---|---|---|
| vy +0.5 / -0.5 m/s | +0.47 / -0.45 m/s | 0.00 m/s |
| wz +0.5 / -0.5 rad/s | +0.28 / -0.31 rad/s (under-turns) | |

The declared command box stays vy and wz within +-0.5.

# Leg actuator torque–speed curve (organisers, measured, 23 Nov 2026)

Source: organisers, shared by the user on 23 Nov 2026 (plot `organiser_leg_torque_speed_2026-11-23.png`).
"o40 actuator (G = 10) — generic P50 torque–speed line from the torque sensor, all 12 units."
Aerofreak confirmed on 23 Nov that the eval uses only this curve (status log 30 Nov). Their notes, in short:

- Motoring side only, hip and thigh (joint side):

      tau(w) = min( 38.71 , 53.34 - 0.9759 w - 0.04997 w^2 )   N m,   0 <= w <= 24.3 rad/s

  plateau 38.71 N m up to the corner w = 9.94 rad/s, zero torque at w = 24.33 rad/s (both computed from the fit).
- Knee: torques x 2, speeds / 2: plateau 77.4 N m to 4.97 rad/s, zero at 12.17 rad/s.
- Braking side: flip the motoring curve. Confirmed 29 Nov, 12:32pm (was "flip for now" at the review meet). The
  plot's dotted line mirrors it to negative speed.
- Blue dots: measured; orange: fit through the P50 points. Ignore the dashed physics model.
- Wheel curve: still to come.

## Compared with the simulator's current model (`dark/scripts/_actuator.py`, deploy.yaml actuator block)

Current model: `tau_max = min(sat (1 - w / v_nl), effort)`, hip/thigh sat = effort = 40, v_nl = 19.03 rad/s; knee 80,
9.516 rad/s. That is a straight droop from stall, no plateau.

| w (rad/s) hip/thigh | measured | sim now | knee w | measured | sim now |
|---:|---:|---:|---:|---:|---:|
| 0 | 38.7 | 40.0 | 0 | 77.4 | 80.0 |
| 5 | 38.7 | 29.5 | 2.5 | 77.4 | 59.0 |
| 10 | 38.6 | 19.0 | 5 | 77.2 | 38.0 |
| 15 | 27.5 | 8.5 | 7.5 | 54.9 | 16.9 |
| 19 | 16.8 | 0.1 | 9.5 | 33.5 | 0.1 |
| 22 | 7.7 | 0 | 11 | 15.4 | 0 |
| 24 | 1.1 | 0 | 12 | 2.3 | 0 |

The measured legs hold full torque to ~10 rad/s (knee ~5) and keep torque far past the sim's no-load speed:
at 10 rad/s the real hip/thigh gives 2x the sim's torque; the sim reaches zero at 19 rad/s, the real one at 24.3.
Stall is 3 % lower than the sim's.

## Where it goes in our pipeline (open, user decides)

- Stage 2 collection: our wrapper scales the sim's linear model (kt, voltage, battery sag). With this curve, the
  limit function becomes the measured one (scaled by kt on torque and V/kt on speed), and the use_* labels follow it.
- Stage 3: speed limits of the legs (stance retraction speed) rise with the extra torque at speed.
- Braking is the motoring curve flipped (29 Nov). The wheel curve is still missing.

# Round 6: train r8 for the xfarm gate (family X) and for 6 m/s (family S) (2026-11-08)

Warm start r8 k1000 everywhere (round 4's best: 19.3 s / 100 m, xfarm v1.2.2 score 49.42, gate fail).
Supersedes round5_design.md as the current plan.

## What round 5 taught (measured)
- **Collapse by reward sign.** gate/x1: mean reward -17 to -22 from iteration 25 while episodes lasted 460 steps,
  then episode length 460 -> 22 by iteration 499. With return R(T) < 0, ending early maximises the return, so the
  policy learned to flip at the start (mj replay: 180 deg, 292 N hip/calf contact). r8 under its own reward: +13 by
  iteration 100. Rule for every added term: the episode return must stay clearly positive.
- **The torque gate is the wheels, not the legs.** r8's xfarm step logs: dash_standing FL wheel above 80 % for 0.58 s,
  top_speed_fine RL wheel 0.56 s, turn_at_speed RL wheel 0.30 s, with wheel speeds 37 to 41 rad/s. The only leg case is
  the RL thigh at 5.2 s in cmd_sweep_flat. Round 5 weighted the wheels 0.25 (gate track) or 0 (speed track).

## Wheel gate maths
xfarm (envsuite.metrics_v12, all 16 joints): fail when |tau| / tau_avail > 0.80 for more than 0.1 s, with
tau_avail = 14 (1 - w / 45) N.m (v1.2.2 keeps the deploy no-load speed 45; targets clipped to 40).
Holding a wheel at w costs its own friction and damping, 0.2 + 0.0339 w, so even with no ground load:
0.2 + 0.0339 w <= 0.8 * 14 (1 - w / 45)  =>  w <= 38.9 rad/s. With a drive force F per wheel:
w <= (11.0 - 0.086 F) / 0.283, i.e. 35.8 rad/s at F = 10 N. r8 runs its wheels at 38 to 40 rad/s, so it fails.
Fix: cap the wheel velocity TARGET (deploy.yaml actions clip, not the motor curve) and charge the wheel torque reserve
((u - 0.70) / 0.30)^2 at weight 1.0 with u = |tau| / tau_avail (rewards.torque_reserve, same law).
Zero-training check: r8 with the clip at 45 / 38.5 / 37 rad/s through xfarm (scratchpad wheelclip/).

## Speed ceiling maths (planar leg-sweep model, scratchpad sweep6.py / sens6.py)
Body speed = wheel rim speed (w * 0.086) + stance-foot sweep speed relative to the hip. Stance: real link lengths
(0.25 / 0.221 m) and joint ranges, load mg / (4 duty), every joint |tau| <= 0.8 sat (1 - |w| / w_nl).
Swing: joint speed <= 0.85 w_nl; reversal at 80 % of thigh torque on a 0.23 kg.m^2 leg sets the duty and frequency.
Validation: the model gives 5.44 m/s at the 40 rad/s cap; r8 runs 5.43 to 5.47 m/s steady.

| Constraints | Leg sweep | Body at 37 / 40 rad/s |
|---|---|---|
| xfarm gate, duty >= 0.375 | 2.0 | 5.18 / 5.44 |
| + flight phase (duty 0.25-0.32) | 2.2 | 5.38 / 5.64 |
| no 80 % gate | 2.3 | 5.48 / 5.74 |
| no gate + flight + full no-load swing | 2.7 | 5.88 / 6.14 |

So 6 m/s needs the wheels at 40 rad/s, a flight-phase gait (duty ~0.25, ~3.7 Hz, stroke ~0.18 m), no 80 % gate,
and the tall stance (~0.42 m). Lowering the COM loses ~0.6 m/s of leg sweep per 5 cm (foot speed = joint speed x lever
arm) and gains ~0.08 s at the start; it is not used. The CPG schedule (gait/cpg.py) already plans duty 0.30 at 3.0 Hz
at 5.4 m/s; DARK_FSCALE 1.2 moves it to ~3.7 Hz. Round 5 tried 0.9, the wrong way for speed.
r8 was trained on 6-8 m/s commands, so the command was never its limit; the physics was.
Under the xfarm gate the ceiling is ~5.2-5.6 m/s, and xfarm's max reliable speed scale stops at 4.0, so family X aims
at 4.0 m/s with the gate passing (dash ~26 s against the 31.78 s leader), family S at the raw 6 m/s dash.

## Jobs (rudra A100 80 GB, 8192 envs, up to 3000 iterations, 6 h limit each)
| Job | Settings on top of r8's round 4 settings |
|---|---|
| x-gate | commands up to 4.5 m/s, wheel cap C1, wheel reserve 1.0 (u0 0.70), leg reserve 0.3, relative tracking 2.0, lane 0.1, vy 0.3, wz 0.5, farm grounds (flat 0.5, grass 1.5 cm 0.2, bumps 5 cm 0.2, bumps 10 cm 0.1) |
| x-gate-c2 | x-gate with wheel cap C2 (cap sensitivity) |
| x-gate-flat | x-gate on round 4's ground (flat 0.7, rough 0.3): what the farm grounds cost or give |
| s-f11 | r8's 6-8 m/s commands, CPG frequency x1.1, no gate terms |
| s-f12 | CPG frequency x1.2 (the flight-phase gait) |
| s-f12-loose | s-f12 with gait weight 0.5 |

Added weights are about a tenth of round 5's (relative tracking 20 -> 2, lane 0.5 -> 0.1, leg torque 1.0 -> 0.3).
Stop-loss (kaggle_supervisor.collapse): mean reward negative for 100 iterations after iteration 150, or mean episode
length under 375 steps; it would have stopped round 5's gate/x1 at iteration 150. Checkpoints every 100 judged in
MuJoCo, every 300 by xfarm (dash_standing, top_speed_fine, cmd_sweep_flat), full suite on the best.
Selection: family X by the xfarm rank (gate, max reliable speed, dash); family S by 100 m time with no fall or contact.

## New switches (default off, r8's setup unchanged)
- DARK_WHEEL_CLIP (env_cfgs.py): wheel velocity target cap, exported into deploy.yaml.
- DARK_TERRAINS (launch_env_cfg.py): JSON shares of flat, random_rough, grass, bumps5, bumps10.
- plan.json stop_len (kaggle_supervisor.py): episode length floor for the stop-loss.

## Not covered
The xfarm start falls and yaw drift (cause unknown; r8's dash step logs are the next thing to read). The leg model is
sagittal statics plus swing inertia: no flight-phase pitch, landing impact, slip or drag; resolution ~0.1-0.2 m/s.

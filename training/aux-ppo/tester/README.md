# Interactive tester

```bash
cd tester
python play.py                                       # shipped policy (release/stageA/final.pt), flat lane
python play.py --policy ../release/stageA/final.pt --lane field
python check.py                                      # headless sanity checks
python sweep.py ../release/stageA/final.pt           # robustness sweep (about 3.5 min)
```

The physics and controller are the **official evaluator's**: the official robot model with full collisions and
cylinder wheels, dt 0.5 ms, RK4, PD at every physics step, DC-motor clip, and gains from the policy's own
`deploy.yaml`. Checked: a 100-iteration policy at vx 1/2 gives 0.972 / 1.591 m/s in both this tester and
the official evaluator script. It runs on CPU at about 2x real time, so it doesn't disturb GPU training.
The robot model must be found: put the official repo in a sibling folder named `dark`, or set `ROBOT_XML` (or `ROBOT_ROOT`).

## Lanes (pick one = teleport, nothing recompiles)

| lane | contents |
|---|---|
| flat | plane, loops forever |
| rough | heightfield 0–5 cm |
| curbs | full-width curbs 3/5/7/8/10/12 cm every 6 m + two 10 cm platforms |
| bumps | rounded speed bumps 4–10 cm every 5 m |
| slope | 8° up, plateau, 8° down |
| field | green "football field" with 35 random 3–10 cm obstacles |

Yellow lines mark every 10 m.

## Controls

- **Command:** sliders, buttons 1/2/3/3.4 m/s, or the keyboard (works in either window):
  `W`/`S` (or `↑`/`↓`) vx ±0.25 · `A`/`D` (or `←`/`→`) yaw ±0.25, A = turn left · `Q`/`E` (or `,`/`.`) vy ±0.1,
  Q = strafe left · `Space` or `X` zero · `Backspace` reset · `Enter` drop obstacle.
  Each press is one step, so tap W repeatedly (or hold it in the panel window, which auto-repeats).
  MuJoCo's viewer also binds some of these letters to render toggles; the tester undoes those automatically.
- **Drop obstacle ahead:** a box of the chosen height, depth and width, placed across the path in front of the robot (8 in a pool, recycled).
- **Push:** a force of the chosen size for 0.1 s, left/right/front/back relative to the heading.
- **Ground:** wheel friction μ; *patchy friction* scales μ by 0.5–1.0 in 2 m patches by position;
  *softness* = wheel contact solref time constant (official 0.02, higher = softer and sinks more);
  *rolling resistance* = torque −Crr·r·N·tanh(ω) on each wheel (grass ≈ 0.05).
- **Payload:** added base mass and COM offset, applied live.
- **Simulation:** slow motion, pause, chase camera, auto-reset after a fall or lane end, CSV recording
  (`recordings/`), and **Load policy / Latest** to hot-swap checkpoints while training runs.

The panel shows the commanded vs true vs **estimator** velocity. The estimator readout appears when the
matching `model_<it>.pt` is next to the policy. Watch it on low friction: the estimator reads wheel spin as
speed, which shows exactly when the policy's velocity sense breaks.

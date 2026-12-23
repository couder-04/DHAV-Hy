# Model card: combined_v1 (`model.pt`)

A single self-contained TorchScript policy for the 16-DoF wheeled-legged quadruped. Each leg has hip, thigh and calf
position-PD joints plus a velocity-controlled wheel. It runs at 50 Hz, and nothing is imported at runtime.

It combines two policies:
* **Below ~3 m/s:** the robust base of `merged_v3` (standing, rolling, turning, sideways stepping, push recovery,
  0–10 kg payload).
* **Above:** a high-speed **trot** network from a multi-gear hybrid-gait stack (rolling / mid-speed / gallop gears with
  their own governors).

A deterministic router inside the file chooses who drives.

| file | contents |
|---|---|
| `model.pt` | the policy (16.6 MB) |
| (backup) | build a base-only copy with `scripts/merged/combo_configure.py model.pt base_only.pt --fast off` |
| `deploy.yaml` | observation layout (10 frames, term-major), **PD gains**, scales, clips, command ranges |
| `action.yaml` | action space: joint order, position / velocity mapping, scales, offsets, clips, PD gains |


## Must-know before deploying

1. **Use the PD gains in `deploy.yaml`:** leg kp 40, **kd 1.15 / 0.2 / 0.05** (hip / thigh / calf), wheel kd 0.9.
   * The fast network's trot only starts with its low leg damping. With kd 1.0 it rolls at about 2.5 m/s and never
     shifts up.
   * The base network was trained with kd 1.0. The file compensates it: leg targets move by (1.0 − kd_file)·dq/kp, so
     the base feels kd 1.0, and its wheel error is rescaled to emulate kd 0.5.
2. **Stand still for 2–3 s after start-up.** The fast network calibrates its gyro bias and IMU tilt while standing.
3. **Command range:** vx −0.5 … 8 m/s, vy ±0.5, wz ±1. Full stick = 8. Internally the fast network is capped at
   7.9 m/s, below its 8 m/s gallop gear, which self-collides in our tests.
4. **Payload:** an estimated payload of ≥ ~3 kg keeps the robot on the base (≤ ~2.7 m/s). Hand-backs while braking with
   3–5 kg fell before this block.
5. **Inference:** 4.7 ms per step on one desktop CPU core, idle (merged_v3: 2.3 ms).
   * Estimated **~14–25 ms on a Raspberry Pi 5** and ~37–55 ms on a Pi 4.
   * Compute time adds to the control latency (validated up to 30 ms total) and must fit the 20 ms period.
   * **Measure on the robot's computer with `pi_benchmark.py`** (scripts/deploy). If p99 > ~12 ms, use merged_v3.
6. **No stairs.** Approach steps and ≥ 8 cm obstacles at ≤ 3 m/s.

## Interface

* **Input:** `(1, 600)` = 10 frames × 60, term-major, oldest frame first. The terms are:

  | term | dims | scale |
  |---|---|---|
  | velocity command (vx, vy, wz) | 3 | — |
  | base angular velocity | 3 | × 0.25 |
  | projected gravity | 3 | — |
  | joint positions − default (wheels 0) | 16 | — |
  | joint velocities | 16 | × 0.05 |
  | last action | 16 | — |
  | pose command | 3 | zeros |

* **Output:** `(1, 16)`. Legs: `q_target = default + scale·a` with scales 0.125 / 0.25 / 0.25. Wheels: `w_target = 5·a`,
  clipped to ±60 rad/s.
* **Stateful:** router mode, cross-fade, action histories, and the fast network's calibration and gear state. It resets
  itself when the last-action input is all zero.

## How the router works

```
obs (600) ─┬─► BASE (merged_v3 router, its old sprint disabled; damping-compensated)   ─┐
           └─► FAST (newest 6 frames; its own command, clipped to 7.9 m/s)          ─┴─► 5-step cross-fade ─► action
```

* **Both networks run every step.** Each sees **its own raw outputs** as its last-action history while it drives (the
  applied action otherwise), so neither network's damping compensation ever shows up in the other's history.
* **Base → fast:** the operator asks ≥ 3.2 m/s with |vy| < 0.15 and |wz| < 0.6, measured speed is ≥ 2.4 m/s, tilt is
  < 10°, and no payload is estimated, held for 5 steps.
* **Fast → base:**
  * the operator asks < 3 m/s; reverse and strong sideways commands mean "stop first";
  * the fast gearbox is back in its rolling gear;
  * it has **finished braking**: rim speed within 0.4 m/s of the command, tilt < 8°, held for 10 steps;
  * after 2.4 s it hands back regardless, inside the fast network's 3.5 s "recently fast" window, before its low-speed
    stair mode could engage.
* **While the fast network drives,** the base is shown the real speed as its command, so its slew matches at take-over.
* **Cool-down:** 5 s after a stall hand-back (the fast network never left rolling).

## Measured performance

Tests ran in a CPU MuJoCo evaluator (0.5 ms RK4, organisers' robot model and contact, sensor noise). "Real curve" = the
organisers' measured leg torque–speed curve (median, and a pessimistic case: 85 % torque, braking 60 %).

Speed:

| | combined_v1 | merged_v3 |
|---|---|---|
| sprint, real curve, 20 / 30 ms delay | **~6.2–6.3 / ~5.1 m/s** | 4.8–4.9 / 4.4–4.5 |
| organisers' evaluator, 6 m/s command, flat / uneven | **6.05 / 6.18 m/s** | 5.09 / 5.06 |
| 100 m flat-out (real curve, 0 / 20 ms) | **19.8 / 21.7 s** | 23.2 s / not reached in 20 s |

Speed quality below 3 m/s (organisers' evaluator): tracking error 0.037, the same smoothness, pitch and roll as merged_v3.

Robustness:

| test | combined_v1 | merged_v3 |
|---|---|---|
| deployability checks (314), nominal | 293 pass, 0 falls | 299 pass, 0 falls |
| release gate, 5 hardware corners | **0 falls in every corner** | 0 falls |
| 108-run stress suite (motor models, 0–30 ms, friction 0.6, 3–5 cm bumps, 5 / 10 kg, no standstill start) | **0 falls in spec**; 1 / 8 at 40–50 ms | 0 in spec; 2 / 8 at 40–50 ms |
| braking / speed-change battery (54 runs, 0–5 kg) | **0 / 54** | – |
| 100 m, turns, slalom, sideways, arming while turning, reverse after a sprint | **0 falls** | 0 falls |
| independent field course (random 100 m courses, friction patches, grass bumps, 5–10 cm obstacles, 250 N push in every dash, 10 kg with shifted CoM in half, 4 × 250 N standing pushes; 120 runs) | **0 / 120 falls, 0 lane exits**, 100 m median 26.8 s | 2 / 120 falls, 10 lane exits |
| randomised track tool (delays, IMU bias / tilt, motor / gain / mass errors), 13 tracks × 2 profiles | falls only on stairs (excluded) and once on an 8 cm step + ramp at ~5.6 m/s | stairs only |

The release gate, suite and high-speed results were measured on the same build with a 4.0 payload threshold; this file
uses 3.0. The braking battery and the field course used this exact file.

## Known limitations

* **Hip pushes while sprinting:** a sideways hip push of ≥ 200 N at 5–6 m/s tips it over (the fast network itself:
  5 / 6 falls alone). ~150 N is survived. CoM pushes at speed and every push below 3 m/s are as robust as merged_v3
  (which survives ~200 N at a hip at speed).
* **Turning-while-moving start at 2 m/s:** the base under the compensated gains starts jerkily (peak joint acceleration
  ~104 rad/s² against the 40 limit).
* **60 ms delay:** quality degrades (more hip splay and roll), but no falls.
* **Sideways / in-place yaw tracking:** about 45 % / 55 % of the command, as in merged_v3.

**Fallback:** `merged_v3` (official gains, 0 falls in every in-spec test, ~4.5–5 m/s sprint).

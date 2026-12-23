# Model card: combined_v2 (`final.pt`)

A single self-contained TorchScript policy for the 16-DoF wheeled-legged quadruped. Each leg has hip, thigh, and calf
position-PD joints plus a velocity-controlled wheel. It runs at 50 Hz, and nothing is imported at runtime.

It combines two policies:
* **Below ~3 m/s:** a robust rolling/stepping base policy (standing, rolling, turning, sideways stepping, push recovery,
  0–10 kg payload).
* **Above ~3 m/s:** a high-speed **trot** network from a multi-gear hybrid-gait stack (rolling / mid-speed / gallop gears
  with internal governors).

A deterministic router inside the file chooses which branch drives.

| file | contents |
|---|---|
| `final.pt` | the combined policy (identity-stripped TorchScript) |
| `final_weights.pt` | `state_dict` weights and buffers of `final.pt` (`OrderedDict`, 386 tensors) |
| `deploy.yaml` | observation layout (10 frames, term-major), **PD gains**, scales, clips, command ranges |
| `agent.yaml` | action space: joint order, position / velocity mapping, scales, offsets, clips, PD gains |
| `MODEL_CARD.md` | interface, router parameters, and measured evaluation summary |

## Must-know before deploying

1. **Use the PD gains in `deploy.yaml`:** leg `kp = 40.0`, **`kd = 1.15 / 0.2 / 0.05`** (hip / thigh / calf), wheel `kd = 0.9`.
   * The fast network's trot requires low leg damping to engage. Under `kd = 1.0`, it rolls at ~2.5 m/s and does not shift up.
   * The base network was trained with `kd = 1.0` (legs) and `kd = 0.5` (wheels). The router wrapper compensates the base
     branch online: leg targets shift by `(kd_file - kd_trained) * dq / kp`, and wheel targets rescale by `0.5 / 0.9`,
     while each branch sees its own uncompensated action history.
2. **Stand still for 2–3 s after start-up.** The fast network calibrates its gyro bias and IMU tilt while standing.
3. **Command range:** `vx` in `[-0.5, 8.0]` m/s, `vy` in `[-0.5, 0.5]` m/s, `wz` in `[-1.0, 1.0]` rad/s. Internally the fast
   network is capped at `7.9` m/s (`HG_VMAX = 7.9`), below its 8 m/s gallop gear.
4. **Payload:** an estimated payload of `>= 3.0` (`PL_MAX = 3.0`) keeps the robot on the validated base branch (`<= ~2.7` m/s),
   preventing loaded braking hand-backs at high speed.
5. **Control latency:** validated in simulation up to 30 ms total actuation latency (`0–30 ms`). Verify on-robot inference
   latency fits well within the 20 ms (50 Hz) control period.
6. **No stairs:** approach steps and `>= 8 cm` obstacles at `<= 3` m/s.

## Interface

* **Input:** `(1, 600)` = 10 frames × 60, term-major, oldest frame first (`history_layout: term_major_oldest_first`).

  | term | dims | scale |
  |---|---|---|
  | velocity command (`vx`, `vy`, `wz`) | 3 | — |
  | base angular velocity | 3 | × 0.25 |
  | projected gravity | 3 | — |
  | joint positions − default (wheels zeroed) | 16 | — |
  | joint velocities | 16 | × 0.05 |
  | last action | 16 | — |
  | pose command | 3 | zeros |

* **Output:** `(1, 16)` in `FL, FR, RL, RR` × `(hip, thigh, calf, wheel)` order:
  * Legs (position PD): `q_target = default + scale * a`, scales `[0.125, 0.25, 0.25]`
  * Wheels (velocity PD): `w_target = clip(5.0 * a, -60.0, 60.0)` rad/s
* **Stateful:** router mode, 5-step cross-fade weight, per-branch action histories, cool-down timers, and the fast
  network's calibration and gear state. State resets automatically when the newest `last_action` frame is all zeros.

## How the router works (`v2`)

```
obs (600) ─┬─► BASE (base router with internal sprint disabled; damping-compensated) ─┐
           └─► FAST (newest 6 frames; vx clipped to 7.9 m/s, 45 rad/s wheel clip)   ─┴─► 5-step cross-fade ─► action
```

* **Both branches execute every step** and maintain their own native `last_action` histories.
* **Base → Fast (`arm`):** `vx >= 3.2` m/s (`REQ_V`), `|vy| < 0.15`, `|wz| < 0.6`, measured speed `>= 2.4` m/s (`ARM_V`),
  tilt `< 10°` (`ARM_TILT`), and payload below `PL_MAX = 3.0`, held for 5 steps (`ARM_STEPS`).
* **Fast → Base (`back`):**
  * operator asks `< 3.0` m/s (`BACK_CMD`), or reverse (`vx < 0`) / strong lateral (`|vy| >= 0.3`) triggers stop-first braking;
  * fast branch is back in its rolling gear, `tilt < 8°` (`BACK_TILT`), minimum slowing window `BACK_MIN = 90` steps
    (1.8 s) has elapsed so braking finishes cleanly, and either wheel rim speed is within `0.4` m/s (`BACK_TOL`) of the
    command or `BACK_MAXWAIT = 120` steps (2.4 s) is reached; held for 10 steps (`BACK_STEPS`);
  * or stall fallback (`STALL_STEPS = 200` when `v_rim <= 2.7` m/s outside a requested slow-down), followed by a
    `COOL_STEPS = 250` (5 s) re-arm cool-down.
* **v2 improvements over v1:** adds `BACK_MIN = 90` steps before hand-back (prevents premature hand-backs when hard braking
  from 6–8 m/s locks/skids the wheels and under-reads rim speed), suppresses false stall triggers during requested stops,
  and lowers `PL_MAX` to `3.0`.

## Measured validation (`combined_v2`)

Evaluated in CPU MuJoCo (0.5 ms RK4, `dhav1w` model, DC motor torque-speed curves, sensor noise):

* **108-run stress suite** (`official`, `derated_mild`, `derated`, `org_p50`, `org_p85_brk60` at 0/20/30 ms delay; `mu = 0.6`;
  3 cm & 5 cm bumps; 5 kg & 10 kg payload; no-standstill starts; 40–50 ms out-of-spec delays):
  * **0 / 100 falls** across all in-spec runs (`0–30 ms` delay, all motor profiles, bumps, friction, payload).
  * **1 / 8 falls** only at out-of-spec delay (`delay|d40|go_stop`).
* **Braking & speed-change battery (54 runs, 0–5 kg):** **0 / 54 falls**, **0 self-contacts**.
* **Fast-regime tests (49 runs):**
  * **0 / 9 falls** on 100 m dashes (`org_p50`: **19.8 s** / peak `7.23` m/s at 0 ms, **21.68 s** / peak `6.31` m/s at 20 ms;
    `official`: **21.28 s** at 0 ms, **22.84 s** at 20 ms; `org_p85_brk60`: **22.54 s** at 0 ms).
  * **0 / 10 falls** on high-speed turns (`0.3` / `0.5` rad/s), slalom, `vy = 0.2`, arming while turning, and reverse-mid-sprint.
* **Domain-randomized robustness sweeps (paired vs `v1`):**
  * Edge sweeps: **13 / 342 falls** (improved from `19 / 342` in `v1`; zero new failures, 6 edge cases fixed).
  * Random world sweeps: **23 / 600 falls** (improved from `24 / 600` in `v1`).
* **Slope, payload, and push stress cases (`org_p50`, clean):**
  * **0 falls** on 0°, 15°, and 25° slopes (`vx` `-1..11`), 10 kg CoM-shifted payload (`vx` `-1..11`), 150 N CoM/hip pushes at 5 m/s,
    and 250 N CoM push at 5 m/s.
  * Slopes: standstill holds on 15° and 25°; it climbs 15° at ~2.1 m/s for any forward command; on 25° it does **not** climb
    (forward commands slide back without falling).

## Known limitations

* **Sideways hip pushes while sprinting:** a `200–250 N` lateral push directly on a hip while sprinting at `5–6` m/s can tip
  the robot (in the fast-test push battery: 9 / 28 push cases fell at 20–30 ms delay; CoM pushes at 5 m/s and all pushes
  on the base branch below 3 m/s survive).
* **No stairs / high steps at sprint speed:** approach curbs/obstacles at `<= 3` m/s.
* **Turning while moving is weak:** the base branch turns at ~27–30 % of the commanded yaw rate at 1–2 m/s and ~10–18 % at
  3 m/s (saturates near 0.17 rad/s, i.e. a ~12 m turning radius at 2 m/s). In-place turning reaches ~69 %; sideways ~32 %.
* **Speed overshoot at 4–6 m/s:** the fast branch runs faster than commanded on the measured motor curve without delay
  (cmd 4 / 5 / 6 -> ~5.1 / 6.3 / 6.9 m/s); with 20 ms delay it is close to the command. Full stick tops out at ~7.3 m/s.
  Below 3 m/s tracking is within ~1–6 %.
* **Payload estimate drift:** after long runs the empty robot's payload estimate can rise above `PL_MAX = 3.0`, which keeps
  it on the base branch (~2.8 m/s) for the rest of the run. This fails safe (no fall), but the sprint is unavailable.
* **Brief self-contact at speed with delay:** with 20–30 ms actuation delay, a few runs show short self-contacts (a few to
  ~70 policy steps, no fall) while sprinting, mostly during hip pushes. Clean (0 ms) runs show none.
* **Sloped sprints:** sprinting on an 8° side slope or 10° downhill with 20 ms delay brought a knee to within ~1 cm of the
  ground in single runs (no fall, no contact). Prefer <= 3 m/s on slopes steeper than ~7°.

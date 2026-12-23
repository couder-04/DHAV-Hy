# Review: s2r_main (owner Sai), main branch of sim2real-or-real2sim, read-only, 29 Nov

Reviewer: Claude (Opus). Repo copy: `scratchpad/s4_clean/s2r_main` (no `.git`). Brief comparison with the beta8
branch copy `scratchpad/s4_clean/s2r_beta8` at the end of section 8 (Codex reviews beta8 in full).

The repo has only 6 files: `README.md`, `NOTES.md`, `deploy.yaml`, `final.pt`, `final_fast.pt`, `rpi_bench.py`.
There is **no training, environment, reward, build or evaluation code** in it. So everything about the deployed graph
below comes from reading the TorchScript itself (FACT), and everything about training and tests is CLAIM.

"TS:n" = line n of the code dump of `final.pt` made read-only with `torch.jit.load(...).code` for every submodule
(dump in the session scratchpad: `s4dump/s2r_main_final.pt/code.txt`; scalar settings read with
`module._c.getattr`, script `s4tools/scalars.py`).

Labels: **FACT** = seen in code, config or a run I did. **CLAIM** = only in README / NOTES. **GUESS** = my inference.

---

## 1. Summary

- FACT: `final.pt` is a 6-frame (360 inputs) TorchScript that wraps **two** MLP networks (low-speed and dash, each
  420-512-256-128-16, ELU, 381,840 parameters each, 763,680 total) and about 1,300 lines of hand-written state machine:
  CPG gait generators, a speed switch with a 1.5 s blend, a yaw/heading controller, slope, bump, roll, payload and
  dash-ramp detectors, command rewriting, a stand/brake logic and torque-limit projection.
- FACT: `final_fast.pt` is a frozen version with 0 named parameters; on 600 random calls I measured a max absolute
  output difference of 3.7e-6 versus `final.pt` (CLAIM in README `README.md:7`: 4e-6 — consistent).
- CLAIM: README calls it "beta6" (`README.md:1`): suite gate PASS score 63.3, robust speed 1.61 m/s, 100 m standing
  dash median 17.2 s, about 7 % falls in 400 random runs, all in the stop after 100 m (`README.md:22-30`).
- FACT: none of these numbers can be checked: no logs, no test scripts, no source code are in the repo. The build commands
  in `NOTES.md:8-15` call `scripts/build_switch.py`, `scripts/wrap_yawfix.py`, `scripts/wrap_lane_h.py` and
  `search_eval/...` directories that are not in the repo.
- FACT: the speed switch between two networks (TS:1694-1801) is policy switching during a run. Under the rules in our
  review brief ("NOT allowed: switching policies during a run") this is a rule risk. See section 8.
- FACT (probe I ran): a smooth 2 m/s^2 command ramp to 3.5 m/s that then holds at 3.5 makes the wrapper latch
  `dash_ramp` at 3.44 m/s, rewrite the command to >= 5.15 m/s and hand over to the dash network (fast_weight 1.0 by
  t = 3.5 s). The robot is then driven well above the stick command (section 9, bug B1).

## 2. Map of the repo

| File | Role |
|---|---|
| `final_fast.pt` | CLAIM deploy this (`README.md:7`). Frozen copy of `final.pt` (FACT: same outputs to 3.7e-6). |
| `final.pt` | the scripted build (FACT: readable code, 763,680 parameters) |
| `deploy.yaml` | contract: joint order, scales, gains, obs list, `history_size: 6`, `vx_max: 8.0`, gait parameters (FACT `deploy.yaml:1-364`) |
| `rpi_bench.py` | timing script, 1 thread, 1,200 random inputs, drops first 200 (FACT `rpi_bench.py:5-18`); I checked the input width logic works (root attribute `history` = 6 -> 360 inputs) |
| `README.md`, `NOTES.md` | claims and build recipe |

Which files build / train / evaluate it: not found in the repo. Checkpoints: only the two `.pt` files; source networks
are named `search_eval/measured/low_drl999` and `f3kd1tuned` (`NOTES.md:3,9`), not in the repo.

## 3. Deployed inference graph (FACT from the TorchScript)

Input `[1, 360]`, term-major, oldest first, 6 frames (`deploy.yaml:246-313`; indices confirmed by the module
settings `cmd_newest=15`, `gyro_newest=33`, `grav_newest=51`, `q_start=134`, `dq_start=230`, `last_action_start=246`):
| Block | Indices | Scale (deploy.yaml) |
|---|---|---|
| velocity command vx, vy, wz | 0-17 | none (`deploy.yaml:247-253`) |
| base angular velocity | 18-35 | x0.25 (`deploy.yaml:254-263`) |
| projected gravity | 36-53 | none |
| joint position rel. default (wheels zeroed) | 54-149 | none |
| joint velocity | 150-245 | x0.05 |
| last action | 246-341 | none |
| base-pose command | 342-359 | none (all ranges 0, `deploy.yaml:315-325`) |

Any other batch size or width raises `ValueError` (TS:1697-1709). All logic uses Python floats and branches on the
first row, so batch must be 1.

Call order: `LaneHWrapper` (root, TS:1-1273) -> `WheelYawControl` (TS:1274-1693) -> `SpeedSwitch` (TS:1694-1815) ->
{`CommandRemap` (TS:1816-1879) -> `ResettableTorqueClamp` (TS:1880-1987) -> `GaitPolicy` low (TS:1988-2391)} and
`T22GaitPolicy` fast (TS:2392-3285). Both networks run on every tick (TS:1752-1755).

Step by step:
1. **Reset**: root resets all state when all 96 last-action values are exactly 0 (TS:5-9). `CommandRemap` also resets the
   low path when the newest 16 last-action values are exactly 0 (TS:1819-1824). GaitPolicy re-initialises its CPG state on
   the next call (`reset` sets `theta` empty, TS:2208-2211, `_init_state` TS:1993-1995).
2. **Root estimates** (TS:76-140): wheel-odometry speed `v_est = mean(wheel dq) x 0.086`; wheel spread; yaw rate
   `-(wy gy + wz gz)/max(0.25, gy^2+gz^2)`; filtered gravity x (`alpha_gx` 0.0476).
3. **Root detectors** (each with hold timers; values from `module._c.getattr`):
   - dash ramp: straight command (|vy|, |wz| < 0.05), command rising 0.02-0.06 m/s per tick, vx > 0.1, for
     `ramp_confirm_ticks` 45 ticks, and vx >= `ramp_trigger_vx` 3.4 -> `dash_ramp = True` (TS:146-189); cleared only when
     vx < 1.0.
   - incline: vx >= 0.5, |wz| < 0.15, |wy| < 2.5, filtered gx < -0.055 for 0.2 s; exit gx > -0.02 for 0.3 s (TS:196-260).
   - roll: |e_roll| > 2.2 with |gy| > 0.14, or |gy| > 0.24, hold 0.3 s (TS:262-320).
   - rough: |wy| > 3.2 or |wx| > 1.8 or |gy| > 0.14 or wheel spread > 10 rad/s, hold 0.2 s (TS:321-340).
   - bump: 1.4 <= vx <= 2.6 straight, and (|wy| or |wx| > 0.9 or v_est < 0.88 vx) for 0.08 s, hold 0.8 s (TS:400-440).
   - payload: while standing quietly (stand blend >= 0.75, |wx|+|wy| < 0.8) for 0.2 s, mean knee PD torque > 8.5 N m ->
     `load_detected = True` (TS:860-895). Never cleared except by reset.
4. **Command rewriting** (all 6 frames of the command history are overwritten, TS:540-700):
   - `dash_fast` (dash ramp, or straight and vx >= 4.35 with no load and no roll): vx history clamped from below to
     `early_handoff_target` 5.15 m/s (`full_stick_target` = 0) (TS:604-628).
   - payload ramp: with load detected and a step from < 0.2 to >= 2.5 m/s, vx is rate-limited at 2.4 m/s^2 (TS:540-575).
   - roll hold: vx history capped at 2 m/s (TS:630-650). Slope: vx raised by up to 0.75 m/s (cap 3.0). Bump: raised by
     up to 0.85 m/s (cap 3.1) (TS:655-735).
   - heading hold: PD on integrated heading and lateral error added to the wz command (slope, bump, or flat lane
     3.4-3.55 m/s), clipped to +-0.25 to +-0.3 rad/s (TS:740-800).
5. **WheelYawControl** (TS:1274-1564), active when vx > 3.5 and |wz| >= 0.02: PI yaw-rate loop (kp 28, ki 100, feed-forward
   10, trim limit 24) as a differential wheel trim (`wheel_direction` +-0.2 per wheel), scales the yaw command seen by the
   networks, and **subtracts its own trim history from the last-action observation** (`hide_trim`, TS:1434-1443), so the
   networks never see the wrapper's correction. It also adds hip foot-steering from the CPG phase.
6. **SpeedSwitch** (TS:1694-1801): select fast when the (rewritten) command >= 5.0 for `handoff_steps` 15 ticks (0.3 s);
   return to low when it drops to <= 4.5. Linear blend of the two action vectors over `blend_steps` 75 ticks (1.5 s) in
   both directions. No hysteresis on the blend restart besides the 4.5/5.0 gap.
7. **Low path**: `CommandRemap` (TS:1828-1873) maps the desired vx through a 35-point table (desired speed 0..3.564 ->
   command 0..5.0; e.g. desired 3.0 -> about 2.75, anything >= 3.564 -> 5.0). `GaitPolicy` (TS:1988-2206): subtracts its
   own feed-forward history from the last-action obs, remaps vx (`cmd_k` 1.0, cap 8.0), **clamps vy and wz to +-0.5**
   (`vy_max` = `wz_max` = 0.5, TS:2078-2100), replaces the wz command history with a heading-hold output (`yaw_k` 1.0),
   appends a 6 x 10 gait-feature history (360 + 60 = 420 inputs), runs the MLP, adds the CPG feed-forward leg and wheel
   targets, clamps hips (adduct 0.2, abduct 0.5 rad).
8. **Fast path**: `T22GaitPolicy` (TS:2392-2778): same structure; vx above 4.0 remapped as 4 + 1.2(v-4), capped at 6.01
   for the actor and 6.53 for the CPG (TS:2933-2973, 3190-3221); **thigh and calf position errors are scaled up to emulate
   kp 44.8 and 50.6 instead of 40** between v_ref 4.0 and 5.2 m/s (TS:2590-2640).
9. **Stand / brake** (TS:806-990): when the stick is idle (all |cmd| < 0.05) and v_est < 0.35 and idle time >=
   0.5 x recent max command, blend toward a stand target `-0.6 q_rel` at 1/6 per tick. While idle but still moving:
   calf action clamped >= -1.8, hips halved, legs pulled 25 % to stand if |gx| > 0.16. Wheel brake: wheel target kept
   within dq +- 5 rad/s (2.5 N m / kd 0.5) (TS:998-1040).
10. **Torque projection** (root TS:1040-1145; also TS:1913-1987, 1595-1669): every target is clipped so that the predicted
    PD torque stays within 0.85 (0.76-0.77 in rough/rest modes) of a torque limit. Legs use a "measured" curve
    `min(38.71, 53.34 - 0.9759 w - 0.04997 w^2) x meas_t` with w = meas_s |dq| (meas_t = meas_s = 2 for calves), wheels
    the 14 N m DC line with a 90 rad/s corner. A "burst" counter allows 3 ticks above 0.79 of the limit, then 2 ticks of rest.
11. Output: 16 actions in the standard contract (`deploy.yaml:36-124`): legs default + scale x a (0.125 / 0.25 / 0.25),
    wheels 5 x a, clip +-45 rad/s; `WheelYawControl` clamps wheel actions to +-9 (= +-45 rad/s).

State kept between calls (FACT, from the `reset` methods TS:1147-1185, 1566-1575, 1803-1815, 2208-2211, 2780-2783):
about 40 scalars and buffers (CPG phase, amplitude, speed reference, latch, heading integrators, trim history, all
detector timers, payload flag, burst/rest counters, blend weight). `deploy.yaml:336-337` declares it stateful.

## 4. Training

Not found in the repo. CLAIM only: low network is "an RL (PPO) policy ... fine-tuned from our part_train C_full_s2
base, with our measured motor curve and motor/gain/latency randomisation" (`README.md:16`); dash gait is "a tuned rhythm
generator (19 parameters)" with a learned residual network (`README.md:17`; FACT: the fast module contains an MLP of the
same size). No algorithm settings, no critic, no simulator settings, no seeds.
FACT from the graph only: both networks take 420 inputs (360 obs + 60 gait features) and output 16; no obs normaliser
is visible in the code (inputs go straight into `actor.0`).

## 5. Rewards

Not found in the repo. No reward terms can be listed. Fights, gaming and scale cannot be judged.

## 6. Domain randomisation and curriculum

Not found in the repo. CLAIM only: test randomisation "friction 0.3-1.0, payload -2 to +5 kg, motors 85-100 %, 0 or 5 ms
extra delay" (`README.md:27`) and "measured motor curve and motor/gain/latency randomisation" for training
(`README.md:16`). Training ranges for payload with CoM shift, 250 N push, soft ground and friction are not stated.
The payload range tested (-2..+5 kg) is below the required >= 10 kg; NOTES says the build falls at +4 and +5 kg in the
stress audit (`NOTES.md:19`) and passes +10 kg once (`NOTES.md:19`).

## 7. Evaluation evidence

All CLAIM (no logs, no scripts in the repo):
- Suite v1.2.2: gate PASS, score 63.3 (README) / 63.149 (`NOTES.md:26`) / 63.294 for `final_fast.pt` (`NOTES.md:38`),
  robust speed 1.61 m/s, max reliable speed 3.5 m/s, **falls 7** (`NOTES.md:26,38`), self-collision "1.0".
  A gate PASS with 7 falls does not meet our zero-falls rule.
- 100 m standing dash: median 17.2 s (`README.md:26`), 16.7-17.3 s (`NOTES.md:21`). Sample sizes not given for the median.
- Falls: about 7 % of 400 runs (`README.md:27`); 2/51 in the physics audit (`NOTES.md:17`); 5/48 for `final_fast.pt` vs
  2/48 for `final.pt` (`NOTES.md:35`), explained as "sim chaos". Grippy ground (mu > 0.7) 12-13 % falls (`NOTES.md:42`).
  All falls are reported in the stop after the dash.
- Latency: README 2.2 ms mean / 3.8 ms p99 for `final_fast.pt` on one laptop core (`README.md:30`); NOTES 4.9 / 10.8 ms
  "under load" (`NOTES.md:36`). Not measured on the Pi (`NOTES.md:23`).
- Organiser actuator settings: deploy.yaml lists organiser gains and limits (`deploy.yaml:143-245`), but the README
  says tests used "real wheel spec (40 N m, 40 rad/s)" in place of the simulator's 14 N m (`README.md:26,46`). So the
  dash numbers are at a non-organiser wheel model (CLAIM).
- FACT (my run): `final_fast.pt` vs `final.pt` max abs output difference 3.7e-6 over 600 calls (3 episodes, random
  observations with a ramped vx command). This supports the "same policy" claim on random inputs only.

## 8. Rule check

- **Single policy vs switching** (FACT): two learned networks, both evaluated each tick, selected by the commanded speed
  (>= 5.0 for 0.3 s on, <= 4.5 off) with a 1.5 s action blend (TS:1715-1801). Under our brief's rule "switching policies
  during a run is not allowed", this is a direct risk. NOTE: the beta8 branch quotes an organiser rule that allows
  "multiple networks with switching, hand-written rules ... ONE TorchScript file" (`s2r_beta8/beta8/NOTES.md:5`).
  The two statements conflict; the team must confirm with the organisers which applies.
- **Gains** (FACT): the fast path emulates higher leg gains (kp 44.8 thigh, 50.6 calf) by scaling position errors
  (TS:2590-2640). The real controller gains stay at 40, so the interface is unchanged, but it is effectively a gain change
  done through the targets. Rule risk: low to medium (GUESS).
- **Detecting the evaluation** (GUESS, risk): the dash-ramp detector (TS:146-189) recognises one command shape (a
  straight, smooth 1-3 m/s^2 ramp lasting >= 0.9 s up to >= 3.4 m/s) and then changes behaviour (forces >= 5.15 m/s
  and the dash gait). The payload detector reads knee torque at rest and changes the heading and ramp logic. These are
  proprioceptive and could be argued as "estimation", but the dash-ramp trigger looks tuned to a test script's ramp, not
  to the physics. It also overrides the pilot's command.
- **Reproducibility** (FACT): cannot be rebuilt from this repo: no source networks, no build scripts, no training code,
  no configs, no seeds, no logs. `NOTES.md:8-15` lists the build commands of scripts that are not present.
- **External code / licences**: not stated anywhere in the repo (no LICENSE, no paper list). Not found in the repo.

Brief comparison with beta8 (FACT from `s2r_beta8/beta8/MODEL_CARD.md`, `NOTES.md`, `BUILD.sh`; Codex reviews it fully):
- beta8 takes 25 frames (1500 inputs) instead of 6 (360) (`beta8/MODEL_CARD.md:6`) and has three networks: team RMA
  r10k driving net, a stair net, and the dash gait (`beta8/MODEL_CARD.md:13-15`).
- beta8 switches to the dash at 3.3 m/s and back below 3.0 with 0.3 s in / 1.5 s out blends (`beta8/BUILD.sh:10`), versus
  main's 5.0 / 4.5 with 1.5 s both ways. beta8 adds stair mode on pitch > 7 deg for 1 s (`beta8/MODEL_CARD.md:20`) and
  rate-limits the command (accel 5, decel 3 m/s^2, `beta8/BUILD.sh:12`).
- beta8 ships `BUILD.sh` and a `runner_reference.py`, but they still call `recurrent/scripts/build_switch3.py` and
  `search_eval/measured/...`, which are not in the beta8 copy either (`beta8/BUILD.sh:2-8`). Its root
  `final.pt`/`deploy.yaml`/`README.md` are the same main-branch files (FACT: the root `final.pt` and `deploy.yaml` are
  byte-identical to s2r_main per `diff -q`).

## 9. Bugs and risks

B1. **Dash-ramp latch overrides the pilot** — TS:146-189 (trigger), TS:604-628 (rewrite to >= 5.15), TS:1715-1730 (switch).
Failing scenario (FACT, my probe with static synthetic observations, no physics): stick ramped at 2 m/s^2 from 0 to
3.5 m/s and held. At t = 1.72 s (cmd 3.44) `dash_ramp` latches; at t = 2.0 s `fast_selected` turns on; by t = 3.5 s the
dash network has full weight. The networks are told vx >= 5.15 while the pilot asks for 3.5. The latch clears only when
the stick drops below 1.0 m/s. On a real field, a pilot who eases the stick up to a cruise speed gets a sprint.

B2. **Reset detection by exact zeros** — TS:5-9 and TS:1819-1824. If the robot runner fills the history with the first
real frame but leaves `last_action` at the previous run's values, or sends a non-zero first action, no reset happens and
all detector states (payload flag, dash ramp, CPG phase, heading integrals) carry over. `load_detected` is never cleared
otherwise (TS:894). Scenario: a run with a payload, then a run without; the second run keeps payload gains and ramp limits.

B3. **Both networks run every tick** — TS:1752-1755. Latency is the sum of both, plus about 1,300 lines of Python-level
scalar control flow. CLAIM numbers: final.pt 11.7 ms mean / 21.6 ms p99 under load on a laptop (`NOTES.md:36`), above
the 20 ms budget at p99; `final_fast.pt` 4.9 / 10.8 ms. The README's own latency budget is <= 5 ms extra delay
(`README.md:53`). Not timed on a Pi. Risk: high on a Pi 4.

B4. **Lateral and yaw capped at 0.5** — GaitPolicy clamps vy and wz to +-0.5 (TS:2078-2100) and `deploy.yaml:330-335`
declares +-0.5. Scenario: the judges command 1 m/s sideways or 1 rad/s yaw; the robot does half. Lateral and yaw tracking
are scored in the final evaluation.

B5. **Torque projection uses a different motor curve than the organiser** — TS:1240-1272 (and copies TS:1640-1669,
1955-1987). For legs (meas_t > 0) the limit is `min(38.71, 53.34 - 0.9759 w - 0.04997 w^2)` (x2 for calves) capped by
effort, not the organiser DC line `40(1 - |w|/19.03)`. Worked example (derived): thigh at 10 rad/s: measured curve
38.58 N m vs organiser 19.0 N m. The projection then lets the target ask for about twice the torque the organiser
model can give at that speed, so the 80 %-of-available torque gate in the organiser evaluation can fire even though the
wrapper "clamps" torque (GUESS for the gate effect).

B6. **Wheel odometry as ground speed** — TS:93-96. The stand logic (v_est < 0.35), brake band and bump detector rely on
mean wheel speed x 0.086. CLAIM: the README itself says wheel speed under-reads ground speed in the gallop
(`README.md:39`) and the robot has no wheel down 30-35 % of the time (`README.md:45`). On grass with slip, v_est is
wrong in both directions.

B7. **Falls in the stop** — CLAIM: about 7 % of runs and 12 % on grippy ground fall after the dash
(`README.md:27-28,59`). Under our zero-falls rule and the "a fall = no re-run" real-robot rule this is disqualifying for
the dash attempt as it stands.

B8. **Command step to the low network** — `CommandRemap` table (TS:1828-1873) jumps to command 5.0 for any desired speed
>= 3.564, and two table entries (indices 2 and 20) have `blend = False`, so the remapped command steps instead of
interpolating near desired 0.005 and 2.52 m/s (FACT from the `blend` buffer). Small discontinuities in the low net's input.

B9. **Hidden trim** — TS:1434-1443 subtracts the wrapper's wheel trim from the last-action observation. The networks
then see an action history that differs from what the motors got. This is deliberate, but if the trim history and the
real last action drift (e.g. after the torque projection changes the wheel action, TS:1680-1690), the network is fed an
action it never sent.

## 10. Sim-to-real

Present (CLAIM or FACT as marked): a measured leg motor curve in the torque projection (FACT TS:1240-1272);
latency sweep 5-20 ms with a stated <= 5 ms budget (CLAIM `README.md:48,53`); wheel brake cap 2.5 N m to stay under a
computed 6.7 m/s^2 pitch-over limit (CLAIM `README.md:38`; FACT TS:998-1040); random friction, payload, motor strength
and delay in testing (CLAIM `README.md:27`); a Pi timing script (FACT `rpi_bench.py`).

Missing for a 100 m dash from standing on grass:
- Soft ground model (grass, mud, sand, sinkage): not mentioned.
- Payload >= 10 kg with CoM shift: tested only to +5 kg in the random runs (`README.md:27`), falls at +4/+5 kg in the
  audit (`NOTES.md:19`).
- Pi latency: not measured; both networks run every tick.
- A dash with partial stick is "less tested" (`README.md:54`), and the dash-ramp latch (B1) makes partial stick unsafe.
- Regenerative braking of about 600 W (`README.md:55`) needs a battery over-voltage check.

## 11. What S4 can reuse and what to avoid

Reuse:
1. **Torque-aware target projection** (idea, TS:1913-1987): clip each target so the predicted PD torque stays within a
   fraction of the available torque at the measured joint speed. It is a clean, testable guard for S5 — but use the
   organiser DC curve, not the measured one (see B5).
2. **Stop physics**: cap wheel braking torque from the pitch-over limit (deceleration < g x CoM lever / height,
   `README.md:38`) and wait to stand until speed is low (TS:806-860). Directly relevant to the "falls in the stop" problem.
3. **Freeze-and-compare check** for exported files (`final_fast.pt` vs `final.pt`, `NOTES.md:35`), plus `rpi_bench.py`
   as a template for Pi timing (1 thread, warm-up, p99).
4. **Command remap by measured speed curve** (TS:1828-1873): map the pilot's desired speed through the policy's measured
   speed-vs-command curve so the robot tracks. Useful for S3/S4 calibration if the table is measured per policy.
5. **Hold-and-confirm detector pattern** (confirm time, hold time, exit time) for any S5 guard trigger.

Avoid:
1. **Two networks with a speed switch** until the organisers confirm switching is allowed; our brief says it is not.
2. **Rewriting the pilot's command upward** (dash ramp, early handoff, bump and slope boosts): it breaks command tracking
   and can look like scenario detection.
3. **Opaque, untested state machines**: about 40 state variables, many thresholds, no source in the repo, no unit tests.
   Our design rule is that each hand-written part is tested alone; this file cannot be.
4. **Exact-zero reset detection** and flags that never clear (`load_detected`).
5. **Lateral/yaw caps at 0.5** when the score needs lateral and yaw tracking.
6. **Running both networks every tick** on a Pi.

## 12. Coverage statement

Read fully, line by line: `README.md`, `NOTES.md`, `deploy.yaml`, `rpi_bench.py`; the TorchScript code of `final.pt`
for the root wrapper (TS:1-1273), `WheelYawControl` (TS:1274-1693), `SpeedSwitch` (TS:1694-1815), `CommandRemap`
(TS:1816-1879), `ResettableTorqueClamp` (TS:1880-1987), `GaitPolicy.forward/_init_state/_ff/reset` (TS:1988-2326);
all parameter shapes, buffers and scalar settings of every submodule.
Skimmed: `T22GaitPolicy` (TS:2392-3221): read `forward` start, the kp-emulation block, `_remap_actor_vx`,
`_remap_cpg_vx`; the rest (phase bias, schedule, gait obs, `_ff`) skimmed. The helper functions in the
`cpg_exp_5_0` TorchScript namespace (`advance`, `leg_offsets`, `wheel_targets`, `yaw_hold`, `heading_rate`,
`gait_obs`, `launch_gate`) were not printed or read; only their call sites.
`final_fast.pt`: not read as code (frozen graph); only compared numerically with `final.pt` and its parameter count
checked (0).
beta8 (for the comparison only): `beta8/MODEL_CARD.md`, `beta8/BUILD.sh`, `beta8/NOTES.md` lines 1-60, `diff -q` of the
root files. Not opened: `beta8/IMPLEMENTATION_PLAN.md`, `beta8/runner_reference.py`, `beta8/rpi_bench.py`,
`beta8/estimator/*`, `beta8/deploy.yaml`, `beta8/final.pt`, photos, beta8 README.
Not available in the repo: any training, environment, reward, build or evaluation code.

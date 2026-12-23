# Sprint gait + hand-written layer for a wheeled quadruped: pipeline, results, simulator wrapper

A record of one experiment: take an existing fast learned gait (a learned residual on top of an open-loop gallop
generator), wrap it in hand-written logic, and measure how fast and how safely it runs in the organisers' physics.
It contains the two final files, the hand-written parts, the simulator wrapper and probes used to measure them,
every script as it was run, and the result tables. It also contains the results that count against the approach.

Date of the work: 16 Nov 2026. Everything below is a single deterministic simulator, mostly one run per row: there are
no confidence intervals unless a "k/n" with a bound is given, and most differences of a few percent are not resolved.

## 0. Update 20 Nov 2026: new candidate `F3v9_vkp_w09` (now in `submission/`)

Same network weights as `F3v7` (the actor is byte-identical); everything new is in the hand-written layer and the deploy gains.
It was found by mapping 130 variants of the layer (`results/T22/frontier.csv`, notes in `results/RESULT_T22.md`).

| Check (organisers' physics) | `F3v7` | `F3v9_vkp_w09` |
|---|---|---|
| Driven 100 m, 3 runs x 2 drivers, no reset | 17.74-17.90 s | **16.18-16.32 s** (re-checked independently: 16.18-16.32 s, 0 falls, 0 lane exits) |
| Peak / sustained speed | 6.60 / 6.05 m/s | 7.46 / 6.63-6.69 m/s |
| Organisers' 39-run battery | 0 falls | 0 falls |
| Standing 250 N / 0.1 s pushes (78) | 0 falls | 0 falls (peak pitch 6.1 deg) |
| Command switches (30) | 0 falls | 0 falls (11.5 deg) |
| Team-made field course, development seeds (40 dash + 40 stand) | 7 of 80 falls | 1 of 80 falls |
| Team-made field course, gate seeds (60 dash + 60 stand) | 4 of 60 dash falls | 0 of 120 falls (1 lane exit) |
| Driven 100 m with 10 kg | not measured | 20.02-20.08 s, 0 falls |
| Hands-off 100 m, empty / 10 kg | -3.8 to +0.2 m | -1.7 m / +3.4 m lateral |

What changed against `F3v7` (all inside `final.pt` except the damping, which is in `deploy.yaml`):
- **Speed-scheduled stiffness.** Above a speed reference of 4.0-5.2 m/s the joint targets are rescaled so the thigh and calf
  act as if kp were 43 and 58 instead of 40 (`a_out = (kp_eff/kp) * a - ((kp_eff - kp)/(scale*kp)) * q_rel`). Standing and slow
  driving keep kp 40: putting kp 58 straight into `deploy.yaml` was faster too but failed the standing-push test (1 of 78, 15-19 deg pitch).
- **Gallop posture.** Front crouch 0.024 m and calf bias -0.05 rad at high speed.
- **Earlier remap.** Above 4.0 m/s the command is stretched by 1.2 and saturated at 6.8 (was: above 5.0, x1.5, cap 6.5).
  `tests/test_module_guards.py candidates/F3v9_vkp_w09/final.pt 6.8` passes (saturation and all three guards, max difference 0).
- **Damping** kd hip 1.15, thigh 0.2, calf 0.05, wheel 0.9 (was 1, 1, 1, 0.5).

Limits that still apply: the torque rule (80 % of available torque for over 0.1 s) is broken for most of a full-speed dash,
the frozen team suite was **not** re-run on this file, the open question in section 1 about whether hand-written code is
allowed is unchanged, and `tactics/handwritten_layer.py` still documents the `F3v7` layer only; the new pieces are in
`scripts/export_t22.py` (the exporter variant used) and above. Sections 1-7 below are the original `F3v7` record.

## 1. Read this first: where the candidate stands (F3v7, 16 Nov)

The headline number is a fast flat 100 m: **17.74-17.90 s** (driven, no policy reset between runs, six runs), against
18.06-18.26 s for the checkpoint without the hand-written layer. Two other checks went well:
0 falls in the organisers' 39-run battery, and 0 falls in 78 standing 250 N / 0.1 s pushes.

The team's frozen evaluation suite (23 scenarios x 3 episodes, version 1.2.2) is the closest thing to the real
evaluation that was available, and **it does not support calling the file ready**:

| Frozen suite, `F3v7` | Result |
|---|---|
| Score (team ranking formula) | **53.06**, gate **FAIL** |
| Gate failures | 50, all the same rule: "torque above 80 % of available for more than 0.1 s" (flat command sweep, flat and uneven terrain sweeps, 0.75-3.0 m/s and turns) |
| Speed domain | **0.0**. Reliable speed is 0: the tracking chain fails at command 0.25, 0.5, 0.75, 1.0 and 1.25 m/s (relative error 31, 22, 14, 12, 11 % against a 10 % band; it passes from 1.5 m/s). The standing 100 m dash, run by the suite at a fallback command of 5.0 m/s, ends in a **lane exit in 3 of 3 episodes, empty and loaded** (lateral drift reaches 2.5 m; heading drift 13-17 deg in two empty episodes, 2 deg in the third, about 6 deg loaded) |
| Falls | 9 scored: 7 of 15 push episodes (kick values 1.1 (1 of 3), 1.5 and 2.0 (3 of 3 each); units not verified) and 2 of 51 stairs-sweep episodes; 3 more of 15 in the unscored drop test. Other scored scenarios: no falls |
| Strict deployability check | the policy loads and passes the structure/latency checks; the suite was run with the "allow recurrent state" setting switched on, and I did not test it off |

For reference, the team's earlier plain feed-forward network (no state, no hand-written logic) is recorded in its own
notes as **gate pass, score 72.0, top speed about 2.96 m/s**. In that scoring the speed terms saturate at 3.44 m/s
(the wheel free speed) and anything above 3.61 m/s is flagged, so a faster sprint is worth little there. The scoring
formula is the team's own ("open for the team to change"); it may differ from the organisers' real scoring.

**Also unresolved: whether this kind of file is allowed at all.** The plan assumed that non-learned code inside the
submitted file is allowed (assumption A2 in `results/PLAN.md`, never confirmed). The team's own notes on the
feed-forward candidate say that averaging a network with its mirror and applying a hand-written torque limit "are not
allowed". Nothing in this folder shows that the layers used here (heading hold, command remap, input guards, open-loop
gait generator) are allowed. Do not submit either file before that is confirmed.

## 2. What is in the folder

`submission/` is the upload-format folder (since 20 Nov: `F3v9_vkp_w09`): `final.pt` (byte-identical to `candidates/F3v9_vkp_w09/final.pt`), `final_weights.pt` (the module's state dict, i.e. the actor weights only, identical to the actor layers of the training checkpoint), `MODEL_CARD.md` (what the policy is, in short, and its known issues; it deliberately leaves out the test-suite results and the tactics, which are in this README and in `results/`), `agent.yaml` and `deploy.yaml`. All five files were scanned (text and inside the archives) for names that must not be published.

```
submission/             final.pt, final_weights.pt, MODEL_CARD.md, agent.yaml, deploy.yaml   the upload-format folder (F3v9_vkp_w09)
candidates/F3v9_vkp_w09/ final.pt, deploy.yaml, agent.yaml  the 20 Nov candidate (section 0)
candidates/F3v7/        final.pt, deploy.yaml, agent.yaml   the fast file (command saturates at 6.5 m/s)
candidates/F3v7_cap5/   same three files                    forward command saturates at 5.0 m/s
tactics/handwritten_layer.py   the hand-written parts as plain, readable, tested code
tests/                  unit tests of the layer, and tests that check the real files do what the layer says
sim/                    simulator wrapper, probes, field-course generator, small statistics helper
scripts/                every script of the pipeline as it was run (see section 6)
results/                result notes, plan with its correction, tables, raw files; results/T22/ = 20 Nov frontier scan and gate summary
```

`deploy.yaml` in both candidates is the exporter's output for the checkpoint, with one edit: the declared forward
command range `lin_vel_x` max 6.0 -> 7.0. The motor limits, gains and everything else are untouched.
`final.pt` files had their TorchScript debug files (`*.debug_pkl`, which embed build-machine paths) removed; outputs
were compared before and after on 2000 random steps (max difference 0).

## 3. The hand-written parts ("tactics")

The learned part is a 420 -> 16 network (6-frame history, term-major layout) plus an open-loop gait generator
(phase oscillator and per-leg offsets, with a launch latch) whose output is added to the network's action. Around it,
`tactics/handwritten_layer.py` documents four hand-written pieces:

1. **Heading hold.** Estimates heading rate from the gyro and the gravity vector (it inverts the Euler kinematics),
   integrates it while the driver is not steering and the gait is running, and writes `-k*psi - ki*integral(psi)`
   (k = 1.0, ki = 0.25, clamped at 0.6 rad/s) into the yaw-rate command the network sees. It gives way to the driver as soon as the yaw
   command is non-zero.
2. **Forward remap and cap.** Above 5.0 m/s the command is stretched by 1.5 and saturated at 6.5 (`F3v7`), or
   saturated at 5.0 (`F3v7_cap5`). 6.5 was the measured optimum for the flat dash; commanding more is slower.
3. **Input guards.** Reverse, lateral and yaw commands are clamped to the ranges the network was trained on
   (vx >= -0.5, |vy| <= 0.5, |wz| <= 0.5). Without this, a standing spin command of 2.0 rad/s made the plain
   checkpoint fall in the organisers' battery.
4. **Three generator values** (launch acceleration 7 -> 12, run acceleration 2.5 -> 4, hand-over speed 2.5 -> 3.2),
   found by scanning one factor at a time and stacking the three that helped.

Measured effect (single runs, flat, organisers' physics):

| Step | Driven 100 m, no reset |
|---|---|
| checkpoint alone | 18.06-18.26 s |
| + heading hold | 18.06-18.28 s (and hands-off drift 122.7 m -> about 4 m) |
| + remap to 6.5 | 17.96-18.10 s |
| + the three generator values | 17.74-17.90 s |

Things that did not work: a later hold engagement (no gain), a stance-widening reflex for sideways pushes (no effect),
a roughness detector from body rates (flat and rough ground look the same, 1.43 vs 1.31 rad/s), frequency/stroke/clearance
changes (equal or worse), a remap above 6.5 (slower). `tests/test_module_guards.py` verifies against the real files that
the saturation and the three guards behave as documented (zero output difference between inputs that differ only above the saturation or outside the guards).

## 4. Results

### Flat ground and organisers' battery (candidate `F3v7`; the weights of `F3` are identical)
| Test | Result |
|---|---|
| Driven 100 m, 3 consecutive runs x 2 drivers, no reset | 17.74-17.90 s, 0 falls, 0 lane exits (same at a raw command of 6.0 and 7.0) |
| Organisers' 39-run battery | 0 falls (the checkpoint without the input guards: 1 fall, the 2.0 rad/s standing spin) |
| Stops from 3 and 6 m/s, empty and 10 kg (40 runs) | 0 falls; 6 m/s stop 2.65 m (empty) |
| Command switches (30 runs) | 0 falls, peak pitch 11 deg or less |
| Standing push 250 N for 0.1 s, 4 directions, empty and 12 random 10 kg placements, plus the four-in-a-row sequences | 0 of 78 falls, peak pitch 5 deg or less |
| Hands-off 100 m, 3 runs without reset, empty / 10 kg | lateral offset -3.8 to +0.2 m |
| Peak speed (one run) | 6.54 m/s; sustained about 6.0 m/s |

### Where it falls (all measured, none hidden)
- **Pushes.** At 100-120 N: 0 falls for 0.1 s and 0.2 s pushes, 15 of 48 falls for 0.5 s pushes (mostly sideways, standing
  and at 3 m/s). Standing 250 N for 0.2 s falls (F3, left and right at 200-350 N, with and without the stance-widening reflex; and the 250 N rows of the probe suite).
- **Team-made field course** (friction patches, 5-10 cm obstacles, a 250 N / 0.1 s side push at 5-9 s, half the runs with 10 kg
  shifted off-centre; a harder test than anything in the problem statement as I was told it): 4 of 60 dashes fell on the gate seeds, 6 of 40 on separate development seeds, 10 of 10 falls loaded.
  In the traced falls the robot was **rolling at 2.9-3.2 m/s** (not galloping) when pushed; falls and speed-at-push are associated (loaded: falls all 2.9-3.2 m/s,
  survivors mean 3.57), not proven causal. `F3v7_cap5` had 0 of 40 on the development seeds (and costs about 1.2 s on the flat dash; caps of 5.5 and 4.0: 3/40 and 0/40, the latter 5 s slower).
  Three of the ten falls did not reproduce in a replay, because the policy state depends on run order.
- **Frozen suite**: see section 1.

Raw files: `results/raw/`. Result notes in order: `RESULT_phase0.md` (skills matrix of the two parent networks),
`RESULT_phase1.md` (heading hold scan, no-reset effect), `RESULT_F3.md` (candidate record, written before the suite finished).
`RESULT_phase0.md` concluded the second parent network (a plain feed-forward policy that is slow but passes the gate) did not need to be included.
**That conclusion was premature**: its test list did not include the gate or the torque rule, which is where the other network wins.

## 5. The simulator wrapper and how it differs from the team's evaluation toolkit

`sim/copykit/orgsim.py` does not contain a simulator. It imports the organisers' own starter-kit scripts (scene
building, policy runtime, deploy-file handling, DC-motor torque-speed law, observation build with history backfill, PD
torque) through a read-only shadow of the starter kit, and re-runs **their** rollout loop with four additions: a command
that changes over time or comes from a driver; external forces for a duration; a payload placed anywhere on the base
(their loader mounts it at x = y = 0); and extra ground (friction patches, grass-like height fields, obstacle boxes) with
the organisers' contact settings. `sim/copykit/probes.py` is a set of scenario families on top of it (speed sweep, turn,
bumps, payload, hands-off dash, driven dash, yaw step, command switches, pushes, strafe); `gate_course.py` generates the field
course; `eval_reset/` wraps rollouts so the policy's internal state is reset before each one (or not).

Differences from the team's evaluation toolkit (what I read of its documentation and output; not an audit):

| | This wrapper | The toolkit's frozen suite |
|---|---|---|
| Physics | the organisers' starter-kit simulator code, plus our extras | its own simulator for the 23-scenario suite, plus a separate wrapper of the starter-kit sweep (39 runs) |
| What it produces | raw measurements (falls, times, drift, pitch) | gate verdict, a 0-100 score from weighted domains, a reliable-speed chain, videos, a ranking record |
| Scenarios | free: any command schedule, push, payload position, terrain | fixed list with frozen seeds 0-2; results are comparable between teams' runs |
| Policy state between runs | explicit switch (reset or not) | one fixed protocol |
| Torque rule | not checked | strict: more than 0.1 s above 80 % of available torque fails the gate |
| Dash | 1 s stand, full stick (6.0-7.0 m/s), optional lane driver, then stop | standing start, command taken from its reliable-speed chain (5.0 m/s fallback for this policy), lane of +-2.5 m, ends on lane exit; whether a lane driver is used was not verified |
| Pushes | force and duration in N and s | kicks of 0 to 2.0 in its own units (not verified) |
| Determinism | deterministic: one run per configuration | deterministic; 3 episodes per scenario |

The practical consequence: **this wrapper is good at finding out whether something falls and how fast it is, and does
not measure what the gate and the score measure.** The fast, hand-written candidate looked fine here and failed the
suite on exactly the things this wrapper does not check (torque rule, reliable-speed chain, the suite's own dash).
Its own gate-style course is team-made and should not be read as the real test.

## 6. The pipeline as it was run

Phases follow `results/PLAN.md` (plan, with a dated correction of an assumption about the two parents' deploy files):
phase 0 skills matrix of the parents; phase 1 heading hold on the sprint parent; then, outside the plan's scope after a
request for speed, the remap, input guards, generator values and the robustness checks.

`scripts/` (each was run from a private workspace; paths and settings are placeholders, so adapt before use):
`phase0.sh`, `scan.sh`, `vth.sh` (hold gains and engagement thresholds), `floor.sh`, `gscan.py`, `gscan2.sh` (generator scans),
`exp_arm.sh`, `export_over.py` (exports), `dash_cmd.py`, `push_scan.py`, `push100.py`, `stand250.py`, `fall_trace.py`,
`speed_at_push.py`, `dev_gate.py`, `dev_gate_all.sh` (probes), `strip_debug.py`, `equiv.py`, `equiv2.py`, `rough_stats.py`,
`trace_y.py`, `psi_check.py`, `psi_trace.py` (diagnostics), `drive_f3v7.sh`, `drive_f3v9.sh` (live driving with a gamepad or keyboard).
20 Nov: `export_t22.py` (exporter variant with the speed-scheduled stiffness), `run_scan_t22.py`, `probe_t22.py`, `aggregate_t22.py` (frontier scan).
The exporter that produced the candidates is a private patched copy of the teacher's export script and is not included
(it depends on the private training package); `tactics/handwritten_layer.py` states what it does.

To reproduce the measurements you need: the organisers' starter kit and its tool package (settings in `sim/local.env.example`),
a Python with torch, mujoco, numpy, pyyaml, and the two candidate folders. The training code and checkpoints are not included.

## 7. Limits of this record
- One deterministic simulator; mostly one run per row; "k/n" values with bounds are quoted where they exist.
- Two numbers (flat dash for the checkpoint alone, the cap-5.5 field course) come from session output without a saved raw file.
- The suite was run once on `F3v7`; `F3v7_cap5` was not run through it.
- Every claim of cause is labelled in the text as measured, associated or inferred; where it does not say, it is inferred.
- Names of people, institutes, the competition, the sponsor and the robot are deliberately absent; module names that carry them are settings.

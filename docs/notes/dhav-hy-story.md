# The story of DHAV-Hy

*Inter-IIT Tech Meet 15.0, xTerra, team 5709 (IIT Patna). Robot: DHAV-Hy, the wheeled quadruped the organisers call `dhav1w`. Written 5 December 2026 from the project knowledge base, the ops kit, the training bundles, the model cards, the HIL reports, and the work that sits in this folder. Numbers below are the ones the files actually recorded. Where a number was a stand-in, the story says so.*

---

## 1. A robot that both rolls and runs

The problem is a 100 metre dash on a real robot, plus a hidden simulator the team never sees, plus a report. The machine is a 16-joint wheeled quadruped: four legs, and on each leg a hip, a thigh, a calf, and a wheel. The XML mass is 22.91382 kg. The wheel radius is 0.086 m. The thigh link is 0.25 m and the calf is 0.22088 m. The default stance is hips at zero, front thighs at 0.65 rad and rear thighs at 0.87 rad, front calves at −1.44 rad and rear calves at −1.37528 rad, spawned at 0.45 m in the December bundle (the November card used a base height of 0.44049 m).

The policy speaks at 50 Hz. Every 20 ms it must turn proprioception and an IMU history into sixteen motor targets. Miss that window and the motor drivers hold the old command. The onboard computer is described, in the problem statement and in `imp.txt`, as equivalent to a Raspberry Pi 4B. That one sentence is why almost everything after 1 December is about a Pi.

Judging, as the Discord compile recorded it, is 25 percent hidden simulation, 60 percent a real standing-start 100 m dash steered by a driver who runs behind the robot, 5 percent novelty, and 10 percent the report. A later reward note writes the last two together as 15 percent. One fall or one self-collision fails a case. A fall in normal operation on the real dash means no re-run. Online-eval pass was explicitly said not to mean the policy is deployable, and that claim was later retracted as a guarantee.

The motors are not the textbook boxes in the URDF. The organisers published a measured motoring curve on 21 November: for hip and thigh, torque is the minimum of 38.71 N·m and `53.34 − 0.9759 ω − 0.04997 ω²`, valid from rest out to a no-load speed of about 24.3 rad/s. The knee is that curve doubled in torque and halved in speed. The plateau of 38.71 N·m holds only to 9.94 rad/s on the hip and 4.97 rad/s on the knee. At the operating limits (hip and thigh 19.03 rad/s, knee 9.52 rad/s) the available torque has already fallen to 16.67 N·m and 33.29 N·m. Peak mechanical power per joint is 419.3 W. The model-card torque caps are 40, 80 and 14 N·m for hip/thigh, calf and wheel. The wheel's no-load speed in the old constants file is 45 rad/s, which is 3.87 m/s of rim speed and 3.44 m/s at the 40 rad/s target cap the environments actually used. On 3 December the organisers changed the hardware story: the actual maximum wheel speed is to be varied between 33 and 35 rad/s. That drops pure rolling to 2.84–3.01 m/s. Anything faster than that has to come from the legs.

Braking was never given as a curve the team could treat as measured. On 29 November Aerofreak said to flip the motoring curve. On 2 December he said he would not share his braking curve, and that the wheel motor model was not available. The team therefore carries three braking assumptions — mirror the drooping drive curve, hold a flat plateau, or hold 60 percent of that plateau — and two ways of realising the 33–35 rad/s wheel ceiling: extra viscous damping with no-load still at 45 rad/s, or a lower no-load speed. Which one the hardware uses is unknown.

Gains are allowed to change. Wheel kd must stay at or below 1.5. Action scales, limits, torques, velocities and the observation layout must not be changed by the team, and `policy_dt` stays at 50 Hz. Architecture is free. On 16 November the answer to "may we switch several networks by hand, or learn a gate?" was yes. On 18 November it became the sentence the whole project ran on: as long as the TorchScript contains everything, the organiser will just run that script with whatever `deploy.yaml` passes. Scripted gait, a heading hold, fixed output clamps — all allowed. Privileged information is not allowed inside `deploy.yaml`. `num_one_step_obs` must be 60. From 30 November, mean action standard deviation in training must go under 0.3, and the team must account for actuators that cannot hold peak torque for long. A joint that hits its limit on the real robot is derated. The evaluator does not simulate that derate. Policy size will be capped; the number was never published. Pi RAM was asked for and never given.

There has been no physical-robot result in any file in this tree. Every speed, every fall count, every latency, is a simulator, a laptop, or a Raspberry Pi pretending to be the computer while a Mac pretends to be the body.

| | Value |
|---|---|
| Mass (XML) | 22.91382 kg |
| Wheel radius | 0.086 m |
| Links | thigh 0.25 m, calf 0.22088 m |
| Joints | 16 = 4 × (hip, thigh, calf, wheel) |
| Control | 50 Hz, 20 ms budget |
| No-load joint speed | hip/thigh 19.03, knee 9.52, wheel 45 rad/s |
| Torque caps in the model card | hip/thigh 40, calf 80, wheel 14 N·m |
| Motoring plateau | 38.71 N·m to 9.94 rad/s (hip); knee doubled and halved |
| Torque at the operating limit | hip 16.67 N·m, knee 33.29 N·m |
| Pure rolling | 3.87 m/s at 45 rad/s, 3.44 at the 40 rad/s cap, 3.01 at 35, 2.84 at 33 |

```mermaid
pie showData
    title Judging weights in the Discord compile
    "Real 100 m dash" : 60
    "Hidden simulation" : 25
    "Report" : 10
    "Novelty" : 5
```

```mermaid
xychart-beta
    title "Rim speed at a wheel-speed ceiling (m/s)"
    x-axis ["33 rad/s", "35 rad/s", "v1.2.1 bug", "40 rad/s cap", "45 rad/s no-load"]
    y-axis "m/s" 0 --> 4
    bar [2.84, 3.01, 3.09, 3.44, 3.87]
```

The hip and thigh motoring curve, at the four points the proof actually states (plateau, end of plateau, operating limit, no-load). The knee is the same shape at half the speed and twice the torque. Braking is not on this chart, because it was never measured.

```mermaid
xychart-beta
    title "Hip and thigh motoring torque at stated points (N·m)"
    x-axis ["0 rad/s", "9.94", "19.03", "24.3"]
    y-axis "N·m" 0 --> 45
    line [38.71, 38.71, 16.67, 0]
```

```mermaid
timeline
    title What happened, and when
    16 Nov : F3v7 dash 17.7 s, suite 53, torque gate fail
    18 Nov : TorchScript may contain anything
    20 Nov : F3v9 dash 16.2 s, peak 7.46, reward audit
    21 Nov : Stage 3 arms, dashes stuck near 32 s
    22 Nov : Launch fix, Round C, farms scored, Pi unreachable
    29 Nov : sf28 submitted
    30 Nov : Organiser eval, peak 9.18 m/s, 5 falls, 6 contacts
    1 Dec : combined_v2 on the board, ops kit written
    2 Dec : HIL, Pi as the brain, braking curve withheld
    3 Dec : Wheel ceiling 33 to 35 rad/s, Pi acceptance
    4 Dec : Finalists on the rig, A 31 passes, B 27
    5 Dec : Pi OS budget, plant curve patched, Pi off the cable
```

---

## 2. Two families of policies, and why mixing them ruins the story

Everything trained here falls into two families. They share a robot and a 50 Hz contract. They do not share an observation, a network, or a set of results. Reading a November dash time next to a December ramp claim as if they were the same policy is how this project keeps lying to itself.

**The November family** is a learned actor wrapped in hand-written machinery. The external observation is 360 numbers: six frames of sixty terms, oldest first. The terms in one frame are velocity commands (3), base angular velocity scaled by 0.25 (3), projected gravity (3), joint position relative to default (12 in the November card), joint velocity scaled by 0.05 (16), last action (16), and pose commands (7). Internally the trainer saw 420 numbers, because a ten-dimensional gait term was added and then consumed by the wrapper rather than by the exported contract. The actor is an ELU MLP, 420 to 512 to 256 to 128 to 16, 381,840 parameters. The file the organiser actually loads, `final.pt`, is a self-contained TorchScript module of 1,548,659 bytes. For the packaged Round-C policy `C_field_s0` its SHA-256 begins `c6f12bae`. Inside that file live four coupled phase oscillators (a central pattern generator), a sixty-dimensional gait history, a feed-forward inverse-kinematics layer (hip scale 0.125, thigh and calf 0.25, wheel velocity scale 5.0, clip ±45 rad/s), a heading-hold PI (kψ = 1.0, ki = 0.25), and turn and stop guards. The raw weights file, `final_weights.pt`, is the 420-input actor. It is not the 360-input contract. That mismatch is deliberate.

Gains in this family: kp 40, leg kd 1.0, wheel kd 0.5. Command range on forward speed: −0.5 to 8.0 m/s.

**The December single-network family** throws the CPG away. The observation is 600 numbers: ten frames of sixty, term-major, oldest first. The first frame is back-filled ten times at the start of an episode. Pose-command slots 570 through 599 are masked to zero. Wheel slots in `joint_pos_rel` (indices 3, 7, 11, 15) are zeroed. The network is one ELU MLP, 600 to 768 to 512 to 256 to 16, about 3.97 MB, normalisation folded into the first layer, stateless, no `reset()`. Legs map as `q = default + [0.125, 0.25, 0.25] · a`. Wheels map as `w = clip(5.0 · a, ±60)` rad/s. Gains: legs kp 40 and kd 1.15 / 0.20 / 0.05 for hip, thigh, calf; wheels kp 0 and kd 0.90. The model card in `dark/submission/` carries SHA-256 `43eb9758…` on `final.pt`. The two finalists in the 4 December bundle are the same shape with different weights: candidate A `v30_ppo_it030` (`fd7f56f6…`) and candidate B `v27_r1` (`9912f208…`), identical `deploy.yaml`, forward command clipped to 8 m/s.

**A third December shape** sits beside those two and must not be folded into them. The RARL policies `MODEL_A` and `MODEL_B` are 360-observation TorchScript modules, 1,618,689 parameters, zero standard-deviation tensors, warm-started from a 25-frame temporal-convolution rotary-gallop policy. Their model cards quote a "Pi 4B" latency of about 0.41 ms mean. That figure is a laptop time scaled by six. The real board, measured later, is several times slower. The composite `FINAL_V3_ORIG_STAIR` is a fourth shape again: several experts inside one TorchScript router, 360-class observations, not the 600-wide MLP.

When this story says "the policy", it names which one.

| | November hybrid | December MLP | RARL A and B | V3 composite |
|---|---|---|---|---|
| Observation | 360 = 6 × 60 | 600 = 10 × 60 | 360 | 360-class |
| Network | 420→512→256→128→16 plus a wrapper | 600→768→512→256→16 | 1,618,689 parameters, TCN warm start | several experts, one router |
| State | CPG, gait history, heading PI | none | blend state in the wrapper | thirteen heuristic layers |
| Wheel clip | ±45 rad/s | ±60 rad/s | band 32–35 in training | randomised 32.5–40 |
| Leg kd | 1.0 | 1.15 / 0.20 / 0.05 | deploy kd | deploy of each expert |
| Wheel kd | 0.5 | 0.90 | deploy | deploy |
| Where it lives | `C_field_s0` and the November candidates | `dark/submission`, finalists A and B | `policies/dhav_hy_rarl` | `FINAL_V3_ORIG_STAIR` |

```mermaid
flowchart LR
    subgraph nov [November]
        actor[Actor 420 to 16]
        cpg[CPG and IK and heading hold]
        actor --> cpg --> out16[16 targets]
    end
    subgraph dec [December MLP]
        mlp[600 to 768 to 512 to 256 to 16]
        mlp --> out16b[16 targets]
    end
    subgraph v3 [V3 composite]
        roll[roll]
        mid[mid]
        high[high]
        stair[stair]
        vest[speed estimate]
        router[heuristic router]
        roll --> router
        mid --> router
        high --> router
        stair --> router
        vest --> router
        router --> out16c[16 targets]
    end
```

---

## 3. November: building a gait by hand, then teaching it to leave the ground

### The first hybrid

On 16 November the plan called T19 was to hybridise three things the team already had: a sprint policy (BTs3), a safe policy (ffb_r0), and a heading hold. Three assumptions were written down. The second of them — that non-learned code inside the policy was allowed — was marked as the user's assumption, not the organiser's. Two days later Aerofreak resolved it. Until then the team was guessing that a TorchScript full of oscillators would even be accepted.

The first hybrid, F3v7, drove 100 metres in 17.74 to 17.90 seconds. On the frozen suite it scored 53.06 and failed the gate, with fifty torque-gate failures. An earlier plain feed-forward net had scored 72.0 with a top speed near 2.96 m/s and had passed the gate. The lesson was already visible and would be relearned for weeks: a fast dash and a legal dash are different objects. BTs3 itself, in the phase-0 notes, did 18.58 and 18.60 seconds.

By 20 November the frontier search T22 had looked at 130 variants. The one kept, F3v9_vkp_w09, drove 100 metres in 16.18 to 16.32 seconds, peaked at 7.46 m/s, and held 6.63 to 6.69 m/s. A 39-run battery and 78 pushes recorded zero falls. Field-course gate seeds recorded zero falls out of 120. The suite was not re-run on it. Raising kp to 58 in `deploy.yaml` failed the standing push, one of seventy-eight. The organisers' torque rule — torque above 80 percent of available for longer than 0.1 seconds — is broken for most of a full-speed dash, and the team's `orgsim` wrapper (organiser starter-kit physics plus team additions) does not check that rule or the reliable-speed chain. So the 16-second dashes are real measurements of a robot in the team's simulator, and they are also illegal under the gate the farms enforce.

The Heglund–Taylor trot-to-gallop boundary, computed in the Round-C report, sits at 3.03 m/s. The rolling-only ceiling, computed the same way, sits at 3.08 m/s. Below that line the robot can live on its wheels. Above it the legs have to join in. The CPG is four coupled phase oscillators that open a trot into a gallop and co-drive wheels and legs. That boundary is the hinge of the whole month.

### What the reward was actually doing

On the same day as T22, 20 November, a reward audit was written. It is the first time the team stopped arguing about speed and started measuring which term was paying for it.

The audit covered every reward term in the sets named F0 through F5, F1-BT, F1-B3, J (the 1106 set), R6 and S6. Evidence was tagged: analytic from code constants, measured on the box, analytic tracking plus a measured penalty slope, or taken from training logs. Overlap was defined five ways — share of return, correlation inside a speed bin, intersection over union, Wasserstein shift, and gradient cosine. Gradient cosine was never computed. It needs a value head per term, and nobody built one. Intersection over union turned out to be useless for dense terms: it is 1.0 between every pair of always-on terms. Share of return is not pressure. Progress can be 55 percent of the return and still have no gradient once speed has reached the command.

The scripts were `dump_cfg`, `inventory`, `analytic`, `run_sweep`, `analyze`, `pairs`, `turn`, `semi`, `s6_semi` and `train_logs`.

| Pairing | Correlation with forward speed | What it meant |
|---|---|---|
| Lane term `x_lane` | −0.72 and −0.79 | 0.70 of F1's penalty slope; distance itself is punished |
| Action rate and smoothness | −0.61, −0.64, −0.79 | 2.4–4× more expensive at command 7 than at command 4 |
| Leg torque use | +0.82 to +0.99 | at the cap on about 80% of steps; a limit, not a term fight |
| Body tilt, flat ground | under +0.08 | tilt was not what the speed reward was buying |
| Posture vs tracking, first 2 s, F3v7 | +0.05 to +0.51 | launch-versus-posture was not supported |

Progress caps that silently set the best speed at command 7:

| Cap (m/s) | Sets that peaked there |
|---:|---|
| 3.0 | F0, himloco, RMA4, r10, r12–r14, section 6 |
| 3.5 | draco, r9 |
| 4.5 | x-gate |
| 5.5 | r11, r13b |
| up to the command | BT, B3, r6–r8, train_fast |

What they found, in the order that changed later training:

The lane term `x_lane` was 0.70 of the 1.02-per-metre-per-second penalty slope in set F1. It penalises position, and position grows with distance, so a faster robot is punished for having travelled. Correlation of forward speed with `x_lane` was −0.72 and −0.79.

Free positive terms — sideways and turn kernels — paid a standing robot about 2.6 per second, 14 to 15 percent of the F1 return, which is an alive bonus wearing another name. Running at 7 m/s, worth about 4.4 per second, beats standing only if falls are rarer than about one per 18 seconds.

Action-rate and smoothness cost was 2.4 to 4 times larger at command 7 than at command 4. Correlation with forward speed was −0.61, −0.64 and −0.79. From 5 m/s the section-6 total turns negative. The policy is charged more for moving its joints exactly when it most needs to move them.

Leg torque use sat at its maximum on about 80 percent of steps. Correlation of speed with leg torque-use was 0.82 to 0.99. That is a hardware limit showing up inside the reward, not a conflict between two terms. It would fight speed in the r5 set and in the x-gate.

Progress caps below 7 m/s were the silent ceiling on several sets. Best speed at command 7 equalled the cap: 3.0 m/s for F0, himloco, RMA4, r10, r12 through r14 and section 6; 3.5 for draco and r9; 4.5 for x-gate; 5.5 for r11 and r13b. BT, B3, r6 through r8 and train_fast pay up to the command. Progress was 42 to 56 percent of the F1 return, and constant once speed met the command.

Body tilt versus speed was rejected on flat ground. Correlation of speed with tilt was under 0.08, and body height rose with speed. Rough ground was not tested.

Turn tracking versus heading drift was not a reward conflict — `x_lane` is zero in turns. The gap was coverage. At a yaw command of 0.5 rad/s the policies reached 0.48 rad/s at 2 m/s forward and only 0.19 to 0.21 rad/s at 3 m/s. BT sampled turn commands only while forward speed sat in [0, 2].

Launch versus posture was not supported by the section-6 proxy. Posture cost in the first two seconds of F3v7 was lower than in cruise, 0.51 against 1.49. The F1 launch terms could not be measured because the launch window was not logged.

The forward-speed exponential times its own cap: an earlier note's 0.89 is wrong for BT and B3 (σ = 1.05 gives 0.797 at 6.5). The exponential is the bottleneck on F0 (σmax 0.25 and 0.4, slope 0.06 to 0.08 at 6.0 m/s) and is not the bottleneck on F1 (slope 1.33 beats a penalty slope of 1.02 at 6.9 m/s, so F1 peaks at 7). Section 6 and the HIM-PPO set peak below 7 m/s: penalty slope 1.71 per m/s against a tracking slope of 0.36 at 6.9.

F3v7 itself, commit `2d8051d` in `dark` on 16 November, is checkpoint B3s2 plus a heading hold plus a hand-written input layer. Its reward is the t18 arm B3: BT's terms without the yaw linear term, yaw tracking k = 0.4, σmax = 0.25. Main weights: track_x 1.0 (k = 0.15, σ from 0.1 to 2.24), x_lin 0.3, y 1.0 plus 0.3, average xy 0.5, yaw 1.0, progress 1.0 capped at 8 and capped to the command, off-direction −0.5, x_lane −0.25, launch speed 4.0, overspeed −0.5, gait 0.8 / −1.6 / 1.2, termination −750 times the timestep, discount 0.995. Which t18 run produced seed 2 was never verified.

Set J (1106) tracks forward speed at weight 2.5 with the ACS kernel, a speed term at 6.0, heading −16, lateral −8, yaw-rate-zero −10, joint limits −10, torque saturation −2, a small saturation-run term, termination −4, discount 0.99. The h100 config sets the speed term to 10.

R6 is train_fast round 6, the same shape as dark's r6-s-f12: σmax 2.24, progress cap 8 with cap-to-command, no lane term. S6 is xfarm's HIM-PPO rewards map.

The audit ranked five fixes. None of those A/B tests was run as a labelled experiment. Two of the ideas were run anyway, inside Stage 3, under other names. The ranked list was: merge the lane, off-direction, sideways, heading-drift and yaw-rate-no-turn terms into one heading error and one speed-normalised sideslip; scale action rate and smoothness by `(2 / max(2, |cmd|))²`; lift progress caps to 8 and cap them to the command, with a linear tent kernel; kill the free alive bonus by multiplying kernels by how much of the command has been achieved, or by the product flag; and add actuator headroom (wheel torque reserve 0.70, weight −0.25) plus turn commands out to 6 m/s instead of 2. Terms whose share stayed under half a percent at every command, and that served no rule on flat ground, were drop candidates: F1's wheel action rate, wheel smoothness and flat orientation, and section 6's orientation, touchdown count and wheel action terms. Termination and self-collision stay.

### Stage 3, and the launch that would not leave

Around 21 November the trainer was `rsl_rl` PPO. Discount 0.995 is carried from an earlier summary and was not re-checked in a config during the December compile. Train and eval were separate jobs. Training used GPU boxes. Evaluation used CPU envsuite jobs. A baseline called `t18` was warm-started into six arms, three seeds each, eighteen policies: jobs `xterra_5016` through `5018` to train, `5019` through `5021` to evaluate. The Stage-1 note on F3v7 had been a suite near 58.08, a standing dash near 31.9 seconds, robust speed 1.76 m/s, and a decision to keep the remap cap at 6.5 and `B_MAX` at 3.5 for that baseline.

The arms, three seeds each, on envsuite:

| Arm | Idea | Score | Scored falls of 21 | Robust speed (m/s) | Nominal top (m/s) | Standing 100 m |
|---|---|---:|---:|---:|---:|---|
| A0 | t18 control | 55.90 ± 1.33 | 11.7 ± 6.4 | 1.17 ± 1.02 | 4.75 ± 0.57 | 31.83 s, one seed of three |
| A1 | ceilings lifted, B_MAX 5.0, vnorm 5.5 | 55.10 ± 3.33 | 7.0 ± 2.6 | 0.79 ± 0.70 | 4.37 ± 0.10 | 31.75 s, one of three |
| A2a | smoothness exponent 1 | 51.44 ± 3.46 | 16.0 ± 5.6 | 0.47 ± 0.81 | 3.91 ± 0.64 | none |
| A2b | smoothness exponent 2 | 54.45 ± 1.33 | 8.7 ± 2.1 | 0.68 ± 1.18 | 4.08 ± 0.60 | 31.70 s, one of three |
| A3 | merged straight-line drift | 55.33 ± 3.13 | 11.0 ± 6.1 | **1.59 ± 0.21** | 4.70 ± 0.26 | 32.03 ± 0.25 s, all three |
| A123 | A1+A2b+A3, no launch fix | 52.63 ± 0.69 | 10.7 ± 3.8 | 0.61 ± 1.06 | 4.55 ± 0.67 | 31.21 s, one of three |

Mean suite score of the six arms. The error bars in the table above are the seed spread; the bars here are the means only.

```mermaid
xychart-beta
    title "Stage 3 mean suite score"
    x-axis [A0, A1, A2a, A2b, A3, A123]
    y-axis "score" 0 --> 70
    bar [55.9, 55.1, 51.4, 54.4, 55.3, 52.6]
```

```mermaid
xychart-beta
    title "Stage 3 mean robust speed (m/s)"
    x-axis [A0, A1, A2a, A2b, A3, A123]
    y-axis "m/s" 0 --> 2
    bar [1.17, 0.79, 0.47, 0.68, 1.59, 0.61]
```

A2a, the linear smoothness, was the worst arm. A2b kept the quadratic. Smoothness scales as `s(v) = max(0.2, (2.5 / max(v, 2.5))²)`. That is the audit's second fix, actually trained. A3, MergedDrift, is the audit's first fix in another costume: heading error threshold 0.025 rad, a drift scale, a heading scale, weight −0.40, settle 0.5 s. It produced the best robust speed of the stage and the only arm that finished the dash on all three seeds. It also finished them slowly. `A3_s1` was the best single fallback of the stage: score 58.698, four scored falls. A leg barrier, twelve clearances, rate 10 per second, weight −0.5, sat underneath.

The dashes were stuck near 32 seconds, about 3.1 m/s, even though top speeds in the same policies were 4.55 to 5.38 m/s. Five rolling-launch penalties stayed active while the CPG opened into gallop, and the open-loop reference `v_ref` ramped at 7 m/s² and ran ahead of the wheel rim. The robot was being told to sprint by a reference the wheels had not caught, and punished for the gallop by penalties written for rolling. That is the launch defect.

### Round C

On 22 November the launch was fixed in two flags, and nine more policies were trained for 500 iterations each. Jobs `xterra_5025` through `5027` trained them. Jobs `5028` through `5030` evaluated them.

`DARK_LAUNCH_FIX=1` multiplies the rolling launch window by one minus the gait gate, so the four-wheel contact and slip penalties fade once the gallop engages. `DARK_CPG_WHEEL_LEAD=1.2` caps the reference at wheel speed plus 1.2 m/s until the reference is within 0.5 m/s of release, so the reference cannot run open-loop ahead of the rim. Standing-start 100 m went from 32.21 seconds to 17.43–17.79 seconds: mean speed 5.72–5.83 m/s, peak 6.23–6.74 m/s. A regression test, `tests/test_speed_fixes.py`, checks that with the flags off the environment is bit-identical to the old behaviour.

The other flags of that round: `DARK_B_MAX` 5.0, `DARK_L_VNORM` 5.5, command ceiling `DARK_XMAX` 8.0, linear-x weight 0.5, tracking shape 0.08, progress margin 0.15, overspeed weight −1.0 with margin 0.25, merged drift on, smoothness exponent 2. Stair climb was capped at 2.2 m/s on the full arm. Drops ranged from 5 to 30 cm. Yaw-truth, a critic lane term, and a product kernel were set on some arms; their exact semantics were not re-read in the December compile.

Three terrain mixes, three seeds. Fractions are the training mix, and they sum to 1.

`C_full` is a quarter flat, a fifth grass, bumps at 5 and 10 cm, obstacles, stairs up, steep stairs, and drops. `C_nostairs` keeps the drops and drops the stairs. `C_field` is a field: flat, a lot of grass, bumps, and obstacles, with no stairs and no drops.

```mermaid
pie showData
    title C_field training mix
    "flat" : 25
    "grass" : 30
    "bumps 5 cm" : 15
    "bumps 10 cm" : 10
    "obstacles" : 20
```

```mermaid
pie showData
    title C_full training mix
    "flat" : 25
    "grass" : 20
    "bumps 5 cm" : 10
    "bumps 10 cm" : 10
    "obstacles" : 10
    "stairs up" : 8
    "stairs steep" : 7
    "drops" : 10
```

| Arm | Score | Scored falls of 21 | Robust speed | Nominal top | Max peak vx | Complete dash |
|---|---:|---:|---:|---:|---:|---|
| C_full | 51.09 ± 1.82 | 9.0 ± 2.6 | 0.86 ± 0.99 | **5.34 ± 0.28** | 6.04 ± 0.68 | **17.43 s**, seed 2 |
| C_nostairs | 50.84 ± 1.23 | 11.7 ± 4.0 | 0.48 ± 0.84 | 4.80 ± 0.42 | 5.68 ± 0.24 | none finished all three |
| C_field | **52.80 ± 4.11** | **7.7 ± 4.0** | **0.89 ± 0.87** | 4.98 ± 0.32 | **6.30 ± 0.28** | **17.79 s**, seed 0 |

```mermaid
xychart-beta
    title "Round C mean suite score"
    x-axis [C_full, C_nostairs, C_field]
    y-axis "score" 0 --> 60
    bar [51.1, 50.8, 52.8]
```

Standing-start 100 m, before the launch fix and after it. The "before" bar is the Stage-3 stick at 32.21 s. The "after" bars are the two seeds that finished every empty dash.

```mermaid
xychart-beta
    title "Standing 100 m time (s), lower is faster"
    x-axis ["before fix", "C_full_s2", "C_field_s0"]
    y-axis "seconds" 0 --> 40
    bar [32.21, 17.43, 17.79]
```

Head to head on envsuite v1.2.2, the three candidates that mattered:

| | Suite | Scored falls | Stair falls | Robust m/s | Nominal top | Empty 100 m | 10 kg 100 m |
|---|---:|---:|---:|---:|---:|---|---|
| `C_field_s0` (packaged) | 57.086 | 7 | 9 | 1.747 | 4.613 | 17.79 s, 3/3 | 31.87 s, 3/3 |
| `C_full_s2` (rank 1) | 52.957 | 7 | 0 | 1.940 | 5.653 | 17.43 s, 3/3 | 2/3, one 4 mm graze |
| `A3_s1` (no launch fix) | 58.698 | 4 | 7 | 1.831 | 4.551 | 32.21 s, 3/3 | 32.07 s, 3/3 |

`C_field_s0`, the one that was packaged, scored 57.086 with 7 scored falls and 15 non-survivals out of the wider 23, nine stair falls, robust speed 1.747 m/s, nominal top 4.613 m/s, a dash peak of 6.23 m/s, empty 100 m in 17.793 ± 0.114 seconds on all three seeds, and the 10 kg dash in 31.873 ± 0.012 seconds on all three, with zero lane exits.

`C_full_s2`, rank one on the selection key, scored 52.957 with the same seven scored falls but only twelve non-survivals and zero stair falls, robust 1.940 m/s, nominal top 5.653 m/s, dash peak 6.74 m/s, empty 100 m in 17.427 ± 0.046 seconds. One seed grazed the lane by 2 mm. The 10 kg dash finished two of three (18.54 and 18.18 seconds); the third grazed by 4 mm.

`A3_s1` still had the highest suite score, 58.698, and the fewest scored falls, four, but its empty dash was still 32.2 seconds. It had never received the launch fix.

`C_field_s0` was packaged because it was the policy that finished both dashes, empty and loaded, on every seed, without leaving the lane. It was not the highest score and it was not the rank-one key. That choice is the project's first explicit argument that a farm score is not the same thing as a robot you would hand to a driver.

The zero-submission verification of that package, still 22 November, is in the xfarm chapter. Nothing was pushed.

---

## 4. xfarm, the farms, and the `xterra` command

The team does not own the GPUs it trains on. `xfarm` is the job pipeline that hides that fact. Version 2.0.0 pins the environments package at v1.2.2 and wants Python 3.12 or newer. The jump from 0.3.1 added the `combined` command and moved the pin from v1.2.1. Scores from those two environment versions are not comparable. They live in different sections of the leaderboard, because v1.2.2 fixed a wheel curve that had been quietly capping every previous number.

A policy moves `new → smoke → submit → worker → score → publish → promote`. Jobs are JSON files on a `queue` branch, claimed by git commits. There is no server and no shared token. Git history is the audit log. Compute targets are Kaggle, Colab, a param queue, and the local machine. Train and eval are separate jobs. Secrets — an encrypted pool of Kaggle accounts — are shared out of band and are not in this tree.

`xfarm check` is the small gate every export walks through. Policy rate must be 50 Hz. The network must be a plain loadable stack. Laptop latency has a 5 ms p99 budget that only warns; the Pi budget is 20 ms. Mean action standard deviation must be at most 0.5. On the Round-C package the check passed rate and shape (360 to 16, four linear layers, 381,840 parameters) and latency (p50 0.556 ms, p99 0.734 ms, one thread). It warned on action standard deviation: the training checkpoint's `distribution.std_param` averaged 1.605. The exported TorchScript runs the deterministic mean. The organiser's later rule, under 0.3, is stricter than xfarm's 0.5, and nobody wrote down whether it applies to the checkpoint or to the exported file.

`xfarm combined` is three pipelines in one table. **E** is the envsuite farm. **O** is a sweep through the organiser starter kit. **R** is a sprint stress at a default 3.0 m/s, three seeds, plus a worst-case point, wheel-damping errors of half and double, and extra leg friction. A missing source marks the row incomplete. It never marks it pass. The gate wants the envsuite gate to pass, the flat organiser sweep to have no fall, every sprint point except the worst case to survive on every seed, and the nominal sprint to keep torque at or below 80 percent of available for runs of at most a tenth of a second. The score, 0 to 100, weights speed 0.40, robustness 0.25, tracking 0.15, terrain 0.10 and efficiency 0.10. Missing terms drop out and the rest renormalise. Pass ranks above incomplete, which ranks above fail. ```mermaid
pie showData
    title xfarm combined score weights
    "speed" : 40
    "robust" : 25
    "tracking" : 15
    "terrain" : 10
    "efficiency" : 10
```

The speed term is half "reliable speed over 3.44" and half "dash speed over 3.44", each capped at 1. The 3.44 m/s is free-wheel speed: 40 rad/s times 0.086 m. "Reliable" means the speed the chain actually reached, not the speed that was commanded. Any reported speed above 3.44 times 1.05 is flagged as legs pushing, or as a simulator exploit.

### What the farms score

`farm_base` is the envsuite v1.2.2 suite, 23 environments. The gate inside envsuite is torque above 80 percent of available for more than 0.1 seconds, or a self-collision, or tilt of 70 degrees or more. When `deploy.yaml` sets no maximum speed, v1.2.1 and v1.2.2 default `vx_max` to 5.0 m/s. v1.2 had used 3.0. The dash speed reference moved with that, 5.0 against 3.5. The exact picking logic was not independently verified.

`farm_speed` is five 100 m courses the driver steers: flat, grass at friction 0.6 with bumps no taller than 1.5 cm, marble at friction 0.4, 5 cm bumps, and 10 cm bumps. Full stick, standing start, seeds 0, 1 and 2, fifteen runs. Scoring version 1 was the mean time, and any fall or unfinished run wiped the farm. Version 2 scores each run as `100 · (100 / t) / 5.54`. A run at 5.54 m/s, which is 18.05 seconds, is 100 points. A fall is zero. A course is the mean of three runs. The farm is the mean of five courses, uncapped. The 5.54 m/s reference is written down as a choice, not a measurement.

`farm_real` is the list of things that might differ between the simulator and the robot: voltage, torque constant, proportional gain, command delay, observation delay, friction, rolling resistance, grass, marble, payload mass, payload centre of mass, a standing dash with payload, a push, a slope, an obstacle, uneven ground, a 60-second composite, and a turn at speed. Version 1 was a placeholder with no score. Version 2 is half the mean of the scenario scores plus half the worst scenario, on a 0–100 scale. The fifty-fifty split is a judgement, not a measurement.

In the Round-C results the farms had these sizes: base at revision 1 with 23 environments, real at revision 3 with 24, speed at revision 3 with 30.

### The command-line tool

`xterra` is the command in front of the farms. `doctor` checks git, GitHub, the sibling repositories and the git identity. On the Round-C day it said all good. `test` runs, publishes, and makes videos. `train` starts a run from a card, lists terrains, and compares runs. `simulate --smoke-only` does a laptop smoke, copies `final.pt` and `deploy.yaml` to the Pi over SSH with a checksum, and can drive a live loop over Wi-Fi with a USB gamepad. Physics in that mode waits for each action, so Wi-Fi delay does not change behaviour. A controlled delay is a separate flag. The Pi target is a host flag or `~/.xterra/pi.yaml`. `ship` checks readiness, packages, counts self-collision and leg-collision seconds, and can push to the organiser repository. In every November run that push was never made. `gpu_bench` and `cpu_bench` time the training hardware. `farm` lists farms, adds an environment or a scoring version, checks, releases and rescores.

On 22 November, against the packaged `C_field_s0`, with nothing submitted:

The smoke passed three farms of three. Base on a flat terrain sweep. Real on low friction: score 69.434, zero falls, 2.029 m/s, cost of transport 0.682, gate pass. Speed on the flat course: score 78.47, zero falls, 5.759 m/s, cost of transport 0.674, gate pass. Collision seconds on the flat sweep, the fine top-speed grid and the turn-at-speed case were 0.000 for self-contact and 0.000 for legs.

The full speed farm, job `xterra_5040`, scored **84.451**. All fifteen 100 m runs finished. Zero falls.

| Course | Points | Mean time | Notes |
|---|---:|---:|---|
| Marble | 100.80 | 17.91 s | about 5.82 m/s |
| Flat | 99.74 | 18.10 s | |
| Grass | 87.03 | 20.74 s | |
| Bumps 5 cm | 75.22 | 24.01 s | |
| Bumps 10 cm | 59.46 | 30.37 s | |
| Farm | **84.451** | | 15/15 finished, 0 falls |

```mermaid
xychart-beta
    title "farm_speed course score, C_field_s0"
    x-axis [marble, flat, grass, "bumps 5", "bumps 10"]
    y-axis "points" 0 --> 120
    bar [100.8, 99.7, 87.0, 75.2, 59.5]
```

```mermaid
xychart-beta
    title "farm_speed mean 100 m time (s)"
    x-axis [marble, flat, grass, "bumps 5", "bumps 10"]
    y-axis "seconds" 0 --> 35
    bar [17.91, 18.10, 20.74, 24.01, 30.37]
```

A five-degree cross slope scored 67.212, all three seeds. A hard stop on flat scored 61.483, all three. Across a 28-scenario aggregate the score was 60.620, with 7 falls, 0.600 seconds of self-collision and 0.013 seconds of leg collision.

The real farm, job `xterra_5038`, scored **46.237**, which is half of 59.488 plus half of 32.987. The minimum was the standing 250 N push. Twenty-three of twenty-four scenarios had zero falls. Trial survival was 264 of 267, 98.88 percent. Only the stress push fell, three times; twelve of fifteen trials survived it. Leg-collision seconds were zero. Self-collision seconds were 2.760, and only inside that standing push, which the robot survived. Scenario scores at full survival included grass 80.07, marble 77.21, low friction 69.43, the cross slope 67.21, the hard stop 61.48, 10 cm steps 50.61, a lateral shuffle 43.98, and the standing push 32.99.

| Farm | Job | Score | What the score is made of |
|---|---|---:|---|
| Speed | `xterra_5040` | 84.451 | mean of five courses; 15/15 finished |
| Base | `xterra_5031` | 57.086 | 23 environments; 509/516 scored survival |
| Real | `xterra_5038` | 46.237 | half of 59.488 plus half of 32.987 |

```mermaid
xychart-beta
    title "C_field_s0 farm scores"
    x-axis [speed, base, real]
    y-axis "points" 0 --> 100
    bar [84.5, 57.1, 46.2]
```

The base farm, job `xterra_5031`, scored **57.086**. Robust speed 1.747 m/s, a 6.65 percent degradation under stress. Nominal top speed 4.613 m/s. Scored survival 509 of 516, 98.64 percent. Seven scored falls: four on high-speed stairs at 3.5 m/s or more, seed 0, and three on an extreme push. Drop stress survived 12 of 15. Stair stress survived 7 of 12.

The combined sprint, 16 conditions times 3 seeds, survived 48 of 48 gated trials at 3.169 m/s with 0.75 degrees of yaw drift. Voltage at 90 percent still made 3.072. Wheel damping at half made 2.952. Wheel damping at double made 3.281. The only ungated point, `combined_worst` — 90 percent voltage, 30 and 15 ms of command delay, 20 ms of observation delay, friction 0.4, 10 kg, and three lateral pushes of 1.1 m/s while travelling at 3 m/s — tipped at 4.3 to 5.3 seconds.

The organiser starter-kit suite, `dark`, recorded **101 of 101 rollouts with zero falls**: 31 flat, 17 each of flat, uneven and stair terrain sweeps, 10 with 10 kg, and 9 in a 0-to-8 m/s sprint. On flat, forward-speed error was 0.121 m/s rms, yaw error 0.354 rad/s rms, the linear tracking exponential 0.746, mean leg torque 7.63 N·m, mean wheel torque 1.03 N·m, cost of transport 0.577. With 10 kg the forward error rose to 0.429 m/s, leg torque to 14.62 N·m, and cost of transport fell to 0.471. Steady state in the sprint pass was 5.491 m/s.

The envsuite gate on v1.2.2 was false. Joint torque exceeded 80 percent of available for more than a tenth of a second at half a metre per second and in turns. Leaderboard entries that passed the gate sat around 70.3 to 73.9 points and took 31.78 seconds to dash. The team's own gate-failing policy was faster and illegal by the torque rule. A stationary sideways command and an in-place yaw command are held near zero by the wrapper's guard. Steering while moving tracks. High-speed stairs: `C_field_s0` was clean up to 3.25 m/s (17 of 17 in the dark suite at or below 2 m/s, 47 of 51 in the stair sweep). `C_full_s2` was 51 of 51 in the stair sweep and 18 of 18 in stair stress.

Three documents count the dark rollouts differently: 101 of 101 in the report, 82 of 82 in the model card, 92 of 92 in a payload variant of the summary. They are different subsets of the same day. Timing experiments that sized the eval runtime — serial video, parallel dash, a probe — exist as folder names and were not read into the compile.

---

## 5. The environments, the benchmarks, and `dark`

`environments`, called envsuite in the job system, is the suite the farms run. v1.2.2 has the 23 base environments. The bug v1.2.2 fixed is worth telling slowly, because it moved every speed number that came before it.

v1.2.1 had written 40 rad/s into the wheel torque-speed curve as the zero-torque point. Forty is the speed the wheel is allowed to be commanded to. The curve's true no-load speed is 45. So the free wheel stopped at 3.09 m/s instead of 3.44, and at 3 m/s only 1.79 N·m remained instead of 3.14 N·m. That shortage tripped the torque gate during ordinary cruising. v1.2.2 puts 45 back in the curve. Forty still caps the targets. The wheel reaches 40 rad/s, which is 3.44 m/s. After 3 December, with the real ceiling at 33 to 35 rad/s, that whole argument moves down to 2.84–3.01 m/s, and the v1.2.2 numbers become an upper world the hardware no longer matches.

Scenario names that show up in results: terrain sweeps on flat, uneven and stairs; a fine top-speed grid; turn at speed; standing dash; standing dash with payload; a 60-second composite; stress on voltage, torque constant, proportional gain, friction, push, rolling, obstacle, slope, stairs, drop, command delay, observation delay, payload mass and payload centre of mass; the five courses; a 5-degree cross slope; a hard stop; 10 cm steps; a lateral shuffle; a standing 250 N push; low friction.

`benchmarks` holds a leaderboard CSV the team treats as read-only, and a password-protected site the team does not publish to from this workflow. Organiser updates landed on 5, 10, 13 and 21 November, on 1 December ("updated"), on 2 December ("underway"), and on 3 December as a re-evaluation of all 23 teams.

`dark` is the organiser starter-kit fork: the sim-to-sim script, the exporter, the hidden-eval shell, and `submission/`, which is the only place the organisers load from. The files they load are `final.pt`, `final_weights.pt`, `deploy.yaml`, `agent.yaml` and `MODEL_CARD.md`. The exporter's check loads the TorchScript and, for the November bundle, prints that observation 360 becomes action shape (1, 16). Raw `rsl_rl` checkpoints are rejected. Anything the importer cannot import is rejected. November runs never modified `dark` from the team's side and never pushed. macOS ships bash 3.2, and the ship-check scripts trip on empty arrays there; the workaround is to avoid expanding an empty array. By 5 December `dark/submission/` carries the single-network model card, and the tree also has folders for a single network, `combined_v2`, and a gear composite.

The organiser's own benchmark package — `run_benchmark.py`, a rollout engine, scenarios, a hardware filter, the contract, a report — lives in this tree as `official_bench_package` and again inside the V3 bundles. On 5 December an audit found that copy still using a linear DC leg law. That story is in the last chapter, because it changes what the 46-out-of-86 number means.

---

## 6. The GPU runner

Training jobs do not start on the laptop. They start as cards.

GPU_Runner lets a teammate run a job on three server groups while holding only GitHub access. Passwords stay on a bridge machine. You push a job card, a YAML file, to GitHub. The bridge — one instance, living on the A100 machine — assigns it. Results come back under `results/xterra_####/`. Code lives under `release-src/<name>/`. Before the job is sent, the ledger records the intent in a state called `submitting`, with a token, and the Slurm job is tagged with that token. That is how a job is not duplicated and not lost.

A card names a goal, a submitter, the code, the command, the setup, an hour estimate, a bot count or a VRAM estimate, the GPUs, the CPUs, and the server.

The servers are an A100 box with five 40 GB cards and no time limit, started directly; an H100 box of MIG slices through Slurm with a 36-hour limit; and Rudra, two 80 GB A100s per node through Slurm, 96-hour limit, login nodes behind one address, a pool of two connections, retry and backoff. `gpu-runner connect rudra` lasts eight hours. An older queue, paramfarm, still exists on Rudra, with its own states and an SSH control socket.

Job states the board has actually shown: submitting, queued, running, done, failed, out of memory, cancelled, refused. Server health: healthy, degraded, stale, unreachable.

The November farm jobs used the five-thousands: `5016`–`5021` for Stage 3, `5025`–`5030` for Round C, `5031`, `5038` and `5040` for the three farms. A later board snapshot, copied on 4 December 2026 at 04:04 IST, uses a different series, in the twelve- and thirteen-hundreds, and the two numberings were never reconciled. At that snapshot the A100 was healthy, ten of ten checks, and the H100 and Rudra were unreachable. Free memory on the five 40 GB cards ran from about 14 GB on a busy card to about 31 GB on idle ones. Jobs the board lists as done include sim-to-real domain-randomisation arms from `C_full_s2` (motor, kp, latency), fine-tunes of team RMA checkpoints r10j and r10k described as an X1 driving policy and an X2 stair curriculum, an X3 hedge of the r10j recipe, brake and roll sprints under an `sf_` prefix, an S2 grip expert, Pacejka tyre physics, and later vectorised estimator stages. Several S2 and S3 jobs failed. Two sim-to-real arms ran out of GPU memory and were told, in the board's own words, that the card needed fewer bots or a bigger GPU. The results of those board rows were not read into the knowledge compile. What the board proves is that the December training, the sim-to-real randomisation, and the failed estimator experiments all went through this bridge, on the A100, while Rudra was down.

There is a second, narrower GPU path for Isaac. `isaac-policy-bench` rents a Vast.ai instance with Isaac Sim 5.1.0, converts the robot, builds a dry and a wet amateur pitch, records a 100 m dash, and insists the PhysX solver stay at its defaults. The script comments say to pull results and destroy the instance, because the GPU bills until you do. No Isaac result for a team policy was found. The ops-kit Isaac scripts, written for Isaac Sim 5.1 and Isaac Lab 2.3.2, were in the same state on 1 December: written, not run.

A fine-tuning card format, `farm-param`, sits beside the runner: arms, sweeps, a smoke, a stop-after stage, automatic confirmation of seeds whose screen passed. It is how a small change is supposed to become a queued job instead of a laptop overnight.

---

## 7. December training, and the day the reward started paying for collisions

### What the organisers saw

On 29 November the team submitted `sf28`, a sprint stack: a mid gear called `sf_L23` and a sprint gear called `H15b`, trained by `train_sprint_p50`, `train_smooth9`, `train_rt10` and `train_sf`. On 30 November the organisers evaluated it. Five falls: three on a 25-degree slope, two with a 10 kg payload. Six self-contact rows. One of them was a 145-step touch of the rear-right calf into the hip, about 20 N, on flat ground at a command of +11 m/s, and the robot did not fall. Near misses of 1.3 cm at +8 m/s, 2.7 cm at +10, and 2.7 cm at 15 degrees and +11. Peak speed **9.18 m/s** at command 8. Commands 9, 10 and 11 collapsed to 6.6–6.8 m/s. The 10 kg payload with its centre of mass shifted by (+5, +5, +10) cm flipped the robot at commands +8 and +9, nine to ten seconds in. The 25-degree falls all happened two to three seconds after the start, calf into hip on all four legs, contact forces up to 101 N. Standing still on 15 degrees, the robot slid backward at 0.56 m/s.

That 9.18 m/s is the highest speed the organisers have recorded for team 5709. It is an overshoot above a command the network was not really trained to hold, and it sits in a particular place relative to the speed proof, which comes later: above the best gait the proof could construct, below the bound that says 9 m/s is not forbidden.

On 1 December the leaderboard showed the next submission, `combined_v2`: a router that uses an mk9 base net below 3 m/s and the sf28 stack above it, with the sprint gear disabled and a cap `HG_VMAX` of 7.9 m/s. Two falls, one self-contact, maximum forward speed 7.02 m/s. The best board entry that day, IIT_8511, had zero falls, zero self-contacts, and 8.48 m/s. The team's own sims of `combined_v2` put the 100 m at 19.8 to 22.8 seconds. The same day, `ops_kit` was created: a Pi simulator, a 78-case bench, Isaac scripts, and a reward-fix note. The mean-action-std rule was said again, with emphasis.

### The seven conflicts

The 1 December note is the second reward audit, and it is about `sf28` and the mk9 base, not about the November sets. Its conclusion is blunt. Above about 6.5 m/s the quadratic speed bonus is worth 10 to 80 per step. A self-contact costs 1. A one-centimetre clearance violation costs 0.3. Only a fall ends the episode. The policy is paid to touch.

The mid-gear bonus is `2.5 (v − 4)²`: 10, 22.5, 40, 62.5 and 84 at 6, 7, 8, 9 and 9.8 m/s. The sprint bonus is `4.5 (v − 5.5)²`: 1.1, 10.1, 28.1, 55.1 and 83.2 over the same speeds. Clearance shortfall costs 0.48 at 1 cm, 1.92 at 2 cm, 4.32 at 3 cm. That arithmetic matches the 30 November report exactly: contacts and near misses at 8 to 11 m/s, falls only on the 25-degree ramps and the shifted 10 kg payload at 8 to 9 m/s.

Per-step speed bonus against a flat contact cost of 1. The bonus figures are the note's own arithmetic, tagged there as calculated, not as a logged return.

| Speed (m/s) | Mid bonus `2.5(v−4)²` | Sprint bonus `4.5(v−5.5)²` | Self-contact | Clearance at 1 cm |
|---:|---:|---:|---:|---:|
| 6 | 10 | 1.1 | 1 | 0.48 |
| 7 | 22.5 | 10.1 | 1 | 0.48 |
| 8 | 40 | 28.1 | 1 | 0.48 |
| 9 | 62.5 | 55.1 | 1 | 0.48 |
| 9.8 | 84 | 83.2 | 1 | 0.48 |

```mermaid
xychart-beta
    title "Per-step speed bonus versus a self-contact of 1"
    x-axis ["6 m/s", "7", "8", "9", "9.8"]
    y-axis "per step" 0 --> 90
    line [10, 22.5, 40, 62.5, 84]
    line [1.1, 10.1, 28.1, 55.1, 83.2]
    line [1, 1, 1, 1, 1]
```

The first line is the mid-gear bonus, the second the sprint bonus, the third the self-contact cost.

Seven conflicts were named.

| | Conflict | Repair that was written down |
|---|---|---|
| C1 | Bonus dwarfs contact and clearance | scale the contact by the bonus; clearance weight −40; terminate sprint contacts above 30 N |
| C2 | Nothing guards calf into hip | barrier −20, margin 0.25 rad |
| C3 | Overspeed free from 7 to 8.5; commands above 8.5 unseen | overspeed on every command, slack 0.3; clip inside the policy |
| C4 | Only one term notices payload and friction | one safe reference speed in every speed term |
| C5 | Slopes never trained past 12° | 15–28° on about 15% of tiles; orientation relative to the slope |
| C6 | Hips lock, so yaw dies with speed | hip limit grows by 0.15 times the yaw command |
| C7 | Payload latch at 3.0 can refuse an empty sprint | remove the latch; check on the real robot |

**C1.** Speed versus contact. The proposed repair multiplies a contact by `(5 + bonus_weight · (v − v0)²)`, raises the clearance barrier to weight −40 with scale 0.03, and in the sprint terminates on a self-contact force above 30 N.

**C2.** Nothing guarded the pair that actually touched. sf28's clearance term watches wheel-to-wheel distance on the same side, front-left to rear-left and front-right to rear-right. The falls were calf into hip. The proposed barrier is weight −20, margin 0.25 rad, around a calf limit of −2.80 rad.

**C3.** Overspeed between 7 and 8.5 m/s was free, and the network never saw commands above 8.5. Command 8 peaked at 9.18. Commands 9 to 11 gave 6.6 to 6.8. The proposed repair puts an overspeed penalty on every command, with 0.3 m/s of slack, and clips the command inside the policy. `HG_VMAX` is that clip. The cause of the collapse above 8.5 is marked as a hypothesis.

**C4.** Payload and friction taper inside one term. Every other speed term still demands the full command under 10 kg. The repair is one reference speed, the minimum of the command and a safe speed, used everywhere, and a lower floor on body height, 0.41 down to 0.38 m, when the payload exceeds 5 kg.

**C5.** Slopes were never trained past 12 degrees, and the posture terms fight the slope. Holding still on a slope needs a wheel-speed offset just to cancel the downhill component: about 1.25 N·m and 1.4 rad/s empty on 15 degrees, 2.04 N·m and 2.3 rad/s empty on 25 degrees, and with 10 kg about 1.80 N·m (2.0 rad/s) and 2.93 N·m (3.3 rad/s). The repair puts 15-to-28-degree ramps on about 15 percent of tiles, in short three-to-four-metre runs, and judges orientation relative to the slope at 0.6 times the slope angle.

**C6.** Hips lock at speed, so yaw at speed dies. The base branch turns at 27 to 30 percent of the commanded yaw at 1–2 m/s and at 10 to 18 percent at 3 m/s. The repair loosens the hip limit by 0.15 rad times the yaw command.

**C7.** A payload latch at 3.0 gates the sprint inside `combined_v2`. The payload estimate can rise above 3.0 on an empty robot. Real friction and backlash may trip the latch and refuse to sprint. The repair removes the gate and checks it on the real robot in the practice slot. That check has no result in the files.

The sf28 stack, for the record: mid bonus +2.5 above 4 m/s, sprint +4.5 above 5.5, directional progress +6, self-collision −1, same-side wheel clearance −12, a low body at −150 and a high body at −30 inside a height band of 0.41 to 0.485 m. Terrain mix a quarter flat, 0.15 grass, a quarter five-centimetre bumps, 0.10 wave, 0.10 ten-degree slope, 0.15 obstacles. Payload 5 to 12 kg in half of episodes, centre of mass ±7 cm in the plane and from −2 to +14 cm vertically, friction 0.3 to 1.1, delay at most 20 ms, pushes 100 to 300 N.

The note included a four-day plan: a baseline bench of `combined_v2`, the 30 November sf28, `C_full_s2` and `mk7_v1`, then fine-tunes against C1 through C5, with a gate such as a full dash in 14.5 seconds or less. It was a plan. No results from it were found. The new reward functions live in `ops_kit/rewards/fixes.py`, written in the style of the mjlab reward API. The workspace that wrote the bench on 1 December had no MuJoCo and no torch, so that 78-case suite was not executed there. Scoring was tested on synthetic results. The scene builder was run against the real model. The viewer was exercised. The first real run was left to the team.

### The single network

The December model card describes a two-stage recipe on cylindrical wheels, radius 0.086 m, half-width 0.027 m, six-dimensional contact, 0.5 ms RK4. Leg braking uses the organisers' flipped curves and the pessimistic 60 and 85 percent variants. Wheel speed is randomised across 32 to 36 rad/s, half the time as joint damping and half as a reduced no-load speed. Episodes are half clean (no delay, no noise) and half noisy (10 to 30 ms of delay, uniform sensor noise).

Stage 1 distils two teachers into the 768-512-256 MLP with a phase-safe DAgger. One teacher is stability and push recovery from 0 to 5 m/s, with 250 N pushes at the hip and during braking, on rough ground and with payload. The other is high-speed trot, yaw and ramps: flat sprints above 5 m/s, turns, and ±25-degree ramps. A left-right mirror loss has coefficient 0.07. Episodes that fall or touch themselves are filtered out.

Stage 2 is thirty iterations of safety-constrained PPO on CPU, warm-started from stage 1, with five iterations of critic warmup, a KL anchor of 0.85 (doubled on flat sprints above 5 m/s), mirror coefficient 0.06, an immediate −50 termination on any fall or self-contact, and 75 percent of the data on the 250 N pushes and the compound rough and payload worlds, under the 32–36 rad/s wheel limit.

| Suite | Wheel | Falls | Contacts | The number that matters |
|---|---|---:|---:|---|
| Stress, 83 cases | 33, lower no-load | 1/83 | 0/83 | 4/4 pushes, peak 6.09 m/s |
| Stress, 83 cases | 33, damping | 4/83 | 0/83 | 3/4 pushes |
| Stress, 83 cases | 40 | 4/83 | 0/83 | 4/4 pushes, 5/6 yaw, peak 6.09 |
| Official battery | 40 | 0/69 | 0/8 | no push falls, no stand drift |
| Generalisation, 40 runs | 40 | 0/40 | 0/40 | no knee under 8 cm |
| Ramps ±20° and ±25° | 40 | 0/12 | 0/12 | 12/12 |
| Clean sweep, cmd 3–9 | 33 / 35 / 40 | 0/28 | 0/28 | peaks 5.15–5.22 / 5.54 / 5.50 |

In the team's own MuJoCo the card reports: on an 83-scenario stress bench at 33 rad/s via lower no-load, 1 fall of 83 and 0 self-contacts, 77 of 83 hard-safe, 4 of 4 pushes of 250 N survived, peak 6.09 m/s. The same bench with damping at 33 rad/s: 4 falls, 0 contacts, 3 of 4 pushes. At 40 rad/s: 4 falls, 0 contacts, 4 of 4 pushes, 5 of 6 yaw cases, peak 6.09. The official battery: 0 of 69 falls, 0 of 8 self-contacts, no push falls, zero stand drift. A 40-run generalisation battery: 0 falls, 0 contacts, no run with a knee under 8 cm. Steep ramps at ±20 and ±25 degrees: 12 of 12. A clean speed sweep, commands 3 through 9, at 33, 35 and 40 rad/s: 0 of 28 falls, peaks 5.50 (at 40), 5.54 (at 35) and 5.15–5.22 (at 33). Across the card, zero self-collisions in 297 runs. The card also says the network is about 0.13 ms on x86 at one thread and about 3 to 5 ms on a Pi 4. The Pi half of that sentence is not supported by any measurement on the team's board.

The bundle's instructions for the two finalists add: A is the zero-contact candidate under the new wheel limit, with the numbers above. B passes 74 of 84 and is safe on 80 of 84 at 40 rad/s; 77 of 83 pass and 82 of 83 are safe at 33 rad/s damping, with 1 fall and 0 contacts; 6 of 6 yaw; clean peaks 6.15–6.24 m/s and 5.47 at 33 rad/s; 10 of 12 ramps at ±25 degrees. B had 4 falls and 2 contacts on the lower-no-load 33 rad/s bench, and 1 of 8 contacts on the official battery. The Pi bench on 4 December contradicts the ramp and dash claims of both. That contradiction is the point of the HIL chapter.

### The composite, and the experts inside it

`FINAL_V3_ORIG_STAIR` is not the single MLP. It is a router, `V3LowComboPolicy`, thirteen stateful heuristic layers deep, packing a low-speed roll net, a mid gallop, a high sprint, a stair walker, and a velocity estimator into one TorchScript file of 7,784,111 bytes, SHA-256 beginning `7b07433f`, zero standard-deviation tensors, scrubbed so that fifty steps are bit-exact. The router was built because a learned gate had already failed.

The delay machinery was fixed first. An old observation-delay buffer had been clamping delay to `decimation − 1`, which is 19 substeps. A circular buffer of at least 60 substeps replaced it, enough for 30 ms and more. Training then mixed four sim-to-real profiles, 20 percent off, 30 percent standard, 30 percent nominal, 20 percent tail, ramped linearly instead of the old curriculum that stalled between a quarter and a half. Wheel speed was randomised from a 45 rad/s world down toward the new limit: three quarters of episodes uniform between 32.5 and 36, one quarter between 36 and 40. The exported container keeps at most two networks live per step. Mid and high are a few hundred graph operations. The roll net still wraps an inner composite and is the heavy path.

Mid was warm-started from a V2 mid that had zero falls across eighty runs, then fine-tuned 400 iterations on 8192 environments, learning rate 8×10⁻⁵, action noise from 0.30 down to 0.22, with payload on 35 percent of episodes from 0 to 12 kg, hip pushes, hard braking, and a terrain mix of flat, grass, bumps, wave, ten-degree slope and obstacles. Speed commands ran from 1.8 to 7.5 m/s. Self-collision weight −40, brake-pitch −12, launch-pitch −8. Alone, it held 7 m/s at 6.15 and dashed 100 m at 6.59.

High was warm-started from a sprint temporal-convolution net, through a 300-iteration blend that tried to make the mid-to-high handoff last 0.30 to 0.60 seconds, then 400 iterations at learning rate 4.5×10⁻⁵, noise 0.28 down to 0.22, commands 5.5 to 11.5 m/s, flat ground only, no payload, no force pushes, self-collision weight −60. Alone, it held 7 m/s at 8.43 and dashed at 8.90.

The roll net was imported, not retrained. It had scored perfectly on lateral walking at half a metre per second, on four-wheel rolling at 2 m/s, and on a push at 5 m/s with the wheel cap at 33 rad/s. It did not see the new payload randomisation, the wheel delay, or the stall recovery at the new ceiling. The stair net was trained in mjlab with an affine action adapter — a gain, a residual, a per-joint mask — and a later attempt to fine-tune it inside the team's trainer without that adapter dropped the official bench from 42 of 86 to 36 of 86. Putting the original stair weights back raised the score to 46 of 86. The velocity estimator takes the 360-observation plus two exponential moving averages and cuts speed error by ten to fifty times in a gallop, down to roughly 0.02–0.17 m/s at a 33 rad/s wheel cap. In rolling it over-reads by 3.5 to 3.9 m/s. Every router gate that trusts it at low speed is therefore wrong.

A PPO trained to blend frozen mid and high collapsed. The transition penalty — three times the attitude cost, plus 1.5 times the absolute change in the blend weight over a 20-step ramp — was worth more than the speed reward once the sim-to-real scale was 1. The blend weight on high went to 0.0001 and stayed there. The router that shipped is five deterministic patches on top of the thirteen layers: a pitch high-pass so terrain ripple counts, a slower recovery after rough ground and the removal of an instant-jump bypass that had stalled an earlier manual router at 2.21 m/s, a clamp that will not command reverse until the body is actually slow, a bailout from high speed when the gravity vector or the pitch rate says the robot is flipping, and a slope lock that forces the stair net and caps the command at 1.3 m/s when the slope estimate is large.

```mermaid
xychart-beta
    title "Official bench passes out of 86"
    x-axis [baseline, manual, "bad stair", "shipped stair", "no pitch+hold"]
    y-axis "passes" 0 --> 86
    bar [4, 42, 36, 46, 60]
```

The last bar is the ablation with both the pitch-offset layer and the hold layer off. It was measured on the bench whose leg curve was still the linear one.

| Block | Shipped composite |
|---|---|
| Full gate | 46 / 86 |
| Hard safety | 49 / 86 |
| Falls | 19 |
| Self-contact runs | 18 |
| Latency | 2 / 2 |
| Pushes | 1 / 4 |
| Compound | 2 / 3 |
| Slopes | 3 / 5, 0 falls |
| Yaw | 6 / 6 |
| Medium Monte Carlo | 28 / 60 |

On the 86-scenario hardware-realistic bench the composite went from a 4-of-86 baseline, to 42 of 86 with a manual router, back to 36 when the stair net was the wrongly adapted one, and to **46 of 86** with the original stair weights. Forty-nine of 86 pass the hard safety gate. Nineteen falls. Eighteen self-contact runs. Latency cases 2 of 2. Pushes 1 of 4, three falls. Compound 2 of 3. Slopes 3 of 5 with no falls. Yaw 6 of 6. The 90-second mission survives and does not pass, at 6.30 m/s. The medium Monte Carlo block is 28 of 60, with 15 falls and 14 contacts. A 200-run matrix on the same experts, before the stair revert, scored 14 of 20 with the sim-to-real layer off, 13 or 14 of 20 on the standard profile, **16 of 20 on nominal at both 33 and 35 rad/s with zero falls**, 11 of 20 on hard, and 4 or 5 of 20 on the delay profile. Dash peaks on that matrix sat between 7.5 and 8.4 m/s depending on profile and wheel cap.

Nine failures were still open when the bundle was written: the router refuses to upshift and the robot crawls on flat ground after a disturbance; transitions between the four gaits are late or false under noise; pushes still drop it; braking still flips it; the stair blend is a hard tenth of a second in action space on top of a pitch offset that has already moved the legs; downhill hold drives the legs into each other because one layer overwrites the wheels while another adds open-loop thigh and calf offsets; ten kilograms makes it bow; and policies trained with the delay buffer still fail forty of the eighty-six realistic cases. An ablation somebody ran and wrote into the follow-up prompt says turning the pitch-offset layer off gains 10 to 13 passes, and turning off both that layer and the hold layer reaches 60 of 86. Those ablations are the reason the 5 December plant audit exists. They were measured on a bench whose leg torque law was the wrong one.

### The RARL pair

MODEL_A and MODEL_B share a checkpoint: a bounded-adversary risk-averse run, warm-started from an 8.9 m/s, 25-frame temporal-convolution rotary gallop. The adversary scales from 0.15 to 1.0, with a force cap of 125 times that scale in newtons and a rolling two-second impulse cap of 23.8 times the scale. Random pushes of 140 to 240 N sit beside the league. Domain randomisation is an observation transport delay of 0 to 10 ms, an action delay of 0 to 25 ms, an IMU low-pass at 15 to 30 Hz with up to 25 ms more delay, ±12 percent motor asymmetry per joint, armature and friction randomisation, a gyro bias of ±0.03 rad/s, a tilt of ±2 degrees, gravity fixed at 9.81, and a wheel band of 32 to 35 rad/s from the first iteration. Deployment blends roll, mid, the high-speed net, stair and lateral skills with a 300 ms smoothstep, a transition-only slew on the legs, a rough-ground detector that does not false-trigger on speed, and a 50 ms time-to-collision barrier from a two-dimensional kinematic model of the same-side wheels. MODEL_B adds a sprint-gated self-collision guard.

Their own MuJoCo cards, 0.5 ms RK4, are kinder than the Pi ladder. MODEL_A: zero falls on the diagnostic five, on a seven-case quick battery at 33 rad/s (dash peaks 8.30 and 8.14 m/s at 0 and 20 ms), on a six-case hardware stress with zero contacts, and on five transition cases. Three unseen seeds repeat the quick battery with a dozen contacts and no falls. At 32 rad/s, zero of seven falls. At 35, zero falls and 22 contacts. Extreme earth falls once, on a 300 N storm with 50 ms of delay, and passes a wet 25-degree slope with 15 kg. A 92-scenario downhill matrix passes 90. MODEL_B trades speed for contacts on the nominal quick battery: zero falls and zero contacts, dashes at 6.28 and 8.01 m/s, and the same shape of remaining failures — one fall in the storm, a fall at the 32 rad/s edge on a steered 20 ms dash, 22 contacts at 35 rad/s, 163 contacts when the wheel model is damping rather than a lower no-load speed. The damping-versus-no-load split, again, changes the contact count by two orders while the fall count stays at zero. That is a reminder that "zero self-collisions" in a card is a statement about one wheel model.

The Pi did not agree with the cards. The ladder results are in the HIL chapter.

---

## 8. How fast the hardware can actually go

No time-stepping simulation was used for this. MuJoCo was a calculator: forward kinematics, the mass matrix, inverse dynamics. The proof reads the constants file, the XML and the URDF, and tags every number with a file and a line.

Wheel-only motion, any controller, any gait that does not step, is strictly slower than 3.440 m/s. The no-load intercept is 3.870. Steady rolling can approach the bound. It cannot cross it. A policy that reports 6 m/s without a leg gait is either stepping or cheating.

Any gait, level trunk, some wheel always in contact, is at most 16.40 m/s. With the URDF's knee range instead of the constants, 17.33. The bound does not depend on friction, battery power, or the braking curve, which is why those three are left as symbols and never guessed. Adding flight and pitch activity loosens it by 4.943 times the flight fraction and 0.557 times a pitch-activity measure.

A reduced sagittal model, necessary conditions, the official curve, generous braking, grid-searched, is at most 13.22 m/s. A gait the proof actually constructed, same model, conservative braking, reaches at least 8.617 m/s. Both of those are conditional on the model class. The binding constraints are joint speed limits times lever arms. At the constructed optimum the thigh is at 16.68 rad/s, about 88 percent of 19.03, under stance load, and the swing has to get back in time.

| Bound | Speed | What it is |
|---|---:|---|
| Wheel only, any controller | < 3.440 m/s | proved; 3.870 is the no-load intercept |
| Same, after 3 Dec, 33 / 35 rad/s | 2.84 / 3.01 m/s | computed from the new ceiling |
| Constructed gait, conservative braking | ≥ 8.617 m/s | one gait that works in the reduced model |
| Reduced model, necessary conditions | ≤ 13.22 m/s | grid supremum, generous braking |
| Any gait, level trunk, a wheel down | ≤ 16.40 m/s | hard ceiling, not attained |
| Organiser peak for this team, cmd 8 | 9.18 m/s | inside 8.617–13.22, and an overshoot |

```mermaid
xychart-beta
    title "Speed bounds and the fastest numbers on record (m/s)"
    x-axis ["roll 33", "roll 40", "clean MLP", "Round C", "F3v9", "board vx", "OB peak", "constructed", "sf28 peak", "necessary", "ceiling"]
    y-axis "m/s" 0 --> 18
    bar [2.84, 3.44, 5.54, 6.74, 7.46, 7.02, 6.09, 8.62, 9.18, 13.22, 16.40]
```

"roll 33" and "roll 40" are ceilings, not achieved speeds. "clean MLP" is the 35 rad/s zero-noise peak, 5.54. "Round C" is the 6.74 dash peak. "board vx" is `combined_v2` at 7.02. "OB peak" is the single-network stress-bench peak, 6.09. "constructed", "necessary" and "ceiling" are the proof. "sf28 peak" is the organiser's 9.18.

So 9 m/s is not excluded by the hardware ceiling — the ceiling is 1.82 times 9 — and it is impossible on wheels alone, where 9 is 2.6 times the rolling bound. The realistic band is 8.617 to 13.22. Nine metres per second is 0.38 m/s, 4.4 percent, above the best gait the proof could write down. Another team posted an 8 m/s run on the official simulator on 13 November, which sits inside every bound. The organisers' 9.18 m/s peak for this team sits above the constructed gait and below the necessary-condition bound: consistent with a stepping gait under the official curve, not evidence that the proof is loose, and not evidence that 9.18 is a speed the policy can hold. The Round-C dashes at 5.7 to 5.8 m/s mean are above the rolling ceiling, so they are leg gaits, which is what the CPG was for. Under the 3 December wheel change the rolling ceiling falls further, and the argument only gets sharper.

The proof's limitations are numbered L1 through L16 in its own file. The three quantities it refuses to invent — ground friction, battery power, the braking curve — are the same three the HIL rig has to assume when it leaves the proof and tries to simulate a robot.

---

## 9. The benches that stand between the trainer and the robot

Several things in this tree are called a sim-to-real bench. They are different instruments.

| Bench | Question it asks | Result in the files |
|---|---|---|
| `farm_real` | guessed hardware errors, half mean and half worst | 46.237 on `C_field_s0` |
| Combined sprint | does 3 m/s survive voltage, damping, friction | 48/48 gated; worst case tipped |
| 30-factor bench | how much assumed imperfection, four levels | no team-policy result found |
| Drive world + gate | nominal and hard profiles, 21 cases | gate documented; named-policy result not in the compile |
| 78-case organiser mirror | their sim, their fall rule, their motor law | written 1 Dec; not executed that day |
| HIL | real Pi compute, Mac body, rig kept out of the delay | finalists and the RARL ladder |
| Isaac | a second engine, solver left at its defaults | scripts only |

**The real farm** asks whether a list of guessed hardware errors hurts the November policy. Its score is half the average and half the worst. The 22 November numbers are in the xfarm chapter. It has no 25-degree ramp and no shifted-centre-of-mass payload at 8 m/s, which is why its fall count cannot be lined up against the organisers' 30 November report.

**The combined sprint** asks whether 3 m/s still works when voltage, damping and friction move. Forty-eight of forty-eight gated trials survived. The worst case, ungated, did not.

**The factor bench** (`bench_review`, package envsuite) asks a different question: before this policy goes on the robot, how much imperfection can it take? Thirty factors, four levels each from mild to severe, an all-at-once Halton stress, a worst-case search, a margin per factor, an HTML report. It runs in plain MuJoCo on CPU, and it will load a `.pt`, an ONNX file, or a Python wrapper, on any of 39 upstream environments plus four built-in scenarios. Every range is marked assumed. A pass means the policy tolerated those assumed ranges in simulation. It is not evidence about hardware.

The factors cover supply voltage, torque constant, leg proportional gain, left-right strength mismatch, joint friction, battery sag, backlash, joint compliance and a thermal derate on the actuation side; command delay on legs and on wheels, observation delay, jitter, frame drops, an action filter and control-rate jitter on the timing side; gyro bias, gravity bias, encoder offset and encoder quantisation on the sensing side; air drag, trunk mass error, trunk centre-of-mass error, cable drag and cable tug on the dynamics side; wheel slip, rolling resistance and tyre softness on the contact side; and the simulator's own timestep and solver iteration count, because a result that depends on the solver is not a result about the policy. Gates written in the README want a baseline score of at least 0.9, a margin of two levels, a combined score of at least 0.8, and a parity residual of at most a thousandth. A trial succeeds on timeout or completion with progress at least 0.5. The thermal model is first-order: 25 °C ambient, torque falling to half between 80 and 120 °C, a thermal time constant of 96 seconds, all assumed. No result of running this bench on a team policy was found.

**The drive world** in `sim2real_env/` and `sim2real_bench/` is the instrument people actually sit in front of. Physics is the organisers' MuJoCo loop, 0.5 ms steps, policy at 50 Hz, the mirrored measured-P50 leg curve left at its default. The policy receives only what its own `deploy.yaml` declares. Nothing here trains. Profiles are off, nominal and hard, sampled once per episode from a seed. Nominal action delay is 0 to 20 ms and hard is 0 to 30, with a fixed jitter of 2 or 4 ms. Observation delay is 0 to 10 or 0 to 20. Gyro noise, bias and a random walk, tilt of ±2 or ±4 degrees, joint-position noise and quantisation, joint-velocity noise, a chance the whole sensor frame repeats, per-joint motor strength, kp and kd scale errors, extra damping and friction on legs and wheels, a friction scale, a rolling-friction scale, a battery drop over 60 seconds, a mass error and a centre-of-mass error. The ranges are provisional guesses. A proof script checks that profile off is bit-identical to the original world on the first fifty log columns.

The gate is 21 runs per profile and seed, nominal and hard by default, seeds 0, 1 and 2. Rough ground at full stick and at 6 m/s must not fall, must keep roll under 15 degrees and roll rms under 5, yaw-rate rms under 0.5 rad/s, and lane error under half a metre. Slippery ground must not fall or leave a 2 m lane. The peak case wants 9.0 m/s instantaneous and 100 m reached on a 300 m flat. Rolling at 1, 2 and 3 m/s, flat and rough, wants all four wheels down on at least 99 percent of steps after four seconds. Hands-off runs at 5, 7 and 9 m/s report heading and speed; since 28 November the lateral offset is information rather than a failure, because a gyro-only hold cannot see a crab. Turns at 2, 5 and 8 m/s want the measured yaw rate between 0.7 and 1.3 of the command. A spin wants the same ratio and drift under 1.5 m. A full-stick brake wants pitch under 30 degrees and an end speed under 0.5 m/s. Pushes of 250 N at 2 and 5 m/s want roll under 35 degrees. Commands above the policy's declared range are clipped, and the row says so. A standard suite, a stair suite, an evaluator sweep, a diagnostic suite and a full suite sit beside the gate, plus ten procedural tracks the policy has not seen and thirteen tracks in the drive world, plus a GUI where a dropdown applies a profile to the running episode. Results of that gate on a named policy were not in the files the compile read. The GUI and the gate are also what the Pi HIL calls when it wants a world.

**The 78-case local bench** in `ops_kit/bench` runs through the organisers' own sim-to-sim, so the observation contract, the DC-motor law, the fall rule and the self-contact probe are theirs. Thirty-four cases mirror the hidden eval as it appears in their reports: a flat sweep from −1 to +11 m/s, sideways and yaw, a 150 N push at 5 m/s, 15- and 25-degree ramps with the robot spawned on the slope, and 10 kg at a centre-of-mass offset of (+5, +5, +10) cm. Thirty cases are the problem statement: a 250 N push for a tenth of a second, 10 kg at the extreme offsets of ±7, ±7 and +14 cm, friction 0.4, 0.6 and 1.0, uneven ground of 5 and 10 cm, yaw at 3 and 6 m/s and at full stick. Seven are 100 m dashes. Seven are the awkward leftovers: downhill, a cross-slope, 15 degrees with 10 kg, friction 0.3, stairs. The runner adds what their command-line tool lacks: a spawn aligned to the ramp, floor friction, a payload with a three-axis centre-of-mass offset, and frames for a browser. Reports list falls, contact rows, near misses under 3 cm, whether the speed curve is monotonic, and the 100 m times. On the day the kit was written, this suite had not been executed.

**The organiser's policy-benchmark spec** lists what a 50 Hz record should contain, the stress axes, the selection criteria, a reward-term table, and the gaps between simulation and hardware. It is a specification, not a result.

**The Isaac cross-engine check** is scripts. No numbers.

---

## 10. The Pi, three times

### When it was only a guess

On 22 November the Pi did not answer. SSH returned 255. The only latency number was a laptop profile: 10,000 steps, 500 warmups, one thread, on an Apple M4. Mean 0.5188 ms, median 0.4997, 95th percentile 0.6120, 99th 0.7968, maximum 3.7603. A separate `xfarm check` on a different run said 0.556 and 0.734. Someone multiplied by ten and wrote down a Pi estimate of about 5.2 ms mean and 8.0 ms at the 99th percentile. The factor was a guess. It happens to land near the later quiet-board measurements for a wide MLP. It was never a validation, and the 22 November sentence "the Pi is unreachable" is true only of that day.

### When the Pi was the whole simulator

On 1 December the Pi became a headless simulation box. Ubuntu Server or Raspberry Pi OS Lite, 64-bit, `aarch64`, because a 32-bit image has no torch wheel. A heatsink and a fan, because a Pi 4 throttles at 80 °C. Scripts make a key login, an SSH alias `xterra-pi`, and push about 40 MB: the sim-to-sim, the robot, the submission, the ops kit. Setup builds a virtual environment, picks EGL or OSMesa, adds 2 GB of swap on a small board, and takes ten to twenty minutes the first time, mostly downloading torch. A viewer on port 8080 is reached through an SSH tunnel. A systemd unit starts it on boot. A USB stick on the Pi drives: full forward is the policy's own maximum forward speed from `deploy.yaml` (8 m/s for the submission that was current), full back is −0.5, a 6 percent dead zone, and the command falls to zero within half a second if the stick or the server disappears. Physics plus policy on a Pi 4 was described, not measured in the compile, as 0.2 to 0.5 times real time. The Pi is for latency, smoke and demos. Sweeps stay on the Mac or a GPU box. Workers: two on a 4 GB board, three on 8 GB, because each worker is about 600 MB. The RAM of the team's own board was never written down.

`latency_check.py` times the policy at one and four torch threads, with fake 200 Hz motor and IMU daemons and a 50 Hz radio daemon beside it, so the number includes the cache fight those daemons would cause. If it sees a boosted clock or a CUDA wheel it scales back toward a stock 1500 MHz CPU wheel, and it gates on a conservative 12 ms at the 99th percentile, which is 60 percent of the 20 ms budget.

### When the Pi became only the brain

From 2 December the architecture is the one that matters. The Pi does only what the robot's computer does. Every 20 ms, on its own clock, it takes the newest sensor packet, builds the observation, runs the policy, and sends sixteen targets. The Mac is the body and the world: real-time MuJoCo of a sim-to-real environment, the motors, the sensors with the policy's training noise, the pilot's command, and the viewer. Neither waits for the other.

```mermaid
flowchart LR
    mac["Mac body.py: physics, sensors, radio, viewer"]
    pi["Pi onboard.py: 50 Hz, own clock"]
    mac -->|"UDP 47010 sensors"| pi
    pi -->|"UDP 47011 targets"| mac
    mac -->|"radio command"| pi
```

```mermaid
flowchart TB
    tick[One policy tick]
    tick --> real["REAL: Pi compute plus Pi wake-up and I/O"]
    tick --> model["MODEL, assumed: CAN write 2 ms plus the next 5 ms motor frame"]
    tick --> rig["RIG, measured and not applied: Ethernet and the Mac"]
    real --> applied[Delay that reaches the simulated motors]
    model --> applied
    rig --> measured[Logged beside the run]
```

The link is an Ethernet cable. UDP port 47010 carries sensors from the Mac to the Pi. Port 47011 carries targets back. An older note used a phone hotspot. Ethernet is what the measured runs used. The Mac's address on the direct link is 10.42.0.1. The Pi is 10.42.0.2, also named `xterra.local`.

`onboard.py` is the loop. No sensors for a tenth of a second and it stops sending. No command for half a second and it goes to the stance pose. A handshake with run id zero never primes policy state, so a connection check cannot look like the start of an episode. `controller.py` is one tick. By default it does not reset policy state, matching the real computer and the organiser flag that leaves recurrent state alone. `hwload.py` is the other daemons. `body.py` is the Mac: physics, sensors delayed by a default 4 ms, a 200 Hz motor loop that latches targets, a modelled 2.4 GHz radio, and the viewer. Surfaces the evaluator might use — marble, wet marble, grass, damp grass — can be patchy, so one side of the robot pulls. A realism preset turns the whole eval-day stack on at once. A braking envelope wraps the drive curve. Hardware limits the organisers describe and do not simulate — proportional-gain derate near a joint stop, a thermal derate, self-collision scoring — are optional flags, and the excursions are recorded even when the derate is not applied, so the measurement is not confounded with the intervention.

Packets are version 3: simulation time, flags, an echo of that time, an actuation mode, a radio mode. The Pi can be asked for its own dwell, the time from the kernel's receive stamp on the sensor packet to the moment the targets leave. That dwell is what the delay uses. The Mac's scheduling stalls, which have been seen at 20 to 37 ms, are not on the robot, so they are not in the delay.

The front end is `hil.py`, with modes for a bench, a cockpit, a runtime sweep, a factor list and a single run. Older entry points, `s2r_hil.py` and `official_hil.py`, still work. A catalog holds 260 case ids. A factor registry holds the physical overlays.

Every latency report splits the delay that actually reached the simulated motors into three labelled parts.

**REAL** is measured on the Pi and the robot would have it too: policy compute, and the Pi's own wake-up and packet handling.

**MODEL** is hardware the rig cannot measure, so it is assumed until someone times a CAN bus: a 2 ms write, the motor controller's own cycle, the wait for the next 5 ms motor frame, a fixed delay if one was requested, and the sensor age already in the profile. In the acceptance runs this modelled part was about 4.4 to 4.6 ms.

**RIG** is the Ethernet hop and the Mac, round trip minus the Pi's own time. It is measured and, in the default mode, not applied. If any of it reached the simulated robot, the run understates the policy and must be rerun before anyone judges the policy by it. A rig problem is not a policy failure.

The delay source defaults to the Pi's own dwell. A fixed delay of 10 ms can be asked for when the question is "does this policy fall with no rig timing in the loop at all?". The old mode, using the Mac's round trip, is still available and is how the rig worked before December. In sim-clock mode the Mac waits up to 300 ms for a reply while the simulated clock is paused, so a reply the Mac itself held up costs the robot nothing. A reply that is still late is classified: if the Pi's own time is inside the wait, the rig held it; if the Pi's time exceeds the wait, the Pi was late. Dropped ticks are counted separately from slow ticks, and each slow tick is blamed on whichever part sat furthest above its own median.

Wall-clock mode, used when a person is driving with the window open, says plainly that the rig is inside the delay. Headless benches stay in sim-clock so the Mac's physics, which on the rough tracks costs about 0.8 ms per 0.5 ms step and therefore runs at roughly three quarters to nine tenths of real time, cannot stretch the sensor interval or hide a slow policy. Overruns skip missed 20 ms slots. They do not burst.

Safety around this is specific. A scored run refuses if the Pi advertises an injected delay. There is a flag to allow it for the test that checks the refusal. If the onboard process dies, the run aborts with `link_dead` before more physics is trusted. Logs are written off the control thread. By default the tick CSV goes to a RAM disk during the run and is copied out at the end, because an SD-card flush has blocked for tens of milliseconds and once for 2.2 seconds, and that stall used to become actuation delay. A detached onboard process sends its stdout to the RAM disk too. A ping of the link is off unless asked for. The handshake and a receive-gap watchdog already notice a dead cable, and every extra process is another thing that can preempt the loop.

The onboard loop warms the policy up, because the first TorchScript calls take about a second, and then restores the initial state so episode one starts cold. Later runs keep the TorchScript buffers, matching the hardware. History at the start of an episode can be zeros or the current observation. The policy's own `deploy.yaml` decides when the flag is left on automatic. Both answers exist because the organiser note never settled how history is initialised.

The torch wheel on this board is `2.15.0+cu132`, logged at 1800 MHz. It is about 17 percent faster at one thread than a stock CPU wheel would be, and it crashes with an illegal instruction at two or more threads. One thread is the only configuration. The latency checker's ×1.40 scale to a stock 1500 MHz CPU estimate is an assumption. It has not been measured on a stock board. The checker rejects a thread count above one on this wheel so the crash is a message instead of a dead process.

### How a day on the rig is supposed to go

| Stage | Cases | What it asks |
|---:|---:|---|
| 1 smoke | 8 | cable and policy alive |
| 2 core | 15 | the rest of the standard set, plus ramps |
| 3 command | 39 | command space |
| 4 plant | 63 | battery and robustness on known tracks |
| 5 tracks | 15 | random and soft ground the policy has not seen |
| 6 gate | 32 | engineering gate only |
| 7 organiser | 78 | the organiser bench only |
| Ladder | 250 | × 10 factor sets + 1 official nominal = 2501 planned jobs |

Part A picks cases and never touches a physical parameter. Seven disjoint stages: 8 smoke cases, 15 core cases, 39 command-space cases, 63 plant and robustness cases, 15 unseen tracks, 32 engineering gate cases, and 78 organiser-bench cases. That is 250. Part B crosses them with factor batches. Ten factor sets plus one official nominal is the planned day: 2501 jobs. The gate to start is the smoke stage and a fresh thread-sweep of the same file, the same deploy, less than a day old. The full day was a plan. A complete 2501-job result set was not found.

Part B's ranges, all assumptions until measured: motor strength 0.80 to 1.0, voltage 0.85 to 1.0 with the product at least 0.72, joint friction up to 0.45 N·m, backlash up to 0.01 rad, payload 0 to 10 kg, centre of mass ±7 cm in the plane and 14 cm up, pushes 150 to 270 N, actuation lag 0 to 20 ms, observation delay 0 to 8 ms, wheel maximum 33 to 35 rad/s. The note on voltage says 0.90 is a pairing, not the battery-management cutoff, and the cutoff near 0.83 is why the randomisation starts at 0.85. Grass rolling resistance in the eval preset is 0.116, taken from the mk9 constants, not measured here.

The organiser-parity checklist is the list of claims the rig adds because the evaluator does not: the 70-degree fall, the absence of self-collision in their scorer, a standing start, grass, the rolling resistance, the constants file as the final-eval source, a drive model that can be the measured P50 or the official DC or a derated DC, a thermal derate, a proportional-gain derate, a wheel model that is explicitly a 14 N·m and 45 rad/s placeholder, and the three braking stories. A constants check warns when `deploy.yaml` disagrees with the constants file, because the final eval uses the constants.

The cockpit puts an Xbox controller on the Mac. The stick is the command. Y and X change track. B restarts. Unplugging the cable is supposed to show a lost-link message and recover on replug. Twenty teleports were on the acceptance list. Both were still pending after the 3 December session.

---

## 11. What the Pi actually did

The board is a Raspberry Pi 4 Model B, revision 1.5, kernel `7.3.0-1004-raspi`, Python 3.14.8, the CUDA wheel of torch above, governor `performance`, clocks from 600 to 1800 MHz and sitting at 1800, one torch thread, OpenMP at one thread, the ordinary scheduler, no real-time priority, no core pinning. `vcgencmd` could not read the mailbox device, so temperature comes from sysfs. The live viewer service was active during the 5 December budget probe and could not be stopped, because there was no passwordless sudo.

On 3 December, deploy and import: file hashes matched the Mac, and 148 Mac unit tests passed. Injected delay was refused, as it should be. An allowed 30 ms injection produced a compute 99th percentile of 45.3 ms and 30 ticks over 20 ms, which is the test that the over-budget counter works. Killing the onboard process mid-run aborted with `link_dead`, the run paused at 150 of 150 after about 30 seconds, and the peak temperature was 47.2 °C. A 90-second clean hold, the stand-in for a 30-minute soak that was not run, had compute 99th percentile 18.1 ms, maximum 28.6 ms, 34 ticks over 20 ms, peak temperature 48.7 °C. Applied delay averaged 20.3 ms, of which 15.8 was real (15.4 compute and 0.4 of Pi input-output) and 4.5 was the assumed motor path, and none was the rig. The rig's own 99th percentile, about 1.6 ms, was measured and not applied. Dropped ticks: zero. The policy file in that hold is not named; the cockpit command next to it uses `dark/submission/final.pt`.

On 4 December the idle latency check, 2000 calls, one thread, daemons on, for the two finalists: A at median 6.18, 99th percentile 6.51, maximum 6.59, mean 6.19; B at 6.01, 6.32, 6.59, mean 6.00. The stock-board estimates, times 1.40, are 9.13 and 8.88. Both sit under the 12 ms line and under 20. Inside a dash, seed 0, applied delay averaged 12.3 ms for both: A was 7.8 real (about 7.4 compute and 0.4 input-output) plus 4.4 modelled; B was 8.0 real plus 4.4 modelled. Rig 99th percentile about 1.5 to 1.6 ms, not applied. Across 41 redone runs of A, the mean of the per-run compute medians was 7.78 ms, and rig delay was inside the applied time on none of them.

The same day, a thread sweep of RARL MODEL_A, observation dimension 360, with the live viewer running, told a harder story. One thread: median 11.22 ms, 99th percentile 15.17, scaled estimate 21.30, verdict over the safe line. Two and four threads crashed. The note says there is no safe thread count under that load.

On 5 December, with no policy in the loop, 150 seconds, 7499 ticks: scheduling jitter median −0.001 ms, 95th percentile 0.047, 99th 0.070, maximum 0.107. The worst period was 20.107 ms. Non-policy Python — building the observation, updating history, clipping the action — was 0.939 ms median, 1.390 at the 99th, 1.703 maximum. Zero steps over 15 ms. Zero over 20. Zero periods over 35 or 40. A thermal soak, 150 seconds of one-core matrix multiply plus a 45-second warm loop, went from 53.1 °C to a peak of 63.3 and stayed at 1800 MHz. Jitter at the 95th percentile moved from 0.047 to 0.056 ms. There was no one-to-two-millisecond growth. The policy anchor on MODEL_A, 2000 calls, one thread, was 5.853 median and 7.173 at the 99th before the soak, and 5.719 and 7.824 after, maximum 8.580. All of that is real Pi time. None of it is a Mac number. None of it was applied to a robot, because these probes have no physics.

| Measurement | Median | 99th percentile | Against the 20 ms period |
|---|---:|---:|---|
| Laptop M4, 10k steps, policy only | 0.50 ms | 0.80 ms | not a Pi |
| `xfarm check`, different laptop run | 0.56 ms | 0.73 ms | not a Pi |
| Finalist A, idle, daemons on | 6.18 ms | 6.51 ms | inside; stock estimate 9.13 is ×1.40, assumed |
| Finalist B, idle, daemons on | 6.01 ms | 6.32 ms | inside; stock estimate 8.88, assumed |
| RARL A anchor, before soak | 5.85 ms | 7.17 ms | inside |
| RARL A anchor, after soak to 63 °C | 5.72 ms | 7.82 ms | inside; clock stayed 1800 MHz |
| RARL A, viewer running | 11.22 ms | 15.17 ms | over the 12 ms safe line; scaled estimate 21.3 |
| 90 s HIL hold, compute | — | 18.1 ms | 34 ticks over 20; max 28.6 |
| Model card, "Pi 4" | — | — | claimed 3–5 ms; not this board |
| Model card, RARL "Pi 4B" | 0.41 ms | 0.73 ms | laptop ×6, not the board |
| V3 composite on the Mac | 2.11 ms mean | 2.32 ms | no Pi in the loop |

99th-percentile policy compute where a real Pi produced the number. The 20 ms line is the control period. The 12 ms line is the checker's safe threshold.

```mermaid
xychart-beta
    title "Pi compute, 99th percentile (ms)"
    x-axis ["A idle", "B idle", "RARL before", "RARL after", "RARL + viewer", "90 s hold"]
    y-axis "ms" 0 --> 20
    bar [6.51, 6.32, 7.17, 7.82, 15.17, 18.1]
```

Applied delay on the dashes and the hold, split the way the reports split it. RIG is omitted because it was measured and was zero in the applied sum.

| Run | REAL compute | REAL I/O | MODEL | Applied mean |
|---|---:|---:|---:|---:|
| A, dash100 seed 0 | ~7.4 | ~0.4 | 4.4 | 12.3 |
| B, dash100 seed 0 | ~7.6 | ~0.4 | 4.4 | 12.3 |
| 90 s hold, 3 Dec | 15.4 | 0.4 | 4.5 | 20.3 |
| RARL A smoke | 7.9 | 0.3 | 4.4 | 12.6 |
| RARL A plant | 7.6 | 0.2 | 4.6 | 12.5 |
| RARL A organiser | 8.0 | 0.4 | 4.6 | 13.0 |
| RARL B smoke | 8.3 | 0.2 | 4.4 | 12.9 |

```mermaid
xychart-beta
    title "Applied delay on A dash seed 0 (ms)"
    x-axis ["Pi compute", "Pi I/O", "CAN write", "motor frame"]
    y-axis "ms" 0 --> 10
    bar [7.4, 0.4, 2.0, 2.4]
```

The motor-frame slice is the remainder of the 4.4 ms MODEL term after the stated 2.0 ms CAN write, so 2.4 ms. That split of MODEL is how the finalist report's "CAN 2.0 + motor frame" line adds up; it is still an assumption.

OS jitter on the empty 50 Hz loop, 150 s, 7,499 ticks: median −0.001 ms, 95th 0.047, 99th 0.070, maximum 0.107. Non-policy Python in the step: median 0.939 ms, 99th 1.390, maximum 1.703. Temperature during the soak: 53.1 °C to 63.3 °C, still at 1800 MHz.

Read together: a quiet one-thread run on this Pi 4B is inside 20 ms, with a 99th percentile around 6.3 to 7.8 ms for the wide MLP and around 7 to 8 ms for the RARL file. With other load — the viewer, a full HIL hold — the 99th percentile reaches 15 to 18 ms and some ticks cross 20. The model-card claim of 3 to 5 ms is not this board. The model-card claim of 0.41 ms is a scaled laptop.

A Mac timing of the V3 composite, taken on 5 December because the Pi was not on the cable, was 2.11 ms mean and 2.32 at the 99th percentile, and a supervisor candidate was 1.99 and 2.16. That measurement has no Pi in it, no modelled motor delay, and no rig delay. It was not applied to any run. It must not be quoted as a Pi time. Graph size says why the composite is the one to worry about: the roll net is 1588 TorchScript nodes with its children, against 66, 52, 38 and 38 for high, the estimator, mid and stair. A rewritten supervisor's own forward is 323 nodes against the V3 router's 884, so the wrapper can shrink by about two thirds, and the roll net is still the heavy path at low speed.

On the evening of 5 December the direct link was up at 100 megabits full duplex, `xterra.local` still resolved, and the Pi did not answer. No ARP entry at 10.42.0.2. Port 22 closed. A stale link-local address was the only Pi-side MAC on the segment, and the Mac's Ethernet interface had no link-local address to reach it. The timing script for the composite was written and not run.

---

## 12. The finalists on the rig, 4 December

Candidate A and candidate B, the two 600-observation MLPs, were benched on the Pi at 1800 MHz with the organiser profile: grass on the flat and dash tracks, the mirrored brake, sensor noise, a small sensor age. Twenty-three cases, five seeds, 115 runs each. A's first pass lost 41 runs when the Pi rebooted. They were rerun and scored from the step logs. The first-pass markdown still says 19 of 115, because the lost runs were written as empty failures. The replacement table is the one to read. B's markdown is complete: 29 of 115, 18 falls, 26 lane exits, 5 self-collisions. Cockpit for B was skipped. Cockpit for A was four unscored minutes.

| | A | B |
|---|---:|---:|
| Passes, rolls excluded | 31 / 105 | 27 / 105 |
| Falls | 25 | 18 |
| Self-collision runs | 12 | 5 |
| Plain 100 m | 0 / 5 | 0 / 5 |
| Steered 100 m | 1 / 5, 25.56 s, COT 0.60 | 1 / 5, 26.90 s, COT 0.65 |
| Failed-dash peak, mean | 3.90 m/s | 2.55 m/s |
| 25° ramp, stand and hold | 0 / 10 | 0 / 10 |
| Wheel-down gate on rolls | not scored | 2 / 10 |

Passes out of five seeds. Rolls are left off this chart because A was not scored on them.

```mermaid
xychart-beta
    title "Finalist passes out of 5, candidate A"
    x-axis [dash, steer, h5, h7, pitch, slip, s6, push, hip, obst, t1, t2, t24, ramp]
    y-axis "passes" 0 --> 5
    bar [0, 1, 1, 1, 4, 3, 4, 5, 4, 1, 4, 1, 1, 0]
```

```mermaid
xychart-beta
    title "Finalist passes out of 5, candidate B"
    x-axis [dash, steer, h5, h7, pitch, slip, s6, push, hip, obst, t1, t2, t24, ramp]
    y-axis "passes" 0 --> 5
    bar [0, 1, 1, 0, 3, 1, 2, 5, 4, 3, 4, 2, 0, 0]
```

`h5` and `h7` are holds at 5 and 7 m/s. `s6` is slippery ground at 6 m/s. `t1`, `t2`, `t24` are temple stairs. `ramp` is the standing 25° case; the hold is also 0/5 for both and is the same bar.

| Case | A | B |
|---|---:|---:|
| `dash100` | 0/5 | 0/5 |
| `dash100_steer` | 1/5 | 1/5 |
| `hold_5` | 1/5 | 1/5 |
| `regear_7` | 0/5 | 0/5 |
| `hold_7` | 1/5 | 0/5 |
| `rough_full` | 0/5 | 0/5 |
| `pitch_full` | 4/5 | 3/5 |
| `slip_full` | 3/5 | 1/5 |
| `rough_6` | 0/5 | 0/5 |
| `slip_6` | 4/5 | 2/5 |
| `turn_5` | 0/5 | 0/5 |
| `spin` | 0/5 | 0/5 |
| `push_5` | 5/5 | 5/5 |
| `hip_push_5` | 4/5 | 4/5 |
| `obstacles_15` | 1/5 | 3/5 |
| `temple_1` | 4/5 | 4/5 |
| `temple_2` | 1/5 | 2/5 |
| `temple_24` | 1/5 | 0/5 |
| `temple_3` | 1/5 | 1/5 |
| `ramp25_stand` | 0/5 | 0/5 |
| `ramp25_hold` | 0/5 | 0/5 |

On the 105 runs scored with the same gates, rolls excluded, **A passed 31 and B passed 27**. Falls: A 25, B 18. Self-collision runs: A 12, B 5. The bundle's own tie-break — fewer falls and fewer contacts first, then the faster 100 m — puts **B ahead**. A is faster when it stays in the lane. The 25 falls attributed to A are all from the first pass. The redo of the hold, the rough, the pitch, the slip, the rolls and one turn had no falls. A's contacts grew by seven in the redo, calf into hip and wheels into things, on rough and slippery ground.

Neither policy finishes a plain 100 m dash, zero of five each. Both leave the lane. A's peak on those failed dashes averaged 3.90 m/s, B's 2.55. Each finished one steered dash: A in 25.56 seconds at 3.92 m/s average, stop 3.61 m, cost of transport 0.60; B in 26.90 seconds at 3.72 m/s, stop 3.41 m, cost 0.65. Hold at 5 m/s is one of five each. Coming back up through a 2 m/s dip to 7 m/s is zero of five each. Hold at 7 is one of five for A and zero for B. Rough ground at full stick and at 6 m/s is zero of five for both, on roll, yaw rate and lane. Pitch field is 4 of 5 against 3 of 5. Slippery is 3 and 4 of 5 for A, 1 and 2 for B. Turn at 5 m/s is zero: A's yaw rate is about 0.29 of the command, B's about −0.07. Spin is about 0.4 of the command for both, with drift near 0.3 m. A 250 N side push at 5 m/s is 5 of 5 for both. A hip push is 4 of 5, one contact each. Fifteen-centimetre obstacles are 1 of 5 for A (three falls) and 3 of 5 for B (two falls). Temple stairs at 1, 2, 2.4 and 3 m/s are mostly falls and lane exits, with almost no progress at the slowest setting, about 3.4 m. The 25-degree ramp, standing and holding, is zero of ten for each policy. Both are on the ground in under two seconds, A near 1.5 and B near 1.1, before the 2 m/s command matters. A few long stair and ramp runs on B have Pi compute spikes above 20 ms. Those spikes are the Pi, not the cable. They did not decide the falls.

B's wheel-contact gate on the rolling cases scored 2 of 10. The flat roll was 2 of 5. The rough roll was 0 of 5, with wheels down 86 to 91 percent of steps against a gate of 99. A's redo did not record wheel contact, so those ten runs are not in the 31-versus-27.

Every completed run was rig-free. The wheel model in this rig is the official placeholder, 14 N·m and 45 rad/s no-load. The bundle's four realisations of 33 and 35 rad/s were not in the loop. Isaac was not run. A failing plain dash here does not contradict the November 17-second dashes. Different policy, different grass, different full-stick organiser profile.

Set next to the model cards, the rig is the correction. Cards that report 12 of 12 ramps and a 6 m/s dash were not measured on this profile, on this delay, with this Pi in the loop. The rig's own holes are shared: no plain dash, no spin, no turn tracking, no 25-degree ramp, rough ground failing the roll and lane gates for both.

---

## 13. The RARL policies on the same ladder

Fixed-pass rate on the stages that were actually run. 1.0 would be every case. Plant is the only stage either policy passed.

| Stage | MODEL_A | MODEL_B | Verdict |
|---|---:|---:|---|
| Smoke | 0.125 | 0.125 | both fail |
| Core | 0.200 | 0.100 | both fail |
| Command | 0.692 | 0.692 | both fail |
| Plant | 0.935 | 0.935 | both pass, 58 of 63 |
| Unseen tracks | 0.000 | 0.000 | both fail |
| Engineering gate | 0.344 | 0.438 | both fail |
| Organiser | 0.753 | 0.636 | both fail |

```mermaid
xychart-beta
    title "RARL fixed-pass rate, percent"
    x-axis [smoke, core, command, plant, tracks, gate, organiser]
    y-axis "percent" 0 --> 100
    bar [12.5, 20, 69.2, 93.5, 0, 34.4, 75.3]
    bar [12.5, 10, 69.2, 93.5, 0, 43.8, 63.6]
```

The first series is MODEL_A. The second is MODEL_B.

The stage reports that exist, same Pi, same latency split, rig never inside the applied delay:

MODEL_A smoke failed at a fixed-pass rate of 0.125. Applied delay 12.6 ms, of which 8.2 was real (7.9 compute, 0.3 input-output) and 4.4 modelled. Seven slow ticks, four of them compute. None dropped. Core failed at 0.20. Command stage failed at 0.692. The plant stage passed: 58 of 63, rate 0.935, applied 12.5 ms, real 7.8, modelled 4.6, twenty-six slow ticks all from compute, rig 99th percentile 5.0 ms measured and not applied. Unseen tracks failed at 0.00. The engineering gate failed at 0.344. The organiser stage failed at 0.753, applied 13.0 ms, real 8.4, forty-six slow ticks all compute, rig 99th percentile 1.1 ms not applied.

MODEL_B smoke failed at 0.125, one pass and seven fails, applied 12.9 ms, real 8.5. Core failed at 0.10. Command failed at the same 0.692. Plant passed at the same 0.935. Tracks failed at 0.00. The engineering gate failed at 0.438. The organiser stage failed at 0.636.

The plant stage is the one both policies can pass. Tracks they have not seen, they do not pass. The organiser stage is a partial, and A's partial is higher. None of this is the 2501-job day. It is the ladder actually run, and it is enough to say that the MuJoCo cards and the Pi ladder are describing different difficulties. The cards' zero-fall quick batteries were not reproduced as a passed smoke.

---

## 14. Checks, and the correlation that was and was not done

The automatic checks are `xfarm check`, the recomputation inside `xfarm combined` (headline numbers from the run table, the reliable-speed chain from its table, the gate flag against the reason count, survival and torque and mean speed from the 50 Hz logs, a flag on anything faster than 3.44 times 1.05), the exporter's load check, the ship collision count, the bit-identical test of the launch flags, the organiser-parity gate, the constants warning, the proof that sim-to-real profile off matches the original world, and the forward-kinematics and attainability scripts of the speed proof. November ship runs were done with no push. That is itself a check: the tree can show a verification that was not a submission.

There is no formal statistical correlation between the team's numbers and the organisers' numbers. What exists is side by side.

Round-C's real farm had 23 of 24 scenarios with zero falls, and the base farm had 7 scored falls of 516. The organisers' 30 November report on sf28 had 5 falls. These are different policies and different scenarios. The team's suite did not contain the 25-degree ramp or the shifted payload at 8 to 9 m/s. Lining the fall counts up as a correlation would be a mistake the files themselves warn against.

Round-C recorded 0.000 seconds of leg collision and 0.6 seconds of self-collision on the base farm. The organisers recorded 6 self-contact rows, including a long calf-hip touch at 20 N on flat ground at command 11. The reward audit says the fast policy is paid to touch. The Pi bench reproduces calf-hip contacts. That is the same mechanism seen three ways, not a correlation coefficient.

The speed farm's flat and marble means are 5.7 to 5.8 m/s, with dash peaks of 6.2 to 6.7. The organisers saw 9.18 at command 8 and 6.6 to 6.8 at commands 9 to 11. Different policies. The shape — a peak, then a collapse above the trained command — is the same shape as the progress-cap finding and as conflict C3.

Laptop 99th percentile near 0.8 ms against a quiet Pi 99th percentile of 6.3 to 7.8 ms is a ratio of about eight to ten. The November factor of ten landed in the right neighbourhood for this network. It was not designed as that test.

A Mac-versus-Pi dynamics comparison, root-mean-square error under 0.05 m/s and under one degree, was planned and not run.

The correlation work that does exist is inside the 20 November reward audit: speed against leg torque-use 0.82 to 0.99, speed against action-rate and smoothness −0.61, −0.64 and −0.79, speed against the lane term −0.72 and −0.79, speed against tilt under 0.08, and posture against tracking in the first two seconds from +0.05 to +0.51 on F3v7. Those are within-speed-bin correlations. They are why the lane term was merged into a drift penalty, why smoothness was scaled by speed, and why the alive-bonus kernels were suspected. They are not a sim-to-hardware correlation, because no hardware, other than the Pi's clock, has been in the loop.

---

## 15. The plant was wrong, and then it was patched

On 5 December the hardware-realistic bench that had produced 46 of 86 was audited against the curve the training code had been using all along.

The real leg curve is the quadratic P50, symmetric in the four quadrants. Hip and thigh: clamp `53.34 − 0.9759 |ω| − 0.04997 ω²` between 0 and 38.71 N·m. Knee: twice that at twice the speed, plateau 77.42 N·m. The bench had been using a linear DC law, 40 N·m at 19.03 rad/s and 80 N·m at 9.52, times a brake factor between 0.70 and 0.90. In a gallop that linear law clips on the order of 44 percent of thigh torque and 64 percent of calf torque. The bench was starving the gait the policy had been trained to use. A diagnosis that treated the linear law as ground truth and the quadratic as the bug had the arrow pointing backwards.

The wheel ceiling was inconsistent inside the same bench. The medium Monte Carlo worlds drew a no-load factor of about 0.71 to 0.78, which is the 32 to 35 rad/s rule. The named hardware worlds, the B1-to-B9 block, omitted that factor and left the wheels at 45 to 50 rad/s. The sim-to-real bench's torque function called the same legacy clip. `deploy.yaml` still declares the DC law and a wheel velocity limit of 45, and it clips wheel actions at ±45. Training, by contrast, had the quadratic curve, wheel-speed randomisation, self-collision, delay on all sixteen joints including the wheels, six-dimensional wheel contact, and for the mid net a payload and hip pushes. What training genuinely lacked was an IMU gravity low-pass of 20 to 60 ms, a retrained roll net, and any payload or rough ground on the high net.

The patches that landed in the bundle, and in the ops-kit copy of the bench, do five things. The bench leg curve becomes the P50, scaled by the product of torque-constant scale, voltage and sag. The B worlds get a wheel ceiling of 34 rad/s, and the Monte Carlo worlds draw 33 to 35 at the same random-number position they used before, so the worlds are otherwise the same. A creep window stops counting the distance a robot travels while it is allowed to brake. The training ranges for motor strength and proportional gain widen so they cover the bench. A speed-deficit gate that used to switch itself off exactly in the nose-up crawl it was written to prevent becomes a flag whose default matches the old behaviour. The log line now says which plant was applied. A one-scenario reproduction, command delay 20 ms, matches across the two copies of the bench: 71.87 m, peak 7.95 m/s, roll 26.7 degrees, three self-contacts. Nine scenarios reproduce the diagnostic plant. The sim-to-real torque patch compiles and was not exercised, because no sim-to-real run was made in that session. The gravity low-pass has a unit test: the step response matches the bench filter, one update per policy step, re-seeded on reset. The Pi timing of the patched policy is the item still open.

`deploy.yaml` was measured and deliberately not edited. Tightening the wheel clip from ±45 to ±35, on the corrected plant, flat ground, does nothing at a 7 m/s command, where the wheels peak near 31.5 rad/s. At 11 m/s and zero delay the wheels reach 37.6 rad/s, the ±45 clip passes, and the ±35 clip falls while braking at 17.7 seconds. In a gallop the wheels are back-driven past the motor's no-load speed, so the clip is live, and tightening it costs a run. The file is also in the submission checksums. The stale endpoints are called out in the log instead of being changed.

The product requirement written next to this audit is that high speed stays. With the real wheel cap, rolling tops out near 3 m/s. Capping the policy there is not an acceptable repair. The gallop has to survive, and so do reverse, a 0-to-10 kg upright payload, stairs, obstacles, slopes, pushes and braking. The instruction is to warm-start the experts that already exist, on the real plant, and to replace the thirteen-layer router — not to train a new policy from an empty network.

---

## 16. Assumptions, collected in one place

These are stand-ins. A measurement replaces them. Until then they are not facts.

The Pi is ten times slower than the M4 laptop. Retired in spirit by the quiet-board numbers, never validated as a factor.

A stock Pi at 1500 MHz on a CPU wheel is the measured board times 1.40. Not measured on a stock board.

This Pi is the robot's computer. The problem statement says equivalent to a Raspberry Pi. The exact board was never confirmed. The RAM was never given.

The 16 November assumption that hand-written code was allowed. Resolved by Aerofreak on 18 November. The other two assumptions of that plan were not copied into the compile.

The speed-farm reference of 5.54 m/s, and the half-mean half-minimum real-farm score. Choices.

All thirty factor ranges in the big sim-to-real bench, and the nominal and hard ranges and gate thresholds in the drive world. Provisional.

The thermal model: 25 °C, half torque between 80 and 120 °C, 96-second time constant. Not measured.

Leg braking: mirror, plateau, or 60 percent. The organiser said flip the curve, then said he would not share it.

The wheel: 14 N·m and 45 rad/s as a placeholder, and 33 to 35 realised either as damping (`b_w` about 0.107, 0.095 and 0.083 at 33, 34 and 35, no-load still 45) or as a lower no-load (about 36.4, 37.6 and 38.9 rad/s, damping 0.03389). Which one is true is unknown. Training has used 32–36 and 32–35 and a mix of 32.5–40. The HIL finalist bench used the 45 rad/s placeholder. The corrected official bench uses 33–35.

CAN write 2.0 ms and a motor-frame wait of about 2.5 ms. They are inside every applied-delay number in this story. They are not a measurement on a robot.

Ground friction and battery power, inside the speed proof. Left as symbols.

Evaluator grass rolling resistance 0.116. Taken from a constants file.

The default maximum speed of 5.0 in the later envsuite, against 3.0 in v1.2. Not independently re-derived.

kp 40 and kd 1, which Aerofreak described on 18 November as what they had been using. Not a hard rule. The November policies use leg kd 1.0 and wheel kd 0.5. The December policies use 1.15, 0.20, 0.05 and 0.90. Wheel kd must be at most 1.5. A pasted Discord compile marked the 40-and-1 line unverified; the raw log has the quote.

Mean action standard deviation under 0.3. Scope — checkpoint or exported file — not written down. xfarm warns at 0.5.

The 10 kg payload at ±7, ±7, +14 cm. From the problem statement, and present in every serious bench.

Unknown, still: Pi RAM, the final submission date, the policy size cap, the stopping distance after a run, the wheel torque curve, the real braking curve, any result on the physical robot, which wheel-limit realisation the hardware uses, and which policy is the one the team will hand in. As of 5 December the submission folder in `dark` carries the single-network card. The finalist rule on the Pi bench would pick B for fewer falls. The composite is mid-repair on a plant that was scoring the wrong torque. The RARL pair passes the plant stage and fails the tracks. No file states the choice.

---

## 17. What the organisers said, in the order they said it

Registration was due at the end of 5 November. Team size six. The artefact is a TorchScript file and a `deploy.yaml`. Only the latest commit counts. The ZIP is named with the team code and the company. The report is a research paper in spirit, ablations and citations, no personal information, LaTeX not required, and from 2 December it should be crisp, concise and clear, with no page limit, and not generated in a way that makes it unreadable. Logs may be a tensorboard file or a PDF of the curves. Raw logs were described by teams as 100 to 150 GB compressed. The final slides include the novelty. No deadline for the final submission was found in the files.

Stricter observation checks arrived on 21 November. History is synchronised and its length can be changed; lengths up to 50 were tried. The evaluator does not clip the policy output. The hardware derates a joint at its limit. From 23 November the eval uses only the posted speed-torque curve. From 29 November the eval is much wider, a hundred or more scenarios per team, daily, and videos were to be posted for review. This team posted seven on the evening of 29 November. The set includes 15- and 25-degree slopes, 10 kg, sprint plus uneven ground, no stairs in that particular description, and perturbations at any time, including while the wheels are moving. The final eval uses the `dhav1w` constants. Aerofreak would not add actuator curves to the code.

The review meeting on the evening of 22 November, PDF the next afternoon, judges gate first and then speed and cost of transport, the cost taken from battery power on the hardware. The policy has to look stable: posture, no self-collision, no erratic motion, commands followed. The line written down is that if it looks stable it will be stable. What is not accepted: a base too low or too high, large height changes while moving, leaning in sideways motion, wheels tucked under or behind the hips, front wheels at or below the centre of mass, hips widening, self-collision risk, sudden motion on a command change, heavy leg use when the legs are not needed, poor tracking, drift at zero command, a robot that cannot stand, sliding instead of walking, a yaw that only works because friction is low, a nosedive under acceleration. Joint motion should be smooth. Saturation is allowed. Unnecessary power at high speed should be cut. The hardware run is 100 m, no first-person view, the driver behind the robot.

On 2 December the questions were whether the team had run the policy on a Pi, what the runtime was, and what happens if a control loop is missed. On 3 December the wheel-speed change arrived, with a suggestion of about five hundred iterations spent lowering the maximum. The same day every team's leaderboard row was recomputed.

Still open at the end of the files: the deadline, the wheel curve, the size cap as a number, the Pi's RAM, the stopping distance, and whether a distance margin on self-collision will be added.

---

## 18. The shape of the whole thing

In the middle of November the team had a hand-built hybrid that could cross 100 metres in sixteen seconds and could not pass a torque gate, and a reward that paid a standing robot for being alive, punished a fast robot for the distance it had covered, and charged smoothness most heavily at the speed that needed it. They measured those correlations, merged the drift, scaled the smoothness, and then found that the gallop was being launched by a reference the wheels could not catch and punished by penalties written for rolling. Two flags fixed the launch. A field policy finished both the empty and the loaded dash on every seed and was packaged, and was not submitted. The farms that scored it — base 57, real 46, speed 84, a combined sprint that survived, a starter-kit suite with no falls — were run through a queue on other people's GPUs, checked by a command-line tool, and deliberately not pushed.

At the end of November a faster stack touched 9.18 m/s in the organisers' evaluator, fell on the slopes and the shifted payload, and left calf-shaped bruises on its own hips, because the speed bonus at that velocity was worth tens per step and a contact was worth one. A router that refused to use the sprint gear cut the falls and the speed together. A single network, taught by two teachers and then by a short safety-constrained fine-tune, reported zero contacts in 297 runs and a clean peak near 5.5 m/s, with a card that claimed a Pi time the Pi does not have. A composite of experts reached 46 of 86 on a bench that was using the wrong leg curve, and 60 of 86 when two of its own heuristic layers were switched off. A risk-averse pair, adversarial and heavily randomised, looks strong in its own MuJoCo and fails the unseen tracks on the rig.

Underneath all of them the proof says the same thing. Wheels alone cannot do three and a half metres per second. The hardware can, in principle, do more than sixteen, and a careful gait can do something near eight and a half, and nine is allowed by the ceiling and not yet shown by a constructed step. The 3 December wheel change makes the rolling world even smaller. Speed, if it is real, is a gait.

The Pi, once it was on the cable, settled the latency argument. Quiet, one thread, the policy is a 6 to 8 ms compute inside a 20 ms period, plus about a third of a millisecond of the Pi's own packet handling, plus an assumed four and a half milliseconds of CAN and motor frame that the rig cannot see, plus an Ethernet hop of one or two milliseconds that the rig measures and refuses to charge the policy for. Loaded, the same policy approaches the edge of the period and sometimes crosses it. The operating system itself, with no policy, jitters by a tenth of a millisecond. Heat to 63 °C does not move the clock. Two threads on this particular torch wheel do not run at all. The model cards that say 3 to 5 ms, or 0.4 ms, are talking about a different machine.

The rig also settled a different argument, the one the cards could not. On the organiser profile, with the Pi in the loop and the rig kept out of the delay, neither finalist finishes a plain 100 m dash, neither survives a 25-degree ramp for two seconds, neither tracks a turn, and the policy with fewer falls is not the policy with more passes. That is a result about these policies on this bench. It is not a result about the robot. No one in this folder has put a wheel on grass.

What remains is a short list, and it is the same list the files keep ending on. Time the composite on the Pi once the cable answers. Re-score the official bench on the quadratic curve and the 33-to-35 rad/s wheels, which is what the patches are for. Decide which braking story and which wheel story to believe, or carry both until the practice slot. Stop quoting a latency that was not measured on the board that will fly. And pick one policy, knowing that the farm, the organiser's evaluator, the model's own card, and the Pi bench have already disagreed, in writing, about what "good" means.

---

*Sources, if a number here has to be checked: `DHAV-Hy_project_knowledge.md` and its appendices; `ops_kit/README.md`, `ops_kit/hil/README.md`, `ops_kit/rpi4/README.md`, `ops_kit/hil/docs/PART_A_SELECT_TEST_CASES.md`; `ops_kit/runs/finalists_20261204/REPORT.md`; `ops_kit/runs/pi_os_budget/PI_OS_BUDGET_REPORT.md`; `ops_kit/runs/dhav_hy_rarl/MODEL_A` and `MODEL_B` stage reports; `dark/submission/MODEL_CARD.md`; `policies/dhav_hy_rarl/MODEL_A/MODEL_CARD.md` and `MODEL_B`; `final_benchmark_bundle/INSTRUCTIONS.md`; `GPU_Runner/BOARD.md`; `sim2real_env/README.md`; `sim2real_bench/README.md`; `isaac-policy-bench/README.md`; `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/` (`README.md`, `TRAINING_PLAYBOOK.md`, `HIL_PIPELINE_AUDIT.md`, `FOLLOWUP_PROMPT_DEEP_THINKER.md`). Where those files disagree, the disagreement is in the text above and was not averaged away.*

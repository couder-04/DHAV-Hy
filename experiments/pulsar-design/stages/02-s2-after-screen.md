# Stage 2: what is left after the screen (draft, 26 Nov 2026)

Status: draft for discussion. Nothing here is decided. Written while job 812102 (the E1 screen) runs.
Scope (user, 26 Nov): S2 and S3 now, S4 later. Team hints read only (GitHub energy-dust, 26 Nov).

## What the screen settles, and what it does not

The screen picks the **memory trunk**: which network family keeps which guess best (per guess group).
It does not settle the eight items below. They can be drafted now and closed when the numbers come back.

| # | Item | Draft | Waits on | Ledger |
|---|---|---|---|---|
| S2-1 | Which guesses we keep | keep rule: gain on unseen episodes (R2 > 0 with sensor errors on) AND a reader (S3 or S4 uses it) | screen numbers per head | O6 |
| S2-2 | Output contract to S3 and S4 | every tick: per kept guess (mu, log sigma) in physical units, fall-risk heads (fall_h05, fall_h10), summary m (D20, size open); one version hash | S2-1 | D17, D20 |
| S2-3 | Grip and motor as margins | S3 needs "how much grip and torque is left", a lower bound, not the true value; report mu_lb and headroom next to (or instead of) mu and s | S2-1, M1/M2/M3 thread | O6 |
| S2-4 | One trunk or a composite | a/b/c of test plan 16.4 (one winner; per-group heads on a shared input; per-group networks) | screen | - |
| S2-5 | Physics inputs | see hints H-a to H-e below; each joins L6 as one switch | user picks which | O16 |
| S2-6 | New-episode detection | the evaluator never resets the policy; draft: reset when the last-action block is all zeros OR all H frames are equal | nothing | carry-forward S4 |
| S2-7 | Job 2: proper training | chosen design, L6 switches, L7 robustness, L8 export + latency, sealed test opened once, 3 seeds | S2-1 to S2-5 | test plan 18 |
| S2-8 | How S4 uses S2 | interface only now (S2-2); frozen vs fine-tuned vs teacher-student is an S4 question | S4 (later) | - |

## Team hints for S2 (read 26 Nov, facts as their READMEs state them, not re-measured)

| ID | Hint | Who / where | Why it matters for us |
|---|---|---|---|
| H-a | Speed from leg kinematics: `v = R dq_w + L1 cos(q_t) dq_t + L2 cos(q_t + q_c)(dq_t + dq_c)`, R 0.086, L1 0.25, L2 0.221 m, max over legs, EMA 0.5 s. Wheel speed alone saturates near 3.4 m/s; reads 5.55 when the body does 6.3 | Ajhithesh, `hybrid_gait/superspeed/README.md` (afterburner router) | a cheap physics feature for vx at sprint speed, where wheel odometry fails |
| H-b | Knee torque from the PD law on the previous action: 6.8 N m empty, 8.7 at 5 kg, 10-10.8 at 10 kg | same | about **0.4 N m/kg**; our s2-payload page **assumed** 0.245 N m/kg (lever 0.1 m). If theirs holds, the payload floor is about 1.6x better than we wrote. To check in data |
| H-c | Payload judged only at a true standstill (all commands near 0, v < 0.3 for 1.5 s). Judging it at low command latched "payload" after any brake or strafe | same | a data trap: braking and strafing load the knees like a payload. Our payload head should be scored split by "standing / braking / strafing" |
| H-d | Step probe from leg FK in a gravity-aligned frame: `d_fr` = lowest front wheel minus lowest rear (> 0.07 m for 30 steps = step up); `d_lr` left minus right. Roughness = RMS of pitch rate and gravity x, y | same (stair switch) | a direct "step met so far" feature for the terrain guesses |
| H-e | Differential wheel odometry + FIR notch filter (`guesser_v2.py`); 18 targets; grip R2 0.667 but only on mu 0.4-1.2; push R2 about 0 | Sai, `stage2-policy` | our grip range is 0.04-1.6, so their R2 is not comparable; push from 6 frames does not work (fits our event-store design) |
| H-f | Reset rule: all state resets when the last-action input is all zeros | Ajhithesh (superspeed) | candidate for S2-6 |
| H-g | RMA phase 2: 25-frame CNN -> 16-d latent, regressed on the phase-1 latent | Rudraneel, `thou_shall_move_laterally` | the G2 builder; a ready baseline for the summary m |
| H-h | 1-D conv estimator of body speed + latent inside the policy | Deepak, `stable_mk7` | same family as our arm A (TCN) |

## Our S2 against the team's S2 work (user, 26 Nov: compare with our experiments and pipeline)

Their numbers are as their repos state them. Sai's facts are from our audit (`reports/sai_stage2_audit/codex.md`).

| Point | Ours (job 812102 + pipeline) | Sai `stage2-policy` | Ajhithesh superspeed | Rudraneel RMA | Deepak MK7 |
|---|---|---|---|---|---|
| What it is | separate learned guesser, S2 box of the pipeline | separate learned guesser | hand-written estimates feeding hand-written switches (S2 + S3 in one) | latent inside the policy | conv estimator inside the policy |
| Data | 30,034 episodes, 16 folders, many drivers, 14.9 M rows | 40 episodes, 7,800 windows, one driver (1106 cap 3.5) | none (tuned on runs) | PPO rollouts | PPO rollouts |
| Worlds | widest ranges: mu 0.04-1.6, delays, sensor errors in half | mu 0.4-1.2, payload 5 values, no sensor noise | organisers' physics | 10 parameters, pushes to 1.2 m/s | mu 0.45-1.0, payload 0-10 kg |
| Commands | drawn independent of the world, to 8 m/s, held about 4 s | fixed per episode, at most 4 m/s | live driving | PPO commands | 0-6.5 m/s |
| Outputs | about 42 named guesses + fall risk, each mu and sigma (D17) | 18 named, mu and sigma | v, leg height, knee torque, roughness, step probe; no sigma | 16-d latent, no meaning, no sigma | speed + latent, no sigma |
| Memory | up to the whole episode (fades, stores, recurrences, attention) | at most 1 s (50 frames) | EMA about 0.5 s + latches | 25 frames | 10 frames |
| Split | by episode, grouped by world seed; held-out driver; sealed test | by window: all 40 episodes in both train and val (leak) | - | - | - |
| Proof | offline scores now; in-policy test is L9 (with S4) | offline only, on the leaked val | 245 runs, 0 falls, in the organisers' physics | used in a policy | 0 falls on their suite |

What this tells us (facts, no choice):
1. Ours is the only S2 with an honest split and wide worlds. Sai's R2 values are optimistic (leak, narrow grip, one driver).
2. Every S2 that is **proven in a policy** is small and short-memory (0.2-1 s). Ours is not yet proven in the loop. That is L9, and it needs S4.
3. Their best features are cheap physics: leg-FK speed (H-a), PD knee torque (H-b), FK step probe (H-d).
   Our `features.py` `phys_plus` already holds the PD torques for all 16 joints (H-b). Leg-FK contact speed and the
   FK step probe are not in our features yet. They would be L6 switches.
4. Nobody else gives sigma, except Sai. Our S3 lower-bound idea (`03-safe-limits.md`) depends on sigma being honest.

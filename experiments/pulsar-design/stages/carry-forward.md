# Requirements carried forward to later stages

When a stage is designed, read its section here first. Each item: where it came from, what it asks.

## Worlds & ranges (training worlds)
- From s1-rate (22 Nov): train with loop-rate jitter +-30 %, frame drop 10 %, delay jitter 40 ms (already in the decided widest ranges).

## Stage 2 (feel the world)
- From s1-rate (22 Nov): candidate guess "real tick period" dt_hat ~ (q_t - q_{t-1}) / qdot; to decide in O6 (which guesses to keep).
- From s1 (16 Nov) and 2e: command-delay cue must be in the data (a_sent in frame cols 41-56) before delay can be judged.

- From s2-what thread (23 Nov): option M4, deliberate probes (push-pull wheel slip for mu and s, action step for delay); driver may inject probe segments in S2 data; compare with/without. Open with M1-M3.

- From s2-payload thread (23 Nov): collect.py/evaluate.py save every prediction (mu, sigma, truth, episode, w, event flags) and log the full metric set in 02-feel-the-world.md (23 Nov entry).

- From s2-plan thread (23 Nov, O17 open): world model f(history, a, guesses) -> x_(t+1) could be built and tested in S2 with H5; log 1-step and k = 5/25/100 prediction error; residual usable for push/grip-change detection.

- From the S2 screen (26 Nov, user agreed in the results-page thread): score push_recent and drop_recent by event in the S2 training design: detection rate and delay per push / drop against dv or drop height, PR-AUC, and the share of positive ticks (ceiling H(p)); check both labels (push relabel, drop edge) first.

- From S3 review page R6 (user, 28 Nov: "remember them for round 3 for S2"): gaps G1-G5 (delay read by S3 too; step / roughness / terrain-class heads; surprise signal; grip margin and torque headroom as heads; constants weak on the unseen driver) go into round 3. Table in stages/02-s2-final-design.md, section "Round 3: gaps carried from S3".

## Stage 3 (safe limits)
- From s1-rate: the speed limit must account for delay: distance blind = v * tau; delay eats phase margin omega_c * tau.
- From w-soil (22 Nov): on soft ground the rut drag c_r ~ tan(theta0/2) grows with sinkage; v_max(w) must use it; stepping may beat rolling.
- From w-dist: the same v_max(w) bound is used to draw training commands.

- From s2-plan thread (23 Nov, O17): optional short imagined look-ahead to lower v_max, only if the S2 k-step error allows.

- From s2-c2 (23 Nov, proposal): if raw commands are drawn independent of w, Stage 3's clamp u = min(c, v_max(w)) is what the robot follows; tracking is scored against u, not c.

- From s2-code thread (23 Nov): v_max(w) is a stand-in in worlds.py (8 m/s x min(1, V/kt)), kept for now by the user; also settle the wheel no-load speed (fallback 45 rad/s = 3.9 m/s rim vs 7-8 m/s reached).

- From superspeed (hybrid_gait/superspeed/policies/sprint/README.md s2, 23 Nov): speed-limit physics to replace the v_max(w) stand-in: wheel tau_max(w) = 14 (1 - w/45) N m, passive 0.0339 w + 0.2 N m, net drive zero at 40 rad/s (3.44 m/s roll), braking above 45 rad/s; top speed ~ wheel touchdown speed + stance axle retraction |v_axle_rel| (needs thigh/calf no-load speeds 19.03 / 9.516 rad/s, scaled by V/kt in our worlds); their single-leg Jacobian calc gives +85-96 N thrust at 8.5-9.5 m/s (claim, to check).

- From superspeed (hybrid_gait/superspeed/policies/sprint/README.md s6): base speed vs whole-robot CoM speed differ by up to +0.6 m/s in a lunge; limits and scores should use CoM speed (truths vx_com, vy_com recorded from 23 Nov).

- From the organisers (23 Nov, confirmed 30 Nov): measured leg curve tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2) to 24.3 rad/s (knee x2 / /2); eval uses only this curve. Braking is that curve flipped (29 Nov 12:32). Wheel curve still pending (sources/organiser_status_2026-11-30.md).

## Stage 4 (move)
- From s1-rate: any gait clock advances by measured time where a clock exists; in the evaluator (no time input) it must count ticks; a tick-counted clock drifts as f/(1+eps).
- From s1-rate: robustness to +-30 % period jitter is part of the stage 4 pass rule (E8 showed old policies survive it).

- From s2-what thread (23 Nov): if probes are used, when the policy may probe (standstill/slow straight only, zero-falls rule), and probe cost against speed.

- From s2-plan thread (23 Nov, O17): W1 auxiliary next-frame loss (train only) vs W3 planning (likely too slow for 20 ms).

- From s2-code thread (23 Nov): the organisers' evaluator never resets the policy between rollouts; any stateful history must detect a new episode itself (all H input frames identical at reset, eval_policy_dhav1w.py:179) and call reset().

- From superspeed (hybrid_gait/superspeed/policies/sprint/README.md s5): reward ideas with measured effect: convex bonus on true CoM speed (blocks pitch-surge cheating), wheel pre-spin toward 40 rad/s, touchdown slip-braking penalty (3x on first contact), stance retraction speed, low-z floor / high-z ceiling, hip-splay guard, back-EMF penalty above 44 rad/s; all gated by a smooth command gate g(v; lo, hi).

- From superspeed (hybrid_gait/superspeed/policies/sprint/README.md s5.4): mjlab's collision filter (conaffinity=0) hides self-collisions; terminate on FK wheel-to-wheel distance (0.215 m) instead, else the zero-collision rule is not trained.

- From superspeed (hybrid_gait/superspeed/policies/sprint/README.md s3.1): warm start copies actor AND critic, freezes the actor for 40 critic updates (avoids the collapse at unfreeze).

- From superspeed (hybrid_gait/superspeed/policies/sprint/README.md s3.2): gait phase from observable (q, dq) nearest-bin matching, not a clock (a 6-frame MLP cannot see a clock; clock phase drifted 180 deg).

- From superspeed (hybrid_gait/superspeed/policies/sprint/README.md s7): fully randomised gallop lost 1.24 m/s and left the lane 6/6 -> specialist + router (supports the two-policy plan). Their training had no actuator delay and narrow friction: keep our delays.

- From part_train summary.md (Parth, 22 Nov): check for rewards that conflict across phases (launch penalties vs gait; fixed by fading them once the gait engages and capping the CPG speed reference at wheel speed + 1.2: 100 m 32 -> 17.4 s); stairs + drops in training raised top speed (5.34 vs 4.80 m/s).

- From S3 R7 / Q9 (user, 28 Nov: "it should be decided by s4 specifically"): which S3 outputs S4 reads (A u only, B + 6 caps now, C + caps over a horizon, D + p_fall and c - u) is chosen in the S4 design by an ablation (same S4 recipe, input sets A-D). S3 exposes all of them; S4 must be trained with the set it reads (R5). Table: stages/03-s3-design.md "Q9 detail".

- D42 (28 Nov): S4's input includes every S3 output for now (~33 numbers, list in LEDGER D42); S4 is trained with them behind S3 (R5); its ablation may prune later.
- From the review meet (28 Nov): S4 owns height near stance, hip-side near 0, wheels under the front, no hip spread, smooth joints, stance hold at zero command, yaw tracking at high friction, COT from battery power, self-collision distance margin, pushes while rolling (sources/organiser_review_meet_2026-11-28.md).

- D52 (28 Nov): stairs are not tested; keep stair worlds only while cheap; drop them if they make S4 hard. Steps, curbs and obstacles stay.

## Stage 5 (guard)
- From s1-rate: watchdog for late or dropped frames (if a frame is later than ~1.5 T, hold the last safe target).

- From s2-plan thread (23 Nov, O17): W2 look-ahead veto of actions predicted to fall or hit a leg.

- From superspeed (release README, 23 Nov): their 245-run verification list as our final exam: driven dashes, organisers' battery, 78 standing pushes (0 / 10 kg), 30 command switches, stops from 3/6 m/s, 40+40 field runs, 43 scripted switch/brake probes, payload placements.

## Build and test (pipeline B, module M3)
- From s1-rate: measure worst-case loop time C_max on Pi-class hardware (test G13); 50 Hz holds only if C_max < 20 ms (estimate ~2.7 ms at an assumed 1 GFLOP/s).

- From team chat (Parth, 23 Nov): per-action time on a Raspberry Pi 4 must stay < 20 ms; composites run every network each step (superspeed: 4), so measure on a Cortex-A72-class CPU. Parth's single net: 0.556 ms p50 on one laptop thread.

## Done for Stage 2 (22 Nov)
- S2 data now specified on the Worlds standard (s2-data, s2-rand); new truth candidates listed (s2-targets): includes dt_hat and the delay cue from s1-rate.

# S3 pre-design tests (plan from the side chat, 28 Nov 2026, 04:15; nothing decided)

User (28 Nov, ~04:10): S3 is not final, but queue tests now so time is not wasted during the exam (15-18 h);
run them on garuda (mech_cpu, PBS, 4 compute nodes x 128 threads, udocker container s2py). The user reviews the
results in the evening. These tests decide nothing; each one gives data for an open S3 choice.

## Common setup
- Policy under test: the ranked dark 62d9c6a combined policy (fast + lateral + stair; 7.28 m/s on 21 Nov).
  Results are policy-specific: they show where THIS policy fails, not S4's limits (re-measure with S4 later).
- Harness only: a command wrapper outside the policy (clamp and ramp of the stick), NOT S3 code.
- 30 episodes per cell (enough to find where falls start; it does NOT prove zero falls, which needs >= 300).
- Log per episode: falls, leg hits, top and mean speed, stop distance, peak slip, world values, seed.
- Same seeds across cells of one test (paired comparison).

## Tests, each tied to the open choice it informs
| ID | What | Grid | Informs |
|---|---|---|---|
| T1 | Speed vs world, one axis at a time | grip mu {0.04, 0.1, 0.2, 0.4, 0.8, 1.6} (log); slope {-15,-8,0,8,15} deg; payload {0,5,10,20} kg; leg delay {0,20,40,60} ms; each at command 2, 4, 6, 8 m/s | L1 v_max(w): does the formula sit where falls start? |
| T2 | Braking: release vs ramp | from 4, 6, 8 m/s to 0; instant vs ramp a = 2, 3, 4, 6 m/s2; mu {0.1, 0.2, 0.4, 0.8, 1.6} | L2 `a <= g(mu cos th - sin th)`; Ajhithesh 4/14 vs 0/14 on our policy |
| T3 | Turn at speed | v 2, 4, 6, 8 m/s; turn command 0.25-2 rad/s (5 levels); mu {0.2, 0.4, 0.8} | L3 `abs(v w_z) <= mu g` |
| T4 | Grip change ahead (R4) | mu 0.8 / 0.4 / 0.2 then a patch with grip x (1 - Delta), Delta {0.25, 0.5, 0.75, 0.95}; at 4, 6, 8 m/s, no slow-down | R4: fixed Delta (0.5) vs learned; what change the policy survives blind |
| T5 | Delay x gains (Emin's interaction) | leg delay {0, 20, 40, 60} ms x kp {x0.6, x1.0, x1.2} at 4 and 7 m/s, flat mu 0.8 | L6 delay limit; mixes, not single axes |

Rough size: T1 ~2,280, T2 ~1,950, T3 ~1,800, T4 ~1,080, T5 ~720 episodes = ~7,800 episodes of 12 s.

## Not on garuda (CPU, no simulation): T6 S2 calibration for S3 (R3)
On the screen checkpoints (job 812102), and on round 2's best when 812964 ends (~09:00): coverage of
mu_hat - k sigma for grip, slope, payload, cmd/obs delay, on val_heldout and on the seam / grip-change slices;
the conformal k per head at 1 % (D33 already asks for conformal k). Informs R3 (can S3 trust sigma?).

## Report back
One table per test (falls / 30 with a 95 % upper bound, speeds, stop distances), plus the cell where falls start.
Put it in handoff/REPORTS.md; the design session turns it into a page for the evening review.

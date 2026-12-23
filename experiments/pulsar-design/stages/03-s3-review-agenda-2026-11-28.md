# S3 review, 28 Nov evening (~19:30): open questions only, in order

Settled today (not re-opened): D35 hand-written parts allowed; D36 R-a always in the safe rule; D37 wheels W-A for now;
D38 conformal k + Delta 0.5 for now; D39 risk-head fixes; D40 learned candidates plan.

| # | Question | Where it stands | What decides it |
|---|---|---|---|
| 1 | Q2 rest: R-b and R-c in the safe rule? | R-a decided; R-b uses mirrored curves; R-c reframed as torque available from the sim-to-real gap | user; R-c sources and ranges |
| 2 | Q3 eps and its horizon | 1 % per run over 60 s = 0.017 % per second | user |
| 3 | Q4 safety factor s on the caps | 1.0 or 0.7-0.8 | user; T1-T5 edges |
| 4 | Review-meet additions A1-A8 | drafts in 03-s3-design.md | user, one by one |
| 5 | Q1 outputs beyond caps (height / gait mode hint) | open | user |
| 6 | Q7 when S2 is wrong (surprise head, ensemble, stop mode) | round 3 gives the signals (G3) | user |
| 7 | Q11 torque saturation vs the 80 % policy | open | user; T1-T5 derating share |
| 8 | Q14 which learned candidate first | draft: L-d, then L-a (D40) | after the S3 tests |
| 9 | S3 test choices: policy 62d9c6a vs pinned f1597e3; T1-T3 also with the 8 drivers; T6 now or after round 2 | brief ready (task 9), not started | user, then "run task 9" |
| 10 | Question to the organisers: does "No stairs" mean stairs are not tested, or no pushes on stairs? | not asked yet | sets the terrain-table priority (Q8) |

Moved elsewhere (no S3 decision tonight): Q5 / Q6 (D38), Q8 + Q13 (S2 round 3, page D8, task 10), Q9 (S4 ablation),
Q10 (after T2 + S3-E6, before S4 trains), Q12 (D37).
Not S3: code audit of round 2 has no findings yet (Codex limit, agy login); its scratchpad copy is gone, so the prompts
must be rebuilt; rerun only when the user asks, with fewer, narrower Codex runs.

## Updated 28 Nov (after D41, D42; numbering matches page R21)
Open, in order: 1 R-b / R-c with R-a; 2 gate items inside "safe"; 3 eps (Q3); 4 safety factor s (Q4); 5 review-meet
additions A1-A8; 6 heading hold S3 or S4 (Q14); 7 mode hint (Q1); 8 when S2 is wrong (Q7); 9 torque saturation (Q11);
10 first learned part (Q16, renumbered from my earlier "Q14"); 11 sweep details (Q15); 12 test choices (seeds for the
8 drivers, 62d9c6a vs f1597e3, T6 timing); 13 organiser question. Settled since: Q9 (D42), Q10 timing, T1-T3 drivers (D41).

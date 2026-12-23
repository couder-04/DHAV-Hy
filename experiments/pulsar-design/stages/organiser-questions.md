# Questions to ask the organisers (drafts; the user posts them)

1. (28 Nov) Review meet, "Perturbations (kicks or pushes) can be applied at any time, including while the wheels are
   moving. No stairs." Does "No stairs" mean stairs are not part of the final evaluation at all, or only that no
   pushes are applied while the robot is on stairs? (It sets how much we invest in stair handling.)
   -> Not asked: the user reads it as "stairs are not tested" (28 Nov, D52). Ask only if a later doc says otherwise.

## Policy size (draft, 29 Nov; not yet asked)
The 14 Nov guidance said "the actor may be about 1 million parameters (upper limit still to be tested)"; the endterm
guidelines say "the policy size cap will be announced". Question: does the cap count the whole final.pt (estimator,
safety layer and actor together) or only the actor network, and is it parameters or Pi run time?
Working rule until answered (draft, user to confirm): keep the whole file <= 1 M parameters, the S4 actor well below,
and measure Pi latency. Organisers' note (30 Nov): distilling a smaller policy from a bigger one is quick, so a
big network is not needed. The cap itself is still not announced.

## Still unanswered (private thread, logged 30 Nov 01:31)

Not drafted as questions to post. Recorded so they are not lost. Detail in
`sources/organiser_status_2026-11-30.md`.

1. L asked to put the actuator curves into the code itself. No answer.
2. Must the final logs folder hold every log? LunarForge says that is 100–150 GB compressed. No answer.
3. When does the codebase update land? The only reply so far is "Unknown, the code is running".
4. Wheel torque curve: still to come. Same for a detailed observation doc.
5. Final submission date: not announced. Bob only called it "very close".
6. Leaderboard with comments: promised for Sunday evening (29 Nov), not posted by 11pm. Last board is still 21 Nov.
7. Video request (Aerofreak, 29 Nov): every team posts videos of the policy in different situations. Xing-A posted
   7 videos of the latest policy in IIT_5709 at 8:24pm. No reply yet. Nothing else entered the thread from 22 to 28 Nov.

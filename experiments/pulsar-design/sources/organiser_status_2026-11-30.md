# Organiser status (logged 30 Nov 2026, 01:31 IST)

Source: user digest of the private thread and organiser messages, covering 22–29 Nov.
Nothing in this file is a team decision. Ledger rows G21–G27 record the rules that are now in force.
Earlier notes: `organiser_leg_torque_speed_2026-11-23.md`, `organiser_review_meet_2026-11-28.md`.

## Judging

Two stages. First the policy has to pass a stability and deployability check in sim. Only policies that pass
get ranked, by top speed and COT (cost of transport, from battery power on the real robot). The organisers said
not to worry about the rubric: make the policy stable and smooth, then push speed and COT.

Evaluation is harder than the 18 Nov note (G18: 8 scenarios). It now runs 100+ scenarios per team, uses the
real speed-torque curve, and happens daily.

## Rules and physics now in force

- Hip and thigh torque: `tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2)` for `0 <= w <= 24.3` rad/s.
  Knee: double the torque and halve the speed. Aerofreak confirmed on 23 Nov that the eval uses only this curve.
- Braking: flip the motoring curve (29 Nov, 12:32pm). This confirms the review-meet note; it is no longer a guess.
- Motors are derated on hardware, so do not rely on peak torque. Hitting the torque limit is allowed, but cut
  wasted power at high speed.
- Pushes and kicks can come at any time, even mid-run. No stairs.
- The hardware run is a 100 m track with no FPV camera.
- Sensor history is synchronised and its length can be changed.
- A size limit for the policy is coming. Distilling a smaller policy from a bigger one is quick, so a big
  network is not needed.

## What fails or costs you

- Body height too low (knees or rear wheels near the ground) or too high, or big height changes while moving.
- Leaning too much when moving sideways. It may pass on flat ground and still fall on rocks.
- Wheels tucked inward or behind the hips. Keep the front wheels under the front of the body.
- Hips spreading outward. Keep the hip-side joint at 0.
- Legs or wheels touching. For now only actual contact fails. A minimum gap may be added, so leave space.
- Sudden or violent motion when a command starts, or more leg force than the command needs. Smooth joint motion
  wins. Slight jerkiness is tolerated only at very high speed.
- Nose-diving under hard acceleration.
- Poor tracking of vx, vy or yaw, or drifting at zero command. vy matters for recovering from kicks. Commands
  outside the trained range can be ignored.
- Outright fails: cannot stand, slides instead of walking, turning that only works at low friction (they will
  test with higher friction), or anything that would not behave on real hardware.

## What the team has already done

On 29 Nov, Aerofreak asked every team to post videos of their policy in different situations in their private
thread. Xing-A posted the latest policy with 7 videos in IIT_5709 at 8:24pm. No reply yet. Nothing else came
into the thread between 22 and 28 Nov.

## Still pending (as of 30 Nov 01:31)

- The leaderboard with comments was promised for Sunday evening (29 Nov) and was not posted by 11pm. The last
  update is still 21 Nov.
- No time was given for the codebase update ("Unknown, the code is running").
- Still to come: the wheel torque curve and a detailed observation doc.
- Unanswered: L's request to put the actuator curves into the code itself, and whether the final logs folder
  must hold every log (LunarForge says that is 100–150 GB compressed).
- No final submission date. Bob only called it "very close".

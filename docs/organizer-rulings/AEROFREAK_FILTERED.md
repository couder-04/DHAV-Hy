# Aerofreak Discord dump — filtered extract
Source: `aerofreak_all_2026-12-05.pdf` (HTML→PDF capture of organizer posts, 5 Dec 2026).
Filter: keep env/sim/hardware/bench/eval/docs/ops; drop training-only tips and chatter.

## Capture header

```
Aerofreak — everything posted, PS server IIT Tech Meet 15.0
Coverage (captured 5 Dec 2026 ~09:30 IST; all times IST = UTC+5:30)
Date range: 31 Oct 2026 12:23 IST – 3 Dec 2026 14:33 IST (his latest message found; nothing newer in any channel as of
capture).
Channels checked: #xterra_mp1 (full history), thread IIT_5709 (full history; only thread under #xterra_mp1 — the Threads list
showed 1 joined thread), #announcement (7 msgs total, none by Aerofreak), #general (scrolled back to 3 Oct 2026, none by
Aerofreak). The channel category is Mid_Prep.
Counts: xterra_mp1: 98 messages, 2 images; IIT_5709 (thread): 9 messages, 0 images. Total 107 messages, 2 images.
Notes: two messages earlier ﬂagged as blank (18 Nov ~10:00 IST by entroπ, 21 Nov ~18:30 IST by L) belong to other users, not
Aerofreak. Archived-thread list not viewable via UI; poll rendered as text. Attachment-type ﬁles other than the 2 PNG images:
none found.
```

## Hardware / plant / actuators / limits (22)

### 2026-11-10 12:06:34 IST — xterra_mp1

even if it falls once
self collides once, it'a s fail

### 2026-11-10 12:08:28 IST — xterra_mp1

PS specs 
but covers for more real world scenarios

### 2026-11-10 12:22:49 IST — xterra_mp1

I don't recommend trying to just pass my evals,
after all they are limited, you will suﬀer from goodheart's law
A policy's behaviour is not unique in every scenario, if it looks to be robust, it probably is in every scenario
When you run your policy, look at if it strikes you with conﬁdence that the robot will remain safe and will keep an expensive 
payload safe

### 2026-11-10 12:27:38 IST — xterra_mp1

depends on how much torque/speed it is at when it's at the limit

### 2026-11-10 12:30:07 IST — xterra_mp1

Generally on real robots, the safety feature is 
If the robot has reached a joint limit, it will derate the joint (reduce it's kp) until it goes back into normal working zone

### 2026-11-10 13:02:36 IST — xterra_mp1

Currently yes, the script uses from deploy.yaml, I am aware of that, the ﬁnal evaluation will use the correct 
conﬁgurations(dhav1w constants) by default 
No, you won't be disqualiﬁed for using a diﬀerent characterization (I am assuming you mean the torque speed) but by default 
the characterisation(/s) I am using will be used, yes it might not be perfect or depicting actual scenario/hw, but the policy is 
expected to be robust
Sim already has a low weightage, focus on getting a good result on hardware

### 2026-11-10 13:11:12 IST — xterra_mp1

I don't recommend playing with action scales, unless you really understand what eﬀects it might bring on hw

### 2026-11-18 10:24:26 IST — xterra_mp1

One message: the two block-quoted paragraphs are quoted participant questions; the plain text is Aerofreak's own answers
Can you please consider using a ﬁxed deploy.yaml for leaderboard evaluations across all IITs? It could diﬀer from the one
currently provided and need not be shared with participants, but keeping it consistent across teams is important for
meaningful leaderboard comparisons.
Aerofreak's answer: which part of deploy.yaml?
If you mean the actuator conﬁgurations, that will be ﬁxed
Will the hardware used on the ﬁnal testing day have the same speciﬁcations as those deﬁned in dhav1w_constants.py,
particularly motor top speeds, joint angle limits, and joint velocity limits? I'm referring to diﬀerences in hardware
speciﬁcations, not minor manufacturing variations.
Aerofreak's answer: Joint angle and joint vel limits will be the same (as designed by the team), if there are some updates
regarding the hardware you guys will receive them; and as for minor manufacturing variations, that is the sim2real gap;

### 2026-11-18 10:42:18 IST — xterra_mp1

actuator blocks, eﬀort limit,  wheel vel clip, policy_dt; These will be ﬁxed in the ﬁnal eval
The ongoing eval is not concerned with the ﬁnal evaluation so even I am not really concerned with this atm; 
The stiﬀness/damping are the kp, kd you train the policy at so I am not really concerned, as I have said, kp 40 and kd 1, we 
have been using, if you want to experiment/know something else will work better, you are welcome to

### 2026-11-18 11:06:58 IST — xterra_mp1

URDF is wrong
my bad

### 2026-11-18 19:52:22 IST — xterra_mp1

@everyone I will be giving the rudimentary curve for speed torque, actually tested on a dyno.
This will be for the leg actuators, not the wheel ones

### 2026-11-21 17:32:49 IST — xterra_mp1

@everyone 
τ(ω) = min( 38.71 ,  53.34 − 0.9759·ω − 0.04997·ω² )     0 ≤ ω ≤ 24.3 rad/s
This is the speed torque curve for the motoring side of leg actuators (hip and thigh), for knee just multiply the torques by two 
and divide speed by 2
We don't have data for the braking side yet; The blue dots are actual data points and the orange line is a ﬁt at the p50 points in 
the data
You can ignore the physics model.
Attachment image: images/20261121_1732_xterra_mp1_1.png

### 2026-11-21 17:33:08 IST — xterra_mp1

This is no-load of course

### 2026-11-21 19:38:49 IST — xterra_mp1

@everyone 
I am noticing that a few teams are using privileged information in deploy.yaml
Since there is no point in cheating in these evals, I think these are genuine mistakes, I perhaps haven't cleared up enough
I will be making it stricter from the next time, expect some guidelines soon.
The num_one_step_obs should be 60
If you are closesly following the example policy deploy.yaml you shouldn't have any issue with this

### 2026-11-29 12:32:59 IST — xterra_mp1

@everyone torque speed curve will be used in the evaluation
for the braking you can just ﬂip the motoring curve

### 2026-11-30 12:41:49 IST — xterra_mp1

reply to L (update actuator curves in the code)
sorry, don't have the time, need you guys to ﬁgure it out for now

### 2026-11-30 15:08:49 IST — xterra_mp1

@everyone 
I hope you guys are taking into account that an actuator cannot hold peak torque for long in your sim2real gap

### 2026-11-30 16:22:57 IST — IIT_5709 (thread)

Report-style message. On the page it is formatted text with bold headings and bullet lists (no table element); rendered here with
the same structure. Message had a 👍  x1 reaction.
<summary>5709: 5 falls · 6 self-contact</summary>
5709. Fell in 5 scenarios (25° slope 3, 10 kg payload 2). Fastest clean run: 9.18 m/s peak. New policy (re-evaluated 30 Nov).
The previous one ﬂipped on ﬂat at 5 and 6 m/s and failed the 150 N push at 5 m/s; ﬂat is now clean, including both pushes.
Where it fell: all three on the 25° ramp, and all three within 2 to 3 s: the standstill (tips to 152° at 3.3 s), vx +6 (152° within 2
s) and vx +11 (138° within 2 s), with the thighs on the ground. Flat and the 15° slope are clean.
Self-collision
Four rows: the three 25° falls (calf into hip on all four legs, up to 101 N) and ﬂat vx +11.0, a 145-step rear-right calf/hip
touch at 20 N without a fall. This is down from 10 rows with the previous policy.
Near misses: ﬂat vx +8 at 0.013 m, ﬂat vx +10 at 0.027 m, and 15° vx +11 at 0.027 m.
What it does well: the highest peak speed of the ﬁnished set. A 5 m/s command peaks at 6.45, 6 at 7.0 and 8 at 9.18 m/s,
and it no longer ﬂips on ﬂat.
Where it loses points
The speed is not consistent: an 8 m/s command peaks at 9.18, but 9, 10 and 11 give 6.79, 6.73 and 6.59 (means
near 5.9), so the response collapses above 8.
Ramps: it cannot stand on 25° (the standstill tips), and the 15° standstill slides back at 0.56 m/s. vx +6 delivers 1.72
m/s and vx +11 1.99 m/s on the 15° ramp.
Reverse −1 on the slopes delivers −0.42 (15°) and −0.17 (25°).
10 kg payload (COM +5, +5, +10 cm, ﬂat tests): 2 falls, both new: vx +8 and +9 ﬂip over (180° at 10.2 s and 9.4 s), with
self-contact (clearance −1.2 mm and 0.7 mm). Speeds are lower everywhere above 3 m/s: 4, 5 and 6 m/s commands peak at
3.98, 4.98 and 5.42 against 5.31, 6.45 and 7.02.

### 2026-11-30 16:22:58 IST — IIT_5709 (thread)

What to improve
1. Make the steep ramp standable: add 25° terrain with standing and low-speed commands. All three falls are within 3 s of
the start, so it is a start-up and holding problem, not a climbing one.
2. Fix the response above 8 m/s: commands 9 to 11 fall back to about 6 m/s.
3. Clearance at 8 m/s (1.3 cm) and the rear calf/hip touch at 11 m/s.

### 2026-12-02 11:14:52 IST — xterra_mp1

reply to meow (motor model for wheel motors?)
Not available

### 2026-12-02 11:18:33 IST — xterra_mp1

@everyone since we don't actually have braking side experimental data
You guys should study theory well and come up with a braking curve, I will not share the braking curve I am using 
What kind of a braking curve you use changes the sim2real, so instead of optimising for the temp leaderboard, optimize for hw

### 2026-12-03 14:33:16 IST — xterra_mp1

@everyone There's a hardware change
vary your max wheel speed (actual, not no load) between 33 rad/s and 35 rad/s
incorporating this change should only take 500 iterations or so if done in the right way, just decrease the max speed of the 
wheel per iteration by some amount

## Pi / runtime / control-loop constraints (6)

### 2026-11-18 19:42:22 IST — xterra_mp1

reply to entroπ (What test are you referring to in the 4 point?)
A policy needs to run within 0.02s for actual 50Hz control (with other bare minimum stuﬀ running on the robot)
And there is a limit of RAM on the rpi, teams have a tried upto a history length of 50

### 2026-11-18 21:57:10 IST — xterra_mp1

Rpi 4b

### 2026-12-02 14:20:38 IST — xterra_mp1

@everyone
I believe most architecures are below this
policies are 50Hz, so you should be able to conclude about your policy from this
If you are worried, just distill into smaller (edited)
Attachment image: images/20261202_1420_xterra_mp1_2.png

### 2026-12-02 17:53:59 IST — IIT_5709 (thread)

have you guys tried running your policy on an rpi?

### 2026-12-02 18:26:42 IST — IIT_5709 (thread)

Measure your runtime on rpi

### 2026-12-02 18:27:51 IST — IIT_5709 (thread)

What do you think will happen if you miss a control loop

## Deploy / TorchScript / submission contract (7)

### 2026-11-01 00:54:48 IST — xterra_mp1

reply to his own 'public leader board' message
There is no sandbox env needed
you guys don't need to worry about the policy being able to run on hardware
Here's the small brief on how we will process the policy:
So we will use the .pt and the deploy.yaml to convert to a diﬀerent format, agent.yaml is for sanity checking
The .pt is useless without the exact architecture it is using so keep your runner.py or any other ﬁle involved with the 
architecture up to date for sure
We are doing this stability analysis to help you guys know if your policy is stable enough for the robot, this is the same check I 
use. The only caveat is that this test is also limited, so there will be a sim to real gap, which is for you guys (mostly only during 
boundary conditions at high speed) to solve. (edited)

### 2026-11-01 00:57:57 IST — xterra_mp1

As for the policy size, it still has to be empirically tested as to what the upper cap is. That will be done shortly but you guys can 
comfortably scale to a million params for the actor

### 2026-11-04 22:35:22 IST — xterra_mp1

reply to his own message 'Yes, torchscript, ig I did not go over that part...'
@here I have updated the repo, I have added a simple script to generate torchscript, although, you will have to change it's 
code to generate torchscripts according to your actor
Please note, the submission folder has changed slightly, go through the readme

### 2026-11-04 23:28:31 IST — xterra_mp1

guys make sure your deploy.yaml has the correct max speed your policy is trained to

### 2026-11-05 00:24:57 IST — xterra_mp1

@everyone only 6 teams have pushed a torchscript
6 still have the same unmodiﬁed example 
and 5 have either not made a fork or have not given me access

### 2026-11-18 10:05:56 IST — IIT_5709 (thread)

See as long as your torchscript contains everything, you can do whatever you want, I will just run the torchscript with the 
information that deploy.yaml passes

### 2026-12-02 17:49:42 IST — IIT_5709 (thread)

I have not yet looked deep into your architecture 
but I have been told your acrchitecture has problems with deployment

## Eval / leaderboard / scenarios / stability (29)

### 2026-11-01 00:42:55 IST — xterra_mp1

As you guys know there will be a public leader board during the duration of the PS (unrelated to the ﬁnal eval scoring), to help 
you with stability analysis
the ﬁrst eval from your submissions will happen on 4th Nov (edited)

### 2026-11-01 14:55:08 IST — xterra_mp1

reply to Sadashi (4th EoD commits question)
Yes, 4th EOD commits will be considered
The leader board will be updated by morning

### 2026-11-04 22:19:13 IST — xterra_mp1

reply to KP (obstacle courses/stairs?)
sprint as I said, some uneven will be tested and that will be very quick

### 2026-11-04 22:35:42 IST — xterra_mp1

reply to Shivam (update complete codebase in fork?)
yes, update the complete code base otherwise it won't be evaluated properly

### 2026-11-05 01:00:53 IST — xterra_mp1

leaderboard has been updated

### 2026-11-10 10:59:11 IST — xterra_mp1

Leaderboard has been updated

### 2026-11-10 11:00:40 IST — xterra_mp1

Good to see that multiple teams have crossed the 5m/s mark

### 2026-11-10 11:52:03 IST — xterra_mp1

reply to his own 'Leaderboard has been updated'
@everyone I updated it again, added a few more cases
I hope now you guys understand that this is not a simulation based PS

### 2026-11-10 11:54:53 IST — xterra_mp1

Manually looking at the team 1960's policy,  I would even fail this one

### 2026-11-10 12:27:11 IST — xterra_mp1

would you want this happening on your own robot?

### 2026-11-12 22:42:18 IST — xterra_mp1

@everyone the leaderboard will get updated by morning

### 2026-11-13 11:33:58 IST — xterra_mp1

@everyone the leaderboard has been updated

### 2026-11-13 11:36:49 IST — xterra_mp1

I will be taking a review on policies soon
Explaining how you can analyse behaviour from stability, if a team is okay to any of their policy being analysed in front of 
everybody, react to this message 
I won't be getting into the details of arch or training setup, just inference from behaviour in sim

### 2026-11-13 11:37:38 IST — xterra_mp1

Great to see our ﬁrst 8m/s mark 
Has anyone managed to calculate what the actual limit for the robot might be? Would require some good mechanics

### 2026-11-13 11:39:00 IST — xterra_mp1

if a team hasn't had their submission evaluated tag me in the private thread

### 2026-11-14 19:09:01 IST — xterra_mp1

reply to Ag28 (have you run this on the new test cases added in last evaluation?)
Yes

### 2026-11-18 10:09:33 IST — xterra_mp1

If any team was not evaluated in the last submission, lmk

### 2026-11-18 10:21:59 IST — xterra_mp1

Also a few pointers
The policy output won't be clipped, however, if the joints are hitting their limits in hardware, they will be derated, I am not 
simulating this yet

### 2026-11-21 18:20:43 IST — xterra_mp1

@everyone leaderboard has been updated
The next evaluation will be monday night, and the evaluations will happen every 2 days now

### 2026-11-21 18:22:52 IST — xterra_mp1

[POLL] Behaviour review meet tomorrow 4PM, respond in 8 hours; If you want your policy's behaviour reviewed by me tag me 
in your thread (will happen publicly on a g meet though) — option 'Yes' 31 votes 100%

### 2026-11-29 12:08:59 IST — xterra_mp1

@everyone a much broader eval is underwa, the leaderboard will be updated with comments by evening

### 2026-11-29 12:09:40 IST — xterra_mp1

In the meanwhile in your private thread, please generate a video of your policy across diﬀerent situations
I will give it a review

### 2026-11-29 12:29:21 IST — xterra_mp1

reply to u_never_know_me_112 (when will codebase be updated?)
Unknown, the code is running, the eval scenarios are 100+ this time per team (edited)

### 2026-11-29 12:44:55 IST — xterra_mp1

reply to TheHawk (dates for next evaluations)
daily now

### 2026-12-01 15:08:36 IST — xterra_mp1

@everyone leaderboard has been updated

### 2026-12-02 14:21:45 IST — xterra_mp1

reply to Tony Stark (update leaderboard for today)
underway, will take time

### 2026-12-02 16:28:45 IST — xterra_mp1

reply to Suiiii77 (when can we expect leaderboard being updated?)
As soon as it's done

### 2026-12-02 17:50:03 IST — IIT_5709 (thread)

Can you explain in layman terms what your policy is and what inputs are going into the policy?

### 2026-12-03 11:17:27 IST — xterra_mp1

reply to sushi ("can we please get the feedback about failed testcases on private channel.")
I am inclined to push it directly to GitHub

## Docs / report / final submission ops (3)

### 2026-11-30 12:39:27 IST — xterra_mp1

reply to meowzart (ﬁnal report structure?)
just do in the style of a research paper

### 2026-12-02 16:26:09 IST — xterra_mp1

reply to double._.deuce (page limit for ﬁnal report?)
Follow the 3 Cs
Crisp
Concise 
Clear

### 2026-12-02 16:52:19 IST — xterra_mp1

reply to Bob (novelty ppt vs ﬁnal ppt)
ﬁnal ppt will include novelty
you don't need to submit the ppt right away for me, but idk about hte rules set by OCs (edited)

## Repo access / PS ops (17)

### 2026-11-01 00:27:54 IST — xterra_mp1

@here Teams have been given access 
Create your own fork and give the github id Mehul0x access to the fork 
Don't worry about doubts, I am open to any doubts anytime during the duration of this PS
Goodluck!

### 2026-11-01 00:36:25 IST — xterra_mp1

reply to Ev1lMystery: "Hey @Aerofreak the forking is disabled. Could you please enable it?"
that will be done shortly
you guys should go through the repo in the meantime

### 2026-11-01 00:43:53 IST — xterra_mp1

reply to Ev1lMystery (forking disabled)
I think it's enabled now, check

### 2026-11-01 20:55:03 IST — xterra_mp1

There are still only 13 forks

### 2026-11-02 15:56:58 IST — xterra_mp1

reply to Retardedmonk (no repo access)
Dm me the github id

### 2026-11-05 01:01:26 IST — xterra_mp1

the repo

### 2026-11-08 22:51:03 IST — xterra_mp1

reply to plssparemee64_60704 (no repo access yet)
You guys will get it tomorrow, don't worry

### 2026-11-09 13:42:49 IST — xterra_mp1

reply to knl (can we have transcript of doubt clearing session?)
Did you get a transcript?
I can't make a pdf for all the doubts again, if you guys have any doubts, just ask in the channel

### 2026-11-09 13:44:22 IST — xterra_mp1

reply to plssparemee64_60704
Invite has been granted

### 2026-11-09 13:46:20 IST — xterra_mp1

reply to knl (where will repo link be shared?)
your team has been granted access to the repo, fork it and give Mehul0x access
Also I suggest to hide your personal information, giving away your identity, otherwise the OC might disqualify you

### 2026-11-10 10:59:14 IST — xterra_mp1

reply to knl (What level of access to give?)
read

### 2026-11-12 22:42:42 IST — xterra_mp1

I will clear the doubts tomorrow

### 2026-11-13 11:39:06 IST — xterra_mp1

I will be resolving the doubts in the 2nd half

### 2026-11-14 19:16:35 IST — xterra_mp1

I think I have resolved everyone's doubts for now if I haven't lmk

### 2026-11-18 10:42:55 IST — xterra_mp1

@modiji I think I have already updated that in the fork, kindly pull to the latest changes
and send me the website link please (edited)

### 2026-11-26 17:57:00 IST — xterra_mp1

@everyone eval will be done some time later
And I will clear doubts by tomorrow
The team is very busy right now
Thank you for your patience

### 2026-11-29 12:09:05 IST — xterra_mp1

doubts will be cleared as well

## Excluded (training-only)
- `2026-10-31 12:23:18 IST`: Hi, I am from xTerra handling this ps I understand the confusion regarding the repo But this isn't a coding based problem You need extensive literature review before you can start 
- `2026-11-01 01:03:43 IST`: Also if it isn't obvious, cite your sources, this is a research based PS, treat it like one
- `2026-11-06 13:31:20 IST`: Reminder to log your experiments properly We do want to see ablations in the ﬁnal technical report even if the experiment failed or had no result you should be able to explain what
- `2026-11-06 13:33:41 IST`: Also I am seeing in model cards that most teams are using Laptop GPUs  Please ask your institue for access to better GPUs (desktop or server grade), there will be a huge diﬀerence 
- `2026-11-30 12:41:32 IST`: reply to sushi (what to include in logs) the tensorboard ﬁle; if that is too big, just attach a pdf of the curves one will be looking at in general
- `2026-11-30 12:42:13 IST`: @everyone make sure your mean_action_std in training goes under 0.3
- `2026-12-01 15:08:28 IST`: reply to his own '@everyone make sure your mean_action_std in training goes under 0.3' high emphasis on this

## Excluded (noise/chatter): 16 messages

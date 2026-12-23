# Note 6: Who does what, and how we discuss rewards

Status: 17 Nov 2026. **Split decided: T3 (ledger D16), to take to the team.** The owner names in section 4 are a draft, not assigned. The rest is still for discussion. The user asked: as team lead,
how should the work be divided, what has everyone in `energy-dust` done, and how do we discuss
reward functions.

## 1. What changed this week (rules)

From the organisers' Discord, relayed by the user (ledger G11 to G14):

| Question | Answer |
|---|---|
| Several networks in one `.pt`, picked by hand-written logic | **Yes** (G11) |
| One network that learns to pick its mode | **Yes** (G12) |
| Robot computer | **Raspberry Pi 4**; RAM still to come (G13) |
| Scripted gait signal, heading hold, fixed output clamps | **asked 17 Nov, no answer yet** (G14). The ranked dark submission uses all three |

**Decided (user, 17 Nov; ledger D19): we do not rely on these answers.** The main line trains
the policy as one learned network, as before. The team may explore switching and hand-written
parts as a side track. The paragraph below is what the answers would open, kept for that side
track.

**What this would open for the pipeline.** G11 means stage 3 (set the safe limits) and stage 5 (guard)
may be hand-written code inside the file, and that several policies (for example a sprint policy
and a rough-ground policy) may share one file with a switch. G13 sets the time budget: every step
must run on a Pi 4 inside 20 ms.

## 2. The stage 2 guesser does not need the command

The user's question: if we build the guesser in stage 2, can it work without the command? **Yes.**
Inside our file we choose what goes into each part. The evaluator hands us the full frame; the
guesser can get only the sensors and the last actions, with the 3 stick numbers left out.

- **Why leave it out.** The guesser should say what the world is, not what the driver wants. With
  the command in, it can cheat: "body speed = the command" is right most of the time in training,
  and wrong exactly when the robot slips or is pushed.
- **When to keep it in.** For the world-model idea (O17, W1: "predict the next frames"), the
  command helps, because what happens next depends on it.
- **Test (draft).** Same guesser with and without the command; compare the speed-guess error in
  the moments that matter (slip, push, braking).

## 3. Who has done what (`energy-dust`, commits since 1 Nov, read 17 Nov)

GitHub handles only; the user knows who is who.

| Handle | Repos | What it covers | Fits which stage |
|---|---|---|---|
| AjjuOP | `hybrid_gait`, `fast_aux`, `Aux-PPO`, `draco-multi-teacher` | the ranked sprint policy (gait generator + hand-written layer); Aux-PPO, which passes the team suite's gate | 4 Move (sprint), 3 limits |
| couder-04 | `environments`, `xfarm`, `xfarm-cli`, `train_fast` | the team suite (envsuite), the training farm, a CPG flight-gait speed policy | tests, training world |
| saitejo | `draco`, `saipipeline1`, `quadruped-1106-submission` | the 1106 rough-ground policy, dash pipelines | 4 Move (rough ground) |
| nime-chronicles | `thou-shall-climb`, `thou-shall-not-drift`, `thou-shall-not-fall`, `emin_job-` | CPG policies for stairs, low drift and 10 kg payload | 4 Move (terrain, payload) |
| Deepak-08-Nagar | `deepak_HIM-PPO` | HIM-PPO (velocity guess plus learned summary) | 2 Feel the world |
| EigenRudra | `sim2real-bench`, `RMA`, `himloco-train` | the real-robot bench (used in 1b), RMA training | 1 Sense, 2 Feel |
| PyGuy2 | `sim2real-policy` | six RMA policies (r10k_it399 was used in E8) | 2 Feel (G2 type) |
| yashashwanidixit | `himloco-train` | HIMLoco training | 2 Feel |
| Mehul0x | `dark` | leaderboard updates, submissions | submission |
| Sadashii | `benchmarks`, organiser questions | benchmarks, rule questions | rules, tests |
| Jayinaksha | everywhere | lead, design, benchmarks | all |

## 4. Three ways to split the work

| Option | How | Good | Risk |
|---|---|---|---|
| T1 By stage | one owner per pipeline stage (sense, feel, limits, move, guard) plus one for tests | matches our design; clear interfaces | stage 4 is most of the work and would sit with one person |
| T2 By world | one owner per kind of ground or test: flat sprint, rough and steps, payload and push, lane and drift, stairs | matches the team's past work (section 3); each owner brings a policy | five separate policies, hard to merge into one file |
| T3 Both | a small core team owns the shared stages (1, 2, 3, 5 and the tests); world owners own stage 4 policies and their rewards, all inside the same pipeline, combined into **one network** on the main line (D19); a switch (G11) only on the side track | uses everyone's strength and keeps one pipeline | needs fixed interfaces early (what each stage reads and gives) |

**What T3 would look like, as a draft only** (names from section 3, not assigned):

| Part | Draft owner pool |
|---|---|
| Stage 1 sense, real-robot cases, 1a/1b | EigenRudra, Jayinaksha |
| Stage 2 guesser | Deepak-08-Nagar, PyGuy2, yashashwanidixit |
| Stage 3 limits and stage 5 guard: learned inside the one network on the main line (D19); hand-written versions as a side track | AjjuOP |
| Stage 4, flat sprint | AjjuOP, couder-04 |
| Stage 4, rough ground and steps | saitejo |
| Stage 4, payload, push, drift, stairs | nime-chronicles |
| Tests and training world (suite, farm, ranges) | couder-04, Sadashii |
| Submission and leaderboard | Mehul0x |

## 5. How to discuss rewards

Rewards are where the team disagrees most, and every repo above uses its own set. A way to make
the discussion concrete:

1. **Inventory first.** **Done, first pass (17 Nov): the Rewards tab.** Collect every reward term used in the team's repos into one table: name,
   formula, weight, which policy used it, and what that policy scored. One person, about a day.
2. **Tie each term to a rule.** Every term must serve one item: a pass rule (no fall, no leg
   hit, torque), the score (speed, tracking), or a stage (for example "stay inside stage 3's
   limits"). A term that serves nothing is dropped.
3. **Three groups, decided in this order:** (a) what ends an episode or is punished hard (falls,
   leg hits); (b) what we want more of (speed, tracking on all three stick axes); (c) what keeps it
   clean (energy, smoothness, torque margin).
4. **Guesser losses are not rewards.** Stage 2 learns from the simulator's true values with a
   plain error, outside the reward.
5. **One change, one test.** Each term change is tried on the same small recipe with the same
   seeds and judged on the same gate, as in our other experiments.

The reward register could live next to the Values register, with the same columns.

## 6. Questions for the discussion

1. ~~Split by stage, by world, or both?~~ **T3 (user, 17 Nov; D16).**
2. ~~Who collects the reward inventory?~~ **Claude did a first pass, 17 Nov (Rewards tab).**
3. ~~Do we wait for the G14 answer?~~ **Main line does not rely on it: one learned network (D19). Hand-written parts only as a team side track.**

## 7. Team docs (18 Nov)

Three editable docs for the team (user, 18 Nov). Private until the user shares them. Not final:
the team adds findings, sources and better ranges in the last column of each table.

| Doc | What it holds | Link |
|---|---|---|
| Doc 1, Sim-to-real cases | timing, sensing, start and format cases; robot and motor differences; 1b results | https://claude.ai/artifact/JtxyfsSifLphGwg9sfAB2S |
| Doc 2, Reward terms and overlaps | every term: maths, weights by family, expected overlaps; overlap measures; suspected conflicts | https://claude.ai/artifact/LacgxxpAT3gHp1PwaD3T8g |
| Doc 3, Frame, guesses, terrain and ranges | the 60 numbers, stage 2 guesses with "how sure", actor and critic inputs, terrain features, world ranges, what to explore | https://claude.ai/artifact/6pVHevNfzb8jqKZmdMTvtF |

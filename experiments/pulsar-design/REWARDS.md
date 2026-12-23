# Reward inventory (step 1 of the reward discussion, Note 6 section 5)

Status: first pass, 17 Nov 2026 (user: "do it"). Read-only from the `energy-dust` repos. Weights
are as written in each repo's config; scales differ between codes (some multiply by the step
time, some do not), so compare weights **within** a family, not across families. Nothing here is
decided.

## 1. The families

Most team policies descend from a few reward sets. Each family below is one set; the repos list
who used it.

| Family | Where it is defined | Used by (repos) | Terms |
|---|---|---|---|
| F0 Starter | `phase1_env_cfg.py` in the starter (`himloco-train`, `dark`) | 1700 baseline lineage, `himloco-train`, `deepak_HIM-PPO` (no code in its repo) | 26 |
| F1 Gait and launch | saved `env.yaml` of `thou-shall-not-drift` and `thou-shall-climb`; round 6 in `train_fast`, `emin_job-` | nime-chronicles, couder-04; likely the parent of the ranked `hybrid_gait` file (not checked) | 40 = F0 + 14 |
| F2 RMA | `rma4_env_cfg.py` (`RMA`), `rma6/rewards.py` and `recipes/stages/*.json` (`sim2real-policy`) | EigenRudra, PyGuy2 | F0 reweighted + drift and phase terms |
| F3 Race | `race_env_cfg.py` (`draco-multi-teacher`) | AjjuOP, saitejo | F0 + race terms |
| F4 Aux-PPO | `train/constants.py` (own MJX environment) | AjjuOP | 23, own set |
| F5 fast_aux | `ppo_cpu.py`, `es_finetune.py` (distilled, then tuned) | AjjuOP | own small set |
| F6 Our RL v9 | `deep/rl/adapt/configs/bw_rl9.json` | Jayinaksha | teacher anchor + world terms |

## 2. The terms, by what they are for

Groups follow Note 6 section 5: (a) punish hard, (b) want more, (c) keep it clean; plus two
groups the team added: (d) lane and heading, (e) gait shape. Empty cell: the family does not use
the term.

**(a) Punish hard: falls, hits, limits**

| Term | F0 | F1 | F3 | F4 | Notes |
|---|---|---|---|---|---|
| fall / termination | episode ends | episode ends | episode ends | -2.0 penalty and ends | F5: alive bonus, fall penalty |
| self-collision | | -1.0 | -1.0 | | r10k (F2): self-collision weight 6.0, and it ends the episode |
| leg barrier / cross-leg clearance | | leg_barrier -0.5 | | cross_leg_clearance -5.0 (front and rear wheel closer than 0.22 m) | |
| joint limits | | | -2.0 | -10.0 | |
| torque near the limit | | | | torque_sat -2.5 (above 72 % of available) | F1 round 6 family X: wheel torque reserve above 70 %; F5: penalty after 3 ticks above 80 %; r10k: torque weight 0.8 at 60 % |

**(b) Want more: speed and tracking**

| Term | F0 | F1 | F2 RMA4 | F4 | Notes |
|---|---|---|---|---|---|
| track forward speed (exp) | 1.0 | 1.0 | 1.0 | track_vx 2.5 | F0 width grows with the command (k 0.4) |
| track forward speed (linear) | 0.3 | 0.3 | | | |
| track sideways (exp + linear) | 1.0 + 0.3 | 1.0 + 0.3 | 2.0 | track_vy 1.0 | |
| track turn rate | 1.0 | 1.0 | 2.5 | track_wz 1.0 | |
| average speed over 1 s | 0.5 | 0.5 | | | |
| directional progress | 1.0 (cap 2 m/s; 3 in the high-speed recipe) | 1.0 | cap 5 m/s | | F3: 2.0 with an overspeed bonus |
| launch speed | | 4.0 | | | F1 also: launch support -3.0, front load -1.5, grip balance -1.5, pitch -1.0, slip -1.0, jerk -0.2, heading -0.5, stand pose 2.0 |
| overspeed | | -0.5 | margin 0.6 | | F3: -2.0 |

**(c) Keep it clean**

| Term | F0 | F1 | F2 RMA4 | F4 |
|---|---|---|---|---|
| vertical speed | -2.0 | -0.5 | | -2.0 |
| roll and pitch rate | -0.05 | -0.02 | -0.15 | -0.05 |
| body tilt | -2.5 | -1.5 | -3.0 | -5.0 |
| body height | -5.0 | -2.0 | -4.0 | +0.5 (reward) |
| leg torques | -2e-5 | -2e-5 | | -2e-5; energy -1e-4 |
| action rate, smoothness (legs) | -0.08, -0.04 | -0.02, -0.01 | | -0.01, -0.005 |
| action rate, smoothness (wheels) | -0.01, -0.005 | -0.01, -0.005 | | |
| hip spread, joint pose | -0.10, -0.50 | -0.3, -0.03 | | |
| stand still, no motion without command | -0.5, -0.005 | -0.5, -0.005 | | stand_still -1.0 |
| soft landing, ground force while moving | -2e-3, -2e-5 | -5e-4, -5e-6 | | |
| wheel in the air too long, wheel touchdowns | -1.0, -0.005 | | | |
| wheel slip | | rolling slip -0.5 | slip excess -0.10 | -0.2 |

**(d) Lane and heading** (added because of the 100 m dash drift)

| Term | Where | Weight |
|---|---|---|
| off-direction motion | F0, F1 | -0.5 (RMA4 -1.0) |
| sideways speed at speed | RMA4, F3 | -2.0 |
| heading drift | F3 -1.5; F4 -6.0; RMA6 -0.5; r10k weight 3.0, sharpness 10 | |
| yaw rate when no turn is asked | F4 | -5.0 |
| left-right wheel target gap when no turn | F4 | -2.0 |
| left-right ground force balance | RMA6 | -0.5 |

**(e) Gait shape**

| Term | Where | Weight |
|---|---|---|
| stance force, swing force, swing clearance | F1 | 0.8, -1.6, 1.2 |
| diagonal phase contact | RMA4 0.10, RMA6 0.1, F3 0.15 | |
| leg sweep, thrust, recovery clearance ("skate") | F4 1.2, 0.8, 0.4; F3 0.5 | |
| curb reflex, wheel edge hit | F3 | 1.5, -0.3 |
| banking in turns | F3 | 2.0 |
| high-speed centre of mass | RMA4, F3 | -0.50 |

## 3. What each family's policies scored

From each repo's README and our own runs. Different tests, so read as a rough guide.

| Family | Policy | Result |
|---|---|---|
| F0 | 1700 (organisers' baseline) | leaderboard 5.54, ranked; 0 falls in E2; E8: survives all timing cases |
| F1 (likely) | dark `2d8051d` (gait generator + hand-written layer) | **leaderboard 6.54, ranked 6th**; team suite score 53, gate fail on the torque rule |
| F1 | thou-shall-not-drift r8 | 100 m in 18.04 s, mean 5.40 m/s, 0.62 m drift, no fall (one run) |
| F1 | thou-shall-not-fall r7 | 10 kg dash mean 4.81 m/s, no fall (one run) |
| F2 | r10k_it399 | E8: no falls with no factor, but fails rough, steps and slopes; 12 098 joint limit hits |
| F4 | Aux-PPO v2 | **team suite gate PASS on all 23 scenarios** (its README) |
| F5 | fast_aux `policy_fast` | about 6 m/s, 0 flat falls in the organisers' script, fails several gates |
| F6 | 8 Nov submission (DAgger student) | leaderboard 2.98, fell + self-collision, not ranked |
| ? | 1106 (saitejo, trained on rough ground) | leaderboard 6.05 on 13 Nov, fell + self-collision, not ranked. Reward set not read yet |

## 4. What stands out (facts from the tables, no decision)

1. **Only F4 (Aux-PPO) has a strong torque term, and it is the only one that passes the team
   suite's gate.** F1's ranked file fails exactly on the torque rule.
2. **Self-collision is a term in F1, F3 and r10k, but not in F0.** The 8 Nov and 1106 files that
   self-collided on the leaderboard came from families without one (F6, unknown).
3. **Lane keeping is patched five different ways** (group d). Nobody shares one term.
4. **Tracking weights are close everywhere (about 1.0)**, but F4 puts 2.5 on forward speed.
5. **Gait shape is where families differ most** (group e). F1 adds 14 terms, 9 of them only for
   the launch.

## 5. Not read yet

- 1106's reward set (`quadruped-1106-submission`; the network timed out).
- `train_fast` round 6 overrides (`plan.json`, the DARK_* values).
- `xfarm/rewards_map.py` and the `xfarm` experiment configs.
- `deepak_HIM-PPO`: its repo has only the submission, no training code.

Next step of the reward discussion (Note 6 section 5, step 2): tie each term to a rule, the score,
or a stage, and drop the rest.

## 6. Why dark does not get faster at a 7 m/s command (draft method, 17 Nov)

The user's observation: the latest dark policy (AjjuOP) is trained for 7 m/s but does not speed
up. The user's idea: run the existing policy, record every reward term and its parts, and use
statistics (overlap, divergence, covariance, correlation) to find terms that cancel each other.
Nothing below is decided or run.

**6a. Causes to tell apart.** The reward is one suspect, but not the only one. Each needs its own
check, so we know which one we are fixing.

| # | Cause | Kind | Quick check |
|---|---|---|---|
| C1 | Terms fight: speed reward is cancelled by penalties that grow with speed (tilt, height, torque, slip, lane) | reward | the method in 6b |
| C2 | The speed reward stops pulling: a narrow exp kernel gives almost no reward, and almost no slope, when the robot is far below 7 | reward | plot the speed term against the real speed for command 7 |
| C3 | The motor limit: wheel clip 45 and the knee torque cap the speed (memory: 3–5 % head room) | physics | log torque use at the top speed; near 100 % means the motors are the wall |
| C4 | The hand-written layer or output clamps in `hybrid_gait` cap the wheel or gait speed | code | read the layer; run with the clamp widened in a private copy |
| C5 | Training rarely sees 7: command sampling or curriculum keeps most episodes below it | training | histogram of commands in the training config |

**6b. The user's method, made concrete.** One policy, one fixed set of worlds, many steps.

1. **Record.** For every step: each weighted term, its raw parts (for example the error inside
   the exp), the command, the real speed, torque use, and whether the step ended.
2. **Share.** Average each weighted term. Which terms make up most of the return at high speed?
3. **Reward against speed.** Group steps by real speed (4, 5, 6, 6.5, 7 m/s). If the **total**
   reward is highest below 7, the reward itself says "do not go faster" (C1 or C2).
4. **Divergence.** For each term, compare its spread at low and high speed (KL or Wasserstein).
   Terms whose spread moves most with speed are the ones that grow against speed.
5. **Overlap (IoU).** For each pair of terms, the share of steps where both are active (above a
   small threshold). High overlap plus opposite sign is a cancelling pair.
6. **Correlation and covariance.** Between terms, across steps, inside each speed group.

**6c. A limit of the method, and a stronger form.** Correlation from one policy shows what that
policy does; it does not show what the learner is pushed to do. What fights in training is the
**gradient** of each term. Two stronger checks:

- **Per-term advantage.** Compute an advantage for each term separately (one value head per term,
  as in reward decomposition). Negative correlation between the speed term's advantage and a
  penalty's advantage means they pull in opposite ways on the same actions.
- **Gradient direction.** For a batch, take the policy gradient of each term and the cosine
  between them. A negative cosine is a direct conflict. Literature to check: gradient surgery
  for multi-task learning (PCGrad, Yu et al. 2020), and reward decomposition in RL.

**6d. What it needs.** Dark's own reward code (not read yet; likely F1), its training config, and
a rollout in its training simulator with per-term logging. CPU only, on PARAM. To fix: which
causes to test first, how many steps, and whether we go straight to 6c or start with 6b.

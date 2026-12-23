# Reward functions: breakdown, conflicts and fixes (xTerra DHAV-Hy, 1 Dec 2026)

Tags: **[code]** read in the repo, **[eval]** organisers' numbers, **[calc]** computed here from the code's formulas,
**[hyp]** hypothesis to confirm with `ops_kit/bench` before acting on it.

## 0. Bottom line

The fast policies are rewarded far more for speed than they are penalised for touching themselves or for coming
close to it. Above about 6.5 m/s, the quadratic speed bonus is worth 10 to 80 per step, while a self-contact
costs 1 and a 1 cm clearance violation costs 0.3. A fall is the only strong counterweight, because it ends the
episode. That is exactly the pattern in the organisers' 30 Nov report: self-contact and 1 to 3 cm near misses at
8 to 11 m/s without falling, then falls only where training never went (25° ramps, 10 kg with a shifted CoM at
8 to 9 m/s).

Five fixes resolve the conflicts. Apply all five in one round, so the next policy does not trade one failure for another:

1. Scale the self-contact penalty with the speed bonus, and add a calf–hip clearance barrier (no term guards that pair today).
2. Penalise overspeed at every command level, and train the command range up to the full stick you will use.
3. Use one speed target, `min(cmd, v_safe(payload, μ))`, in every speed term, not just the convex bonus.
4. Add 15–28° ramps with standstill and low-speed commands, and measure orientation and stance against the slope.
5. Let the hips steer in proportion to the yaw command, so turning at speed is possible.

## 1. What the goal rewards (problem statement)

| part | weight | what wins it |
|---|---|---|
| Real test | 60 % | 100 m dash **from standing**, driver-steered, best of 2 attempts; **a fall during normal operation means no re-run**; COT, tracking, no self-collision, yaw at speed and 10 kg payload are measured during the run |
| Hidden sim eval | 25 % | "more rigorous" than the real test; the leaderboard shows falls, self-contact and max vx |
| Report + novelty | 15 % | |
| Pre-deployment sim safety gate | pass/fail | the robot does not run at all without it |

So the reward must buy **speed without self-contact or falls under payload, friction and push variation**. Raw top
speed alone does not score.

## 2. Where things stand

| policy | falls | self-contact | max vx | 100 m |
|---|--:|--:|--:|---|
| `sf28` (submitted 29 Nov, organisers' eval 30 Nov) **[eval]** | 5 | 6 | 9.18 | — |
| `combined_v2` (current submission, 1 Dec leaderboard) **[eval]** | 2 | 1 | 7.02 | 19.8–22.8 s in the team's own sim tests **[code: MODEL_CARD]** |
| best on the board: IIT_8511 **[eval]** | 0 | 0 | 8.48 | — |

`combined_v2` routes between the mk9 base network (stable_mk7 lineage, below 3 m/s) and the sf28 multi-gear stack
with the sprint gear disabled (`HG_VMAX = 7.9`, below the 8.0 sprint up-shift) **[code]**. Its full stick tops out
near 7.3 m/s, so the 9.8 m/s sprint network is unused.

## 3. The reward stacks, term by term

### 3a. Fast stack: sf28 mid gear `sf_L23` (trot, up to 8.5 m/s) and sprint gear `H15b` **[code]**
Both gears start from the sprint environment (`train_sprint_p50._configure_sprint_env`, on top of the Launch task's
base terms). The mid gear adds the `train_smooth9.py` → `train_rt10.py` → `train_sf.py` layers and the overrides in
`args/sf_L23_sf_args.json`. Weights are per step, before mjlab's `dt` (which
scales every term equally).

| group | term | mid `sf_L23` | sprint `H15b` | shape |
|---|---|--:|--:|---|
| speed | `safe_com_vx_convex_bonus` | +2.5, v0 = 4.0 | +4.5, v0 = 5.5 | (min(v, cmd, v_safe) − v0)², capped at 6 m/s excess |
| | `directional_progress` | +6.0 | +6.0 | progress, capped at the command |
| | `sm9_mid_track` | +6.0 | — | exp(−((v − cmd)/0.6)²), only for 2 ≤ cmd ≤ 7.5 |
| | `track_lin_vel_x_lin` | +2.5 | +2.5 | 1 − \|cmd − v\|/8.5 |
| | `rt_overspeed` | −2.0 | — | (v − cmd − 0.15)², **only if cmd < 7.0** |
| gait | `wheel_prespin_target` / `stance_retract_vel` / `highstride_air_time` | +10 / +3.5 / +0.5 | +10 / +3.5 / +0.5 | |
| safety | `self_collisions` (Launch task) | **−1.0** | **−1.0** | count of self-contacts |
| | `sagittal_ipsilateral_clearance` | −12 | −12 | ((0.25 − d)/0.05)², **wheel FL–RL / FR–RR distance only** |
| | `low_z_floor` / `high_z_ceiling` | −150 / −30 (terrain-relative, `z_rel`) | −150 / −30 | base height band 0.41–0.485 m |
| posture | `flat_orientation` / `base_height` / `ang_vel_xy` | −3 / −3 / −0.2 | | world-level |
| | `hip_splay_guard_speed_cond` / `hip_velocity_penalty` | −30 / −0.22 | | hips held near 0 (0.06–0.12 rad) |
| launch | `launch_pitch` / `brake_pitch` | −8 / −4 | | |
| straightness | `sf_heading_drift` 3.0, `sf_yaw_ema` (stride-averaged yaw tracking), lane driver 50 % of episodes | | | |
| terrain mix | flat .25, grass .15, bumps5 .25, wave .10, **slope10 .10**, obstacles10 .15 | | | |
| randomisation | payload 5–12 kg in 50 % of episodes (CoM ±7 cm xy, −2…+14 cm z), μ 0.3–1.1, delay ≤ 20 ms, pushes 100–300 N | | | |

### 3b. Base network: mk9 (`combined_v2/scripts/mk9`) **[code]**
`track_vx` 3.0 (Gaussian + linear tail, reference rate-limited by `ACS_DV = 1` m/s), `track_vy` 1.5, `track_wz` 2.0,
`heading_drift` −3, `lateral_drift` −1, `orientation` −10 (world-level), `base_height` −1, `pose` −1.5 (×4 when
standing), `stand_motion` −1 (creep / 0.01), smoothness and effort terms, FK clearance barriers −10 each
(`knee_clearance`, `same_side_clearance`, `left_right_clearance`), `lateral_slide` −4, termination −10.
Terrain: rough, field, bumps, **slopes 2–12°** (the comment says it was 25° before; the heightfield is capped at
3 m), flat, curbs. Payload 0–10 kg, CoM ±7 cm xy and 0–14 cm z; pushes 150–320 N, also at the hips.
Sprint stages switch on `progress` 4.0, `sprint_speed` 0.5, `ref_prior` 1.0 and `hip_excess` −20 (`cfg/sprint_h2.json`).

## 4. Conflicts

### C1. Speed bonus versus self-contact and clearance: the trade is always worth taking
**[calc]** Convex bonus per step at the commanded speed:

| v (m/s) | 6 | 7 | 8 | 9 | 9.8 |
|---|--:|--:|--:|--:|--:|
| mid `2.5(v−4)²` | 10 | 22.5 | 40 | 62.5 | 84 |
| sprint `4.5(v−5.5)²` | 1.1 | 10.1 | 28.1 | 55.1 | 83.2 |

The penalties stay flat: a self-contact step costs **1**; a clearance shortfall costs 0.48 at 1 cm, 1.92 at 2 cm and
4.32 at 3 cm; a 10° tilt costs 0.09. Bounded tracking terms together pay at most about 14.5.
**[eval]** That is the 30 Nov picture: a 145-step rear-right calf/hip touch at 20 N on flat vx +11 without a fall;
near misses of 1.3 cm at vx +8, 2.7 cm at +10 and 2.7 cm at 15°/+11.
**Fix.** Make the cost of contact grow with the speed bonus, so the trade never pays:
`self_contact_vs_bonus = found × (5 + bonus_w (v − v0)²)` (in `fixes.py`). For clearance, use a barrier that is
already large at 1 cm short (weight −40, scale 0.03). During sprint training, also **terminate** on a self-contact
force above 30 N: a termination costs every future bonus, which is the one price the policy respects today.

### C2. No term guards the pair that actually touches (calf into hip)
**[code]** sf28 penalises only the sagittal **wheel-to-wheel** distance (FL–RL, FR–RR). mk9 guards wheel–wheel,
knee–ground and left–right wheel distances, because MJX has no self-contact. Nothing measures the calf link against
its own hip/thigh, which happens at deep knee flexion.
**[eval]** All three 25° falls had "calf into hip on all four legs, up to 101 N"; both payload flips had
self-contact at −1.2 mm and 0.7 mm clearance.
**Fix.** Add `calf_hip_barrier`: a squared barrier on the calf angle approaching its most-flexed limit
(−2.80 rad in the MJCF), with a 0.25 rad margin, weight −20, in both stacks. Keep it active at every speed and on
slopes. Use the bench's `sc_pairs` column to confirm which geom pair touches, then set the margin from the joint
angle at first contact (`cases/<name>/an/metrics.json`).

### C3. Overspeed is free between 7 and 8.5 m/s, and the network never sees commands above 8.5
**[code]** `rt_overspeed` is gated `cmd < 7.0`; `sm9_mid_track` only covers 2 ≤ cmd ≤ 7.5; the mid gear is trained
to `xmax = 8.5`; the sprint gear only engages at cmd ≥ 8 with low roughness (`GearRough`).
**[eval]** cmd 8 peaked at 9.18 m/s (overshoot); cmd 9, 10, 11 gave 6.6–6.8 (collapse).
**[hyp]** The overshoot comes from the ungated band 7–8.5. The collapse comes from the gear switch refusing the
sprint (trot pitch rate trips the roughness gate) while the mid network receives commands above anything it was
trained on. Check with `om_flat_vx+8 … +11` traces: plot `vfwd_body` and `pitch_deg` around the up-shift.
**Fix.** Apply overspeed to all commands (slack 0.3 m/s), and widen the narrow tracker to the full command range.
**Clip the command inside the policy to its trained maximum**, so the organisers' vx 11 gives the trained-maximum
behaviour, not an extrapolation. `combined_v2` already does this (`HG_VMAX`); keep it in every future build.
The speed response must be **monotonic** in stick position, so the driver can choose the risk level
(see section 7). The bench flags any command whose mean speed falls below a lower command's.

### C4. Payload and friction taper in one term, full speed demanded by the others
**[code]** Only `safe_com_vx_convex_bonus` caps its speed at `v_safe(μ, payload)` (10 kg → 6.8 m/s). The policy
does not observe payload or μ. `directional_progress`, `track_lin_vel_x_lin` and `sm9_mid_track` still pay for
reaching the full command under 10 kg on ice.
**[eval]** 10 kg with CoM (+5, +5, +10) cm: vx +8 and +9 flip over at 9–10 s; speeds are lower everywhere above 3 m/s.
**Fix.** One target for every speed term: `v_ref = min(cmd, v_safe)` (`track_lin_vel_x_safe` in `fixes.py`), so the
signal is consistent. The policy then learns to infer load from proprioception (its 6–10 frame history includes
calf torque effects) and to back off by itself. The same applies to the base-height floor: `low_z_floor` −150 at
0.41 m pushes a loaded robot to stand taller, which raises its CoM. Lower `z_min` by 3 cm when payload > 5 kg
(the reward may use privileged values).

### C5. Slopes: never trained past 12°, and posture terms fight the slope
**[code]** mk9 slopes are 2–12° (a 3 m heightfield cap ends long steep runs); the sf28 mix has only `slope10`.
`orientation` (−10, mk9) and `flat_orientation` (−3, sf28) reward a **world-level** body, and the standing pose
prior is multiplied by 4. On a 25° ramp a level body needs leg-length differences the legs do not have, so they
fold to their limits: that is the calf–hip contact of C2.
**[calc]** The wheels are velocity-damping servos (kd 0.9 N·m·s/rad). Holding still on a slope needs a commanded
uphill wheel speed offset, because the servo only makes torque from a speed error:

| slope | empty: torque/wheel → offset | 10 kg |
|---|---|---|
| 15° | 1.25 N·m → 1.4 rad/s (0.12 m/s) | 1.80 N·m → 2.0 rad/s |
| 25° | 2.04 N·m → 2.3 rad/s (0.20 m/s) | 2.93 N·m → 3.3 rad/s |

A policy that never stood on a steep slope commands zero and creeps downhill (**[eval]** the 15° standstill slid back
at 0.56 m/s). It has to learn that offset from its velocity history, which needs exposure.
**[eval]** All 25° falls happened 2–3 s after the start; the organisers themselves call it "a start-up and holding
problem, not a climbing one".
**Fix.** Ramps of 15–28° on about 15 % of tiles, built from short 3–4 m runs so they stay under the heightfield cap,
with commands weighted to standstill and |vx| ≤ 2. Orientation and the standing pose are measured against a target
pitch of 0.6 × slope (`orientation_slope_relative`, using the privileged terrain normal from the wheel contact
points). `stand_motion` stays: it is what teaches the hold.

### C6. Hips locked at speed versus yaw at speed
**[code]** `hip_splay_guard_speed_cond` (−30, ≤ 0.06–0.12 rad) and `hip_velocity_penalty` (−0.22, ×3 at low speed),
plus mk9 `hip_excess` (−20 above 0.15 rad) and `hip_abd`, hold the hips near zero. Yaw can then only come from
skid-steering four non-steered wheels. **[calc]** That needs about 200 N of differential wheel force against
roughly 40 N·m of scrub.
**[code: MODEL_CARD]** The base branch turns at 27–30 % of the commanded yaw at 1–2 m/s and 10–18 % at 3 m/s.
The problem statement scores yaw at high speed ("controllability").
**Fix.** Scale the hip limits with the yaw command: `q_max = q_max0 + 0.15·|wz_cmd|`, and the same for the hip
velocity penalty. Sample yaw commands at speed in about 30 % of fast episodes, within the existing lateral-
acceleration cap of 4 m/s². Measure with `ps_yaw_*` (delivered wz / commanded).

### C7. Not a reward, but a real-test risk: the payload latch gates the sprint
**[code: MODEL_CARD]** `combined_v2` keeps the robot on the base branch (≤ 2.8 m/s) once its standstill payload
estimate exceeds `PL_MAX = 3.0`, and this estimate "can rise above 3.0" on an empty robot. The estimate comes from
calf PD tracking error, tuned in simulation. Real motors have friction and backlash the simulation does not, so the
estimate can trip on hardware. The result would be a 100 m at walking pace in the 60 % test.
**Fix.** Remove the gate from the final build, and make the fast branch payload-robust in training instead (C4).
Until then, verify the estimate on the real robot during the practice slot: stand 3 s, then command 4 m/s.

## 5. Resolved configuration (what to change)

| stack | term | now | change to | conflict |
|---|---|---|---|---|
| sf28 mid + sprint | `self_collisions` | −1.0 (count) | `self_contact_vs_bonus` −1.0 (already scaled; = 5 + bonus) + terminate > 30 N in sprint stages | C1 |
| | `sagittal_ipsilateral_clearance` | −12, scale 0.05 | −40, scale 0.03, d_safe 0.26 | C1 |
| | new `calf_hip_barrier` | — | −20, margin 0.25 rad | C2 |
| | `rt_overspeed` | cmd < 7.0 | all commands, slack 0.3 | C3 |
| | `sm9_mid_track` | 2 ≤ cmd ≤ 7.5 | 2 ≤ cmd ≤ xmax | C3 |
| | speed target | `v_safe` in convex bonus only | `v_ref = min(cmd, v_safe)` in all 4 speed terms | C4 |
| | `low_z_floor` | 0.41 m | 0.38 m when payload > 5 kg | C4 |
| | terrain | slope10 .10 | slope10 .08 + ramp15–28 .12 (short runs), standstill-weighted commands on ramps | C5 |
| | `flat_orientation` | world-level | `orientation_slope_relative` (keep 0.6) | C5 |
| | hip limits | fixed | + 0.15·\|wz_cmd\| | C6 |
| mk9 base | `orientation`, `pose` standing ×4 | world-level / stance | slope-relative target; standing pose pitched by 0.6 × slope | C5 |
| | terrain | slopes 2–12° | 2–28°, run 3–4 m above 15° | C5 |
| | clearance barriers | wheel/knee only | + `calf_hip_barrier` −20 | C2 |
| router | payload latch `PL_MAX` | gates sprint | remove once C4 is trained in | C7 |

Code for the new terms: `ops_kit/rewards/fixes.py` (mjlab-style `env -> Tensor` functions).

## 6. Fastest route to a robust 100 m (about 4 days)

1. **Day 0 (no GPU):** run `ops_kit/bench/test_recent.sh` (organiser mirror + problem-statement cases) on
   `combined_v2`, `sf28_nov30`, `C_full_s2` and `mk7_v1`. This fixes the baseline numbers, confirms or rejects the
   [hyp] items, and gives `sc_pairs` for C2.
2. **Day 1 (fine-tune, warm start):** mid gear `sf_L23` with C1–C5 applied, 600 iterations, 3 seeds.
   Gate: 0 falls and 0 self-contact on `organiser`; `om_flat_vx+8` delivered ≥ 0.95 without overshoot above 0.5 m/s.
3. **Day 2:** sprint gear `H15b` with C1 (scaled self-contact + termination), C2, C3 and C4, warm start, 3 seeds.
   Gate: `dash_full`, `dash_full_pay10`, `dash_full_mu0.5`: 0 falls, 0 self-contact, t100 ≤ 14.5 s.
4. **Day 3:** base mk9 with C5 (ramps to 28°) and C2. Gate: `om_ramp25_vx+0/+6/-1` and `rw_ramp15_*` with no fall.
5. **Day 3–4:** rebuild the router (keep the command clip at the trained maximum, drop `PL_MAX`), then run the full
   suite in MuJoCo and Isaac (`run_play.sh suite` + `summarize_isaac.py --mujoco`), and check latency on the Pi.
   Ship only if every gate holds in both engines.

The C1 and C3 changes cost nothing in speed on clean ground: they remove behaviours (contact, overshoot) that the
scoring already punishes.

## 7. Real-test driving (best of two attempts, no re-run after a fall)
Attempt 1: about 70 % stick to bank a clean time. Attempt 2: full stick. This only works if the speed curve is
monotonic (C3) and the policy has no hidden latches (C7). The bench's `dash_vx6` and `dash_full` give both expected
times. Stand still 2–3 s before the first input: the fast branch calibrates its IMU while still.

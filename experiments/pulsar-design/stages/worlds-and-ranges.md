# Worlds and ranges (training world and tests; ledger O5)

Explainer: `reports/pipeline_explainer.html`, tab "Worlds & ranges" (w-what, w-found, w-gaps, w-standard, w-test).
Status 22 Nov: survey done; the standard card table (user's 14 Nov rule) is not built yet. Nothing decided.

## Sources read (22 Nov)
- Problem statement section 7 defaults, as listed in xfarm `xfarm/randomisation.py` (SECTION7; energy-dust/xfarm, last commits 19 Nov).
- dark `pulsar_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py` (local checkout fe9cca4, 9 Nov): foot friction 0.04-1.5 abs; payload alpha -0.0735..0.4309 (-1 to +10 kg), COM z -0.03..+0.10, 20 % pinned nominal; push velocity xy +-0.6, z +-0.4, roll/pitch +-0.52, yaw +-1.0, every 1-3 s; obs noise gyro +-0.2, gravity +-0.05, q +-0.01, qdot +-0.5; terrain curriculum.
- hybrid_gait `policies/stair/README.md`: stair net friction 0.4-1.2, payload -1..+10 kg, risers 2-16 cm, commands 0.6-1.2 m/s. Fast net README: no training ranges stated.
- envsuite (energy-dust/environments, release 3 farm_speed, suite v1.2.2) `scenarios_v12.py` STRESS_AXES at STRESS_VX = 2.0 m/s: payload 0-20 kg (train text -1..+12), COM at 10 kg up to +20 cm, voltage 1.0-0.7, kt 1.0-0.7, kp 1.0-0.6, cmd delay 0-60 ms, obs delay 0-40 ms, friction 1.0-0.08, push dv 0-2.0 m/s, rolling 0-0.1, obstacles 0-15 cm, slope 0-25 deg; terrain sweep 0.25-4.25 m/s (flat, 10 cm bumps, 10 cm stairs); top speed 2-4 m/s; composite: 1.1 m/s push, 10 kg at +14 cm, mu 0.3 patch, 10 cm blocks; pulsar: hard stop from 3 m/s, 5 deg cross slope.
- Ours: 14 Nov draft (DISCUSSION_LOG, entry 6; O5), D11 delays, O11 rolling, D15 sensing, Note 4 start ranges, E8 bench levels, E13 worlds.

## Gaps found
1. All stress points at 2.0 m/s; nothing checks robustness at 6-8 m/s.
2. xfarm marks delays, kp/kd, kt, voltage, IMU bias, rolling, wheel radius "unsupported" in training.
3. Push units mixed: dv = F dt / m (250 N x 0.1 s / 22.9 kg = 1.09 m/s; our draft 0.2 s = 2.18 m/s).
4. Physics links: 25 deg uphill needs 95 N, rolling up only below ~2.9 m/s (deep review 10 Nov) -> some draws must be linked.

## Proposals on the pages (not decided)
- Card per parameter: unit, range, reason, sampling, links, stage-2 observability, test points inside and outside training, speeds tested.
- Sampling 0.2 nominal + 0.8 range; friction log-uniform: P(mu < 0.2) = 44 % vs 11 % uniform.
- Commands drawn inside v_max(world) - the same bound as stage 3.
- Tests: axis ladders x speeds {2, 4, 6, 7.5} + random combined worlds; 0 falls in n runs bounds the rate below ~3/n (n >= ln 0.05 / ln(1-p)); team's 0/6 = <= 39.3 %.

## Proposed parameter list and distribution (22 Nov; proposal, user decides every range)
Pages w-list1..3 and w-dist.
- Ground: mu 0.04-1.5 log-uniform (spec 7); c_r 0-0.12 (O11); slope +-25 deg linked to speed (team tests); cross slope +-5 deg; bumps 0-10 cm on 0.2 m grid; steps 0-15 cm (wheel r 8.6 cm splits roll/step); 1-3 ground changes per episode (new, for H3 self-clear).
- Robot/motors (spec 7 unless noted): payload -1..+12 kg (20 % at 0; team training text), position +-7 cm horizontal, -3..+14 cm vertical; link mass x0.9-1.1; joint friction 0.05-0.4 N m (calf 0.1-0.8), damping x0.5-2.0, armature x0.8-1.2; kp x0.9-1.1, kd x0.75-1.25; kt x0.9-1.1; voltage x0.85-1.05; wheel speed gain x0.7-1.3; wheel radius +-2 %; push dv 0-1.5 m/s any direction, 0.1 s, 1-3 per episode (spec 1.2; tests 2.0).
- Timing/sensing: D11 delays, D14 jitter/drop/rate, D9/D15 gyro bias +-0.03 + walk, gravity bias +-0.03 and lag 20-100 ms, joint offset 0-0.02 rad, rounding 0.001 rad.
- Commands: vx -1.5..v_max(w), vy +-1.0, wz +-1.5, new command every 2-6 s (E13 held one per episode; grip only shows when accelerating/braking/turning).
- Distribution: terrain type categorical (flat 30, slope 20, rough 20, steps 15, low-grip 15 %), then its parameters, then robot/timing/sensing, then commands inside v_max(w); each p_i = 0.2 nominal + 0.8 q_i; Sobol sequence for even coverage; flag falls; extra drivers (stair net, 1700) because the fast net gets stuck at 12 cm stairs.

## DECIDED (user, 22 Nov, artifact comment): widest ranges
"we do till 1.6, and increase all ranges to max of what is tested or build so we have a varied distribution."
Applied on w-list1..3 (each row names the source of its edge):
- mu 0.04-1.6 (log-uniform: P(mu<0.2) 44 %); c_r 0-0.12; slope +-25 deg; cross slope +-5 deg; bumps 0-10 cm (spacing 0.3-6 m); steps 0-16 cm; drops 0-30 cm; 1-3 ground changes per episode.
- payload -1..+20 kg (20 % at 0), position +-10 cm horizontal, -3..+20 cm vertical; link mass x0.9-1.1; joint friction 0.05-0.4 (calf 0.1-0.8), damping x0.5-2.0, armature x0.8-1.2; kp x0.6-1.2; kd x0.75-1.25; kt x0.7-1.1; voltage x0.7-1.05; wheel gain x0.7-1.3; radius +-2 %; push dv 0-2.2 m/s, 1-3 per episode.
- cmd delay legs 0-60 ms (wheels half); obs delay 0-40 ms; jitter 0-40 ms; frame drop 0-10 %; loop rate +-30 %; driver smoothing 0-0.8; gyro bias +-0.04 + walk; gravity bias +-0.04, lag 20-100 ms; joint zero 0-0.04 rad; rounding 0.0005-0.006 rad; play 0-0.02 rad; flex 0-0.002 rad/N m.
- commands vx -2..v_max(w), vy +-1.5, wz +-2.0, new every 2-6 s.
Distribution page (w-dist) still a draft.

## Draw rule per parameter (22 Nov, proposal after user comment)
Rule (w-standard table): bounds only -> uniform; bounds + ratio -> log-uniform; counts -> Poisson; random walks -> Gaussian steps; plus 20 % nominal share for every parameter.
- log-uniform: link mass, damping, armature, kp, kd, kt, voltage, wheel gain, rounding step.
- uniform: payload kg (20 % at 0), payload position, joint friction N m, push size 0-2.2 m/s / direction / time, delays, jitter, frame drop, loop rate, smoothing, gyro and gravity bias, gravity lag, joint zero (random sign), play, flex, commands inside v_max(w); ground list as on w-list1 (friction log-uniform).
- Poisson(2): pushes per episode (was uniform 1-3).
- Gaussian steps sigma 0.0005/tick: gyro walk (as in RealRobot.corrupt).
- Time to next command: 2-6 s uniform or exponential mean 4 s (user's choice).

## Soft ground / football field (22 Nov)
User: final test on a football field (grass, mud, sticky mud, sand, sinking). Also: keep a robust general policy; the field is one family in the mix, not the optimisation target.
- Surface vector s = (mu, c_r, sinkage z, viscous drag b, stickiness F_adh, turf bumps sigma_h). ASSUMED ranges (pages w-field): dry grass mu 0.4-0.8, c_r 0.03-0.10, z 0-1 cm, sigma_h 0.5-2 cm; wet grass mu 0.2-0.5, c_r 0.04-0.12, z 0-1.5 cm; mud mu 0.15-0.45, c_r 0.08-0.25, z 1-4 cm, F_adh 0-10 N; sticky mud c_r 0.10-0.30, z 2-5 cm, F_adh 10-30 N; sand mu 0.45-0.65, c_r 0.10-0.30, z 1-5 cm.
- Literature check (web, 22 Nov): Wong Table 12.10 not reachable; one sourced set: LETE sand n 0.793, k_c 102e3, k_phi 5301e3, c 1.3 kPa, phi 31.1 deg (ProjectChrono forum). Handbook tyre rolling ~0.008-0.012 hard road. Rest assumed.
- Maths (w-soil): Bekker p = (k_c/b + k_phi) z^n; Mohr-Coulomb mu_eff = tan phi + cA/W (sand ~0.60); Janosi-Hanamoto tau(j) = tau_max (1 - e^{-j/K}); rut upper bound c_r ~ tan(theta0/2), cos theta0 = 1 - z/r: r 8.6 cm -> z 0.5/1/2/4 cm = 0.17/0.25/0.36/0.55. Caution: official wheel rolling 0.01 m = c_r 0.116 (O11).
- MuJoCo (w-fieldsim): mu geom friction; c_r condim 6; sinkage via solref/solimp at 56 N per wheel; drag and stickiness as per-wheel extra forces; bumps heightfield; patches mid-run.
- Field calibration (proposal): sinkage ruler, tow test c_r = F/W (W = 225 N), locked-wheel slide mu, lift-off force F_adh.
- Distribution (w-dist draft): terrain categorical flat 20, slope 15, rough 15, steps 15, low-grip 10, soft field 25 % (dry/wet grass, mud, sticky mud, sand, + patches).

## Distribution revised (22 Nov, user comment): max entropy over the feasible set (proposal)
- p(w) uniform over F (log coordinates for ratio variables); F = in-range AND physically possible. Drawn by rejection sampling from per-parameter max-entropy laws (Sobol). No terrain categories or hand-set percentages; field surfaces part of the same continuous draw.
- Feasibility checks: mu >= tan|theta|; required torque (slope, payload, sinkage) <= motor limit x k_t x voltage; |v_cmd| <= v_max(w). Slope check alone rejects 41 % of plain draws (10^6-sample Monte Carlo: theta U(-25,25) deg, mu log-U(0.04,1.6)).
- Risk: ~30 parameters -> on average 6 in their easiest 20 %; curriculum knob d in [0,1] for policy training; stage 2 data at d = 1.
- Replaces the earlier categorical draft (and the 20 % nominal share is no longer part of the base rule; the curriculum plays that role).

## Soft ground from sources (22 Nov, user: no field measurements; use Rudraneel's work + literature) - PENDING user confirmation before joining w-list pages
- Rudraneel (thou_shall_move_laterally, policy/auto8_it1200/env.yaml): friction 0.04-1.5 (wheels, abs, startup), random_rough noise 0.005-0.1 m (prop 0.4), pyramid slopes 0-0.466 (tan 25 deg, prop 0.15 each), push 1.2 m/s xy. No soft ground.
- Team grass model: envsuite scenarios.py dash_100m_grass: mu 0.6, bumps 1.5 cm on 0.25 m grid; marble mu 0.4.
- Wheel (dhav1w.xml line 129): cylinder r 0.086, half-length 0.027 (width 0.054), condim 6, friction 0.8 0.02 0.01.
- Wong soil table (via NASA TM-20250006958): dry sand n 1.1, kc 0.99, kphi 1528.43, c 1.04 kPa, phi 28; sandy loam 0.7, 5.27, 1515.04, 1.72, 29; clayey soil (38 % water) 0.5, 13.19, 692.15, 4.14, 13. LETE sand phi 31.1 (Chrono forum).
- Bekker rigid wheel for our wheel, W 56-105 N: dry sand z 2.4-3.6 cm, c_r 0.28-0.34, mu_eff 0.57-0.60; sandy loam 0.6-1.0 cm, 0.14-0.18, 0.59-0.61; clay 0.3-0.6 cm, 0.11-0.15, 0.30-0.32. Caution: Bekker less accurate for small wheels (from memory, to check).
- Vehicle tables: muddy dirt road 0.10-0.25, dry sand 0.10-0.30, wet sand 0.06-0.15, loose sand 0.12, muddy ground 0.16; ATV on short grass 0.045 +- 0.009; c_r ~ 1/D.
- Rubber on grass mu 0.68-0.80 (secondhand); wet rubber 20-30 % lower -> 0.48-0.64.
- Stickiness: no measurement found; bound F_adh <= c A = 4.14 kPa x b sqrt(D z): 7 N (z 0.6 cm), 13 N (2 cm).
- Proposed soft-family ranges: mu 0.30-0.80, c_r 0.04-0.34, sinkage 0-3.6 cm, stickiness 0-7 N, turf bumps <= 1.5 cm.
- Proposed draw: n U[0.5,1.1], kc logU[0.99,13.19], kphi logU[692,1528], c U[1.04,4.14] kPa, phi U[13,29] deg, grass cover g U[0,1] -> z, c_r, mu, F_adh by Bekker; MuJoCo rolling length d = c_r r.

## Robust and fast (22 Nov, proposal, page w-speed)
- p(w,c) = p_maxent(w) p(c|w); c ~ 0.5 U[0.8 v_max(w), v_max(w)] + 0.5 U[-2, v_max(w)] (P(c >= 0.8 v_max) 16 % -> 58 % at v_max 8).
- Speed score v / v_max(w); tests: falls on p(w) (3/n bound), speed ratio, flat dash max vx.
- One standard for S2 data (d = 1, commands to 8 m/s), S4 training (curriculum d), tests. Optional declared re-weight p(w)(1 + alpha 1[v_max >= 6]).

## Cross-check of list pages 1/3-3/3 against D1, D2, D3 and team work (22 Nov) - findings, NOT yet applied
Docs read: Google Drive "Sim-to-real cases" (D1, mod 17 Nov), "Reward terms and overlaps" (D2, mod 20 Nov, team reward audit added), "Frame, guesses, terrain and ranges" (D3, mod 18 Nov; new empty "Tab 2: Stage 3"); Claude Doc D3 rev 56 = same. No comments; every "Team findings" column in D1 and D3 is empty.
Team code read: Ajhithesh Aux-PPO train/constants.py (= dark-horse copy) and hybrid_gait sim/copykit/gate_course.py; Rudraneel thou_shall_move_laterally auto8 env.yaml; Emin emin_job- r6-s-f11 config.yaml (slope 25, payload off); Sai stage2-policy and 1106 bundle (no wider ranges); Deepak deepak_HIM-PPO (no range configs; uses xfarm S6 per D2); Parth/couder envsuite (already in).
Wider or missing vs the list pages:
- Side slope: tests 5 deg, team training grid_tilted up to 8 deg (D3) -> +-8.
- Grass bumps: gate course 1.0-2.0 cm on 0.25 m lattice (field pages had 1.5) -> up to 2 cm.
- Missing terrain rows (D3): softness 0.002-0.05 s (Aux-PPO solref 0.01-0.04); smooth noise (Perlin) up to 6 cm; waves up to 8 cm, 4 waves; random stairs 2-10 cm; curbs 2-10 cm; single obstacles 0.5-1 m wide; gaps (no range yet); grip patches (Aux-PPO patch depth 0-0.5 on 2 m cells; gate 26 m patches mu 0.35-1.1); left-right difference (no range); transitions; stair treads 0.2-1.0 m.
- Missing world rows (D3): air drag 0-0.25 (about 6 N at 8 m/s); start states standing / moving / tilted / kicked.
- Payload COM height: gate course z 7-21 cm -> -3 to +21 cm.
- Battery internal resistance 0.02-0.05 ohm (Aux-PPO) - new parameter.
- Per-step contract noise not listed on page 3: gyro +-0.2, gravity +-0.05, q +-0.01, qdot +-0.5 (D1 S1/S6, D3 frame table, Aux-PPO).
- Draw differences: Aux-PPO command delay discrete 0/20/40/60 ms with p 0.35/0.35/0.20/0.10 (ours uniform 0-60); Aux sprint command 35 %, flat 25 %, resample 5 s.
- D2 audit (commands): BT samples turn commands only at vx 0-2; audit fix: turn commands at vx 0-6 (ours: wz +-2 at any speed inside v_max - consistent).
Docs out of date vs decided widest ranges: D1 T3 0-20 ms (decided 0-40), T4 0-5 % (10), T5 +-10 % (30), S3/S5/S7 starts narrower; D1/D3 payload 0-12 kg (20), pushes 250 N x 0.2 s (2.2 m/s), friction 0.2-1.2 (0.04-1.6), steps 5-12 (16).

## APPLIED (user "Add all to the pages", 22 Nov)
List is now four pages: (1/4) ground, (2/4) terrain shapes, (3/4) robot/motors/pushes, (4/4) timing/sensing/commands/start.
- (1/4) ground: mu 0.04-1.6 log-U; grip patches (mu varies 0-50 %, patch 2-26 m); c_r 0-0.34 (soft-ground sources); softness 0.002-0.05 s log-U; air drag 0-0.25; turf bumps 0-2 cm on 0.25 m grid; soft-ground family (mu 0.30-0.80, sinkage 0-3.6 cm, stickiness 0-7 N, Bekker draw).
- (2/4) shapes: slope +-25 (linked); side slope +-8; bumps 0-10 cm (spacing 0.3-6 m); smooth noise 0-6 cm; waves 0-8 cm, up to 4; steps 0-16 cm, treads 0.2-1.0 m; random stairs 2-10 cm; curbs 2-10 cm; obstacles 0-15 cm, 0.5-1 m wide; drop 0-30 cm; gaps and left-right difference listed without ranges; 1-3 ground changes/transitions.
- (3/4) added battery internal resistance 0.02-0.05 ohm (log-U); payload COM up to +21 cm.
- (4/4) added per-step noise gyro 0.2, gravity 0.05, q 0.01, qdot 0.5 (uniform each step); start states standing / moving / tilted (+-0.52 rad) / kicked (dv <= 2.2); note on Aux-PPO discrete delay draw vs our uniform.

- 22 Nov (user comment "drop test too?"): drop widened 0-30 cm -> 0-2.0 m per widest rule (suite stress_drop unscored points 0/0.05/0.10/0.20/2.0 m at 2 m/s; team training 0.05-0.10; organisers starter opt-in cliff DROP_HEIGHT 2.0 in _scene_builder.py:285, excluded from "all"). Draw log-uniform from 1 cm. Landing 0.3 m: 2.4 m/s, 67 J; 2.0 m: 6.3 m/s, 449 J; survivability unknown, feasibility check decides.

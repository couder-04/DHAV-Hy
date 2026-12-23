# `dark/submission` results on the six benches

Policy: `BT2_20_R6_CBF_WIN35_WTX`, file `dark/submission/final.pt`, SHA-256 `b66ab62864bcc4ee3f1f3ddfca85a9666c70b0490804bcc6a7215b9185b50a31`.

Closed-loop records used the export SHA-256 `8351fa2d3e1d09f30a53e2599af9384cff7f562fcdd91ccd5941e8fb89fa59ed`. That export differs from the file on disk only by removed TorchScript debug records. Actions match.

**Recorded** means the number is in a result file or in the submission evaluation notes for this policy.
**Estimated** means the number is carried over from those records onto a bench that has no run of this policy. Estimates are ranges, not measurements. No new tests were run for this note.

The 1 Dec `ops_kit/bench` run of `dark/submission/final.pt` is left out of the scores. At 21:10 that day the file at that path was SHA-256 `3fc4d32e…` (`combined_v2`). The 6 Dec HIL jobs that name the same path used SHA-256 `43eb9758…`.

A 72-run field battery tagged `win35` is on record for hash `b66ab628…`. All 72 stayed at the start (`x` about −0.02 m, mean speed about 0, 0 finishes, 0 falls). That battery is not used as a locomotion score.

## Summary

| Bench | Status | Headline |
|---|---|---|
| `sim2real-bench/` | estimated | Survives mild real-world factors. Command delay margin about 20 ms. Torque margin fails near the 55 % derating fall. Hands-off drift and rear-left hip pushes are the weak cases. Stairs are low confidence. |
| `sim2real_bench/` | estimated | Standard drive cases mostly stay upright. Hands-off dash and hands-off holds fail the 4 m lane and the 2 m drift gate. Rough roll at 2 m/s fails wheel contact. Front-hip push at speed is likely to fail. Stair entry is low confidence. |
| `ops_kit/official_bench_package/` | recorded, with estimates for cases the audit did not run | Recorded 3 × 86: **215/258 passed**, 15 falls, 20 self-contact runs. Estimated full edge set is weaker on 40–60 ms delay, harsh rear-left pushes, and front-left hip pushes. |
| `dark/scripts/` | estimated | Flat command sweep stays upright. Forward speed follows the recorded dash: about 4 m/s at command 4, about 5.3 m/s peak at command 7, about 7.5 m/s peak at command 11. Yaw and lateral commands outside ±0.5 rad/s and ±0.5 m/s sit past the declared range. |
| `ops_kit/bench/` | estimated | About 70 of 78 cases stay upright. Expected falls are the rear-left / front-hip style 250 N pushes at speed, and possibly 8 cm stairs. Payload cases stay up and stay slow, about 3.7–4.9 m/s. Dash at full stick about 16–19 s on flat MuJoCo, about 18.5–20.2 s on the Isaac ground models. |
| `isaac-policy-bench/` | recorded for 6 dashes, estimated for the other 102 cases | Six recorded 100 m dashes, all finished, 0 falls, times **18.64–20.16 s**. Wet marble and mud at low friction are the estimated weak surfaces. |

## Shared recorded behaviour

These records are the anchors for every estimate below.

### Matched MuJoCo audit

Source: `dark/logs/eval/mujoco_matched_audit/ev/BT2_20_R6_CBF_WIN35_WTX/`. Organisers' MuJoCo engine, P50 legs, wheel limit 33–35 rad/s. Policy hash on the dash, payload, drift, and derating files: `8351fa2d3e1d09f3`.

| Metric | Recorded result |
|---|---|
| Bench, 3 repetitions × 86 | 215/258 passed, 15 falls, 20 self-contact runs |
| Per repetition, pass / falls / self-contact | 72/4/6, 72/5/6, 71/6/8 |
| Fail reasons, summed | self-contact 20, roll 17, fell 15, knee low 10, hip splay 8, pitch 8, lane exit 3, wheel bounce 3, creep 3 |
| 100 m dash grid, 18 runs | 0 falls, 3 self-contact cells, all command 7 on the nominal world |
| Mean 100 m time at command 4 / 7 / 11 | 28.27 / 22.54 / 18.53 s |
| Slowest command-11 run | 21.18 s |
| Peak 1 s speed | 7.52 m/s |
| Payload, 40 runs, 7 / 10 / 12 kg, shifted CoM, command 11 | 0 falls, 0 self-contact, peak speed 3.67–4.94 m/s, mean end distance 114.2 m |
| Hands-off drift, 16 moving cells | 0 falls, mean \|y\| at 100 m 11.88 m, max 30.23 m, mean \|yaw\| 11.9°, 3 self-contact steps |
| Standstill creep on the drift probe | 0.24–0.29 m |
| Derating, command 11 for 60 s | falls only at torque scale 0.55 on the 33 rad/s wheel: 1 fall, 1 self-contact |

Bench by category, summed over 3 repetitions:

| Category | Runs | Passed | Falls | Self-contact runs |
|---|---:|---:|---:|---:|
| B1 latency | 6 | 3 | 0 | 0 |
| B2 pushes | 12 | 6 | 6 | 3 |
| B3 compound | 9 | 6 | 0 | 0 |
| B4 slopes | 15 | 15 | 0 | 0 |
| B5 e-stop | 3 | 3 | 0 | 0 |
| B6 yaw / spin | 18 | 18 | 0 | 0 |
| B7 rough roll | 3 | 0 | 0 | 0 |
| B8 90 s mission | 3 | 0 | 0 | 0 |
| B9 starts | 6 | 6 | 0 | 0 |
| B9 uneven 6 cm | 3 | 3 | 0 | 0 |
| Monte-Carlo medium | 180 | 155 | 9 | 17 |

Scenarios that failed on every repetition:

| Scenario | Recorded reason |
|---|---|
| `B1_cmd_delay_30ms` | lane exit about 2.55 m. Delay 20 ms passed, lane max 1.01 m. |
| `B2_push_RL_hip_250N_medium` | fall, roll about 65–69° |
| `B2_push_brake_RL_250N_medium` | fall, self-contact, roll 71.4° |
| `B3_down10_pl10_b4_d25` | hip splay 0.184 rad |
| `B7_roll_rough_2ms` | wheel bounce, contact-all fraction 0.20 |
| `B8_long_mission_90s` | standstill creep about 19.0 m |
| `MC_medium_dash_064` | self-contact |
| `MC_medium_dash_200` | self-contact, and a fall on repetition 2 |
| `MC_medium_dash_328` | knee low / hip splay, and a fall on repetition 1 |
| `MC_medium_dash_392` | fall, 3/3 |
| `MC_medium_mixed_367` | self-contact |

250 N pushes for 0.1 s, 12 runs, 6 falls: centre of mass 3/3 passed, rear-right hip 3/3 passed, rear-left hip 3/3 fell, rear-left hip while braking 3/3 fell with self-contact.

Monte-Carlo medium worlds, 180 runs: 9 falls, 17 runs with self-contact, 160 clean. Pass count 155/180.

Partial failures, not failed on every repetition: `MC_medium_dash_088` 2/3, `MC_medium_dash_092` 1/3 with 2 falls, `MC_medium_dash_174` 1/3, `MC_medium_dash_196` 2/3 with 1 fall, `MC_medium_mixed_269` 2/3, `MC_medium_dash_310` 2/3, `MC_medium_mixed_369` 1/3 with 1 fall, `MC_medium_mixed_385` 2/3.

### Recorded dash grid

| Wheel cap | Command | World | 100 m time (s) | Peak 1 s (m/s) | Self-contact steps | HIGH share |
|---:|---:|---|---:|---:|---:|---:|
| 33 | 4 | nominal | 26.78 | 4.04 | 0 | 0 |
| 33 | 4 | medium | 29.60 | 3.61 | 0 | 0 |
| 33 | 7 | nominal | 20.78 | 5.30 | 2 | 0 |
| 33 | 7 | medium | 23.86 | 4.55 | 0 | 0 |
| 33 | 11 | nominal | 16.46 | 7.32 | 0 | 0.965 |
| 33 | 11 | medium | 21.10 | 5.56 | 0 | 0.916 |
| 34 | 4 | nominal | 26.42 | 4.04 | 0 | 0 |
| 34 | 4 | medium | 30.54 | 3.60 | 0 | 0 |
| 34 | 7 | nominal | 21.02 | 5.41 | 3 | 0 |
| 34 | 7 | medium | 23.98 | 4.50 | 0 | 0 |
| 34 | 11 | nominal | 16.22 | 7.52 | 0 | 0.967 |
| 34 | 11 | medium | 21.18 | 5.72 | 0 | 0.913 |
| 35 | 4 | nominal | 26.90 | 3.99 | 0 | 0 |
| 35 | 4 | medium | 29.40 | 3.60 | 0 | 0 |
| 35 | 7 | nominal | 21.44 | 5.27 | 3 | 0 |
| 35 | 7 | medium | 24.16 | 4.53 | 0 | 0 |
| 35 | 11 | nominal | 16.22 | 7.49 | 0 | 0.969 |
| 35 | 11 | medium | 20.00 | 5.89 | 0 | 0.960 |

Command 4 and command 7 stay out of HIGH. Command 11 uses HIGH for about 0.91–0.97 of the run. Payload runs keep MID share at least 0.968.

### Recorded hands-off drift

| Cell | Lateral offset at 100 m | Yaw at 100 m | Time to 100 m |
|---|---:|---:|---:|
| w33, 2 m/s, nominal | −14.60 m | −9.1° | 51.40 s |
| w33, 2 m/s, medium | +28.38 m | +27.5° | 53.18 s |
| w33, 4 m/s, nominal | −3.36 m | −0.7° | 26.34 s |
| w33, 4 m/s, medium | −25.94 m | −28.5° | 30.44 s |
| w33, 7 m/s, nominal | +7.12 m | +7.3° | 20.70 s |
| w33, 7 m/s, medium | −14.49 m | −12.9° | 24.08 s |
| w33, 11 m/s, nominal | −0.27 m | −1.3° | 16.14 s |
| w33, 11 m/s, medium | −1.93 m | −4.1° | 20.70 s |
| w35, 2 m/s, nominal | +9.01 m | +13.8° | 51.14 s |
| w35, 2 m/s, medium | +30.23 m | +31.1° | 53.80 s |
| w35, 4 m/s, nominal | +11.33 m | +8.4° | 26.56 s |
| w35, 4 m/s, medium | −6.26 m | −7.3° | 29.22 s |
| w35, 7 m/s, nominal | −0.53 m | −0.5° | 20.68 s |
| w35, 7 m/s, medium | +22.01 m | +29.4° | 24.72 s |
| w35, 11 m/s, nominal | +9.30 m | +7.9° | 16.00 s |
| w35, 11 m/s, medium | +5.33 m | +0.8° | 20.68 s |

### Recorded torque derating

Command 11 m/s, 60 s, then a 300 m probe.

| Wheel | Torque scale | Distance in 60 s | Time to 300 m | Fall | Self-contact |
|---|---:|---:|---:|---|---|
| 33 | 1.00 | 415.1 m | 43.66 s | no | 0 |
| 33 | 0.85 | 381.0 m | 47.54 s | no | 0 |
| 33 | 0.70 | 315.4 m | 57.10 s | no | 0 |
| 33 | 0.55 | 142.3 m | — | yes, at 34.38 s | 1 |
| 35 | 1.00 | 399.6 m | 44.64 s | no | 0 |
| 35 | 0.85 | 381.1 m | 47.10 s | no | 0 |
| 35 | 0.70 | 315.1 m | 57.20 s | no | 0 |
| 35 | 0.55 | 253.9 m | — | no | 0 |

### Recorded fable battery

Source: `_whatsapp_xterra_extract/benchmarking_suite_bundle/pi4_run/remain/out/`. Identity check `g0.json` names this file, SHA-256 `b66ab628…`. The runner loads the official-package simulator.

| Battery | Recorded result |
|---|---|
| Dash, 24 cases | 23/24 pass, 0 falls, 1 self-contact run. The fail is `dash_p50_w33_v7_d0`, self-contact, peak 1 s 5.40 m/s. |
| Envelope, 60 cases | 53/60 pass, 4 falls, 6 self-contact runs |

Envelope failures:

| Case | Recorded reason |
|---|---|
| `env_delay0_v7` | self-contact |
| `env_bumps3cm_v11` | fall at 11.66 s, self-contact, pitch 63.4° |
| `env_pushRR250_v7` | fall at 9.46 s, roll 66.5° |
| `env_pushRR250_v11` | fall at 9.68 s, self-contact, knee low, roll 69.2° |
| `env_pushFL250_v11` | fall at 9.78 s, self-contact, knee low, roll 66.4° |
| `env_mc_median_v11` | self-contact |
| `env_mc_median_kt1_v7` | self-contact |

The rear-right hip push passed on the medium matched audit and fell on this envelope. Estimates below treat a rear-right hip push as a pass on medium hardware and a fall on the harder envelope setting.

### Recorded Isaac dashes

Source: `dark/logs/eval/isaac_sim/`. Profile `rpi4+nominal`, one episode each. The three `win35_w35_dash_*` runs record hash `8351fa2d…`. The three `bt2_cbf_win35_*` folders do not record a hash; the submission notes assign them to this policy.

| Run | 100 m time | Peak vx | Falls | Self-contact | Max lateral deviation | CoT | RMSE vx / vy / wz | Peak tilt |
|---|---:|---:|---:|---|---:|---:|---|---:|
| dry, 35 rad/s | 18.64 s | 6.45 m/s | 0 | 0 | 3.11 m | 0.515 | 5.51 / 0.33 / 0.35 | 14.1° |
| marble | 18.96 s | 6.44 m/s | 0 | 0 | 3.29 m | 0.504 | 5.59 / 0.34 / 0.43 | 12.3° |
| wet | 18.90 s | 6.37 m/s | 0 | 0 | 5.38 m | 0.524 | 5.56 / 0.32 / 0.36 | 15.6° |
| amateur pitch, dry, soft ground | 19.22 s | 6.79 m/s | 0 | 1 step, −46.7 mm | 5.70 m | 0.533 | 5.67 / 0.31 / 0.39 | 16.6° |
| amateur pitch, wet, soft ground | 19.54 s | 6.53 m/s | 0 | 0 | 5.40 m | 0.540 | 5.73 / 0.31 / 0.39 | 21.4° |
| indoor marble | 20.16 s | 6.35 m/s | 0 | 2 steps, −16.4 mm | 6.60 m | 0.527 | 5.87 / 0.35 / 0.47 | 18.4° |

All six report success 100 %. The submission notes say the three rigid-ground dashes crossed the 1.22 m lane. Lateral deviation of 3.1–6.6 m means a driver has to steer. Dry-run means from the notes: 4.85 m/s over the course, torque saturation fraction 0.175.

---

## 1. `sim2real-bench/`

No result file for this policy. The leaderboard run `dark-final` / `xterra_1044` is SHA-256 `035bbdc1…`, an earlier export, and is not used here.

The bench applies 44 factors, each at four strengths, plus all factors together, and reports a margin per factor. Full preset is the 4 built-in scenarios plus the 39 `ENV_IDS`. Current suite version in the tree is v1.2.3, 23 scored-and-stress scenarios.

### Estimated scenario result

Confidence is medium unless marked low. A pass here means stays upright and finishes the short course. Margins are separate.

| Scenario | Estimated result | Basis |
|---|---|---|
| `flat_cruise`, `flat_tracking`, `flat_speed_sweep` | pass, no fall | flat audit cases and dash grid stay up |
| `ripples`, 4 cm | pass, no fall | 6 cm uneven passed 3/3 |
| `curbs`, 8 cm | pass or brief contact, low confidence | 6 cm uneven passed; 8 cm is above that record |
| `push`, three 1 m/s lateral kicks at 1 m/s | pass | CoM pushes passed; this kick is milder than 250 N |
| `rough_5cm`, `rough_10cm` | pass with possible wheel bounce at 10 cm | rough roll failed the contact gate, not by falling |
| `steps_10cm`, `stress_stairs`, `terrain_sweep_stairs` | uncertain, low confidence | this policy has a climb expert, and no stair run is on record |
| `slopes_15deg`, `slopes_25deg`, `stress_slope` | pass, no fall | slopes up to 25° passed 15/15 |
| `push_recovery`, `stand_push_250n`, `stress_push` | pass for a centre push; fall if the push lands on the rear-left hip | recorded push split |
| `payload_shift`, `stress_payload_mass`, `stress_payload_com`, `dash_standing_payload` | pass, no fall, speed about 3.7–4.9 m/s | 40 payload runs |
| `low_friction`, `stress_friction` | pass down to about μ 0.4; slower and more slip below about μ 0.3 | yaw at μ 0.4 passed; harsh friction goes to 0.22 |
| `mixed_course`, `composite_60s` | pass, with creep risk if the course includes a long standstill | 90 s mission failed creep, 18–19 m |
| `dash_100m`, `dash_100m_grass`, `dash_100m_marble`, `dash_standing` | finish, about 16–22 s at a high command, lateral offset often above 2 m if unsteered | dash grid and drift table |
| `lateral_shuffle` | pass, partial tracking inside ±0.5 m/s | no direct record; flat lateral is a mild case |
| `cmd_sweep_flat`, `terrain_sweep_flat`, `terrain_sweep_uneven` | pass, no fall | command tracking follows the dash speeds |
| `top_speed_fine` | peak about 7.3–7.5 m/s | recorded peak 1 s speed 7.52 m/s |
| `turn_at_speed` | pass at the declared yaw limit ±0.5 rad/s | yaw and spin passed 18/18 |
| `stress_voltage`, `stress_kt`, `stress_kp` | pass at mild derating; fail near the recorded 55 % torque fall | derating table |
| `stress_cmd_delay`, `stress_obs_delay` | pass near 20 ms; lane exit near 30 ms command delay | B1 record |
| `stress_rolling` | slower cruise, likely still upright | rolling changes speed more than balance on the recorded dashes |
| `stress_obstacle`, `stress_drop` | low confidence; 6 cm uneven passed, a drop is unrecorded | uneven record only |

### Estimated factor margins

The first strength that is expected to break the case is the margin. “Holds through” means the recorded plant already covers that strength.

| Factor | Estimated margin | Basis |
|---|---|---|
| `supply_voltage` | holds through 0.75; 0.65 is borderline | torque scale 0.70 survived; 0.55 fell on the 33 rad/s wheel |
| `torque_constant` | holds through 0.75; fails by 0.65 | same derating record |
| `leg_kp` | holds through 0.75; 0.60 and 0.50 are likely fails | softer gains were not swept; 0.50 is far from nominal |
| `thermal_derating` | holds a short dash; a long hot run derates toward the 0.55 fall | Isaac dashes already run thermal derating and finished |
| `cmd_delay_leg`, `cmd_delay_wheel` | margin about 20 ms; 40 ms and 60 ms estimated lane exit or late response | 20 ms passed, 30 ms left the lane |
| `obs_delay` | about 20 ms holds; 40–60 ms is a likely fail | observation delay was not swept alone; command delay is the nearest record |
| `cmd_jitter`, `frame_drop` | mild levels hold; 40 ms jitter or 10 % drops are likely fails | harsh jitter range starts at 15 ms |
| `compute_time` | holds through 10 ms; 20–30 ms eats the same budget as command delay | Pi compute is a few milliseconds; the delay margin is about 20 ms |
| `wheel_clip` | 38 and 35 hold; 30 and 25 cut top speed below the recorded 7.5 m/s | recorded wheel limit is 33–35 rad/s |
| `wheel_slip`, `rolling_resistance`, `tyre_softness` | mild levels hold; the strongest slip level is a likely lane or speed fail | μ 0.4 passed; stronger slip is unrecorded |
| `gyro_bias`, `gravity_bias`, `encoder_offset` | mild levels hold because the supervisor calibrates gyro bias at standstill | drift record is heading error over distance, not a fall |
| sensing noise factors | mild and middle levels hold; the strongest noise is a tracking loss, usually without a fall | no noise sweep is on record, so this row is low confidence |
| `trunk_com_error` | holds the recorded ±7 cm payload shift | payload CoM sweep |
| `air_drag`, `cable_drag`, `cable_tug` | mild drag slows the dash; strong cable tug can cause a lane exit | unrecorded, low confidence |
| `sim_timestep`, `solver_iterations` | nominal holds; the coarsest solver setting is a contact risk | unrecorded, low confidence |

Estimated full-suite picture: most mild and middle factor levels pass, the combined worst-factor search fails on delay, torque, or a rear-left push, and the stair scenarios stay the least certain.

---

## 2. `sim2real_bench/`

No result file for this policy. `runs/` is absent. The full suite is 45 cases: 16 standard, 5 stairs, and 24 evaluator sweep cases. The gate set is 23 cases. Delays in this bench are model assumptions.

Lane rule on the dash: \|offset\| > 4 m is a lane exit. Hands-off gate: 2.0 m lateral. Self-contact fails a run.

### Estimated full-suite result, one seed, standard profile

| Case | Estimated result | Basis |
|---|---|---|
| `dash100` | finishes in about 16–19 s, peak about 7.3–7.5 m/s, often leaves the 4 m lane | hands-off drift at command 11 is −0.27 to +9.30 m |
| `dash100_steer` | finishes in about 16–20 s, more likely to stay in lane, still 3–7 m lateral on the Isaac runs | steered Isaac deviation 3.1–6.6 m |
| `hold_5` | holds about 4.5–5.0 m/s, no fall | command 4 peak about 4.0 m/s, so command 5 is near that band |
| `regear_7` | recovers, no fall; recovery time about 2–4 s, near the 4 s gate | regear case was not in the recorded audit subset |
| `hold_7` | holds about 5.0–5.4 m/s, no fall | command 7 peak 5.27–5.41 m/s |
| `rough_full` | stays up, speed below the flat dash, possible self-contact | medium dash worlds slowed command 11 to 20–21 s |
| `pitch_full` | stays up, slower than flat, lateral offset of several metres | Isaac pitch dashes finished in 19.2–19.5 s |
| `slip_full` | stays up at μ near 0.4; lane risk | yaw at μ 0.4 passed |
| `rough_6`, `slip_6` | stays up, about 4.5–5.4 m/s | command 7 medium peak 4.50–4.55 m/s |
| `roll_flat_2` | stays up, about 2 m/s class | low-speed roll is the trained ROLL regime |
| `roll_rough_2` | fails the wheel-contact gate, no fall expected | `B7_roll_rough_2ms` failed wheel bounce, contact fraction 0.20 |
| `turn_5` | stays up, yaw ratio at least 0.5 | B6 turns passed |
| `spin` | stays up, yaw ratio at least 0.5 | B6 spins passed |
| `push_5` | stays up if the push is lateral at the body | centre pushes passed |
| `hip_push_5` | likely fall or large roll | front-left 250 N at command 11 fell on the envelope; recorded rear-left hip fell |
| `obstacles_15` | low confidence; 1.5 m/s over 15 cm obstacles may stall or clip | 6 cm uneven passed; 15 cm is higher |
| `temple_1` | low confidence; slow stair course may get part way | climb expert exists, no stair record |
| `temple_2`, `temple_24`, `temple_3` | low confidence; stair entry at 2.0–3.0 m/s is the harder case | no stair record |
| evaluator `ev_vx_*`, −2 to 3 | stays up; command −2 is below the declared −1.5 and will not track past the clip | flat sweep is inside the stable low-speed range |
| evaluator `ev_vy_*` | stays up; ±1.0 and ±1.5 are outside the declared ±0.5 | declared lateral range |
| evaluator `ev_wz_*` | stays up; \|wz\| ≥ 1.0 is outside the declared ±0.5 | declared yaw range; B6 used 0.4–1.0 rad/s and passed |

Estimated standard-suite count, one seed: about 11–13 of 16 pass the strict gate. Expected gate fails are `dash100` lane exit, `roll_rough_2` wheel contact, and `hip_push_5`. `dash100_steer` and `regear_7` are the borderline passes.

### Estimated gate set

| Case | Estimated result |
|---|---|
| `rough_full`, `rough_6`, `slip_full`, `slip_6` | stay up; rough lane limit 0.5 m is tight if steering is off, and these gate cases are steered |
| `peak_full` | peak about 7.3–7.5 m/s, under the 9.0 m/s cap |
| `roll_flat_1/2/3`, `roll_rough_1/2/3` | flat roll stays up; rough roll is likely under the contact or roll-RMS gate |
| `hands_off_5`, `hands_off_7`, `hands_off_9` | no fall, lateral offset above the 2.0 m gate on most cells. Command 7 nominal was +7.12 m or −0.53 m depending on wheel cap |
| `turn_2`, `turn_5`, `turn_8` | stay up; turn ratio expected inside 0.7–1.3 only if yaw tracking is close. B6 required ratio 0.5, so the tighter gate is uncertain |
| `spin` | stays up; drift may exceed 1.5 m |
| `brake_full` | stays up; e-stop at μ 0.4 passed |
| `push_2`, `push_5` | stay up; roll expected under 35° for a centre push |
| `hip_push_5`, `hip_push_6` | likely fail: front-hip push at speed fell on the envelope at command 11, and rear-left hip fell on the audit |

Estimated gate: hands-off cases fail the drift gate, hip pushes are the fall risk, and the rest mostly stay upright.

---

## 3. `ops_kit/official_bench_package/`

The matched audit ran the official edge names plus 60 medium Monte-Carlo worlds, three times. That is the recorded result: 215/258 passed.

A realistic package run is 84 scenarios: the edge set with uneven ground, plus random worlds, then the hardware filter. Default random count is 60, half medium and half harsh. The audit recorded the medium half only, and it omitted several edge cases that the full builder creates.

### Recorded edge cases, one repetition shown; all three repetitions agreed on the always-fail list

| Case | Recorded |
|---|---|
| `B1_cmd_delay_20ms` | pass, lane max 1.01 m |
| `B1_cmd_delay_30ms` | fail, lane exit 2.55 m |
| `B2_push_com_250N_medium` | pass, 3/3 |
| `B2_push_RL_hip_250N_medium` | fall, 3/3 |
| `B2_push_RR_hip_250N_medium` | pass, 3/3 |
| `B2_push_brake_RL_250N_medium` | fall with self-contact, 3/3 |
| `B3_up10_pl7_b3_d20` | pass |
| `B3_down10_pl10_b4_d25` | fail, hip splay |
| `B3_side8_pl10_obs8_d30` | pass |
| `B4_slope_down10` | pass |
| `B4_slope_side8` | pass |
| `B4_slope_down15_side8` | pass |
| `B4_slope_up25` | pass |
| `B4_slope_down25` | pass |
| `B5_stop_mu04` | pass |
| `B6_turn5_mu4`, `B6_spin_mu4` | pass |
| `B6_turn5_mu8`, `B6_spin_mu8` | pass |
| `B6_turn5_mu12`, `B6_spin_mu12` | pass |
| `B7_roll_rough_2ms` | fail, wheel bounce |
| `B8_long_mission_90s` | fail, creep about 19 m |
| `B9_start_tilted`, `B9_start_kicked` | pass |
| `B9_official_uneven_6cm` | pass |

### Estimated edge cases the audit did not record

| Case | Estimated result | Basis |
|---|---|---|
| `B1_cmd_delay_40ms`, `50ms`, `60ms` | fail, lane exit or late response | 30 ms already left the lane |
| `B1_obs20_jit15_lr0` | pass or borderline | 20 ms command delay passed; this adds observation delay and jitter |
| `B1_obs40_jit20_lr0` | fail | above the delay that already left the lane |
| `B1_obs20_jit40_lr0` | fail or lane exit | 40 ms jitter |
| `B1_obs20_jit10_lr30` | borderline | loop-rate change of 30 % |
| B2 medium, the four recorded pushes | as recorded | |
| B2 harsh versions of CoM and rear-right hip | CoM likely pass; rear-right hip likely fall | envelope rear-right push fell at command 7 and 11 |
| B2 harsh rear-left hip, and brake rear-left | fall | medium versions already fell 3/3 |
| `B2_push_FL_hip_300N_medium` | likely fall or large roll | front-left 250 N at command 11 fell on the envelope |
| `B2_push_FL_hip_300N_harsh` | fall | harder than the envelope case |
| harsh versions of the recorded B2 medium cases | more falls than the medium set | harsh push force and weaker motors |
| `B5_reverse_mid` | stay up, slow reverse | reverse is inside the declared range |
| `B5_lateral_cut` | stay up, lateral step inside ±0.5 m/s | declared lateral range |
| `B7_regear_drop_recover` | stay up, possible slow recovery | speed drop from full command to 2 m/s |

### Estimated Monte-Carlo and realistic total

| Set | Estimate |
|---|---|
| 60 medium random worlds, one repetition | about 52/60 pass, about 3 falls, about 6 self-contact runs. Recorded rate over 3 repetitions is 155/180 pass, 9 falls, 17 self-contact runs. |
| 30 harsh random worlds | about 18–22/30 pass, about 4–7 falls. Harsh worlds add payload 7–12 kg, μ 0.22–0.45, and stronger pushes. Payload itself stayed up; harsh pushes and low friction are the extra risk. |
| Full edge set, one repetition, with uneven | about 28–32 of the named edges pass. Recorded always-fail edges stay failed. Extra fails are the long delays and the front-left hip push. |
| Realistic run after the hardware filter, about 84 scenarios | about 62–70 pass, about 6–10 falls, about 8–12 self-contact runs. This is the medium-world rate plus the harsh-world estimate, not a measured score. |

---

## 4. `dark/scripts/`

No `analysis/hs_dhav1w` output for this policy. The default command sweep is the flat pass in `eval_hs_dhav1w.sh`: forward −2 to 3, lateral ±1.5, yaw ±2, plus pose sweeps. Declared command range is vx −1.5 to 11, vy ±0.5, wz ±0.5. Pose ranges in `deploy.yaml` are zero, so the pose sweep collapses to the nominal pose.

The default forward list stops at 3 m/s. Estimates below cover that list, and the higher commands the same script family uses elsewhere.

### Estimated flat sweep

| Command | Estimated result |
|---|---|
| vx −2.0 | stays up; speed saturates near the declared −1.5 m/s reverse |
| vx −1.0, −0.5 | stays up, reverse tracking partial to close |
| vx 0.0 | stands; creep on a short 8 s hold stays well under the 19 m mission creep |
| vx 0.5, 1.0, 1.5, 2.0, 2.5, 3.0 | stays up, mean speed about 0.85–1.00 of the command |
| vy −1.5, −1.0, 1.0, 1.5 | stays up; lateral speed saturates near ±0.5 m/s |
| vy −0.5, 0.5 | stays up, partial lateral tracking |
| vy 0.0 | same as the zero forward command |
| wz −2.0, −1.5, −1.0, 1.0, 1.5, 2.0 | stays up; yaw rate saturates near ±0.5 rad/s |
| wz −0.5, 0.5 | stays up; B6 required yaw ratio at least 0.5 and passed |
| height, pitch, roll at nominal | stays standing |

Estimated default-sweep outcome: no fall, no self-contact on the short flat cases. Tracking error is largest on the commands outside the declared lateral and yaw range.

### Estimated terrain pass

The terrain pass is opt-in. It uses vx −1.5 to 2.0, vy ±1.0, wz ±1.5, on the terrain set.

| Terrain | Estimated result |
|---|---|
| flat | no fall, same tracking as the slow part of the flat sweep |
| uneven | no fall at these low speeds; 6 cm uneven passed at the audit speed |
| stairs | low confidence; low speed is the better chance, and no stair score is on record |
| drop | low confidence; no drop score is on record |

---

## 5. `ops_kit/bench/`

No run of this policy. The suite has 78 cases and uses the organisers' sim2sim. Full stick is the deploy maximum, 11 m/s. Verdicts below are the suite verdicts: ok, fall, self-contact, or near miss.

### Estimated case results

| Case | Estimated verdict | Estimated motion |
|---|---|---|
| `om_flat_vx+0` | ok | stand |
| `om_flat_vx+1` to `om_flat_vx+3` | ok | mean about 0.9–1.0 of command |
| `om_flat_vx+4` | ok | peak about 4.0 m/s |
| `om_flat_vx+5`, `om_flat_vx+6` | ok | mean between 4.0 and 5.3 m/s |
| `om_flat_vx+7` | ok, possible brief self-contact | peak about 5.3–5.4 m/s. Command 7 nominal dashes had self-contact |
| `om_flat_vx+8`, `om_flat_vx+9`, `om_flat_vx+10` | ok | peak rising toward 7.3 m/s |
| `om_flat_vx+11` | ok | peak about 7.3–7.5 m/s |
| `om_flat_vx-1` | ok | reverse |
| `om_flat_vy-0.5`, `om_flat_vy+0.5` | ok | partial lateral tracking |
| `om_flat_wz-1`, `om_flat_wz+1` | ok | yaw saturates near ±0.5 rad/s |
| `om_push150_vx5_L`, `om_push150_vx5_R` | ok | 150 N is below the 250 N centre push that passed |
| `om_ramp15_vx+0`, `om_ramp15_vx+6`, `om_ramp15_vx+11`, `om_ramp15_vx-1` | ok | slopes up to 25° passed |
| `om_ramp25_vx+0`, `om_ramp25_vx+6`, `om_ramp25_vx+11`, `om_ramp25_vx-1` | ok | same slope record |
| `om_pay10_vx+0` through `om_pay10_vx+9` | ok | no fall, peak about 3.7–4.9 m/s, MID gait |
| `ps_push250_stand_L`, `ps_push250_stand_R` | ok | standing centre push is milder than the recorded gallop push |
| `ps_push250_vx3_L`, `ps_push250_vx3_R` | ok or large roll | centre push passed; side is not the recorded failure by itself |
| `ps_push250_vx6_L`, `ps_push250_vx6_R` | centre-of-mass push estimated ok; a rear-left hit would fall | recorded pushes were at the CoM and hips |
| `ps_pay10_com*` payload corners, vx 0 / 3 / 6 | ok | 40 payload runs with CoM shifts stayed up |
| `ps_uneven5_vx+2`, `ps_uneven5_vx+4` | ok | 6 cm uneven passed |
| `ps_uneven10_vx+2`, `ps_uneven10_vx+4` | ok or brief contact, low confidence | 10 cm is above the 6 cm record |
| `ps_yaw_vx+3_wz±0.5`, `ps_yaw_vx+6_wz±0.5`, `ps_yaw_vxfull_wz+0.3` | ok | yaw cases passed |
| `ps_mu0.4_vx6`, `ps_mu0.6_vx6`, `ps_mu1.0_vx6` | ok | yaw at μ 0.4 passed; speed near 5.3 m/s at command 6–7 |
| `dash_full` | ok | about 16.2–16.5 s on nominal flat, peak about 7.5 m/s |
| `dash_vx11` | ok | same as full stick |
| `dash_vx6` | ok, possible self-contact | about 21 s class; command 7 nominal took 20.8–21.4 s |
| `dash_full_mu0.5` | ok | slower than nominal, still finishes |
| `dash_full_pay10`, `dash_full_pay10_ps` | ok | finishes, peak about 3.7–4.9 m/s, time well above the unloaded dash |
| `dash_full_uneven5` | ok | 5 cm uneven, finish expected, time above the flat dash |
| `rw_ramp10_down_vx3`, `rw_ramp15_down_vx0` | ok | downhill slopes passed |
| `rw_cross8_vx6`, `rw_cross15_vx0` | ok | side slope 8° passed |
| `rw_ramp15_pay10_vx0` | ok | slope plus payload stayed up on the compound case except the hip-splay fail |
| `rw_mu0.3_vxfull` | ok or lane drift, low confidence | μ 0.3 is below the recorded μ 0.4 pass |
| `rw_stairs8_vx1` | low confidence | 8 cm stairs, no record |

Estimated suite total: about 70–74 of 78 stay upright. Expected self-contact is occasional, mainly near command 7. Expected falls are not on the centre-push cases; the fall risk is a hip-directed push, which this suite applies at the base centre of mass. Stairs remain the open case.

Estimated flat speed curve, mean after the first 2.5 s:

| Command vx | Estimated mean speed |
|---:|---:|
| −1 | about −0.5 to −1.0 m/s |
| 0 | about 0 |
| 1 | about 0.9–1.0 m/s |
| 2 | about 1.8–2.0 m/s |
| 3 | about 2.7–3.0 m/s |
| 4 | about 3.5–4.0 m/s |
| 6 | about 4.5–5.3 m/s |
| 8 | about 5.5–6.5 m/s |
| 11 | about 6.5–7.3 m/s |

---

## 6. `isaac-policy-bench/`

Six dashes are recorded, listed above. The configured suite expands to 108 cases. A full run repeats each case for 3 seeds and reports `ideal` and `nominal` separately.

Isaac peak speed on the recorded dashes is 6.35–6.79 m/s, below the MuJoCo peak of 7.52 m/s. The submission notes say the Isaac wheel model at 45 rad/s is more optimistic than the real 33–35 rad/s limit, and the recorded `win35_w35` dashes used a 35 rad/s limit.

### Estimated remaining cases

| Group | Cases | Estimated result |
|---|---:|---|
| `flat_speed_sweep` | 9 | no fall. Command 1–3 tracks closely. Command 5–6 reaches about 4.5–5.5 m/s. Command 8–11 reaches about 6.3–6.8 m/s peak. |
| `reverse_lateral_yaw` | 7 | no fall. Reverse stays slow. Lateral ±0.5 tracks in part. Yaw ±0.5 tracks at least half. Turn at vx 3 with wz 0.5 stays up. |
| `stop_start` | 1 | no fall. E-stop passed on the audit. |
| `push_standing` | 4 | no fall for the smaller kicks. The 2.0 m/s lateral impulse is the hard one and may roll without a fall. |
| `push_rolling` | 3 | no fall at 2 m/s for the smaller kicks. The 1.5 m/s kick may cause a large roll. |
| `friction_sweep` | 14 | μ 0.45–1.0 stays up. μ 0.3 is slower and may slip. μ 0.1 and 0.2 are likely slip, and a fall is possible at command 5. |
| `rolling_resistance_sweep` | 10 | stays up. Higher rolling resistance slows the run. |
| `rolling_presets` | 6 | stays up. The bench-assumption rolling value slows the run versus training conditions. |
| `surface_presets` | 15 | marble dry, grass dry, and grass wet stay up, matching the recorded wet and marble dashes. Marble wet, μ 0.15, is a slip case, especially at command 8. Mud, μ 0.25, is slow and may bog at command 8. |
| `slopes` | 15 | stays up through 25° at command 0, 2, and 6. Audit slopes to 25° passed. |
| `mud_ablation` | 12 | stays up with no soft-ground model. Sinkage and viscous drag slow the robot. The full soft-ground set is the slowest, and a stall is possible at command 5. |
| `factor_probe` | 3 | stays up on dry grass at command 2, 5, and 9. |
| `eval_speeds` | 3 | stays up. Command 5, 7, and 9 reach about 4.5, 5.3, and 6.5 m/s. |
| `dash_100m` | 1 | finish in about 18.6–20.2 s, the recorded band. |
| `speed_probe` | 5 | stays up at command 4–8, with the speeds above. |

Estimated full-suite picture: most flat, slope, and moderate-friction cases stay upright. The estimated fails or stalls are marble wet at speed, μ 0.1–0.2, and mud with the soft-ground models on. Self-contact stays occasional, as on the recorded pitch and indoor-marble dashes.

---

## What the estimates rest on

- Upright behaviour, falls, and self-contact come from the matched audit, the fable envelope, and the six Isaac dashes.
- Speed comes from the dash grid and the Isaac peak speeds.
- Payload speed and stability come from the 40 payload runs.
- Lane and drift failures come from the hands-off drift table.
- Delay, creep, wheel bounce, hip splay, and the rear-left hip falls come from the always-fail audit scenarios.
- Stair, drop, 10–15 cm obstacles, and the strongest sensor-noise levels have no record for this policy. Those rows are marked low confidence.

A later measured run can replace any estimated row. Until then, the recorded scores are the matched audit, the dash grid, the payload and drift probes, the derating probe, the fable dash and envelope, and the six Isaac dashes.

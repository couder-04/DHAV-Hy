# Sources of values_b0_limiter_2026-12-02.json

User approval, 2 Dec 2026: "approve do what can be done best" (on the gap table below). Design citations are
relative to `pulsar-design-wt/design/`; the full audit (47 settings, file:line quotes) was done by Codex on
2 Dec (`deep_work/s3_values_sweep/codex_out.md`). Status: DECIDED (design D-number), DATA (measured here),
PROPOSED (design draft, never decided, taken as written), APPROVED GAP (no design source; value approved by
the user on 2 Dec).

| Setting | Value | Status | Source |
|---|---|---|---|
| declared vx_min / vy_max / wz_max | -2.0 m/s, 1.5 m/s, 2.0 rad/s | PROPOSED | Worlds list 22 Nov, kept by D22, restated D109 Q17 |
| declared vx_max | 11.0 m/s | DATA rule D78 not yet measurable | D78 sets full stick from the speed S4 holds; before training the training/evaluator top command 11 m/s (Q13/Q23, `b0.json` region_top_m_s) is used |
| ground_ahead_drop | 0.5 | DECIDED | D38 |
| conformal_k (per Gaussian head) | measured | DATA | D38 rule via `conformal_k.py` on S2 N1_s0, val_score + val_heldout, delta 1 % (T6) |
| stance height / front / rear / track | 0.3522 / 0.2439 / 0.2837 / 0.4667 m | DATA | `deep.s3.geometry.at_stance` formula on dhav1w.xml at the S4 default joint angles of `deep/s4/configs/b0.json` (draft 0.354 / 0.537 wheelbase / 0.395 was for another stance) |
| governor accel_max vx | 6.0 m/s2 | DATA (D95 rule) | job B T2 ramps (dark_c787840, 20,456 episodes, 350 cells): clean rate does not depend on the ramp (0 = stick release, 2, 3, 4, 6); at 2 m/s every ramp is 120/120 clean, so the hardest clean ramp is 6. Caveat: the driver fails with speed and grip at every ramp, so the data cannot show an edge above 6 |
| governor accel_max vy / wz | 2.0 m/s2 / 4.0 rad/s2 | APPROVED GAP | no design source |
| governor jerk_max | 10, 10, 20 | APPROVED GAP | 10 m/s3 is the 28 Nov worked example; vy / wz no source |
| use_directional_rate_limits | true | PROPOSED | 28 Nov draft (separate braking / speed-up bounds) |
| stand deadband | 0.05, 0.05, 0.05 | APPROVED GAP | no design source |
| push_hold p / hold / cap | 0.5 / 0.5 s / 1.5 m/s | APPROVED GAP | no design source; S0 pushes last 0.1 s |
| safe_mode spread threshold | grip 0.2, others never | APPROVED GAP | no design source |
| safe_mode careful_grip / speed_cap | 0.3 / 2.0 m/s | APPROVED GAP | D49 worked examples |
| safe_mode risk_dwell / exit_fraction / exit_dwell | 0.5 s / 0.5 / 1.0 s | APPROVED GAP | no design source |
| torque derating / friction upper | 0.9 x4 / 0.2 N m x4 | APPROVED GAP | friction: V14 nominal dry friction; derating no source |
| risk_budget_per_s | 0.001 | PROPOSED | D44 example 0.1 %/s; no trained risk head exists, so it has no effect now |
| candidate_count | 16 | PROPOSED | 28 Nov draft 8-16 |
| use_largest_admissible | true | DECIDED | D34 |
| lean_max_rad | 10 deg | PROPOSED | D46 illustration (sweep 5 / 10 / 15) |
| stop_distance_budget_m | null (R-b off) | APPROVED GAP | Q2 open |
| is_gravity_pitch_used, use_planar_command_speed, clamp_adverse_slope, use_integer_ticks | true | APPROVED GAP | code defaults |
| b0 reverse / lateral caps, Q15-Q17 switches | 2.0, 1.5, all on | PROPOSED | D109 Q15-Q17 working assumptions |
| b0 use_root_sum_square_spread | true | DECIDED | D109 Q18 |
| b0 torque_headroom_margin | measured | DATA | Q17 via `values_from_data.py` on job B (14,165 clean episodes): raw Q05 -4.14, clipped to 0 |
| S4 governor_rate_deadband_m_s2 | 0.5 | DECIDED (user, 2 Dec) | `deep/s4/configs/b0.json` |

Open: no trained S3 risk head (D39/D40), so the limiter is built without one. The Q17 raw value of -4.14 means
peak torques of about 5x the nominal curve in clean c787840 episodes; check the torque-ratio definition before
trusting the A6 cap.

# Own PARAM runs, early Nov (design session check of agy_own_param.md, 29 Nov 2026)

Checked against bench/*/summary.json (dag4C_r8, dag4A_r8, submitted, sub_1700): agy's numbers match.

| Policy | Line of work | Falls | Switch | Payload 10 kg | Push | Top m/s | Dash 100 m | Side drift | Gate |
|---|---|---|---|---|---|---|---|---|---|
| dag4C_r8 | multi-teacher DAgger, conv+GRU student | 0 | 0/8 | 5/6 fall | 1/5 | 6.89 | 15.74 s | -22.5 m | pass |
| dag4A_r8 | DAgger (no lat/yaw) | 0 | 1/8 | 6/6 fall | 0/5 | 6.84 | 15.86 s | -22.0 m | pass |
| submitted (8 Nov) | DAgger student | 0 | 6/8 | 5/6 fall | 1/5 | 6.99 | 15.28 s | +5.2 m | pass |
| sub_1700 | early PPO | 0 | 0/8 | 0/6 | 0/5 | 2.98 | none | - | fail (self-collision) |

Why they failed (FACT from summaries; causes are agy + design reading):
- Payload: the DAgger students copy their teachers, which were never trained with 10 kg -> 5-6 of 6 payload runs fall.
  A student cannot be better than its teachers on what the teachers never saw.
- Drift: -22 m sideways over 100 m on the dash = heading error of about atan(22/100) = 12.4 deg, uncorrected.
- ES on fast_aux: 7.13 m/s but braking / reversing broke (4/8 transition falls): ES optimised one objective (speed).
- Hard routers: 7/8 then 1-2/8 switch falls from state jumps between teachers; DAgger into one student removed them.
Lesson for S4 (Q2): distillation into one recurrent student worked best for switching and speed; its limits are the
teachers' coverage (payload, push) and no heading control. Teachers must cover every rule case before distilling.

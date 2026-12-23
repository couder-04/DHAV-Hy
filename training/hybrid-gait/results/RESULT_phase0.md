# T19 phase 0 - skills matrix (16 Nov 2026, 20:03-20:08)

Setup: organisers' physics (`copykit.orgsim`), `probes_reset.py` / `wrap.py` (policy reset before each rollout), **seed 0 only**
(one run per row, so no fall bounds and noise level unknown). Files: `work/runs/t19/{sprint,safe}/` (probes, launch.json, turnstop.json),
`work/runs/t19/table.py` (region table). SAFE = ffb_r0 run under its own deploy.yaml (clip 40, commands limited to its trained range
by its own training, but the test commands above 3.5 were NOT clamped by anything); SPRINT = BTs3 export.
SAFE has no `reset` method (78 NO_RESET_METHOD lines); it is a feed-forward net, so I infer nothing is lost, not verified.

## Measured (k = runs, seed 0)
| Region | SPRINT | SAFE |
|---|---|---|
| Speed sweep A, 1-7 m/s cmd | 1.11 ... 5.80 m/s, 0 falls / 14 | 0.99 ... 2.87 m/s (plateau 2.7-2.9 from 3 m/s cmd), 0 falls / 14 |
| Turn B (12 runs) | 0 falls; yaw 0.04-0.36 | 0 falls; yaw ~0.0-0.08 (turns far less) |
| Bumps C 5/10 cm, 2-5 m/s (8 runs) | 0 falls; 10 cm bump drops speed 4->3.6, 5->3.5 | 0 falls; speed 2.1-2.4 |
| Payload D 2-5 m/s (4 runs) | 0 falls; 2.17-4.66 m/s; pitch up to 14 deg | 0 falls; 2.0-2.5 m/s |
| Strafe L (8 runs) | 0 falls; standing strafe ~0, moving strafe weak | 0 falls; standing strafe 0, moving 0 |
| Hands-off dash F, 100 m lateral | 1.4 m unloaded, **35.8 m with 10 kg** | 10.4 m unloaded, 19.6 m with 10 kg |
| Driven dash G | 100 m in 18.58 / 18.60 s, 0 lane exits | no 100 m time, 2 lane exits per driver type (v_max 2.8) |
| Yaw step H (1,2,4,6 m/s) | gain 0.12-0.42, 0 falls | gain 0.14, 0.22, -0.16, -0.25 |
| Command switches I (10 runs) | 0 falls, peak pitch 14 deg | 0 falls, peak pitch 10.7 deg |
| Standing push J (4 runs) | 0 falls at 100 N, **2 falls at 250 N** | same: 0 / 2 |
| turnstop (40 runs each) | 0 falls; 6 m/s stop 2.47 m (0 kg), 1.84 m (10 kg), 1.1 g | 0 falls; but "6 m/s" stops start from ~2.7 m/s (0.62 m) |

## Not measured / not comparable
- SAFE's claimed advantages (30/30 driver courses, suite gate pass, torque rule) were NOT reproduced here; not run: hidden gate course, driver courses, torque-ratio time, forward-mounted payload stop, more seeds.
- SAFE stop rows are not stops from speed (it cannot reach 6 m/s). SAFE under the hybrid's +-45 clip was not run.
- Seed 0 only; differences of a few percent are not resolved.

## Phase 0 decision (plan rule)
In this matrix SPRINT is not worse than SAFE in any measured region (falls equal: 2/4 at 250 N both; every speed, bump,
payload, dash number is higher or equal). SAFE's only better numbers: hands-off lateral drift (10.4 / 19.6 m vs 1.4 / 35.8 m, mixed;
both bad with 10 kg) and short stops, which are short because SAFE is slow. By the plan's rule this says: **no two-network
hybrid to build yet; go to phase 1 (SPRINT + heading hold).** Conditional on the unmeasured rows above.
Finding the plan did not have: SPRINT's 10 kg hands-off drift is 35.8 m (plan quoted only the 1.4 m unloaded figure).

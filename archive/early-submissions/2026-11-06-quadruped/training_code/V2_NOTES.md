# unified-v2: continue job 1103 and fix what it measured

`run_job.sh` resumes from job 1103's last stage-1 training checkpoint (`model_*.pt` in that job's folder on the server). If that
folder cannot be reached, it builds a checkpoint from 1103's exported policy (`sprint/pipeline/resume_assets/`) with the d2m critic
and starts with a longer critic warm-up. It then trains stage 1 (2,000 iterations) and stage 2 (4,000), set with `STAGES`.

## What job 1103 showed, and the change for each

| Measured in 1103 | Cause found | Change in v2 |
|---|---|---|
| Turn command 0.5 rad/s gave 0.08 at 3 and 6 m/s, 0.00 at a standstill | Rewards punished yaw (`yaw_rate_zero` -10, `heading_drift` -16) and same-side hip motion (`abad_mirror` -2, always on) against `track_wz` +1 to +2; the anchor and the low-speed distillation copied networks that do not turn, on every sample; the stride wheel law's yaw term was about 1 rad/s of wheel difference, and probes showed turning starts near 8 | `track_wz` 4 with a sharper kernel, `track_vy` 2 (turn, not skid), drift penalties back to -4 / -6 / -2.5, hip mirror only when going straight, anchor and distillation only on straight commands, stride yaw gain `k_yaw` 2 -> 8 (keeps 5.95 m/s full stick; open-loop turn at 6.5 m/s 0.09 -> 0.14 rad/s), more turn commands (driver 0.75 of dashes, wander 2 m, turn commands in 35% of dashes, low-speed turns up to 1.2 rad/s) |
| 4 m/s commanded gave 5.8, 5 gave 5.9 | The trained stride's legs alone move the body at 4.37 m/s at full blend, reached at 3.6 m/s | **Not changed in this run.** A wider blend (2.5-4.4 m/s) and a command-following wheel target were tried and cut the top speed to 3.2-4.1 m/s (the blend is driven by the wheel rim speed). Proper speed tracking between 3.6 and 4.4 m/s needs a gait redesign, as a separate experiment |
| Stairs: stuck at the first 8 or 12 cm step; obstacles at 6 m/s: falls | Stairs were only ever trained at commands up to 2.2 m/s; dashes never met stairs or bumps | dashes on the stairs tile (15%, then 20%) at the dash command up to 5 then 6.5 m/s, rises 3-7 cm then 3-12 cm; dashes on speed bumps (10%); curbs to 9 then 12 cm |
| Torque run 0.16-0.24 s against the 0.1 s rule | | `sat_run` -0.05 -> -0.1 |
| Self-contact in some runs | | `cross_leg_clearance` -5 -> -10 |
| Jerks are possible where the gait blends | | `transition_smooth`: action change and pitch rate while 0 < alpha < 1 |
| The judge kept a checkpoint that crossed 0 of 8 suite dashes over one that crossed 2 | ranked by number of checks passed | ranks by suite dashes crossed first; judges the 4 best screens, every stage end and the newest save; reports the turn response at 3 and 6.5 m/s (`E_steer`) |
| Stale critic after a reward change | | `CRITIC_WARMUP_ITERS`: the first updates train only the critic |

## Limits that no setting fixes

- The policy is blind: no terrain map and no heading. It cannot see a stair coming, and it cannot hold a heading by itself over
  100 m; straight dashes rely on following the driver's (or the operator's) turn commands, which is what v2 trains.
- Turning at 6 m/s is physically hard for this robot: with large wheel differentials it skids or tips. v2 makes turning
  rewarded and possible; how much turn rate it reaches at full speed is measured by the judge, not promised.
- Climbing 10-12 cm stairs blind at 6 m/s may not be reachable; the training tries it with a curriculum.

## Checked before submission

- Self-test 7/7 under the v2 stage settings (with the brake cap off for test 7: that layout test also fails under job 1103's
  own settings, because the export applies the brake cap and the training network does not).
- Targeted checks (`v2_checks.py` in the work notes): wheel law full stick unchanged, falls below the command, mirror symmetric,
  zero at alpha 0, exact 8 rad/s difference per 0.5 rad/s; TorchScript export; the fallback resume copies 1103's actor and
  estimator exactly; both stage configs build.
- GPU smoke on a 20 GB slice: launcher checks, 20 iterations, then 120 training iterations from 1103's policy.

## v2b correction

The first push of v2 (job `xterra_1105`) widened the blend to 2.5-4.4 m/s with the speed cap on. Measured on job 1103's network that
cut full-stick speed from 5.97 to 3.19 m/s, and its smoke gate was lowered from 3.5 to 3.0 to let it start. v2b keeps the trained blend,
turns the speed cap off and restores the 3.5 m/s gate.

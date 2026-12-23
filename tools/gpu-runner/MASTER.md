# PARAM experiment queue

Written by the dispatcher at 2026-11-05T22:57:55+00:00 (UTC). Do not edit by hand: it is rewritten after every change. How to add an experiment: `docs/USER_GUIDE.md`. What the data is: `docs/datainfo.md`.

## Cluster

| | |
|---|---|
| Farm GPUs in use | 0 of 1 allowed |
| GPU limit | 1 (change with `farm-param gpus N`); auto-approve when idle: off |
| Packing | 1 job(s) per GPU |
| Nodes | rpgpu014 (1 GPU free, mixed+reserved), rpgpu015 (2 GPU free, idle+reserved) |
| Reservation ends | 2026-11-15T12:30:00+00:00 (in 229.5 h) |
| Disk | 999 GB used of 1024 GB; launches stop below 20 GB free |

## Needs attention (0)

Nothing.

## Running now (0)

Nothing is running.

## Waiting (0)

Best first: normal runs (normal/), then priority, then smoke tests, then the longest wait.

Nothing is waiting.

## Normal runs (4)

Cards in `normal/`: benchmarks and other one-off jobs. They run before any fine-tuning job.

| Job | State | Result | A100-h | Ended |
|---|---|---|---|---|
| p-team-test-1-screen-base-s0 | done | gpu_memory_gib 0, wall_s 20.01 | 0.00 | 2026-11-05T21:24 |
| p-gpu-test-2-screen-base-s0 | done | gpu_memory_gib 80, wall_s 33.32 | 0.01 | 2026-11-05T21:15 |
| p-gpu-test-1-screen-base-s0 | killed | cancelled (worker-01) | 0.00 | 2026-11-05T20:41 |
| p-cpu-test-1-screen-base-s0 | done | gpu_memory_gib 0, wall_s 30 | 0.00 | 2026-11-05T20:08 |

## Cards (4)

| Card | Family | By | Stage | Status | Arms | Best test R@1 | Verdicts |
|---|---|---|---|---|---|---|---|
| TEAM-TEST-1 | normal | worker-02 | screen | done | 1 | - | screen: base recorded |
| GPU-TEST-2 | normal | worker-01 | screen | done | 1 | - | screen: base recorded |
| GPU-TEST-1 | normal | worker-01 | screen | done: no arm passed its screen | 1 | - | screen: base no-result |
| CPU-TEST-1 | normal | worker-01 | screen | done | 1 | - | screen: base recorded |

## Leaderboard (0 scored runs)

R@K = share of the scoring photos whose right map tile is in the first K guesses (common scorer `coarse-1`, the same as the Kaggle farm). Change = against the baseline run, with its 95% range from a paired bootstrap; a change whose range crosses zero may be luck. Val = mean in-domain R@1 over the v2 val variants (kit-safe split). Judge appears only for confirm runs. Dev = the organisers' 500 development frames (Navi Mumbai) against their satellite scene, same rules; only releases that score them fill it.

No scored runs yet.

## Best so far

Nothing scored yet.

## GPU-hours

Total 0.0 A100-hours.

| Who | A100-hours |
|---|---|
| worker-01 | 0.0 |

| Family | A100-hours |
|---|---|
| normal | 0.0 |

## History (4 ended)

Every run, including failures, so nothing is tried twice by accident.

| Ended | Job | State | Test R@1 | A100-h | Note |
|---|---|---|---|---|---|
| 2026-11-05T21:24 | p-team-test-1-screen-base-s0 | done | - | 0.00 | gpu_memory_gib 0, wall_s 20.01 |
| 2026-11-05T21:15 | p-gpu-test-2-screen-base-s0 | done | - | 0.01 | gpu_memory_gib 80, wall_s 33.32 |
| 2026-11-05T20:41 | p-gpu-test-1-screen-base-s0 | killed | - | 0.00 | cancelled (worker-01) |
| 2026-11-05T20:08 | p-cpu-test-1-screen-base-s0 | done | - | 0.00 | gpu_memory_gib 0, wall_s 30 |

# D09 plots — ops & infrastructure

Figures for `D09_ops_infra_writeup.md`. Source: `figures_src/d06_d10.py`.

## 1. Where the compute happened

![Jobs by target](figures/d09_jobs_by_target.png)

Jobs by execution target. `a100` and `h100` are separate servers, not PARAM Rudra partitions, and
everything on them and on Rudra is recorded in `GPU_Runner`; xfarm's queue holds only the Kaggle
jobs. xfarm's PARAM target was never configured — there is no `config/param.yaml`.

## 2. GPU_Runner throughput

![Job outcomes](figures/d09_job_outcomes.png)

Job outcomes and cards by target server. One job in four was cancelled.

Jobs 5015–5040 are not in `gpus.json` and are excluded from the counts. On 6 Dec at 08:49 IST every
one of the 14 Rudra hosts read Unreachable, with a100 idle for 1,599 minutes.

## 3. Farm code by package

![Code size](figures/d09_code_size.png)

Lines of code per package in the farm stack. `paramfarm` lives inside `GPU_Runner/` but belongs to a
different project (photo geolocation, R@K) and is out of scope.

This is also the clearest statement of the D20 split: of the 64 modules in the `xfarm` package only
29 are infrastructure; the rest route to D04, D08, D13 and D19 by what they import.

## 4. PARAM Rudra, documented versus used

![Rudra](figures/d09_rudra.png)

The cluster as the 104-page C-DAC manual describes it (30 Apr 2025, pages 7–26) against how it was
actually used, plus the GPU host count, which does not reconcile.

The manual never mentions H100, MIG or compute-node internet — and the team's workflow relies on all
three. QoS caps a user at 10 jobs and 4 days.

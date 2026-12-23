# D20 plots — borderline trees

Figures for `D20_borderline_writeup.md`. Source: `figures_src/d16_d20.py`.

## 1. The ten borderline trees

![Trees](figures/d20_trees.png)

Every tree D20 has to adjudicate, by file count and size, marked by whether it can be routed to a
single division. Eight of the ten must be split.

Sizes exclude `.git` (`GPU_Runner` carries another 4.6 GB of it). `sim2real-bench` is the only large
tree that routes whole, to D04, because it touches training only through interfaces.
`policy_pi_bench2` stays in D07 because its weights are bench inputs with pinned hashes, not
training output.

## 2. Ownership comes from what the code does

![Ownership](figures/d20_ownership.png)

How four of the trees actually divide, as a share of each tree. No single division owns a majority
of `xfarm-cli`, and `deep_arch` splits six ways.

Homes come from the import graph, the job cards and file hashes, not from the repository name —
eleven routings in `names.txt` fail that check. The `GPU_Runner` eval-side cards are `test` 41,
`eval` 6, `render` 4 and `ship` 3; its `paramfarm/` set (58 files) belongs to an unrelated project
and is dropped.

## 3. The rebuild that bought back 8 ms a tick

![Pi bench](figures/d20_pi_bench.png)

`policy_pi_bench2` on a Pi 4B, 50 Hz paced, 1 thread. The rebuilt policy B is numerically the same
network as A — maximum absolute difference 3.34e−6, 0 steps over 1e−4 — and runs in 10.19 ms against
17.98 ms, taking deadline misses from 847 of 6,000 ticks down to 21.

The split is **REAL only**: the bench is offline, so it has no RIG part and none reached a robot, and
the robot's MODEL parts (CAN write, motor frame, controller cycle) are not included and remain
assumptions. The board was quiet during the run, so the real robot will be slower than this.
`policy_A` is the F13f `gear_composite` of 2 Dec and is no longer the shipped policy.

# D20 TLDR — borderline trees, split by module

Source: `D20_borderline_writeup.md`. No D20 tree can be routed whole. Homes come from what the code does (import
graph, job cards, hashes), and eleven names.txt routings fail that check.

## Trees

| Entry | Files | Size | Verdict |
|---|---|---|---|
| `ops_kit/rewards/` | 2 | 25.7 KB | analysis D15, reward code D19 |
| `policy_pi_bench2/*.pt` | 2 | 17.3 MB | bench fixtures, stay in D07 |
| `GPU_Runner/` | 29,208 | 7.4 GB (+ `.git` 4.6 GB) | split; paramfarm part is another project |
| `xfarm/` | 3,718 | 2.7 GB | split by import graph |
| `xfarm-cli/` | 51 | 220.6 KB | split D09/D07/D04/D13/D19 |
| `deep_arch/` | 885 | 23.9 MB | split; newer than `deep/` but lacks its 6 Dec fix |
| `pulsar-design/` | 3,792 | 267.6 MB | split; 6 folders unassigned in names.txt |
| conv `hybrid_gait` | 613 | 135.0 MB | split; working tree differs from git |
| conv `sim2real-policy` | 285 | 106.9 MB | split |
| conv `sim2real-bench` | 83 | 3.5 MB | all included (D04) |
| conv `REWARD_TERMS.md` | only in `max_speed_and_reward_pack.zip` | — | zip `reward_audit/`; sanitised text = knowledge-file Appendix B → D15 |

## `ops_kit/rewards/`

| File | Bytes | Hash | Home | Why |
|---|---|---|---|---|
| `REWARD_ANALYSIS.md` | 16,716 | `5b399817cd24` | D15 | 1 Dec analysis of conflicts C1–C7; runs nothing; knowledge-file Appendix C; 4-day plan never run |
| `fixes.py` | 9,579 | `abbda0f10841` | D19 | 10 mjlab reward/termination terms; imported by nothing outside `ops_kit` |

`REWARD_TERMS.md` (p. 208–212) was written on the remote box (628 → 758 lines, 2.3 MB HTML, 22-page PDF); the
758-line `.md`, the PDF and `doc_fill.md` are in the workspace only inside `max_speed_and_reward_pack.zip`.

## `policy_pi_bench2/*.pt`

| File | Bytes | Hash | What |
|---|---|---|---|
| `policy_A.pt` | 10,527,865 | `1158f90c5c40` | = `dark/gear_composite/submission/final.pt` (F13f, 2 Dec); no longer shipped (`43eb9758ef52` is) |
| `policy_B.pt` | 7,658,449 | `6d71eb45c24d` | faster rebuild of A: max \|diff\| 3.34e-6, 0 steps over 1e-4; `*_fast` source not in workspace |

They count as bench inputs because their hashes are pinned (`run.sh` stops on a mismatch), both get the same
`inputs.npz`, the timer wraps only `policy(obs)`, and nothing in the folder trains.

| Pi 4B, 50 Hz paced, 1 thread | A | B |
|---|---|---|
| Applied mean | 17.98 ms = REAL 17.98 (compute 17.97 + wake-up 0.006) + MODEL 0 + RIG 0 | 10.19 ms = REAL 10.19 (compute 10.19 + wake-up 0.002) + MODEL 0 + RIG 0 |
| Compute p99 / max | 26.16 / 32.42 ms | 17.90 / 22.97 ms |
| Deadline misses (> 20 ms) | 847 / 6000, all Pi compute | 21 / 6000, all Pi compute |
| Back-to-back mean / p99, 1 thread | 17.98 / 26.36 ms | 10.21 / 19.07 ms |

The bench is offline, so it has no RIG part and none reached a robot. The robot's MODEL parts (CAN write, motor
frame, controller) are not included and remain assumptions. The board was quiet, so the robot will be slower.

## `GPU_Runner/`

| Part | D19 | Eval side | D09 | Out of scope |
|---|---|---|---|---|
| `jobs/` (302 cards) | 241 (`train` 147, `ftmeas` 56, …) | 54 (`test` 41, `eval` 6, `render` 4, `ship` 3) | 7 | — |
| `release-src/` (190 dirs) | 168 dirs, about 1.4 GB | 21 dirs, 115.1 MB (72 `.pt` → D19) | `gpu-check` | — |
| `results/` (248 dirs) | 188 jobs, 5.6 GB, all 1,000 `.pt` | 48 jobs → D05, 301 MB | 8 | 4 `p-*` |
| tool, docs, tests | — | — | 33 files, 326.7 KB (docs D12, tests D16) | — |
| paramfarm set | — | — | — | 58 files, 430.2 KB |

## `xfarm/` package (64 files)

| Owner | Files | Lines | Key modules |
|---|---|---|---|
| D09 | 29 | 6,017 | `cli`, `pool`, `scheduler`, `runners/*`, `worker` |
| D04 | 10 | 3,217 | `evaluate`, `evaljob`, `safe_eval`, `orgcheck`, `render`, `speedboard` |
| D19 | 19 | 3,299 | `train`, `him_ppo`, `rewards_map`, `nan_guard`, `slew`, `smoke`; `realism`, `randomisation`, `terrain_set`, `terrain_hf` (training-side sim) |
| D08 | 5 | 848 | `export`, `deploy_wrap` |
| D13 | 1 | 739 | `ship` |

| xfarm outside the package | Files | Size | Owner |
|---|---|---|---|
| `runs/` eval and orgcheck outputs | 1,326 | 930.8 MB | D05 |
| `runs/` `*.pt` | 166 | 1.3 GB | D19 |
| `experiments/` | 787 | 98.5 MB | D19 |
| `runs/` `*.mp4` | 98 | 120.6 MB | D14 |
| `tests/` | 38 | 283.1 KB | D16; 8 training tests → D19 |

## `xfarm-cli/`

| Owner | Modules |
|---|---|
| D07 | `pi_agent`, `pi_client`, `simulate`, `rpi.txt` |
| D04 | `test`, `collisions` |
| D13 | `ship`, `ship_check` |
| D19 | `train`, `train_job`, `test_module_train.py` |
| D09 | `cli`, `doctor`, `repos`, `common`, `publish_run`, `bootstrap.py` |

## `deep_arch/` vs `deep/`

| Check | Result |
|---|---|
| `diff -rq` of `envs/` | Clean. One file, `envs/s4/pyproject.toml` (`9d8290b7fb40`): a uv manifest, so D18, not D03 |
| Whole tree | 138 only in `deep_arch`, 0 only in `deep`, 188 differ |
| Newer code | `deep_arch` (adds `policies/`, `vast/`, `leg_actuators.py`, the 9 `param/` scripts) |
| 6 Dec `p50` evaluator pin | Only in `deep` (`0be8b92`); `deep_arch` defaults to `"auto"` |

| `deep_arch` module | Files | Owner |
|---|---|---|
| `s0`, `data/collection`, `s4/env` | 45 | D03 |
| `s3` harness, `s4/battery`, `jobs/s3_tests` | 68 | D04 |
| `s4/export` | 8 | D08 |
| cluster scripts | 67 | D09 |
| `s1`, `s2`, S3 limiter/risk, the rest of S4, data, jobs, training | 459 | D19 |
| `policies/` | 26 (16.3 MB) | D19 |
| `tests/` | 201 | D16; 69 → D19 |

## `pulsar-design/`

| Part | Owner |
|---|---|
| root docs, `stages/`, `reports/`, `handoff/`, `notes/`; 5 audit experiments | D12 |
| `REWARDS.md`; 4 research experiments (102 files) | D15 |
| `sources/` (organiser captures) | D17 |
| `results/s3_tests_2026-11-29` (1,810 files, 13.1 MB) | D05 |
| `pipeline/` (bulk), `policies/`, 10 S2 experiments (185.2 MB), `results/s2_round3` | D19 |

## Conv repos

| Repo | Split |
|---|---|
| `hybrid_gait` | `sim/` D03, 24 scripts D04, `results/` + `runs/` json D05, yaml D08, 60 `.pt` D19. The working-tree submission is C_field_s0 (`c6f12bae609a`), but git holds F3v9_vkp_w09. |
| `sim2real-policy` | six RMA policies (peak 2.95–3.31 m/s, none passes the gate). Training scripts, `rma6`, warmstarts D19; eval scripts, `tools/`, `analysis/` D04; results D05 |
| `sim2real-bench` | envsuite 1.2.3, 44 factors × 4 strengths. All D04; touches training only through interfaces |

## Corrections

| Entry | Moved to |
|---|---|
| `deep_arch/envs/`, `deep/envs/` | D18 |
| xfarm `realism.py`, `randomisation.py` | D19 (training side; agrees with D09) |
| xfarm `evaluate`/`evaljob`/`orgcheck`/`render`; `deploy_wrap` | D04; D08 |
| xfarm `nan_guard.py` | D19 |
| `GPU_Runner/paramfarm/`, `MASTER.md` | drop |
| `GPU_Runner/jobs/train-t18-sf-b*.yaml` | D19 |
| xfarm-cli `simulate`; `test`, `collisions`; `ship`, `ship_check`; `train` | D07; D04; D13; D19 |
| pulsar `REWARDS.md`; 9 non-training experiments | D15; D15/D12 |
| pulsar `handoff`/`notes`/`sources`/`tools`/`pipeline`/`results` | per writeup §9 |
| `sim2real-policy/analysis/` | D04 |
| `ops_kit/rewards/` | D15 + D19 |

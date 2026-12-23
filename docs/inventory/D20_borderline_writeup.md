# D20 — Borderline / dual-use

The trees in this division mix included content with policy-training content (D19). None of them can be
included or excluded whole, so each one gets a module-level split and a final home per module. The splits come
from what the code does when it runs (import graph, entry points, job cards, hashes), not from folder names.
Eleven names.txt routings fail that check, and six pulsar-design folders are unassigned (§13). Counts exclude `.git`, `.venv`, `__pycache__` and
`node_modules`, and include symlinks. Sizes are binary. Hashes are SHA-256 prefixes.

## 1. What is here

| Entry | Files | Size | Git head | Verdict |
|---|---|---|---|---|
| `ops_kit/rewards/` | 2 | 25.7 KB | ops_kit `c74c8e0` (3 Dec) | split D15 / D19 (§3) |
| `policy_pi_bench2/*.pt` | 2 | 17.3 MB | not a repo | keep in D07 (§4) |
| `GPU_Runner/` | 29,208 | 7.4 GB (+ `.git` 4.6 GB) | `35a37363b` (6 Dec), 31,631 commits | split; part not xTerra (§5) |
| `xfarm/` | 3,718 | 2.7 GB (+ `.venv` 1.3 GB) | `ca4dafc` (6 Dec); package 2.0.0 | split (§6) |
| `xfarm-cli/` | 51 | 220.6 KB | `72b2d16` (8 Nov); `pi_client`/`simulate` modified (Pi-ms display, p. 205) | split (§7) |
| `deep_arch/` | 885 | 23.9 MB | `98f0e84` (6 Dec 02:59), single commit | split (§8) |
| `pulsar-design/` | 3,792 | 267.6 MB | `0c69049` (6 Dec), 5 commits | split (§9) |
| conv `hybrid_gait` | 613 | 135.0 MB | `speed-fixes` = `b467275`, dirty tree | split (§10) |
| conv `sim2real-policy` | 285 | 106.9 MB | `55e7dfc` (6 Dec) | split (§10) |
| conv `sim2real-bench` | 83 | 3.5 MB | `1167c37` (6 Dec), envsuite 1.2.3 | all included (§10) |
| conv `REWARD_TERMS.md` | only inside `max_speed_and_reward_pack.zip` | — | — | `.md` + `.pdf` in the zip; sanitised text = knowledge-file Appendix B (§3) |

## 2. Split rule

A module is **D19** if only training entry points import it (`train.py`, `train_job`, PPO runners), as are
reward terms, weights, training cards and their outputs. Anything eval, bench, deploy or ops code runs stays
included. Weights are D19 wherever they sit, and their `deploy.yaml`/`agent.yaml` are D08. Training-time
env/terrain layers are D03, as names.txt already does for `Aux-PPO/train/terrain.py`.

## 3. `ops_kit/rewards/` and the reward audit

| File | Bytes | Lines | Hash | Content |
|---|---|---|---|---|
| `REWARD_ANALYSIS.md` | 16,716 | 218 | `5b399817cd24` | 1 Dec analysis: reward/eval conflicts C1–C7, resolved config, 4-day plan |
| `fixes.py` | 9,579 | 167 | `abbda0f10841` | drop-in mjlab reward/termination functions for C1–C6 |

`REWARD_ANALYSIS.md` runs nothing and reads no data file. Its sources are reward configs read from code
(sf28's `sf_L23`/`H15b` gears, the mk9 base), the organisers' 30 Nov eval (sf28 5 falls, 6 self-contact,
9.18 m/s), and hand calculations: the bonus `2.5(v−4)²` gives 40 per step at 8 m/s, against a flat 1 per step
for self-contact. Its 4-day plan was never run (`story.md:514`). Its §1 weights (60 % real / 25 % sim / 15 %
report + novelty) match the organiser PDF, which splits the 15 % into 10 % report and 5 % novelty.

`fixes.py` holds 10 `fn(env, **params) -> Tensor` terms (`self_contact_vs_bonus`, `calf_hip_barrier`,
`overspeed_all`, …), imports helpers from `unified_p50/rewards.py`, and nothing outside `ops_kit` imports it.
**Home:** the analysis → **D15** (it is knowledge-file Appendix C); `fixes.py` → **D19**.

Conv `REWARD_TERMS.md` (p. 208–212, 20 Nov), the earlier audit, was written on the remote box at
`/workspace/reward_audit/` (628 → 758 lines, plus a 2.3 MB HTML and a 22-page PDF). It is not loose in the
workspace: the final 758-line `.md`, the 22-page `.pdf` and `doc_fill.md` are inside
`max_speed_and_reward_pack.zip` (`reward_audit/`; no `.html`). A sanitised copy is knowledge-file Appendix B
(lines 1141–1907), which cites `ops/rewards/` for the real `ops_kit/rewards/`.

## 4. `policy_pi_bench2/*.pt`: bench inputs, not training output

| File | Bytes | Hash | Identity | TorchScript |
|---|---|---|---|---|
| `policy_A.pt` | 10,527,865 | `1158f90c5c40` | = `dark/gear_composite/submission/final.pt`, the F13f composite (dark `2ae2e90`, 2 Dec) | 339 entries, 65 code files, 9,338,909 B tensors |
| `policy_B.pt` | 7,658,449 | `6d71eb45c24d` | "speed-optimised build of the same policy"; no other copy | 213 entries, 39 code files (`*_fast`, `tcn_graft`), 6,505,721 B |

These files are fixtures. `SHA256SUMS` and `bench.py`'s `EXPECTED` table pin both hashes, and `run.sh` stops on a
mismatch. Both are fed the same `inputs.npz` (4 episodes × 1500 steps × 360 observations, with 16-wide x86
reference outputs), and the timer wraps only `policy(obs)`. On the Pi, B matches A to max |diff| 3.34e-6 with
0 steps over 1e-4, so B is a faster rebuild, not a new policy. Nothing here trains, and the results hold only
for these bytes, so **D07** keeps them and D19 only points to them. B's `*_fast` source is not in the workspace.
A is no longer shipped: `dark/submission/final.pt` is `43eb9758ef52` (`53e0e01` 3 Dec, `93fb117` 4 Dec).

Run from the Mac via `policy_pi_bench2_launch.sh` (fetched 3 Dec 00:52 IST): Pi 4B, 1.8 GHz, torch 2.15.0+cpu,
clock unset, load 5.20 at start, `pi_live.py` paused with SIGSTOP. From `report.json`:

```
A paced 50 Hz, 1 thread: applied mean 17.98 ms = REAL 17.98 (compute 17.97 + Pi wake-up 0.006) + MODEL 0 + RIG 0
B paced 50 Hz, 1 thread: applied mean 10.19 ms = REAL 10.19 (compute 10.19 + Pi wake-up 0.002) + MODEL 0 + RIG 0
compute p99 / max: A 26.16 / 32.42 ms, B 17.90 / 22.97 ms; wake-up max A 28.10 ms, B 5.86 ms
deadline misses (done > 20 ms after tick): A 847 / 6000, B 21 / 6000, all Pi compute; rig 0; dropped n/a
back-to-back mean / p99: A 17.98 / 26.36 (1 thread), 17.51 / 25.72 (4); B 10.21 / 19.07 (1), 9.86 / 17.97 (4)
```

The bench is offline, with no Ethernet and no simulated robot, so it has no RIG part and none reached a robot.
Sensor I/O is absent because inputs come from memory. The robot's MODEL parts (CAN write, motor frame,
controller) are not included and remain assumptions. With no `hwload.py` load (D01), the robot will be slower.

## 5. `GPU_Runner/`

| Part | Files | Size | Owner |
|---|---|---|---|
| `gpu_runner/`, `examples/`, `templates/{job,defaults,servers.example}.yaml`, `BOARD.md`, `gpus.json`, README, pyproject | 33 | 326.7 KB | D09 (`bench.py` there is the GPU board, not a policy bench) |
| `docs/`; `tests/` | 4; 14 | 52.3 KB; 92.0 KB | D12; D16 |
| `paramfarm/`, `legacy/`, `normal/`, `MASTER.md`, `master.csv`, `registry.jsonl`, `status.json`, `heartbeat.json`, `releases.yaml`, `baseline.yaml`, `datasets.yaml`, `templates/{card,normal,paramfarm-config}.yaml`, `results/p-*` | 58 | 430.2 KB | **out of scope**: PARAM queue "built for another project" (thermal/six-band image pairs, R@K); no xTerra content |

| Folder | D19 (training) | Eval side | D09 |
|---|---|---|---|
| `jobs/` (302 cards + README) | 241: `train` 147, `ftmeas` 56, `s2` 10, `sai` 7, `rma` 6, `pulsar` 6, `var` 4, `final` 2, `gaitsearch`, `smoke`, `fetch` | 54 (D04): `test` 41, `eval` 6, `render` 4, `ship` 3 | 7: `check`, `measure`, `teammate` |
| `release-src/` (190 dirs, 13,791 files, 1.5 GB) | 168 dirs, 13,264 files, about 1.4 GB | 21 dirs `test/eval/ship-*`, 526 files, 115.1 MB: code D04, 72 `.pt` (113.9 MB) D19 | `gpu-check` |
| `results/` (248 dirs, 15,010 files, 5.9 GB) | 188 jobs, 9,525 files, 5.6 GB, all 1,000 `.pt` (4.5 GB) | 48 jobs (D05), 5,407 files, 301 MB, no `.pt` (incl. `xterra_5015`, which has no `job.json`) | 8; plus 4 `p-*` out of scope |

`results/` splits on each card's `code` field; the conv reference outputs (`xterra_5031/5038/5040`, p. 244–247)
are in the D05 set. The 18 Nov review flagged "repo size, MASTER.md" (p. 198).

## 6. `xfarm/` (package owners from the import graph of `xfarm/xfarm/`, 64 files)

| Owner | Files | Lines | Size | Modules |
|---|---|---|---|---|
| D09 | 29 | 6,017 | 270.7 KB | `cli`, `config`, `codepack`, `doctor`, `experiment`, `gitutil`, `instr`, `jobs`, `kaggle_logs`, `osutil`, `pool`, `publish`, `queue`, `runjob`, `scheduler`, `specs`, `worker`, `artifacts`, `__init__`, `__main__`, `runners/*` (6), `templates/{bootstrap.py,config.yaml,param.sbatch}` |
| D04 | 10 | 3,217 | 148.4 KB | `evaluate`, `evaljob`, `safe_eval`, `orgcheck`, `combined`, `checks`, `render`, `teleop`, `results`, `speedboard` |
| D08 | 5 | 848 | 38.6 KB | `export`, `deploy_wrap`, `templates/{export_architecture.py,export_runner.py,model.card}` |
| D13 | 1 | 739 | 37.1 KB | `ship` |
| D19 | 19 | 3,299 | 150.7 KB | `train`, `cat`, `him_ppo`, `rewards_map`, `gate_terms`, `slew`, `history_init`, `nan_guard`, `train_metrics`, `trainplots`, `saturation`, `intake`, `smoke`, `templates/{policy.py,train_card.yaml}`; training-side sim: `randomisation`, `realism`, `terrain_set`, `terrain_hf` |

`realism` and `randomisation` are imported only by `train.py` and tests ("training side"). `nan_guard` is
imported only by `train`/`train_metrics` and resets NaN envs in the rsl_rl vec env (p. 169). `deploy_wrap` is
imported only by `slew` but also runs standalone. `export` lazy-imports `rewards_map.s6_speed_fixes` for `x_max`.

| Other top level | Files | Size | Owner |
|---|---|---|---|
| `experiments/` (14 dirs; 11 `.pt` = 88.4 MB) | 787 | 98.5 MB | D19 |
| `runs/` eval and orgcheck outputs / `*.mp4` | 1,326 / 98 | 930.8 MB / 120.6 MB | D05 / D14 |
| `runs/` `*.pt` / train logs, `policy/`, `out/` | 166 / 248 | 1.3 GB / 62.1 MB | D19 |
| `runs/*/*/xfarm/starter/dark` / `runs/{_code,_kaggle}` | 908 / 51 | 177.7 MB / 2.9 MB | duplicate of organiser starter / D09 |
| `tests/` | 38 | 283.1 KB | D16, except 8 training tests (`test_{cat,custom_train,gate_terms,intake,nan_guard,slew,speed_fixes,terrain_warm}`) → D19 |
| `docs/`, `README.md`, `INSTR.md`; `config/`, `secrets/` | 6; 6 | 78 KB; 11.3 KB | D12; D09 (`xfarm.yaml` git-ignored, `pool.enc`: names only) |

## 7. `xfarm-cli/`

| Owner | Files | Lines | Modules |
|---|---|---|---|
| D09 | 8 + `repos.lock` | 568 | `cli`, `doctor`, `repos`, `__init__`, `modules/{__init__,common,publish_run}`, `bootstrap.py` |
| D07 | 3 + `rpi.txt` | 525 | `modules/pi_agent.py` (Pi: policy + gamepad), `pi_client.py`, `simulate.py` (Pi drives live MuJoCo) |
| D04 | 2 | 244 | `modules/test.py` (GPU screen, then CPU reference scoring), `collisions.py` |
| D13 | 2 | 239 | `modules/ship.py`, `ship_check.py` |
| D19 | 2 + test + plan | 321 + 286 | `modules/train.py`, `train_job.py`, `tests/test_module_train.py`, `docs/superpowers/plans/*train-module.md` |
| D12 / D16 / D18 | 10 / 10 / 8 | | README, `AGENTS.md`, `CLAUDE.md`, 7 docs / 9 test files + CI / pyproject, `.gitignore`, egg-info |

## 8. `deep_arch/` and `deep/`

`diff -rq deep/envs deep_arch/envs` is clean: both hold one file, `envs/s4/pyproject.toml` (715 B,
`9d8290b7fb40`). The names.txt identity claim holds. The "environment" label does not: the file is the S4 uv
manifest (torch 2.13.0, mjlab 1.5.3, rsl-rl-lib 5.4.0), so its home is **D18**. The env code is `deep/s4/env/`.

The whole-tree `diff -rq` gives 138 entries only in `deep_arch`, 0 only in `deep`, and 188 files that differ.
`deep_arch` is newer code. It adds `policies/`, `vast/`, `deep/leg_actuators.py` (default `dyno_p50`), 45 S4
entries and the 9 `param/` scripts names.txt lists, and 9 `param/` and 10 `garuda/` files differ. `deep` main
is `29f4263` (30 Nov) plus `0be8b92` (6 Dec 08:27), which pins `actuator_model="p50"` in
`deep/data/collection/cli.py`. `deep_arch`'s newer `cli.py` defaults that to `"auto"`, so neither copy is
complete. `actuators.py` is identical in both (`f81e388393b0`, as D01 says).

| `deep_arch` part | Files | Size | Owner |
|---|---|---|---|
| `deep/s0` (world sampler); `deep/data/collection` (MuJoCo episodes); `deep/s4/env` | 6; 24; 15 | 39.6 KB; 158.4 KB; 158.0 KB | D03 |
| `deep/leg_actuators.py` | 1 | 749 B | D01 |
| `deep/s3/{harness,metrics,summary}`, `edges`, `formulas`, `geometry`, `policies*.json`, `__init__` | 28 | 108 KB | D04 |
| `deep/s4/battery` (organisers' scenario set, win rule), `deep/jobs/s3_tests` | 40 | 256.5 KB | D04 |
| `deep/s4/export` (one TorchScript S2 + S3 limiter + actor, `deploy.yaml`) | 8 | 52.7 KB | D08 |
| `param/`, `garuda/`, `kaggle/`, `vast/`, `deep/jobs/{kaggle,vast}` | 67 | 202.1 KB | D09 |
| `deep/{s1,s2}`, `s3/{limiter,risk}`, rest of `s4` (108), `data` (51), `jobs` (78), `standard_report`, `experiments`, `training` | 459 | 2.3 MB | D19 |
| `policies/` (5 S3-off DAgger students + `stage1E_best_2026-12-06`; `final.pt` 2,834,919 B each) | 26 | 16.3 MB | D19 (`deploy.yaml` D08) |
| `tests/` | 201 | 4.4 MB | D16; `tests/{s2,s4,training}` (69) D19 |
| `envs/`, `pyproject.toml`, `uv.lock`; 5 root `.md` (incl. `DO_NOT_SABOTAGE`) | 3; 5 | | D18; D12 |

The same split applies to `deep/` (698 files, 6.2 MB). Both READMEs cite `pulsar-design-wt/design` (absent).

## 9. `pulsar-design/`

Design record of the Pulsar pipeline (S0 worlds → S4 policy); its README puts the code in `energy-dust/deep`.

| Part | Files | Size | Owner |
|---|---|---|---|
| 8 root `.md` (`LEDGER`, `DISCUSSION_LOG` 246.4 KB, …); `stages/`, `reference/`, `reports/` | 8; 69 | 342 KB; 11.9 MB | D12 |
| `REWARDS.md` (17 Nov reward inventory across team repos) | 1 | 10.4 KB | D15 (names.txt: D12) |
| `handoff/` (briefs), `notes/` | 22 | 279.0 KB | D12 (not listed) |
| `sources/` (organiser captures 23, 28, 30 Nov) | 4 | 155.6 KB | D17 (not listed) |
| `tools/` | 13 | 83.9 KB | 6 report builders D12; 5 checks D04; `stage2a_identify` D19; `fanout.sh` D09 (not listed) |
| `pipeline/` (older S0–S2 code, committed 29 Nov) | 67 | 861.3 KB | `worlds.py`, `collect.py` D03; `param/`, `mech/`, `kaggle_collect/` (20) D09; rest D19 (not listed) |
| `results/` | 2,054 | 60.0 MB | `s3_tests_2026-11-29` (1,810, 13.1 MB) + `stage1` D05; `s2_round3` (224, 46.6 MB) + `stage2` D19 (not listed) |
| `experiments/` | 1,549 | 192.6 MB | 10 S2-round/`g2x2*` entries (1,031, 185.2 MB) D19; 4 research (102, 2.6 MB) D15; 5 audits (416, 4.9 MB) D12 |
| `policies/` (`sia_1106`, `submission_2026-11-08`) | 4 | 1.4 MB | D19 |

D15: `s2_design_research`, `s2_generalisation_research`, `s3_literature`, `s4_policy_review`. D12: `code_audit`,
`deep_refactor`, `s2_code_check`, `s2_nets_review`, `s2_mass_bug`. Large files sit outside git (`LARGE_FILES.md`).

## 10. `hybrid_gait`, `sim2real-policy`, `sim2real-bench`

**hybrid_gait.** The checkout is `speed-fixes`: `main@73252a6` (20 Nov, F3v9) plus `b467275` (6 Dec leg
curve). Local `main` is 5 commits ahead (`68cb0bb` … `6383842`, 29 Nov composites). The tree has 6 modified and
12 untracked entries, and `runs/` is git-ignored. Its `submission/final.pt` is C_field_s0 (`c6f12bae609a`,
1,548,659 B), while git holds F3v9_vkp_w09 (`19f0cbb82719`). The chat packaged A3_s1 (`87f55c0eee98`) on 21 Nov
(p. 230) and then kept C_field_s0 as the fallback (p. 244–247).

| hybrid_gait part | Files | Size | Owner |
|---|---|---|---|
| `sim/` (identical to 4 other copies, incl. `dark/hybrid_gait/sim`) | 10 | 55.9 KB | D03 |
| `scripts/` | 35 | 122.7 KB | 24 eval/probe D04; 9 export/gait-scan D19; `strip_debug.py` D08; `watch_roundc.py` D09 |
| `results/`; `runs/` | 33; 497 | 188.4 KB; 110.9 MB | D05; `runs/` = 371 json/csv D05, 66 yaml D08, 60 `.pt` (88.0 MB) D19 |
| `candidates/`, `submission/` | 20; 5 | 11.8 MB; 2.9 MB | `.pt` D19; `deploy.yaml`, `agent.yaml`, `MODEL_CARD.md` D08 |
| `tactics/`; `tests/` | 1; 2 | 4.9 KB; 4.0 KB | D19; D16 |
| `README.md`, `summary.md`; Round-C PDF | 2; 1 | 39.6 KB; 9.0 MB | D12; D11 |
| `dark/hybrid_gait/` (tracked in dark) | 180 | 57.9 MB | same split |

**sim2real-policy** holds six RMA policies scored on envsuite v1.2.2, commanded up to 3.5 m/s. Their peaks are
2.95–3.31 m/s, and none passes the full gate. The 18 Nov notes list it as an "earlier line" to archive (p. 198).

| Part | Files | Size | Owner |
|---|---|---|---|
| `xterra_loco/` | 99 | 6.8 MB | D02 assets / D19 tasks |
| `rma6/`, `recipes/`, `warmstarts/` | 48 | 81.1 MB | D19 |
| `models/` | 31 | 6.9 MB | `final.pt` D19; `deploy`/`agent`/`env.yaml`, `spec.json` D08 |
| `results/`; `report/` | 32; 5 | 10.2 MB; 438.9 KB | D05; D11 |
| `scripts/` | 50 | 608.3 KB | 27 eval/viewer D04 (`_actuator.py` D01); 20 training D19; `mjlab/` 3: `train.py` D19, the other 2 D04 |
| `tools/`; `analysis/` | 7; 1 | 62.9 KB; 4.8 KB | D04; D04 (an envsuite policy adapter, not results) |
| licenses; manifests | 6; 3 | | D13; D18 |

**sim2real-bench** (envsuite 1.2.3) is entirely evaluation. It runs a policy in CPU MuJoCo under 44 modelled
real-world factors at 4 strengths, plus all factors combined and a worst-case search. Commit `0b50094` adds the
measured motors (P50 legs, 14 N·m / 34 rad/s wheel). Its `envsuite/` forks `environments/envsuite`. It touches
training only through interfaces: `rewards.py` (the reference reward table), `mjlab_adapter.py` and an rsl_rl
checkpoint loader. Nothing goes to D19. `docs/` (21) is D12, `tests/` (14) is D16. The 18 Nov notes say to
merge it with `environments` (p. 198), and the 20 Nov review covers it (p. 204).

## 11. Carve-out rules beyond the tables

- **GPU_Runner by card prefix:** `train|ftmeas|s2|sai|rma|pulsar|var|final|gaitsearch|smoke|fetch` → D19;
  `test|eval|render|ship` → D04/D05; `check|measure|teammate|gpu` → D09. `results/` follows the card `code`.
- **Weights and sidecars:** every `*.pt` → D19 except the two bench fixtures; `deploy.yaml`, `agent.yaml`,
  `spec.json`, `MODEL_CARD.md` → D08.
- **Tests follow their subject** (8 xfarm tests, `test_module_train.py`, `deep_arch/tests/{s2,s4,training}` → D19).
  `deep/` follows `deep_arch/`; the 5 `sim/` copies share one D03 home; skip `xfarm/runs/*/*/xfarm/starter/`.

## 12. Consequences

- **Route by code, not folder.** Applied as written, names.txt would put two training-only modules in ops, a
  manifest in environments, another project in ops, and a training guard in eval.
- **Most bytes are training.** GPU_Runner training results + release-src (5.6 GB + about 1.4 GB) and xfarm
  runs/experiments (about 1.5 GB). Eval outputs: 301 MB (GPU_Runner), 930.8 MB (xfarm), 13.1 MB (pulsar).
- **Leave the Pi bench `.pt` alone.** A re-export breaks `run.sh`. A's 17.98 ms is quiet-board REAL compute,
  and A is not the current submission.
- **Neither deep copy is complete.** Take `deep_arch` code and re-apply `deep`'s 6 Dec `p50` line.
- **Record hybrid_gait by hash** (`c6f12bae609a`, uncommitted); the branch holds a different policy.
- **D08 needs one D19 module.** Cutting `xfarm/rewards_map.py` breaks `export.py` when `deploy.yaml` has no limits.

## 13. Corrections to D20 membership

| Entry | Problem | Moved to |
|---|---|---|
| `deep_arch/envs/` (D03, "byte-identical") | Identity holds, but it is the S4 uv manifest, not an env; same for `deep/envs/` | D18 |
| `xfarm/xfarm/realism.py`, `randomisation.py` (D09, "eval/realism") | Imported only by `train.py` and tests ("training side") | D19 (agrees with D09; `terrain_set`/`terrain_hf` likewise D19, as in D03) |
| `xfarm/xfarm/{evaluate,evaljob,orgcheck,render}.py` (D09) | Evaluation harness | D04 |
| `xfarm/xfarm/deploy_wrap.py` (D09) | Wraps the exported TorchScript | D08 |
| `xfarm/nan_guard.py` (D04 conv, "stops a bad eval") | Training NaN guard (p. 169) | D19 |
| `GPU_Runner/paramfarm/` (D09), `GPU_Runner/MASTER.md` (D09 conv) | Another project's queue | drop |
| `GPU_Runner/jobs/train-t18-sf-b{1,2,3}.yaml` (D09 conv) | Training job cards | D19 |
| `xfarm-cli` `simulate.py`; `test.py`, `collisions.py`; `ship.py`, `ship_check.py` (D09) | Pi sim; eval; packaging | D07; D04; D13 |
| `xfarm-cli` `train.py`, `train_job.py` (not listed) | Training dispatch | D19 |
| `pulsar-design/REWARDS.md` (D12) | Reward inventory | D15 |
| `pulsar-design/{handoff,notes,sources,tools,pipeline,results}/` (not listed) | Unassigned | per §9 |
| `pulsar-design/experiments/` (D19) | 9 of 19 entries are research or audits | D15 (4), D12 (5) |
| `sim2real-policy/analysis/` (D05) | Policy adapter code | D04 |
| `REWARD_TERMS.md` (conv) | Not loose in ROOT; inside `max_speed_and_reward_pack.zip` (`reward_audit/`); sanitised text is knowledge-file Appendix B | D15 |
| `policy_pi_bench2/*.pt` | Duplicates D07's entry | D07 |
| `ops_kit/rewards/` | Analysis plus reward code | D15 + D19 |

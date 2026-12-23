# D19 TLDR — excluded training-only material

Source: `D19_excluded_training_writeup.md`. D19 records exclusions; it is not content, and its patterns
are both too narrow and too wide. 1,286 weight files (5,669.5 MB, 5.5 GiB) match no D19 pattern. Several
listed entries are not training. `*/submission/*.pt` matches the shipped policy, which must still ship
(final format TorchScript `.pt` + `deploy.yaml`); only its description is excluded.

MB = 2^20 B. Files exclude `.git`, `__pycache__` and `.DS_Store`. Hashes are SHA-256/12. Globs are counted
one level deep and at any depth (venvs skipped). Workspace: 1,938 weight files, 8,737 MB (1,924 `.pt`,
6 `.pth`, 8 `.onnx`). Nothing was run.

## Explicit entries

All exist except a root `TRAINING_PLAYBOOK.md`.

| Entry | `du -sh` | Files | `.pt` | What it is |
|---|---|---|---|---|
| `HIM-PPO/` | 16K | 3 | 0 | xfarm experiment: PPO, asymmetric critic, HIM-inspired aux losses, 360-D history; 5,000 it × 4,096 envs |
| `deep_arch/policies/` | 16M | 26 | 6 (5 unique) | Pulsar S3-off DAgger exports (6 Dec), 2,834,919 B each; stage1E = stateless gallop (`4cec3bb07c76`) |
| `deep_arch/deep/training/` | 348K | 48 | 0 | Pulsar S2 world-guesser trainer + `job/` scheduler; 6 files differ from `deep/`, plus `speed_options.py` |
| `deepak_HIM-PPO/` | 12M (`.git` 5.7M) | 5 | 1 | 1 commit (12 Nov); README is the title only; a submission (`36b8fb989a60`), wheel-roll + trot; no training code |
| `dark-alt/` | 66M (`.git` 29M) | 25 | 4 | 1 commit (9 Nov); GRU DAgger student (600 obs), teacher `teacher_v6C.pt`; `training/fast_aux/` |
| `policies/` | 33M | 15 | 4 (+`.before_noyaw`) | RARL `MODEL_A` / `MODEL_B`, `V4_B1`, `pulsar_s3off_stage1f` |
| `swarming_bots/` | 21M (`.git` 6.9M) | 5 | 2 | 1 commit (3 Dec); 6 sub-nets + switch in one TorchScript, 360 obs; `30d4af60de99` |
| `quadruped-1106-submission/training_code/` | 18M | 177 | 4 | Job 1106 bundle: `sprint/` (PPO, distillation, 14.6 MB), recorders, envsuite 1.2.2 |
| `train_fast/training/` | 43M | 191 | 5 | Round-6 `dhav-r6-s-f12` CPG speed run `20261115-222105`, best iteration 1600 |
| `train_bench/` | 96K | 0 | 0 | **Empty, 0 commits** ("Delete or fill", p. 198) |
| `training-runs/` | 87M (all `.git`) | 1 | 0 checked out | Branch `1151` speedv7b 2,600–4,600 and `1154` speedv8 3,650–5,650: 19 files, 5 `model_*.pt`, ~71 MB each; RecurrentFull, 16,384 envs |
| `walkthrough/dummy-policy/` | 16K | 4 | 2 | **44-byte text fakes**, `xterra ship check` fixture |
| `kaggle_xterra_unified_slip_ppo/` | 6.2M | 34 | 0 (SB3 `.zip`) | SB3 PPO teacher/student on **Go1-wheeled**, 1 Nov; not DHAV |
| `emin_job-/experiments/` | 60M | 512 | 6 (1 unique) | 6 round-6 jobs, 16,000 envs, ≤1,500 it; warm start `r8_1000.pt` (`5260d8b9ce17`, 9,186,741 B) |
| `pulsar-design/policies/` | 1.4M | 4 | 1 | `sia_1106/final.pt` `f68e96c9c58a`; deploy files ±45 vs ±40 wheel |
| `pulsar-design/experiments/` | 196M | 1,548 | 0 | 19 entries; `s2_round2` 150 MB, 634 CSV; reviews, literature, audit |
| `light-matter/**/training_envs/train_*.py` | 755,791 B | 24 | 0 | 12 per bundle, 11 identical pairs; `train_sf.py` 138,791 vs 139,378 B; other 76 files per dir uncovered |
| `TRAINING_PLAYBOOK.md` | 5,617 B | 1 | 0 | Only `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/` (62 lines, 6 Dec) + zip |
| `FINAL_V3_*.zip` | 1.3G | 1 | 6 inside | 3,854 entries, 1,374,431,503 B uncompressed |
| `V1.zip` | 1.4M | 1 | 1 inside | 17 entries (15 Nov): `final.pt` 1,566,382 B + sim2sim eval JSON/logs |
| `xfarm-*.patch` / `-patches.tgz` / `xfarm-v0.2.1/` | 16K / 28K / 96K | 1 / 1 / 2 | 0 | Farm infrastructure patches |

## Globs

`dark/submission/final.pt` (`43eb9758ef52`, 3,970,560 B, `93fb117`, 4 Dec) is the current ship.

| Pattern | One level | Any depth |
|---|---|---|
| `*/train/` | `Aux-PPO` (116K, 10, 0), `draco-multi-teacher` (38M, 103, 6) | 16 dirs, 502 files, 1,371 MB, 158 `.pt` (+11 `xfarm/runs`, +3 `GPU_Runner/results`) |
| `*/training/` | `dark-alt` (25M, 19, 2), `part_train` (2.7M, 127, 0), `train_fast` | 23 dirs, 1,803 files, 136 MB, 12 `.pt` (9 `GPU_Runner/release-src`) |
| `*/checkpoints/` | RMA (15M, 7, 3), part_train (35M, 4, 4), stage2-policy (24K, 6 metric JSON, **0**), thou_shall_move_laterally (34M, 5, 5) | 30 dirs, 888 files, 1,320 MB, 367 `.pt` (5 `emin_job-`, 10 `GPU_Runner`) |
| `*/weights/` | `draco` (30M, 6, 6) | 2 dirs, 8 files, 55 MB |
| `*/submission/*.pt` | 17 files (14 unique), 10 repos | 59 files (21 unique) |
| `*/policies/*.pt` | **0** | `**/policies/**/*.pt`: 28 (24 unique): deep_arch 6, policies 4, pulsar-design 1, saipipeline1 5, him-policies 2, dark/hybrid_gait 10 |

## Totals

The baseline run's `train/` and `out/train/` are byte-identical, 538 MB each.

| Set | Files | Size | `.pt` |
|---|---|---|---|
| Explicit, on disk with `.git` | — | 1,891,232 KiB ≈ 1.80 GiB (`.git` 131,600 KiB) | — |
| Explicit, without `.git` / without the zip | 2,633 / 2,632 | 1,711.7 / 427.5 MB | 35 |
| Explicit + one-level globs | 2,915 | 1,933.3 MB | 73 |
| Explicit + any-depth globs | 5,592 | 4,804.0 MB | 638 |

| Not matched by any D19 pattern | `.pt` | MB | Claimed now by |
|---|---|---|---|
| `GPU_Runner/results/` / `release-src/` | 724 / 266 | 3,774.4 / 1,095.4 | D20, D05 conv |
| `hybrid_gait/runs/`; `dark-horse/r2, r6, r8, lc5` | 60; 49 | 88.1; 105.0 | D20 / D05 conv; D02 |
| `xfarm` (non-`train/`); `sim2real-policy/{warmstarts,models}` | 22; 18 | 82.4 +; 81.1 + | D20 |
| `*/candidates/`, `dark/hybrid_gait`; `deep{,_arch}/tests/golden` fixtures | 39; 24 | — | none |
| `emin_job-/results` (non-`checkpoints/`); others | 10; 74 | 51.2; — | none; various |

## Archives and patches

| Item | Finding |
|---|---|
| FINAL_V3 zip (1.25 GiB) | `.npz` 1,236 MB (3,193, `diag/out`) = 94 %; `.pt` 44.6 MB (6, 4 unique: `policy/final.pt` `7b07433f99f5` = light-matter, + `diag/v4_candidate`); STL 16.4 MB; `.py` 3.4 MB. All 3,656 paths are in `light-matter/`, which has 365 more files, 17 changed (`HIL_PIPELINE_AUDIT.md` 4,882 → 17,246 B): superseded 5 Dec snapshot. Training part `training_envs` 5.1 MB per bundle; rest in D04 and `final_v3_nontrain/`. Any-depth adds `FINAL_V3_ORIG_STAIR_DIAGNOSTIC_BUNDLE.zip` (158 entries, 26.6 MB, 2 `.pt`), unlisted. |
| `0001-remote-ship-code-as-wheels…` `b706ca0a370e`, `54830bb`; `0002-release-v0.2.1` `cfd3b6b561cc`, `908138a` (3 Nov 22:47) | New `codepack.py` wheels for Kaggle/Colab/PARAM (no GitHub token); skips busy Kaggle accounts (2 GPU sessions); 16 files. Then 0.2.0 → 0.2.1. |
| `xfarm-0001-publish-sync.patch` `84f6fe52a12b`, `783487f` + `342c099` (4 Nov 03:43) | `publish.py` syncs with origin, retries rejected pushes, never forces; test + README. Same bytes as D10's `lb_patches.tgz` copy. |
| Status | Tgz = `xfarm-v0.2.1/`. All applied (`bbf52a2`, `f43486d`, `15d6937`, tag `v0.2.1`); xfarm now 2.0.0, 88 commits; "doesn't touch the HIM files" (p. 66). |

## Carve-outs inside excluded trees

| Path | Owner |
|---|---|
| `kaggle_.../eval_summary.json` (12,763 B): 5 cases × 8 episodes (cruise 0.6, fast 1.0, dash 1.5, low-µ 0.6 at friction 0.4, push 0.6), 0 falls, 12 s survival, **Go1**. `go1rl/{env,wheeled_env}.py`, `models/*.xml`, `evaluate.py` = `go1_velocity_rl`; `unified_slip_env.py` unique | D05 labelled Go1; already D02–D04; D03 |
| 4 MODEL_CARDs; 33 `deploy*.yaml`, 80 `agent`/`env.yaml` (MODEL_A/B and `swarming_bots` share `16690f74bcf8`) | D08 |
| `dark-alt/README.md` table; RARL `README.txt` | D05 / D07 |
| Recorder trio ×8 (`eval_policy`, `_actuator` = `dark/scripts`; `sim2sim` ×7 = `53534eb5ee3e` adds `--go-at/--arm-at/--arm-speed/--wheel-friction`) | D04 / D01 (via `**/scripts/`) |
| `farm_suite/` (99 files, envsuite 1.2.2); `actuator_p50.py` (= D01 `56a2046f032f`); `rlpkg/.../robot.xml` (`f53cb52e2929`, 17 STLs, unhashed by D02); terrain files | D03 / D01 / D02 / D03 |
| `pulsar-design/experiments`: `s4_policy_review` (53), `s3_literature`, `s2_*research`, `code_audit` notes (357 files), `s2_mass_bug` (10,624 / 30,034 = 35.4 % wrong mass; median 1.74e5 kg, max 3.23e18 kg) | D11 / D15 / D12 |
| `walkthrough/dummy-policy/`; a3ba `eval-*` ≈470 MB; `xfarm/starter` 109 MB | D16; D05; D02–D13 |
| `MUJOCO_LOG.TXT` ×14 (xfarm 7, GPU_Runner 6, train_fast 1): attaching `dhav1w`, the mjlab scene keeps 0.002 s (MJCF 0.0005), Euler 0 (RK4 1), pyramidal 0 (elliptic 1), `impratio` 1 (100) | D03 / D02 |

Neither latency claim came from a rig run, so no RIG part reached a simulated robot.

| Source | Claim | Label |
|---|---|---|
| `swarming_bots/MODEL_CARD.md` | mean 0.41 ms, p99 0.66 ms; "about 4 ms p99 on Pi 4B" | x86 compute, neither REAL nor MODEL; Pi figure is a 6× estimate |
| `policies/dhav_hy_rarl/README.txt` | p99 4.35 ms (A), 4.54 ms (B) | Lump; REAL compute if Pi-measured; no I/O, MODEL or RIG split |

## Overlaps

| With | Finding |
|---|---|
| D10 | xfarm patches: infrastructure, applied, duplicated in `lb_patches.tgz` → **D10 owns all three** |
| D02 / D13 | p. 198 lists 5 repos (incl. `sim2real-policy`) as "Earlier lines … archive", not "training-only" |
| D02 | `**/xterra_loco/mjlab/{tasks,rl}/`: 76 each (tasks ≈29.3 MB; 57 each under GPU_Runner); assigned to D19, unlisted |
| D05 / D16 / D20 | a3ba `train/` (90 MB, 10 `model_*.pt`) → D19, `eval-*` → D05; `deep/tests/training` (9), `deep_arch/tests/training` (11) → D19; D20's split needs §6 carve-outs |

| Repo | Size / files / `.pt` | Unassigned training-only parts |
|---|---|---|
| `himloco-train/` | 34M / 109 / 1 | `scripts/` (16), `notebooks/`, `submission/`, `GPU_TRAINING_README.md`, `algorithms/him_ppo.py`; `mdp/` empty |
| `RMA/` | 38M / 118 / 3 | `checkpoints/`, `scripts/` (15), `train_rma4*.sh`, `play_rma4.sh` |
| `him-policies/` | 11M / 30 / 2 | `code/`, `policies/`; `results/` (3) unclaimed → D05 |
| `sim2real-policy/` | 193M / 285 / 18 | `rma6/`, `recipes/`, `warmstarts/` (12, 81 MB), `models/` (6) |

## Conv-named artefacts

| Entry | In ROOT? | Detail (conv log page) |
|---|---|---|
| `HIM-PPO`, `xfarm/him_ppo.py`, `experiments/him-ppo/config.yaml` | yes | `him_ppo.py` 5,890 B; config `71fd0511ae48`, root copy differs; first run 30 min, 1 GPU-hour (p. 66–68, 75) |
| `policy.py` / `experiments/my-idea/config.yaml` | 139 / **no** | 93 hooks, **30 `envsuite` eval loaders**, 16 other (p. 109) / onboarding placeholder (p. 30) |
| `rewards.py` / `_rewards.py` / `rewards_map.py` | 183 (+4 links) / 140 / 11 | 133 `mdp`, 20 other, **30 `envsuite`** eval; `_rewards.py` = one sim2sim analysis file `cdf0c4ac5bdd`; `rewards_map.py` 9,095 B (p. 121, 203, 217, 222) |
| `examples/zero_policy.py` | 4 | `44955c7540d4`, null policy for `envsuite run` (p. 26) |
| `final.pt` / `final_weights.pt` / `policy.pt` / `warm.pt` | 415 / 152 / 20 / 31 | p. 63 / 247 / 58 / 203; p. 247: `hybrid_gait/submission` weights take 420 inputs vs 360 |
| `model_0.pt` … `model_499.pt` | partly | ×7 / ×11; baseline has 62 (0–2049); A3_s1 raw `model_499.pt` **absent** (p. 91, 233, 235) |
| a3ba run; `train/health.json` | yes; 6 | 1.0 GiB, 1,772 files, 13 `.pt`, `policy/{final,policy}.pt` + `.onnx`; 300 of 5,000 it, 4,096 envs, 1,827.9 s, `tracking_share` 0.90. `health.json`: 5 xfarm, 1 GPU_Runner (p. 75, 82) |
| `hybrid_gait/candidates/F3v7/final.pt` | yes | 1,542,587 B, `a5f25738246c` (p. 200–236) |
| `handwritten_layer.py` | 4 | `182c3b6e363e` (72 lines) / `243c6e23600e` (85); **deploy-time** TorchScript layer: heading hold, cap 6.5, guards (p. 224, 231) |
| `train()` hook | yes | Default rsl_rl `learn()`; else `configure_env` / `configure_agent` / `make_policy`; v1.2.1 patch 0003 (`APPLY.md` l. 18), live `train.py:320` (p. 109–110) |
| Budgets (plans) | — | 15 min (p. 67); 30 min ≈45 with eval (p. 68, 75); 50 it ≈1 h (p. 168); 2,000 × 4,096 ≈4–7 h (p. 136–137, 168); HIM 5,000 it / 10 GPU-h |

## D19 membership corrections

| Entry | Moved to |
|---|---|
| `TRAINING_PLAYBOOK.md` path → light-matter copy | D19 |
| xfarm patches; `FINAL_V3_*.zip` (+ diagnostic zip) | D10 (zip weights / `training_envs` stay) |
| `V1.zip` eval output; `eval_summary.json` (labelled Go1) | D05 |
| `walkthrough/dummy-policy/` / `train_bench/` | D16 / delete row |
| `*/policies/*.pt`; `my-idea`; conv repos line | `**/policies/**/*.pt` (28); drop; reword |
| `zero_policy.py` / `_rewards.py` / `handwritten_layer.py`; envsuite `rewards.py`, `policy.py` | D04 / D20 / D08; D03 / D04 |
| `pulsar-design/experiments` reviews, literature, audit, mass bug | D11 / D15 / D12 |
| Add `emin_job-/results/` (272M, 226 files, 80 `.pt`), `train_fast/policy/final.pt`, `quadruped-1106-submission/final.pt`, `**/xterra_loco/mjlab/{tasks,rl}/`, `xfarm/runs/*/*/train/`, `deep{,_arch}/tests/training/`, 1,286 unmatched weights | D19 |

# D19 — Excluded: policy-training-only (reference only, not included content)

This division is a record of what the non-training report leaves out and why. It is not content.
Every explicit D19 path exists except a root `TRAINING_PLAYBOOK.md`. The most important caveat:
the D19 patterns are both too narrow and too wide. 1,286 weight files (5.5 GiB) sit outside every
D19 pattern, mostly under `GPU_Runner/`. Several listed entries are not training at all: the
FINAL_V3 zip is 94 % bench diagnostics, the xfarm patches are farm infrastructure, and
`handwritten_layer.py` is deploy-time logic. `*/submission/*.pt` also matches the shipped policy.

## 1. Method

- Size: `du -sh`, `.git` included (git repos noted). Files: regular files, excluding `.git`,
  `__pycache__` and `.DS_Store`. `.pt`: files named `*.pt`. Hashes: SHA-256, first 12 hex characters.
  MB means 2^20 bytes (du's `M`); exact sizes are given in B.
- names.txt writes the globs as `*/x/`. Both readings are counted: one level below ROOT, and any depth
  (`**/x/`, with venvs and `site-packages` skipped).
- Workspace baseline, venvs excluded: 1,938 weight files, 8,737 MB (1,924 `.pt`, 6 `.pth`, 8 `.onnx`).
- Conv pages refer to `/tmp/xterra_text/conv_log.txt`.

## 2. Explicit entries

| Entry | `du -sh` | Files | `.pt` | What it is |
|---|---|---|---|---|
| `HIM-PPO/` | 16K | 3 | 0 | xfarm experiment folder (`README.md`, `config.yaml`, `policy.py`): PPO, asymmetric critic, HIM-inspired auxiliary losses on a 360-D history. Designed for 5,000 iterations × 4,096 envs. |
| `deep_arch/policies/` | 16M | 26 | 6 (5 unique) | Pulsar S3-off DAgger student exports (6 Dec archive), `final.pt` 2,834,919 B each. `stage1E_best_2026-12-06/exported_policy/final.pt` = `s3off_stateless_gallop_dagger/final.pt` (`4cec3bb07c76`). |
| `deep_arch/deep/training/` | 348K | 48 | 0 | Trainer for the Pulsar S2 "world guesser" prediction models, plus GPU job scheduler (`job/`). Differs from `deep/deep/training/` in 6 files plus an extra `speed_options.py`. |
| `deepak_HIM-PPO/` | 12M (`.git` 5.7M) | 5 | 1 | Git repo, 1 commit (12 Nov). README is the title `# HIM-PPO` only. Holds a submission, not training code: `final.pt` (`36b8fb989a60`), yaml files, and a MODEL_CARD for a wheel-roll + trot hybrid. |
| `dark-alt/` | 66M (`.git` 29M) | 25 | 4 | Git repo, 1 commit (9 Nov). Alternative policy: a GRU DAgger student (600 obs), trained from the main submission against teacher `teacher_v6C.pt`. Includes the `training/fast_aux/` trainer. |
| `policies/` | 33M | 15 | 4 (+1 `final.pt.before_noyaw`) | Exports: RARL `MODEL_A` / `MODEL_B`, `V4_B1`, `pulsar_s3off_stage1f`. |
| `swarming_bots/` | 21M (`.git` 6.9M) | 5 | 2 | Git repo, 1 commit (3 Dec). One TorchScript file holding six sub-networks and the switch between them, 360 obs. `final.pt` `30d4af60de99`. |
| `quadruped-1106-submission/training_code/` | 18M | 177 | 4 | "Single-network training bundle" for job 1106: `sprint/` (PPO, distillation, 14.6 MB). Also contains `scripts/` recorders and `farm_suite/` (envsuite 1.2.2); see §6. |
| `train_fast/training/` | 43M | 191 | 5 | Round-6 `dhav-r6-s-f12` CPG speed run `20261115-222105`, best at iteration 1600. Includes source, run outputs and training plots. |
| `train_bench/` | 96K | 0 | 0 | Clone of `energy-dust/train_bench` with **no commits**. Chat review: "Empty — Delete or fill" (conv log p. 198). |
| `training-runs/` | 87M (all `.git`) | 1 | 0 checked out | Private repo. Only the README is checked out. Branch `1151` (`speedv7b`, steps 2,600–4,600) and branch `1154` (`speedv8`, steps 3,650–5,650) each hold 19 files, including 5 `model_*.pt` (~71 MB per branch). Recurrent `Mjlab-Velocity-RecurrentFull`, 16,384 envs. |
| `walkthrough/dummy-policy/` | 16K | 4 | 2 | **Not a policy.** Each 44-byte `final.pt` is the text "dummy final.pt — not a TorchScript policy". A fixture for `xterra ship check` / test / simulate. |
| `kaggle_xterra_unified_slip_ppo/` | 6.2M | 34 | 0 | Kaggle output of an SB3 PPO teacher/student on **Go1-wheeled** ("unified slip", CTS), 1 Nov. Checkpoints are SB3 `.zip`. Not DHAV. |
| `emin_job-/experiments/` | 60M | 512 | 6 (1 unique) | Six round-6 xfarm experiments (16,000 envs, ≤1,500 PPO iterations). Every warm start is the same `r8_1000.pt` (`5260d8b9ce17`, 9,186,741 B; same bytes in `train_fast`). |
| `pulsar-design/policies/` | 1.4M | 4 | 1 | `sia_1106/final.pt` (`f68e96c9c58a`). Two deploy files differing only in the wheel limit (±45 vs ±40). `submission_2026-11-08/deploy.yaml`. |
| `pulsar-design/experiments/` | 196M | 1,548 | 0 | 19 entries: S2 dataset analysis (`s2_round2_2026-11-27`: 150 MB, 634 CSV), reviews, literature, a code-audit snapshot. Little of it is weights or a trainer; see §6. |
| `light-matter/**/training_envs/train_*.py` | 755,791 B | 24 | 0 | 12 trainers per FINAL_V3 bundle. 11 pairs are byte-identical; `train_sf.py` differs (138,791 vs 139,378 B). The other 76 files in each `training_envs/` are not covered (see §6). |
| `TRAINING_PLAYBOOK.md` | 5,617 B | 1 | 0 | **Not at ROOT.** The only copy is `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/TRAINING_PLAYBOOK.md` (62 lines, 6 Dec), plus one inside the FINAL_V3 zip. It records the training lineage of each expert in V3 `final.pt`. |
| `FINAL_V3_*.zip` | 1.3G | 1 | 6 inside | `FINAL_V3_ORIG_STAIR_V2_REAUDIT_20261205.zip`, 3,854 entries, 1,374,431,503 B uncompressed; see §4. |
| `V1.zip` | 1.4M | 1 | 1 inside | 17 entries (15 Nov): one export (`final.pt` 1,566,382 B, deploy/agent yaml) plus sim2sim eval output (`baseline`, `climb`, `probes`, `launch` JSON/logs). No training code. |
| `xfarm-*.patch` | 16K | 1 | 0 | `xfarm-0001-publish-sync.patch`; see §4. |
| `xfarm-v0.2.1-patches.tgz` | 28K | 1 | 0 | Two patches; see §4. |
| `xfarm-v0.2.1/` | 96K | 2 | 0 | The same two patches, extracted. |

Descriptions come from each tree's README or model card. None of the excluded code or policies was run.

## 3. Glob patterns

| Pattern | One level below ROOT | Any depth |
|---|---|---|
| `*/train/` | 2 dirs: `Aux-PPO/train` (116K, 10 files, 0 `.pt`), `draco-multi-teacher/train` (38M, 103, 6) | 16 dirs, 502 files, 1,371 MB, 158 `.pt`. Adds 11 under `xfarm/runs/` and 3 under `GPU_Runner/results`. |
| `*/training/` | 3: `dark-alt/training` (25M, 19, 2), `part_train/training` (2.7M, 127, 0), `train_fast/training` | 23 dirs, 1,803 files, 136 MB, 12 `.pt`. Adds `dark/sf28_full/training`, `dark/hybrid_gait/superspeed/training`, `dark/gear_composite/scripts/training`, 9 `GPU_Runner/release-src/ftmeas-*/training`, `deep{,_arch}/deep/training`, `deep{,_arch}/tests/training`, the `pulsar-design` code-audit copy, and 3 empty `ops_kit/runs/org_shadow/...` dirs. |
| `*/checkpoints/` | 4: `RMA` (15M, 7, 3), `part_train` (35M, 4, 4), `stage2-policy` (24K, 6, **0**), `thou_shall_move_laterally` (34M, 5, 5) | 30 dirs, 888 files, 1,320 MB, 367 `.pt`. Adds 5 `emin_job-/results/round6/*`, 10 `GPU_Runner/results` runs, `dark{,-horse}/aux_ppo`, `dark/sf28_full/training`, 3 under `submit/code`, `kaggle_...`, 2 `go1_velocity_rl` (SB3), and 2 empty `ops_kit` dirs. |
| `*/weights/` | 1: `draco/weights` (30M, 6, 6) | 2 dirs, 8 files, 55 MB. Adds `dark-alt/training/weights`. |
| `*/submission/*.pt` | 17 files (14 unique) in 10 repos | 59 files (21 unique) |
| `*/policies/*.pt` | **0**. The weights sit one level deeper. | `**/policies/**/*.pt`: 28 files (24 unique). In `deep_arch` 6, `policies` 4, `pulsar-design` 1, `saipipeline1` 5, `him-policies` 2, `dark/hybrid_gait/{,superspeed/}policies` 10. |

- `stage2-policy/checkpoints/` holds six estimator metric JSONs and no weights.
- The baseline run keeps `train/` and `out/train/` byte-identical: `diff -rq` is empty, but they are
  separate inodes, 538 MB each.
- `*/submission/*.pt` catches `dark/submission/final.pt` (`43eb9758ef52`, 3,970,560 B, commit `93fb117`,
  4 Dec), the current ship. The organiser's final format is TorchScript `.pt` + `deploy.yaml`
  (`discord_summary.txt` §3). Exclusion here means "not described as content", not "left out of the
  submission" (D13).

## 4. Archives and patches: what they actually hold

**FINAL_V3 zip.** By bytes, the zip is 1,236 MB of `.npz` (3,193 files, all under `diag/out`, i.e.
bench diagnostics), 44.6 MB of `.pt` (6 files, 4 unique), 16.4 MB of STL and 3.4 MB of `.py`. It
packs `FINAL_V3_ORIG_STAIR_BUNDLE/` and `FINAL_V3_ORIG_STAIR_V2_BUNDLE/`. The two `policy/final.pt`
copies are one file (`7b07433f99f5`, the same as `light-matter/.../policy/final.pt`); the other unique
pair is `diag/v4_candidate/`. Every one of its 3,656 file
paths also exists under `light-matter/`. The extracted trees have 365 more files and 17 larger or
changed ones (e.g. `HIL_PIPELINE_AUDIT.md`, 4,882 → 17,246 B). So the zip is a superseded 5 Dec
snapshot, and its training part is small (`code/training_envs`, 5.1 MB per bundle, and
`training_configs/`). Its non-training parts are already claimed in two places: D04 lists
`light-matter/FINAL_V3_*/{official_bench_package,s2r_bench,diag}`, and
`_whatsapp_xterra_extract/final_v3_nontrain/` ("no weights / `train_*`") holds the same material.

Read at any depth, `FINAL_V3_*.zip` also matches `light-matter/FINAL_V3_ORIG_STAIR_DIAGNOSTIC_BUNDLE.zip`
(158 entries, 26.6 MB: `code/`, bench package, `policy/` with 2 `.pt`). No division lists it.

**xfarm patches.** None of them touches training, rewards or the PPO runner:

| File | Hash | Commit (date) | Changes |
|---|---|---|---|
| `xfarm-v0.2.1/0001-remote-ship-code-as-wheels-no-GitHub-on-Kaggle-Colab.patch` | `b706ca0a370e` | `54830bb` (3 Nov 22:47) | New `xfarm/codepack.py`: envsuite and xfarm are built into wheels for Kaggle/Colab/PARAM, so no GitHub token is needed. Busy Kaggle accounts (2 GPU sessions) are skipped. Also `runners/*`, `worker.py`, `doctor.py`, `templates/bootstrap.py`, tests, docs. 16 files. |
| `xfarm-v0.2.1/0002-release-v0.2.1.patch` | `cfd3b6b561cc` | `908138a` (3 Nov 22:47) | Version 0.2.0 → 0.2.1 in `pyproject.toml`, `uv.lock`, `__init__.py` |
| `xfarm-0001-publish-sync.patch` | `84f6fe52a12b` | `783487f` + `342c099` (4 Nov 03:43) | `publish.py`: sync with origin before copying, retry rejected pushes, never force. `tests/test_publish_sync.py`. README lifecycle section. |

`xfarm-v0.2.1-patches.tgz` contains exactly the two files in `xfarm-v0.2.1/`, with the same hashes.
`xfarm-0001-publish-sync.patch` is byte-identical to the copy inside D10's `lb_patches.tgz`. All three
are already applied in `xfarm/`: commits `bbf52a2`, `f43486d`, `15d6937`, tag `v0.2.1`; the clone is
now at version 2.0.0, 88 commits. The chat applied the tgz before the first HIM-PPO run and noted
"It doesn't touch the HIM files" (conv log p. 66).

## 5. Totals

| Set | Files | Size | `.pt` |
|---|---|---|---|
| Explicit entries, on disk with `.git` | — | 1,891,232 KiB (≈1.80 GiB), of which `.git` 131,600 KiB | — |
| Explicit entries, file bytes without `.git` | 2,633 | 1,711.7 MB | 35 |
| … without the FINAL_V3 zip | 2,632 | 427.5 MB | 35 |
| Explicit + one-level globs (union) | 2,915 | 1,933.3 MB | 73 |
| Explicit + any-depth globs (union) | 5,592 | 4,804.0 MB | 638 |

Even under the any-depth reading, 1,286 of the 1,924 `.pt` files (5,669.5 MB) match no D19 pattern:

| Location | `.pt` | MB | Claimed now by |
|---|---|---|---|
| `GPU_Runner/results/` | 724 | 3,774.4 | D20 (`GPU_Runner/`), D05 conv (`results/xterra_50*`) |
| `GPU_Runner/release-src/` | 266 | 1,095.4 | D20 |
| `hybrid_gait/runs/` | 60 | 88.1 | D20 conv / D05 conv summaries |
| `xfarm/experiments/` + `xfarm/runs/` (non-`train/`) | 22 | 82.4 + | D20 (`xfarm/`) |
| `sim2real-policy/warmstarts` + `models` | 18 | 81.1 + | D20 conv |
| `dark-horse/r2`, `r6`, `r8`, `lc5` | 49 | 105.0 | D02 (tree) |
| `part_train/candidates`, `hybrid_gait/candidates`, `dark/hybrid_gait` | 39 | — | none |
| `deep/tests/golden`, `deep_arch/tests/golden` | 24 | — | none (golden S2-model and training-checkpoint test fixtures) |
| `emin_job-/results` (non-`checkpoints/`) | 10 | 51.2 (all `.pt`) | none |
| others (light-matter, draco-multi-teacher, Aux-PPO, h100_results, …) | 74 | — | various |

## 6. Non-training content inside excluded trees

| Path | What it is | Owner |
|---|---|---|
| `kaggle_xterra_unified_slip_ppo/eval_summary.json` (12,763 B) | 5 cases × 8 episodes (cruise 0.6, fast 1.0, dash 1.5, low-µ 0.6 at friction 0.4, push 0.6); 0 falls, 12 s survival each. **Go1-wheeled, not DHAV.** | D05 only if labelled as Go1 |
| `kaggle_.../go1rl/{env,wheeled_env}.py`, `models/*.xml`, `scripts/evaluate.py` | Byte-identical to `go1_velocity_rl/` | Already D02/D03/D04 |
| `kaggle_.../go1rl/unified_slip_env.py` | Go1 slip env, not in `go1_velocity_rl/` | D03 (Go1, not DHAV) |
| `swarming_bots/MODEL_CARD.md`, `policies/dhav_hy_rarl/MODEL_{A,B}/MODEL_CARD.md`, `deepak_HIM-PPO/submission/MODEL_CARD.md` | Model cards | D08 |
| 33 `deploy*.yaml`, 80 `agent.yaml` / `env.yaml` in D19 trees | Deploy contracts. `MODEL_A`, `MODEL_B` and `swarming_bots` share one `deploy.yaml` (`16690f74bcf8`). | D08 (`**/deploy.yaml` already claims them) |
| `dark-alt/README.md` table, `policies/dhav_hy_rarl/README.txt` | Sim results; the RARL file also has Pi latency claims | D05 / D07 |
| `quadruped-1106-submission/training_code/scripts/{eval_policy_dhav1w,sim2sim_mujoco_dhav1w,_actuator}.py` and the same trio in `train_fast/.../dark/scripts/` and `emin_job-/experiments/*/dark/scripts/` (8 copies of each) | Eval recorders. `eval_policy` and `_actuator` match `dark/scripts`. 7 of the 8 `sim2sim` copies (`53534eb5ee3e`) are a variant that adds `--go-at`, `--arm-at`, `--arm-speed`, `--wheel-friction`. | Already D04 / D01 via `**/scripts/` |
| `quadruped-1106-submission/training_code/farm_suite/` (99 files) | envsuite 1.2.2 copy (no `docs/`, `examples/`, `tests/`) | D03 (twin of `saipipeline1/farm_suite/`) |
| `light-matter/**/training_envs/actuator_p50.py` | Byte-identical to D01's `dark/sf28_full/training/unified_p50/actuator_p50.py` (`56a2046f032f`) | D01 note |
| `light-matter/**/training_envs/rlpkg/mjlab/assets/robot/` | A DHAV MJCF renamed `robot.xml` (`f53cb52e2929`), with 17 STLs and `robot_constants.py`. D02 does not hash it. | D02 |
| `light-matter/**/training_envs/.../terrains/drop_terrain.py`, `mdp/terrain_hf.py` | Terrain generators | D03 |
| `pulsar-design/experiments/s4_policy_review_2026-11-29/` (53 files) | Reviews of every team repo, plus S4 literature | D11 (reviews), D15 (`literature/`) |
| `pulsar-design/experiments/s3_literature_2026-11-26/`, `s2_design_research_2026-11-24/`, `s2_generalisation_research_2026-11-26/` | Literature and design research | D15 / D12 |
| `pulsar-design/experiments/code_audit_2026-11-28/` (357 files) | Audit notes plus a `tree/deep` code snapshot | D12 (notes). The snapshot stays excluded. |
| `pulsar-design/experiments/s2_mass_bug_2026-11-28/result.txt` | Data check: 10,624 of 30,034 S2 episodes (35.4 %) have a wrong mass (median 1.74e5 kg, max 3.23e18 kg) | D12 finding (sim/data bug) |
| `walkthrough/dummy-policy/` | Ship-check fixture | D16 |
| `xfarm/runs/him-ppo/20261103-182909-him-ppo-a3ba/eval-*` (≈470 MB), `xfarm/starter` (109 MB) | Suite results; a copy of the starter assets | D05 / D02–D13 |
| `MUJOCO_LOG.TXT` (14 copies: xfarm 7, GPU_Runner 6, train_fast 1) | Every copy logs an attach conflict when `dhav1w` is attached to the mjlab scene, and the scene's values win. Timestep 0.002 vs the MJCF's 0.0005. Integrator Euler (0) vs RK4 (1). Cone pyramidal (0) vs elliptic (1). `impratio` 1 vs 100. | D03 / D02 (D02 §2: scenes that *include* `dhav1w.xml` inherit 2 kHz; the mjlab scene *attaches* it and keeps its own values) |

Latency claims found in excluded trees, which D07/D08 must label:

- `swarming_bots/MODEL_CARD.md` gives mean 0.41 ms and p99 0.66 ms. This is policy compute on x86, so it
  is neither REAL nor MODEL. The "about 4 ms p99 on a Raspberry Pi 4B" is a 6× scaling estimate, not a
  Pi measurement.
- `policies/dhav_hy_rarl/README.txt` gives "Pi 4B inference latency" p99 4.35 ms (MODEL_A) and 4.54 ms
  (MODEL_B). These are lump numbers. If they were measured on the Pi they are REAL policy compute, but
  the source gives no Pi I/O, MODEL or RIG split.
- Neither claim came from a rig run, so no RIG part reached a simulated robot.

## 7. Overlaps with other divisions

- **D10 vs D19, xfarm patches.** D10 lists `xfarm-v0.2.1-patches.tgz` (conv) beside the other patch
  packs; D19 lists the tgz, `xfarm-*.patch` and `xfarm-v0.2.1/`. The content is farm infrastructure
  (§4), already applied, and duplicated inside `lb_patches.tgz`. **D10 owns all three.**
- **D02 / D13 vs chat "training-only" repos.** names.txt says the chat named
  `him-policies, deepak_him-ppo, rma, himloco-train` as training-only. Conv log p. 198 actually lists
  five repos, `sim2real-policy` included, under "Earlier lines". Its action column says
  "deepak_him-ppo README is a title only; archive the rest". So the chat called them archive material,
  not training-only. Per repo:

| Repo | Size / files / `.pt` | Claimed elsewhere | Left unassigned (training-only) |
|---|---|---|---|
| `himloco-train/` | 34M / 109 / 1 | `xterra_loco/` assets (D02), `docs/` (D12), `licenses/`, `xTerra Robotics.pdf` (D13) | `scripts/` (16), `notebooks/`, `submission/` (1 `.pt`), `GPU_TRAINING_README.md`, `xterra_loco/mjlab/tasks/.../algorithms/him_ppo.py`; `mdp/` is empty |
| `RMA/` | 38M / 118 / 3 | `xterra_loco/` assets (D02) | `checkpoints/` (3 `.pt`, already in `*/checkpoints/`), `scripts/` (15), `train_rma4*.sh`, `play_rma4.sh` |
| `him-policies/` | 11M / 30 / 2 | `tools/`, `code/script/policy_eval.py` (D04) | `code/` (training), `policies/` (2 `.jit.pt`); `results/` (3 files) is unclaimed (D05) |
| `sim2real-policy/` | 193M / 285 / 18 | D20 (whole repo), D02, D04, D05, D11 | `rma6/`, `recipes/`, `warmstarts/` (12 `.pt`, 81 MB), `models/` (6 `.pt`) |

- **D02 note.** D02 §8 assigns the non-asset `xterra_loco` subtrees (`tasks/`, `rl/`) to D19, but D19
  does not list them. There are 76 `**/xterra_loco/mjlab/tasks/` (≈29.3 MB) and 76 `.../rl/`, 57 of
  each under `GPU_Runner`. `terrains/` beside them is D03.
- **D04 / D01.** The recorder trio inside D19 trees (§6) is claimed through `**/scripts/` globs.
- **D05.** D05 conv lists run `20261103-182909-him-ppo-a3ba`, and D19 conv lists the same folder. Split
  it as follows: `train/` (90 MB, 10 `model_*.pt`) goes to D19, and the `eval-*` folders go to D05.
- **D08.** names.txt D08 keeps `swarming_bots/MODEL_CARD.md`. The other three model cards and all
  `deploy.yaml` files in D19 trees go there too.
- **D16.** `deep/tests/training/` (9 files) and `deep_arch/tests/training/` (11 files) test training
  code, so they belong in D19, not in D16 (non-training tests).
- **D20.** `deep_arch/`, `xfarm/` and `pulsar-design/` are already split by D20's comments. That split
  needs the carve-outs in §6, because `pulsar-design/experiments` is mostly reviews and analysis.

## 8. Conv-named artefacts

| Conv entry | In ROOT? | Where / count | Conv log | Note |
|---|---|---|---|---|
| `HIM-PPO` | yes | `HIM-PPO/`; run `xfarm/runs/him-ppo/` | p. 66–68, 75 | First HIM-PPO run: 30 min, 1 GPU-hour (p. 75) |
| `xfarm/him_ppo.py` | yes | `xfarm/xfarm/him_ppo.py` (5,890 B); also `himloco-train/.../algorithms/him_ppo.py` | p. 66 | |
| `policy.py` | yes, 139 | 93 `experiments/*/policy.py` (training hooks); **30 `envsuite/policy.py` (eval loaders)**; 16 others incl. `xfarm/xfarm/templates/policy.py`, `isaac-policy-bench` | p. 109 | |
| `experiments/my-idea/config.yaml` | **no** | Placeholder in the onboarding text `xfarm new my-idea --from baseline`; only `GPU_Runner/docs/USER_GUIDE.md` mentions it | p. 30 | |
| `experiments/him-ppo/config.yaml` | yes | `xfarm/experiments/him-ppo/config.yaml` (`71fd0511ae48`); root copy `HIM-PPO/config.yaml` differs in budget comments and eval `episodes` / `video_scenarios` | p. 66–68 | |
| `rewards.py` | yes, 183 (+4 symlinks) | 133 mjlab `mdp/rewards.py`, 20 other trainer modules; **30 `envsuite/rewards.py`** (eval reference table) | p. 203, 217, 222 | |
| `_rewards.py` | yes, 140 | One file (`cdf0c4ac5bdd`): sim2sim reward recomputation, `**/scripts/` | p. 203 | Analysis tool, not training |
| `xfarm/rewards_map.py` | yes, 11 | `xfarm/xfarm/rewards_map.py` (9,095 B): section-6 → task reward mapping | p. 121, 203 | |
| `examples/zero_policy.py` | yes, 4 | All `44955c7540d4`: `environments/`, `sim2real-bench/`, 2 vendored envsuite copies. Null policy for `envsuite run`. | p. 26 | Eval example |
| `final.pt` / `final_weights.pt` / `policy.pt` / `warm.pt` | yes | 415 / 152 / 20 / 31 files | p. 63 / 247 / 58 / 203 | p. 247: in `hybrid_gait/submission`, `final_weights.pt` expects 420 inputs while `final.pt` takes 360 |
| `model_0.pt` … `model_499.pt` | partly | `model_0.pt` ×7, `model_499.pt` ×11 (`xfarm/runs`, `GPU_Runner/results/xterra_502{5,6,7}`). The baseline run holds 62 checkpoints, `model_0` … `model_2049`. | p. 91, 233, 235 | The A3_s1 raw `model_499.pt` the chat wanted kept is **absent** from `hybrid_gait/candidates/A3_s1/` |
| `runs/him-ppo/20261103-182909-him-ppo-a3ba/` | yes | `xfarm/runs/...` (1.0 GiB, 1,772 files, 13 `.pt`). Has the train log, `MUJOCO_LOG.TXT`, and `policy/{final.pt,policy.pt,policy.onnx}`. | p. 75, 82 | Trained 300 of 5,000 iterations, 4,096 envs, 1,827.9 s, health flag `tracking_share` 0.90 |
| `train/health.json` | yes, 6 | 5 `xfarm/runs`, 1 `GPU_Runner` | p. 82 | |
| `hybrid_gait/candidates/F3v7/final.pt` | yes | 1,542,587 B, `a5f25738246c` | p. 200–236 | |
| `dark/hybrid_gait/tactics/handwritten_layer.py` | yes, 4 | 72-line `182c3b6e363e` (dark + `ops_kit` symlink); 85-line `243c6e23600e` (`hybrid_gait`, `part_train`) | p. 224, 231 | **Not training-time:** the docstring calls it the hand-written layer inside the exported TorchScript (heading hold, forward remap/cap 6.5, input guards), checked by `tests/test_module_guards.py` |

## 9. Conv topics, verified

- **Custom `train()` hook.** The default path builds the mjlab env, wraps it for rsl_rl and calls the
  on-policy runner's `learn()`. Experiments could only use `configure_env`, `configure_agent` and
  `make_policy` (eval only) until the `train(env, exp, log_dir, device)` hook was added (conv log
  p. 109–110). The hook is xfarm patch 0003 of the v1.2.1 bundle (`xterra_v121/APPLY.md` line 18). It
  is live in `xfarm/xfarm/train.py:320`, which calls it when `policy.py` defines it; otherwise the rsl_rl
  path runs.
- **Budgets named in chat.** 15 min test (`gpu_hours: 1`, p. 67). 30 min HIM-PPO test, expected
  ≈45 min with eval (p. 68, 75). 50-iteration Kaggle chain test, ≈1 h with queue (p. 168). Full run
  2,000 iterations × 4,096 envs, guessed at 4–7 h (p. 136–137, 168). The HIM-PPO design asked for
  5,000 iterations and 10 GPU-hours (README). All of these are plans or estimates, except the a3ba
  run's measured 1,827.9 s.

## 10. Consequences

- D19 is a label for exclusion, not a filter that works. Applied literally (one level), its globs catch
  73 `.pt`. Applied at any depth they catch 638. Either way, 1,286 weight files (5.5 GiB) under
  `GPU_Runner/`, `hybrid_gait/runs`, `dark-horse/r*`, candidates and test fixtures stay outside it.
- `*/policies/*.pt` matches nothing as written. Use `**/policies/**/*.pt`.
- Do not drop `*/submission/*.pt` from the shipped package. The organiser's final format is
  `.pt` + `deploy.yaml`; only the description is excluded.
- `FINAL_V3_*.zip` (1.25 GiB) is a superseded copy of `light-matter/FINAL_V3_*` and is mostly bench
  `.npz`. Excluding it as "training" hides nothing, because the extracted trees are newer. Treat it as
  an archive.
- The xfarm patches, `walkthrough/dummy-policy/`, `zero_policy.py`, `_rewards.py` and
  `handwritten_layer.py` are not training and need an owner elsewhere.
- Name trained-policy repos accurately: `deepak_HIM-PPO` has no training code, and
  `kaggle_xterra_unified_slip_ppo` is a Go1 project.
- The `MUJOCO_LOG.TXT` override matters to anyone comparing training physics against sim2sim: the
  logged mjlab scenes ran at 0.002 s with Euler integration, not at the MJCF's 0.0005 s with RK4.

## 11. Corrections to D19 membership

| Entry | Problem | Moved to |
|---|---|---|
| `TRAINING_PLAYBOOK.md` | Not at ROOT. Only copy: `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/TRAINING_PLAYBOOK.md` (+ zip). | D19, with the path fixed |
| `xfarm-*.patch`, `xfarm-v0.2.1-patches.tgz`, `xfarm-v0.2.1/` | Farm infrastructure, not training; already applied; publish patch duplicated in `lb_patches.tgz` | D10 |
| `FINAL_V3_*.zip` | 94 % bench `.npz`; superseded snapshot of `light-matter/FINAL_V3_*`. Any-depth match adds an unlisted `light-matter/FINAL_V3_ORIG_STAIR_DIAGNOSTIC_BUNDLE.zip`. | D10 (archive); weights and `training_envs` stay excluded |
| `V1.zip` | One export plus sim2sim eval output; no training code | D05 (eval output); the `.pt` stays excluded |
| `walkthrough/dummy-policy/` | 44-byte text placeholders; ship-check fixture | D16 |
| `train_bench/` | Empty repo, 0 commits | Delete the row |
| `kaggle_xterra_unified_slip_ppo/eval_summary.json` | Go1-wheeled result, not DHAV | D05, labelled as Go1 |
| `*/policies/*.pt` | Matches 0 files | Rewrite as `**/policies/**/*.pt` (28 files) |
| `examples/zero_policy.py` (conv) | Eval null policy, not training | D04 (copy already in D03 `environments/`) |
| `_rewards.py` (conv) | Sim2sim reward-recomputation analysis | D20 |
| `dark/hybrid_gait/tactics/handwritten_layer.py` (conv) | Deploy-time layer in the TorchScript, not "training-time gait switch" | D08 |
| `experiments/my-idea/config.yaml` (conv) | Does not exist; onboarding placeholder | Drop |
| `rewards.py`, `policy.py` (conv) | 30 `envsuite/rewards.py` and 30 `envsuite/policy.py` are eval side | D03 / D04 for those copies |
| Conv repos line | p. 198 lists five repos (incl. `sim2real-policy`) as "Earlier lines … archive", not "training-only" | D19, with the wording corrected |
| `pulsar-design/experiments/{s4_policy_review,s3_literature,s2_*research,code_audit notes,s2_mass_bug}` | Reviews, literature, audit and data findings | D11 / D15 / D12 |
| Add: `emin_job-/results/` | 272M, 226 files, 80 `.pt` round-6 outputs; unlisted | D19 |
| Add: `train_fast/policy/final.pt`, `quadruped-1106-submission/final.pt` | Exported weights outside every pattern (results / yaml to D05 / D08) | D19 |
| Add: `**/xterra_loco/mjlab/{tasks,rl}/`, `xfarm/runs/*/*/train/`, `deep{,_arch}/tests/training/` | Training stack, run outputs, and tests of training code | D19 |
| Add: weights under `GPU_Runner/{results,release-src}`, `hybrid_gait/runs`, `*/candidates/`, `dark-horse/r*` | 1,286 `.pt` (5,669.5 MB) not matched by any D19 pattern | D19 (weights only; D20 / D05 keep the rest) |

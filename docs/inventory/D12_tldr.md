# D12 TLDR — design records and docs

Source: `D12_design_docs_writeup.md`. No document here records a physical-robot result, and several describe
artefacts later replaced: `SIM2REAL_ASSUMPTIONS.md` describes the 29 Nov sf28 composite, not today's `dark/submission/final.pt`.

## Catalogue (117 files, 14,050,413 B; SHA-256 prefixes; `.git`, `__pycache__` ignored)

`pulsar-design/reports/` is 86 % of the bytes (8.34 MB JSON in `data/`, 2.57 MB HTML).

| Entry | Files | Bytes | Dated | Covers |
|---|---|---|---|---|
| `DHAV-Hy_project_knowledge.md` | 1 | 661,527 (10,440 lines) | compiled 5 Dec | Everything to 5 Dec, tagged and sourced |
| `story.md` | 1 | 122,522 (1,023 lines) | 5 Dec | Story in 18 sections, from the knowledge file; no physical-robot result anywhere |
| `summary.md` | 1 | 22,755 (191 lines) | 22 Nov | Round C (`C_field_s0`): 100 m 32.21 → 17.43–17.79 s; `farm_speed@3` 84.451; `farm_real@3` 46.237; suite 101/101; = `part_train/summary.md` (`000e67f09920`) |
| `dark_model_review.md` | 1 | 13,960 (85 lines) | 1 Nov | Organiser `/dark` review: starter `final.pt` a smoke checkpoint (~1040 it, ±1 m/s); 8 improvements |
| `imp.txt`, `notes.md`, `ideas.txt`, `run.md` | 4 | 12,855 | 30 Oct – 14 Nov | Loose notes |
| `dark/sf28_full/SIM2REAL_ASSUMPTIONS.md` | 1 | 10,098 | 29 Nov 22:35 | sf28 composite assumptions |
| `hybrid_gait_broken_lego_bricks/SIM2REAL_ASSUMPTIONS.md` | 1 | 10,022 | 29 Nov 13:38 | Earlier wording |
| `ops_kit/docs/` | 3 | 56,290 | 2, 5 Dec | HIL spec + two plans |
| `dark/docs/` | 1 | 3,916 | starter | Reading list `wheel_legged_rl_research.md` |
| `dark-horse/docs/` | 3 | 41,011 | 7–8 Nov | `launch_physics.md` (340 lines), `technical_report.md`, reading list |
| `himloco-train/docs/` | 2 | 10,925 | 4 Nov | HIMPPO report (not converged), reading list |
| `fast_aux/docs/` | 2 | 104,779 | 8 Nov | `HISTORY_v5.md`, `drift_fix_proposed.md` |
| `stage2-policy/docs/` | 1 | 40,967 | 20 Nov | `sota_wheeled_quadruped_synthesis.md` |
| `draco/PIPELINE.md` | 1 | 3,460 | 3 Nov | DRACO-X training/distillation |
| `pulsar-design/` root docs | 8 | 360,220 | 14–30 Nov | `LEDGER.md`, `PIPELINE.md`, `DISCUSSION_LOG.md` (252,266) |
| `pulsar-design/stages/` | 19 | 290,460 | 16–29 Nov | S1–S4 pages, carry-forward, organiser questions |
| `pulsar-design/reference/` | 3 | 26,273 | — | Sia's two READMEs, `s0s.sh` |
| `pulsar-design/reports/` | 47 | 12,126,329 | 29 Oct – 29 Nov | Briefings, research, audits, 9 HTML, 5 JSON (8,335,327 B) |
| `GPU_Runner/docs/` | 4 | 53,596 | 6 Nov | PARAM queue, `ARCHITECTURE.md` |
| `xfarm/docs/` | 4 | 31,967 | 4 Nov | Admin, team, `v0_3.md`, `v2.md` |
| `xfarm-cli/docs/` | 9 | 46,481 | 7–8 Nov | Prompts, design spec, six plans, `.DS_Store` (6,148 B) |

Duplicates: `wheel_legged_rl_research.md` ×3 (`ed0765f3716b`, dark / dark-horse / himloco-train); root `summary.md` also = knowledge Appendix A.

## Knowledge file structure (`rg -n '^#{1,2} '`)

Team 5709 (IIT Patna), owner Parth Tomar, compiled 5 Dec at `/workspace/project_docs/` (conv p. 251); tags `[measured]` `[code]` `[computed]` `[assumed]` `[organiser]`; aliases `MAC`, `BOX`, `hg`, `ops`; 0 token patterns, 0 Drive/Docs links.

| Range | Section | Range | Section |
|---|---|---|---|
| 6–41 | How to read; TOC | 560–599 | 8 Checks and correlation |
| 42–87 | 1 Project and timeline (16 Nov – 5 Dec) | 600–649 | 9 Sim-to-real benches |
| 88–214 | 2 HIL and RPi 4B | 650–747 | 10 Results |
| 215–354 | 3 Training | 748–775 | 11 Assumptions (20 rows) |
| 355–422 | 4 xfarm, farms, scoring, xfarm-cli | 776–821 | 12 Hardware limits, max-speed proof |
| 423–451 | 5 envsuite, benchmarks, dark | 822–877 | 13 Organiser rules, Aerofreak timeline |
| 452–483 | 6 GPU_Runner | 878–908 | 14 Gaps and conflicts (9 rows) |
| 484–559 | 7 Reward breakdown | 909–940 | 15 Appendix index |

Appendices are sanitised `###`-level copies; `# ...` lines after 940 are code comments.

| App. | Lines | Embeds | App. | Lines | Embeds |
|---|---|---|---|---|---|
| A | 941–1140 | `hybrid_gait_summary.md` (= `summary.md`) | M | 4540–5170 | Discord compile (4543–4620), `aerofreak_messages.md` |
| B | 1141–1907 | `REWARD_TERMS.md` (20 Nov) | N | 5171–6577 | PART_A/PART_B, `ORGANIZER_PARITY.md`, `HIL_SETUP.md`, `HIL_PIPELINE_FROM_SCRATCH.md` |
| C | 1908–2134 | `REWARD_ANALYSIS.md` (1 Dec) | O | 6578–7404 | sim2real_env, run-sim2real-bench, official_bench_package READMEs |
| D | 2135–2624 | `MAX_SPEED_PROOF.md` | P | 7405–7526 | `final_benchmark_bundle/INSTRUCTIONS.md` |
| E | 2625–2788 | `HIL_CMDS.md` (5 Dec) | Q | 7527–8475 | xfarm v2, xfarm and xfarm-cli READMEs, xfarm-cli design |
| F | 2789–3083 | `ops/hil/README.md` | R | 8476–9300 | environments README, CHANGELOG, v1.2 notes |
| G | 3084–3298 | `PI_OS_BUDGET_REPORT.md` (5 Dec) | S | 9301–9547 | gpu_runner README, `BOARD.md`, `card.yaml` |
| H | 3299–3452 | finalists 20261204 `REPORT.md` + `latency_check.txt` | T | 9548–9590 | `xterra_review/docs/spec.txt` |
| I | 3453–3507 | `hil_cockpit_finish_hw_checks.md` (3 Dec) | U | 9591–9730 | farm scoring v1/v2 |
| J | 3508–3598 | `dark/submission/MODEL_CARD.md` | V | 9731–9833 | Review Meet PDF text (22 Nov) |
| K | 3599–3910 | hybrid_gait PLAN + RESULT_* (16–20 Nov) | W | 9834–10440 | `ops/rpi4/README.md`, `RPI4_COMMANDS.md` (1 Dec) |
| L | 3911–4539 | hybrid_gait model card, README, `deploy.yaml` | | | |

§11 delays CAN write 2.0 ms and motor-frame wait ~2.5 ms are **MODEL** (assumed until measured on the robot's CAN bus); other §11 rows: Pi-vs-M4 ×10, braking `mirror`/`plateau`/`brk60`, wheel 33–35 rad/s, μ and battery symbolic, kp 40 / kd 1, `mean_action_std` < 0.3.

## Design decisions in force

| Decision | Recorded in | Date | Status |
|---|---|---|---|
| mjlab on MuJoCo Warp; CPU MuJoCo gate; Isaac Lab only as second engine | `01_stack_briefing.md` §2–3, §6; `03_benchmark_master_plan.md`; xfarm-cli spec; knowledge §9 row 6; chat pp. 221–222 | 29 Oct, 7 Nov, 20 Nov | `ops/isaac/` (Isaac Sim 5.1 / Lab 2.3.2) scripts only, no result |
| One self-contained TorchScript `final.pt`, no switching between two files | `LEDGER.md` G11, G12 (16 Nov), G14 (18 Nov), D19 → D35 (28 Nov), D56; `summary.md` §2; KEY_FACTS | 16–29 Nov | `imp.txt` and `fast_aux` "no hybrid" contradict G14; no privileged `deploy.yaml` fields, `num_one_step_obs` 60 |
| Legs P50 curve, braking mirrored; wheels `τ = 14(1 − ω/45)` | knowledge §11 rows 10–11, §12.1; SIM2REAL §1; G22, G23, D37; `carry-forward.md`; 5 Dec plan; `0c69049` | 21/23 Nov – 6 Dec | Law in D01; `VALUES.md` V10–V11 stale |
| Stance `INIT_STATE` (thigh 0.65/0.87, calf −1.44/−1.37528, 0.44049 m) | `VALUES.md` V5–V6, knowledge §1.1, `story.md` §1 | 16 Nov – 5 Dec | Choice over `stand` only in D02 §4 |
| Flow: smoke → Kaggle + Colab screen → suite → promote to PARAM → leaderboard → submit | chat pp. 9–10, 20; `TEAM.md`, `v0_3.md`; GPU_Runner `ARCHITECTURE.md`; xfarm-cli Modules 1–4 | 3–7 Nov | — |
| Four teams (3/3/3/4) + lead (1) holding eval, infra, promote | chat pp. 46–48; D16 | 3, 17 Nov | D16 "a draft, not assigned" |
| HIL approach A: Pi onboard loop on own 50 Hz clock, Mac body, lockstep rejected | `2026-12-02-pi-onboard-hil-design.md` | 2 Dec | D06 |
| Pulsar 5-stage pipeline, T1–T6 | `PIPELINE.md` | 16 Nov | O14, O15 open |
| Stairs not in final evaluation | D52; organiser-questions item 1 | 28 Nov | User's reading of "No stairs" |

## SIM2REAL copies and HIL sheet

| Path | Bytes | SHA-256 | Commit |
|---|---|---|---|
| `hybrid_gait_broken_lego_bricks/SIM2REAL_ASSUMPTIONS.md` | 10,022 | `dac0c17ccf40` | `dfea731` 29 Nov 13:38 (`energy-dust/hybrid_gait`) |
| `dark/sf28_full/SIM2REAL_ASSUMPTIONS.md` | 10,098 | `a13ef825c781` | `c787840` 29 Nov 22:35 (`energy-dust/dark`) |
| `ops_kit/runs/org_shadow/sf28_full/...` | symlink | → dark copy | — |
| `ops_kit/hil/docs/HIL_SIM2REAL_ASSUMPTIONS.md` (D06) | 19,164 | `d723a61d4f53` | checked 6 Dec |

| Item | Value |
|---|---|
| Diff (100 lines each) | 3 lines: 3 `submission/final.pt` vs "this repository"; 63 "axis-angle" vs "Rodrigues"; 100 drops Bekker-Wong/Janosi-Hanamoto and nonexistent `sf28/terra/` (real: `hybrid_gait_broken_lego_bricks/scripts/terra/`) |
| Layers | `YawKit2` v3, `PayloadCap`/`GearSwitchLoad`, `MirrorAvg`, `GearRough` + `Guard2`; 20 % clean anchors; P50 envelope |
| Delays (`realistic`/`nominal`/`hard`, 0.5 ms step) | action 2–10 / 0–20 / 0–30 ms, obs 1–6 / 0–10 / 0–20 ms: all **MODEL**, assumed until calibrated; REAL none; RIG none, none reached the simulated robot |
| Operating | ≥ 2–3 s standstill, stairs ≤ 2.0 m/s, calf kp 40 for 0.210 rad, 360 obs (6 × 60) at 50 Hz |
| Ablation (`nominal`, seed 0) | 6.82 m/s; MODEL delays off 8.64 (+1.82); kp/kd spread off 8.25; 6 parity fixes |
| Referent | `final.pt` replaced 5× since (1 Dec ×2, 2, 3, 4 Dec), now Single-Network MLP, 600 obs |
| HIL sheet | 93 factors, 62 modelled-not-measured, 4 refused; 8 profiles (+`standard`, `organiser`, `combined`, `neutral`, `delay_x`); `hard` = stress; applied REAL + MODEL, RIG off (`--delay-from pi`, `--rig-mode subtract`) |

## Small root notes (larger root files are in the catalogue)

| File | Bytes / lines | Date | One line |
|---|---|---|---|
| `ideas.txt` | 143 / 5 | 30 Oct (file) | 3 ideas, 3 checks |
| `notes.md` | 824 / 24 | 31 Oct (file) | Papers, 7 proposals, 4 reward pitfalls |
| `run.md` | 7,206 / 213 | 31 Oct (file) | Go1 Part B/C runbook, not DHAV |
| `imp.txt` | 4,682 / 47 | 14 Nov (file) | Organiser Q&A; RPi 4B, 20 ms inference budget (not a measurement), "latency is not evaluated", 7S |

`imp.txt` is stale on wheel 40 N·m (all else 14 N·m), "no torque-speed curve" (published 21 Nov), "no hybrid" (G11, G14), 40 rad/s (now 33–35).

## pulsar-design status

| Item | Value |
|---|---|
| Commits | 5: `383425f` 29 Nov 20:32 → `0c69049` 6 Dec 08:27 (3 call sites to `"p50"`); code in `energy-dust/deep` |
| Uncommitted | 7 modified + `sources/organiser_status_2026-11-30.md`; G21–G27, last log entry 30 Nov 01:31 |
| Ladders | test: smoke 20 steps, quick 30, full 900 (< 0.34 % falls), organisers' evaluator; readiness 1–5 |
| S1 / S2 | closed 16 Nov (D12) / D18, D24–D33, D54–D55, `1bb703f` |
| S3 / S4 / S5 | D35–D53, garuda v5/v6/v5b `0cdfe95` / opened 29 Nov, D56–D59, untrained / row only |
| `LEDGER.md` | D 60 (D1–D59, D34 ×2); G 27; M 11; O 22 (no O9, O13, O20, O21); key D4, D19 → D35, D37, D52, D56–D59 |
| Other docs | `HANDOFF.md` 14 → 17–18 Nov, `design/` paths, 13 rules, 3 private links; `DISCUSSION_LOG.md` 10–30 Nov, 22 sessions; `EXPERIMENT_LOG.md` E1–E13 to 20 Nov; `VALUES.md` 16 Nov; `REWARDS.md` F0–F6 |
| Gaps | leg curve dated 21 vs 23 Nov; `policies/pulsar_s3off_stage1f/` (6 Dec) unrecorded |

## Infra docs

| Folder | Status |
|---|---|
| `ops_kit/docs/` | 2 Dec plan 18 open / 0 ticked; 5 Dec plan 13 tasks, 59 ticked, 3 open, "Tasks 1-13 are done and pushed" |
| `GPU_Runner/docs/` | Card: smoke (50 steps) → approval → screen → confirm → done |
| `xfarm/docs/` | `v0_3.md`: suites v1.2, v1.2.1, `vx_max` 3.0 → 5.0, promote needs suite gate; `v2.md`: suite v1.2.2 wheel fix, `xfarm combined` |
| `xfarm-cli/docs/` | Spec 7 Nov; foundation 20 open, farms 15 open, 4 stubs 975–1,473 B |

## Conv-named entries

| Entry | In ROOT | Where |
|---|---|---|
| `ARCHITECTURE.md` | No | Experiment-Farm original absent; 57 others in tree |
| `AGENTS.md`, `CLAUDE.md` | No | `xfarm-cli/`, `deep/`, `deep_arch/` (`017cef4088ec`) |
| `summary.md` | Yes | Chat meant the per-run template (D05) |
| `xterra_discord_compiled_2026-11-30.md` | No | Knowledge App. M 4543–4620 (conv p. 248) |
| `xterra_pipeline*.png` | No | pp. 9–10, absent (D14) |

Resume line (p. 250, 2 Dec): 5.8 m/s, 17.8 s, 15/15, 382k params; its laptop inference time is not a Pi measurement.

## Consequences

| Start from the knowledge file (line ranges) | Pulsar = design line, not shipped policy (stops 30 Nov, S4 untrained) | SIM2REAL ≠ today's `final.pt`; all delays MODEL |
|---|---|---|
| Discount: `imp.txt`, `VALUES.md` motor rows, `HANDOFF.md`, `EXPERIMENT_LOG.md` after 20 Nov, `fast_aux` "no longer allowed" | Thin records: `INIT_STATE` only D02 §4; mjlab-over-Isaac only in briefing, plan, spec, chat | No physical-robot result in any D12 doc |

## Membership corrections

| Entry | Moved to |
|---|---|
| `summary.md`, `story.md`, dark-horse `technical_report.md`, himloco `final_evaluation_report.md` | D11 |
| conv `summary.md` | D05 (listed) |
| Reading-list copies, `stage2-policy/docs/`, pulsar research/review reports | D15 |
| `pulsar-design/reports/data/`, S2/S4 HTML, audits; `fast_aux/docs/`, `draco/PIPELINE.md`, `REWARDS.md` | D19 |
| `pulsar-design/sources/` | D17 |
| conv discord compile / pipeline PNGs | D17 / D14 (listed) |
| Add: `xfarm-cli/AGENTS.md` + `CLAUDE.md`, `pulsar-design/notes/` (8, 120,107 B), `handoff/` (14, 165,556 B), `README.md` | D12 |
| `HIL_SIM2REAL_ASSUMPTIONS.md` | stays D06 |

# D12 — Design records, docs & project notes

The team's written record: one compiled knowledge file, the Pulsar design ledger and its stage pages,
design specs and plans for the toolchain and the HIL rig, two sim-to-real assumption sheets, per-repo
`docs/` folders, and eight root notes. `DHAV-Hy_project_knowledge.md` (compiled 5 Dec) is the most
complete and most recent record. `pulsar-design/LEDGER.md` is the only place where decisions carry value,
maths, code, source and test, and it stops on 30 Nov. The main caveat: no document here records a
physical-robot result, and several describe artefacts that were later replaced. For example,
`SIM2REAL_ASSUMPTIONS.md` describes the 29 Nov sf28 composite, which `dark/submission/final.pt` no longer is.

Hashes are SHA-256 prefixes. Sizes are bytes. `.git` and `__pycache__` are ignored.

## 1. Catalogue

| Entry | Files | Bytes | Dated | What the set covers | Key files |
|---|---|---|---|---|---|
| `DHAV-Hy_project_knowledge.md` | 1 | 661,527 (10,440 lines) | compiled 5 Dec | Everything up to 5 Dec, every fact tagged and sourced (§2) | — |
| `story.md` | 1 | 122,522 (1,023 lines) | written 5 Dec | The project told as a story in 18 sections, written from the knowledge file | — |
| `summary.md` | 1 | 22,755 (191 lines) | 22 Nov | Results of the speed fixes, Round C and xfarm testing (`C_field_s0`) | same bytes as `part_train/summary.md` (`000e67f09920`) |
| `dark_model_review.md` | 1 | 13,960 (85 lines) | reviewed 1 Nov | Review of the organiser `/dark` pipeline, 8 improvements | — |
| `imp.txt`, `notes.md`, `ideas.txt`, `run.md` | 4 | 12,855 | 30 Oct – 14 Nov | Loose notes (§5) | `imp.txt` |
| `dark/sf28_full/SIM2REAL_ASSUMPTIONS.md` | 1 | 10,098 | commit 29 Nov 22:35 | Sim-to-real assumptions of the sf28 composite (§4) | — |
| `hybrid_gait_broken_lego_bricks/SIM2REAL_ASSUMPTIONS.md` | 1 | 10,022 | commit 29 Nov 13:38 | Earlier wording of the same sheet | — |
| `ops_kit/docs/` | 3 | 56,290 | 2 Dec, 5 Dec | HIL design spec and two implementation plans | `superpowers/specs/2026-12-02-pi-onboard-hil-design.md`, `superpowers/plans/2026-12-05-hil-plant-all-modes.md` |
| `dark/docs/` | 1 | 3,916 | organiser starter | Wheel-legged RL reading list | `wheel_legged_rl_research.md` |
| `dark-horse/docs/` | 3 | 41,011 | 7–8 Nov | Launch physics, speed results report, reading-list copy | `launch_physics.md` (340 lines), `technical_report.md` (as of 7 Nov) |
| `himloco-train/docs/` | 2 | 10,925 | 4 Nov | HIMPPO evaluation report (run did not converge), reading-list copy | `final_evaluation_report.md` |
| `fast_aux/docs/` | 2 | 104,779 | commit 8 Nov | fast_AUX v5 history, drift post-mortem and proposals | `HISTORY_v5.md`, `drift_fix_proposed.md` |
| `stage2-policy/docs/` | 1 | 40,967 | 20 Nov | Literature survey | `sota_wheeled_quadruped_synthesis.md` |
| `draco/PIPELINE.md` | 1 | 3,460 | commit 3 Nov | DRACO-X training and distillation pipeline | — |
| `pulsar-design/` root docs (8) | 8 | 360,220 | 14–30 Nov | Pipeline, ledger, values, rewards, discussion and experiment logs, handoff, large-file list | `LEDGER.md`, `PIPELINE.md`, `DISCUSSION_LOG.md` (252,266) |
| `pulsar-design/stages/` | 19 | 290,460 | 16–29 Nov | Design pages for stages S1–S4, carry-forward requirements, organiser questions | `02-s2-final-design.md`, `03-s3-design.md`, `04-move.md` |
| `pulsar-design/reference/` | 3 | 26,273 | — | Sia's two READMEs, one SLURM script (`s0s.sh`) | — |
| `pulsar-design/reports/` | 47 | 12,126,329 | 29 Oct – 29 Nov | Briefings, research, reviews, code audits, 9 HTML pages, 5 JSON data arrays (8,335,327 B) | `01_stack_briefing.md`, `pipeline_explainer.html` |
| `GPU_Runner/docs/` | 4 | 53,596 | commit 6 Nov | PARAM queue design, operations, team and user guides | `ARCHITECTURE.md` |
| `xfarm/docs/` | 4 | 31,967 | commit 4 Nov | Admin and team setup, release notes for xfarm 0.3 and 2.0 | `v0_3.md`, `v2.md` |
| `xfarm-cli/docs/` | 9 | 46,481 | 7–8 Nov | Agent prompts, design spec, six plans, one `.DS_Store` (6,148 B) | `superpowers/specs/2026-11-07-xfarm-cli-design.md` |

The division is 117 files and 14,050,413 bytes. `pulsar-design/reports/` is 86 % of that: 8.34 MB of JSON in
`data/` and 2.57 MB of HTML.

Duplicates: `wheel_legged_rl_research.md` is one file in three places (`ed0765f3716b`, under `dark/`,
`dark-horse/` and `himloco-train/`). Root `summary.md` is byte-identical to `part_train/summary.md`, and it is
embedded as Appendix A of the knowledge file. The two `SIM2REAL_ASSUMPTIONS.md` files differ (§4).

## 2. Structure of `DHAV-Hy_project_knowledge.md`

Team 5709 (IIT Patna); owner Parth Tomar; "Compiled: 5 Dec 2026 (IST)" on the box at `/workspace/project_docs/`
(conv log p. 251: 661,527 bytes, 10,440 lines, main body about 940 lines, 23 appendices; the ROOT copy matches).
Tags `[measured]`, `[code]`, `[computed]`, `[assumed]`, `[organiser]`; path aliases `MAC` (this checkout), `BOX`,
`hg` (`hybrid_gait/`), `ops` (`ops_kit/`). A scan found no token patterns and no Drive or Docs links.

| Range | Heading | Lines | Size |
|---|---|---|---|
| 6–41 | How to read this file; Table of contents | 36 | 2 KB |
| 42–87 | 1. Project at a glance and timeline (robot table, two policy lineages, dated timeline 16 Nov – 5 Dec) | 46 | 5 KB |
| 88–214 | 2. HIL and Raspberry Pi 4B testing | 127 | 14 KB |
| 215–354 | 3. Training | 140 | 13 KB |
| 355–422 | 4. xfarm, farms, scoring and xfarm-cli | 68 | 5 KB |
| 423–451 | 5. Environments repo (envsuite), benchmarks and dark | 29 | 3 KB |
| 452–483 | 6. GPU_Runner | 32 | 2 KB |
| 484–559 | 7. Reward function breakdown | 76 | 9 KB |
| 560–599 | 8. Checks and correlation | 40 | 3 KB |
| 600–649 | 9. Sim-to-real benches | 50 | 5 KB |
| 650–747 | 10. Results | 98 | 8 KB |
| 748–775 | 11. Assumptions (20 rows) | 28 | 3 KB |
| 776–821 | 12. Hardware limits and the max-speed proof | 46 | 4 KB |
| 822–877 | 13. Organiser rules and the Aerofreak timeline | 56 | 5 KB |
| 878–908 | 14. Gaps, unknowns and conflicts between sources | 31 | 3 KB |
| 909–940 | 15. Appendices (index and sanitising rule) | 32 | 1 KB |

Appendices are verbatim, sanitised copies at `###` level. Every `# ...` line after line 940 is a comment inside
a code block, not a heading.

| App. | Lines | Source embedded |
|---|---|---|
| A | 941–1140 | `hybrid_gait_summary.md` (= root `summary.md`, 22 Nov) |
| B | 1141–1907 | `REWARD_TERMS.md` (20 Nov) |
| C | 1908–2134 | `ops/rewards/REWARD_ANALYSIS.md` (1 Dec) |
| D | 2135–2624 | `MAX_SPEED_PROOF.md` |
| E | 2625–2788 | `ops/hil/HIL_CMDS.md` (5 Dec) |
| F | 2789–3083 | `ops/hil/README.md` |
| G | 3084–3298 | `PI_OS_BUDGET_REPORT.md` (5 Dec) |
| H | 3299–3452 | `finalists_20261204/REPORT.md` + `latency_check.txt` |
| I | 3453–3507 | `hil_cockpit_finish_hw_checks.md` (3 Dec) |
| J | 3508–3598 | `dark/submission/MODEL_CARD.md` (Single-Network) |
| K | 3599–3910 | `hybrid_gait` `PLAN.md`, `RESULT_phase0/1/T22/F3.md` (16–20 Nov) |
| L | 3911–4539 | `hybrid_gait` model card, README, `deploy.yaml` |
| M | 4540–5170 | `xterra_discord_compiled_2026-11-30.md` (4543–4620) + `aerofreak_messages.md` |
| N | 5171–6577 | `PART_A_SELECT_TEST_CASES.md`, `PART_B_PHYSICAL_FACTOR_SETS.md`, `ORGANIZER_PARITY.md`, `HIL_SETUP.md`, `HIL_PIPELINE_FROM_SCRATCH.md` |
| O | 6578–7404 | `sim2real_env/README.md`, `run-sim2real-bench/README.md`, `official_bench_package/README.md` |
| P | 7405–7526 | `final_benchmark_bundle/INSTRUCTIONS.md` |
| Q | 7527–8475 | `xfarm_v2.md`, xfarm README, xfarm-cli README, xfarm-cli design |
| R | 8476–9300 | environments README, `CHANGELOG.md`, v1.2 notes |
| S | 9301–9547 | gpu_runner README, `BOARD.md`, `card.yaml` |
| T | 9548–9590 | `xterra_review/docs/spec.txt` |
| U | 9591–9730 | farm scoring v1/v2 (`farm_base`, `farm_speed`, `farm_real`) |
| V | 9731–9833 | `XTerra Robotics Review Meet.pdf` text (22 Nov) |
| W | 9834–10440 | `ops/rpi4/README.md`, `ops/hil/docs/RPI4_COMMANDS.md` (1 Dec) |

§11 lists 20 stand-ins, including the Pi-vs-M4 ×10 factor (retired in practice by Pi measurements), the leg
braking curve (`mirror` default, `plateau`, `brk60`), two wheel realisations of 33–35 rad/s, ground μ and
battery power (symbolic in the proof), kp 40 / kd 1, `mean_action_std` < 0.3, and CAN write 2.0 ms plus a
motor-frame wait of about 2.5 ms (both **MODEL**, assumed until measured on the robot's CAN bus). §14.2 records
9 source conflicts unresolved; §14.1 says the bot's own transcripts were unreadable and 2–5 Dec work is partial.

## 3. Design decisions and where they are recorded

| Decision in force | Recorded in | Date | Conflicts / status |
|---|---|---|---|
| Train in mjlab on MuJoCo (Warp backend), with CPU MuJoCo as the sim-to-sim gate. Isaac Lab only as a second-engine check | `pulsar-design/reports/01_stack_briefing.md` §2–3, §6; `03_benchmark_master_plan.md` (Isaac Lab allowed, but PhysX means re-validating in the MuJoCo evaluator); xfarm-cli design spec ("Isaac is a placeholder"); knowledge §9 row 6 | 29 Oct, 7 Nov; chat 20 Nov (conv log pp. 221–222) | `ops/isaac/` (Isaac Sim 5.1 / Isaac Lab 2.3.2) is scripts only, with no results (knowledge §9, `story.md` §9) |
| One self-contained TorchScript `final.pt`. Anything may go inside it; switching between two TorchScript files is not allowed | `LEDGER.md` G11, G12 (16 Nov), G14 (18 Nov), D19 (17 Nov), relaxed by D35 (28 Nov), D56 (29 Nov); `summary.md` §2; `_aerofreak_extract/KEY_FACTS.md` | 16–29 Nov | `imp.txt` says "end-to-end, no switching mid-run, no hybrid". `fast_aux/docs/HISTORY_v5.md` calls the hybrid "no longer allowed". Both predate or contradict G14, which is in force |
| Legs on the organiser P50 dyno curve, braking = motoring flipped. Wheels on `τ = 14(1 − ω/45)` | knowledge §11 rows 10–11, §12.1; `SIM2REAL_ASSUMPTIONS.md` §1 layer 3; `LEDGER.md` G22, G23 (uncommitted), D37 (28 Nov); `stages/carry-forward.md`; `ops_kit/docs/.../2026-12-05-hil-plant-all-modes.md`; pulsar commit `0c69049` (6 Dec) | 21/23 Nov – 6 Dec | The law itself is in D01. `VALUES.md` V10–V11 (16 Nov) still hold the old linear table |
| Stance = `INIT_STATE` (hips 0, thigh 0.65/0.87, calf −1.44/−1.37528, 0.44049 m) | `VALUES.md` V5–V6, knowledge §1.1, `story.md` §1 (as given values) | 16 Nov – 5 Dec | Choosing it over the MJCF `stand` keyframe is written down only in D02 §4, not in any D12 doc |
| Policy flow: idea → write policy → smoke → Kaggle pool + Colab screen → frozen suite → beats baseline → promote to PARAM → suite → leaderboard → submit | chat pp. 9–10 (3 Nov, diagrams), p. 20; `xfarm/docs/TEAM.md`, `v0_3.md` (promote requires the suite gate); `GPU_Runner/docs/ARCHITECTURE.md`; xfarm-cli spec Modules 1–4 | 3–7 Nov | — |
| Team: four work teams; the lead holds eval/results, infra and promote | chat pp. 46–48 (3 Nov); `LEDGER.md` D16 (17 Nov) | 3, 17 Nov | D16 names are "a draft, not assigned" |
| HIL: Pi runs only the onboard loop on its own 50 Hz clock (approach A, real time); Mac is the body; lockstep rejected | `ops_kit/docs/superpowers/specs/2026-12-02-pi-onboard-hil-design.md` | 2 Dec | Detail in D06 |
| Pulsar robot pipeline (5 stages) and training stages T1–T6 | `pulsar-design/PIPELINE.md` | 16 Nov | Never decided (O14, O15 open) |
| Stairs treated as not tested in the final evaluation | `LEDGER.md` D52; `stages/organiser-questions.md` item 1 | 28 Nov | Based on the user's reading of "No stairs" |

**mjlab over Isaac Lab.** The 29 Oct briefing picks mjlab ("Isaac Lab's manager-based API ... on MuJoCo Warp")
because MJX-JAX cannot collide a cylinder wheel with a heightfield, and an Isaac-Lab-shaped API keeps porting
to the organiser runner cheap. On 20 Nov the chat answer was not to switch: the organiser repo, model and scorer
run on mjlab/MuJoCo, and a port would mean re-validating the robot, motor curves, rewards and 23 scenarios. Even
with HPC, Isaac stays a second simulator that runs the final mjlab policy without retraining (conv log pp.
221–222). No D12 doc records an Isaac result.

**Single TorchScript.** The rule in force is G14 (Aerofreak, 18 Nov: "as long as your torchscript contains
everything, you can do whatever you want"), plus no privileged `deploy.yaml` fields and `num_one_step_obs` 60
(KEY_FACTS).

## 4. The two `SIM2REAL_ASSUMPTIONS.md` copies and the HIL sheet

| Path | Bytes | SHA-256 | Commit | Repo |
|---|---|---|---|---|
| `hybrid_gait_broken_lego_bricks/SIM2REAL_ASSUMPTIONS.md` | 10,022 | `dac0c17ccf40` | `dfea731`, 29 Nov 13:38 | `energy-dust/hybrid_gait` |
| `dark/sf28_full/SIM2REAL_ASSUMPTIONS.md` | 10,098 | `a13ef825c781` | `c787840`, 29 Nov 22:35 | `energy-dust/dark` |
| `ops_kit/runs/org_shadow/sf28_full/SIM2REAL_ASSUMPTIONS.md` | symlink | → dark copy | — | not listed |

Both are 100 lines and differ in three. The later dark copy names `submission/final.pt` for "this repository"
(line 3), says "axis-angle" for "Rodrigues" (63), and drops Bekker-Wong / Janosi-Hanamoto and the path
`sf28/terra/` (100), which exists in neither tree (soft terrain is `hybrid_gait_broken_lego_bricks/scripts/terra/`).

Content, identical in both apart from those lines:

- Three layers: online identification inside `final.pt` (`YawKit2` v3 gyro bias and tilt, `PayloadCap` /
  `GearSwitchLoad`, `MirrorAvg`, `GearRough` + `Guard2`); bench-matched randomisation with 20 % clean anchor
  envs; and the P50 leg envelope in all training and evaluation.
- Perturbation profiles `off`, `realistic`, `nominal`, `hard` from `s2r.py` (`dark/sf28_full/bench/s2r.py`)
  at a 0.5 ms physics step. Action delay: 2–10 / 0–20 / 0–30 ms. Observation delay: 1–6 / 0–10 / 0–20 ms.
  Every delay in this sheet is **MODEL**: sampled in simulation, and assumed until calibrated on the robot.
  `realistic` is a literature estimate "unverified against physical robot logs". The sheet has no **REAL**
  part (nothing timed on a Pi) and no **RIG** part, so no rig delay reached the simulated robot.
- Operating assumptions: a standstill of at least 2–3 s before launch, stairs approached at ≤ 2.0 m/s
  (the policy is blind), calf kp 40 for the `PayloadCap` threshold 0.210 rad, the same bus delay on legs and
  wheels, and 360 observations (6 × 60) at 50 Hz.
- Ablation (`nominal`, seed 0): peak 6.82 m/s. With the MODEL delays switched off it rises to 8.64 m/s;
  with the kp/kd spread off, 8.25 m/s. The sheet also lists six train/test parity fixes.

The referent has moved on. The sheet describes the sf28 composite of `c787840`, but `dark/submission/final.pt`
has been replaced five times since (1 Dec twice, 2 Dec, 3 Dec, 4 Dec), most recently with the Single-Network
card (stateless MLP, 600 observations). `YawKit2`, `PayloadCap` and the 360-dim schema do not describe that file.

`ops_kit/hil/docs/HIL_SIM2REAL_ASSUMPTIONS.md` (19,164 B, `d723a61d4f53`, checked 6 Dec; D06) is the rig-side
successor: 93 factors, 62 modelled and not measured on the robot, 4 refused. It cites this sheet's §4 (+1.82
m/s with delays off), lists 8 profiles instead of 4 (adds `standard`, `organiser`, `combined`, `neutral`,
`delay_x`) and treats `hard` as stress outside readiness. On the rig the applied delay is REAL + MODEL, and RIG
is kept off the robot (`--delay-from pi`, `--rig-mode subtract`).

## 5. Root notes files

| File | Bytes / lines | Date | One line |
|---|---|---|---|
| `ideas.txt` | 143 / 5 | 30 Oct (file) | Three ideas (a speed curriculum gated on fall rate, a wheel-vs-leg role split, a finish-time reward) and three checks (obs normalisation, action scaling, PD gains) |
| `notes.md` | 824 / 24 | 31 Oct (file) | Method and paper list, 7 proposals (walk/step/roll switching, slip awareness, sys-ID, "Payload Waltz", MPC/WBC), 4 reward pitfalls |
| `run.md` | 7,206 / 213 | 31 Oct (file) | Viewer and training runbook for Go1 Part B (legged) and Part C (wheeled) in `submit/code`, plus the unified slip-aware PPO prototype and Kaggle runs. Go1, not DHAV |
| `dark_model_review.md` | 13,960 / 85 | 1 Nov (in text) | `/dark` review: the starter `final.pt` was a smoke checkpoint (about 1040 iterations, ±1 m/s forward); 8 improvements and an experiment sequence |
| `imp.txt` | 4,682 / 47 | 14 Nov (file) | Organiser Q&A notes: 7 action items, task format, failure rules, policy rules, robot I/O (RPi 4B, a 20 ms inference budget, "latency is not evaluated", 7S battery) |
| `summary.md` | 22,755 / 191 | 22 Nov (in text) | Round C report: launch fix takes the standing 100 m from 32.21 s to 17.43–17.79 s; `farm_speed@3` 84.451; `farm_real@3` 46.237; `dark` suite 101/101 |
| `story.md` | 122,522 / 1,023 | 5 Dec (in text) | Narrative in 18 sections; states that no physical-robot result exists in any file in the tree |
| `DHAV-Hy_project_knowledge.md` | 661,527 / 10,440 | 5 Dec (in text) | §2 |

`imp.txt` predates several organiser answers and is superseded on these points: wheel torque "40 Nm" (every
file and the max-speed proof use 14 N·m, conv log p. 241); "No torque-speed curve is available" (published
21 Nov); "no switching mid-run, no hybrid" (G11, G14); wheel limit 40 rad/s (the 3 Dec change makes it 33–35
rad/s actual). The HIL docs still cite it for RPi 4B, the 20 ms budget and "latency not evaluated" (line 42).

## 6. pulsar-design: stage plan, ledger, handoff

Repo `energy-dust/pulsar-design`: 5 commits, 29 Nov 20:32 (`383425f`) to 6 Dec 08:27 (`0c69049`, which only
switches three call sites to `actuator_model="p50"`). The working tree has 7 modified files and 1 untracked
(`sources/organiser_status_2026-11-30.md`), so G21–G27 and the last log entry (30 Nov 01:31) are uncommitted.
Code lives in `energy-dust/deep`.

The plan (`PIPELINE.md`, draft of 16 Nov): in the robot at 50 Hz, 1 Sense → 2 Feel the world → 3 Set the safe
limits → 4 Move → 5 Guard, all in one file; training stages T1–T6, every pass rule including 0 falls and 0
self-collisions; a test ladder (smoke 20 steps, quick 30 runs, full 900 runs to claim a fall chance under
0.34 %, then the organisers' evaluator); a readiness ladder 1–5 (5 = clean on the real robot). Both stage lists
stay undecided (O14, O15).

| Stage | Status in the record |
|---|---|
| S1 Sense | "design closed, 16 Nov" (`01-sense.md`); history option F (D12) |
| S2 Feel the world | builder G4 (D18, 17 Nov); final design steps 26 Nov (D24–D33); round 3 decided 29 Nov (D54, D55); results committed `1bb703f` |
| S3 Safe limits | design 28 Nov (D35–D53); tests on garuda (v5, v6, pilot v5b) committed `0cdfe95` |
| S4 Move | opened 29 Nov; D56–D59 "for now"; nothing trained in this record |
| S5 Guard | only a row in `PIPELINE.md` |

`LEDGER.md` has 60 decided rows (D1–D59, with D34 used twice); 27 given rows G1–G27, of which G21–G27 are
uncommitted; 11 derived drafts M1–M11; and 22 open rows (O1–O26, without O9, O13, O20, O21). Rows a reader
needs: D4 (two policies, official limits and the 80 % torque rule), D19 → D35, D37, D52 and D56–D59.

`HANDOFF.md` (written 14 Nov, last appended 17–18 Nov) is stale: its paths use a `design/` prefix this checkout
lacks; it holds 13 working rules and three private artifact links (not copied). `DISCUSSION_LOG.md` covers 10–30
Nov in 22 dated sessions. `EXPERIMENT_LOG.md` stops at E13 (20 Nov); later S2/S3 runs exist only under
`experiments/` and the stage pages, despite handoff rule 4. `VALUES.md` (16 Nov) keeps the pre-dyno motor rows.
`REWARDS.md` (17 Nov) lists reward families F0–F6. `LARGE_FILES.md` points to a private Drive folder.

The leg curve has two dates, with the same curve: 21 Nov (knowledge §12.1, D01) and 23 Nov (G19/G22,
`carry-forward.md`, `sources/organiser_leg_torque_speed_2026-11-23.md`). `policies/pulsar_s3off_stage1f/`
(files dated 6 Dec, D19) is not mentioned by any pulsar doc, the knowledge file or `story.md`.

## 7. Infra and HIL design docs

| Folder | Content | Status |
|---|---|---|
| `ops_kit/docs/` | Pi-onboard HIL spec (2 Dec, "draft for approval"), its plan (2 Dec), and the plan for the HIL plant on every scoring mode (5 Dec: P50 legs and a 33–35 rad/s wheel on `drive`, `envsuite`, `s2r_bench`) | 2 Dec plan: 18 boxes, none ticked, though `onboard.py` and `body.py` exist. 5 Dec plan: 13 tasks, 59 ticked, 3 open (commit steps); "Tasks 1-13 are done and pushed" (6 Dec) |
| `GPU_Runner/docs/` | PARAM queue: a Mac bridge, a dispatcher on login05, SLURM. Card life: smoke (50 steps, no approval) → approval → screen (first seed) → confirm → done | — |
| `xfarm/docs/` | `ADMIN.md` (repos, Kaggle pool), `TEAM.md` (two agent prompts), `v0_3.md` (suites v1.2 and v1.2.1, `vx_max` 3.0 → 5.0), `v2.md` (suite v1.2.2 wheel-curve fix, `xfarm combined`) | — |
| `xfarm-cli/docs/` | `AGENT_PROMPTS.md`; design spec "approved in conversation on 2026-11-07" (Modules Test, Train, Simulate, Ship; A100, H100, Rudra, Kaggle T4) | `foundation` plan 20 open boxes, `farms` 15 open, four module plans are stubs of 975–1,473 B |

## 8. Conv-named entries

| Conv entry | In ROOT? | What the chat meant | Where the content is |
|---|---|---|---|
| `ARCHITECTURE.md` | No | The design doc of the Experiment-Farm (Kaggle farm) repo (conv log p. 4, 3 Nov); that repo is not in the workspace | 57 other `ARCHITECTURE.md` files exist: `GPU_Runner/docs/` (already in D12), `claude-supervisor-router/docs/`, and `train_fast/training/` plus per-run copies (D19) |
| `AGENTS.md`, `CLAUDE.md` | No | gpu_maxing's agent setup (p. 4) | Copies in `xfarm-cli/` (`CLAUDE.md` = `@AGENTS.md`), `deep/`, `deep_arch/` (the `AGENTS.md` files are identical, `017cef4088ec`; the `CLAUDE.md` files differ in one path) |
| `summary.md` | Yes | p. 20: the per-run `benchmarks/runs/<policy>/<run-id>/summary.md` template (D05) | Root `summary.md` is the 22 Nov report |
| `xterra_discord_compiled_2026-11-30.md` | No | p. 248 (30 Nov), on the box | Embedded as knowledge Appendix M, lines 4543–4620 |
| `xterra_pipeline.png`, `xterra_pipeline_simple.png` | No | pp. 9–10 (3 Nov), the full and the landscape diagrams | Not in the workspace (D14) |

Conv topics. Pipeline: pp. 9–10, 20 (§3). Subteams (pp. 46–48, 3 Nov): the second proposal had six teams,
including "Eval and results" (1) and "Infra and integration" (2, "you plus 1"); the user said "no need for
separate teams" for those two, leaving environment 3, paper reading 3, physics 3, policy 4 and the lead 1.
Assumptions: knowledge §11 (20 rows); the proof's A1–A7 and L1–L16 are in Appendix D and in
`MAX_SPEED_PROOF.md`, which is not loose in ROOT but sits inside `max_speed_and_reward_pack.zip` (`max_speed/`, D11)
("Section 11" in chat p. 241 is the proof's own run-order section). Isaac:
pp. 221–222 (20 Nov). Resume line (p. 250, 2 Dec): "DHAV-Hy: RL Locomotion for a 16-Joint Wheeled Quadruped",
with Round C sim numbers (5.8 m/s over 100 m, 17.8 s standing dash, 15/15 course runs, 382k parameters) and a
laptop inference time that is not a Pi measurement.

## 9. Consequences

- **Start from the knowledge file.** Use its line ranges. It embeds the Discord compile, the max-speed proof
  and the Round C summary that are otherwise absent or duplicated.
- **Treat Pulsar decisions as the design line, not the shipped policy.** The ledger stops on 30 Nov, S4 was
  never trained in the record, and G21–G27 are uncommitted.
- **Do not read `SIM2REAL_ASSUMPTIONS.md` as describing today's `dark/submission/final.pt`.** It describes the
  29 Nov sf28 composite. Every delay in it is MODEL.
- **Stale sources to discount:** `imp.txt` (wheel 40 N·m, no curve, no hybrid), `VALUES.md` motor rows,
  `HANDOFF.md`, `EXPERIMENT_LOG.md` after 20 Nov, and `fast_aux` "no longer allowed".
- **Thinly recorded choices:** `INIT_STATE` over `stand` is written only in D02 §4. mjlab over Isaac Lab is
  written only in a 29 Oct briefing, a plan table, the xfarm-cli spec and the chat.
- **No physical-robot result exists** in any document here.

## 10. Corrections to D12 membership

| Entry | Problem | Moved to |
|---|---|---|
| `summary.md` | 22 Nov results report; same bytes as `part_train/summary.md`; Markdown twin of `Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.tex` | D11 |
| conv `summary.md` | Means the per-run `benchmarks/runs/.../summary.md` template | D05 (already listed there) |
| `story.md` | Narrative writeup with results | D11 |
| `dark-horse/docs/technical_report.md`, `himloco-train/docs/final_evaluation_report.md` | Results reports (7 Nov, 4 Nov) | D11 |
| `dark/docs/`, `*/docs/wheel_legged_rl_research.md` (3 copies) | Organiser reading list, one file | D15 |
| `stage2-policy/docs/` | Literature survey | D15 |
| `pulsar-design/reports/` research and review docs (`research_2026-11-02.md`, `training-frameworks-2026-11-04.md`, `policy-methods-maths-2026-11-04.md`, `02_adaptation_benchmark_guide.md`, `03_benchmark_master_plan.md`, `deep-review-2026-11-10.md`) | Method and literature surveys | D15 |
| `pulsar-design/reports/data/` (5 JSON, 8.3 MB), `stage2_findings*.html`, `s4_reviews.html`, `audit_2026-11-24/`, `sai_stage2_audit/` | S2 training results and code audits of the training pipeline | D19 |
| `fast_aux/docs/`, `draco/PIPELINE.md`, `pulsar-design/REWARDS.md` | Training-only history, pipeline and reward design | D19 |
| `pulsar-design/sources/` | Organiser messages (leg curve 23 Nov, review meet, 30 Nov status) | D17 (not listed anywhere) |
| conv `ARCHITECTURE.md`, `AGENTS.md`, `CLAUDE.md` | Not in ROOT; Experiment-Farm / gpu_maxing originals absent | Add `xfarm-cli/AGENTS.md` + `CLAUDE.md` to D12 |
| conv `xterra_discord_compiled_2026-11-30.md`, `xterra_pipeline*.png` | Not in workspace | D17 / D14 (already listed) |

Add to D12: `pulsar-design/notes/` (8 mechanics and design notes, 120,107 B, cited by M1–M11),
`pulsar-design/handoff/` (14 implementer briefs and reports, 165,556 B), `pulsar-design/README.md`. Keep
`ops_kit/hil/docs/HIL_SIM2REAL_ASSUMPTIONS.md` in D06; it is referenced here only.

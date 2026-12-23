# D11 — Reports, papers & writeups

Every report, paper, template and long-form writeup the team produced or received, from the 30 Oct
pre-competition submission to the 6 Dec research paper. The current final report is the Overleaf
paper in `overleaf_paper/`: source only, no compiled PDF, two figures missing. The most important
caveat: most earlier reports predate the 3 Dec wheel correction (33–35 rad/s, D01) and the Pi 4
measurements. Their wheel ceilings and "Pi" latencies (laptop numbers or ×10 projections) are
superseded or contradicted (§9, §10).

Page counts and metadata come from `pypdf`. Hashes are SHA-256 prefixes (12 hex). `_wa/` means
`_whatsapp_xterra_extract/docs/`.

## 1. Catalogue

Dates are the PDF creation date or commit date; WhatsApp share dates are given where they differ.

| # | Report (title as printed) | Path | Date | Author / team as stated | Pages | Question it answers | Status |
|---|---|---|---|---|---|---|---|
| 1 | Staged, Uncertainty-Aware Learning for High-Speed Blind Locomotion of a Wheeled-Legged Quadruped | `overleaf_paper/` | 5–6 Dec | "Anonymous submission" | not built | Final technical report, research-paper style | **Current draft** (§3) |
| 2 | High-Speed Blind Proprioceptive Locomotion for DHAV-Hy (end-term technical report) | `report/xterra_technical_report.{tex,pdf}` | 30 Nov | "Inter IIT 15.0 Robotics Contingent"; `<TEAM_CODE>` unfilled | 24 | 33-day history ending in `sf28_full` | Superseded (§4.1) |
| 3 | Pulsar: a staged, constraint-aware pipeline for high-speed blind locomotion of a wheeled-legged quadruped | `_wa/00004049-final_report.pdf` | 3 Dec (shared 5 Dec) | "team 5709" | 24 | Pulsar S1–S5 design and evidence | Absorbed into #1 (§4.2) |
| 4 | Forensic Speed-Ceiling Diagnostic System, CPG-Launch Coupling Redesign, and Multi-Farm Verification for DHAV-Hy | `part_train/Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.{tex,pdf}` + 2 copies | 22 Nov | "Autonomous Locomotion, Hybrid CPG-RL Control, and Sim-to-Real Verification Team" | 48 | Why Stage-3 dashes stalled; Round-C fix; verification of `C_field_s0` | Historical; wheel law and Pi projection superseded (§4.3) |
| 5 | MK_42 on the Raspberry Pi 4: hardware-in-the-loop test report | `_wa/00003916-MK_42_rpi4_HIL_report.pdf` | 3 Dec | "xTerra"; marked private | 7 | Why MK_42 fails on the Pi | In force, measured (§5) |
| 6 | End-to-End Technical Report: Wheel-Legged Quadruped RL & Edge Deployment | `_wa/00003922-Deepak_One_Month_Report.pdf` | 3 Dec | "Locomotion Engineering & Edge Deployment Team" | 26 | RC_WheelLeg → MK3–MK9 → DAgger v22–v25 → router lineage | MK_42 edge claim contradicted |
| 7 | Comprehensive Standalone Pipeline Analysis … deep-main Locomotion Framework | `_wa/00003148-PIPELINE_ANALYSIS.pdf` | 9 Nov | "Autonomous Wheeled-Quadruped Locomotion Project" | 11 | Ten failure modes of `deep-main` | Historical |
| 8 | Diagnosis and redesign of the wheeled-quadruped gait stack | `_wa/00004014-…pdf`, `_wa/00004018-…md` | 5 Dec | not stated | 6 | Why the FINAL_V3 five-network bundle fails the 86-scenario bench | In force, single runs |
| 9 | Six RMA locomotion policies: performance, evaluation, sim2real readiness and training | `sim2real-policy/report/` | 11 Nov | not stated | 14 | Which RMA checkpoint is sim2real-ready | Historical |
| 10 | Why the 10-Frame Proprioceptive Velocity Estimator Works (Aux-PPO v2) | `Aux-PPO/aux_ppo_v2_estimator_report.{md,pdf}` | PDF 3 Nov | "Locomotion Control Engineering" | 8 | Does the estimator feed the actor real velocity | Historical, simulation only |
| 11 | DRACO-X: Benchmark Results / Policy Benchmark Audit & Technical Answers | `draco/BENCHMARKS.md`, `draco/POLICY_BENCHMARK_ANSWERS.{md,txt}` | 3 Nov | "DRACO-X: VELOX" | — | Answers to the Policy Benchmark spec | Hardware section unsupported |
| 12 | Things to Keep in Mind – XTerra Robotics Simulation Review | `XTerra Robotics Review Meet.pdf` | 22 Nov meet; PDF 23 Nov 00:29 IST | not stated; team notes | 3 | What the organisers reject | Partly superseded (§6) |
| 13 | xTerra End-Term Submission Guidelines | `_wa/00003665-…`, `_wa/00004052-…` | 28 Nov | organiser (Figma export) | 6 | What the report must contain | Organiser; belongs to D13 |
| 14 | XTERRA end-term report template | `_wa/00003920-XTERRA-Report.pdf` | shared 3 Dec | "IIT CODE 5079" | 20 | none: every field is a placeholder | Template (§7) |
| 15 | 5709 Report Templates (Figma plugin) | `figma-report-templates/` | — | "5709" | — | Ten visual designs for the report | Template (§7) |
| 16 | RL Locomotion for a Blind Wheeled Quadruped, Parts A–C; Handwritten Study Notes | `submit/report.pdf`, `submit/Handwritten.pdf` | 30 Oct | one student, name and roll number printed | 2 + 6 | Pre-competition Go1 mock problem | Not DHAV-Hy (§8) |
| 17 | Four project stories | `_wa/00003910-…`, `00003995-…`, `00004003-…`, `00004047-story.md` | 3–5 Dec | one per member | md | Narrative input for the paper | Inputs |
| 18 | Owaki & Ishiguro, A Quadruped Robot Exhibiting Spontaneous Gait Transitions … | `_wa/00003019-s41598-017-00348-9.pdf` | 2017 | external (Sci. Rep.) | 10 | Literature | Belongs to D15 |

## 2. Duplicates

| Files | Hash | Result |
|---|---|---|
| `Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.pdf` in ROOT, `hybrid_gait/`, `part_train/` | `b7483cc4b238` ×3 | Byte-identical, 9,384,943 B |
| `Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.tex`, ROOT vs `part_train/` | `7185ce46583d` vs `a82b539f5b24` | One line differs: `\graphicspath{{part_train/results/}}` vs `{{results/}}`. All 109 figure references resolve under `part_train/results/`. Canonical copy: `part_train/`. |
| `XTerra Robotics Review Meet.pdf`, ROOT vs `_wa/00003520-…` | `816fd3d5b799` ×2 | Identical |
| `report/xterra_technical_report.pdf` vs `_wa/00003682-…` | `e07565cb3169` ×2 | Identical |
| `_wa/00003665-`, `00004052-xTerra Endterm Submission Guidelines.pdf` | `c0ae3b47c926` ×2 | Identical (shared 29 Nov and 6 Dec) |
| `draco/POLICY_BENCHMARK_ANSWERS.md` vs `.txt` | `caaa4cf3dbeb` ×2 | Identical, 20,679 B |
| `_wa/00004018-DIAGNOSIS_AND_REDESIGN.md` vs `light-matter/FINAL_V3_ORIG_STAIR_BUNDLE/diag/` | `c0598cd54083` | Identical |
| `_wa/00004047-story.md` vs ROOT `story.md`; `_wa/00003997-PI_OS_BUDGET_REPORT.md` vs `ops_kit/runs/pi_os_budget/` | `4b9a9614a96b`; `ed1659aa38de` | Identical |
| `_wa/aerofreak_KEY_FACTS.md`, `_wa/aerofreak_AEROFREAK_FILTERED.md` vs `_aerofreak_extract/` | `d71f3a796259`, `9d8d63bbcc1d` | Identical |
| `_wa/00004065-HIL_MASTER.md`, `_wa/00003990-PART_B_PHYSICAL_FACTOR_SETS.md` | `0e60df29abd6`, `bd59397aefd7` | Older than `ops_kit/hil/docs/` (2,598 vs 2,754 lines; 286 vs 364) |
| ROOT `summary.md` vs `hybrid_gait/summary.md` | `000e67f09920` ×2 | Identical; source of #4 |

## 3. The current final report: `overleaf_paper/`

A git clone of an Overleaf project (remote `git.overleaf.com`, branch `main`, clean worktree): 45
tracked files and 16 commits from 5 Dec 19:35 UTC to 6 Dec 06:29 IST, by four committers. Commit
`86414b7` restructured it "as a research paper around the Pulsar pipeline". Commit `9e17679`
dropped the project name from the title and text. No compiled PDF is in the workspace.

| Part | Content |
|---|---|
| `main.tex` (2,212 B) | `article`, 11 pt, A4. Full-bleed `figures/cover.png` (2,596,430 B), then `\input` of 14 section files. Author "Anonymous submission", date "December 2026". |
| `sections/` | `00-abstract`, `01-introduction`, `02-related-work`, `03-problem-formulation`, `04-architecture` (S0–S5, 45,896 B), `05-training`, `06-baselines` (lineage, full commit log, organiser history; 67,493 B), `07-validation` (transfer, actuator fidelity, two-machine HIL), `08-results`, `09-discussion`, `10-conclusion`, appendices `a-reproducibility` (checkpoints, experiments, assets and licences), `b-project-organisation` (workstreams, timeline), `z-references`. About 26.8k words of source; 51 figure and table environments. |
| Figures | 14 in `figures/` plus `cover.png`; 12 in `s3_figures/` (six figures × PDF and PNG). 23 `\includegraphics` calls; 21 resolve. **Missing:** `baselines_timeline.pdf` and `baselines_speed_stability.pdf` (`06-baselines.tex` lines 119, 126). Its `\graphicspath` adds `baseline_figures/`, which exists nowhere in ROOT. |
| `references.bib` (75,008 B) | 242 entries. 45 distinct keys cited, all present. `\nocite{*}` prints all 242. Style `unsrt`. |
| `Rudraneel/` | Two standalone Isaac Sim benchmark documents (`Isaac_Sim.tex`, `isaac_sim_benchmark_documentation.tex`), not included by `main.tex`. |

Abstract claims: P1 (selected policy) reached **9.13 m/s** in organiser evaluation with 5 falls
and 6 self-contact cases; hybrid baseline P2 reached **7.28 m/s** with none. A rolling checkpoint
without the governor had 0 falls and 0 self-contact on the 66-case replay, but leg-floor strikes in
**54/66**. An estimator variant lost **0.53 nats/tick** on a held-out driver. Flattening the export
cut Pi overruns from **847 to 21** per 6,000 calls. Still missing before a release claim: the exact
P1 export, target-board timing for it, and a physical 100 m run.

Defects to fix: (a) §1, §3 and §7 use 2.84–3.01 m/s (33–35 rad/s), but §4 S3 derives its rolling
cap from `τ = 14(1 − ω/45)` and quotes 3.44 m/s (40 rad/s) and 3.87 m/s (45 rad/s); (b) "ranked,
8th of 21" sits beside "(23 teams)" for 21 Nov, while #3 says "8th of 23"; (c) the required path
`report/<team_code>_technical_report.pdf` does not exist.

## 4. Superseded full reports

### 4.1 `report/` — end-term technical report (30 Nov)

Built from `xterra_technical_report.tex` plus 10 `sections/*.tex`. It uses 8 figures (PDF and
PNG) made by `generate_figures.py`; `previews/` holds 24 page PNGs. The figure script's docstring
says its numbers are "sourced directly from workspace repositories", but it reads no file: every
value is a literal. Headline claims: **9.80 m/s** peak, 9.61 m/s cruise, 0 falls on the 100 m flat
dash; nominal S2R peak 8.53 m/s with 40/63 gate passes; 10 kg payload at 5.15 m/s; 302 GPU jobs;
"<3.8 ms p99 (<20 ms budget)"; a 3.44 m/s wheel ceiling (40 rad/s) and a braking cliff at 3.87 m/s
(45 rad/s). It names "IIT Patna" and the repo `deepak_HIM-PPO`, although the organisers asked teams
to hide personal information.

### 4.2 Pulsar `final_report.pdf` (3 Dec)

A 24-page HeadlessChrome print. Cover claims: 7.28 m/s best clean ranked score, "8th of 23
(21 Nov)"; 9.18 m/s peak on the 30 Nov board, "highest of all teams", with 5 falls, so not ranked;
109 design decisions (D1–D109); 87,625 simulated episodes behind S2; 717 commits over 15 repos.
Its "p99 ≤ 10 ms on the robot computer" is a release-gate target, not a measurement.

### 4.3 Round-C report (22 Nov)

LaTeX, with 11 sections. Appendices A–E hold ledgers for 27 PPO policies, 101 dark rollouts, xfarm
scenario ledgers, 41 dark-eval figures and the xfarm telemetry atlas. It expands
`hybrid_gait/summary.md`, the conv "speed-fixes, Round-C and full xfarm testing summary" (conv log
p. 246).

Claims: standing 100 m dash **32.207 → 17.793 s** (−44.8 %) on `C_field_s0`, 17.427 s on
`C_full_s2`, peaks 6.23–6.74 m/s. For `C_field_s0`: farm_speed@3 **84.451** (15/15 courses);
farm_real@3 46.237 (23/24 zero-fall, 264/267); farm_base@1 57.086 (509/516); `combined --sprint`
48/48 at 3.0 m/s; dark battery 101/101 with no falls. Rolling-only ceiling **3.08 m/s**, from
`τ = 14(1 − |ω|/45)` and `crr·N = 0.58 N·m`. The Table 1 hashes still match
`hybrid_gait/submission/`: `final.pt` `c6f12bae609a…` (1,548,659 B), `final_weights.pt`
`397ee649b7f8…`, `deploy.yaml` `b9c166ba141a…`. The report itself records `gate_pass = False`
(torque above 80 % of the available limit for more than 0.1 s). The same-day review (conv log
p. 247) flagged: `final_weights.pt` expects 420 inputs while `final.pt` and the contract use 360;
`vx_max: 8.0` against about 5.8 m/s actually run; the "Pi" timing is laptop ×10.

## 5. Topic reports

- **MK_42 Pi HIL (#5).** Pi 4B Rev 1.5 at 1800 MHz, torch `2.15.0+cu132`, 2–3 Dec. MK_42 takes
  p50 73.8 ms per step against the 20 ms period. About 72 % of control slots reuse a stale action,
  and the robot falls or collides within 2–5 s. A Mac padded to 73 ms reproduces this. A separate
  2.75 m/s dash stall on seed 0 appears with no Pi. The 360-input `dark/submission` composite is
  also over budget on a stock Pi.
- **Deepak report (#6).** Three "final edge candidates": MK_42 75/84 (89.3 %), `rpi_mlp768_s1`
  64/84 (76.2 %), `gear_composite` 9.40 m/s peak. It states a 3.44 m/s rolling ceiling and a
  "∼30 ms system budget", and marks the MK_42 Pi timing "pending", although #5 was shared in the
  team chat about six hours before #6 (3 Dec 04:18 vs 10:07).
- **PIPELINE_ANALYSIS (#7).** `deep-main` at commit `cd306c5`: pitch-over on deceleration, vy/yaw
  blindness (controllability 0.453), 1.66 s of torque saturation, a stall at the 8 cm stair
  (16.6/100), a 3.5–4.5 m/s dead zone. Its §7 summarises the conv-named `WHAT WE DID.md`.
- **DIAGNOSIS_AND_REDESIGN (#8).** 86 scenarios, pass / falls / self-contact:

  | Run | Pass | Falls | Self-contact |
  |---|---|---|---|
  | Bundle, as reported | 46 | 19 | 18 |
  | Rerun, unmodified | 43 | 19 | 18 |
  | Command capped at 2.4 m/s | 77 | 1 | 1 |
  | Cap, plus HoldFast off | 79 | 0 | 1 |

  Two identical runs differ in 9 scenarios, so results move by about ±3. The `train_sf.py` gallop
  was trained on the quadratic P50 leg curve, which gives 2–3× the torque the bench's linear law
  allows at gallop speeds.
- **sim2real-policy (#9).** None of six RMA policies passes the official gate: in each, a wheel
  motor exceeds 80 % of its torque for more than 0.1 s. Best raw result: `c4_r0` (68.6, 3.31 m/s,
  29 gate failures). Fewest failures: `r10k_it399` (6). Stairs and dash are excluded. Trained on
  one RTX 5050 laptop GPU.
- **Aux-PPO (#10).** Simulation only. R² 0.951 (0.985 on sprints, RMSE 0.067 m/s); RMSE against
  wheel odometry −41.1 % on flat sprints, −72.6 % omnidirectional, −60.0 % on curbs. Zeroing v̂
  makes the policy run away to 2.793 m/s; clamping v̂ to 3.2 m/s brakes it to 0.546 m/s. History
  H = 1 → 10 takes RMSE from 0.2624 to 0.1492 m/s (PDF body: 0.2636 → 0.1493). The header's
  "MuJoCo 500 Hz (4× substepping)" does not match 50 Hz × 4. All 7 figures are present.
- **DRACO-X (#11).** Control 42.102 (1 fall) and Combine 41.158 (2 falls); held top speed 3.49 m/s;
  "22.0 kg nominal" (the model is 22.914 kg, D02). `POLICY_BENCHMARK_ANSWERS` §8 presents robot
  tests: test-stand command latency, wheel free-spin at three voltages, a 100 m tarmac sprint,
  BMS logs, chirp bandwidth and friction pulls. The team had no robot (D01: nothing in the
  workspace measures a motor), and `draco/` holds no data for any of them, so §8 is unsupported.

## 6. Organiser-facing documents

**Review meet notes (#12).** Shared in the team chat on 23 Nov; also verbatim as knowledge-file
Appendix V. A policy must first pass a simulation deployability gate (stable posture near stance
height, no self-collision, no erratic motion, tracking of vx, vy and yaw, no drift at zero
command); after it, speed and CoT rank the policies, with CoT from battery power on hardware. Other
points: a 100 m track with no FPV, pushes at any time, no stairs, derated motors so peak torque is
not reliable. Superseded since: "wheel curve to follow" (not available, 2 Dec, D01); "flip the
braking curve for now" (organiser will not share it); size cap and observation document "to
follow" (never posted, `discord_summary.txt` §8).

**End-term guidelines (#13).** Weights: hidden simulation evaluation 25 %, real 100 m dash 60 %,
novelty presentation 5 %, technical report 10 %. The report must cover findings, experiments, ablations, the training setup, the progress timeline,
and every public paper, codebase, pretrained model and dataset with its licence. Path:
`report/<team_code>_technical_report.pdf`. Discord (30 Nov): research-paper style, LaTeX not
required, no page limit, hide personal information.

## 7. Templates

`figma-report-templates/` is a local Figma plugin: `manifest.json`, `code.js` (1,669 lines,
109,891 B, `networkAccess: none`), a README and four preview PNGs. It builds 12 pages: a design
research page, a header/footer components page, and ten designs of 13 A4 pages each (cover,
contents, 10 body pages, references and declarations). The designs are Classic Conference, Journal
Masthead, xTerra Brand, PS Cover Graphics, Swiss Minimal, Telemetry, Map Sheet, Kinetic, Glass
Gradient and Engineering Datasheet. Body text is placeholder bars.

`XTERRA-Report.pdf` (#14) is a 20-page all-placeholder template with a different outline from the
plugin's `OUTLINE`. It prints "IIT CODE 5079". The team code is **5709**: organiser thread
`IIT_5709`, `KEY_FACTS.md`, the plugin, and Pulsar all use it. The 5079 is a transposition.

## 8. Pre-competition submission: `submit/`

Both files are dated 30 Oct, before the 1 Nov starter release, and neither is about DHAV-Hy. Both
print a student's name and roll number. The rest of `submit/` is code, configs and videos
(D08, D14, D19).

| File | Pages | Content |
|---|---|---|
| `report.pdf` | 2 | Parts A–C of a Unitree Go1 mock problem: PPO (SB3) in MuJoCo. Part B: mean vx 0.53 m/s, tracking error 0.093 m/s (0.097 m/s under a 45 N push), fall rate 0.10 (0.20). Part C: wheeled Go1, PPO [128, 128], ~250k steps. |
| `Handwritten.pdf` | 6 | 2 typeset pages plus 4 notebook photos |

## 9. Latency figures quoted in these reports

**REAL** is measured on the Pi and the robot has it too; **MODEL** is robot hardware the rig cannot
measure (assumptions until calibrated on the robot); **RIG** exists only on this bench. The ×1.40
"stock Pi" scaling is also an assumption. No report times the current
`dark/submission/final.pt` (`43eb9758ef52`) on a Pi. A 5 Dec HIL bench (`runs/hil_bench/20261205_003535/`,
D06) holds job specs for it, but no results.

| Source | Figure as quoted | Parts | RIG reached the simulated robot? |
|---|---|---|---|
| #4 §8; `hybrid_gait/submission/MODEL_CARD.md` | M4 1-thread mean 0.5188 / p99 0.7968 ms; `xfarm check` p50 0.556 / p99 0.734 ms; "RPi Cortex-A76" ≈5.19 / ≈7.97 ms | Mac compute only, not REAL. The Pi figure is M4 × 10, assumed, for the Pi 5 core; the robot's Pi 4B is Cortex-A72 (D01). No Pi I/O, MODEL or RIG; no split. | No rig; the Pi was offline (ssh exit 255) |
| #2 | "<3.8 ms p99" = beta6 `final_fast.pt` 2.2 ms mean / 3.8 ms p99, "single-core CPU"; S3 wrappers 3.21–3.36 ms p99 | Lump compute on an unnamed host CPU, not REAL; no split | No rig |
| #5, `latency_check.py` on the Pi | MK_42 idle 65.05/67.69 ms, with daemons 73.81/75.62 ms, stock p99 106.2 ms. 360-input `dark/submission` (2–3 Dec composite): 13.69/17.02 ms, with daemons 15.24/19.48 ms, stock 27.4 ms. `v23_s0`: 3.61/3.95 ms, stock 5.5 ms | REAL compute only (Pi I/O not included); MODEL 0; RIG 0 | No (Pi alone) |
| #5, HIL runs | Policy on the Pi: step ≈73 ms "incl. transport", 72 % stale; network ≈1.5 ms | REAL compute ≈73 + RIG (Ethernet + Mac) ≈1.5; MODEL not reported | **Yes.** Targets were applied after "Pi compute + round trip". The earlier live session ran wall-clock (compute median 73.1 ms vs round trip 83 ms, so RIG ≈10 ms). These HIL outcomes understate the policy and need a rerun before use as scores. The verdict rests on REAL compute alone, confirmed by the padded-Mac runs. |
| #5, `v23_s0` bench | TorchScript 1T p99 3.381 ms; 50 Hz loop p99 3.809 ms; 0 missed deadlines in 120 s | REAL compute | No |
| `PI_OS_BUDGET_REPORT.md` (5 Dec) | RARL `MODEL_A` p50 5.853 / p99 7.173 ms (7.824 ms after soak). Pi prep p50 0.939 / p99 1.390 ms. Loop jitter p99 0.070 ms | REAL compute + REAL Pi prep; MODEL 0; RIG 0 (the source's own split). The `xterra-live` viewer service, a rig-only load, ran inside REAL. | No |
| #1 `tab:pi-latency` | F13f paced: 16.99 / 26.16 ms, 847/6,000 calls over 20 ms. Fastpath: 7.92 / 17.90 ms, 21/6,000. `v23_s0`: 3.90 / 4.46 ms, 0/6,000 | REAL compute | No |
| #1 `tab:pi-latency` | Archived HIL: flat 15.47 / 26.95 ms (85/439 over), terrain 18.79 / 27.31 ms (140/331). RARL `MODEL_A` under Pi viewer load: 11.22 / 15.17 ms | Pi compute. HIL checkpoint unrecorded; MODEL/RIG not split. The viewer load is rig-only, so the RARL figure overstates. | HIL rows: not established. The paper says wall-clock viewer runs "can include rig delay". |
| #1; knowledge file §2 | 90 s HIL hold: compute p99 18.10 ms, 34 ticks over 20 ms. Applied mean 20.3 ms = REAL 15.8 (compute 15.4 + Pi I/O 0.4) + MODEL 4.5 + RIG 0.0. RIG p99 ≈1.6 ms measured, not applied. 0 dropped | As stated; MODEL components not split in the source | No. Checkpoint unresolved. |
| Knowledge-file App. H (finalists A/B, 600→768→512→256→16) | `latency_check`: A 6.18/6.51 ms, B 6.01/6.32 ms; stock 9.13 / 8.88 ms. `dash100` applied 12.3 ms = REAL 7.8 (compute ≈7.4 + I/O ≈0.4) + MODEL 4.4 + RIG 0.0 (B: REAL 8.0) | As stated | No |
| #6 Table 18 | `v23_s0` TorchScript 1T median 3.407 / p99 3.524 ms; loop p99 4.463 ms | REAL compute | No |
| #10 | Estimator + actor "under 0.18 ms on CPU" | Host compute, not REAL | No rig |
| #11 | 0.22 ms "on Raspberry Pi 5 / Jetson Orin Nano"; command latency 38.2 ms mean / 44.5 ms p99 "on a test stand" | Lump figures, parts unknown | Unsupported: wrong board, no robot, no data |
| `dark/submission/MODEL_CARD.md` | "~0.13 ms x86; ~3–5 ms on Raspberry Pi 4" | Lump, no split | Contradicted by the same-shape finalists (6.32–6.51 ms p99 on a faster-than-stock Pi); see D07 |
| #3 | "p99 ≤ 10 ms on the robot computer" | Release-gate target, not a measurement | — |

## 10. Superseded and contradicted claims

| Claim | Where | In force now |
|---|---|---|
| Wheel-only ceiling 3.44 m/s (40 rad/s) or 3.87 m/s (45 rad/s) | #2, #6, MAX_SPEED_PROOF T1, #1 §4 S3 | Real wheel max 33–35 rad/s gives 2.84–3.01 m/s (D01; knowledge file §12.3) |
| Rolling-only ceiling 3.08 m/s | #4 §3.1 | Built on the 45 rad/s command clip (D01) |
| MAX_SPEED_PROOF: ceiling 16.40 m/s (17.33 with the URDF knee range), bound 13.22 m/s, constructed gait 8.617 m/s | conv log pp. 238–243; knowledge-file App. D | Wheel terms use 45 or 40 rad/s; D01 marks the proof superseded |
| `sf28_full` is `dark/submission/final.pt`: 9.80 m/s, 0 driven falls | #2 | Replaced 1–4 Dec (`dark/` commits `5ac16ed`, `2ae2e90`, `53e0e01`, `93fb117`: single 768 MLP). The 9.80 m/s was in the team's simulator. The organiser board on 30 Nov showed 9.18 m/s with 5 falls and 6 self-contacts (#1 §6, #3). |
| The sf-chain gallop is sound | #2 | #8: trained on 2–3× the bench's gallop torque |
| Compute "<3.8 ms p99" | #2 | 360-input composite on the Pi: p99 17.02 ms idle, 19.48 ms with daemons, 27.4 ms stock estimate (#5) |
| Pi ≈7.97 ms p99 | #4, Round-C model card | ×10 assumption on the wrong core; never measured |
| MK_42 is an edge candidate | #6 | p50 73.8 ms on the Pi; fails in 2–5 s (#5) |
| ~3–5 ms on Pi 4 | `dark/submission` model card | 6.32–6.51 ms p99 measured for the same shape (D07) |
| Robot hardware tests | #11 §8 | No robot and no data |
| Wheel curve and braking curve to follow; size cap and observation document to follow | #12 | Not available; will not be shared; never posted |

## 11. Conv-named documents

| Conv entry | In ROOT? | Where the content is | Conv log |
|---|---|---|---|
| `/workspace/project_docs/DHAV-Hy_project_knowledge.md` | Yes, as ROOT `DHAV-Hy_project_knowledge.md` (661,527 B, 10,440 lines, `13fbdd3a7d16`) | 15 sections plus Appendices A–W; owned by D12 | pp. 251–253 |
| Knowledge-file sections: timeline; reward breakdown; checks and correlation; assumptions; gaps | Yes | §1 (line 42), §7 (484), §8 (560), §11 (748), §14 (878) | p. 252 |
| `REWARD_TERMS.md`, `.pdf`; `/workspace/reward_audit/REWARD_TERMS.md` | Only inside `max_speed_and_reward_pack.zip` (`reward_audit/`, 30 Nov) | Zip holds the final 758-line `.md` (`ef0a5ee98df2`) and the 22-page `.pdf`; the 2.3 MB `.html` named in chat is not in it. Sanitised copy in knowledge-file App. B ("Reward terms and overlaps", 20 Nov). Per chat the .md grew 628 → 695 → 758 lines. | pp. 208–215 |
| `/workspace/reward_audit/doc_fill.md`; Google Doc reward-term audit | `doc_fill.md` only inside the zip (398 lines, `f2de595b6b17`); the Google Doc is not in ROOT | Fill-in text for, and contents of, the "Reward terms and overlaps" Google Doc; same content as App. B | pp. 201–208 (`doc_fill` on 206–207) |
| Team-checklist Google Doc | No (Google Doc) | Kaggle, Colab and GitHub tracker with a token column; secrets, do not copy | pp. 10–18, 31, 34 |
| `MAX_SPEED_PROOF.md`, `.pdf` | Only inside `max_speed_and_reward_pack.zip` (`max_speed/`, 30 Nov) | Zip holds `.md` (481 lines, `c17367f03e97`), `.pdf` (12 pages), `.html`, the six `fig_*.png` (D14) and two `t4_*.json`. Also knowledge-file App. D (lines 2135–2624) and §12. Named in the conv log from p. 241 (02:04 IST). Superseded (D01). | pp. 238–243 |
| `deep/WHAT_WE_DID.md` | No (not under `deep/` or `deep_arch/`) | From `deep-main`; summarised in #7 §7 | p. 198 |
| `hybrid_gait/results/RESULT_phase0.md` | Yes: three identical copies (`8f516dbbf59b`) in `hybrid_gait/`, `dark/hybrid_gait/`, `ops_kit/runs/org_shadow/hybrid_gait/` | T19 phase-0 skills matrix (16 Nov, 34 lines). A results table, so D05. | p. 202 |
| `docs/v0_3.md` | Yes: `xfarm/docs/v0_3.md` (242 lines, `0ba3c9227833`) | xfarm 0.3 / suite v1.2.1 release doc | pp. 73, 112 |
| `docs/v1_2.md` | Yes: `environments/docs/v1_2.md` (263 lines, `e6e5d5e96681`); identical in `sim2real-bench/`, `saipipeline1/…`, `xfarm/experiments/…` | Suite v1.2 doc | pp. 73, 92 |
| `Meet.pdf` | As `XTerra Robotics Review Meet.pdf` (#12) | — | p. 248 |
| Conv report: speed-fixes, Round-C and xfarm testing summary (22 Nov) | Yes: ROOT `summary.md` = `hybrid_gait/summary.md` (191 lines) | Knowledge-file App. A; expanded into #4 | pp. 246–247 |

## 12. Consequences

- **Submit from `overleaf_paper/` only.** Build it, add the two baseline figures, align the §4 S3
  wheel cap with 33–35 rad/s, reconcile "8th of 21/23", and save it as
  `report/5709_technical_report.pdf`.
- **Do not quote headline numbers from #2, #3, #4 or #6 without the §10 corrections.**
- **Never cite a laptop number or a ×10 projection as Pi latency.** Use only Pi-measured REAL
  numbers, split as in §9.
- **Rerun any HIL run where RIG reached the robot before using it as a score** (#5 HIL runs, the
  live session). The MK_42 compute verdict stands without them.
- **Strip personal information before anything leaves the team.** #2 names the institution and a
  member's repo; `submit/` prints a name and roll number.
- **Discard DRACO's hardware section.** None of it was measured on DHAV-Hy.

## 13. Corrections to D11 membership

| Entry | Problem | Moved to |
|---|---|---|
| `_wa/_chat.txt` | Chat export, not a report | D17 |
| `_wa/aerofreak_KEY_FACTS.md`, `_wa/aerofreak_AEROFREAK_FILTERED.md` | Byte-identical to `_aerofreak_extract/` | D17 (duplicate) |
| `_wa/00003665-` and `00004052-xTerra Endterm Submission Guidelines.pdf` | Organiser rules; two identical copies | D13 |
| `_wa/00003019-s41598-017-00348-9.pdf` | External paper (Owaki 2017) | D15 |
| `_wa/00003996-HIL_SETUP.pdf`, `00004065-HIL_MASTER.md`, `00003990-PART_B_PHYSICAL_FACTOR_SETS.md` | HIL docs; older copies of `ops_kit/hil/docs/` | D06 |
| `_wa/00003997-PI_OS_BUDGET_REPORT.md` | Pi timing report; identical to `ops_kit/runs/pi_os_budget/` | D07 |
| `_wa/00003682-xterra_technical_report.pdf`, `_wa/00003520-XTerra Robotics Review Meet.pdf` | Duplicates of `report/` and the ROOT PDF | Keep one copy here |
| `/workspace/project_docs/DHAV-Hy_project_knowledge.md` | Box path of the ROOT file that D12 owns | D12 |
| `REWARD_TERMS.*`, `/workspace/reward_audit/*`, `MAX_SPEED_PROOF.*` | Not loose in ROOT; all are inside `max_speed_and_reward_pack.zip` (unlisted). Also listed in D15, D20 and D01. | List as zip paths: `max_speed/MAX_SPEED_PROOF.*` here (superseded, D01), `reward_audit/` in D15 |
| `deep/WHAT_WE_DID.md` | Not in the workspace (conv only); content survives in #7 | Keep as conv-only |
| `hybrid_gait/results/RESULT_phase0.md` | Results table, already in D05 | D05 |
| `docs/v0_3.md`, `docs/v1_2.md` | Release docs at `xfarm/docs/` and `environments/docs/` | D12 |
| `Meet.pdf` | Same document as `XTerra Robotics Review Meet.pdf` | Merge into that entry |
| Add: ROOT `summary.md` / `hybrid_gait/summary.md` | The conv 22 Nov summary and source of #4; only the ROOT copy is listed (D12) | D11 |
| Add as cross-reference: ROOT `story.md`, `dark-horse/docs/technical_report.md` | Writeups listed under D12: a story, and the 7 Nov "DHAV-Hy speed report" (298 lines) | D12, cited here |

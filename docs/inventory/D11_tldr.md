# D11 TLDR — Reports, papers & writeups

Source: `D11_reports_papers_writeup.md`. The current final report is `overleaf_paper/` (source
only, no PDF, two figures missing). Most earlier reports predate the 3 Dec wheel correction
(33–35 rad/s) and the Pi 4 measurements, so their wheel ceilings and "Pi" latencies are
superseded or contradicted.

## Catalogue

`_wa/` = `_whatsapp_xterra_extract/docs/`.

| # | Report | Path | Date | Pages | Status |
|---|---|---|---|---|---|
| 1 | Staged, Uncertainty-Aware Learning … Wheeled-Legged Quadruped ("Anonymous submission") | `overleaf_paper/` | 5–6 Dec | not built | **Current draft** |
| 2 | End-term technical report ("Inter IIT 15.0 Robotics Contingent", `<TEAM_CODE>` unfilled) | `report/xterra_technical_report.{tex,pdf}` | 30 Nov | 24 | Superseded |
| 3 | Pulsar ("team 5709") | `_wa/00004049-final_report.pdf` | 3 Dec (shared 5 Dec) | 24 | Absorbed into #1 |
| 4 | Round-C: Forensic Speed-Ceiling Diagnostic … | `part_train/Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.{tex,pdf}` + 2 copies | 22 Nov | 48 | Wheel law and Pi projection superseded |
| 5 | MK_42 on the Raspberry Pi 4: HIL test report | `_wa/00003916-…` | 3 Dec | 7 | In force, measured |
| 6 | Deepak one-month end-to-end report | `_wa/00003922-…` | 3 Dec | 26 | MK_42 edge claim contradicted |
| 7 | PIPELINE_ANALYSIS (`deep-main`) | `_wa/00003148-…` | 9 Nov | 11 | Historical |
| 8 | DIAGNOSIS_AND_REDESIGN | `_wa/00004014-…pdf`, `00004018-…md` | 5 Dec | 6 | In force, single runs |
| 9 | Six RMA policies | `sim2real-policy/report/` | 11 Nov | 14 | Historical |
| 10 | Aux-PPO v2 estimator report | `Aux-PPO/aux_ppo_v2_estimator_report.{md,pdf}` | PDF 3 Nov | 8 | Historical, sim only |
| 11 | DRACO-X benchmarks / answers | `draco/BENCHMARKS.md`, `POLICY_BENCHMARK_ANSWERS.{md,txt}` | 3 Nov | — | Hardware section unsupported |
| 12 | Things to Keep in Mind – XTerra Robotics Simulation Review | `XTerra Robotics Review Meet.pdf` | 22 Nov meet; PDF 23 Nov 00:29 IST | 3 | Partly superseded |
| 13 | xTerra End-Term Submission Guidelines | `_wa/00003665-`, `00004052-…` | 28 Nov | 6 | Organiser; D13 |
| 14 | XTERRA report template ("IIT CODE 5079") | `_wa/00003920-XTERRA-Report.pdf` | shared 3 Dec | 20 | All placeholders |
| 15 | 5709 Report Templates (Figma plugin) | `figma-report-templates/` | — | — | Template |
| 16 | Go1 mock problem; handwritten notes | `submit/report.pdf`, `submit/Handwritten.pdf` | 30 Oct | 2 + 6 | Not DHAV-Hy; name and roll number printed |
| 17 | Four project stories | `_wa/00003910-`, `00003995-`, `00004003-`, `00004047-story.md` | 3–5 Dec | md | Inputs |
| 18 | Owaki & Ishiguro 2017 (Sci. Rep.) | `_wa/00003019-…` | 2017 | 10 | D15 |

## Duplicates

| Files | Hash | Result |
|---|---|---|
| Round-C PDF in ROOT, `hybrid_gait/`, `part_train/` | `b7483cc4b238` ×3 | Identical, 9,384,943 B |
| Round-C `.tex`, ROOT vs `part_train/` | `7185ce46583d` vs `a82b539f5b24` | Only `\graphicspath` differs; 109 figure refs resolve under `part_train/results/`; canonical `part_train/` |
| Review Meet PDF ×2; tech report PDF ×2; Endterm guidelines ×2; `POLICY_BENCHMARK_ANSWERS.md` = `.txt` | `816fd3d5b799`; `e07565cb3169`; `c0ae3b47c926`; `caaa4cf3dbeb` | Identical (POLICY_BENCHMARK 20,679 B) |
| DIAGNOSIS md; story.md; PI_OS_BUDGET; Aerofreak ×2 | `c0598cd54083`; `4b9a9614a96b`; `ed1659aa38de`; `d71f3a796259`, `9d8d63bbcc1d` | Identical to `light-matter/…/diag`, ROOT `story.md`, `ops_kit/runs/pi_os_budget/`, `_aerofreak_extract/` |
| HIL_MASTER, PART_B | `0e60df29abd6`, `bd59397aefd7` | Older than `ops_kit/hil/docs/` (2,598 vs 2,754; 286 vs 364 lines) |
| ROOT `summary.md` = `hybrid_gait/summary.md` | `000e67f09920` | Source of #4 |

## Overleaf paper (#1)

| Item | Value |
|---|---|
| Repo | Overleaf clone, `main`, clean; 45 files; 16 commits 5 Dec 19:35 UTC – 6 Dec 06:29 IST; 4 committers. `86414b7` restructured around Pulsar; `9e17679` dropped project name |
| `main.tex` | 2,212 B; `article` 11 pt A4; cover `figures/cover.png` (2,596,430 B); 14 `\input` sections |
| Sections | 00 abstract … 10 conclusion, appendices a (reproducibility), b (organisation), z (references); `04-architecture` 45,896 B; `06-baselines` 67,493 B; ≈26.8k words; 51 figure/table environments |
| Figures | 14 + cover in `figures/`, 12 in `s3_figures/`; 23 `\includegraphics`, 21 resolve. **Missing** `baselines_timeline.pdf`, `baselines_speed_stability.pdf` (`06-baselines.tex` l. 119, 126; `baseline_figures/` absent) |
| `references.bib` | 75,008 B; 242 entries; 45 cited keys, all present; `\nocite{*}`; `unsrt` |
| `Rudraneel/` | 2 standalone Isaac Sim `.tex`, not included |
| Abstract | P1 **9.13 m/s**, 5 falls, 6 self-contacts; P2 **7.28 m/s**, none; rolling no-governor 0/0 but leg strikes **54/66**; estimator −**0.53 nats/tick**; Pi overruns **847 → 21** /6,000 |
| Defects | §4 S3 uses 3.44/3.87 m/s (`τ = 14(1 − ω/45)`) vs 2.84–3.01 m/s in §1/§3/§7; "8th of 21" vs "(23 teams)" (#3: "8th of 23"); no `report/<team_code>_technical_report.pdf` |

## Superseded full reports

| Report | Headline claims | Problems |
|---|---|---|
| #2 `report/` | **9.80** peak / 9.61 cruise m/s, 0 falls; S2R 8.53 m/s, 40/63; 10 kg at 5.15 m/s; 302 GPU jobs; "<3.8 ms p99"; 3.44/3.87 m/s ceilings | 10 sections, 8 figures, 24 previews; `generate_figures.py` reads no file; names "IIT Patna", `deepak_HIM-PPO` |
| #3 Pulsar | 7.28 m/s "8th of 23 (21 Nov)"; 9.18 m/s on 30 Nov board, 5 falls; D1–D109; 87,625 episodes; 717 commits / 15 repos | HeadlessChrome print; "p99 ≤ 10 ms" is a target |
| #4 Round-C | 32.207 → **17.793 s** (−44.8 %), 17.427 s `C_full_s2`, peaks 6.23–6.74 m/s; farm_speed@3 **84.451** (15/15); farm_real@3 46.237 (23/24, 264/267); farm_base@1 57.086 (509/516); 48/48 at 3.0 m/s; 101/101; ceiling 3.08 m/s (`τ = 14(1 − \|ω\|/45)`, `crr·N = 0.58 N·m`) | 11 sections + App. A–E (27 policies, 101 rollouts, 41 figures); hashes `c6f12bae609a…` (1,548,659 B), `397ee649b7f8…`, `b9c166ba141a…` match; `gate_pass = False`; review p. 247: 420 vs 360 inputs, `vx_max: 8.0` vs ~5.8, Pi = laptop ×10 |

## Topic reports

| Report | Key facts |
|---|---|
| #5 MK_42 | Pi 4B Rev 1.5, 1800 MHz, torch `2.15.0+cu132`; p50 73.8 ms/step; ~72 % stale; falls in 2–5 s; Mac padded to 73 ms reproduces; 2.75 m/s stall without Pi; 360-input composite over budget on stock Pi |
| #6 Deepak | MK_42 75/84 (89.3 %), `rpi_mlp768_s1` 64/84 (76.2 %), `gear_composite` 9.40 m/s; 3.44 m/s ceiling; "∼30 ms budget"; MK_42 Pi "pending" though #5 shared 04:18 vs #6 10:07 (3 Dec) |
| #7 PIPELINE | `cd306c5`; pitch-over; controllability 0.453; 1.66 s saturation; 8 cm stair 16.6/100; 3.5–4.5 m/s dead zone; §7 = `WHAT WE DID.md` |
| #8 DIAGNOSIS | 86 scenarios pass/falls/self-contact: bundle 46/19/18, rerun 43/19/18, cap 2.4 m/s 77/1/1, + HoldFast off 79/0/1; ±3 (9 scenarios differ); gallop trained on 2–3× bench torque |
| #9 sim2real | 0/6 pass gate (wheel >80 % torque >0.1 s); `c4_r0` 68.6, 3.31 m/s, 29 failures; `r10k_it399` 6; RTX 5050 |
| #10 Aux-PPO | R² 0.951 (0.985 sprints, RMSE 0.067); −41.1 / −72.6 / −60.0 % vs odometry; zeroed v̂ 2.793 m/s, clamped 0.546 m/s; H 1→10 RMSE 0.2624 → 0.1492 (body 0.2636 → 0.1493); "500 Hz (4×)" ≠ 50 Hz × 4 |
| #11 DRACO | 42.102 (1 fall) / 41.158 (2 falls); 3.49 m/s; "22.0 kg" (model 22.914 kg); §8 robot tests unsupported (no robot, no data) |

## Organiser documents, templates, `submit/`

| Item | Content |
|---|---|
| #12 Review meet | Deployability gate (posture, no self-collision, vx/vy/yaw tracking, no zero-command drift), then speed + CoT (battery power); 100 m, no FPV, pushes anytime, no stairs, derated motors. Superseded: wheel curve (not available, 2 Dec), braking flip (will not share), size cap / obs doc (never posted). Knowledge App. V |
| #13 Guidelines | Sim 25 %, real 100 m 60 %, novelty 5 %, report 10 %; findings, ablations, setup, timeline, papers/code/models/datasets with licences; `report/<team_code>_technical_report.pdf`; Discord 30 Nov: paper style, LaTeX optional, no page limit, hide personal info |
| #15 Figma | `code.js` 1,669 lines, 109,891 B, `networkAccess: none`; 12 pages: research, components, 10 designs × 13 A4 pages (Classic Conference, Journal Masthead, xTerra Brand, PS Cover Graphics, Swiss Minimal, Telemetry, Map Sheet, Kinetic, Glass Gradient, Engineering Datasheet); placeholder bars |
| #14 Template | 20 pages, placeholders, different outline; "5079" is a transposition of **5709** |
| #16 `submit/` | `report.pdf` 2 pp: Go1 PPO (SB3), vx 0.53 m/s, error 0.093 (0.097 at 45 N push), fall 0.10 (0.20), wheeled Go1 [128, 128] ~250k steps. `Handwritten.pdf` 6 pp (2 typeset + 4 photos) |

## Latency figures (REAL / MODEL / RIG)

No report times the current `dark/submission/final.pt` (`43eb9758ef52`) on a Pi; `runs/hil_bench/20261205_003535/` holds job specs only.

| Source | Figure | Parts | RIG reached robot? |
|---|---|---|---|
| #4, Round-C card | M4 0.5188 / 0.7968 ms; `xfarm check` 0.556 / 0.734; "Cortex-A76" ≈5.19 / ≈7.97 | Mac only; ×10 assumed, wrong core (Pi 4B = A72); no split | No rig (ssh 255) |
| #2 | beta6 2.2 / 3.8 ms; S3 3.21–3.36 p99 | Host lump, not REAL | No rig |
| #5 `latency_check` | MK_42 65.05/67.69, daemons 73.81/75.62, stock 106.2; 360-input 13.69/17.02, 15.24/19.48, stock 27.4; `v23_s0` 3.61/3.95, stock 5.5 | REAL compute; MODEL 0; RIG 0 | No |
| #5 HIL | ≈73 ms "incl. transport", 72 % stale | REAL ≈73 + RIG ≈1.5; MODEL not reported | **Yes**; live wall-clock 73.1 vs 83 ms (RIG ≈10). Rerun before scoring; compute verdict stands |
| #5 `v23_s0` bench | 1T p99 3.381; loop p99 3.809; 0 missed / 120 s | REAL compute | No |
| PI_OS_BUDGET | `MODEL_A` 5.853 / 7.173 (7.824 soak); prep 0.939 / 1.390; jitter 0.070 | REAL compute + prep; `xterra-live` (rig load) inside REAL | No |
| #1 table | F13f 16.99/26.16 (847/6,000); fastpath 7.92/17.90 (21); `v23_s0` 3.90/4.46 (0) | REAL compute | No |
| #1 table | HIL flat 15.47/26.95 (85/439), terrain 18.79/27.31 (140/331); RARL viewer 11.22/15.17 | Pi compute; MODEL/RIG unsplit; viewer overstates | HIL: not established |
| #1; knowledge §2 | 90 s hold: p99 18.10, 34 over; applied 20.3 = REAL 15.8 (15.4 + 0.4) + MODEL 4.5 + RIG 0.0; RIG p99 ≈1.6 not applied | MODEL components not split | No |
| App. H finalists | A 6.18/6.51, B 6.01/6.32; stock 9.13 / 8.88; applied 12.3 = REAL 7.8 (≈7.4 + ≈0.4) + MODEL 4.4 + RIG 0.0 (B REAL 8.0) | As stated | No |
| #6 Table 18 | `v23_s0` 3.407 / 3.524; loop 4.463 | REAL compute | No |
| #10; #11 | 0.18 ms CPU; 0.22 ms "Pi 5 / Jetson", 38.2 / 44.5 ms test stand | Lumps; #11 unsupported | No rig |
| `dark/submission` card | "~3–5 ms on Pi 4" | Lump | Contradicted: 6.32–6.51 ms p99 (D07) |

## Superseded claims

| Claim | Now |
|---|---|
| 3.44 / 3.87 m/s wheel ceilings; 3.08 m/s rolling | 33–35 rad/s → 2.84–3.01 m/s (D01) |
| MAX_SPEED_PROOF 16.40 (17.33) / 13.22 / 8.617 m/s | Superseded (D01) |
| `sf28_full` = submission, 9.80 m/s | Replaced 1–4 Dec (`dark/` `5ac16ed`, `2ae2e90`, `53e0e01`, `93fb117`); board 9.18 m/s, 5 falls, 6 self-contacts |
| sf gallop sound; "<3.8 ms p99" | 2–3× torque (#8); composite 17.02 / 19.48 / 27.4 ms (#5) |
| Pi ≈7.97 ms; MK_42 edge candidate; ~3–5 ms Pi 4 | ×10 assumption; 73.8 ms; 6.32–6.51 ms |

## Conv-named documents

| Entry | In ROOT? | Where | Conv pp. |
|---|---|---|---|
| Knowledge file | Yes (661,527 B, 10,440 lines, `13fbdd3a7d16`); §1 l.42, §7 484, §8 560, §11 748, §14 878 | D12 | 251–253 |
| `REWARD_TERMS.*`, `reward_audit/*`, reward Google Doc | Only in `max_speed_and_reward_pack.zip`: 758-line `.md`, 22-page `.pdf`, `doc_fill.md` 398 lines; no `.html`; Google Doc not in ROOT | App. B (sanitised; 628 → 695 → 758 lines) | 201–215 |
| Team-checklist Google Doc | No | Token column; do not copy | 10–18, 31, 34 |
| `MAX_SPEED_PROOF.*` | Only in the zip: `.md` 481 lines, `.pdf` 12 pages, `.html`, 6 figures | App. D (l. 2135–2624), §12; superseded | 238–243 |
| `deep/WHAT_WE_DID.md` | No | #7 §7 | 198 |
| `RESULT_phase0.md` | Yes ×3 (`8f516dbbf59b`, 34 lines) | D05 | 202 |
| `docs/v0_3.md`, `docs/v1_2.md` | `xfarm/docs/` (242, `0ba3c9227833`); `environments/docs/` (263, `e6e5d5e96681`, ×4) | D12 | 73, 92, 112 |
| `Meet.pdf`; 22 Nov summary | = #12; = `summary.md` (191 lines) | — ; App. A, #4 | 248; 246–247 |

## Consequences

| Action | Detail |
|---|---|
| Submit `overleaf_paper/` only | Build; add 2 baseline figures; align §4 S3 to 33–35 rad/s; reconcile "8th of 21/23"; save `report/5709_technical_report.pdf` |
| Quote carefully | No #2/#3/#4/#6 headline without corrections; no laptop or ×10 number as Pi latency; rerun HIL where RIG reached the robot |
| Clean up | Strip personal info (#2 institution and repo; `submit/` name and roll number); discard DRACO §8 |

## Membership corrections

| Entry | Moved to |
|---|---|
| `_wa/_chat.txt`; Aerofreak copies | D17 |
| Endterm guidelines ×2; Owaki 2017 paper | D13; D15 |
| HIL_SETUP, HIL_MASTER, PART_B; PI_OS_BUDGET_REPORT | D06; D07 |
| Duplicate tech report, Review Meet copy | Keep one here |
| Knowledge-file box path; `docs/v0_3.md`, `docs/v1_2.md` | D12 |
| REWARD_TERMS, reward_audit, MAX_SPEED_PROOF | Zip paths in `max_speed_and_reward_pack.zip` (proof here, superseded; reward audit D15) |
| WHAT_WE_DID | Conv-only |
| `RESULT_phase0.md`; `Meet.pdf` | D05; merge with Review Meet |
| Add `summary.md` (ROOT + `hybrid_gait/`) | D11 |
| Cross-ref ROOT `story.md`, `dark-horse/docs/technical_report.md` (7 Nov, 298 lines) | D12 |

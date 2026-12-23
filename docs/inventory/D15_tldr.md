# D15 TLDR — research notes, reading list, reward audit

Source: `D15_research_notes_writeup.md`. The team's real literature review is `pulsar-design/reports/research_2026-11-02.md`, filed
under D12. `REWARD_TERMS.md` (final 758-line revision) and `doc_fill.md` are in the workspace only inside
`max_speed_and_reward_pack.zip` (`reward_audit/`); Appendix B of the knowledge file is a sanitised copy.

## Inventory

None of these files is tracked by git (enclosing repo `/Users/par_04/code_playground`), so dates are mtimes. There are no latency measurements.

| Path | Bytes | Lines | mtime | sha256 |
|---|--:|--:|---|---|
| `reports/Wheel Legged Terrain Survey.md` (H1 "Map Wheel Legged Terrain Options"; merge of the 3 notes) | 10,218 | 44 | 2026-11-14 01:39 | `43283651fc65` |
| `research_notes/Wheel Legged Terrain Survey/terrain_taxonomy.md` | 11,507 | 85 | 2026-11-14 01:38 | `b1052baf5e53` |
| `research_notes/.../isaac_projects.md` | 10,589 | 84 | 2026-11-14 01:38 | `6a44816a6515` |
| `research_notes/.../other_simulators.md` | 9,059 | 56 | 2026-11-14 01:38 | `6017ecdc5ab3` |
| `go1_velocity_rl/devices/mock_resources_digest.md` | 7,301 | 111 | 2026-10-30 17:38 | `b46d5437bb64` |
| `go1_velocity_rl/devices/mock_resources_combined.md` | 116,068 | 2,288 | 2026-10-30 17:36 | `15fd2bcf8b5f` |
| `go1_velocity_rl/devices/mock_resources_extract.json` | 176,524 | 140 | 2026-10-30 17:36 | `a56696dbeee1` |

`du -sh`: `reports/` 12 KB, `research_notes/` 36 KB, `devices/` 300 KB. No two files are byte-identical.

## Terrain survey (DHAV-1W terrain catalog for the `environments` repo)

"Supported" means a generator or config exists in code, or a runnable option is documented; a video does not count. The 15 sources are 11 GitHub repos, 3 papers and 1 API doc.

| Source | Taken from it | Cites |
|---|---|--:|
| `clearlab-sustech/Wheel-Legged-Gym` | flat, ±pyramid slope ≤ 0.5, rough ±(0.05 + 0.05·d) m (5 mm quant.), stairs 0.05 + 0.18·d m on 0.7 m treads, 20 obstacles 0.05 + 0.1·d m, stones 1.5·(1.05 − d) m, gaps/pits 1·d m; 8 m tiles, 10 × 20 grid, `[0.2, 0.2, 0.2, 0.1, 0.2, 0.1]` | 12 |
| `lbnmahs/quadrrl`, `SJTU-MKH/robot_lab` | rough-velocity task IDs: Go2W, B2W, M20, ZSL1W (+ Tita, Dog-W); no terrain menu | 6, 4 |
| `zyicome/Wheel-Legged-Lab` | reactive vs perceptive; steps 1.5–4.5 cm, roughness 0–3.5 cm, 15-ray scan (5 × 3) | 4 |
| `Albusgive/wheel_legged_genesis`, `EmberLuo/wheel_quadruped_genesis`, `kjzju/go2w_rl_gym` | terrain names for the first only | 5, 4, 4 |
| `MickyasTA/wheeled_quadruped_robot` | roughness 1–6 cm, slopes ≤ ~11°, no stairs; MuJoCo for sim-to-sim only | 4 |
| `leggedrobotics/legged_gym`, `engineai-robotics/engineai_legged_gym` | reference recipes | 3, 1 |
| Isaac Lab terrain API v2.0.0 / `JunfengLin07/granular_terrain` | seeded tiled generator / granular sinkage from stiffness fields | 3, 3 |
| ReMAR 2024 (`…BennettWheelLegRL.pdf`) / arXiv 2402.06143 / Soft Contact 2025 (`2025-Lee-4_…`) | tiled curriculum / Ascento 15 cm real stairs / spring-damper + Stribeck–Coulomb, randomised | 4, 4, 3 |

Rollout tiers: (1) flat, roughness, ramps, cross-slope, low steps/blocks, transitions; (2) friction patches, stones, short gaps, pushes, payload; (3) compliant/granular, only after the contact model is validated (height noise is not "sand"/"mud"). The survey says to keep geometry, contact material, disturbance, task and observation as independent selectors. Example profiles: `flat_baseline`, `rough_and_slopes`, `stairs_and_curbs`, `mixed_robustness`. It admits these gaps: no DHAV-1W limits (so no thresholds), no comparison with the xTerra environments, no code run, and its `robot_lab` fork (`SJTU-MKH`) is not the mock list's (`fan-ziqi`). Terrain implementation is D03.

## Mock PS and extracts

The PS is `go1_velocity_rl/mock.pdf` (3 pp, `e04d2081b2f5`, unlisted). Deliverables: a PDF of at most 4 pp, a Drive link and a video of at most 60 s. Page 3 lists the resources.

| Part | Weight | Task | Marks |
|---|---|---|---|
| A Research | 60 % | blind wheeled quadruped: fastest 100 m dash without falling, RL in sim | depth 20, research 20, originality 20 |
| B Simulation | 40 % | velocity-tracking policy, any quadruped, run in MuJoCo | B1 10, B2 15, B3 15 |
| C Bonus | optional | papers from 2021 onward (speed + trick); Go2W in robot_lab | — |

| Extract fact | Value |
|---|---|
| JSON `status` / `errors` / `warnings` | `ok` / `[]` / `[]` |
| `results`, `usage` | 14; `sku_extract_excerpts` × 14 |
| `full_content` | 113,731 chars; 3 truncated at 12,000 (Spinning Up home, Spinning Up PPO, robot_lab) |
| `combined.md` | 18 `- URL:` sections for 14 URLs (4 repos twice); Spinning Up URLs added by hand |
| Software | Spinning Up, MuJoCo Playground, Isaac Lab (README 3.0.0), `rsl_rl` (`rsl-rl-lib`), `legged_gym`, `fan-ziqi/robot_lab` (`RobotLab-Isaac-Velocity-Rough-Unitree-Go2W-v0`) |
| Digest mapping | A: PPO + teacher-student / concurrent estimator. B: Playground, or deploy in MuJoCo. C: Lee + Tao + Go2W, Margolis curriculum |
| Unlisted siblings | `PART_C_NOTES.md` (32 lines); `RL_Quadruped_Improved_Plan.pdf` (7 pp, 24 h plan, tags [Published]/[Measured]/[Proposed]; 3 ideas repeated in `ROOT/ideas.txt`); `xTerra.pdf` = `ROOT/xTerra.pdf` (`6d4ea70a4395`) |
| go1 project | D11 report: CTS pipeline (`03_early_mid_policies.tex`); conv log p. 3: stale proxy work |

## Literature cited (bib = `overleaf_paper/references.bib`, D11, 242 entries)

| Paper | id | Idea taken | Cited in | Bib |
|---|---|---|---|---|
| Schulman 2017, PPO | 1707.06347 | PPO-Clip, default in rsl_rl / Isaac Lab / legged_gym / Playground | mock extracts | `ppo`, cited |
| Rudin 2021, Walk in Minutes | 2109.11978 | parallel PPO, terrain curriculum; flat < 4 min, rough ~20 min | mock extracts; survey (`legged_gym`) | `parallel-rl`, cited |
| Margolis 2022, Rapid Locomotion (RSS) | 2205.02824 | 3.9 m/s; adaptive command curriculum | mock extracts | `rapid-locomotion`, cited |
| Ji 2022, Concurrent estimator (RA-L/ICRA) | 2202.05481 | velocity/foot height/contact estimator; 3.75 m/s, 3.54 m/s at μ 0.22 | mock extracts | `concurrent-estimator`, cited |
| Wang 2024, CTS | 2405.10830 | concurrent teacher-student; ~20 % lower tracking error | mock extracts | `wang2024cts`, not cited |
| Lee 2024, Wheeled-legged nav (Sci. Robot.) | 2405.01792 | privileged RL + hierarchical nav; Zurich, Seville | mock extracts | `wheeled-legged-nav`, cited |
| Tao 2026, Extending the Speed Limit | 2609.13289 | actuator envelope, ACS, 2-stage curriculum; 13.2 / 11.65 m/s, 36.5 kg BP2 | mock extracts | `tao2026extending`, not cited |
| Bennett 2024 (filename), ReMAR | — | tiled multi-terrain curriculum | survey (4 files) | — |
| arXiv 2402.06143 (authors not stated) | 2402.06143 | real 15 cm wheel-legged stairs | survey (4 files) | — |
| Lee 2025 (filename), Soft Contact | — | compliant ground = contact model | survey (3 files) | — |
| Yu 2020, PCGrad | — | gradient-conflict check for reward terms | Appendix B, step 7 | `yu2020gradient`, not cited |
| arXiv 2011.00440 | 2011.00440 | policy switching (pre-2023) | conv log p. 201 only | — |

No D15 file cites HIM, RMA, DreamWaQ or Walk These Ways. In the conv log, HIM and RMA appear only as names (`HIM-PPO`, `himloco-train`, `rma`, RMA4; pp. 183–206); DreamWaQ and Walk These Ways do not appear at all. `margolis2022walk` is in the bib but not cited. Of 92 config `paper:` fields, 21 say HIM (ICLR 2024) (18 in `GPU_Runner/release-src`, 2 in `xfarm/experiments`, 1 in `HIM-PPO`), 70 are empty and 1 names the starter PPO recipe.

## D12 survey (`research_2026-11-02.md`: 587 lines, `e42db07f01a9`, dated 2026-11-02 in its text, mtime 2026-11-30)

| Paper | Verdict on the team's code |
|---|---|
| Ji 2022 (2202.05481) | faithful; 3 of 11 outputs (velocity only) |
| HIM, Long, ICLR 2024 (2312.11460) | target = noisy actor frame, not next privileged state; SwAV τ 0.2 vs 3.0 |
| DreamWaQ, Nahrendra, ICRA 2023 (2301.10602) | no AdaBoot; CENet 256 × 128 vs 128 × 64 |
| RMA, Kumar, RSS 2021 (2107.04034) | teacher encodes privileged state, not env params; 0.12 s MLP vs 0.5 s TCN |

The table also covers Margolis 2022, Tao 2026, Shin 2025, Miller 2025 (2504.17857), PACE (2509.06342), Lee 2024, ATRos (2510.09980), Su (2403.17320) and Lee 2020. Its top five: honest wheel drive; grid (vx, ωz) curriculum + ACS; estimator with contact heads + AdaBoot; legs above the 3.44 m/s rolling ceiling; mirror symmetry.

## Reward audit (20 Nov)

| Artifact | Status |
|---|---|
| Google Doc "Reward terms and overlaps" | job definition (pp. 201–202); not in workspace |
| `/workspace/reward_audit/doc_fill.md` | pp. 206–207; zip copy 398 lines (`f2de595b6b17`) |
| `/workspace/reward_audit/REWARD_TERMS.md` (+ HTML 2.3 MB, PDF 22 pp) | 628 → 695 → 758 lines, 514 → 577 → 560 formulas, 12 → 16 tables (pp. 208–213); zip holds the 758-line `.md` (`ef0a5ee98df2`) + 22-page `.pdf`, no `.html` |
| Knowledge file Appendix B, lines 1141–1907 | local copy of the 758-line revision († daggers, 38 "see note" cells = 38 moved, p. 212); 3 lines sanitised; byte identity unchecked |
| Box scripts `dump_cfg` … `train_logs` (10) | names only (§7.1) |
| `ops_kit/rewards/REWARD_ANALYSIS.md` (`5b399817cd24`), `fixes.py` (`abbda0f10841`) | D20; knowledge file's `ops/rewards/` does not exist |

"Done" (Parth, pp. 203–204) meant the filled doc, every reward analysed with all metrics, "very very fundamentally and from scratch", ASAP. Measured setup: envsuite v1.2.2, flat, CPU; stand 1 s, skip 3 s; cmd 3, 4, 5, 6, 6.5, 7, 7.5 m/s × F3v7 / F3v9 / 1106 × seeds 0–2 = 70 runs, 0 falls, + 8 turn runs; 156 analytic configs. Tags: [A] analytic, [M] measured, [S] analytic + measured slope, [L] logs.

```
Share_i = (1/T) Σ_t w_i r_i,t          ρ_ij^(B) = corr(w_i r_i, w_j r_j) in speed group B
IoU_ij  = |A_i ∩ A_j| / |A_i ∪ A_j|,   A_i = {t : |r_i,t| > ε_i}
Divergence = W1 or KL, low vs high speed;  cos_ij = ∇θJ_i·∇θJ_j / (‖∇θJ_i‖‖∇θJ_j‖)  (< 0 = conflict)
best speed v*: T'(v*) = P'(v*)
```

| Finding | Value |
|---|---|
| F1/BTs3 pays up to 7 m/s [S] | tracking 1.33 vs penalty 1.02 per m/s at 6.9 |
| Policies stop for another reason [M] | F3v7 5.7, F3v9 6.5, 1106 6.1 m/s; a leg at full torque ~80 % of cruise steps |
| Peak below 7 [S] | 30 of 156: F0, RMA4, himloco, section-6 3.0; draco, r9 3.5; x-gate 4.5; r11, r13b 5.5; r5 6.52 |
| `x_lane` [M] | 0.70 of the 1.02 slope; corr(vx, x_lane) −0.72 / −0.79 |
| Smoothness [M] | 2.4–4× larger at cmd 7 than 4; corr −0.61 / −0.64 / −0.79 |
| Standing-still trap [A/M/S] | ≈ 2.6 /s at rest; running wins if falls < ~1 per 18 s (fall ≈ 33) |
| Doc figure [A] | BT tracking at 6.5 m/s = 0.797, not 0.89 |
| Metrics [M] | IoU 1.0 for all dense pairs; share ≠ pressure (progress 55 %, zero gradient at vx ≥ cmd); use gradient cosine |
| Rejected [M] | tilt corr < 0.08; turn gap = coverage (BT turns at vx 0–2) |
| Section 6, HIM-PPO [S] | penalty 1.71 vs tracking 0.36 at 6.9 |

The five drift terms are `x_lane`, off-direction, sideways speed at speed, heading drift and yaw rate with no turn (p. 215). Audit arms: B, h0 0.05 rad; C, e0 = max(1, 0.15·distance); D, `x_lane` 0. A follow-up proposed dividing by distance. The 20 Nov review (p. 223) said this under-punishes early drift and asked for a raw cap in the ±2.5 m lane. Implemented in `drift.py`, weight −0.40, straight commands only, 0.5 s settle:

```
cost = min((e/(θe·max(D0, Dt)))², 4) + min((Δψ/h0)², 4) + min((e/e_max)², 9)
       θe = 0.025, D0 = 2.0 m, h0 = 0.05 rad, e_max = 1.0 m
smoothness: audit ×(2/max(2,|cmd|))²; prompt ÷max(|v_cmd|, v0)^p (pp. 217–218); review: p = 2 cuts leg damping 7.8× at 7 m/s (p. 223)
implemented s(v) = max(s_min, (v0/max(v, v0))^p), v0 = 2.5, s_min = 0.2 (cut ≤ 5×); Stage 3 kept p = 2; p = 1 (A2a) worst
```

Arm labels conflict: the plan prompt (p. 224) has A1 = merged drift and A3 = caps; the run (§3.8, p. 246), which is in force, has A1 = ceilings lifted and A3 = merged drift (best robust speed 1.591 ± 0.214 m/s).

Never measured: gradient cosine, per-term advantage, raw BTs3/B3, the 3 gait and 9 launch terms, turns > 3 m/s, rough ground, 1106 under its MJX reward. The D11 report's "75 % of gradient magnitude" (`04_cpg_speed_fixes_round_c.tex`) is actually a share, `|w_k E[r_k]|/Σ|w_j E[r_j]|` (`wheel_target_diff` 51.0 %, `yaw_rate_zero` 24.0 %, speed + `track_vx` 2.5 %).

`ops_kit/rewards/` (1 Dec; sf28 = mid `sf_L23` + sprint `H15b`, mk9): above ~6.5 m/s the bonus (mid `2.5(v−4)²`, sprint `4.5(v−5.5)²`) is worth 10–80 per step (84 at 9.8 m/s). By comparison a self-contact costs 1 and clearance 0.48 / 1.92 / 4.32 at 1 / 2 / 3 cm; only a fall counterweighs. C1–C7: contact, calf–hip (101 N, 25°), overspeed 7–8.5 m/s, `v_safe`, slopes > 12°, hip yaw, `PL_MAX`. `fixes.py` has 12 functions (e.g. `self_contact_vs_bonus`, `calf_hip_barrier`, `overspeed_all`, `track_lin_vel_x_safe`, `orientation_slope_relative`). No 4-day-plan results were found (§7.5).

The audit's own A/B tests (from `warm.pt`, gate +0.3 m/s at cmd 7) never ran. Stage 3 tested the same ideas as A3 (drift) and A2b (smoothness); arm results are D11.

## Paper-to-policy (conv log)

The pipeline is "read paper → write policy → … Kaggle/Colab → … PARAM" (pp. 6–7), and the xfarm card has a `paper:` field (p. 19). A 3-person reading subteam was to write idea cards (pp. 46–47) from post-2023 papers (pp. 48, 52), speed first (p. 49). The organiser asked for an "extensive literature review" on 31 Oct (p. 199); the challenge PDF says "(read papers)" (PDF p. 3) and "latest research papers … (blind)" (PDF p. 7); `dark/README.md` §10 says "2023 onward". Rudin 2021, Margolis 2022 and Ji 2022 predate that rule. No idea cards exist, and the log never names `reports/` or `research_notes/`.

## Membership corrections

| Entry | Moved to |
|---|---|
| `REWARD_TERMS.md`, `doc_fill.md` (only inside `max_speed_and_reward_pack.zip`) | stay D15 as the zip path; drop the D20 duplicate of `REWARD_TERMS.md` |
| `pulsar-design/reports/research_2026-11-02.md` | add to D15 (from D12) |
| `go1_velocity_rl/mock.pdf`, `PART_C_NOTES.md` | add to D15 |
| `go1_velocity_rl/RL_Quadruped_Improved_Plan.pdf` | add to D12 |
| `go1_velocity_rl/xTerra.pdf` (= `ROOT/xTerra.pdf`, organiser brief + team highlights) | D13, as a duplicate |
| `ops_kit/rewards/` | no change (D20) |

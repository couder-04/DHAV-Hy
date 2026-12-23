# D15 — Research notes & literature survey

The division holds a wheel-legged **terrain survey** (four markdown files, 14 Nov), the **mock problem statement's
reading list** extracted from the web (three files, 30 Oct), and the 20 Nov **reward audit**
(`REWARD_TERMS.md`, `doc_fill.md`), written on the agent's box; the final revision is in the workspace only inside
`max_speed_and_reward_pack.zip` (`reward_audit/`), and Appendix B of `DHAV-Hy_project_knowledge.md` is a sanitised
copy. The main caveat: the team's real paper-by-paper method review (HIM, DreamWaQ, RMA,
Ji, Margolis, Tao, Lee) is `pulsar-design/reports/research_2026-11-02.md`, which names.txt files under D12, so the
D15 entries alone understate the literature work (§9). None of these files is tracked by git (the enclosing repo
`/Users/par_04/code_playground` leaves them untracked), so dates are file modification times. Hashes are SHA-256
prefixes. The division contains no latency measurements.

## 1. What is here

| Path | Bytes | Lines | Date (mtime) | sha256 | Topic |
|---|--:|--:|---|---|---|
| `reports/Wheel Legged Terrain Survey.md` | 10,218 | 44 | 2026-11-14 01:39 | `43283651fc65` | merged survey; internal title "Map Wheel Legged Terrain Options" |
| `research_notes/Wheel Legged Terrain Survey/terrain_taxonomy.md` | 11,507 | 85 | 2026-11-14 01:38 | `b1052baf5e53` | geometry / contact / disturbance axes, 3 tiers |
| `research_notes/.../isaac_projects.md` | 10,589 | 84 | 2026-11-14 01:38 | `6a44816a6515` | Isaac Gym / Isaac Lab wheel-legged repos, task IDs |
| `research_notes/.../other_simulators.md` | 9,059 | 56 | 2026-11-14 01:38 | `6017ecdc5ab3` | Genesis, Isaac Gym, MuJoCo sim-to-sim repos |
| `go1_velocity_rl/devices/mock_resources_digest.md` | 7,301 | 111 | 2026-10-30 17:38 | `b46d5437bb64` | digest of the 14 reading-list resources |
| `go1_velocity_rl/devices/mock_resources_combined.md` | 116,068 | 2,288 | 2026-10-30 17:36 | `15fd2bcf8b5f` | verbatim page extracts |
| `go1_velocity_rl/devices/mock_resources_extract.json` | 176,524 | 140 | 2026-10-30 17:36 | `a56696dbeee1` | raw web-extract API response |

Sizes: `reports/` 12 KB, `research_notes/` 36 KB, `devices/` 300 KB (`du -sh`). No two files are byte-identical.
The `reports/` file is the merged write-up of the three `research_notes/` files: same sources, same
Wheel-Legged-Gym parameters, same three-tier rollout. Its filename and its H1 title differ.

## 2. Wheel-legged terrain survey (`reports/`, `research_notes/`)

**Purpose.** It plans a user-selectable terrain catalog for DHAV-1W in the team's `environments` repo.
"Supported" means a terrain generator or configuration exists in code, or a runnable terrain option is
documented; a demo video alone does not count. Each note ends with Takeaway / Cited Findings / Inferences / Gaps.

**Sources.** 15 distinct sources across the four files: 11 GitHub repos, 3 papers and 1 API doc.

| Source | What the survey takes from it | Cites |
|---|---|--:|
| `clearlab-sustech/Wheel-Legged-Gym` (Isaac Gym, two-leg/two-wheel) | the most complete terrain generator: flat, ±pyramid slope ≤ 0.5, rough ±(0.05 + 0.05·d) m with 5 mm quantization, stairs 0.05 + 0.18·d m on 0.7 m treads, 20 obstacles 0.05 + 0.1·d m, stepping stones 1.5·(1.05 − d) m, gaps and pits 1·d m; 8 m tiles, 10 × 20 grid, proportions `[0.2, 0.2, 0.2, 0.1, 0.2, 0.1]` | 12 |
| `lbnmahs/quadrrl`, `SJTU-MKH/robot_lab` (Isaac Lab) | rough-velocity task IDs for Go2W, B2W, M20, ZSL1W (+ Tita, Dog-W); no terrain menu given | 6, 4 |
| `zyicome/Wheel-Legged-Lab` | reactive vs perceptive terrain tasks; steps 1.5–4.5 cm, roughness 0–3.5 cm, 15-ray height scan (5 × 3) | 4 |
| `Albusgive/wheel_legged_genesis`, `EmberLuo/wheel_quadruped_genesis`, `kjzju/go2w_rl_gym` | runnable terrain names only for the first; the other two have no terrain menu | 5, 4, 4 |
| `MickyasTA/wheeled_quadruped_robot` | two-wheel balancer: roughness 1–6 cm, slopes ≤ ~11°, no stairs; MuJoCo used only for sim-to-sim | 4 |
| `leggedrobotics/legged_gym`, `engineai-robotics/engineai_legged_gym` | reference terrain recipes | 3, 1 |
| Isaac Lab terrain API v2.0.0 | seeded, difficulty-scaled tiled generator | 3 |
| `JunfengLin07/granular_terrain` (MuJoCo) | granular sinkage from spatial stiffness fields | 3 |
| ReMAR 2024 wheel-legged RL paper (PDF named `…BennettWheelLegRL.pdf`) | tiled multi-terrain curriculum for wheel-legged robots | 4 |
| arXiv 2402.06143 (blind stair climbing; title and authors not stated) | Ascento climbed 15 cm stairs on the real robot | 4 |
| Soft Contact Model, 2025 (PDF named `2025-Lee-4_…`) | spring-damper normal force plus Stribeck–Coulomb friction, randomised | 3 |

**Recommendations.** Keep geometry, surface/contact material, disturbance (push, payload, command changes), task
and observation mode as independent selectors. Record each scenario's name, geometry family, dimensions, seed,
curriculum level, friction/material, payload/disturbance, sensor mode, robot morphology and source/license. Tier 1:
flat, roughness, ramps, cross-slope, low steps and blocks, transitions. Tier 2: friction patches, stones, short
gaps, pushes, payload. Tier 3: compliant and granular ground, only once the contact model is validated; never call
height noise "sand" or "mud". Example profiles: `flat_baseline`, `rough_and_slopes`, `stairs_and_curbs`, `mixed_robustness`.

**Gaps the survey admits.** It checked no DHAV-1W dimensions or actuator limits, so it prescribes no thresholds. It
did not compare the catalog with the existing xTerra environments, and it ran no code. The `robot_lab` fork it
cites (`SJTU-MKH`) is not the one in the mock reading list (`fan-ziqi`). Terrain implementation is D03.

## 3. Mock-PS resource extracts (`go1_velocity_rl/devices/`)

**The mock PS.** `go1_velocity_rl/mock.pdf` (3 pages, `e04d2081b2f5`, not in names.txt) is "Mock PS: RL
Locomotion for a Quadruped (Team Selection)". Part A, Research, is worth 60 %: how a blind wheeled quadruped
finishes a 100 m dash as fast as possible without falling, using RL trained in simulation. It is marked on depth 20,
research 20 and originality 20. Part B, Simulation, is worth 40 %: train a velocity-tracking policy for any
quadruped and run it in MuJoCo (B1 10, B2 15, B3 15). Part C is an optional bonus: list high-speed or
wheeled-legged papers from 2021 onward with speed and trick, and roll a Go2W in robot_lab. Deliverables are a PDF
of at most 4 pages, a Drive link and a video of at most 60 s. Page 3 lists the resources.

**What was extracted.** Every page-3 resource was pulled through a web-extract API. The PDF gave no hyperlink for
Spinning Up, so its standard URLs were added.

| JSON field | Value (python) |
|---|---|
| `status` / `errors` / `warnings` | `ok` / `[]` / `[]` |
| `results` | 14 (`url`, `title`, `publish_date`, `excerpts`, `full_content`) |
| `usage` | `sku_extract_excerpts` × 14 |
| `full_content` | 113,731 chars total; 3 results (Spinning Up home, Spinning Up PPO, robot_lab) truncated at the 12,000-char cap |

`mock_resources_combined.md` has 18 `- URL:` sections for the 14 URLs, because four repos appear twice. The
digest compresses each resource and maps them onto the PS. Part A: PPO dominates, with teacher-student and
concurrent-estimator variants for blind robots. Part B: Playground, or train elsewhere and deploy in MuJoCo.
Part C: Lee + Tao + robot_lab Go2W, with Margolis's curriculum to push speed safely. The software resources are
Spinning Up (intro + PPO page), MuJoCo Playground, Isaac Lab (README at 3.0.0), `rsl_rl` (`rsl-rl-lib`), the
`legged_gym` docs and `fan-ziqi/robot_lab` (`RobotLab-Isaac-Velocity-Rough-Unitree-Go2W-v0`); the papers are
in §4. Spot checks against the JSON confirm 13.2 / 11.65 m/s, 36.5 kg and "BP2" (Tao), 3.75 / 3.54 m/s at
μ 0.22 (Ji), 3.9 m/s and RSS (Margolis), "20 %" (CTS), Zurich / Seville (Lee), and "under four minutes …
twenty minutes" (Rudin, and the `legged_gym` page).

Unlisted siblings in `go1_velocity_rl/`: `PART_C_NOTES.md` (32 lines) is the Part C paper table.
`RL_Quadruped_Improved_Plan.pdf` (7 pages) is a 24 h plan with a paper-reading table and "original ideas" (a
fall-gated speed curriculum, a finish-probability objective, a wheel/leg role split, a standing-start profile); it
tags every claim [Published] / [Measured] / [Proposed], and `ROOT/ideas.txt` (D12) repeats its three ideas.
`xTerra.pdf` is byte-identical to `ROOT/xTerra.pdf` (`6d4ea70a4395`). The D11 technical report describes the go1
project as a CTS wheeled-quadruped pipeline (`report/sections/03_early_mid_policies.tex`); the conv log calls it
stale proxy work (conv log p. 3).

## 4. Literature actually cited in D15 (and the conv log)

"Bib" = entry key in `overleaf_paper/references.bib` (D11, 242 entries), and whether any `.tex` file `\cite`s it.

| Authors, year | Short name (venue, id) | Idea the team took | Where cited | Bib |
|---|---|---|---|---|
| Schulman et al., 2017 | PPO (arXiv 1707.06347) | PPO-Clip: on-policy, clipped surrogate, multiple minibatch epochs; the default in rsl_rl, Isaac Lab, legged_gym, Playground | digest, combined, JSON | `ppo`, cited |
| Rudin, Hoeller, Reist et al., 2021 | Learning to Walk in Minutes (2109.11978) | massively parallel PPO; game-inspired terrain curriculum; flat < 4 min, rough ~20 min | digest, combined, JSON; terrain survey cites `legged_gym` code | `parallel-rl`, cited |
| Margolis, Yang, Paigwar et al., 2022 | Rapid Locomotion via RL (RSS 2022, 2205.02824) | 3.9 m/s Mini Cheetah; adaptive velocity-command curriculum + online system ID | digest, combined, JSON | `rapid-locomotion`, cited |
| Ji, Mun, Kim et al., 2022 | Concurrent policy + state estimator (RA-L/ICRA 2022, 2202.05481) | estimator of velocity, foot height and contact trained with the policy; 3.75 m/s flat, 3.54 m/s at μ 0.22 | digest, combined, JSON | `concurrent-estimator`, cited |
| Wang, Luo, Zhang et al., 2024 | CTS (2405.10830) | teacher and student trained concurrently by RL (modified PPO); up to ~20 % lower velocity-tracking error than two-stage TS | digest, combined, JSON | `wang2024cts`, not cited |
| Lee, Bjelonic, Reske et al., 2024 | Wheeled-legged navigation & locomotion (Sci. Robot., 2405.01792) | privileged RL locomotion + hierarchical RL navigation; walk↔drive; km-scale missions in Zurich and Seville | digest, combined, JSON | `wheeled-legged-nav`, cited |
| Tao, Cheng, Lan et al., 2026 | Extending the Speed Limit (2609.13289) | refined actuator envelope (voltage coupling, magnetic saturation); Adaptive Command Scheduling; two-stage curriculum; 13.2 m/s treadmill, 11.65 m/s outdoor, 36.5 kg BP2 | digest, combined, JSON | `tao2026extending`, not cited |
| Bennett et al. (from filename), 2024 | ReMAR wheel-legged RL | tiled multi-terrain curriculum | terrain survey (4 files) | — |
| not stated, 2024 | arXiv 2402.06143, blind stair climbing | precedent for real 15 cm wheel-legged stair climbing | terrain survey (4 files) | — |
| Lee et al. (from filename), 2025 | Soft Contact Model | compliant ground is a contact model, not a heightfield | terrain survey (3 files) | — |
| Yu et al., 2020 | PCGrad | the gradient-conflict check proposed for reward terms | Appendix B (audit copy), step 7 | `yu2020gradient`, not cited |
| not stated, 2020 | arXiv 2011.00440 | switching between policies; cited despite the 2023+ rule (conv log p. 201) | conv log only | — |

**Named, but not cited as papers in D15.** HIMLoco / HIM, RMA, DreamWaQ and Walk These Ways appear in no D15
file. In the conv log, HIM and RMA appear only as architecture, repo or reward-set names (`HIM-PPO`,
`himloco-train`, `rma`, RMA4; conv log pp. 183–206); DreamWaQ and Walk These Ways do not appear there at all. The
paper-level review of HIM, RMA and DreamWaQ is the D12 survey (§5). Walk These Ways (`margolis2022walk`) is only in
the D11 bib, not `\cite`d. HIM is the only paper the team ever wrote into an experiment config's `paper:` field.
Of 92 such fields, 21 say "Hybrid Internal Model (HIM), ICLR 2024" (18 under `GPU_Runner/release-src`, 2 under
`xfarm/experiments`, 1 in `HIM-PPO`); 70 are empty and 1 names the starter PPO recipe.

## 5. The survey that should be here (`pulsar-design/reports/research_2026-11-02.md`)

This file is 587 lines, `e42db07f01a9`, dated 2026-11-02 in its text (mtime 2026-11-30). It audits how faithfully
the team's adaptation arms follow each paper and its official code, then gives a literature table.

| Paper | Verdict on the team's implementation |
|---|---|
| Ji et al. 2022 (2202.05481) | faithful, except it estimates velocity only: 3 of the paper's 11 outputs (no foot height or contact) |
| Long et al., HIM, ICLR 2024 (2312.11460) | contrastive target is the noisy actor frame, not the next privileged state; SwAV τ 0.2 against the official 3.0 |
| Nahrendra et al., DreamWaQ, ICRA 2023 (2301.10602) | AdaBoot missing; CENet encoder 256 × 128 against 128 × 64 |
| Kumar et al., RMA, RSS 2021 (2107.04034) | materially different: the teacher encodes privileged state, not environment parameters; adaptation sees 0.12 s through an MLP instead of 0.5 s through a TCN |

The table also covers Margolis 2022, Tao 2026, Shin 2025 (secondary), Miller 2025 (2504.17857), Bjelonic PACE
(2509.06342), Lee 2024, Sun ATRos (2510.09980), Su symmetry (2403.17320) and Lee 2020. Its top five techniques:
model the wheel drive honestly; a grid (vx, ωz) curriculum + ACS; a concurrent estimator with contact heads +
AdaBoot; leg propulsion above the 3.44 m/s rolling ceiling; mirror-symmetry augmentation.

## 6. Reward-analysis research (conv log; knowledge file Appendix B; `ops_kit/rewards/`)

### 6.1 Provenance

| Artifact | Where | Status |
|---|---|---|
| Team Google Doc "Reward terms and overlaps" | Google Drive | the job definition (conv log pp. 201–202); not in workspace |
| `/workspace/reward_audit/doc_fill.md` | agent box; copy in `max_speed_and_reward_pack.zip` | fill-in text for every doc section (conv log pp. 206–207); zip copy 398 lines (`f2de595b6b17`) |
| `/workspace/reward_audit/REWARD_TERMS.md` (+ `.html` 2.3 MB, `.pdf` 22 pp.) | agent box; `.md` + `.pdf` in `max_speed_and_reward_pack.zip` | 628 → 695 → 758 lines; 514 → 577 → 560 KaTeX formulas; 12 → 16 tables (conv log pp. 208–213). Zip copy is the final revision: 758 lines (`ef0a5ee98df2`), PDF 22 pages; no `.html` in the zip |
| `DHAV-Hy_project_knowledge.md` Appendix B, lines 1141–1907 | ROOT | sanitised copy of the 758-line revision: † daggers, and 38 "see note" cells (= the 38 cells moved, conv log p. 212). 3 lines removed by the sanitiser |
| scripts `dump_cfg`, `inventory`, `analytic`, `run_sweep`, `analyze`, `pairs`, `turn`, `semi`, `s6_semi`, `train_logs` | box | names only (knowledge file §7.1) |
| `ops_kit/rewards/REWARD_ANALYSIS.md` (`5b399817cd24`), `fixes.py` (`abbda0f10841`) | ROOT, D20 | 1 Dec conflict note; the knowledge file calls the path `ops/rewards/`, which does not exist |

**What "done" meant.** Parth's answer: a filled-in doc, a full analysis of every reward function used so far, all
metrics, and how rewards act "very very fundamentally and from scratch"; deadline ASAP (conv log pp. 203–204).

### 6.2 Method: reward against speed

Evidence tags: [A] analytic from code, [M] measured, [S] analytic tracking plus a measured penalty slope, [L]
training logs. Measured setup: envsuite v1.2.2, flat, CPU. The robot stands 1 s, then cruises; the first 3 s are
skipped. Commands were 3, 4, 5, 6, 6.5, 7 and 7.5 m/s on F3v7, F3v9 and 1106, seeds 0–2: 70 runs with 0 falls,
plus 8 turn runs. Analytic sweeps covered 156 configs.

```
Share_i        = (1/T) Σ_t w_i r_i,t
ρ_ij^(B)       = corr(w_i r_i, w_j r_j) inside speed group B          (correlation / covariance)
IoU_ij         = |A_i ∩ A_j| / |A_i ∪ A_j|,   A_i = {t : |r_i,t| > ε_i}
Divergence     = W1 or KL between a term's values at low and high speed
cos_ij         = ∇θJ_i · ∇θJ_j / (‖∇θJ_i‖ ‖∇θJ_j‖)                   (< 0 = conflict)
best speed v*  : T'(v*) = P'(v*)     (tracking slope = penalty slope)
```

| Finding | Value | Tag |
|---|---|---|
| F1/BTs3 still pays up to 7 m/s | tracking slope 1.33 against penalty slope 1.02 per m/s at 6.9 | [S] |
| Policies stop for another reason | F3v7 5.7, F3v9 6.5, 1106 6.1 m/s; a leg at full torque on ~80 % of cruise steps | [M] |
| Sets that peak below 7 | 30 of 156 configs: F0, RMA4, himloco, section-6 3.0; draco, r9 3.5; x-gate 4.5; r11, r13b 5.5; r5 6.52 | [S] |
| Biggest anti-speed term | `x_lane` = 0.70 of the 1.02 per m/s penalty slope; corr(vx, x_lane) −0.72 / −0.79 | [M] |
| Smoothness against speed | action rate + smoothness 2.4–4× larger at cmd 7 than at cmd 4; corr −0.61 / −0.64 / −0.79 | [M] |
| Standing-still trap | sideways + turn kernels pay ≈ 2.6 /s at rest; running wins only if falls are rarer than ~1 per 18 s (fall ≈ 33) | [A/M/S] |
| Doc's figure corrected | BT tracking at 6.5 m/s = 0.797, not 0.89 | [A] |
| Metric verdict | IoU is 1.0 for every pair of dense terms (useless); share is not pressure (progress 55 % of return, zero gradient at vx ≥ cmd); decide with gradient cosine | [M] |
| Rejected conflicts | tilt (corr < 0.08); turn gap is coverage (BT turns only at vx 0–2) | [M] |
| Section 6 (HIM-PPO preset) | penalty slope 1.71 against tracking 0.36 at 6.9: peaks below 7 | [S] |

### 6.3 The five drift terms, merged

The terms are `x_lane`, off-direction, sideways speed at speed, heading drift, and yaw rate with no turn (conv log
p. 215). They punish one sideslip several times, and `x_lane` penalises position, which grows with distance. The
audit proposed one rate-based heading-error term plus one speed-normalised sideslip term. Its arms: B, heading
error with h0 0.05 rad; C, e0 = max(1, 0.15·distance); D, `x_lane` 0. A follow-up analysis proposed dividing by
distance travelled. The review of it that evening (20 Nov, conv log p. 223) said this under-punishes early drift,
and asked for a raw cross-track cap inside the ±2.5 m lane. The implemented term (`part_train/.../mdp/drift.py`,
weight −0.40, straight commands only, 0.5 s settle):

```
cost = min((e/(θe·max(D0, Dt)))², 4) + min((Δψ/h0)², 4) + min((e/e_max)², 9)
       θe = 0.025, D0 = 2.0 m, h0 = 0.05 rad, e_max = 1.0 m
```

### 6.4 Action-rate and smoothness normalised by speed

The audit's form: multiply by (2 / max(2, |cmd|))². The follow-up prompt's form: divide by max(|v_cmd|, v0)^p,
and normalise the wheels differently from the legs (conv log pp. 217–218). The review warned that p = 2 cuts leg
damping 7.8× at 7 m/s, and suggested p = 1 or a floor of 0.2 (conv log p. 223). Implemented:
`s(v) = max(s_min, (v0/max(v, v0))^p)` with v0 = 2.5, s_min = 0.2, so the floor caps the cut at 5×. Stage 3 kept
p = 2; p = 1 (arm A2a) was worst.

**Arm labels conflict.** The plan prompt (conv log p. 224) names A1 merged drift and A3 caps. The run (knowledge
file §3.8; conv log p. 246) has A1 = ceilings lifted and A3 = merged drift. The run labels are in force. A3 had the
best robust speed, 1.591 ± 0.214 m/s. Arm results are D11.

### 6.5 Not measured, and one mislabel

Never measured: gradient cosine and per-term advantage, which need per-term value heads; a raw BTs3/B3 rollout;
the 3 gait and 9 launch terms; turns above 3 m/s; rough ground; 1106 under its own MJX reward. The D11 technical
report describes a **"forensic reward-gradient audit"** in which two penalties "consumed 75 % of gradient magnitude"
in 1106 (`report/sections/04_cpg_speed_fixes_round_c.tex`, `fig3_reward_audit_and_round_c`). Its formula is
`|w_k E[r_k]| / Σ_j |w_j E[r_j]|`: a weighted **share** (`wheel_target_diff` 51.0 %, `yaw_rate_zero` 24.0 %,
speed + `track_vx` 2.5 %). It is not a gradient, and the audit itself warns that share is not pressure.

### 6.6 `ops_kit/rewards/` (D20; method and findings only)

This is the 1 Dec note on the sf28 fast stack (mid `sf_L23`, sprint `H15b`) and the mk9 base network. Method:
compare the per-step speed bonus with each penalty from the code's formulas; tags [code], [eval] (organiser
numbers), [calc], [hyp]. Main finding: above ~6.5 m/s the convex bonus (mid `2.5(v−4)²`, sprint `4.5(v−5.5)²`) is
worth 10 to 80 per step (its table reaches 84 at 9.8 m/s), while a self-contact costs 1 and a clearance shortfall
0.48 / 1.92 / 4.32 at 1 / 2 / 3 cm; only a fall counterweighs. Conflicts: C1 speed vs contact; C2 no calf–hip guard
(101 N contacts on 25° ramps); C3 overspeed free between 7 and 8.5 m/s; C4 `v_safe` taper in one term only; C5
slopes untrained past 12°; C6 hips locked against yaw at speed; C7 the `PL_MAX` payload latch. `fixes.py` holds 12
mjlab-style functions (e.g. `self_contact_vs_bonus`, `calf_hip_barrier`, `overspeed_all`, `track_lin_vel_x_safe`,
`orientation_slope_relative`). No results from the note's 4-day plan were found (knowledge file §7.5).

## 7. Paper-to-policy in the conv log

The pipeline puts papers first: "read paper → write policy → … Kaggle/Colab → … PARAM" (conv log pp. 6–7). The
xfarm experiment card has a `paper:` field (p. 19). A 3-person paper-reading subteam was to turn each paper into
an "idea card" for the policy team (pp. 46–47). Readers were to pick post-2023 papers (pp. 48, 52), chasing speed
first through the curriculum, asymmetric critic and recurrence (p. 49). The organiser asked for "extensive
literature review" on 31 Oct (p. 199). The challenge PDF says "(read papers)" (PDF p. 3) and "latest research
papers regarding high speed locomotion (blind)" (PDF p. 7), and the starter `dark/README.md` §10 says "restrict
yourself to work from 2023 onward". No idea cards exist in the workspace, and the log never names `reports/` or
`research_notes/`. Three of the mock list's six papers (Rudin 2021, Margolis 2022, Ji 2022) predate the 2023 rule.

## 8. Consequences

- For the literature behind the policies, read `pulsar-design/reports/research_2026-11-02.md` first; the D15
  terrain survey is about environment design and checks no DHAV limits.
- The mock-PS extracts are pre-competition background (30 Oct, Go1); their paper numbers are verified against the
  extracted abstracts, not the papers.
- `REWARD_TERMS.md` (758 lines, final revision) and `doc_fill.md` are in the workspace only inside
  `max_speed_and_reward_pack.zip`. Cite that copy; Appendix B is a sanitised copy of the same revision.
- Gradient cosine was never computed. Do not repeat the report's "75 % of gradient" wording; it is a reward share.
- The audit's own A/B tests (from `warm.pt`, gate +0.3 m/s at cmd 7) never ran; Stage 3 tested the same two ideas
  under different labels (A3 drift, A2b smoothness).
- CTS, Tao, PCGrad and Walk These Ways sit in the final bib uncited: cite them or drop them.

## 9. Corrections to D15 membership

| Entry | Problem | Moved to |
|---|---|---|
| `REWARD_TERMS.md` (conv) | Not loose in ROOT; final 758-line `.md` + 22-page `.pdf` are inside `max_speed_and_reward_pack.zip` (`reward_audit/`). Sanitised copy: knowledge-file Appendix B. Also listed in the D20 conv block. | stays D15 as `max_speed_and_reward_pack.zip:reward_audit/`; drop the D20 duplicate |
| `/workspace/reward_audit/doc_fill.md` (conv) | Not loose in ROOT; 398-line copy inside `max_speed_and_reward_pack.zip` | stays D15 as the zip path |
| `pulsar-design/reports/research_2026-11-02.md` | Literature survey + paper-faithfulness audit, filed as a design doc | add to D15 (from D12) |
| `go1_velocity_rl/mock.pdf` | Source of the `devices/` extracts; unlisted | add to D15 |
| `go1_velocity_rl/PART_C_NOTES.md` | Part C paper table; unlisted | add to D15 |
| `go1_velocity_rl/RL_Quadruped_Improved_Plan.pdf` | Mock-PS execution plan with a paper table; unlisted | add to D12 |
| `go1_velocity_rl/xTerra.pdf` | Unlisted; byte-identical to `ROOT/xTerra.pdf`, the organiser brief with team highlights (D13 §1) | D13, as a duplicate |
| `ops_kit/rewards/` | Correctly D20; its analysis is summarised in §6.6 | no change |

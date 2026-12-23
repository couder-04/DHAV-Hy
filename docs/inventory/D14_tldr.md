# D14 TLDR — media

Source: `D14_media_writeup.md`. None of the 13 chat-named files exists under its name in ROOT.
Six `fig_*.png` survive only in `max_speed_and_reward_pack.zip` (not in names.txt), and five of
those are drawn on the superseded 40/45 rad/s wheel.

## Inventory

134 files: 16 PNG, 78 JPG, 40 MP4, 344 MB. No GIF, WebM, MOV, SVG or PDF; the WhatsApp "GIF" is an MP4.

| Path | Files | Size | Dated | Shows |
|---|---|---|---|---|
| `Claude outputs/` | 2 png | 760K | 2 Dec | 10 report covers + 10 body layouts (team 5709); design drafts |
| `parth-2-summary.png` | 1 png | 162K | 15 Nov | Personal manifesto |
| `Aux-PPO/figures/aux_ppo_v2_report/` | 7 png | 4.9M | `2cd92fd`, 3 Nov | Estimator report figures |
| `draco/assets/figures/` | 6 png | 3.5M | `5f50bc5`, 3 Nov | `BENCHMARKS.md` §6 figures |
| `draco/videos/` | 8 mp4 | 14M | `4391e2d`, 3 Nov | Control and combine × 4 scenarios at 3.4 m/s |
| `hybrid_gait_broken_lego_bricks/videos/` | 7 mp4 | 150M | `dfea731`, 29 Nov | `final/final.pt` showcase, ideal physics |
| `thou-shall-climb/video/` | 2 mp4 | 4.6M | `1b8644a`, 12 Nov | r10 crawl k3900, stairs |
| `thou-shall-not-drift/video/` | 1 mp4 | 3.1M | `095cfce`, 10 Nov | r8-load k100 dash |
| `thou-shall-not-fall/video/` | 1 mp4 | 3.2M | `269f115`, 10 Nov | r7-sweep k2000, 10 kg dash |
| `submit/videos/` | 5 mp4 | 6.7M | 30–31 Oct | Mock PS, **Unitree Go1, not DHAV** |
| `_whatsapp_xterra_extract/media/videos/` | 16 mp4 | 142M | 6 Nov – 6 Dec | Chat clips |
| `_whatsapp_xterra_extract/media/photos/` | 78 jpg | 12M | 6 Nov – 5 Dec | Screenshots, whiteboards, covers; "unfiltered visually" |

## Duplicates

Within D14 the duplicates take 76,822,227 B (73.3 MiB). Each stream copy is 120 B smaller
(the `encoder=Lavf63.1.102` tag dropped). Repo copies are the originals.

| WhatsApp / copy | Original | Kind |
|---|---|---|
| `00003378-dash_min_drift.mp4`, `dark-horse/r8-load-k100/video/dash_min_drift.mp4` | `thou-shall-not-drift/video/dash_min_drift.mp4` | bytes `223e477533ca` |
| `00003628` / `3627` / `3626` / `3632` | hybrid_gait `01` / `02` / `06` / `07` | stream `ca493c11aa0f` / `bc323ef9bb7c` / `b027c4a750ba` / `05a5e236ae00` |
| `00003104` | `fast_aux/results/videos/showcase_policy_fast.mp4` | stream |
| `submit/videos/demo_b2`, `demo_forward_turn`, `demo_push`; `demo_wheeled_forward` | `go1_velocity_rl/artifacts/`; `artifacts_partc/` | bytes |

## Videos (H.264; audio only on WhatsApp 3373 and 3517)

| Set | Clips | Total | Res, fps | Policy / content |
|---|---|---|---|---|
| hybrid_gait | 7 | 153.7 s | 1280×720, 30 | `final/final.pt`, `s2r=off`, 0.5 ms MuJoCo |
| draco | 8 × 21.0 s | 168 s | 640×360, 25 | combine = `model_1500.pt`, control = `model_1525.pt`; dash, grass, ramp (`margin_ramp8_3.4`), slippery ice |
| thou-shall | 4 × 25.0 s | 100 s | 960×480 (climb), 960×544 | climb cmd 0.8 m/s on 6 and 10 cm; drift cmd 7 m/s; fall cmd 7 m/s, 10 kg, COM +10 cm |
| submit | 5 | 80 s | 640×480, 50 | Go1 SB3 PPO; `demo_b2` = deliverable "B2 — MuJoCo video", not a Unitree B2 |
| WhatsApp | 16 | 285.1 s | mixed | see below |

hybrid_gait clips, with README claims:

| File | Duration | Scenario | Claim |
|---|---|---|---|
| `01_100m_flat_out` | 17.73 s | cmd 11 m/s + brake | split 11.34 s, peak 9.80 m/s |
| `02_rough_terrain` | 24.03 s | 5 cm bumps, cmd 6 | 78.8 m, 4.51 m/s |
| `03_slippery_terrain` | 24.03 s | cmd 11 | 97.5 m, 6.55 m/s |
| `04_climbing_stairs` | 26.03 s | temple staircase, cmd 1.8 | 22.5 m, 1.60 m/s |
| `05_10kg_payload_100m` | 27.97 s | 10 kg, 100 m | split 20.14 s, 5.97 m/s |
| `06_250N_push_recovery` | 14.03 s | 4 × 250 N | 10.4 m, lane max 0.43 m |
| `07_100m_soft_turf` | 19.83 s | track 13 | lap 13.42 s, 8.45 m/s |

Actuator law unverified: the recorder wraps `work/sf28/terra/drive_world_s2r.py` (absent), and
`orgsim.py` used `actuator_model="auto"` until `c2783e0` set `"p50"` (6 Dec).

| WhatsApp ID | Date | Content |
|---|---|---|
| 3042 `dash_standing` | 6 Nov | early DHAV dash, 640×360 |
| 3076 | 7 Nov | 10 cm stairs + ramps |
| 3104 | 8 Nov | fast_aux "solves drift" (= `showcase_policy_fast`) |
| 3128 `sprint7_speed` | 8 Nov | sprint cmd 7 m/s |
| 3147 | 9 Nov | distilled policy + telemetry (`energy-dust/deep`) |
| 3373 | 14 Nov | external gait reference (legged robots without wheels) |
| 3517 | 22 Nov | review-meet phone clip: `stride8511_r007_m399`, `mu 0.4` |
| 3521 | 23 Nov | `superspeed`, "9.1 m/s" |
| 3761, 3856 | 2 Dec | Isaac Sim 5.1.0 grass / wet grass + mud; "6.92 m/s on 11 m/s" |
| 4071 `GIF` | 6 Dec | reaction meme |

## Figures

| Figure | Issue |
|---|---|
| Aux-PPO `fig6_hardware_factors_telemetry` (B) | Wheel envelope 14 N·m → ~45 rad/s, ceiling line 40 rad/s = 3.44 m/s: superseded |
| draco `fig4_actuator_dc_motor_voltage_sag` | Image (45 N·m stall, ~500 W, 200 W cap, ~46.7→48.8 V) contradicts caption (14.0 N·m to 18 rad/s, 212 W, 50.4 V); 45 rad/s wheel; battery model is draco's own |
| draco `fig1_mpc_vs_student_tracking` (d) | Compute-only lump: student 0.22 ms, MPC 28.4 ms, host unstated. Not REAL (not Pi); no MODEL/RIG parts; no split available |

## Max-speed figures (`max_speed_and_reward_pack.zip`, 1,331,211 B, 30 Nov)

| Figure | Hash | Status | Why |
|---|---|---|---|
| `fig_curve.png` | `46833eadd752` | **current** | 21 Nov hip/thigh curve vs legacy `40(1−ω/19.03)`; 19.03 rad/s marker is assumption A3 |
| `fig_wheel.png` | `2a2fa042974e` | superseded | `τ⁺(ω)=14(1−ω/45)`, marker 40 rad/s = 3.44 m/s |
| `fig_T2.png` | `c8249f30ea3d` | superseded | limits 19.03/9.52/45; ceiling adds `R·ω_w^lim` |
| `fig_ladder.png` | `d1a916b17b53` | superseded | 3.87 = 45·0.086, 3.44 = 40·0.086 |
| `fig_dash.png` | `273ec2677f88` | superseded | `t₁₀₀ ≥ 100/v* + v*/(2μg)`, v* 16.40/13.22/8.62/9 |
| `fig_reduced.png` | `e26a675b80b0` | superseded | class G assumes stance wheel at 40 rad/s (G2) |

Real maximum wheel speed is 33–35 rad/s (D01).

## Chat-named files (0 of 13 found)

| Entry | Chat page | Local |
|---|---|---|
| `xterra_pipeline.png`, `xterra_pipeline_simple.png` | p. 9, 10 | none |
| `env_collage.png` | p. 21 | none; `environments/docs/images/` has 18 env renders (800×450) |
| `screenshot.png`, `login.png` | p. 134 | none |
| `logs_panel.png` | p. 142–143 | none (agent box) |
| six `fig_*.png` | p. 241 | zip only |
| `videos.txt` | p. 20 | never created |

## Analysis plots (`dark/analysis/.../flat/`)

`ROOT/dark/analysis/` is absent; copies sit under `xfarm/runs/{him-ppo,baseline}/…/xfarm/starter/dark/analysis/`.
Six folders, two sets, each with 11 PNGs + `runs.csv` (41 runs) + `summary.csv`. Results are D05.

| Set | Hash | Size |
|---|---|---|
| `hs_dhav1w/submission/final/flat/` | `8ca51164c10b` | 1.8M |
| `official_sim_20261101_165733/flat/` = `…190212/flat/` | `535ec9c2bdd9` | 2.0M |

PNGs: `effort`, `grf`, `pose_tracking`, `progress`, `smoothness`, `stability`, `survival`,
`timeseries`, `torque`, `tracking`, `wheels`.

## Video publishing

| Item | Fact |
|---|---|
| Before the patch | all 23 scenarios filmed, seed 0; video 977 s of 1477 s (66 %), p. 155–156 |
| Patch `cabf912` (4 Nov) | dash scenarios only by default; `--video-all`; 1477 s → 180 s, same scores |
| On demand | `xfarm render <exp>/<run> --scenarios a,b [--target local\|kaggle\|colab]`, `--list`; writes `<run>/renders/` + Drive |
| Published links | 69/70 `meta.json` have `"videos": {}`; LEADERBOARD Videos `-` in 69/70 rows; one Drive link (him-ppo `20261103-182909`) |

## Privacy and team code

| Item | Fact |
|---|---|
| Photos 3516 / 3069–3070 / 4019 | other participants' names / git history with institute email domain / personal |
| Team code | `IIT_5709` in force; covers 3918/3919 and `06-baselines.tex` l. 182 say 5079 |

## D14 membership corrections

| Entry | Action |
|---|---|
| `parth-2-summary.png` | Drop (personal) |
| `Claude outputs/` | Keep; cross-list D11 |
| `submit/videos/` | Keep, flagged non-DHAV; list `go1_velocity_rl` originals |
| `media/videos/`, `media/photos/` | Redundant with `media/` |
| WhatsApp 4071 / 3373 | Drop / D15 |
| all 13 `# conv` files | None exists; six `fig_*.png` in the zip, seven absent |
| `max_speed_and_reward_pack.zip` | Add: figures D14, proof D01/D11, `reward_audit/` D15 |
| `dark/analysis/.../flat/` | Absent at ROOT; copies in `xfarm/runs/*/…/dark/analysis/`; results D05 |
| `{environments,sim2real-bench}/docs/images/`; `fast_aux/results/videos/`, `dark-horse/*/video/` | Add to D14 |
| `report/*`, `overleaf_paper/figures/`; `xfarm/runs/*/eval-*/videos/` | Stay D11; stay D05 |

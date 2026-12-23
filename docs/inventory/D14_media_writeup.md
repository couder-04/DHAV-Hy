# D14 — Media: figures, videos, photos

The listed folders hold 134 media files (16 PNG, 78 JPG, 40 MP4; 344 MB; no GIF, WebM,
MOV, SVG or PDF). Most important caveat: **none of the 13 chat-named files exists under its
name in ROOT**. Six survive only inside `max_speed_and_reward_pack.zip`, which names.txt does
not list, and five of those rest on the superseded 40/45 rad/s wheel. Hashes are SHA-256
prefixes of the file bytes. "Stream" means the same H.264 stream (`ffmpeg -c copy -f md5`)
in a different container. Video facts are from `ffprobe`.

## 1. What is here

| Path | Files | Size | Dated | What it shows |
|---|---|---|---|---|
| `Claude outputs/` | 2 png | 760K | file 2 Dec | Report layout mock-ups (§4.3) |
| `parth-2-summary.png` | 1 png, 165,865 B | 162K | file 15 Nov | Personal "Parth 2.0" manifesto, not project media |
| `Aux-PPO/figures/aux_ppo_v2_report/` | 7 png | 4.9M | commit `2cd92fd`, 3 Nov | Figures of `aux_ppo_v2_estimator_report.md` |
| `draco/assets/figures/` | 6 png | 3.5M | commit `5f50bc5`, 3 Nov | Figures of `draco/BENCHMARKS.md` §6 |
| `draco/videos/` | 8 mp4 | 14M | commit `4391e2d`, 3 Nov | DRACO-X control and combine, four scenarios at 3.4 m/s |
| `hybrid_gait_broken_lego_bricks/videos/` | 7 mp4 | 150M | commit `dfea731`, 29 Nov | Showcase of `final/final.pt`, ideal physics |
| `thou-shall-climb/video/` | 2 mp4 | 4.6M | commit `1b8644a`, 12 Nov | r10 crawl k3900 on stairs |
| `thou-shall-not-drift/video/` | 1 mp4 | 3.1M | commit `095cfce`, 10 Nov | r8-load k100 flat dash |
| `thou-shall-not-fall/video/` | 1 mp4 | 3.2M | commit `269f115`, 10 Nov | r7-sweep k2000, 10 kg dash |
| `submit/videos/` | 5 mp4 | 6.7M | file 30–31 Oct | Mock problem statement, **Unitree Go1, not DHAV** |
| `_whatsapp_xterra_extract/media/videos/` | 16 mp4 | 142M | chat 6 Nov – 6 Dec | Clips posted to the team chat |
| `_whatsapp_xterra_extract/media/photos/` | 78 jpg | 12M | chat 6 Nov – 5 Dec | Screenshots, whiteboards, covers; never visually filtered |

`_whatsapp_xterra_extract/media/` (153M) is the parent of the last two rows. Its
`MANIFEST.json` marks every photo "unfiltered visually" and excludes 50 items (3 stickers).

## 2. Duplicates

Bytes were compared against every same-size PNG/JPG/MP4 in ROOT; streams against all D14
videos plus the `dark-horse`, `fast_aux` and `eval_runs_pulsar` videos.

| Copy | Same as | Kind |
|---|---|---|
| `_whatsapp…/videos/00003378-dash_min_drift.mp4` | `thou-shall-not-drift/video/dash_min_drift.mp4` | byte-identical `223e477533ca` |
| `dark-horse/r8-load-k100/video/dash_min_drift.mp4` | same | byte-identical, third copy, outside D14 |
| `_whatsapp…/videos/00003628-…mp4` | `hybrid_gait…/videos/01_100m_flat_out.mp4` | stream `ca493c11aa0f` |
| `_whatsapp…/videos/00003627-…mp4` | `…/02_rough_terrain.mp4` | stream `bc323ef9bb7c` |
| `_whatsapp…/videos/00003626-…mp4` | `…/06_250N_push_recovery.mp4` | stream `b027c4a750ba` |
| `_whatsapp…/videos/00003632-…mp4` | `…/07_100m_soft_turf.mp4` | stream `05a5e236ae00` |
| `_whatsapp…/videos/00003104-…mp4` | `fast_aux/results/videos/showcase_policy_fast.mp4` | stream, outside D14 |
| `submit/videos/demo_b2`, `demo_forward_turn`, `demo_push` | `go1_velocity_rl/artifacts/` | byte-identical |
| `submit/videos/demo_wheeled_forward.mp4` | `go1_velocity_rl/artifacts_partc/` | byte-identical |

Each stream copy is 120 bytes smaller (the `encoder=Lavf63.1.102` tag dropped; frame
counts match). Within D14 the duplicates take 76,822,227 bytes (73.3 MiB). The repo copies
are the originals; WhatsApp copies record what was posted, and when.

## 3. Videos

All H.264; only WhatsApp 3373 and 3517 have audio. Outcomes are README or chat claims (D05).

### 3.1 `hybrid_gait_broken_lego_bricks/videos/` — 7 clips, 153.7 s, 1280×720, 30 fps

`scripts/record_showcase.py`, "ideal physics (s2r=off)", 0.5 ms MuJoCo; overlay `profile: ideal (s2r off)`.

| File | Duration | Scenario | README outcome |
|---|---|---|---|
| `01_100m_flat_out.mp4` | 17.73 s | 100 m flat, cmd 11 m/s, then brake | split 11.34 s, peak 9.80 m/s |
| `02_rough_terrain.mp4` | 24.03 s | 5 cm bumps, cmd 6 m/s | 78.8 m, peak 4.51 m/s |
| `03_slippery_terrain.mp4` | 24.03 s | slippery track, cmd 11 m/s | 97.5 m, peak 6.55 m/s |
| `04_climbing_stairs.mp4` | 26.03 s | "temple staircase", cmd 1.8 m/s | 22.5 m, peak 1.60 m/s |
| `05_10kg_payload_100m.mp4` | 27.97 s | 10 kg payload, 100 m | split 20.14 s, peak 5.97 m/s |
| `06_250N_push_recovery.mp4` | 14.03 s | 4 × 250 N side pushes, standing and at 2 m/s | 10.4 m, lane max 0.43 m |
| `07_100m_soft_turf.mp4` | 19.83 s | deformable soft turf, track 13 | lap 13.42 s, peak 8.45 m/s |

These are the "7 videos (aerofreak wanted videos)" posted 29 Nov (`docs/_chat.txt` l. 923).
**Their actuator law is unverified:** the recorder wraps `work/sf28/terra/drive_world_s2r.py`
(not in ROOT), and `sim/copykit/orgsim.py` loaded policies with `actuator_model="auto"` until
`c2783e0` set `"p50"` on 6 Dec, a week later (actuator law: D01).

### 3.2 `draco/videos/` — 8 clips, 21.0 s each, 640×360, 25 fps

Pattern `draco_<policy>_<scenario>_3.4mps.mp4`. The overlay names the checkpoint; the ramp
clip's overlay says `margin_ramp8_3.4`. The README highlights four of the eight.

| Policy | Weights | Checkpoint in overlay | Scenarios |
|---|---|---|---|
| DRACO-X Combine | `weights/draco_x_combine_best.pt` | `model_1500.pt` | dash, grass, ramp, slippery ice |
| DRACO-X Control | `weights/draco_x_control_best.pt` | `model_1525.pt` | same four |

### 3.3 `thou-shall-*/video/` — 4 clips, 25.0 s each, 25 fps

| File | Res | Policy | Setup (README) |
|---|---|---|---|
| `thou-shall-climb/video/stairs_6cm.mp4` | 960×480 | r10 crawl k3900, job `xterra_1104` | cmd 0.8 m/s, 6 cm risers |
| `thou-shall-climb/video/stairs_10cm.mp4` | 960×480 | same | cmd 0.8 m/s, 10 cm risers |
| `thou-shall-not-drift/video/dash_min_drift.mp4` | 960×544 | r8-load k100 | flat, cmd 7 m/s, no payload |
| `thou-shall-not-fall/video/payload_10kg_dash.mp4` | 960×544 | r7-sweep k2000 | cmd 7 m/s, 10 kg, COM +10 cm |

### 3.4 `submit/videos/` — 5 clips, 80 s, 640×480, 50 fps — not DHAV

`submit/` is the pre-competition mock problem statement (Parts B and C), dated 30–31 Oct,
before the chat begins on 3 Nov. The robot is the Menagerie Unitree Go1, trained with SB3
PPO. **`demo_b2.mp4` is deliverable "B2 — MuJoCo video"** (`go1_velocity_rl/README.md`
l. 127), not a Unitree B2. `demo_b2`, `demo_forward_turn` and `demo_push` (18 s each) show
Go1 forward, yaw and push (Part B). `demo_wheeled_forward` (12 s) shows the grafted-wheel
Go1 (`go1_wheeled.xml`, D02; Part C). `demo_unified_slip` (14 s) is, by name, the
`unified_slip` Kaggle run.

### 3.5 `_whatsapp_xterra_extract/media/videos/` — 16 clips, 285.1 s

Content is taken from the chat line beside each attachment and from a mid-clip frame.

| ID | Date | Duration, res, fps | Content |
|---|---|---|---|
| `00003042-dash_standing` | 6 Nov | 22.32 s, 640×360, 25 | early DHAV dash; "doesn't turn, reverse, climb stairs" |
| `00003076` | 7 Nov | 13.43 s, 1280×720, 30 | stairs (10 cm) and ramps |
| `00003104` | 8 Nov | 46.36 s, 960×540, 25 | fast_aux update, "solves the drift issue"; stream = `showcase_policy_fast.mp4` |
| `00003128-sprint7_speed` | 8 Nov | 12.00 s, 960×544, 25 | sprint, cmd 7 m/s |
| `00003147` | 9 Nov | 12.00 s, 1480×544, 25 | distilled policy plus telemetry panel (`energy-dust/deep`) |
| `00003373` | 14 Nov | 10.08 s, 1280×720, 24, AAC | external reference: bound/trot/pace/rotary gallop, legged robots without wheels |
| `00003378-dash_min_drift` | 14 Nov | 25.00 s, 960×544, 25 | = `thou-shall-not-drift` clip |
| `00003517` | 22 Nov | 3.52 s, 496×368, 30, AAC | phone clip of the review meet: judge's `stride8511_r007_m399`, `mu 0.4`, flat |
| `00003521` | 23 Nov | 17.07 s, 1280×720, 30 | hybrid_gait `superspeed`, "top speed of 9.1 m/s" |
| `00003626` / `3627` / `3628` / `3632` | 29 Nov | as §3.1 | = hybrid_gait 06 / 02 / 01 / 07 |
| `00003761` | 2 Dec | 20.20 s, 1280×720, 30 | Isaac Sim 5.1.0 on grass, "6.92 m/s on 11 m/s fwd command" |
| `00003856` | 2 Dec | 26.53 s, 1280×720, 30 | Isaac Sim wet grass and mud; author flags a wall clip-through bug |
| `00004071-GIF` | 6 Dec | 0.93 s, 480×480, 15 | reaction meme |

## 4. Figures and photos

### 4.1 `Aux-PPO/figures/aux_ppo_v2_report/` — 7 PNG, about 3000–3200 px wide

The estimator report embeds all seven (`fig1_velocity_tracking_composite`,
`fig2_why_not_wheel_odom_slip`, `fig3_causal_actor_ablation`, `fig4_auxiliary_heads_and_latent`,
`fig5_training_health_diagnostics`, `fig6_hardware_factors_telemetry`, `fig7_stress_and_symmetry`).
**Fig 6B is on the superseded wheel basis:** a DC envelope from 14 N·m to about 45 rad/s, and
a "Loaded Speed Ceiling (3.44 m/s)" line at 40 rad/s. The 3 Dec value is 33–35 rad/s (D01).

### 4.2 `draco/assets/figures/` — 6 PNG, about 3500–4000 px wide

`BENCHMARKS.md` §6 embeds all six (`fig1_mpc_vs_student_tracking`, `fig2_dynamic_roll_banking`,
`fig3_curb_pitch_squat_and_grf`, `fig4_actuator_dc_motor_voltage_sag`,
`fig5_benchmark_scenarios_comparison`, `fig6_dagger_distillation_convergence`).

- **Fig 4 contradicts its caption.** The caption says a 14.0 N·m wheel stall to 18 rad/s,
  212 W peak and a 50.4 V start. The image shows a 45 N·m stall, a ~500 W peak under a
  200 W cap line, and a pack trace starting near 46.7 V that peaks near 48.8 V. Both use a
  45 rad/s no-load wheel, which is superseded. The 12S battery model is draco's own;
  the organiser published none.
- **Fig 1(d) latency** is policy compute only: student 0.22 ms per step, MPC teacher
  28.4 ms, host not stated. It is not REAL (not measured on the Pi), has no MODEL or RIG
  parts, and cannot be split further.

### 4.3 `Claude outputs/` and `parth-2-summary.png`

`Claude outputs/` holds only two 1800×1014 PNGs. `all_covers.png` shows ten report-cover
designs with placeholder titles and team 5709. `body_pages.png` shows ten matching
body-page layouts (introduction through timeline). Both are report design drafts (D11), not
data. `parth-2-summary.png` (1600×2100) is a personal self-improvement poster.

### 4.4 `_whatsapp_xterra_extract/media/photos/` — 78 JPG

Sorted from contact sheets and the adjacent chat lines; not audited photo by photo.

| Kind | Examples (ID after `0000`) |
|---|---|
| Leaderboard and organiser-eval screenshots | 3154, 3170, 3313 "scores", 3329 "Ranked", 3427, 3649, 3650, 3703 "Today's Leaderboard" |
| Discord and organiser messages | 3142, 3418, 3766–3767 (2 Dec braking-curve exchange), 3801, 3810, 3816, 3927, 3951 |
| Meeting minutes | whiteboards 3049 ("Xfarm architecture"), 3052–3053, 3098–3100, 3245–3246, 3257–3258; paper 3349 |
| Tooling screens | 3302–3303 (`agent.yaml`), 3475–3476 (xfarm CLI), 3914 |
| Rules, tables, slides | 3836 score split 25 / 60 / 5 / 10 % (hidden sim / real test / presentation / report; matches the organiser PDF), 3758, 3835 |
| Report cover drafts | 3907 "TEAM CODE 5709"; 3918, 3919 "IIT CODE 5079" |
| Review meet / personal | 3516 Google Meet capture of `stride8511_r007_m399`; 4019 team asleep in the lab |

**Privacy:** 3516 shows other participants' names; 3069/3070 capture git history with
"iitp.ac.in mentioned"; 4019 is personal. **Team code:** the organiser thread is `IIT_5709`
(`KEY_FACTS.md` l. 34). Covers 3918/3919 and `overleaf_paper/sections/06-baselines.tex` l. 182 say 5079.

## 5. Chat-named files

`find ROOT -name <file>` (excluding `node_modules`, `.git`, `.venv`, `.mujoco-venv`): **0 hits** for all 13.

| Entry | Chat source | Local copy |
|---|---|---|
| `xterra_pipeline.png` | p. 9: full pipeline (setup, Kaggle pool + Colab, eval suite, leaderboard, PARAM, submission); a Google Doc copy was planned (p. 10) | none |
| `xterra_pipeline_simple.png` | p. 10: landscape version | none |
| `env_collage.png` | p. 21: chat attachment while building the 10-environment suite | none; per-environment renders in `environments/docs/images/` (18 PNG, 800×450) |
| `screenshot.png`, `login.png` | p. 134: leaderboard with him-ppo row expanded; password page | none |
| `logs_panel.png` | p. 142–143: "Logs & files" panel, `/workspace/xterra_lb/` on the agent box | none |
| `fig_curve`, `fig_wheel`, `fig_ladder`, `fig_reduced`, `fig_T2`, `fig_dash` (.png) | p. 241: max-speed proof outputs, `/workspace/max_speed/` | **only in `max_speed_and_reward_pack.zip`** (§6) |
| `videos.txt` | p. 20: planned `benchmarks/runs/<policy>/<run-id>/videos.txt`, Drive links | never created (§8) |

## 6. Max-speed figures: status

`max_speed_and_reward_pack.zip` (1,331,211 B, ROOT, entries 30 Nov) holds `max_speed/` (proof
`.md`/`.pdf`/`.html`, six figures, two `t4_*.json`) and `reward_audit/`. Figures are 1050×600; `fig_ladder` 1500×840.

| Figure | Hash | Plots | Status |
|---|---|---|---|
| `fig_curve.png` | `46833eadd752` | 21 Nov hip/thigh curve vs legacy `40(1−ω/19.03)`; marker "operating limit 19.03 rad/s (16.67 N·m)" | **current** for the curve (D01); the 19.03 marker is the proof's assumption A3 |
| `fig_wheel.png` | `2a2fa042974e` | `τ⁺(ω)=14(1−ω/45)` and losses; marker "40 rad/s = 3.44 m/s" | **superseded**, wheel at 40/45 rad/s |
| `fig_T2.png` | `c8249f30ea3d` | ceiling vs knee range; legend "official limits 19.03/9.52/45" | superseded: the ceiling adds `R·ω_w^lim` with 45 rad/s |
| `fig_ladder.png` | `d1a916b17b53` | bounds 19.87, 16.90, 17.33, 16.40, 13.22, 12.59, 8.62, 7.63, 3.87, 3.44 m/s | superseded: 3.87 = 45·0.086 and 3.44 = 40·0.086; the ceilings use 45 |
| `fig_dash.png` | `273ec2677f88` | `t₁₀₀ ≥ 100/v* + v*/(2μg)`, v* = 16.40, 13.22, 8.62, 9 | superseded with those v* |
| `fig_reduced.png` | `e26a675b80b0` | reduced-model T3 upper and T4 constructed speed vs hip height | superseded: model class G assumes the stance wheel at 40 rad/s (G2) |

## 7. Analysis plot sets (`dark/analysis/.../flat/`)

`ROOT/dark/analysis/` does not exist. The chat lists these folders in the Kaggle
`xfarm-starter` dataset, created 3 Nov (conv log p. 81–82). The only local copies are the starter snapshots in
`xfarm/runs/{him-ppo/20261103-182909-him-ppo-a3ba,baseline/20261103-182913-baseline-372b}/xfarm/starter/dark/analysis/`.

| Set | Copies | Hash over all files | Size |
|---|---|---|---|
| `hs_dhav1w/submission/final/flat/` | 2 | `8ca51164c10b` | 1.8M |
| `official_sim_20261101_165733/flat/` | 2 | `535ec9c2bdd9` | 2.0M |
| `official_sim_20261101_190212/flat/` | 2 | `535ec9c2bdd9`, same as 165733 | 2.0M |

Six folders, two distinct sets. Each has 11 PNGs (`effort`, `grf`, `pose_tracking`,
`progress`, `smoothness`, `stability`, `survival`, `timeseries`, `torque`, `tracking`,
`wheels`), `runs.csv` (41 runs) and `summary.csv`. Byte sizes match the chat listing
(`hs_dhav1w/.../effort.png` is 123,261 B in both). `tracking.png` sweeps vx −2…3 m/s,
vy ±1.5 m/s and wz ±2 rad/s. Numbers are D05.

## 8. How videos were made and published

- **Before the xfarm patch**, every eval filmed all 23 scenarios on seed 0 (conv log
  p. 156); video took 977 s of a 1477 s eval (66 %, p. 155). Job wall time, not latency.
- **Patch** (render commit `cabf912`, 4 Nov): eval films only `dash_standing` and
  `dash_standing_payload`; `--video-all` films all (`xfarm/xfarm/cli.py` l. 724).
  `xfarm render <exp>/<run> --scenarios a,b [--target local|kaggle|colab]` (`--list` for
  names) re-renders a finished run into `<run>/renders/` and the Drive; "renders never touch
  eval/ or job_result.json" (l. 290). The 4-scenario × 3-seed test went 1477 s → 180 s with
  identical scores (p. 156).
- **Drive links were never filled in.** 69 of 70 `benchmarks/runs/*/*/meta.json` have
  `"videos": {}` (`dark-final/xterra_1044` has no key). `benchmarks/LEADERBOARD.md` Videos
  is `-` in 69 of 70 rows; one Drive folder link sits on the him-ppo `20261103-182909` row
  (URL not copied). Film-everything runs stay local, e.g.
  `xfarm/runs/him-ppo/20261103-182909-him-ppo-a3ba/eval-v1.2.1-1seed/videos/` (23 MP4, 36M).

## 9. Measured, claimed, assumed, missing

Measured: counts, sizes, hashes, stream identity, video properties, commit dates, absences.
Claimed only: every speed, distance and fall in READMEs and chat captions. Assumed inside
figures: the 45 rad/s wheel, draco's battery model, `fig_curve`'s 19.03 rad/s leg limit.
Missing: pipeline diagrams, env collage, leaderboard screenshots, Drive renders, the
hybrid_gait recorder script.

## 10. Consequences

- Cite the repo copies (§2); WhatsApp videos are provenance only. Dedup frees 73.3 MiB.
- Do not use `fig_wheel`, `fig_T2`, `fig_ladder`, `fig_dash`, `fig_reduced`, draco fig 4
  or Aux-PPO fig 6B for wheel or speed claims: they encode 40/45 rad/s; the real maximum
  is 33–35 rad/s. `fig_curve` is safe for the leg curve.
- Draco fig 4 and its caption disagree; quote neither without saying so.
- The hybrid_gait showcase is ideal physics with an unverified actuator law, so it is not
  evidence for the evaluated P50 robot until re-recorded after `c2783e0`.
- `submit/videos/` is a Go1; never present it as competition footage.
- Filter the WhatsApp photos (names, institute emails, personal photo) before external use.
  The team code is 5709.
- For video of a scored run, use `xfarm render`; only one published run links any video.

## 11. Corrections to D14 membership

| Entry | Problem | Moved to |
|---|---|---|
| `parth-2-summary.png` | Personal manifesto, no project content | Drop from the inventory |
| `Claude outputs/` | Media, but only two report-layout mock-ups | Keep in D14; cross-list D11 |
| `submit/videos/` | Mock-PS Go1 clips, byte copies of `go1_velocity_rl/artifacts{,_partc}/*.mp4` | Keep, flagged non-DHAV; list the `go1_velocity_rl` originals beside it |
| `_whatsapp…/media/videos/`, `/photos/` | Repeat their parent `media/` | Keep the parent only |
| `_whatsapp…/videos/00004071-GIF-…mp4` | Reaction meme | Drop |
| `_whatsapp…/videos/00003373-…mp4` | External gait reference, not our robot | D15 |
| all 13 `# conv` files | None exists under its name | Six `fig_*.png` survive in the zip below; the other seven are absent |
| `max_speed_and_reward_pack.zip` | Not in names.txt; only copy of six conv figures and `MAX_SPEED_PROOF.*` | Add: `max_speed/fig_*` to D14, `MAX_SPEED_PROOF.*` to D01/D11, `reward_audit/` to D15 |
| `dark/analysis/.../flat/` | Absent at ROOT | Copies under `xfarm/runs/*/xfarm/starter/dark/analysis/`; results D05 |
| `environments/docs/images/` (18 PNG); `sim2real-bench/docs/images/` (16, byte-identical subset) | Environment renders; closest stand-in for `env_collage.png` | Add to D14 |
| `fast_aux/results/videos/` (4 MP4); `dark-horse/{r8-load-k100,r11-b-k3400,lc5}/video/` (3 MP4) | Policy videos missing from D14; two duplicate D14 clips | Add to D14 |
| `report/figures/`, `report/previews/`, `overleaf_paper/figures/` | Report figures | Stay D11 |
| `xfarm/runs/*/eval-*/videos/` | Eval videos | Stay D05 |

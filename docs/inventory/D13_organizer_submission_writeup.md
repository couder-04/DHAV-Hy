# D13 — Organizer material, licenses & submission packaging

The organiser's rules live in two PDFs and roughly 107 Discord posts. The challenge brief (`xTerra Robotics.pdf`, 29 Oct) defines the
task, scoring and deliverables. The end-term guidelines (28 Nov) add a repo layout and rules of engagement. Discord rulings from
1 Nov to 3 Dec change or fill in about two dozen points. The current package is `dark/submission/`: it is TorchScript and has the
README's five-file layout. **Most important caveat:** the local `dark` checkout is not what was shipped. `origin/main` carries a
newer `final.pt` (5 Dec, `271feb8db788`), and the local `main` holds an unpushed 6 Dec commit that rewrote `deploy.yaml` beside
the older 4 Dec weights (`43eb9758ef52`).

Hashes are SHA-256 prefixes of the file bytes. Times are IST. "Capture" means `_aerofreak_extract/` (D17), which holds every
Aerofreak post from 31 Oct to 3 Dec, captured 5 Dec. Robot description: see D02. Actuator law: see D01. `deploy.yaml` schema: see D08.

## 1. What is here and which copy is current

There are only two organiser PDFs, in eight files. `xTerra.pdf` is not a separate document.

| Path(s) | Hash | Bytes | What it is |
|---|---|---|---|
| `dark/`, `dark-horse/`, `himloco-train/`, `organizer_kit/…/`, 2× `xfarm/runs/*/xfarm/starter/dark/` → `xTerra Robotics.pdf` | `4d7d64c94be8` | 2,416,526 | Organiser brief. 7 pages. Figma export, title `PS-InterIIT-Tech-15`, created 2026-10-29 14:09:49 UTC. In the starter repo from 1 Nov (`136dd1e`). |
| `xTerra.pdf`, `go1_velocity_rl/xTerra.pdf` | `6d4ea70a4395` | 2,802,902 | The same document. Text is identical page for page. Re-saved by macOS Quartz (AppendMode) at 17:46:29 UTC the same day with **103 highlight annotations** (pages 2–7: 1, 26, 31, 22, 8, 15). This is the team's marked-up reading copy. |
| `_whatsapp_xterra_extract/docs/00003665-…` and `00004052-xTerra Endterm Submission Guidelines.pdf` | `c0ae3b47c926` | 3,933,155 | Second organiser document. 6 pages. Figma, created 2026-11-28 09:47:45 UTC. Posted to the team WhatsApp on 29 Nov 23:07 and again on 6 Dec 00:11. names.txt files it only under D11. |

The highlights mark the scoring points: speed, CoT, the 10 kg payload, ±7/+14 cm COM shift, 250 N for 0.1 s, the 70° trip, no
re-run, the standing start, `final.pt`, and two attempts. They add no text.

The other entries:

| Entry | Contents | Status |
|---|---|---|
| `dark/organizer_material/` | One file, `README.md` (2,243 B, 2 Dec). It indexes root starter files: the PDF, `README.md`, `.github/workflows/`, `xterra_loco/`, `scripts/`, `licenses/`, `submission/`. | Untracked in `dark` git (`??`). Team-written. It warns that root scripts may carry team edits. |
| `dark/licenses/`, `dark-horse/licenses/`, `himloco-train/licenses/` | 4 files each | Byte-identical to each other and to the kit (§7) |
| `_whatsapp_xterra_extract/organizer_kit/` | `xterra_high_speed_challenge-main/`, 85 files | Not the organiser's pristine starter (§5) |

## 2. The problem statement as written (`xTerra Robotics.pdf`)

Page 1 is the title ("MID PREP, High speed locomotion policy for wheeled quadruped") and page 2 is the company intro.
The rules are on pages 3–7.

| Topic | What the PDF says |
|---|---|
| Task | RL policy for high-speed **blind** locomotion of DHAV-Hy, flat plus uneven terrain "upto ~10 cm obstacles". Inputs: joint states and IMU only. |
| Judged on (p. 3) | Very fast forward velocity ("main criteria"). Low CoT. Lateral and yaw tracking at low speed. No falls; handle minor disturbances. No self-collisions. Yaw comfortably at high forward speed. Payload ≥ 10 kg. Some sim-to-real measures. |
| Interface (p. 4) | 50 Hz. Outputs **16-dim joint positions**: legs position-controlled, wheels velocity-controlled. Input is joint states and IMU, "or a history of". Driven from a Flysky/Radiomaster-type transmitter. **One policy**, no toggling. Fall recovery not needed. |
| Compute | "equivalent to a Raspberry Pi". A policy-size cap is promised "later". |
| Robustness | Friction cannot be assumed. Payload on top shifts the COM by at least ±7 cm in x/y and +14 cm in z. Lateral push 250 N for 0.1 s. Push recovery only. |
| Safety (p. 5) | Hardware trips at 70° pitch or roll, which ends the run. A policy-caused fall gets **no re-run**. |
| Evaluation setup | Open ground (football field). 100 m dash **from a standing pose**, with no yaw test in the dash. Two leaderboards, sim and real HW; sim is "more rigorous" and its script hidden. Public scoreboard every 4 days. |
| CoT | Shown only as an image: `CoT = E/(m·g·d) = P/(m·g·v)` |
| Deliverables (p. 6) | Private fork readable by the organiser, always containing the latest policy as `final.pt` and the architecture in the runner files. All files needed for end-to-end reproduction. |
| Scoring | Hidden sim 25 %, real test 60 %, novelty talk 5 %, technical report 10 %. Text says "three components"; the table has four rows. |
| Pre-deployment gate | Must pass the organiser's sim safety test on `final.pt` before the robot runs. |
| Hardware run (p. 7) | xTerra zero-calibrates and flashes. A team driver runs the timed 100 m dash. Two attempts, best counts. |

## 3. What the PDF does not specify

- **No numeric `vx_max`.** The PDF says only "as fast as possible". On 4 Nov the team read it for this and found none (conv log
  p. 83–84). The organiser's later rule (4 Nov 23:28) is to put the trained max speed in `deploy.yaml`. The organiser's 4 Nov
  example `deploy.yaml` (`b4336ec`) has no `vx_max` key; its `twist_command.lin_vel_x` is `[-1.0, 0.5]`.
- No deadline, size cap, Pi model or RAM, observation ordering ("clear once the repo is shared"), or `.pt` format (TorchScript
  came on 4 Nov).
- No actuator, braking or wheel curves. No stopping distance. No self-collision margin.
- **Stairs are not named.** The PDF only says obstacles up to ~10 cm.
- No CoT measurement method. The review meet (22 Nov) said CoT comes from battery power on hardware.

## 4. End-term submission guidelines (28 Nov)

This restates the PDF (weights 25/60/5/10, 50 Hz, 16 outputs, Pi-class compute, two attempts, 70° trip) and adds:

| Section | Content |
|---|---|
| 1.1 Repo | `final.pt` "**at its root**". Architecture in runner files "so the checkpoint loads without extra code". The size cap "will be announced". |
| 1.2 Reproducibility | Training scripts, env/reward code, curriculum, DR settings, configs, **seeds and training logs**. xTerra may re-run training. |
| 1.3 Report | Findings, ablations, setup, timeline. Must **list every public paper, codebase, pretrained model or dataset, with its licence**. |
| 2 Layout (proposed; extras carry no penalty) | `final.pt`, `runners/`, `train/` + `configs/`, `logs/` (curves plus own sim results for speed, CoT, push, payload), `report/<team_code>_technical_report.pdf`, `presentation/<team_code>_novelty_presentation.pdf`, `README.md` |
| 3 Timeline | Freeze `final.pt`, runners, report and slides before the finals; the latest commit is evaluated. Sim gate, then talk, then hardware run. Deadline printed as the placeholder **`[DD/MM/2026, EOD]`**. |
| Data handling | "The provided URDF and codebase are for this competition only and must not be redistributed." |
| Allowed | Any algorithm or architecture, if declared. Pretrained models and code if licences permit and are declared. Privileged info in training only. DR of friction, mass, COM, motor strength, latency, noise. History or recurrent nets if they run at 50 Hz on Pi-class compute. |
| Not allowed | Perceptive input at deployment. Policy switching mid-run. Assuming fixed friction. Reverse-engineering or detecting the hidden eval. Changing robot model, gains or interface away from the real robot. Omitting files needed to reproduce `final.pt`, or committing a `final.pt` the repo cannot reproduce. |

**Conflicts.** The guidelines put `final.pt` at the repo root; the README contract puts it in `submission/` (§8). `dark` has no
root `final.pt`, `runners/`, `logs/`, `report/` or `presentation/`. The layout is "proposed", so this is not a violation, but
neither layout is confirmed as the one the evaluator reads. "Not allowed: switching between policies" is consistent with the
16/18 Nov rulings only if all switching sits inside one TorchScript.

## 5. Organiser repo, `organizer_kit` and starter copies

Upstream is `xterra-robotics/xterra_high_speed_challenge` (`dark/.github/workflows/sync-upstream.yml`). The team fork that the
organiser reads is `IIT-5709-IIITTM15/xterra_high_speed_challenge` (`checkpoint.yml`). `energy-dust/dark` is the team's working
mirror; it is not the organiser repo. Of `dark`'s commits, 25 are the organiser's: 24 by `Mehul0x` and 1 by `Mehul Anand`.
15 of those are leaderboard updates.

The README's sections 1–10 (submission contract, setup, layout, "know the robot", guidance) are **byte-identical** between the
4 Nov kit README and `origin/main` on 4 Dec. Only the leaderboard block changed: from "2026-11-04 19:06:29 UTC · 22 teams · 18
evaluated" to "2026-12-04 · 23 teams · 22 evaluated". Leaderboard values are D05.

**`organizer_kit` is the team's fork, not the organiser's starter.** WhatsApp shows it attached on 10 Nov 13:47 as
`xterra_high_speed_challenge-main (1).zip`, with the message "This is the submission". `MANIFEST.json` marks it "(filtered)".
All 85 files match `dark` commit `fe9cca4` (9 Nov, "Remove team notes"), which has 129 files. The 44 missing files are the four
`.pt` (`submission/final.pt`, `final_weights.pt`, two `aux_ppo/checkpoints`), `scripts/export_final.py`,
`scripts/train_hs_dhav1w.sh`, `scripts/mjlab/train.py`, `submission/MODEL_CARD.md`, eight `scripts/_*.py` helpers,
`.github/workflows/`, and the team's `distill/`, `sprint_router/` and most of `aux_ppo/`. The kit still contains team code:
`aux_ppo/`, `go2_parity_rewards.py`, and the team's 8 Nov `submission/deploy.yaml` (`vx_max: 7.0`, `history_length: 10`).
Its README points to `export_final.py` and to a `final.pt` that it does not contain.

Compared with other trees, 9 of the 85 kit files differ from `dark-horse`: README, `_actuator.py`, `sim2sim_mujoco_dhav1w.py`,
both yamls, `rl/runner.py`, `config/dhav1w/__init__.py`, `phase1_highspeed_env_cfg.py`, `go2_parity_rewards.py`. 6 differ from
`dark`: README, `_actuator.py`, both yamls, `mjlab_writer.py`, `dhav1w_constants.py`. D02's "identical to dark-horse" holds
for the robot files only.

The closest copy of the **original 1 Nov starter** is `xfarm/runs/{baseline,him-ppo}/20261103-*/xfarm/starter/dark/`. The two
copies are identical. 86 of 98 files match upstream `136dd1e`, including the README. The robot model predates the 2 Nov
"Updated robot model". Of the 12 non-matching files, 7 were modified (curricula, both env configs, `_scene_builder.py`,
`_actuator.py`, `sim2sim_mujoco_dhav1w.py`, `eval_hs_dhav1w.sh`) and 5 are absent upstream (`out.mp4`, `scene_course.xml`,
`scene_flat.xml`, `docs/material.md`, `train_hs_gated.sh`).
`dark`'s git history (`136dd1e`, `8d386e6`, `b206469`, `b4336ec`) is the authoritative organiser source.

## 6. Rules vs later rulings, dated

| Date (IST) | Source | Ruling | Relation to the PDF |
|---|---|---|---|
| 29 Oct | PDF | Baseline rules (§2) | — |
| 1 Nov 00:27–00:57 | Aerofreak | Fork and give `Mehul0x` access ("read", 10 Nov). Public leaderboard is a stability aid, not final scoring; first eval 4 Nov. `.pt` + `deploy.yaml` are converted, `agent.yaml` is a sanity check, keep `runner.py` matched. Actor up to ~1M params is fine. | Adds a format and a size hint |
| 1 Nov | git `b9a62dc`…`136dd1e` | Starter repo and README contract | — |
| 2 Nov | git `8d386e6`, `b206469` | "Updated robot model"; wheel visual offset fixed in the URDF | — |
| 4 Nov 22:19 | Aerofreak | Asked about obstacle courses or stairs: "sprint as I said, some uneven will be tested and that will be very quick" | **Stairs out.** The team only acted on it on 20 Nov (conv log p. 200). |
| 4 Nov 22:35 | Aerofreak; git `b4336ec` | **`final.pt` must be TorchScript**; `scripts/export_final.py` added; `submission/` changed. Update the complete codebase in the fork. | PDF silent on format |
| 4 Nov 23:28 | Aerofreak | `deploy.yaml` must carry the max speed the policy was trained to | Fills the missing `vx_max` |
| 6 Nov, 9 Nov | Aerofreak | Report shows ablations, including failed ones. Hide personal info or the OC may disqualify. | — |
| 10 Nov 12:06 | Aerofreak; git `0184237` | **One fall or one self-collision = fail**; the leaderboard counts both in every scenario | Hardens "no self collisions" |
| 10 Nov 12:30, 13:02 | Aerofreak | Real robot derates kp at a joint limit. Final eval uses `dhav1w` constants by default. Sim has low weight. | — |
| 11 Nov 17:38 | Amar Krish, #announcement (Discord summary) | ZIP named `<teamcode>_<companyname>.zip` | — |
| 16 Nov 18:35 / 20:15 | Aerofreak, IIT_5709 (Discord summary and conv log only) | "Yes, Yes, Rpi 4": hand-switched multi-network `.pt` and a learned gating layer are both allowed | Squares "single policy" with MoE. **Not in the 5 Dec capture**, whose IIT_5709 thread starts 18 Nov. |
| 18 Nov 10:05 | Aerofreak, IIT_5709 (captured) | "as long as your torchscript contains everything, you can do whatever you want" (scripted gait, heading hold, clamps) | Covers 16 Nov |
| 18 Nov 10:21 | Aerofreak | **Policy output not clipped**; hardware derates joints at limits; "not simulating this yet" | — |
| 18 Nov 10:24 / 10:42 | Aerofreak | Locked in the final eval: actuator blocks, effort limit, wheel-velocity clip, `policy_dt`. Organiser trains at **kp 40, kd 1**. Joint angle and velocity limits will match the design. | — |
| 18 Nov 11:06 | Aerofreak | "URDF is wrong, my bad" | No file changed: the URDF says legs `velocity="6.8"`, wheels `"73"`; constants say 19.0315 / 45 rad/s, the same at `136dd1e`, `b206469` and `origin/main`. Conv log p. 200 calls this "corrected". |
| 18 Nov 19:42 / 21:57 | Aerofreak | Step within **0.02 s** for real 50 Hz with other onboard work. RAM is limited (history up to 50 tried). Board: **Pi 4B**. | Pins "a Raspberry Pi" |
| 21 Nov 17:32 | Aerofreak | Dyno P50 leg curve (motoring, no-load). Knee: torque ×2, speed ÷2. No braking data. | New; formula in D01 |
| 21 Nov 18:20 / 19:38 | Aerofreak | Evals every 2 days. No privileged info in `deploy.yaml`; `num_one_step_obs` = 60; stricter checks to come. | PDF said every 4 days |
| 22 Nov 19:00 | Review meet (PDF 23 Nov 15:01) | Deployability gate first, then speed and CoT. CoT from battery power. No stairs. 100 m track, no FPV. | — |
| 23 Nov 14:05 | Aerofreak "yes" (reply target not captured) | Discord summary: eval uses only the posted curve | — |
| 28 Nov | End-term guidelines | §4 | Placeholder deadline |
| 29 Nov 12:29–12:44 | Aerofreak | 100+ scenarios per team. **Curve used in evaluation**; braking = flip the motoring curve. Evals daily. | — |
| 30 Nov 12:39–15:08 | Aerofreak; git `c3ec62e`, `3e0ce80` | Report in research-paper style; LaTeX optional; logs as TensorBoard or a PDF of curves. `mean_action_std` < 0.3. Peak torque cannot be held. Leaderboard adds 10 kg payload scenarios and a 0.30 m flat base-height floor. | — |
| 2 Dec 11:14–18:27 | Aerofreak | Wheel motor model "Not available". Will not share his braking curve. Size chart: "most architectures are below this". Report "3 Cs", no page limit. Final PPT includes novelty. "Measure your runtime on rpi." | — |
| 3 Dec 14:33 | Aerofreak | **Hardware change:** max wheel speed (actual, not no-load) **33–35 rad/s** | README: 40 max / 45 no-load |
| 3 Dec 17:41 | Team WhatsApp (second-hand) | "6 eod hai final submission" | Only date found; the guidelines leave it blank |
| 4 Dec | git `eca3539` | Full re-evaluation with wheel `condim 6` and 35 rad/s loaded wheel speed | — |
| undated | Discord summary, knowledge §13.1 | `kp`, `kd` and default pose may change; **wheel kd ≤ 1.5** | Not in the capture; source not located |

## 7. Licenses

The `licenses/` folders in `dark`, `dark-horse`, `himloco-train` and the kit are identical: `README.md` (`da96aee9cd63`,
1,412 B), `mjlab-Apache-2.0.txt` (`7d507fec7bdf`, 729 B), `MuJoCo-and-Warp-Apache-2.0.txt` (`8b9293f1c293`, 612 B),
`rsl_rl-BSD-3-Clause.txt` (`d583ff381232`, 1,686 B). The two Apache files are short notices pointing to the top-level `LICENSE`
(Apache-2.0, `963528e8f30a`, 11,350 B, identical in all four trees). PyTorch, Gymnasium and NumPy are listed as BSD/MIT. None
of these packages is vendored.

**DHAV-Hy Robot Description License** (`xterra_loco/mjlab/assets/dhav1w/LICENSE`, `f08526fbf3d6`, 3,162 B, one text wherever
present) covers the MJCF, STLs, URDF and constants.

- Copyright 2025–2035 xTerra Robotics. Not Apache.
- **Grant:** royalty-free, non-transferable use, modification and redistribution only for (a) Inter IIT Tech Meet 15.0 and
  (b) non-commercial research or education, including publishing results. Redistribution only inside a derived repo, with this
  `LICENSE` **and the repo's `NOTICE` unmodified**.
- **Reserved:** commercial use, building hardware, standalone redistribution or inclusion in other projects, and use of the
  names or logos. No patent rights.
- **Attribution:** name the robot DHAV-Hy and credit xTerra Robotics. As-is, "a simulation model … not a specification".
  Terminates on breach.

Gaps:

- **No `NOTICE` in `dark`, `dark-horse`, `himloco-train` or the kit**, although `licenses/README.md` cites one and the
  license requires it. Only `RMA/`, `sim2real-policy/` and `thou_shall_move_laterally/` carry `NOTICE` (`f433ac718854`, 719 B).
- 22 of 90 `dhav1w/` directories carry the `LICENSE`. The 11 that hold meshes or MJCF without it are `saipipeline1`, four
  `GPU_Runner/release-src/train-speedv{7,7b,8,9}-*`, and six `official_bench_package/vendor_dark_main` copies (root, `ops_kit/`,
  2× `light-matter/`, 2× `_whatsapp_xterra_extract/final_v3_nontrain/`). The other 57 hold constants only (`emin_job-`,
  `GPU_Runner` experiments, `xfarm/experiments`), and constants are also covered by the license.
- **Conflict:** the end-term guidelines forbid redistributing the URDF and codebase beyond the competition. That is stricter
  than license grant (b) and the Apache-2.0 code license. Treat the stricter reading as binding for any public release.

## 8. Required submission package and where ROOT matches it

The README contract requires `submission/` with five files from one run. `final.pt` must be TorchScript, and the architecture
in the committed code must match the weights at every commit.

```
submission/
  final.pt           TorchScript policy
  final_weights.pt   raw checkpoint, weights only
  deploy.yaml        the contract the evaluator reads
  agent.yaml         runner config it trained under
  MODEL_CARD.md      what the policy is and cannot do
```

The organiser's own 4 Nov example (`b4336ec`) ships four of these; it has no `final_weights.pt`. Chat pages 214 and 225
(20 Nov) say to ship "the raw rsl_rl model_<N>.pt, not TorchScript". That contradicts the 4 Nov rule. The shipped file follows
the rule.

| Package | `final.pt` | Notes |
|---|---|---|
| `dark/submission/` (local) | `43eb9758ef52`, 3,970,560 B, 4 Dec | All 5 files. TorchScript zip (`code/__torch__/…`); `final_weights.pt` is a state dict (`35487436478c`). `MODEL_CARD.md` hashes match `deploy.yaml` `fabbe21fe147` and `agent.yaml` `194e04cb5a95`. `deploy.yaml`: schema 2, `num_one_step_obs` 60, `history_size` 10, `policy_dt` 0.02, `vx_max` 8.0. |
| `dark` `origin/main` | `271feb8db788`, 3,974,756 B, 5 Dec (`f4859af`) | Card: 990,736 params, MLP 768-512-256 plus an internal command-shaping guard; `deploy.yaml` `c10f3a3879b6`. Exists only in `dark/.git`, in no working tree. |
| `dark/Single_Network/submission/` | `43eb9758ef52` | Same as the local package |
| `ops_kit/runs/org_shadow/{,gear_composite/,combined_v2/}submission` | symlinks | Point into `dark/` |
| `dark/gear_composite/`, `dark/combined_v2/`, `stable_mk7/` | `1158f90c5c40`; `3fc4d32ee195` (×2) | Earlier 1–3 Dec composites |
| `hybrid_gait/`, `part_train/`, `dark-horse/` | `c6f12bae609a` (×2); `035bbdc17ab0` | 20–22 Nov |

ROOT has 55 `submission/` folders. 11 hold all five files, 6 hold four, and the rest are partial. **`submit/` is not a package:**
it is the 30 Oct pre-competition "Parts A–C" individual task (Unitree Go1, SB3 PPO, `report.pdf`, `Handwritten.pdf`).

Local `main` is **1 ahead, 4 behind** `origin/main`. The unpushed `2c0aeb7` (6 Dec 08:27, P50 actuator law) rewrote
`submission/deploy.yaml` (89 lines) and `MODEL_CARD.md` for the 4 Dec weights. Origin's 5 Dec upload replaced the weights, the
card and `agent.yaml`. Merging naively would pair a 6 Dec `deploy.yaml` with 5 Dec weights. That breaks "all from the same
run"; reconcile through D08.

The model-card latency is a lump figure: "~3–5 ms on Raspberry Pi 4" (local) and "~3.5–5.8 ms" (origin). At most it is
policy compute (**REAL** if it was measured on the Pi). The card names no tool or tick log and gives no Pi I/O, **MODEL** or
**RIG** part, so the split is not available. names.txt (D07) records that measured Pi computes contradict it; see D07. The
x86 figures (0.13 / 0.165 ms) are not robot numbers.

## 9. Organiser timeline (`DHAV-Hy_project_knowledge.md` §13)

Section 13, "Organiser rules and the Aerofreak timeline" (line 822, sub-sections 13.1–13.6), compiles the same sources and
agrees with §6, with three differences. It cites the 16 Nov "Yes, Yes" ruling, which the capture lacks. It lists wheel kd ≤ 1.5
with no captured source. It dates curve-only eval to 23 Nov 14:05; the capture holds that "yes" but not what it replied to.
The 30 Nov Discord summary calls kp 40 / kd 1 "unverified", but the capture shows it on 18 Nov 10:42. §13.6 lists items still
open: deadline, Pi RAM, size-cap number, stopping distance, self-collision margin, and the observation document. None is in any
file read here, apart from the second-hand "6 Dec EOD".

## 10. `conv` entries

| Entry | In ROOT? | Finding |
|---|---|---|
| `xTerra.pdf` (standing start; no `vx_max`) | Yes | Confirmed: p. 5 "begin the 100m dash from a standing pose", and no numeric speed anywhere (conv log p. 82–84, 4 Nov). The team filled history with the standing state. |
| `starter.zip` | **No** | `dark` zipped without `.venv` for Drive/Colab and the private Kaggle dataset `parth04pt/xfarm-starter` (p. 30–32, 82–84). Unpacked copies are in `xfarm/runs/*/xfarm/starter/dark/` (§5). |
| 16 Nov gating / MoE | — | p. 200, 239. Only the 18 Nov wording is in the capture (§6). |
| Stairs dropped | — | Organiser said so on 4 Nov 22:19; the team adopted it on 20 Nov (p. 200–201, 239–240) |
| 18 Nov URDF limit correction | — | An admission; no URDF file changed (§6). Conv p. 200 says "corrected" and p. 241 notes the old 6.8 / 73 rad/s. |
| One fall or self-collision fails; output not clipped | — | 10 Nov and 18 Nov (p. 218, 239) |
| Ship target = `dark` layout + organiser PDF | — | p. 214, 225 name the `submission/` layout but wrongly say non-TorchScript. No line says the PDF ships; it has been in the repo root since 1 Nov. |
| Organiser timeline = knowledge §13 | — | Not a chat topic, only a names.txt pointer. §13 exists (§9). |

## 11. Consequences

- Read the rules as the PDF plus §6. The binding changes are: TorchScript only; one fall or self-collision fails; output not
  clipped; eval locks the actuator block, effort limit, wheel clip and `policy_dt`; Pi 4B at 20 ms; no stairs; wheel 33–35 rad/s.
- `vx_max` is whatever `deploy.yaml` says; the organiser never gave a number. It must equal the trained speed.
- Before calling anything "shipped", reconcile `dark` with `origin/main` and keep `deploy.yaml` from the same run as `final.pt`.
- Do not treat `organizer_kit/` as pristine organiser code. Use `dark` git `136dd1e`/`b4336ec`, or the `xfarm` starter copies.
- Add the missing `NOTICE` to `dark` before any redistribution. Do not publish the URDF or meshes: the end-term guidelines
  forbid it.
- The report must list every paper, codebase, model and dataset with its licence (guidelines §1.3), in research-paper style.
- No deadline is in any organiser file. "6 Dec EOD" is a team member's relay.

## 12. Corrections to D13 membership

| Entry | Problem | Moved to |
|---|---|---|
| `xTerra.pdf` | Not a distinct document: the team's highlighted copy of `xTerra Robotics.pdf`. Keep it, labelled as a duplicate. | stays D13 |
| `_whatsapp_xterra_extract/organizer_kit/` | Team fork zip (10 Nov, `fe9cca4`, 85 of 129 files), not the organiser's starter. Keep the README contract, licenses and PDF here. | `xterra_loco/` robot files D02; `submission/*.yaml` D08; `aux_ppo/` D19 |
| `starter.zip` (conv) | Not in ROOT | D09 (xfarm Kaggle/Drive pipeline) |
| `_whatsapp_xterra_extract/docs/00003665-` and `00004052-xTerra Endterm Submission Guidelines.pdf` | Organiser rules document, filed only under D11's folder | add to D13 |
| `dark-horse/xTerra Robotics.pdf`, `go1_velocity_rl/xTerra.pdf`, the kit PDF, 2× `xfarm/runs/*/starter/dark/xTerra Robotics.pdf` | Unlisted copies | add to D13 as duplicates |
| `dark/submission/`, `dark/.github/workflows/` | The packaging target and the fork sync/checkpoint chain; currently only covered by `**/deploy.yaml` (D08) and `*/submission/*.pt` (D19) | add to D13 as a reference; files stay D08/D19 |
| `**/xterra_loco/mjlab/assets/dhav1w/LICENSE`, `RMA/NOTICE`, `sim2real-policy/NOTICE`, `thou_shall_move_laterally/NOTICE` | License files outside the listed `licenses/` folders | add to D13 |
| `submit/` | Not a submission package (30 Oct Go1 Parts A–C task) | stays where listed (D08 `config/`, D11 PDFs, D14 `videos/`) |

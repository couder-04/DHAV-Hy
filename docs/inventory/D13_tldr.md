# D13 TLDR — organiser rules, licenses, submission package

Source: `D13_organizer_submission_writeup.md`. The local `dark` checkout is not what was shipped. `origin/main` has a newer
`final.pt` (5 Dec, `271feb8db788`). Local `main` has an unpushed 6 Dec `deploy.yaml` rewrite beside the 4 Dec weights
(`43eb9758ef52`).

## Organiser documents

Two documents in eight files. `xTerra.pdf` is a highlighted copy.

| File(s) | Hash | Bytes | What |
|---|---|---|---|
| `xTerra Robotics.pdf` ×6 (`dark`, `dark-horse`, `himloco-train`, kit, 2× `xfarm/runs/*/starter/dark`) | `4d7d64c94be8` | 2,416,526 | Brief. 7 pp. Figma `PS-InterIIT-Tech-15`, 29 Oct 14:09 UTC. In the repo since 1 Nov (`136dd1e`). |
| `xTerra.pdf`, `go1_velocity_rl/xTerra.pdf` | `6d4ea70a4395` | 2,802,902 | Same text, plus 103 macOS Preview highlights (pp. 2–7: 1/26/31/22/8/15) |
| `_whatsapp…/docs/00003665-`, `00004052-xTerra Endterm Submission Guidelines.pdf` | `c0ae3b47c926` | 3,933,155 | 6 pp. Figma, 28 Nov. Posted on WhatsApp 29 Nov and 6 Dec. Filed only in D11. |
| `dark/organizer_material/README.md` | — | 2,243 | Untracked team index of root starter files |

## Brief as written

| Topic | Rule |
|---|---|
| Task | Blind RL; flat plus uneven up to ~10 cm; joint states + IMU only |
| Judged on | Top forward speed (main), CoT, lateral/yaw tracking, no falls, no self-collision, yaw at speed, ≥ 10 kg payload, sim-to-real measures |
| Interface | 50 Hz, 16 joint targets (legs position, wheels velocity), history allowed, RC transmitter, one policy, no fall recovery |
| Robustness | Unknown friction; COM ±7 cm x/y and +14 cm z; push 250 N for 0.1 s |
| Safety | 70° pitch/roll trip; policy fall = no re-run |
| Eval | Football field; 100 m dash from standing; hidden sim; scoreboard every 4 days; two attempts, best counts |
| Score | Sim 25 %, real 60 %, novelty 5 %, report 10 % ("three components", four rows) |
| Deliverable | Private fork; `final.pt` + architecture in runner files; everything for end-to-end reproduction; sim safety gate on `final.pt` |

```
CoT = E/(m·g·d) = P/(m·g·v)        (image only in the PDF)
```

| Not in the PDF | Later answer |
|---|---|
| Numeric `vx_max` | None. 4 Nov: put the trained max speed in `deploy.yaml`. The 4 Nov organiser example has no `vx_max`; `lin_vel_x` is `[-1.0, 0.5]`. |
| `.pt` format | TorchScript (4 Nov) |
| Pi model / RAM / size cap | Pi 4B, 20 ms (18 Nov); RAM never given; ~1M params OK; no cap number |
| Stairs | Not named; 4 Nov: sprint plus quick uneven |
| CoT method | Battery power on hardware (22 Nov review) |
| Deadline | Guidelines say `[DD/MM/2026, EOD]`; "6 Dec EOD" is a team relay (3 Dec) |
| Curves, stopping distance, self-collision margin, observation doc | Leg curve 21 Nov; the rest never given |

## End-term guidelines (28 Nov) — additions

| Item | Rule |
|---|---|
| `final.pt` | "at its root". The README says `submission/`. `dark` has no root `final.pt`. |
| Reproducibility | Scripts, reward, curriculum, DR, configs, seeds, training logs; xTerra may re-run |
| Report | List every paper, codebase, model and dataset **with licence** |
| Proposed layout | `final.pt`, `runners/`, `train/`, `configs/`, `logs/`, `report/<team_code>_technical_report.pdf`, `presentation/<team_code>_novelty_presentation.pdf`, `README.md` |
| Data handling | URDF and codebase competition-only, not to be redistributed |
| Banned | Perception at deployment, mid-run switching, fixed-friction assumption, detecting the hidden eval, changing model/gains/interface away from the real robot, an unreproducible `final.pt` |

## Rulings after the PDF

Capture = `_aerofreak_extract/` (5 Dec). Times are IST.

| Date | Ruling |
|---|---|
| 1 Nov | Fork, `Mehul0x` access; leaderboard ≠ final score; `.pt` + `deploy.yaml` converted, `agent.yaml` sanity; ~1M-param actor |
| 2 Nov | git `8d386e6`, `b206469`: robot model update, URDF wheel visual offset |
| 4 Nov 22:19 | Stairs out ("sprint… some uneven… very quick"); team adopted it 20 Nov |
| 4 Nov 22:35 | TorchScript required, `export_final.py` (`b4336ec`); push the full codebase |
| 4 Nov 23:28 | `deploy.yaml` max speed = trained speed |
| 6 / 9 Nov | Ablations incl. failures; hide personal info |
| 10 Nov | One fall or one self-collision = fail (`0184237`); kp derate at limits; eval uses `dhav1w` constants |
| 11 Nov | ZIP `<teamcode>_<companyname>.zip` (Amar Krish) |
| 16 Nov | "Yes, Yes, Rpi 4": hand-switched or gated nets OK. **Not in the capture**; Discord summary and conv only. |
| 18 Nov 10:05 | Anything inside the TorchScript is allowed |
| 18 Nov 10:21 | Output **not clipped**; hardware derates |
| 18 Nov 10:42 | Locked: actuator blocks, effort limit, wheel clip, `policy_dt`; kp 40 / kd 1 |
| 18 Nov 11:06 | "URDF is wrong". No file changed: URDF 6.8 / 73 rad/s vs constants 19.0315 / 45 rad/s, the same 1 Nov–5 Dec. |
| 18 Nov 19:42 | 0.02 s per step, Pi 4B, history up to 50 tried |
| 21 Nov | P50 leg curve (D01); evals every 2 days; no privileged info; `num_one_step_obs` 60 |
| 22–23 Nov | Review meet: gate, then speed + CoT; no stairs; no FPV. 23 Nov 14:05 "yes" (target not captured). |
| 29 Nov | 100+ scenarios; curve used in eval; braking = flipped curve; daily evals |
| 30 Nov | Paper-style report, logs as TensorBoard/PDF, `mean_action_std` < 0.3, peak torque not holdable; 10 kg payload and 0.30 m base floor (`c3ec62e`, `3e0ce80`) |
| 2 Dec | No wheel model; braking curve withheld; "most architectures below" cap; 3 Cs; PPT includes novelty; measure Pi runtime |
| 3 Dec | Wheel 33–35 rad/s actual |
| 4 Dec | `eca3539`: re-eval at wheel `condim 6`, 35 rad/s |
| undated | Wheel kd ≤ 1.5 (knowledge §13.1); no captured source |

Knowledge §13 (line 822) agrees, except: 16 Nov is uncaptured, wheel kd is unsourced, and the 23 Nov reply target is unknown.
The Discord summary calls kp 40 / kd 1 "unverified", but the capture has it (18 Nov 10:42).

## Repos and `organizer_kit`

| Item | Fact |
|---|---|
| Upstream | `xterra-robotics/xterra_high_speed_challenge`; team fork `IIT-5709-IIITTM15/xterra_high_speed_challenge`; `energy-dust/dark` is the team mirror |
| Organiser commits | 25 (24 `Mehul0x` + 1 `Mehul Anand`), 15 of them leaderboard updates |
| README contract | §§1–10 byte-identical from 4 Nov to 4 Dec; leaderboard went from 22 teams / 18 evaluated to 23 / 22 |
| `organizer_kit` | Team fork zip posted on WhatsApp 10 Nov, "(filtered)". All 85 files = `fe9cca4` (129 files). Missing: 4 `.pt`, `export_final.py`, train scripts, `MODEL_CARD.md`, 8 `_*.py`, workflows, `distill/`, `sprint_router/`, most of `aux_ppo/`. Includes team `aux_ppo/`, `go2_parity_rewards.py` and the 8 Nov yamls (`vx_max` 7.0, history 10). |
| Kit vs others | 9 of 85 files differ from `dark-horse`, 6 from `dark`. "Identical to dark-horse" (D02) holds for robot files only. |
| Original starter | `xfarm/runs/{baseline,him-ppo}/20261103-*/xfarm/starter/dark/` (identical): 86/98 match `136dd1e`, pre-2 Nov robot; 7 modified, 5 added files |
| `starter.zip` | Not in ROOT (Drive and Kaggle `parth04pt/xfarm-starter`) |

## Licenses

| File | Hash | Bytes | Note |
|---|---|---|---|
| `licenses/README.md` | `da96aee9cd63` | 1,412 | Same in `dark`, `dark-horse`, `himloco-train`, kit |
| `mjlab-Apache-2.0.txt` | `7d507fec7bdf` | 729 | Notice pointing to the top-level `LICENSE` |
| `MuJoCo-and-Warp-Apache-2.0.txt` | `8b9293f1c293` | 612 | Notice |
| `rsl_rl-BSD-3-Clause.txt` | `d583ff381232` | 1,686 | Full text |
| Top-level `LICENSE` | `963528e8f30a` | 11,350 | Apache-2.0 in all four trees |
| `dhav1w/LICENSE` | `f08526fbf3d6` | 3,162 | DHAV-Hy Robot Description License |
| `NOTICE` | `f433ac718854` | 719 | Only in `RMA`, `sim2real-policy`, `thou_shall_move_laterally` |

| DHAV license | Terms |
|---|---|
| Covers | MJCF, STL, URDF, constants; © 2025–2035 xTerra Robotics; not Apache |
| Grant | (a) Inter IIT 15.0, (b) non-commercial research/education; redistribute only in a derived repo with `LICENSE` + `NOTICE` unmodified |
| Reserved | Commercial use, hardware, standalone redistribution, names/logos; no patents |
| Other | Credit "DHAV-Hy" / xTerra; as-is; ends on breach |

| Gap | Detail |
|---|---|
| `NOTICE` missing | `dark`, `dark-horse`, `himloco-train`, kit (required by the license and cited by `licenses/README.md`) |
| `LICENSE` missing | 68 of 90 `dhav1w/` dirs: 11 with meshes/MJCF (`saipipeline1`, 4× `train-speedv{7,7b,8,9}`, 6× `vendor_dark_main`), 57 constants-only |
| Conflict | Guidelines forbid redistribution; that is stricter than grant (b) and Apache. Use the stricter reading. |

## Submission package

```
submission/  final.pt (TorchScript)  final_weights.pt  deploy.yaml  agent.yaml  MODEL_CARD.md
```

The organiser's 4 Nov example has 4 files (no `final_weights.pt`). Conv p. 214 and 225 said "not TorchScript"; that is wrong,
and the shipped file is TorchScript.

| Package | `final.pt` | Note |
|---|---|---|
| `dark/submission/` (local) | `43eb9758ef52`, 3,970,560 B, 4 Dec | 5 files, TorchScript. Card matches `deploy.yaml` `fabbe21fe147` and `agent.yaml` `194e04cb5a95`. Schema 2, obs 60, history 10, `policy_dt` 0.02, `vx_max` 8.0. |
| `origin/main` | `271feb8db788`, 3,974,756 B, 5 Dec | 990,736 params plus command guard; `deploy.yaml` `c10f3a3879b6`. Only in `dark/.git`. |
| `dark/Single_Network/submission/` | `43eb9758ef52` | Same as local |
| `ops_kit/runs/org_shadow/*/submission` | symlinks | → `dark/` |
| `dark/gear_composite`, `dark/combined_v2`, `stable_mk7` | `1158f90c5c40`, `3fc4d32ee195` ×2 | 1–3 Dec |
| `hybrid_gait`, `part_train`, `dark-horse` | `c6f12bae609a` ×2, `035bbdc17ab0` | 20–22 Nov |

| Fact | Value |
|---|---|
| `submission/` folders in ROOT | 55: 11 full, 6 with four files |
| `submit/` | Not a package: 30 Oct Go1 Parts A–C task |
| Local vs origin | 1 ahead (`2c0aeb7`, 6 Dec: `deploy.yaml` 89 lines, card 2) and 4 behind (5 Dec weights, card, `agent.yaml`). Reconcile before merging (D08). |
| Card latency | "~3–5 ms" / "~3.5–5.8 ms on Pi 4". At most policy compute (REAL if Pi-measured); no source; Pi I/O, MODEL and RIG not given; split not available. D07 says measured computes contradict it. x86 0.13 / 0.165 ms are not robot numbers. |

## D13 membership corrections

| Entry | Problem | Moved to |
|---|---|---|
| `xTerra.pdf` | Highlighted duplicate | stays, labelled |
| `organizer_kit/` | Team fork zip, not the organiser's starter | robot files D02, yamls D08, `aux_ppo/` D19 |
| `starter.zip` | Not in ROOT | D09 |
| End-term guidelines PDFs ×2 | Organiser rules, filed in D11 | add to D13 |
| Other PDF copies (5) | Unlisted duplicates | add to D13 |
| `dark/submission/`, `dark/.github/workflows/` | Packaging target and sync chain | add as reference (files stay D08/D19) |
| `dhav1w/LICENSE`, 3× `NOTICE` | License files | add to D13 |
| `submit/` | Not a package | stays D08/D11/D14 |

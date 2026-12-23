# D17 TLDR — communication captures

Source: `D17_comm_captures_writeup.md`. For organiser rules, cite the raw Aerofreak capture, not `KEY_FACTS.md`:
KEY_FACTS has one wrong line and drops several rules. `xTerra_full_conversation_log.pdf` still holds 2
unredacted Kaggle API-token strings, so it must not leave the team.

## Captures

| File | Source | Span (IST) | Count | Size | Hash |
|---|---|---|---|---|---|
| `aerofreak_all_2026-12-05.pdf` | Discord, Aerofreak's posts only (HeadlessChrome 156 print, 09:07 IST) | 31 Oct 12:23 – 3 Dec 14:33 | 107 msgs (98 `#xterra_mp1` + 9 `IIT_5709`), 2 images, 9 pp. | 451,554 B | `e01b5a13cf39` |
| `_aerofreak_extract/` | built from that PDF, no script in workspace | same | 107 records, 5 files, 1,510 lines | 73,977 B | — |
| `xTerra_Discord_Summary.pdf` | Discord, all channels, condensed | to 30 Nov 23:15 | 6 pp. | 70,109 B | `0e383f3f9721` |
| `xterra_discord_compiled_2026-11-30.md` | DISCORD analyzer agent | to 30 Nov 23:15 | **absent**; text in knowledge file App. M, lines 4543–4620 | — | — |
| `_whatsapp_xterra_extract/` | WhatsApp group "MP - xTerra (Robotics)" | 31 Oct – 6 Dec | 4,186 files | 600 MB | — |
| `xTerra_full_conversation_log.pdf` | Parth ↔ xTerra bot (AI assistant), not a team chat | 3 Nov – 6 Dec | 826 msgs (339 / 487), 253 pp. | 2,908,502 B | `dc13d96926ab` |
| `DHAV-Hy_project_knowledge.md` | built by the bot, 5 Dec 17:22–17:37 | compiled 5 Dec | 10,440 lines, 15 sections, App. A–W | 661,527 B | `13fbdd3a7d16` |

Aerofreak is the PS owner from xTerra ("I am from xTerra handling this ps"), not the organising committee.
Event organisers: Amar Krish, Garv, lly (`#announcement`, 22 Nov review-meet PDF). `Mehul0x` gets fork access;
Jarvis is Parth. Server "PS server IIT Tech Meet 15.0", category Mid_Prep, `#xterra_mp1`, thread `IIT_5709`.

## Aerofreak extract

`raw_full_text.txt` equals the PDF text (21,255 chars normalised). Images were not extracted (`images/` missing).

| File | Lines | Bytes | Hash |
|---|---|---|---|
| `README.md` | 13 | 601 | `13c01a00223e` |
| `KEY_FACTS.md` | 42 | 2,515 | `d71f3a796259` |
| `AEROFREAK_FILTERED.md` (84 kept; 7 training truncated; 16 noise as a count) | 522 | 21,367 | `9d8d63bbcc1d` |
| `messages_by_category.json` (`{ts, channel, body}`) | 552 | 27,824 | `d482f44358f0` |
| `raw_full_text.txt` | 381 | 21,670 | `0d4679c71ebf` |

| Bucket | Msgs | mp1 / thread | Bucket | Msgs | mp1 / thread |
|---|---|---|---|---|---|
| `hardware_plant` | 22 | 20 / 2 | `repo_access_ops` | 17 | 17 / 0 |
| `eval_leaderboard` | 29 | 28 / 1 | `docs_report_submission` | 3 | 3 / 0 |
| `deploy_contract` | 7 | 5 / 2 | `excluded_training` | 7 | 7 / 0 |
| `pi_runtime` | 6 | 3 / 3 | `excluded_noise` | 16 | 15 / 1 |

84 kept, 23 dropped, 107 total. Busiest days: 2 Dec 18, 10 Nov 16, 18 Nov 10. Rules hidden in the dropped
buckets. `excluded_training`: cite sources (1 Nov); ablations incl. failed runs (6 Nov); logs = TensorBoard or PDF (30 Nov);
`mean_action_std` < 0.3 (30 Nov; "high emphasis" 1 Dec). `excluded_noise`: 23 Nov 14:05 "yes" (summary: eval
uses only the posted curve); LaTeX not necessary (30 Nov); "Don't generate with opus" (2 Dec).

| Image | Content |
|---|---|
| p. 5, 21 Nov 17:32 | o40 actuator, G = 10, 12 units, P50 fit: plateau 38.7 N·m, corner 9.9 rad/s, zero 24.3 rad/s. 27.5 V physics model (ignore). Dotted mirror "(assumed)" sits in the reverse-driving quadrant, not braking. D01. |
| p. 8, 2 Dec 14:20 | Runtime table, 25 rows: H 30/20/15/10/6 × MLP/GRU/LSTM/transformer/TCN. Largest models 0.93–6.55 M params (3.5–25.0 MB). p99 11.8–15.0 ms, p99.9 15.0–22.6, slowest 15.5–25.8, lost periods 0–5. |

The 2 Dec times are organiser lump figures: what the timer covers and the board load are not stated, so the
REAL / MODEL / RIG split is not available. No team rig was involved and nothing was applied to a simulated
robot. Not transcribed in KEY_FACTS or the knowledge file. D07.

## KEY_FACTS by date (detail in D01 / D13)

| Date | Fact | Div |
|---|---|---|
| 1 Nov; 10 Nov | Fork; give `Mehul0x` ("read") | D13 |
| 1 Nov | Leaderboard = stability aid, not scoring; no sandbox; `.pt` + `deploy.yaml` converted; `agent.yaml` sanity; keep `runner.py` matched | D05, D08 |
| 4 Nov | TorchScript; update the full fork; `deploy.yaml` max speed = trained speed | D08 |
| 10 Nov | One fall or self-collision = fail; don't overfit his evals; real robot derates kp at a joint limit | D01, D05 |
| 18 Nov | Output not clipped; derating not simulated. Fixed in final eval: actuator blocks, effort limit, wheel-vel clip, `policy_dt`. kp 40 / kd 1 "we have been using". "URDF is wrong". RPi 4B, 0.02 s step, history up to 50. | D01, D02, D07 |
| 21 Nov | `τ(ω) = min(38.71, 53.34 − 0.9759·ω − 0.04997·ω²)`, 0–24.3 rad/s; knee ×2 τ, ÷2 ω; no-load; no braking data. No privileged `deploy.yaml` fields; `num_one_step_obs` 60. | D01, D08 |
| 29 Nov | Curve used in eval; braking = flipped motoring curve | D01 |
| 30 Nov | Research-paper report; actuators cannot hold peak torque; team 5709 cannot stand on 25° | D01, D05, D11 |
| 2 Dec | Wheel model "Not available"; braking curve withheld, use theory; 3 Cs; PPT includes novelty; measure runtime on an RPi | D01, D07, D13 |
| 3 Dec | Max wheel speed (actual) 33–35 rad/s, ~500 iterations | D01 |

| KEY_FACTS problem | Raw capture |
|---|---|
| **Wrong:** "feedback on private channel" | 3 Dec 11:17: "inclined to push it directly to GitHub" |
| Braking positions merged | 29 Nov flip; 2 Dec own curve withheld |
| Missing eval scope | 4 Nov 22:19: sprint plus quick uneven terrain |
| Missing size guidance | 1 Nov: ~1 M actor params OK; 2 Dec runtime table |
| Missing cadence | first eval 4 Nov; every 2 days from 21 Nov; daily, 100+ scenarios from 29 Nov |
| Missing default constants | 10 Nov 13:02: final eval uses `dhav1w` constants; other characterisation not disqualifying; sim low weight |
| Missing rules | `mean_action_std` < 0.3; citations; ablations; logs; LaTeX optional; hide personal info (9 Nov) |

## Discord summary versus the capture

| Topic | Summary | Capture | In force |
|---|---|---|---|
| Curve post | 23 Nov | 21 Nov 17:32:49 | 21 Nov |
| kp 40 / kd 1 | "unverified" | 18 Nov 10:42, "we have been using" | Organiser baseline, not required |
| 16 Nov gating "Yes, Yes, Rpi 4" | present (18:35, 20:15) | **absent**, despite "full history" | Summary + conv log pp. 199, 239 |

Only in the summary (D13): team size 6; `<teamcode>_<companyname>.zip`; wheel kd ≤ 1.5; joint speed 19.03 / 9.52 / 45 rad/s; review-meet gate.

## WhatsApp extract

`_chat.txt`: 1,751 lines, 1,083 messages from 9 people + 2 system lines, 33 days, 31 Oct 12:27 PM – 6 Dec
7:13 AM. 134 attachments: 78 jpg, 17 zip, 16 mp4, 12 pdf, 8 md, 3 webp. Source zip absent. `MANIFEST.json`
(25,011 B, `5b98f7f2dff7`): 129 included (all present), 50 excluded: 28 `training_envs` scripts, 6 FINAL_V3
weights, 5 review weights, 4 organiser weights, 3 stickers, `TRAINING_PLAYBOOK.md`, `V4_B1_FIX_EXACT_FAST.zip`,
`v37.zip`, `visuals.zip`.

| Subfolder | Files | du | Owner |
|---|---|---|---|
| `docs/` (12 PDF, 8 MD, `_chat.txt`, 2 aerofreak copies) | 23 | 17M | D11 |
| `eval_analysis/` (54 + 26 + 4) | 84 | 2.6M | D05 |
| `eval_runs_pulsar/` (11 + 8) | 19 | 41M | D05 |
| `final_v3_nontrain/` (99 + 157) | 256 | 20M | D04 |
| `hil_bench_results/` (RARL A/B 2,574 / 268M; MODEL_A 965 / 80M; MODEL_B 43 / 6.7M) | 3,582 | 355M | D06 |
| `media/` (78 jpg 12M, 16 mp4 142M) | 94 | 153M | D14 |
| `organizer_kit/xterra_high_speed_challenge` | 85 | 8.9M | D13 (assets D02) |
| `pi_bench/` (4 dirs, 37 files + 4 zips) | 41 | 1.8M | D07 |

Gaps: 4 `pi_bench` zips (552,030 B) and 2 aerofreak copies are not in MANIFEST. Dropped `diag/out` dumps are not
listed. RARL folder "~202MB" in MANIFEST, 268M on disk. Excluded paths say `-main/`.

## Conversation log

| Date | Pages | Parth / bot | Thread |
|---|---|---|---|
| 3 Nov | 1–74 | 125 / 170 | Kaggle + Colab + PARAM pool; `environments`, `xfarm`, `benchmarks`; GitHub token fails (404), code shipped as wheels; doubt-session items p. 48 |
| 4 Nov | 75–190 | 156 / 215 | Suite v1.2.0 (p. 75) to v1.2.2 (p. 164); `dark` fixes p. 84; prompts; leaderboard site; NaN guard; `xfarm ship` |
| 5 Nov | 191–195 | 5 / 8 | Fresh-setup, train and test prompts |
| 14 Nov | 196 | 1 / 2 | Doc links |
| 20 Nov | 196–226 | 23 / 47 | Discord notes into the 15 Nov review (p. 199); reward audit; max speed; Isaac Sim |
| 21 Nov | 227–233 | 7 / 7 | `speed-fixes`; waiting on Rudra |
| 22 Nov | 234–248 | 16 / 24 | Stage 1 results; max-speed proof; Discord digest p. 239; C_field_s0; Round-C |
| 30 Nov | 248–249 | 0 / 1 | Discord analyzer hand-off |
| 2 Dec | 250–251 | 2 / 2 | Résumé name |
| 5 Dec | 251–253 | 3 / 10 | Knowledge file |
| 6 Dec | 253 | 1 / 1 | This export |

| Conv entry / topic | In ROOT? | Evidence |
|---|---|---|
| Team DMs (password, task id, Drive link, dataset slug) | no file | pp. 44, 102, 117–118; values not copied |
| Agent prompts | no chat copy | pp. 115, 132–137, 179 (sync v1.2.2), 183–189 (ship), 191–195. Successors: `xfarm-cli/docs/AGENT_PROMPTS.md` (146 lines), `xfarm/INSTR.md` |
| Discord notes into the 15 Nov review | — | p. 199: gating allowed; no stairs; URDF limits (legs ~19, wheels 45 rad/s); 20 ms on Pi 4B. 15 Nov review not found. |
| Knowledge file "chat plus Mac plus Discord" | yes | Wrong: §14.1 and p. 252 say the chat was not readable |

## Secrets (names only)

| File | Carries |
|---|---|
| Conversation log | 93 `[redacted]`, but 2 Kaggle token strings (pp. 81, 175); Doc links (pp. 18, 201); Discord URLs (pp. 199, 239); IP addresses |
| Discord summary | 1 Meet link (p. 3) |
| `_chat.txt` | real names; 5 Docs and 2 Meet links |
| Aerofreak files | none |
| Knowledge file | sanitised; 8 prose-only hits |

## D17 membership corrections

| Entry | Problem | Moved to |
|---|---|---|
| `xTerra_full_conversation_log.pdf` | Exists; listed only as `# conv` | D17 workspace entry |
| `xterra_discord_compiled_2026-11-30.md` | Absent; also in D12 conv block | D17 conv-only; drop D12 copy |
| `DHAV-Hy_project_knowledge.md` | D12 entry already; annotation wrong | D12 primary |
| `_whatsapp_xterra_extract/docs/_chat.txt` | The WhatsApp capture itself | add to D17 |
| `docs/aerofreak_*` (2) | Byte-identical duplicates | D17 duplicates |
| `_whatsapp_xterra_extract/` subfolders | Owned elsewhere | D02/D13, D04, D05, D06, D07, D11, D14 |

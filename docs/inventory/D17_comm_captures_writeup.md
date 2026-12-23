# D17 — Communication captures & extract bundles

Captures from three channels. Discord: the organiser's posts on the Inter IIT PS server. WhatsApp: the team
group. A chat log: Parth and his AI assistant, the "xTerra bot". Plus two extract bundles built from them. The
current organiser authority is `aerofreak_all_2026-12-05.pdf` (5 Dec), read through `_aerofreak_extract/`.
Two caveats matter most. `KEY_FACTS.md` is lossy and has at least one wrong line (§3). The conversation-log
PDF still contains two unredacted Kaggle API-token strings, so it must not leave the team (§8).

Hashes are SHA-256 prefixes. Sizes are bytes, or `du -sh`. `__pycache__` is ignored.

## 1. What is here

| File | Platform / source | Span (IST) | Count | Pages / lines | Bytes | Hash |
|---|---|---|---|---|---|---|
| `aerofreak_all_2026-12-05.pdf` | Discord, Aerofreak's posts only | 31 Oct 12:23 – 3 Dec 14:33 | 107 msgs, 2 images | 9 pp. | 451,554 | `e01b5a13cf39` |
| `_aerofreak_extract/` (5 files) | built from that PDF | same | 107 records | 1,510 lines | 73,977 | §2 |
| `xTerra_Discord_Summary.pdf` | Discord, all channels, condensed | to 30 Nov 23:15 | — | 6 pp. | 70,109 | `0e383f3f9721` |
| `xterra_discord_compiled_2026-11-30.md` | Discord compile by the bot's "DISCORD analyzer" agent | to 30 Nov 23:15 | — | **absent** | — | §4 |
| `_whatsapp_xterra_extract/` | WhatsApp group "MP - xTerra (Robotics)" | 31 Oct – 6 Dec | 4,186 files | — | 600 MB | §5 |
| `xTerra_full_conversation_log.pdf` | Parth ↔ xTerra bot (AI assistant) | 3 Nov – 6 Dec | 826 msgs | 253 pp. | 2,908,502 | `dc13d96926ab` |
| `DHAV-Hy_project_knowledge.md` | built by the bot | compiled 5 Dec | — | 10,440 lines | 661,527 | `13fbdd3a7d16` |

**Aerofreak** is the PS owner from xTerra, the company ("I am from xTerra handling this ps", 31 Oct 12:23), not
the Inter IIT organising committee. The event organisers on the server are Amar Krish, Garv and lly (conv log
p. 199); they posted `#announcement` and the 22 Nov review-meet PDF. `Mehul0x` is the GitHub account given
access to team forks. Server "PS server IIT Tech Meet 15.0", category Mid_Prep, channel `#xterra_mp1`; the
team's private thread is `IIT_5709`; Parth's Discord account is "Jarvis".

## 2. The Aerofreak capture and `_aerofreak_extract/`

The PDF is a HeadlessChrome 156 / Skia print of `aerofreak_all_2026-12-05.html`, metadata 5 Dec 03:37:52 UTC
(09:07 IST); its header says "captured ~09:30 IST". Header claims: `#xterra_mp1` full history, 98 messages and
2 images; thread `IIT_5709` full history, 9 messages; `#announcement` 7 messages and `#general` back to 3 Oct,
none by Aerofreak; archived threads not listable in the UI. The PDF carries 107 timestamps (9, 18, 17, 15, 7,
16, 8, 8, 9 per page) and two embedded PNGs.

| Image | Page | Size | Post | Content |
|---|---|---|---|---|
| `images/20261121_1732_xterra_mp1_1.png` | 5 | 1230×990 | 21 Nov 17:32 | "o40 actuator (G = 10)", P50 torque–speed fit from the joint-side torque sensor, all 12 units. Plateau 38.7 N·m, corner 9.9 rad/s, zero torque 24.3 rad/s. Also a physics model at 27.5 V (the post says to ignore it), and a dotted "P50 mirrored to negative speed (assumed)" line. That line lies in the negative-speed, negative-torque quadrant, i.e. reverse driving, not braking. Law: D01. |
| `images/20261202_1420_xterra_mp1_2.png` | 8 | 1278×1297 | 2 Dec 14:20 | Runtime table: columns H, arch, largest model, params, weights MB, p99 ms, p99.9 ms, slowest ms, lost periods, plus one column cut off at the edge. 25 rows: H 30/20/15/10/6 × MLP, GRU, LSTM, transformer, TCN. |

The 2 Dec table is the only per-architecture size guidance the organiser posted: "I believe most architectures
are below this … policies are 50Hz … If you are worried, just distill into smaller". Across 25 rows the largest
models are 0.93–6.55 M params (3.5–25.0 MB); p99 11.8–15.0 ms, p99.9 15.0–22.6 ms, slowest 15.5–25.8 ms, 0–5
lost periods. These are organiser-posted lump times. The post does not say what the timer covers (forward pass
alone, or with Pi I/O) or what else ran on the board, so the REAL / MODEL / RIG split is not available. No team
bench was involved, so none of our RIG overhead is in them, and nothing was applied to a simulated robot. D07.

**How the extract was built.** No build script exists in the workspace; the README and the files show the
steps. `raw_full_text.txt` is the PDF text (whitespace-normalised, identical to a `pypdf` extraction: 21,255
characters). It is split into 107 `{ts, channel, body}` records, no duplicates, matching the header. Each record
goes into exactly one of eight buckets in `messages_by_category.json`. `AEROFREAK_FILTERED.md` prints the 84
kept messages under six headings, the 7 training-only ones truncated to about 200 characters, and the 16 noise
ones as a count only. `KEY_FACTS.md` condenses the kept set. The two images were not extracted: the `images/`
folder the text points to does not exist. `_whatsapp_xterra_extract/docs/aerofreak_KEY_FACTS.md` and
`aerofreak_AEROFREAK_FILTERED.md` are byte-identical copies. Files (lines, bytes, hash): `README.md` 13, 601,
`13c01a00223e`; `KEY_FACTS.md` 42, 2,515, `d71f3a796259`; `AEROFREAK_FILTERED.md` 522, 21,367, `9d8d63bbcc1d`;
`messages_by_category.json` 552, 27,824, `d482f44358f0`; `raw_full_text.txt` 381, 21,670, `0d4679c71ebf`.

Category breakdown (`messages_by_category.json`, counted with Python):

| Bucket | Kept? | Msgs | `#xterra_mp1` / thread | First – last |
|---|---|---|---|---|
| `hardware_plant` | kept | 22 | 20 / 2 | 10 Nov – 3 Dec |
| `eval_leaderboard` | kept | 29 | 28 / 1 | 1 Nov – 3 Dec |
| `deploy_contract` | kept | 7 | 5 / 2 | 1 Nov – 2 Dec |
| `pi_runtime` | kept | 6 | 3 / 3 | 18 Nov – 2 Dec |
| `repo_access_ops` | kept | 17 | 17 / 0 | 1 Nov – 29 Nov |
| `docs_report_submission` | kept | 3 | 3 / 0 | 30 Nov – 2 Dec |
| `excluded_training` | dropped | 7 | 7 / 0 | 31 Oct – 1 Dec |
| `excluded_noise` | dropped | 16 | 15 / 1 | 5 Nov – 2 Dec |
| **Total** | 84 kept | **107** | 98 / 9 | 31 Oct – 3 Dec (busiest: 2 Dec 18, 10 Nov 16, 18 Nov 10) |

Filter audit: several dropped messages are rules, not chatter.

- `excluded_training` holds report rules: cite sources (1 Nov 01:03), ablations even of failed experiments
  (6 Nov 13:31), logs = TensorBoard file or a PDF of the curves (30 Nov 12:41). It also holds
  `mean_action_std` under 0.3 (30 Nov 12:42), re-posted 1 Dec as "high emphasis".
- `excluded_noise` holds the 23 Nov 14:05 "yes" (reply target not captured; the Discord summary reads it as
  confirming the eval uses only the posted curve), "LaTeX … Not necessarily" (30 Nov 15:05) and "Don't
  generate with opus at all" (2 Dec 16:28).

## 3. `KEY_FACTS.md` — organiser facts by date

`KEY_FACTS.md` is the authority D01 and D13 cite. Dates below are from the raw capture. Detail lives in the
division named in the last column.

| Date (IST) | Fact | Detail |
|---|---|---|
| 1 Nov 00:27; 10 Nov 10:59 | Fork the repo and give `Mehul0x` access ("read") | D13 |
| 1 Nov 00:42–00:54 | Public leaderboard is a stability aid, not final scoring. No sandbox. Sim-to-real gap mainly at high-speed boundaries. | D05, D13 |
| 1 Nov 00:54 | `.pt` + `deploy.yaml` are converted to another format; `agent.yaml` is a sanity check. Keep `runner.py` / architecture matched to the `.pt`. | D08 |
| 4 Nov 22:35, 23:28 | TorchScript submissions; update the full fork codebase. `deploy.yaml` max speed = the speed the policy was trained for. | D08 |
| 10 Nov 12:06 | One fall or one self-collision = fail | D01, D13 |
| 10 Nov 12:22 | Don't overfit his limited intermediate evals | D05 |
| 10 Nov 12:30; 18 Nov 10:21 | Real robot derates a joint (lower kp) at its limit. Policy output is not clipped. Derating is not simulated. | D01 |
| 18 Nov 10:42 | Final eval fixes actuator blocks, effort limit, wheel-velocity clip, `policy_dt`. kp 40 / kd 1 "we have been using". | D01 |
| 18 Nov 11:06 | "URDF is wrong / my bad" | D02 |
| 18 Nov 19:42, 21:57 | Raspberry Pi 4B. Step must finish within 0.02 s for true 50 Hz with other onboard work. RAM limited; history up to 50 tried. | D07 |
| 21 Nov 17:32–17:33 | Leg drive curve `τ(ω) = min(38.71, 53.34 − 0.9759·ω − 0.04997·ω²)`, 0 ≤ ω ≤ 24.3 rad/s. Hip/thigh as given; knee ×2 torque, ÷2 speed. No-load, no braking data. | D01 |
| 21 Nov 19:38 | No privileged fields in `deploy.yaml`; `num_one_step_obs` = 60 | D08 |
| 29 Nov 12:32 | That curve is used in the evaluation; braking = flip the motoring curve | D01 |
| 30 Nov 12:39; 2 Dec 16:26, 16:52 | Report in research-paper style; "Crisp, Concise, Clear"; final PPT includes novelty | D11, D13 |
| 30 Nov 15:08 | Actuators cannot hold peak torque for long | D01 |
| 30 Nov 16:22 (thread) | Team 5709 eval: cannot stand on the 25° ramp. Fix: train 25° standing and low-speed commands. Payload and self-contact notes in the same report. | D05 |
| 2 Dec 11:14, 11:18 | Wheel motor model "Not available". He will not share his braking curve; study theory. | D01 |
| 2 Dec 17:53–18:27 (thread) | Run the policy on an RPi, measure its runtime, consider missed control loops | D07 |
| 3 Dec 14:33 | Hardware change: max wheel speed (actual, not no-load) 33–35 rad/s; "500 iterations or so" to adapt | D01 |

Where `KEY_FACTS.md` departs from the raw capture:

| `KEY_FACTS.md` | Raw capture | Effect |
|---|---|---|
| "Failed-testcase feedback on private channel when available" | 3 Dec 11:17, answering a request for private-channel feedback: "I am inclined to push it directly to GitHub" | **Wrong.** Expect feedback on GitHub. |
| "braking side … flip motor / use theory" | Two dated positions: flip (29 Nov); his own curve withheld, derive one from theory (2 Dec) | Merged. D01 keeps both. |
| No eval scope | 4 Nov 22:19: "sprint … some uneven will be tested and that will be very quick" | Missing |
| No size guidance | 1 Nov 00:57: "comfortably scale to a million params for the actor". 2 Dec runtime table (§2). | Missing |
| No eval cadence | First eval 4 Nov. Every 2 days from 21 Nov. Daily, 100+ scenarios per team, from 29 Nov. | Missing |
| No default constants rule | 10 Nov 13:02: final eval uses the `dhav1w` constants by default; another characterisation is not disqualifying; sim has low weight | Missing |
| Training and report rules dropped | `mean_action_std` < 0.3; cite sources; ablations; logs; LaTeX optional; hide personal info (9 Nov 13:46) | Filtered out (§2) |

## 4. Discord summary PDF and the missing compile

`xTerra_Discord_Summary.pdf` (WeasyPrint 70.0) is current to 30 Nov 23:15 IST, covers all channels, and states
that it condenses `/home/box/shared/xterra-discord/xterra_discord_compiled_2026-11-30.md` plus the 22 Nov
review-meet PDF. Sections: TL;DR, the 30 Nov eval of team 5709 (verbatim appendix), rules, hardware,
review-meet judging, the IIT_5709 thread, the 22–30 Nov `#xterra_mp1` timeline, open items.

`xterra_discord_compiled_2026-11-30.md` is **not in the workspace** at any depth. It lived on the bot's shared
box (conv log p. 248). Its text survives, sanitised, in `DHAV-Hy_project_knowledge.md` Appendix M, lines
4543–4620, followed by `aerofreak_messages.md` at lines 4621–5170.

Conflicts between the summary and the 5 Dec capture:

| Topic | Discord summary | Aerofreak capture | In force |
|---|---|---|---|
| Date of the curve post | §7: "23 Nov … speed-torque curve posted @everyone" | 21 Nov 17:32:49 (conv log p. 239 agrees) | 21 Nov |
| kp 40 / kd 1 | "unverified" | 18 Nov 10:42: "kp 40 and kd 1, we have been using", other gains welcome | Verified as the organiser baseline, not a requirement |
| 16 Nov gating answer | Aerofreak in IIT_5709, 16 Nov 18:35 and 20:15: "Yes, Yes, Rpi 4, I will get you these details tonight" | No 16 Nov message, although the header claims full thread history | Summary. Gating permission rests on it and on conv log pp. 199, 239. |

Rules that appear in the summary but not in Aerofreak's own posts: team size 6; ZIP name
`<teamcode>_<companyname>.zip` (Amar Krish, 11 Nov 17:38); wheel kd ≤ 1.5; joint speed limits 19.03 rad/s
hip/thigh, 9.52 knee, 45 wheel; the review-meet gate. They come from other organisers or the review-meet PDF
and belong to D13.

## 5. `_whatsapp_xterra_extract/`

The README names the source `WhatsApp Chat - MP - xTerra (Robotics).zip`; that zip is not in the workspace. The
chat itself is `docs/_chat.txt`: 1,751 lines, 1,083 messages from 9 people plus 2 group-system lines, over 33
days from 31 Oct 12:27 PM to 6 Dec 7:13 AM. It has 134 attachment markers: 78 jpg, 17 zip, 16 mp4, 12 pdf, 8 md
and 3 webp.

The filter is "non-policy-training". `MANIFEST.json` (25,011 B, `5b98f7f2dff7`) has `included` (129 paths, all
present on disk), `excluded` (50) and an empty `notes`. Excluded: 28 `training_envs` scripts (14 per FINAL_V3
bundle), 6 FINAL_V3 weights, 5 review-zip weights, 4 organiser-zip weights, 3 `.webp` stickers, and one each of
`TRAINING_PLAYBOOK.md`, `V4_B1_FIX_EXACT_FAST.zip` (policy package), `v37.zip` (policy submission) and
`visuals.zip` (training-design plots).

Subfolder map (files and `du -sh`; owner from `names.txt`):

| Subfolder | Files | Size | Contents | Owner |
|---|---|---|---|---|
| `docs/` | 23 | 17M | 12 PDF + 8 MD attachments, `_chat.txt`, 2 aerofreak copies | D11 |
| `eval_analysis/` | 84 | 2.6M | `V4_B1_FIX_EXACT_FAST_REVIEW` 54, `V4_B1_fix_analysis` 26, `V4_B1_pi_lane_logs` 4 | D05 |
| `eval_runs_pulsar/` | 19 | 41M | `pulsar` 11, `pulsar_dash_dry` 8 | D05 |
| `final_v3_nontrain/` | 256 | 20M | `FINAL_V3_ORIG_STAIR_BUNDLE` 99, `..._V2_BUNDLE` 157 | D04 |
| `hil_bench_results/` | 3,582 | 355M | `DHAV_Hy_RARL_MODEL_AB_all_stages` 2,574 (268M), `MODEL_A` 965 (80M), `MODEL_B_stage1_noyaw` 43 (6.7M) | D06 |
| `media/` | 94 | 153M | `photos/` 78 jpg (12M), `videos/` 16 mp4 (142M) | D14 |
| `organizer_kit/` | 85 | 8.9M | `xterra_high_speed_challenge` | D13 (robot assets D02) |
| `pi_bench/` | 41 | 1.8M | 4 result dirs (37 files) + 4 raw zips | D07 |
| `README.md`, `MANIFEST.json` | 2 | 26 KB | layout and include/exclude reasons | D17 |

Gaps between MANIFEST and disk: the two `docs/aerofreak_*` copies (07:26, after the manifest's 07:21) and the
4 `pi_bench/*.zip` originals (552,030 B) are on disk but not listed. The FINAL_V3 `diag/out` dumps the README
says were dropped are not listed as excluded. The RARL A/B folder is "~202MB" in the manifest, 268M on disk.
Excluded paths say `xterra_high_speed_challenge-main/`; the disk folder is `organizer_kit/xterra_high_speed_challenge`.

## 6. `xTerra_full_conversation_log.pdf`

WeasyPrint 70.0, exported 6 Dec 2026 (requested 7:17 AM, p. 253): every message between Parth and the xTerra
bot plus System notices; tool calls, thinking and results omitted. It is not a team chat (that is §5). A second
agent, "DISCORD analyzer", posts into it on 20 Nov 15:43 (p. 199) and 30 Nov 23:16 (p. 248). The log's own
index gives the pages and counts below: 339 messages from Parth, 487 from the bot.

| Date (2026) | Pages | Parth / bot | Main threads |
|---|---|---|---|
| 3 Nov | 1–74 | 125 / 170 | Folder review. Pipeline over a Kaggle + Colab + PARAM account pool. Team credentials doc. `environments` fixed, `xfarm` built and named, `benchmarks` adopted. Pool init. GitHub token fails on Kaggle (404, p. 53); replaced by shipping code as wheels (p. 70). Subteams. Doubt-session action items (p. 48). Leaderboard metric and weights. First HIM-PPO Kaggle runs. |
| 4 Nov | 75–190 | 156 / 215 | Suite v1.2.0 + xfarm v0.3.0 (p. 75). Organiser fixes in `dark` (p. 84). v1.2.1. Team message and agent prompts (pp. 98–137). Leaderboard site and network lock (pp. 137–168). Pipeline review and eval-speed fixes (pp. 149–163). Suite v1.2.2 tagged (p. 164). NaN guard (p. 170). `xfarm logs --live`. Train/test split and `xfarm ship` (pp. 181–188). |
| 5 Nov | 191–195 | 5 / 8 | Fresh-setup, training and testing prompts; pull all `energy-dust` repos |
| 14 Nov | 196 | 1 / 2 | Google Doc links (not copied) |
| 20 Nov | 196–226 | 23 / 47 | Teammate training plan pasted from WhatsApp (p. 196). Discord notes merged into the 15 Nov review (pp. 199–201). Reward-audit doc (pp. 201–214). Ranked reward fixes (pp. 215–217). Max-speed question; Isaac Sim considered (pp. 218–222). |
| 21 Nov | 227–233 | 7 / 7 | `speed-fixes` branches; waiting on the PARAM Rudra link |
| 22 Nov | 234–248 | 16 / 24 | Stage 1 23-scenario v1.2.2 results. Max-speed proof (pp. 237–238). Discord digest to 22 Nov (p. 239). Pick C_field_s0 (p. 240). Round-C summary (p. 246). `vx_max` advice (p. 248). |
| 30 Nov | 248–249 | 0 / 1 | Discord analyzer hand-off: 30 Nov eval and the new global rules |
| 2 Dec | 250–251 | 2 / 2 | Project name for a résumé |
| 5 Dec | 251–253 | 3 / 10 | `DHAV-Hy_project_knowledge.md` built |
| 6 Dec | 253 | 1 / 1 | Request for this export |

This division's `conv` entries and topics, checked against the log:

| Entry / topic | In ROOT? | Evidence |
|---|---|---|
| `xTerra_full_conversation_log.pdf` | yes | this file |
| `xterra_discord_compiled_2026-11-30.md` | **no** | p. 248; text in knowledge-file Appendix M (§4) |
| `DHAV-Hy_project_knowledge.md` | yes | pp. 251–253 (§7) |
| Team DMs: pool password, task id, Drive link, dataset slug | no file | pp. 44, 102, 117–118: sent by private DM and kept out of the repos. Values not copied. |
| Agent prompts: fresh setup, train, test, ship, sync | no chat copy saved | Prompts 1–3 (setup, test, full training) pp. 115, 132–137. `xfarm ship` pp. 183–189. Sync to suite v1.2.2, p. 179. Fresh setup, pp. 191–195. Later successors: `xfarm-cli/docs/AGENT_PROMPTS.md` (146 lines, 3 prompts; D12) and `xfarm/INSTR.md`. |
| Discord notes folded into the 15 Nov review | — | p. 199, 20 Nov 15:43. Gating allowed (16 Nov). Stairs out of the real test. URDF speed limits corrected 18 Nov (legs about 19 rad/s, wheels 45). Inference within 20 ms on a Pi 4B. The 15 Nov review has no entry in this log and was not found in the workspace. |

## 7. `DHAV-Hy_project_knowledge.md`

Built by the bot as a background task on 5 Dec, 17:22–17:37 IST (pp. 251–252; file dated 17:38). About 940
body lines in 15 sections; §15 is appendices A–W of verbatim, sanitised sources. Facts are tagged `[measured]`,
`[code]`, `[computed]`, `[assumed]` or `[organiser]`. §13 is the organiser rules and Aerofreak timeline (D13);
Appendix M is the Discord compile plus Aerofreak's messages (§4).

`names.txt` says it covers "chat plus Mac files plus Discord". It does not cover the chat: its own §14.1, and
the bot on p. 252, say the chat history was not readable. Sources were the Mac files (read-only), the bot's
reports and the Discord notes. Appendix lines containing password, token, secret or key, and Drive/Docs/Meet
links, were replaced by an omission marker; Pi LAN addresses became `<pi-ip>`. A grep for those words finds 8
lines, all prose. D12 holds the file as a workspace entry; D11 lists the box path `/workspace/project_docs/…`.

## 8. Secrets and personal data

Names and locations only; no value is copied.

| File | Carries | Where |
|---|---|---|
| `xTerra_full_conversation_log.pdf` | 93 `[redacted]` markers, but **2 unredacted Kaggle API-token strings**. Also Google Doc links, Discord channel URLs, IP addresses, Kaggle account and kernel names. | tokens pp. 81, 175; Docs pp. 18, 201; Discord pp. 199, 239 |
| `xTerra_Discord_Summary.pdf` | one Google Meet link | p. 3 |
| `_whatsapp_xterra_extract/docs/_chat.txt` | members' real names; 5 Google Docs and 2 Meet links; no phone numbers or Drive links found | — |
| Aerofreak PDF, `_aerofreak_extract/` | no links or credentials | — |
| `DHAV-Hy_project_knowledge.md` | sanitised (§7) | — |

The organiser warned on 9 Nov 13:46 to hide personal information, "otherwise the OC might disqualify you".

## 9. Consequences

- **Cite the raw capture, not `KEY_FACTS.md`, for any rule.** KEY_FACTS is wrong on where feedback goes
  (GitHub) and drops eval scope, size guidance, eval cadence and the training and report rules.
- The 5 Dec capture is the newest organiser source (to 3 Dec 14:33). The Discord summary stops at 30 Nov,
  dates the curve post 23 Nov instead of 21 Nov, and wrongly calls kp 40 / kd 1 unverified.
- The capture is not complete: the 16 Nov gating answer survives only in the summary and the conv log.
- The 2 Dec runtime table is the organiser's practical size envelope (largest models 0.93–6.55 M params).
  Neither KEY_FACTS nor the knowledge file transcribes it (§13.6 there: "no number found"). Its times are lump
  figures with no REAL / MODEL / RIG split.
- `_whatsapp_xterra_extract/` is a container reported by D02/D13, D04, D05, D06, D07, D11 and D14. Its
  manifest under-lists the disk by 6 files (4 zips, 2 copies).
- **Do not share `xTerra_full_conversation_log.pdf` or `_chat.txt`** outside the team, or submit them, without
  re-redacting.
- `xterra_discord_compiled_2026-11-30.md` survives only as Appendix M of the knowledge file.

## 10. Corrections to D17 membership

| Entry | Problem | Moved to |
|---|---|---|
| `xTerra_full_conversation_log.pdf` | Listed only as a `# conv` line, but it exists in ROOT (2,908,502 B, 253 pp.) | D17, as a workspace entry |
| `xterra_discord_compiled_2026-11-30.md` | Not in the workspace; text only in knowledge-file Appendix M. Also listed in D12's conv block. | D17 conv-only (absent); drop the D12 duplicate |
| `DHAV-Hy_project_knowledge.md` | Exists, and is already a D12 workspace entry. Annotation "chat plus Mac files plus Discord" is wrong: no chat. | D12 (primary); D17 cross-reference |
| `_whatsapp_xterra_extract/docs/_chat.txt` | The WhatsApp group export itself, a communication capture, reached only through D11's `docs/` | add to D17 |
| `_whatsapp_xterra_extract/docs/aerofreak_KEY_FACTS.md`, `aerofreak_AEROFREAK_FILTERED.md` | Byte-identical copies of `_aerofreak_extract/` files, not in MANIFEST | D17, as duplicates; `_aerofreak_extract/` is canonical |
| `_whatsapp_xterra_extract/` subfolders | Containers owned elsewhere (§5 map) | D02/D13, D04, D05, D06, D07, D11, D14 |

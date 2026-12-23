# D17 plots — communication captures

Figures for `D17_comm_captures_writeup.md`. Source: `figures_src/d16_d20.py`.

None of these figures reproduces a secret. The conversation log still holds 2 unredacted Kaggle
API-token strings and must not leave the team.

## 1. Aerofreak's posts, and the rules in the dropped buckets

![Buckets](figures/d17_buckets.png)

All 107 of Aerofreak's Discord messages by bucket, split between `#xterra_mp1` and the `IIT_5709`
thread. 84 were kept and 23 dropped — and the dropped buckets (red) contain rules.

From `_aerofreak_extract/`, built from `aerofreak_all_2026-12-05.pdf`. In `excluded_training`: cite
sources (1 Nov), ablations including failed runs (6 Nov), logs as TensorBoard or PDF and
`mean_action_std` < 0.3 (30 Nov). In `excluded_noise`: the 23 Nov confirmation that the posted curve
is the one used in evaluation. Cite the raw capture, not `KEY_FACTS.md`.

## 2. The WhatsApp extract is a delivery mechanism

![WhatsApp](figures/d17_whatsapp.png)

Left: each subfolder of the 600 MB, 4,186-file extract, with the division that owns it — nothing in
it is owned by D17 itself. Right: the chat log, 1,083 messages from 9 people over 33 days, and its
134 attachments by type.

`MANIFEST.json` lists 129 included and 50 excluded files, but 4 `pi_bench` zips (552,030 B) and
2 Aerofreak copies appear in neither list, and the RARL folder it calls "~202 MB" is 268 MB on disk.

## 3. The conversation log

![Conversation log](figures/d17_convlog.png)

Pages and messages per day across `xTerra_full_conversation_log.pdf`: 826 messages over 253 pages,
almost all of it on 3 and 4 November.

This is a Parth-to-assistant log, not a team chat. It still contains 2 unredacted Kaggle API-token
strings (pages 81 and 175) alongside its 93 `[redacted]` markers, plus Doc links, Discord URLs and
IP addresses, so it must not leave the team.

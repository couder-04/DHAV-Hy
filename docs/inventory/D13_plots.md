# D13 plots — organiser rules & submission

Figures for `D13_organizer_submission_writeup.md`. Source: `figures_src/d11_d15.py`.

## 1. The rules as written, and what was never answered

![Scoring](figures/d13_scoring.png)

Left: the score breakdown as the brief defines it. Right: the six questions the brief left open, and
whether each was ever answered.

Brief: `xTerra Robotics.pdf` (7 pages, 29 Oct). Later rulings come from the raw Aerofreak Discord
capture, not from `KEY_FACTS.md`, which has one wrong line and drops several rules. Note that the
guidelines list four score rows but call them "three components".

## 2. Rulings that changed the problem

![Rulings](figures/d13_rulings.png)

Every post-brief ruling in date order, with what it changed. Several of them invalidate work done
before them — the 3 Dec wheel-speed correction most of all.

Source: `_aerofreak_extract/`, the 5 Dec capture of Aerofreak's Discord posts (107 messages). One
entry is **not** in the capture despite its claimed "full history": the 16 Nov gating ruling, which
survives only in the Discord summary and the conversation log.

## 3. Licence compliance gaps

![Licences](figures/d13_licenses.png)

Left: 68 of the 90 `dhav1w/` directories are missing the licence file, and 11 of those 68 carry
actual meshes or MJCF rather than constants alone. Right: `NOTICE` is required by that licence and
is absent from four of the seven repos that redistribute the description.

`dhav1w/LICENSE` is the DHAV-Hy Robot Description Licence, not Apache: Inter IIT 15.0 participation
plus non-commercial research, redistributable only inside a derived repo with `LICENSE` and `NOTICE`
unmodified. The end-term guidelines forbid redistribution outright, which is stricter still — use
the stricter reading.

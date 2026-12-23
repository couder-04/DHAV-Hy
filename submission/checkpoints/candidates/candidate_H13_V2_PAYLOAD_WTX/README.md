# candidate_H13_V2_PAYLOAD_WTX — fixes the 11 m/s + payload fall, keeps dash speed

Same networks as `primary_TERM_SC_50_WTX` (MID = MID_TERM_SC/model_50, HIGH = ULTRA_HIGH_TERM_SC/model_50, ROLL/CLIMB
from V5_MID100_WTX). Only the supervisor changes: #149 settings + four H13 settings.

- `permit_heavy_high=0`: a detected payload keeps the robot in MID (HIGH was trained with 0–7 kg, p = 0.35).
- `pl_r_thr=0.29`: a second payload detector that measures calf sag while ROLL drives, so detection doesn't need
  the robot to stand still before the command. Measured sag (organiser engine, p50 plant):
  no payload 0.231–0.238; 7 kg 0.318–0.329; 10 kg 0.354–0.369; 12 kg 0.378–0.397.
- `vh_exit_high=4.0` with `slow_lock=150`: HIGH hands down to MID below 4.0 m/s filtered speed, then stays locked
  out for 3 s.

final.pt sha256 39dbb2c3a342c0236a0269fd57c7f14d4fe3d8d877e3e5a9436d907c3d088e40
deploy.yaml sha256 c9e0c01b0dd06986df2165cefc74b9350273d33eeeaba604c25a8f2651f95948 (identical to primary)

## Evidence (organiser engine, p50, wheel limit 33–35 rad/s; raw results on evalhost `./work/ultra/`)

| test | primary TERM_SC_50 | this candidate |
|---|---|---|
| payload sprint, cmd 11 (40 runs: 7/10/12 kg, CoM x ±7 cm, y ±7 cm, z +10/14 cm, nominal + medium hardware) | **17/40 falls**, 22 SC runs | **0/40 falls, 0 SC** (command after 1 s standing, and at t=0) |
| payload sprint, cmd 8 / 9.5 | 11/40 / 17/40 falls | 0/40 / 0/40 (command at t=0) |
| dash100 cmd 11 t100 (6 cells) | 15.80–19.62 s | **identical** (15.80–19.62 s) |
| dash100 all 18 cells | 0 falls, 0 SC | 0 falls, 0 SC, identical times |
| bench_p50 ×3: passed / falls / SC runs | 69+65+67 / 7+4+5 / 6+11+8 | 70+69+70 / 4+2+4 / 4+8+5 |
| light payload 3.5 / 5 kg, cmd 11 (24 runs) | 2 falls, 4 SC runs, 157 m mean in 30 s | 0 falls, 0 SC, 134 m (rolling detector already flags ~3.5 kg → MID) |
| limit probe (rear calf at straight stop) | v11 20–21 %, v8 14–15 % | identical (no HIGH change without payload) |

Not re-run: MID hip-push grid (commands ≤ 5 m/s; HIGH needs a ≥ 7.5 m/s command, so these settings cannot change it).
Still open: bench has 10 falls and 17 SC runs over 3 replicates (mostly MID under pushes). The rear calves sit on the
straight-leg stop 16 % of the time at cmd 11 (HIGH). With a payload the robot runs at about 4.5–5 m/s in MID; a HIGH
retrained with payload is in training (ULTRA_HIGH_PL).

Tried on top of this and rejected (details in ultracode_handoff.md): stronger self-collision barrier (slower dash),
rear-calf stop guard (much slower dash), MID→HIGH crossfade abort (no bench gain), payload-trained second sprint expert
(ULTRA_HIGH_PL/200 and /299: 5/40 payload falls; capped at 6.5 m/s: 0 falls but 113 m < 123 m).

## Rebuild
    python export_neon_v5.py --src V5_MID100_WTX/final.pt --deploy V5_MID100_WTX/deploy.yaml \
      --mid_ckpt MID_TERM_SC_model_50.pt --high_ckpt ULTRA_HIGH_TERM_SC/model_50.pt --out <dir> --wtx --set \
      rc_guard=0.0 hh_rec_ticks=75.0 hh_rec_rate=2.5 xf_mid_high=40.0 mh_tilt_max=0.0 high_timeout_fast=5.0 pt_tilt=0.0 \
      permit_heavy_high=0.0 pl_r_thr=0.29 vh_exit_high=4.0 slow_lock=150.0
(export_neon_v5.py imports build_neon_v5_sup.py from its own folder: copy build_neon_v5_sup_H13b.py to that name.)

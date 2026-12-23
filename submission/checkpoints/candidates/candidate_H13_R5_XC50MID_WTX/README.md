# candidate_H13_R5_XC50MID_WTX — V2 supervisor + adversarially trained MID (XC/50) + gentler stop handover

NOT the primary. A trade-off for the owner to accept or reject: fewer falls/SC, but cmd-7 dash slightly slower.

## What changed vs candidate_H13_V2_PAYLOAD_WTX
- MID expert: `ULTRA_MID_XC/model_50.pt` (copy here: `MID_XC_model_50.pt`, sha256 2bb07430…). Warm from the shipped
  MID_TERM_SC/50, 50 PPO iterations with the RA-RL-lite push adversary (train_rt10.py v5: p 0.3, entropy 0.02, 8 clipped passes,
  lr 1e-3) + the TERM_SC MID recipe.
- Supervisor: V2 settings + `v_hand_roll=2.0` (MID → ROLL below 2.0 m/s instead of 2.4) + `a_dn_roll=0.05`
  (ROLL brake slew 2.5 m/s² instead of 4). Reason: XC/50 alone added falls when stopping on medium hardware.
- HIGH expert unchanged (ULTRA_HIGH_TERM_SC/50). The file also carries an unused copy of the HIGH net (`high_net2`,
  `use_high2=0`), so it is 8.2 MB instead of 6.5 MB; dash cells are identical with and without it.

## Evidence (organiser MuJoCo engine, p50 plant, wheel 33–35 rad/s; evalhost ./work/ultra/eval3/XC50_R5, payload/XC50_R5_*)
| check | V2 (current candidate) | this |
|---|---|---|
| bench_p50, 3 × 86 runs: pass / falls / SC runs | 209 / 10 / 17 | **223 / 7 / 16** |
| MID push grid, bad of 256 | 39 | **30** |
| dash100, 18 cells | 0 falls, 0 SC | 0 falls, 0 SC |
| dash t100 change vs V2 per cell, cmd 4 | — | −0.18 … +0.06 s (mean −0.07) |
| dash t100 change vs V2 per cell, cmd 7 | — | −0.02 … **+0.34 s (mean +0.14)** |
| dash t100 change vs V2 per cell, cmd 11 | — | −0.28 … +0.06 s (mean −0.04); range 15.86–19.66 s |
| payload 7/10/12 kg, cmd 11, 40 runs | 0 falls, 0 SC | 0 falls, 0 SC |
| light payload 3.5/5 kg, 28 runs | (24-run version: 0 falls) | 0 falls, 0 SC |
| rear calf at straight stop, cmd 11 (nom/med) | 20 % / 21 % | 19 % / 20 % |

Remaining bench failures: 3 stop-phase falls in ROLL on medium hardware (was 7 with XC/50 before the handover change),
4 MID falls, 16 SC runs (mostly MID after pushes). Not 0/0/0.

## Rebuild (evalhost)
python sup_h13/export_neon_v5.py --src ./work/neon_run/candidates/V5_MID100_WTX/final.pt \
  --deploy ./work/neon_run/candidates/V5_MID100_WTX/deploy.yaml --mid_ckpt ./work/ultra/MID_XC_model_50.pt \
  --high_ckpt ./work/ultra/wsD/code/training_envs/runs/ULTRA_HIGH_TERM_SC/model_50.pt --out h13/XC50_R5 --wtx \
  --set rc_guard=0.0 hh_rec_ticks=75.0 hh_rec_rate=2.5 xf_mid_high=40.0 mh_tilt_max=0.0 high_timeout_fast=5.0 pt_tilt=0.0 \
        permit_heavy_high=0.0 pl_r_thr=0.29 vh_exit_high=4.0 slow_lock=150.0 v_hand_roll=2.0 a_dn_roll=0.05
(builder = build_neon_v5_sup_H13r5.py here, md5 c724db72…; exporter md5 90ca25aa…)

# candidate_H14_R9_DRIFTFIX_WTX — R7 + straight-line drift fix in ROLL (bench-neutral)

final.pt sha256 prefix `edcf680e3c439b27` (full hashes in SHA256SUMS). Built on evalhost as `h13/XC50_D11`.

## What it is
- Experts: MID = `ULTRA_MID_XC/model_50.pt` (copy here), HIGH = `ULTRA_HIGH_TERM_SC/model_50.pt`, ROLL/CLIMB from V5_MID100_WTX.
- Supervisor = R7 settings: `rc_guard=0.0 hh_rec_ticks=75.0 hh_rec_rate=2.5 xf_mid_high=40.0 mh_tilt_max=0.0 high_timeout_fast=5.0 pt_tilt=0.0
  permit_heavy_high=0.0 pl_r_thr=0.29 vh_exit_high=4.0 slow_lock=150.0 v_hand_roll=2.0 a_dn_roll=0.05 roll_pb_on=0.12 roll_pb_full=0.25`
- **New (drift layer D11):** `yk_odo_f=1.0 yk_odo_a=0.0025 yk_odo_t0=100.0`. After 2 s of continuous straight ROLL
  (command ≥ 0.8 m/s, |wz cmd| < 0.08, |vy| < 0.05, level ground, no push recovery) the heading-hold integrates the yaw rate
  measured by the wheels (mean right-minus-left wheel speed × 0.045, fitted on ROLL traces, intercept ≈ 0) instead of the
  gyro, and a gated observer estimates the gyro bias against it. Only the heading-hold uses it; the experts' gyro input is
  untouched. Short ROLL phases (all bench push / Monte-Carlo cases) behave exactly as R7.

## Evidence (organiser MuJoCo engine, p50 plant, wheel 33–35 rad/s; evalhost ./work/ultra/eval3/XC50_D11, HELD/XC50_D11, DRIFT/D11)
| check | R7 | R9 (this) |
|---|---|---|
| bench_p50 reps 0-2: pass / falls / SC runs | 224 / 5 / 16 | 224 / 5 / 16 (identical scenarios) |
| held-out reps 3-5 | 223 / 6 / 16 | 223 / 6 / 16 |
| MID push grid, bad of 256 | 30 | 30 |
| payload 7/10/12 kg cmd 11 (40) / light 3.5/5 kg (28) | 0 / 0 falls | 0 / 0 falls, 0 SC |
| dash100 18 cells | 0 falls 0 SC | identical t100 in all 18 cells (cmd11 15.86–19.66 s) |
| 100 m straight at 2 m/s (ROLL), heading error / lateral offset at 100 m, w33 nom / w33 med / w35 nom / w35 med | -9.0° 14.5 m / +27.7° 28.8 m / +13.7° 8.9 m / +30.8° 29.9 m | -1.4° 1.7 m / +2.9° 4.4 m / +0.2° 0.1 m / -0.2° 1.2 m |

## Not fixed (state plainly)
- Drift at 4–11 m/s (MID/HIGH gallop) is unchanged: wheel odometry does not track yaw while galloping (r < 0.4), so the
  only yaw reference is the gyro. In medium worlds (gyro bias up to ±0.02 rad/s, noise ±0.2 rad/s) two of eight
  100 m cells still end 26–29° off heading. With only the bench's 1 s standstill the bias cannot be estimated; a version
  that calibrates after ≥3 s standstill (D12) is being tested separately.
- Rear calf straight-stop dwell at cmd 11 is still ~16% (HIGH expert unchanged). Remaining bench failures as R7:
  B8 creep (braking distance from 6 m/s counted as creep; unpassable for any policy following the command),
  B7 wheel_bounce (contact chatter; never passed in 283 runs), B3 hip splay in CLIMB, and MC_medium worlds.

## Rebuild (evalhost)
```
python sup_h13/export_neon_v5.py --src ./work/neon_run/candidates/V5_MID100_WTX/final.pt --deploy .../deploy.yaml \
  --mid_ckpt MID_XC_model_50.pt --high_ckpt wsD/.../ULTRA_HIGH_TERM_SC/model_50.pt --out h13/XC50_D11 --wtx \
  --set <R7 settings above> yk_odo_f=1.0 yk_odo_a=0.0025 yk_odo_t0=100.0
```
Builder copy: `build_neon_v5_sup_H14r9.py` (all new parameters default to off). Drift probes: `drift100.py`, `drift100b.py`.

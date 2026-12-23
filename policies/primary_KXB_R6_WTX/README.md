# primary_KXB_R6_WTX

Source archive: WhatsApp drop `primary_KXB_R6_WTX.zip` (2026-12-06).
Staged path: `policies/primary_KXB_R6_WTX/`.

| file | size | sha256 |
|---|---:|---|
| `final.pt` | 8,194,719 | `9def3b0fa5d27a1d74f095f64e524acffda8cf6738eae7c270b1480d802f6688` |
| `deploy.yaml` | 5,723 | `c9e0c01b0dd06986df2165cefc74b9350273d33eeeaba604c25a8f2651f95948` |

`deploy.yaml` is **byte-identical** to `primary_KEXT5_M200_H5_100_WTX`. Same robot contract: 60-dim obs × 6-step history, 16 actions, 50 Hz, pose command on. WTX = weight-transpose (column-major) for the Pi BLAS fast path; values are bit-identical to the training layout.

## Architecture

TorchScript class `V4SupervisorPolicy` (`build_neon_v5_sup`). Six named experts; gait supervisor selects among them.

| expert | shape / role | vs KEXT5 |
|---|---|---|
| `roll_net` | TCN estimator (vel / slip / contact / terrain heads) + actor | bit-identical |
| `stair_net` | 360→512→256→128→16 MLP | bit-identical |
| `vest_net` | 480→256→128→1 scorer that picks the expert | bit-identical |
| `mid_net` | 360→512→256→128→16 MLP | fully retrained (0/8 tensors match) |
| `high_net` | buffer-stored conv + MLP | retrained (only 3 fixed index buffers match) |
| `high_net2` | second high expert | **new** — bit-exact copy of this archive's `high_net` |

Totals: 1,141,754 parameters + 836,648 buffer weights = **1,978,402** values (KEXT5 was 1,565,166; the delta is exactly `high_net2`).

### Dead expert: `high_net2`

`_high()` dispatches on two module attributes:

```
use_high2 > 0.5  and  heavy == True  →  high_net2
otherwise                            →  high_net
```

The shipped module has `use_high2 = 0.0` and `heavy = False`, so the branch never fires. Even if it did, `high_net2` is a byte-exact clone of `high_net`, so the output would be identical. Cost: ~1.7 MB of file size and RAM; **no per-tick compute**.

## Runtime (P0-06 threads sweep, 2026-12-06)

Both Pi 4 boards, `load_sim=hw`, `xterra-live` stopped, threads=1 chosen.

| lane | board | p50 | p99 | verdict |
|---|---|---:|---:|---|
| A | xterra2 @ 192.168.2.12 | 7.1 ms | 8.3 ms | **safe** |
| B | xterra3 @ 192.168.2.13 | 7.1 ms | 8.1 ms | **safe** |

Latency breakdown of the check (the scored bench raises controller lag so command-to-motor ≥ 20 ms; this sweep holds `act_lag` / `obs_delay` at 0):

```
predicted applied ≈ REAL 8.3 (Pi compute p99) + MODEL 4.5 (CAN 2.0 + motor frame 2.5) + RIG 0.0
```

- **REAL**: measured on the Pi; the robot has it too.
- **MODEL**: assumed robot hardware until calibrated on the machine.
- **RIG**: not part of this check (Ethernet hop / Mac scheduling never enter).

Essentially identical to KEXT5's sweep — confirms the gated-off `high_net2` costs nothing on the critical path.

Reports: `runs/hil_runtime/final_threads.json` (and `_laneA` / `_laneB` copies) for this policy's sha.

## Stage 1 smoke gate (lane A, organiser, seed 0)

Path: `runs/hil_farm/kxb_s1/gate/`. Verdict: **FAIL** — 2/7.

| case | status | reason |
|---|---|---|
| `std/hold_5` | PASS | ok |
| `std/push_5` | PASS | ok |
| `std/dash100` | FAIL | self_collision; torque_dwell(`FL_thigh_joint`, 0.26 s) |
| `std/dash100_steer` | FAIL | self_collision; torque_dwell(`FL_thigh_joint`, 0.24 s) |
| `std/regear_7` | FAIL | bench_fail |
| `std/hold_7` | FAIL | bench_fail |
| `std/rough_6` | FAIL | bench_fail |

Same pass set as KEXT5. Difference: on KXB_R6, `regear_7` and `rough_6` fail on `bench_fail` alone (KEXT5 also self-collided on those two). The dash cases still self-collide with the same thigh torque-dwell signature.

Gate latency (7 runs, RIG never reached the robot):

```
applied mean 30.3 ms = REAL 10.3 (compute 9.6 + Pi I/O 0.7) + MODEL 20.0 + RIG 0.0
RIG Ethernet + Mac p99 typically 1.7–2.4 ms (one outlier 7.0 ms on push_5): measured, not applied.
Dropped ticks 0; every slow tick attributed to Pi compute.
```

MODEL 20.0 ms = CAN write 2.0 + motor-frame wait / controller pipeline ≈ 18.0 — assumptions until calibrated on the robot.

## Stage 2 failures (14 cases × sets 11+12)

Path: `runs/hil_farm/kxb_s2_2sets/`. Jobs file: `ops_kit/hil/benches/kxb_s2_2sets.yaml`.
Sets: **11** `hw_delay_base`, **12** `hw_delay_jit` (`act_lag_ms=6`, `obs_delay_ms=4`; set12 also `act_jitter_ms=1`). Lane A = set11, lane B = set12. **Stopped early** (~9/14 per lane) once the failure pattern was clear; **0 PASS** on scored cases.

**Root cause (policy, not the rig):** under the HIL plant the wheeled gait is not clean. At high command it collapses into a thrashing crawl (~2–3 m/s when asked for 11), then front/rear wheels collide and joints saturate. Even at 2 m/s it hops — wheels leave the ground. Latency is clean on finished runs (`RIG` not applied, dropped ticks 0).

Three modes, often stacked:

1. **Self-collision (wheels)** — same-side front/rear (`FR/RR` or `FL/RL`), peak ~80–193 N.
2. **Torque dwell** — calf / thigh / wheel near limit ≥0.12–0.56 s (`frac=0.8` rule).
3. **`bench_fail` (scorer)** — when (1)/(2) do not fire:
   - **Wheel contact** (`roll_flat_2`, `roll_rough_2`): need ≥99% all-four contact; got **~96%** flat / **~67%** rough; clearance spikes 100–155 mm.
   - **Tracking** (`rough_full`): lane 1.47 m (limit 0.5), roll max 15.7–32°, yaw-rate over; mean speed ~2.1–2.8 m/s on **11 m/s** cmd.
   - **Turn tracking** (`turn_5`): cmd −3.2 rad/s yaw → got ~−0.5 (ratio ~0.15; need 0.7–1.3).
   - **Fall** (`obstacles_15` set11): fell at t=46.7 s, x=57 m.

| case | cmd gist | set11 | set12 |
|---|---|---|---|
| `pitch_full` | run 11 m/s | FAIL selfcol+calf dwell; speed 2.62/11 | FAIL selfcol; speed 2.69/11 |
| `rough_full` | run 11 m/s | FAIL bench+selfcol+wheel dwell; speed 2.14/11 | FAIL bench+calf dwell; lane/roll/yaw; speed 2.75/11 |
| `roll_flat_2` | roll 2 m/s | FAIL wheels-in-contact 0.960 | FAIL wheels-in-contact 0.954 |
| `roll_rough_2` | roll 2 m/s | FAIL contact 0.671 | FAIL contact 0.677 |
| `turn_5` | turn @ 5 m/s | FAIL turn-track+selfcol | FAIL turn-track |
| `obstacles_15` | 1.5 m/s obstacles | FAIL fell + thigh dwell `[unscored]` | FAIL selfcol+thigh dwell 0.56 s `[unscored]` |
| `spin`, `hip_push_5` | — | ERROR `missing_npz` (runner) then run stopped | same |
| `temple_*`, `ramp25_*` | — | not started (run stopped) | same |

No merged report (run aborted). Per-lane logs: `runs/hil_farm/kxb_s2_2sets/lane{A,B}.stdout.log`.

## Compared to primary_KEXT5_M200_H5_100_WTX

| | KEXT5 | KXB_R6 |
|---|---|---|
| `final.pt` size | 6,510,247 | 8,194,719 |
| experts | 5 | 6 (`high_net2` added, unused) |
| changed experts | — | `mid_net`, `high_net` |
| deploy.yaml | `c9e0c01b…` | same |
| idle p99 (board A / B) | 7.3 / 8.4 ms | 8.3 / 8.1 ms |
| stage-1 gate | 2/7 FAIL | 2/7 FAIL |
| gate applied mean | 31.0 ms | 30.3 ms |
| stage-2 (2 sets) | — | 0 PASS so far on scored cases |

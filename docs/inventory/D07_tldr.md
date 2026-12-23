# D07 TLDR — Pi 4B runtime and timing

Source: `D07_pi_runtime_writeup.md`. Every Pi number comes from the team's 1800 MHz boards; the organiser's board was never described.
Pi-side dates read 12 Oct 2026 (clock never set); the dates below are Mac-side.

## Budget (organiser)

| Item | Value |
|---|---|
| Board | Raspberry Pi 4B ("equivalent to a Raspberry Pi") |
| Rule | 50 Hz policy step within 0.02 s "with other onboard work"; 200 Hz loop below |
| Latency scoring | "no sim delays, and latency is not evaluated" (conv log p. 49) |
| Policy size | ~1M params "fine"; cap promised, never given |
| Pi RAM | asked 14 Nov, promised 16 Nov, never given |
| Inference only or with I/O; mean or p99 | unanswered (`rpi4_questions.txt`, 15 questions, no answers) |

## Team board `xterra` (2–5 Dec)

| Item | Value |
|---|---|
| Board, RAM | Pi 4 Model B Rev 1.5, 4 × A72; 3,867,656 kB (4 GB); 2.0 GiB swap; 29 G SD |
| OS | Ubuntu 26.10, kernel `7.3.0-1004-raspi` (Raspberry Pi OS on 8 Nov) |
| Python, torch | 3.14.8; `~/xterra-venv` 2.15.0+cu132; per-kit venvs 2.15.0+cpu |
| Clock | 1800 MHz, `performance` (repo assumes 1500 MHz stock) |
| Threads | 1, `SCHED_OTHER`, not pinned |
| Link | static Ethernet 10.42.0.2; no internet, no NTP, no passwordless sudo |
| Resident load | `xterra-live` viewer, `Nice=5` (RIG) |
| `xterra3` (6 Dec) | +cpu, `ondemand`, pinned core 3 |
| `+cu132` SIGILL at 2 threads | gear composite, RARL sweep, V3; v23_s0 ran 2 and 4 threads fine |

## What consumes the 20 ms

| Part | Value | Label |
|---|---|---|
| Policy forward | 3.4–37 ms by policy | REAL |
| Non-policy step | p50 0.939 / p99 1.390 / max 1.703 ms | REAL |
| OS jitter, 50 Hz loop | p99 0.070, max 0.107 ms | REAL |
| Pi wake-up + I/O | 0.2–0.4 ms mean (HIL) | REAL |
| Robot daemons (200/200/50 Hz, 256 KiB) | `hwload.py`; effect lands inside compute | load MODEL |
| CAN write (after reply) | 2.0 ms | MODEL, assumed |
| Next 5 ms motor frame (after reply) | 2.5 ms default; 2.4–2.6 in HIL | MODEL, assumed |
| Team gate | p99 × 1.40 ≤ 12 ms | rule |
| ×1.40 | 1.17 (+cpu/+cu132 median 17.112/14.613, one policy) × 1800/1500 | assumption |

## Measured compute (REAL; no simulated robot; no RIG applied)

| Date | Host, wheel | Policy | p50 / p99 / max ms | > 20 ms |
|---|---|---|---|---|
| 2 Dec | `xterra` +cu132 | gear composite A `1158f90c`, 1 thread | 14.61 / 26.65 / 39.03 | 328 / 6000 |
| 2 Dec | `xterra` +cpu | same, 1 thread | 17.11 / 26.55 / 32.66 | 829 |
| 3 Dec | `xterra` +cpu | bench2 A (gear composite) | 16.97 / 26.36 / 32.44 | 851 |
| 3 Dec | `xterra` +cpu | bench2 B fast path `6d71eb45` | 7.92 / 19.07 / 24.01 | 32 |
| 3 Dec | `xterra` +cu132 | v23_s0 TorchScript, 1 thread | 3.407 / 3.524 / 3.769 | 0 |
| 3 Dec | `xterra` +cpu | swarming_bots R `30d4af60` | 6.62 / 19.18 / 38.64 | 18 |
| 4 Dec | `xterra` +cu132 | finalist A / B MLP, daemons on | 6.18 / 6.51; 6.01 / 6.32 | — |
| 5 Dec | `xterra` +cu132 | RARL MODEL_A, random obs, daemons | 11.22 / 15.17 | — |
| 5 Dec | `xterra` +cu132 | MODEL_A anchor, standing obs | 5.853 / 7.173 / 7.986 | — |
| 5 Dec | `xterra` +cu132 | V3 / V4 composites | 33.38 / 36.01; 33.21 / 36.47 | every tick |
| 5 Dec | `xterra` +cu132 | V4_B1 `66278dd0` | 32.31 / 34.15 / 35.74 | every tick |
| 6 Dec | `xterra3` +cpu | EXACT_FAST ROLL (shipped) | 15.1 / 16.8 / 17.7 | 1 / 2975 |
| 6 Dec | `xterra3` +cpu | WTX / FUSED_FF0_WTX ROLL | 7.7 / 8.7; 5.8 / 7.4 | 0 |

The fix that took the composite from about 37 ms to under 10 ms is column-major weights: one 512×360 layer drops from 1.30 ms to 0.16 ms, bit-identical.

## In-loop HIL (D06 reference)

| Run | Applied mean | RIG reached robot |
|---|---|---|
| 3 Dec hold, `30d4af60`, compute p99 18.10, 34 > 20 | 20.26 = REAL 15.78 + MODEL 4.48 + RIG 0.00 | no (Ethernet + Mac p99 1.62 not applied) |
| 4 Dec finalist A | 12.3 = REAL 7.8 (compute ~7.4 + Pi I/O ~0.4) + MODEL 4.4 + RIG 0.0 | no (0 of 41) |
| 5 Dec MODEL_A | 12.6 = REAL 8.2 (compute 7.9 + Pi I/O 0.3) + MODEL 4.4 (CAN 2.0 + motor frame 2.4) + RIG 0.0 | no |

## OS budget report (5 Dec, MODEL_A)

| Test | Result |
|---|---|
| Overruns | 0 of 7,499 ticks |
| Thermal | 53.1 → 63.3 °C peak, 1800 MHz held |
| Anchor after soak | 5.719 / 7.824 / 8.580 ms |
| Caveat | viewer stayed on (no sudo); standing obs only; no daemons |

## Isaac `rpi4` profile

| Item | Value |
|---|---|
| `rpi4` | delay U(5.5, 8.5) ms, jitter 1.5 ms, rest ideal (`3e3396d`, 5 Dec) |
| `rpi4+nominal` | same delay, plus nominal obs/IMU delay and dropout (`841dd7e`, 6 Dec) |
| Provenance | cites the OS budget anchor; derivation not written |
| Leaves out | non-policy ~0.94, Pi I/O 0.2–0.4, CAN + frame ~4.5 ms |
| Gap | HIL applied 12–13 ms for MODEL_A; ~4× too small for composites |

## Claims vs Pi

| Claim | Source | Measured |
|---|---|---|
| "~3–5 ms on Pi 4" (768-512-256 MLP) | `dark/submission/MODEL_CARD.md:23`; `final_benchmark_bundle/INSTRUCTIONS.md:3` | same shape 6.01–6.18 p50, 6.32–6.51 p99 |
| "0.413 ms → Pi4B_6x_p99 4.35 ms" | RARL `MODEL_A/MODEL_CARD.md:15` | 5.72–5.85 p50; 11.22 with daemons |
| "~4 ms p99 Pi estimate (6x)" | `swarming_bots/MODEL_CARD.md:27` | 19.18 p99 |
| Pi ≈ 4× a laptop core | `xfarm/README.md:260` | ~15–48× (derived) |
| MODEL_A 11.2 ms "with viewer running" | conv log p. 252 | the viewer was frozen with SIGSTOP |

## Reading the outputs

| Trap | Meaning |
|---|---|
| `xterra_live: True` | service registered, not necessarily running |
| `*_onboard_local.log` "Pi time per tick" | Mac runs, not Pi |
| Pi tick CSVs | none in the workspace; Pi I/O only in Mac-side HIL JSONs |
| Board letters A/B/C | conflict between docs; use hostnames |
| bench3 R parity | differs from x86 by up to 1.88 on 75 of 6,000 steps |

## Membership corrections

| Entry | Moved to |
|---|---|
| `ops_kit/runs/pi_os_budget/`, `policy_pi_bench3/`, `hil_runtime/` | add to D07 (from D05) |
| `dhav_hy_rarl/ladder.log`, `MODEL_*/final_threads.json`, `finalists_20261204/latency_check.txt` | add to D07 |
| light-matter `diag/out/pi_timing/`, `diag/pi_timing.sh` | add to D07 |
| `_whatsapp_xterra_extract/pi_bench/` | keep for v1 and v23_s0; the rest are duplicates |
| `xfarm-cli/rpi.txt` | keep; holds credentials |
| `onboard.py`, `controller.py`, `hwload.py` | reference only (D06, D01) |
| conv topics "Pi RAM / size cap not found", "MODEL_A under viewer" | correct as in §11 |

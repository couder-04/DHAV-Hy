# D07 — Raspberry Pi / onboard runtime & timing

The robot's onboard computer is a Raspberry Pi 4B. The organiser's only timing rule is that the 50 Hz policy step must
finish within 20 ms. Between 2 and 6 Dec 2026 the team timed policies on two Pi 4B boards, `xterra` and `xterra3`, using
standalone kits, `ops_kit/rpi4/latency_check.py`, an OS-budget probe, the light-matter diagnostics and the full HIL loop
(D06). This file records what was timed, what each tool's number contains, every Pi compute number with its file and
date, and where model cards and the Isaac `rpi4` profile disagree with those numbers. The Pi clocks were never set (no
internet, no NTP), so Pi-side timestamps read 12 Oct 2026; all dates below come from Mac-side logs and file times.

## 1. What is here and which copy is current

| Path | What it is | Date | Status |
|---|---|---|---|
| `ops_kit/rpi4/` (7 files) | `setup_rpi4.sh`, `push_to_pi.sh`, `mac_setup_pi.sh`, `latency_check.py`, the browser viewer `pi_live.py` with `xterra-live.service`, README | ops_kit commits `c74c8e0` (3 Dec) to `a01b238` (6 Dec) | current; only copy |
| `policy_pi_bench2/` plus `policy_pi_bench2_{launch.sh,probe,probe2,probe3,run}.log` | standalone kit: gear composite A vs its fast rewrite B, run on `xterra` | 3 Dec 00:35–00:52 IST | current; results also in WhatsApp |
| `_whatsapp_xterra_extract/pi_bench/` (41 files) | 4 zips plus unzipped copies: v1 kit (2 Dec), bench2 results, `rpi_latency_bench_v23_s0` (3 Dec), bench3 results | 2–3 Dec | v1 and v23_s0 exist only here |
| `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/diag/pi_bench.py` | the only match for the glob; outputs in `diag/out/pi_timing/` | 5 Dec | only copy |
| `light-matter/V4_B1_FIX_EXACT_FAST_REVIEW_BUNDLE/review/pi/` (23 files) | per-gear replay timings on `xterra3`, summarised in `review/REVIEW.md` | 6 Dec | only copy |
| `isaac-policy-bench/core/perturb.py` | the `rpi4` and `rpi4+nominal` delay profiles (§7) | 5–6 Dec | current |
| `sim2real-or-real2sim/rpi_bench.py` | 18-line timer for beta6 `final.pt` / `final_fast.pt` | 30 Nov | no results found |
| `rpi4_questions.txt` | 15 questions for the organiser | 2 Dec | no answers recorded |
| `xfarm-cli/rpi.txt` | Pi connection note | 8 Nov | holds plaintext login and Wi-Fi credentials (not copied here) |
| `xfarm-cli/xfarm_cli/modules/pi_agent.py`, `pi_client.py` | lock-step TCP Pi tester | 8–13 Nov | no results in the workspace |

Duplicates (sha256-verified): `00003906-results.zip` and `pi_results_1203_a/` = `policy_pi_bench2/results_from_pi/`
(`ece2ba892674`); `00003954-results.zip` and `pi_results_1203_b/` = `ops_kit/runs/policy_pi_bench3/results_from_pi/`
(`06a1a5910687`). The unzipped v1 and v23_s0 folders equal their zips, and the v23_s0 `*_performance` files repeat the
plain ones.

Five more D07 sources sit outside the D07 list: `ops_kit/runs/pi_os_budget/`, `ops_kit/runs/policy_pi_bench3/`,
`ops_kit/runs/dhav_hy_rarl/ladder.log`, `ops_kit/runs/hil_runtime/` and `ops_kit/runs/finalists_20261204/latency_check.txt`
(§11).

## 2. Boards and software as recorded

| Item | `xterra` (all 2–5 Dec timings) | Source |
|---|---|---|
| Board | Raspberry Pi 4 Model B Rev 1.5, 4 × Cortex-A72 | `PI_OS_BUDGET_REPORT.md`; bench `report.json` |
| RAM | MemTotal 3,867,656 kB (4 GB board); 2.0 GiB swap | `policy_pi_bench2_run.log`; v1 `HANDBACK.txt` |
| Storage | SD card `/dev/mmcblk0p2`, 29 G, 18 G used | `policy_pi_bench2_probe.log` |
| OS, kernel | Ubuntu 26.10, `7.3.0-1004-raspi` (PREEMPT_DYNAMIC). On 8 Nov it ran Raspberry Pi OS with kernel `6.18.50+rpt-rpi-v8`, so it was re-flashed before 2 Dec. | bench reports; `xfarm-cli/rpi.txt` |
| Python | 3.14.8 (built 1 Oct 2026, GCC 15.3.0) | `policy_pi_bench2_probe3.log` |
| torch | `~/xterra-venv`: 2.15.0+cu132, used for `latency_check`, HIL, the OS budget, light-matter and v23_s0. Per-kit venvs: 2.15.0+cpu, used for v1 run 2, bench2 and bench3. | per-run logs |
| Clock, governor | `performance`, 1800 MHz (cpufreq range 600–1800) | `pi_os_budget.json` |
| Threads, scheduling | 1 torch thread, OMP 1, `SCHED_OTHER`, rt priority 0, not pinned | `PI_OS_BUDGET_REPORT.md` |
| Network, admin | static Ethernet 10.42.0.2 on a cable to the Mac; Wi-Fi down; no internet; sudo needs a password; `vcgencmd` cannot open `/dev/vcio` | `probe2.log`; budget report |
| Resident load | `xterra-live` viewer service (`pi_live.py --dark`, `Nice=5`), active unless frozen | `probe2.log` |

The second board, `xterra3`, was timed on 6 Dec. It is a Rev 1.5 at 1800 MHz with the `ondemand` governor (no sudo),
torch 2.15.0+cpu, and one thread pinned to core 3 (`review/REVIEW.md`, `review/pi/A_exact_fast.json`).

Board letters conflict between documents, so this report names boards by hostname. The 6 Dec
`ops_kit/hil/docs/HIL_MASTER.md` lists Pi A and Pi B with 8 GB and Pi C with 4 GB (3.7 GiB usable). light-matter calls
the +cu132 board "Pi A" and says it was unreachable on 6 Dec. `xterra`'s 3.7 GiB matches the 4 GB board.

The repo takes 1500 MHz as the stock clock. Every Pi number here is from a board at 1800 MHz with no recorded overclock
setting, and the organiser never gave his board's clock (question 3 of `rpi4_questions.txt`).

The `+cu132` aarch64 wheel crashed with "Illegal instruction" at 2 threads in three runs: the gear composite (v1 run 1,
2 Dec), the RARL one-process thread sweep (5 Dec) and the V3 guard sweep (light-matter). v23_s0 completed 2 and 4
threads on the same wheel, so the crash depends on the model. `controller.check_torch_threads` and `latency_check.py`
still refuse threads > 1 on any aarch64 `+cu` wheel. `setup_rpi4.sh` now forces `+cpu`, but `~/xterra-venv` stayed
`+cu132` through 5 Dec.

## 3. The 20 ms budget: where it comes from and what consumes it

**What the organiser said.** The organiser PDF says "The onboard compute will be equivalent to a Raspberry Pi" and
promises a policy-size cap later (`xTerra_organiser.txt`). `KEY_FACTS.md` gives the board as a Pi 4B and says the
"policy step must finish within 0.02 s for true 50 Hz with other onboard work". The team's summary reads: "Policy runs at
50 Hz (200 Hz loop beneath it)... inference must fit within 20 ms. There are no sim delays, and latency is not
evaluated" (conv log p. 49).

**Policy size.** "An actor of about 1M parameters is fine" (conv log p. 200). The real maximum is untested (p. 239).

**Never given.** The size cap and the Pi RAM were asked on 14 Nov, promised on 16 Nov and never supplied
(`discord_summary.txt`; conv log p. 199, 249, 253). Whether 20 ms covers inference only or includes I/O, and whether it
is a mean or a p99, is also open: questions 6 and 15 of `rpi4_questions.txt` went unanswered.

| Consumer | Value | Label | Source |
|---|---|---|---|
| Policy forward | 3.4–37 ms depending on policy (§5) | REAL | §5 |
| Non-policy Python step: observation build, history shift, action-to-target map | p50 0.939 / p99 1.390 / max 1.703 ms | REAL | `PI_OS_BUDGET_REPORT.md` §2 |
| OS wake-up jitter of a 50 Hz `time.sleep` loop | p99 0.070, max 0.107 ms | REAL | same, §1 |
| Pi wake-up + I/O (sensor packet in to reply) | 0.2–0.4 ms mean in HIL | REAL | D06 timing JSONs |
| Robot daemons: motor CAN 200 Hz, IMU 200 Hz, RC 50 Hz | emulated by `hwload.py` (D01) at 256 KiB each; their cache contention shows up inside the compute number | load MODEL, effect REAL | `latency_check.txt` |
| CAN write after the reply | 2.0 ms | MODEL (assumed) | `ops_kit/hil/runtime.py` `_model_ms_parts` |
| Wait for the next 5 ms motor frame | 2.5 ms default; 2.4–2.6 ms mean in the HIL logs | MODEL (assumed) | same |
| Team safety line | p99 × 1.40 ≤ 12 ms (`SAFE_P99_FRAC` 0.60 × 20 ms) | team rule | `latency_check.py` |

The CAN write and the motor-frame wait come after the Pi replies. They add to the action delay the robot sees, but they
do not use up the 20 ms compute tick. Both are assumptions until calibrated on the robot.

The "stock board" estimate multiplies by 1.40 = 1.17 × (1800 / 1500). The 1.17 factor (`CU_WHEEL_PENALTY`) matches the
2 Dec v1 median ratio for the same policy, 17.112 / 14.613 ms (+cpu / +cu132), taken from two runs that started at
different load averages (3.87 and 3.38). The clock factor assumes compute scales linearly with MHz. Neither factor was
checked on a second policy.

## 4. Tools and what each number contains

| Tool | Inputs | Timed window | Output |
|---|---|---|---|
| `ops_kit/rpi4/latency_check.py` | 64 random `0.3·randn` observations (seed 0); 100 warm-up calls, 2000 timed | `policy(obs)` only | p50/p99/max/mean, ×1.40 stock estimate, 12 ms gate. Daemons on with `--load-sim auto` on ARM; cu wheels test 1 thread only. |
| `hil.py runtime pi` (D06) | random observations as above; one process per thread count | policy forward | `final_threads.json`: p50, p99, scaled p99, verdict. Its `xterra_live` field reads systemd state, so it says true even when the viewer was frozen with SIGSTOP. |
| `onboard.py` tick CSV (D06) | live sensor packets | fields below | "Pi time per tick" line: median / p99 / max of wake-up, prep and compute |
| `ops_kit/runs/pi_os_budget/measure_pi_os.py` | one standing-pose observation | OS jitter, stubbed step, policy only | §6 |
| `policy_pi_bench*/bench.py` | recorded 4 × 1500 observations with x86 reference outputs; 200 warm-up calls; `reset()` per episode | `policy(obs)` under `no_grad`, in ns | back-to-back at 1 or 4 threads, paced 20 ms loop (deadline misses, wake-up jitter), parity vs x86 |
| light-matter `diag/pi_bench.py` | random observations, 1/2/4 threads, no daemons | forward | p99 × MHz / 1500 (no wheel factor) |
| `review/pi/` (`tools/bench_states.py`) | 2,975 ticks from 7 recorded traces | each gear network, back-to-back and paced | p50/p99/max per gear |
| `xfarm-cli` `pi_agent` / `pi_client` | lock-step TCP on port 7641; the laptop runs physics and waits for each reply | Pi compute ms in the reply | PASS if ≤ 1 % of steps exceed 20 ms. Network delay cannot reach the sim by construction. |

In the `onboard.py` tick CSV, `compute_ms` times the whole `OnboardController.step` (observation build, history shift,
forward pass, target map, plus any injected test delay); `over_budget` is `compute_ms > 20`. `pi_wake_ms` runs from the
kernel RX stamp to the Python read (0 without kernel stamps), `pi_prep_ms` from that read to step start, and
`pi_dwell_ms` from kernel arrival to targets sent. Compute is labelled REAL; wake-up plus prep stands in for the robot's
sensor read (UDP on the rig, CAN on the robot).

The only "Pi time per tick" outputs in the workspace are `ops_kit/runs/dhav_hy_rarl/MODEL_{A,B}_onboard_local.log`, and
both are Mac-local smoke runs (Python 3.12.13 on 127.0.0.1), not Pi numbers. No Pi tick CSV exists in the workspace. Pi
I/O survives only as `pi_io` in the Mac-side HIL JSONs (D06).

## 5. Measured Pi compute, per policy

Every row is a standalone run on the Pi. It measures REAL policy compute only and drives no simulated robot, so no RIG
part was applied to any robot. Where RIG-type load (viewer, pip, ssh) was on the board, the conditions column says so;
it can only inflate the number.

| Date (IST) | Host, wheel | Policy (sha) | Method, conditions | p50 / p99 / max ms (mean) | Ticks > 20 ms | Source |
|---|---|---|---|---|---|---|
| 2 Dec 12:2x | `xterra`, +cu132 | gear composite A `1158f90c` | v1 kit, back-to-back, 1 thread; load average 3.38 (pip); a robot-control process stopped first | 14.61 / 26.65 / 39.03 (15.71) | 328 / 6000 | v1 `results_run1_crashed.zip`; SIGILL at 2 threads |
| 2 Dec 12:40 | `xterra`, +cpu | same | back-to-back 1 / 2 / 4 threads; paced 1 thread; load average 3.87 | 17.11 / 26.55 / 32.66 (18.09); 19.67 / 32.94 / 43.14; 16.66 / 29.57 / 50.73; paced 17.17 / 26.67 / 32.93 | 829; 2318; 877; 822 misses | v1 `report.json` |
| 3 Dec 00:35 | `xterra`, +cpu, viewer frozen with SIGSTOP | bench2 A = gear composite `1158f90c` | back-to-back 1 / 4 threads; paced; load average 5.20 (pip) | 16.97 / 26.36 / 32.44 (17.98); 16.48 / 25.72 / 31.45; paced 16.99 / 26.16 / 32.42 | 851; 810; 847 misses | `policy_pi_bench2/results_from_pi/` |
| same | same | bench2 B, fast-path rewrite `6d71eb45` | same | 7.92 / 19.07 / 24.01 (10.21); 7.66 / 17.97 / 24.11; paced 7.92 / 17.90 / 22.97 | 32; 20; 21 misses | same |
| 3 Dec 01:06 | `xterra`, +cu132 | v23_s0 (hash not recorded) | TorchScript 1 / 2 / 4 threads; 50 Hz loop; NumPy, 1 thread | 3.407 / 3.524 / 3.769; 3.428 / 4.837 / 11.743; 3.529 / 3.864 / 7.324; loop 3.903 / 4.463 / 6.966; NumPy 0.600 / 0.853 / 1.406 | 0 | `rpi_latency_bench_v23_s0/RESULTS_RPI.md` |
| 3 Dec 18:06 | `xterra`, +cpu | swarming_bots R `30d4af60`; A (bit-identical rewrite); B (faster rewrite) | bench3, back-to-back 1 thread; load average 2.55 | R 6.62 / 19.18 / 38.64 (8.41); A 6.50 / 19.79 / 39.29; B 6.31 / 19.06 / 37.58; R paced 6.55 / 19.08 / 34.71 | 18; 51; 18; 11 misses | `ops_kit/runs/policy_pi_bench3/` |
| 4 Dec | `xterra`, +cu132 | finalists A (v30), B (v27); 768-512-256 MLPs, obs 600 | `latency_check`, daemons on | A 6.18 / 6.51 / 6.59 (6.19); B 6.01 / 6.32 / 6.59 (6.00) | — | `finalists_20261204/latency_check.txt` |
| 5 Dec 01:5x | `xterra`, +cu132, viewer frozen with SIGSTOP | RARL MODEL_A `18a6666a`; MODEL_B `1eab865a` | `runtime pi`, random observations, daemons on | 11.22 / 15.17; 11.41 / 15.45 | — | `dhav_hy_rarl/MODEL_*/final_threads.json` |
| 5 Dec 02:44 | `xterra`, +cu132, viewer running (`Nice=5`) | MODEL_A `18a6666a` | OS-budget anchor: one standing observation, no daemons | 5.853 / 7.173 / 7.986 (6.124); after soak 5.719 / 7.824 / 8.580 (6.080) | — | `PI_OS_BUDGET_REPORT.md` |
| 5 Dec | `xterra`, +cu132, viewer paused | V3 composite `7b07433f`; V4 `25c0ad7d` | `pi_bench.py`, no daemons, load average 0.55; then `runtime pi` with daemons | 33.38 / 36.01 / 39.30 (33.60); 33.21 / 36.47 / 72.69 (33.43); with daemons: V3 33.37 / 41.85, V4 31.96 / 32.68 | every tick | `light-matter/.../diag/out/pi_timing/` |
| 5 Dec 23:17 | `xterra`, +cu132, viewer frozen with SIGSTOP | V4_B1 `66278dd0` | `runtime pi` and `latency_check`, daemons on | 32.4 / 34.3; 32.31 / 34.15 / 35.74 (32.37) | every tick | `ops_kit/runs/hil_runtime/` |
| 6 Dec | `xterra3`, +cpu, ondemand, pinned | V4_B1_FIX, EXACT_FAST (shipped), WTX, FUSED_FF0_WTX; ROLL gear | replay of 2,975 ticks, back-to-back | 37.3 / 39.7 / 40.2; 15.1 / 16.8 / 17.7; 7.7 / 8.7 / 11.8; 5.8 / 7.4 / 10.0 | 1373; 1; 0; 0 | `review/REVIEW.md` |

**More from `review/REVIEW.md` on `xterra3`.** Worst cross-fade p50 / p99 is V4_B1_FIX 41.0 / 43.8, EXACT_FAST
18.7 / 20.9, WTX 8.8 / 9.1 and FUSED 6.8 / 8.1 ms. Paced EXACT_FAST ROLL is 16.8 / 20.2 / 20.7 ms with 14 of 1350 ticks
over 20 ms; paced runs are 3–5 ms slower at p99 (cold caches, `ondemand`). The shipped-build split is p50 21.3 = REAL
16.8 + MODEL 4.5 (CAN 2.0 + frame 2.5) + RIG 0.0, with Pi I/O not measured and no robot driven. The cause is row-major
weights: `W.t()` is strided and sends OpenBLAS down a slow path, so one 512×360 layer takes 1.30 ms against 0.16 ms
column-major (WTX, bit-identical). On V4_B1, `xterra3` took 37.2 ms where the +cu132 board took 32.4 ms; REVIEW reads
this as "Pi A likely ~15% faster" (an estimate).

**Input-dependent tails.** bench2 B has 1,892 of 6,000 ticks over 10 ms against a 7.9 ms median; bench3 R has 1,487
against 6.6 ms.

**In-loop compute from HIL (D06, reference only), with the tool's own split:**

- **3 Dec, 90 s hold at 5 m/s, policy `30d4af60`** (`hil_finish_hw/timing90.log`). Compute 15.33 / 18.10 / 28.62 ms,
  34 ticks over 20 ms. Applied mean 20.26 = REAL 15.78 + MODEL 4.48 + RIG 0.00. RIG Ethernet + Mac 0.94 / 1.62 /
  78.86 ms was measured, not applied. Slow ticks 29 (all Pi compute); dropped 0.
- **4 Dec, finalist A** (`finalists_20261204/REPORT.md`). Applied mean 12.3 = REAL 7.8 (compute ~7.4 + Pi I/O ~0.4) +
  MODEL 4.4 (CAN 2.0 + motor frame) + RIG 0.0. RIG was inside the applied time on 0 of 41 runs.
- **5 Dec 02:37, MODEL_A** (`dhav_hy_rarl/bench_both.log`). Applied mean 12.6 = REAL 8.2 (compute 7.9 + Pi I/O 0.3) +
  MODEL 4.4 (CAN 2.0 + motor frame 2.4) + RIG 0.0. RIG Ethernet + Mac p99 1.3 ms was measured, not applied; dropped 0.

No RIG part reached the simulated robot in any of these three runs.

## 6. `PI_OS_BUDGET_REPORT.md` (5 Dec 02:44–02:51 IST)

The report is in `ops_kit/runs/pi_os_budget/`, next to `measure_pi_os.py`, `pi_os_budget.json`, `run_from_terminal.sh`
and `terminal.log`. It times `MODEL_A/final.pt` (`18a6666a`, obs 60 × 6 = 360) on `xterra` with +cu132, 1 thread and
the `performance` governor.

| Test | Result |
|---|---|
| §1 OS jitter: 150 s, 7,499 ticks, `time.sleep` deadline loop | p50 −0.001, p95 0.047, p99 0.070, max 0.107 ms; worst period 20.107 ms; 0 GC collections |
| §2 Non-policy step (policy stubbed to zeros) | p50 0.939, p95 1.262, p99 1.390, max 1.703 ms (mean 0.976) |
| §3 Overruns | 0 of 7,499 for step > 15 ms, step > 20 ms, period > 35 ms and period > 40 ms |
| §4 Thermal: 150 s one-core matmul soak, then a 45 s warm loop | 53.1 °C before, 63.3 °C peak; 1800 MHz throughout; jitter p95 0.047 → 0.056 ms; step p50 0.939 → 0.949 ms |
| §6 Policy anchor: 2000 calls, `inference_mode` | before soak 5.853 / 6.950 / 7.173 / 7.986 ms (p50 / p95 / p99 / max); after soak 5.719 / 7.404 / 7.824 / 8.580 ms |

The report labels everything REAL, MODEL 0, RIG 0, and says "No RIG component was applied". That holds, since no robot
was simulated. But `xterra-live` stayed active at `Nice=5`: stopping it returned rc=1 (no passwordless sudo), so the
viewer's RIG load was on the board during the measurement.

The anchor uses one fixed standing observation, no `hwload` daemons and 1800 MHz, so it is the cheap end for this
policy. That same morning MODEL_A's in-loop compute averaged 7.9 ms, and random inputs gave 11.22 ms (§5). The gap from
5.85 ms to 11.22 ms is not isolated. One possibility is that MODEL_A's skill blending runs more networks on some
inputs; this is unverified.

## 7. Isaac `rpi4` and `rpi4+nominal` profiles

`isaac-policy-bench/core/perturb.py` sets
`RPI4 = {"action_delay_ms": (5.5, 8.5), "action_jitter_ms": 1.5, "frame_dropout": 0.0}`. The code comment cites
`PI_OS_BUDGET_REPORT.md` (5 Dec, performance governor, 1 thread).

| Profile | Action delay | Jitter | Everything else | Commit |
|---|---|---|---|---|
| `rpi4` | U(5.5, 8.5) ms from `rng(seed)` | 1.5 ms | ideal: no obs delay, no IMU delay, no dropout | `3e3396d`, 5 Dec 06:22 IST |
| `rpi4+nominal` | U(5.5, 8.5) ms from `rng(seed+1)` | 1.5 ms | the nominal draw: obs delay U(0, 10), IMU extra U(0, 5), dropout 0.01, burst 3, overrun 0.005 | `841dd7e`, 6 Dec 07:25 IST |

`core/episode.py` applies the delay in whole 1 ms physics steps: `n_delay = round((delay + U(±jitter)) / 0.001)` on
each policy step. The test only checks that the delay lies in [5.5, 8.5] ms and that the jitter is 1.5 ms. The README's
§3 documents only `ideal` and `nominal`. How 5.5–8.5 ms and 1.5 ms were chosen is not written down; the range roughly
spans the anchor's p50 (5.72–5.85) to its max (7.99–8.58).

**What the profile leaves out.** As a robot model the profile is MODEL (Mac and GPU only, RIG 0), built from REAL compute
for one policy at one standing observation. It omits the non-policy step (~0.94 ms), Pi I/O (0.2–0.4 ms) and the CAN
write plus motor frame (~4.5 ms, MODEL). For MODEL_A, the applied delay measured in HIL was 12–13 ms. For the
composites (32–37 ms compute), the profile is about 4× too small.

## 8. Claims versus measurements

| Claim | Where | What it is | Measured on the Pi |
|---|---|---|---|
| "~3–5 ms on Raspberry Pi 4" for the 768-512-256 MLP | `dark/submission/MODEL_CARD.md:23` (same text in `dark/Single_Network/submission/`); `final_benchmark_bundle/INSTRUCTIONS.md:3` for both finalists | no Pi source given; card policy `43eb9758` not timed on a Pi | same-shape finalists: 6.18 / 6.01 ms p50 and 6.51 / 6.32 ms p99 with daemons (+cu132, 1800 MHz); ~7.4 ms in-loop. v23_s0 hit 3.4 ms with no daemons, so the claim fits an idle board only. |
| "Pi 4B Inference Latency: 0.413 ms mean / 0.725 ms p99 → Pi4B_6x_p99 = 4.35 ms" | `policies/dhav_hy_rarl/MODEL_A/MODEL_CARD.md:15` (MODEL_B: 0.424 / 0.757 → 4.54) | laptop time × 6, labelled as Pi | 5.72–5.85 p50, 7.17–7.82 p99 (anchor); 11.22 / 15.17 with daemons; 7.9 in-loop |
| "about 4 ms p99 on a Raspberry Pi 4B estimate (6x)" | `swarming_bots/MODEL_CARD.md:27` | x86 0.41 / 0.66 ms × 6 | 6.62 p50 / 19.18 p99 (bench3); 15.33 / 18.10 in the 3 Dec hold |
| "~37–55 ms on a Pi 4" | `stable_mk7/combined_v1/submission/MODEL_CARD.md:35` | an estimate, labelled as one | not measured |
| Pi 4B ≈ 4× slower than a laptop core, so a 5 ms laptop budget | `xfarm/README.md:260`; conv log p. 58, 61 | stated as an assumption | paired numbers give ~15× (MODEL_A mean) to ~48× (finalists p50), ratios derived here; light-matter puts V3 at ~16× |
| "Inference takes 0.73 ms against the 20 ms budget" | conv log p. 245 | machine not stated; laptop-scale | no Pi measurement is below 3.4 ms |

The chat log and knowledge file get three things wrong. (1) Conv log p. 252 and `DHAV-Hy_project_knowledge.md` §2.6
say MODEL_A's 11.2 / 15.2 ms was measured "with the xterra-live viewer service running", but `ladder.log` /
`run_ladder.sh` froze the viewer (PID 917) with SIGSTOP for that pass; only the systemd-based `xterra_live: True` flag
says otherwise. (2) The same page gives the stack as "torch 2.15.0+cu132" without noting that three kits ran +cpu.
(3) The knowledge file calls the 3 Dec hold policy unnamed, but `timing90.log` hashes it as `30d4af60`
(`swarming_bots/final.pt`, at that time also `dark/submission/final.pt`).

## 9. Open items

- **Organiser board:** RAM, clock, governor, OS, BLAS and torch build unknown; none of the 15 `rpi4_questions.txt`
  questions has a recorded answer. The team's board has 3.7 GiB. **Size cap:** never given beyond "about 1M params is
  fine" (conv log p. 200, 239).
- **Output parity on the Pi:** bench3 R differs from its x86 reference by up to 1.88 on 75 of 6,000 steps. A equals R on
  the Pi (diff 0), so the divergence is the policy's, not the rewrite's. The gear composite matched x86 within 3.8e-6.
- **Organiser's measurement:** he asked for measured Pi runtime and discussed missed control loops (`KEY_FACTS.md`), but
  never said how he measures 20 ms.

## 10. Consequences

- **Budget status (REAL compute, team board).** The single MLPs (finalists, v23_s0) and the RARL models fit 20 ms with
  margin. bench2 B and the bench3 builds fit at the median but have p99 18–20 ms and 18–51 ticks over 20 ms. Gear
  composite A has 328–851 of 6,000 ticks over 20 ms. V3, V4 and V4_B1 miss every tick (about 32–37 ms); only the
  column-major rewrites (WTX, FUSED) get a composite under 10 ms p50.
- **Compute depends on the input.** A fixed standing observation (the anchor and the `rpi4` profile) understates
  composites and blended policies. Time on recorded traces, as bench2, bench3 and `review/pi/` do.
- **Every number is from an 1800 MHz board with an unset clock.** The stock ×1.40 factor is an assumption built from one
  policy's +cpu / +cu132 median ratio plus linear clock scaling.
- **The `rpi4` profile covers compute only, for one cheap case.** For HIL-like timing, use REAL compute + Pi I/O +
  MODEL ~4.5 ms. Composites need their own measured delay.
- **Do not use model-card Pi latencies built from laptop × 4 or × 6.** The measured ratio is 15–48×.
- **Reading run outputs.** Name boards by hostname, and never trust a Pi-side date. In a threads JSON, read
  `xterra_live: True` as "service registered", not "viewer running". `*_onboard_local.log` files are Mac runs.
- **No Pi run here put RIG delay into a simulated robot.** Board-side RIG load can only have inflated REAL numbers;
  examples are the viewer at `Nice=5` in the OS budget, pip load averages of 3.4–5.2 in v1 and bench2, and ssh noise in
  light-matter. Never count it against the policy.

## 11. Corrections to D07 membership

| Entry | Problem | Moved to |
|---|---|---|
| `ops_kit/runs/pi_os_budget/` | holds `PI_OS_BUDGET_REPORT.md`, which the isaac `rpi4` profile cites; currently under D05's `ops_kit/runs/` | add to D07 |
| `ops_kit/runs/policy_pi_bench3/` | Pi timing kit and results (swarming_bots R/A/B); under D05 `ops_kit/runs/` | add to D07 |
| `ops_kit/runs/dhav_hy_rarl/ladder.log`, `run_ladder.sh`, `MODEL_{A,B}/final_threads.json` | RARL Pi thread sweep | add to D07; the HIL benches in that folder stay in D06 |
| `ops_kit/runs/hil_runtime/`, `ops_kit/runs/finalists_20261204/latency_check.txt` | Pi-only `runtime pi` / `latency_check` results | add to D07 |
| `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/diag/out/pi_timing/`, `diag/pi_timing.sh` | outputs and driver of `pi_bench.py` | add to D07; the rest of `diag/` stays in D04 |
| `light-matter/**/diag/pi_bench.py`, `light-matter/**/review/pi/` | each glob matches one bundle; both sit inside D04 `FINAL_V3_*/diag/` and D05 `V4_B1_*/review/` | keep in D07; D04 and D05 point here for timing |
| `_whatsapp_xterra_extract/pi_bench/` | `pi_results_1203_a` / `00003906` duplicate `policy_pi_bench2`; `pi_results_1203_b` / `00003954` duplicate `policy_pi_bench3` | keep for v1 and v23_s0 (only copies); mark the rest as duplicates |
| `xfarm-cli/rpi.txt` | contains plaintext login and Wi-Fi credentials; its 8 Nov OS record is outdated | keep; flag as secret-bearing |
| `ops_kit/hil/onboard.py`, `controller.py`, `hwload.py` | define the tick fields, the thread guard and the daemon load | reference only (D06, D01) |
| `dark/submission/MODEL_CARD.md:23` | source of the "~3–5 ms on Pi 4" claim, not in any division list for timing | reference from D07; card stays with its policy |
| conv topic "not found — Pi RAM, policy size cap" | "about 1M params is fine" is in the log (p. 200, 239); the cap and the organiser's RAM were never given (p. 199, 249) | correct the topic; the team board's 3.7 GiB is in the files |
| conv topic "RARL MODEL_A under the live viewer" | the 11.2 / 15.2 ms pass had the viewer frozen with SIGSTOP; the anchor (5.85 ms) ran with it active | correct the topic |

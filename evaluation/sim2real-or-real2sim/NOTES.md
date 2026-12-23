# beta6 candidate (2026-11-27) - NOT promoted until the full suite gate passes

final.pt = search_eval/measured/bl15_c/full.pt. Same networks as beta5 (low drl999 + fast f3kd1tuned), three wrapper changes:
1. build_switch --blend-seconds 1.5 (fast->low and low->fast handoff 1.5 s instead of 0.3 s)
2. wrap_lane_h --brake-tau-cap 2.5 (wheel torque capped at 2.5 N.m while braking -> ~5 m/s^2, below the 6.7 m/s^2 pitch-over limit)
3. wrap_lane_h --stand-hold-k 0.5 (stand blend waits 0.5 s per observed cmd m/s; wheel speed under-reads ground speed in the gallop)

Build:
  LOW_DIR=search_eval/measured/low_drl999 FAST_DIR=search_eval/measured/f3kd1tuned \
    .venv_drive/bin/python scripts/build_switch.py --output search_eval/measured/bl15/final.pt --yaw-gain-scale 2.0 --blend-seconds 1.5
  .venv_drive/bin/python scripts/wrap_yawfix.py search_eval/measured/bl15/yf.pt --base-dir search_eval/measured/bl15 --clamp-aware --hide-trim \
    --filter-tau 0.10 --feed-forward 10 --kp 28 --ki 100 --max-trim 24 --low-bias -4 --fast-bias 3 --foot-gain 0.16 \
    --top-yaw-boost 0.25 0.36 --handoff-yaw-boost 0.17 --low-positive-boost 0.35
  .venv_drive/bin/python scripts/wrap_lane_h.py search_eval/measured/bl15_c/full.pt --policy search_eval/measured/bl15/yf.pt \
    --deploy release/beta5/deploy.yaml --brake-tau-cap 2.5 --stand-hold-k 0.5

Physics audit (scripts/physics_audit.py, 8 m/s full-stick dash + stop), 51 runs, 2 falls:
- near-nominal perturbations (mass -1..+1.5 kg, mu 0.75-0.95, motors 90-95%): 0/14 falls (beta5: 6/12)
- stress: passes mu 0.5-1.2, payload -2/+1/+2/+3/+10 kg, motors 80/85%, +20/+40 ms obs delay, stick 5/6/7 m/s; FALLS +4 and +5 kg
- competition wheel spec (40 N.m, 40 rad/s, 0 drive at 45) on mu 0.3-0.6 x mass -1/0/+1: 18/18 OK (beta5 falls in all real-wheel tests)
- 100 m: 16.89 s (sim wheel, mu 0.8), 16.7-17.3 s real wheel low grip; stop 3.8 m (mu 0.8) to 8.7 m (mu 0.3)
Cost vs beta5: +0.28 s on 100 m, longer stop.
Laptop single-thread inference ~10 ms/step under load (beta5 8.2 ms same load). Not yet timed on the RPi 4B.

## Promoted to beta6 (2026-11-27)
Full suite v1.2.2: gate PASS, score 63.149, robust_speed 1.6105, MRS 3.5, falls 7, self_collision 1.0 (beta5: 63.38 / 1.61 / 3.5 / 7).
Physics dash audit: 0/14 near-nominal falls, 28/28 real-wheel (40 N.m, 40 rad/s) incl. mu 0.3-1.0 and -2..+5 kg. 100 m ~16.9-17.3 s.
Run dash at full stick. Supersedes beta5.

## Latency budget (2026-11-27)
Sim audit with real wheel: extra command delay 5 ms -> 0/3 falls, +0.6 s on 100 m; 10-15 ms -> ~1/3 falls; full 20 ms obs delay -> ~1/6 falls, 100 m ~21 s.
On the Pi: read IMU/joints immediately before inference, send the command immediately, no buffering, fixed 50 Hz.

## final_fast.pt (2026-11-27)
Frozen/optimised beta6 (swarm). Same function: max action diff 4.3e-6. Real-wheel MC 5/48 falls vs final.pt 2/48 (difference is sim chaos, not behaviour; pooled ~7%).
Laptop 1 core under load: final.pt mean 11.7 / p99 21.6 ms; final_fast.pt mean 4.9 / p99 10.8 ms. Full suite on it running.
Run rpi_bench.py on the Pi; ship final_fast.pt if final.pt p99 is near 20 ms.
Full suite on final_fast.pt: gate PASS, score 63.294, robust 1.6103, MRS 3.5, falls 7, self_collision 1.0.
RECOMMENDED for the Pi: final_fast.pt (same policy, ~2.3x faster, lower control delay).

## Surface risk (2026-11-27)
Real-wheel sim, 200 random conditions (0 or 5 ms delay): friction <=0.7 -> ~2-3% falls; friction >0.7 -> ~12-13% falls; all in the stop after 100 m.

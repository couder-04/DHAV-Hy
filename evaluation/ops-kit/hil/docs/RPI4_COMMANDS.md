# RPi 4 HIL — command cheat sheet

All Mac commands assume you are in `/Users/par_04/code_playground/interiit_26/xTerra`.
Use **Terminal.app** for anything that talks to the Pi — Cursor’s shell is blocked from Local Network (`No route to host` / incomplete ARP on `en6`) — or wrap the command in `zsh ops_kit/hil/scripts/lrun.sh '<cmd>'` (a launchd job, which is not blocked).

> **Two-board farm (6 Dec 2026).** This sheet is the single board on the static cable. The farm runs two boards on
> the Mac's Internet Sharing bridge, A `192.168.2.12` and B `192.168.2.13` (`bash ops_kit/hil/hil_farm.sh find`), with
> ssh names `xterra-pi-a` / `xterra-pi-b`: [HIL_CMDS.md](../HIL_CMDS.md), "Two Pi 4s".

## Live inventory (2026-12-03)

| item | value |
|------|--------|
| SSH (mDNS) | `ssh xterra-pi` → `xterra.local`, user `xterra`, key `~/.ssh/xterra_pi` |
| SSH (cable) | `ssh xterra-pi-lan` → `10.42.0.2`, same user/key |
| HIL `--pi` | `10.42.0.2` |
| Mac USB Ethernet (`en6`) | `10.42.0.1/24` |
| Pi `eth0` | `10.42.0.2/24`, also `169.254.42.2/16` |
| Pi hostname / user | `xterra` / `xterra` |
| OS / arch | Ubuntu 26.10, `Linux xterra 7.3.0-1004-raspi aarch64` |
| RAM / cores | 3.7 GiB / 4 |
| Repo on Pi | `/home/xterra/xterra` |
| Submission policy | `/home/xterra/xterra/dark/submission/final.pt` (+ `deploy.yaml`) |
| Mac policy | `dark/submission/final.pt` |
| Env file | `~/.xterra_env` → `PATH=/home/xterra/xterra-venv/bin`, `MUJOCO_GL=egl`, `OMP_NUM_THREADS=1`, `DARK_REPO=/home/xterra/xterra/dark` |
| Python / torch | `/home/xterra/xterra-venv/bin/python` — `torch 2.15.0+cu132`, `numpy 2.5.5`, `mujoco 4.1.0` |
| Live viewer service | `xterra-live` enabled + active (tunnel: `ssh xterra-pi` then http://localhost:8080) |
| Joystick | `/dev/input/js0` present |
| `wlan0` | DOWN (HIL uses the Ethernet cable) |

Keep torch at **1 thread** (`onboard.py` default). `2.15.0+cu132` hits `Illegal instruction` at 2+ threads on this Pi 4.

---

## 0. One-time Pi setup (already done on this kit)

```bash
bash ops_kit/rpi4/mac_setup_pi.sh 10.42.0.2 xterra
bash ops_kit/rpi4/push_to_pi.sh
ssh xterra-pi-lan 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh --service'
```

Reachability check:

```bash
ping -c 2 10.42.0.2
ssh xterra-pi-lan 'hostname; . ~/.xterra_env && python -c "import torch; print(torch.__version__)"'
# expect: xterra / 2.15.0+cu132
```

---

## 1. Sync code / policy to the Pi

```bash
# code + dark/submission + ops_kit (~40 MB; safe to re-run)
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh

# also push another policy (lands under ~/xterra/policies/submission/)
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh dark/submission/final.pt

# or copy the submission by hand
ssh xterra-pi-lan 'mkdir -p ~/xterra/policies/submission'
rsync -az dark/submission/final.pt dark/submission/deploy.yaml \
  xterra-pi-lan:xterra/policies/submission/
```

---

## 2. Latency check (Pi only, no Mac physics)

```bash
ssh xterra-pi-lan '. ~/.xterra_env && python ~/xterra/ops_kit/rpi4/latency_check.py \
  ~/xterra/dark/submission/final.pt'

ssh xterra-pi-lan '. ~/.xterra_env && python ~/xterra/ops_kit/rpi4/latency_check.py \
  ~/xterra/dark/submission/final.pt --iters 200 --budget-ms 20'
```

Budget is **20 ms**. Watch median / p99 / over-budget count. On `+cu`* wheels or boosted clocks, numbers are scaled back toward stock 1500 MHz `+cpu`.

### Preferred: `hil.py runtime pi` (threads sweep + P0-06 report)

```bash
ssh xterra-pi-lan '. ~/.xterra_env && cd ~/xterra && \
  sudo systemctl stop xterra-live; \
  python ops_kit/hil/hil.py runtime pi dark/submission/final.pt \
    --with load_sim --threads-sweep 1'
```

Writes `runs/hil_runtime/<stem>_threads.json` with `policy_sha256`, `deploy_sha`, `created_at`, `chosen`.  
SAFE = p99 **&lt;** `0.60 × 20 ms`. Prefer `threads=1`. Restart live viewer later: `sudo systemctl start xterra-live`.

Before a gated full bench on the Mac (`--gate stage1_smoke`), that report must be fresh (&lt;24 h, same sha+deploy). Bypass only with `--gate off`.

---

## 3. Start the onboard computer (Pi — leave this window open)

```bash
ssh xterra-pi-lan
. ~/.xterra_env
cd ~/xterra/ops_kit/hil
python onboard.py --policy ~/xterra/dark/submission/final.pt
```

One-liner from the Mac:

```bash
ssh xterra-pi-lan '. ~/.xterra_env && cd ~/xterra/ops_kit/hil && \
  python onboard.py --policy ~/xterra/dark/submission/final.pt'
```

Expect: `listening on 0.0.0.0:47010`, then 1 Hz status once the Mac connects.

### Useful onboard flags

```bash
# idle Pi (no fake motor/IMU/RC daemons) — optimistic compute_ms
python onboard.py --policy ~/xterra/dark/submission/final.pt --load-sim off

# force the busy-robot L2 contention model
python onboard.py --policy ~/xterra/dark/submission/final.pt --load-sim hw

# USB stick on the Pi drives; Mac sends no radio
python onboard.py --policy ~/xterra/dark/submission/final.pt --js /dev/input/js0

# log every tick (compute, sensor age, temp/freq/undervolt, Pi dwell); written off the control thread,
# into /dev/shm during the run and copied to this path on exit (--log-ram off: write it on the SD card directly)
python onboard.py --policy ~/xterra/dark/submission/final.pt --log ~/xterra/runs/onboard_ticks.csv

# add the 1 Hz ping link log (*.ping.csv); off by default so no ping process runs next to the loop
python onboard.py --policy ~/xterra/dark/submission/final.pt --log ~/xterra/runs/onboard_ticks.csv --link-ping

# detached: keep stdout off the SD card too
nohup python onboard.py --policy ~/xterra/dark/submission/final.pt > /dev/shm/onboard.out 2>&1 &

# history init (imp.txt still open); auto follows deploy.yaml
python onboard.py --policy ~/xterra/dark/submission/final.pt --history-init current
python onboard.py --policy ~/xterra/dark/submission/final.pt --history-init zeros

# pin to one core / raise priority (optional)
python onboard.py --policy ~/xterra/dark/submission/final.pt --cpu 0 --rt-priority 10
```

Default: `--threads 1`, `--load-sim auto` (on when really on ARM Linux), `--js` first `/dev/input/js*` or `none`.

---

## 4. Mac body (envsuite scenarios)

List scenarios:

```bash
.mujoco-venv/bin/python ops_kit/hil/body.py --policy dark/submission/final.pt --list
```

Live window:

```bash
.mujoco-venv/bin/mjpython ops_kit/hil/body.py \
  --policy dark/submission/final.pt \
  --scenario dash_standing \
  --pi 10.42.0.2
```

Headless baseline (fair vs bench):

```bash
.mujoco-venv/bin/python ops_kit/hil/body.py \
  --policy dark/submission/final.pt \
  --scenario dash_standing \
  --pi 10.42.0.2 --headless --clock sim
```

Eval-day stack:

```bash
.mujoco-venv/bin/python ops_kit/hil/body.py \
  --policy dark/submission/final.pt \
  --scenario dash_standing \
  --realism eval --surface wet_marble \
  --pi 10.42.0.2 --headless
```

Stick on the Pi (no radio from Mac):

```bash
.mujoco-venv/bin/mjpython ops_kit/hil/body.py \
  --policy dark/submission/final.pt \
  --scenario flat_cruise --pi 10.42.0.2 --no-radio
```

Note: `--drive-model`, `--wheel-model`, `--brake-model`, `--kp-derate`, `--thermal-derate` are **s2r_hil only** (envsuite has its own torque law).

---

## 5. Mac sim2real_bench HIL (`s2r_hil.py`)

List cases / suites:

```bash
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py list --policy dark/submission/final.pti 
```

Suites: `quick`, `standard`, `stairs`, `full`, `organizer` (`ramp25_stand`, `ramp25_hold`).

### One case

```bash
# live
.mujoco-venv/bin/mjpython ops_kit/hil/s2r_hil.py run \
  --policy dark/submission/final.pt \
  --case hold_5 --profile standard \
  --pi 10.42.0.2 --view

# headless, fixed length
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py run \
  --policy dark/submission/final.pt \
  --case dash100_steer --profile standard --seed 0 \
  --clock sim --pi 10.42.0.2 \
  --log ops_kit/runs/hil/dash100_steer.npz \
  --timing ops_kit/runs/hil/dash100_steer.json
```

### Suites

```bash
# quick smoke
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite quick --profiles standard --seeds 0 \
  --pi 10.42.0.2

# full bench
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite full --profiles standard --seeds 0 \
  --pi 10.42.0.2 --out ops_kit/runs/hil_bench

# organiser 25° start-up fail mode
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite organizer --profiles standard --seeds 0 \
  --realism eval --pi 10.42.0.2

# one case from a suite
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite quick --only dash100_steer --profiles standard --seeds 0 \
  --pi 10.42.0.2

# same, with no measured timing in the loop at all: every command lands 10 ms after its sensor frame
# (A/B against the default --delay-from pi: if only the Pi-timed run fails, look at its latency breakdown)
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite quick --only dash100_steer --profiles standard --seeds 0 \
  --delay-from fixed --fixed-delay-ms 10 --pi 10.42.0.2
```

Reports land under `ops_kit/runs/hil_bench/` as `.md` + `.json`, per-tick traces in `<report>_traces/`.

---

## 6. Eval-day realism A/B (recommended)

Keep `onboard.py` running on the Pi, then on the Mac:

```bash
# A — baseline (transport + sensor profile only)
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite quick --only dash100_steer --profiles standard --seeds 0 \
  --realism off --act-lag-ms 0 \
  --pi 10.42.0.2 --out ops_kit/runs/hil_ab/off

# B — full eval stack (lag, CRR, kp/thermal derate, settle 3 s, grass, RC, …)
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite quick --only dash100_steer --profiles standard --seeds 0 \
  --realism eval \
  --pi 10.42.0.2 --out ops_kit/runs/hil_ab/eval

# isolate the 20 ms pipeline lag
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench \
  --policy dark/submission/final.pt \
  --suite quick --only dash100_steer --profiles standard --seeds 0 \
  --realism off --act-lag-ms 20 --act-jitter-ms 2 \
  --pi 10.42.0.2 --out ops_kit/runs/hil_ab/lag20
```

### Full organiser parity knobs (`s2r_hil` only)

```bash
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py run \
  --policy dark/submission/final.pt \
  --case dash100_steer --profile standard --seed 0 --clock sim \
  --realism eval \
  --drive-model p50 \
  --wheel-model official \
  --brake-model mirror \
  --constants check \
  --crr 0.116 \
  --act-lag-ms 20 --act-jitter-ms 2 \
  --kp-derate --thermal-derate \
  --surface grass \
  --pi 10.42.0.2
```

Sweep variants:

```bash
# official DC endpoints (what final eval fixes from dhav1w_constants)
--drive-model official

# thermal/battery derate assumption on the drive curve
--drive-model derated

# wheel free-spin toward ~32 rad/s
--wheel-model derated

# braking assumptions (never measured)
--brake-model plateau
--brake-model brk60

# delay drawn from training LAG_PROBS (0/20/40/60 ms)
--act-lag-mode sampled

# 25° slope without using the organizer suite
--ramp-deg 25 --case hold_5
```

---

## 6b. Debug: force a slow Pi step (overrun HW check)

**Never leave this on for a scored bench.** The Mac refuses a normal `bench`/`run` when the Pi advertises injection (handshake); pass `--allow-inject-delay` only for diagnostics.

```bash
# On the Pi — inject 30 ms every 50th tick (counted inside compute_ms / dwell_ms)
python onboard.py --policy ~/xterra/dark/submission/final.pt \
  --inject-delay-ms 30 --every 50

# On the Mac — diagnostic only
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py run \
  --policy dark/submission/final.pt --case hold_5 --secs 10 --clock sim \
  --allow-inject-delay --overrun late   # or --overrun drop
```

Restart onboard **without** `--inject-delay-ms` before any scored suite.

---

## 7. Loopback (Mac only — no Pi)

Useful for plumbing tests. Compute will be ~1 ms, not the Pi's 8–14 ms.

```bash
# terminal 1
.mujoco-venv/bin/python ops_kit/hil/onboard.py \
  --policy dark/submission/final.pt \
  --listen 127.0.0.1 --js none --log "" --load-sim off

# terminal 2
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py run \
  --policy dark/submission/final.pt \
  --case hold_5 --secs 6 --profile standard --seed 0 --clock sim \
  --realism eval --pi 127.0.0.1
```

Or free ports:

```bash
SP=47310; TP=47311
.mujoco-venv/bin/python ops_kit/hil/onboard.py --policy dark/submission/final.pt \
  --listen 127.0.0.1 --sensor-port $SP --target-port $TP --js none --log "" --load-sim off &
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py run --policy dark/submission/final.pt \
  --case hold_5 --secs 6 --clock sim --realism eval \
  --pi 127.0.0.1 --sensor-port $SP --target-port $TP
```

---

## 8. Tests (Mac)

```bash
.mujoco-venv/bin/python -m pytest ops_kit/hil/tests -q
```

On the Pi (wire + onboard only):

```bash
ssh xterra-pi-lan '. ~/.xterra_env && cd ~/xterra && \
  python -m pytest ops_kit/hil/tests/test_wire.py ops_kit/hil/tests/test_onboard_loop.py -q'
```

---

## 9. Pull logs back

```bash
rsync -az xterra-pi-lan:xterra/runs/ ops_kit/runs/pi/
ls ops_kit/runs/hil_bench/
ls ops_kit/runs/hil/
```

---

## 10. Live viewer / service (already installed)

```bash
ssh xterra-pi                 # carries LocalForward 8080 → open http://localhost:8080
ssh xterra-pi-lan 'sudo systemctl restart xterra-live'
ssh xterra-pi-lan 'journalctl -u xterra-live -n 50'
ssh xterra-pi-lan 'cat /sys/class/thermal/thermal_zone0/temp'   # milli-°C (was ~48.7 °C)
ssh xterra-pi-lan 'sudo poweroff'   # wait for green LED to stop before pulling power
```

If the picture is black / GL error:

```bash
ssh xterra-pi-lan 'sed -i s/=egl/=osmesa/ ~/.xterra_env; sudo systemctl restart xterra-live'
```

---

## Ports

| direction | port | packet |
|-----------|------|--------|
| Mac → Pi | UDP `47010` | sensors + radio |
| Pi → Mac | UDP `47011` | targets |

---

## Live cockpit (unified 13-track world)

Pi: `deploy.yaml` must sit next to `final.pt` (hashes are checked on both sides).

```bash
# Pi
python onboard.py --policy ~/xterra/policies/P/final.pt --js none

# Mac (Xbox on the Mac: stick = cmd, Y/X = next/prev track, B = restart)
.mujoco-venv/bin/mjpython ops_kit/hil/s2r_hil.py cockpit \
  --policy path/to/final.pt --profile organiser --pi 10.42.0.2
```

Sim steps only when the Pi replies (viewer open too). Network silence pauses and **resends the same tick id** (Pi
cache — no history drift). `--overrun late` (default) applies late Pi answers and shifts the next sensor;
`--overrun drop` is an optional stress test. Session log: `ops_kit/runs/hil_cockpit/<time>/` — replay with
`s2r_hil.py replay --session …`.

100+ randomised bench (full suite keeps stairs): `--suite full --profiles organiser --seeds 0,1,2,3,4` (= 105).

## What to read in the report

- **latency breakdown** (the `[hil] latency ...` block, `latency` in the JSON, the bench's "Latency per run" table):
  every part of the applied delay labelled **REAL** (measured on the Pi: compute, Pi I/O), **MODEL** (assumed robot
  hardware: CAN write, controller cycle, 5 ms motor frame, sensor age) or **RIG** (Ethernet + Mac: the robot has
  neither), slow / over-20 ms / dropped ticks put down to the part that caused them, and a verdict on whether any RIG
  part reached the simulated robot. If it did, the run understates the policy: rerun it, do not judge the policy on it.
  Per tick: `*_latency.csv`.
- **Pi** `compute_ms` **p99 /** `over_20ms` — the real robot budget
- `round_trip_ms` — compute + network (judge compute separately on Wi-Fi)
- `pi_dwell_ms` **/** `pi_timed_ticks` — sensor arrival → reply on the Pi; with `--delay-from pi` (default) this, not
  the round trip, sets the actuation delay. Mac/Ethernet never enter that delay. `pi_timed_ticks` = 0 means older
  `onboard.py`: applied delay is compute + CAN only (still no Mac RTT) — redeploy for full Pi I/O.
- `act_lag_ms` **/** `act_jitter_ms` — controller pipeline the RTT cannot see
- `stale_fraction` — physics steps on old targets
- `self_collision` — one contact fails the case under `bench`
- `kp_derate` **/** `thermal_derate` — organiser HW behaviours their sim omits
- `constants.ok` — deploy.yaml vs dhav1w_constants
- `crr` **/** `ramp` **/** `fall_deg` — rolling resistance, 25° slope, 70° cut

More detail: `ops_kit/hil/README.md`, organiser mapping: `ops_kit/hil/docs/ORGANIZER_PARITY.md`.

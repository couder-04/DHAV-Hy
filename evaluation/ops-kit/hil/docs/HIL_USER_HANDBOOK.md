# HIL user handbook

How to score a policy on the xTerra hardware-in-the-loop rig. Written 6 Dec 2026 from the live commands
(`hil.py`, `hil_farm.sh`), the scoring rules in `scoring.py`, and the case and factor contracts in
`catalog.py`, `physical_limits.py` and `factor_sets.py`.

The scored farm is **three Raspberry Pi 4 boards**, **three LAN cables** and **three USB hubs**. One board on the
static cable is the debug ladder. The day plan is the seven stages (214 scenarios) times that stage's ten physical
factor sets, plus one official closeout: **2141 jobs**.

The scenarios, the job selection system, every kept and cut case, and every physical factor are in
[sections 13–17](#13-the-scenarios-we-score). Counts below were read from `hil.py list` and `catalog.stage_membership()`
on 6 Dec 2026.

This is the operator path. It does not replace the contracts:

| If you need | Open |
|---|---|
| Every flag, world, and assumption | [HIL_MASTER.md](HIL_MASTER.md) |
| The command sheet | [../HIL_CMDS.md](../HIL_CMDS.md) |
| Cable, venv, first Pi image | [HIL_SETUP.md](HIL_SETUP.md) |
| Pi cheat sheet (one board, static cable) | [RPI4_COMMANDS.md](RPI4_COMMANDS.md) |
| The 214 scenarios, highlighted | [section 13](#13-the-scenarios-we-score) |
| How a job is chosen | [section 14](#14-the-job-selection-system) |
| Kept, removed, stress, and why | [section 15](#15-kept-removed-and-why) |
| How a mathematical case is refused | [section 16](#16-how-a-mathematical-case-is-refused) |
| Every physical factor and the 50 sets | [section 17](#17-every-physical-factor) |
| Case-selection contract | [PART_A_SELECT_TEST_CASES.md](PART_A_SELECT_TEST_CASES.md) |
| Factor-set contract (exact CLI) | [PART_B_PHYSICAL_FACTOR_SETS.md](PART_B_PHYSICAL_FACTOR_SETS.md) |
| What is still open | [DONE.md](DONE.md) |
| Fresh laptop, one Pi, Xbox cockpit | [section 12](#12-another-laptop-from-nothing-cockpit-with-an-xbox-on-the-pi) |

All Mac commands start in the `xTerra` folder:

```bash
cd ~/code_playground/interiit_26/xTerra
PY=.mujoco-venv/bin/python
```

---

## 1. What the rig is

The Raspberry Pi does only what the robot's onboard computer does. Every 20 ms, on its own clock, it takes the
newest sensor packet, builds the observation, runs the policy, and sends 16 motor targets.

The Mac is the robot's body and the world: physics, motors, noisy sensors, the pilot's command, and the viewer.
Neither side waits for the other.

```
MAC  hil.py / body                          PI  onboard.py
physics, sensors, radio                      50 Hz, own clock
  sensors + radio  ── UDP :47010 ─────────►  obs → policy → 16 targets
  newest targets   ◄─ UDP :47011 ──────────  (one torch thread)
```

A scored result needs a **real Pi 4** as the brain. A brain running on the Mac checks that the farm starts,
shards, and merges. Its pass rate is a rehearsal.

### Hardware on the bench

Each lane is one Pi, one LAN cable and one USB hub. The Mac is the body and runs one physics process per lane.

| Piece | Count | What it is |
|---|---:|---|
| Raspberry Pi 4 | **3** | Lanes A, B, C. One torch thread each. The robot's onboard computer |
| LAN cable | **3** | One cable per Pi, into that lane's hub, then the Mac's Internet Sharing bridge (`bridge100`, Mac `192.168.2.1`) |
| USB hub | **3** | One hub per cable, so three Ethernet links share the Mac |
| Mac | **1** | Physics, sensors, radio, viewer. Three lane processes, then one merged verdict |

An Xbox controller is cockpit only, and it plugs into the Pi. It is not part of a scored run.

DHCP hands out the three addresses. `bash ops_kit/hil/hil_farm.sh find` prints them as a `LANES=` line
(A → target port 47011, B → 47021, C → 47031). The one-board static cable (`10.42.0.1` ↔ `10.42.0.2`) is a
separate debug link and is not one of these three lanes.

One policy file is a TorchScript `final.pt` with `deploy.yaml` in the same directory. The relative path is the
same on the Mac and on every board, for example `policies/mine/final.pt`. Do not edit `deploy.yaml`: the plant
overrides the placeholder wheel speed in that file.

---

## 2. Before a scored run

Work through this list. A missing item makes the run a rig fault, which is exit code 3 (rerun), or a setup
error, which is exit code 2.

1. **Talk to the Pi from Terminal.app**, or wrap the command:
   `zsh ops_kit/hil/scripts/lrun.sh '<command>'`.
   macOS Local Network privacy blocks Cursor's shell (`No route to host`). Grant Local Network to
   `python@3.12` in System Settings → Privacy & Security → Local Network before a Mac→Pi run from Terminal.
2. **One torch thread.** `onboard.py` refuses `--threads` above 1 on this Pi (`torch 2.15.0+cu132` raises
   `Illegal instruction`). Spare cores are for the kernel and the simulated motor/IMU daemons (`--load-sim hw`).
3. **Stop `xterra-live`** on the board before scoring. That viewer service is extra load the robot will not have.
4. **`deploy.yaml` sits next to the `.pt`.**
5. **A fresh threads sweep** for a gated bench (same policy and deploy hashes, under 24 h old). SAFE means
   p99 compute under **12 ms** (0.60 × the 20 ms tick). The sweep runs on the Pi.
6. **Print the board addresses** if you are on Internet Sharing. They come from DHCP and move.
   `bash ops_kit/hil/hil_farm.sh find`

| Link | Address | SSH | Use |
|---|---|---|---|
| Three boards, Internet Sharing (`bridge100`, Mac `192.168.2.1`) | DHCP. Last seen A `192.168.2.12`, B `192.168.2.13`; C is whatever `find` prints | `xterra-pi-a`, `xterra-pi-b`, `xterra-pi-c` | The farm. Always `hil_farm.sh find` and export its `LANES=` line |
| One board, static cable | Pi `10.42.0.2`, Mac `10.42.0.1` | `xterra-pi-lan` | One-board ladder |
| Hotspot / mDNS | `xterra.local` | `xterra-pi` | Fallback. Noisier than the cable |

Ports: each Pi listens for sensors on UDP **47010**. The Mac listens for that lane's targets on a port of its
own: A **47011**, B **47021**, C **47031**. `find` assigns letters in IP order, up to four boards.

`hil_farm.sh` still ships with a two-lane default (`A:192.168.2.12:47011 B:192.168.2.13:47021`). A three-board
run uses the `LANES=` line `find` prints. Export it before `bringup`, `brains`, `run` and `stop`.

On the Pi: `~/.xterra_env`, repo `~/xterra`, Python `~/xterra-venv/bin/python`.

---

## 3. First time on a board

In Terminal.app. Each `mac_setup_pi.sh` asks for that board user's password once, then copies a key.

**Three boards (the farm).** Plug in all three hubs and cables first, then take the addresses from `find`.
Replace `<c-ip>` with the third address `find` prints.

```bash
.mujoco-venv/bin/python -c "import mujoco, torch, yaml, scipy; print('ok')"
bash ops_kit/hil/hil_farm.sh find
bash ops_kit/rpi4/mac_setup_pi.sh 192.168.2.12 <user> xterra-pi-a
bash ops_kit/rpi4/mac_setup_pi.sh 192.168.2.13 <user> xterra-pi-b
bash ops_kit/rpi4/mac_setup_pi.sh <c-ip> <user> xterra-pi-c
for h in xterra-pi-a xterra-pi-b xterra-pi-c; do
  PI_HOST=$h bash ops_kit/rpi4/push_to_pi.sh && ssh -t $h 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh'
done
bash ops_kit/hil/hil_farm.sh find    # export the LANES= line this prints
```

**One board on the static cable:**

```bash
bash ops_kit/rpi4/mac_setup_pi.sh 10.42.0.2 xterra
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh
ssh -t xterra-pi-lan 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh --service'
```

`setup_rpi4.sh` builds `~/xterra` and `~/xterra-venv`. Run it once per board. Later sessions only need
`push_to_pi.sh` (or `hil_farm.sh bringup`, which syncs every lane).

---

## 4. Score a new policy on one board

This is the only ordered path. Stop on FAIL (exit 1) or RERUN NEEDED (exit 3), fix the cause, and start again.
The full day plan is **2141 jobs**: 214 ladder cases × the 10 factor sets of each case's stage, one seed, plus
one official closeout. On one board that is about **12.3 h** (the dry-run prints the current estimate, about
736.8 min).

Set the policy path once. It must be relative to the xTerra folder on both machines.

```bash
P=policies/mine/final.pt
PPI=$P
PI=10.42.0.2          # or the address hil_farm.sh find printed, for a single farm board
PI_HOST=xterra-pi-lan # or xterra-pi-a
ls "$(dirname "$P")/deploy.yaml"
```

### 4.1 Optional: the file loads

On the Mac, brain and body on loopback. This checks that the policy loads. It is not a Pi result.

```bash
$PY ops_kit/hil/onboard.py --policy "$P" --listen 127.0.0.1 \
  --sensor-port 47010 --target-port 47011 --js none --log '' --duration 120 &
OPID=$!
$PY ops_kit/hil/hil.py run --policy "$P" --case hold_5 --profile off \
  --pi 127.0.0.1 --sensor-port 47010 --target-port 47011
kill $OPID 2>/dev/null; wait $OPID 2>/dev/null || true
```

`--profile off` here is a load check: no delay, no noise. It is not a readiness verdict.

### 4.2 Put the code and the policy on the board

```bash
rsync -az "$(dirname "$P")/" "$PI_HOST:xterra/$(dirname "$PPI")/"
PI_HOST=$PI_HOST bash ops_kit/rpi4/push_to_pi.sh
```

### 4.3 Threads sweep, then start the brain

On the Pi (`ssh $PI_HOST` from Terminal.app):

```bash
. ~/.xterra_env && cd ~/xterra
sudo systemctl stop xterra-live
pkill -f '[o]nboard.py' || true
python ops_kit/hil/hil.py runtime pi "$PPI" --with load_sim --threads-sweep 1
python ops_kit/hil/onboard.py --policy ~/xterra/"$PPI" --listen 0.0.0.0
```

The sweep writes `runs/hil_runtime/<stem>_threads.json` (policy hash, deploy hash, time). Leave `onboard.py`
running. It prints `listening on 0.0.0.0:47010`, then one status line per second once the Mac connects.

The `[o]nboard.py` pattern matches the brain and does not match the ssh command that contains the same text.

### 4.4 Walk the ladder

On the Mac. `--gate stage1_smoke` refuses to start a later stage without a fresh threads report. Drop the gate
only when you are debugging the rig (`--gate off`).

```bash
HIL="$PY ops_kit/hil/hil.py bench --policy $P --seeds 0 --pi $PI --gate stage1_smoke"
$HIL --suite stage1_smoke     --batch 1
$HIL --suite stage2_core      --batch 2
$HIL --suite stage3_command   --batch 3
$HIL --suite stage4_plant     --batch 4
$HIL --suite stage5_tracks    --batch 4
$HIL --suite stage6_gate6     --batch 5
$HIL --suite stage7_organiser --batch 5 --require-ob 1 --ob-pick pi_nominal
```

| Step | Suite | Cases | Jobs with that batch | What it is |
|---:|---|---:|---:|---|
| 4 | `stage1_smoke` | 7 | 70 | Cable and "is the policy alive" |
| 5 | `stage2_core` | 14 | 140 | Standard motions and ramps |
| 6 | `stage3_command` | 39 | 390 | Commands and the gate |
| 7 | `stage4_plant` | 50 | 500 | Battery and robustness |
| 8 | `stage5_tracks` | 14 | 140 | Randomised tracks and soft ground |
| 9 | `stage6_gate6` | 16 | 160 | Gate 6 |
| 10 | `stage7_organiser` | 74 | 740 + 1 official | Organiser cases, then `pi_nominal` |

Or one shot, same jobs, same gate:

```bash
$PY ops_kit/hil/hil.py bench --policy "$P" --suite ladder --seeds 0 --batch stage \
  --gate stage1_smoke --pi "$PI"
```

`--batch stage` runs each case under the ten factor sets of its own stage (214 × 10 = 2140). The official
closeout is separate (`--require-ob 1`); batch overlays are not applied to it. The rig uses `pi_nominal`.
The Mac-only official case B1 is not a Pi job.

Preview the job list and the wall-time estimate without a Pi:

```bash
$PY ops_kit/hil/hil.py bench --policy "$P" --suite ladder --seeds 0 --batch stage --dry-run
$PY ops_kit/hil/hil.py runtime estimate --suite ladder --seeds 0 --batch stage
```

Reports land in `ops_kit/runs/hil_bench/`. The process exit code is the verdict (section 7).

---

## 5. The same ladder on three boards

One lane is one Mac physics process plus one Pi brain. Three boards split the bench into three shards and merge
them into **one** verdict. About **4.1 h** instead of 12.3 h (the dry-run's 736.8 min divided by three). Two
boards, if a lane is down, are about **6.1 h**. The pass rate is the merged bench.

`<policy>` is the same relative path as `$P` above. Export the `LANES=` line from `find` so lane C is included.
The script's built-in default is only A and B.

```bash
bash ops_kit/hil/hil_farm.sh find
export LANES="A:<a-ip>:47011 B:<b-ip>:47021 C:<c-ip>:47031"   # the line find printed
bash ops_kit/hil/hil_farm.sh bringup "$P"          # rsync, stop xterra-live, threads sweep, each board
bash ops_kit/hil/hil_farm.sh brains  "$P"          # one onboard.py per board, 1 torch thread
bash ops_kit/hil/hil_farm.sh run     "$P" ladder 0 stage
bash ops_kit/hil/hil_farm.sh stop
```

From Cursor's shell, wrap each line:

```bash
zsh ops_kit/hil/scripts/lrun.sh 'bash ops_kit/hil/hil_farm.sh find'
```

`run` runs the smoke gate once on lane 0, then one shard per lane (`--shard k/3`), then merges. It exits 2
if a lane has no brain within 60 s (`BRAIN_WAIT_S`). The exit code after a finished merge is the merged verdict.

Outputs: `runs/hil_farm/<stamp>/laneA`, `laneB`, `laneC`, and `merged/report.md`.

By hand, the same split is `hil.py bench … --shard k/3 --out <dir>/lane<k>` on each lane, then:

```bash
$PY ops_kit/hil/hil.py merge \
  runs/hil_farm/<stamp>/laneA runs/hil_farm/<stamp>/laneB runs/hil_farm/<stamp>/laneC \
  --out runs/hil_farm/<stamp>/merged
```

A missing lane is refused. `--partial` merges what exists and returns RERUN NEEDED.

**Rehearse the farm without boards** (checks sharding, ports, merge, and exit codes):

```bash
export LANES="A:127.0.0.1:47111:47110 B:127.0.0.1:47121:47120" GATE=off
bash ops_kit/hil/hil_farm.sh brains "$P"
bash ops_kit/hil/hil_farm.sh run "$P" stage1_smoke 0 none
bash ops_kit/hil/hil_farm.sh stop
unset LANES GATE
```

`brains`, `run`, and `stop` each read `LANES`, so it has to be exported. Two local brains on this Mac were not
starved (stage1_smoke, REAL about 1.3 ms mean, slow ticks from compute, RIG did not reach the robot). Three
local brains were starved. Either way the pass rate is not a policy result: the brain time is this Mac's, and
it is applied to the simulated robot.

---

## 6. Other things you will actually do

```bash
# what can be scored
$PY ops_kit/hil/hil.py list
$PY ops_kit/hil/hil.py list --removed     # 48 removed, 65 stress, 31 unscored — section 15
$PY ops_kit/hil/hil.py list --limits      # physical_limits.py, with sources

# one case, after onboard.py is listening
$PY ops_kit/hil/hil.py run --policy "$P" --case hold_5 --pi "$PI"

# wall time for a short suite
$PY ops_kit/hil/hil.py runtime estimate --suite stage1_smoke --seeds 0

# latency after a bench
$PY ops_kit/hil/hil.py runtime run --from ops_kit/runs/hil_bench/<stem>.json

# live stick, viewer (mjpython, not python)
.mujoco-venv/bin/mjpython ops_kit/hil/hil.py cockpit \
  --policy "$P" --extra-tracks --terra --pi "$PI"

# does this rig match the organisers' package? zero delay, zero noise
$PY ops_kit/hil/scripts/official_parity.py --policy "$P" --pi "$PI" --world '{"slope_deg": 10}'
```

| Suite | Cases | World |
|---|---:|---|
| `stage1_smoke` … `stage7_organiser` | 7, 14, 39, 50, 14, 16, 74 | the ladder, drive world |
| `ladder` | 214 | stages 1–7 |
| `everything` | 222 | ladder plus the cases that sit outside it |
| `es` / `es-quick` | 157 / 15 | envsuite |
| `ob-realistic` / `ob-quick` / `ob-edges` | 25 / 20 / 25 | official package, Pi path |
| `full` / `quick` | 21 / 4 | older drive suites |
| `stress` / `ob-stress` | 55 / 9 | diagnostic only; needs `--allow-stress` |

Cockpit keys: stick drives; Y / X change track; B restarts the lane; F6 cycles the camera; F7 cycles the
realism preset at the next restart; Esc quits.

Useful bench flags:

| Flag | When |
|---|---|
| `--with NAME=V` / `--without NAME` | one factor. Refused (exit 2) when the value is outside `physical_limits.py`, unless `--allow-stress` |
| `--set N` | one named factor set, 1–50 |
| `--randomize N --master-seed S` | Sobol samples after the fixed suite. The Wilson gate applies only when N ≥ 16 |
| `--budget-min M` | a seeded subset that fits about M minutes |
| `--realism eval` | eval-day stack (ground, radio, sensor chain). Adds an 18 ± 6 ms radio delay nobody has measured: pessimistic, not a calibration. Off in the cockpit by default. The 20 ms command-to-motor minimum applies with or without it |
| `--act-lag-ms X` | controller lag. Raised so a command never reaches the motor sooner than 20 ms after the Pi sends it (CAN 2 + motor frame 2.5 + lag 15.5 by default); a larger value is kept |
| `--delay-from pi` | default. Applied delay is the Pi's own time plus the motor model |
| `--delay-from fixed --fixed-delay-ms 10` | "does it fail with no rig timing in the loop?" |
| `--rig-mode subtract` | default. Ethernet round trip is measured and not applied |

`s2r_hil.py` and `body.py` still run. Use `hil.py` for suites, stages, the official world, factors, and the farm.

---

## 7. How to read the verdict

The exit code of `hil.py bench`, `hil.py merge`, the smoke gate, and `hil_farm.sh run` is the verdict.

| Exit | Verdict | What you do |
|---:|---|---|
| 0 | PASS, or NOT SCORED | Keep going, or there was nothing to score |
| 1 | FAIL | The policy missed the bar. Read the failing rows |
| 3 | RERUN NEEDED | The harness, the link, or rig timing. Do not treat it as a policy failure |
| 2 | Usage or lane error | The command, a missing brain, or a factor outside limits |

A scored row passes when the case's own scorer passes, the run is HIL-valid (command source, handshake, no rig
latency applied), there is no self-collision, and — in the drive world and envsuite — no joint sits above 80 %
of the torque that motor can give at that speed for more than 0.1 s. The official world shows that torque
check and does not apply it: its verdict is the organisers' package. `pass_std2` is the same row without the
torque rule, so you can see when the torque rule is what changed the result.

The bench then aggregates:

- Fixed cases need a pass rate of at least **0.90**. Stairs and drops are left out of that rate.
- Random cases are gated only when there are at least **16** of them: the lower Wilson bound (95 %) must be at
  least **0.80**. Fewer than 16 is reported and does not decide the verdict.
- A harness ERROR, a rig fault, or any row where rig latency reached the robot is left out of the rate. Enough
  of those (more than 3, or more than 5 % of the jobs) makes the bench RERUN NEEDED.

Open `ops_kit/runs/hil_bench/<stem>.md` (or `runs/hil_farm/<stamp>/merged/report.md`).

| Field | Read it as |
|---|---|
| `pass` / `pass_std2` | this row, with and without the torque-dwell rule |
| `status` ERROR | void. Rerun. Never a policy fail |
| `stairs` / unscored | ran and reported. Out of the pass rate (31 cases: stairs and drops) |
| Plant line | `P50` and wheel no-load **34 rad/s**. Rolling ceiling 34 × 0.086 = **2.92 m/s**. Commands of 5, 7, and 11 m/s stay; above no-load the wheel law brakes and speed has to come from the legs |
| `compute_ms`, ticks over 20 ms | policy time on the Pi. The robot's budget is 20 ms. This is the number that matters on the real robot |
| `pi_dwell_ms` | sensor packet arrives on the Pi → targets leave. With `--delay-from pi` this, not the Ethernet round trip, sets the actuation delay |
| round trip | Mac send → Mac receive. Includes Ethernet. The robot has no Ethernet in this path |
| stale targets | physics steps that kept the previous command because the Pi was late or a packet was lost. The motor drivers would do the same |
| self-collision | one contact between two non-world bodies fails the case |
| termination | `timeout` or `completed` means it survived. Also distance, max tilt, progress (mean forward speed ÷ command) |

Standstill is distance crept, at most **0.25 m**, not "speed stayed non-negative".

A slope is tilted gravity over a floor the robot stands on. The IMU reads the slope, a fall is measured from
gravity, and no patch is slicker than 1.3 × tan(slope).

---

## 8. How to read latency

Every latency line is three parts. Say which is which.

- **REAL** — measured on the Pi, and the robot has it too: policy compute, and Pi wake-up plus I/O (sensor
  packet in → reply out).
- **MODEL** — robot hardware this rig cannot measure, used until it is calibrated on the robot: CAN write
  (`--bus-delay-ms`, default 2 ms), the wait for the next 5 ms motor frame, actuation lag (`--act-lag-ms`), a
  fixed delay (`--delay-from fixed`), and the profile's sensor age (`obs_delay_ms`). Compulsory in every mode:
  a command reaches the motor no sooner than 20 ms after the Pi sends it, so the actuation lag is raised to
  make CAN write + motor frame + lag at least 20 ms (15.5 ms of lag by default). The profile's sensor age is
  clipped to what the 30 ms cap leaves (10 ms at the minimum). The 30 ms cap is the team's, matching the
  policy's trained delay range. The organisers set none: `imp.txt` line 42 says "no sim delays, and latency
  is not evaluated".
- **RIG** — only this bench has it: the Ethernet hop and Mac scheduling (round trip minus Pi time), Mac physics
  stalls, SD-card logging, a ping process, wall-clock mode. Default `--rig-mode subtract` measures RIG and does
  not apply it.

If any RIG part reached the simulated robot, the run understates the policy. Rerun it before judging the
policy. Do not count that run against the policy.

Where the numbers are (use these; do not recompute them by hand):

| Command | Where |
|---|---|
| `hil.py bench` | the `latency:` line under each run, and the "Latency per run" table; per-tick traces in `<stem>_traces/` |
| `s2r_hil.py run` | the `[hil] latency` block, `latency` in the `--timing` JSON, `*_latency.csv` |
| `body.py` | the `[body] latency` block, `report.json` `pi.latency`, `latency.csv` |
| `onboard.py` | the "Pi time per tick" line; tick CSV `compute_ms`, `pi_wake_ms`, `pi_prep_ms` |

Shape:

```
applied mean 25.9 ms = REAL 6.1 (compute 5.5 + Pi I/O 0.6) + MODEL 19.8 (CAN 2.0 + motor frame 2.3 + controller 15.5) + RIG 0.0
RIG Ethernet + Mac p99 3.2 ms: measured, not applied. Slow ticks 3 (Pi compute 3, rig 0); dropped 0.
```

A Mac-brain rehearsal from 5 Dec, before the 20 ms minimum, labelled so it is not read as a Pi:

```
drive stage1_smoke: applied mean 5.3 ms = REAL 0.8 + MODEL 4.5 + RIG 0.0; RIG reached robot: no
```

REAL there is the Mac's compute, not a Pi 4. A policy's own Pi time (one measured policy was about 33 ms p50
against the 20 ms tick) is a result about that policy.

`--log-ram auto` (the default) writes the Pi tick CSV to `/dev/shm` during the run and copies it at the end.
An SD-card write in the control thread has blocked for seconds and becomes actuation delay. If `onboard.py` is
detached, send its stdout to `/dev/shm` as well.

---

## 9. What counts as a readiness result

A readiness verdict is a Pi-brain bench of a scored suite (`ladder`, a stage, `es*`, `ob-realistic` / `ob-quick`
/ `ob-edges`), with the threads gate fresh, `xterra-live` stopped, RIG not applied, and exit 0 or 1.

These runs are real and useful, and they are not that verdict:

| Run | Why it stays out of the verdict |
|---|---|
| `stress`, `ob-stress` (`--allow-stress`) | Outside the physical limits. The report says STRESS / DIAGNOSTIC |
| `--profile off` or `neutral` | No delay, no noise, no parameter error |
| Stairs and drops (31 cases) | Reported, left out of the pass rate |
| Mac farm rehearsal (`LANES` on `127.0.0.1`) | Brain time is the Mac's and it reaches the robot, so the pass rate understates a Pi |
| `runtime estimate`, `--dry-run` | No robot, no policy execution |
| Official torque-dwell line | Shown. The package verdict does not include it |

MODEL delays (CAN 2 ms, motor-frame wait, actuation lag, sensor age), the leg-braking curve (default `mirror`),
and soft-ground (`terra`) parameters are assumptions until they are measured on the robot. Say so when you
quote a latency that includes them.

---

## 10. When a run will not start

| What you see | What to do |
|---|---|
| `No route to host`, empty ARP | Terminal.app, or `scripts/lrun.sh`. Grant Local Network to `python@3.12` |
| `listening` never appears | `ssh` the board, `. ~/.xterra_env`, confirm the `.pt` path, look at the first lines (TorchScript warmup is about a second per call) |
| Farm `run` exits 2 immediately | A lane has no brain. `hil_farm.sh brains` first; wait until each board prints `listening`. `BRAIN_WAIT_S` defaults to 60 |
| `Illegal instruction` on the Pi | Torch threads above 1. Leave the default (`--threads 1`) |
| Bench refuses: threads / gate | Rerun `runtime pi … --threads-sweep 1` for this policy. The report must match the policy and deploy hashes and be under 24 h old, or pass `--gate off` while debugging |
| Exit 2 on `--with` | The value is outside `hil.py list --limits`. That combination is a stress run (`--allow-stress`), not a stage |
| `pi_timed_ticks = 0` | The board is running an older `onboard.py`. `push_to_pi.sh` (or `bringup`) and restart the brain |
| Merge refuses a lane | That lane did not finish. Rerun it, or `--partial` (the result is RERUN NEEDED) |
| Physics far behind real time | The Mac stalled. That is rig time. In sim-clock mode it is not applied; if the report says RIG reached the robot, rerun |
| Tick times jump by tens of ms on the Pi | A log or print is hitting the SD card. Keep `--log-ram auto` and put detached stdout on `/dev/shm` |
| Addresses in the handbook do not ping | `hil_farm.sh find` and use the `LANES=` line it prints |

Stop a brain with Ctrl-C in its window, or `pkill -f '[o]nboard.py'` on that board. Stop the farm with
`bash ops_kit/hil/hil_farm.sh stop`.

---

## 11. A short session, copy-paste

One board, smoke only, after section 3 has been done once. Replace the policy path.

```bash
cd ~/code_playground/interiit_26/xTerra
PY=.mujoco-venv/bin/python
P=dark/submission/final.pt
PI=10.42.0.2
PI_HOST=xterra-pi-lan

rsync -az "$(dirname "$P")/" "$PI_HOST:xterra/$(dirname "$P")/"
PI_HOST=$PI_HOST bash ops_kit/rpi4/push_to_pi.sh
# on the Pi, Terminal.app:
#   . ~/.xterra_env && cd ~/xterra && sudo systemctl stop xterra-live
#   python ops_kit/hil/hil.py runtime pi "$P" --with load_sim --threads-sweep 1
#   python ops_kit/hil/onboard.py --policy ~/xterra/"$P" --listen 0.0.0.0
$PY ops_kit/hil/hil.py bench --policy "$P" --suite stage1_smoke --seeds 0 \
  --batch 1 --gate stage1_smoke --pi "$PI"
echo "exit $?"    # 0 pass, 1 fail, 3 rerun, 2 usage
```

Three boards, full ladder, after all three boards have keys and `setup_rpi4.sh`. Export the `LANES=` line
`find` prints (the script default is two lanes).

```bash
bash ops_kit/hil/hil_farm.sh find
export LANES="…"                       # the line find just printed, three lanes
bash ops_kit/hil/hil_farm.sh bringup "$P"
bash ops_kit/hil/hil_farm.sh brains  "$P"
bash ops_kit/hil/hil_farm.sh run     "$P" ladder 0 stage
echo "exit $?"
bash ops_kit/hil/hil_farm.sh stop
```

---

## 12. Another laptop, from nothing, cockpit with an Xbox on the Pi

The laptop is the body and the window. One Pi 4 is the brain. Plug the Xbox controller into the **Pi**, not the
laptop. A Mac has no `/dev/input/js*`, so cockpit sends stick mode and the Pi reads `/dev/input/js0`. Left stick
is forward and strafe, right stick is turn. Y / X change track, B restarts the lane. On the laptop keyboard,
F6 cycles the camera, F7 queues the next preset, Esc quits.

This is one board. It is not the three-board farm.

**1. Clone.** The folder name `xTerra` is yours; the repos have to be siblings inside it.

```bash
mkdir -p ~/xTerra && cd ~/xTerra
git clone https://github.com/energy-dust/ops_kit.git
git clone https://github.com/energy-dust/sim2real-bench.git
git clone https://github.com/energy-dust/sim2real_env.git sim2real_bench
ln -s sim2real_bench sim2real_env
git clone https://github.com/energy-dust/dark.git
```

`dark` holds the robot model, `copykit`, and `dark/submission/final.pt` with its `deploy.yaml`.

**2. Python.** The venv is not in git. `mjpython` comes with the MuJoCo package and is what opens the window on a Mac.

```bash
cd ~/xTerra
python3.12 -m venv .mujoco-venv
.mujoco-venv/bin/pip install -U pip
.mujoco-venv/bin/pip install mujoco torch pyyaml scipy numpy
.mujoco-venv/bin/python -c "import mujoco, torch, yaml, scipy; print('ok')"
```

**3. One Pi, once.** Share the laptop's network (Internet Sharing, bridge `192.168.2.1`) or use the static
cable (`10.42.0.1` on the laptop, `10.42.0.2` on the Pi). Grant Local Network to `python@3.12`, and run this
in Terminal.app. `<user>` is the user set in the Pi imager (`ubuntu` on Ubuntu Server).

```bash
cd ~/xTerra
bash ops_kit/hil/hil_farm.sh find          # prints the Pi address
bash ops_kit/rpi4/mac_setup_pi.sh <pi-ip> <user> xterra-pi-a
PI_HOST=xterra-pi-a bash ops_kit/rpi4/push_to_pi.sh
ssh -t xterra-pi-a 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh'
```

Plug the Xbox into the Pi, then check the device node:

```bash
ssh xterra-pi-a 'ls -l /dev/input/js0'
```

If that file is missing, `sudo modprobe joydev` on the Pi and plug the controller in again. `setup_rpi4.sh`
loads `joydev` at boot.

**4. Every cockpit session.** Two terminals, both starting from `~/xTerra` on the laptop. Start the brain first
and wait for `listening`. Do not pass `--js none`: that turns the controller off.

```bash
ssh xterra-pi-a
. ~/.xterra_env && cd ~/xterra
sudo systemctl stop xterra-live 2>/dev/null || true
pkill -f '[o]nboard.py' 2>/dev/null || true
python ops_kit/hil/onboard.py --policy ~/xterra/dark/submission/final.pt --listen 0.0.0.0
```

```bash
cd ~/xTerra
.mujoco-venv/bin/mjpython ops_kit/hil/hil.py cockpit \
  --policy dark/submission/final.pt \
  --extra-tracks --terra \
  --pi <pi-ip>
```

This is the closest estimate of the robot: the Pi's own time (REAL), then 20 ms from command to motor (MODEL:
CAN write 2 ms + the 200 Hz motor frame about 2.5 ms + controller 15.5 ms), and the `organiser` profile's
sensor age of 2–8 ms (MODEL). The window prints `command to motor ≈ 20 ms` at start. Add `--realism eval`
only for a pessimistic drive: it adds an 18 ± 6 ms radio delay that nobody has measured on the robot.

The first lines of the window should include `using USB stick on the Pi`. Esc closes the window. Then Ctrl-C
the brain, or `pkill -f '[o]nboard.py'` on the Pi.

---

## 13. The scenarios we score

Seven stages, disjoint. A case sits in one stage. The same `(case, factor set)` is never run twice. Toughness
follows catalog order: stage 2 still holds the temple runs and the 25° ramps, which take longer than some stage 3
flats.

**214 scenarios × 10 factor sets = 2140 jobs, plus `official_min_1` = 2141.** On one board that is about 12.3 h
(736.8 min). On the three-board farm it is about 4.1 h.

| # | Suite | Scenarios | Batch | Jobs | Wall, 1 board | What it is |
|---:|---|---:|---:|---:|---:|---|
| **1** | `stage1_smoke` | **7** | 1 | 70 | 37.4 min | Cable, and is the policy alive. Also the gate for every later stage |
| **2** | `stage2_core` | **14** | 2 | 140 | 86.8 min | The rest of `std`, plus the HIL ramps |
| **3** | `stage3_command` | **39** | 3 | 390 | 93.0 min | Stick sweep, two diag holds, 13 gate-only commands |
| **4** | `stage4_plant` | **50** | 4 | 500 | 135.1 min | Battery and robustness, on known tracks |
| **5** | `stage5_tracks` | **14** | 4 | 140 | 176.9 min | Random tracks and soft ground. Always `--extra-tracks --terra` |
| **6** | `stage6_gate6` | **16** | 5 | 160 | 27.6 min | Gate 6, realistic and combined only |
| **7** | `stage7_organiser` | **74** | 5 | 740 | 180.0 min | Organiser bench. Official is a separate 1-job closeout |
| | **ladder** | **214** | `stage` | **2140** | **736.8 min** | |
| 7b | `official_min_1` | 1 | none | **1** | | `pi_nominal`. No batch overlays |

```
minutes on one board
stage1  ██████████                          37.4
stage2  ███████████████████████             86.8
stage3  █████████████████████████           93.0
stage4  ████████████████████████████████████  135.1
stage5  ███████████████████████████████████████████████  176.9
stage6  ███████                             27.6
stage7  ████████████████████████████████████████████████  180.0
```

Stages 5 and 7 take the day. Stage 6 is the shortest. Duration follows episode length, and the stage number is
the order you run them.

Track flags: stages 1–4 and 7 use the default tracks. Stages 5 and 6 pass `--extra-tracks --terra` (rand 01–10,
terra 25–28, and gate-6 grounds on tracks 13, 14 and 25).

Eight of the 214 run and are reported, and they stay out of the pass rate (stairs and drops above the 10 cm
obstacle spec): `std/obstacles_15`, `std/temple_{1,2,24,3}`, `bat/obst_1.5`, `bat/temple_2.4`, `om/rw_stairs8_vx1`.

### Stage 1 — smoke (7)

`std/hold_5` `std/dash100` `std/dash100_steer` `std/regear_7` `std/hold_7` `std/push_5` `std/rough_6`

### Stage 2 — core (14)

`std/pitch_full` `std/rough_full` `std/roll_flat_2` `std/roll_rough_2` `std/turn_5` `std/spin` `std/hip_push_5`
`std/obstacles_15` `std/temple_1` `std/temple_2` `std/temple_24` `std/temple_3` `std/ramp25_stand` `std/ramp25_hold`

`ramp25_stand` is judged by distance crept, at most 0.25 m.

### Stage 3 — command (39)

The stick sweep and the two holds are the `std/` copies. The `env/` copies of the same runs are removed (section 15).

| Group | N | Cases |
|---|---:|---|
| forward / back | 10 | `std/ev_vx_+0` `+0.5` `+1` `+1.5` `+2` `+2.5` `+3` `-0.5` `-1` `-2` |
| strafe | 6 | `std/ev_vy_+0.5` `+1` `+1.5` `-0.5` `-1` `-1.5` |
| yaw | 8 | `std/ev_wz_+0.5` `+1` `+1.5` `+2` `-0.5` `-1` `-1.5` `-2` |
| diag holds | 2 | `std/hold_5_t0` `std/hold_5_nosteer` |
| gate only | 13 | `gate/brake_full` `hands_off_{5,7,9}` `hip_push_6` `peak_full` `push_2` `roll_flat_{1,3}` `roll_rough_{1,3}` `turn_{2,8}` |

The 24 `ev_*` runs are scored on survival (no fall).

### Stage 4 — plant (50)

Known tracks only, so a soft-ground failure does not bury a plant result.

| Catalog | N | Cases |
|---|---:|---|
| `bat` | 25 | `brake_{4,7,9,9half}` `cot_{1,2,3,5}` `field_{4,9}` `hills_{4,9}` `obst_1.5` `pitch_{6,9}` `push_{0,2,2r,9}` `rough_{2,4,9}` `temple_2.4` `wash_{4,9}` |
| `rob` | 25 | payload `kg{0,5,10}` and `cmd1.5_kg10`; CoM `x±0.07`, `y±0.07`, and the two diagonals; friction `mu{0.4,0.6,0.8,1,1.2}` at cmd 1 and `mu{0.6,1}` at cmd 1.5; push `f{50,100,150,200,250}` at cmd 1, `f{150,250}` at cmd 1.5, `dur0.05_f250` |

### Stage 5 — tracks (14)

`env/rand_01` … `env/rand_10` (tracks 15–24). `terra/soft_turf` `terra/wet_grass` `terra/dry_sand` `terra/mud`
(tracks 25–28).

### Stage 6 — gate 6 (16)

| Group | N | Grid |
|---|---:|---|
| launch, realistic | 4 | `g6/L_realistic_flat_cmd{4,6,9,11}` |
| s2r, combined | 12 | `g6/S_combined_{flat,rough,ramp15_up,ramp25_up,soft_ground,small_bumps}` × 2 (command, seed) |

Ground to track: flat 0, rough 2, ramp15 13, ramp25 14, small bumps 10, soft ground 25.

### Stage 7 — organiser (74)

| Group | N | Cases |
|---|---:|---|
| flat | 17 | `om/om_flat_vx+0` … `vx+11`, `vx-1`, `vy±0.5`, `wz±1` |
| push | 2 | `om/om_push150_vx5_L` `om/om_push150_vx5_R` |
| ramp | 8 | `om/om_ramp15` and `om_ramp25` × `vx{+0,+6,+11,-1}` |
| payload | 7 | `om/om_pay10_vx{+0,+3,+4,+5,+6,+8,+9}` |
| ps push | 6 | `om/ps_push250_{stand,vx3,vx6}_{L,R}` |
| ps payload | 12 | `om/ps_pay10_{compp14,commm14,compm14,commp14}_vx{+0,+3,+6}` |
| terrain | 2 | `om/ps_uneven5_vx+2` `om/ps_uneven5_vx+4` |
| yaw | 5 | `om/ps_yaw_vx+3_wz±0.5` `vx+6_wz±0.5` `vxfull_wz+0.3` |
| friction | 3 | `om/ps_mu{0.4,0.6,1.0}_vx6` |
| dash | 6 | `om/dash_full` `dash_vx6` `dash_full_mu0.5` `dash_full_pay10` `dash_full_pay10_ps` `dash_full_uneven5` |
| real world | 6 | `om/rw_ramp10_down_vx3` `rw_ramp15_down_vx0` `rw_cross8_vx6` `rw_ramp15_pay10_vx0` `rw_mu0.3_vxfull` `rw_stairs8_vx1` |

### Closeout

`official_min_1` is `ob` tag `pi_nominal`. One job, no batch, no Sobol draw. Official package timing fields are
stripped. Batch 5 does not land on it. Run it with `--require-ob 1 --ob-pick pi_nominal`.

---

## 14. The job selection system

Part A chooses the scenario. Part B chooses the robot and the world. A job is the pair.

```
resolved job = case spec  ⊕  the overlays that case allows  ⊕  an optional valid Sobol draw
```

The case spec is never edited. A named factor set is never pasted whole onto a case that already owns its own
payload, push, ramp or friction (`rob`, `om`, `ob`).

### Who chooses what

```
① --suite                 ordered case ids          manual
② --budget-min M          a seeded subset by time   auto
③ --require-ob / --ob-pick  official ids            manual
④ --seeds × --profiles    replications              manual (a case pin wins)
⑤ --randomize N           N extra valid draws       auto; factors from Part B
⑥ --gate stage1_smoke     smoke first, then stop    manual
⑦ --shard k/3             this farm lane's jobs     the farm
```

| Flag | What the job gets |
|---|---|
| `--batch 1` … `5` | all ten sets of that batch |
| `--batch stage` | each case gets the ten sets of its own stage. Ladder: 214 × 10 = 2140, none of them stress |
| `--set N` | one named set, 1–50 |
| neither | the case alone, no factor set |

### Precedence, frozen

1. The case spec: its payload, push, ramp, friction, surface, official world.
2. `--with NAME=V`, last one wins.
3. The named batch, `--set`, `--realism`, `--profile`.
4. A Sobol draw fills only what is still unpinned.
5. Defaults (`motor_strength_global` 1.0, `supply_voltage` 1.0, wheel no-load 34 rad/s).

Build order matches that list, then the resolved values are checked, then `job.json` is written. A factor the
world does not model is stored under `not_applied`. The `execution` block (policy hash, threads, ports, delay
source) is what the handshake checks, so a job cannot run on the wrong Pi.

`--randomize` is a separate fuzz night. The ladder does not use it. The Wilson gate applies only when there are
at least 16 random cases.

---

## 15. Kept, removed, and why

`hil.py list --removed` prints every row. Three buckets, plus the eight gate copies the ladder skips because
`std/` already has them.

| Bucket | N | In a readiness verdict? |
|---|---:|---|
| **Selected** — the ladder | **214** | yes (8 stairs/drops are reported and left out of the rate) |
| **Removed** — not a physical robot, or a second copy | **48** | no. Not runnable |
| **Stress** — outside `physical_limits.py` | **64** | no. `--allow-stress` only, report says STRESS / DIAGNOSTIC |
| **Unscored** — stairs and drops | **31** | run and reported, in no pass rate (8 of them are inside the 214) |
| **Ladder skip** — `gate/` twin of a `std/` case | **8** | the `std/` copy is the one that is scored |

Suite `everything` is **222** realistic drive cases. The ladder drops the 8 `gate/` twins and is **214**.
`hil.py list --removed` on 6 Dec is **48 removed** and **65 stress**: 26 of the 48 are the `env/` twins of `std/`
cases, and the other 22 are the ideal gate-6 rows and the duplicates below. Stress is 41 drive + 15 envsuite + 9
official. Envsuite scores 157. Official scores 25.

### Removed (48) — one line each

| N | Cases | Why |
|---:|---|---|
| 4 | `g6/L_ideal_flat_cmd{4,6,9,11}` | Profile `neutral`: no delay spread, no sensor noise, no parameter error. A mathematical robot |
| 26 | `env/ev_vx_*` (10), `env/ev_vy_*` (6), `env/ev_wz_*` (8), `env/hold_5_t0`, `env/hold_5_nosteer` | Duplicate of the `std/` copy (same world, command and scorer). Stage 3 runs `std/` |
| 12 | `es/stress_{cmd_delay,drop,friction,kp,kt,obs_delay,obstacle,payload_mass,push,rolling,slope,voltage}` at the zero or one level | Duplicate of `es/top_speed_fine:vxp2_00` |
| 1 | `es/stress_payload_com:payload_com_p0_00_p0_00_p0_07` | Duplicate of `es/stress_payload_mass:payload_mass_p10_00` |
| 1 | `om/dash_vx11` | Duplicate of `om/dash_full` |
| 2 | `om/ps_uneven10_vx+2`, `om/ps_uneven10_vx+4` | Duplicate of `om/ps_uneven5_vx+{2,4}` |
| 1 | `rob/com_kg10_x+0.00_y+0.00` | Duplicate of `rob/payload_cmd1_kg10` |
| 1 | `rob/push_dur0.1_f250` | Duplicate of `rob/push_f250_cmd1` |

### Stress (64) — one line each

These stay loadable. They are in no stage.

| N | Cases | Why |
|---:|---|---|
| 12 | `g6/S_hard_*` (6 grounds × 2) | Profile `hard`: delay 35 ms above 30; torque can fall to 0.68 (floor 0.70); leg friction 0.6 N·m (cap 0.45); wheel friction 0.2 N·m (cap 0.12) |
| 12 | `g6/S_delay_x_*` | Profile `delay_x`: delay 57.5 ms above 30; jitter 12 ms above 10; lost frames 0.04 above 0.03; MODEL fixed delay 32.5 ms above 30 |
| 9 | `ob/B2_push_*_harsh`, `ob/B2_push_FL_hip_300N_medium`, `ob/B5_lateral_cut`, `ob/B5_reverse_mid`, `ob/B7_regear_drop_recover` | Official hardware filter: torque 0.65, sensor noise ×1.30, or a 309 N push |
| 6 | `std/slip_6`, `std/slip_full`, `gate/slip_6`, `gate/slip_full`, `bat/marble_6`, `terra/mixed_soft` | Floor below μ 0.30 (ice 0.08–0.15, wet marble 0.12, mixed-soft patch 0.15) |
| 3 | `rob/friction_mu0.1_cmd1`, `rob/friction_mu0.2_cmd1`, `rob/friction_mu0.2_cmd1.5` | Floor μ 0.1 or 0.2, below 0.30 |
| 2 | `es/stress_friction` at 0.08 and 0.15 | Same floor |
| 4 | `rob/payload_cmd{1,1.5}_kg{15,20}` | Payload 15 or 20 kg (spec 10 kg) |
| 2 | `es/stress_payload_mass` at 15 and 20 kg | Same |
| 1 | `es/stress_payload_com` at 20 cm | CoM 20 cm high (spec 14 cm) |
| 1 | `rob/push_f300_cmd1` | Push 300 N (spec 250 N) |
| 1 | `rob/push_dur0.2_f250` | 250 N × 0.2 s = 50 N·s (spec 25 N·s) |
| 2 | `es/stress_push` at 1.5 and 2.0 | Push 343 N and 458 N |
| 3 | `es/stress_cmd_delay` 40 and 60 ms, `es/stress_obs_delay` 40 ms | Simulated delay above 30 ms |
| 1 | `bat/gusts_4` | Side-wind pulses to 130 N and 26 N·s (a gale on this body) |
| 1 | `om/rw_cross15_vx0` | Side slope 15° (limit 10°) |
| 1 | `es/stress_obstacle` at 15 cm | Obstacle above 10 cm |
| 2 | `es/stress_drop` at 20 cm and 2 m | Drop above 10 cm |
| 1 | `es/stress_kp` at 0.6 | Gain outside 0.8–1.2 |

### Left out of the ladder, still in the catalog (8)

The `std/` copy is the one in stages 1–2. These `gate/` names would score the same run twice:

`gate/push_5` `gate/hip_push_5` `gate/roll_flat_2` `gate/roll_rough_2` `gate/rough_6` `gate/rough_full`
`gate/spin` `gate/turn_5`

`gate/slip_6` and `gate/slip_full` are the other two shared names. They are stress (the ice row above), so they
are not in this eight.

### Unscored (31) — run, reported, out of every pass rate

| N | Cases | Why |
|---:|---|---|
| 3 | `std/obstacles_15`, `bat/obst_1.5`, `om/rw_stairs8_vx1` | Track 4: 12 cm stairs, rubble, 15 cm curb (spec 10 cm) |
| 5 | `std/temple_{1,2,24,3}`, `bat/temple_2.4` | Track 5: temple stairs with 7–14 cm risers |
| 17 | `es/terrain_sweep_stairs` at 0.25 … 4.25 m/s | Stairs |
| 4 | `es/stress_stairs` at four heights | Stairs |
| 2 | `es/stress_drop` at 5 cm and 10 cm | Envsuite marks the drop family unscored |

The eight drive-world cases in the first two rows are inside the 214. The envsuite rows are inside `es`.

### Kept on purpose

Commands of 5, 7 and 11 m/s stay. The rolling ceiling is 34 rad/s × 0.086 m = 2.92 m/s. Above that the wheel
law brakes, and extra speed has to come from the legs. The organiser profile's 250 N push on a plain hold stays:
that is the event schedule.

---

## 16. How a mathematical case is refused

A case is dropped when it does not describe a robot, or when it is a second name for a run already in the
catalog. Nothing is removed by hand. `physical_limits.py` classifies each spec when the catalog loads, and
`_job_checks` refuses a job whose resolved factors fall outside the same limits (exit 2, unless `--allow-stress`).

| Check | What it catches | What happens |
|---|---|---|
| Profiles `off` and `neutral` | Every spread and every noise is zero | Kind `ideal`. The four `g6/L_ideal_*` rows are removed. Sets 01 and 02 used to be `ideal_clean` / `ideal_lpf`; they are `nominal_clean` / `nominal_lpf`, with the modelled latency left on |
| Same signature | Same world, command and scorer, or the same envsuite course | Kind `duplicate`. The second id is removed and the reason names the id we kept |
| `sim_timestep`, `solver_iterations` | A knob of the simulator | Refused as a robot factor |
| Resolved factors | Payload, push, slope, μ, delay, jitter, frame drop, torque, gains, friction, wheel no-load | A value past `hil.py list --limits` is stress. A stage never contains one |
| Delay sum | CAN write + controller lag + sensor age (+ a fixed delay) | The sum the run applies is what is checked, against 30 ms |
| `motor_strength_global × supply_voltage` | Independent floors multiply to 0.80 × 0.85 = 0.68 | Product must be at least **0.72**. 0.80 × 0.90 = 0.720 is the voltage that pairs with the motor floor |
| Slope and grip | μ below 1.3 × tan(slope) | Any robot slides. The job is refused |
| Wheel no-load | W outside 33–35 rad/s | Refused before any clip. Unset means the measured 34 |

The 50 named sets were walked back onto those limits on 5 Dec 2026. Each old value was past a limit; the set
now sits on the limit.

| Set | Was | Now | Why |
|---:|---|---|---|
| 01, 02 | `ideal_clean`, `ideal_lpf` (`--without model`) | `nominal_clean`, `nominal_lpf` | An ideal robot is not a robot |
| 32 | kp 0.75; motor × voltage 0.80 × 0.85 = 0.68 | kp 0.80; supply 0.90 | Product floor |
| 33 | joint friction 0.6 N·m | 0.45 | Friction cap |
| 35, 45 | push 270 N | 250 N | The organisers' push |
| 36, 38, 46, 50 | frame drop 0.04–0.06 | 0.03 | At most 3 % lost frames |
| 41, 50 | actuation lag 20 ms (sum 32 ms) | 18 ms (sum 30 ms) | MODEL delay sum |
| 42 | motor 0.75, kp 0.65, supply 0.75, product 0.56 | motor 0.80, kp 0.80, supply 0.90 | Product floor |
| 43 | joint 1.0, wheel 0.2, backlash 0.01, compliance 0.001 | 0.45 / 0.12 / 0.008 / 0.0008 | Caps |
| 48 | 25° with 10 kg and motor 0.80 | 25° with 5 kg and motor 0.85 | Combined edge |
| 49 | motor 0.75, joint 0.8 | motor 0.80, joint 0.45; backlash stays 0.01 | Caps |
| 41–50 | names `stress_*` | names `edge_*` | On the limit |
| 21–50 | `wheel_speed_mode` damp / v_nl | one absolute no-load speed | Measured wheel, 34 rad/s |

On 6 Dec the delay sum started counting the 2.5 ms motor-frame wait, which every run applies. That put 1313 of
the 2140 ladder jobs above 30 ms, so the guessed controller lag came down instead of the ladder shrinking:

| Set | Was | Now | Why |
|---:|---|---|---|
| 21–50 eval default | lag 20 ms (sum 32.5 ms with an 8 ms sensor age) | 17 ms (29.5 ms) | Delay sum with the motor frame |
| 31 | lag 18 ms (sum 30.5 ms) | 17 ms (29.5 ms) | Delay sum with the motor frame |
| 41, 50 | lag 18 ms (sum 32.5 ms) | 15 ms (29.5 ms) | Delay sum with the motor frame |

Later on 6 Dec the command-to-motor delay became compulsory: in every mode a command reaches the motor no
sooner than 20 ms after the Pi sends it (CAN write + motor frame + controller lag; `physical_limits.py`
`command_to_motor_ms`). The eval preset adds no lag of its own any more; the minimum gives 15.5 ms with CAN 2.
A set that names a lower lag runs at the minimum, and its job notes say so (540 of the 2140 ladder jobs). Gate 6
`combined` draws sensor age up to 10 ms instead of 12 so the total stays within 30 ms (84 jobs). Every ladder
job is now 20–22.5 ms command to motor and at most 30 ms with sensor age; none is left out.

`tests/test_physical_limits.py` checks all 50 sets. A Sobol draw that fails a check is skipped and the next
index is tried. `--with` that fails is exit 2.

---

## 17. Every physical factor

`add` applies only when the factor is included. `rand` is what `--randomize` samples. Defaults when unset:
motor strength 1.0, supply voltage 1.0, wheel no-load 34 rad/s.

| Factor | add | remove | rand | unit |
|---|---:|---:|---|---|
| `motor_strength_global` | 0.85 | 1.0 | [0.80, 1.0] | × nominal |
| `kp_scale` | — | — | [0.80, 1.15] | × nominal |
| `supply_voltage` | 0.90 | 1.0 | [0.85, 1.0] | × nominal |
| `joint_friction` | — | — | [0.0, 0.45] | N·m |
| `wheel_friction` | — | — | [0.0, 0.12] | N·m |
| `backlash` | 0.005 | 0.0 | [0.0, 0.01] | rad |
| `joint_compliance` | 0.0005 | 0.0 | [0.0, 0.001] | rad/N·m |
| `payload` | 10 kg at (0, 0, 14) cm | none | kg [0, 10], x/y ±7 cm, z = 14 cm | kg, cm |
| `push` | 250 N × 0.1 s | none | N [150, 250], 0.1 s | N, s |
| `air_drag` | 0.5 | 0.0 | [0.0, 1.0] | — |
| `cable_drag` | 3.0 | 0.0 | [0.0, 6.0] | N |
| `cable_tug` | 2.0 | 0.0 | [0.0, 4.0] | N |
| `ramp_deg` | 10 | 0 | the case owns it | deg |
| `gyro_noise` | — | — | [0.0, 0.1] | rad/s |
| `gyro_bias` | — | — | [0.0, 0.02] | rad/s |
| `encoder_offset` | — | — | [0.0, 0.02] | rad |
| `frame_drop` | — | — | [0.0, 0.03] | probability |
| `action_filter` | 0.2 | 0.0 | [0.0, 0.4] | — |
| `can_write_ms` | 2.0 | 0.0 | [1.0, 4.0] | ms |
| `act_lag_ms` | — | — | [0.0, 20.0] | ms |
| `act_jitter_ms` | — | — | [0.0, 4.0] | ms |
| `obs_delay_ms` | 4.0 | 0.0 | [0.0, 8.0] | ms |
| `load_sim` | `hw` | `off` | `auto`, `hw`, `off` | — |
| `rc_link` | on | off | — | — |
| `wheel_max_speed` | 34 | 34 | [33, 35] | rad/s |

`kd_scale` is a drive-world gain (band 0.80–1.20, same as `kp_scale`). Envsuite splits it into `leg_kd` and
`wheel_kd`. CAN write + the 2.5 ms motor-frame wait + actuation lag is at least 20 ms (the lag is raised to
reach it), and that plus sensor age is held to 30 ms; a profile's drawn sensor age is clipped to fit. A fixed
delay stands in for CAN write and the motor frame.

On `rob`, `om` and official cases the overlay keeps the case's own payload, push, ramp and joint friction, and
applies motor, voltage, gains, delays, sensing, wheel, backlash, compliance, drags, `load_sim` and `rc_link`.
Every other drive case takes the full named set.

The exact CLI of each set is the contract in
[PART_B §8](PART_B_PHYSICAL_FACTOR_SETS.md#8-fifty-factor-sets--5-batches--10). The fifty, and the one knob each
one moves:

| Set | Name | What it moves | Stage |
|---:|---|---|---|
| 01 | `nominal_clean` | Realism off, no payload, no push | 1 |
| 02 | `nominal_lpf` | Action filter 0.1 | 1 |
| 03 | `sense_whisper` | Gyro noise 0.01, bias 0.002 | 1 |
| 04 | `sense_light` | Gyro noise 0.02, encoder offset 0.002 | 1 |
| 05 | `delay_tiny` | CAN 1 ms, lag 2 ms, sensor age 2 ms | 1 |
| 06 | `delay_small` | CAN 2 ms, lag 4 ms, sensor age 3 ms | 1 |
| 07 | `motor_nom` | Motor 1.0, kp 1.0 | 1 |
| 08 | `motor_slight` | Motor 0.95, kp 0.95 | 1 |
| 09 | `friction_light` | Joint 0.1 N·m, wheel 0.02 N·m | 1 |
| 10 | `batch1_mix` | Small delay, light gyro, filter 0.15 | 1 |
| 11 | `hw_delay_base` | CAN 2, lag 6, sensor age 4 | 2 |
| 12 | `hw_delay_jit` | The same, plus 1 ms jitter | 2 |
| 13 | `hw_backlash` | Lag 6, backlash, compliance | 2 |
| 14 | `hw_motor_085` | Motor 0.85, kp 0.9, lag 6 | 2 |
| 15 | `hw_friction` | Joint 0.3, wheel 0.05, lag 6 | 2 |
| 16 | `hw_sense` | Gyro noise 0.04, bias 0.008, encoder 0.005 | 2 |
| 17 | `hw_drop` | 2 % frame drop, filter 0.2, lag 6 | 2 |
| 18 | `hw_payload_light` | 4 kg, lag 6 | 2 |
| 19 | `hw_payload_side` | 5 kg, CoM x = 3 cm | 2 |
| 20 | `batch2_mix` | Lag 8, motor 0.9, 5 kg, load sim | 2 |
| 21 | `eval_plain` | Eval stack, wheel 35 rad/s | 3 |
| 22 | `eval_no_radio` | Eval, radio off | 3 |
| 23 | `eval_lag15` | Actuation lag 15 ms | 3 |
| 24 | `eval_obs8` | Sensor age 8 ms, lag 10 ms | 3 |
| 25 | `eval_payload10` | 10 kg box | 3 |
| 26 | `eval_payload_com` | 8 kg, CoM (4, −3, 14) cm | 3 |
| 27 | `eval_push250` | 250 N for 0.1 s | 3 |
| 28 | `eval_motor_drag` | Motor 0.85, air drag, cable drag | 3 |
| 29 | `eval_sense_mid` | Gyro 0.06, bias 0.012, 3 % drop | 3 |
| 30 | `batch3_mix` | Lag 12, 8 kg, 200 N, wheel 35 | 3 |
| 31 | `harsh_delay` | Lag 17, jitter 3, sensor age 7, CAN 3 | 4 and 5 |
| 32 | `harsh_motor` | Motor 0.80 × voltage 0.90 | 4 and 5 |
| 33 | `harsh_friction` | Joint 0.45, wheel 0.12, backlash 0.008 | 4 and 5 |
| 34 | `harsh_payload` | 10 kg at (5, 5, 14) cm, motor 0.85 | 4 and 5 |
| 35 | `harsh_push250` | 250 N, 6 kg | 4 and 5 |
| 36 | `harsh_sense` | Gyro 0.08, bias 0.018, encoder 0.015, 3 % drop | 4 and 5 |
| 37 | `harsh_cable` | Cable drag 5 N, tug 3 N, air drag 0.8 | 4 and 5 |
| 38 | `harsh_lpf_drop` | Filter 0.35, 3 % drop, lag 14 | 4 and 5 |
| 39 | `harsh_ramp10` | 10° ramp, 7 kg, lag 12 | 4 and 5 |
| 40 | `batch4_mix` | Lag 16, motor 0.80, 10 kg, 250 N | 4 and 5 |
| 41 | `edge_delay_max` | Lag 15 ± 4 + sensor 8 + CAN 4 + motor frame 2.5 = 29.5 ms, wheel 33 | 6 and 7 |
| 42 | `edge_motor_floor` | Motor 0.80 × voltage 0.90, wheel 33 | 6 and 7 |
| 43 | `edge_friction_max` | Joint 0.45, wheel 0.12, backlash 0.008, compliance 0.0008 | 6 and 7 |
| 44 | `edge_payload` | 10 kg at the ±7 cm CoM corners, motor 0.80 | 6 and 7 |
| 45 | `edge_push` | 250 N and 10 kg, motor 0.85 | 6 and 7 |
| 46 | `edge_sense_max` | Gyro noise 0.1, bias 0.02, encoder 0.02, 3 % drop | 6 and 7 |
| 47 | `edge_tether` | Cable drag 6 N, tug 4 N, air drag 1.0, lag 15 | 6 and 7 |
| 48 | `edge_ramp25` | 25° ramp, 5 kg, motor 0.85, lag 15 | 6 and 7 |
| 49 | `edge_all_plant` | Motor 0.80, joint 0.45, backlash 0.01, 10 kg, 250 N | 6 and 7 |
| 50 | `batch5_edge_all` | Delay sum 29.5 ms, motor floor, 10 kg at the corner, 250 N, wheel 33 | 6 and 7 |

Batches 1 and 2 leave the wheel unset, which is the 34 rad/s motor. Batches 3–5 pin it: **35** on sets 21 and
30, **33** on 41, 42 and 50, **34** on the rest. Realism is `off` on batches 1–2 and `eval` on batches 3–5
(controller lag at the 20 ms command-to-motor minimum unless the set names more).

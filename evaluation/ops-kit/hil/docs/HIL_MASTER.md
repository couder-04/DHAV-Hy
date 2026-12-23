# xTerra Hardware-in-the-Loop — the complete pipeline

> **Scope.** Everything about the HIL rig: the hardware (**three Raspberry Pi 4s, three LAN cables, three USB hubs**),
> the wire, the timing model, every world, every mode, **every scenario we score**, the **job selection system**,
> every physical factor, every metric we started with and how we cut them down, every scoring rule, and every
> sim2real assumption we are standing on.
>
> **Policy-neutral on purpose.** Nothing here is about one particular `final.pt`. This is the pipeline *every*
> policy walks through. Where a number is a measurement of a policy (e.g. "33.4 ms per tick on the Pi"), it is
> labelled as an example, not as a property of the rig.
>
> **Live numbers.** Every count, limit and wall-time in this document was read out of the code on 6 Dec 2026 via
> `hil.py list`, `hil.py list --limits`, `hil.py list --removed`, `catalog.stage_membership()` and
> `hil.py bench --dry-run`. Where an older doc disagrees, the code is current and this file follows the code.
>
> **Later on 6 Dec.** The scored farm is **three boards**. Each lane is one Raspberry Pi 4, one LAN cable and one
> USB hub, on the Mac's Internet Sharing bridge. DHCP addresses come from `hil_farm.sh find`. The script's built-in
> default is still two lanes; a three-board run exports the `LANES=` line `find` prints (A → `:47011`, B → `:47021`,
> C → `:47031`). The static cable (`10.42.0.1` ↔ `10.42.0.2`) is the one-board debug ladder, not one of the three
> lanes. `sim2real_bench/bench_std.py` gained the stick sweep and the two diag holds, so the 26 `env/` copies are
> removed as duplicates (removed 22 → 48) and stage 3 runs the `std/` copies; the ladder is still 214. A Mac shell
> that Local Network blocks runs Pi commands through `scripts/lrun.sh`. 310 HIL tests pass. Findings 27–31 in the audit.

**Companion documents** (do not fork their contracts):

| Document | What it owns |
|---|---|
| [`PART_A_SELECT_TEST_CASES.md`](PART_A_SELECT_TEST_CASES.md) | Frozen case selection: catalogs, dedup, stage membership |
| [`PART_B_PHYSICAL_FACTOR_SETS.md`](PART_B_PHYSICAL_FACTOR_SETS.md) | Factor registry, wheel law, the 50 named sets |
| [`HIL_FULL_PIPELINE_AUDIT.md`](HIL_FULL_PIPELINE_AUDIT.md) | 31 findings, link-by-link verdicts, remaining gaps |
| [`HIL_PIPELINE_FROM_SCRATCH.md`](HIL_PIPELINE_FROM_SCRATCH.md) | From-scratch derivation + assumption ledger |
| [`HIL_USER_HANDBOOK.md`](HIL_USER_HANDBOOK.md) | Operator path: score a policy, read the verdict |
| [`HIL_SETUP.md`](HIL_SETUP.md) | First session, cable, one-time Pi setup |
| [`RPI4_COMMANDS.md`](RPI4_COMMANDS.md) | Full Pi cheat sheet |
| [`../HIL_CMDS.md`](../HIL_CMDS.md) | Day-to-day commands |
| [`ORGANIZER_PARITY.md`](ORGANIZER_PARITY.md) | Each organiser claim → flag / report field / test |
| [`DONE.md`](DONE.md) | What was finished 5 Dec and what is still open |

---

## Table of contents

1. [Why HIL exists](#1-why-hil-exists)
2. [The physical rig](#2-the-physical-rig)
3. [The three Raspberry Pi 4 arrangement](#3-the-three-raspberry-pi-4-arrangement)
4. [The wire protocol](#4-the-wire-protocol)
5. [The timing model: REAL / MODEL / RIG](#5-the-timing-model-real--model--rig)
6. [Clocks: sim-clock vs wall-clock](#6-clocks-sim-clock-vs-wall-clock)
7. [The three worlds](#7-the-three-worlds)
8. [Every mode of operation](#8-every-mode-of-operation)
9. [The case universe and how it was filtered](#9-the-case-universe-and-how-it-was-filtered)
10. [The 214 scenarios, highlighted](#10-the-214-scenarios-highlighted)
11. [Part B: physical factors and the 50 sets](#11-part-b-physical-factors-and-the-50-sets)
12. [How a job is built](#12-how-a-job-is-built)
13. [The plant: motors, wheels, brakes, ground](#13-the-plant-motors-wheels-brakes-ground)
14. [The sensor and command chain](#14-the-sensor-and-command-chain)
15. [Metrics: everything we started with](#15-metrics-everything-we-started-with)
16. [How the metrics were shortlisted](#16-how-the-metrics-were-shortlisted)
17. [Scoring and verdicts](#17-scoring-and-verdicts)
18. [Sim2Real assumptions, in full](#18-sim2real-assumptions-in-full)
19. [Training ranges vs HIL test ranges](#19-training-ranges-vs-hil-test-ranges)
20. [The operator day plan](#20-the-operator-day-plan)
21. [Reports, logs and artefacts](#21-reports-logs-and-artefacts)
22. [Tests and re-verification](#22-tests-and-re-verification)
23. [Known gaps](#23-known-gaps)
24. [Appendix: full flag reference](#24-appendix-full-flag-reference)
25. [The one-paragraph summary](#25-the-one-paragraph-summary)

---

## 1. Why HIL exists

The evaluation is about **60 % hardware** (`imp.txt` 13–14). The policy is preloaded onto the robot's own
Raspberry Pi 4 and must produce 16 motor targets every 20 ms, on the Pi's own clock, with no sim, no network and
no second chance. A policy that looks good in a batched GPU rollout can still fail on the day for three reasons
a pure-simulation bench cannot see:

1. **It does not fit in 20 ms on a Pi 4.** A 1500 MHz Cortex-A72 with one 1 MB L2 cache, one torch thread,
   sharing cores with the robot's other 200 Hz daemons, is not an A100.
2. **The real loop is open.** On the robot nobody waits: the sensors arrive when they arrive, the targets are
   latched when they are latched, and a late policy step means the motors hold their old targets.
3. **The plant is not the training plant.** Measured torque–speed envelopes, a 34 rad/s wheel instead of a
   45 rad/s placeholder, CAN write delays, encoder homing offsets, a complementary-filter attitude estimate.

The HIL rig closes exactly those three gaps and nothing else:

> **The Pi does only what the robot's onboard computer does.** Every 20 ms, on its own clock, it takes the newest
> sensor readings, builds the observation, runs the policy and sends 16 motor targets.
> **The Mac is the robot's body and world.** Real-time physics, the motors, the sensors with their noise, the
> pilot's radio and the viewer. **Neither waits for the other.**

Everything else in this document exists to make sure that when a run fails, we can say *which* of those three
things failed — and to make sure we never blame a policy for something only this bench has.

---

## 2. The physical rig

### 2.1 Architecture

![xTerra hardware-in-the-loop rig](hil_rig.png)

```mermaid
flowchart LR
  subgraph MAC["MAC — the robot's body and world"]
    direction TB
    W["world<br/>drive_world_s2r / envworld / official"]
    G["ground<br/>surfaces.py"]
    P["physics<br/>MuJoCo, 0.5 ms steps"]
    M["motors<br/>200 Hz target latch"]
    S["sensors<br/>noise, delay, HardwareIO"]
    R["pilot radio<br/>rclink.py"]
    W --> G --> P
    P --> M
    P --> S
    P --> R
  end
  subgraph PI["PI 4 — the robot's onboard computer"]
    direction TB
    OB["onboard.py<br/>own 50 Hz clock"]
    CT["controller.py<br/>obs -> policy -> targets"]
    HW["hwload.py<br/>the other 200 Hz daemons"]
    SF["safety<br/>0.1 s / 0.5 s watchdogs"]
    OB --> CT
    HW --- CT
    OB --- SF
  end
  S -->|"UDP :47010 sensors"| OB
  R -->|"UDP :47010 radio"| OB
  CT -->|"UDP :47011 targets"| M
```

The picture is **one lane**. The scored bench is three of these lanes, merged into one verdict ([section 3](#3-the-three-raspberry-pi-4-arrangement)).

### 2.2 Hardware on the bench

Each lane is one Pi, one LAN cable and one USB hub. The Mac is the body and runs one physics process per lane.

| Piece | Count | What it is |
|---|---:|---|
| Raspberry Pi 4 | **3** | Lanes A, B, C. One torch thread each. The robot's onboard computer. A and B are 8 GB; C is the 4 GB board (3.7 GiB usable) |
| LAN cable | **3** | One cable per Pi, into that lane's hub, then the Mac |
| USB hub | **3** | One hub per cable, so three Ethernet links share the Mac |
| Mac | **1** | Physics, sensors, radio, viewer. Three lane processes, then one merged verdict |

An Xbox controller is cockpit only. It plugs into a Pi. It is not part of a scored run.

| Link | Address | SSH | Use |
|---|---|---|---|
| Three boards, Internet Sharing (`bridge100`, Mac `192.168.2.1`) | DHCP. `hil_farm.sh find` prints the `LANES=` line. Last seen A `192.168.2.12`, B `192.168.2.13`; C is the third address `find` prints | `xterra-pi-a`, `xterra-pi-b`, `xterra-pi-c` | **The scored farm** |
| One board, static cable | Mac `en6` = `10.42.0.1/24`, Pi `eth0` = `10.42.0.2/24` (+ `169.254.42.2/16`) | `xterra-pi-lan` | One-board debug ladder. Not one of the three lanes |
| Hotspot / mDNS | `xterra.local` | `xterra-pi` | Fallback. Slower and noisier than a cable |

### 2.3 Software inventory

| Item | Value |
|---|---|
| Brain | Raspberry Pi 4 Model B, 4 cores Cortex-A72 @ 1500 MHz, one shared 1 MB L2 |
| Body | macOS, `.mujoco-venv`, `mjpython` for anything with a viewer |
| OS on Pi | Ubuntu 26.10, `Linux xterra 7.3.0-1004-raspi aarch64` |
| RAM on Pi | 3.7 GiB usable (4 GB board) / 8 GB on boards A and B |
| Python on Pi | `/home/xterra/xterra-venv/bin/python` — torch `2.15.0+cu132`, numpy `2.5.5`, mujoco `4.1.0` |
| Repo on Pi | `/home/xterra/xterra` |
| Env file | `~/.xterra_env` → `PATH=…/xterra-venv/bin`, `MUJOCO_GL=egl`, `OMP_NUM_THREADS=1`, `DARK_REPO=…` |
| Ports | Each Pi listens on UDP `47010` (sensors + radio). The Mac listens for that lane's targets on its own port: A `47011`, B `47021`, C `47031` |
| SSH key | user `xterra`, key `~/.ssh/xterra_pi`. `bash ops_kit/rpi4/mac_setup_pi.sh <ip> <user> xterra-pi-<letter>` makes the host entry and copies the key |
| Joystick | `/dev/input/js0` on the Pi (optional), or an Xbox pad on the Mac. Cockpit only |
| Live viewer service | `xterra-live` (systemd) — **stop it before any scored run**; it is RIG load the robot will not have |

### 2.4 Hard constraints learned the hard way

| Constraint | Why |
|---|---|
| **Torch stays at 1 thread** | `torch 2.15.0+cu132` raises `Illegal instruction` (SIGILL) at ≥2 threads on this Pi 4. `onboard.py` refuses `--threads > 1` on `aarch64` with a `+cu*` wheel |
| **Use Terminal.app for anything that talks to the Pi** | Cursor's shell is blocked from macOS Local Network (`No route to host`, incomplete ARP on `en6`). Or wrap the command: `zsh ops_kit/hil/scripts/lrun.sh '<cmd>'` runs it as a launchd job, which is not blocked, and passes its output and exit code back |
| **Grant Local Network to `python@3.12`** | Until it is granted in System Settings, a Mac→Pi run is a *rig fault*, not a result. This is still an open **gap** |
| **Never write the tick CSV to the SD card during a run** | An SD write can block for tens of ms (once **2.2 s**) while the kernel flushes. `--log-ram auto` (default) writes to `/dev/shm` and copies on exit. Detached runs should send stdout to `/dev/shm` too |
| **No `ping` next to the loop unless asked** | `--link-ping` is opt-in. The handshake and the rx-gap watchdog already catch a dead link, and every extra process is one more thing that can preempt the control loop |
| **Stop `xterra-live` before scoring** | The viewer service competes for the same cores |
| **Spare cores are for the kernel and `--load-sim hw`, never a second policy** | One board = one lane |

### 2.5 Clock honesty on `aarch64`

`onboard.py` conservatively scales reported `compute_ms` back toward stock **1500 MHz `+cpu`** Pi 4B timing when
it detects `+cu*` wheels or `arm_boost` (clock above 1500 MHz). A boosted or CUDA-built Pi must not make the
policy look faster than the robot's board will be.

---

## 3. The three Raspberry Pi 4 arrangement

### 3.1 The idea

One scored HIL lane = **one Mac physics process + one Pi brain + one LAN cable + one USB hub**. Three Pi 4s =
three lanes = **one bench split into three disjoint shards and merged into ONE verdict**. The ladder takes ~12.3 h
on one board and ~4.1 h on three. The script default is still two lanes (~6.1 h); that is not the scored farm.

This is horizontal scaling of *the same bench*, not three different benches. The pass rate, the rig-fault budget
and the Wilson bound only mean anything over the whole bench, so the lanes are always merged before a verdict.

```mermaid
flowchart TB
  subgraph MACH["MAC — three physics processes, one per lane"]
    direction LR
    L0["hil.py bench<br/>--shard 0/3<br/>listens :47011"]
    L1["hil.py bench<br/>--shard 1/3<br/>listens :47021"]
    L2["hil.py bench<br/>--shard 2/3<br/>listens :47031"]
  end
  GATE["smoke gate: stage1_smoke<br/>ONCE on lane 0, before fan-out"]
  GATE --> L0
  GATE --> L1
  GATE --> L2
  A["Pi A · xterra-pi-a<br/>hub + LAN · 8 GB<br/>onboard.py :47010 to :47011"]
  B["Pi B · xterra-pi-b<br/>hub + LAN · 8 GB<br/>onboard.py :47010 to :47021"]
  C["Pi C · xterra-pi-c<br/>hub + LAN · 4 GB<br/>onboard.py :47010 to :47031"]
  L0 -->|sensors| A
  A -->|targets| L0
  L1 -->|sensors| B
  B -->|targets| L1
  L2 -->|sensors| C
  C -->|targets| L2
  MERGE["hil.py merge laneA laneB laneC<br/>ONE verdict, exit code = verdict"]
  A --> MERGE
  B --> MERGE
  C --> MERGE
```

### 3.2 Lane table

| Lane | SSH alias | Hardware | Pi listens (sensors) | Mac listens (targets) | RAM |
|---|---|---|---|---|---|
| **A** | `xterra-pi-a` | Pi 4 + LAN cable + USB hub | `47010` | `47011` | 8 GB |
| **B** | `xterra-pi-b` | Pi 4 + LAN cable + USB hub | `47010` | `47021` | 8 GB |
| **C** | `xterra-pi-c` | Pi 4 + LAN cable + USB hub | `47010` | `47031` | 4 GB |

Addresses come from the Mac's Internet Sharing DHCP and can change. `bash hil_farm.sh find` pings the shared
subnets, picks the Raspberry Pi MAC prefixes out of the ARP table and prints a ready `LANES="…"` line. **Export
that line before `bringup`, `brains`, `run` and `stop`.** Last seen: A `192.168.2.12`, B `192.168.2.13`; C is the
third address `find` prints. `find` assigns letters in IP order, up to four boards, and the target ports are
`47011`, `47021`, `47031`, `47041`.

`hil_farm.sh` still ships with a two-lane default (`A:192.168.2.12:47011 B:192.168.2.13:47021`). A three-board run
does not use that default. Override with `LANES="letter:ip:target_port[:sensor_port] ..."`; lane order is lane 0,
1, 2. Per-letter SSH host can be overridden with `ALIAS_A=…`.

**Port rules enforced by `check_lanes()`:**

- `target_port` is **both** the Pi's `--target-port` and the port the Mac binds for that lane → it **must differ
  per lane** (the Mac can bind a port once). Two lanes sharing a target port is exit 2.
- `sensor_port` (default `47010`) is where that Pi listens. It only has to differ when two brains share one
  address (i.e. local rehearsal lanes). Two lanes sharing `ip:sensor_port` is exit 2.
- Each lane needs an `~/.ssh/config` `Host xterra-pi-<letter>` entry that key-logs in
  (`ops_kit/rpi4/mac_setup_pi.sh <ip> <user> xterra-pi-<letter>`), and the kit on the board (`push_to_pi.sh`, then
  `setup_rpi4.sh` once).

### 3.3 The farm commands

```bash
bash ops_kit/hil/hil_farm.sh find                         # the boards this Mac can see, as a LANES= line
bash ops_kit/hil/hil_farm.sh bringup <policy-rel-path>     # rsync + stop xterra-live + threads sweep, per lane
bash ops_kit/hil/hil_farm.sh brains  <policy-rel-path>     # one onboard.py per lane (threads 1, cpu 3, load-sim hw)
bash ops_kit/hil/hil_farm.sh run     <policy-rel-path> [suite] [seeds] [batch]
bash ops_kit/hil/hil_farm.sh stop                          # stop every lane's brain
```

`<policy-rel-path>` is relative to the `xTerra` folder **on both machines**, e.g. `policies/mine/final.pt`.

```mermaid
sequenceDiagram
  participant M as Mac (hil_farm.sh)
  participant A as Pi A
  participant B as Pi B
  participant C as Pi C
  M->>A: bringup: push_to_pi, stop xterra-live, runtime pi --threads-sweep 1
  A-->>M: scp stem_threads_laneA.json
  M->>B: bringup
  B-->>M: threads_laneB.json
  M->>C: bringup
  C-->>M: threads_laneC.json
  M->>A: brains: nohup onboard.py --threads 1 --cpu 3 --load-sim hw
  A-->>M: "listening on 0.0.0.0:47010"  (wait up to BRAIN_WAIT_S=60)
  M->>B: brains
  B-->>M: listening
  M->>C: brains
  C-->>M: listening
  Note over M: run: brain_alive() on every lane first -> exit 2 if any lane is dead
  M->>A: smoke gate stage1_smoke on lane 0 only
  A-->>M: gate verdict (non-zero -> stop, do not fan out)
  par shard 0/3, 1/3, 2/3
    M->>A: bench --shard 0/3 --gate off
    M->>B: bench --shard 1/3 --gate off
    M->>C: bench --shard 2/3 --gate off
  end
  Note over M: hil.py merge laneA laneB laneC -> ONE verdict
```

### 3.4 Step-by-step behaviour

**`bringup`** — per lane, in order:

1. `push_to_pi.sh` rsyncs `ops_kit/`, the organisers' scripts, `dark/submission` and the policy (~40 MB; safe to
   re-run).
2. Over SSH: `sudo systemctl stop xterra-live`, `pkill -f '[o]nboard.py'`.
3. `hil.py runtime pi <policy> --with load_sim --threads-sweep 1` on the board. This writes
   `runs/hil_runtime/<stem>_threads.json` with `policy_sha256`, `deploy_sha`, `created_at`, `chosen`.
4. `scp` that report back as `<stem>_threads_lane<L>.json`. **No report back = exit 2.**
5. Lane 0's report is copied to `<stem>_threads.json` — that is the file the Mac's smoke gate reads.
6. A local lane (`127.0.0.1`) is skipped: a local lane is a rehearsal only.

**`brains`** — per lane:

- Remote: `nohup python onboard.py --policy … --listen 0.0.0.0 --threads 1 --cpu 3 --js none --load-sim hw
  --sensor-port <sp> --target-port <tp> > ~/xterra/onboard_lane_<L>.log 2>&1 &`
- Local: same but on `127.0.0.1`, pid tracked under `runs/hil_farm/.brains/lane<L>.pid`.
- Then **waits until the brain says `listening`**, up to `BRAIN_WAIT_S` (default 60 s). Loading torch and a
  TorchScript policy on a Pi 4 takes as long as it takes — the old code waited a fixed 2–3 s and gave up on the
  rest of the lanes (audit finding 25).
- If any lane has no brain: `exit 2` with *"A run now would void that lane's share (RERUN NEEDED)."*

**`run`** — in order:

1. `brain_alive()` on **every** lane (`pgrep -f '[o]nboard.py'` over SSH, or `kill -0` locally). A lane without a
   brain cannot produce a single run → **exit 2** before hours are spent.
2. **Smoke gate once on lane 0** (not once per shard): `hil.py bench --suite stage1_smoke --gate <gate>`. Its
   exit code is the verdict; a FAIL or RERUN stops the farm before anything is fanned out. `GATE=off` skips it
   (and skips the runtime freshness check).
3. Fan out: one `hil.py bench … --shard k/n --gate off --out <out>/lane<L>` per lane, in parallel, each with its
   own `--pi`, `--sensor-port`, `--target-port`, stdout to `lane<L>.stdout.log`.
4. Wait on every lane; report each lane's own exit code (a lane covers one shard of the bench, so its code is
   *reported*, never the farm's result). A lane exiting 2 dumps its last 5 lines.
5. `hil.py merge lane… --out <out>/merged`. The merged report keeps REAL / MODEL / RIG **per run and per lane**
   (one line per Pi).
6. The script's exit code is the **merged** verdict.

`run` defaults: suite `ladder`, seeds `0`, batch `stage` for the ladder or any `stage*` suite, else `none`.
Env knobs: `OUT=<dir>`, `GATE=stage1_smoke|off`, `FARM_ARGS="extra hil.py bench flags"`, `BRAIN_WAIT_S`.

**`stop`** — `pkill -f '[o]nboard.py'` per board, or `kill` the local pid.

> **The `[o]nboard.py` trick.** `pkill -f onboard.py` over SSH also matches the shell carrying the pattern in its
> own command line, so it killed the session it ran in. The bracket makes the regex still find `onboard.py` but
> not the pattern string itself (audit finding 26).

### 3.5 Merge rules

| Situation | Result |
|---|---|
| All lanes present | One verdict over all runs: fixed pass rate, Wilson bound, rig-fault budget |
| A lane directory missing | **Refused.** Part of the lanes must never report PASS for the bench (audit finding 23) |
| `--partial` given | Merges what is there as **RERUN NEEDED**, and names which lanes are missing |

Exit codes: `0` PASS or NOT SCORED · `1` FAIL · `3` RERUN NEEDED · `2` usage / lane error.

### 3.6 Mac-only rehearsal (brains on this Mac)

The scored farm exports the three-lane line from `find` (real boards, real hubs):

```bash
bash ops_kit/hil/hil_farm.sh find
# export the LANES= line it prints, three lanes, for example:
export LANES="A:192.168.2.12:47011 B:192.168.2.13:47021 C:<c-ip>:47031"
```

A rehearsal puts the brains on this Mac. It is not a result:

```bash
export LANES="A:127.0.0.1:47111:47110 B:127.0.0.1:47121:47120 C:127.0.0.1:47131:47130" GATE=off
bash hil_farm.sh brains <policy> && bash hil_farm.sh run <policy> stage1_smoke 0 none
bash hil_farm.sh stop; unset LANES GATE
```

The lanes must be **exported** — `brains`, `run` and `stop` each read `LANES`. Drop C from that line for a two-brain rehearsal.

A rehearsal checks **sharding, ports, the merge, the exit codes and the dead-brain refusal**. It checks nothing
about the policy. Its brains share this Mac's cores with the worlds, and because a brain's own time is **REAL**,
starvation *does* reach the simulated robot. Two brains are not starved; three are:

```
farm rehearsal, 2 local brains, stage1_smoke split 4/3 (6 Dec):
  all 7 runs: applied mean 5.8 ms = REAL 1.3 (compute 1.2 + Pi I/O 0.1) + MODEL 4.5 + RIG 0.0
  lane 0/2:   applied mean 5.6 ms = REAL 1.1 (compute 1.0 + Pi I/O 0.1) + MODEL 4.5 + RIG 0.0
  lane 1/2:   applied mean 6.1 ms = REAL 1.6 (compute 1.5 + Pi I/O 0.1) + MODEL 4.5 + RIG 0.0
  per run MODEL 4.4-4.5 (CAN 2.0 + motor frame 2.4-2.5); RIG (loopback + Mac) p99 0.8-2.5 ms: measured, NOT applied.
  RIG reached the robot: no. Dropped ticks: 0. Slow ticks 7-46 per run, all brain compute (rig 0).
  merged verdict FAIL (exit 1), 1/7 PASS: the same as a single brain.

farm rehearsal, 3 local brains, stage1_smoke split 3/2/2 (5 Dec):
  all 7 runs: applied mean 9.7 ms = REAL 5.2 (compute 3.7 + Pi I/O 1.5) + MODEL 4.5 (CAN 2.0 + motor frame 2.5) + RIG 0.0
  lane 0/3:   applied mean 10.8 ms = REAL 6.3 (compute 4.1 + Pi I/O 2.1) + MODEL 4.5 + RIG 0.0
  lane 1/3:   applied mean  8.9 ms = REAL 4.3 (compute 3.4 + Pi I/O 0.9) + MODEL 4.6 + RIG 0.0
  lane 2/3:   applied mean  9.0 ms = REAL 4.5 (compute 3.4 + Pi I/O 1.1) + MODEL 4.5 + RIG 0.0
  RIG (loopback + Mac) p99 16-61 ms: measured, NOT applied. RIG reached the robot: no. Dropped ticks: 0.
  Slow ticks 57-284 per run, all counted as brain compute.
```

These are Mac numbers: REAL here is the Mac's compute, not a Pi's (a Pi 4 takes ≈33 ms per tick at one thread).

> **A Mac farm rehearsal's pass rate is never a result about a policy.** On the real farm each brain has its own
> board and this starvation does not exist.

---

## 4. The wire protocol

`wire.py`. UDP, little-endian, fixed size, **nothing is queued and nothing blocks**. Lost packets are not
resent; the receiver keeps the newest one (`Newest`), exactly like a sensor bus.

Protocol **v4**. Sensor / target / radio **bodies are byte-identical to v3**, so parity tests still hold; v4 adds
the handshake as its own message. A v3 header is still accepted for the three data kinds.

### 4.1 Messages

| Kind | Direction | Rate | Struct | Payload |
|---|---|---|---|---|
| `SENSORS` (1) | Mac → Pi | every 5 ms (wall) or per tick (sim) | `<ddB16f16f4f3f` | `t_send`, `t_sim`, `flags`, `q[16]`, `dq[16]`, `quat_wxyz[4]`, `gyro[3]` |
| `TARGETS` (2) | Pi → Mac | every 20 ms | `<Ifdd16f3fBB` + optional tail | `sensor_seq`, `compute_ms`, `t_echo`, `t_sim_echo`, `targets[16]`, `cmd[3]`, `src`, `act_mode` |
| `RADIO` (3) | Mac → Pi | every 20 ms | `<6fB` | `vx, vy, wz, pose_h, pose_pitch, pose_roll`, `cmd_mode` |
| `HANDSHAKE` (4) | Pi → Mac | at run start | `<64sBB` | `policy_sha256` (64 ascii), `threads`, `load_sim` code |

Header for all four: `<BBII` = `proto`, `kind`, `run_id`, `seq`.

### 4.2 Optional target trailers

Appended **only** when the sensor packet asked with `FLAG_WANT_DWELL`, so an older Mac never receives a longer
packet and an older Pi can ignore the bit:

| Trailer | Meaning | Not reported |
|---|---|---|
| `dwell_ms` | Kernel arrival stamp of the sensor packet → this reply leaving. **The part of the round trip the robot also has** | `< 0` |
| `max_temp_c` | Latest `HealthMonitor` max temperature (always paired with dwell) | `< 0` |
| `pad_bits` | Rising-edge bitmask of a Pi USB pad (A/B/X/Y) | `< 0` |

### 4.3 Flags and enums

| Name | Values | Meaning |
|---|---|---|
| `Sensors.flags` | `FLAG_SIM_CLOCK=1` | Pi must not free-run on wall time; step only when `FLAG_TICK_REQ` is set |
| | `FLAG_TICK_REQ=2` | Run one policy step on this packet and reply immediately |
| | `FLAG_WANT_DWELL=4` | Report `Targets.dwell_ms` on the reply |
| `Targets.src` | `none=0, radio=1, stick=2` | Where the command the policy actually used came from |
| `Radio.mode` | `auto=0, radio=1, stick=2` | The command-source policy for the run |
| `Targets.act_mode` | `ACTIVE=0, DAMP=1, DISABLE=2` | Staged radio-loss / hardware safe state |

### 4.4 Kernel receive stamps

`enable_rx_timestamps()` / `recv_stamped()` ask the kernel to stamp every datagram's arrival
(`SO_TIMESTAMPNS` on Linux, `SO_TIMESTAMP` on macOS). This **includes the time a datagram sat in the socket
while the receiving thread was held up** — a stamp taken after `recv()` would miss exactly the delay we care
about. If the wall clock stepped (`now - t` outside `[0, 5) s`), the read time is used instead.

### 4.5 Handshake enforcement

`check_execution(handshake, job.execution)` refuses a run when the Pi is not the Pi the job asked for:

| Check | Refuse reason |
|---|---|
| No v4 handshake | *"Pi did not send a v4 handshake (redeploy onboard.py?)"* |
| `policy_sha256` | mismatch between job and Pi |
| `threads` | mismatch between job and Pi |
| `load_sim` | compared as *"are the onboard-load daemons running"* (`hw`/`auto` = running), not as a string — a string compare used to refuse good runs (audit finding 21). A job that does not pin it is not checked |

### 4.6 Run identity

`run_id` is the episode. `Newest.accept()` drops anything with `seq <= last`, and a **different `run_id` starts
over** (`new_run = True`). `run_id = 0` is the handshake probe and **never primes policy state**.

---

## 5. The timing model: REAL / MODEL / RIG

This is the single most important idea in the rig. **Every latency we report is split into three parts, and each
part is labelled**, because a good policy must never be rejected for latency the real robot will not have.

| Part | What it is | On the real robot? |
|---|---|---|
| **REAL** | Policy compute on the Pi; Pi wake-up + I/O (sensor packet in → reply out) | **Yes** — measured on the Pi, the robot has it too |
| **MODEL** | CAN command write (`--bus-delay-ms`, 2 ms), motor-controller cycle (`--act-lag-ms`), the wait for the next 5 ms motor frame, a fixed delay (`--delay-from fixed`), the profile's sensor age (`obs_delay_ms`) | **Assumed** — robot hardware the rig cannot measure. Not calibrated |
| **RIG** | The Ethernet hop and Mac scheduling (round trip − Pi time), Mac physics stalls, SD-card logging or ping processes, wall-clock mode, replies the rig held or lost | **Never** — only this bench has it |

### 5.1 The applied delay

Default `--rig-mode subtract`:

```
applied = REAL + MODEL
RIG     = measured separately, NOT applied to physics
```

`MODEL_ms` is always the **sum of the applied MODEL rows** (`can_write + act_lag + jitter mean + obs_delay +
motor-frame wait + …`), never a hard-coded constant.

### 5.2 The stack, drawn

```
one tick's applied delay (example shape, values illustrative)

REAL   Pi compute (policy inference)       ████████████████████  5.41 / 6.10 / 9.80   p50/p90/p99
REAL   Pi wake-up + I/O (packet -> reply)  ██                    0.60 / 1.20 / 2.70
MODEL  CAN command write (--bus-delay-ms)  ███████               2.00                 assumed
MODEL  wait for next 200 Hz motor frame    ████████████████      2.47 / 4.95 / 5.00   assumed
                                           ─────────────────────────────────────────
=      applied to the simulated robot      10.00 / 15.00 / 15.00
       mean 10.40 = REAL 6.10 + MODEL 4.30 + RIG 0.00

RIG    Ethernet + Mac (RTT - Pi time)      ███████████           0.90 / 3.20 / 30.10  measured, NOT applied
       slower than usual (>= 5 ms over the median): 3 ticks, by Pi compute 3
       -> no rig latency reached the simulated robot
```

Every **slow tick** and every tick **over the 20 ms policy period** is attributed to the part furthest above its
own median, so a late tick reads as *"Pi compute"*, *"Pi I/O"*, *"robot model"* or *"RIG"*.

### 5.3 Where the delay is measured — `--delay-from`

| Mode | Formula | Use |
|---|---|---|
| **`pi`** (default) | `max(dwell, compute) + bus_delay` | `dwell` is the Pi's own sensor-arrival-to-reply time from the **kernel receive stamp**. Anything the Pi itself does late still counts. The Mac's scheduling stalls (20–37 ms seen on macOS) and the Ethernet hop never enter the applied delay |
| **`fixed`** | `--fixed-delay-ms 10` | Every command lands that long after its sensor frame, motor frame included. **No measured timing reaches the robot at all.** Only a Pi compute + bus delay *longer* than it pushes a command later. Use it to ask: *"does this policy fail without any rig timing?"* |
| **`rtt`** | `max(round_trip, compute + bus_delay)` | How the rig worked before Dec 2026, from the Mac's clock. Kept for comparison |

Under `--realism eval` the controller lag is **additive**, because the round trip measures this rig's transport,
not the robot's actuation path — on hardware the command still waits for the motor controller's next cycle:

```
eff = max(dwell, compute) + bus_delay + act_lag            (--delay-from pi)
eff = max(round_trip, compute + bus_delay) + act_lag       (--delay-from rtt)
```

`FLAG_WANT_DWELL` is how the Mac asks for dwell. An older `onboard.py` that ignores the bit still gets
`compute + bus_delay` only (still no Mac RTT) — redeploy for full Pi I/O. `pi_timed_ticks = 0` in a report means
exactly that.

### 5.4 One 20 ms control period

```
                0 ms          5 ms         10 ms        15 ms        20 ms
 sim time        |-------------|------------|------------|------------|
 motor 200 Hz    o-------------o------------o------------o------------o
 sensors 5 ms    ▲             ▲            ▲            ▲            ▲
                 |
 the Pi tick     [compute 1.4][ rtt 2.0 ]
                 |                 ╷
                 └── eff = max(rtt 2.0, compute 1.4 + bus 2.0 = 3.4 ms)
                                   ╵
                                   ●  latched here — ceil up to the next 5 ms motor frame

 The targets land on a motor frame or not at all.
 A Pi overrun simply skips the whole 20 ms slot: the motors hold their last targets.
```

Targets are applied the way motor drivers apply them: latched on the robot's **200 Hz (5 ms)** low-level motor
loop, never on a 0.5 ms physics substep. **"Steps on stale targets"** in a report counts physics steps that ran
with targets older than one policy period — the Pi was late or a packet was lost, and on the robot the drivers
would do the same.

### 5.5 Waiting for a reply in sim-clock mode

| `--delay-from` | Mac waits up to |
|---|---|
| `pi`, `fixed` | **300 ms** |
| `rtt` | **100 ms** |

**The sim clock is paused while it waits**, so a reply held up by a Mac stall costs the simulated robot nothing.
Before Dec 2026, anything past 100 ms dropped the tick and the robot kept its old command for 20 ms. A reply
that still turns up late is used to *explain* the dropped tick: the Pi's own time under the wait means **the rig
held it**; over it means **the Pi was late**.

### 5.6 The verdict on RIG

> **Always state whether any RIG part reached the simulated robot.** If it did, the run **understates** the
> policy and must be rerun before judging it. Never count it against the policy.

That verdict line is printed in every latency block, and a bench flags failed runs that had rig latency in them.

### 5.7 Where the numbers live (never recompute by hand)

| Source | What it gives |
|---|---|
| `s2r_hil.py run` | the `[hil] latency …` block, `latency` in the `--timing` JSON; per tick `*_latency.csv` |
| `s2r_hil.py bench` | the `latency:` line under each `[run]`, the "Latency per run" table, `<stem>_traces/` |
| `body.py` | the `[body] latency …` block, `report.json` `pi.latency`, `latency.csv` |
| `onboard.py` (Pi) | the "Pi time per tick" report line; tick CSV `compute_ms`, `pi_wake_ms`, `pi_prep_ms` |
| `bench_std.py` (Mac only) | everything is MODEL; the result header lists each profile's delays |
| `hil.py runtime run --from <report>.json` | post-mortem aggregate across a finished bench |

---

## 6. Clocks: sim-clock vs wall-clock

| `--clock` | When | Behaviour |
|---|---|---|
| `sim` | default headless; **always** for `--clock auto` in `s2r_hil`; **the only** option for the official world | Lock-step: every 20 ms of sim time triggers one Pi policy step. Targets apply after the Pi's **measured** latency converted into 0.5 ms physics steps. Pi compute overruns skip missed 20 ms sim slots |
| `wall` | default with a viewer or a stick | Smooth wall-clock pacing for live driving. **Says plainly that the rig is in its delay** |
| `auto` | — | Follows `Sensors.flags` on the Pi; picks `sim` headless, `wall` with viewer/stick |

**Why sim-clock exists.** The bench's physics (0.5 ms steps, Newton solver, elliptic friction, 48 height fields)
costs about **0.8 ms per step** once the robot is moving on rough tracks, so `pitch_full` / `rough_full` run at
roughly **0.75–0.9× real time** headless and less with a window. Without lock-step, slow Mac physics would mask
Pi latency and stretch sensor intervals. With it, the Mac may *wait* in wall time and that wait is simply **not
applied**.

`--lag-reanchor-ms 50`: in wall-clock mode, re-anchor the pacer if physics lags by more than 50 ms. It **never
bursts physics to catch up**.

Wall-clock official mode is **refused** outright — the official world is sim clock only (audit finding 11).

---

## 7. The three worlds

Every policy is tested in three independent physics backends. All three use the **same measured plant** (P50
legs, 14 N·m / 34 rad/s wheel) and the same slope handling, so a difference between them is a difference in
*scenario and scorer*, not in motors.

```mermaid
flowchart TB
  POL["policy: final.pt + deploy.yaml"]
  subgraph DRIVE["drive world"]
    D1["s2r_hil.py / hil.py<br/>sim2real_bench drive_world_s2r"]
    D2["30 tracks, s2r profiles, physics faults"]
    D3["scorers: bench_std, gate_s2r, battery, om adapter"]
    D1-->D2-->D3
  end
  subgraph ENVS["envsuite world"]
    E1["body.py / hil.py --suite es*<br/>envworld.py to sim2real-bench/envsuite"]
    E2["scenario + trial grid, MeasuredPlant v1.2.3"]
    E3["scorer: the suite's own pass rule"]
    E1-->E2-->E3
  end
  subgraph OFFW["official world"]
    O1["official_hil.py / hil.py --suite ob*<br/>official_bench_package"]
    O2["package scenes, HardwareActuator, sim clock only"]
    O3["scorer: rollout_engine._grade_rollout, unchanged"]
    O1-->O2-->O3
  end
  POL --> D1
  POL --> E1
  POL --> O1
```

### 7.1 Drive world (`s2r_hil.py`, `hil.py` default)

The bench's own world: the tracks, the bench cases, the physics faults, with the Pi computing the actions and the
Mac stepping physics.

**Track index map (merged drive world):**

| Index | Name | Notes |
|---:|---|---|
| 0 | flat | |
| 1 | slippery | **STRESS**: ice patches μ 0.08–0.15 on 30 % of the lane |
| 2 | rough | 10 m blocks of bumps up to 5 cm |
| 3 | field course | the team's field course |
| 4 | obstacles | **UNSCORED**: 12 cm stairs and rubble, 15 cm curb (above the 10 cm spec) |
| 5 | temple | **UNSCORED**: 126 stairs, 7–14 cm risers |
| 6 | drag strip | the scene plane |
| 7 | hills | 5 m flat, 90 m hills, 5 m flat |
| 8 | pitch | football pitch, 10 segments of 10 m |
| 9 | marble hall | **STRESS**: wet spots μ 0.12 |
| 10 | washboard | ripple length 1.2 → 0.35 m, depth 1 → 2.5 cm |
| 11 | slalom | cones |
| 12 | gusts | **STRESS**: side-wind pulses up to 130 N / 26 N·s, five zones |
| 13–14 | ramp 15, ramp 25 | `--extra-tracks` |
| 15–24 | `rand 01` … `rand 10` | procedural, `--extra-tracks` |
| 25–29 | soft turf, wet grass, dry sand, mud, mixed soft | `--terra`; 29 is **STRESS** (wet-marble patch μ 0.15) |

Finish line is x = 100 m per track (temple sets its own).

**s2r profiles** (`sim2real_bench/s2r.py` — `RANGES`, sampled once per episode):

| Profile | Character | act delay ms | obs delay ms | jitter | drop | motor | kp/kd | μ scale | mass kg | CoM cm |
|---|---|---|---|---|---|---|---|---|---|---|
| `off` | nothing at all; bit-identical to the original path | 0 | 0 | 0 | 0 | 1.0 | 1.0 | 1.0 | 0 | 0 |
| `neutral` | **IDEAL** — every spread and noise zero | 0 | 0 | 0 | 0 | 1.0 | 1.0 | 1.0 | 0 | 0 |
| `realistic` | hardware-class literature estimate, **UNVERIFIED** | 2–10 | 1–6 | ±1 | 0.3 % | 0.97–1.03 (×0.92–1.04 global) | 0.97–1.03 / 0.95–1.05 | 0.85–1.10 | ±1.0 | ±1.5 |
| `standard` | **headline**: realistic + moderate timing. Deliberately not a stack of worst cases | 4–14 | 2–8 | ±2 | 1 % ×2 | as realistic | as realistic | 0.85–1.10 | ±1.0 | ±1.5 |
| `organiser` | **HIL default**: standard + wider friction | 4–14 | 2–8 | ±2 | 1 % ×2 | as realistic | as realistic | 0.85–1.15 | ±1.0 | ±1.5 |
| `nominal` | the bench's promotion profile | 0–20 | 0–10 | ±2 | 1 % | 0.85–1.05 | 0.90–1.10 | 0.85–1.10 | ±1.5 | ±2.0 |
| `combined` | nominal sensors + MK9 physical extensions (soft-ground wheel compliance `solref` 0.01–0.03) | 2–30 | 1–12 | ±2 | 1 % | 0.85–1.05 | 0.90–1.10 | 0.85–1.10 | ±1.5 | **±5.0** |
| `delay_x` | **STRESS**: extreme timing only, every other fault neutral | 20–45 | 10–25 | ±5 | 4 % ×3 | 1.0 | 1.0 | 1.0 | 0 | 0 |
| `hard` | **STRESS**: everything worst case | 0–30 | 0–20 | ±4 | 3 % | 0.80–1.05 | 0.85–1.15 | 0.70–1.10 | ±2.5 | ±3.0 |

Also per profile: `gyro_noise`, `gyro_bias`, `gyro_walk`, `tilt_bias_deg` (mount misalignment rotates gravity
**and** the gyro axes), `jpos_noise`, `jpos_quant`, `jvel_noise`, `obs_dropout` / `obs_drop_burst`,
`leg_damping`, `leg_friction`, `wheel_damping`, `wheel_friction`, `rolling_scale`, `battery_drop` over
`battery_ramp_s` (60 s linear).

> `gyro_walk` was **5e-4** and is now **2e-5** rad/s/√step — the old value was ~1000× a MEMS-class bias drift.
> `hard` keeps **1e-3** on purpose, as a stress case.

**Suites inside the drive world** (legacy `s2r_hil.py`): `quick`, `standard`, `stairs`, `full`, `organizer`.

**Non-compute hardware transport delays stay ON** in the drive world: the profile's `obs_delay_ms` /
`obs_jitter_ms` (CAN encoder + IMU age) and `loop_jitter_ms` are preserved, and real Pi compute latency +
`--bus-delay-ms` (2 ms CAN write floor) latches on the 200 Hz motor loop.

### 7.2 envsuite world (`body.py`, `hil.py --suite es*`)

A `sim2real-bench` environment stepped one physics step at a time, plus `settle()` (gravity sag before t = 0).
Plant: `MeasuredPlant` suite **v1.2.3** — P50 legs + 14 N·m / 34 rad/s wheel; the `deploy.yaml` actuator block
is **ignored** (audit finding 2).

Scenario families: `terrain_sweep_flat`, `terrain_sweep_uneven`, `terrain_sweep_stairs`, `top_speed_fine`,
`dash_standing`, `dash_standing_payload`, `turn_at_speed`, `composite_60s`, `stress_*` (payload, voltage, kt, kp,
friction, push, rolling, obstacle, slope, stairs, drop, …). Built-in body scenarios: `flat_cruise`, `ripples`,
`curbs`, `push`.

Pick one trial with `env_id:trial_name`. **A bare env id used to run one trial of several — now every trial is
its own case** (audit finding 22). Live counts: `es` **158**, `es-quick` **15**.

The envsuite scorer reads `envworld.summary()["pass"]` — the suite's own pass rule. It used to read a key the
report never had, so **every envsuite run scored FAIL** (audit finding 4).

### 7.3 Official world (`official_hil.py`, `hil.py --suite ob*`)

The organisers' own package, run with the policy on the Pi. **The verdict is the package's, unchanged.**

| Property | Value |
|---|---|
| Plant | **always** the package's `HardwareActuator` — it used to fall back to the `deploy.yaml` DC law when a case named no motor keys (audit finding 6) |
| Summary & grading | the package's own `rollout_engine._grade_rollout`; creep, speed and yaw ratios used to be hard-coded with a wrong fall rule and no battery sag (audit finding 7) |
| Clock | **sim only**; wall-clock is refused (audit finding 11) |
| Torque-dwell rule | **measured and shown, not applied** — the package has no torque rule |
| Package timing keys | **stripped** by the rig adapter; HIL's REAL + MODEL replaces them |
| `MUJOCO_GL=egl` | the environment is restored after the import; the leak used to break every later subprocess on macOS (audit finding 10) |
| Parity check | `scripts/official_parity.py` — 7 scenarios agree with the package |

Suite counts: `ob-edges` **25**, `ob-quick` **20**, `ob-realistic` **25**, `ob-stress` **9**, `ob-all` **25**.
B1_latency edges are Mac-only and are dropped on the rig; prefer `--ob-pick pi_nominal` for the minimum append.

---

## 8. Every mode of operation

### 8.1 The front end: `hil.py`

Seven subcommands. They import **lazily**, so `runtime pi` on the Pi does not pull MuJoCo or the catalog.

```mermaid
flowchart TD
  q{"What do you need?"}
  q -->|"score a suite / stage / official"| bench["bench"]
  q -->|"one case, or replay a job"| run["run"]
  q -->|"live stick + HUD"| cockpit["cockpit (mjpython)"]
  q -->|"is the Pi fast enough?"| rtPi["runtime pi --threads-sweep"]
  q -->|"latency post-mortem"| rtRun["runtime run --from report.json"]
  q -->|"how long will it take?"| rtEst["runtime estimate"]
  q -->|"what is in a suite?"| list["list / list --removed / list --limits"]
  q -->|"what factors resolve to?"| factors["factors --world"]
  q -->|"join farm lanes"| merge["merge"]
  q -->|"start the brain"| onboard["onboard.py (on the Pi)"]
```

| Mode | Runs on | Needs a brain? | Use |
|---|---|---|---|
| `onboard.py` | **Pi** | — | *Is* the brain. Required before `bench` / `run` / `cockpit` |
| `hil.py list` | Mac | no | Suites and case counts |
| `hil.py list --removed` | Mac | no | The 48 removed cases + the 64 stress cases, each with its reason |
| `hil.py list --limits` | Mac | no | Every physical limit and where it comes from |
| `hil.py factors --world drive\|envsuite\|official` | Mac | no | Preview resolved Part B factors and their REAL/MODEL/RIG tag |
| `hil.py runtime pi <policy> --threads-sweep 1` | **Pi** | no | Compute budget; writes `<stem>_threads.json`; unlocks a gated bench |
| `hil.py runtime estimate --suite …` | Mac | no | Wall-time estimate |
| `hil.py runtime run --from <report>.json` | Mac | no | Latency aggregate after a bench |
| `hil.py run --case <id>` / `--job <file>` | Mac | **yes** | One case, or replay a job, with optional viewer |
| `hil.py bench --suite …` | Mac | **yes** | Score a suite / stage / official package → PASS / FAIL / RERUN |
| `hil.py merge laneA laneB laneC` | Mac | no | One verdict for a farm |
| `mjpython hil.py cockpit` | Mac | **yes** | Live stick + tracks + HUD |

**Modes are not a sequence.** Pick what you need. Only the [policy ladder](#20-the-operator-day-plan) is ordered.

### 8.2 Older entry points (still work)

| Entry point | World | Notes |
|---|---|---|
| `s2r_hil.py run \| bench \| cockpit \| replay` | drive | `--kp-derate`, `--thermal-derate`, `--drive-model`, `--wheel-model`, `--brake-model` live **only** here |
| `body.py --scenario …` | envsuite | has its own torque law; `--list` prints scenarios |
| `official_bench_package/run_benchmark.py` | official | Mac-only; the Pi path is `hil.py bench --suite ob-*` |

### 8.3 `runtime pi` — the compute gate

```bash
# on the Pi
python ops_kit/hil/hil.py runtime pi dark/submission/final.pt --with load_sim --threads-sweep 1
```

Writes `runs/hil_runtime/<stem>_threads.json` with `policy_sha256`, `deploy_sha`, `created_at`, `chosen`.

| Rule | Value |
|---|---|
| **SAFE** | p99 **< 0.60 × 20 ms = 12 ms** (`SAFE_P99_FRAC = 0.60`) |
| Preferred threads | **1** (measured best on a `+cpu` Pi; required on `+cu*`) |
| Freshness for a gated bench | **< 24 h** and the **same** `policy_sha256` + `deploy_sha` |
| Bypass | `--gate off` |

A board whose verdict is *"over"* is refused by the gate before a run.

Lower-level alternative: `ops_kit/rpi4/latency_check.py <policy> --iters 200 --budget-ms 20`.

### 8.4 `cockpit` — live free drive

```bash
mjpython ops_kit/hil/hil.py cockpit --policy <final.pt> --extra-tracks --terra \
  --realism eval --cycle organiser,neutral --pi 10.42.0.2
```

| Control | Action |
|---|---|
| Stick | command velocity (Mac pad, else Pi USB) |
| Y / X | next / previous track |
| B | restart lane (applies a pending F7 preset) |
| F6 | camera: chase → orbit → free |
| F7 | cycle `--cycle` presets (at next restart) |
| Esc | quit |

HUD: motion, health (CoT / falls / dwell), command path + RF miss, Pi REAL (p50/p99, threads, load_sim),
REAL/MODEL/RIG latency, preset + factor digest.

A cockpit session builds no job, so the factor plan's `flag` bucket — encoder bias, AHRS, impact vibration, CAN
skew and the rest of the sensing stack — used to reach only `body.py` and was silently absent from every cockpit
run. The session now arms it before the world starts, and an F7 preset change rebuilds the sensor stack on the
new numbers. What a preset change still cannot reach mid-session (the ground, the actuator envelopes, the delay
model) is **named** in the HUD line rather than covered by a blanket "flags from session start".

Sim steps **only when the Pi replies** (viewer open too). Network silence pauses and **resends the same tick id**
(the Pi caches it — no history drift). `--overrun late` (default) applies late Pi answers and shifts the next
sensor; `--overrun drop` is an optional stress test. Session log under `ops_kit/runs/hil_cockpit/<time>/`,
replayable with `s2r_hil.py replay --session …`.

With `--view` a run has **no time cap** — it ends on a fall or when the window is closed — and the window shows
judged metrics (cmd vs body, roll/pitch vs the 70° cut, distance, falls/self-col, Pi compute/temp).

### 8.5 The brain: `onboard.py`

```bash
ssh xterra-pi-lan '. ~/.xterra_env && cd ~/xterra/ops_kit/hil && \
  python onboard.py --policy ~/xterra/policies/my_policy/final.pt'
```

Prints `listening on 0.0.0.0:47010`, then one status line per second once the body connects.

**One tick** (`controller.py`): raw sensors → observation (`cmd`, `gyro`, `projected gravity`, `q_rel`, `dq`,
`last_action`) → history ×N → `final.pt` (TorchScript) → scale, offset, clip → 16 motor targets.
Sizes and history layout come from the policy's **own** `deploy.yaml` (`resolve_history_layout`).
`reset_policy_state=False` by default, matching real hardware and `DARK_ORG_RESET=0`.

**Safety, exactly as on a robot:**

| Watchdog | Timeout | Action |
|---|---|---|
| `SENSOR_TIMEOUT` | **0.1 s** | Send nothing — the motors hold their last targets |
| `RADIO_TIMEOUT` | **0.5 s** | Command `0 0 0` → repo stance pose (`ACT_DAMP`) |
| `run_id = 0` | — | Handshake probe; **never** primes policy state |

**Warm-up.** The Pi warms the policy before it starts (TorchScript's first calls take about a second each) and
restores initial policy state so episode 1 starts cold. Subsequent runs preserve TorchScript internal buffers by
default; `--reset-policy-per-run` is opt-in.

**The busy Pi** (`hwload.py`, `--load-sim hw|auto|off`): the robot's other onboard daemons — 200 Hz motor +
200 Hz IMU + 50 Hz RC — running next to the policy, contending for the single 1 MB L2 cache, so `compute_ms`
includes that contention. **On by default** (`auto` = on when the process really is on a Linux ARM board),
because it changes only how *honest* `compute_ms` is, never how the robot behaves.

**Logging.** `--log onboard_ticks.csv` writes per tick: compute time, sensor age, `t_sim`, CPU temp/freq,
undervolt flag, `pi_dwell_ms`. The log and the 1 Hz status line are written by a **background thread**.
`--log-ram auto` (default) writes to `/dev/shm` during the run and copies out on exit.

**Debug-only delay injection.** `--inject-delay-ms 30 --every 50` forces a slow tick (counted inside
`compute_ms` / `dwell_ms`). The Mac **refuses** a normal `bench` / `run` when the Pi advertises injection in its
handshake; `--allow-inject-delay` is diagnostics only. Restart `onboard.py` without it before any scored suite.

---

## 9. The case universe and how it was filtered

### 9.1 The raw catalogs

Eight source catalogs feed the drive world. Official is a **third backend**, not part of them.

```
49 (std) + 23 (gate) + 36 (env) + 27 (bat) + 78 (om) + 36 (rob) + 44 (g6) + 5 (terra) = 298 raw drive cases
```

| Catalog | Raw | Source | Contents |
|---|---:|---|---|
| `std` | 49 | `sim2real_bench/bench_std.py` (47) + HIL extras (2) | quick 4, standard 16, stairs 5, `ev_*` stick sweep 24, diag 2; extras `ramp25_stand`, `ramp25_hold` |
| `gate` | 23 | `sim2real_bench/gate_s2r.py` | run, peak, roll ×6, hands ×3, turn ×3, spin, brake, push ×4 |
| `env` | 36 | `sim2real_env/bench_std.py` + rand | 24 `ev_*` stick sweep and 2 diag (now duplicates of the `std/` ones), 10 `rand 01..10` |
| `bat` | 27 | `dark/sf28_full/bench/battery.py` | 33 − 6 names already in `std`: brake, cot, field, gusts, hills, marble, obst, pitch, push, rough, temple, wash |
| `om` | 78 | `ops_kit/bench/cases.py` | `om_flat` 17, `om_ramp` 8, `om_payload` 7, `om_push` 2, `rw` 7, `ps_friction` 3, `ps_payload` 12, `ps_push` 6, `ps_terrain` 4, `ps_yaw` 5, `dash` 7 |
| `rob` | 36 | `sim2real-policy/scripts/sweep_robustness.py` | payload mass 8, com_offset 7, friction 10, push_force 8, push_duration 3 |
| `g6` | **44** | `gate6_s2r_launch.build_all_cases()` | L (launch) **8** = {ideal, realistic} × cmd {4,6,9,11}; S (s2r) **36** = `G6_S_PROFILES` {combined, hard, delay_x} × 6 grounds × 2 (cmd, seed) |
| `terra` | 5 | hybrid_gait terra soft tracks | soft turf, wet grass, dry sand, mud, mixed soft (tracks 25–29) |
| **Total drive** | **298** | | official is a separate backend |

> **Why 298.** The 4 Dec inventory had 260: `G6_S_PROFILES` held only `hard` and `delay_x` (S = 24, g6 = 32) and
> `std` had 23. `combined`, the profile stage 6 actually scores, was added (g6 = 44, all 12 extra `hard` / `delay_x`
> rows are stress), and on 6 Dec `sim2real_bench/bench_std.py` gained the stick sweep and diag holds (std = 49),
> whose 26 `env/` twins are removed as duplicates. **Every downstream count is unchanged** (`everything` 222,
> `ladder` 214): stage 3 runs the `std/` copies.

Separate worlds: envsuite `es` (185 raw trials → 158 scored), official `ob` (34 package edges → 25 + 9 stress).

### 9.2 Filter 1 — dedup

Ten names sit in both `std` and `gate`. The ladder keeps the **`std/`** copy and drops these `gate/` duplicates
(`GATE_DUPES_DROPPED`):

`push_5`, `hip_push_5`, `roll_flat_2`, `roll_rough_2`, `rough_6`, `rough_full`, `slip_6`, `slip_full`, `spin`,
`turn_5`

Two of those ten (`slip_6`, `slip_full`) are already **stress** on both sides, so the dedup removes **8** cases
from `everything` → that is exactly the gap between `everything` **222** and `ladder` **214**.

The **13 gate-only** cases kept (they go into stage 3):

`brake_full`, `hands_off_5`, `hands_off_7`, `hands_off_9`, `hip_push_6`, `peak_full`, `push_2`, `roll_flat_1`,
`roll_flat_3`, `roll_rough_1`, `roll_rough_3`, `turn_2`, `turn_8`

### 9.3 Filter 2 — the realism pass (`physical_limits.py`)

> **A HIL result is only a readiness result when every stress in the run is one the real robot can meet on the
> day.** A case, a factor value or an s2r profile outside that is a **STRESS** run: still runnable on request
> (`--allow-stress`), **never part of a stage, the ladder or a readiness verdict**.

Three kinds of case are **not physical at all** and are dropped from the catalog entirely:

| Kind | Meaning |
|---|---|
| `ideal` | A world with no delay spread, no noise and no parameter error — a *mathematical* robot |
| `duplicate` | The same world and the same command under a second name — it would count one result twice |
| `simulator` | A knob of the simulator (`sim_timestep`, `solver_iterations`), not of the robot |

### 9.4 The limits table (`hil.py list --limits`)

Every limit names its source. **A limit with no source is not in the file.**

| Limit | Value | Source |
|---|---:|---|
| `payload_kg` | 10 | organisers: 10 kg box (`organizer_parity.PAYLOAD_KG`) |
| `com_xy_cm` | 7 | organisers: box CoM within ±7 cm |
| `com_z_cm` | 14 | organisers: box CoM 14 cm above the trunk |
| `push_n` | 250 | organisers: 250 N push |
| `push_ns` | 25 | organisers: 250 N for 0.1 s = 25 N·s |
| `slope_deg` | 25 | organisers: ramps up to 25° (official `hardware_filter`) |
| `side_deg` | 10 | official `hardware_filter`: side slope up to 10° |
| `obstacle_m` | 0.10 | organisers: obstacles up to 10 cm |
| `mu_min` | 0.30 | `surfaces.py`: dry marble 0.30–0.45 is the slickest floor named for the venue |
| `mu_margin` | 1.3 | official `hardware_filter`: μ ≥ 1.3 × tan(slope), or **any** robot slides |
| `delay_ms` | 30 | organisers: about 20 ms, worst 30 ms of command + sensor delay |
| `jitter_ms` | 10 | official `hardware_filter`: timing jitter up to 10 ms |
| `frame_drop` | 0.03 | official `hardware_filter`: at most 3 % lost frames |
| `torque_min` | 0.70 | official `hardware_filter`: leg torque (kt × voltage) not below 0.70 |
| `gain_lo` / `gain_hi` | 0.80 / 1.20 | official `hardware_filter`: PD gain error 0.8–1.2 |
| `gyro_bias` | 0.04 | official `hardware_filter`: gyro bias up to 0.04 rad/s |
| `joint_friction_nm` | 0.45 | `factor_registry`: leg joint Coulomb friction cap (1.0 was 5× the XML) |
| `wheel_friction_nm` | 0.12 | `factor_registry`: wheel motor Coulomb friction cap |
| `wheel_no_load_lo` / `_hi` | 33 / 35 | measured wheel motor no-load |

Supporting constants: `ROBOT_MASS_KG = 22.9` (dhav1w model — envsuite converts a push given as a speed change
into `mass × dv / t`); `ROUNDING = 1.01` (the suite's "1.1 m/s" push is 252 N on the bare robot; 1 % is rounding,
not stress); `IDEAL_PROFILES = ("off", "neutral")`.

### 9.5 The funnel

```
raw drive catalogs (std 49 + gate 23 + env 36 + bat 27 + om 78 + rob 36 + g6 44 + terra 5)       298
  │
  ├─ removed: not a physical robot, or a second copy        -35  (env 26 copies of std,
  │                                                              g6 4 ideal, om 3, rob 2)    ▶ 263
  │
  └─ stress: outside physical_limits.py                     -41  (g6 24, rob 9, std 2,
                                                                  gate 2, bat 2, om 1,
                                                                  terra 1)                   ▶ 222
suite `everything`                                                                             222
  │
  └─ dedup: the 8 remaining gate/ copies of std/ cases       -8                              ▶ 214
suite `ladder`  (ordered, disjoint, stages 1-7)                                                214
  │
  └─ of which UNSCORED (stairs / drops: run and reported, in no pass rate)                      8
        std/obstacles_15, std/temple_{1,2,24,3}, bat/obst_1.5, bat/temple_2.4, om/rw_stairs8_vx1

other worlds:  envsuite  185 raw -> 13 removed, 14 stress, 158 scored (23 of them unscored)
               official   34 edges -> 9 stress, 25 scored

                        0        50       100       150       200       250        298
raw drive        298    ████████████████████████████████████████████████████████████████
everything       222    ████████████████████████████████████████████████
ladder           214    ██████████████████████████████████████████████
envsuite scored  158    ██████████████████████████████████
stress (all)      64    ██████████████
official scored   25    █████
removed           48    ██████████
unscored (all)    31    ███████
```

| Bucket | Count | Where it lives | How to run it |
|---|---:|---|---|
| **Scored** | drive ladder **214**, envsuite **158**, official **25** | every scored suite | normal |
| **Stress** | **64** = suite `stress` 55 (41 drive + 14 es) + `ob-stress` 9 | suites `stress`, `ob-stress` only | `--allow-stress`; the report says *"STRESS / DIAGNOSTIC, not a readiness verdict"* |
| **Removed** | **48** (env 26, es 13, g6 4, om 3, rob 2) | nowhere | not runnable; `hil.py list --removed` names each with its reason; a stage that named a removed duplicate runs the kept copy |
| **Unscored** | **31** (es 23, std 5, bat 2, om 1) | inside their suites | run and reported, **in no pass rate** |

**Selected vs cut, one line each.** Nothing is removed by hand. `physical_limits.py` classifies each spec when the catalog loads. The 214 selected scenarios are listed in [section 10](#10-the-214-scenarios-highlighted).

| Decision | N | In a readiness verdict? | One-line reason |
|---|---:|---|---|
| **Selected — the ladder** | **214** | yes (8 stairs/drops are reported and left out of the rate) | The cases a physical robot can meet, one copy each |
| **Removed** | **48** | no. Not runnable | Not a physical robot, or a second name for a case we kept |
| **Stress** | **64** | no. `--allow-stress` only | Outside a limit in `physical_limits.py`. The report says STRESS / DIAGNOSTIC |
| **Unscored** | **31** | run and reported, in no pass rate | Stairs and drops. 8 of them sit inside the 214 |
| **Ladder skip** | **8** | the `std/` copy is the one that is scored | `gate/` twin of a `std/` case. Same run, counted once |

Suite `everything` is **222** realistic drive cases. The ladder drops the 8 `gate/` twins and is **214**.

### 9.6 The 48 removed, with reasons

| Count | Cases | Reason |
|---:|---|---|
| 26 | `env/ev_*` (24), `env/hold_5_t0`, `env/hold_5_nosteer` | duplicate of `std/<same name>` (same world, command and scorer); stage 3 runs the `std/` copy |
| 12 | `es/stress_{cmd_delay,drop,friction,kp,kt,obs_delay,obstacle,payload_mass,push,rolling,slope,voltage}` at their zero/one level | duplicate of `es/top_speed_fine:vxp2_00` (same course, schedule, payload and stress) |
| 1 | `es/stress_payload_com:payload_com_p0_00_p0_00_p0_07` | duplicate of `es/stress_payload_mass:payload_mass_p10_00` |
| 4 | `g6/L_ideal_flat_cmd{4,6,9,11}` | profile `neutral`: no delay spread, no sensor noise, no parameter error (a mathematical robot) |
| 1 | `om/dash_vx11` | duplicate of `om/dash_full` |
| 2 | `om/ps_uneven10_vx+2`, `om/ps_uneven10_vx+4` | duplicate of `om/ps_uneven5_vx+{2,4}` |
| 1 | `rob/com_kg10_x+0.00_y+0.00` | duplicate of `rob/payload_cmd1_kg10` |
| 1 | `rob/push_dur0.1_f250` | duplicate of `rob/push_f250_cmd1` |

### 9.7 Why the 64 are stress

| Group | N | Why |
|---|---:|---|
| s2r profile `hard` (g6 S) | 12 | delay 35 ms (mean action 15 + sensor up to 20) above 30 ms; torque can fall to 0.68 of nominal (below 0.70); leg friction up to 0.6 N·m (cap 0.45); wheel friction up to 0.2 N·m (cap 0.12) |
| s2r profile `delay_x` (g6 S) | 12 | delay 57.5 ms (mean action 32.5 + sensor up to 25) above 30 ms; jitter 12 ms above 10; lost frames 0.04 above 0.03; MODEL fixed delay 32.5 ms above 30 |
| official hardware filter | 9 | `ob-stress` |
| floors below μ 0.30 | 11 | `std/slip_6`, `std/slip_full`, `gate/slip_6`, `gate/slip_full` (track 1, ice μ 0.08–0.15 on 30 % of the lane); `bat/marble_6` (track 9, μ 0.12); `terra/mixed_soft` (track 29, μ 0.15); `rob/friction_mu0.1_cmd1`, `rob/friction_mu0.2_cmd1`, `rob/friction_mu0.2_cmd1.5`; `es/stress_friction` at μ 0.08 / 0.15 |
| payload above spec | 7 | `rob/payload_cmd{1,1.5}_kg{15,20}`; `es/stress_payload_mass` 15 / 20 kg; `es/stress_payload_com` 20 cm high (spec 10 kg / 14 cm) |
| push above spec | 4 | `rob/push_f300_cmd1` (300 N); `rob/push_dur0.2_f250` (50 N·s); `es/stress_push` 343 N, 458 N (spec 250 N / 25 N·s) |
| simulated delay 40–60 ms | 3 | `es/stress_cmd_delay` 40 / 60 ms, `es/stress_obs_delay` 40 ms (spec 30 ms) |
| gusts | 1 | `bat/gusts_4` — track 12: side-wind pulses up to 130 N and 26 N·s, five zones (a 25 m/s gale on this body) |
| side slope 15° | 1 | `om/rw_cross15_vx0` (limit 10°) |
| obstacle 15 cm | 1 | `es/stress_obstacle` (spec 10 cm) |
| drops 20 cm and 2 m | 2 | `es/stress_drop` (spec 10 cm) |
| kp ×0.6 | 1 | `es/stress_kp` (gain band 0.8–1.2) |
| **Total** | **64** | |

### 9.8 How a mathematical case is ruled out

A case is dropped when it does not describe a robot, or when it is a second name for a run already in the
catalog. `physical_limits.py` classifies each spec when the catalog loads, and `_job_checks` refuses a job
whose resolved factors fall outside the same limits (exit 2, unless `--allow-stress`).

| Check | What it catches | What happens |
|---|---|---|
| Profiles `off` and `neutral` | Every spread and every noise is zero | Kind `ideal`. The four `g6/L_ideal_*` rows are **removed**. Sets 01 and 02 used to be `ideal_clean` / `ideal_lpf`; they are `nominal_clean` / `nominal_lpf`, with the modelled latency left on |
| Same signature | Same world, command and scorer, or the same envsuite course | Kind `duplicate`. The second id is **removed** and the reason names the id we kept |
| `sim_timestep`, `solver_iterations` | A knob of the simulator | **Refused** as a robot factor |
| Resolved factors | Payload, push, slope, μ, delay, jitter, frame drop, torque, gains, friction, wheel no-load | A value past `hil.py list --limits` is **stress**. A stage never contains one |
| Delay sum | CAN write + controller lag + sensor age, plus the 2.5 ms motor-frame wait (`--fixed-delay-ms` stands in for CAN write and the motor frame) | The sum the run applies is what is checked, against **30 ms**. Never a hard-coded 4.5 ms |
| `motor_strength_global × supply_voltage` | Independent floors multiply to 0.80 × 0.85 = 0.68 | Product must be at least **0.72**. 0.80 × 0.90 = 0.720 is the voltage that pairs with the motor floor |
| Slope and grip | μ below 1.3 × tan(slope) | Any robot slides. The job is **refused** |
| Wheel no-load | W outside 33–35 rad/s | **Refused** before any clip. Unset means the measured 34 |
| A factor the world does not model | Listed under `not_applied` | Never silently dropped |
| Standstill | Sign of a speed | Judged by **distance crept** |
| Torque ratio | A denominator that goes to zero | Divides by **the motor's size at that speed** |

The 50 named sets were walked back onto those limits. Each old value was past a limit; the set now sits on the
limit. Current tokens are `factor_sets.py`; the history is [Part B §9](PART_B_PHYSICAL_FACTOR_SETS.md#9-validation-appendix--how-the-sets-reached-the-limits).

| Set | Was | Now | Why |
|---:|---|---|---|
| 01, 02 | `ideal_clean`, `ideal_lpf` (`--without model`) | `nominal_clean`, `nominal_lpf` | An ideal robot is not a robot |
| 32 | kp 0.75; motor × voltage 0.80 × 0.85 = 0.68 | kp 0.80; supply 0.90 | Product floor |
| 33 | joint friction 0.6 N·m | 0.45 | Friction cap |
| 35, 45 | push 270 N | 250 N (`harsh_push250`, `edge_push`) | The organisers' push |
| 36, 38, 46, 50 | frame drop 0.04–0.06 | 0.03 | At most 3 % lost frames |
| 41, 50 | actuation lag 20 ms (sum 32 ms), then 18 ms | **15 ms** (29.5 ms once the 2.5 ms motor-frame wait is in the sum) | MODEL delay sum ≤ 30 ms |
| 21–50 eval default | actuation lag 20 ms (32.5 ms with the motor frame) | **17 ms** (29.5 ms) | The sum counts the motor-frame wait |
| 31 | actuation lag 18 ms (30.5 ms with the motor frame) | **17 ms** (29.5 ms) | Same |
| 42 | motor 0.75, kp 0.65, supply 0.75, product 0.56 | motor 0.80, kp 0.80, supply 0.90 | Product floor |
| 43 | joint 1.0, wheel 0.2, backlash 0.01, compliance 0.001 | 0.45 / 0.12 / 0.008 / 0.0008 | Caps |
| 48 | 25° with 10 kg and motor 0.80 | 25° with 5 kg and motor 0.85 | Combined edge |
| 49 | motor 0.75, joint 0.8 | motor 0.80, joint 0.45; backlash stays 0.01 | Caps |
| 41–50 | names `stress_*` | names `edge_*` | On the limit, not past it |
| 21–50 | `wheel_speed_mode` damp / v_nl | gone | One absolute no-load speed, 34 rad/s |

`tests/test_physical_limits.py` checks all 50 sets. A Sobol draw that fails a check is skipped and the next
index is tried. `--with` that fails is exit 2.

### 9.9 Left in on purpose

- **Commands of 5, 7 and 11 m/s against a rolling ceiling of 34 rad/s × 0.086 m = 2.92 m/s.** These are the
  organisers' commands. Above the ceiling the wheel law brakes (back-EMF), so more speed has to come from the
  legs. All three worlds use the same wheel law.
- **`std/ev_*` (the 24-case stick sweep) is scored on survival only: no fall.** It does not check tracking.
- **The organiser profile adds a 250 N push to plain hold cases.** That is the organisers' event schedule.

---

## 10. The 214 scenarios, highlighted

These are the scenarios a readiness verdict is allowed to use. Seven stages, disjoint. A case sits in one stage.
The same `(case, factor set)` is never run twice.

**214 scenarios × 10 factor sets = 2140 jobs, plus `official_min_1` = 2141.** On one board that is about 12.3 h
(736.8 min). On the three-board farm it is about 4.1 h.

Eight of the 214 run and are reported, and they stay out of the pass rate (stairs and drops above the 10 cm
obstacle spec): `std/obstacles_15`, `std/temple_{1,2,24,3}`, `bat/obst_1.5`, `bat/temple_2.4`, `om/rw_stairs8_vx1`.

### 10.1 Design rules

- **Disjoint.** No case appears in two stages. The same `(case_id, set_id)` is never run twice.
- **Toughness is catalog order, not case duration.** Stage 2 holds `temple_*` and `ramp25_*`, which are longer
  than some stage 3 flats. They stay in stage 2.
- **One full batch per stage.** Each stage gets all ten sets of its batch. Do not split a batch across stages.
- **Stop on FAIL or RERUN.** This is the only ordered path in the whole system.

```mermaid
flowchart LR
  g["gate: stage1_smoke<br/>needs fresh threads.json"]
  s1["1 smoke<br/>7 cases · B1"]
  s2["2 core<br/>14 · B2"]
  s3["3 command<br/>39 · B3"]
  s4["4 plant<br/>50 · B4"]
  s5["5 tracks<br/>14 · B4"]
  s6["6 gate6<br/>16 · B5"]
  s7["7 organiser<br/>74 · B5"]
  ob["official_min_1<br/>1 job, no overlays"]
  g --> s1 --> s2 --> s3 --> s4 --> s5 --> s6 --> s7 --> ob
  g -.-> s4
```

### 10.2 The ladder at a glance

| # | Suite | Cases | Batch | Jobs | Wall (1 board) | Track flags | Role |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | `stage1_smoke` | **7** | 1 | 70 | 37.4 min | — | Cable + policy alive |
| 2 | `stage2_core` | **14** | 2 | 140 | 86.8 min | — | Rest of `std` + HIL ramps |
| 3 | `stage3_command` | **39** | 3 | 390 | 93.0 min | — | Command space + gate-only |
| 4 | `stage4_plant` | **50** | 4 | 500 | 135.1 min | — | Battery + robustness, known tracks |
| 5 | `stage5_tracks` | **14** | 4 (reuse) | 140 | 176.9 min | `--extra-tracks --terra` | Procedural + soft ground |
| 6 | `stage6_gate6` | **16** | 5 | 160 | 27.6 min | `--extra-tracks --terra` | Gate6 engineering |
| 7 | `stage7_organiser` | **74** | 5 (reuse) | 740 | 180.0 min | — | Organiser bench |
| — | **ladder** | **214** | `stage` | **2140** | **736.8 min ≈ 12.3 h** | per stage | |
| 7b | `official_min_1` | 1 | **none** | **1** | — | — | Day closeout |
| | **Day plan** | | | **2141** | **≈ 4.1 h on three boards** | | |

```
wall time per stage, one board (minutes)
stage1_smoke      ██████████                       37.4
stage2_core       ███████████████████████          86.8
stage3_command    █████████████████████████        93.0
stage4_plant      ████████████████████████████████████  135.1
stage5_tracks     ███████████████████████████████████████████████  176.9
stage6_gate6      ███████                          27.6
stage7_organiser  ████████████████████████████████████████████████  180.0
                  0      40      80     120     160     200
```

Note the shape: **stage 5 and stage 7 dominate**, and stage 6 is the cheapest despite being "harder". Duration
follows episode length and track cost, not toughness.

### 10.3 Stage 1 — `stage1_smoke` (7 cases, Batch 1, 70 jobs)

*Cable + policy alive.* Also the **pre-gate** for every later stage.

```
std/hold_5        std/dash100     std/dash100_steer   std/regear_7
std/hold_7        std/push_5      std/rough_6
```

> `std/slip_6` was in the original 8 and is now **stress** — track 1 "slippery" has ice patches μ 0.08–0.15,
> below the venue floor of μ 0.30.

Gate semantics: the gate inherits **profile / realism / link only** — **no** batch overlays, **no** parent
`--with`. It needs a fresh `*_threads.json` (< 24 h, same sha + deploy sha). `--gate off` bypasses both.
The gate used to be a no-op that exited 0 whatever happened (audit finding 18); now its exit code *is* the
verdict.

### 10.4 Stage 2 — `stage2_core` (14 cases, Batch 2, 140 jobs)

*The rest of `std`, plus the HIL ramps.*

```
std/pitch_full    std/rough_full   std/roll_flat_2   std/roll_rough_2
std/turn_5        std/spin         std/hip_push_5    std/obstacles_15
std/temple_1      std/temple_2     std/temple_24     std/temple_3
std/ramp25_stand  std/ramp25_hold
```

`std/slip_full` dropped (track 1, stress). `obstacles_15` and the four `temple_*` are **unscored** — they run
and are reported, but they are in no pass rate (tracks 4 and 5 have risers above the 10 cm obstacle spec).

`ramp25_stand` is judged by **distance crept (0.25 m)**, the organisers' standstill limit — not by *"never below
0.0 m/s for 1.5 s"*, under which 1 mm/s backwards failed and rolling forward passed (audit finding 16).

### 10.5 Stage 3 — `stage3_command` (39 cases, Batch 3, 390 jobs)

*The command space, plus the gate-only cases.*

| Group | N | Cases |
|---|---:|---|
| `std/ev_vx_*` | 10 | `+0, +0.5, +1, +1.5, +2, +2.5, +3, -0.5, -1, -2` |
| `std/ev_vy_*` | 6 | `+0.5, +1, +1.5, -0.5, -1, -1.5` |
| `std/ev_wz_*` | 8 | `+0.5, +1, +1.5, +2, -0.5, -1, -1.5, -2` |
| diag-only | 2 | `std/hold_5_t0`, `std/hold_5_nosteer` |
| gate-only | 13 | `gate/brake_full`, `hands_off_{5,7,9}`, `hip_push_6`, `peak_full`, `push_2`, `roll_flat_{1,3}`, `roll_rough_{1,3}`, `turn_{2,8}` |

The 24 `ev_*` cases require **noclip** and are scored on **survival only** (no fall). They do not check tracking.
The stage names them `env/…` in `catalog.stage_membership()`; those are removed as duplicates of the `std/` cases
and the stage takes the kept copy (`catalog._kept_twin`).

### 10.6 Stage 4 — `stage4_plant` (50 cases, Batch 4, 500 jobs)

*Battery + robustness, on known tracks only.* **No** rand, **no** terra — isolate so a track failure does not
bury plant results.

| Catalog | N | Cases |
|---|---:|---|
| `bat` | 25 | `brake_{4,7,9,9half}`, `cot_{1,2,3,5}`, `field_{4,9}`, `hills_{4,9}`, `obst_1.5`, `pitch_{6,9}`, `push_{0,2,2r,9}`, `rough_{2,4,9}`, `temple_2.4`, `wash_{4,9}` |
| `rob` | 25 | payload `kg{0,5,10}` + `cmd1.5_kg10`; com `x±0.07`, `y±0.07`, `x+0.07_y+0.07`, `x-0.07_y-0.07`; friction `mu{0.4,0.6,0.8,1,1.2}_cmd1` + `mu{0.6,1}_cmd1.5`; push `f{50,100,150,200,250}_cmd1` + `f{150,250}_cmd1.5` + `dur0.05_f250` |

**What was cut.** `bat/gusts_4` and `bat/marble_6` are **stress** (track 12 gusts, track 9 marble hall) → bat 25.
`rob` loses 2 duplicates (`com_kg10_x+0.00_y+0.00`, `push_dur0.1_f250`) and 9 stress cases — μ 0.1 / 0.2 ×3,
payload 15 / 20 kg ×4, push 300 N, push 250 N × 0.2 s = 50 N·s → rob 25. `bat/obst_1.5` and `bat/temple_2.4`
survive but are **unscored**.

`rob` grids may legitimately exceed the Part B `rand` ranges (the catalog owns its own physics); Part B only
overlays motor / voltage / kp / delays / sensing / wheel onto them.

**125 of these 500 jobs carry a factor their world does not model** — each job file lists it under
`not_applied`.

### 10.7 Stage 5 — `stage5_tracks` (14 cases, Batch 4 reuse, 140 jobs)

*Procedural and soft ground.* **Always** `--extra-tracks --terra`.

```
env/rand_01 … env/rand_10        (tracks 15-24, cmd "1:2,0", course scoring)
terra/soft_turf  terra/wet_grass  terra/dry_sand  terra/mud    (tracks 25-28)
```

`terra/mixed_soft` (track 29) is **stress** — it has a wet-marble patch at μ 0.15.
Terra defaults: 12 s, `cmd "1:2,0"`, steer, kind `run`.

This is the most expensive stage per case (176.9 min for 140 jobs).

### 10.8 Stage 6 — `stage6_gate6` (16 cases, Batch 5, 160 jobs)

*Gate6 engineering only.* Both track flags when the case needs tracks 13 / 14 / 25; tracks 0, 2, 10 need neither.

| Group | N | Grid |
|---|---:|---|
| L (launch) | 4 | `realistic` × cmd {4, 6, 9, 11}, seed 0 |
| S (s2r) | 12 | `combined` × 6 grounds × 2 (cmd, seed), 10 s |

Ground → track: `flat`→0, `rough`→2, `ramp15_up`→13, `ramp25_up`→14, `small_bumps`→10, `soft_ground`→25.

Of the raw **44**: the 4 `L_ideal_*` are **removed** (their preset maps to profile `neutral` — a mathematical
robot) and the 12 `S_hard_*` + 12 `S_delay_x_*` are **stress**. What survives is `L_realistic` × 4 commands and
`S_combined` × 6 grounds × 2 = **16**.

`g6` cases carry their own pins, and a g6 `act_delay` becomes the run's **MODEL fixed delay** — it used to be a
`model_fixed_delay_ms` field read by nobody (audit finding 20). **64 of the 160 jobs** carry a factor their
world does not model (`not_applied`).

### 10.9 Stage 7 — `stage7_organiser` (74 cases, Batch 5 reuse, 740 jobs)

*The organiser bench.* Official is **not** in the 74. Track flags: **neither** — the organiser `scene` / ramp
lives in the case spec, not in drive-world merge flags.

| Group | N | Examples |
|---|---:|---|
| `om_flat` | 17 | `vx+0` … `vx+11`, `vx-1`, `vy±0.5`, `wz±1` |
| `om_push` | 2 | `push150_vx5_L/R` |
| `om_ramp` | 8 | `ramp15`/`ramp25` × `vx{+0,+6,+11,-1}` |
| `om_payload` | 7 | `pay10_vx{+0,+3,+4,+5,+6,+8,+9}` |
| `ps_push` | 6 | `push250_{stand,vx3,vx6}_{L,R}` |
| `ps_payload` | 12 | `pay10_{compp14,commm14,compm14,commp14}_vx{+0,+3,+6}` |
| `ps_terrain` | 2 | `uneven5_vx{+2,+4}` |
| `ps_yaw` | 5 | `vx+3_wz±0.5`, `vx+6_wz±0.5`, `vxfull_wz+0.3` |
| `ps_friction` | 3 | `mu{0.4,0.6,1.0}_vx6` |
| `dash` | 6 | `dash_full`, `dash_vx6`, `dash_full_mu0.5`, `dash_full_pay10`, `dash_full_pay10_ps`, `dash_full_uneven5` |
| `rw` | 6 | `ramp10_down_vx3`, `ramp15_down_vx0`, `cross8_vx6`, `ramp15_pay10_vx0`, `mu0.3_vxfull`, `stairs8_vx1` |

Of the raw 78: `om/dash_vx11`, `om/ps_uneven10_vx+2` and `om/ps_uneven10_vx+4` are **removed** as duplicates,
and `om/rw_cross15_vx0` is **stress** (side slope 15°, limit 10°) → **74**. One survivor, `om/rw_stairs8_vx1`,
is **unscored** (track 4 obstacles).

**444 of the 740 jobs** carry a `not_applied` factor — the `om` catalog owns its own payload / push / ramp /
friction, so only the filtered overlay applies.

Presets for ad-hoc use: `om-quick` 23, `om-organiser` 34, `om-ps` 28, `om-dash` 6, `om-all` 74.

### 10.10 Stage 7b — `official_min_1` (1 job)

Official is **outside** the 214 and **outside** the 74.

```
scenario   = official pi_nominal
batch      = none
randomize  = none
overlays   = none        # unless the operator explicitly passes --with ...
```

| Layer | Behaviour |
|---|---|
| Official package timing fields | **Stripped** by the rig adapter |
| Explicit HIL `--with act_lag_ms` / … | Applied **after** the strip, only if requested |
| Batch 5 timing | **Never** on `official_min_1` |

Run it as `--require-ob 1 --ob-pick pi_nominal`. `--require-ob` defaults to **0**.
Optional escalation after the 74 pass: `ob-realistic` (25) then `ob-stress` (9) — not required for stage 7
complete.

### 10.11 Track-flag matrix

| Stages | `--extra-tracks` | `--terra` | Why |
|---|---|---|---|
| 1–4, 7 | no | no | default / `std` tracks only; organiser scenes live in the case spec |
| 5 | **yes** | **yes** | rand 01–10 (15–24) + terra soft grounds (25–28) |
| 6 | **yes** | **yes** | S grounds need tracks 13, 14, 25 |

### 10.12 The job selection system

This is the system that picks a job. Part A chooses the scenario. Part B chooses the robot and the world. A job
is the pair. [Section 12](#12-how-a-job-is-built) is the build order and what lands in `job.json`.

```
resolved job = case spec  ⊕  the overlays that case allows  ⊕  an optional valid Sobol draw
```

The case spec is never edited. A named factor set is never pasted whole onto a case that already owns its own
payload, push, ramp or friction (`rob`, `om`, `ob`).

```
① suite name                      -> ordered list of case ids          manual
② --budget-min M      (optional)   seeded shuffle + greedy time pack    auto
③ --require-ob K --ob-pick TAG     (optional) append official ids       manual
④ x --seeds x --profiles           respect a case's own pin             manual
⑤ --randomize N       (optional)   append N more (case, seed, Sobol)    auto; factors from Part B
⑥ --gate stage1_smoke (optional)   mini-selection first; abort if it fails
⑦ --shard k/3         (optional)   this farm lane's jobs                the three-board farm
```

| Knob | Chooses | Manual / auto |
|---|---|---|
| `--suite` | which named set | **manual** |
| `--budget-min` | subset by wall time | auto (seeded) |
| `--only` | filter case ids / official tags | manual |
| `--ob-pick` | official tags | manual if `--require-ob > 0` |
| `--seeds` / `--profiles` | replications | manual |
| `--randomize` | extra episode slots | auto case order; factors from Part B |
| `--gate` | smoke before full | prefer `stage1_smoke` |
| `--shard` | farm lane | manual |

---

## 11. Part B: physical factors and the 50 sets

Part A chooses *which scenarios run*. **Part B chooses the robot and world conditions.** Part B never changes
which case ids belong to a stage.

### 11.1 Manual vs random

| Mode | Physical parameters |
|---|---|
| Default bench (no `--randomize`) | **Not random.** Case + profile / realism + `--with` / `--without` |
| Named batch sets (`--batch`, `--set`) | **Manual** `--with` bundles |
| `--randomize N` | **Scrambled Sobol** draws from `rand` (fuzz only; N = *valid* samples) |
| Official case `world` | From the scenario (+ explicit overlays only if requested) |

**Operator path:** named batches 1→5 paired with Part A stages. Reserve `--randomize` for a separate fuzz night.

### 11.2 The registry

`add` applies **only when the factor is included** — it is not a global default. `rand` is what `--randomize`
samples. Defaults when unset: `motor_strength_global = 1.0`, `supply_voltage = 1.0`, wheel no-load **34 rad/s**.
`kd_scale` is an allowed overlay on case-owned catalogs (same 0.80–1.20 gain band as `kp_scale`). It is not a
registry row. `wheel_speed_mode` is gone.

| Factor | add | remove | rand | unit |
|---|---:|---:|---|---|
| `motor_strength_global` | 0.85 | 1.0 | [0.80, 1.0] | × nominal |
| `kp_scale` | — | — | [0.80, 1.15] | × nominal |
| `kd_scale` | — | — | — | × nominal |
| `supply_voltage` | 0.90 | 1.0 | [0.85, 1.0] | × nominal |
| `joint_friction` | — | — | [0.0, 0.45] | N·m |
| `wheel_friction` | — | — | [0.0, 0.12] | N·m |
| `backlash` | 0.005 | 0.0 | [0.0, 0.01] | rad |
| `joint_compliance` | 0.0005 | 0.0 | [0.0, 0.001] | rad/N·m |
| `payload` | (10, 0, 0, 14) | none | kg [0,10], x/y ±7 cm, z = 14 cm, p_on 0.5 | kg / cm |
| `push` | (250, 0.1) | none | overlays stay ≤ 250 N × 0.1 s (270 N is refused) | N / s |
| `air_drag` | 0.5 | 0.0 | [0.0, 1.0] | — |
| `cable_drag` | 3.0 | 0.0 | [0.0, 6.0] | N |
| `cable_tug` | 2.0 | 0.0 | [0.0, 4.0] | N std |
| `ramp_deg` | 10 | 0 | case-driven | deg |
| `gyro_noise` | — | — | [0.0, 0.1] | rad/s |
| `gyro_bias` | — | — | [0.0, 0.02] | rad/s |
| `encoder_offset` | — | — | [0.0, 0.02] | rad |
| `frame_drop` | — | — | [0.0, **0.03**] | prob |
| `action_filter` | 0.2 | 0.0 | [0.0, 0.4] | — |
| `can_write_ms` | 2.0 | 0.0 | [1.0, 4.0] | ms |
| `act_lag_ms` | — | — | [0.0, 20.0] | ms |
| `act_jitter_ms` | — | — | [0.0, 4.0] | ms |
| `obs_delay_ms` | 4.0 | 0.0 | [0.0, 8.0] | ms |
| `load_sim` | `hw` | `off` | {auto, hw, off} | — |
| `rc_link` | true | false | — | — |
| **`wheel_max_speed`** | **34** | 34 (unset still runs the measured 34) | **[33, 35]** | rad/s |

### 11.3 The hard product constraint

Applies to named sets, `--with`, **and** Sobol — no exceptions:

```
motor_strength_global × supply_voltage ≥ 0.72
```

Independent floors multiply to `0.80 × 0.85 = 0.68`, which is illegal, so the product rule is required.
`0.80 × 0.90 = 0.720` is the **minimum voltage that pairs with the motor floor**.

> **0.90 is that pairing, not the BMS cutoff.** BMS undervoltage (~0.83) is why the voltage `rand` floor is
> **0.85**. Confirming the BMS cutoff on hardware is an open audit flag.

### 11.4 The wheel

One number: the wheel motor's **no-load speed W**, measured at 33–35 rad/s, absolute. Unset means **34**.

```
tau_wheel = clip(14 * (1 − v / W), −14, 14)   N·m
```

Supply voltage and motor strength scale the torque, never W. A tired battery gives less torque, not a lower
no-load speed. The rolling ceiling is W × 0.086 m = **2.92 m/s** at 34.

The old `wheel_speed_mode` (`damp` / `v_nl`, which solved a 45 rad/s placeholder down to W) is not a factor.
`--wheel-model legacy` remains only to replay logs recorded on that law.

| Operator input | Behaviour |
|---|---|
| Not set | W = 34 |
| `--with wheel_max_speed=W` | W pinned. Refused outside [33, 35] unless `--allow-stress` |
| `--randomize` | W drawn from [33, 35] when it is not pinned |

**Batch 3–5 pins:** W = **33** on sets 41, 42 and 50; **35** on 21 and 30; **34** on the rest. Batches 1 and 2
leave it unset, which is the 34 rad/s motor.

### 11.5 The overlay filter

| Catalog | Allowed overlays | Must preserve the case's own |
|---|---|---|
| `rob`, `om`, `ob`, `official` | motor, voltage, kp, kd, delays (`act_lag`, `act_jitter`, `obs_delay`, `can_write`), sensing (`gyro_noise`, `gyro_bias`, `encoder_offset`, `frame_drop`), `action_filter`, `backlash`, `joint_compliance`, drags, `load_sim`, `rc_link`, `wheel_max_speed` | **payload, push, ramp_deg, joint_friction** |
| Every other drive case | the full named set | n/a |

`--without payload|push` clears **draws only** — case-owned events stay.
`rand` bounds `--randomize` and `--with` overlays only; case catalogs may legitimately exceed them (e.g.
`rob` 20 kg / 300 N grids).

### 11.6 The five batches

Each batch is a **reusable condition library** of ten sets, paired with one stage.

| Batch | Sets | Character | Stage | Wheel W | Realism |
|---:|---|---|---|---|---|
| 1 | 01–10 | Nominal / smoke | 1 | **unset** (the 34 rad/s motor) | `off` |
| 2 | 11–20 | Light hardware | 2 | **unset** | `off` |
| 3 | 21–30 | Eval / organiser-like | 3 | pinned | `eval` |
| 4 | 31–40 | Harsh compound | 4, 5 | pinned | `eval` |
| 5 | 41–50 | On the limits (`edge_*`) | 6, 7 | pinned | `eval` |

```
severity ramp across the batches (the knobs that move most)

               act_lag_ms      obs_delay_ms     motor_strength    payload kg     push N
Batch 1        0 - 4           0 - 3            0.95 - 1.00       none           none
Batch 2        6 - 8           4                0.85 - 0.90       4 - 5          none
Batch 3        0 - 15          0 - 8            0.85 - 1.00       8 - 10         200 - 250
Batch 4        12 - 17         6 - 7            0.80 - 0.85       6 - 10         250
Batch 5        15              8                0.80 - 0.85       5 - 10         250

               ░░░░░░░░░░ ▒▒▒▒▒▒▒▒▒▒ ▓▓▓▓▓▓▓▓▓▓ ██████████ ██████████
               B1         B2         B3         B4         B5
               nominal    light hw   eval       harsh      on the limit
```

Ranges above are the explicit `--with` tokens on each set (`factor_sets.py`). `--realism eval` on batches 3–5
also applies the eval stack: its default actuation lag is **17 ms** after the 6 Dec walk-back (29.5 ms once the
2.5 ms motor-frame wait is counted). How each old value was ruled back onto a limit is
[section 9.8](#98-how-a-mathematical-case-is-ruled-out).

`kp_scale = 1.15` is a randomize high-side value only. Sets 40 and 44 leave voltage unset → default 1.0 →
product 0.80 (legal); a profile that sets voltage 0.85 would make `0.80 × 0.85` fail validation.

The exact CLI of each set is the contract in
[Part B §8](PART_B_PHYSICAL_FACTOR_SETS.md#8-fifty-factor-sets--5-batches--10). The fifty, and the one knob each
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
| 10 | `batch1_mix` | CAN 2, lag 3, gyro 0.015, filter 0.15 | 1 |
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
| 41 | `edge_delay_max` | Lag 15 + jitter 4 + sensor 8 + CAN 4, wheel 33 | 6 and 7 |
| 42 | `edge_motor_floor` | Motor 0.80 × voltage 0.90, wheel 33 | 6 and 7 |
| 43 | `edge_friction_max` | Joint 0.45, wheel 0.12, backlash 0.008, compliance 0.0008 | 6 and 7 |
| 44 | `edge_payload` | 10 kg at (7, −7, 14) cm, motor 0.80 | 6 and 7 |
| 45 | `edge_push` | 250 N and 10 kg, motor 0.85 | 6 and 7 |
| 46 | `edge_sense_max` | Gyro noise 0.1, bias 0.02, encoder 0.02, 3 % drop | 6 and 7 |
| 47 | `edge_tether` | Cable drag 6 N, tug 4 N, air drag 1.0, lag 15 | 6 and 7 |
| 48 | `edge_ramp25` | 25° ramp, 5 kg, motor 0.85, lag 15 | 6 and 7 |
| 49 | `edge_all_plant` | Motor 0.80, joint 0.45, backlash 0.01, 10 kg, 250 N | 6 and 7 |
| 50 | `batch5_edge_all` | Delay pins at the 30 ms sum, motor floor, 10 kg at (7, 7, 14) cm, 250 N, wheel 33 | 6 and 7 |

### 11.7 Sobol fuzz (`--randomize N`)

Orthogonal to the 50 named sets. Not part of the ladder — reserve it for a separate fuzz night.

| Property | Value |
|---|---|
| Sequence | **scrambled Sobol** (`scipy.stats.qmc`) |
| N | number of **valid** samples, not attempts |
| Index convention | **1-based**; `job.json` stores `halton_convention: "1-based"` and `original_halton_index` |
| Episode seeding | by valid index `i`: `[S, i]`; the raw QMC index `h` advances on every reject |
| Aux stream | `[S, 0xC9]` |
| Attempt cap | `max(1000, N × 50)` |
| Wheel | one Sobol dimension, W in [33, 35], when not pinned |
| `--rand-cmd` | speeds **× s**, secs / t100 / deadline **÷ s** for `s ∈ [0.6, 1]` |
| Pins | `--with` and implicit pins **always** win; Sobol only fills unpinned eligible rows |

When the wheel is eligible it is one Sobol dimension, drawn in **[33, 35]** and then checked like any other
factor. There is no mode dimension.

### 11.8 Validation

Validate the **resolved** values (after profile and `--with`), never CLI args in isolation.

| Check | `--with` | `--randomize` |
|---|---|---|
| Product < 0.72 | error; print both resolved numbers | skip the index, advance until valid |
| Outside a registered range | error | same |
| `wheel_max_speed` ∉ [33, 35] when set | error | same |
| Outside `physical_limits` | **exit 2** unless `--allow-stress` | skip |

---

## 12. How a job is built

```
resolved_job = case_spec ⊕ allowed_factor_overlays (⊕ optional valid Sobol draw)
```

**Never mutate `case_spec`. Never apply a full named-set CLI verbatim onto a case that already owns physics.**

### 12.1 Precedence (frozen)

```
1. case_spec            payload / push / ramp / friction / surface / official world keys
2. --with NAME=V        last wins
3. named batch / --set / --realism / --profile
4. Sobol --randomize    never redraws case_spec or --with pins
5. defaults
```

### 12.2 Build order

```
① case structure (case-owned payload / push / ramp / friction stay here)
② --profile / --realism
③ --with / --without  ->  allowed_factor_overlays
      wheel no-load stays the measured 34 rad/s unless this step pins it
④ --randomize (fuzz only): Sobol rows that have `rand` AND are not pinned
⑤ validate the fully resolved configuration
⑥ write job.json
```

### 12.3 What lands in `job.json`

| Block | Content |
|---|---|
| `case` | id, backend, scorer, full spec |
| `seed` / `profile` / `realism` | replication knobs |
| `factors` / `plan` | the concrete physical + timing values the run will apply |
| `not_applied` | factors this world does not model — **listed, never silently dropped** |
| `draw` | `null`, or the Sobol list with `halton_convention` and `original_halton_index` |
| `link` | Pi address, ports, `--rig-mode` (default `subtract`) |
| `execution` | `delay_from`, `clock`, ports, `rig_mode`, `threads`, `load_sim`, `policy_sha256` |
| `notes` | e.g. stripped official package timing keys (`timing_notes`) |

`execution` is what the v4 handshake is checked against — a job cannot silently run on the wrong Pi, the wrong
thread count, the wrong policy or an idle Pi.

### 12.4 `--batch` and `--set`

| Flag | Meaning |
|---|---|
| `--batch 1..5` | run every case under the ten sets of that batch |
| `--batch stage` | each case gets the ten sets **of its own stage** (on the ladder: 214 × 10 = **2140** jobs, 0 stress) |
| `--set 1..50` | run every case under one named set |
| neither | no factor set |

Both used to be accepted and change nothing (audit finding 19). Now each job carries its factor set and the plan
reaches the physics in all three worlds.

---

## 13. The plant: motors, wheels, brakes, ground

**All three worlds use the same measured plant.** This was the biggest single correction of the 5 Dec audit.

### 13.1 Legs — the measured P50 envelope

Organiser-measured P50 curve (2026-11-21). **MEASURED.**

| Quantity | Value |
|---|---|
| Plateau torque (hip / thigh) | **38.71 N·m** |
| Quadratic above the corner | `τ(ω) = 53.34 − 0.9759 ω − 0.04997 ω²` |
| Corner speed | ≈ **9.94 rad/s** |
| τ at 19 rad/s | ≈ **16.76 N·m** |
| Zero-torque speed | ≈ **24.335 rad/s** |
| Knee (calf) | **×2 torque, ×½ speed** → 77.42 N·m plateau, zero ≈ 12.17 rad/s |

```
leg torque-speed envelope (hip / thigh), P50 measured

 40 N·m ┤████████████████████▁
        │                     ▀▄
 30     ┤                       ▀▄▁
        │                          ▀▀▄▄
 20     ┤                              ▀▀▄▄         <- 16.76 N·m at 19 rad/s
        │                                   ▀▀▄▄
 10     ┤                                       ▀▀▄▄
        │                                           ▀▀▄▄
  0     ┼────┬────┬────┬────┬────┬────┬────┬────┬────┬▀▄──
        0    3    6   9.94  12   15   18   21   24  24.3 rad/s
             plateau 38.71 ──┤ then 53.34 − 0.9759ω − 0.04997ω²
```

**Alternatives (opt-in):**

| `--drive-model` | What |
|---|---|
| `p50` (default) | the measured P50 envelope |
| `official` | the dhav1w linear DC law: hip/thigh stall 40 N·m, no-load 19.0315 rad/s; knee 80 N·m, 9.51575 rad/s. **Organiser spec, not a measurement of the motor** |
| `derated` | 60 % torque / 85 % speed DC — **the repo's own thermal assumption**, not published |

### 13.2 Wheels

| Quantity | Value | Tag |
|---|---:|---|
| Stall torque | **14 N·m** | organiser constant (`EFFORT_WHEEL`) |
| No-load speed (HIL, all worlds) | **34 rad/s**, allowed **33–35**, **absolute** | **MEASURED** (hardware change, 3 Dec) |
| `deploy.yaml` / `dhav1w_constants` no-load | **45 rad/s** | **PLACEHOLDER** — no scored path uses it as the motor |
| Operator spec cap | 40 rad/s → 3.44 m/s at R = 0.086 m | organiser spec |
| Scored wheel law | τ = 14 (1 − ω/W), W absolute | the old 0.2 N·m + damping balance belonged to the 45 rad/s placeholder and is not scored |
| `--wheel-model derated` | ×0.60 τ, ×0.85 speed → ≈ 32 rad/s | **ASSUMED** |

```
wheel torque-speed, τ = 14 (1 − ω/34)

 14 N·m ┤▀▄▄
        │   ▀▀▄▄
 10     ┤       ▀▀▄▄
        │           ▀▀▄▄
  6     ┤               ▀▀▄▄
        │                   ▀▀▄▄
  2     ┤                       ▀▀▄▄
  0     ┼────┬────┬────┬────┬────┬──▀▀▄
        0    7   14   20   27   34 rad/s
                                  └─ rolling ceiling 34 × 0.086 = 2.92 m/s
```

> **Supply voltage and motor strength scale torque only — never the wheel no-load speed.** This is enforced in
> `envelope.py` and `hil_factors.py`. The no-load speed is a property of the motor and the gearbox.

### 13.3 Braking — the one quadrant nobody measured

`--brake-model`, `s2r_hil.py` only. The model **replaces** the braking cap rather than combining with it, so a
pessimistic choice really is pessimistic.

| Model | Behaviour | Default |
|---|---|---|
| `mirror` | reuse the drooping drive curve — braking capacity falls with speed | **yes** (the most pessimistic) |
| `plateau` | hold braking flat at 38.71 N·m | opt-in |
| `brk60` | hold braking flat at 60 % of the plateau | opt-in |

### 13.4 Ground

| `--surface` | μ | rolling Crr | Notes |
|---|---|---|---|
| `grass` | 0.55–0.80 | 0.07–0.14 | `--realism eval` default; the more likely of the two named surfaces |
| `damp_grass` | 0.40–0.65 | 0.09–0.18 | |
| `marble` | 0.30–0.45 | 0.023–0.070 | the slickest floor named for the venue — this is where `mu_min = 0.30` comes from |
| `wet_marble` | ~0.15 | 0.023–0.070 | **STRESS** |
| `organiser` | grass | grass | the grass lanes on flat / field / dash only |

Absolute sliding friction, rolling resistance and contact softness, with **each ground geom and each wheel drawn
separately**, so grip is patchy and one side pulls. Composes under the s2r profile's own scales.

**Only `--surface` chooses the ground.** No profile switches a surface on by itself: the `organiser` profile used
to drag grass in with its name, so every organiser run paid a rolling drag nobody asked for, and because that
profile's own randomisation is milder than nominal, grass was most of its slowdown.

Grass is pinned to the organisers' own Crr range (`mk9/constants.py`: 0.116, range 0.07–0.14). It used to sit at
0.29–0.52 — roughly soft-sand drag, four times the top of their range, with nothing measured behind it.

`--crr 0.116` — the run's **total** wheel rolling resistance. **MEASURED** (organiser grass evaluator); `0` turns
it off. `dhav1w.xml` already gives every wheel condim-6 MuJoCo rolling friction `0.01`, which at r = 0.086 m *is*
Crr 0.116 — the same physics, in the same units, already in the model (and `sim2real_bench/s2r.py` scales it with
`rolling_scale`). `--crr` therefore tops that total up and never stacks a second copy on it; the report prints the
split (`crr_breakdown`: `requested` / `from_model` / `added`).

**Soft ground (`terra`, tracks 25–29):** sinkage and drag of sand and mud. **ASSUMED** — the parameters were
chosen, not measured.

### 13.5 Slopes — tilted gravity, not a tilted robot

Before the audit, the Pi was sent a **level IMU on a slope**, and the body was pitched level to gravity and
dropped (audit finding 8). Now, in **all three worlds**:

1. **Gravity is tilted** over the floor (`organizer_parity.apply_slope_gravity`).
2. The robot **stands on the floor**, not on a tilted body.
3. The **IMU reads the slope** — the quaternion the Pi is sent carries it, and the policy derives projected
   gravity from that quaternion on the Pi.
4. A **fall is measured from gravity**, against the 70° cut.
5. **No patch of floor is slicker than 1.3 × tan(slope)** on a non-stress sloped run — otherwise *nothing* could
   stand there (audit finding 17).

`ramp25_stand` is judged by distance crept (0.25 m).

### 13.6 Hardware behaviours the organisers' own evaluator omits

`hardware_limits.py`. These are things the organisers say happen on the robot but their evaluator does not
simulate.

| Behaviour | Flag | Detail |
|---|---|---|
| **Joint-limit kp derating** | `--kp-derate` (`s2r_hil` only) | *"if the robot has reached a joint limit, it will derate the joint (reduce its kp) until it goes back into normal working zone"* + *"I am not simulating this yet"*. The normal working zone is theirs too: `soft_joint_pos_limit_factor: 0.9`. Outside it, kp eases to 0.2 at the hard stop; **kd is never touched** — the joint goes compliant, not undamped. **Excursions are recorded on every run whether or not the derate is applied**, so the measurement stays independent of the intervention: a derate that softens a joint already on its stop can be what strands it there |
| **Torque-duration derating** | `--thermal-derate`, `--thermal-tau-s 5` (`s2r_hil` only) | *"an actuator cannot hold peak torque for long"*. Peak is the measured P50 plateau; the continuous rating is not published, so this uses the repo's own **60 %** thermal assumption from `curves.yaml`'s `derated` profile, with an I²t state per joint. **The time constant is the one number nobody states** — it is a flag, and its default is an assumption |
| **Self-collision** | always on, both drivers | *"even if it falls once / self collides once, it's a fail"*. Any contact between two non-world bodies is counted, with the body pair and peak normal force. `bench` scores it with the bench's own rule (`bench_std.check_self_collision`, std-2): **one contact before the run is cut** (fall, lane exit) fails the case. The timing JSON's `self_collision` block is the whole-run record, kept for pre-std-2 logs |

### 13.7 `--constants check`

Warns when `deploy.yaml` diverges from `dhav1w_constants` — the final evaluation fixes those. `constants.ok` in
the report.

---

## 14. The sensor and command chain

### 14.1 Sensor profiles

`--sensor-profile standard|clean|train|nominal|realistic|hard` (default **`standard`**, seed `0`, matching
`s2r_hil.py`). **Profiles change noise only, never the plant.**

### 14.2 The eval-day sensor stack (`--realism eval`)

None of it is measured on the real robot (teams get no remote access, `imp.txt` line 47), so it is a
**deliberately pessimistic stand-in, not a calibration**.

| Item | Flags | Value under `eval` | Why |
|---|---|---|---|
| Standing start | `--settle-s` | **3.0 s** | Holds the repo stance under the low-level PD before t = 0, so the legs start at their real sag (~0.19 rad on the knees) instead of exact spawn angles. **Three seconds, not one**, because the policy runs its own standstill calibration on the way up: YawKit2 needs 2–3 s of stillness for the gyro bias and IMU tilt, PayloadCap 1.5 s. **A shorter settle launches an uncalibrated policy** |
| Encoder homing | `--encoder-zero-bias` | **0.012 rad** per joint | Fixed at power-up; the robot's idea of its own stance is a little off |
| CAN bus skew | `--can-skew-ms` | **2.5 ms** of a 5 ms frame, per bus group | The 16 motors do not latch together |
| CAN drops | `--can-drop-prob` | **0.0005** per joint per frame | The occasional missing reply |
| Joint velocity | `--dq-from-encoder`, `--dq-filter-hz` | on, **40 Hz** | Differenced from quantised encoder counts and low-passed, **not read out of the simulator** — so it lags and carries quantisation ripple |
| Attitude | `--ahrs-kp`, `--ahrs-ki`, `--imu-cutoff-hz` | **0.5 / 0.05 / 50 Hz** | A complementary filter fusing gyro and accelerometer. **Because an accelerometer reads `a_linear − g`, a hard launch or a hard stop tilts its idea of "down"** and the estimate follows part way — which the bench never shows |
| Impact vibration | `--gyro-vib`, `--accel-vib` | **0.20 rad/s**, **1.50 m/s²** at full speed | Wheel impact shake into the IMU, scaled by speed |
| Actuation delay | `--act-lag-ms`, `--act-lag-mode` | **20 ms** fixed | One motor-controller cycle; see §18 |
| Actuation jitter | `--act-jitter-ms` | nominal | Per-policy-step wobble on the delay |
| Rolling resistance | `--crr` | **0.116** total | Organiser grass evaluator. The wheels already carry it, so the preset adds nothing on grass — see §13.4 |
| Joint-limit derate | `--kp-derate` | on | §13.6 |
| Thermal derate | `--thermal-derate` | on | §13.6 |
| Surface | `--surface` | **grass** | §13.4. `--realism eval` is an explicit request for the eval-day stack; no *profile* turns a surface on |
| Pilot link | `--rc-*` | §14.3 | |
| Busy Pi | `--load-sim` | `hw` | §8.5 |

Any individual flag passed explicitly **wins over the preset**.

### 14.3 The pilot's link (`rclink.py`)

The 2.4 GHz link at up to 100 m:

| Flag | Value under `eval` | Meaning |
|---|---|---|
| `--rc-link` | on | enable the model |
| `--rc-latency-ms` | **18** | frame + RF latency |
| `--rc-jitter-ms` | **6** | |
| `--rc-bits` | **11** | 11-bit channels, so **stick centre is never exactly a standstill command** |
| `--rc-drop` | **0.004** per frame at the start line, rising with distance downrange | dropout bursts |

A burst simply **stops transmitting**, which hands over to the onboard RC-loss stance path (`imp.txt` line 24).
Those packets are counted as `rc_loss_packets` and **do not invalidate the run**.

### 14.4 Command source

| `--cmd-source` | Behaviour |
|---|---|
| `radio` (default) | the scenario's schedule goes to the Pi as the virtual radio |
| `stick` | a USB stick on the Pi drives; `onboard.py` reads `/dev/input/js0`. Implied by `--no-radio` / `--stick` |

**Any mismatch between the expected and the actual source marks the run `INVALID`.** `Targets.src` reports what
was actually used per tick; `--cmd-vel 1 0 0` forces a fixed command instead of the schedule.

Joystick mapping flags on `onboard.py`: `--vx-axis`, `--vx-sign`, `--vy-axis`, `--vy-sign`, `--wz-axis`,
`--wz-sign`, `--vx-throttle`, `--rc-map {split_smooth,org_0to1,org_linear}`, `--deadzone`.

### 14.5 Observation history at start

`--history-init zeros|current` on `onboard.py`. Both answers to the still-open question of how the observation
history is initialised (`imp.txt` lines 6–7). `auto` follows the policy's `deploy.yaml`.

---

## 15. Metrics: everything we started with

This is the **full metric surface** the environments emitted before any shortlisting. Seven independent scorers
exist in the tree; the HIL rig consumes four of them and keeps the rest for cross-checks.

```mermaid
flowchart LR
  subgraph SRC["metric sources"]
    E1["envsuite metrics.py<br/>trial + env level"]
    E2["envsuite metrics_v12.py<br/>point metrics"]
    E3["envsuite selection.py<br/>ranking criteria"]
    E4["envsuite api.py<br/>scenario score 0-100"]
    E5["envsuite real_bench.py<br/>factor margins"]
    D1["bench_std.py<br/>drive, per kind"]
    D2["gate_s2r.py<br/>drive gates"]
    D3["battery.py<br/>informational"]
    O1["_analytics.py<br/>organiser metric tree"]
    O2["rollout_engine.py<br/>official grade"]
    I1["isaac metrics.py<br/>cross-check"]
  end
  HIL["ops_kit/hil/scoring.py<br/>one row per job"]
  E1-->HIL
  E2-->HIL
  D1-->HIL
  D2-->HIL
  D3-->HIL
  O1-->HIL
  O2-->HIL
  V["verdict()<br/>PASS / FAIL / RERUN / NOT SCORED"]
  HIL-->V
```

### 15.1 envsuite — trial level (`metrics.py`)

| Group | Metrics | Units |
|---|---|---|
| Outcome | `trial`, `termination_reason`, `fell`, `completed`, `episode_length_s`, `scheduled_length_s` | — / s |
| Mass | `total_mass_kg`, `payload` | kg, m |
| Progress | `progress_m`, `progress_speed_mps`, `mean_vx_mps`, `max_forward_speed_mps` (1 s rolling max) | m, m/s |
| Course | `course_length_m`, `course_progress_frac`, `course_time_s` | m, —, s |
| Tracking | `rmse_vx`, `rmse_vy`, `rmse_yaw_rate`, `rmse_lin_xy` (1 s post command change excluded) | m/s, rad/s |
| Energy | `path_length_m`, `energy_j`, `mean_power_w`, `cot` = `E / (m g d)` if path > 1.0 m | m, J, W, — |
| Safety | joint-limit violations, self / leg collision fractions, torque saturation, peak tilt, peak height | steps, rad, — |
| Stand | `max_drift_m`, `final_drift_m` | m |
| Per segment | means and RMSE per schedule segment | m/s, rad/s |
| Push | peak lateral speed, peak tilt, **recovery** (vy error < 0.25 m/s, yaw error < 0.3 rad/s, tilt < 10° for 0.5 s) | m/s, deg, s |
| Dash | 100 m timing, peak speed, lane flag, stall flag, stop detection | m, m/s, s |
| Pooled (env level) | `forward_speed_mps`, `cot`, `max_stable_speed_mps` (speed step ≥ 0.9 × command), push survival stats | |

### 15.2 envsuite — point metrics (`metrics_v12.py`)

| Metric | Rule / units |
|---|---|
| `survival` | 0/1: no fall termination **and** peak tilt < **70°** |
| `mean_vx_mps`, `rmse_*`, errors | last segment (or dash go segment), excluding 1 s after a command change |
| `peak_vx_mps` | max of the **0.5 s** rolling-mean forward speed |
| `cot` | `E / (g Σ(m Δd))`, path sum > 1 m |
| `sat95_share` | fraction of steps with \|τ\| ≥ **95 %** of available |
| `sat80_max_run_s`, `sat80_gate_ok` | longest contiguous run above **80 %** torque; gate OK if ≤ **0.1 s** |
| `leg_torque_rate_rms`, `wheel_torque_rate_rms`, `action_rate_rms` | N·m/s, — |
| `slip_rms_mps`, `peak_contact_force_n` | wheel slip while in contact, N |
| `min_support_margin_m`, `max_lateral_load_transfer` | m, — |
| `self_collision_s`, `trunk_contact`, `nan` | s, bool, bool |
| `yaw_drift_deg`, `lateral_drift_m` | deg, m |
| `reward_sums/*` | per reward-term sums |
| Dash extras | `time_to_speed_s` at 0.9 × cmd, `cot_go` |

### 15.3 envsuite — selection criteria (`selection.py`)

These collapse all point metrics into a ranking.

| Criterion | Meaning | Threshold |
|---|---|---|
| `gate` | hard-fail reasons on gate points | survival < 1; self-col / trunk; tilt ≥ 70°; torque > 80 % for > 0.1 s; NaN; second-sim mismatch |
| `robust_speed_mps` | min over in-range stress of mean(survival × speed) | tolerance ±0.05 m/s |
| `max_reliable_speed` (MRS) | highest command where all seeds survive and relative error ≤ **10 %** | `MRS_ERR = 0.10` |
| `degradation` | 1 − mean retention beyond the training range | `MIN_NOMINAL_SPEED = 0.1` m/s fallback |
| `dash` | 100 m time, drift, `cot_go` | |
| `hardware_load_index` | normalised mean of torque rates, slip, contact force vs references | `HW_REF` |
| Domain subscores (0–1) | speed, tracking, controllability, stability, efficiency, self_collision, robustness | `SPEED_REF = 4.0` m/s |
| `unscored_stress` | `stress_stairs`, `stress_drop` only: pass, progress, cot, … | reported, not ranked |

### 15.4 envsuite — scenario score 0–100 (`api.py`)

```
W_TRACK, W_EFF            = 0.6, 0.4
FALL_PENALTY              = 0.5
DASH_REF_SPEED            = 3.5      (v1.2.1 manifest: 5.0 m/s)
W_DASH_SPEED/QUALITY/STOP = 0.6, 0.25, 0.15
DASH_STOP_TAU             = 2.0
STAND_REC_TAU, STAND_DRIFT_TAU         = 1.0, 0.5
LEG_COLLISION_PENALTY, LEG_COLLISION_FULL_S = 0.5, 1.0

scenario_score = 100 × progress × (1 − 0.5 fall_frac)
                 × (0.6 exp(−(rmse_vx + rmse_vy + 0.5 rmse_yaw)) + 0.4 / (1 + cot))
```

Farm variant `farm_speed` v2 scores only five 100 m courses: `points = 100 × (100 / time) / 5.54`.

### 15.5 Drive world — `bench_std.py`

**Log column contract** (shared by `bench_std`, `gate_s2r`, `battery`, and the HIL npz):

```
0:t  1:fell  2-4:pos  5-7:rpy  8-10:body lin vel  11-13:ang vel  14-16:cmd
17-32:tau  33-48:dq  49:side force  50-57:wheels contact/force  58-61:clearance
```

Always checked: **no fall**, **in lane** (|y| ≤ 4 m).

| Kind | Metrics | Pass rule |
|---|---|---|
| `dash` | `t100`, `avg_speed`, `peak_vx`, `t_to_5ms`, drift + heading at 100 m, `cot`, stop distance / time, roll + pitch during run and brake | reach `stop_x` = 98.5 m; stop = \|vx\| < 0.1 m/s for 0.5 s |
| `hold` | `speed`, `stuck_dwell_s`, `stuck_share` | dwell below 60 % of `v_cmd` ≤ 1.5 s after `t_cmd + 4 s` |
| `regear` | `recover_s`, `stuck_dwell_s`, `speed_after` | back above 80 % of v within 4 s |
| `course` | `x_end`, `speed`, `roll_max`, `pitch_max` | progress info only (fall / lane / self-col still apply) |
| CoT | positive mechanical work / (m g d), mass from the sim | — |
| Self-collision | `selfcol_steps`, `selfcol_peak_n`, body pair | **any** in-window contact fails |

### 15.6 Drive world — `gate_s2r.py` gates

All provisional (`GATE` dict).

| Kind | Metric | Gate |
|---|---|---|
| run (rough, track 2) | speed, `roll_max`, `roll_rms`, `wz_rms`, `lane_max` | roll ≤ 15°, roll_rms ≤ 5°, wz_rms ≤ 0.5, lane ≤ 0.5 m |
| run (slip, track 1) | `lane_max` | ≤ 2.0 m |
| peak | `peak_vx`, `t100`, launch pitch / roll | peak_vx ≥ 9.0 m/s; launch pitch ≤ 30°, roll ≤ 20° |
| roll | `contact_all`, `cot`, `legvel_rms`, clearances | all wheels down ≥ 99 % of steps |
| hands | `lateral_at_100m` | ≤ 2.0 m |
| turn / spin | ratio = `wz_mean / cmd` | 0.7–1.3; spin drift ≤ 1.5 m |
| brake | `pitch_max`, `v_end` | pitch ≤ 30°; v_end ≤ 0.5 m/s |
| push | `roll_max`, `dy_push_dir` | roll ≤ 35° |

### 15.7 Drive world — `battery.py`

**Informational only** — no unified `pass` bit. Emits `fell`, `cot`, `cot_leg`, `roll_*`, `v_mean`, `x_end`,
brake / push fields, optional router `st_mode_frac`. HIL treats survival as `not fell` and does not re-derive
gates.

### 15.8 Organiser mirror — `_analytics.py` metric tree

The largest metric structure in the tree, written per case as `cases/<name>/an/metrics.json`:

| Block | Contents |
|---|---|
| `per_joint/*` | torque peaks, saturation, dq bands, I²t, power |
| `contact/*` | normal + tangential forces, slip, friction utilisation |
| `cost_of_transport` | mechanical distance, energy, `mech_cot` |
| `tracking` | cmd vs achieved, RMS errors, cross-axis |
| `stability` | fall = \|roll\| or (\|pitch\| − ref) > **1 rad** sustained **0.2 s**; climb; heading drift |
| `self_collision` | `steps_frac`, `max_force_N`, `min_clearance_m` |
| `stance/*` | hip-spread metrics; `still_threshold_mps` = 0.10 |

`ops_kit/bench/suite.py` collapses this into a row: `fell`, roll/pitch max, `sc_steps_frac`, `min_clearance_m`,
`vx_mean_an`, `cot`, `vx_peak`, `delivered`, `t100_s`; verdict FALL / SELF-CONTACT / NEAR-MISS (clearance
< 0.03 m).

### 15.9 Official — `rollout_engine.py`

| Summary metrics | `peak_1s_m_s`, `vx_ratio`, `yaw_ratio`, `standstill_creep_m`, `lane_max_m`, `cot`, `track_lin_exp` / `track_yaw_exp` = exp(−err²/0.25), `contact_all_frac`, knee + clearance minima, `alive_frac` |
|---|---|

`_grade_rollout` defaults: `max_self_contact` **0** steps, `min_knee_m` **0.08 m**, `max_roll_deg` **35°**,
`max_pitch_deg` **30°**, `max_hip_rad` **0.15** (soft), `max_creep_m` **0.25 m**, plus scenario-specific
`min_vx_ratio`, `min_yaw_ratio`, `min_contact_all`.

### 15.10 Isaac cross-check

`rmse_vx/vy/wz`, `peak_vx`, `mean_vx`, `cost_of_transport`; fall if tilt > **60°** or height < **0.15 m**.

### 15.11 Three fall definitions coexist — know which one you are reading

| Source | Fall rule |
|---|---|
| envsuite sim + v1.2 gate, `gate_score.py` | \|roll\| or \|pitch\| ≥ **70°** |
| organiser `_analytics.py` | \|roll\| or (\|pitch\| − ref) > **1 rad** (≈ 57°) sustained **0.2 s** |
| official `rollout_engine` grade | roll **35°** / pitch **30°** hard caps; `alive_frac` from projected gravity |
| Isaac bench | tilt > **60°** or height < **0.15 m** |

The HIL rig reports the organisers' 70° cut in its HUD and uses each backend's own rule for that backend's
verdict. Near-miss clearance also differs: **2 cm** in the HIL `om` adapter vs **3 cm** in the suite report.

---

## 16. How the metrics were shortlisted

The metric surface above is enormous — well over a hundred named quantities. A verdict cannot be a hundred
numbers. The shortlisting happened in four cuts, each with a stated rule.

```
metric surface                                          ~140+ named quantities across 7 scorers
  │
  │ CUT 1 — backend ownership
  │   each case has exactly ONE scorer, and we never re-derive its gates
  ▼
per-backend `pass` bit                                  4 scorers consumed by HIL
  │
  │ CUT 2 — cross-backend rules we add on top
  │   only things the organisers said, that the backends do not all check
  ▼
`pass` = scorer ∧ HIL-valid ∧ no self-collision ∧ no torque-dwell fail
  │
  │ CUT 3 — exclusion classes
  │   stress / ideal / duplicate / unscored never enter a rate
  ▼
scored rows only
  │
  │ CUT 4 — aggregation
  │   fixed pass rate + optional Wilson bound + rig-fault budget
  ▼
ONE verdict                                             0 PASS · 1 FAIL · 3 RERUN · 2 usage
```

### 16.1 Cut 1 — one scorer per case, never re-derived

| Backend | Scorer | HIL's role |
|---|---|---|
| drive `std` / `gate` / `bat` | `bench_std`, `gate_s2r`, `battery` | take the scorer's verdict; overlay self-collision and torque dwell |
| drive `om` | om adapter (`scoring.py`) | adapt the organiser row: `vx_mean`, `vx_peak`, `dist_x`, `delivered`, `sc_steps_frac`, near-miss at 2 cm |
| envsuite | `envworld.summary()["pass"]` | **the suite's own pass rule** |
| official | `rollout_engine._grade_rollout` | **the package's verdict, unchanged** |

The rule here is the important part: *we do not invent a metric where a scorer already exists.* The envsuite
scorer was broken precisely because HIL read a key the report never had, and the official summary was wrong
precisely because its ratios were hard-coded instead of taken from the package (audit findings 4 and 7).

### 16.2 Cut 2 — the three rules we add on top

Only things the **organisers** said, that the backends do not all check.

| Rule | Spec | Where applied | Where not |
|---|---|---|---|
| **Self-collision** | *"even if it falls once / self collides once, it's a fail"* — any contact between two non-world bodies, one contact before the run is cut | all three worlds | — |
| **Torque dwell** | no joint above **80 %** of the torque **its motor can give at that speed** for more than **0.1 s** | drive + envsuite (`pass`) | **official**: measured and shown, not applied — that verdict is the package's, and the package has no torque rule |
| **HIL validity** | command-source match, handshake match, no RIG latency applied, no injected delay | all three worlds | — |

Two arithmetic corrections make the torque rule honest:

- It divides by **the larger limit at that speed**, not by the driving-side limit. A wheel coasting at its
  no-load speed used to read **100 %** (audit finding 15).
- It runs **live, every control step**, in every bench. It was documented as part of `pass` but only ever
  computed when logging (audit finding 14).

`pass_std2` in every row keeps the scorer's verdict **without** the torque rule, so the two can be compared.

### 16.3 Cut 3 — the exclusion classes

| Class | Rule | Quote / source |
|---|---|---|
| **stress** | outside `physical_limits.py` | *"A case, a factor value or an s2r profile outside that is a STRESS run: still runnable on request (`--allow-stress`), never part of a stage, the ladder or a readiness verdict."* |
| **ideal** | no delay spread, no noise, no parameter error | *"a mathematical robot"* — dropped from the catalog |
| **duplicate** | same world and command under a second name | *"it would count one result twice"* — dropped |
| **simulator** | `sim_timestep`, `solver_iterations` | *"a knob of the simulator, not of the robot"* — refused as a factor |
| **unscored** | stairs (track 5) and obstacles (track 4), drops | run and reported, **in no pass rate**. Above the 10 cm obstacle spec |
| **informational** | envsuite domain subscores, `simple_sum` | *"side-by-side summary only; they do not enter the ranking"* |
| **survival-only** | `std/ev_*` 24-case stick sweep | scored on *no fall*; tracking is not checked |

### 16.4 Cut 4 — aggregation

| Rule | Value | Note |
|---|---|---|
| Fixed pass rate | ≥ `--pass-fixed` default **0.9** | stairs / unscored rows excluded |
| Random Wilson gate | only if `rand_n ≥ **16**`; compare `wilson_lo` to `--pass-random` **0.8**, z = 1.96 | below 16 it is **informational only** |
| Sensitivity analysis | Fisher + Holm; flags only if `N ≥ 100` | **observational**, never a verdict |
| Rig-fault budget | rerun **that job** ≤ 2×; bench is RERUN if unresolved or faults > `max(3, ⌈0.05 × n_jobs⌉)` | |
| Harness ERROR | **void** → RERUN NEEDED | **never** a FAIL (audit finding 9) |

### 16.5 Changes of definition that changed verdicts

| Metric | Before | Now | Why |
|---|---|---|---|
| Standstill | *"never below 0.0 m/s for 1.5 s"* | **distance crept ≤ 0.25 m** | 1 mm/s backwards failed; rolling forward passed. 0.25 m is the organisers' standstill limit |
| Torque dwell denominator | the driving-side limit | **the larger limit at that speed** | a coasting wheel read 100 % |
| Robot mass in the score | 32.9 kg (the 10 kg payload box counted while switched off) | **the mass the robot had during the run** (22.0–22.9 kg bare) | CoT was wrong by 50 % |
| Self-collision label | any failed check reported as a self-collision | **only the self-collision record counts** | |
| envsuite pass | always FAIL (scorer read a missing key) | the suite's own pass rule | |
| Harness error | counted as a policy failure | void → RERUN NEEDED | |

### 16.6 The judged subset, in one table

This is what a verdict is actually made of.

| Layer | Quantity |
|---|---|
| **Per run** | `pass`, `pass_std2`, `status`, `metrics` (the backend's own), `torque_dwell`, `selfcol`, `latency`, `stairs` / `unscored` |
| **Hard fail, every world** | fall · self-collision · lane exit · NaN |
| **Hard fail, drive + envsuite** | torque above 80 % of the available torque at that speed for > 0.1 s |
| **Hard fail, official** | the package's `_grade_rollout` (self-contact 0, knee 0.08 m, roll 35°, pitch 30°, creep 0.25 m, ratios) |
| **Validity** | command source, handshake, no applied RIG latency, no injected delay |
| **Bench** | fixed pass rate ≥ 0.9 · Wilson ≥ 0.8 at N ≥ 16 · rig-fault budget |
| **Reported but never a verdict** | CoT, speeds, RMSE, drift, slip, contact forces, thermal and kp-derate excursions, the whole `_analytics` tree, stairs / drop results, stress diagnostics, domain subscores |

### 16.7 The thresholds, consolidated

| Threshold | Value | Source |
|---|---:|---|
| Fall tilt (envsuite, gate_score) | 70° | `envsuite/sim.py`, `rewards.py` |
| Fall (organiser analytics) | 1 rad excess, sustained 0.2 s | `_analytics.py` |
| Fall (official grade) | roll 35° / pitch 30° | `rollout_engine.py` |
| Torque dwell | > 80 % available for > 0.1 s | `metrics_v12.py`, `gate_score.py` |
| Torque saturation share | \|τ\| ≥ 95 % | `metrics_v12.py` |
| Standstill creep | 0.25 m | `scoring.py`, `rollout_engine.py` |
| HIL fixed pass rate | 0.9 | `scoring.py` |
| HIL Wilson | N ≥ 16, pass 0.8, z 1.96 | `scoring.py` |
| Sensitivity min N | 100 | frozen |
| `real_bench` level pass / combined / margin | 0.9 / 0.8 / 2 levels | `real_bench.py` |
| `real_bench` progress min | 0.5 | `real_bench.py` |
| MRS tracking error | 10 % | `selection.py` |
| Dash reference speed | 5.0 m/s (v1.2.1); farm_speed 5.54 m/s = 100 pts | manifest, `scoring_v2.md` |
| Lane exit (drive) | 4 m | `bench_std.py` |
| Hold stuck dwell | 1.5 s below 60 % cmd | `bench_std.py` |
| Regear recovery | 4 s to 80 % cmd | `bench_std.py` |
| Near-miss clearance | 2 cm (HIL om) / 3 cm (suite) | `scoring.py`, `suite.py` |
| Min knee height (official) | 0.08 m | `rollout_engine.py` |
| Pi compute budget | 20 ms; SAFE p99 < 12 ms | `imp.txt` 42, `runtime.py` |
| Rolling ceiling | 34 × 0.086 = 2.92 m/s | `envelope.py` |

---

## 17. Scoring and verdicts

### 17.1 The formula

```
pass      = scorer_pass ∧ hil_valid ∧ no_self_collision ∧ ¬torque_dwell_fail
pass_std2 = scorer_pass ∧ hil_valid ∧ no_self_collision                     (legacy compare)
```

### 17.2 Exit codes are the verdict

| Code | Meaning |
|---:|---|
| **0** | PASS, or NOT SCORED |
| **1** | FAIL |
| **3** | RERUN NEEDED |
| **2** | usage / setup / lane error |

`bench`, `merge` and the smoke gate all follow this. The farm script's exit code is the **merged** verdict.

### 17.3 What voids a run (never a FAIL)

| Situation | Result |
|---|---|
| Harness `status = ERROR` | void, out of every rate → RERUN NEEDED |
| Rig fault | rerun that job up to 2×; over budget → RERUN NEEDED |
| Any RIG latency reached the simulated robot | the run **understates** the policy → rerun |
| Command-source mismatch | run marked `INVALID` |
| Handshake mismatch | run refused before it starts |
| Pi advertises injected delay without `--allow-inject-delay` | refused |
| Missing farm lane | merge refused (or RERUN with `--partial`) |
| Stress case or Mac-only farm rehearsal | **diagnostic**, never a readiness verdict |

### 17.4 Example verdict lines

```
drive stage1_smoke: applied mean 5.3 ms = REAL 0.8 + MODEL 4.5 + RIG 0.0; RIG reached robot: no
farm 7 runs:        applied mean 9.7 ms = REAL 5.2 + MODEL 4.5 + RIG 0.0; RIG reached robot: no
```

(Both of these are **Mac-brain rehearsals**. REAL here is the Mac's compute time, not a Pi's.)

---

## 18. Sim2Real assumptions, in full

Three documents are the primary sources, and they are merged here:
`dark/sf28_full/SIM2REAL_ASSUMPTIONS.md` (canonical), `HIL_PIPELINE_FROM_SCRATCH.md` §11 (ledger), and
`PART_B_PHYSICAL_FACTOR_SETS.md` §4 (ranges). `imp.txt` is the organiser ground truth where we intentionally
diverge.

### 18.1 Marker legend

| Tag | Meaning |
|---|---|
| **MEASURED** | observed on this Mac↔Pi rig, or a documented organiser number |
| **ASSUMED** | a MODEL / placeholder value until robot calibration |
| **FROZEN** | locked in a contract; do not redesign |
| **ORG** | the organisers' stated spec or rule |
| **AUDIT FLAG** | unverified on the real robot — treat as suspect until measured |

### 18.2 The HIL assumption ledger

| Item | Value | Tag | Audit |
|---|---|---|---|
| Policy rate | 50 Hz / 20 ms period | FROZEN / ORG | |
| Motor-loop latch | 200 Hz / 5 ms | ASSUMED | confirm on the robot MCU |
| CAN command write | **2 ms** | ASSUMED | flag |
| `obs_delay` default | **4 ms** | ASSUMED | flag |
| `act_lag` under `eval` | **20 ms** (one policy step, from `LAG_PROBS`) | ASSUMED | flag |
| Wait for the next motor frame | 0–5 ms | ASSUMED | flag |
| Product floor motor × voltage | **0.72** | FROZEN | |
| Motor randomize floor | 0.80 | FROZEN | |
| Voltage randomize floor | 0.85 | FROZEN | BMS undervoltage ≈ 0.83 — confirm |
| Voltage at the motor floor | 0.90 | FROZEN | a pairing, not the BMS cutoff |
| Wheel no-load W | **[33, 35] rad/s**, nominal 34 | FROZEN / MEASURED | re-measure free spin |
| `v_nl` placeholder | 45 rad/s | ASSUMED | `deploy.yaml` only; no scored path uses it |
| Wheel stall torque | 14 N·m | MEASURED (organiser) | |
| Fixed friction in the wheel balance | 0.2 N·m | ASSUMED | interacts with `wheel_friction` |
| CRR | 0.116 | MEASURED (organiser grass) | |
| Brake quadrant | mirror / plateau / brk60 | ASSUMED | **never measured** |
| Thermal continuous rating | 60 % of peak | ASSUMED | not published |
| Thermal time constant | `--thermal-tau-s 5` | ASSUMED | **nobody states this number** |
| Terra soft ground | sinkage + drag parameters | ASSUMED | chosen, not measured |
| Wall-time factor | secs × 1.6 (−10 % margin) | ASSUMED | re-time if Mac load changes |
| Wilson minimum N | 16 | FROZEN | |
| Sensitivity minimum N | 100 | FROZEN | |
| Torque dwell | 0.8 × 0.1 s | MEASURED (`gate_score`) | |
| SAFE p99 | < 0.60 × 20 ms | FROZEN | |
| Threads default | 1 | MEASURED (`+cpu` Pi) | |
| Ladder cases | 214 | FROZEN | |
| Day jobs | 2141 | FROZEN | |
| Rig-fault rerun | ≤ 2 per job | FROZEN | |
| Threads report freshness | < 24 h + same sha + deploy sha | FROZEN | |
| Handshake | wire v4 own message | FROZEN | |
| Fuzz QMC | scrambled Sobol | FROZEN | |
| Batch overlays on `official_min_1` | **never** | FROZEN | |
| Gate inheritance | profile / realism / link only | FROZEN | |

### 18.3 The actuation-delay model — the single most expensive assumption

From `mk9/constants.py`, mirrored in `realism.py`:

| Distribution | Values | Implies |
|---|---|---|
| `LAG_PROBS` | (0.40, 0.35, 0.20, 0.05) over 0–3 **policy steps** | 0–60 ms, mean **18 ms** |
| `SUBLAG_PROBS` | (0.40, 0.30, 0.20, 0.10) over 0–3 **motor sub-steps** | 0–15 ms, mean **5 ms** |
| Combined ceiling | — | **75 ms** (`LAG_MAX_MS`) — the trained ceiling |
| Trained mean | — | **≈ 23 ms** |
| Policy's own hardware descriptor | `(latency_ms − 30) / 30` | expects 0–60 ms, **centred on 30 ms** |

The split maps onto the rig as:

```
LAG_PROBS     (0-3 policy steps)  ->  act_lag_ms   — this rig CANNOT measure it; --realism eval adds one step (20 ms)
SUBLAG_PROBS  (0-3 motor steps)   ->  already covered by bus_delay + the 200 Hz motor-frame latch
```

So `--realism eval` adds **one controller cycle (20 ms)** on top of the measured ~3.5 ms transport, landing near
the 23 ms the policy was trained around.

**Why it matters more than anything else.** From the measured ablation (`SIM2REAL_ASSUMPTIONS.md` §4, nominal
profile, seed 0, full stick):

```
peak speed, nominal profile, one factor group removed at a time

full nominal              6.82 m/s   ████████████████████████
delays off                8.64 m/s   ██████████████████████████████    +1.82   <- dominant
kp/kd spread off          8.25 m/s   █████████████████████████████     +1.43
motor + battery off       6.87 m/s   ████████████████████████          +0.05
joint friction off        6.68 m/s   ███████████████████████           -0.14   (noise)
joint damping off         6.46 m/s   ██████████████████████            -0.36   (noise)
```

And on the rig, isolated on `dash100_steer` with everything else off: **20 ms of `act_lag` costs 2.05 m/s of
peak speed and 4.9 s over 100 m.**

### 18.4 Operational assumptions on real hardware

| # | Requirement | Numbers | Why | Tag |
|---|---|---|---|---|
| 3.1 | Standstill calibration | **≥ 2.0–3.0 s** level, \|cmd\| < 0.02, \|ω_wheel\| < 0.35 rad/s | YawKit2 estimates the gyro bias and aligns gravity to ≤ 5° | ASSUMED (policy logic) |
| 3.1 | Payload latch | **≥ 1.5 s**, \|cmd\| < 0.05, \|ω_wheel\| < 1.0 rad/s | PayloadCap averages the calf PD error | ASSUMED |
| 3.1 | Failure mode | a launch under 1.5 s skips IMU calibration; `heavy = 0` with a 10 kg box | — | stated |
| 3.2 | Stair approach | **≤ 2.0 m/s**; tip risk above **2.4 m/s** | blind proprioceptive policy | ASSUMED |
| 3.3 | Payload detection threshold | **0.210 rad** (kp 40, calf scale 0.25) | empty 0.1375–0.1774 vs 10 kg 0.2426–0.2970 under `nominal` s0–s8; 0/9 false positives, 9/9 true positives | **MEASURED** (sim bench) |
| 3.4 | Shared bus delay | legs + wheels share one delay (`SF_WHEEL_DELAY=1`) | design fix | design |
| 3.5 | Obs/action schema | 6 frames, term-major, 360 dims, 50 Hz; ang_vel ×0.25, joint_vel ×0.05; leg scale 0.25, wheel 5.0 | train/deploy parity | **FROZEN** policy contract |

> **The `settle_s = 3.0` default exists because of 3.1.** A 1 s settle launches a policy whose gyro bias and IMU
> tilt were never latched. This is why the eval-day preset is three seconds, not one.

### 18.5 `imp.txt` — the organiser constraints we build against

| Lines | Constraint | How the rig responds |
|---|---|---|
| 9–12 | 100 m dash; RC vx/vy/yaw; hold full Vx from the start | command model; distance is not an input |
| 13–14 | **~60 % hardware** weight; policy preloaded | the HIL rig stresses the deploy path, not a GPU rollout |
| 15–16 | Standing start; **grass or marble** (rain) | `--realism eval` defaults to grass; marble and wet marble are modelled |
| 19 | Velocity tracking, controllability, **yaw drift** | metrics and gates |
| 21–24 | Falls are the policy's fault; **no safety stop** beyond the controller; RC loss → stance | no estop in the MODEL stack; `ACT_DAMP` on radio loss |
| 25–26 | **250 N** lateral push in sim; hardware push is soft and at standstill only | `push_n = 250`, `push_ns = 25`; training used 150–320 N |
| 29–30 | End-to-end only; decimation 2/4/10 acceptable | 50 Hz policy is compatible |
| 33–34 | CoM shift is mm-scale in their DR; slope up to ~25° OK | our DR is wider (±7 cm); `slope_deg = 25` |
| 35 | **Distance is not an input** | the observation excludes odometry |
| 37–38 | Observation = joints + filtered IMU; **no torque or current** | `--dq-from-encoder`, AHRS under `eval` |
| 39–40 | 16 actions; stance offsets; wheel velocity PD; hip/thigh **40 N·m**, knee **80**, wheel **40 N·m** | the DC caps become `--drive-model official`; P50 is the measured curve |
| 40–41 | Speed limits **19 / 9.5** rad/s legs, wheel **40 (45 no-load)** | 45 documented as a placeholder; 34 is the measured value |
| 42 | **50 Hz policy, 200 Hz loop**; RPi 4; inference **≤ 20 ms**; *"no sim delays; latency not evaluated"* | **we add the MODEL delay stack anyway** — see the note below |
| 43–44 | 7S battery; 0.2–0.3 V sag is minor | training voltage range is wider |
| 45–46 | In-house actuators; **no torque–speed curve** published at the time; **no robot access** | P50 arrived later; everything else stays pessimistic |

> **Note on line 42.** The organisers say latency is not evaluated. We model it anyway, because the robot has it
> whether or not the scoring does — and because the ablation in §18.3 says it is the single largest sim2real
> fault. That is a deliberate divergence, labelled MODEL everywhere.

### 18.6 What is MEASURED vs ASSUMED, at a glance

| Topic | MEASURED | ASSUMED / PLACEHOLDER |
|---|---|---|
| Leg τ(ω) | P50: 38.71 N·m plateau, 16.76 N·m at 19 rad/s, zero at 24.335 | the **braking** quadrant |
| Wheel | 14 N·m stall; 34 rad/s no-load (33–35) | 45 rad/s in `deploy.yaml` / `dhav1w`; derated 32 |
| Rolling resistance | CRR 0.116 on grass | — |
| Latency | **Pi compute and Pi I/O** (REAL) | CAN 2 ms, motor-frame wait, `act_lag`, sensor age |
| Payload threshold | 0.210 rad, 9/9 TP and 0/9 FP in sim | its transfer to hardware |
| Surfaces | μ bands named for the venue | patchiness model, contact softness |
| Soft ground | — | all terra parameters |
| s2r `realistic` profile | — | **the entire profile** is an unverified literature estimate |
| `sim2real-bench` factors | — | **all 44** carry `source: assumed` |
| Thermal | peak = P50 plateau | 60 % continuous rating, time constant |

---

## 19. Training ranges vs HIL test ranges

The HIL rig is **not** the training distribution, and that is intentional: a test range should overlap the
training range, not copy it. The comparison matters because a HIL failure inside the training range is a
different diagnosis from a HIL failure outside it.

```
factor                training DR (MK9 / SF28)          HIL Part B (rand)                verdict
                      |------------------------|        |--------------|
motor strength (legs) 0.60 ──────────────── 1.00        0.80 ──── 1.00                  HIL narrower
supply voltage        0.88 ────── 1.02                  0.85 ──── 1.00                  comparable
kp scale              0.85 ───── 1.15                   0.80 ───── 1.15                 comparable
friction mu           0.4 ─────────────── 1.2           floor 0.30 (limit)              HIL floors it
CRR                   0.07 ─── 0.14 (30% zero)          0.116 fixed (eval)              HIL pins the organiser value
payload kg            0 ──────────── 10                 0 ──────────── 10               same
CoM xy                ±0.07 m                           ±0.07 m                          same
push N                150 ──────────── 320              150 ─────── 270 (cap 250)       HIL capped by spec
act lag ms            LAG_PROBS 0 ─────── 60            0 ──── 20 (+20 eval)            HIL narrower, additive
obs delay ms          0 ──── 10                         0 ──── 8 (add 4)                comparable
wheel no-load rad/s   42 ──────────── 60 (sampled)      33 ─ 35 (absolute)              HIL = measured hardware
joint friction N·m    legs 0 ──── 0.3                   0 ────── 0.45                   HIL wider
frame drop            —                                  0 ── 0.03 (spec cap)            spec-bounded
```

### 19.1 Training domain randomisation — MK9 (JAX)

| Factor | Range | Tag |
|---|---|---|
| Friction μ | 0.4–1.2 | ASSUMED band |
| CRR | 0.07–0.14, 30 % zero | evaluator 0.116 is the anchor |
| Leg strength | 0.60–1.00 | organiser derate |
| Wheel strength | 0.80–1.05 | ASSUMED |
| kp / kd scale | 0.85–1.15 | ASSUMED |
| Supply voltage | 0.88–1.02 | ASSUMED |
| Payload | 0–10 kg | ORG-aligned |
| CoM xy / z | ±0.07 m / 0–0.14 m | ORG brief |
| Lag | `LAG_PROBS` + `SUBLAG_PROBS` | §18.3 |
| Wheel no-load sample | 42–60 rad/s | PLACEHOLDER exploration around 45 |
| Push | 150–320 N, impulse 8–32 N·s | ORG 250 N centred |
| Clean-env probability | 20 % | curriculum anchor |
| Hardware descriptor | 6-D, `[1, (leg_k−0.8)/0.2, (leg_speed−0.925)/0.125, (wheel_k−0.925)/0.125, (wheel_noload−50)/10, (latency_ms−30)/30]`; `HW_KNOWN_PROB = 0.5`, noise ±0.05 | FROZEN interface |

### 19.2 Training domain randomisation — SF28 (Isaac)

Mirrors the bench `nominal` column: delays 0–20 / 0–10 ms, motor 0.85–1.05, kp/kd 0.90–1.10, mass ±1.5 kg,
CoM ±2 cm, rolling 0.5–1.5×, anchor 20 %, curriculum 0.7 → 0.85 → 1.0. Payload default 3–10 kg.

### 19.3 `sim2real-bench` factor bench

44 factors, **every one tagged `source: assumed`** in the file header. Mild→severe levels (delays 0.01–0.06 s,
voltage 0.95 → 0.65×, …). Not identical to MK9 or HIL Part B — it is a separate readiness harness with its own
margin logic (consecutive levels at ≥ 0.9 success, min margin 2 levels).

### 19.4 Interface numbers (`deploy.yaml`)

| Item | Value |
|---|---|
| Policy period | `policy_dt = 0.02` (50 Hz) |
| Observation scales | `base_ang_vel` ×0.25, `projected_gravity` ×1, `joint_pos_rel` ×1, `joint_vel_rel` ×0.05 |
| Observation noise (uniform) | ang_vel ±0.2, gravity ±0.05, joint_pos ±0.01, joint_vel ±0.5 |
| History | `history_size: 10`, `num_one_step_obs: 60`, term-major oldest-first |
| Action scales | hip 0.125, thigh/calf 0.25, wheels 5.0 (velocity targets) |
| `raw_action_clip` | 100 |
| PD | kp 40 legs, kd 1.0; wheel damping 0.5 |

> **A known inconsistency to cite both ways.** `SIM2REAL_ASSUMPTIONS.md` §3.5 states a uniform leg action scale
> of 0.25 and a 6×60 = 360-dim observation for the `sf28` `final.pt`, while `deploy.yaml` carries hip 0.125 and
> `history_size: 10` (600 dims). These are **different policy lineages**. The rig always reads the sizes and
> history layout from **the policy's own `deploy.yaml`** (`resolve_history_layout`), so both work — but do not
> quote one lineage's numbers for the other.

---

## 20. The operator day plan

### 20.1 The ordered path for a new `policy.pt`

**This** is the only ordered path. Stop on FAIL or RERUN. **2141 jobs** (214 cases × 10 factor sets, 1 seed,
+ 1 official).

```mermaid
flowchart TD
  s0["0. local smoke on 127.0.0.1 (optional)"]
  s1["1. sync code + policy to the Pi"]
  s2["2. runtime pi --threads-sweep 1  ->  SAFE?"]
  s3["3. start onboard.py  ->  'listening'"]
  a["4. stage1_smoke + Batch 1"]
  b["5-10. stage2..7 + official_min_1"]
  stop["STOP: fix, then restart the ladder"]
  s0 --> s1 --> s2 --> s3 --> a
  a -->|PASS| b
  a -->|FAIL / RERUN| stop
  b -->|FAIL / RERUN| stop
```

| # | Step | Tests | Command |
|---:|---|---|---|
| 0 | Local smoke (optional) | the policy loads and replies | `onboard.py` + `hil.py run --case hold_5` on `127.0.0.1` |
| 1 | Sync | code + policy on the Pi | `rsync` the policy dir; `PI_HOST=… bash ops_kit/rpi4/push_to_pi.sh` |
| 2 | Threads SAFE | p99 < 12 ms | Pi: `hil.py runtime pi "$PPI" --with load_sim --threads-sweep 1` |
| 3 | Brain up | `listening on 0.0.0.0:47010` | Pi: `onboard.py --policy ~/xterra/"$PPI" --listen 0.0.0.0` |
| 4 | Cable + alive (7 cases) | 70 jobs | `bench --suite stage1_smoke --batch 1` |
| 5 | Std + ramps (14) | 140 | `bench --suite stage2_core --batch 2` |
| 6 | Command + gate (39) | 390 | `bench --suite stage3_command --batch 3` |
| 7 | Battery + rob (50) | 500 | `bench --suite stage4_plant --batch 4` |
| 8 | Rand + terra (14) | 140 | `bench --suite stage5_tracks --batch 4` |
| 9 | Gate6 (16) | 160 | `bench --suite stage6_gate6 --batch 5` |
| 10 | Organiser (74) + official | 741 | `bench --suite stage7_organiser --batch 5 --require-ob 1 --ob-pick pi_nominal` |

```bash
cd /Users/par_04/code_playground/interiit_26/xTerra
PY=.mujoco-venv/bin/python
P=policies/mine/my_policy.pt          # on the Mac
PPI=policies/mine/my_policy.pt        # same relative path on the Pi
ls "$(dirname "$P")/deploy.yaml"      # deploy.yaml must sit next to final.pt

# 1 sync
rsync -az "$(dirname "$P")/" "xterra-pi-lan:xterra/$(dirname "$PPI")/"
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh

# 2-3 on the Pi, in Terminal.app
#   . ~/.xterra_env && cd ~/xterra
#   sudo systemctl stop xterra-live && pkill -f '[o]nboard.py' || true
#   python ops_kit/hil/hil.py runtime pi "$PPI" --with load_sim --threads-sweep 1
#   python ops_kit/hil/onboard.py --policy ~/xterra/"$PPI" --listen 0.0.0.0

# 4-10 on the Mac
HIL="$PY ops_kit/hil/hil.py bench --policy $P --seeds 0 --pi 10.42.0.2 --gate stage1_smoke"
$HIL --suite stage1_smoke    --batch 1
$HIL --suite stage2_core     --batch 2
$HIL --suite stage3_command  --batch 3
$HIL --suite stage4_plant    --batch 4
$HIL --suite stage5_tracks   --batch 4
$HIL --suite stage6_gate6    --batch 5
$HIL --suite stage7_organiser --batch 5 --require-ob 1 --ob-pick pi_nominal
```

### 20.2 The same ladder on three boards

Plug in all three hubs and cables first. Export the three-lane line `find` prints. About **4.1 h**, one merged
verdict.

```bash
bash ops_kit/hil/hil_farm.sh find
export LANES="…"                       # the line find just printed: A, B and C
bash ops_kit/hil/hil_farm.sh bringup <policy-rel>
bash ops_kit/hil/hil_farm.sh brains  <policy-rel>
bash ops_kit/hil/hil_farm.sh run     <policy-rel> ladder 0 stage
bash ops_kit/hil/hil_farm.sh stop
```

From an app's shell, wrap each line in `zsh ops_kit/hil/scripts/lrun.sh '…'`. By hand: `hil.py bench … --shard k/3
--out <dir>/lane<k>` on each lane, then `hil.py merge <dir>/laneA <dir>/laneB <dir>/laneC --out <dir>/merged`.

### 20.3 Optional extras

| Want | Command |
|---|---|
| Sobol fuzz night | `bench --suite stage3_command --randomize 40 --master-seed 7 --rand-cmd` |
| Official escalation | `bench --suite ob-realistic` then `--suite ob-stress --allow-stress` |
| Eval-day A/B | run the same case with `--realism off --act-lag-ms 0` and `--realism eval`; then `--realism off --act-lag-ms 20` to isolate the lag |
| No-rig-timing A/B | `--delay-from fixed --fixed-delay-ms 10` vs default `--delay-from pi` |
| Stress diagnostics | add `--allow-stress`. **Never a readiness verdict** |
| Budget-limited run | `--budget-min 30` (seeded pack, wall ≈ secs × 1.6 − 10 %) |
| Does the rig match the package? | `scripts/official_parity.py --policy … --pi … --world '{"slope_deg": 10}'` |

---

## 21. Reports, logs and artefacts

| Artefact | Where | Contents |
|---|---|---|
| Bench report | `ops_kit/runs/hil_bench/<stem>.md` + `.json` | per-case rows, pass rate, verdict, "Latency per run" table |
| Per-run traces | `<report>_traces/` | per-tick latency, per-step state |
| Body report | `runs/hil/<scenario>-<time>/report.json`, `timing.csv`, `latency.csv` | world, termination, distance, max tilt, progress, `pi.latency` |
| Per-step CSV | next to `--log` as `*_steps.csv`, else `ops_kit/runs/hil/<case>_<time>_steps.csv` | actual velocities, the command the Pi used and where it came from, roll/pitch/yaw, Pi compute, round trip, real-time factor. `--csv ''` disables |
| Per-tick latency | `*_latency.csv` (`run`), `<report>_traces/` (`bench`), `latency.csv` (`body.py`) | REAL / MODEL / RIG per tick — **for comparing against timings measured on the robot** |
| Pi tick log | `--log onboard_ticks.csv` | `compute_ms`, `pi_wake_ms`, `pi_prep_ms`, sensor age, `t_sim`, CPU temp/freq, undervolt, `pi_dwell_ms` |
| Link log | `*.ping.csv` with `--link-ping` | 1 Hz ping, one long-lived `ping` child |
| Threads report | `runs/hil_runtime/<stem>_threads.json` | `policy_sha256`, `deploy_sha`, `created_at`, `chosen` |
| Farm | `runs/hil_farm/<stamp>/lane{A,B,C}/`, `lane*.stdout.log`, `merged/report.md` | per-lane reports + one merged verdict with per-lane latency lines |
| Cockpit session | `ops_kit/runs/hil_cockpit/<time>/` | replay with `s2r_hil.py replay --session …` |
| Job files | per job in the out dir | `case`, `factors`, `plan`, `not_applied`, `draw`, `link`, `execution`, `notes` |

### 21.1 How to read a report

| Field | Meaning |
|---|---|
| **Pi `compute_ms` p99 / `over_20ms`** | how long the policy took on the Pi. **The number that matters for the real robot** |
| **`round_trip_ms`** | sensors leave the Mac → targets come back. Compute + network. On Wi-Fi this is mostly network; the real robot has no network in this path — judge compute separately |
| **`pi_dwell_ms` / `pi_timed_ticks`** | the same path measured on the Pi alone, from the kernel's arrival stamp to the targets leaving. With `--delay-from pi` **this, not the round trip, sets the actuation delay**. `pi_timed_ticks = 0` means an older `onboard.py` |
| **`stale_fraction`** | physics steps that ran with targets older than one policy period |
| **physics behind real time** | the Mac itself could not keep up — **not the Pi's fault** |
| **latency breakdown** | REAL / MODEL / RIG, slow / over-20 ms / dropped ticks attributed, and the verdict on whether RIG reached the robot |
| **`act_lag_ms` / `act_jitter_ms`** | the controller pipeline the RTT cannot see |
| **`self_collision`** | one contact fails the case under `bench` |
| **`kp_derate` / `thermal_derate`** | organiser hardware behaviours their own sim omits |
| **`constants.ok`** | `deploy.yaml` vs `dhav1w_constants` |
| **`crr` / `ramp` / `fall_deg`** | rolling resistance, slope, the 70° cut |
| **`world`** | termination (`timeout` / `completed` = survived), distance, max tilt, progress (mean forward speed ÷ commanded) |
| **Plant line** | `P50` or `legacy`, and the wheel no-load in rad/s |

---

## 22. Tests and re-verification

```bash
# Mac
.mujoco-venv/bin/python -m pytest ops_kit/hil/tests -q

# Pi (wire + onboard loop only)
ssh xterra-pi-lan '. ~/.xterra_env && cd ~/xterra && \
  python -m pytest ops_kit/hil/tests/test_wire.py ops_kit/hil/tests/test_onboard_loop.py -q'

# inventory re-check
cd ops_kit/hil && PY=../../.mujoco-venv/bin/python
$PY hil.py list                     # suites and counts
$PY hil.py list --removed           # the 48 removed + the 64 stress, each with its reason
$PY hil.py list --limits            # every limit and where it comes from
$PY scripts/official_parity.py --policy <final.pt> --pi <pi> --world '{"slope_deg": 10}'
```

### 22.1 Verification runs, 5–6 Dec 2026

| Check | Result |
|---|---|
| `ops_kit/hil/tests` | **310** passed (6 Dec, after the stage-3 and test-harness fixes) |
| `sim2real-bench/tests` | **291** passed, 2 skipped |
| `s2r_bench/test_plant.py` | **6** passed |
| `sim2real_bench/test_s2r_plant.py` | **3** passed (the standalone runs' measured plant) |
| Ladder `--dry-run --batch stage` | **2140** jobs, ≈ 736.8 min wall on one board |
| Closed loop (brain on the Mac) | drive, envsuite, official — all end-to-end |
| Farm rehearsal (2 local brains) | shard 4/3, merged FAIL exit 1 (1/7, as a single brain); brains not starved (REAL 1.3 ms) |
| Farm rehearsal (3 local brains) | shard 3/2/2, merge + exit codes; dead-brain refusal works; brains starved (REAL 5.2 ms) |

### 22.2 The 34 test modules

```
test_body_smoke      test_catalog          test_catalog_stages   test_controller
test_envelope        test_envworld         test_gates_cockpit    test_hardware_limits
test_hil_cli         test_hil_factors      test_hil_factors_part_b  test_hwload
test_joystick        test_latency_breakdown  test_official_hil   test_onboard_loop
test_organizer_parity  test_pacing         test_physical_limits  test_randomize
test_rclink          test_realism          test_runtime          test_rz_adapter
test_s2r_hil         test_s2r_overrides    test_scoring          test_sensors
test_surfaces        test_tick_cache       test_track_merge      test_wire
test_world_events
```

---

## 23. Known gaps

**The rig is not perfect.** It is ready to test policies across all modes with one measured plant, realism gates
and a working three-Pi path (three boards, three LAN cables, three USB hubs). These remain open:

| Kind | What |
|---|---|
| **GAP** | macOS Local Network for `python@3.12` must be granted before a real Mac→Pi run from Terminal.app. A run started without it is a **rig fault**, not a result. From an app's shell `scripts/lrun.sh` gets round it (a launchd job is not blocked) |
| **CHECKED 6 Dec** | In-process benches (`sim2real_bench/`, bundle `s2r_rollout.py`): slopes are real tilted geometry, the IMU is read from the body quaternion, ramp grip is above 1.3 × tan. The npz mass and the standalone plant were wrong and are fixed (findings 28, 29). `--profile off` there is still the organisers' ideal world, kept as a parity mode |
| **GAP** | No ssh into the farm boards yet: they refuse the Mac's keys. `mac_setup_pi.sh <ip> <user> xterra-pi-a` (and `-b`, `-c`) needs each board user's password once. Until then `bringup`, the `[o]nboard.py` pattern and a real three-board run are untested |
| **ASSUMPTION** | Every MODEL delay (CAN 2 ms, motor frame, act lag, sensor age), the brake quadrant, the thermal time constant, and terra soft ground — until measured on the robot |
| **NOT DONE** | A full ladder on three **real** Pi 4s. Only Mac-brain rehearsals so far |
| **WORKING TREE** | Pushed by the user on 6 Dec: `ops_kit` `d780e63`, `sim2real-bench` `0b50094`, `light-matter` `6502a2f`, `sim2real_bench` `36411e9`. The later 6 Dec changes (findings 27–31) are local commits, not pushed |

### 23.1 Two things that must never be mistaken for results

1. **A Mac farm rehearsal's pass rate.** Brains and worlds share one Mac (three lanes starve the brains), and brain
   time is REAL, so it *does* reach the simulated robot. The rehearsal checks sharding, ports, the merge and the
   exit codes. Nothing else.
2. **Any stress run.** Outside `physical_limits.py` by definition. The report says *"STRESS / DIAGNOSTIC, not a
   readiness verdict"* for exactly this reason.

### 23.2 Out of scope for the rig

- Training ranges and the shipped policy are **not** part of the test rig.
- A policy's Pi compute time (e.g. 33.4 ms against a 20 ms tick) is a **result about that policy**, not a gap in
  the rig.

---

## 24. Appendix: full flag reference

### 24.1 `body.py` (envsuite world)

| Flag | Meaning |
|---|---|
| `--realism off\|eval` | `off` (default) is the baseline; `eval` adds the eval-day hardware stack |
| `--act-lag-ms 20` | motor-controller cycle, **added on top** of the measured round trip (`eval` default; `0` under `off`) |
| `--act-lag-mode fixed\|sampled` | `sampled` draws per episode from the trained `LAG_PROBS` |
| `--act-jitter-ms 2` | per-policy-step wobble on the actuation delay |
| `--crr 0.116` | the run's **total** wheel rolling resistance (`0` = off); tops up the wheels' own MuJoCo rolling friction instead of stacking on it |
| `--ramp-deg 25` | tilted gravity over the floor, IMU reads the slope, grip floor 1.3 × tan(slope) |
| `--surface grass\|damp_grass\|marble\|wet_marble\|organiser` | eval-day ground; the only thing that chooses it |
| `--constants check` | warn when `deploy.yaml` diverges from `dhav1w_constants` |
| `--sensor-profile standard\|clean\|train\|nominal\|realistic\|hard` | sensor imperfections (default `standard`, seed 0) |
| `--clock auto\|sim\|wall` | `sim` lock-step (default headless) or `wall` (default with viewer/stick) |
| `--lag-reanchor-ms 50` | re-anchor the wall-clock pacer if physics lags; never bursts physics |
| `--cmd-source radio\|stick` | expected command source; mismatch → `INVALID` |
| `--encoder-bias 0.01` | constant per-joint encoder offset per run, up to ±0.01 rad |
| `--cmd-vel 1 0 0` | fixed command instead of the scenario's schedule |
| `--no-radio` | send no command; a USB stick on the Pi drives |
| `--duration 20` | stop after 20 s of sim time |
| `--headless` | no window (works with plain `python`) |
| `--obs-delay-ms 4` | sensor age (default) |
| `--bus-delay-ms 2` | CAN write floor (default) |
| `--delay-from pi\|fixed\|rtt` | where the applied delay is measured |
| `--settle-s 3` | standing start under the low-level PD before t = 0 |
| `--link-ping` | 1 Hz ping link log |
| `--list` | list scenarios |

### 24.2 `s2r_hil.py` only (drive world)

| Flag | Meaning |
|---|---|
| `--drive-model p50\|official\|derated` | measured P50 (default) \| dhav1w DC \| 60 %/85 % derated DC |
| `--wheel-model official\|derated` | 14 N·m / 34 rad/s \| `curves.yaml` `derated_all` |
| `--brake-model mirror\|plateau\|brk60` | the never-measured braking quadrant; `mirror` is the pessimistic default |
| `--kp-derate` | a joint outside the 0.9 soft limit goes compliant (always **measured**, applied only when asked) |
| `--thermal-derate`, `--thermal-tau-s 5` | peak torque decays toward the 60 % continuous rating (I²t per joint) |
| `--encoder-zero-bias`, `--can-skew-ms`, `--can-drop-prob` | the motor bus |
| `--dq-from-encoder`, `--dq-filter-hz` | joint velocity from quantised counts, low-passed |
| `--ahrs-kp`, `--ahrs-ki`, `--imu-cutoff-hz`, `--gyro-vib`, `--accel-vib` | attitude estimate + impact vibration |
| `--rc-link`, `--rc-latency-ms`, `--rc-jitter-ms`, `--rc-bits`, `--rc-drop` | the pilot's link |
| `--load-sim hw\|auto\|off` | the busy Pi |
| `--view`, `--cam chase\|orbit\|free` | live window (no time cap); F6 cycles cameras |
| `--overrun late\|drop` | how a late Pi reply is handled |
| `--allow-inject-delay` | diagnostics only |

### 24.3 `onboard.py` (the Pi)

| Flag | Meaning |
|---|---|
| `--policy`, `--deploy` | TorchScript `final.pt`; `deploy.yaml` defaults to next to it |
| `--listen`, `--sensor-port`, `--target-port` | network |
| `--threads N` | torch threads (default **1**; `> 1` refused on `aarch64` `+cu*` to prevent SIGILL) |
| `--cmd-mode auto\|radio\|stick` | command source; `auto` follows the Mac's `Radio.mode` |
| `--clock auto\|wall\|sim` | `auto` follows `Sensors.flags` |
| `--cpu N` | pin the policy thread to one core (e.g. 3 on a Pi 4) |
| `--rt-priority N` | `SCHED_FIFO` 1–99 (needs sudo / `CAP_SYS_NICE`) |
| `--reset-policy-per-run` | reset TorchScript buffers on a new `run_id` (default **off**, matching hardware) |
| `--realism off\|eval` | baseline \| model the eval-day hardware stack |
| `--load-sim auto\|hw\|off`, `--load-sim-kb` | the other 200 Hz daemons and their L2 working set |
| `--history-init auto\|zeros\|current` | how the observation history starts |
| `--log`, `--log-ram auto\|off` | per-tick CSV; `auto` writes to `/dev/shm` and copies on exit |
| `--link-ping` | 1 Hz ping log (default off: no extra process next to the loop) |
| `--duration` | stop after N seconds |
| `--js`, `--vx-axis`, `--vx-sign`, `--vy-axis`, `--vy-sign`, `--wz-axis`, `--wz-sign`, `--vx-throttle`, `--rc-map`, `--deadzone` | joystick |
| `--inject-delay-ms`, `--every` | **debug only**; the Mac refuses a scored run when it is advertised |

### 24.4 `hil.py bench`

| Group | Flags |
|---|---|
| Policy / selection | `--policy`, `--suite`, `--seeds`, `--only`, `--limit`, `--budget-min`, `--require-ob`, `--ob-pick`, `--shard k/n` |
| Factors | `--batch 1-5\|stage`, `--set 1-50`, `--with NAME=V`, `--without NAME`, `--profile`, `--profiles`, `--realism off\|eval`, `--organiser-payload on\|off` |
| Randomize | `--randomize N`, `--master-seed`, `--rand-without`, `--rand-cmd` |
| Gate / scoring | `--gate stage1_smoke\|off`, `--pass-fixed 0.9`, `--pass-random 0.8`, `--allow-stress` |
| Link / timing | `--pi`, `--sensor-port`, `--target-port`, `--delay-from`, `--fixed-delay-ms`, `--bus-delay-ms`, `--overrun`, `--clock`, `--rig-mode subtract\|include` |
| Output | `--out`, `--dry-run` |

### 24.5 Farm environment variables

| Variable | Default | Meaning |
|---|---|---|
| `LANES` | script default `A:192.168.2.12:47011 B:192.168.2.13:47021` | `letter:ip:target_port[:sensor_port]`, order = lane index. The scored farm exports the three-lane line `hil_farm.sh find` prints, with C on `:47031` |
| `ALIAS_<LETTER>` | `xterra-pi-<letter>` | SSH host override |
| `GATE` | `stage1_smoke` | `off` skips the smoke gate **and** the runtime freshness check |
| `OUT` | `runs/hil_farm/<stamp>` | output root |
| `FARM_ARGS` | — | extra `hil.py bench` flags for every lane |
| `BRAIN_WAIT_S` | `60` | longest wait for a brain to report `listening` |
| `FARM_STATE` | `runs/hil_farm/.brains` | pid + log of local brains |
| `PY` | `.mujoco-venv/bin/python` | interpreter |

---

## 25. The one-paragraph summary

The Mac is the robot's body and world. Three Raspberry Pi 4s, three LAN cables and three USB hubs are three
copies of the robot's brain, each on its own IP and its own target port, each running one torch thread with the
robot's other 200 Hz daemons beside it. A policy walks the same ladder every time: a compute gate on the board,
a seven-case smoke test, then six more disjoint stages that together hold 214 scenarios the real robot can
actually meet, each run under the ten physical factor sets of its own stage, in three independent physics
backends that all use the same measured plant — 2141 jobs, about 12.3 hours on one board or 4.1 on three, merged
into exactly one verdict whose exit code is the answer. Every latency in every report is split into the part the robot has (**REAL**), the part
we assume the robot has (**MODEL**), and the part only this bench has (**RIG**) — and the rig part is subtracted
before it ever reaches the simulated robot, because the whole point is that no good policy should ever be
rejected for a delay the real robot will not have.

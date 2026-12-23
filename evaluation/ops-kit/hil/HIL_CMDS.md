# HIL — combined front end (`hil.py`)

From the Mac:

```bash
cd ~/code_playground/interiit_26/xTerra
PY=.mujoco-venv/bin/python
PI=192.168.2.12             # board A today; `bash ops_kit/hil/hil_farm.sh find` lists the boards
```

Pi: two Pi 4s on the Mac's Internet Sharing bridge (`bridge100`, 192.168.2.1): A `192.168.2.12`, B `192.168.2.13`.
They get their address by DHCP, so check with `bash ops_kit/hil/hil_farm.sh find`. One board on the static cable is
`10.42.0.2` (`ssh xterra-pi-lan`, [`docs/RPI4_COMMANDS.md`](docs/RPI4_COMMANDS.md)). Policy: `dark/submission/final.pt`.  
**Operator path (one board, two boards, how to read a verdict):** [`docs/HIL_USER_HANDBOOK.md`](docs/HIL_USER_HANDBOOK.md).  
**Setup (cable, one-time Pi, first session):** [`docs/HIL_SETUP.md`](docs/HIL_SETUP.md).  
Frozen contracts: [`docs/PART_A_SELECT_TEST_CASES.md`](docs/PART_A_SELECT_TEST_CASES.md), [`docs/PART_B_PHYSICAL_FACTOR_SETS.md`](docs/PART_B_PHYSICAL_FACTOR_SETS.md).  
From-scratch audit: [`docs/HIL_PIPELINE_FROM_SCRATCH.md`](docs/HIL_PIPELINE_FROM_SCRATCH.md).

Nothing starts by itself. Run Pi brain and Mac body separately. macOS Local Network privacy blocks an app's shell
from the boards' subnet ("No route to host" from Cursor). Use **Terminal.app**, or prefix the command with
`zsh ops_kit/hil/scripts/lrun.sh '<command>'`, which runs it as a launchd job (not blocked) and passes its output
and exit code back.

---

## Three modes

| Mode | Command | What |
|------|---------|------|
| **Bench** | `$PY ops_kit/hil/hil.py bench …` | Score a suite / stage / official package against the Pi |
| **Cockpit** | `.mujoco-venv/bin/mjpython ops_kit/hil/hil.py cockpit …` | Live viewer on the merged drive world |
| **Runtime** | `$PY ops_kit/hil/hil.py runtime pi\|run\|estimate …` | Threads sweep, latency aggregate, wall estimate |

Also: `list`, `factors`, `run` (one case / job).

---

## 0. Cable + Pi brain

```bash
ping -c 2 $PI

ssh -o ClearAllForwardings=yes <user>@$PI      # xterra-pi-lan on the static cable
. ~/.xterra_env
cd ~/xterra
sudo systemctl stop xterra-live          # RIG load the robot will not have
python ops_kit/hil/onboard.py --policy ~/xterra/dark/submission/final.pt
```

Expect `listening on 0.0.0.0:47010`. Stop later: `Ctrl-C` or `pkill -f onboard.py`.

---

## 1. Runtime (threads sweep / gate prerequisite)

On the **Pi** (writes `runs/hil_runtime/<stem>_threads.json` with `policy_sha256`, `deploy_sha`, `created_at`):

```bash
python ops_kit/hil/hil.py runtime pi dark/submission/final.pt \
  --with load_sim --threads-sweep 1
```

SAFE = p99 **&lt;** `0.60 × 20 ms`. Prefer `threads=1` (+cpu aarch64).

On the Mac after a bench:

```bash
$PY ops_kit/hil/hil.py runtime run --from runs/hil_bench/<stem>/report.json
$PY ops_kit/hil/hil.py runtime estimate --suite stage1_smoke --seeds 0
$PY ops_kit/hil/hil.py runtime estimate --suite everything --seeds 0 --budget-min 30
```

---

## 2. Bench

```bash
# first cable check (7 cases; 70 jobs with --batch stage)
$PY ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite stage1_smoke --seeds 0 --gate stage1_smoke --dry-run

# gated full / ladder needs a fresh threads.json (or --gate off)
$PY ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite ladder --seeds 0 --batch 1 --gate stage1_smoke --pi $PI

# official smoke (B1 dropped; use pi_nominal on the rig)
$PY ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite ob-quick --only pi_nominal --gate off --pi $PI

# Sobol fuzz after the fixed suite (N = valid samples; Wilson gate only if N≥16)
$PY ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite stage1_smoke --randomize 8 --master-seed 1 --rand-cmd --gate off --dry-run
```

Suites (`hil.py list`): `stage1_smoke` 7, `stage2_core` 14, `stage3_command` 39, `stage4_plant` 50,
`stage5_tracks` 14, `stage6_gate6` 16, `stage7_organiser` 74, `ladder` 214, `everything` 222, `full` 21, `quick` 4,
`es` 157 / `es-quick` 15 (envsuite world), `ob-realistic` 25 / `ob-quick` 20 / `ob-edges` 25 (official world).

Every one of those holds only cases the real robot can meet. Kept apart:

| What | Where | How to run it |
|---|---|---|
| 65 stress cases (outside `physical_limits.py`) | suites `stress` (56), `ob-stress` (9) | `--allow-stress`; the report says "STRESS / DIAGNOSTIC", never a readiness verdict |
| 48 removed cases (ideal worlds, second copies; 26 are the `env/` stick-sweep and diag copies that `std/` now runs) | `hil.py list --removed` | not runnable; a stage that named a removed copy runs the kept one |
| 31 unscored cases (stairs, drops) | inside their suites | run and reported, in no pass rate |

`hil.py list --limits` prints each limit and where it comes from. A `--with NAME=V` outside its limit is refused
(exit 2) unless `--allow-stress` is given.

```bash
# each case under the ten factor sets of its own stage (the ladder: 214 x 10 = 2140 jobs)
$PY ops_kit/hil/hil.py bench --policy <final.pt> --suite ladder --seeds 0 --batch stage --pi $PI
# every case under one named factor set (1-50)
$PY ops_kit/hil/hil.py bench --policy <final.pt> --suite stage2_core --seeds 0 --set 7 --pi $PI
# the envsuite world and the official world
$PY ops_kit/hil/hil.py bench --policy <final.pt> --suite es-quick --seeds 0 --pi $PI
$PY ops_kit/hil/hil.py bench --policy <final.pt> --suite ob-realistic --seeds 0 --pi $PI
# does the rig reproduce the organisers' package? (zero delay, zero noise: the two must agree)
$PY ops_kit/hil/scripts/official_parity.py --policy <final.pt> --pi $PI --world '{"slope_deg": 10}'
```

Exit code of `bench` and `merge` is the verdict: 0 PASS (or NOT SCORED), 1 FAIL, 3 RERUN NEEDED, 2 usage error.
A run the harness could not finish (status ERROR) or a rig fault is left out of every rate and gives RERUN
NEEDED: it is never counted against the policy.

What a scored run must also meet, in the drive world and the envsuite: no joint above 80 % of the torque its
motor can give at that speed for more than 0.1 s (`torque_dwell` in the reason; `pass_std2` is the verdict
without it). In the official world this is shown but not applied: that verdict is the organisers' package's.

A slope (`ramp_deg`, the om/g6 ramp cases, official `slope_deg`) is tilted gravity over the floor: the robot
stands on the floor, the IMU reads the slope, a fall is measured from gravity, and no patch of floor is slicker
than 1.3 x tan(slope). The official world runs on the sim clock only.

### Two Pi 4s: one bench, two lanes

```bash
bash ops_kit/hil/hil_farm.sh find                        # the Pi boards on the Mac's subnets, and a LANES= line
bash ops_kit/hil/hil_farm.sh bringup <policy>            # rsync, stop xterra-live, threads sweep, per board
bash ops_kit/hil/hil_farm.sh brains  <policy>            # one onboard.py per board (1 torch thread)
bash ops_kit/hil/hil_farm.sh run     <policy> ladder 0   # smoke gate on lane 0, one shard per lane, then merge
bash ops_kit/hil/hil_farm.sh stop
```

From Cursor's shell, wrap each line: `zsh ops_kit/hil/scripts/lrun.sh 'bash ops_kit/hil/hil_farm.sh find'`.
`<policy>` is relative to the xTerra folder on the Mac and on the boards. Lanes default to A 192.168.2.12:47011 and
B 192.168.2.13:47021 (`LANES="letter:ip:target_port[:sensor_port] ..."`; any number of lanes works, a third board is
one more entry). The ladder with `--batch stage` is estimated at about 12.3 h on one board (`--dry-run` prints the
estimate) and about half that, ≈6.1 h, on two. `run` exits with the merged verdict.

First time per board, in Terminal.app (asks the board user's password once, then sudo's on the board):

```bash
bash ops_kit/rpi4/mac_setup_pi.sh 192.168.2.12 <user> xterra-pi-a     # key + ~/.ssh/config Host xterra-pi-a
bash ops_kit/rpi4/mac_setup_pi.sh 192.168.2.13 <user> xterra-pi-b
for h in xterra-pi-a xterra-pi-b; do
  PI_HOST=$h bash ops_kit/rpi4/push_to_pi.sh && ssh -t $h 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh'
done                                                                   # ~/xterra, ~/xterra-venv (+cpu torch), ~/.xterra_env
```

A lane's ssh name is `xterra-pi-<letter>`; `ALIAS_A=<user>@<ip>` overrides it.
By hand: `hil.py bench ... --shard k/2 --out <dir>/lane<k>` on each lane, then
`hil.py merge <dir>/laneA <dir>/laneB --out <dir>/merged`. `merge` refuses a missing lane;
`--partial` merges what is there as RERUN NEEDED.

Rehearsal without boards (two brains on this Mac; checks the farm, its timing is not a Pi's):

```bash
export LANES="A:127.0.0.1:47111:47110 B:127.0.0.1:47121:47120" GATE=off
bash ops_kit/hil/hil_farm.sh brains <policy> && bash ops_kit/hil/hil_farm.sh run <policy> stage1_smoke 0 none
bash ops_kit/hil/hil_farm.sh stop; unset LANES GATE     # the lanes must be exported: every step reads them
```

Two brains on this Mac are not starved (stage1_smoke, 4/3 split: REAL 1.3 ms mean, slow ticks all Pi compute,
RIG reached the robot: no); three were (REAL 5.2 ms, up to 284 slow ticks), so a Mac rehearsal says nothing
about a third board.

`--rig-mode subtract` (default): Ethernet RTT never reaches the simulated robot.  
`--organiser-payload on`: apply organiser CoM draw (not the std-2 `s2r_hil.py bench` path).

### Part A / B day plan → **2141** jobs

214 ladder cases x the ten factor sets of each case's stage = 2140, + one `official_min_1` closeout (batch
overlays never go on it). B1 is Mac-only; the rig uses `pi_nominal`. Full audit:
`docs/HIL_FULL_PIPELINE_AUDIT.md`.

---

## 3. Cockpit (merged tracks)

```bash
.mujoco-venv/bin/mjpython ops_kit/hil/hil.py cockpit \
  --policy dark/submission/final.pt --extra-tracks --terra \
  --realism eval --cycle organiser,neutral --pi $PI
```

| Control | What |
|---------|------|
| Stick | cmd vel (Mac pad, else Pi USB) |
| Y / X | next / prev track |
| B | restart lane (applies pending F7 preset) |
| F6 | camera chase → orbit → free |
| F7 | cycle `--cycle` presets (at next restart) |
| Esc | quit |

HUD: motion, health (CoT / falls / dwell), command path + RF miss, Pi REAL (p50/p99, threads, load_sim), REAL/MODEL/RIG latency, preset + factor digest.

---

## Operator FAQ (short)

| Topic | Answer |
|-------|--------|
| Factor choice | `--with NAME=V` / `--without NAME`; case_spec wins; then `--with`; then batch; then Sobol |
| Physical numbers | Part B registry + `factors.yaml`; product ≥ 0.72; wheel re-solve after friction |
| RF / reply miss | HUD “RF miss — holding stick” / “Link lost — waiting”; reply miss → RIG fault after drops |
| Budget pack | `--budget-min M` packs a seeded subset of the suite by wall secs (×1.6 −10%) |
| `official_min_1` / `--require-ob` | Day-plan closeout; `--ob-pick` / `--only` filter tags; default `--require-ob 0` |
| Official package | Mac: `official_bench_package/run_benchmark.py`. Pi path: `hil.py bench --suite ob-*` (policy on Pi) |
| RIG subtract | Default; RTT measured, not applied. “RIG reached the robot: no” |
| Sobol randomize | Scrambled Sobol; aux `[S, 0xC9]`; episode seeds `[S, i]`; `--rand-cmd` scales speeds ×s, times ÷s |
| Gate before full | `--gate stage1_smoke` needs fresh threads report unless `--gate off` |
| Threads sweep | `runtime pi --threads-sweep 1`; P0-06 freshness = same sha + deploy + &lt;24 h |

---

## Deploy code to the Pi

```bash
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh     # or <user>@192.168.2.12; hil_farm.sh bringup does every lane
# confirm
ssh xterra-pi-lan 'ls ~/xterra/ops_kit/hil/{hil,runtime,onboard}.py'
```

Official package assets stay on the Mac; only the policy runs on the Pi.

---

## Older entry points

`s2r_hil.py run|bench|cockpit|replay` and `body.py` still work. Prefer `hil.py` for scoring, stages, official suites, randomize, runtime, and cockpit F7.

Longer Pi cheat sheet: [`docs/RPI4_COMMANDS.md`](docs/RPI4_COMMANDS.md).

# Combined RPi4 HIL

`hil.py` + `onboard.py` score a `policy.pt` (+ `deploy.yaml`) on a real Pi 4.  
**Mac** = body/world · **Pi** = brain. Use **Terminal.app** for Pi SSH, or `zsh ops_kit/hil/scripts/lrun.sh '<cmd>'`
from an app's shell (macOS Local Network privacy blocks Cursor's shell from the boards' subnet).

| | |
|---|---|
| Mac | `xTerra` · `.mujoco-venv/bin/python` · viewer `mjpython` |
| Pi | two boards on Internet Sharing: A `192.168.2.12` (`ssh xterra-pi-a`), B `192.168.2.13` (`ssh xterra-pi-b`); `bash ops_kit/hil/hil_farm.sh find` lists them. One board on the static cable: `10.42.0.2` (`ssh xterra-pi-lan`) · `~/xterra` · `. ~/.xterra_env` · **1** Torch thread |
| Ports | `:47010` sensors · `:47011` targets |

[User handbook](HIL_USER_HANDBOOK.md) · [PART_A](PART_A_SELECT_TEST_CASES.md) · [PART_B](PART_B_PHYSICAL_FACTOR_SETS.md) · [HIL_CMDS.md](../HIL_CMDS.md)

---

## Modes

Modes are **not** a sequence — pick what you need. Only the [policy ladder](#new-policypt--ladder) is ordered.  
`bench` / `run` / `cockpit` need `onboard.py` listening first.

```mermaid
flowchart TD
  q{"Need?"}
  q -->|suite scores| bench
  q -->|one case or replay| run
  q -->|live HUD| cockpit
  q -->|threads SAFE| rtPi["runtime pi"]
  q -->|latency report| rtRun["runtime run"]
  q -->|wall estimate| rtEst["runtime estimate"]
  q -->|inspect| listFactors["list / factors"]
  q -->|start brain| onboard["onboard.py"]
```

| Mode | Use when | Command |
|------|----------|---------|
| `onboard.py` | Start the Pi brain (required before bench / run / cockpit) | Pi: `onboard.py --policy … --listen 0.0.0.0` |
| `list` | See suites and case counts | `hil.py list` |
| `factors` | Preview resolved Part B factors (no Pi) | `hil.py factors --world drive` |
| `runtime pi` | Check compute budget; unlock gated bench (p99 under 12 ms) | Pi: `hil.py runtime pi … --threads-sweep 1` |
| `runtime estimate` | Estimate wall time for a suite (no Pi) | `hil.py runtime estimate --suite …` |
| `runtime run` | Post-mortem latency after a bench | `hil.py runtime run --from <stem>.json` |
| `run` | One case, or replay a job with optional viewer | `hil.py run --case` / `--job` |
| `cockpit` | Live stick + tracks + HUD | `mjpython hil.py cockpit` |
| `bench` | Score a suite / stage / official; get PASS/FAIL/RERUN | `hil.py bench --suite …` |

Examples (`PI=192.168.2.12`, board A):

```bash
$PY ops_kit/hil/hil.py list
$PY ops_kit/hil/hil.py factors --world drive --realism eval
# Pi: python ops_kit/hil/hil.py runtime pi "$PPI" --with load_sim --threads-sweep 1
# Pi: python ops_kit/hil/onboard.py --policy ~/xterra/"$PPI" --listen 0.0.0.0
$PY ops_kit/hil/hil.py bench --policy "$P" --suite stage1_smoke --batch 1 --seeds 0 \
  --pi $PI --gate stage1_smoke
$PY ops_kit/hil/hil.py run --policy "$P" --case hold_5 --pi $PI
.mujoco-venv/bin/mjpython ops_kit/hil/hil.py cockpit --policy "$P" \
  --extra-tracks --terra --pi $PI
$PY ops_kit/hil/hil.py runtime run --from ops_kit/runs/hil_bench/<stem>.json
$PY ops_kit/hil/hil.py runtime estimate --suite stage1_smoke --seeds 0
```

Verdicts in `ops_kit/runs/hil_bench/<stem>.md` / `.json`. The exit code is the verdict: 0 PASS (or NOT SCORED),
1 FAIL, 3 RERUN NEEDED, 2 usage error. `RERUN NEEDED` = RIG issue, not policy FAIL.

---

## New `policy.pt` — ladder

**This** path is ordered. Stop on FAIL / RERUN. **2141** jobs (214 cases × 10 factor sets, 1 seed, + official).

```mermaid
flowchart TD
  s0["0 local smoke optional"] --> s1["1 sync"]
  s1 --> s2["2 runtime pi"]
  s2 --> s3["3 onboard"]
  s3 --> a["stage1"]
  a -->|PASS| b["stage2 to 7 + official"]
  a -->|FAIL| stop["stop"]
```

| # | Tests | Command |
|--:|-------|---------|
| 0 | Local load (optional) | `onboard` + `run --case hold_5` @ `127.0.0.1` |
| 1 | Sync | `rsync` · `push_to_pi` |
| 2 | Threads SAFE | Pi: `runtime pi --threads-sweep 1` |
| 3 | Brain up | Pi: `onboard.py --listen 0.0.0.0` |
| 4 | Cable + alive (7) · 70 | `bench --suite stage1_smoke --batch 1` |
| 5 | Std + ramps (14) · 140 | `bench --suite stage2_core --batch 2` |
| 6 | Command + gate (39) · 390 | `bench --suite stage3_command --batch 3` |
| 7 | Battery + rob (50) · 500 | `bench --suite stage4_plant --batch 4` |
| 8 | Rand + terra (14) · 140 | `bench --suite stage5_tracks --batch 4` |
| 9 | Gate6 (16) · 160 | `bench --suite stage6_gate6 --batch 5` |
| 10 | Organiser (74) + official · 741 | `bench --suite stage7_organiser --batch 5 --require-ob 1 --ob-pick pi_nominal` |

```bash
cd /Users/par_04/code_playground/interiit_26/xTerra
PY=.mujoco-venv/bin/python
P=policies/mine/my_policy.pt
PPI=policies/mine/my_policy.pt
PI=192.168.2.12; PI_HOST=xterra-pi-a          # board A (bash ops_kit/hil/hil_farm.sh find)
ls "$(dirname "$P")/deploy.yaml"

# 0 optional local smoke
$PY ops_kit/hil/onboard.py --policy "$P" --listen 127.0.0.1 \
  --sensor-port 47010 --target-port 47011 --js none --log '' --duration 120 &
OPID=$!
$PY ops_kit/hil/hil.py run --policy "$P" --case hold_5 --profile off \
  --pi 127.0.0.1 --sensor-port 47010 --target-port 47011
kill $OPID 2>/dev/null; wait $OPID 2>/dev/null || true

# 1 sync
rsync -az "$(dirname "$P")/" "$PI_HOST:xterra/$(dirname "$PPI")/"
PI_HOST=$PI_HOST bash ops_kit/rpi4/push_to_pi.sh

# 2–3 on the Pi (ssh $PI_HOST from Terminal.app)
# . ~/.xterra_env && cd ~/xterra
# sudo systemctl stop xterra-live && pkill -f onboard.py || true
# python ops_kit/hil/hil.py runtime pi "$PPI" --with load_sim --threads-sweep 1
# python ops_kit/hil/onboard.py --policy ~/xterra/"$PPI" --listen 0.0.0.0

# 4–10 Mac
HIL="$PY ops_kit/hil/hil.py bench --policy $P --seeds 0 --pi $PI --gate stage1_smoke"
$HIL --suite stage1_smoke --batch 1
$HIL --suite stage2_core --batch 2
$HIL --suite stage3_command --batch 3
$HIL --suite stage4_plant --batch 4
$HIL --suite stage5_tracks --batch 4
$HIL --suite stage6_gate6 --batch 5
$HIL --suite stage7_organiser --batch 5 --require-ob 1 --ob-pick pi_nominal
```

Both boards at once: `bash ops_kit/hil/hil_farm.sh bringup "$P" && bash ops_kit/hil/hil_farm.sh brains "$P" &&
bash ops_kit/hil/hil_farm.sh run "$P" ladder 0` runs the same ladder (stage1_smoke gate first) split over the two
boards, about 6.1 h instead of 12.3 h, merged into one verdict. See [HIL_CMDS.md](../HIL_CMDS.md).

Flags: `--with` / `--without` · `--profile` · `--realism` · `--gate off` · `--rig-mode subtract`.  
Product ≥ 0.72. Latency = REAL + MODEL + RIG. More: [HIL_CMDS.md](../HIL_CMDS.md).

---

## One-time setup

Two boards on the Mac's Internet Sharing bridge (`bridge100`, 192.168.2.1): A `192.168.2.12`, B `192.168.2.13`
(DHCP: check with `hil_farm.sh find`). One board on the static cable is `10.42.0.1` ↔ `10.42.0.2`. Stop
`xterra-live` before scored HIL. In Terminal.app (asks each board user's password once):

```bash
.mujoco-venv/bin/python -c "import mujoco, torch, yaml, scipy; print('ok')"
bash ops_kit/rpi4/mac_setup_pi.sh 192.168.2.12 <user> xterra-pi-a
bash ops_kit/rpi4/mac_setup_pi.sh 192.168.2.13 <user> xterra-pi-b
for h in xterra-pi-a xterra-pi-b; do
  PI_HOST=$h bash ops_kit/rpi4/push_to_pi.sh && ssh -t $h 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh'
done
bash ops_kit/hil/hil_farm.sh find          # both boards, as a LANES= line
```

Static cable instead: `bash ops_kit/rpi4/mac_setup_pi.sh 10.42.0.2 xterra` (alias `xterra-pi`), then
`push_to_pi.sh` and `setup_rpi4.sh --service`.

| Check | Expect |
|-------|--------|
| onboard | `listening on 0.0.0.0:47010` |
| bench | `Pi [VALID]` · `RIG … NOT applied` |
| threads | p99 under 12 ms |

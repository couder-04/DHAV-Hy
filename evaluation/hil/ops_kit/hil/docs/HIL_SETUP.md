# Combined RPi4 HIL

`hil.py` + `onboard.py` score a `policy.pt` (+ `deploy.yaml`) on a real Pi 4.  
**Mac** = body/world · **Pi** = brain. Use **Terminal.app** for Pi SSH.

| | |
|---|---|
| Mac | `xTerra` · `.mujoco-venv/bin/python` · viewer `mjpython` |
| Pi | `~/xterra` @ `10.42.0.2` · `ssh xterra-pi-lan` · `. ~/.xterra_env` · **1** Torch thread |
| Ports | `:47010` sensors · `:47011` targets |

[PART_A](PART_A_SELECT_TEST_CASES.md) · [PART_B](PART_B_PHYSICAL_FACTOR_SETS.md) · [HIL_CMDS.md](../HIL_CMDS.md)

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
| `runtime pi` | Check compute budget; unlock gated bench (p99 under 12 ms) | Pi: `hil.py runtime pi … --threads-sweep 1,2,4` |
| `runtime estimate` | Estimate wall time for a suite (no Pi) | `hil.py runtime estimate --suite …` |
| `runtime run` | Post-mortem latency after a bench | `hil.py runtime run --from <stem>.json` |
| `run` | One case, or replay a job with optional viewer | `hil.py run --case` / `--job` |
| `cockpit` | Live stick + tracks + HUD | `mjpython hil.py cockpit` |
| `bench` | Score a suite / stage / official; get PASS/FAIL/RERUN | `hil.py bench --suite …` |

Examples:

```bash
$PY ops_kit/hil/hil.py list
$PY ops_kit/hil/hil.py factors --world drive --realism eval
# Pi: python ops_kit/hil/hil.py runtime pi "$PPI" --with load_sim --threads-sweep 1,2,4
# Pi: python ops_kit/hil/onboard.py --policy ~/xterra/"$PPI" --listen 0.0.0.0
$PY ops_kit/hil/hil.py bench --policy "$P" --suite stage1_smoke --batch 1 --seeds 0 \
  --pi 10.42.0.2 --gate stage1_smoke
$PY ops_kit/hil/hil.py run --policy "$P" --case hold_5 --pi 10.42.0.2
.mujoco-venv/bin/mjpython ops_kit/hil/hil.py cockpit --policy "$P" \
  --extra-tracks --terra --realism eval --pi 10.42.0.2
$PY ops_kit/hil/hil.py runtime run --from ops_kit/runs/hil_bench/<stem>.json
$PY ops_kit/hil/hil.py runtime estimate --suite stage1_smoke --seeds 0
```

Verdicts in `ops_kit/runs/hil_bench/<stem>.md` / `.json` (exit code stays 0 — read the report).  
`RERUN NEEDED` = RIG issue, not policy FAIL.

---

## New `policy.pt` — ladder

**This** path is ordered. Stop on FAIL / RERUN. **2501** jobs (1 seed × 10 factor sets + official).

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
| 2 | Threads SAFE | Pi: `runtime pi --threads-sweep 1,2,4` |
| 3 | Brain up | Pi: `onboard.py --listen 0.0.0.0` |
| 4 | Cable + alive (8) · 80 | `bench --suite stage1_smoke --batch 1` |
| 5 | Std + ramps (15) · 150 | `bench --suite stage2_core --batch 2` |
| 6 | Command + gate (39) · 390 | `bench --suite stage3_command --batch 3` |
| 7 | Battery + rob (63) · 630 | `bench --suite stage4_plant --batch 4` |
| 8 | Rand + terra (15) · 150 | `bench --suite stage5_tracks --batch 4` |
| 9 | Gate6 (32) · 320 | `bench --suite stage6_gate6 --batch 5` |
| 10 | Organiser + official · 781 | `bench --suite stage7_organiser --batch 5 --require-ob 1 --ob-pick pi_nominal` |

```bash
cd /Users/par_04/code_playground/interiit_26/xTerra
PY=.mujoco-venv/bin/python
P=policies/mine/my_policy.pt
PPI=policies/mine/my_policy.pt
ls "$(dirname "$P")/deploy.yaml"

# 0 optional local smoke
$PY ops_kit/hil/onboard.py --policy "$P" --listen 127.0.0.1 \
  --sensor-port 47010 --target-port 47011 --js none --log '' --duration 120 &
OPID=$!
$PY ops_kit/hil/hil.py run --policy "$P" --case hold_5 --profile off \
  --pi 127.0.0.1 --sensor-port 47010 --target-port 47011
kill $OPID 2>/dev/null; wait $OPID 2>/dev/null || true

# 1 sync
rsync -az "$(dirname "$P")/" "xterra-pi-lan:xterra/$(dirname "$PPI")/"
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh

# 2–3 Pi (Terminal.app)
# . ~/.xterra_env && cd ~/xterra
# sudo systemctl stop xterra-live && pkill -f onboard.py || true
# python ops_kit/hil/hil.py runtime pi "$PPI" --with load_sim --threads-sweep 1,2,4
# python ops_kit/hil/onboard.py --policy ~/xterra/"$PPI" --listen 0.0.0.0

# 4–10 Mac
HIL="$PY ops_kit/hil/hil.py bench --policy $P --seeds 0 --pi 10.42.0.2 --gate stage1_smoke"
$HIL --suite stage1_smoke --batch 1
$HIL --suite stage2_core --batch 2
$HIL --suite stage3_command --batch 3
$HIL --suite stage4_plant --batch 4
$HIL --suite stage5_tracks --batch 4
$HIL --suite stage6_gate6 --batch 5
$HIL --suite stage7_organiser --batch 5 --require-ob 1 --ob-pick pi_nominal
```

Flags: `--with` / `--without` · `--profile` · `--realism` · `--gate off` · `--rig-mode subtract`.  
Product ≥ 0.72. Latency = REAL + MODEL + RIG. More: [HIL_CMDS.md](../HIL_CMDS.md).

---

## One-time setup

Ethernet `10.42.0.1` ↔ `10.42.0.2`. Stop `xterra-live` before scored HIL.

```bash
.mujoco-venv/bin/python -c "import mujoco, torch, yaml, scipy; print('ok')"
bash ops_kit/rpi4/mac_setup_pi.sh 10.42.0.2 xterra
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh
ssh xterra-pi-lan 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh --service'
ping -c 2 10.42.0.2
```

| Check | Expect |
|-------|--------|
| onboard | `listening on 0.0.0.0:47010` |
| bench | `Pi [VALID]` · `RIG … NOT applied` |
| threads | p99 under 12 ms |

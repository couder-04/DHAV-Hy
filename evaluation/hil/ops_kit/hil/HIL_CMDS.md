# HIL — combined front end (`hil.py`)

From the Mac:

```bash
cd ~/code_playground/interiit_26/xTerra
PY=.mujoco-venv/bin/python
```

Pi: `ssh xterra-pi-lan` (`10.42.0.2`). Policy: `dark/submission/final.pt`.  
**Setup (cable, one-time Pi, first session):** [`docs/HIL_SETUP.md`](docs/HIL_SETUP.md).  
Frozen contracts: [`docs/PART_A_SELECT_TEST_CASES.md`](docs/PART_A_SELECT_TEST_CASES.md), [`docs/PART_B_PHYSICAL_FACTOR_SETS.md`](docs/PART_B_PHYSICAL_FACTOR_SETS.md).  
From-scratch audit: [`docs/HIL_PIPELINE_FROM_SCRATCH.md`](docs/HIL_PIPELINE_FROM_SCRATCH.md).

Nothing starts by itself. Run Pi brain and Mac body separately. Prefer **Terminal.app** for Pi SSH (Cursor shell often cannot reach the LAN).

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
ping -c 2 10.42.0.2

ssh -o ClearAllForwardings=yes xterra-pi-lan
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
  --with load_sim --threads-sweep 1,2,4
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
# first cable check (80 jobs with Batch 1 × 1 seed in the day plan; smoke is smaller)
$PY ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite stage1_smoke --seeds 0 --gate stage1_smoke --dry-run

# gated full / ladder needs a fresh threads.json (or --gate off)
$PY ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite ladder --seeds 0 --batch 1 --gate stage1_smoke --pi 10.42.0.2

# official smoke (B1 dropped; use pi_nominal on the rig)
$PY ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite ob-quick --only pi_nominal --gate off --pi 10.42.0.2

# Sobol fuzz after the fixed suite (N = valid samples; Wilson gate only if N≥16)
$PY ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite stage1_smoke --randomize 8 --master-seed 1 --rand-cmd --gate off --dry-run
```

Suites: `stage1_smoke`…`stage7_organiser`, `ladder` (250), `everything` (260), `full`, `quick`,  
`ob-quick` / `ob-edges` / `ob-realistic` / `ob-stress` / `ob-all --n-random N`.

`--rig-mode subtract` (default): Ethernet RTT never reaches the simulated robot.  
`--organiser-payload on`: apply organiser CoM draw (not the std-2 `s2r_hil.py bench` path).

### Part A / B day plan → **2501** jobs

Stages × batches (Batch overlays never on `official_min_1`) + one official_min_1 closeout.  
See Part A §2.5. B1 is Mac-only; the rig uses `pi_nominal`.

---

## 3. Cockpit (merged tracks)

```bash
.mujoco-venv/bin/mjpython ops_kit/hil/hil.py cockpit \
  --policy dark/submission/final.pt --extra-tracks --terra \
  --realism eval --cycle organiser,neutral --pi 10.42.0.2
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
| Threads sweep | `runtime pi --threads-sweep 1,2,4`; P0-06 freshness = same sha + deploy + &lt;24 h |

---

## Deploy code to the Pi

```bash
PI_HOST=xterra-pi-lan bash ops_kit/rpi4/push_to_pi.sh
# confirm
ssh xterra-pi-lan 'ls ~/xterra/ops_kit/hil/{hil,runtime,onboard}.py'
```

Official package assets stay on the Mac; only the policy runs on the Pi.

---

## Older entry points

`s2r_hil.py run|bench|cockpit|replay` and `body.py` still work. Prefer `hil.py` for scoring, stages, official suites, randomize, runtime, and cockpit F7.

Longer Pi cheat sheet: [`docs/RPI4_COMMANDS.md`](docs/RPI4_COMMANDS.md).

# Three-Pi HIL — user manual

## Overall pipeline

```text
1. Mac: policy shortlisting (REQUIRED)  → emulator screens candidates; only survivors get Pis
2. Mac: final policy selection          → choose final.pt + deploy.yaml from the shortlist
3. Both laptops: hardware preparation   → bring up three Pi brains, pass preflight
4. Three Pis: real HIL evaluation       → 308 jobs concurrently
5. Mac: merge and verdict               → merged/report.md → PASS / FAIL
6. Optimization loop                    → if FAIL, fix policy, re-shortlist on Mac, repeat
```

**Mac shortlisting is required before any timed Pi run.** Board time is scarce (~45–75 min per candidate on three Pis). Do not put every `.pt` on the farm — screen on the Mac first, then spend Pi hours only on the shortlist. Screening is never a readiness verdict; the hardware verdict must still come from all three Pis.

### Execution timeline (one shortlisted candidate through a full `rpi45` pass)

| Step | Task | Where | Time |
|---:|---|---|---|
| 1 | Job selection (308 jobs already frozen) | Already done | Done |
| 2 | **Shortlist on Mac emulator (required)** | Mac | ~15–30 min\* |
| 3 | Select final `.pt` + verify `deploy.yaml` | Mac | ~5 min |
| 4 | Bring up Pi A, B and C | Both laptops | ~10–15 min |
| 5 | Preflight all three Pis | Both laptops | ~5–10 min |
| 6 | Run 308 jobs in parallel | 3 Pis | ~45–75 min |
| 7 | Transfer Pi C results and merge | Mac | ~5–10 min |
| 8 | Analyze report and decide next change | Mac | ~10–15 min |

**Wall clock for one full Pi pass: about 95–165 min (~1 h 35 min to 2 h 45 min)** after job selection is done. Shortlisting many policies on the Mac is cheaper than burning that budget on weak candidates.

\*Shortlist time scales with how many policies you screen. Do **not** run emu screening on the same Mac while lanes A/B are timing — it steals cores and inflates wall time. Step 6 wall time is measured per lane; 45 min is the planning estimate (factor 1.6), not a fail threshold.

Physics stays on the laptops; each Pi is only the brain.

| | Laptop with 2 Pis | Other laptop |
|---|---|---|
| Boards | Pi A + Pi B | Pi C |
| Jobs (`rpi45`) | lane A 103 + lane B 103 | lane C 102 |
| Script | `run_local_ab.sh` | `laneC/` |

Package: this folder (`rpi3`). Harness: your `xTerra` tree.

**Agent runbooks (do exactly this):** Laptop 1 → [`agent_A_B.md`](agent_A_B.md) · Laptop 2 → [`agent_C.md`](agent_C.md).

---

## 1. Job selection (timeline step 1 — already frozen)

A scored **job** is always a pair:

```text
job = scenario (Part A)  +  physical factor set (Part B)
```

You choose scenarios. Separately you choose how hard the plant / world is. The case spec is never edited; a factor set only overlays what that case allows.

### 1.1 Part A — the 214 scenarios (seven stages)

Stages are disjoint. One case sits in exactly one stage. Order is catalog order, not “easy → hard”.

| Stage | Suite | N | What |
|---:|---|---:|---|
| 1 | `stage1_smoke` | 7 | Cable + is the policy alive (also the gate) |
| 2 | `stage2_core` | 14 | Rest of `std` + HIL ramps |
| 3 | `stage3_command` | 39 | Stick sweep, diag holds, gate-only commands |
| 4 | `stage4_plant` | 50 | Battery + robustness on **known** tracks |
| 5 | `stage5_tracks` | 14 | Random tracks + soft ground (`--extra-tracks --terra`) |
| 6 | `stage6_gate6` | 16 | Gate 6 realistic + combined |
| 7 | `stage7_organiser` | 74 | Organiser bench only |
| | **ladder** | **214** | |

```text
7 + 14 + 39 + 50 + 14 + 16 + 74 = 214
```

Plant (4) and tracks (5) are separate on purpose: a soft-ground fail must not bury a CoT / payload / friction result.

**Unscored but still run** (stairs / drops; reported, out of the pass rate):  
`std/obstacles_15`, `std/temple_{1,2,24,3}`, `bat/obst_1.5`, `bat/temple_2.4`, `om/rw_stairs8_vx1`.

### 1.2 Part B — the factor sets

Each stage maps to a **batch** of ten named sets (sets 1–50 total):

| Stage | Batch | First set (baseline) | Sets |
|---:|---:|---|---|
| 1 | 1 | 1 `nominal_clean` | 1–10 |
| 2 | 2 | 11 `hw_delay_base` | 11–20 |
| 3 | 3 | 21 `eval_plain` | 21–30 |
| 4–5 | 4 | 31 `harsh_delay` | 31–40 |
| 6–7 | 5 | 41 `edge_delay_max` | 41–50 |

- `--batch stage` → each case × the **ten** sets of its own stage → **214 × 10 = 2140** jobs (full ladder).
- `--set N` → one named set.
- Neither → case alone, no overlay.

Precedence (frozen): case spec → `--with` → named set / realism / profile → Sobol fill → defaults.  
`--randomize` is a separate fuzz night; the ladder does **not** use it.

### 1.3 What is kept vs cut

| Bucket | N | In a readiness verdict? |
|---|---:|---|
| **Selected** (ladder) | **214** | yes (8 stairs/drops reported, out of the rate) |
| **Removed** (ideal worlds / duplicates) | **48** | no — not runnable |
| **Stress** (outside physical limits) | **65** | no — `--allow-stress` only, labelled STRESS |
| **`gate/` twin of a `std/` case** | **8** | ladder keeps `std/`, skips the twin |

Raw stage catalogs were 250; after stress / ideal / duplicate cuts and the gate-6 `combined` swap: **214**.

Inspect on the Mac:

```bash
cd /path/to/xTerra
.mujoco-venv/bin/python ops_kit/hil/hil.py list
.mujoco-venv/bin/python ops_kit/hil/hil.py list --removed
.mujoco-venv/bin/python ops_kit/hil/hil.py list --limits
.mujoco-venv/bin/python ops_kit/hil/hil.py factors
```

Full case lists and every cut reason: `ops_kit/hil/docs/PART_A_SELECT_TEST_CASES.md`,  
factor contracts: `ops_kit/hil/docs/PART_B_PHYSICAL_FACTOR_SETS.md`.

### 1.4 How `rpi45` picks jobs from that (this package)

Two benches sit on the same selection. Only **A** is the day plan here.

**A. `rpi45` — 45-minute sample (308 jobs) — use this**

Built by `ops_kit/hil/scripts/build_rpi45.py` (not by `--budget-min`, so stages are never silently dropped):

1. **Pass 1:** every one of the **214** ladder cases, **once**, under that stage’s **first** factor set  
   (1 / 11 / 21 / 31 / 41 as in the table above).
2. **Pass 2:** stage 6, stage 7, and the four `terra/` grounds once more at set **50** `batch5_edge_all`  
   (edge of what the robot can meet) → +94 jobs.
3. **Lane split:** longest-first (LPT) into A / B / C so each lane holds ~1658 sim seconds  
   → ~45 min at wall factor **1.6**.

```text
214 (baseline) + 94 (edge pass) = 308 jobs
lane A 103 · lane B 103 · lane C 102
```

It samples ladder coverage **one set deep**. A case that passes its baseline can still fail the other nine.

**45 minutes is an estimate.** Each lane records wall time it actually took. Going over is written down; it is **not** a policy failure.

Runnable file — all three machines pass **this same file**:

```text
lanes/rpi45/rpi45.yaml
```

`lane_A.yaml` / `lane_B.yaml` / `lane_C.yaml` are **reading copies only** — do not pass them to `hil.py` (wrong name/hash → merge refuses).

**B. Full ladder — exhaustive (do not start yet)**

```text
hil.py bench --suite ladder --batch stage --seeds 0 --shard k/3 …
```

214 × 10 = **2140** jobs ≈ **4.1 h** on three boards. Listed in `lanes/full/lane_{A,B,C}.txt`. **Unstarted** in this experiment.

---

## 2. Mac shortlisting (timeline step 2 — required)

**Do this before bringup / preflight / any timed Pi lane.** You are choosing **which policies** get the fixed job list from §1 — not which jobs to invent. With ~1.5–3 h of wall clock per Pi pass, shortlisting on the Mac is how you keep the farm for policies that already look promising.

Screen each candidate with `emu/`: a laptop brain that answers like a Pi and replays compute times from a **board-recorded** timing card. Same A/B/C job split as the real bench.

```bash
cd /path/to/rpi3
# for each candidate policy:
POLICY=policies/<name>/final.pt bash emu/preflight_emu.sh brain   # start replaying brain + stamp
POLICY=policies/<name>/final.pt bash emu/run_emu_rig.sh           # same A/B/C split as the boards
# keep only survivors for §5
```

Rules for shortlisting:

- **Required before Pi time** when more than one policy is in play (or after a FAIL, before burning another Pi pass).
- Every emu report says **SCREENING**, `readiness: false`, and names the card. It is a filter, **not** a verdict.
- Survivors still must run on real Pis (§5) before anything is called ready.
- Do not merge an emu lane with a board lane — the harness refuses that.
- Do not run shortlisting on the Mac that is currently timing lanes A/B.
- Cards must be from ARM Linux boards (laptop-recorded cards are refused unless you override for testing). See `emu/cards/README.md`.
- Do **not** start the 2140-job ladder until a candidate has a clear real-Pi `rpi45` result.

### Final pick (timeline step 3)

```bash
export POLICY=policies/<name>/final.pt
ls "$(dirname "$POLICY")/deploy.yaml"   # must exist
# same relative path on every laptop and every Pi
```

---

## 3. Rules that keep the three lanes one bench

1. Every lane runs the **same** `rpi45.yaml` with its own `--lane` and its own `--out`.
2. Preflight must pass **before** any episode (policy SHA, 1 torch thread, `load_sim=hw`, code SHA).
3. Merge refuses mismatched experiment / jobs checksum / policy / code, missing or duplicated jobs, or a dead-link `INTERRUPTED` lane.
4. A Pi silent after retries **stops that lane** (`INTERRUPTED`). A policy FAIL does **not** stop the lane.
5. Re-run the same command to resume: finished jobs are kept.
6. A+B without C can merge as **PARTIAL** only — that is a diagnostic, not a verdict.

Exit codes: `0` PASS · `1` FAIL · `3` RERUN / INTERRUPTED / PARTIAL · `2` setup (nothing scored).

---

## 4. One-time setup (before timeline step 4)

### Laptop with two Pis (Mac)

```bash
cd /path/to/xTerra
bash ops_kit/hil/hil_farm.sh find          # note IPs; export LANES= if they moved
# first time per board:
bash ops_kit/rpi4/mac_setup_pi.sh <ip> <user> xterra-pi-a   # repeat for B
PI_HOST=xterra-pi-a bash ops_kit/rpi4/push_to_pi.sh
ssh -t xterra-pi-a 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh'
```

Keep `rpi3` beside `xTerra` (or set `XT=`). Use **Terminal.app** for anything that talks to a Pi (macOS Local Network).

Default ports: A targets `:47011`, B `:47021`, each Pi sensors `:47010`.

### Other laptop + Pi C

1. Put an `xTerra` tree on that laptop (same commit the package pins — see `manifest.json`).
2. Copy this `rpi3` package next to it.
3. Push code + policy to Pi C; copy `laneC/pi` onto the Pi as `~/xterra/rpi3`:

```bash
PI_HOST=<pi-c> bash ops_kit/rpi4/push_to_pi.sh
scp -r laneC/pi <user>@<pi-c>:~/xterra/rpi3
```

Lane C targets port **47031**.

---

## 5. Run the selected jobs on 3 Pis (timeline steps 4–6)

Uses the **frozen** `rpi45` list from §1 against the **candidate** from §2. You are not selecting jobs here.

Set once (same `POLICY` as §2):

```bash
export POLICY=policies/<name>/final.pt
# optional: XT=/path/to/xTerra   OUT=...   LANE_A=ip:47011:47010   LANE_B=ip:47021:47010
```

### On the laptop with two Pis

```bash
cd /path/to/rpi3

POLICY=$POLICY bash run_local_ab.sh bringup      # push + threads sweep on A and B
POLICY=$POLICY bash run_local_ab.sh brains       # start onboard.py on both Pis
POLICY=$POLICY bash run_local_ab.sh preflight    # must pass
POLICY=$POLICY bash run_local_ab.sh              # lanes A + B (~45–75 min wall)
```

Watch progress in `$OUT/laneA.stdout.log` and `laneB.stdout.log`  
(`OUT` defaults to `xTerra/runs/rpi3/<experiment-id>/`).

### On Pi C

```bash
bash ~/xterra/rpi3/START_BRAIN.sh policies/<name>/final.pt
# status | stop also work
```

### On the other laptop

```bash
cd /path/to/rpi3
POLICY=$POLICY PI_HOST=<ssh-to-pi-c> bash laneC/preflight.sh sweep   # once per board
POLICY=$POLICY PI=<pi-c-ip>          bash laneC/preflight.sh
POLICY=$POLICY PI=<pi-c-ip>          bash laneC/run_lane_c.sh

tar czf laneC.tgz -C <out-dir> laneC     # send back to the first laptop
```

### Merge (first laptop, after `laneC/` is in place)

```bash
# put the other laptop's laneC directory at $OUT/laneC
POLICY=$POLICY bash run_local_ab.sh merge
# → $OUT/merged/report.md
```

Without C:

```bash
POLICY=$POLICY bash run_local_ab.sh merge    # writes merged_partial, labelled PARTIAL, exit 3
```

---

## 6. Resume / stop / re-check

| Situation | What to do |
|---|---|
| Board died mid-lane | Restart brain; re-run the **same** lane command — finished jobs are kept |
| Want a clean lane | Add `--fresh` via `EXTRA="--fresh"` (re-runs everything) |
| Stop A/B farm brains | `bash $XT/ops_kit/hil/hil_farm.sh stop` |
| Stop Pi C brain | `bash ~/xterra/rpi3/START_BRAIN.sh stop` |
| Compare three preflights | `python $XT/ops_kit/hil/hil.py preflight --compare $OUT/preflight/laneA $OUT/preflight/laneB $OUT/preflight/laneC` |

---

## 7. Read the result (timeline steps 7–8)

Open `$OUT/merged/report.md`.

- **PASS / FAIL** — policy result on the full 308-job sample (real Pis only).
- **PARTIAL** — not all lanes present; not a readiness call.
- **RERUN NEEDED / INTERRUPTED** — rig problem; fix the link and resume. Do not treat as a policy fail.
- Wall time per lane is measured. The 1.6 factor is only the planning estimate.

Per-job logs: `$OUT/laneX/<stem>_jobs/<job>.log`.

### Optimization loop

If the merged verdict is **FAIL**:

1. Inspect failing jobs in `report.md` and the per-job logs (which stage / factor set / metric).
2. Change the policy (or pick the next shortlisted candidate).
3. **Re-shortlist on the Mac** (§2) before another Pi pass.
4. Re-run the **same** 308-job `rpi45` list on the three Pis (§5) — do not invent a new job list mid-loop.
5. Only after a clear PASS (or a deliberate decision) consider the full 2140-job ladder.

---

## 8. Quick checklist

```
[ ] 1  Job list known: rpi45 = 308 frozen jobs (not re-picked today)
[ ] 2  Mac shortlist DONE — only survivors go to the Pis (required; time is limited)
[ ] 3  Candidate chosen from shortlist: POLICY=…/final.pt + deploy.yaml
[ ] 4  Three brains up (1 thread, load_sim hw); xterra-live stopped
[ ] 5  Preflight OK on A, B, and C
[ ] 6  All three used lanes/rpi45/rpi45.yaml (not the lane_*.yaml views)
[ ] 7  laneC copied back; merge produced merged/report.md
[ ] 8  PASS/FAIL read; if FAIL → Mac shortlist again, then another Pi pass
[ ]    Full 2140-job ladder still unstarted unless you deliberately run it
```

---

## 9. Layout (this package)

```
MANUAL.md                 ← you are here
agent_A_B.md              ← Laptop 1 agent: shortlist + Pi A/B + merge
agent_C.md                ← Laptop 2 agent: Pi C only, send laneC back
README.md                 ← longer notes (emulator, packaging)
manifest.json             ← bench sha256 + pinned xTerra commit
run_local_ab.sh           ← A + B on the two-Pi laptop
lanes/rpi45/rpi45.yaml    ← THE bench (308 jobs)
lanes/rpi45/lane_*.yaml   ← reading copies only
lanes/full/lane_*.txt     ← 2140-job ladder (not started)
laneC/preflight.sh        ← other laptop
laneC/run_lane_c.sh
laneC/pi/START_BRAIN.sh   ← on Pi C as ~/xterra/rpi3
emu/                      ← Mac shortlisting — never a scored verdict
```

Regenerate lane files from xTerra after harness changes:

```bash
python ops_kit/hil/scripts/build_rpi45.py
python ops_kit/hil/scripts/build_rpi3_pkg.py --out /path/to/rpi3
```

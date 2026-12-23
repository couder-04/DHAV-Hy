# Agent brief — Laptop 2 (Pi C)

You are the agent on the **peer laptop**. You own lane **C** only (102 of 308 `rpi45` jobs). Physics runs here; Pi C is the brain. Lanes A and B are on Laptop 1 — never run them here.

Read `MANUAL.md` only if you need detail. Follow this file as the runbook.

---

## Identity

| | |
|---|---|
| Package | this `rpi3/` folder (beside `xTerra/`, or set `XT=`) |
| Board | Pi C only |
| Ports | sensors `:47010` · laptop targets `:47031` |
| Jobs file | `lanes/rpi45/rpi45.yaml` only (never `lane_C.yaml`) |
| Scripts | `laneC/preflight.sh` · `laneC/run_lane_c.sh` · Pi: `~/xterra/rpi3/START_BRAIN.sh` |
| Do not | Mac emu shortlisting (Laptop 1’s job) · full ladder · merge the bench · invent jobs |

---

## Hard rules

1. Use the **exact same** `POLICY=policies/<name>/final.pt` Laptop 1 gives you (shortlist survivor). Same relative path on this laptop and on Pi C; `deploy.yaml` beside it.
2. Your tree must match the package pin in `manifest.json` (`xterra_sha`). If the package says `xterra_dirty: true`, warn Laptop 1 — matching the sha may not prove identical harness.
3. Preflight **must** pass before `run_lane_c.sh`.
4. Resume = re-run the **exact same** command. Finished jobs are kept. Dead link → `INTERRUPTED` (exit 3); restart brain and resume.
5. When done, **send the whole `laneC/` directory** back to Laptop 1. You do not produce the final verdict.

Exit codes: `0` PASS / not scored for this lane alone · `1` FAIL · `3` RERUN / INTERRUPTED · `2` setup.  
Lane C alone is **one third of the bench**, not a policy verdict.

---

## Phase 0 — once on this laptop + Pi C

```bash
# xTerra at the pinned commit from manifest.json, rpi3 beside it
cd /path/to/rpi3
export XT="${XT:-$(cd ../xTerra && pwd)}"
cat manifest.json   # note xterra_sha

# first time: get tree + policy onto Pi C, install START_BRAIN
PI_HOST=<ssh-to-pi-c> bash "$XT/ops_kit/rpi4/push_to_pi.sh"
scp -r laneC/pi <user>@<pi-c-host>:~/xterra/rpi3
```

On Pi C, brain must listen on `:47010` and send targets to this laptop on `:47031`.

---

## Phase 1 — Wait for POLICY from Laptop 1

Do **not** invent a policy. Laptop 1 shortlists on the Mac and tells you:

```text
POLICY=policies/<name>/final.pt
```

Then:

```bash
export POLICY=policies/<name>/final.pt
export PI=<pi-c-ip>          # bash $XT/ops_kit/hil/hil_farm.sh find
export PI_HOST=<ssh-to-pi-c>
test -f "$XT/$POLICY" && test -f "$(dirname "$XT/$POLICY")/deploy.yaml"
```

Push that policy to the Pi if it is not already there:

```bash
PI_HOST=$PI_HOST bash "$XT/ops_kit/rpi4/push_to_pi.sh"
# ensure policies/<name>/final.pt + deploy.yaml are on the board under ~/xterra/
```

---

## Phase 2 — Start Pi C brain

On **Pi C** (ssh):

```bash
bash ~/xterra/rpi3/START_BRAIN.sh policies/<name>/final.pt
# expect: listening … sensors :47010, targets :47031
# status: bash ~/xterra/rpi3/START_BRAIN.sh status
# stop:   bash ~/xterra/rpi3/START_BRAIN.sh stop
```

Leave it running.

---

## Phase 3 — Sweep (once per board) + preflight

On **this laptop**:

```bash
cd /path/to/rpi3
POLICY=$POLICY PI_HOST=$PI_HOST bash laneC/preflight.sh sweep   # once per board / policy
POLICY=$POLICY PI=$PI             bash laneC/preflight.sh
```

Stop if preflight fails. Common fixes: brain not listening, wrong POLICY, no threads report, code sha mismatch vs `manifest.json`.

Tell Laptop 1 when preflight is green (they may compare stamps).

---

## Phase 4 — Run lane C

```bash
cd /path/to/rpi3
POLICY=$POLICY PI=$PI bash laneC/run_lane_c.sh
# ~45–75 min wall; 102 jobs; OUT=$XT/runs/rpi3/<experiment-id>/laneC
```

Do **not** pass `full` (that is the 4 h ladder shard — out of scope).

If `INTERRUPTED`:  
`bash ~/xterra/rpi3/START_BRAIN.sh policies/<name>/final.pt` on the Pi, then re-run the same `run_lane_c.sh` (resume).

---

## Phase 5 — Send results to Laptop 1

```bash
OUT="$XT/runs/rpi3/<experiment-id>"   # same experiment id Laptop 1 uses for this POLICY
tar czf laneC.tgz -C "$OUT" laneC
# also send: $OUT/preflight/laneC/preflight_ok.json (inside laneC tree or separately)
# deliver laneC.tgz to Laptop 1
```

Confirm Laptop 1 can see `$OUT/laneC/report.json` after unpack. They run the merge.

---

## Stop / resume cheat sheet

| Action | Command |
|---|---|
| Brain status | `bash ~/xterra/rpi3/START_BRAIN.sh status` |
| Restart brain | `bash ~/xterra/rpi3/START_BRAIN.sh policies/<name>/final.pt` |
| Resume lane | `POLICY=$POLICY PI=$PI bash laneC/run_lane_c.sh` |
| Fresh re-run | `EXTRA="--fresh" POLICY=$POLICY PI=$PI bash laneC/run_lane_c.sh` |

---

## Done when

- [ ] Same `POLICY` as Laptop 1
- [ ] Brain up on Pi C (`listening`)
- [ ] Preflight passed → `preflight_ok.json`
- [ ] `laneC/report.json` exists
- [ ] `laneC.tgz` delivered to Laptop 1
- [ ] You did **not** claim a full-bench PASS/FAIL (Laptop 1 merges)

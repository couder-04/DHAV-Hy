# Agent brief — Laptop 1 (Pi A + Pi B)

You are the agent on the **two-Pi laptop**. You own lanes **A** and **B** of the frozen `rpi45` bench (103 + 103 jobs), Mac shortlisting, and the final merge. Lane **C** is someone else's laptop — never start it here.

Read `MANUAL.md` only if you need detail. Follow this file as the runbook.

---

## Identity

| | |
|---|---|
| Package | this `rpi3/` folder (beside `xTerra/`, or set `XT=`) |
| Boards | Pi A + Pi B on Internet Sharing |
| Default ports | A `ip:47011:47010` · B `ip:47021:47010` |
| Jobs file | `lanes/rpi45/rpi45.yaml` only (never `lane_A.yaml` / `lane_B.yaml`) |
| Script | `run_local_ab.sh` |
| Do not | run the 2140-job ladder · run emu while A/B are timing · invent jobs |

---

## Hard rules

1. **Mac shortlist first.** Do not bring up timed Pi lanes until a shortlisted `POLICY` is chosen.
2. Emulator results are **SCREENING only** — never a readiness verdict.
3. Same relative `POLICY=policies/<name>/final.pt` on Mac and both Pis; `deploy.yaml` beside it.
4. Use **Terminal.app** (or `zsh $XT/ops_kit/hil/scripts/lrun.sh '…'`) for anything that talks to a Pi.
5. Resume = re-run the **exact same** command. Finished jobs are kept. Dead link → lane `INTERRUPTED` (exit 3); restart brain and resume.
6. Merge without `laneC/` is **PARTIAL** only — not a verdict.

Exit codes: `0` PASS · `1` FAIL · `3` RERUN / INTERRUPTED / PARTIAL · `2` setup.

---

## Phase 0 — once per machine

```bash
cd /path/to/rpi3
export XT="${XT:-$(cd ../xTerra && pwd)}"
cd "$XT"
bash ops_kit/hil/hil_farm.sh find
# export LANE_A / LANE_B if IPs moved from 192.168.2.12 / .13
# first time only per board:
#   bash ops_kit/rpi4/mac_setup_pi.sh <ip> <user> xterra-pi-a
#   PI_HOST=xterra-pi-a bash ops_kit/rpi4/push_to_pi.sh
#   ssh -t xterra-pi-a 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh'
```

Confirm: `rpi3` next to `xTerra`, `.mujoco-venv` works, Local Network allowed for Python.

---

## Phase 1 — Mac shortlisting (REQUIRED)

Do this **before** any timed A/B run. Do **not** shortlist while A/B physics are running.

```bash
cd /path/to/rpi3
# for EACH candidate:
POLICY=policies/<name>/final.pt bash emu/preflight_emu.sh brain
POLICY=policies/<name>/final.pt bash emu/run_emu_rig.sh
```

Keep only survivors. Report which policies you dropped and why (emu report under `$OUT/emu/`).

Then lock the candidate:

```bash
export POLICY=policies/<name>/final.pt
test -f "$XT/$POLICY" && test -f "$(dirname "$XT/$POLICY")/deploy.yaml"
```

Tell Laptop 2 the exact `POLICY` string and the experiment id once known (same string they must use).

---

## Phase 2 — Bring up A and B + preflight

```bash
cd /path/to/rpi3
POLICY=$POLICY bash run_local_ab.sh bringup      # push + threads sweep
POLICY=$POLICY bash run_local_ab.sh brains       # onboard.py on both Pis
POLICY=$POLICY bash run_local_ab.sh preflight    # must pass A and B
```

Stop if preflight fails. Fix (brain down, wrong policy, threads, stale threads.json, code sha) and retry preflight.

Coordinate with Laptop 2: they must pass `laneC/preflight.sh` on the **same** `POLICY` before / while you start the timed run.

---

## Phase 3 — Run lanes A and B

```bash
cd /path/to/rpi3
POLICY=$POLICY bash run_local_ab.sh
```

That runs preflight again, then A and B in parallel (~45–75 min wall). Without `laneC/` yet it will write a **PARTIAL** merge and exit 3 — expected.

Monitor:

```bash
# OUT defaults to $XT/runs/rpi3/<experiment-id>/
tail -f "$XT/runs/rpi3/"*/laneA.stdout.log   # pick the experiment dir for this POLICY
tail -f "$XT/runs/rpi3/"*/laneB.stdout.log
```

If a lane stops `INTERRUPTED`: restart that Pi's brain (`brains` or ssh + onboard), re-run `POLICY=$POLICY bash run_local_ab.sh` (resume).

Do **not** start the full ladder.

---

## Phase 4 — Receive lane C and merge

When Laptop 2 sends `laneC.tgz` (or a `laneC/` directory):

```bash
# unpack into the SAME experiment OUT as A and B:
#   tar xzf laneC.tgz -C "$OUT"
# so that $OUT/laneC/report.json exists beside $OUT/laneA and $OUT/laneB

cd /path/to/rpi3
POLICY=$POLICY bash run_local_ab.sh merge
# → $OUT/merged/report.md
```

Optional cross-check:

```bash
"$XT/.mujoco-venv/bin/python" "$XT/ops_kit/hil/hil.py" preflight \
  --compare "$OUT/preflight/laneA" "$OUT/preflight/laneB" "$OUT/preflight/laneC"
```

---

## Phase 5 — Report and loop

1. Open `$OUT/merged/report.md`.
2. State: PASS / FAIL / PARTIAL / RERUN NEEDED / INTERRUPTED.
3. If FAIL: name failing jobs; **Mac-shortlist again** (Phase 1); only then another Pi pass.
4. If PARTIAL: get lane C, merge again — do not call it a policy verdict.
5. If INTERRUPTED / RERUN: fix rig, resume — do not blame the policy.

---

## Stop / resume cheat sheet

| Action | Command |
|---|---|
| Stop A/B brains | `bash $XT/ops_kit/hil/hil_farm.sh stop` |
| Resume A/B | `POLICY=$POLICY bash run_local_ab.sh` |
| Fresh re-run (wipe resume) | `EXTRA="--fresh" POLICY=$POLICY bash run_local_ab.sh` |
| Find Pis | `bash $XT/ops_kit/hil/hil_farm.sh find` |

---

## Done when

- [ ] Shortlist completed; one `POLICY` locked
- [ ] Preflight A+B passed
- [ ] Lanes A+B finished (or resumed to completion)
- [ ] `laneC/` present under the same `$OUT`
- [ ] `merged/report.md` written
- [ ] Verdict reported; if FAIL, next shortlist planned

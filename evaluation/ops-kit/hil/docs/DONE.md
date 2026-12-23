# HIL framework — done (5 Dec 2026)

Goal that drove this work: the HIL system tests any policy in every mode; the plant and the scoring
rules match the measured robot; unrealistic / purely mathematical cases are not scored; findings from
the pipeline audit are fixed in the same session.

Full detail of every finding: [HIL_FULL_PIPELINE_AUDIT.md](HIL_FULL_PIPELINE_AUDIT.md).  
Plan + status: [../../docs/superpowers/plans/2026-12-05-hil-plant-all-modes.md](../../docs/superpowers/plans/2026-12-05-hil-plant-all-modes.md).  
Commands: [../HIL_CMDS.md](../HIL_CMDS.md).  
Operator path: [HIL_USER_HANDBOOK.md](HIL_USER_HANDBOOK.md).  
Sim-to-real assumptions and the 93 factors: [HIL_SIM2REAL_ASSUMPTIONS.md](HIL_SIM2REAL_ASSUMPTIONS.md).

---

## Verdict on "is HIL perfect?"

**No — not perfect.** It is **ready to test policies across all modes** with one measured plant, realism
gates, and an N-lane farm (two boards by default). Everything still open is listed in **Not done** below.

---

## Not done

### Gaps (still wrong or unchecked)

| # | Item | Why it matters | What to do |
|---|---|---|---|
| G1 | macOS Local Network for `python@3.12` | Without it, Mac→Pi UDP fails; the run is a **rig fault**, not a policy result | Allow that Python in System Settings, or run the farm through `scripts/lrun.sh` (a launchd job is not blocked) |
| G2 | In-process slope / IMU | Closed. Those benches use geometric ramps and never tilt gravity, so the body quaternion is the IMU (`sim2real_bench/test_s2r_slope_imu.py`). `--profile off` there stays an ideal parity mode, not a readiness result | — |
| G3 | Farm ssh path not run on real boards this pass | `hil_farm.sh` bringup/brains/run over ssh (and the `[o]nboard.py` pkill change) were only reasoned about / local-lane tested | `bash hil_farm.sh find`, then `bringup`, `brains`, and a small suite on A and B |
| G4 | Full ladder not run on hardware | Only Mac-brain closed-loop + 3-lane local rehearsal; no 2140-job (or day-plan 2141) result on Pi | After G1 + threads sweep: one board or `hil_farm.sh run … ladder 0 stage` |

### Assumptions (MODEL — used until measured on the robot)

| # | Item | Current value / behaviour | What "done" would mean |
|---|---|---|---|
| A1 | CAN write delay | `--bus-delay-ms` default **2 ms** | Measure write latency on the robot bus |
| A2 | Motor-controller cycle / frame wait | 5 ms motor frame; wait for next frame in MODEL | Measure controller cycle on hardware |
| A3 | Actuation lag | `--act-lag-ms` / profiles | Calibrate lag on the robot |
| A4 | Sensor age | profile `obs_delay_ms` | Calibrate IMU/joint age on the robot |
| A5 | Leg braking side | default `mirror` (braking = flip of drive curve); `plateau` / `brk60` opt-in | Measure braking torque vs speed |
| A6 | Soft ground (`terra`) | sinkage/drag parameters chosen in sim | Measure sand/mud parameters on the robot or drop terra from readiness claims |

### Housekeeping / process (not finished)

| # | Item | Status |
|---|---|---|
| H1 | Commit `ops_kit` HIL changes | Pushed: `1b0aba6`, plus the 6 Dec follow-up on `main` (catalog twins, two-board farm, docs) |
| H2 | Push / PR | Pushed to `origin/main`. No PR |
| H3 | `sim2real-bench` / `light-matter` / `sim2real_bench` | Pushed. envsuite `0b50094`. light-matter `6502a2f` on `main` and `p50-plant-imu`. `sim2real_bench` measured plant + geometric-slope IMU |
| H4 | Bump `sim2real-bench/uv.lock` for 1.2.3 | Done: lockfile version is 1.2.3, matching `pyproject.toml` |
| H5 | Older docs under dated banners | Part A, Part B and the pipeline doc body carry the 6 Dec counts (48 removed, ladder 214) |
| H6 | `HIL_MASTER.md` | Live counts and the farm default match the code (48 removed, two boards on 192.168.2.12 / .13). The long narrative was not rewritten; `DONE.md`, the audit and `HIL_CMDS.md` stay the short path |

### Not a readiness result (do not treat as "policy done")

| # | Item | Why |
|---|---|---|
| R1 | Mac-brain farm rehearsal pass rate | Three brains + three worlds on one Mac starve the brain; REAL compute reaches the robot → understates the policy |
| R2 | Stress suites (`stress`, `ob-stress`) | Outside `physical_limits.py`; `--allow-stress` only; diagnostic, never readiness |
| R3 | Ideal profiles (`off` / `neutral`) | No delay/noise/error; never a readiness verdict |
| R4 | Stairs / drop cases (31) | Run and reported; **unscored** |
| R5 | Current policy Pi compute (~33.4 ms p50 vs 20 ms tick) | Policy / board result, not a HIL-framework defect |
| R6 | Torque-dwell now failing some former passes | Expected after finding 14; compare with row `pass_std2`. Official world still does **not** apply the rule to the package verdict |

### Left on purpose (organisers / out of scope — not bugs to "finish" in HIL)

| # | Item | Note |
|---|---|---|
| L1 | Commands 5 / 7 / 11 m/s vs 2.92 m/s rolling ceiling | Organisers' commands; wheel brakes above no-load; speed must come from legs |
| L2 | `env/ev_*` survival-only scoring | No tracking check; stick-sweep design |
| L3 | Organiser 250 N push on holds | Organisers' event schedule |
| L4 | `deploy.yaml` still lists 45 rad/s wheel | Policy file / checksum; plant overrides; do not edit |
| L5 | Training ranges / shipping a better policy | Out of the test-rig audit |

### Checklist to close the gaps that can be closed

```text
[ ] Grant Local Network to python@3.12, or run the farm through scripts/lrun.sh (G1)
[ ] hil.py runtime pi <policy> --threads-sweep 1 on each board
[ ] Real Mac→Pi smoke: hil.py bench --suite stage1_smoke --gate off (or farm gate)
[ ] Farm on the two boards: find → bringup → brains → run stage1_smoke → then ladder if green (G3, G4)
[x] Slope/IMU on sim2real_bench + s2r_rollout (G2)
[x] Commit and push the HIL follow-up (H1, H4)
[ ] Optional: calibrate MODEL delays / brake / terra on the robot (A1–A6)
```

---

## Plant (same motors in every scoring mode)

| Mode | What was done |
|---|---|
| Drive (`s2r_hil` / `envelope`) | Wheel no-load **34 rad/s absolute** (33–35); P50 legs; voltage/strength scale torque only |
| envsuite | `MeasuredPlant` suite **v1.2.3**; same P50 + 14 N·m / 34 rad/s wheel |
| Official | Always package `HardwareActuator`; package summary + grading; sim clock only |
| Bundle `s2r_bench` | Default wheel 34; `test_plant.py` |
| Reports | Plant line: `P50` or `legacy`, wheel no-load in rad/s |
| Untouched | `policy/deploy.yaml`, `SHA256SUMS`; no policy retrain |

Rolling ceiling: 34 × 0.086 = **2.92 m/s**. Organiser commands 5/7/11 m/s stay; above no-load the wheel law brakes.

---

## Realism: no mathematical / unrealistic scoring

| Action | Count / rule |
|---|---|
| Removed (ideal worlds, duplicates) | **48** — `hil.py list --removed` (26 of them are `env/` copies of `std/`) |
| Stress only (`--allow-stress`) | **64** — suites `stress` / `ob-stress`; never a readiness verdict |
| Unscored (stairs / drops) | **31** — run and reported, not in pass rate |
| Limits table | `physical_limits.py` — `hil.py list --limits` |
| Job refuse | Case / profile / factors outside limits refused (MODEL delay = sum applied) |
| Slope grip | Floor ≥ 1.3 × tan(slope) on non-stress sloped runs |
| Standstill | Creep ≤ 0.25 m (not “speed below 0”) |

**Suites now:** `everything` 222, `ladder` 214 = stages 7 / 14 / 39 / 50 / 14 / 16 / 74, day plan **2141** jobs (`--batch stage` → 2140 + optional official).

---

## Scoring and verdicts (fixed on the spot)

| Item | Done |
|---|---|
| Torque dwell | Live every control step; `|τ| / max(\|lo\|,\|hi\|)`; applied in drive + envsuite; measured / not applied in official |
| Self-collision | Labelled only when it is a self-collision |
| Mass / CoT | Mass the robot had (~22 kg bare), not switched-off payload box |
| envsuite pass | Suite’s own pass rule (was always FAIL) |
| Harness ERROR | Void → **RERUN NEEDED**, never FAIL |
| Exit codes | 0 PASS / NOT SCORED, 1 FAIL, 3 RERUN NEEDED, 2 usage |
| Smoke gate | Runs `stage1_smoke`; exit = verdict |
| Official | Runs from `hil.py bench`; parity script 7 scenarios OK |
| Slopes | Tilted gravity, body on floor, IMU carries slope, fall from gravity |

---

## Factors and farm

| Item | Done |
|---|---|
| `--batch` / `--set` | Put real factor sets in jobs; `--batch stage` = 10 sets per stage |
| Job plan | Reaches physics in all three worlds; unsupported factors → `not_applied` |
| g6 delay | Becomes MODEL fixed delay |
| `hil_farm.sh` | Lanes A/B/C, one port pair each; local 127.0.0.1 rehearsal; merge one verdict |
| Merge | Missing lane refused; `--partial` → RERUN NEEDED |
| Brains | Wait until listening (≤60 s); `run` exits 2 if a lane has no brain |
| ssh `pkill` | Pattern `[o]nboard.py` (does not kill the ssh shell) |

---

## Docs written / updated

- `hil/docs/HIL_FULL_PIPELINE_AUDIT.md` (new) — 26 findings, link-by-link, latency, re-check
- Bundle `HIL_PIPELINE_AUDIT.md` — plant table + pointer
- `HIL_CMDS.md`, `README.md`, `docs/HIL_SETUP.md`, Part A / Part B / pipeline banners, `ORGANIZER_PARITY.md`
- Plan Tasks 7–13 + “implement findings right after the audit”

---

## Verification run (5 Dec)

| Check | Result |
|---|---|
| `ops_kit/hil/tests` | **309** passed |
| `sim2real-bench/tests` | **291** passed, 2 skipped |
| `s2r_bench/test_plant.py` | **6** passed |
| Ladder `--dry-run --batch stage` | **2140** jobs, ~736.8 min wall one board |
| Closed loop (brain on Mac) | drive, envsuite, official end-to-end |
| Farm rehearsal (3 local brains) | shard 3/2/2, merge + exit codes; dead-brain refuse works |

Latency examples (Mac brain = rehearsal; REAL ≠ Pi’s ~33.4 ms p50):

```
drive stage1_smoke: applied mean 5.3 ms = REAL 0.8 + MODEL 4.5 + RIG 0.0; RIG reached robot: no
farm 7 runs:        applied mean 9.7 ms = REAL 5.2 + MODEL 4.5 + RIG 0.0; RIG reached robot: no
```

---

## How to use it

```bash
# list suites / removed / limits
cd ops_kit/hil && ../../.mujoco-venv/bin/python hil.py list
../../.mujoco-venv/bin/python hil.py list --removed
../../.mujoco-venv/bin/python hil.py list --limits

# one board on the static cable (after Local Network, or via scripts/lrun.sh, and a threads sweep)
../../.mujoco-venv/bin/python hil.py bench --policy <pt> --suite ladder --batch stage --seeds 0 --pi 10.42.0.2

# two Pi 4s on Internet Sharing. Addresses move: print them first.
bash hil_farm.sh find
bash hil_farm.sh bringup <policy-rel>
bash hil_farm.sh brains  <policy-rel>
bash hil_farm.sh run     <policy-rel> ladder 0 stage
bash hil_farm.sh stop
```

Stress diagnostics only: add `--allow-stress`. Never treat stress or a Mac-only farm rehearsal as readiness.

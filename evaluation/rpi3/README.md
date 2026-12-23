# rpi3 — one HIL bench across three Raspberry Pis

**Operator path (short):** [MANUAL.md](MANUAL.md) — selection, setup, A/B/C commands, merge, checklist.  
**Agent runbooks:** [agent_A_B.md](agent_A_B.md) (Laptop 1, two Pis) · [agent_C.md](agent_C.md) (Laptop 2, Pi C).

Three boards, three laptops' worth of physics, **one verdict**. This package is the part that has to be the
same on all three machines: the job list, the lane split, and the scripts that refuse to run a lane that is
not the same bench as the other two.

It holds **no policy weights and no harness code**. The harness is the xTerra tree
(`ops_kit/hil/`); the policy is passed in as `POLICY=`.

| | lane A | lane B | lane C |
|---|---|---|---|
| machine | this laptop | this laptop | the other laptop |
| board | Pi A | Pi B | Pi C |
| 45-minute bench | 103 jobs | 103 jobs | 102 jobs |
| full ladder | shard 0/3, 714 jobs | shard 1/3, 713 jobs | shard 2/3, 713 jobs |

Physics stays on the laptops. A Pi only runs `onboard.py` — it is the brain, and one Pi 4 is about 33 ms of
policy compute per 20 ms sim tick, which is why the sim clock waits for it and why three boards are three
times less waiting.

## The two benches

**`rpi45`, the 45-minute bench — a targeted sample, not exhaustive stress testing.** Every one of the 214
ladder cases runs **once**, under the first factor set of its own stage batch (stage 1 set 1 `nominal_clean`,
stage 2 set 11 `hw_delay_base`, stage 3 set 21 `eval_plain`, stages 4–5 set 31 `harsh_delay`, stages 6–7 set
41 `edge_delay_max`). Then stage 6, stage 7 and the four terra grounds run once more at set 50
`batch5_edge_all`, the edge of what the robot can meet. 308 jobs, 4975 simulated seconds, split longest-first
so each lane holds about 1658 s.

It samples the ladder's coverage one set deep. It does not replace the ladder: a case that passes its
baseline set can still fail the other nine.

**The full ladder — the exhaustive bench.** All 214 cases against the ten factor sets of their own stage
batch: 2140 jobs, about 12.3 h on one board and **4.1 h** on three. `lanes/full/lane_{A,B,C}.txt` is exactly
what each lane would run. **It is not started in this run.**

### 45 minutes is an estimate

The number comes from 1.6 × simulated seconds — one measurement, on one Mac
(`ops_kit/hil/runtime.py`). `hil.py`'s own dry run uses 1.15 and prints about 32 minutes for the same jobs.
A loaded laptop, a slower track or a busier board lands either side of 45. Every lane report records the wall
time it actually took, next to the estimate. **Going over 45 minutes is written down; it is not a failure of
the policy.**

## Running it

Everything below needs `POLICY=` (a path under the xTerra tree, or absolute) and, if this package is not
beside the xTerra checkout, `XT=/path/to/xTerra`.

**On the laptop with two boards:**

```bash
POLICY=policies/<name>/final.pt bash run_local_ab.sh bringup     # push the policy, sweep each board
POLICY=policies/<name>/final.pt bash run_local_ab.sh brains      # start a brain on each Pi
POLICY=policies/<name>/final.pt bash run_local_ab.sh preflight   # boards, policy, threads, code sha
POLICY=policies/<name>/final.pt bash run_local_ab.sh             # preflight, then lanes A and B (~45 min)
```

`bringup` is what produces each board's `*_threads_lane<L>.json` runtime report; preflight refuses a lane
that has none, because nothing has then measured whether that board keeps up with the 20 ms policy period.

**On the third Pi** (after `ops_kit/rpi4/push_to_pi.sh` has put `~/xterra` on it, and `laneC/pi` has been
copied there as `~/xterra/rpi3`):

```bash
bash ~/xterra/rpi3/START_BRAIN.sh policies/<name>/final.pt       # 1 thread, load_sim hw, :47010 / :47031
```

**On the third laptop:**

```bash
POLICY=policies/<name>/final.pt PI_HOST=<ssh host> bash laneC/preflight.sh sweep   # once per board
POLICY=policies/<name>/final.pt PI=<board ip> bash laneC/preflight.sh
POLICY=policies/<name>/final.pt PI=<board ip> bash laneC/run_lane_c.sh
tar czf laneC.tgz -C <out dir> laneC                             # send this back
```

**Then, back on the first laptop**, drop that directory in beside lanes A and B and merge:

```bash
POLICY=policies/<name>/final.pt bash run_local_ab.sh merge
```

Merging A and B without C is possible (`--partial`) and is labelled **PARTIAL** in the report. It is a
diagnostic, never the bench's verdict: a third of the jobs did not run.

## Screening on a laptop, when there are more policies than boards

Three boards is three lanes at a time. When there are more policies than board hours, `emu/` runs the same
three lanes against **emulated brains**: a laptop process that answers the handshake like a Pi and, for every
tick, reports a compute time drawn from a card recorded on a real board.

```bash
POLICY=policies/<name>/final.pt bash emu/preflight_emu.sh brain   # start a replaying brain, check the card
POLICY=policies/<name>/final.pt bash emu/run_emu_rig.sh           # lanes A, B, C against it, then merge
```

**An emulator run is screening, never a verdict.** Every report from it says `SCREENING`, carries
`readiness: false`, and names the card it replayed. It is a filter: it tells you which policies are worth 45
minutes of a board's time. Those still go through `run_local_ab.sh` and `laneC/` before anything is called
ready.

What a card does and does not reproduce:

- **Does:** the board's distribution of compute times, per tick, by inverse-CDF from a quantile grid dense in
  the tail. The delay applied to the simulated robot is the board's, not the laptop's — a laptop running the
  policy back-to-back measures its own median about three times low.
- **Does not:** the way a real board's slow ticks *cluster*, from cache eviction, thermal throttling and the
  scheduler. Independent draws scatter them. For a policy sitting close to the 20 ms period this flatters it.
  Each run's `too_slow` count and the paired A/B against a board are what keep that visible.

The harness refuses to blur the two kinds of run: `s2r_hil.py` will not talk to an emulated brain without
`--allow-emu`, `official_hil.py` will not at all, `hil.py merge` refuses a board lane beside a replayed one
or two lanes replaying different cards, and a finished job recorded under one card is not reused under
another.

`emu/cards/README.md` says how to record a card. Cards hold timings, never weights.

### Checking the emulator against a board

Screening is only worth anything if it agrees with a board. `hil.py ab` measures that instead of assuming it —
the same policy, cases and seeds on both, then the three things that decide it:

```bash
# with a board on :47010 and a replaying brain on :47050
python $XT/ops_kit/hil/hil.py ab run --policy $POL --pi <board ip> \
    --suite quick --seeds 0,1,2,3,4 --out runs/ab/<name>
python $XT/ops_kit/hil/hil.py ab modes runs/ab/<name>/emu runs/ab/<name>/emu_sleep
```

- **pass/fail agreement** — the only thing screening is used for. A job that passed on the emulator and failed
  on the board is the costly direction, and it is named.
- **the applied delay** — both sides take it from the same card, so a gap here means the replay is not
  faithful and nothing above it counts. This is checked on any sample size.
- **the metric gap** — never zero, because a different compute time is a different action at a different
  moment in a closed loop. Read for whether it changed the verdict, not for how small it is.

Exit 0 the emulator may screen, 1 it may not, 3 too few pairs to say (it needs 20).

## What makes the three lanes one bench

All three pass the **same** `lanes/rpi45/rpi45.yaml` and differ only in `--lane`. From that file's sha256 and
the policy's sha256 each machine derives the same **experiment id** — no clock, no coordination — and
`hil.py merge` refuses lanes that disagree on it, on the jobs file, on the policy, on the bench name or on the
xTerra commit. It also refuses a manifest job that no lane reported, and a job two lanes both ran.

For this package:

| | |
|---|---|
| bench file | `lanes/rpi45/rpi45.yaml` |
| bench sha256 | `541b90cbfe3157e91e87a8c0e721fee298806dab644b3272f688e38dc31ee8f7` |
| xTerra commit | `40d72415449bf34c8bf2e219535c8b361802f66b` |

`manifest.json` holds the authoritative copy of both. `laneC/_env.sh` checks them and stops the lane before
anything runs if either differs, because a lane that runs on another commit cannot be merged afterwards.

**The commit above is the `code_playground` tree that holds xTerra, and it was dirty when this package was
built** (`"xterra_dirty": true`): the harness changes these lanes depend on are not in it yet. Matching that
sha therefore does not yet prove two machines run the same code. Commit the harness, re-run
`build_rpi3_pkg.py`, and push this package again before the third laptop's run is counted as part of the
bench. Lanes A and B on one laptop are unaffected — they run the same working tree.

`lanes/rpi45/lane_{A,B,C}.yaml` are **reading copies** of what each board runs. They are deliberately not
runnable as a bench: their name and hash differ, so a lane run from one of them would be refused at the merge
rather than quietly counted.

## Preflight, and what it refuses

`preflight` asks the board directly (the v4 handshake carries the policy sha, the thread count and
`load_sim`) and writes `preflight_ok.json`. The run scripts will not start without it. It refuses:

- no answer from the Pi — the lane would score every job ERROR against a board that is not there;
- a different policy on the board — the lanes would be three policies merged into one pass rate;
- more than one torch thread — the `+cu*` wheel SIGILLs at two threads on a Pi 4, and the robot's board is one;
- no fresh `*_threads.json` for this policy, or a runtime verdict of `over` — the same P0-06 check the bench
  gate does, kept here so a timed bench can run with `--gate off` and still not be scored on an unsafe board;
- an xTerra commit that is not the one this package was built for.

`hil.py preflight --compare <dirs>` then checks the lanes against **each other** on policy, threads,
`load_sim`, machine and code sha. Lane C's stamp is produced on the other laptop and sent over; this laptop
never claims lane C is up.

## When something goes wrong

**The board dies mid-lane.** The job is retried three times; if the link is still dead the lane **stops**,
writes an `INTERRUPTED` report and exits 3. It does not spend the remaining jobs on a board that is not there.

**Restarting a lane.** Run the exact same command. Every job that already produced a scored result under this
policy is kept (`… (already done, kept)`) and only the rest run. A rig fault is not a result, so the job the
lane died on runs again. `--fresh` ignores all of that and runs everything.

**Two lanes, one directory.** Refused. A lane directory is stamped with its experiment, lane, jobs file and
policy; anything else trying to write there exits 2 before the first episode.

**Exit codes.** 0 PASS or NOT SCORED, 1 FAIL, 3 RERUN NEEDED or INTERRUPTED, 2 a setup error (nothing ran).

**Per-job logs.** `<out>/<lane>/<stem>_jobs/<job>.log` has the full stdout and stderr of every attempt, not
just the tail kept on an error row.

## Layout

```
manifest.json              bench sha256, xTerra commit, job counts per lane
run_local_ab.sh            lanes A and B of rpi45, on the laptop with two boards
lanes/rpi45/rpi45.yaml     THE bench: 308 jobs, the lane column selects who runs what
lanes/rpi45/lane_*.yaml    reading copies, one per lane (not runnable on purpose)
lanes/full/lane_*.txt      the 2140-job ladder as shards 0/3, 1/3, 2/3 — not started in this run
laneC/preflight.sh         on the third laptop: prove the lane before spending 45 minutes
laneC/run_lane_c.sh        on the third laptop: lane C of rpi45 (or `full` for the ladder shard)
laneC/pi/START_BRAIN.sh    on the third Pi, as ~/xterra/rpi3: onboard.py, 1 thread, :47010 / :47031
emu/preflight_emu.sh       screening: check a card, start a replaying brain, stamp it rig: emu
emu/run_emu_rig.sh         screening: lanes A, B and C against replayed brains, then merge
emu/cards/                 the boards' timing cards (no weights), and how to record them
```

Regenerate the generated files from the xTerra tree with:

```bash
python ops_kit/hil/scripts/build_rpi45.py              # the bench itself
python ops_kit/hil/scripts/build_rpi3_pkg.py --out <this directory>
```

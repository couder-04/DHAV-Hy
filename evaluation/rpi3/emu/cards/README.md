# Timing cards

A card is a board's timing, recorded on that board, so a laptop can replay it. Two kinds:

| file | what it holds | recorded from |
|---|---|---|
| `compute_<policy>_<lane>.json` | the quantile grid of this policy's `compute_ms` on that board | a real run's tick CSV |
| `io_<lane>.json` | that board's `pi_wake_ms`, `pi_prep_ms` and its temperature / frequency / undervolt trajectory | one short HIL run |

A compute card belongs to one (policy, deploy) pair and is found by the policy's sha256, not by its name. A
card for another policy is not a slower measurement of this one.

## Recording them

Both commands run **on the board**, from a real run — not from a benchmark loop:

```bash
# one short HIL run (the laptop drives it as usual), then on the Pi:
python ops_kit/hil/hil.py card compute policies/<name>/final.pt --from-ticks <run>_ticks.csv \
    --out rpi3/emu/cards/compute_<name>_lane<L>.json
python ops_kit/hil/hil.py card io <run>_ticks.csv --out rpi3/emu/cards/io_lane<L>.json
```

A run's `compute_ms` column is the only faithful source. `card compute` refuses a card benchmarked
back-to-back (`compute_source: tight-loop`), because calling the policy in a tight loop keeps its weights in
cache: on this Mac that measured the median about three times low, in the policy's favour. It also refuses a
card measured without the board's other daemons running (`load_sim` other than `hw`), because the robot's
board has them.

## They go stale

A card describes a board as it was: its temperature, its clock, what else was running. `--emu-max-card-age-h`
defaults to 24 h and the brain refuses an older one. Re-record after anything that changes the board — a new
heatsink, a different SD card, another policy, a torch upgrade.

Changing a card invalidates resume: a lane that scored rows from one card will re-run them rather than mix
them with another card's.

## A laptop's card is refused

`onboard.py` refuses a card whose board is not an ARM Linux board, and so does `preflight_emu.sh`. Replaying a
laptop's own timing would be the one substitution all of this exists to prevent: the same policy measured
0.57 ms at the median on an M4 Mac against about 5 ms on a Pi 4, so a laptop card hands the policy nine
tenths of its compute budget back.

`ANY_BOARD=1` (`--emu-any-board`) overrides it. That is for checking the replay against the machine that
recorded the card — the emulator's own test — not for screening a policy.

## No weights here

Cards hold timings and board identity, never policy weights. The policy is passed in as `POLICY=` and lives
in the xTerra tree.

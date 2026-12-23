# Fast candidate (`policy_fast/`)

One end-to-end recurrent network (conv encoder, GRU, MLP; 600 inputs, 16 outputs), the same architecture as v5.
The GRU state is declared in `deploy.yaml`. `final.pt` sha256 `23796fc14019a271adfb8919e1bd711c8a98a887e92f0e714842ba00954ad17b`.

## How it was made

DAgger from v5 with two teachers, both used only in simulation: the earlier hybrid labels everything except the bump
courses, which the earlier wrapped single-network policy labels (it sees the command clipped to its own range).
Additions over v5's training: the driver-steered farm courses (with and without 10 kg, human-like drivers), the
suite's full command and speed sweeps, turning at speed, braking while steering, random course friction including
the full (sliding, torsional, rolling) triple (the student had learned that nominal ground meant bumps and slowed
down), and a torque penalty shaped like the rule (only runs above 0.8 of available torque longer than 4 ticks are
penalised, so short sprint bursts stay allowed). Eleven DAgger rounds in total; this is round 10 of the last line.

## Results

| Test | v5 | This network |
|---|---|---|
| Official script, falls flat / terrain | 0 / 4 | 0 / 6 (all on stairs) |
| Official script, top speed flat / uneven | 5.87 / 5.22 m/s | 5.91 / 5.13 m/s |
| `farm_speed@1`, 5 driver-steered courses x 3 seeds | no score (falls) | 27.12 s, all 15 finish |
| Driver-steered courses, flat 100 m | about 15 s, often falls | 16.4-16.6 s (6 m/s), 6 of 6 |
| Steering, yaw gain on driven courses | about 0.2 | 0.6-1.0 |
| Suite v1.2.2 gate | FAIL, 22 reasons | FAIL, 8 reasons |

## Weaknesses

- Torque rule not met everywhere: the longest run above 80 % is 0.28 s on the flat course (limit 0.1 s), and the
  suite flags uneven ground at 3.0 to 3.75 m/s.
- Speed tracking below 0.5 m/s is off by 15 to 50 %, so the suite's maximum reliable speed is 0.
- Stairs: 6 falls in the official terrain pass (driving into them at speed, reversing and sidestepping on them).
- No teacher turns at 2 m/s, so neither does this network; very sharp turns at sprint speed are not learned.

# D11 plots — reports & papers

Figures for `D11_reports_papers_writeup.md`. Source: `figures_src/d11_d15.py`.

## 1. Eighteen reports, one of which you should submit

![Report catalogue](figures/d11_catalogue.png)

Every report, by length and date, coloured by status. The current draft is `overleaf_paper/` — source
only, not built, two figures missing — which is why it shows 0 pages. Reports 11, 15, 17 and 18 carry
no page count and are omitted.

The date axis is the thing to read: everything written before 3 Dec quotes a superseded wheel-speed
ceiling.

## 2. Headline speeds against the wheel

![Speed claims](figures/d11_speed_claims.png)

The headline speed from each report, against the wheel speed it would require and the real 33–35
rad/s maximum.

All of these are simulation figures; no report in D11 contains a real-robot measurement. The 9.13 and
9.18 m/s runs both fell and self-collided, each of which is an automatic fail. Quote none of them
without the correction.

## 3. What each latency number is measuring

![Latency claims](figures/d11_latency_claims.png)

Every latency figure quoted in a report, classified by what it actually measures. Green is a clean
REAL compute measurement with MODEL 0 and RIG 0; red is not a Pi measurement at all.

One case needs a rerun: the MK_42 live HIL run is the only one where **RIG time reached the simulated
robot** (73.1 ms applied against 83 ms wall, so roughly 10 ms of rig). That run must be rerun before
it is scored — though its compute verdict stands, and the rig time must not be counted against the
policy.

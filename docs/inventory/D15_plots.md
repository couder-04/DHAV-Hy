# D15 plots — research notes & reward audit

Figures for `D15_research_notes_writeup.md`. Source: `figures_src/d11_d15.py`.

## 1. The terrain survey's sources

![Survey sources](figures/d15_survey_sources.png)

Where the citations in the terrain survey come from. It leans heavily on a single repository.

Source: `reports/Wheel Legged Terrain Survey.md` and the three `research_notes/` files it merges
(14 Nov, untracked). The survey admits its own gaps: no DHAV-1W limits, so no thresholds; no
comparison with the xTerra environments; and no code was run.

## 2. The reward audit

![Reward shares](figures/d15_reward_shares.png)

Left: the share of total reward each term carries — speed is 2.5 % of it. Right: where the policies
actually stop, against the ceiling the reward itself implies. The thing being rewarded is not the
thing being measured.

Measured setup: envsuite v1.2.2, flat, CPU; commands 3–7.5 m/s across three policies and seeds 0–2,
giving 70 runs with 0 falls, plus 8 turn runs and 156 analytic configs. One correction to carry: the
D11 report calls the 51 % figure a share of gradient magnitude, but it is a share of *reward*
magnitude — gradient cosine was never measured.

## 3. What the audit found

![Audit findings](figures/d15_audit_findings.png)

The audit's findings C1–C7 and their status.

`REWARD_TERMS.md` (758-line final revision) exists in the workspace only inside
`max_speed_and_reward_pack.zip`; Appendix B of the knowledge file is a sanitised copy. The audit's
own A/B tests never ran, and gradient cosine, per-term advantage and turns above 3 m/s were never
measured.

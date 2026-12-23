Implemented all six S2 analysis scripts. The [README](${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/s2_reference_2026-11-26/README.md) lists the exact full-run commands, inputs, outputs, and scoring conventions. All six passed the `s2_collect_5399_full` smoke test, and Black, Ruff, and Pyright checks passed. [Smoke-test CSVs and summaries](${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/s2_reference_2026-11-26/out/smoke)

The count-only audit across all 16 folders matched screen job 812102 exactly.

| Split | Episodes | Rows |
| --- | ---: | ---: |
| `train` | 16,738 after 81 blow-up drops | 7,721,389 |
| `val_fit` | 2,103 | 965,454 |
| `val_score` | 2,102 | 969,563 |
| `val_heldout` | 3,755 | 1,752,465 |

The smoke audit found zero tick-period mismatches and flagged 561 episodes with a mass offset above 5 kg. The cited **502.9138 kg** episode had a **0 kg** payload label and a **0.01 m** deck. The payload label comes from the signed world `payload_kg` parameter, while `mass_kg` includes the terrain geoms. [Episode audit](${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/s2_reference_2026-11-26/out/smoke/label_stats_episodes.csv)

The smoke folder had zero qualifying 1.5 s standstill windows, so its payload gain is blank. Ridge took **55.6 seconds** on one folder and estimates **9.6 minutes** for the full run with four workers. Only the count audit ran across all folders. [Hand-store summary](${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/s2_reference_2026-11-26/out/smoke/hand_stores_summary.json) · [Ridge summary](${PULSAR_LOCAL}/pulsar-design-wt/design/experiments/s2_reference_2026-11-26/out/smoke/ridge_baseline_summary.json)
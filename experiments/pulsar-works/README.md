# `pulsar_works`

Complete archive of all Pulsar `DHAV-Hy` blind 50 Hz locomotion policy work, training/evaluation/audit scripts, logs, 97-policy benchmark dumps, and verified TorchScript checkpoints from 2026-12-06.

## Contents

- [`MASTER_BENCHMARK_ALL.md`](MASTER_BENCHMARK_ALL.md) — Complete ranked benchmark of all 97 exported checkpoints across GPU 1 (51) and GPU 2 (46) + team/external references (`primary_KXB`, `BT2_20_CBF`, `omega1`, `omega2`) and final selection recommendation.
- [`HANDOFF.md`](HANDOFF.md) — Full engineering handoff (architecture, physics/actuator findings, pitfalls, exact verification & training commands).
- [`policies/`](policies/) — Locally preserved TorchScript policies & deploy contracts:
  - `U13A_DAGGER/` — `FastStatelessMLP(768,512,256)` (`806,416` params, `inference_mode=PASS`, `4.98 m/s` `hold_5`, `4.91 m/s` `rough_6`, `6.31 m/s` `dash100`, `0/7` smoke falls, `0/65` dwell fails).
  - `U11A_DAGGER/` — `FastGRUPolicy` (`597,328` params, `inference_mode=PASS`, `61/86` pass / `80/86` safe, `0/7` smoke falls/SC/knee/stride/dwell, `0` hard calf slams).
  - `backup_U4B_u360/` — Stage 2.2 sprint policy (`8.61 m/s`, `17/28 B1–B9`, legacy `S3OffPipelinePolicy`).
  - `backup_R4A_v2_u120/` — Stage 2 sprint policy (`8.69 m/s`, legacy `S3OffPipelinePolicy`).
- [`scripts/`](scripts/) — All training, smoke-proxy, calf-shock, local 1-thread contract verifier, and 97-policy benchmark aggregator scripts.
- [`logs/`](logs/) — All archived training logs, smoke proxy logs, and `gpu1_all_bench.json` / `gpu2_all_bench.json`.
- [`reports/`](reports/) — `REPORTS.md` full ledger and `eval_u13a_dagger` / `eval_u11a_dagger_*` benchmark outputs.

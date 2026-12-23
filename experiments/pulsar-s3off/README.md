# `pulsar-s3off-stage1f`

Dark-style TorchScript policy release for **Pulsar Stage 3.1 (`U13A_DAGGER`, `FastStatelessMLP`)** — a **single-network, blind 50 Hz stateless quadruped-wheel policy** (`806,416` params, `752` buffers, `Linear(360->768->512->256->16)` ELU, zero `LayerNorm`/`GELU`/`Conv1d`/`.item()`, zero GRU hidden-state drift, zero multi-network switching) distilled cleanly from `primary_KXB` on the real P50 hardware plant (`dyno_p50`, `33–35 rad/s` wheel cap, `condim 6`, `thermal_derate_max=0.10`).

- **Primary Release (`submission/final.pt`, `U13A_DAGGER`):**
  - **7-case `dyno_p50` smoke proxy (`25 ms` delay, `eval/u13a_dagger/smoke_25ms.log`):** **`0/7` fell**, **`0/7` `knee<0.12m`** (`min 0.141 m`), `1/7` `dwell>100ms`, `2/7` high-speed SC (`dash100`/`dash100_steer`); **no `2.25 m/s` dead-zone:** `std_hold_5 = 4.98 m/s`, `std_rough_6 = 4.91 m/s`, `std_push_5 = 4.88 m/s`, `std_dash100 = 6.31 m/s`, `std_dash100_steer = 6.12 m/s`.
  - **65-scen (`eval/u13a_dagger/eval_65_results.json`):** `24/65` pass (`Core-37`: `7/37` pass, `3` falls, `7` SC; `B1–B9`: `17/28` pass, `3` falls, `1` SC; **`0/65` dwell failures**).
  - **`official_bench --realistic` (86 scenarios, `eval/u13a_dagger/official_bench_realistic_REPORT.md`):** `41/86` full gate pass | `60/86` hard safety | `17` falls | `5` SC (`B1_latency 2/2`, `B4_slopes 4/5`, `B5_estop 1/1`, `B9_uneven 1/1`).
  - **1-thread x86 CPU:** **`0.7095 ms` median / `1.8940 ms` p95 / `4.7355 ms` p99** (`has_conv1d=False`, `reset_vs_fresh=0.0`, **`torch.inference_mode()` + `reset()` PASS**).
- **Preserved Backups & Prior Releases:**
  - Prior zero-slam conservative build `U11A_DAGGER` (`61/86` pass, `80/86` safe, `0` slams, `3.98 / 2.05 m/s`) is in git commit `90222b0` (`eval/u11a_dagger_*`).
  - [`backup_U4B_u360/`](backup_U4B_u360/): Stage 2.2 `U4B_u360` (`8.61 m/s` dash, `17/28 B1–B9`, `43/86` realistic / `53/86` safe, `0.491/1.256 ms` 1-thread CPU).
  - [`backup_R4A_v2_u120/`](backup_R4A_v2_u120/): Stage 2 `R4A_v2_u120` (`8.50–8.69 m/s` sprint, `38/86` realistic).

> **Note:** Full benchmark ledgers (Stage 3.1 `U13A_DAGGER`, Stage 3 `U11A_DAGGER`, `U9A_HYBRID_DAGGER`, `U10A_V2_u25`, `U4B_u360`, `R4A_v2_u120`, Sai `BT2_20_R6_CBF_EXACT_WTX` / `BT2_20_R6_CBF_WIN35_WTX` / `primary_KXB` / `primary_KEXT5`, `dark` Omega-1 & Omega-2, impact-shock physics, Dec 6 leaderboard, and all-16-joint telemetry) are in [`REPORTS.md`](REPORTS.md).

## Repository layout

```text
REPORTS.md                                      Full benchmark, shock-physics & leaderboard ledger
submission/
  final.pt                                      Promoted TorchScript U13A_DAGGER (3,241,653 B, sha256 078e7199...)
  final_weights.pt                              state_dict() of final.pt (3,233,495 B, sha256 252a0983...)
  deploy.yaml                                   Evaluator contract (dyno_p50, official gains, 35 rad/s clip, [-2, 11] m/s)
  agent.yaml                                    FastStatelessMLP architecture and Stage 3.1 U13A_DAGGER specification
  MODEL_CARD.md                                 Verified SHA-256, inference_mode check, latency, 65/86-scen & shock summary
backup_U4B_u360/                                Preserved Stage 2.2 champion (8.61 m/s, 17/28 B1-B9)
backup_R4A_v2_u120/                             Preserved Stage 2 sprint champion (8.50-8.69 m/s)
src/
  deep/                                         Synced Python model & training package
config/                                         Training & export configs (U4B_u360, U4A_u150, R4A_v2_u120, Stage 1F)
eval/
  u13a_dagger/                                  Stage 3.1 U13A_DAGGER 7-case smoke, 65-scen, and 86-scen realistic reports
  u11a_dagger_65scen/results.json               65-scen + 16-joint audit for U11A_DAGGER
  u11a_dagger_ob_realistic/                     86-scen official_bench --realistic & smoke proxy for U11A_DAGGER
  U4B_u360_* / U4A_u150_* / U2_u330_*           Stage 2.2 65-scen & 86-scen archives
  R4A_v2_u120_* / primary_KXB* / primary_KEXT5* Previous baseline & competitor archives
```

## Quick verification

- **Input:** `6 * 60 = 360` float32 (`term_major_oldest_first`), physical velocity commands (`scale = 1.0`): `vx in [-2.0, 11.0]`, `vy in [-1.5, 1.5]`, `wz in [-2.0, 2.0]`.
- **Output:** `16` joint targets at `50 Hz`.
- **Parameters:** `597,328` total (`<= 1,000,000` limit, **0** `conv1d`, **0** multi-network switching).
- **1-thread CPU check (`taskset -c 2`):** `0.2831 ms` median / `0.6354 ms` p99 (`has_conv1d = False`, `reset_vs_fresh = 0.0`, `torch.inference_mode()` + `reset()` PASS).

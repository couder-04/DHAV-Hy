# Earlier-stage policies — Fall & Self-Collision Analysis (`official_bench --realistic`)

- **Policy:** `<workdir>/final.pt` (`vmax=11.0 m/s`, `obs=60x6`)
- **Overall:** **50 / 84** full gate passed | **60 / 84** hard safety | **17 falls** | **11 self-contact runs** (`21` unique scenarios with a fall or self-collision)
- **Source:** `results.json` / `REPORT.md`

---

## Simple-Language Explanation: Why It Falls & Self-Collides

1. **Rear-hip lateral pushes (`B2_pushes`, 3 falls):**
   When pushed sideways with `250 N` at the rear-left (`RL`) or rear-right (`RR`) hip—even on flat ground with `20 ms` delay—the robot cannot catch its balance and tips over sideways (`roll 65.4°–67.7°`) within `~8–13 s`.
2. **Downhill + side-slope + obstacles (`B3`/`B4` + `MC_medium`, 12+ falls):**
   The robot struggles when **going downhill (`slope_deg < 0`, up to `-15°`)**, **tilted sideways (`side_deg` `3°–8°`)**, or **carrying payload (`2–10 kg`) over bumps/obstacles (`2–8 cm`)** with `15–30 ms` command delay. It either pitches/rolls over (`roll 53°–69°`, `pitch 31°–48°`) or bottoms out.
3. **Same-side wheel/leg collisions under delay or slopes (`6` self-collision runs):**
   With `25–30 ms` command delay or steep slopes (`-10°` to `-15°`), the front and rear wheels/calves on the **same side** swing together and hit each other (`FL_wheel <-> RL_wheel`, `FR_wheel <-> RR_wheel`, `FL_wheel <-> RL_hip`).
4. **Thigh-to-trunk & left-to-right collisions during crashes (`5` self-collision runs):**
   When losing balance on bumpy/sloped `MC_medium` runs (`payload 3.7–6.9 kg`, `delay 15–26 ms`), the legs fold up into the body (`FL/FR_thigh <-> trunk_front_left/right`) or cross over (`FL_calf <-> FR_wheel`, `RL_calf <-> RR_wheel`, `FL_wheel <-> FR_wheel`).

---

## Exact Parameters of All Fall & Self-Collision Scenarios

### A. Edge Scenarios (7 runs: 5 falls, 4 self-collisions)

| Scenario | Outcome | Colliding Pairs (steps) | Max Roll / Pitch | Exact World Parameters |
|---|---|---|---:|---|
| `B1_cmd_delay_30ms` | **Self-collision** (`2` steps) | `FL_wheel \| RL_wheel` (2) | `19.5°` / `12.2°` | `cmd_delay_ms=30.0` (flat, no push/payload) |
| `B2_push_RL_hip_250N_medium` | **Fell** at `8.04s` | — | `65.4°` / `17.1°` | `250 N` RL hip push, `cmd_delay_ms=20.0`, `leg_kt=0.85`, `brake_k=0.75` |
| `B2_push_RR_hip_250N_medium` | **Fell** at `7.88s` | — | `67.7°` / `16.0°` | `250 N` RR hip push, `cmd_delay_ms=20.0`, `leg_kt=0.85`, `brake_k=0.75` |
| `B2_push_brake_RL_250N_medium` | **Fell** at `13.10s` | — | `66.0°` / `15.6°` | `250 N` RL push + brake, `cmd_delay_ms=20.0`, `leg_kt=0.85`, `brake_k=0.75` |
| `B3_down10_pl10_b4_d25` | **Self-collision** (`1` step) | `FR_wheel \| RR_wheel` (1) | `30.7°` / `26.4°` | `slope_deg=-10.0`, `payload_kg=10.0`, `bumps_m=0.04`, `obstacle_m=0.06` (`4`x), `mu=0.45`, `cmd_delay_ms=25.0` |
| `B3_side8_pl10_obs8_d30` | **Fell** at `7.58s` + **SC** (`2`) | `FL_calf3 \| FR_wheel` (2) | `69.0°` / `12.4°` | `side_deg=8.0`, `payload_kg=10.0`, `obstacle_m=0.08` (`5`x), `mu=0.40`, `cmd_delay_ms=30.0`, `leg_kt=0.70` |
| `B4_slope_down15_side8` | **Fell** at `14.68s` + **SC** (`5`) | `FL_wheel \| RL_wheel` (5), `FL_wheel \| RL_calf3` (1) | `56.5°` / `46.6°` | `slope_deg=-15.0`, `side_deg=8.0`, `cmd_delay_ms=20.0`, `leg_kt=0.85`, `brake_k=0.75` |

### B. `MC_medium` Random Worlds (14 runs: 12 falls, 7 self-collisions)

| Scenario | Outcome | Colliding Pairs (steps) | Max Roll / Pitch | Exact World Parameters |
|---|---|---|---:|---|
| `MC_medium_dash_028` | **Fell** at `6.45s` | — | `60.2°` / `48.3°` | `cmd_delay=16.27ms`, `obs_delay=8.38ms`, `jitter=6.90ms`, `slope=-8.12°`, `side=-2.55°`, `mu=0.42`, `payload=2.31kg`, `bumps=0.04m`, `obs=0.02m` (`3`x), `leg_kt=0.79` |
| `MC_medium_mixed_053` | **Fell** at `5.68s` + **SC** (`2`) | `FL_thigh1 \| trunk_FL` (4), `FL_thigh2 \| trunk_FL` (4) | `65.5°` / `23.5°` | `cmd_delay=21.78ms`, `obs_delay=2.59ms`, `jitter=6.31ms`, `slope=1.97°`, `side=5.86°`, `mu=0.50`, `payload=6.91kg`, `bumps=0.02m`, `obs=0.01m` (`0`x), `leg_kt=0.80` |
| `MC_medium_dash_092` | **Fell** at `6.44s` | — | `65.7°` / `19.6°` | `cmd_delay=25.90ms`, `obs_delay=2.10ms`, `jitter=9.41ms`, `slope=-4.25°`, `side=-3.16°`, `mu=0.51`, `payload=6.15kg`, `bumps=0.02m`, `obs=0.03m` (`4`x), `leg_kt=0.76` |
| `MC_medium_mixed_177` | **Fell** at `6.50s` + **SC** (`1`) | `RL_calf3 \| RR_wheel` (1) | `67.0°` / `17.5°` | `cmd_delay=26.42ms`, `obs_delay=1.16ms`, `jitter=9.73ms`, `slope=-1.77°`, `side=3.83°`, `mu=0.57`, `payload=4.71kg`, `bumps=0.03m`, `obs=0.05m` (`5`x), `leg_kt=0.92` |
| `MC_medium_dash_196` | **Self-collision** (`1` step) | `FL_wheel \| RL_hip` (1) | `40.1°` / `19.7°` | `cmd_delay=15.49ms`, `obs_delay=9.38ms`, `jitter=1.76ms`, `slope=-0.30°`, `side=1.00°`, `mu=0.40`, `payload=0.77kg`, `bumps=0.04m`, `obs=0.02m` (`2`x), `leg_kt=0.75` |
| `MC_medium_dash_200` | **Fell** at `5.89s` | — | `57.4°` / `40.9°` | `cmd_delay=22.21ms`, `obs_delay=7.31ms`, `jitter=6.57ms`, `slope=-4.67°`, `side=4.94°`, `mu=0.66`, `payload=2.42kg`, `bumps=0.04m`, `obs=0.05m` (`2`x), `leg_kt=0.88` |
| `MC_medium_dash_238` | **Fell** at `7.38s` | — | `64.2°` / `17.8°` | `cmd_delay=18.32ms`, `obs_delay=4.45ms`, `jitter=0.17ms`, `slope=-7.70°`, `side=3.55°`, `mu=0.51`, `payload=0.29kg`, `bumps=0.03m`, `obs=0.03m` (`4`x), `leg_kt=0.78` |
| `MC_medium_dash_246` | **Fell** at `8.98s` | — | `64.4°` / `31.9°` | `cmd_delay=25.34ms`, `obs_delay=4.56ms`, `jitter=5.87ms`, `slope=-1.03°`, `side=-3.83°`, `mu=0.53`, `payload=2.89kg`, `bumps=0.02m`, `obs=0.04m` (`6`x), `leg_kt=0.87` |
| `MC_medium_dash_258` | **Fell** at `6.16s` + **SC** (`4`) | `FR_thigh2 \| trunk_FR` (8), `FR_thigh1 \| trunk_FR` (6) | `66.7°` / `20.6°` | `cmd_delay=23.74ms`, `obs_delay=2.36ms`, `jitter=7.64ms`, `slope=-8.62°`, `side=-3.45°`, `mu=0.43`, `payload=3.73kg`, `bumps=0.02m`, `obs=0.03m` (`2`x), `leg_kt=0.93` |
| `MC_medium_mixed_269` | **Fell** at `9.28s` + **SC** (`1`) | `FR_thigh1 \| trunk_FR` (2) | `68.9°` / `13.2°` | `cmd_delay=17.92ms`, `obs_delay=12.05ms`, `jitter=3.14ms`, `slope=5.07°`, `side=1.57°`, `mu=0.40`, `payload=6.27kg`, `bumps=0.02m`, `obs=0.02m` (`3`x), `leg_kt=0.92` |
| `MC_medium_dash_328` | **Self-collision** (`1` step) | `FL_wheel \| RL_wheel` (1) | `30.1°` / `21.6°` | `cmd_delay=21.82ms`, `obs_delay=4.19ms`, `jitter=8.02ms`, `slope=-2.40°`, `side=3.66°`, `mu=0.50`, `payload=6.73kg`, `bumps=0.04m`, `obs=0.03m` (`2`x), `leg_kt=0.77` |
| `MC_medium_dash_336` | **Fell** at `8.02s` | — | `65.3°` / `11.8°` | `cmd_delay=23.78ms`, `obs_delay=1.52ms`, `jitter=7.21ms`, `slope=-0.17°`, `side=-5.85°`, `mu=0.53`, `payload=2.37kg`, `bumps=0.02m`, `obs=0.01m` (`0`x), `leg_kt=0.81` |
| `MC_medium_mixed_367` | **Fell** at `11.09s` + **SC** (`1`) | `FL_thigh1 \| trunk_FL` (2), `FL_wheel \| FR_wheel` (1) | `68.1°` / `17.6°` | `cmd_delay=15.18ms`, `obs_delay=12.39ms`, `jitter=8.83ms`, `slope=4.52°`, `side=4.95°`, `mu=0.44`, `payload=6.17kg`, `bumps=0.03m`, `obs=0.02m` (`2`x), `leg_kt=0.82` |
| `MC_medium_mixed_369` | **Fell** at `10.15s` | — | `53.6°` / `44.7°` | `cmd_delay=19.33ms`, `obs_delay=4.60ms`, `jitter=7.91ms`, `slope=-2.95°`, `side=-4.21°`, `mu=0.59`, `payload=6.18kg`, `bumps=0.03m`, `obs=0.05m` (`4`x), `leg_kt=0.88` |

# Full Wheeled-Quadruped Locomotion Release

A single self-contained TorchScript policy (`final/final.pt`, 14.0 MB) for the 16-DoF wheeled-legged quadruped combining high-speed sprinting (`9.80 m/s` ideal), rough & slippery terrain stability, stair climbing, 10 kg payload carrying, hard braking, reverse driving, and side-push recovery — all using strictly proprioceptive observations (`360`-d, 6-frame history at 50 Hz).

## Directory Layout

- `submission/` — Clean, anonymous submission package:
  - `final.pt` (`sha256: 6ca89f0192e90b50ab11260b97a1c27afd888fed31fd6a8a99ec1450499ea59b`)
  - `final_weights.pt` (`sha256: c047954700379b407755cda20f0aa15f74b0f6923f2d505332eb4b3c6ec5d4c5`, 255 tensors, `0.00e+00` reload parity)
  - `deploy.yaml` (`lin_vel_x: [-1.5, 11.0]`, P50 actuator curve, 6-frame history)
  - `agent.yaml` (PPO actor/critic hyperparameters)
  - `MODEL_CARD.md` (concise deployment specification, benchmark summary, and limitations)
- `final/` — Deployment copy (`final.pt`, `deploy.yaml`) used by the local launchers.
- `drive_gui.sh` — Sim2real GUI launcher (`off` / `realistic` / `nominal` / `hard` profiles, tracks 0–12).
- `drive_gui_terra.sh` — Deformable soft-terrain GUI launcher (tracks 0–12 + 13 soft turf, 14 wet grass, 15 dry sand, 16 mud, 17 mixed).
- `drive.sh` — CLI launcher for live MuJoCo viewer or `--test` headless runs.
- `SIM2REAL_ASSUMPTIONS.md` — Detailed breakdown of all sim2real assumptions, sensor/actuator/physics perturbation profiles, operational requirements, ablation measurements, and train/test parity fixes.
- `ARCHITECTURE_AND_TRAINING.md` — Deep technical specification of the 9-stage TorchScript inference graph, exact internal equations for every module, multi-stage specialist training pipeline, and PPO reward formulations.
- `videos/` — 7 showcase videos recorded under ideal physics (`s2r=off`, 0.5 ms MuJoCo, 1280×720 @ 30 fps).
- `results/` — Raw verification logs (`stairs_check.txt`, `gate_core_s0.txt`, `full_nom_s0–2.txt`).
- `scripts/record_showcase.py` — Reproducible offscreen video recorder for all showcase scenarios.

## Quick Start

```bash
# Live driving with sim2real profile selector (off / realistic / nominal / hard):
./drive_gui.sh

# Live driving on deformable soft terrains (soft turf, wet grass, dry sand, mud, mixed):
./drive_gui_terra.sh

# CLI live viewer or headless test:
./drive.sh --track 5 --s2r realistic
```

> **Startup note:** Stand still for **2–3 seconds** before driving so standstill gyro-bias / IMU-tilt calibration (`YawKit2` v3) and standstill calf-error payload detection (`PayloadCap`) settle cleanly. Approach stairs at `<= 2.0 m/s`.

## Showcase Videos (`videos/`, Ideal Physics `s2r=off`)

| Video | Scenario | Distance / Lap | Peak Speed | Falls | Size |
|---|---|---|---|---|---|
| `01_100m_flat_out.mp4` | 100 m flat out (`cmd 11 m/s`) + brake | 100 m split **11.34 s** (`117.9 m`) | **9.80 m/s** | 0 | 18.5 MB |
| `02_rough_terrain.mp4` | Rough track (5 cm bumps, `cmd 6 m/s`) | `78.8 m` (lane max `0.36 m`) | 4.51 m/s | 0 | 26.3 MB |
| `03_slippery_terrain.mp4` | Slippery track (full stick `cmd 11 m/s`) | `97.5 m` | 6.55 m/s | 0 | 32.3 MB |
| `04_climbing_stairs.mp4` | Temple staircase (`cmd 1.8 m/s`) | `22.5 m` (full climb) | 1.60 m/s | 0 | 17.4 MB |
| `05_10kg_payload_100m.mp4` | 10 kg payload + 100 m (`cmd 11 m/s` capped) | 100 m split **20.14 s** (`107.7 m`) | 5.97 m/s | 0 | 30.3 MB |
| `06_250N_push_recovery.mp4` | 4× 250 N side pushes (standing + rolling 2 m/s) | `10.4 m` (lane max `0.43 m`) | 1.87 m/s | 0 | 12.1 MB |
| `07_100m_soft_turf.mp4` | 100 m flat out on deformable soft turf (`track 13`) | 100 m lap **13.42 s** (`114.7 m`) | **8.45 m/s** | 0 | 13.3 MB |

## Verified Benchmark Summary (0.5 ms MuJoCo, P50 Actuators)

- **Stairs & obstacles**: `temple_1` (`105.15 m`, `6.79°` roll), `temple_2` (`89.17 m`, `11.67°` roll), `obst_1.5` (`57.74 m`, `9.74°` roll) — **0 falls**.
- **Nominal sim2real gate (`s0–s2`, `M_lead` base)**: `14 / 12 / 14` (`40/63`), nominal peaks `7.29 / 8.04 / 8.53 m/s`, **0 driven falls**.
- **Nominal multiseed (`s3–s8`, `M_lead` base)**: `23/42`, 2 falls (`hands_off_9` lane exits only) — **0/9 falls on any driven row**.
- **Braking (`s0`)**: empty `6.2 -> 0 m/s` (`8.9°` pitch, `7.2°` roll, `2.74 s`); 10 kg `5.2 -> 0 m/s` (`6.8°` pitch, `6.6°` roll, `2.14 s`); reverse `-0.67 m/s` — **0 falls**.
- **10 kg payload**: upright height `0.440 m`, pitch max `9.1°`, `0/9` empty false positives (`thr = 0.210`), `9/9` 10 kg detections.

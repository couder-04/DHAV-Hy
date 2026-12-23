# `part_train` — Hybrid CPG-RL Sprint & Multi-Terrain Locomotion Policy (`C_field_s0` / Round-C)

Self-contained repository containing **all artifacts, training code, raw & TorchScript checkpoints, preserved candidate bundles, unit tests, multi-farm evaluation outputs, diagnostic plots, and technical reports** for our `50 Hz` (`policy_dt = 0.02 s`, `360 -> 16`) wheeled-quadruped locomotion policy **`C_field_s0`** (Round-C `speed-fixes` campaign).

---

## 1. Headline Verification Summary (`C_field_s0`)

| Benchmark / Check | Result | Artifact Path |
|---|---|---|
| **TorchScript Contract (`export_final.py --check`)** | `[OK] obs 360 -> action (1, 16)`, `50 Hz`, `0` `.debug_pkl` files | `submission/final.pt` |
| **`farm_speed@3` (`30` envs × `3` seeds)** | **`84.451 pts`**, **`15 / 15` 100 m driver-steered courses finished (`0` falls)**: `course_marble` `100.80 pts` (`17.91 s`), `course_flat` `99.74 pts` (`18.10 s`), `course_grass` `87.03 pts` (`20.74 s`), `course_bumps_5cm` `75.22 pts` (`24.01 s`), `course_bumps_10cm` `59.46 pts` (`30.37 s`) | `results/farm_speed_v3/` |
| **`farm_real@3` (`24` sim-to-real envs × `3` seeds)** | **`46.237`** (`0.5 * mean(59.488) + 0.5 * min(32.987)`), **`23 / 24` scenarios with `0` falls** (`264 / 267 = 98.88 %` survival), **`0.000 s` leg-collision across all 24 scenarios** | `results/farm_real_v3/` |
| **`farm_base@1` (`23` `envsuite v1.2.2` envs × `3` seeds)** | **`57.086`**, `509 / 516` (`98.64 %`) scored survival, `robust_speed = 1.747 m/s`, `3 / 3` empty 100 m dash (`17.793 ± 0.114 s`) & `3 / 3` `+10 kg` 100 m dash (`31.873 ± 0.012 s`) | `results/farm_base_v1/` |
| **`xfarm combined --sprint` (`3.0 m/s` stress)** | **`48 / 48` gated trials (`16 / 16` conditions × `3` seeds) survived (`0` falls)** at `vx = 3.169 m/s`, `0.75°` yaw drift | `results/combined_sprint/` |
| **Organiser `dark` Suite (`eval_hs_dhav1w.sh` + `+10 kg` + `0..8 m/s`)** | **`101 / 101` rollouts completed with `0` falls** (`31/31` flat + `51/51` terrain + `10/10` `+10 kg` payload + `9/9` `0..8 m/s` sprint up to `5.491 m/s` steady-state) | `results/dark_eval_hs/` |
| **Single-Thread CPU Latency (`10,000` steps)** | Apple M4: `mean = 0.5188 ms`, `p99 = 0.7968 ms` (`~5.19 ms` mean / `~7.97 ms` p99 projected at `10×` Cortex-A76 slowdown vs `20.0 ms` budget) | `Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.pdf` |

---

## 2. Repository Structure

```text
part_train/
├── submission/                                   # Upload-format bundle (C_field_s0)
│   ├── final.pt                                  # Self-contained TorchScript (360 -> 16 @ 50 Hz, 0 .debug_pkl)
│   ├── final_weights.pt                          # Actor-only state_dict (8 tensors, 381,840 params)
│   ├── deploy.yaml                               # schema_version: 2, vx_max: 8.0, b_max: 5.0, wheel_lead: 1.2
│   ├── agent.yaml                                # PPO agent hyperparameters (byte-identical to training dump)
│   └── MODEL_CARD.md                             # Hashes, architecture, latency, and known operating envelope
├── candidates/                                   # Preserved exported champion candidates
│   ├── C_field_s0/                               # Packaged field & payload dash champion
│   ├── C_full_s2/                                # Rank #1 on selection.rank_key (0 stair falls, 17.43 s dash, 5.65 m/s top)
│   ├── A3_s1/                                    # Stage-3 high-score fallback (58.698 score, 4 scored falls)
│   └── round_c_all_seeds/                        # All 9 Round-C exported policies (C_full, C_nostairs, C_field x seeds 0..2)
├── checkpoints/                                  # Raw rsl_rl training checkpoints (.pt)
│   ├── warm.pt                                   # Warm-start checkpoint for Stage-3 & Round-C
│   ├── t18_C_fields0_model_499.pt                # Raw checkpoint for packaged C_field_s0
│   ├── t18_C_fulls2_model_499.pt                 # Raw checkpoint for C_full_s2
│   └── t18_A3s1_model_499.pt                     # Raw checkpoint for A3_s1
├── training/                                     # Complete PPO + CPG training package, arm configs & training logs
│   ├── code/                                     # Full tpkg.mjlab source (cpg.py, launch.py, drift.py, rewards.py, ...)
│   ├── arms_round_c/                             # C_field.json, C_full.json, C_nostairs.json
│   ├── arms_stage3/                              # B3.json, A0.json, A1.json, A2a.json, A2b.json, A3.json, A123.json
│   ├── batches/                                  # plan.json + train_card.yaml for t18-rc-b1..b3 and t18-sf-b1..b3
│   ├── logs_round_c/                             # Dumped env.yaml, deploy.yaml, agent.yaml, node_report.json & progress logs
│   ├── xfarm_patches/                            # Speed-fix patches to xfarm/{export.py, gate_terms.py, rewards_map.py, train.py}
│   └── run.py                                    # Multi-GPU warm-started PPO training runner
├── tactics/
│   └── handwritten_layer.py                      # Plain-Python reference of heading hold, remap, and command guards
├── sim/                                          # Simulator wrapper, probes, and field-course utilities
├── scripts/
│   ├── export_policy.py                          # Standalone Round-C / Stage-3 TorchScript exporter
│   ├── export_stage3.py                          # Batch campaign exporter
│   ├── summarize_stage3.py                       # Multi-seed v1.2.2 summary & candidate ranker
│   └── strip_debug.py                            # TorchScript .debug_pkl stripper
├── tests/
│   ├── test_module_guards.py                     # Verifies exported final.pt command saturation & guards
│   ├── test_handwritten_layer.py                 # Unit tests for heading hold, remap, and input guards
│   └── test_speed_fixes.py                       # Unit & trajectory bit-identity regression suite
├── results/
│   ├── summaries/                                # round_c_summary.json, stage3_summary.json, export manifests
│   ├── farm_speed_v3/                            # Full farm_speed@3 reference outputs + 300 diagnostic PNG plots
│   ├── farm_real_v3/                             # Full farm_real@3 reference outputs + plots
│   ├── farm_base_v1/                             # Full farm_base@1 reference outputs + plots
│   ├── dark_eval_hs/                             # Full 101-rollout organiser dark evaluation outputs + all 41 PNG graphs
│   └── combined_sprint/                          # Full xfarm combined --sprint 17-condition stress outputs
├── summary.md                                    # Consolidated campaign & multi-farm testing summary
├── Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.pdf   # 48-page technical forensic & verification report (all values + 109 graphs)
└── Report_DHAV_Hy_Speed_Fixes_RoundC_XFarm.tex   # LaTeX source for the 48-page technical report
```

---

## 2.5 Key `eval_hs_dhav1w.sh` & Multi-Farm Diagnostic Plots

| Flat `0..8 m/s` Sprint Tracking (`9/9` zero-fall) | Gallop `6 m/s` vs `8 m/s` Time Series |
|---|---|
| ![Sprint Tracking](results/dark_eval_hs/vx8_sprint/tracking.png) | ![Sprint Time Series](results/dark_eval_hs/vx8_sprint/timeseries.png) |

| Multi-Terrain Survival (`51/51` zero-fall across flat, uneven, stairs) | Multi-Terrain Velocity Tracking |
|---|---|
| ![Terrain Survival](results/dark_eval_hs/terrain/survival.png) | ![Terrain Tracking](results/dark_eval_hs/terrain/tracking.png) |

---

## 3. Cryptographic Manifest (`submission/`)

| File | Bytes | SHA-256 |
|---|---:|---|
| `submission/final.pt` | `1,548,659` | `c6f12bae609add71eb72514b13fd799a0f44f88c2d247cfef99d30770d519487` |
| `submission/final_weights.pt` | `1,530,913` | `397ee649b7f8ad9060981a16dc21bbb73fdfc4883d3f97aa86853aa9c32b500d` |
| `submission/deploy.yaml` | `5,111` | `b9c166ba141aa3c8f9a7fccd808b70f916fc50ee422949f6614d7988096b1ad3` |
| `submission/agent.yaml` | `1,347` | `37a9d23e81cfe58addf164d4e4a82725ee87351a29b5e86e08a4fea0de729646` |

---

## 4. Quick Verification & Reproduction Commands

### A. Re-Export `final.pt` from Raw `rsl_rl` Checkpoint & Run Guard Tests
```bash
python scripts/export_policy.py \
  --ckpt checkpoints/t18_C_fields0_model_499.pt \
  --agent-yaml training/logs_round_c/t18-rc-b1/params/t18_C_fields0/agent.yaml \
  --out-dir /tmp/repro_c_field_s0 \
  --round-c

python tests/test_module_guards.py submission/final.pt 8.0
python tests/test_handwritten_layer.py
```

### B. Warm-Started PPO Training (`C_field`, `C_full`, or `C_nostairs`)
With `mjlab`, `rsl-rl-lib`, and `DHAV_ASSETS_DIR` pointing to the robot MJCF/meshes directory:
```bash
cd training
cp ../checkpoints/warm.pt ./warm.pt
cp batches/t18-rc-b1/plan.json ./plan.json
cp arms_round_c/*.json ./arms/ 2>/dev/null || ln -s arms_round_c arms
XFARM_OUT=./out python run.py
```

### C. Organiser & `xfarm` Checks
```bash
python /path/to/dark/scripts/export_final.py --check submission/final.pt
xterra simulate --policy submission/final.pt --deploy submission/deploy.yaml --farm farm_speed --smoke-only
```

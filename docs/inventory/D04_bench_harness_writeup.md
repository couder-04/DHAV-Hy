# D04 — Benchmark & evaluation harness code

This division covers the code that scores a DHAV-1W policy: the organiser's own MuJoCo evaluator (142 copies in the workspace), the 86-scenario `official_bench_package`, the team's frozen suite envsuite 1.2.3 (`sim2real-bench/`), the s2r drive-world bench (`sim2real_bench/`), the Isaac Sim `isaac-policy-bench`, and a dozen wrappers and gates around them. Current copies on 6 Dec: `dark/scripts/` (byte-identical to the organiser kit except `_actuator.py`), `ops_kit/official_bench_package/` (ops_kit bf6a910), `sim2real-bench/` (1167c37), `sim2real_bench/` (11e4c18) and `isaac-policy-bench/` (841dd7e). Most important caveat: the root `official_bench_package/` and its light-matter V1 twin run the legs with NaN torque limits in 82 of 86 realistic scenarios since the 6 Dec p50 switch, so their results are invalid. Only the organiser script is organiser-issued; "official" in `official_bench_package` means "built on the organiser scripts".

## 1. Harness families and which copy is current

| Harness | Current path | Version / commit | Engine | Built on | Use |
|---|---|---|---|---|---|
| Organiser evaluator | `dark/scripts/eval_policy_dhav1w.py`, `sim2sim_mujoco_dhav1w.py`, `_actuator.py`, `eval_hs_dhav1w.sh` | dark 2c0aeb7 (6 Dec) | MuJoCo | organiser starter kit | the organisers' own sweep; report only, no score |
| `official_bench_package` | `ops_kit/official_bench_package/` | ops_kit bf6a910 (6 Dec), b55fbe3 (5 Dec) | MuJoCo | vendored dark-main scripts | 42 edge cases B1–B9 + Monte-Carlo; `--realistic` = 86 hardware-bounded runs |
| envsuite | `sim2real-bench/` (repo energy-dust/sim2real-bench) | dhav-envsuite 1.2.3, suite v1.2.3 (1167c37) | own MuJoCo sim, `mujoco==3.10.0` | team code | frozen leaderboard suite, 44-factor `real` bench, `judge` |
| s2r drive-world bench | `sim2real_bench/` | 11e4c18 (6 Dec) | MuJoCo | `copykit/orgsim` (organiser scripts) + S2R faults | driven tracks, gate, `bench_std.py` suites |
| Isaac bench | `isaac-policy-bench/` | 841dd7e (6 Dec) | `--backend isaac` (Isaac Sim 5.1.0) or `--backend mujoco` | team code | realism profiles, attribution, scorecard |
| ops_kit case suite | `ops_kit/bench/` | ops_kit bf6a910 | MuJoCo | dark `sim2sim_mujoco_dhav1w.py` per case | 78 cases, organiser-style report |

The knowledge file says `official_bench_package` is the "Organiser's official benchmark package for teams" (`DHAV-Hy_project_knowledge.md` l. 448). No organiser source names it (no hit in `xTerra_organiser.txt`, `discord_summary.txt`, `review_meet.txt` or `KEY_FACTS.md`). It came in the FINAL_V3 WhatsApp bundle on 3 Dec (`ops_kit/official_bench_package/__init__.py`: "Vendored official bench package (WhatsApp tar, 2026-12-03)"), and `run_benchmark.py` describes itself as "following dark-main's official organiser contract". Treat it as a teammate harness built on the organiser scripts.

`sim2real-bench/` and `sim2real_bench/` share no code. The first is envsuite, which moved to a new repo (initial commit 5ece72f, 10 Nov). The older repo `environments/` (energy-dust/environments, 5dab05d, 15 Nov) holds envsuite 1.2.2. The second is the s2r drive-world bench.

## 2. Hash check: the six `official_bench_package` copies

All six copies share `hardware_filter.py` 74609505eb8a, `report.py` 6e5d84fa20e7, `run_benchmark.py` a990c8775b00 and vendored `sim2sim_mujoco_dhav1w.py` 2f7c87c92e33. They differ in three files and the leg law:

| Copy | `official_contract.py` | `rollout_engine.py` / `scenarios.py` | vendored `_actuator.py` | Leg law in practice | Status |
|---|---|---|---|---|---|
| `_whatsapp_xterra_extract/final_v3_nontrain/FINAL_V3_ORIG_STAIR_BUNDLE/official_bench_package` and `..._V2_BUNDLE/...` | e71f3b00e3c0 | 4beb4f9cf9cb / 7b17ada13e0c | 7bf762cbda23 (default `auto`) | starter linear DC law | 3 Dec original as received |
| root `official_bench_package/` and `light-matter/FINAL_V3_ORIG_STAIR_BUNDLE/official_bench_package` | 1beabaae84ef | same as original | 90c89293677a (default `p50`) | NaN limits whenever any scaling ≠ 1 | broken: original plus only `auto`→`p50` |
| `light-matter/FINAL_V3_ORIG_STAIR_V2_BUNDLE/official_bench_package` | 5c39b5f496ca | faa8295197b7 / 75df9dc28418 | 90c89293677a | P50 × leg_kt·voltage·sag | same code as ops_kit (old README, no `__init__.py`) |
| `ops_kit/official_bench_package` | 5c39b5f496ca | faa8295197b7 / 75df9dc28418 | 90c89293677a | P50 × leg_kt·voltage·sag; wheel DC 14 N·m, `wheel_wmax` 34 rad/s default (33–35 in Monte-Carlo) | **current** (git-tracked) |

**NaN bug (verified).** In the root copy, `HardwareActuator.clip` returns the base law only when every scale is exactly 1. Otherwise it multiplies `self.sat`, which `_actuator.py` sets to NaN for p50 legs. `rollout_engine.py` writes `ctrl` only if finite, so the legs get no torque. Test with τ = 30 N·m and dq = [20, 20, 10, 30] rad/s:

| Case | Output (hip, thigh, knee, wheel) |
|---|---|
| root copy, no scaling | 13.834, 13.834, 27.668, 4.667 |
| root copy, `MEDIUM_HW` scaling | NaN, NaN, NaN, 5.04 |
| ops_kit copy, `MEDIUM_HW` scaling | 11.759, 11.759, 23.518, 1.482 |
| WhatsApp original (`auto`), no scaling | −2.036, −2.036, −4.072, 4.667 |

82 of 86 realistic jobs hit the NaN branch. Only `B1_cmd_delay_20ms`, `B1_cmd_delay_30ms`, `B3_up10_pl7_b3_d20` and `B3_down10_pl10_b4_d25` reach the P50 law. The WhatsApp original runs the starter DC law, which gives negative leg torque at 20 rad/s. Results scored with it (for example "42/86", "46/86" in `light-matter/FINAL_V3_ORIG_STAIR_BUNDLE/README.md`) predate the P50 plant; results are in D05.

**Scenario counts (built from code).** Edge set: 42 with `--include-uneven` (B1 latency 9, B2 pushes 10, B3 compound 3, B4 slopes 5, B5 e-stop 3, B6 yaw 6, B7 rough/regear 2, B8 mission 1, B9 starts 2, B9 uneven 1), 41 without. Quick: 28 (27 without uneven), while the README says "~18". Realistic: 26 edge cases pass `hardware_filter.check`, plus 60 Monte-Carlo draws = 86. The ops_kit README says 84; the bundle README and the code give 86.

## 3. Hash check: organiser evaluator copies

The organiser kit (`_whatsapp_xterra_extract/organizer_kit/.../scripts/`) has `eval_policy_dhav1w.py` 1f7c11788744, `sim2sim_mujoco_dhav1w.py` 9efc2cfa5f0a and `eval_hs_dhav1w.sh` 82a3d48d8bf6, byte-identical to `dark/scripts/`. Its `_actuator.py` is 7bf762cbda23 (default `auto`). Dark's is 90c89293677a (default `p50`, 6 Dec).

| File | Copies | Distinct | Hash × count (who) |
|---|---|---|---|
| `eval_policy_dhav1w.py` | 142 | 3 | 1f7c11788744 ×135 (dark, organiser kit, most repos); b420b06f78f9 ×6 (RMA family: `wheel_mode`, `cpg_prior`, push force); 737786c8d44a ×1 (draco, robot renamed "Wheeled-Quadruped") |
| `sim2sim_mujoco_dhav1w.py` | 142 | 8 | 9efc2cfa5f0a ×62 (dark); 53534eb5ee3e ×59 (older: GPU_Runner 50, emin_job 6); 2f7c87c92e33 ×6 (bench vendor: `contact_probe`/`self_probe` default None); 41698e697fef ×6 (RMA family); 63cf843d6148 ×5; 154eb8a4a4a1 ×2 (xfarm); f97a6442d9db ×1 (draco); f63bd4c5752d ×1 (himloco-train) |
| `_actuator.py` beside each evaluator | 142 | 2 + none | 90c89293677a ×138 (p50 default); 7bf762cbda23 ×3 (organiser kit, two WhatsApp bench copies); none ×1 (draco) |
| `eval_hs_dhav1w.sh` | 75 | 2 | 82a3d48d8bf6 ×73 (dark, organiser kit); 0476af2cf5a8 ×2 (xfarm runs of 3 Nov) |

The 6 Dec sweep (`_actuator.py` timestamps 08:21–08:22) rewrote archived copies too, for example `GPU_Runner/release-src/final-var/scripts/_actuator.py`. An archived evaluator now runs P50 unless called with `--actuator-model auto`, so it no longer reproduces its original runs by default.

## 4. Organiser evaluator: what it measures, how it loads a policy

`eval_policy_dhav1w.py` sweeps commands (`--axes forward|lateral|yaw|pose`) on terrains (`--terrain flat|uneven|stairs|drop|all`; `--stair-height` 0.08 m, `--uneven-height` 0.06 m). Each run lasts `--duration` 6 s with a 2.5 s transient dropped, and `--payload-kg` adds payload. It writes `runs.csv` and `summary.csv`. A tick counts as upright when tilt is below 64.2° (g_z < −√(1−0.9²)). A run counts as fallen when the alive fraction is below 0.95 or mean height is below 0.1 m. There is no score and no pass/fail. `eval_hs_dhav1w.sh` runs a flat speed battery (vx −2..3, vy ±1.5, wz ±2, pose sweeps), plus a terrain pass at ≤ 2 m/s with `TERRAIN=1`.

Policy loading (`sim2sim_mujoco_dhav1w._build_torch_policy`): a TorchScript file through `torch.jit.load`, or an rsl-rl checkpoint rebuilt as an MLP (`act_inference`). The contract comes from `--deploy-cfg`/`deploy.yaml` (schema v2; `--legacy` for older files). Obs is 57 per step (60 with pose commands), history 6 (342/360), policy_dt 0.02 s, scales 0.25 for angular velocity and 0.05 for joint velocity. Actuator selection is `--actuator-model p50|measured|auto|dcmotor|ideal`; the laws are in D01.

## 5. `official_bench_package`: scenarios, grading, CLI

CLI: `run_benchmark.py --policy --deploy --out --mode quick|edges|random|all --n-random 60 --workers 6 --vmax --seed 2026 --include-uneven --realistic --stress-only`. Outputs: `REPORT.md` ("Official Organiser-Rule Benchmark Report"), `summary.csv`, `results.json`. Monte-Carlo runs are 50 % `MEDIUM`, 50 % `HARSH`, seeded 10 000 + index. `--realistic` uses the hardware-bounded `MEDIUM_HW`/`HARSH_HW` ranges and `hardware_filter`.

| Range | cmd delay ms | obs delay ms | jitter ms | leg_kt | wheel_wmax rad/s | μ | slope° | payload kg |
|---|---|---|---|---|---|---|---|---|
| `MEDIUM` | 15–30 | 0–20 | 0–15 | 0.75–0.95 | 33–35 | 0.4–0.7 | ±10 | 0–7 |
| `HARSH` | 30–60 | 20–40 | 15–40 | 0.6–0.8 | 33–35 | 0.22–0.45 | ±15 | 7–12 |

`hardware_filter.LIMITS`: cmd + obs delay ≤ 30 ms, jitter ≤ 10 ms, drop ≤ 0.03, leg_kt·voltage ≥ 0.70, kp/kd 0.8–1.2, μ ≥ 0.35 and ≥ 1.3·tan(slope), slope ≤ 25°, side slope ≤ 10°, obstacle ≤ 0.10 m, bumps ≤ 0.06 m, payload ≤ 10 kg, gyro bias ≤ 0.04, noise ×1.25, ≤ 2 pushes of ≤ 250 N. Conflict: the docstring says slope ≤ 15°, but `LIMITS` and the message say 25°; the code (25°) is in force.

Grading (`rollout_engine._grade_rollout`) has hard gates: fell (tilt ≥ 64.2° or base z < 0.12 m, which ends the episode), self-contact > 0, knee < 0.08 m, roll > 35°, pitch > 30°. Soft checks: hip splay > 0.15 rad, lane drift, standstill creep (window fixed in b55fbe3), vx and yaw tracking ratios, wheel bounce. Policy loading goes through `official_contract.build_official_runtime` → `official_eval.build_runtime(..., actuator_model="p50")`. It accepts TorchScript or rsl-rl `.pt`, uses the history layout from `deploy.yaml`, and resets the policy when `policy_state.reset_required` is set. The HIL path (`hil.py bench --suite ob-*`) is D06.

## 6. envsuite 1.2.3 (`sim2real-bench/`): suites, score, selection, factors

CLI: `envsuite list|run|real|judge|plot|check` (entry `envsuite.cli:main`). `run` covers 21 scored scenarios × seeds 0, 1, 2, plus 2 unscored stress scenarios (`stress_stairs`, `stress_drop`): 23 listed. Each seed draws sensor noise (angular velocity 0.02 rad/s, gravity 0.01, joint position 0.003 rad, joint velocity 0.05 rad/s) and a joint offset of ±0.02 rad. Tracking ignores the first 1 s after a command change. A run counts as fallen at |roll| or |pitch| ≥ 70°, trunk contact, trunk below 0.15 m, or NaN. It runs in two phases: the maximum reliable speed (MRS) is found first, then `dash_standing`, `dash_standing_payload` and `turn_at_speed` run at it.

| Item | Rule (`docs/v1_2.md`, `docs/FROZEN_SUITES.md`) |
|---|---|
| Gate | at `dash_standing` and in-range stress points: survival < 1, self-collision > 0 s or trunk contact, peak tilt ≥ 70°, torque > 80 % of available for > 0.10 s |
| Ranking (lexicographic, tolerances) | gate → robust speed (0.05 m/s) → MRS (0.1) → degradation (0.02) → dash 100 m time (0.5 s) → hardware load (5 %) → top speed, then CoT |
| 0–100 score (reported, not ranked) | command scenarios: 100·progress·(1 − 0.5·falls/trials)·(0.6·tracking + 0.4·efficiency); dash: 100·completion·(1 − 0.5·falls/trials)·(0.6·speed + 0.25·quality + 0.15·stop); push: 100·survived·(1 − 0.5·falls/trials)·(0.5·e^(−recovery/1 s) + 0.5·e^(−drift/0.5 m)); ×(1 − 0.5·min(1, leg-collision s)) |
| Domain subscores | speed = MRS / 4.0 m/s capped at 1; plus tracking, controllability, stability, efficiency, self-collision, robustness (0.5·robust speed / 2.0 + 0.5·(1 − degradation)) |
| `real` factors | 44 (`envsuite.factors.FACTORS`; `pyproject.toml` still says 30); gates: baseline ≥ 0.9, level pass rate 0.9, combined ≥ 0.8, float32/64 parity |
| Policy input | TorchScript or rsl-rl `.pt` (reads `deploy.yaml`/`agent.yaml` beside it), `.onnx`, a Python file with `make_policy()`, `zero`/`random` baselines |
| Plant | v1.2.3: P50 legs, wheel 14 N·m / 34 rad/s (0b50094); `--suite v1.2.2` keeps the deploy-law plant; scores across versions are not comparable |

Speed blindness (verified): `TERRAIN_SWEEP_VX` tops out at 4.25 m/s (`scenarios_v12.py` l. 110) and `SPEED_REF` = 4.0 (`selection.py`). The chat review of 20 Nov claims more, all unverified here (conv log p. 204–205). It says envsuite v1.2.2 with the leaderboard mispredicted all three checkable boards (10, 13, 17 Nov), and only hybrid_gait's orgsim matched (6.54 m/s, 0 falls). It also says lateral/yaw ranges are ±0.5/±1 against the organisers' ±1.5/±2, runs reset between trials, and "fall" has four definitions across the harnesses (§10 confirms five).

## 7. s2r drive-world bench (`sim2real_bench/`) and its forks

`drive_world_s2r.py` drives a policy round tracks through `copykit/orgsim`, which runs the organiser starter scripts with no reset unless `DARK_ORG_RESET=1`. `gate_s2r.py` uses profiles `nominal,hard` and seeds 0, 1, 2 by default. `bench_std.py` runs suites `quick` (4 cases), `standard`, `stairs`, `evsweep` and `full`, with profile `standard` and seeds 0, 1, 2 by default. `CRIT` requires 0 self-contact steps at any force, hold dwell 1.5 s, regear recovery 4 s, stuck share 0.6, regear share 0.8. Fall: tilt > 70° (`orgsim.TILT_FALL`) or lane exit.

Plant: `--plant p50|legacy` (env `S2R_PLANT`, default `p50`). `s2r_plant.py` uses the P50 legs with gear and wheels at 14 N·m / 34 rad/s absolute. `legacy` is the deploy.yaml law (40/80 N·m, 45 rad/s). Profile `off` keeps the deploy law. Profiles: `off, realistic, standard, nominal, combined, delay_x, hard, organiser, neutral`.

| Profile | act delay ms | act jitter | obs delay ms | other timing |
|---|---|---|---|---|
| `realistic` | 2–10 | ±1 | 1–6 | drop 0.3 % |
| `standard` | 4–14 | ±2 | 2–8 (±2) | drop 1 %, burst 2, loop jitter ±2 ms |
| `nominal` | 0–20 | ±2 | 0–10 | drop 1 % |
| `combined` / `hard` | 2–30 / 0–30 | ±2 / ±4 | 1–12 / 0–20 | drop 1 % / 3 % |
| `delay_x` | 20–45 | ±5 | 10–25 (±4) | drop 4 %, burst 3, loop ±3 ms; all non-timing faults neutral |

Forks: `dark/sf28_full/bench/` (29 Nov) has `drive_world_s2r.py` 70ca7329b212 and `s2r_rollout.py` dae7c05c116b. These are byte-equal in `hybrid_gait_broken_lego_bricks/scripts/bench/` (commit dfea731, 29 Nov), but hybrid_gait's `s2r.py` (f1e28e0f7c60) differs from sf28's (b01c244fe024). hybrid_gait's `scripts/terra/terra.py` (ea6223bdcad9) is identical to `sim2real_bench/terra.py`. The light-matter V2 `s2r_bench/` is the WhatsApp V2 copy with patched `s2r.py`, `s2r_rollout.py` and `drive_world_s2r.py` plus `test_plant.py`; `bench_std.py`, `gate_s2r.py` and `random_tracks.py` are unchanged. The current `sim2real_bench/` differs in every file except `gate_s2r.py` (6c8827f2393d), and it adds `s2r_plant.py`, `terra.py` and `multi_run.py`.

## 8. `isaac-policy-bench`: profiles, actuator law, DeployWrapper, scorecard

CLIs: `scripts/run_policy.py` (one run: `--actuator-law p50|deploy`, default `p50`; `--dash-vx`) and `scripts/bench.py` (four-stage scorecard). The policy must be TorchScript taking 360 or 600 inputs (a multiple of 60) and giving 16 outputs. It is reloaded at every episode reset, which clears any state. `DeployWrapper` exists but is off unless `run.yaml` sets `deploy_wrapper.enabled`. Physics dt is 1 ms with decimation 20. Fall: tilt > 60° or base below 0.15 m (`configs/run.yaml`). Environment presets: `lab_flat`, `amateur_pitch_dry`, `amateur_pitch_wet`, `indoor_marble`; both pitch presets have deformable soil. `run.yaml` expands to 108 episodes over 15 scenarios per profile and seed (before speed clipping). Wheels keep the deploy.yaml DC law (14 N·m, 45 rad/s) under both leg laws, unlike the 34 rad/s used by ops_kit, envsuite 1.2.3 and s2r.

| Profile (`core/perturb.py`) | Timing | Other |
|---|---|---|
| `ideal` | none | none |
| `rpi4` | action delay U(5.5, 8.5) ms, jitter 1.5 ms, dropout 0 | none |
| `nominal` | action delay 0–20 ms, jitter 2 ms; obs delay 0–10 ms; IMU extra 0–5 ms; dropout 1 % (burst ≤ 3); step overrun 0.5 % | gyro noise/bias/walk, 2° tilt, encoder noise and bias, strength 0.85–1.05, kp/kd ±10 %, battery sag 0–10 %, torque lag 0–3 ms, backlash 0–0.5°, damping/friction, ground μ ×0.85–1.10, mass ±1.5 kg, CoM ±0.02 m |
| `rpi4+nominal` | `nominal`, with action delay and jitter replaced by `rpi4` | as `nominal` |
| `one:`, `nomdrop:`, `nomonly:` | one factor, or `nominal` minus or only some of the 28 `GROUPS` | — |

Scorecard (`configs/bench.yaml`; the file calls every threshold "ASSUMPTIONS (mine)"). Environments: dry and wet pitch. Nominal seeds: 12 on MuJoCo, 6 on Isaac; dash seeds 3. A nominal fall rate ≤ 5 % passes and ≤ 20 % warns. A knob's margin (smallest value that falls ÷ nominal range edge) passes at ≥ 1.5 and warns at ≥ 1.0. A gap < 5 mm counts as touching, and a joint within 1° of its limit warns. The README describes the wet preset and battery/heat differently from `environment.yaml` after 841dd7e; the config is in force.

## 9. Wrappers, gates and per-repo testers

| Path | What it is |
|---|---|
| `xfarm/xfarm/evaluate.py`, `safe_eval.py` | thin wrapper over `envsuite.evaluate`; episodes = the suite's seed count (3 for v1.2+). The eval runs in a child process: GL `egl` → `osmesa` → no video. Status `ok`, `no_video`, `partial` (time budget) or `failed`. Train and eval became separate jobs on 4 Nov (b2202e8; conv log p. 183, 188) |
| `xfarm/xfarm/checks.py` (`xfarm check`) | fails on recurrent modules; requires 16 outputs at 50 Hz. Warns when p99 latency on 1 CPU thread (300 iterations) exceeds 5 ms on a laptop, a stand-in for the 20 ms Pi tick that assumes the Pi is about 4× slower. Warns when PPO action std > 0.5. Never fails a training job (conv log p. 57–58) |
| `xfarm/xfarm/orgcheck.py` | runs the organiser `scripts/eval_hs_dhav1w.sh` from a read-only temporary copy. Forward vx extended in 0.5 m/s steps to `vx_max` (deploy.yaml, else 5.0); terrain pass opt-in; 30 min timeout. Unscored |
| `xfarm/xfarm/render.py` (`xfarm render`) | films chosen scenarios on demand and copies the videos to the shared Drive folder; never touches scores (conv log p. 154–155) |
| `ops_kit/bench/` | 78 cases (om_flat 17, om_push 2, om_ramp 8, om_payload 7, ps_push 6, ps_payload 12, ps_terrain 4, ps_yaw 5, ps_friction 3, dash 7, rw 7; `quick` 23, `organiser` 34), each a subprocess of dark sim2sim; outputs `results.csv`/`results.json`/`REPORT.md`, plus `compare.py` |
| `Aux-PPO/tester/controller.py` | reimplementation that "mirrors the OFFICIAL evaluator", but with the DC-motor torque-speed clip: stale since the 6 Dec P50 switch |
| `draco-multi-teacher/tester/check_gate.py` | "Official Gate Verification Inspector": re-checks the envsuite v1.2.1 gate, not an organiser rule |
| `fast_aux/tools/submission_gate.sh` | organiser export check, then the organiser script (flat to 8 m/s plus terrain, one policy object, never reset), then envsuite `farm_speed` and the suite gate |
| `him-policies/tools/bench.sh`, `sim2real-policy/tools/evaluate.sh` | `envsuite run` (default v1.2.1; `--vx-max 3.5`) and `envsuite real`. `setup_envsuite.sh` calls envsuite "the official evaluation suite" and pins environments 6f6b09a8 |
| `final_benchmark_bundle/INSTRUCTIONS.md` | written protocol for two finalists: 7 suites, gates of 0 falls, roll ≤ 35°, pitch ≤ 30°, 0 self-contact, knee ≥ 0.08 m, rolling hip ≤ 0.15 rad; Pi target p99 ≤ 6.0 ms. A plan, not code |

## 10. Cross-harness differences: fall rule and plant

| Harness | Fall | Leg law | Wheel law |
|---|---|---|---|
| Organiser evaluator | alive fraction < 0.95 (tilt ≥ 64.2°) or mean height < 0.1 m | `--actuator-model`, default p50 in dark, `auto` in the organiser kit | DC from deploy.yaml |
| `official_bench_package` (ops_kit) | tilt ≥ 64.2° or z < 0.12 m, immediate | P50 × scaling | DC 14 N·m, 34 rad/s (33–35) |
| envsuite 1.2.3 | tilt ≥ 70°, trunk contact, z < 0.15 m, NaN | P50 | 14 N·m / 34 rad/s |
| s2r / orgsim | tilt > 70° or lane exit | `p50` or `legacy` | 34 rad/s or deploy 45 |
| `isaac-policy-bench` | tilt > 60° or z < 0.15 m | `--actuator-law p50|deploy` | deploy DC 14 N·m / 45 rad/s |

The same policy can therefore fall in one harness and pass in another between 60° and 70° of tilt. The organiser rule is a 70° pitch/roll hardware safety trip (`xTerra_organiser.txt`), and only envsuite and s2r apply it. `KEY_FACTS.md` adds that joint limit, self-collision or fall each fail a run in the organiser's checks. No harness fails a run on joint limits; `isaac-policy-bench` only warns within 1° of a limit.

## 11. Latency figures in this division (REAL / MODEL / RIG)

No D04 harness has the Pi in the loop, so no RIG part reaches any simulated robot here. RIG enters only on the HIL path (D06).

| Source | Figure | Split |
|---|---|---|
| `isaac-policy-bench` `rpi4` | action delay U(5.5, 8.5) ms + 1.5 ms jitter | the range spans REAL Pi policy compute for `final.pt` (p50 5.72–5.85 ms, p99 7.17–7.82, max 8.58; `ops_kit/runs/pi_os_budget/PI_OS_BUDGET_REPORT.md`, D07). REAL Pi non-policy overhead (p50 0.94, p95 1.26 ms) and MODEL CAN write (2 ms) and motor-frame wait are not added separately; the code does not split the lump. RIG 0 |
| `isaac-policy-bench` `nominal`; s2r profiles; `official_bench_package` B1/MEDIUM/HARSH; envsuite timing factors | e.g. 0–20 ms action + 0–10 ms obs; 4–14 + 2–8 ms (`standard`); cmd + obs ≤ 30 ms realistic cap | all MODEL (assumed, not calibrated on the robot). RIG 0 |
| `bench_std.py` | prints the profile's delays | MODEL only; its header states there is no RIG part |
| `xfarm check` | p99 ≤ 5 ms on one laptop thread | laptop compute, not REAL; the Pi factor of about 4× is an assumption |
| `final_benchmark_bundle/INSTRUCTIONS.md` | "~0.129 ms x86 1-thread, ~3–5 ms on Raspberry Pi 4" | claimed, unverified; Pi compute only (no I/O, no MODEL part) |

## 12. Measured vs assumed vs missing

- **Measured for this writeup:** every hash in §2–3, scenario and case counts, the NaN torque output, the 44 factors, the 4.25 m/s sweep top, 96 test functions in `isaac-policy-bench/tests` and 137 in `sim2real-bench/tests` (the README claims about 230 tests).
- **Assumed in code:** all scorecard thresholds in `isaac-policy-bench/configs/bench.yaml`, the xfarm 4× Pi factor, every MODEL delay range, and the envsuite noise levels.
- **Claimed in chat, not checked:** the board mispredictions and the orgsim match (conv log p. 204–205), and "no CI runs physics or checks Pi timing" (p. 205).
- **Missing:** no harness grades the organisers' hidden benchmark. The board-replica gate proposed on 20 Nov (orgsim, 6–8 m/s, no reset) is not present as a named harness. envsuite's `second_sim` is a stub interface check.

## 13. Versions and history

| Date | Event |
|---|---|
| 3–4 Nov | xfarm: `orgcheck` (f6ea98c), safe eval in subprocess, NaN guard (b393bf7), train/eval split (b2202e8) |
| 10–15 Nov | envsuite: `environments` 1.2.2 (5dab05d); `sim2real-bench` initial commit 5ece72f |
| ~ v1.2.1 | 21 scenarios kept, standing-start history, dash scoring changed; own leaderboard (conv log p. 99); board 1 seed → 3 seeds (p. 153) |
| 20 Nov | benchmarking review: envsuite cannot see sprint policies (conv log p. 204–205) |
| 29 Nov | s2r bench forks in `dark/sf28_full/bench/` and hybrid_gait `scripts/bench`, `scripts/terra` (dfea731) |
| 1 Dec | envsuite 44 factors and gates (a6d752f); `envsuite judge` (80a7e12) |
| 3 Dec | FINAL_V3 WhatsApp bundles with `official_bench_package` (`auto` law); ops_kit initial commit (c74c8e0) |
| 5 Dec | ops_kit vendors the bench for HIL (65f9e39), then real plant + creep fix (b55fbe3) |
| 6 Dec | P50 default: dark 2c0aeb7, ops_kit bf6a910, 138 `_actuator.py` copies, root bench edited (NaN); envsuite 1.2.3 (0b50094, 1167c37); isaac 841dd7e; s2r 11e4c18 |

## 14. Consequences

- Use `ops_kit/official_bench_package` or its light-matter V2 twin. Delete or quarantine root `official_bench_package/` and `light-matter/FINAL_V3_ORIG_STAIR_BUNDLE/official_bench_package`; rerun any result produced with them after 6 Dec 08:22.
- Results from the WhatsApp originals and any pre-6 Dec evaluator used the starter DC leg law. Do not compare them with P50 runs; to reproduce one, pass `--actuator-model auto`.
- Do not call `official_bench_package`, envsuite or `check_gate.py` "official" in the report. Only `dark/scripts/` = the organiser kit is organiser-issued.
- envsuite ranks cannot separate policies above about 4 m/s. Judge sprint policies with the organiser script or orgsim-based s2r runs.
- State the fall rule with every result: 60°, 64.2° and 70° are in use. The organiser's rule is 70°, and no harness checks the organiser's joint-limit fail.
- `isaac-policy-bench` wheels still use 45 rad/s. Its speed results are optimistic against the 33–35 rad/s wheel used by the other current harnesses (law details in D01).
- No D04 latency number contains RIG time, so no D04 result understates a policy because of the bench.

## 15. Corrections to D04 membership

| Entry | Problem | Moved to |
|---|---|---|
| `xfarm/nan_guard.py` | training-time NaN/Inf env wrapper that stops training early; it does not gate scoring | D19 |
| `xfarm/kaggle_logs.py` | Kaggle log streaming for farm jobs; no evaluation | D09 |
| `score.py` (conv log p. 5) | `GPU_Runner/paramfarm/kit/score.py`, a retrieval-farm Recall@K scorer, not locomotion | D09 |
| `R/eval/scenarios.csv` | `$R` is a run folder; this is a per-run eval output (conv log p. 140–141) | D05 |
| `energy-dust/benchmarks` | leaderboard data plus a static display site (`benchmarks/site/`); no scoring code | D05 |
| `ops_kit/bench/runs/` | run outputs | D05 |
| `Extreme-S2-S3/verify.py` | checksum and interface smoke test of a shipped policy | D08 |
| `final_benchmark_bundle/candidate_*` | policy folders; only `INSTRUCTIONS.md` is D04 | D19 |
| `_whatsapp_xterra_extract/final_v3_nontrain/` | extract bundle (269 files); its bench copies are stale duplicates (§2, §7) | D17 |

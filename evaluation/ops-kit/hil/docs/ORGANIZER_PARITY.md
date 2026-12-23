# Organiser parity checklist

Maps every hardware claim in `dark/organizer_material/` (and the brief / Aerofreak clarifications it points at) onto a HIL flag, report field, or test. The HIL's job is to cover what their public evaluator omits and what the real robot does.

## Sources

| Path | Role |
|------|------|
| `dark/organizer_material/README.md` | Index into the baseline |
| `dark/xTerra Robotics.pdf` | Challenge brief |
| `dark/README.md` | Starter-kit actuator / stance guidance |
| `dark/xterra_loco/.../dhav1w_constants.py` | Final-eval actuator defaults |
| `dark/scripts/_actuator.py` | Official DC torque-speed law |
| `dark/aerofreak_all.pdf` | Live organiser clarifications |
| `dark/sf28_full/sim/copykit/orgsim.py` | `TILT_FALL = 70°` |
| `imp.txt` | Eval-day notes (surface, RPi 4B, 50 Hz) |

## Checklist

| Claim | Source | HIL |
|-------|--------|-----|
| Policy 50 Hz / 20 ms budget | brief p.4, imp.txt | Real Pi `compute_ms`; report `over_20ms` |
| Onboard = RPi-class | brief p.4 | `onboard.py` on Pi 4B + `hwload` |
| Legs position / wheels velocity | brief p.4 | orgsim + deploy.yaml |
| RC radio (Flysky / Radiomaster) | brief p.4 | `--rc-link` (eval on) |
| Blind sensing (joints + IMU only) | brief p.4 | sensors path; no vision |
| Surface friction is S2R | brief p.4 | `--surface grass\|marble\|...` |
| Payload ≥ 10 kg | brief p.3 | bench cases; `brief.payload_kg` |
| COM ±7 cm xy, +14 cm z | brief p.4 | s2r profile + `brief.com_*` |
| Lateral push 250 N × 0.1 s | brief p.4 | `push_5` / `hip_push_5` |
| Fall cut at 70° pitch/roll | brief p.5 | `orgsim.TILT_FALL`; report `fall_deg` |
| No self-collisions | brief p.3; Aerofreak 11-10 | `SelfCollisionMonitor`; bench hard-fail |
| Standing start | brief p.5 | `--settle-s 3` under eval |
| Open-ground HW eval | brief p.5 | eval default `--surface grass` |
| Final eval uses dhav1w_constants | Aerofreak 11-18 | `--constants check`; report `constants` |
| Official DC endpoints 40/80/14, 19.03/9.52/45 | dhav1w_constants | `--drive-model official` |
| Measured P50 leg curve | Aerofreak 11-21 | `--drive-model p50` (default) |
| Motors derate on HW | Aerofreak; curves.yaml | `--drive-model derated`, `--thermal-derate` |
| Wheel model not available | Aerofreak 12-02 | `--wheel-model official\|derated`; 45 rad/s flagged PLACEHOLDER |
| Braking = flip motoring (or theory) | Aerofreak 11-29 / 12-02 | `--brake-model mirror\|plateau\|brk60` |
| Joint-limit kp derate on HW, not in his sim | Aerofreak 11-10 / 11-18 | `--kp-derate` (always monitored) |
| Actuator cannot hold peak long | Aerofreak 11-30 | `--thermal-derate` |
| Actuation delay ~ training model | mk9 LAG_PROBS | `--act-lag-ms` / `--act-lag-mode` |
| Per-step act jitter | s2r.py nominal 2 ms | `--act-jitter-ms` |
| Evaluator CRR 0.116 (grass) | mk9/constants.py | `--crr` (eval default 0.116) |
| 25° ramp start-up fails | Aerofreak review of this policy | cases `ramp25_stand`, `ramp25_hold`; suite `organizer` |
| Slope as the robot feels it | 5 Dec audit | gravity tilts over the floor, the body is not pitched, the IMU quaternion carries the slope (`sensors.imu_quat`), grip floor 1.3 × tan(slope); a standstill is judged by distance crept (0.25 m) |
| Rolling ceiling 3.44 m/s | dark/README.md | `brief.rolling_ceiling_mps` |
| COT = positive mech work / (m g d) | brief p.5; bench_std | scored by `bench_std.score` on dash logs |

## Flags (s2r_hil.py)

```bash
--realism eval \
  --drive-model p50|official|derated \
  --wheel-model official|derated \
  --brake-model mirror|plateau|brk60 \
  --constants check \
  --crr 0.116 \
  --act-lag-ms 20 --act-jitter-ms 2 \
  --kp-derate --thermal-derate \
  --ramp-deg 25          # or use cases ramp25_*
```

## Organiser payload draw

The organiser payload / push draw is applied by **`hil.py`** (`--organiser-payload on`) through
`world_events` + cockpit `organiser_events`. The legacy std-2 `s2r_hil.py bench` path does **not** apply it
unless you opt in the same way. Case-owned payload/push under rob/om/ob always wins over `--without`.

## Official hardware-readiness cut

`ob-realistic` is the hardware-readiness cut from `official_bench_package/hardware_filter.py` (plus `pi_nominal`
on the rig; B1 tags are dropped). Prefer:

```bash
.mujoco-venv/bin/python ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite ob-realistic --gate off --pi 10.42.0.2
```

## Real-Pi A/B (run from Terminal.app, not Cursor's shell)

```bash
# on the Pi
python ops_kit/hil/onboard.py --policy dark/submission/final.pt --listen 0.0.0.0

# preferred: combined front end
.mujoco-venv/bin/python ops_kit/hil/hil.py bench --policy dark/submission/final.pt \
  --suite stage1_smoke --seeds 0 --gate off --pi 10.42.0.2

# legacy std-2 entry point (still works)
.mujoco-venv/bin/python ops_kit/hil/s2r_hil.py bench --policy dark/submission/final.pt \
  --suite organizer --profiles standard --seeds 0 --realism eval --pi 10.42.0.2
```

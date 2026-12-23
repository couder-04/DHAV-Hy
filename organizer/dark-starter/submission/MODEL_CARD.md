# Model card: supervised four-expert composite (`final.pt`)

Team 5709, end-term submission. Policy name: `BT2_20_R6_CBF_WIN35_WTX`.

One TorchScript file, run at 50 Hz on proprioception only. Input: the last 6 frames of joint
positions and velocities, gyroscope, gravity vector, last action, velocity command and base-pose command (360 values,
term-major as in `deploy.yaml`). Output: 16 targets, 12 leg joint positions and 4 wheel
velocities. No camera, LiDAR or height scan. `reset()` clears the internal state.

## Files

| File | SHA-256 | Contents |
|---|---|---|
| `final.pt` | `b66ab62864bcc4ee3f1f3ddfca85a9666c70b0490804bcc6a7215b9185b50a31` | TorchScript policy, debug records removed |
| `final_weights.pt` | `2164d8855ca885d8b7864566e38ffa5f92c3ed9a140fd515bf8e8c1bfdb8b2f8` | `state_dict` of `final.pt` (162 tensors) |
| `deploy.yaml` | `8867dea0d761b28423645a0979467cd941408219bd0ca51238944ff7da6ecd9f` | Observation layout, gains, scales, clips; `policy_state` written from `final.pt` |
| `agent.yaml` | `ac61372d5ab4c01e82c0276fec8837df6796f4bd31b73d1e7352a4647c72fc94` | PPO configuration of the final HIGH training stage |

The same `final.pt` is at the repository root.

## What it is

A supervisor selects among four trained experts by commanded and estimated speed: ROLL
(rolling), CLIMB (slopes), MID (gallop) and HIGH (sprint). It cross-fades between them over
0.2-0.8 s, holds the heading by correcting the gyroscope's slow bias, and applies a
self-collision barrier that looks 30 ms ahead. A second copy of HIGH for a heavy-payload mode and
four further options are stored but switched off.

## Measured results

Organisers' MuJoCo engine (P50 leg-motor model, wheel limit 33-35 rad/s;
`logs/eval/mujoco_matched_audit/`):

- 100 m dash, 18 runs (3 wheel limits x commands 4/7/11 m/s x 2 worlds): no fall;
  mean 28.3 / 22.5 / 18.5 s at 4 / 7 / 11 m/s (16.2-21.2 s at 11 m/s);
- payload, 40 runs (7, 10, 12 kg, shifted centre of mass): no fall, no self-contact;
- bench, 3 x 86 scenarios: 215 / 258 passed, 15 falls, 20 runs with self-contact;
- known weaknesses: 250 N pushes at the rear-left hip (6 of 6 fell); sideways drift without
  a steering command (mean 11.9 m over 100 m); brief self-contact in some randomised worlds.

Isaac Sim, rigid ground, 35 rad/s wheel limit (`logs/eval/isaac_sim/win35_w35_dash_*`):
dry, wet and marble dashes in 18.6-19.0 s, no fall, no self-contact. With the soft ground
models (`bt2_cbf_win35_*`) two of three runs had a brief self-contact.

Timing: about 1.2 ms per call at the median (1.5-1.9 ms mean) on one x86 CPU thread.

## Reproduce

```bash
bash runners/reproduce_final.sh   # rebuilds final.pt and deploy.yaml from checkpoints/ and configs/
```

The rebuild gives identical weights (162 tensors), settings (270) and actions (difference 0.0).
Full details: `README_SUBMISSION.md` and `report/5709_technical_report.pdf`.

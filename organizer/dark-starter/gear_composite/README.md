# Gear-composite policy: how it is built

`submission/` holds the released policy. It is the same as the repo's top-level `submission/`. Read
`submission/MODEL_CARD.md` first: it covers what the policy does, its interface, results and limits.

This folder holds the minimum code needed to rebuild that policy. It is not the full research history.

## How the policy is put together

Five networks are trained separately with PPO in the reference physics, each for its own regime:
- rolling, below about 3 m/s
- mid-speed, about 3–8 m/s
- high-speed gallop, above about 8 m/s (fine-tuned from 2.5 m/s for low launch lean and straight tracking)
- lateral and turning
- stairs

Deterministic wrapper modules then combine them into one TorchScript file. Each wrapper wraps the previous file,
so the result is a single stateful module that needs nothing at run time. In build order:

| step | wrapper | what it does |
|---|---|---|
| 1 | `gear_switch_lazy_v4.py` | rolling ↔ mid-speed hand-over with cross-fade; speed-gates braking downshift (`|vh| < 3.2 m/s`) |
| 1 | `gear_rough_rlat_v3.py` | mid-speed ↔ high-speed hand-over using high-pass lateral disturbance (`r_lat_ema`), post-rough lockout (2.5 s smooth & `vh >= 3.8 m/s`), and speed-gated upshift |
| 2 | `lat_sw_lazy_v5.py`, `smooth_deploy.py` | hands over to the lateral network for sideways and turning commands (tighter forward-turn speed gate `<= 1.2 m/s`); smooths the command |
| 3 | `guard2_v2.py` | smooth braking deceleration (`dec=6`) without mid-hold freeze |
| 4 | `build_yaw3_v3.py` (+ `yawkit3_v3.py`) | heading hold and IMU tilt calibration with braking-safe yaw-rate cap (`min(|vx|, v_ref)`) and braking integral decay |
| 5 | `payload_cap.py`, `pitch_ff.py`, `push_step2_v3.py` | speed cap with a heavy payload, pitch feed-forward, velocity-gated (`|vh| < 0.8 m/s`) sideways recovery step after a push |
| 6 | `build_stairs_v3.py` (+ `stair_router_v3.py`) | speed-gated (`|v_est| < 2.2 m/s`) stair routing and steady-command-gated low-speed walk (immediate on steep slopes `>= 9°`) |
| 7 | `launch_pulse5_v6.py` | launch assist from standstill (capped at 6.2 m/s when `cmd < 7` to prevent sub-7 gallop bursts); feeds learned speed estimate `vh` to inner wrappers |
| 8 | `hold_wrap7.py`, `downshift_cap_rlat.py` | holds position on slopes at zero command; `r_lat_ema`-driven 1.5 s speed cap after a rough downshift |
| 9 | `tsscrub.py` | removes build metadata (source paths) from the archive and checks the outputs are bit-identical |

## Layout

```
submission/                      final.pt, final_weights.pt, deploy.yaml, agent.yaml, MODEL_CARD.md
scripts/build/
  build_composite.sh             the full build: NETS_DIR (roll/ mid/ highspeed/ lateral/ stairs/) -> final.pt
  export_tcn.py, tcn_graft.py    high-speed checkpoint -> TorchScript (checks against the training actor)
  mirror_avg.py                  history wrapper used for the rolling and mid-speed networks
  tsscrub.py                     strips build metadata; optional private replacement table via SCRUB_TSV
  export_submission.py           final.pt -> final_weights.pt + yamls, with a reload-parity check
scripts/wrappers/                the wrapper modules listed above
scripts/training/
  train_highspeed.sh             the exact fine-tune that produced the released high-speed network
  launch_run.sh                  runs one training job in its own work copy (config file + env overrides)
  args_H18.txt                   base config of the high-speed network
  REAL_env.txt                   domain-randomisation settings (delays, payload, CoM, contact softness, ...)
  code/                          trainer entry points and helpers
scripts/eval/
  gate6_s2r_launch.py            launch-symmetry and sim-to-real stress test
  screen.sh                      the evaluation behind the model-card numbers
```

## Rebuild

1. **Train or fine-tune the high-speed network.** Run `ROOT=<training root> scripts/training/train_highspeed.sh`.
   Check that the final action std is below 0.30. The released network has 0.230.
2. **Export it.** `python scripts/build/export_tcn.py model_199.pt nets/highspeed --deploy_yaml <its deploy.yaml>`.
3. **Build.** `PY=python3 bash scripts/build/build_composite.sh nets out`.
   Rebuilding from the same networks gives a `final.pt` whose 231 tensors are identical to the released ones, with
   output difference 0.0 over 200 steps. The file hash differs only because of zip timestamps.
4. **Package.** `python scripts/build/export_submission.py out submission --agent submission/agent.yaml`
5. **Evaluate.** `ROOT=<harness root> bash scripts/eval/screen.sh <tag>` repeats the model-card tests.

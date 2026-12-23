# Scripts: how `submission/model.pt` (combined_v1) was built

`model.pt` combines two networks behind a router:

* **Base** (below ~3.2 m/s): our robust base network inside the merged_v3 router, with merged_v3's own sprint disabled.
  It was trained with the code in `mk9/`.
* **Fast** (above ~3.2 m/s): the team's hybrid-gait stack, a compiled TorchScript with rolling / mid-speed trot / gallop
  gears. Only its trot is used; the command is capped at 7.9 m/s. Its training code is not part of this repository.

| file | what it is |
|---|---|
| `merged/combo.py` | **the combined policy**: runs both networks every step; slices the fast network's 6-frame view out of the 10-frame observation; damping compensation for the base (deploy gains are the fast network's); each network sees its own raw last actions; the hand-over / hand-back logic (arming, braking-finished hand-back, stop-first on reverse, payload block); `build()` makes `model.pt` |
| `merged/combo_configure.py` | change the router parameters inside `model.pt` without rebuilding: `--show`, `--set NAME=VALUE`, `--fast off` (base-only backup), `--base_set`, hardware descriptor |
| `merged/router.py`, `kd_shim.py`, `mirror_alt.py`, `configure.py` | the merged_v3 router (base + sprint) that `combo.py` wraps; `configure.py` edits it |
| `mk9/constants.py` | every number of the base training: observation layout, network sizes, PPO hyperparameters, domain randomisation and **all reward weights**, each with the reason |
| `mk9/env.py` | MJX (JAX) training environment: commands, pushes, motor law and derating, delays, terrain, and **every reward term** (the `r[...]` dictionary inside `_step_one`) |
| `mk9/model.py`, `ppo.py`, `train.py` | networks (history estimator, actor, critic, mirror averaging, exported `DeployPolicy`), PPO update, training loop |
| `mk9/stepgait.py`, `terrain.py`, `mjx_model.py`, `distill.py` | stepping reference, terrain, MJX model, DAgger distillation (merged_v3's sprint seed) |
| `mk9/export_release.py`, `set_hardware.py`, `selftest.py`, `reward_check.py` | export, hardware descriptor, consistency tests, reward-scale check |
| `configs/*.json` | the base and sprint training stages (lineage in `docs/reward_final.md`) |
| `validation/gate_check.py` | the 314 deployability checks (organiser review criteria) |
| `deploy/pi_benchmark.py` | **time `model.pt` on the robot's own computer** (Raspberry Pi class): median / p99 per call |
| `../docs/reward_final.md` | the full reward-function history and equations (MK6 / MK7 → merged policy) |

## Rebuild `model.pt`

You need the merged_v3 router file and the fast network file.

```bash
python scripts/merged/combo.py merged_v3_policy.pt fast_network.pt model.pt
python scripts/merged/combo_configure.py model.pt model.pt --set PL_MAX=3.0
```

## Check on the robot computer

```bash
python3 scripts/deploy/pi_benchmark.py submission/model.pt          # p99 should be <= ~10-12 ms
python scripts/merged/combo_configure.py submission/model.pt base_only.pt --fast off   # backup without the fast network
```

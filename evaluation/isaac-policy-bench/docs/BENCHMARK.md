# Policy benchmark (any policy with the deploy.yaml interface)

One command evaluates a policy under the same realistic conditions as every other policy, and writes a scorecard.

```
# Isaac Sim (the physics under test), on the Vast instance:
bash vast/push.sh                                          # from the laptop (SSH_HOST / SSH_PORT set)
bash vast/bench.sh assets/policies/mypolicy mypolicy        # on the instance; add --plan first to see job count and time
bash vast/pull.sh                                          # back on the laptop
python scripts/bench.py --policy assets/policies/mypolicy --name mypolicy --backend isaac --stages hardware,report

# MuJoCo reference (fast, parallel, laptop only):
python scripts/bench.py --policy assets/policies/mypolicy --name mypolicy --backend mujoco --workers 8
python scripts/bench_report.py --compare results/bench/a/isaac results/bench/b/isaac
```

A "policy" is a stateful TorchScript file: 360 observations in (6 frames x 60, layout in `assets/deploy.yaml`), 16 actions out,
state reset when the last-action frame is all zeros. Anything else needs an adapter in `core/policy.py` and `core/obs.py`.
The robot is the DHAV-1W; the policy file is the only thing that changes. Results never overwrite each other (`results/bench/<name>/<backend>/`).
Each policy lives in its own folder `assets/policies/<name>/` (SHA-256 in each scorecard).

## Stages
| stage | what it does | answers |
|---|---|---|
| intake | loads the file, checks output shape, finiteness, determinism after reset | "can this even be benchmarked?" |
| realistic | each environment preset (dry pitch, wet pitch: uneven ground, friction field, soft ground, mud, air drag, slip friction, battery, motor heat), speeds 2/5/9 m/s and the 100 m dash, ideal hardware vs N nominal hardware draws | fall rates, speed, dash time |
| attribution | for each nominal-profile failure: re-run it with one parameter group at a time removed (and only that group kept) | **which parameter caused this fall** |
| sweep | one knob at a time, all others ideal, a ladder of values past the authors' nominal range | **at what value does each knob make it fall; margin = value / the authors' range edge** |
| hardware | smallest gap between non-adjacent parts (self-contact), moving-part overlaps, joints at their limits | things a fall count does not show |
| report | scorecard.md / scorecard.json with PASS / WARN / FAIL per environment | one page per policy |

## Honest limits
* Thresholds in `configs/bench.yaml` are mine. Environment magnitudes are mostly assumptions (see `docs/ENVIRONMENT_EVIDENCE.md`).
* The nominal profile is the policy authors' own hardware-class estimate, not a measurement of your robot.
* Isaac runs ~4.5 s of wall time per simulated second. The full suite on Isaac is hours; use `--plan` and `--sweep-keys` to size it.
  MuJoCo is the cheap reference. A policy that passes in MuJoCo and fails in Isaac (or the reverse) is itself a finding.
* Self-contact is a distance check against simplified collision shapes (Isaac's self-collision stays OFF so the physics is not changed).
* Not modelled: see the "what else can be modelled" list (actuator backlash, timing jitter beyond the delay model, tyre compliance ...).
* No solver is tuned to make any policy pass.

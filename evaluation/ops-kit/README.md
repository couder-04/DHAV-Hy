# ops_kit: Pi 4 sims, robust benchmark, Isaac Sim on vast.ai, reward fixes

Made 1 Dec 2026 for the xTerra DHAV-Hy challenge. Nothing in `dark/` (the official fork) or any other repo was
modified: everything lives in this folder.

| folder | task | start here |
|---|---|---|
| `rpi4/` | 1. Headless Raspberry Pi 4 (server OS) runs MuJoCo; the Mac is the monitor (browser over SSH) | `rpi4/README.md` |
| `hil/` | 1b. Combined HIL (`hil.py` bench / cockpit / runtime); Pi as onboard computer only | `hil/HIL_CMDS.md`, `hil/README.md` |
| `bench/` | 2. Benchmark environments and cases (organiser-mirror + problem-statement conditions + 100 m dash) | below |
| `isaac/` | 3. Isaac Sim on vast.ai: setup, cross-engine sim2real check, watch on demand from the Mac | `isaac/README.md` |
| `rewards/` | 4. Reward breakdown, conflicts, resolved configuration, drop-in reward code | `rewards/REWARD_ANALYSIS.md` |

## Benchmark (task 2)
78 scenarios in `bench/cases.py`, run through the **organisers' own MuJoCo sim2sim** (`dark/scripts`), so the numbers
use their observation contract, DC-motor law, fall rule and self-contact probe:

- **om_*** (34): mirror of the hidden eval as it appears in their reports. Flat sweep vx −1…+11, vy and wz,
  150 N push at 5 m/s, **15° and 25° ramps** (standstill, +6, +11, −1; robot spawned on the slope), **10 kg at CoM
  (+5, +5, +10) cm** at vx 0…9.
- **ps_*** (30): problem-statement conditions. 250 N × 0.1 s lateral push (standing, 3 and 6 m/s), 10 kg at the
  CoM extremes (±7, ±7, +14) cm, μ 0.4/0.6/1.0, 5 and 10 cm uneven ground, yaw at 3, 6 m/s and full stick.
- **dash_*** (7): 100 m from standing at full stick, 11 and 6 m/s; with μ 0.5, 10 kg (two CoMs), and uneven ground.
- **rw_*** (7): downhill, cross-slope, 15° with 10 kg, μ 0.3 at full stick, stairs.

`run_case.py` adds what the organisers' CLI lacks: ramps with surface-aligned spawn, floor friction (MuJoCo geom
priority), payload with an x/y/z CoM offset, and live frames for the browser viewer.

```bash
cd ~/code_playground/interiit_26/xTerra/ops_kit/bench
source ../../.mujoco-venv/bin/activate          # any env with mujoco, torch, numpy, pyyaml (+ imageio for --video)
python suite.py --policy ../../dark/submission/final.pt --dark ../../dark --cases quick --workers 6
python suite.py --policy ../../dark/submission/final.pt --dark ../../dark --cases all --workers 6   # ~78 runs
bash test_recent.sh                              # 5 recent policies, incl. the 30 Nov submission from git; then compare
python compare.py runs/A runs/B                  # case-by-case, regressions marked !!
```
Each run writes `REPORT.md` with falls, self-contact rows, near misses (< 3 cm), the speed curve (it flags
commands whose speed drops below a lower command's), ramps, payload, pushes, yaw, friction and 100 m times, plus
`results.csv/json` and the organisers' `metrics.json` per case.

## Status of what was run
My workspace has no MuJoCo or torch and no internet access to install them, so **no simulation was executed
here**. The scoring and reporting code was tested on synthetic results, the scene builder was run against the
real robot model, and the viewer server was exercised end to end. The first real run is yours:
`python suite.py ... --cases quick` (about 10 minutes on the Mac with 6 workers) shows immediately whether the
wrapper and sim2sim agree. The Isaac scripts are written against Isaac Sim 5.1 / Isaac Lab 2.3.2 and will first
run on the rented GPU.

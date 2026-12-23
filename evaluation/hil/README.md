# HIL

Hardware-in-the-loop bench for xTerra policies. This checkout is everything required to score a `final.pt` on a separate machine: scenarios, physical factor sets, metrics, the drive world, the official bench, the robot model, and the onboard loop.

Two machines, same bench:

1. **Linux first.** One computer runs both the body (MuJoCo) and the brain (the policy) over loopback. This answers “does the policy survive the cases?”
2. **Raspberry Pi 4 second.** The Pi runs only `onboard.py`. The Linux machine keeps the body and talks to the Pi over the LAN. Pi compute time is the number that matches the robot.

`mjpython` is macOS-only. On Linux every command is `python`.

## What is in this repo

| Path | Role |
|---|---|
| `ops_kit/hil/` | Runner (`hil.py`, `onboard.py`, `body.py`, `s2r_hil.py`), metrics, gates, factor registry |
| `ops_kit/hil/docs/PART_A_SELECT_TEST_CASES.md` | Which cases are in each stage |
| `ops_kit/hil/docs/PART_B_PHYSICAL_FACTOR_SETS.md` | Friction, payload, voltage, motor, delay factors |
| `ops_kit/bench/` | Organiser-style cases and the score mirror |
| `ops_kit/official_bench_package/` | Official edge / stress scenarios (`ob/*`) |
| `ops_kit/rpi4/` | Pi setup, `push_to_pi.sh`, latency check |
| `sim2real_bench/` | Drive world: tracks, profiles, `bench_std` / `gate_s2r` scoring |
| `sim2real_env/` | Evaluator sweep and the 10 random tracks |
| `sim2real-bench/` | envsuite scenarios (`es/*`) |
| `dark/scripts/` | Onboard observation contract (`sim2sim_mujoco_dhav1w.py`) |
| `dark/xterra_loco/mjlab/assets/dhav1w/` | Robot MJCF and meshes (own license, see below) |
| `dark/sf28_full/sim/` | Measured actuator curve used by the drive world |
| `policies/dhav_hy_rarl/` | MODEL_A and MODEL_B (`final.pt` + `deploy.yaml`) |
| `dark/submission/` | Reference submission policy |

Reports land in `ops_kit/runs/` (gitignored).

## Policies

| Name | Path |
|---|---|
| MODEL_A (primary) | `policies/dhav_hy_rarl/MODEL_A/final.pt` |
| MODEL_B | `policies/dhav_hy_rarl/MODEL_B/final.pt` |
| submission | `dark/submission/final.pt` |

Each directory has the matching `deploy.yaml`. Drop another policy in `policies/<name>/` the same way (`final.pt` next to `deploy.yaml`). Notes on A and B: `policies/dhav_hy_rarl/README.txt`.

## Linux setup

Python 3.10–3.13, a venv, CPU PyTorch (do not install the CUDA wheel for this bench):

```bash
cd hil
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
source env.sh
python -c "import mujoco, torch, yaml, scipy; print('ok', torch.__version__)"
```

Headless servers stay on `MUJOCO_GL=egl` (set by `env.sh`). A desktop session that should open the viewer:

```bash
export MUJOCO_GL=glfw
```

## See the cases and factors

```bash
source env.sh
python ops_kit/hil/hil.py list
python ops_kit/hil/hil.py factors --world drive
```

`list` prints every suite. The ordered ladder for a new policy is **250** drive-world jobs (1 seed × the factor sets) plus the official pack on stage 7:

| Suite | N | What it is |
|---|---:|---|
| `stage1_smoke` | 8 | Cable-alive: hold, dash, push, slip, rough |
| `stage2_core` | 15 | Pitch, stairs, ramps, turns |
| `stage3_command` | 39 | Evaluator command sweep + gate-only cases |
| `stage4_plant` | 63 | Battery cases + robustness (payload, friction, push) |
| `stage5_tracks` | 15 | 10 random tracks + terra |
| `stage6_gate6` | 32 | Gate-6 pins |
| `stage7_organiser` | 78 | Organiser scenes |
| `ob-edges` / `ob-realistic` | 34 / 25 | Official bench (separate backend) |
| `everything` | 260 | Full drive catalog before the 10 duplicate drops |
| `ladder` | 250 | The cleaned stage sum |

Other names from `list` (`quick`, `standard`, `stairs`, `full`, `es`, `g6`, `om-*`, `terra`, …) are slices of the same catalogs. Part A is membership. Part B is the physical factors applied on top (`--with`, `--without`, `--realism`, `--profile`). Day-to-day flags: `ops_kit/hil/HIL_CMDS.md`. Setup detail: `ops_kit/hil/docs/HIL_SETUP.md`.

## 1. Linux loopback

The brain and the body are the same code as the Pi rig. The socket is `127.0.0.1` instead of the Pi. **CPU time on this machine is not the Pi’s compute.** Read pass/fail and the motion metrics here. Read `compute_ms` only after the same run on the Pi 4.

One case (`hold_5`):

```bash
source env.sh
export POLICY=policies/dhav_hy_rarl/MODEL_A/final.pt
bash scripts/local_smoke.sh
```

Or by hand (leave the first process running):

```bash
source env.sh
export POLICY=policies/dhav_hy_rarl/MODEL_A/final.pt
python ops_kit/hil/onboard.py --policy "$POLICY" --listen 127.0.0.1 \
  --sensor-port 47010 --target-port 47011 --js none --log '' &
python ops_kit/hil/hil.py run --policy "$POLICY" --case hold_5 --profile off \
  --pi 127.0.0.1 --sensor-port 47010 --target-port 47011
```

Score the ladder. Stop on FAIL. `RERUN NEEDED` means the bench itself disturbed the run, not that the policy failed. Repeat with `MODEL_B` by changing `POLICY`.

```bash
source env.sh
export POLICY=policies/dhav_hy_rarl/MODEL_A/final.pt
python ops_kit/hil/onboard.py --policy "$POLICY" --listen 127.0.0.1 \
  --sensor-port 47010 --target-port 47011 --js none --log '' &

HIL="python ops_kit/hil/hil.py bench --policy $POLICY --seeds 0 --pi 127.0.0.1 --sensor-port 47010 --target-port 47011"
$HIL --suite stage1_smoke --batch 1
$HIL --suite stage2_core --batch 2
$HIL --suite stage3_command --batch 3
$HIL --suite stage4_plant --batch 4
$HIL --suite stage5_tracks --batch 4
$HIL --suite stage6_gate6 --batch 5
$HIL --suite stage7_organiser --batch 5 --require-ob 1 --ob-pick pi_nominal
```

Verdicts are in `ops_kit/runs/hil_bench/<stem>.md` and `.json`. The process exit code stays 0; read the report.

A window, when `MUJOCO_GL=glfw` and a display is available:

```bash
python ops_kit/hil/hil.py run --policy "$POLICY" --case hold_5 --pi 127.0.0.1 \
  --sensor-port 47010 --target-port 47011 --view
```

## 2. Raspberry Pi 4

Put the Pi and the Linux machine on the same LAN. Ports are `47010` (sensors, Pi listens) and `47011` (targets). Stop any `xterra-live` service before a scored run so extra processes are not in the loop.

From the Linux machine, copy the tree and the policy (set the user and address):

```bash
export PI_HOST=ubuntu@10.42.0.2
bash ops_kit/rpi4/push_to_pi.sh policies/dhav_hy_rarl/MODEL_A/final.pt
```

On the Pi, once:

```bash
bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh
```

That venv installs the **CPU** torch wheel. Keep **1** torch thread. `+cu*` wheels on a Pi 4 can SIGILL above 1 thread, and they are not the robot’s timing.

Each scored session, on the Pi:

```bash
. ~/.xterra_env
cd ~/xterra
sudo systemctl stop xterra-live || true
pkill -f onboard.py || true
python ops_kit/hil/hil.py runtime pi policies/dhav_hy_rarl/MODEL_A/final.pt \
  --with load_sim --threads-sweep 1,2,4
python ops_kit/hil/onboard.py --policy ~/xterra/policies/dhav_hy_rarl/MODEL_A/final.pt \
  --listen 0.0.0.0
```

`runtime pi` should show p99 under 12 ms before a gated bench. Then on the Linux machine, same ladder as above with the Pi address (onboard must already be listening):

```bash
source env.sh
export POLICY=policies/dhav_hy_rarl/MODEL_A/final.pt
HIL="python ops_kit/hil/hil.py bench --policy $POLICY --seeds 0 --pi 10.42.0.2 --gate stage1_smoke"
$HIL --suite stage1_smoke --batch 1
# stage2_core … stage7_organiser, same flags as the loopback ladder
```

SSH and the first-time key: `ops_kit/rpi4/mac_setup_pi.sh` (works from Linux too). Full command sheet: `ops_kit/hil/docs/RPI4_COMMANDS.md`.

## How to read a latency line

Every run splits the delay that reached the simulated robot:

- **REAL** — measured on the computer running `onboard.py`, and the robot has it too: policy compute, wake-up and I/O.
- **MODEL** — robot hardware this bench assumes until it is calibrated on the robot: CAN write (`--bus-delay-ms`, 2 ms), motor-controller cycle, wait for the next 5 ms motor frame, a fixed delay, the profile’s sensor age.
- **RIG** — only this bench has it: the Ethernet hop and the body machine’s scheduling. If any RIG time was applied to the simulated robot, the run understates the policy and has to be rerun before the policy is judged.

On the Linux loopback the “Pi” side is this CPU, so REAL is not a Pi 4 number. On the Pi 4 run, REAL is the robot’s compute.

## Tests

```bash
source env.sh
python -m pytest ops_kit/hil/tests/test_catalog.py ops_kit/hil/tests/test_catalog_stages.py ops_kit/hil/tests/test_wire.py -q
```

The full `ops_kit/hil/tests` folder is included. A few tests start `onboard.py` and a short physics case; they need torch and the submission policy at `dark/submission/final.pt`.

## License

Code in this repo is Apache-2.0 (`LICENSE`).

The DHAV-Hy robot description under `dark/xterra_loco/mjlab/assets/dhav1w/` (and the copy under `ops_kit/official_bench_package/vendor_dark_main/`) is **not** Apache-2.0. It is covered by `dark/xterra_loco/mjlab/assets/dhav1w/LICENSE`: Inter IIT Tech Meet 15.0 and non-commercial research only. This repository is private for that reason.

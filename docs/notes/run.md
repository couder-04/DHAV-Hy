# MuJoCo viewer — Part B & C

From `submit/code` (or `cd` there first):

```bash
cd /Users/par_04/code_playground/interiit_26/xTerra/submit/code
source ../../go1_velocity_rl/.venv/bin/activate
export PYTHONPATH="$(pwd)"

# one-time, if mujoco_menagerie is missing
ln -sfn ../../go1_velocity_rl/mujoco_menagerie mujoco_menagerie
```

On macOS use `mjpython` (not `python`) so the viewer opens. After activating the venv, `mjpython` is on PATH.

## Part B — legged Go1

```bash
mjpython scripts/play.py \
  --model ../policies/part_b/go1_ppo.zip \
  --stats ../policies/part_b/vecnormalize.pkl

mjpython scripts/play.py \
  --model ../policies/part_b/go1_ppo.zip \
  --stats ../policies/part_b/vecnormalize.pkl \
  --push --seconds 18
```

## Part C — wheeled Go1

```bash
mjpython scripts/play_wheeled.py \
  --model ../policies/part_c/go1_wheeled_ppo.zip \
  --stats ../policies/part_c/vecnormalize_wheeled.pkl \
  --vx 1.2 --seconds 18
```

---

## Unified slip-aware PPO (prototype)

One hybrid policy (12 leg offsets + 4 wheel velocities): **roll / step / slip recovery / safe speed** — not separate mode nets.

**Reward:** `R = w1 Rvel + w2 Rstab + w3 Rtraction + w4 Renergy + w5 Rsmooth` (+ dash-phase bonus).

**Stack:** unified PPO + CTS student + velocity curriculum + COT/traction + actuator-aware DR.

Config: `../config/unified_slip_train_config.json`  
Env: `go1rl/unified_slip_env.py` · CTS: `go1rl/cts.py`

### 1. Setup (same as above)

```bash
cd /Users/par_04/code_playground/interiit_26/xTerra/submit/code
source ../../go1_velocity_rl/.venv/bin/activate
export PYTHONPATH="$(pwd)"
ln -sfn ../../go1_velocity_rl/mujoco_menagerie mujoco_menagerie
```

### 2. Train

```bash
# Smoke only — verifies the pipeline (~5k steps). Policy will NOT roll yet.
python scripts/train_unified_slip.py --smoke --out artifacts_unified_slip

# Real local train (usable forward tracking; dash needs the late curriculum stages)
python scripts/train_unified_slip.py \
  --timesteps 300000 --n-envs 2 \
  --curriculum --domain-rand --cts \
  --out artifacts_unified_slip

# Longer / harder (pushes + full flags)
python scripts/train_unified_slip.py \
  --timesteps 500000 --n-envs 2 \
  --curriculum --domain-rand --cts --train-push \
  --out artifacts_unified_slip
```

Artifacts written under `artifacts_unified_slip/`:

- `unified_slip_student.zip` — deploy this
- `vecnormalize_student.pkl`
- `unified_slip_teacher.zip` (CTS privileged teacher; play uses the student)

### 3. Why is speed so low?

Arrow keys / `--vx` set the **command**. The network only tracks speeds it has learned.

| Checkpoint | What you’ll see |
|---|---|
| `--smoke` (~5k steps) | Stands upright, barely moves (`speed ≈ 0.02`) even if cmd is 0.6 |
| ~300k+ with `--curriculum` | Starts tracking mid-range `vx` (~0.4–1.0) |
| Late curriculum (≥1.5–2.0 m/s band) | Dash-ish commands can work (still pre–Tao-scale; actuator envelope caps torque) |

If the robot is frozen after a smoke run, **train longer** — do not keep raising `--vx` alone.

### 4. Play in MuJoCo

```bash
# Default: keyboard teleop of the velocity command (runs until you close the window)
mjpython scripts/play_unified_slip.py \
  --model artifacts_unified_slip/unified_slip_student.zip \
  --stats artifacts_unified_slip/vecnormalize_student.pkl \
  --vx 0.6

# Fixed-time demo with low friction + one auto push
mjpython scripts/play_unified_slip.py \
  --model artifacts_unified_slip/unified_slip_student.zip \
  --stats artifacts_unified_slip/vecnormalize_student.pkl \
  --vx 0.8 --yaw 0.2 --low-mu --push --seconds 20
```

**Speed / yaw from the CLI**

| Flag | Meaning | Examples |
|---|---|---|
| `--vx` | Initial forward command (m/s) | `0.4` crawl · `0.8` roll · `1.5` dash-ish |
| `--yaw` | Initial yaw rate (rad/s) | `0.0` straight · `0.3` turn |
| `--vx-max` / `--yaw-max` | Clamp for keyboard teleop | defaults `2.0` / `1.2` |
| `--seconds` | Auto-quit after N s (`0` = until window closes) | |
| `--low-mu` | Slippery floor | |
| `--push` | One lateral push mid-run | |

**Keyboard (click the MuJoCo window first)**

| Key | Action |
|---|---|
| ↑ / W | + forward speed |
| ↓ / S | − forward speed (or reverse) |
| ← / A | yaw left |
| → / D | yaw right |
| Space | stop (`vx=0`, `yaw=0`) |
| `[` / `]` | smaller / larger speed step |
| R | reset robot |
| P | lateral push impulse |
| Q / Esc | quit |

Keys change the **command** the policy tracks — not raw teleop torque.

### 5. Curriculum stages (training)

Yaw is also gated by speed: `yaw_max(vx) = yaw_hi * clip(|vx|/0.8, 0.2, 1.0)`.

| Progress | Stage | `vx` band (m/s) |
|---|---|---|
| 0.00 | stand / crawl | 0.10 – 0.45 |
| 0.20 | roll | 0.25 – 0.80 |
| 0.40 | accelerate | 0.40 – 1.20 |
| 0.65 | yaw-at-speed | 0.50 – 1.60 |
| 0.85 | dash hold | 0.60 – 2.00 |

### 6. Train on Kaggle (recommended for 300k–1M steps)

Notebook: [`submit/code/train_kaggle_unified_slip.ipynb`](submit/code/train_kaggle_unified_slip.ipynb)  
Pack zip (already built): [`submit/kaggle_unified_slip_code.zip`](submit/kaggle_unified_slip_code.zip)

**A. Pack / refresh the dataset zip (local)**

```bash
cd /Users/par_04/code_playground/interiit_26/xTerra/submit/code
bash scripts/pack_kaggle_unified_slip.sh ../kaggle_unified_slip_code.zip
```

**B. Kaggle UI**

1. [New Dataset](https://www.kaggle.com/datasets) → upload `kaggle_unified_slip_code.zip` (e.g. name `xterra-unified-slip-code`).
2. [New Notebook](https://www.kaggle.com/code) → **Add data** → that dataset.
3. Settings: **Internet ON**, accelerator **GPU T4** (optional; MuJoCo is CPU).
4. Upload / open `train_kaggle_unified_slip.ipynb` (or copy cells from the zip).
5. Config cell defaults: `TOTAL_TIMESTEPS = 500_000`, `N_ENVS = 4`, curriculum + DR + CTS + train push.
6. Run all. Download `/kaggle/working/artifacts_unified_slip/`:
   - `unified_slip_student.zip`
   - `vecnormalize_student.pkl`
   - `training_curves_kaggle.png`

**C. Play the Kaggle checkpoint on Mac**

```bash
cd /Users/par_04/code_playground/interiit_26/xTerra/submit/code
source ../../go1_velocity_rl/.venv/bin/activate
export PYTHONPATH="$(pwd)"

# put downloaded files into artifacts_unified_slip/
mjpython scripts/play_unified_slip.py \
  --model artifacts_unified_slip/unified_slip_student.zip \
  --stats artifacts_unified_slip/vecnormalize_student.pkl \
  --vx 0.8
```

**D. Kaggle CLI (already used once)**

```bash
# staging lives under submit/.kaggle_staging_unified/
STAGE=submit/.kaggle_staging_unified

# create / update dataset
kaggle datasets create -p "$STAGE/dataset" -r zip
# later updates:
# kaggle datasets version -p "$STAGE/dataset" -m "unified slip code bump" -r zip

# push notebook and start run (GPU T4 + internet from kernel-metadata.json)
kaggle kernels push -p "$STAGE/kernel"

# monitor
kaggle kernels status parth04pt/xterra-unified-slip-ppo
kaggle kernels logs parth04pt/xterra-unified-slip-ppo

# download outputs when complete
kaggle kernels output parth04pt/xterra-unified-slip-ppo -p submit/code/artifacts_unified_slip
```

Kernel: https://www.kaggle.com/code/parth04pt/xterra-unified-slip-ppo  
Dataset: https://www.kaggle.com/datasets/parth04pt/xterra-unified-slip-code

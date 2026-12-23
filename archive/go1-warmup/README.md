# Go1 Velocity Tracking with PPO + MuJoCo

A complete starter project for Part B: train a Unitree Go1 velocity-tracking policy with PPO, then run and measure that policy in MuJoCo.

**Training:** Google Colab (GPU runtime; MuJoCo physics itself is CPU-based here, so GPU is not essential for this small SB3 setup).  
**Deployment/demo:** MacBook / local Python + MuJoCo viewer.  
**Algorithm:** PPO (Stable-Baselines3), MLP actor-critic.  
**Robot:** Unitree Go1 from Google DeepMind's MuJoCo Menagerie.

> Important: this is a runnable baseline project, not a guarantee of a learned walking policy. Train it, inspect the curves, and use the evaluation script to establish actual performance. Do not claim speed, stability, or push recovery until your own run produces those measurements.

## 1. Project structure

```text
go1_velocity_rl/
├── go1rl/
│   ├── __init__.py
│   └── env.py
├── scripts/
│   ├── train.py
│   ├── play.py
│   └── evaluate.py
├── requirements.txt
├── train_colab.ipynb
└── README.md
```

## 2. Local setup (Mac M4)

```bash
brew install git python@3.12
cd ~/Desktop
unzip go1_velocity_rl.zip
cd go1_velocity_rl

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

git clone https://github.com/google-deepmind/mujoco_menagerie.git
```

Check that the robot model loads:

```bash
python -c "import mujoco; m=mujoco.MjModel.from_xml_path('mujoco_menagerie/unitree_go1/go1.xml'); print('Go1 loaded:', m.nq, m.nv, m.nu)"
```

## 3. Train in Google Colab

1. Upload this ZIP to Google Drive and extract it in Colab, or upload the project folder.
2. Open `train_colab.ipynb`.
3. Select **Runtime → Change runtime type → T4 GPU** (or CPU if no GPU is available).
4. Run all cells. The notebook clones MuJoCo Menagerie, installs dependencies, and trains PPO.
5. At the end, download `artifacts/go1_ppo.zip` and `artifacts/vecnormalize.pkl`. Keep both files.

For a quick smoke test, set `TOTAL_TIMESTEPS=100_000`. For a serious attempt, start with 1–3 million steps and inspect the result before increasing it. A 100k run is only a pipeline check, not evidence of robust walking.

## 4. Run the policy in MuJoCo on Mac

Put `go1_ppo.zip` and `vecnormalize.pkl` in the project's `artifacts/` folder, then:

```bash
python scripts/play.py --model artifacts/go1_ppo.zip --stats artifacts/vecnormalize.pkl
```

On macOS, the script uses `mjpython` for the interactive viewer. If `mjpython` is not on PATH, run:

```bash
python -m pip show mujoco
```

and activate the same virtual environment before retrying.

The demo runs a sequence of commands: forward, turn, then forward again. A short lateral push is applied during the run. Use the viewer's camera controls to frame the robot.

## 5. Measure your own result

```bash
python scripts/evaluate.py --model artifacts/go1_ppo.zip --stats artifacts/vecnormalize.pkl --episodes 10
```

This writes:
- `artifacts/evaluation.json`
- `artifacts/evaluation_episodes.csv`

Metrics include mean forward speed, command tracking error, episode survival time, and fall rate. The evaluation script includes a repeatable push test; compare pushed and unpushed runs if you want a clean disturbance-recovery result.

## 6. What the policy observes and controls

**Observation (proprioception only):**
- body-frame linear velocity (3)
- body-frame angular velocity (3)
- projected gravity vector (3)
- 12 joint positions relative to the nominal pose
- 12 joint velocities
- previous 12-D action
- commanded forward/lateral velocity and yaw rate (3)

**Action:** 12 normalized joint-position offsets. These are added to the Go1 nominal standing joint targets. The Menagerie model has 12 position actuators.

**Control frequency:** 50 Hz (one action every 0.02 s). The MuJoCo physics timestep is 0.002 s, so each policy action is held for 10 physics steps.

## 7. Reward design

The environment rewards:
- forward/lateral velocity tracking and yaw-rate tracking
- remaining upright and alive

It penalizes:
- excessive torque/control effort
- large action changes
- excessive body angular velocity

A fall terminates the episode. Command values are randomized at reset and periodically resampled so the policy does not memorize a single speed.

## 8. Report checklist (B1–B3)

### B1 — Trained policy
Include:
- TensorBoard reward curve (`tensorboard --logdir artifacts/tb`)
- PPO training configuration and total timesteps
- a short note describing whether reward, tracking, and episode length improved
- one saved checkpoint and the normalization statistics

### B2 — MuJoCo video
Record:
- forward command (e.g. 0.6 m/s)
- yaw command (e.g. 0.6 rad/s)
- a push perturbation and the recovery / failure outcome

The `play.py` demo is a live viewer. Record your screen with macOS screen recording / QuickTime. Do not describe a fall as recovery.

### B3 — Policy explanation + measurements
Report:
- observation/action dimensions and policy frequency
- reward terms and weights from `env.py`
- measured average forward speed, tracking error, fall rate, survival time
- push magnitude, duration, and measured outcome
- next experiments: longer training, command curriculum, friction/mass randomization, action-rate tuning, reward ablations, domain randomization

## 9. Troubleshooting

- **`FileNotFoundError: ... go1.xml`:** run `git clone https://github.com/google-deepmind/mujoco_menagerie.git` from the project root.
- **Viewer doesn't open on Mac:** run with `mjpython`, not plain `python`.
- **Robot falls immediately:** first verify the model loads, then train longer; try `--timesteps 1000000`, lower command range in `env.py`, or increase `--n-envs` on Colab.
- **No improvement:** inspect TensorBoard, confirm `ep_rew_mean` and episode length, and check that the Go1 home keyframe is being loaded.
- **Slow training:** lower `--n-envs` or `--timesteps` for a smoke test. The environment is CPU MuJoCo; a GPU Colab runtime does not make MuJoCo stepping itself run on GPU.

## References

- Go1 MJCF and assets: https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go1
- MuJoCo Python/viewer documentation: https://mujoco.readthedocs.io/en/stable/python.html
- Stable-Baselines3 custom Gymnasium environments: https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html

# Isaac Sim on a vast.ai GPU, driven from the Mac

The Mac never runs Isaac Sim (it needs an NVIDIA RTX GPU on Linux). The vast.ai box runs Isaac Sim and MuJoCo
headless; you watch only when you want to, in the Mac's browser.

What this setup gives you:
- **Cross-engine sim2real check.** The same policy and the same scenarios as the MuJoCo benchmark
  (`ops_kit/bench/cases.py`: ramps, 10 kg CoM-shifted payload, 250 N pushes, friction, dash) run in PhysX.
  If a policy only works in one contact model, it is fragile on hardware.
- **Fast MuJoCo benchmarking.** A vast box has 16 to 64 CPU cores, so the full MuJoCo suite runs with many workers.
- **Live viewing on demand.** `run_play.sh watch` streams a follow camera to `http://localhost:8081` on the Mac
  over SSH, which works on every vast host. The full Isaac UI over WebRTC is optional.

Everything is pinned to **Isaac Sim 5.1.0 + Isaac Lab v2.3.2** (Python 3.11), the stable pair the scripts are
written against. Isaac Lab 3.0 / Isaac Sim 6.0 exist but changed APIs.

---

## 1. Account (browser, once)
1. Open **cloud.vast.ai** and log in with your email and password. **Change the password first** (it was posted
   in a chat), then turn on two-factor authentication under **Account**.
2. **Billing** should show your credit ($48.60 when you last checked). At about $0.55/h for an RTX 4090, that is
   roughly 80 GPU-hours. Storage and bandwidth cost extra.

## 2. SSH key (Mac Terminal, once)
```bash
ssh-keygen -t ed25519 -f ~/.ssh/vast_key -N ""     # no passphrase
pbcopy < ~/.ssh/vast_key.pub                         # copies the whole one-line public key
```
Go to vast.ai → **Account → Keys → New**, press Cmd+V and save. The line starts with `ssh-ed25519 AAAA` and ends
with `par04@macbook`; paste all of it on one line. Add the key **before** renting: a key added later does not reach
an instance that is already running.

## 3. Rent the machine (browser)
**Template:** Templates → choose an **NVIDIA CUDA** template on **Ubuntu 22.04** (CUDA 12.x) or the **PyTorch**
template, then **Edit**:
- Launch mode: **SSH** (tick "Use direct SSH connection" if offered).
- Disk space: **150 GB** (Isaac Sim + caches are about 40 GB, plus your runs).
- Docker options: `-p 8081:8081 -p 49100:49100 -p 47998:47998/udp` (the last two are only for the optional WebRTC UI).

**Search filters:** GPU = RTX 4090 / L40S / RTX 6000Ada (or RTX PRO 4500/5000/6000), GPU RAM ≥ 24 GB, Disk ≥ 150 GB,
Reliability ≥ 99 %, Internet download ≥ 1000 Mbps, verified machines. Sort by price.

From the offers you pasted on 1 Dec (prices change, so re-check):

| pick | offer | why |
|---|---|---|
| **best value** | #22694028, Spain, 1x RTX 4090, 24 GB, **$0.541/h**, 99.90 % reliable, 6.6 Gbps down | RT cores, fast download for the 15 GB install |
| more VRAM | #29679183, Slovenia, 1x L40S 45 GB, $0.805/h, datacenter, 256 ports | headroom for many envs + rendering |
| more VRAM | #59551068, Finland, 1x RTX 6000Ada 48 GB, $0.875/h, 8.5 Gbps | same, faster network |
| CPU-heavy benchmarking | #61949219, Czechia, 2x RTX 6000D, 25.6 cores, $2.94/h | only if MuJoCo sweeps need many cores |

Avoid: **A100 / H100 / H200 / B200 / GB200** (no RT cores, so no rendering or streaming; headless physics only),
hosts in **China** for first setup (downloads from pypi.nvidia.com and GitHub are often throttled), and reliability
below 98 %.

Press **Rent**. In **Instances**, wait for **Running**, then click the **>_ Connect** button and copy the
`ssh -p PORT root@IP` line.

## 4. Point the Mac at it (each new instance)
```bash
cd ~/code_playground/interiit_26/xTerra/ops_kit/isaac
bash mac_vast_ssh.sh <IP> <PORT>          # writes "Host vast" in ~/.ssh/config, with tunnels 8081/8080/6006
ssh vast nvidia-smi                       # must list the GPU, driver >= 550
```

## 5. Install (each new instance, about 30 min, mostly downloads)
```bash
bash mac_push_vast.sh                     # Mac -> instance: sim2sim, robot model + URDF, submission, ops_kit
ssh vast
tmux new -s setup                         # survives the Mac sleeping; reattach: tmux attach -t setup
bash ~/xterra/ops_kit/isaac/setup_isaac.sh
```
`setup_isaac.sh`: GPU check, apt packages, a Python 3.11 venv (`~/isaac-env`, via uv), Isaac Sim 5.1.0 (pip,
EULA accepted with `OMNI_KIT_ACCEPT_EULA=YES`), torch 2.7.0 cu128, Isaac Lab v2.3.2 (source, for its tools),
URDF → USD (`~/xterra/usd/dhav1w.usd`), and a 6 s PhysX run of the submission. Every later shell: `. ~/.isaac_env`
(it is added to `.bashrc`).

## 6. Use it
On the instance (`ssh vast`, inside tmux):

| goal | command |
|---|---|
| one scenario, numbers only | `bash ~/xterra/ops_kit/isaac/run_play.sh headless --case om_ramp25_vx+0` |
| **watch live** on the Mac | `bash ~/xterra/ops_kit/isaac/run_play.sh watch --cmd 6 0 0 --duration 40 --loop`, then open **http://localhost:8081** on the Mac (the `ssh vast` session carries the tunnel) |
| watch a benchmark case | `run_play.sh watch --case om_pay10_vx+8 --loop` |
| record a video | `run_play.sh video --case dash_full` |
| Isaac suite (flat + ramp cases) | `CASES=organiser bash ~/xterra/ops_kit/isaac/run_play.sh suite` |
| other policy | `run_play.sh headless ~/xterra/policies/C_full_s2/final.pt --case dash_full` |
| **MuJoCo suite, many cores** | `. ~/.isaac_env && python ~/xterra/ops_kit/bench/suite.py --policy ~/xterra/dark/submission/final.pt --dark ~/xterra/dark --cases all --workers $(nproc) --out ~/xterra/runs/sub` |
| MuJoCo vs PhysX table | `python ~/xterra/ops_kit/isaac/summarize_isaac.py ~/xterra/isaac_runs/suite-... --mujoco ~/xterra/runs/sub` |

On the Mac: `bash mac_sync_vast.sh` copies runs, JSON and videos back into `ops_kit/isaac/results/<date>/`.

`watch` and `stream` run at real time; `headless`, `video` and `suite` run as fast as the GPU allows. Training
stays headless; streaming is only started when you ask for it, as a separate process, so it never slows training.

## 7. Optional: the full Isaac Sim UI over WebRTC
`run_play.sh stream --cmd 3 0 0 --loop` starts Isaac Sim with `--livestream 2`. On the Mac, install NVIDIA's
**Isaac Sim WebRTC Streaming Client** (Isaac Sim download page; check that it has a macOS build for 5.1) and connect
to the instance's public IP. WebRTC needs TCP 49100 and UDP 47998 reachable **on the same port numbers**.
vast.ai often maps container ports to different public ports (see the instance's IP/ports list). If the numbers
differ, the client cannot connect. In that case use `watch` (always works), or rent a host whose port list shows
49100→49100 and 47998→47998.

## 8. Stop paying
- **Stop** an instance when idle: GPU billing stops, disk storage is still billed, and the GPU may be taken by
  someone else when you restart.
- **Destroy** when done: all billing stops and the disk is erased. Run `bash mac_sync_vast.sh` first.
- Next time: rent → `mac_vast_ssh.sh` → `mac_push_vast.sh` → `setup_isaac.sh` (about 30 min again).

## Notes and limits (read once)
- `isaac_play.py` builds the observation, actions and DC-motor torque law from `deploy.yaml` the same way as the
  organisers' MuJoCo sim2sim (checked against `dark/scripts/sim2sim_mujoco_dhav1w.py`). The robot comes from the
  organisers' URDF with primitive collision shapes; joint armature/damping/friction are copied from the MJCF.
  The payload changes base mass and CoM but not inertia, and self-contact is not reported in Isaac (use the MuJoCo
  suite for self-contact).
- These scripts were written without a GPU machine to run them on. The first `setup_isaac.sh` run is also the first
  real test: if a step fails, the log says which one, and the error message is usually enough to fix it.
- Ramps, friction, payload, pushes and spawn yaw match the MuJoCo cases; `uneven` and `stairs` cases are MuJoCo-only.

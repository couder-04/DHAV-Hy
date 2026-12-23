# Raspberry Pi 4 (server OS, no screen) running the MuJoCo sims, Mac as the monitor

The Pi runs everything: the organisers' MuJoCo sim2sim, the policy, rendering. The Mac only shows the picture in a
browser, through an SSH tunnel. The Pi needs no keyboard, mouse or HDMI screen.

```
Mac (browser, Terminal)  ──ssh + tunnel :8080──►  Pi 4: MuJoCo + torch + policy ──► JPEG frames ──► browser
```

Why the Pi is useful: the robot's onboard computer is "equivalent to a Raspberry Pi" (problem statement), so this is
where you measure real policy latency and check that the TorchScript loads and runs on ARM. It is slow for physics,
so keep big benchmark sweeps on the Mac or a GPU box and use the Pi for latency, smoke tests and demos.

## 0. What you need
- Pi 4 (4 GB or 8 GB best), 64-bit **Ubuntu Server 22.04/24.04** or **Raspberry Pi OS Lite (64-bit)** on the SD card.
  `uname -m` must print `aarch64`; a 32-bit image will not work (no torch wheels).
- Pi on the same network as the Mac (Ethernet is the most reliable).
- A heatsink and fan: long sims hold the CPU at 100 % and the Pi 4 throttles at 80 °C.

If you flash again, set these in Raspberry Pi Imager's settings (gear icon) so it boots ready: hostname `xterra-pi`,
**Enable SSH** (password), a username and password, Wi-Fi if no cable, your time zone.

## 1. Find the Pi and log in once (Mac Terminal)
```bash
ping -c 2 xterra-pi.local          # works if mDNS is up (Raspberry Pi OS: yes; Ubuntu Server: only after setup)
arp -a | grep -i -e b8:27:eb -e dc:a6:32 -e e4:5f:01 -e d8:3a:dd -e 2c:cf:67   # Raspberry Pi MAC prefixes
ssh <user>@<pi-ip>                 # Ubuntu Server first login: user ubuntu, password ubuntu, then it makes you change it
```
Your router's device list also shows the Pi's IP.

## 2. Key login and SSH shortcut (Mac, once)
```bash
cd ~/code_playground/interiit_26/xTerra/ops_kit/rpi4
bash mac_setup_pi.sh <pi-ip-or-xterra-pi.local> <user>
```
This makes `~/.ssh/xterra_pi` (no passphrase), adds `Host xterra-pi` to `~/.ssh/config` with the 8080 tunnel, and
copies the key (you type the Pi password one last time). From now on: `ssh xterra-pi`.

## 3. Copy the code and set the Pi up
```bash
bash push_to_pi.sh                                    # ~40 MB: sim2sim, robot model, submission, ops_kit
ssh xterra-pi 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh --service'
```
`setup_rpi4.sh` installs Python, Mesa offscreen GL, ffmpeg and mDNS, adds 2 GB swap on small Pis, creates
`~/xterra-venv` (mujoco, torch, numpy, pyyaml, pillow, imageio, PyOpenGL), picks the GL backend that works
(`egl` on the GPU, else `osmesa` in software), times the policy and runs a 2 s sim. With `--service` the live viewer
starts on every boot. It takes 10 to 20 minutes the first time, mostly the torch download.

Extra policies: `bash push_to_pi.sh ../../hybrid_gait/candidates/C_full_s2/final.pt` (they appear in the viewer's list).

## 4. Watch simulations on the Mac
```bash
ssh xterra-pi            # keep this window open: it carries the tunnel
```
Open **http://localhost:8080** in Safari or Chrome on the Mac. Pick a policy, pick a scenario (the whole benchmark
list: ramps, payload, pushes, dash, friction) or type a custom command, press Run. The page shows the live picture,
the run log and a **Latency test** button.

Without the service: `ssh xterra-pi`, then `. ~/.xterra_env && python ~/xterra/ops_kit/rpi4/pi_live.py`.
The Pi renders slower than real time; the run log shows simulated time, so slow motion is visible.

## 4b. Drive it with a USB joystick (like the real robot)
```
USB joystick ──► Pi: reads the stick ──► velocity command ──► policy (final.pt) ──► MuJoCo physics ──► video ──► Mac
```
1. Plug the joystick into the **Pi**. Check: `ssh xterra-pi ls /dev/input/js0`.
2. On the page (http://localhost:8080) the **Drive** panel shows the stick name, every axis live, and the command it
   produces. Move each stick and confirm: left stick up = forward (vx), left stick left/right = sideways (vy),
   right stick left/right = turn (wz).
3. Choose a scene (flat, 10/15/25° ramp, uneven), optional 10 kg payload or friction, and press **Drive**.
   Stand still 2-3 s first: the policy calibrates its IMU while still, as on the robot.
4. **Stop** ends the session. If the stick is unplugged, or the server stops, the command drops to 0 0 0 within
   0.5 s (like a radio losing signal).

Stick to command: full forward = the policy's maximum `lin_vel_x` from its `deploy.yaml` (8 m/s for the current
submission), full back = its minimum (-0.5), and likewise for vy and wz. There is a 6 % dead zone.
If your stick's axes are numbered differently, read the numbers off the panel and restart the viewer with, e.g.:
```bash
ssh xterra-pi "sudo sed -i 's#pi_live.py --dark#pi_live.py --vx-axis 1 --vy-axis 0 --wz-axis 2 --dark#' /etc/systemd/system/xterra-live.service && sudo systemctl daemon-reload && sudo systemctl restart xterra-live"
```
`--vx-sign 1` flips a direction; `--vx-throttle` is for an RC transmitter in USB-joystick mode (throttle stick
bottom = stop, top = full speed), the closest match to the radio the driver uses in the real test.
No stick on the Pi? Tick **use this Mac's gamepad** and plug it into the Mac instead (it then travels over the tunnel).

The Pi has to simulate the physics as well as run the policy, so driving runs in slow motion, roughly 0.2-0.5x
real time on a Pi 4: the stick still works, the robot just responds in "sim time". For a real-time feel, run the
same viewer on the Mac (`python ops_kit/rpi4/pi_live.py --dark dark` from the xTerra folder with `.mujoco-venv`
active) or on the vast.ai box; plug the stick into that machine (on the Mac, use the browser gamepad option).

## 5. Run things on the Pi from the Mac
Non-interactive `ssh host 'cmd'` does not read `~/.bashrc`, so start each command with `. ~/.xterra_env &&`
(it sets the venv, `MUJOCO_GL` and `DARK_REPO`).
`latency_check.py` times the policy at **1 and 4 torch threads** (4 is PyTorch's default on a 4-core Pi 4, which
the organisers' own deploy script may not override), **with the robot's other 200 Hz onboard daemons running**
(`--load-sim auto`, so the number includes the L2 cache contention they cause), and scales the result back to a
stock 1500 MHz `+cpu` Pi 4B if it finds a `+cu*` wheel or a boosted clock. It gates on a conservative 12 ms p99.

```bash
ssh xterra-pi '. ~/.xterra_env && python ~/xterra/ops_kit/rpi4/latency_check.py ~/xterra/dark/submission/final.pt'
ssh xterra-pi '. ~/.xterra_env && tmux new -d -s bench "python ~/xterra/ops_kit/bench/suite.py --policy ~/xterra/dark/submission/final.pt --cases quick --workers 2 --out ~/xterra/runs/quick"'
ssh xterra-pi 'tmux capture-pane -pt bench | tail -5'        # progress
rsync -az xterra-pi:xterra/runs/ ~/code_playground/interiit_26/xTerra/ops_kit/bench/runs/pi/     # results back
```
`--workers 2` on a 4 GB Pi (each worker holds torch + MuJoCo, about 600 MB), 3 on an 8 GB Pi.
`tmux` keeps a run alive if the Mac sleeps; `ssh -t xterra-pi tmux attach -t bench` to watch it.

## 6. Day-to-day
| what | command (Mac) |
|---|---|
| log in | `ssh xterra-pi` |
| push new code / policy | `bash push_to_pi.sh [extra.pt ...]` |
| restart viewer | `ssh xterra-pi sudo systemctl restart xterra-live` |
| viewer log | `ssh xterra-pi journalctl -u xterra-live -n 50` |
| temperature / throttling | `ssh xterra-pi cat /sys/class/thermal/thermal_zone0/temp` (milli-°C) |
| shut down safely | `ssh xterra-pi sudo poweroff` (wait for the green LED to stop before pulling power) |

## Troubleshooting
- **`ssh: Could not resolve hostname xterra-pi.local`**: use the IP; edit `HostName` in `~/.ssh/config` if it changes.
  Reserving the Pi's IP in the router (DHCP reservation) stops it changing.
- **Black picture, log says GL error**: `ssh xterra-pi 'sed -i s/=egl/=osmesa/ ~/.xterra_env; sudo systemctl restart xterra-live'`.
- **Very slow / stutters**: lower `--fps` (pi_live.py), close other runs, check the temperature. Physics at 2 kHz
  with RK4 is heavy for a Pi 4 core; that is expected.
- **`Illegal instruction` or no torch wheel**: the OS is 32-bit. Re-flash the 64-bit image.
- **Native MuJoCo window on the Mac instead (X11 forwarding with XQuartz)**: possible but not recommended. MuJoCo's
  OpenGL over X11 forwarding is very slow or fails; the browser stream above is the reliable path.

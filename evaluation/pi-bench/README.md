# Policy timing benchmark for Raspberry Pi 4B (A/B, version 2)

Measures how long one step of a 50 Hz control policy takes on a Raspberry Pi 4B CPU, for two builds of the same
policy: `policy_A.pt` (current) and `policy_B.pt` (speed-optimised). No robot, sensors or network are needed.
Everything runs offline on the Pi itself.

## Requirements
- Raspberry Pi 4 Model B (any RAM size), **64-bit** OS. Check: `uname -m` must print `aarch64`.
- Internet access the first time only (to install PyTorch and NumPy into a local folder, about 200 MB). If a
  `.venv` from version 1 of this benchmark exists, it is NOT reused; a new one is made in this folder.
- About 1 GB free disk space. Normal cooling, official power supply (5.1 V 3 A).

## Steps
1. Copy `policy_pi_bench2.zip` to the Pi and unpack it (no `unzip` needed):
   `python3 -m zipfile -e policy_pi_bench2.zip . && cd policy_pi_bench2`
2. Close other programs. SSH or a plain terminal is best.
3. Run: `bash run.sh`
   - First run installs CPU-only PyTorch into `./.venv` (5-15 minutes). Nothing is installed system-wide.
   - The benchmark itself takes about 10-12 minutes. Do not touch the Pi until it prints `DONE`.
4. Pack the results (no `zip` needed): `python3 -m zipfile -c results.zip results` and send `results.zip` back.

## What is in here
| file | purpose |
|---|---|
| `policy_A.pt` | current policy (TorchScript) |
| `policy_B.pt` | speed-optimised build of the same policy (TorchScript) |
| `inputs.npz` | fixed recorded inputs (6000 steps) and reference outputs |
| `bench.py` | the timing script |
| `run.sh` | creates the local environment and runs `bench.py` |
| `SHA256SUMS` | checksums; `run.sh` stops if any file was changed |

## If something fails
Do not change any file. Send `results/run_log.txt` and the exact error.

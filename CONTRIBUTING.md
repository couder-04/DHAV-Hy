# Contributing

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch numpy pyyaml
pip install -r requirements.txt
```

## Checks before a change

1. Run the policy smoke test from `submission/`:
   `python runners/run_policy.py --policy final.pt --ticks 500 --cmd_vx 2.0`
2. If you change the supervisor or an expert, rebuild and verify:
   `bash runners/reproduce_final.sh`
3. Run at least the quick benchmark:
   ```bash
   cd evaluation/ops-kit/bench
   python suite.py --policy ../../../submission/final.pt --dark ../../../organizer/dark-starter --cases quick
   ```

## Latency reports

Any latency, delay, round trip, late tick or dropped tick must be split into:

- **REAL**: measured on the Pi, and the robot has it too: policy compute; Pi wake-up + I/O.
- **MODEL**: robot hardware the rig cannot measure, assumed until calibrated on the robot: CAN write, motor-controller cycle, the wait for the next 5 ms motor frame, fixed delays, sensor age.
- **RIG**: only this bench has it: the Ethernet hop and Mac scheduling, Mac physics stalls, logging or ping processes.

State whether any **RIG** part reached the simulated robot. If it did, the run understates the policy and must be rerun before the policy is judged.

```
applied mean 10.4 ms = REAL 6.1 (compute 5.5 + Pi I/O 0.6) + MODEL 4.3 (CAN 2.0 + motor frame 2.3) + RIG 0.0
RIG Ethernet + Mac p99 3.2 ms: measured, not applied. Slow ticks 3 (Pi compute 3, rig 0); dropped 0.
```

## What stays out of git

- Private team communication and credentials.
- Virtual environments and caches.
- Large historical training dumps and archived weights. The submitted policy and its lineage stay in `submission/`.
- Duplicate copies of the submission package.

See [`.gitignore`](.gitignore).

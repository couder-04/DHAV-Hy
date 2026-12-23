# Evaluation

Benchmarks, sim-to-real sweeps and the Raspberry Pi hardware-in-the-loop rig.

Start with [`ops-kit/bench/`](ops-kit/bench/) for a closed-loop MuJoCo benchmark and [`ops-kit/hil/`](ops-kit/hil/README.md) for hardware-in-the-loop runs.

| Folder | What it is |
|---|---|
| [`ops-kit/`](ops-kit/) | Pi 4 runtime, robust 78-scenario benchmark, Isaac Sim tooling and reward analysis |
| [`ops-kit/hil/`](ops-kit/hil/README.md) | Hardware-in-the-loop: Mac body, Pi brain |
| [`hil/`](hil/) | Earlier hardware-in-the-loop bench |
| [`pi-bench/`](pi-bench/) | Offline Raspberry Pi 4B policy timing benchmark |
| [`rpi3/`](rpi3/) | One HIL bench across three Raspberry Pis |
| [`official-bench/`](official-bench/) | Portable official benchmark package |
| [`isaac-policy-bench/`](isaac-policy-bench/) | Isaac Sim policy evaluation |
| [`sim2real-bench/`](sim2real-bench/) | Sim-to-real factor sweeps |
| [`sim2real-bench-v2/`](sim2real-bench-v2/) | Drive world, gate and standard benchmark |
| [`sim2real-env/`](sim2real-env/) | Sim-to-real benchmark environment |
| [`sim2real-policy/`](sim2real-policy/) | Six RMA sim-to-real policies |
| [`sim2real-or-real2sim/`](sim2real-or-real2sim/) | Sim-to-real policy release |
| [`final-benchmark-bundle/`](final-benchmark-bundle/) | Final benchmark bundle |

Latency reports from these harnesses split every delay into **REAL**, **MODEL** and **RIG** parts. See the [root README](../README.md#hardware-in-the-loop).

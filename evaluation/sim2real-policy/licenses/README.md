# Licenses

This repository is **Apache-2.0** (see the top-level `LICENSE` and `NOTICE`),
with one carve-out:

| Path | License |
|---|---|
| everything except the row below | Apache-2.0 — top-level `LICENSE` |
| `xterra_loco/mjlab/assets/dhav1w/` | **DHAV-Hy Robot Description License** — see that directory's own `LICENSE` |

The DHAV-Hy robot description (MJCF, STL meshes, URDF) is derived from xTerra
Robotics' CAD for commercial hardware. It is available for Inter IIT Tech Meet
15.0 and for non-commercial research; commercial use, hardware manufacture and
redistribution outside that context are reserved. Read
`xterra_loco/mjlab/assets/dhav1w/LICENSE` before doing anything with those
files beyond training and evaluating policies in this repository.

## Third-party dependencies

Installed separately via `pip`; none are vendored here. Their license texts
are collected for convenience.

| Component | License | File | Redistributed here |
|---|---|---|---|
| mjlab (`mjlab`) | Apache-2.0 | [mjlab-Apache-2.0.txt](mjlab-Apache-2.0.txt) | No (pip install) |
| rsl_rl (`rsl-rl-lib`) | BSD-3-Clause | [rsl_rl-BSD-3-Clause.txt](rsl_rl-BSD-3-Clause.txt) | No (pip install) |
| MuJoCo / MuJoCo-Warp / Warp | Apache-2.0 | [MuJoCo-and-Warp-Apache-2.0.txt](MuJoCo-and-Warp-Apache-2.0.txt) | No (pip install) |
| PyTorch, Gymnasium, NumPy | BSD / MIT | (see each package's distribution) | No (pip install) |

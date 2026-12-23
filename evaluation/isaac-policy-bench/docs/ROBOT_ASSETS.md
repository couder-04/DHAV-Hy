# Robot description and licensing

This repository contains the **pipeline code only**. It does not contain the DHAV-Hy robot description (MJCF, STL meshes, URDF, constants).
That description is licensed separately by xTerra Robotics. The license text, as it came with the official repository, says in short:

* you may use, reproduce, modify and redistribute it for participating in Inter IIT Tech Meet 15.0, or for non-commercial research and education;
* redistribution is allowed only **as part of a repository derived from the official one**, with its `LICENSE` and `NOTICE` files unmodified;
* standalone redistribution, or inclusion in another project, needs written permission from xTerra Robotics;
* commercial use and hardware manufacturing need written permission; the name DHAV-Hy and xTerra Robotics must be credited in publications.

Read the original `LICENSE` yourself; this summary is not legal advice. Because this repository is a separate project, **do not commit the robot files here**
(`assets/` is git-ignored for that reason).

## Getting the files
You need a copy of the official repository (or the folder `xterra_loco/mjlab/assets/dhav1w/` from it). Then:

```bash
bash scripts/fetch_robot_assets.sh /path/to/xterra_loco/mjlab/assets/dhav1w
```

The script only copies from a folder you already have. It expects `xmls/dhav1w.xml`, `xmls/scene_flat.xml`, `urdf/dhav1w_rl.urdf`, `meshes/` and `LICENSE`.

## What is generated from it
`scripts/policy_add.py` writes `assets/policies/<name>/robot.yaml` (joint limits, masses, damping and so on, read from the MJCF plus the policy's own
`deploy.yaml`). That file is derived from the robot description, so it is git-ignored too.

## Policies
Policies are other people's work. `assets/policies/` is git-ignored; register your own with `scripts/policy_add.py`.

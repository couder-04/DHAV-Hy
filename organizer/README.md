# Organiser material

| Path | Contents |
|---|---|
| [`dark-starter/`](dark-starter/) | The team's working copy of the xTerra high-speed starter kit, including the DHAV-Hy MuJoCo model and the organisers' sim2sim scripts |
| [`DHAV-Hy-LICENSE`](DHAV-Hy-LICENSE) | Licence for the DHAV-Hy robot description |

`dark-starter/` also carried a second copy of the submitted policy package. That copy is not stored here; use [`../submission/`](../submission/) for `final.pt`, its checkpoints, logs and report.

Closed-loop MuJoCo rollout with the organisers' simulator:

```bash
python organizer/dark-starter/scripts/sim2sim_mujoco_dhav1w.py \
  --model organizer/dark-starter/xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
  --policy submission/final.pt --deploy-cfg submission/deploy.yaml \
  --cmd-vel 2.0 0 0 --duration 10 --actuator-model p50
```

The DHAV-Hy robot description is licensed under [`DHAV-Hy-LICENSE`](DHAV-Hy-LICENSE). The starter kit is under the Apache License 2.0 in [`dark-starter/LICENSE`](dark-starter/LICENSE).

"""Checks the training stack on a real GPU: torch, a MuJoCo render on the GPU, and the robot model.
Holds 1 GiB for a short while, so the runner's memory sampling has something to measure."""
import json
import os
from pathlib import Path

import mujoco
import torch

assert torch.cuda.is_available(), "torch sees no GPU"
name = torch.cuda.get_device_name(0)
print("torch", torch.__version__, "cuda", torch.version.cuda, "on", name, flush=True)
x = torch.zeros((1024 ** 3) // 4, dtype=torch.float32, device="cuda")
y = (x + 1).sum().item()
print("computed on the GPU:", y, flush=True)
c = torch.nn.functional.conv1d(torch.ones(4, 16, 32, device="cuda"), torch.ones(8, 16, 3, device="cuda"))
print("convolution ok:", list(c.shape), flush=True)

xml = Path(os.environ["DHAV_ASSETS_DIR"], "xmls", "dhav1w.xml")
model = mujoco.MjModel.from_xml_path(str(xml))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
print("robot model:", model.nq, "positions,", model.nu, "actuators", flush=True)
with mujoco.Renderer(model, 120, 160) as r:
    r.update_scene(data)
    pixels = r.render()
print("rendered with", os.environ.get("MUJOCO_GL"), pixels.shape, flush=True)

import time

time.sleep(45)
del x
Path(os.environ["XTERRA_OUT"], "stack.json").write_text(json.dumps({"gpu": name, "torch": torch.__version__}))
print("done", flush=True)

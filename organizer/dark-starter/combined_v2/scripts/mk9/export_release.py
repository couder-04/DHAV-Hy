"""Export an MK9 checkpoint as a release TorchScript with deploy-time settings (run with the SAME MK9_CFG it was trained with).

    MK9_CFG=../cfg/adapt4.json python export_release.py ../logs/base/adapt4/model_300.pt ../release/base --slew 2 3 --vx_cap 3.0

Writes <out>/policy.pt (descriptor unknown; set it later with set_hardware.py) and <out>/deploy.yaml (gains / clips / ranges
from the constants, as train.write_deploy).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import constants as C
from model import ActorCritic, export_policy, load_weights
from train import write_deploy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--slew", type=float, nargs=2, default=(0.0, 0.0))
    ap.add_argument("--vx_cap", type=float, default=None)
    a = ap.parse_args()
    ac = ActorCritic()
    kind = load_weights(ac, torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    export_policy(ac, out / "policy.pt", vx_cap=a.vx_cap)
    m = torch.jit.load(str(out / "policy.pt"))
    m.slew.copy_(torch.tensor(list(a.slew), dtype=torch.float32))
    m.save(str(out / "policy.pt"))
    write_deploy(out)
    print(f"exported {a.ckpt} ({kind}) -> {out}/policy.pt  recovery_step={C.RECOVERY_STEP} mirror_avg={C.MIRROR_AVG} "
          f"slew={list(a.slew)} vx_cap={float(m.gov[0])}")


if __name__ == "__main__":
    main()

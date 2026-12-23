"""Dark 2d8051d (hybrid_gait F3v7) as a sim2real-bench policy, for sub-stage 1b.

Dark carries state between steps (gait phase, amplitude, launch latch). The bench calls
``reset(seed)`` at the start of every trial; this wrapper passes it to the TorchScript's own
``reset()``, so no trial starts with the previous trial's state. The contract (history 6,
term-major, oldest first, 60 numbers per frame) is read from dark's own deploy.yaml.

usage: DARK_POLICY_DIR=<dir with final.pt and deploy.yaml> python -m envsuite real --policy dark_reset_policy.py ...
"""
import os

import numpy as np
import torch
from envsuite.contract import Contract

POL = os.environ.get("DARK_POLICY_DIR", "/tmp/dark/hybrid_gait/candidates/F3v7")


class DarkPolicy:
    contract = Contract.from_deploy_yaml(f"{POL}/deploy.yaml")

    def __init__(self):
        torch.set_num_threads(1)
        self.model = torch.jit.load(f"{POL}/final.pt", map_location="cpu").eval()

    def reset(self, seed: int = 0):
        self.model.reset()

    def act(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            a = self.model(torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1))
        return a.numpy().astype(np.float64).reshape(16)


def make_policy():
    return DarkPolicy()

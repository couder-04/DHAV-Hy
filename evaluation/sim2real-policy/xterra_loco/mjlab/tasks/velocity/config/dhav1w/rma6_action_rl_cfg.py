from __future__ import annotations
import os
import torch
from xterra_loco.mjlab.rl import XTerraOnPolicyRunner
from .rma5_rl_cfg import rma5_ppo_runner_cfg


class RMA6ActionRunner(XTerraOnPolicyRunner):
    def warm_start(self, path: str) -> None:
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {path}")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.alg.actor.load_state_dict(ck["actor_state_dict"], strict=True)
        try:
            self.alg.critic.load_state_dict(ck["critic_state_dict"], strict=True)
        except Exception:
            pass
        self.current_learning_iteration = 0
        uenv = getattr(self.env, "unwrapped", self.env)
        if hasattr(uenv, "common_step_counter"):
            uenv.common_step_counter = 0
        print(f"[INFO] RMA6 action warm start: {path}")


def rma6_action_ppo_runner_cfg():
    cfg = rma5_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w/rma6_full"
    cfg.max_iterations = 1000
    cfg.save_interval = 100
    return cfg

"""Architecture of `submission/final.pt`: one TorchScript module holding two trained networks.

    straight forward commands >= 4.5 m/s (|vy| < 0.25, |wz| < 0.25) -> sprint network
    everything else                                                  -> low-speed network,
                                                                        forward command capped at 3.5 m/s

* sprint network: the conv-encoder + GRU + MLP policy in `conv_gru_policy.py` (`DeployPolicy`), its last
  actor layer and the biases before it tuned by evolution strategies in the CPU MuJoCo evaluator
  (`es_speed.py`). It keeps a 256-wide GRU hidden state between calls.
* low-speed network: the Aux-PPO policy of `aux_ppo/` (iteration 1700), stateless.

Both networks run on every call, so the GRU state stays continuous; the module returns the action of the
one selected by the current command. Input: the 600-value term-major observation of `deploy.yaml`
(10 frames x 60, oldest first). Output: 16 actions.

Rebuild:  python sprint_router/router.py <sprint.pt> <low.pt> submission/final.pt
"""
import sys

import torch
import torch.nn as nn

SPRINT_VX = 4.5      # m/s: straight commands at or above this use the sprint network
LOW_VX_CAP = 3.5     # m/s: the low-speed network never sees a forward command above its trained range
STRAIGHT = 0.25      # |vy| (m/s) and |wz| (rad/s) below this count as straight


class SprintRouter(nn.Module):
    def __init__(self, sprint: nn.Module, low: nn.Module):
        super().__init__()
        self.speed, self.low = sprint, low
        self.register_buffer("lat_state", torch.zeros(24))
        # forward-command entries of the 10-frame term-major history (indices 0, 3, ..., 27)
        self.register_buffer("vx_idx", torch.arange(0, 30, 3))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        cmd = obs[:, 27:30]                      # newest frame's velocity command
        a_speed = self.speed(obs)
        low_obs = obs.clone()
        low_obs[:, self.vx_idx] = low_obs[:, self.vx_idx].clamp(max=LOW_VX_CAP)
        a_low = self.low(low_obs)
        sprint = (cmd[:, 0:1] >= SPRINT_VX) & (cmd[:, 1:2].abs() < STRAIGHT) & (cmd[:, 2:3].abs() < STRAIGHT)
        return torch.where(sprint, a_speed, a_low)

    @torch.jit.export
    def get_latent_state(self) -> torch.Tensor:
        return self.lat_state


def build(sprint_path: str, low_path: str, out: str) -> None:
    sprint = torch.jit.load(sprint_path, map_location="cpu").eval()
    low = torch.jit.load(low_path, map_location="cpu").eval()
    torch.jit.script(SprintRouter(sprint, low).eval()).save(out)


if __name__ == "__main__":
    build(*sys.argv[1:4])

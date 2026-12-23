"""Hooks for experiment baseline. All functions are optional.

configure_env(env_cfg, exp)      -> mutate/return the mjlab env cfg (rewards, obs, terrain, ...)
configure_agent(agent_cfg, exp)  -> mutate/return the rsl_rl runner cfg
make_policy()                    -> a hand-written policy (act(obs)->action) for `xfarm eval --python`
train(env, exp, log_dir, device) -> torch.nn.Module: your own trainer instead of rsl_rl PPO

`exp` is this experiment's config.yaml as a dict. Keep the actor input equal to
envsuite.contract.OBS_DIM (or write deploy.yaml), or the exported policy will not
load in the evaluation suite.

Custom trainer (`train`): xfarm builds the env (configure_env applied, history init
installed, RslRlVecEnvWrapper), calls train() instead of the PPO loop and exports the
returned module exactly like PPO (TorchScript policy.pt + final.pt, ONNX best-effort,
deploy.yaml/agent.yaml). The module maps actor obs [N, obs_dim] -> actions [N, 16] and must
include its own obs normalisation. Budget: exp["algo"]["max_iterations"] and
exp["algo"]["time_limit_min"] (minutes, None = no limit); stop in time yourself. Extra pip
packages go in config.yaml `requirements: [...]`. train_summary.json says trainer: custom.
"""

# A SAC-style skeleton (uncomment and fill in; rename to `train` to activate):
#
# import time
# import torch
#
# def train(env, exp, log_dir, device):
#     obs = env.get_observations()["actor"]                 # [N, obs_dim]
#     obs_dim, act_dim = obs.shape[-1], env.num_actions     # act_dim = 16
#     actor = torch.nn.Sequential(torch.nn.Linear(obs_dim, 256), torch.nn.ELU(),
#                                 torch.nn.Linear(256, act_dim)).to(device)
#     # critics, target nets, replay buffer, optimisers ...
#     a = exp["algo"]
#     t_end = time.time() + 60 * (a["time_limit_min"] or 1e9)
#     for it in range(a["max_iterations"]):
#         with torch.no_grad():
#             act = actor(obs) + 0.1 * torch.randn(obs.shape[0], act_dim, device=device)
#         obs_next, rew, dones, extras = env.step(act)
#         obs_next = obs_next["actor"]
#         # buffer.add(obs, act, rew, obs_next, dones); update critics / actor / alpha
#         obs = obs_next
#         if time.time() > t_end:
#             break
#     return actor   # deterministic actor incl. obs normalisation; exported as final.pt


def configure_env(env_cfg, exp):
    # Example: add a reward term or change a weight
    # env_cfg.rewards["action_rate"].weight *= 0.5
    return env_cfg


def configure_agent(agent_cfg, exp):
    return agent_cfg

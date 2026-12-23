"""HIM-PPO hooks for the xfarm training run.

configure_env(env_cfg, exp)     -> mutate/return the mjlab env cfg (rewards, obs, terrain, ...)
configure_agent(agent_cfg, exp) -> mutate/return the rsl_rl runner cfg
make_policy()                   -> a hand-written policy (act(obs)->action) for `xfarm eval --python`

`exp` is this experiment's config.yaml as a dict. Keep the actor input equal to
envsuite.contract.OBS_DIM (or write deploy.yaml), or the exported policy will not
load in the evaluation suite.
"""


def configure_env(env_cfg, exp):
    """Keep the task's deployed observation/action contract unchanged."""
    return env_cfg


def configure_agent(agent_cfg, exp):
    """Install the experiment's actor and PPO classes by import path.

    The classes live in xfarm itself, so the exact implementation is installed
    on local, Kaggle and Colab workers with the xfarm commit. HIMPPO keeps the
    actor's exported forward path as a standard MLP; its auxiliary heads are
    used only while updating the training representation.
    """
    agent_cfg.actor.class_name = "xfarm.him_ppo:HIMActor"
    # the algorithm class comes from cat.base: him (xfarm.cat:CatHimPPO)
    return agent_cfg

"""RL configuration for the __PKGN__ the robot (wheeled) velocity tasks.

The actor obs group is 6 frames of a 60-dim one-step obs (3 command +
3 ang_vel + 3 gravity + 16 joint_pos with zeroed wheels + 16 joint_vel +
16 actions + 3 pose_commands) = 360 dims, laid out TERM-MAJOR: mjlab flattens
each term's history buffer oldest->newest and concatenates per term. The stock
``MLPModel`` actor consumes that vector verbatim.

MJLab instantiates runners as ``runner_cls(env, cfg, log_dir, device)``, so the
deploy-contract assertion below — interleaved per-leg action layout and 16-slot
joint ordering — is forced through a runner subclass. It matters because mjlab
resolves action-term joints in natural model order and the contract depends on
the MJCF joint nesting (see env_cfgs.py docstring).
"""

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from __PKG__.mjlab.rl import __PKGC__OnPolicyRunner

# 3 command + 3 base_ang_vel + 3 projected_gravity + 16 joint_pos (wheels
# zeroed) + 16 joint_vel + 16 actions + 3 pose_commands. The runner derives
# this from the env for deploy.yaml; kept here as the documented contract.
__RBU___NUM_ONE_STEP_OBS = 60

_LEG_ORDER = ("FL", "FR", "RL", "RR")
_EXPECTED_ACTION_TERMS = [
    f"{kind}_{leg}" for leg in _LEG_ORDER for kind in ("Pos", "Vel")
]
_EXPECTED_JOINT_ORDER = [
    f"{leg}_{j}_joint" for leg in _LEG_ORDER for j in ("hip", "thigh", "calf", "wheel")
]


def _assert___RB___deploy_contract(env) -> None:
    """Fail fast if the built env's action/joint layout drifts from the
    interleaved deploy contract (identity remap in the controller)."""
    base_env = getattr(env, "unwrapped", env)
    am = base_env.action_manager

    assert list(am.active_terms) == _EXPECTED_ACTION_TERMS, (
        f"__RB__ action terms {list(am.active_terms)} != deploy order "
        f"{_EXPECTED_ACTION_TERMS}"
    )
    dims = list(am.action_term_dim)
    assert dims == [3, 1] * 4, f"__RB__ action term dims {dims} != [3,1]*4"
    flat_targets = [n for t in _EXPECTED_ACTION_TERMS for n in am.get_term(t).target_names]
    assert flat_targets == _EXPECTED_JOINT_ORDER, (
        f"__RB__ flat action joint order {flat_targets} != deploy order "
        f"{_EXPECTED_JOINT_ORDER}"
    )

    robot = base_env.scene["robot"]
    assert list(robot.joint_names) == _EXPECTED_JOINT_ORDER, (
        f"__RB__ model joint order {list(robot.joint_names)} != deploy order "
        f"{_EXPECTED_JOINT_ORDER} (obs blocks index joints in model order)"
    )


# --- Runner -----------------------------------------------------------------
class __RBC__VelocityRunner(__PKGC__OnPolicyRunner):
    """Stock PPO runner that asserts the __RB__ deploy contract at startup."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert___RB___deploy_contract(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


# --- PPO config (hyperparameters unchanged from the HIM pipeline) -----------
_PPO_CFG = RslRlPpoAlgorithmCfg(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.01,
    num_learning_epochs=5,
    num_mini_batches=8,
    learning_rate=1.0e-3,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0,
)

_CRITIC_CFG = RslRlModelCfg(
    hidden_dims=(512, 256, 128),
    activation="elu",
    obs_normalization=False,
)


def __RB___ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Base PPO runner cfg for the __RB__ envs.

    Pair with :class:`__RBC__VelocityRunner` (60-dim one-step obs x 6 frames).
    """
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=False,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                # Per-dimension std in LINEAR space. "scalar" names the
                # parameterization (vs "log"), not the shape: rsl_rl builds
                # ``std_param = init_std * ones(output_dim)``, so this is a
                # 16-vector, one std per action dim. Checkpoints carry all 16.
                "std_type": "scalar",
                # Cap the std at 4.0 (rsl_rl's default max is 1e6, i.e.
                # unbounded) to close the wheel free-entropy channel: the wheel
                # action terms are scale 5.0 into a (-60, +60) velocity-target
                # clip, so |action| > 12 saturates, every reward gradient w.r.t.
                # a wheel action is identically zero out there, and entropy_coef
                # keeps paying to grow the std. Observed wheel std climbing
                # 1.18 -> 84.0 over 10.6k iters at a steady ~7e-3/iter while the
                # 12 leg dims sat at 0.68. ``Policy/mean_std`` averages all 16,
                # so this reads as a whole-policy runaway when it is not — log
                # the leg and wheel groups separately.
                #
                # 4.0 is where the wheel's usable range runs out: 3*sigma = 12 is
                # exactly the clip saturation point, so ~99.7% of samples land
                # where the reward can see them. Legs operate at 0.42-0.85, so
                # this never binds on them (a leg dim at 4.0 would be 1.0 rad of
                # noise at the 0.25 position scale).
                #
                # The cap bites in the gradient, not just at sampling time:
                # ``update()`` builds the Normal from
                # ``std_param.clamp(*std_range)`` and ``entropy`` reads that
                # Normal, so clamping zeroes the entropy gradient per-dim above
                # the cap.
                #
                # Warm starts: a checkpoint saved with std > 4.0 loads its raw
                # parameter unchanged, so the EFFECTIVE std is capped but the
                # stored number stays misleading until it decays back under 4.0.
                "std_range": (1e-6, 4.0),
            },
        ),
        critic=_CRITIC_CFG,
        algorithm=_PPO_CFG,
        experiment_name="mjlab/__RB___minimal_him_velocity",
        save_interval=100,
        num_steps_per_env=100,
        max_iterations=5_000,
        # Raw-action bound at the vecenv wrapper, clamped BEFORE env.step so
        # last_action obs, rate penalties and physics all see the bounded value.
        # 100 is the IsaacLab/controller contract value and a numerical-stability
        # bound only: unclamped, a raw-action/last_action feedback loop runs away
        # on the wheel slice (action_rate cascading -0.1 -> -1e6, Gaussian std ->
        # NaN, actions reaching ~1e8). The PHYSICAL wheel-speed bound is not here
        # — it is the velocity-target clip on the wheel action terms
        # (__RBU___WHEEL_VEL_LIMIT), enforced like a <velocity> ctrlrange.
        clip_actions=100.0,
    )


def __RB___phase1_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Runner cfg for phase1 (the registered high-speed task).

    The base cfg with ``num_steps_per_env`` 100 -> 24: 8192 envs x 24 steps =
    196k transitions per update. PPO algorithm constants are left at the base
    cfg's values; phase1 owns its own cfg so the shared builder is not retuned
    for its sake.
    """
    cfg = __RB___ppo_runner_cfg()
    cfg.num_steps_per_env = 24
    import os
    if os.environ.get("DARK_GAMMA"):          # F5 (plan file 03 F3): longer horizon for drift, 0.995 ~ 4 s
        cfg.algorithm.gamma = float(os.environ["DARK_GAMMA"])
    if os.environ.get("DARK_LAM"):
        cfg.algorithm.lam = float(os.environ["DARK_LAM"])
    return cfg

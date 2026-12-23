from __future__ import annotations
import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor

from go1rl.env import Go1VelocityEnv


class CommandCurriculumCallback(BaseCallback):
    """Widen velocity commands as training progresses."""

    def __init__(self, total_timesteps: int, stages: list[dict], verbose: int = 0):
        super().__init__(verbose)
        self.total_timesteps = max(int(total_timesteps), 1)
        self.stages = stages
        self._stage_idx = -1

    def _apply_stage(self, stage: dict):
        # VecNormalize wraps the VecEnv; prefer env_method when available.
        applied = False
        try:
            self.training_env.env_method(
                "set_command_ranges",
                stage["vx"],
                stage["vy"],
                stage["yaw"],
            )
            applied = True
        except Exception:
            pass
        if not applied:
            envs = getattr(self.training_env, "venv", self.training_env)
            raw_envs = getattr(envs, "envs", None)
            if raw_envs is None:
                raw_envs = [envs]
            for env in raw_envs:
                while hasattr(env, "env"):
                    env = env.env
                if hasattr(env, "set_command_ranges"):
                    env.set_command_ranges(stage["vx"], stage["vy"], stage["yaw"])
        if self.verbose:
            print(f"[curriculum] stage -> vx={stage['vx']} vy={stage['vy']} yaw={stage['yaw']}")

    def _on_training_start(self) -> None:
        self._maybe_update(force=True)

    def _on_step(self) -> bool:
        self._maybe_update(force=False)
        return True

    def _maybe_update(self, force: bool):
        progress = min(1.0, float(self.num_timesteps) / self.total_timesteps)
        idx = 0
        for i, stage in enumerate(self.stages):
            if progress >= stage["progress"]:
                idx = i
        if force or idx != self._stage_idx:
            self._stage_idx = idx
            self._apply_stage(self.stages[idx])


def make_env_fn(
    rank: int,
    seed: int,
    domain_rand: bool,
    random_push_prob: float,
    vx_range: tuple[float, float],
    vy_range: tuple[float, float],
    yaw_range: tuple[float, float],
):
    def _init():
        env = Go1VelocityEnv(
            seed=seed + rank,
            domain_rand=domain_rand,
            random_push_prob=random_push_prob,
            vx_range=vx_range,
            vy_range=vy_range,
            yaw_range=yaw_range,
        )
        return Monitor(env)
    return _init


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=str, default="artifacts")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--resume", type=str, default="", help="Path to existing go1_ppo.zip")
    p.add_argument("--stats", type=str, default="", help="Path to existing vecnormalize.pkl")
    p.add_argument("--domain-rand", action="store_true")
    p.add_argument("--train-push", action="store_true", help="Random external pushes while training")
    p.add_argument("--push-prob", type=float, default=0.002, help="Per-step push probability")
    p.add_argument("--curriculum", action="store_true", help="Gradually widen command ranges")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.005)
    args = p.parse_args()

    out = Path(args.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "tb").mkdir(parents=True, exist_ok=True)

    # Stage-0 ranges (also used when curriculum is off / baseline).
    vx0, vy0, yaw0 = (0.25, 0.85), (-0.20, 0.20), (-0.60, 0.60)
    push_prob = args.push_prob if args.train_push else 0.0

    env_fns = [
        make_env_fn(i, args.seed, args.domain_rand, push_prob, vx0, vy0, yaw0)
        for i in range(args.n_envs)
    ]
    if args.n_envs > 1:
        venv = SubprocVecEnv(env_fns, start_method="spawn")
    else:
        venv = DummyVecEnv(env_fns)

    resume = Path(args.resume) if args.resume else None
    stats = Path(args.stats) if args.stats else (out / "vecnormalize.pkl" if resume else None)

    if resume and stats and stats.exists():
        venv = VecNormalize.load(str(stats), venv)
        venv.training = True
        venv.norm_reward = True
        print(f"Loaded VecNormalize stats from {stats}")
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    if resume and resume.exists():
        model = PPO.load(
            str(resume),
            env=venv,
            device=args.device,
            tensorboard_log=str(out / "tb"),
        )
        # Allow LR / entropy overrides on resume.
        model.learning_rate = args.lr
        model.ent_coef = args.ent_coef
        print(f"Resumed policy from {resume} at timesteps={model.num_timesteps}")
        reset_num_timesteps = False
        tb_name = "go1_velocity_ppo_cont"
    else:
        model = PPO(
            "MlpPolicy",
            venv,
            learning_rate=args.lr,
            n_steps=1024,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            tensorboard_log=str(out / "tb"),
            verbose=1,
            seed=args.seed,
            device=args.device,
        )
        reset_num_timesteps = True
        tb_name = "go1_velocity_ppo"

    checkpoint = CheckpointCallback(
        save_freq=max(50_000 // args.n_envs, 1),
        save_path=str(out / "checkpoints"),
        name_prefix="go1_ppo",
        save_vecnormalize=True,
    )
    callbacks = [checkpoint]
    if args.curriculum:
        # progress is relative to THIS run's requested timesteps.
        stages = [
            {"progress": 0.00, "vx": (0.20, 0.60), "vy": (-0.10, 0.10), "yaw": (-0.35, 0.35)},
            {"progress": 0.25, "vx": (0.25, 0.85), "vy": (-0.20, 0.20), "yaw": (-0.60, 0.60)},
            {"progress": 0.55, "vx": (0.30, 1.10), "vy": (-0.30, 0.30), "yaw": (-0.90, 0.90)},
            {"progress": 0.80, "vx": (0.35, 1.30), "vy": (-0.35, 0.35), "yaw": (-1.10, 1.10)},
        ]
        callbacks.append(CommandCurriculumCallback(args.timesteps, stages, verbose=1))

    model.learn(
        total_timesteps=args.timesteps,
        callback=CallbackList(callbacks),
        tb_log_name=tb_name,
        progress_bar=True,
        reset_num_timesteps=reset_num_timesteps,
    )
    model.save(out / "go1_ppo")
    venv.save(out / "vecnormalize.pkl")
    print(f"Saved policy: {out / 'go1_ppo.zip'}")
    print(f"Saved observation statistics: {out / 'vecnormalize.pkl'}")
    print(f"Total timesteps now: {model.num_timesteps}")
    venv.close()


if __name__ == "__main__":
    main()

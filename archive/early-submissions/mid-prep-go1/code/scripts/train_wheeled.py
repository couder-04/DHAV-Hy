from __future__ import annotations
import argparse
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from go1rl.wheeled_env import Go1WheeledEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=300_000)
    p.add_argument("--out", type=str, default="artifacts_partc")
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tb").mkdir(exist_ok=True)

    def make():
        return Monitor(Go1WheeledEnv())

    venv = DummyVecEnv([make])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
        tensorboard_log=str(out / "tb"),
        verbose=1,
        device=args.device,
    )
    model.learn(total_timesteps=args.timesteps, progress_bar=True, tb_log_name="go1_wheeled_ppo")
    model.save(out / "go1_wheeled_ppo")
    venv.save(out / "vecnormalize_wheeled.pkl")
    print(f"Saved {out / 'go1_wheeled_ppo.zip'} and vecnormalize_wheeled.pkl")
    venv.close()


if __name__ == "__main__":
    main()

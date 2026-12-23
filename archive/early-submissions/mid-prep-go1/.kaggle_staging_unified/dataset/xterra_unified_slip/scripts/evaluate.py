from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from go1rl.env import Go1VelocityEnv


def run_episode(model, vec, push=False, seed=0, max_steps=600):
    base_env = Go1VelocityEnv(push=push, seed=seed, max_episode_s=max_steps * 0.02 + 0.1)
    # Load the exact observation normalizer into a one-env wrapper.
    one = DummyVecEnv([lambda: base_env])
    one = VecNormalize.load(args.stats, one)
    one.training = False
    one.norm_reward = False

    obs, _ = base_env.reset(seed=seed)
    speeds, errors, uprights = [], [], []
    survived = 0
    for step in range(max_steps):
        normalized = one.normalize_obs(obs.reshape(1, -1))
        action, _ = model.predict(normalized, deterministic=True)
        obs, reward, terminated, truncated, info = base_env.step(action.reshape(-1))
        speeds.append(info["forward_speed"])
        errors.append(abs(info["forward_speed"] - info["command_vx"]))
        uprights.append(info["upright"])
        survived += 1
        if terminated or truncated:
            break
    result = {
        "push": bool(push),
        "steps": survived,
        "survival_s": survived * base_env.policy_dt,
        "mean_forward_speed_mps": float(np.mean(speeds)) if speeds else 0.0,
        "mean_abs_vx_tracking_error_mps": float(np.mean(errors)) if errors else 0.0,
        "mean_upright_cosine": float(np.mean(uprights)) if uprights else 0.0,
        "min_upright_cosine": float(np.min(uprights)) if uprights else 0.0,
        "fell": bool(survived < max_steps and (base_env.data.qpos[2] < 0.18 or base_env._upright_score() < 0.45)),
    }
    one.close()
    return result


def main():
    global args
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/go1_ppo.zip")
    p.add_argument("--stats", default="artifacts/vecnormalize.pkl")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--push", action="store_true", help="Apply a 45 N lateral push for 0.1 s")
    args = p.parse_args()

    model = PPO.load(args.model, device="cpu")
    rows = [run_episode(model, None, push=args.push, seed=i, max_steps=args.steps)
            for i in range(args.episodes)]
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    with open(out / "evaluation_episodes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "episodes": len(rows),
        "push_test": bool(args.push),
        "mean_forward_speed_mps": float(np.mean([r["mean_forward_speed_mps"] for r in rows])),
        "mean_abs_vx_tracking_error_mps": float(np.mean([r["mean_abs_vx_tracking_error_mps"] for r in rows])),
        "mean_survival_s": float(np.mean([r["survival_s"] for r in rows])),
        "fall_rate": float(np.mean([r["fell"] for r in rows])),
        "mean_upright_cosine": float(np.mean([r["mean_upright_cosine"] for r in rows])),
    }
    with open(out / "evaluation.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

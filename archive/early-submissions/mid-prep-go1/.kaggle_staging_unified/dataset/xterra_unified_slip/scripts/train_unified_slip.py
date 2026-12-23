"""Train unified slip-aware PPO (+ optional CTS student) on wheeled Go1."""
from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
)
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from go1rl.cts import CTSDistillCallback, make_unified_env


class CommandCurriculumCallback(BaseCallback):
    """Widen vx and gate yaw-at-speed as training progresses."""

    def __init__(self, total_timesteps: int, stages: list[dict], verbose: int = 0):
        super().__init__(verbose)
        self.total_timesteps = max(int(total_timesteps), 1)
        self.stages = stages
        self._stage_idx = -1

    def _apply_stage(self, stage: dict):
        try:
            self.training_env.env_method(
                "set_command_ranges",
                stage["vx"],
                stage["vy"],
                stage["yaw"],
            )
        except Exception:
            envs = getattr(self.training_env, "venv", self.training_env)
            raw_envs = getattr(envs, "envs", [envs])
            for env in raw_envs:
                while hasattr(env, "env"):
                    env = env.env
                if hasattr(env, "set_command_ranges"):
                    env.set_command_ranges(stage["vx"], stage["vy"], stage["yaw"])
        if self.verbose:
            print(
                f"[curriculum] stage -> vx={stage['vx']} "
                f"vy={stage['vy']} yaw={stage['yaw']}"
            )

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


CURRICULUM_STAGES = [
    # stand / crawl
    {"progress": 0.00, "vx": (0.10, 0.45), "vy": (-0.05, 0.05), "yaw": (-0.20, 0.20)},
    # roll
    {"progress": 0.20, "vx": (0.25, 0.80), "vy": (-0.10, 0.10), "yaw": (-0.35, 0.35)},
    # accelerate
    {"progress": 0.40, "vx": (0.40, 1.20), "vy": (-0.15, 0.15), "yaw": (-0.45, 0.45)},
    # yaw-at-speed
    {"progress": 0.65, "vx": (0.50, 1.60), "vy": (-0.20, 0.20), "yaw": (-0.70, 0.70)},
    # dash hold (still pre–Tao-scale; envelope caps wheel torque)
    {"progress": 0.85, "vx": (0.60, 2.00), "vy": (-0.20, 0.20), "yaw": (-0.80, 0.80)},
]


def _build_venv(
    n_envs: int,
    seed: int,
    privileged: bool,
    domain_rand: bool,
    push_prob: float,
    vx0,
    vy0,
    yaw0,
    weights,
):
    env_fns = [
        make_unified_env(
            rank=i,
            seed=seed,
            privileged=privileged,
            domain_rand=domain_rand,
            random_push_prob=push_prob,
            vx_range=vx0,
            vy_range=vy0,
            yaw_range=yaw0,
            reward_weights=weights,
        )
        for i in range(n_envs)
    ]
    if n_envs > 1:
        return SubprocVecEnv(env_fns, start_method="spawn")
    return DummyVecEnv(env_fns)


def _make_ppo(venv, args, tb_name: str) -> PPO:
    return PPO(
        "MlpPolicy",
        venv,
        learning_rate=args.lr,
        n_steps=min(1024, max(64, args.timesteps // 4)) if args.smoke else 1024,
        batch_size=64 if args.smoke else 256,
        n_epochs=4 if args.smoke else 10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        tensorboard_log=str(Path(args.out) / "tb"),
        verbose=1,
        seed=args.seed,
        device=args.device,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timesteps", type=int, default=500_000)
    p.add_argument("--n-envs", type=int, default=2)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=str, default="artifacts_unified_slip")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.008)
    p.add_argument("--curriculum", action="store_true")
    p.add_argument("--domain-rand", action="store_true")
    p.add_argument("--train-push", action="store_true")
    p.add_argument("--push-prob", type=float, default=0.002)
    p.add_argument(
        "--cts",
        action="store_true",
        help="Concurrent teacher (privileged) + student distill",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny run to verify the stack (overrides timesteps to 5k)",
    )
    p.add_argument("--w1", type=float, default=2.0)
    p.add_argument("--w2", type=float, default=1.0)
    p.add_argument("--w3", type=float, default=1.2)
    p.add_argument("--w4", type=float, default=0.4)
    p.add_argument("--w5", type=float, default=0.3)
    args = p.parse_args()

    if args.smoke:
        args.timesteps = min(args.timesteps, 5_000)
        args.n_envs = 1
        args.curriculum = True
        args.domain_rand = True
        args.cts = True

    out = Path(args.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "tb").mkdir(parents=True, exist_ok=True)

    weights = (args.w1, args.w2, args.w3, args.w4, args.w5)
    vx0, vy0, yaw0 = CURRICULUM_STAGES[0]["vx"], CURRICULUM_STAGES[0]["vy"], CURRICULUM_STAGES[0]["yaw"]
    push_prob = args.push_prob if args.train_push or args.smoke else 0.0

    # --- student env (deployed policy) ---
    student_venv = _build_venv(
        args.n_envs, args.seed, False, args.domain_rand, push_prob, vx0, vy0, yaw0, weights
    )
    student_venv = VecNormalize(
        student_venv, norm_obs=True, norm_reward=True, clip_obs=10.0
    )
    student = _make_ppo(student_venv, args, "unified_slip_student")

    teacher = None
    teacher_venv = None
    if args.cts:
        teacher_venv = _build_venv(
            args.n_envs,
            args.seed + 100,
            True,
            args.domain_rand,
            push_prob,
            vx0,
            vy0,
            yaw0,
            weights,
        )
        teacher_venv = VecNormalize(
            teacher_venv, norm_obs=True, norm_reward=True, clip_obs=10.0
        )
        teacher = _make_ppo(teacher_venv, args, "unified_slip_teacher")

    checkpoint = CheckpointCallback(
        save_freq=max(25_000 // max(args.n_envs, 1), 1),
        save_path=str(out / "checkpoints"),
        name_prefix="unified_slip_student",
        save_vecnormalize=True,
    )
    callbacks: list = [checkpoint]
    if args.curriculum:
        callbacks.append(
            CommandCurriculumCallback(args.timesteps, CURRICULUM_STAGES, verbose=1)
        )

    if args.cts and teacher is not None:
        # Interleaved concurrent training: teacher chunk then student chunk + distill.
        chunk = max(args.timesteps // 5, student.n_steps * args.n_envs)
        remaining = args.timesteps
        distill = CTSDistillCallback(
            teacher,
            distill_freq=max(chunk // 4, student.n_steps * args.n_envs),
            distill_epochs=2 if not args.smoke else 1,
            verbose=1,
        )
        first = True
        while remaining > 0:
            step = min(chunk, remaining)
            # Teacher curriculum mirrors student progress.
            if args.curriculum:
                prog = 1.0 - (remaining / args.timesteps)
                # Temporarily drive teacher curriculum by faking timesteps via stages.
                idx = 0
                for i, stage in enumerate(CURRICULUM_STAGES):
                    if prog >= stage["progress"]:
                        idx = i
                st = CURRICULUM_STAGES[idx]
                teacher_venv.env_method(
                    "set_command_ranges", st["vx"], st["vy"], st["yaw"]
                )

            teacher.learn(
                total_timesteps=step,
                callback=None,
                tb_log_name="unified_slip_teacher",
                progress_bar=not args.smoke,
                reset_num_timesteps=first,
            )
            student.learn(
                total_timesteps=step,
                callback=CallbackList(callbacks + [distill]),
                tb_log_name="unified_slip_student",
                progress_bar=not args.smoke,
                reset_num_timesteps=first,
            )
            first = False
            remaining -= step
            print(f"[CTS] interleaved progress: {args.timesteps - remaining}/{args.timesteps}")
    else:
        student.learn(
            total_timesteps=args.timesteps,
            callback=CallbackList(callbacks),
            tb_log_name="unified_slip_student",
            progress_bar=True,
            reset_num_timesteps=True,
        )

    student.save(out / "unified_slip_student")
    student_venv.save(out / "vecnormalize_student.pkl")
    if teacher is not None:
        teacher.save(out / "unified_slip_teacher")
        teacher_venv.save(out / "vecnormalize_teacher.pkl")

    print(f"Saved student: {out / 'unified_slip_student.zip'}")
    print(f"Saved stats:   {out / 'vecnormalize_student.pkl'}")
    if teacher is not None:
        print(f"Saved teacher: {out / 'unified_slip_teacher.zip'}")

    student_venv.close()
    if teacher_venv is not None:
        teacher_venv.close()


if __name__ == "__main__":
    main()

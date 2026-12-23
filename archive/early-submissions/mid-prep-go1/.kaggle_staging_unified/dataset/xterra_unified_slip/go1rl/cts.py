"""Lightweight Concurrent Teacher–Student (CTS) helpers for unified slip PPO.

Teacher observes student_obs ‖ privileged; student sees proprio only.
Both train with PPO; a distill callback pushes student actions toward the
teacher (concurrent RL + imitation), approximating Wang et al. CTS without
a full custom PPO loop.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from gymnasium import Wrapper, spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from go1rl.unified_slip_env import (
    PRIVILEGED_DIM,
    STUDENT_OBS_DIM,
    TEACHER_OBS_DIM,
    Go1UnifiedSlipEnv,
)


def _raw_unified(env) -> Go1UnifiedSlipEnv:
    raw = env
    while hasattr(raw, "env"):
        raw = raw.env
    if not isinstance(raw, Go1UnifiedSlipEnv):
        raise TypeError(f"Expected Go1UnifiedSlipEnv, got {type(raw)}")
    return raw


class PrivilegedObsWrapper(Wrapper):
    """Force privileged (teacher) observation space on a unified slip env."""

    def __init__(self, env):
        super().__init__(env)
        _raw_unified(env).privileged = True
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(TEACHER_OBS_DIM,), dtype=np.float32
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._ensure_teacher(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._ensure_teacher(obs), reward, terminated, truncated, info

    def _ensure_teacher(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        if obs.shape[0] == TEACHER_OBS_DIM:
            return obs
        raw = _raw_unified(self)
        R = raw._body_rotation()
        body_vx = float((R.T @ raw.data.qvel[0:3])[0])
        priv = raw._privileged_vec(body_vx).astype(np.float32)
        return np.concatenate([obs[:STUDENT_OBS_DIM], priv]).astype(np.float32)


class StudentObsWrapper(Wrapper):
    """Strip privileged features so the student sees proprio only."""

    def __init__(self, env):
        super().__init__(env)
        _raw_unified(env).privileged = False
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(STUDENT_OBS_DIM,), dtype=np.float32
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._to_student(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._to_student(obs), reward, terminated, truncated, info

    @staticmethod
    def _to_student(obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        return obs[:STUDENT_OBS_DIM].astype(np.float32)


def make_unified_env(
    *,
    rank: int = 0,
    seed: int = 0,
    privileged: bool = False,
    domain_rand: bool = False,
    random_push_prob: float = 0.0,
    vx_range: tuple[float, float] = (0.20, 0.70),
    vy_range: tuple[float, float] = (-0.10, 0.10),
    yaw_range: tuple[float, float] = (-0.35, 0.35),
    reward_weights: tuple[float, float, float, float, float] = (
        2.0,
        1.0,
        1.2,
        0.4,
        0.3,
    ),
    max_episode_s: float = 12.0,
) -> Callable:
    """Factory returning a thunk that builds a Monitor-wrapped env."""

    def _init():
        from stable_baselines3.common.monitor import Monitor

        env = Go1UnifiedSlipEnv(
            seed=seed + rank,
            privileged=privileged,
            domain_rand=domain_rand,
            random_push_prob=random_push_prob,
            vx_range=vx_range,
            vy_range=vy_range,
            yaw_range=yaw_range,
            reward_weights=reward_weights,
            max_episode_s=max_episode_s,
        )
        if privileged:
            env = PrivilegedObsWrapper(env)
        else:
            env = StudentObsWrapper(env)
        return Monitor(env)

    return _init


class CTSDistillCallback(BaseCallback):
    """Fit student policy mean actions toward the teacher (concurrent distill).

    Uses live student-env states: student obs from proprio, teacher obs =
    student_obs ‖ privileged queried via env_method on the unified env.
    """

    def __init__(
        self,
        teacher: PPO,
        distill_freq: int = 2048,
        distill_epochs: int = 2,
        lr: float = 3e-4,
        loss_coef: float = 1.0,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.teacher = teacher
        self.distill_freq = max(int(distill_freq), 1)
        self.distill_epochs = int(distill_epochs)
        self.loss_coef = float(loss_coef)
        self._lr = lr
        self._opt = None
        self._last_distill = 0

    def _on_training_start(self) -> None:
        self._opt = torch.optim.Adam(self.model.policy.parameters(), lr=self._lr)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_distill < self.distill_freq:
            return True
        self._last_distill = self.num_timesteps
        self._distill_once()
        return True

    def _live_obs_pair(self) -> tuple[np.ndarray, np.ndarray] | None:
        venv = self.model.get_env()
        try:
            student_list = venv.env_method("student_obs_now")
            teacher_list = venv.env_method("teacher_obs_now")
        except Exception as exc:
            if self.verbose:
                print(f"[CTS] env_method failed: {exc}")
            return None
        if not student_list or not teacher_list:
            return None
        student_obs = np.stack(
            [np.asarray(o, dtype=np.float32).reshape(-1)[:STUDENT_OBS_DIM]
             for o in student_list],
            axis=0,
        )
        teacher_obs = np.stack(
            [np.asarray(o, dtype=np.float32).reshape(-1)[:TEACHER_OBS_DIM]
             for o in teacher_list],
            axis=0,
        )
        return student_obs, teacher_obs

    def _distill_once(self):
        pair = self._live_obs_pair()
        if pair is None or self._opt is None:
            return
        student_obs, teacher_obs = pair

        # Policies were trained under VecNormalize — normalize before forward.
        s_env = self.model.get_env()
        t_env = self.teacher.get_env()
        if hasattr(s_env, "normalize_obs"):
            student_obs = s_env.normalize_obs(student_obs)
        if hasattr(t_env, "normalize_obs"):
            teacher_obs = t_env.normalize_obs(teacher_obs)

        device = self.model.device
        with torch.no_grad():
            t_obs = torch.as_tensor(teacher_obs, device=self.teacher.device)
            t_dist = self.teacher.policy.get_distribution(t_obs)
            t_act = t_dist.distribution.mean.detach()
            if t_act.device != device:
                t_act = t_act.to(device)

        self.model.policy.train()
        losses = []
        for _ in range(self.distill_epochs):
            s_obs = torch.as_tensor(student_obs, device=device)
            s_dist = self.model.policy.get_distribution(s_obs)
            s_mean = s_dist.distribution.mean
            loss = self.loss_coef * torch.mean((s_mean - t_act) ** 2)
            self._opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.policy.parameters(), 0.5)
            self._opt.step()
            losses.append(float(loss.item()))

        mean_loss = float(np.mean(losses))
        if self.verbose:
            print(
                f"[CTS] distill @ {self.num_timesteps}: "
                f"mse={mean_loss:.5f} n={student_obs.shape[0]}"
            )
        if self.logger is not None:
            self.logger.record("cts/distill_mse", mean_loss)


def student_obs_now(self) -> np.ndarray:
    """Gymnasium-wrapper-friendly: always return student (proprio) obs."""
    raw = self if isinstance(self, Go1UnifiedSlipEnv) else _raw_unified(self)
    return raw._get_student_obs()


def teacher_obs_now(self) -> np.ndarray:
    """Gymnasium-wrapper-friendly: student obs ‖ privileged."""
    raw = self if isinstance(self, Go1UnifiedSlipEnv) else _raw_unified(self)
    student = raw._get_student_obs()
    R = raw._body_rotation()
    body_vx = float((R.T @ raw.data.qvel[0:3])[0])
    priv = raw._privileged_vec(body_vx).astype(np.float32)
    return np.concatenate([student, priv]).astype(np.float32)


# Attach helpers so VecEnv.env_method can resolve them through wrappers.
Go1UnifiedSlipEnv.student_obs_now = student_obs_now  # type: ignore[attr-defined]
Go1UnifiedSlipEnv.teacher_obs_now = teacher_obs_now  # type: ignore[attr-defined]

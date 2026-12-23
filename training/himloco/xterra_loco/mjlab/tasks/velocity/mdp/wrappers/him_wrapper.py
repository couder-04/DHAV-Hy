"""HimlocoVecEnvWrapper: Environment adapter for the Hybrid Internal Model (HIM).

Maintains a deque buffer of historical single-step observations and formats
the history into the required `term_major_oldest_first` layout.

CRITICAL: On reset, detects which environments reset and backfills their entire
history buffer with the first observation of the new episode (NO zeros).
"""

from __future__ import annotations

import collections
from typing import Any
import warnings
import torch
from tensordict import TensorDict

from rsl_rl.env import VecEnv


class HimlocoVecEnvWrapper(VecEnv):
    """Vectorized environment wrapper for HIMLoco.

    Ensures:
    - 60-dims single-step obs.
    - 6 frames history stacked in `term_major_oldest_first` layout (360 dims).
    - Episode reset backfills all 6 history slots with the initial observation (NO zeros).
    """

    def __init__(
        self,
        env: Any,
        history_len: int = 6,
        num_one_step_obs: int = 60,
        term_dims: list[int] | tuple[int, ...] = (3, 3, 3, 16, 16, 16, 3),
        clip_actions: float | None = None,
    ) -> None:
        self.env = env
        self.history_len = history_len
        self.num_one_step_obs = num_one_step_obs
        self.term_dims = list(term_dims)
        self.clip_actions = clip_actions
        self.nonfinite_observation_values = 0
        self.nonfinite_reward_values = 0
        self._warned_nonfinite_observation = False
        self._warned_nonfinite_reward = False

        # Pull attributes from underlying environment
        unwrapped = getattr(env, "unwrapped", env)
        self.num_envs = getattr(env, "num_envs", getattr(unwrapped, "num_envs", 1))
        self.device = torch.device(getattr(env, "device", getattr(unwrapped, "device", "cpu")))
        self.max_episode_length = getattr(env, "max_episode_length", getattr(unwrapped, "max_episode_length", 1000))

        if hasattr(unwrapped, "action_manager"):
            self.num_actions = unwrapped.action_manager.total_action_dim
        else:
            self.num_actions = getattr(env, "num_actions", 16)

        # Deque buffer storing the last `history_len` frames of shape [num_envs, 60]
        self.obs_history_deque: collections.deque[torch.Tensor] = collections.deque(maxlen=self.history_len)

        # Seed initial history via reset
        self.reset()

    @property
    def unwrapped(self):
        return getattr(self.env, "unwrapped", self.env)

    @property
    def cfg(self):
        return getattr(self.env, "cfg", getattr(self.unwrapped, "cfg", None))

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.unwrapped.episode_length_buf = value

    def seed(self, seed: int = -1) -> int:
        if hasattr(self.unwrapped, "seed"):
            return self.unwrapped.seed(seed)
        return seed

    def close(self) -> None:
        return self.env.close()

    def _extract_single_step_obs(self, obs_dict: dict | TensorDict) -> torch.Tensor:
        """Extracts the 60-dim single-step observation frame from the environment output."""
        if "current_obs" in obs_dict:
            return self._finite_observation(obs_dict["current_obs"])
        if "actor" in obs_dict:
            actor_obs = obs_dict["actor"]
            if actor_obs.shape[-1] == self.num_one_step_obs:
                return self._finite_observation(actor_obs)
            elif actor_obs.shape[-1] == self.num_one_step_obs * self.history_len:
                # Extract newest frame from term_major_oldest_first stacked obs
                return self._finite_observation(self._extract_newest_frame(actor_obs))
            else:
                return self._finite_observation(actor_obs[..., :self.num_one_step_obs])
        # Fallback to critic frame slice or first 60 dims
        if "critic" in obs_dict and obs_dict["critic"].shape[-1] >= self.num_one_step_obs:
            return self._finite_observation(obs_dict["critic"][..., :self.num_one_step_obs])
        raise ValueError(f"Unable to extract single step observation of dimension {self.num_one_step_obs}")

    def _finite_observation(self, observation: torch.Tensor) -> torch.Tensor:
        """Keep a corrupt sensor sample from making the policy distribution NaN."""
        invalid = ~torch.isfinite(observation)
        if invalid.any():
            count = int(invalid.sum().item())
            self.nonfinite_observation_values += count
            if not self._warned_nonfinite_observation:
                warnings.warn(
                    "Non-finite observation values were replaced before entering "
                    "the policy history. Check termination and sensor diagnostics; "
                    f"first affected batch contained {count} values.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_nonfinite_observation = True
            observation = torch.nan_to_num(
                observation, nan=0.0, posinf=100.0, neginf=-100.0
            )
        return observation

    def _finite_reward(self, reward: torch.Tensor) -> torch.Tensor:
        """Prevent a non-finite terminal reward from poisoning PPO returns."""
        invalid = ~torch.isfinite(reward)
        if invalid.any():
            count = int(invalid.sum().item())
            self.nonfinite_reward_values += count
            if not self._warned_nonfinite_reward:
                warnings.warn(
                    "Non-finite rewards were replaced with zero before entering "
                    "PPO storage. Check reward and termination diagnostics; "
                    f"first affected batch contained {count} values.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_nonfinite_reward = True
            reward = torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0)
        return reward

    def _extract_newest_frame(self, term_major_hist: torch.Tensor) -> torch.Tensor:
        """Extract newest 60-dim frame from 360-dim term_major_oldest_first history."""
        slices = []
        w = 0
        for d in self.term_dims:
            term_slice = term_major_hist[:, w : w + d * self.history_len]
            newest = term_slice[:, (self.history_len - 1) * d : self.history_len * d]
            slices.append(newest)
            w += d * self.history_len
        return torch.cat(slices, dim=-1)

    def _build_term_major_history(self) -> torch.Tensor:
        """Builds [num_envs, 360] tensor in term_major_oldest_first layout from deque."""
        frames = list(self.obs_history_deque)
        term_slices = []
        offset = 0
        for d in self.term_dims:
            for f in frames:
                term_slices.append(f[:, offset : offset + d])
            offset += d
        return torch.cat(term_slices, dim=-1)

    def _process_obs(self, obs_dict: dict | TensorDict) -> TensorDict:
        """Formats observations dictionary for HIMActorCritic and HIMPPO."""
        current_obs = self.obs_history_deque[-1]
        obs_history = self._build_term_major_history()

        critic_obs = obs_dict["critic"] if "critic" in obs_dict else obs_dict.get("obs", current_obs)
        critic_obs = self._finite_observation(critic_obs)

        out_dict = {
            "current_obs": current_obs,
            "obs_history": obs_history,
            "actor": obs_history,  # 360 dims in term_major_oldest_first
            "critic": critic_obs,
        }

        # Slices from privileged critic observation
        if critic_obs.shape[-1] >= 63:
            # critic[:, 60:63] is base_lin_vel scaled by 2.0; estimator predicts true velocity
            out_dict["gt_vel"] = critic_obs[:, 60:63].clone() * 0.5
            out_dict["privileged_obs"] = critic_obs[:, 60:].clone()

        return TensorDict(out_dict, batch_size=[self.num_envs])

    def reset(self, env_ids: torch.Tensor | None = None) -> tuple[TensorDict, dict]:
        """Resets environments and backfills their entire history buffer with the first observation."""
        if hasattr(self.env, "reset"):
            res = self.env.reset()
            if isinstance(res, tuple):
                obs_raw, extras = res
            else:
                obs_raw, extras = res, {}
        else:
            obs_raw = self.env.get_observations()
            extras = {}

        if isinstance(obs_raw, tuple):
            obs_dict = obs_raw[0]
        else:
            obs_dict = obs_raw

        first_frame = self._extract_single_step_obs(obs_dict).clone()

        if env_ids is None or len(self.obs_history_deque) < self.history_len:
            # Full fleet reset: clear and backfill all slots
            self.obs_history_deque.clear()
            for _ in range(self.history_len):
                self.obs_history_deque.append(first_frame.clone())
        else:
            # Partial reset for specific environments
            for past_frame in self.obs_history_deque:
                past_frame[env_ids] = first_frame[env_ids]

        return self._process_obs(obs_dict), extras

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Steps environment, updates history buffer, and backfills reset environments."""
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)

        res = self.env.step(actions)
        if len(res) == 4:
            obs_raw, rew, dones, extras = res
        elif len(res) == 5:
            obs_raw, rew, terminated, truncated, extras = res
            dones = (terminated | truncated).to(dtype=torch.long)
        else:
            raise ValueError(f"Unexpected env.step return length: {len(res)}")

        rew = self._finite_reward(rew)

        if isinstance(obs_raw, tuple):
            obs_dict = obs_raw[0]
        else:
            obs_dict = obs_raw

        new_frame = self._extract_single_step_obs(obs_dict).clone()

        # CRITICAL: Detect which environments reset (dones > 0) and backfill their history
        reset_mask = dones > 0
        if reset_mask.any():
            reset_ids = reset_mask.nonzero(as_tuple=False).squeeze(-1)
            for past_frame in self.obs_history_deque:
                past_frame[reset_ids] = new_frame[reset_ids]

        # Append latest observation frame
        self.obs_history_deque.append(new_frame)

        processed_obs = self._process_obs(obs_dict)
        return processed_obs, rew, dones, extras

    def get_observations(self) -> TensorDict:
        obs_dict = getattr(self.env, "get_observations")()
        return self._process_obs(obs_dict)

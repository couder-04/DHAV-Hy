"""HIM Actor-Critic module for the Hybrid Internal Model (HIM) architecture.

Combines the HIMEstimator with:
1. Actor MLP: maps [current_obs (60) + estimator_out (19)] = 79 dims -> 16 actions.
2. Critic MLP: maps [current_obs (60) + privileged_obs (X)] -> 1 value.
"""

from __future__ import annotations

import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from .him_estimator import HIMEstimator


class HIMActor(nn.Module):
    """Actor network incorporating the HIMEstimator.

    Input:
        - current_obs: [batch_size, 60]
        - obs_history: [batch_size, 360]
    Processing:
        - estimator(obs_history) -> [batch_size, 19]
        - concat(current_obs, estimator_out) -> [batch_size, 79]
        - MLP [79 -> 256 -> 128 -> 16] with ELU -> action mean [batch_size, 16]
        - learnable log_std clamped to std in (1e-6, 4.0)
    """

    def __init__(
        self,
        num_one_step_obs: int = 60,
        num_obs_history: int = 360,
        num_actions: int = 16,
        estimator_latent_dim: int = 19,
        actor_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        activation: str = "elu",
        init_std: float = 1.0,
        std_min: float = 1e-6,
        std_max: float = 4.0,
        estimator: HIMEstimator | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.num_one_step_obs = num_one_step_obs
        self.num_obs_history = num_obs_history
        self.num_actions = num_actions
        self.std_min = std_min
        self.std_max = std_max
        self.is_recurrent = False

        # Estimator
        self.estimator = estimator if estimator is not None else HIMEstimator(
            input_dim=num_obs_history,
            output_dim=estimator_latent_dim,
        )

        # Actor MLP: [60 + 19 = 79 -> 256 -> 128 -> 16]
        actor_input_dim = num_one_step_obs + estimator_latent_dim
        act_cls = getattr(nn, activation.upper(), nn.ELU)

        layers: list[nn.Module] = []
        curr_dim = actor_input_dim
        for h_dim in actor_hidden_dims:
            layers.append(nn.Linear(curr_dim, h_dim))
            layers.append(act_cls())
            curr_dim = h_dim
        layers.append(nn.Linear(curr_dim, num_actions))
        self.mlp = nn.Sequential(*layers)

        # Learnable log_std parameter
        init_log_std = math.log(max(init_std, 1e-5))
        self.log_std = nn.Parameter(init_log_std * torch.ones(num_actions))

        self.output_distribution_params: tuple[torch.Tensor, torch.Tensor] = ()
        self.output_entropy: torch.Tensor = torch.tensor(0.0)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.414)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Small gain on the final action layer for soft initial actions
        if isinstance(self.mlp[-1], nn.Linear):
            nn.init.orthogonal_(self.mlp[-1].weight, gain=0.01)

    # --- rsl-rl model API ------------------------------------------------
    # PPO drives its models through MLPModel's interface. These three are
    # called on every transition (and every log line) regardless of
    # ``obs_normalization``, so a plain nn.Module needs them explicitly.
    def update_normalization(self, obs: torch.Tensor | dict | TensorDict) -> None:
        """No-op: ``obs_normalization`` is off for this model."""
        return None

    def reset(
        self,
        dones: torch.Tensor | None = None,
        hidden_state: tuple | None = None,
    ) -> None:
        """No-op: the HIM actor is feedforward (no recurrent state)."""
        return None

    @property
    def output_std(self) -> torch.Tensor:
        """Action std for rsl-rl's ``Policy/mean_std`` logging."""
        return self.get_std().detach()

    def get_std(self) -> torch.Tensor:
        """Standard deviation clamped to (1e-6, 4.0)."""
        return torch.exp(self.log_std).clamp(min=self.std_min, max=self.std_max)

    def _extract_inputs(self, obs: torch.Tensor | dict | TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract current_obs [B, 60] and obs_history [B, 360] from input."""
        if isinstance(obs, (dict, TensorDict)):
            if "current_obs" in obs and "obs_history" in obs:
                return obs["current_obs"], obs["obs_history"]
            if "actor" in obs:
                actor_data = obs["actor"]
                if actor_data.shape[-1] == self.num_obs_history:
                    # obs_history is passed as actor obs. Extract current_obs (newest frame)
                    current_obs = self._extract_newest_frame(actor_data)
                    return current_obs, actor_data
                elif actor_data.shape[-1] == self.num_one_step_obs:
                    # current_obs is passed. If obs_history is present use it, else tile
                    obs_hist = obs.get("obs_history", actor_data.repeat(1, self.num_obs_history // self.num_one_step_obs))
                    return actor_data, obs_hist
        elif isinstance(obs, torch.Tensor):
            if obs.shape[-1] == self.num_obs_history:
                current_obs = self._extract_newest_frame(obs)
                return current_obs, obs
            elif obs.shape[-1] == self.num_one_step_obs + self.num_obs_history:
                return obs[:, :self.num_one_step_obs], obs[:, self.num_one_step_obs:]
        raise ValueError(f"Unable to parse observation input for HIMActor: {type(obs)}")

    @staticmethod
    def _extract_newest_frame(term_major_hist: torch.Tensor) -> torch.Tensor:
        """Extract newest 60-dim frame from 360-dim term_major_oldest_first history."""
        term_dims = [3, 3, 3, 16, 16, 16, 3]
        history_len = 6
        slices = []
        w = 0
        for d in term_dims:
            term_slice = term_major_hist[:, w : w + d * history_len]
            # Newest frame is the last d columns of each term
            newest = term_slice[:, (history_len - 1) * d : history_len * d]
            slices.append(newest)
            w += d * history_len
        return torch.cat(slices, dim=-1)

    def forward(
        self,
        obs: torch.Tensor | dict | TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: tuple | None = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        current_obs, obs_history = self._extract_inputs(obs)

        # HIMEstimator produces [B, 19] (velocity 3 + normalized z 16)
        est_out = self.estimator(obs_history)
        actor_in = torch.cat([current_obs, est_out], dim=-1) # [B, 79]

        mean = self.mlp(actor_in)
        std = self.get_std()

        # rsl-rl's rollout storage and mini-batch shuffling assume every
        # distribution parameter has the same leading batch dimension as the
        # action mean. A bare ``[action_dim]`` std broadcasts for sampling but
        # is stored as ``[num_steps, action_dim]``, so flattening it to
        # ``num_steps * num_envs`` rows then indexing with env-sized batches
        # runs off the end. Expand it to ``[B, action_dim]`` here.
        self.output_distribution_params = (mean, std.expand_as(mean))
        variance = std.pow(2)
        self.output_entropy = 0.5 * (1.0 + torch.log(2.0 * math.pi * variance)).sum(dim=-1, keepdim=True)

        if stochastic_output:
            eps = torch.randn_like(mean)
            return mean + eps * std
        return mean

    def get_output_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        mean, std = self.output_distribution_params
        var = std.pow(2)
        log_prob = -0.5 * (((actions - mean).pow(2) / var) + 2.0 * torch.log(std) + math.log(2.0 * math.pi))
        return log_prob.sum(dim=-1, keepdim=True)

    def get_kl_divergence(
        self, old_params: tuple[torch.Tensor, torch.Tensor], new_params: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        old_mean, old_std = old_params
        new_mean, new_std = new_params
        old_var = old_std.pow(2)
        new_var = new_std.pow(2)
        kl = torch.log(new_std / old_std) + (old_var + (old_mean - new_mean).pow(2)) / (2.0 * new_var) - 0.5
        return kl.sum(dim=-1, keepdim=True)

    def get_hidden_state(self):
        return None

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        return _HIMActorONNXWrapper(self)

    def act_inference(self, current_obs: torch.Tensor, obs_history: torch.Tensor) -> torch.Tensor:
        """Deterministic inference for deployment/ONNX export.

        Args:
            current_obs: [batch_size, 60] - newest observation frame
            obs_history: [batch_size, 360] - 6-frame history in term_major_oldest_first layout

        Returns:
            actions: [batch_size, 16] - deterministic action mean
        """
        est_out = self.estimator(obs_history)
        actor_in = torch.cat([current_obs, est_out], dim=-1)  # [B, 79]
        return self.mlp(actor_in)


class _HIMActorONNXWrapper(nn.Module):
    """ONNX-exportable wrapper for inference (<20ms on Raspberry Pi)."""

    def __init__(self, actor: HIMActor) -> None:
        super().__init__()
        self.estimator = actor.estimator
        self.mlp = actor.mlp
        self.input_names = ["current_obs", "obs_history"]
        self.output_names = ["actions"]

    def forward(self, current_obs: torch.Tensor, obs_history: torch.Tensor) -> torch.Tensor:
        est_out = self.estimator(obs_history)
        actor_in = torch.cat([current_obs, est_out], dim=-1)
        return self.mlp(actor_in)

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.zeros(1, 60), torch.zeros(1, 360))


class HIMCritic(nn.Module):
    """Critic network using privileged observations.

    Input:
        - current_obs: [batch_size, 60]
        - privileged_obs: [batch_size, X]
    Output:
        - state-value estimate: [batch_size, 1]
    """

    def __init__(
        self,
        current_obs_dim: int = 60,
        privileged_obs_dim: int = 354, # 414 total critic obs - 60 current = 354
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        **kwargs,
    ) -> None:
        super().__init__()
        self.current_obs_dim = current_obs_dim
        self.privileged_obs_dim = privileged_obs_dim
        total_critic_dim = current_obs_dim + privileged_obs_dim
        self.is_recurrent = False

        act_cls = getattr(nn, activation.upper(), nn.ELU)
        layers: list[nn.Module] = []
        curr_dim = total_critic_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(curr_dim, h_dim))
            layers.append(act_cls())
            curr_dim = h_dim
        layers.append(nn.Linear(curr_dim, 1))
        self.mlp = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.414)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        if isinstance(self.mlp[-1], nn.Linear):
            nn.init.orthogonal_(self.mlp[-1].weight, gain=1.0)

    def update_normalization(self, obs: torch.Tensor | dict | TensorDict) -> None:
        """No-op: ``obs_normalization`` is off for this model."""
        return None

    def reset(
        self,
        dones: torch.Tensor | None = None,
        hidden_state: tuple | None = None,
    ) -> None:
        """No-op: the HIM critic is feedforward (no recurrent state)."""
        return None

    def _extract_inputs(self, obs: torch.Tensor | dict | TensorDict) -> torch.Tensor:
        if isinstance(obs, (dict, TensorDict)):
            if "critic" in obs:
                critic_data = obs["critic"]
                return critic_data
            elif "current_obs" in obs and "privileged_obs" in obs:
                return torch.cat([obs["current_obs"], obs["privileged_obs"]], dim=-1)
        elif isinstance(obs, torch.Tensor):
            return obs
        raise ValueError(f"Unable to parse observation input for HIMCritic: {type(obs)}")

    def forward(
        self,
        obs: torch.Tensor | dict | TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: tuple | None = None,
    ) -> torch.Tensor:
        critic_in = self._extract_inputs(obs)
        return self.mlp(critic_in)

    def get_hidden_state(self):
        return None


class HIMActorCritic(nn.Module):
    """Complete Hybrid Internal Model Actor-Critic Architecture.

    Instantiates HIMEstimator, HIMActor, and HIMCritic.
    """

    def __init__(
        self,
        obs: Any = None,
        obs_groups: Any = None,
        obs_set: str = "actor",
        output_dim: int = 16,
        num_one_step_obs: int = 60,
        num_obs_history: int = 360,
        num_actions: int = 16,
        privileged_obs_dim: int = 354,
        estimator_latent_dim: int = 19,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        actor_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        critic_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        init_std: float = 1.0,
        std_min: float = 1e-6,
        std_max: float = 4.0,
        **kwargs,
    ) -> None:
        super().__init__()
        self.is_recurrent = False
        self.num_actions = num_actions or output_dim

        # If hidden_dims is passed (e.g., from generic runner actor cfg), use it for actor_hidden_dims
        act_dims = actor_hidden_dims if actor_hidden_dims != (256, 128) else hidden_dims

        self.estimator = HIMEstimator(
            input_dim=num_obs_history,
            output_dim=estimator_latent_dim,
            activation=activation,
        )
        self.actor = HIMActor(
            num_one_step_obs=num_one_step_obs,
            num_obs_history=num_obs_history,
            num_actions=self.num_actions,
            estimator_latent_dim=estimator_latent_dim,
            actor_hidden_dims=act_dims,
            activation=activation,
            init_std=init_std,
            std_min=std_min,
            std_max=std_max,
            estimator=self.estimator,
        )
        self.critic = HIMCritic(
            current_obs_dim=num_one_step_obs,
            privileged_obs_dim=privileged_obs_dim,
            hidden_dims=critic_hidden_dims,
            activation=activation,
        )

    @property
    def output_distribution_params(self):
        return self.actor.output_distribution_params

    @property
    def output_entropy(self):
        return self.actor.output_entropy

    def forward(
        self,
        obs: torch.Tensor | dict | TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: tuple | None = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        return self.actor(obs, masks=masks, hidden_state=hidden_state, stochastic_output=stochastic_output)

    def get_output_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.actor.get_output_log_prob(actions)

    def get_kl_divergence(
        self, old_params: tuple[torch.Tensor, torch.Tensor], new_params: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        return self.actor.get_kl_divergence(old_params, new_params)

    def get_hidden_state(self):
        return None

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        return self.actor.as_onnx(verbose=verbose)

    def act(self, obs: torch.Tensor | dict | TensorDict, stochastic: bool = True) -> torch.Tensor:
        return self.actor(obs, stochastic_output=stochastic)

    def act_inference(self, current_obs: torch.Tensor, obs_history: torch.Tensor) -> torch.Tensor:
        return self.actor.act_inference(current_obs, obs_history)

    def evaluate(self, obs: torch.Tensor | dict | TensorDict) -> torch.Tensor:
        return self.critic(obs)

"""PPO plus a separate auxiliary update for the actor's history encoder.

Each iteration: the auxiliary loss is fitted on the fresh rollout first (as in
HIM's alternating HIO/PPO schedule), then stock PPO runs on the same rollout.
The auxiliary optimizer owns only ``actor.aux_parameters()``; PPO cannot move
them because their output enters the policy detached.

``ppo_enabled=False`` freezes the policy and critic and trains only the
auxiliary loss — RMA's adaptation phase.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO

from adapt.telemetry import TelemetryMixin


class AdaptPPO(TelemetryMixin, PPO):
    def __init__(
        self,
        actor,
        critic,
        storage,
        aux_learning_rate: float = 1.0e-3,
        aux_num_epochs: int = 5,
        aux_num_mini_batches: int = 4,
        aux_max_grad_norm: float = 10.0,
        ppo_enabled: bool = True,
        dagger: dict | None = None,  # read by adapt.dagger.DaggerPPO only
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self.aux_num_epochs = aux_num_epochs
        self.aux_num_mini_batches = aux_num_mini_batches
        self.aux_max_grad_norm = aux_max_grad_norm
        self.ppo_enabled = ppo_enabled
        params = actor.aux_parameters() if hasattr(actor, "aux_parameters") else []
        self.aux_params = params
        self.aux_optimizer = torch.optim.Adam(params, lr=aux_learning_rate) if params else None

    def update(self) -> dict[str, float]:
        aux = self._update_aux() if self.aux_optimizer is not None else {}
        if self.ppo_enabled:
            losses = super().update()
        else:
            self.storage.clear()
            losses = {}
        losses.update(aux)
        return losses

    # --- AUXILIARY UPDATE ---
    def _update_aux(self) -> dict[str, float]:
        st = self.storage
        obs = st.observations  # [T, N, ...]
        dones = st.dones.squeeze(-1).bool()  # [T, N]
        t_len = obs.batch_size[0]
        if t_len < 2:
            return {}

        actor = getattr(self, "_raw_actor", self.actor)  # _raw_actor: rsl_rl >= 5.4
        # Transition t pairs with observation t+1; a done at t means t+1 is a reset.
        obs_t = obs[:-1].flatten(0, 1)
        next_obs = obs[1:].flatten(0, 1)
        valid = (~dones[:-1]).flatten(0, 1)

        n = valid.shape[0]
        mb = max(n // self.aux_num_mini_batches, 1)
        sums: dict[str, float] = {}
        count = 0
        for _ in range(self.aux_num_epochs):
            perm = torch.randperm(n, device=valid.device)
            for start in range(0, n - mb + 1, mb):
                b = perm[start : start + mb]
                loss, logs = actor.aux_loss(obs_t[b], next_obs[b], valid[b])
                self.aux_optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.aux_params, self.aux_max_grad_norm)
                self.aux_optimizer.step()
                for k, v in logs.items():
                    sums[k] = sums.get(k, 0.0) + v
                count += 1
        return {f"aux/{k}": v / max(count, 1) for k, v in sums.items()}

    # --- CHECKPOINT ---
    def save(self) -> dict:
        saved = super().save()
        if self.aux_optimizer is not None:
            saved["aux_optimizer_state_dict"] = self.aux_optimizer.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        it = super().load(loaded_dict, load_cfg, strict)
        want_opt = load_cfg is None or load_cfg.get("optimizer")
        if want_opt and self.aux_optimizer is not None and "aux_optimizer_state_dict" in loaded_dict:
            self.aux_optimizer.load_state_dict(loaded_dict["aux_optimizer_state_dict"])
        return it

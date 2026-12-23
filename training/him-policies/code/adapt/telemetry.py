"""Extra PPO diagnostics, logged next to rsl_rl's own losses every iteration.

rsl_rl already logs the value and surrogate losses, entropy, learning rate and
action std. This adds the numbers that say *why* a run is healthy or not:

  rollout (before the update, from the stored batch)
    diag/td_error_mean, diag/td_error_abs   delta_t = r_t + g (1 - d_t) V(s_t+1) - V(s_t)
    diag/explained_variance                 1 - Var(R - V) / Var(R); ~1 = critic fits
    diag/value_rmse                         sqrt(mean((R - V)^2)), the critic's error
    diag/adv_std_raw                        spread of R - V before normalization
    diag/value_mean, diag/return_mean, diag/reward_mean, diag/done_rate
    diag/action_abs_mean                    mean |a| of the raw policy output
    diag/wheel_cmd_sat                      share of wheel actions at the speed clip
  update
    diag/grad_norm_actor, diag/grad_norm_critic
                                            mean / max gradient norm BEFORE clipping
    diag/kl                                 KL(pi_old || pi_new), the step size
    diag/clip_fraction                      share of samples with |ratio - 1| > clip
    diag/ratio_max                          largest new/old probability ratio
    diag/std_min, diag/std_max              narrowest / widest action dimension

PPO.update only rewinds the storage's write cursor (``clear()``), so the batch
is still readable after the update. Gradient norms are read by wrapping
``torch.nn.utils.clip_grad_norm_`` (which returns the pre-clip norm) for the
duration of the update; PPO calls it once for the actor, then the critic.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO

_SAMPLE = 8192  # transitions used for the post-update statistics
# Wheel actions in deploy order; scale 5 x clip 45 rad/s -> |a| >= 9 is clipped.
_WHEEL_IDS = [3, 7, 11, 15]
_WHEEL_SAT = 9.0


class TelemetryMixin:
    def update(self) -> dict[str, float]:
        logs = self._rollout_stats()
        norms: list[float] = []
        clip = nn.utils.clip_grad_norm_

        def recording_clip(params, max_norm, *args, **kwargs):
            total = clip(params, max_norm, *args, **kwargs)
            norms.append(float(total))
            return total

        nn.utils.clip_grad_norm_ = recording_clip
        try:
            losses = super().update()
        finally:
            nn.utils.clip_grad_norm_ = clip
        for name, vals in (("actor", norms[0::2]), ("critic", norms[1::2])):
            if vals:
                logs[f"diag/grad_norm_{name}"] = sum(vals) / len(vals)
                logs[f"diag/grad_norm_{name}_max"] = max(vals)
        logs.update(self._update_stats())
        losses.update(logs)
        return losses

    # --- BEFORE THE UPDATE ---
    @torch.no_grad()
    def _rollout_stats(self) -> dict[str, float]:
        st = self.storage
        v, r, ret = st.values, st.rewards, st.returns  # [T, N, 1]
        not_done = 1.0 - st.dones.float()
        # The bootstrap value after the last step is not stored: use steps 0..T-2.
        delta = r[:-1] + self.gamma * not_done[:-1] * v[1:] - v[:-1]
        var_ret = ret.var()
        ev = (1.0 - (ret - v).var() / var_ret).item() if var_ret > 1e-8 else 0.0
        a = st.actions
        logs = {
            "diag/td_error_mean": delta.mean().item(),
            "diag/td_error_abs": delta.abs().mean().item(),
            "diag/explained_variance": ev,
            "diag/value_rmse": (ret - v).pow(2).mean().sqrt().item(),
            "diag/adv_std_raw": (ret - v).std().item(),
            "diag/value_mean": v.mean().item(),
            "diag/return_mean": ret.mean().item(),
            "diag/reward_mean": r.mean().item(),
            "diag/done_rate": st.dones.float().mean().item(),
            "diag/action_abs_mean": a.abs().mean().item(),
        }
        if a.shape[-1] == 16:
            logs["diag/wheel_cmd_sat"] = (a[..., _WHEEL_IDS].abs() >= _WHEEL_SAT).float().mean().item()
        return logs

    # --- AFTER THE UPDATE ---
    @torch.no_grad()
    def _update_stats(self) -> dict[str, float]:
        st = self.storage
        actor = self.actor
        if actor.is_recurrent or st.distribution_params is None:
            return {}
        n = st.num_envs * st.num_transitions_per_env
        idx = torch.randperm(n, device=st.actions.device)[:_SAMPLE]
        obs = st.observations.flatten(0, 1)[idx]
        actions = st.actions.flatten(0, 1)[idx]
        old_logp = st.actions_log_prob.flatten(0, 1)[idx].squeeze(-1)
        old_params = tuple(p.flatten(0, 1)[idx] for p in st.distribution_params)

        actor(obs, stochastic_output=True)
        logp = actor.get_output_log_prob(actions)
        kl = actor.get_kl_divergence(old_params, actor.output_distribution_params)
        ratio = torch.exp(logp - old_logp)
        std = actor.output_std.reshape(-1, actor.output_std.shape[-1]).mean(0)
        return {
            "diag/kl": kl.mean().item(),
            "diag/clip_fraction": ((ratio - 1.0).abs() > self.clip_param).float().mean().item(),
            "diag/ratio_max": ratio.max().item(),
            "diag/std_min": std.min().item(),
            "diag/std_max": std.max().item(),
        }


class TelemetryPPO(TelemetryMixin, PPO):
    """Stock PPO with the diagnostics above (the baseline arm)."""

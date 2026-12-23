"""Adaptive, band-based speed curriculum for the DHAV-1W velocity task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _episode_metric_sum(
    metrics: dict[str, torch.Tensor],
    key: str,
    env_ids: torch.Tensor | None,
) -> float:
    """Sum one command metric over the episodes that are resetting now.

    mjlab computes curriculum terms at the beginning of ``_reset_idx`` and
    resets command metrics later in that same reset path. Reading only these
    env IDs therefore consumes each completed episode once, without repeatedly
    counting metrics from episodes that are still running.
    """
    values = metrics.get(key)
    if values is None:
        return 0.0
    if env_ids is not None:
        if env_ids.numel() == 0:
            return 0.0
        values = values[env_ids.to(device=values.device, dtype=torch.long)]
    return float(values.sum().item())


def _update_pooled_ema(
    env: ManagerBasedRlEnv,
    metrics: dict[str, torch.Tensor],
    env_ids: torch.Tensor | None,
    *,
    suffix: str,
    min_samples: int,
    ema_beta: float,
) -> bool:
    """Pool completed-episode sums and update one relative-error EMA."""
    sum_names = (
        f"_xt_speed_pending_err_{suffix}",
        f"_xt_speed_pending_mag_{suffix}",
        f"_xt_speed_pending_cnt_{suffix}",
    )
    metric_names = (
        f"band_{suffix}_err",
        f"band_{suffix}_mag",
        f"band_{suffix}_cnt",
    )
    pending_err, pending_mag, pending_cnt = (
        float(getattr(env, name, 0.0)) for name in sum_names
    )
    pending_err += _episode_metric_sum(metrics, metric_names[0], env_ids)
    pending_mag += _episode_metric_sum(metrics, metric_names[1], env_ids)
    pending_cnt += _episode_metric_sum(metrics, metric_names[2], env_ids)
    setattr(env, sum_names[0], pending_err)
    setattr(env, sum_names[1], pending_mag)
    setattr(env, sum_names[2], pending_cnt)

    if pending_cnt < min_samples or pending_mag <= 0.0:
        return False

    rel_err = pending_err / pending_mag
    ema_name = f"_xt_speed_rel_err_ema_{suffix}"
    has_ema_name = f"_xt_speed_has_ema_{suffix}"
    if getattr(env, has_ema_name, False):
        old_ema = float(getattr(env, ema_name))
        ema = ema_beta * old_ema + (1.0 - ema_beta) * rel_err
    else:
        # Seed the EMA with the first statistically useful pooled estimate.
        ema = rel_err
    setattr(env, ema_name, ema)
    setattr(env, has_ema_name, True)

    # These observations have now been consumed. Small samples from subsequent
    # episodes accumulate until they again cross min_samples.
    setattr(env, sum_names[0], 0.0)
    setattr(env, sum_names[1], 0.0)
    setattr(env, sum_names[2], 0.0)
    return True


def speed_from_terrain_level(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    command_name: str,
    x_min: float,
    x_max: float,
    ema_beta: float = 0.9,
    min_samples: int = 100,
    kappa: float = 1.0,
    k_min: float = 0.1,
    k_max: float = 2.0,
    promotion_threshold: float = 0.10,
    regression_threshold: float = 0.30,
    patience: int = 3,
    cap_step_size: float = 0.2,
    combined_min_forward_speed: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Adapt the forward command cap from high-speed tracking performance.

    Terrain difficulty defines the absolute speed ceiling. Within that ceiling,
    the command cap advances by ``cap_step_size`` only after ``patience`` useful
    high-band measurements meet the promotion threshold. A tracking regression
    contracts it immediately. High-band x error also sets the forward tracking
    kernel width, while the combined forward/yaw band gates promotions above
    ``combined_min_forward_speed``.

    The command manager accumulates absolute tracking-error sums, command-
    magnitude sums, and sample counts per episode. This curriculum consumes
    those values for the env IDs resetting now and pools them until each band
    has at least ``min_samples`` samples. This makes the relative error a ratio
    of sums rather than a mean of per-episode ratios.
    """
    if not 0.0 <= ema_beta < 1.0:
        raise ValueError(f"ema_beta must be in [0, 1), got {ema_beta}")
    if min_samples < 1:
        raise ValueError(f"min_samples must be >= 1, got {min_samples}")
    if patience < 1:
        raise ValueError(f"patience must be >= 1, got {patience}")
    if cap_step_size <= 0.0:
        raise ValueError(f"cap_step_size must be > 0, got {cap_step_size}")
    if kappa < 0.0 or k_min < 0.0 or k_max < k_min:
        raise ValueError(
            f"invalid adaptive std coefficients: kappa={kappa}, "
            f"k_min={k_min}, k_max={k_max}"
        )
    if promotion_threshold < 0.0 or regression_threshold <= promotion_threshold:
        raise ValueError(
            "thresholds must satisfy 0 <= promotion_threshold "
            "< regression_threshold"
        )
    if x_max < x_min:
        raise ValueError(f"x_max ({x_max}) must be >= x_min ({x_min})")

    terrain = env.scene.terrain
    assert terrain is not None
    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None

    # Persist state on the unwrapped env. XTerraOnPolicyRunner serializes
    # attributes with the _xt_speed prefix into checkpoints.
    defaults: dict[str, float | bool] = {
        "_xt_speed_cap_x": float(x_min),
        "_xt_speed_pass_count": 0.0,
        "_xt_speed_rel_err_ema_x": 0.0,
        "_xt_speed_rel_err_ema_xyaw": 0.0,
        "_xt_speed_has_ema_x": False,
        "_xt_speed_has_ema_xyaw": False,
        "_xt_speed_pending_err_x": 0.0,
        "_xt_speed_pending_mag_x": 0.0,
        "_xt_speed_pending_cnt_x": 0.0,
        "_xt_speed_pending_err_xyaw": 0.0,
        "_xt_speed_pending_mag_xyaw": 0.0,
        "_xt_speed_pending_cnt_xyaw": 0.0,
    }
    for name, value in defaults.items():
        if not hasattr(env, name):
            setattr(env, name, value)

    command_metrics = command_term.metrics
    x_updated = _update_pooled_ema(
        env,
        command_metrics,
        env_ids,
        suffix="x",
        min_samples=min_samples,
        ema_beta=ema_beta,
    )
    xyaw_updated = _update_pooled_ema(
        env,
        command_metrics,
        env_ids,
        suffix="xyaw",
        min_samples=min_samples,
        ema_beta=ema_beta,
    )

    terrain_levels = terrain.terrain_levels.float()
    terrain_span = max(int(terrain.max_terrain_level) - 1, 1)
    terrain_fraction = (terrain_levels.mean() / terrain_span).clamp(0.0, 1.0)
    max_speed_allowed = x_min + (x_max - x_min) * float(terrain_fraction)

    cap = min(
        max(float(getattr(env, "_xt_speed_cap_x")), float(x_min)),
        max_speed_allowed,
    )
    pass_count = int(float(getattr(env, "_xt_speed_pass_count")))
    has_x_ema = bool(getattr(env, "_xt_speed_has_ema_x"))
    has_xyaw_ema = bool(getattr(env, "_xt_speed_has_ema_xyaw"))
    rel_err_ema_x = float(getattr(env, "_xt_speed_rel_err_ema_x"))
    rel_err_ema_xyaw = float(getattr(env, "_xt_speed_rel_err_ema_xyaw"))

    require_xyaw = cap > combined_min_forward_speed
    gate_updated = x_updated or (require_xyaw and xyaw_updated)
    if has_x_ema and gate_updated:
        # X performance always participates in the gate. Above 2 m/s, promotion
        # additionally requires a measured combined forward/yaw band. Allowing
        # the cap to reach 2.2 m/s first ensures that this band is sampleable.
        regress = rel_err_ema_x > regression_threshold
        if require_xyaw and has_xyaw_ema:
            regress = regress or rel_err_ema_xyaw > regression_threshold

        if regress:
            cap = max(float(x_min), cap - cap_step_size)
            pass_count = 0
        else:
            promote_ready = rel_err_ema_x < promotion_threshold
            if require_xyaw:
                promote_ready = (
                    promote_ready
                    and has_xyaw_ema
                    and rel_err_ema_xyaw < promotion_threshold
                )
            if promote_ready:
                pass_count += 1
                if pass_count >= patience:
                    cap = min(max_speed_allowed, cap + cap_step_size)
                    pass_count = 0
            # The hysteresis dead zone intentionally preserves both cap and
            # pass_count; an intermediate error is neither a pass nor regression.

    # Terrain difficulty is an absolute ceiling even after a previous cap state
    # was restored from a checkpoint whose terrain distribution was different.
    cap = min(max(float(x_min), cap), max_speed_allowed)
    env._xt_speed_cap_x = float(cap)
    env._xt_speed_pass_count = float(pass_count)
    command_term.cfg.ranges.lin_vel_x = (-cap, cap)

    # Wider relative tracking-error bands produce a wider reward kernel. Until
    # the first pooled x estimate is available, use the configured minimum.
    k_band = min(max(kappa * rel_err_ema_x, k_min), k_max)
    env._xt_speed_stdk_x = float(k_band)
    env._xt_speed_stdk_lo_x = float(k_band)

    device = terrain_levels.device
    return {
        "speed_cap_x": torch.tensor(cap, device=device),
        "speed_max_allowed_x": torch.tensor(max_speed_allowed, device=device),
        "terrain_level_mean": terrain_levels.mean(),
        "rel_err_ema_x": torch.tensor(rel_err_ema_x, device=device),
        "rel_err_ema_xyaw": torch.tensor(rel_err_ema_xyaw, device=device),
        "k_band_x": torch.tensor(k_band, device=device),
        "speed_pass_count": torch.tensor(float(pass_count), device=device),
    }

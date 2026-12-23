"""Training-budget and spike-head fields for the optional round 3 run summary."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from deep.s2.networks.base import Base


def is_round3_enabled(model: "Base[Any]", settings: dict[str, Any]) -> bool:
    """Return whether the model or trainer enabled any optional round 3 behavior."""
    return bool(
        model.config.spike_heads
        or model.config.spike_positions
        or model.config.sigma_floor_fraction is not None
        or model.loss_clip_nats is not None
        or settings.get("early_stop_fraction") is not None
        or settings.get("plateau_stop_fraction") is not None
        or settings.get("update_cap_multiplier", 1) != 1
        or settings.get("cosine_over_cap", False)
    )


def finish_fields(
    best_update: int | None, update_cap: int, stopped_early_at: int | None
) -> dict[str, int | float | None]:
    """Return update counters and the best update as a fraction of the cap."""
    return {
        "best_update": best_update,
        "best_fraction": None if best_update is None else best_update / update_cap,
        "stopped_early_at": stopped_early_at,
    }


def round3_summary_fields(info: dict[str, Any], model: "Base[Any]") -> dict[str, Any]:
    """Return extra summary fields when the run enabled a round 3 setting."""
    if "best_update" not in info:
        return {}
    indices = [model.gauss_indices[position] for position in model.config.spike_positions]
    values = model.sc.spike_value[indices].tolist()
    shares = model.sc.spike_prior[indices].tolist()
    heads = {
        info["heads"][position]: {"value": value, "share": share}
        for position, value, share in zip(model.config.spike_positions, values, shares, strict=True)
    }
    return {
        "best_update": info["best_update"],
        "best_fraction": info["best_fraction"],
        "stopped_early_at": info["stopped_early_at"],
        "spike_heads": heads,
        "loss_clip_nats": model.loss_clip_nats,
        "sigma_floor_fraction": model.config.sigma_floor_fraction,
    }

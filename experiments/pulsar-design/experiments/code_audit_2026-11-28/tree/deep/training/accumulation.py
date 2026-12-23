"""Exact gradient accumulation of one logical batch, the loss sums, the fixed val_fit subset."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from deep.training.prediction import autocast_context, episode_forward
from deep.training.store import Store

if TYPE_CHECKING:
    import torch

# The val_fit subset for the per-head gain: the same episodes for every arm and seed.
FIT_SUBSET_SEED = 12345


@dataclass(frozen=True)
class AccumulateOptions:
    """How one logical batch is accumulated: micro-batch episodes, precision, device indices.

    device_members: the batch's episode indices already on the device (fit passes its row of the
    batch table, so no host copy per batch).
    """

    micro: int = 8
    precision: str = "fp32"
    device_members: "torch.Tensor | None" = None


def loss_sums(
    model: "torch.nn.Module", outputs: dict, labels: "torch.Tensor", pos_weight: "torch.Tensor"
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Return (sum of amount NLL entries, sum of weighted yes/no CE entries), float32.

    NaN labels are left out. The caller divides by the logical batch's counts, so micro-batches add
    up to the full-batch loss.
    """
    import torch  # noqa: PLC0415 - torch loads with the trainer

    from deep.s2 import losses  # noqa: PLC0415 - the networks load with torch

    zero = torch.zeros((), device=labels.device)
    nll_sum = ce_sum = zero
    if model.gauss_indices:
        nll, _ = losses.gaussian_nll(model, outputs, labels)
        nll_sum = nll.float().sum()
    if model.bern_indices:
        ce, _ = losses.masked_bce(
            outputs["logit"].float(), labels[..., model.bern_indices], positive_weight=pos_weight
        )
        ce_sum = ce.sum()
    return nll_sum, ce_sum


def accumulate(
    model: "torch.nn.Module",
    store: Store,
    members: np.ndarray,
    pos_weight: "torch.Tensor",
    options: AccumulateOptions | None = None,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Backward of one logical batch (store episodes members, a host array) in micro-batches.

    Each micro-batch is padded to the batch's longest episode and divided by the batch's label
    counts (host numbers): the summed gradient is the full-batch gradient. Returns the (amount,
    yes/no) loss parts as device tensors (no host read).
    """
    options = options or AccumulateOptions()
    length = int(store.lens[members].max())
    gauss_count = max(float(store.cnt_g[members].sum()), 1.0)
    bern_count = max(float(store.cnt_b[members].sum()), 1.0)
    source = members if options.device_members is None else options.device_members
    total_nll = total_ce = 0.0
    for start in range(0, len(members), options.micro):
        micro_batch = slice(start, start + options.micro)
        inputs, labels = store.gather(source[micro_batch], length)
        with autocast_context(store.x.device, options.precision):
            outputs = episode_forward(model, inputs, store, members[micro_batch])
        nll_sum, ce_sum = loss_sums(model, outputs, labels, pos_weight)
        nll_part, ce_part = nll_sum / gauss_count, ce_sum / bern_count
        objective = nll_part + ce_part
        if "driver_logits" in outputs:
            from deep.training.driver_targets import driver_loss, padded_targets  # noqa: PLC0415

            batch = source[micro_batch]
            targets = padded_targets(store.driver_ids[batch], store.lens_t[batch], length)
            objective = objective + driver_loss(
                outputs["driver_logits"], targets, int(store.lens[members].sum())
            )
        objective.backward()
        total_nll, total_ce = total_nll + nll_part.detach(), total_ce + ce_part.detach()
    return total_nll, total_ce


def fit_subset(fit_store: Store, subset_size: int) -> np.ndarray:
    """Return the val_fit episodes the per-head gain is measured on (a fixed random subset)."""
    members = np.arange(len(fit_store))
    if len(members) > subset_size:
        generator = np.random.default_rng(FIT_SUBSET_SEED)
        members = np.sort(generator.choice(len(members), subset_size, replace=False))
    return members

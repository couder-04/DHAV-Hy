"""Fast single-tick TorchScript transition for streaming S2 TCN / TCNStore models.

Replaces the training-oriented chunk path (dilated Conv1d over padded windows,
associative fade scans, per-head store projection loops, and discarded spike
mixture summaries) with equivalent 2D single-tick matrix operations.
"""

import math
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s2.networks.age import AGE_CAP_S, TICK_PERIOD_S
from deep.s2.networks.blocks import FADES_S, CausalConv
from deep.s2.networks.config import LOG_SIGMA_RANGE
from deep.s2.networks.evidence import EvidenceStore
from deep.s2.networks.store_updates import SURPRISE_SHRINK
from deep.s2.networks.tcn import TCN
from deep.s2.sigma_floors import _physical_sigma_floor, logsig_lo

_FLOAT32_TINY = float(torch.finfo(torch.float32).tiny)


def supports_fast_tcn_export(model: nn.Module) -> bool:
    """Return True when ``model`` is a TCN eligible for the fused single-tick exporter."""
    if not isinstance(model, TCN):
        return False
    if model.config.mdn or model.age_columns:
        return False
    for block in cast(list[CausalConv], list(model.blocks)):
        if block.conv.kernel_size != (3,) or block.conv.groups != 1:
            return False
    return model.deriv.conv.kernel_size == (3,) and model.deriv.conv.groups == 1


def _flatten_k3_conv_weight(conv: nn.Conv1d) -> tuple[Tensor, Tensor]:
    """Pack a kernel-size-3 Conv1d weight (out, in, 3) into a Linear weight (out, 3 * in)."""
    weight = conv.weight.detach()
    flat_weight = torch.cat((weight[:, :, 0], weight[:, :, 1], weight[:, :, 2]), dim=1).contiguous()
    if conv.bias is not None:
        bias = conv.bias.detach().clone()
    else:
        bias = weight.new_zeros((weight.shape[0],))
    return flat_weight, bias


def _fused_head_projection(model: TCN) -> tuple[Tensor, Tensor]:
    """Merge ``Heads.lin`` and any routed ``store_projections`` into one Linear matrix."""
    heads = model.heads
    base_weight = heads.lin.weight.detach()
    base_bias = heads.lin.bias.detach().clone()
    if not hasattr(heads, "store_projections"):
        return base_weight.clone(), base_bias

    projections = cast(nn.ModuleList, heads.store_projections)
    store_count = len(projections)
    read_width = int(heads.store_read_width)
    per_store_width = read_width // store_count
    output_columns = heads.store_output_columns.detach().tolist()
    out_dim, in_dim = base_weight.shape
    combined = base_weight.new_zeros((out_dim, in_dim + read_width))
    combined[:, :in_dim] = base_weight
    for store_index, projection in enumerate(projections):
        linear = cast(nn.Linear, projection)
        proj_weight = linear.weight.detach()  # (2, per_store_width)
        row_mu = int(output_columns[2 * store_index])
        row_logsig = int(output_columns[2 * store_index + 1])
        for feature_index in range(per_store_width):
            col = in_dim + feature_index * store_count + store_index
            combined[row_mu, col] += proj_weight[0, feature_index]
            combined[row_logsig, col] += proj_weight[1, feature_index]
    return combined.contiguous(), base_bias


class _FastTCNBlock(nn.Module):
    """Single-tick dilated kernel-3 causal residual block with time-major history."""

    weight_flat: Tensor
    bias: Tensor

    def __init__(self, conv_block: CausalConv, norm: nn.Module) -> None:
        super().__init__()
        self.dilation = int(conv_block.conv.dilation[0])
        self.padding_ticks = int(conv_block.padding_ticks)
        self.in_channels = int(conv_block.conv.in_channels)
        weight_flat, bias = _flatten_k3_conv_weight(conv_block.conv)
        self.register_buffer("weight_flat", weight_flat)
        self.register_buffer("bias", bias)
        self.norm = norm

    def forward(self, features: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        """Advance float (batch, width) with history (batch, 2 * dilation, width)."""
        taps = torch.cat((history[:, 0], history[:, self.dilation], features), dim=1)
        convolved = functional.linear(taps, self.weight_flat, self.bias)
        updated = self.norm(features + functional.gelu(convolved))
        next_history = torch.cat((history[:, 1:], features.unsqueeze(1)), dim=1)
        return updated, next_history


class _NoEvidenceStep(nn.Module):
    """No-op evidence module with the same TorchScript signature as ``_FastEvidenceStep``."""

    def forward(
        self, features: Tensor, store_state: list[Tensor]
    ) -> tuple[Tensor, list[Tensor]]:
        """Return empty readings and no store state."""
        return features[:, :0], store_state[:0]


class _FastEvidenceStep(nn.Module):
    """Single-tick evidence store update with fused w/z projection and precomputed decays."""

    wz_weight: Tensor
    wz_bias: Tensor
    slow_keep: Tensor

    def __init__(self, store: EvidenceStore) -> None:
        super().__init__()
        settings = store.settings
        self.store_count = int(store.w.out_features)
        self.has_updated_rule = bool(store.has_updated_rule)
        self.has_fast = settings.fast_s is not None
        self.has_surprise = settings.surprise_k is not None
        self.surprise_k = float(settings.surprise_k) if settings.surprise_k is not None else 0.0
        self.is_fixed_surprise = settings.surprise_rule == "fixed"
        self.surprise_shrink = float(SURPRISE_SHRINK)
        self.float32_tiny = float(_FLOAT32_TINY)
        self.fast_keep = (
            math.exp(-TICK_PERIOD_S / float(settings.fast_s)) if settings.fast_s is not None else 1.0
        )
        self.register_buffer(
            "wz_weight",
            torch.cat((store.w.weight.detach(), store.z.weight.detach()), dim=0).contiguous(),
        )
        self.register_buffer(
            "wz_bias",
            torch.cat((store.w.bias.detach(), store.z.bias.detach()), dim=0).contiguous(),
        )
        slow_keep = store.w.weight.new_ones((self.store_count,), dtype=torch.float32)
        if settings.leak_s is not None:
            decay = math.exp(-TICK_PERIOD_S / float(settings.leak_s))
            if settings.leak_columns:
                mask = store.leak_columns.to(device=slow_keep.device)
                slow_keep = torch.where(mask, decay, 1.0)
            else:
                slow_keep.fill_(decay)
        self.register_buffer("slow_keep", slow_keep)

    def _step_sums(
        self,
        weight: Tensor,
        reading: Tensor,
        precision: Tensor,
        weighted_sum: Tensor,
        keep: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.has_surprise:
            safe_precision = precision.clamp_min(self.float32_tiny)
            if self.is_fixed_surprise:
                safe_weight = weight.clamp_min(self.float32_tiny)
                bound = self.surprise_k * torch.sqrt(1.0 / safe_weight + 1.0 / safe_precision)
            else:
                bound = self.surprise_k * safe_precision.rsqrt()
            is_surprise = (reading - weighted_sum / safe_precision).abs() > bound
            carry = keep * torch.where(is_surprise, self.surprise_shrink, 1.0)
            next_precision = carry * precision + weight
            next_weighted = carry * weighted_sum + weight * reading
            return next_precision, next_weighted
        next_precision = keep * precision + weight
        next_weighted = keep * weighted_sum + weight * reading
        return next_precision, next_weighted

    @staticmethod
    def _read(precision: Tensor, weighted_sum: Tensor) -> Tensor:
        return torch.cat((weighted_sum / precision, precision.rsqrt(), precision.log()), dim=-1)

    def forward(
        self, features: Tensor, store_state: list[Tensor]
    ) -> tuple[Tensor, list[Tensor]]:
        """Update slow (and optional fast) evidence sums for one tick."""
        wz = functional.linear(features, self.wz_weight, self.wz_bias)
        w_raw, reading = wz.chunk(2, dim=-1)
        weight = functional.softplus(w_raw)
        slow_p, slow_b = store_state[0], store_state[1]
        if not self.has_updated_rule:
            next_slow_p = slow_p + weight
            next_slow_b = slow_b + weight * reading
            return self._read(next_slow_p, next_slow_b), [next_slow_p, next_slow_b]

        next_slow_p, next_slow_b = self._step_sums(
            weight, reading, slow_p, slow_b, self.slow_keep
        )
        reads = self._read(next_slow_p, next_slow_b)
        if not self.has_fast:
            return reads, [next_slow_p, next_slow_b]

        fast_p, fast_b = store_state[2], store_state[3]
        fast_keep = self.slow_keep.new_full((1,), self.fast_keep)
        next_fast_p, next_fast_b = self._step_sums(weight, reading, fast_p, fast_b, fast_keep)
        return torch.cat((reads, self._read(next_fast_p, next_fast_b)), dim=-1), [
            next_slow_p,
            next_slow_b,
            next_fast_p,
            next_fast_b,
        ]


class FastTCNTick(nn.Module):
    """Fused single-tick TorchScript transition for TCN and TCNStore models."""

    ch_m: Tensor
    inv_ch_s: Tensor
    deriv_weight: Tensor
    deriv_bias: Tensor
    fade_log_keep: Tensor
    fade_keep: Tensor
    fade_drive: Tensor
    head_weight: Tensor
    head_bias: Tensor
    gauss_y_m: Tensor
    gauss_y_s: Tensor
    gauss_sigma_scale: Tensor
    logsig_lo: Tensor
    logsig_hi: Tensor
    physical_floor: Tensor
    prob_logit_shift: Tensor
    belief_columns: Tensor

    def __init__(self, model: TCN, columns: list[int]) -> None:
        super().__init__()
        reference = model.ch_m.detach()
        self.n_channels = int(model.config.n_ch)
        self.fade_count = len(FADES_S)
        self.tick_period_s = float(TICK_PERIOD_S)
        self.age_cap_s = float(AGE_CAP_S)
        self.age_mode = str(model.age_mode)
        self.is_store_routed = bool(model.is_store_routed)
        self.has_store = model.store is not None
        self.has_fast_store = (
            model.store is not None and model.store.settings.fast_s is not None
        )
        self.store_count = int(model.store.w.out_features) if model.store is not None else 0
        self.gauss_count = len(model.gauss_indices)
        self.bern_count = len(model.bern_indices)
        self.spike_count = len(model.spike_positions)
        self.register_buffer("ch_m", reference.clone())
        self.register_buffer("inv_ch_s", (1.0 / model.ch_s.detach()).contiguous())

        self.stem = model.stem
        self.blocks = nn.ModuleList(
            _FastTCNBlock(cast(CausalConv, conv), norm)
            for conv, norm in zip(model.blocks, model.norms, strict=True)
        )
        deriv_weight, deriv_bias = _flatten_k3_conv_weight(model.deriv.conv)
        self.register_buffer("deriv_weight", deriv_weight)
        self.register_buffer("deriv_bias", deriv_bias)
        self.deriv_padding_ticks = int(model.deriv.padding_ticks)
        self.slow = model.slow
        self.fuse = model.fuse
        self.store_step: nn.Module = (
            _FastEvidenceStep(model.store) if model.store is not None else _NoEvidenceStep()
        )

        fade_log_keep = model.fade_log_keep.detach().float()
        self.register_buffer("fade_log_keep", fade_log_keep)
        self.register_buffer("fade_keep", fade_log_keep.exp().view(1, self.fade_count, 1))
        self.register_buffer("fade_drive", (-torch.expm1(fade_log_keep)).view(1, self.fade_count, 1))

        head_weight, head_bias = _fused_head_projection(model)
        self.register_buffer("head_weight", head_weight)
        self.register_buffer("head_bias", head_bias)

        gauss_idx = model.gauss_indices
        bern_idx = model.bern_indices
        y_m = model.sc.y_m.detach().float()
        y_s = model.sc.y_s.detach().float()
        calib = model.sc.calib.detach().float()
        logit_shift = model.sc.logit_shift.detach().float()
        self.register_buffer("gauss_y_m", y_m[gauss_idx].contiguous())
        self.register_buffer("gauss_y_s", y_s[gauss_idx].contiguous())
        self.register_buffer("gauss_sigma_scale", (y_s[gauss_idx] * calib[gauss_idx]).contiguous())

        lower_bound = logsig_lo(model)
        if lower_bound is None:
            logsig_lo_tensor = reference.new_full((self.gauss_count,), float(LOG_SIGMA_RANGE[0]))
            logsig_hi_tensor = reference.new_full((self.gauss_count,), float(LOG_SIGMA_RANGE[1]))
        else:
            logsig_lo_tensor = lower_bound.detach().float().contiguous()
            logsig_hi_tensor = logsig_lo_tensor.clamp_min(float(LOG_SIGMA_RANGE[1])).contiguous()
        self.register_buffer("logsig_lo", logsig_lo_tensor)
        self.register_buffer("logsig_hi", logsig_hi_tensor)

        floor = _physical_sigma_floor(model)
        self.has_physical_floor = floor is not None
        self.register_buffer(
            "physical_floor",
            floor.detach().float().contiguous()
            if floor is not None
            else reference.new_zeros((self.gauss_count,)),
        )
        prob_shift = torch.cat(
            (logit_shift[bern_idx], logit_shift.new_zeros((self.spike_count,))), dim=0
        ).contiguous()
        self.register_buffer("prob_logit_shift", prob_shift)
        self.register_buffer("belief_columns", reference.new_tensor(columns, dtype=torch.long))
        self.block_count = len(self.blocks)

    def initial_state(self) -> list[Tensor]:
        """Build one row of time-major priors matching ``forward`` state layout."""
        reference = self.ch_m
        priors: list[Tensor] = []
        for block in self.blocks:
            fast_block = cast(_FastTCNBlock, block)
            priors.append(reference.new_zeros((1, fast_block.padding_ticks, fast_block.in_channels)))
        priors.append(reference.new_zeros((1, self.deriv_padding_ticks, self.n_channels)))
        priors.append(reference.new_zeros((1, self.fade_count, self.n_channels)))
        if self.has_store:
            shape = (1, self.store_count)
            priors.extend((reference.new_ones(shape), reference.new_zeros(shape)))
            if self.has_fast_store:
                priors.extend((reference.new_ones(shape), reference.new_zeros(shape)))
        return priors

    def _age_feature(self, ticks: Tensor, dtype: torch.dtype) -> Tensor:
        if self.age_mode == "none":
            return torch.zeros((ticks.shape[0], 1), dtype=dtype, device=ticks.device)
        elapsed_s = ticks.to(dtype) * self.tick_period_s
        if self.age_mode == "capped_12s":
            elapsed_s = elapsed_s.clamp_max(self.age_cap_s)
        return torch.log1p(elapsed_s).unsqueeze(1)

    def forward(
        self, channels: Tensor, ticks: Tensor, state: list[Tensor]
    ) -> tuple[Tensor, list[Tensor]]:
        """Read one float (batch, n_channels) tick and return (belief, next_state)."""
        normalised = torch.nan_to_num(
            (channels - self.ch_m) * self.inv_ch_s, nan=0.0
        ).clamp(-10.0, 10.0)
        features = self.stem(normalised)
        next_state: list[Tensor] = []
        block_index = 0
        for block in self.blocks:
            features, next_history = block(features, state[block_index])
            next_state.append(next_history)
            block_index += 1

        deriv_history = state[self.block_count]
        deriv_taps = torch.cat((deriv_history[:, 0], deriv_history[:, 1], normalised), dim=1)
        derivative = functional.gelu(
            functional.linear(deriv_taps, self.deriv_weight, self.deriv_bias)
        )
        next_deriv = torch.cat((deriv_history[:, 1:], normalised.unsqueeze(1)), dim=1)
        next_state.append(next_deriv)

        fades = state[self.block_count + 1]
        next_fades = fades * self.fade_keep + normalised.unsqueeze(1) * self.fade_drive
        next_state.append(next_fades)
        tick_plus_one = (ticks.to(normalised.dtype) + 1.0).unsqueeze(1)
        correction = -torch.expm1(self.fade_log_keep * tick_plus_one)
        averages = (next_fades / correction.unsqueeze(-1)).reshape(
            normalised.shape[0], self.fade_count * self.n_channels
        )
        age = self._age_feature(ticks, normalised.dtype)
        slow_out = self.slow(torch.cat((averages, age), dim=1))

        if self.has_store:
            reads, next_store = self.store_step(features, state[self.block_count + 2 :])
            next_state.extend(next_store)
            if self.is_store_routed:
                fused = self.fuse(torch.cat((features, derivative, slow_out), dim=1))
                head_input = torch.cat((fused, reads), dim=1)
            else:
                head_input = self.fuse(torch.cat((features, derivative, slow_out, reads), dim=1))
        else:
            head_input = self.fuse(torch.cat((features, derivative, slow_out), dim=1))

        projected = functional.linear(head_input, self.head_weight, self.head_bias)
        mu = projected[:, : self.gauss_count] * self.gauss_y_s + self.gauss_y_m
        log_sigma = torch.clamp(
            projected[:, self.gauss_count : 2 * self.gauss_count],
            min=self.logsig_lo,
            max=self.logsig_hi,
        )
        sigma = log_sigma.exp() * self.gauss_sigma_scale
        if self.has_physical_floor:
            sigma = torch.maximum(sigma, self.physical_floor)
        probabilities = torch.sigmoid(
            projected[:, 2 * self.gauss_count :] + self.prob_logit_shift
        )
        belief = torch.cat((mu, sigma, probabilities), dim=1).index_select(1, self.belief_columns)
        return belief.float(), next_state

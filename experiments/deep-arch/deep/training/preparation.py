"""Data on the device (Prepared, prepare) and the model built for each arm.

prepare reads the source once: inputs per episode, labels, supervised rows. It fits the channel
and label scalers on the supervised train rows (fill entries left out), sets fill entries to the
channel mean, and sets labels off the supervised mask to NaN (and inputs after the cut to the
channel mean, so a blow-up frame never reaches the net).
"""

import gc
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np

from deep.s2 import targets
from deep.training.hashing import canon, sha_bytes
from deep.training.raw_sets import (
    LabelSpec,
    StoreLayout,
    build_set_store,
    fit_scalers,
    labelled_guesses,
    read_sets,
)
from deep.training.run_config import ROUND2_NET_DEFAULTS, config_for_hash, train_cfg
from deep.training.sources import LegacySource, PackedSource, packed_inputs

if TYPE_CHECKING:
    import torch

    from deep.s2.networks import GuesserConfig
    from deep.s2.networks.base import Base
    from deep.s2.networks.spike_heads import SpikeFit
    from deep.training.store import Store

LOG = logging.getLogger("s2.trainer")
BASE_RATE_FLOOR = 1e-3
POS_WEIGHT_RANGE = (1, 50)
LEGACY_NET_OPTIONS = ("h2_filters", "h5_summary", "temporal")


class Prepared:
    """Everything a run needs from the data, shared by every arm with the same inputs and labels.

    gpu_worker can keep one per device. Attributes: stores, scalers (ch_m, ch_s, y_m, y_s), base
    rates, guesses and kinds with their gauss (g) / bern (b) indices, input names; key = what it
    depends on. The attribute names are read by the trainer and the tests.
    """

    guesses: list[str]
    kinds: list[str]
    names: list[str]
    modes: dict | None
    g: list[int]
    b: list[int]
    ch_m: np.ndarray
    ch_s: np.ndarray
    y_m: np.ndarray
    y_s: np.ndarray
    base: np.ndarray
    stores: dict[str, "Store"]
    src: PackedSource | LegacySource
    stride: int
    device: "torch.device | str"
    fit_set: str
    score_sets: tuple[str, ...]
    dropped_blowup: int
    key: str


def preparation_key(
    src: PackedSource | LegacySource, cfg: dict, raw: dict, label_spec: LabelSpec, names: list[str]
) -> str:
    """Return the SHA-256 of what a Prepared depends on: data, split, inputs, labels, episodes."""
    record = dict(
        data=src.data_id,
        split=src.split_id,
        features=config_for_hash(cfg).get("features"),
        frame=cfg.get("frame", True),
        guesses=label_spec.guesses,
        modes=label_spec.modes,
        max_len=train_cfg(cfg)["max_len"],
        sets={set_name: [row[0]["key"] for row in rows] for set_name, rows in raw.items()},
        inputs=names,
    )
    shuffle = train_cfg(cfg).get("shuffled_labels")
    if shuffle is not None:
        record["shuffled_labels"] = shuffle
    if label_spec.event_tick_weight is not None:
        record["event_tick_weight"] = label_spec.event_tick_weight
    if label_spec.mmap_dir is not None:
        record["mmap_preparation"] = True
    return sha_bytes(canon(record).encode())


def prepare(
    src: "PackedSource | LegacySource",
    cfg: dict[str, Any],
    device: "torch.device | str" = "cpu",
    sets: tuple[str, ...] | None = None,
    inputs: tuple[Callable, list[str]] | None = None,
) -> Prepared:
    """Read the source once and return the Prepared data of every set (see the module docstring)."""
    train_settings = train_cfg(cfg)
    build, names = inputs if inputs is not None else packed_inputs(cfg)
    is_default = cfg.get("guesses", "default") == "default"
    guesses = targets.DEFAULT_GUESSES if is_default else list(cfg["guesses"])
    modes = cfg.get("modes")
    other_sets = tuple(name for name in src.score_sets if name != src.fit_set)
    sets = sets or (("train", src.fit_set) + other_sets)
    scratch = (
        TemporaryDirectory(prefix="deep-prep-") if train_settings.get("mmap_preparation") else None
    )
    mmap_dir = None if scratch is None else Path(scratch.name)
    label_spec = LabelSpec(guesses, modes, train_settings.get("event_tick_weight"), mmap_dir)
    raw = read_sets(src, sets, build, label_spec, train_settings["max_len"])
    keep = labelled_guesses(raw["train"], guesses)
    guesses = [guesses[index] for index in keep]
    kinds = [targets.HEAD_BY_NAME_WITH_OPTIONAL[guess].kind for guess in guesses]
    gauss_indices = [index for index, kind in enumerate(kinds) if kind == "gauss"]
    bern_indices = [index for index, kind in enumerate(kinds) if kind == "bern"]
    scalers = fit_scalers(raw["train"], keep, len(names), (gauss_indices, bern_indices))
    oracle_scaler = None
    channel_mean, channel_sd = scalers.channel_mean, scalers.channel_sd
    if train_settings.get("oracle_inputs"):
        oracle_scaler = (scalers.label_mean, scalers.label_sd)
        names = (
            names
            + [f"oracle_{guess}" for guess in guesses]
            + [f"oracle_missing_{guess}" for guess in guesses]
        )
        channel_mean = np.r_[channel_mean, np.zeros(2 * len(guesses))]
        channel_sd = np.r_[channel_sd, np.ones(2 * len(guesses))]
    prepared = Prepared()
    prepared._scratch = scratch
    prepared.guesses, prepared.kinds, prepared.names, prepared.modes = guesses, kinds, names, modes
    prepared.g, prepared.b = gauss_indices, bern_indices
    prepared.ch_m = channel_mean.astype(np.float32)
    prepared.ch_s = channel_sd.astype(np.float32)
    prepared.y_m, prepared.y_s, prepared.base = (
        scalers.label_mean,
        scalers.label_sd,
        scalers.base_rate,
    )
    prepared.stores, prepared.src, prepared.stride, prepared.device = {}, src, src.stride, device
    prepared.fit_set, prepared.score_sets = src.fit_set, tuple(src.score_sets)
    prepared.dropped_blowup = src.dropped_blowup
    prepared.key = preparation_key(src, cfg, raw, replace(label_spec, guesses=guesses), names)
    layout = StoreLayout(keep, channel_mean, gauss_indices, bern_indices, oracle_scaler)
    shuffle = train_settings.get("shuffled_labels")
    is_all_on_device = train_settings.get("data_residency") == "all_on_device"
    for set_name in sets:
        is_resident = is_all_on_device or set_name in ("train", src.fit_set)
        set_layout = (
            replace(layout, shuffle_seed=shuffle["seed"])
            if shuffle and set_name == "train"
            else layout
        )
        if mmap_dir is not None:
            set_layout = replace(set_layout, mmap_prefix=mmap_dir / set_name)
        prepared.stores[set_name] = build_set_store(
            raw[set_name], set_layout, device, is_resident, is_on_device=is_all_on_device
        )
        if is_all_on_device:
            # The rows now live on the device: drop the host episodes before the next set.
            del raw[set_name]
            gc.collect()
    LOG.info(
        "prepared %s: %d channels, %d guesses; %s",
        prepared.key[:12],
        len(names),
        len(guesses),
        {name: (len(store), int(store.lens.sum())) for name, store in prepared.stores.items()},
    )
    return prepared


def arms() -> list[str]:
    """Return every arm the trainer builds: ARCHS and the reference arm h1."""
    from deep.s2.networks import ARCHS  # noqa: PLC0415 - the networks load with torch

    return list(ARCHS) + ["h1"]


def network_options(cfg: dict[str, Any]) -> tuple[str, dict, dict]:
    """Return (arch, GuesserConfig options, extra) from the run config's arch and net block."""
    net = dict(cfg.get("net", {}))
    arch = cfg.get("arch") or net.pop("seq_arch", None)
    net.pop("seq_arch", None)
    if arch not in arms():
        raise ValueError(f"arch {arch!r}: one of {arms()}")
    extra = {**net.pop("extra", {}), "arch": arch, "thin_every": net.pop("thin_every", 5)}
    if "age_mode" in net:
        age_mode = net.pop("age_mode")
        if age_mode == "default":
            extra.pop("age_mode", None)
        else:
            extra["age_mode"] = age_mode
    for name, default in ROUND2_NET_DEFAULTS.items():
        if name in net:
            value = net.pop(name)
            if value != default:
                extra[name] = value
    if "fades_s" in net:
        extra["fades_s"] = list(net.pop("fades_s"))
    for name in LEGACY_NET_OPTIONS:
        if net.get(name):
            raise ValueError(
                f"net.{name} = {net[name]}: not an arm option in the trainer "
                "(H2 / H5 / legacy GRU path)"
            )
        net.pop(name, None)
    return arch, net, extra


def build_model(
    prep: Prepared, cfg: dict[str, Any]
) -> tuple["Base[Any]", "GuesserConfig", "torch.Tensor"]:
    """Return (model on the device with its scalers, its config, the yes/no positive weights)."""
    import torch  # noqa: PLC0415 - torch loads with the trainer

    from deep.s2 import networks  # noqa: PLC0415 - the networks load with torch

    arch, net, extra = network_options(cfg)
    train_settings = train_cfg(cfg)
    spike_fits = _fit_spike_heads(prep, net)
    age_names = ("age_t", "age_log1p_t")
    has_age_override = extra.get("age_mode", "default") != "default" or "stitch" in train_settings
    if has_age_override and all(name in prep.names for name in age_names):
        extra["age_columns"] = [prep.names.index(name) for name in age_names]
    _configure_grip_quantile(prep, net, extra, spike_fits)
    fraction = net.get("sigma_floor_fraction")
    sigma_floor = resolved_sigma_floors(
        prep.guesses, extra.pop("sigma_floor_overrides", None), fraction
    )
    fraction_only = extra.pop("sigma_floor_fraction_only_heads", ())
    if fraction_only:
        gaussian_names = [
            name
            for name in prep.guesses
            if targets.HEAD_BY_NAME_WITH_OPTIONAL[name].kind == "gauss"
        ]
        if net.get("sigma_floor_fraction") is None or set(fraction_only) - set(gaussian_names):
            raise ValueError(
                "fraction-only floors require sigma_floor_fraction and active Gaussian heads"
            )
        extra["sigma_floor_fraction_only_indices"] = [
            gaussian_names.index(name) for name in fraction_only
        ]
    if extra.get("store_per_constant"):
        extra["head_names"] = prep.guesses
    judge = train_settings.get("driver_adversary")
    if judge is not None:
        from deep.training.driver_targets import driver_classes  # noqa: PLC0415

        if arch == "h1":
            raise ValueError("train.driver_adversary requires a registry arm")
        classes = driver_classes(prep.stores["train"].meta)
        extra["driver_adversary"] = {
            **judge,
            "hidden": judge.get("hidden"),
            "classes": len(classes),
        }
    model_config = networks.GuesserConfig(
        n_in=0,
        n_ch=len(prep.names),
        kinds=list(prep.kinds),
        slices={},
        sigma_floor=sigma_floor,
        spike_positions=tuple(fit.position for fit in spike_fits),
        extra=extra,
        **net,
    )
    model = (
        networks.H1Sequence(model_config, 0) if arch == "h1" else networks.build(model_config, 0)
    )
    model = model.to(prep.device)
    model.ch_m.copy_(torch.as_tensor(prep.ch_m))
    model.ch_s.copy_(torch.as_tensor(prep.ch_s))
    model.sc.y_m.copy_(torch.as_tensor(prep.y_m, dtype=torch.float32))
    model.sc.y_s.copy_(torch.as_tensor(prep.y_s, dtype=torch.float32))
    if spike_fits:  # the ridge baseline's light Prepared has no Gaussian index list
        model.sc.set_spike_fits(prep.g, spike_fits)
    model.loss_clip_nats = train_settings.get("loss_clip_nats")
    model.base_rate = prep.base
    positive_ratio = (1 - prep.base) / np.maximum(prep.base, BASE_RATE_FLOOR)
    pos_weight = torch.tensor(np.clip(positive_ratio, *POS_WEIGHT_RANGE), dtype=torch.float32)
    # Weighted BCE learns logit(p) + log w, so the logit is shifted back by -log w.
    networks.set_logit_shift(model, -torch.log(pos_weight))
    return model, model_config, pos_weight.to(prep.device)


def _fit_spike_heads(prep: Prepared, net: dict[str, Any]) -> tuple["SpikeFit", ...]:
    from deep.s2.networks.config import validate_spike_heads  # noqa: PLC0415
    from deep.s2.networks.h1_parts import Scalers  # noqa: PLC0415

    requested = net.get("spike_heads")
    validate_spike_heads(requested)
    if not requested:
        return ()
    if net.get("mdn"):
        raise ValueError("net.mdn cannot be combined with spike heads")
    if requested != "auto":
        invalid = set(requested) - targets.SIGMA_FLOOR.keys()
        if invalid:
            raise ValueError(f"net.spike_heads requires Gaussian head names, got {sorted(invalid)}")
    gaussian_names = [prep.guesses[index] for index in prep.g]
    return Scalers.fit_spikes(prep.stores["train"].Y_host, prep.g, gaussian_names, requested)


def _configure_grip_quantile(prep: Prepared, net: dict, extra: dict, spike_fits: tuple) -> None:
    """Use the mean slot for the D67/D68 lower quantile and save its fitted prior."""
    tau = extra.pop("grip_lower_bound_tau", None)
    if "grip_lower_bound" not in prep.guesses:
        if tau is not None:
            raise ValueError("net.grip_lower_bound_tau requires active grip_lower_bound labels")
        return
    if type(tau) not in (float, int) or not 0 < tau < 1:
        raise ValueError("grip_lower_bound requires net.grip_lower_bound_tau in (0, 1)")
    column = prep.guesses.index("grip_lower_bound")
    position = prep.g.index(column)
    if net.get("mdn") or any(fit.position == position for fit in spike_fits):
        raise ValueError("grip_lower_bound requires a single non-spike mean slot")
    labels = prep.stores["train"].Y_host[:, column]
    prior = (np.nanquantile(labels, tau) - prep.y_m[column]) / prep.y_s[column]
    extra["grip_quantile"] = {"position": position, "tau": tau, "prior": float(prior)}


def resolved_sigma_floors(
    guesses: list[str], overrides: dict | None, fraction: float | None = None
) -> list[float]:
    """Return positive sigma floors in the original units of each Gaussian head."""
    overrides = {} if overrides is None else overrides
    gaussian_names = {
        name for name, head in targets.HEAD_BY_NAME_WITH_OPTIONAL.items() if head.kind == "gauss"
    }
    if not isinstance(overrides, dict) or overrides.keys() - gaussian_names:
        raise ValueError("net.sigma_floor_overrides must map Gaussian head names to floors")
    if any(
        type(value) not in (int, float) or not np.isfinite(value) or value <= 0
        for value in overrides.values()
    ):
        raise ValueError("net.sigma_floor_overrides requires positive finite floors")
    floors = []
    for guess in guesses:
        if guess not in gaussian_names:
            continue
        floor = overrides.get(guess, targets.SIGMA_FLOOR.get(guess))
        if floor is None:
            if fraction is None and guess != "grip_lower_bound":
                raise ValueError(f"{guess} requires a sigma_floor_override or sigma_floor_fraction")
            # A numerical placeholder for the unused or fraction-bounded absolute floor.
            floor = float(np.finfo(np.float32).tiny)
        floors.append(floor)
    return floors

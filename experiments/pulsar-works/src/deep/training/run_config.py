"""Training settings: the TRAIN defaults, the keys left out of the resume key, and validation."""

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class StitchSettings:
    """Enabled stitching settings, with sequence and chunk lengths in seconds."""

    enabled: bool = False
    min_length_s: float = 24.0
    max_length_s: float = 60.0
    chunk_s: float = 12.0
    batch_sequences: int = 8
    validation_seed: int = 0
    is_batched: bool = True  # all sequences of a micro-batch in one padded forward per chunk
    micro_sequences: int = 0  # sequences per forward (0 = the whole logical batch)


# The key names are the run config format (config.json "train" block), so they stay short.
TRAIN = dict(
    updates=None,
    passes=None,
    batch_episodes=8,
    micro=8,
    lr=1e-3,
    wd=1e-4,
    warmup=0.05,
    lr_end=0.05,
    clip=1.0,
    seed=0,
    precision="fp32",
    log_every=50,
    fit_subset=64,
    ckpt_every_s=300.0,
    ckpt_every=0,
    pred_batch=32,
    max_len=None,
    select_heads="default",
)
# These change no weight, so they are left out of the resume key.
ROUND2_NET_DEFAULTS = {
    "store_leak_s": None,
    "store_leak_scope": "all",
    "store_surprise_k": None,
    "store_surprise_rule": "round2",  # W2 test; "fixed" = D34's k sqrt(1/w + 1/P)
    "store_surprise_fused": False,  # W2 reset mask by a no-grad scan, values by recurrence
    "store_fast_s": None,
    "store_per_constant": False,
    "lru_keep_cap_s": None,
    "sigma_floor_overrides": None,
    "sigma_floor_fraction_only_heads": None,
    "grip_lower_bound_tau": None,
    "trunk_dropout": 0.0,
    "attn_efficient_chunks": False,
}
ROUND2_TRAIN_DEFAULTS = {
    "driver_adversary": None,
    "oracle_inputs": False,
    "shuffled_labels": None,
}

ROUND3_NET_DEFAULTS = {"spike_heads": None, "sigma_floor_fraction": None}
ROUND3_TRAIN_DEFAULTS = {"loss_clip_nats": None, "early_stop_fraction": None}

ROUND4_TRAIN_DEFAULTS = {
    "plateau_stop_fraction": None,
    "update_cap_multiplier": 1,
    "cosine_over_cap": False,
    "event_tick_weight": None,
    "mmap_preparation": False,
    "data_residency": "default",
    "async_index_copies": False,
    "matmul_precision": "highest",
    "compile": False,
}
DATA_RESIDENCIES = ("default", "all_on_device")

NOT_IN_KEY = ("ckpt_every_s", "ckpt_every", "pred_batch", "_kill_at")


def stitch_settings(train_settings: dict[str, Any]) -> StitchSettings | None:
    """Return validated stitching settings or None for the episode path."""
    options = train_settings.get("stitch", {})
    if not isinstance(options, dict) or type(options.get("enabled", False)) is not bool:
        raise ValueError("train.stitch must be an object with a boolean enabled field")
    if not options.get("enabled"):
        return None
    unknown = options.keys() - StitchSettings.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(f"unknown train.stitch keys: {sorted(unknown)}")
    settings = StitchSettings(**{"batch_sequences": train_settings["batch_episodes"], **options})
    lengths_s = (settings.min_length_s, settings.max_length_s, settings.chunk_s)
    if any(
        type(length_s) not in (float, int) or not math.isfinite(length_s) or length_s <= 0
        for length_s in lengths_s
    ):
        raise ValueError("train.stitch lengths and chunk_s must be positive finite seconds")
    if settings.min_length_s > settings.max_length_s:
        raise ValueError("train.stitch.min_length_s must be <= max_length_s")
    if type(settings.batch_sequences) is not int or settings.batch_sequences < 1:
        raise ValueError("train.stitch.batch_sequences must be a positive integer")
    if type(settings.validation_seed) is not int or settings.validation_seed < 0:
        raise ValueError("train.stitch.validation_seed must be a nonnegative integer")
    if type(settings.micro_sequences) is not int or settings.micro_sequences < 0:
        raise ValueError("train.stitch.micro_sequences must be a nonnegative integer")
    return settings


def train_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the run's train settings: TRAIN with the config's "train" block on top, checked."""
    settings = {**TRAIN, **cfg.get("train", {})}
    optional_defaults = ROUND2_TRAIN_DEFAULTS | ROUND3_TRAIN_DEFAULTS | ROUND4_TRAIN_DEFAULTS
    unknown = settings.keys() - TRAIN.keys() - optional_defaults.keys() - {"_kill_at", "stitch"}
    if unknown:
        raise ValueError(f"unknown train keys: {sorted(unknown)}")
    validate_round2_train(settings)
    validate_round3_train(settings)
    validate_round4_train(settings)
    for name, default in optional_defaults.items():
        if settings.get(name) == default:
            settings.pop(name, None)
    if settings["precision"] not in ("fp32", "bf16"):
        raise ValueError(f"precision {settings['precision']!r}: fp32 or bf16")
    stitching = stitch_settings(settings)
    if stitching is not None:
        settings["stitch"] = asdict(stitching)
        # The episode cap belongs to the episode path. Stitching needs whole episodes.
        settings["max_len"] = None
    else:
        settings.pop("stitch", None)
    if stitching is None and settings["batch_episodes"] % settings["micro"]:
        raise ValueError(
            f"micro {settings['micro']} must divide batch_episodes {settings['batch_episodes']}"
        )
    return settings


def config_for_hash(config: dict[str, Any]) -> dict[str, Any]:
    """Omit explicit default switches from an existing run's config identity."""
    result = dict(config)
    train = config.get("train", {})
    stitch = train.get("stitch")
    if isinstance(stitch, dict) and not stitch.get("enabled"):
        result["train"] = {name: value for name, value in train.items() if name != "stitch"}
        if not result["train"]:
            result.pop("train")
    net = config.get("net", {})
    if net.get("age_mode") == "default" and net.get("extra", {}).get("age_mode") is None:
        result["net"] = {name: value for name, value in net.items() if name != "age_mode"}
        if not result["net"]:
            result.pop("net")
    for group, defaults in (
        ("net", ROUND2_NET_DEFAULTS | ROUND3_NET_DEFAULTS),
        ("train", ROUND2_TRAIN_DEFAULTS | ROUND3_TRAIN_DEFAULTS | ROUND4_TRAIN_DEFAULTS),
        ("features", {"physics_inputs": False, "fast_signals": False}),
    ):
        fields = result.get(group)
        if fields is not None and any(
            fields.get(name, ...) == default for name, default in defaults.items()
        ):
            kept = {
                name: value for name, value in fields.items() if value != defaults.get(name, ...)
            }
            if kept:
                result[group] = kept
            else:
                result.pop(group)
    return result


def validate_round2_train(settings: dict[str, Any]) -> None:
    """Check the oracle switch, shuffle seed, and driver-judge parameters."""
    if type(settings.get("oracle_inputs", False)) is not bool:
        raise ValueError("train.oracle_inputs must be boolean")
    shuffle = settings.get("shuffled_labels")
    if shuffle is not None and (
        not isinstance(shuffle, dict)
        or shuffle.keys() != {"seed"}
        or type(shuffle["seed"]) is not int
        or shuffle["seed"] < 0
    ):
        raise ValueError("train.shuffled_labels must select a nonnegative integer seed")
    judge = settings.get("driver_adversary")
    if judge is None:
        return
    if not isinstance(judge, dict) or judge.keys() - {"lambda", "hidden"} or "lambda" not in judge:
        raise ValueError("train.driver_adversary must specify lambda and optional hidden")
    strength, width = judge["lambda"], judge.get("hidden")
    if type(strength) not in (int, float) or not math.isfinite(strength) or strength < 0:
        raise ValueError("train.driver_adversary.lambda must be finite and nonnegative")
    if width is not None and (type(width) is not int or width <= 0):
        raise ValueError("train.driver_adversary.hidden must be null or a positive integer")


def validate_round3_train(settings: dict[str, Any]) -> None:
    """Check optional positive clipping nats and fractional stopping patience."""
    for name in ROUND3_TRAIN_DEFAULTS:
        value = settings.get(name)
        if value is not None and (
            type(value) not in (float, int) or not math.isfinite(value) or value <= 0
        ):
            raise ValueError(f"train.{name} must be positive and finite")
    if settings.get("early_stop_fraction") is not None and settings["early_stop_fraction"] > 1:
        raise ValueError("train.early_stop_fraction must be in (0, 1]")


def validate_round4_train(settings: dict[str, Any]) -> None:
    """Check D90's optional update cap, patience fraction and cosine switch."""
    multiplier = settings.get("update_cap_multiplier", 1)
    if type(multiplier) is not int or multiplier < 1:
        raise ValueError("train.update_cap_multiplier must be a positive integer")
    fraction = settings.get("plateau_stop_fraction")
    if fraction is not None and (type(fraction) not in (float, int) or not 0 < fraction <= 1):
        raise ValueError("train.plateau_stop_fraction must be in (0, 1]")
    if fraction is not None and settings.get("early_stop_fraction") is not None:
        raise ValueError("select either plateau_stop_fraction or early_stop_fraction")
    weight = settings.get("event_tick_weight")
    if weight is not None and (
        type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0
    ):
        raise ValueError("train.event_tick_weight must be positive and finite")
    if type(settings.get("mmap_preparation", False)) is not bool:
        raise ValueError("train.mmap_preparation must be boolean")
    if settings.get("matmul_precision", "highest") not in ("highest", "tf32"):
        raise ValueError("train.matmul_precision must be highest or tf32")
    for name in ("async_index_copies", "compile"):
        if type(settings.get(name, False)) is not bool:
            raise ValueError(f"train.{name} must be boolean")
    if settings.get("data_residency", "default") not in DATA_RESIDENCIES:
        raise ValueError(f"train.data_residency must be one of {DATA_RESIDENCIES}")
    if type(settings.get("cosine_over_cap", False)) is not bool:
        raise ValueError("train.cosine_over_cap must be boolean")

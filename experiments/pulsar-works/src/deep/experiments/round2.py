"""Round 2 stitched runs based on the default screen settings of job 812102."""

from copy import deepcopy
from typing import Any

from deep.experiments.experiment import Experiment

UPDATES = 69_660
SEEDS = (0, 1, 2)
BASE_ARMS = ("tcn_store", "tcn", "lru")
COMMON_SWITCHES = {
    "W5a": {"net": {"age_mode": "capped_12s"}},
    "W5b": {"net": {"age_mode": "none"}},
    "W6": {"features": {"physics_inputs": True}},
    "W7": {"train": {"driver_adversary": {"lambda": 0.1, "hidden": None}}},
    "W8": {"net": {"sigma_floor_overrides": {"tick_s": 0.0001}}},
    "W9": {"net": {"trunk_dropout": 0.1}},
}
ARM_SWITCHES = {
    "tcn_store": {
        "W1": {"net": {"store_leak_s": 12.0, "store_leak_scope": "all"}},
        "W2": {"net": {"store_surprise_k": 3.0}},
        "W3": {"net": {"store_fast_s": 2.0}},
        "W4": {"net": {"store_per_constant": True}},
    },
    "tcn": {},
    "lru": {"W1": {"net": {"lru_keep_cap_s": 12.0}}},
}
CONTROL_SWITCHES = {
    "K1": {"train": {"oracle_inputs": True}},
    "K2": {"train": {"shuffled_labels": {"seed": 0}}},
    "K5": {"net": {"extra": {"attn_causal": True}, "attn_efficient_chunks": True}},
}


def _families() -> list[tuple[str, str, dict]]:
    return [
        *(
            (arm, tag, overrides)
            for arm in BASE_ARMS
            for tag, overrides in {"base": {}, **ARM_SWITCHES[arm], **COMMON_SWITCHES}.items()
        ),
        *((arm, tag, CONTROL_SWITCHES[tag]) for arm in BASE_ARMS for tag in ("K1", "K2")),
        ("attn_full", "K5", CONTROL_SWITCHES["K5"]),
    ]


def run_configs() -> list[dict[str, Any]]:
    """Return 99 independent run configs in complete seed rounds."""
    configs = []
    for seed in SEEDS:
        for arm, tag, overrides in _families():
            config = deepcopy(overrides)
            config.update(name=f"{arm}_{tag}_s{seed}", arch=arm)
            config.setdefault("train", {}).update(
                seed=seed, updates=UPDATES, stitch={"enabled": True}
            )
            configs.append(config)
    return configs


def entries() -> list[Experiment]:
    """Return each round 2 registry family with its three seeds."""
    return [
        Experiment(
            name=f"round2:{arm}:{tag}",
            arm=arm,
            seeds=SEEDS,
            variant=tag,
            budget=f"updates {UPDATES}",
            stage="s2",
            plan_section=f"{tag} (round 2)",
            source="round2",
            is_wired=True,
        )
        for arm, tag, _ in _families()
    ]

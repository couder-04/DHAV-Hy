"""Group written run configs by run family: one family per name without its seed suffix."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_SEED_SUFFIX = re.compile(r"_s(\d+)$")


@dataclass(frozen=True)
class RunGroup:
    """Run configs that differ only in their seed."""

    family_name: str
    first_config: Mapping[str, Any]
    seeds: tuple[int, ...]


def budget_text(train_settings: Mapping[str, Any]) -> str:
    """Return the budget as a config states it: updates, passes, or epochs with early stop."""
    if train_settings.get("updates"):
        return f"updates {train_settings['updates']}"
    if train_settings.get("passes"):
        return f"passes {train_settings['passes']:g}"
    if "epochs" in train_settings:
        return f"epochs {train_settings['epochs']} (early stop)"
    return "trainer default"


def group_by_seed(configs: Iterable[Mapping[str, Any]]) -> list[RunGroup]:
    """Return one group per run family in first-seen order.

    A name without a ``_s<k>`` suffix is its own family.
    """
    order: list[str] = []
    first: dict[str, Mapping[str, Any]] = {}
    seeds: dict[str, list[int]] = {}
    for config in configs:
        match = _SEED_SUFFIX.search(config["name"])
        family_name = config["name"][: match.start()] if match else config["name"]
        seed = int(match.group(1)) if match else int(config.get("train", {}).get("seed", 0))
        if family_name not in first:
            order.append(family_name)
            first[family_name] = config
            seeds[family_name] = []
        seeds[family_name].append(seed)
    return [RunGroup(name, first[name], tuple(sorted(set(seeds[name])))) for name in order]

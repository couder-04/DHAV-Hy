"""rules.json: load and check it, the arm families and roles, paths relative to it."""

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deep.jobs.graph.task_model import ROLES

if TYPE_CHECKING:
    from deep.jobs.graph.context import GraphContext

# rules.json stays next to the cluster CLI entries (deep/training/job), where the scripts point.
RULES_PATH = Path(__file__).resolve().parents[2] / "training" / "job" / "rules.json"
REQUIRED_KEYS = (
    "arms", "arm_cost", "families", "rounds", "updates", "smoke_updates", "lr", "guess_groups",
    "min_arm_set", "pack", "l6", "l7", "ex", "telemetry_s", "walltime_s",
)  # fmt: skip
READ_BLOCK_BYTES = 1 << 22


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of one file, read in 4 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(READ_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rules(path: str | Path = RULES_PATH, override: dict | None = None) -> dict[str, Any]:
    """Return rules.json (graph section 5 defaults) as a checked dict.

    Parameters
    ----------
    path : str or Path
        The rules file.
    override : dict or None
        Merged on top (tests, dry run); a dict value updates the dict it replaces.

    Returns
    -------
    dict
        The rules plus "_file_sha256" (the file FRZ froze), "_sha256" (with the overrides) and
        "_path".
    """
    path = Path(path)
    with open(path) as file:
        rules = json.load(file)
    for name, value in (override or {}).items():
        is_dict_update = isinstance(value, dict) and isinstance(rules.get(name), dict)
        rules[name] = {**rules[name], **value} if is_dict_update else value
    missing = [name for name in REQUIRED_KEYS if name not in rules]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    unknown_roles = {arm: role for arm, role in rules["arms"].items() if role not in ROLES}
    if unknown_roles:
        raise ValueError(f"{path}: unknown arm roles {unknown_roles}")
    family_arms = [arm for arms in rules["families"].values() for arm in arms]
    if sorted(family_arms) != sorted(rules["arms"]):
        raise ValueError(f"{path}: families must hold every arm exactly once")
    if int(rules["rounds"]) < 1:
        raise ValueError("rounds must be >= 1")
    rules["_file_sha256"] = sha256_file(path)
    rules_text = json.dumps(rules, sort_keys=True, default=str)
    rules["_sha256"] = hashlib.sha256(rules_text.encode()).hexdigest()
    rules["_path"] = str(path)
    return rules


def family_of(rules: dict[str, Any], arm: str) -> str:
    """Return the family that holds one arm."""
    return next(family for family, arms in rules["families"].items() if arm in arms)


def arms_with(rules: dict[str, Any], *roles: str) -> list[str]:
    """Return the arms whose role is one of these, in rules.json order."""
    return [arm for arm, role in rules["arms"].items() if role in roles]


def rules_relative_path(ctx: "GraphContext", path: str | Path) -> Path:
    """Return path as given when absolute, else relative to the folder of the rules file."""
    path = Path(path)
    return path if path.is_absolute() else Path(ctx.rules["_path"]).parent / path

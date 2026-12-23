"""Round 3 gates, candidate arms, and controls for the stitched S2 comparison."""

from copy import deepcopy
from typing import Any

from deep.experiments.experiment import Experiment
from deep.experiments.round2 import ARM_SWITCHES, COMMON_SWITCHES, CONTROL_SWITCHES
from deep.s2.targets.groups import DEFAULT_GUESSES

UPDATES = 69_660
SEEDS = (0, 1, 2)
GUESSES = tuple(
    dict.fromkeys((*DEFAULT_GUESSES, "fall_h05", "fall_h10", "grip_margin", "torque_headroom"))
)
ROUND3_COMMON = {
    "net": {"spike_heads": "auto", "sigma_floor_fraction": 0.01},
    "train": {
        "loss_clip_nats": 20,
        "early_stop_fraction": 0.2,
        "warmup": 0.02,
        "lr_end": 0.10,
    },
}
STEP0_TCN = "s0_tcn_store_base_s0"
STEP0_LRU = "s0_lru_W5b_s0"
W4 = ARM_SWITCHES["tcn_store"]["W4"]["net"]
W2 = {
    **ARM_SWITCHES["tcn_store"]["W2"]["net"],
    "store_surprise_rule": "fixed",
    "store_surprise_fused": True,
}
GATE_FAMILIES = (
    ("s0_tcn_store_base", "tcn_store", {}),
    ("s0_lru_W5b", "lru", COMMON_SWITCHES["W5b"]["net"]),
)
CANDIDATES = (
    ("N1", "tcn_store", W4),
    ("N2", "tcn", COMMON_SWITCHES["W9"]["net"]),
    ("N3", "tcn_store", {**W4, **W2}),
    ("N4", "lru", COMMON_SWITCHES["W5b"]["net"]),
)


def _config(
    arm_name: str, architecture: str, net: dict, run_seed: int, *, control: str | None = None
) -> dict[str, Any]:
    config = deepcopy(ROUND3_COMMON)
    config["net"].update(net)
    config["train"].update(
        seed=run_seed, updates=UPDATES, stitch={"enabled": True, "batch_sequences": 8}
    )
    if control is not None:
        config["train"].update(deepcopy(CONTROL_SWITCHES[control]["train"]))
    return dict(**config, name=f"{arm_name}_s{run_seed}", arch=architecture, guesses=list(GUESSES))


def step0_configs() -> list[dict[str, Any]]:
    """Return the two seed-zero checks in gate order."""
    return [_config(name, architecture, net, 0) for name, architecture, net in GATE_FAMILIES]


def step1_configs(has_lru_passed: bool) -> list[dict[str, Any]]:
    """Return seed-matched candidates and their seed-zero controls."""
    candidates = CANDIDATES if has_lru_passed else CANDIDATES[:-1]
    configs = [
        _config(name, architecture, net, seed)
        for seed in SEEDS
        for name, architecture, net in candidates
    ]
    configs.extend(
        _config(f"{name}_K2", architecture, net, 0, control="K2")
        for name, architecture, net in candidates
    )
    name, architecture, net = candidates[0]
    configs.append(_config(f"{name}_K1", architecture, net, 0, control="K1"))
    return configs


def entries() -> list[Experiment]:
    """Return gate, candidate, and control families including the conditional N4."""
    families = [
        *((name, architecture, (0,)) for name, architecture, _ in GATE_FAMILIES),
        *((name, architecture, SEEDS) for name, architecture, _ in CANDIDATES),
        *((f"{name}_K2", architecture, (0,)) for name, architecture, _ in CANDIDATES),
        ("N1_K1", "tcn_store", (0,)),
    ]
    return [
        Experiment(
            name=f"round3:{name}",
            arm=architecture,
            seeds=seeds,
            variant=name,
            budget=f"updates {UPDATES}",
            stage="s2",
            plan_section="Step 0 (round 3)" if name.startswith("s0_") else "Step 1 (round 3)",
            source="round3",
            is_wired=True,
        )
        for name, architecture, seeds in families
    ]

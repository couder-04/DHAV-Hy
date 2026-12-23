"""The Stage 2 round-1 run plan as configs (D20, D21, s2-h1v) and the job-1 trainer configs.

Studies (each a list of runs on the SAME data and split):
  fades      D21: 4 fixed pairs + B (bank)                                             5 runs
  switches   D20: H2, H4, H5 on/off on the H1 core: "factorial" 8 or "oneoff" 4        (choice open)
  layers     s2-h1v test 1: keep each non-empty subset of {F1, F2, F3}                 7 runs
  rivals     s2-h1v: ridge, trees, MLP act/width/depth one at a time, attention        11 runs
  fill       code choice 1: copies, zeros+count, random+count, random+mask (D23),
             zeros+mask, learned+mask                                                  6 runs
  command    code choice 2: use_cmd on / off                                           2 runs
  labels     M1 / M2 / M3 for grip and motor                                           3 runs
The fades study runs first; its winner goes into the others ("base" below), unless told otherwise.

Job 1 (build contract C, graph v2): net_screen() and fade_round() write trainer configs (train.py
--pack): every arm on the same sampler, the same fixed number of updates, the same batch of 8 whole
episodes, seeds 0..S-1. The configs are written as they are built: key order is part of the files.
"""

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deep.experiments.e1_arms import H1_NET, NETS, ROLE
from deep.experiments.legacy_round1 import FADE_PAIRS, H1, SWITCH_OFF, SWITCH_ON
from deep.s1.frame_layout import FADE_BANK_S

SWITCH_NAMES = ("H2", "H4", "H5")
FILLS = {
    "copies": {"fill": "copies"},
    "zeros_count": {"fill": "zeros", "use_count": True},
    "random_count": {"fill": "random", "use_count": True},
    "random_mask": {"fill": "random", "use_mask": True},
    "zeros_mask": {"fill": "zeros", "use_mask": True},
    "learned_mask": {"fill": "zeros", "use_mask": True},
}
NO_LEGACY_SWITCHES = {"arch": "attention", "h2_filters": 0, "h5_summary": 0}


@dataclass(frozen=True)
class RoundBudget:
    """How many runs and how long: seeds 0..seeds-1, learning-curve shares, the fixed budget.

    updates: fixed updates per run, else passes over the train episodes. features: the Stage 2
    feature config, the same for every arm.
    """

    seeds: int = 3
    curve: tuple[float, ...] = (0.25, 0.5)
    updates: int | None = None
    passes: float = 10
    features: dict | None = None


@dataclass(frozen=True)
class RunInputs:
    """A trainer config's inputs besides name, arch, seed and budget; top: extra top-level keys."""

    features: dict | None = None
    net: dict | None = None
    train: dict | None = None
    role: str = "candidate"
    top: dict = field(default_factory=dict)


def merge(*configs: dict) -> dict:
    """Return the configs merged left to right; nested dicts merge, other values replace."""
    merged = {}
    for config in configs:
        for name, value in config.items():
            merged[name] = merge(merged.get(name, {}), value) if isinstance(value, dict) else value
    return merged


def switch_runs(base: dict, switches: str) -> list[dict]:
    """Return the D20 switch runs: "factorial" (8) or "oneoff" (all on, then each one off)."""
    if switches == "factorial":
        combos = itertools.product([0, 1], repeat=3)
    else:
        combos = [(1, 1, 1)] + [tuple(int(j != i) for j in range(3)) for i in range(3)]
    runs = []
    for is_on in combos:
        flags = dict(zip(SWITCH_NAMES, is_on, strict=True))
        parts = [SWITCH_ON[name] if on else SWITCH_OFF[name] for name, on in flags.items()]
        tag = "_".join(f"{name}{'on' if on else 'off'}" for name, on in flags.items())
        runs.append(merge(base, *parts, {"name": f"switch_{tag}"}))
    return runs


def rival_runs(base: dict) -> list[dict]:
    """Return the s2-h1v rival runs: ridge, trees, MLP act / width / depth, attention."""
    runs = [
        merge(base, {"name": "rival_ridge", "model": "ridge"}),
        merge(base, {"name": "rival_trees", "model": "trees"}),
    ]
    for activation in ("relu", "silu", "tanh"):
        runs.append(merge(base, {"name": f"rival_mlp_{activation}", "net": {"act": activation}}))
    for width in ((128, 64), (512, 256)):
        runs.append(merge(base, {"name": f"rival_mlp_w{width[0]}", "net": {"hidden": list(width)}}))
    for depth in ((256,), (256, 128, 64)):
        runs.append(
            merge(base, {"name": f"rival_mlp_d{len(depth)}", "net": {"hidden": list(depth)}})
        )
    runs.append(merge(base, {"name": "rival_attention_layered", "net": NO_LEGACY_SWITCHES}))
    raw_inputs = {"n_raw": 50, "n_thin": 0, "thin_every": 1}
    runs.append(
        merge(
            base,
            {"name": "rival_attention_raw50", "net": NO_LEGACY_SWITCHES, "features": raw_inputs},
        )
    )
    return runs


def plan(base_fades: tuple[float, ...] = (1.0, 3.0), switches: str = "factorial") -> list[dict]:
    """Return every round-1 run config, study by study (see the module docstring)."""
    base = merge(H1, {"features": {"fades_s": list(base_fades)}})
    runs = [
        merge(H1, {"name": f"fades_pair_{pair[0]}_{pair[1]}", "features": {"fades_s": list(pair)}})
        for pair in FADE_PAIRS
    ]
    runs.append(merge(H1, {"name": "fades_B_bank", "fade_method": "B"}))
    runs += switch_runs(base, switches)
    for count in range(1, 4):
        for kept in itertools.combinations(("F1", "F2", "F3"), count):
            layers = {"name": f"layers_{'_'.join(kept)}", "features": {"layers": list(kept)}}
            runs.append(merge(base, layers))
    runs += rival_runs(base)
    # Start fill (code choice 1, s2-code thread 23 Nov): judged on the "first_second" slice.
    for name, fill in FILLS.items():
        extra = {"net": {"learned_fill": True}} if name == "learned_mask" else {}
        runs.append(merge(base, {"name": f"fill_{name}", "features": fill}, extra))
    for use in (True, False):
        command = {"name": f"cmd_{'in' if use else 'out'}", "features": {"use_cmd": use}}
        runs.append(merge(base, command))
    # Label modes for the often-invisible guesses.
    for mode in ("M1", "M2", "M3"):
        runs.append(merge(base, {"name": f"labels_{mode}", "modes": {"grip": mode, "motor": mode}}))
    return runs


def trainer_run(name: str, arch: str, seed: int, budget: dict, inputs: RunInputs) -> dict:
    """Return a packed trainer config with architecture, inputs, budget and seed."""
    train = {
        "seed": seed,
        "batch_episodes": 8,
        "micro": 8,
        "precision": "fp32",
        **budget,
        **(inputs.train or {}),
    }
    return {
        "name": name,
        "arch": arch,
        "role": inputs.role,
        "frame": True,
        "features": dict(inputs.features or {}),
        "guesses": "default",
        "net": dict(inputs.net or {}),
        "train": train,
        **inputs.top,
    }


def run_budget(budget: RoundBudget, share: float = 1.0) -> dict[str, float]:
    """Return the same number of updates for every run: `updates`, or `passes` over the train set.

    A curve point at share f gets passes / f, so it makes the same number of updates on fewer
    episodes, up to one update of rounding.
    """
    if budget.updates:
        return {"updates": int(budget.updates)}
    return {"passes": float(budget.passes) / share}


def fade_round(budget: RoundBudget | None = None) -> list[dict]:
    """Return the fade study on the reference arm (H1 core as an episode model, trainer h1).

    The 4 fixed pairs and the bank (method B), each x seeds, plus the learning curve on the base
    pair (1.0, 3.0); its 100 % point is fades_pair_1.0_3.0. Methods A and C are deleted.
    """
    budget = budget or RoundBudget()
    runs = []
    for seed in range(budget.seeds):
        for pair in FADE_PAIRS:
            inputs = RunInputs(budget.features, {**H1_NET, "fades_s": list(pair)}, role="reference")
            name = f"fades_pair_{pair[0]}_{pair[1]}_s{seed}"
            runs.append(trainer_run(name, "h1", seed, run_budget(budget), inputs))
        bank = RunInputs(
            budget.features, {**H1_NET, "fades_s": list(FADE_BANK_S)}, role="reference"
        )
        runs.append(trainer_run(f"fades_B_bank_s{seed}", "h1", seed, run_budget(budget), bank))
    for share in budget.curve:
        for seed in range(budget.seeds):
            inputs = RunInputs(budget.features, H1_NET, role="reference", top={"train_frac": share})
            name = f"curve_{int(share * 100)}_s{seed}"
            runs.append(trainer_run(name, "h1", seed, run_budget(budget, share), inputs))
    return runs


def net_screen(budget: RoundBudget | None = None, arms: list[str] | None = None) -> list[dict]:
    """Return job 1 screen E1 (graph v2): every arm in NETS x seeds, plus curve points (seed 0).

    All on the trainer's shared sampler and budget (M34: 3 complete rounds). The inputs are the same
    for every arm; Stage 2 feature groups are off by default.
    """
    budget = budget or RoundBudget()
    arms = arms or list(NETS)

    def inputs_of(arm: str, top: dict | None = None) -> RunInputs:
        net = H1_NET if NETS[arm] == "h1" else {}
        return RunInputs(budget.features, net, role=ROLE.get(arm, "candidate"), top=top or {})

    runs = [
        trainer_run(f"{arm}_s{seed}", NETS[arm], seed, run_budget(budget), inputs_of(arm))
        for seed in range(budget.seeds)
        for arm in arms
    ]
    runs += [
        trainer_run(
            f"{arm}_curve{int(share * 100)}_s0",
            NETS[arm],
            0,
            run_budget(budget, share),
            inputs_of(arm, {"train_frac": share}),
        )
        for arm in arms
        for share in budget.curve
    ]
    return runs


def write(
    out: str | Path,
    only: str = "all",
    budget: RoundBudget | None = None,
    **plan_options: Any,  # noqa: ANN401
) -> list[dict]:
    """Write one JSON per run (NNN_<name>.json) for the plan, the fades or the nets; return them."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if only == "all":
        runs = plan(**plan_options)
    elif only == "fades":
        runs = fade_round(budget)
    else:
        runs = net_screen(budget)
    for index, config in enumerate(runs):
        with open(out / f"{index:03d}_{config['name']}.json", "w") as file:
            json.dump(config, file, indent=1)
    names = [config["name"] for config in runs]
    if len(set(names)) != len(names):
        raise ValueError("duplicate run names")
    print(f"{len(runs)} runs written to {out}")
    return runs

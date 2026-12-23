"""Round-1 H1 studies of deep.training.experiments and its job-1 fade round.

Studies: fades, switches, layers, rivals, fill, command and labels.

The study settings live here; deep.training.experiments builds its run configs from them, and the
entries below read those configs back, so every number is written once.
"""

from deep.experiments.e1_arms import arch_aliases
from deep.experiments.experiment import Experiment
from deep.experiments.run_groups import budget_text, group_by_seed
from deep.training.legacy.settings import DEFAULT_TRAIN

H1 = {
    "model": "nn",
    "features": {"fill": "random", "use_mask": True},
    "fade_method": "fixed",  # D23 start fill
    "net": {"hidden": [256, 128], "act": "elu", "h2_filters": 8, "h5_summary": 16},
}  # H1 = core + H2 + H5 (D20)
SWITCH_OFF = {"H2": {"net": {"h2_filters": 0}}, "H4": {}, "H5": {"net": {"h5_summary": 0}}}
SWITCH_ON = {"H2": {}, "H4": {"features": {"physics": True}}, "H5": {}}
FADE_PAIRS = ((0.5, 1.5), (1.0, 3.0), (0.25, 1.0), (0.5, 3.0))

# Study of each run-name prefix and the plan section named in the experiments.py docstring.
STUDY_BY_PREFIX = {
    "fades_": ("fades", "D21"),
    "switch_": ("switches", "D20"),
    "layers_": ("layers", "s2-h1v test 1"),
    "rival_": ("rivals", "s2-h1v"),
    "fill_": ("fill", "code choice 1"),
    "cmd_": ("command", "code choice 2"),
    "labels_": ("labels", "unknown"),
    "curve_": ("learning curve", "unknown"),
}


def _study_of(run_name: str) -> tuple[str, str]:
    for prefix, study in STUDY_BY_PREFIX.items():
        if run_name.startswith(prefix):
            return study
    return ("unknown", "unknown")


def _feature_path_arm(config: dict) -> str:
    """Model spelling of a feature-path run: "nn", "nn:attention", "ridge" or "trees"."""
    if config.get("model", "nn") != "nn":
        return config["model"]
    arch = config.get("net", {}).get("arch")
    return f"nn:{arch}" if arch else "nn"


def _plan_entries() -> list[Experiment]:
    # Imported here: deep.training.experiments imports this module at its top.
    from deep.training import experiments  # noqa: PLC0415

    configs = {}
    for switches in ("factorial", "oneoff"):
        for config in experiments.plan(switches=switches):
            configs.setdefault(config["name"], config)
    entries = []
    for name, config in configs.items():
        study, plan_section = _study_of(name)
        train_settings = {**DEFAULT_TRAIN, **config.get("train", {})}
        entries.append(
            Experiment(
                name=f"round1:{name}",
                arm=_feature_path_arm(config),
                seeds=(int(train_settings["seed"]),),
                variant=study,
                budget=budget_text(train_settings),
                stage="s2",
                plan_section=plan_section,
                source="round1",
                is_wired=True,
            )
        )
    return entries


def _fade_round_entries() -> list[Experiment]:
    # Imported here: deep.training.experiments imports this module at its top.
    from deep.training import experiments  # noqa: PLC0415

    entries = []
    for group in group_by_seed(experiments.fade_round()):
        study, plan_section = _study_of(group.family_name)
        config = group.first_config
        entries.append(
            Experiment(
                name=f"round1:job1:{group.family_name}",
                arm=config["arch"],
                seeds=group.seeds,
                variant=study,
                budget=budget_text(config["train"]),
                stage="s2",
                plan_section=plan_section,
                source="round1",
                is_wired=True,
                aliases=arch_aliases(config["arch"]),
            )
        )
    return entries


def entries() -> list[Experiment]:
    """Return the round-1 studies (feature path) and the job-1 fade round (trainer configs)."""
    return _plan_entries() + _fade_round_entries()

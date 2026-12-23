"""The experiment registry lists every planned run of the three sources and marks NotWired tasks."""

import subprocess
import sys
import traceback
from pathlib import Path

from deep.experiments import registry
from deep.experiments.e1_arms import SCREEN_ARMS
from deep.experiments.graph_source import graph_rules, is_task_wired
from deep.experiments.run_groups import group_by_seed
from deep.training import experiments

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKS = []


def check(name):
    def register(function):
        CHECKS.append((name, function))
        return function

    return register


@check("every rules.json arm has an E1 entry with the rules seeds and aliases for other spellings")
def _():
    rules = graph_rules()
    for arm in rules["arms"]:
        entry = registry.EXPERIMENT_BY_NAME[f"E1[{arm}]"]
        assert entry.seeds == tuple(range(int(rules["rounds"]))), entry
        assert entry.budget == f"updates {rules['updates']}", entry
    assert registry.EXPERIMENT_BY_NAME["E1[H1_noH5]"].aliases == ("h1",)
    assert "H1_noH5" in registry.EXPERIMENT_BY_NAME["screen[h1]"].aliases


@check("every screen arm, in the screen's order")
def _():
    screen_arms = [entry.arm for entry in registry.by_source("screen")]
    assert screen_arms == SCREEN_ARMS.split(","), screen_arms


@check("every round-1 run (both switch modes, fade round, net screen) has an entry")
def _():
    names = {entry.name for entry in registry.by_source("round1")}
    for switches in ("factorial", "oneoff"):
        for config in experiments.plan(switches=switches):
            assert f"round1:{config['name']}" in names, config["name"]
    for runs in (experiments.fade_round(), experiments.net_screen()):
        for group in group_by_seed(runs):
            assert f"round1:job1:{group.family_name}" in names, group.family_name


@check("L6 switches and L7 cells from rules.json; L7 is NotWired, so is_wired is False")
def _():
    rules = graph_rules()
    for switch in rules["l6"]["switches"]:
        assert registry.EXPERIMENT_BY_NAME[f"L6[{switch}]"].is_wired == is_task_wired("L6")
    for cell in rules["l7"]["cells"]:
        assert registry.EXPERIMENT_BY_NAME[f"L7[{cell}]"].is_wired is False
    assert is_task_wired("E1") and not is_task_wired("C2")


@check("controls read their variant from the adapters (K1 oracle, K2 shuffle, K3 overfit50)")
def _():
    variants = {entry.variant for entry in registry.REGISTRY if entry.plan_section.endswith("K1")}
    assert variants == {"oracle"}, variants
    assert "K2:shuffle" in registry.EXPERIMENT_BY_NAME
    assert registry.EXPERIMENT_BY_NAME["K3[tcn]:overfit50"].budget.startswith("updates ")


@check("python -m deep.experiments list runs and counts every entry")
def _():
    result = subprocess.run(
        [sys.executable, "-m", "deep.experiments", "list", "--stage", "s2"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    last_line = result.stdout.strip().splitlines()[-1]
    assert last_line.startswith(f"{len(registry.by_stage('s2'))} experiments"), last_line


def run():
    results = []
    for name, function in CHECKS:
        try:
            function()
            results.append((name, "pass", ""))
        except Exception:  # report every failing check, not only the first
            results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    for name, status, note in run():
        print(status, name, note)

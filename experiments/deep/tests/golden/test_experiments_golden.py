"""Golden check for the experiments step: every config of the three planning places stays equal.

The three places are `python -m deep.training.experiments write` (round-1 studies, job-1 configs),
`deep.jobs.screen` (its arm list and the run configs it submits), and the graph-v2 dry job
(`python -m deep.training.job.run --dry`, which writes config.json for every training call).

Usage: python -m tests.golden.test_experiments_golden <scratch dir> [--write]
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

from deep.jobs import dry, screen
from deep.jobs.graph.build import build
from deep.jobs.graph.rules_loader import load_rules
from deep.training import experiments

GOLDEN_PATH = Path(__file__).with_name("experiments.json")
REPO_ROOT = Path(__file__).resolve().parents[2]
DRY_OVERRIDE = {"run_curves_for": [], "status_every_s": 1.0, "l6": {"switches": ["stores"]}}


def canonical_hash(value):
    """Return the SHA-256 of the canonical JSON text of one config."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def written_plan_hashes(output_dir):
    """Return {plan label: {file name: config hash}} for every `experiments write` mode."""
    modes = {
        "all_factorial": ["--switches", "factorial"],
        "all_oneoff": ["--switches", "oneoff"],
        "only_nets": ["--only", "nets"],
        "only_fades": ["--only", "fades"],
    }
    hashes = {}
    for label, arguments in modes.items():
        plan_dir = output_dir / label
        with mock.patch.object(
            sys, "argv", ["experiments", "write", "--out", str(plan_dir)] + arguments
        ):
            experiments.main()
        hashes[label] = {
            path.name: canonical_hash(json.loads(path.read_text()))
            for path in sorted(plan_dir.glob("*.json"))
        }
    return hashes


class _RecordingPool:
    """Stand-in for ProcessPoolExecutor: records each submitted run config instead of training."""

    submitted_configs = []

    def __init__(self, *arguments, **options):
        del arguments, options

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        return False

    def submit(self, function, config, *arguments):
        del function, arguments
        _RecordingPool.submitted_configs.append(config)
        future = mock.Mock()
        future.result.return_value = (None, "not trained (golden capture)")
        return future


def screen_config_hashes(output_dir):
    """Return the screen's default arm string and the hash of every run config it submits."""
    _RecordingPool.submitted_configs = []
    fake_source = mock.Mock(data_id="golden-data")
    with (
        mock.patch.object(screen.sources, "PackedSource", return_value=fake_source),
        mock.patch.object(screen, "ProcessPoolExecutor", _RecordingPool),
    ):
        screen.main(
            ["--pack", "pack", "--split", "split.json", "--out", str(output_dir / "screen")]
        )
    return {
        "arms": screen.ARMS,
        "configs": {
            config["name"]: canonical_hash(config) for config in _RecordingPool.submitted_configs
        },
    }


def graph_hashes(output_dir):
    """Return the graph task ids and the hash of every config.json the dry job writes."""
    rules = load_rules(override=DRY_OVERRIDE)
    task_keys = [task.key for task in build(rules, impl=dry.impl())]
    job_dir = output_dir / "dry_job"
    command = [sys.executable, "-m", "deep.training.job.run", "--dry", "--out", str(job_dir)]
    command += ["--gpus", "0,1", "--cpus", "6", "--rules-override", json.dumps(DRY_OVERRIDE)]
    subprocess.run(command, cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    configs = {
        str(path.relative_to(job_dir)): canonical_hash(json.loads(path.read_text()))
        for path in sorted(job_dir.rglob("config.json"))
    }
    return {"task_keys": task_keys, "configs": configs}


def capture(output_dir):
    """Return every golden section for one scratch directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "written_plans": written_plan_hashes(output_dir),
        "screen": screen_config_hashes(output_dir),
        "graph": graph_hashes(output_dir),
    }


def run(output_dir):
    """Compare each golden section with the stored hashes."""
    expected = json.loads(GOLDEN_PATH.read_text())
    actual = capture(Path(output_dir))
    return [
        (
            (name, "pass", "")
            if actual.get(name) == expected.get(name)
            else (name, "FAIL", f"section {name} changed")
        )
        for name in sorted(expected.keys() | actual.keys())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--write", action="store_true", help="store the hashes (old code only)")
    arguments = parser.parse_args()
    if arguments.write:
        GOLDEN_PATH.write_text(json.dumps(capture(arguments.out), indent=1, sort_keys=True) + "\n")
        print(f"wrote {GOLDEN_PATH}")
        return
    for name, status, note in run(arguments.out):
        print(status, name, note)


if __name__ == "__main__":
    main()

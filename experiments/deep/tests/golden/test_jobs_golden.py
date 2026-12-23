"""Golden check for the jobs step: graph, a whole dry job, scoring, telemetry and screen stay equal.

Captured from the code before the split of `deep.training.job` into `deep.jobs`. Times, speeds
(updates per second and what depends on them: packing, GPU use), absolute paths and hashes that
contain the repo path are masked; everything else of the saved files is hashed as canonical JSON.
P6's top_arms list is compared sorted (see ordered_record).

Usage: python -m tests.golden.test_jobs_golden <scratch dir> [--write]
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from deep.jobs import dry, screen, telemetry
from deep.jobs.graph import build, context, gates, rules_loader, scoring, training_runs

GOLDEN_PATH = Path(__file__).with_name("jobs.json")
REPO_ROOT = Path(__file__).resolve().parents[2]
DRY_OVERRIDE = {"run_curves_for": [], "status_every_s": 1.0, "l6": {"switches": ["stores"]}}
# Keys whose values depend on time, thread timing (measured speed, packing) or the run folder.
MASKED_KEYS = {
    "_s",
    "_gpu",
    "time",
    "elapsed_s",
    "t",
    "ups",
    "measured_ups",
    "pack",
    "gpu_use",
    "trace",
    "progress",
    "telemetry_last",
    "code_sha256",
    "load_s",
    "fp",
    "rules_sha256",
    "_sha256",
    "_file_sha256",
    "per_gpu",
}
NVIDIA_SMI_TEXT = "0, 91, 70000, 81920, 300.5\n1, 12, 1024, 81920, [N/A]\nbroken line\n"


def canonical(value, job_dir=None):
    """Return value with masked keys dropped, paths made relative and floats as repr strings."""
    if isinstance(value, dict):
        return {
            str(name): canonical(item, job_dir)
            for name, item in value.items()
            if str(name) not in MASKED_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [canonical(item, job_dir) for item in value]
    if isinstance(value, float):
        return "nan" if math.isnan(value) else repr(value)
    if isinstance(value, str):
        if job_dir is not None:
            value = value.replace(str(job_dir), "<JOB>")
        return value.replace(str(REPO_ROOT), "<REPO>")
    return value


def canonical_hash(value, job_dir=None):
    """Return the SHA-256 of the canonical JSON text of value."""
    text = json.dumps(canonical(value, job_dir), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def task_record(task, graph_context):
    """Return every field of one graph task that the scheduler reads."""
    function = task.fn
    return {
        "key": task.key,
        "id": task.id,
        "resource": task.resource,
        "scope": task.scope,
        "rule": task.rule,
        "needs": task.needs,
        "after": task.after,
        "arm": task.arm,
        "seed": task.seed,
        "gpu": task.gpu,
        "group": task.group,
        "params": task.params,
        "cost_s": task.cost_s(graph_context),
        "weight": task.weight,
        "exclusive": task.exclusive,
        "cpus": task.cpus,
        "priority": task.priority,
        "real_data": task.real_data,
        "finally": task.finally_,
        "retries": task.retries,
        "has_spawn": task.spawn is not None,
        "fn": None if function is None else getattr(function, "__name__", "?"),
    }


def graph_section(output_dir):
    """Return the hash of every task of the real graph, the dry graph and the post-GATE4 spawn."""
    section = {}
    for label, override, implementation in (
        ("real", None, None),
        ("dry", {**dry.DRY_RULES, **DRY_OVERRIDE}, "dry"),
    ):
        rules = rules_loader.load_rules(override=override)
        graph_context = context.GraphContext(rules, output_dir / f"graph_{label}", gpus=(0, 1))
        impl = dry.impl() if implementation else None
        graph = build.build(rules, (0, 1), impl)
        section[label] = [canonical_hash(task_record(task, graph_context)) for task in graph]
        section[f"{label}_keys"] = [task.key for task in graph]
        for group in rules["guess_groups"]:
            gate_key = f"GATE4[{group}]"
            graph_context.state[gate_key] = "PASS"
            graph_context.results[gate_key] = {"top_arms": list(rules["arms"])[:2]}
        graph_context.impl = impl
        spawned = build.spawn_post_gate4(graph_context)
        section[f"{label}_spawn"] = [
            canonical_hash(task_record(task, graph_context)) for task in spawned
        ]
    return section


def ordered_record(record):
    """Return a task record with P6's top_arms sorted.

    P6 collects the GATE4 groups' top arms in the order the GATE4 tasks finished (they run at the
    same moment on parallel threads), so the set is fixed and the order is not.
    """
    record = json.loads(json.dumps(record))
    result = record.get("result", record)
    if record.get("id", "P6") == "P6" and isinstance(result.get("top_arms"), list):
        result["top_arms"] = sorted(result["top_arms"])
    return record


def dry_job_section(output_dir):
    """Run the whole dry job once; return the hashes of its saved state, results and report."""
    job_dir = output_dir / "dry_job"
    command = [sys.executable, "-m", "deep.training.job.run", "--dry", "--out", str(job_dir)]
    command += ["--gpus", "0,1", "--cpus", "6", "--rules-override", json.dumps(DRY_OVERRIDE)]
    subprocess.run(command, cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    state = json.loads((job_dir / "state.json").read_text())
    done_records = {
        path.parent.name: canonical_hash(ordered_record(json.loads(path.read_text())), job_dir)
        for path in sorted((job_dir / "tasks").glob("*/DONE.json"))
    }
    report = json.loads((job_dir / "report" / "report.json").read_text())
    status = json.loads((job_dir / "status" / "status.json").read_text())
    return {
        "state": state["state"],
        "state_file": canonical_hash(state, job_dir),
        "masks": canonical_hash(json.loads((job_dir / "masks.json").read_text()), job_dir),
        "done_records": done_records,
        "report_tasks": {
            name: canonical_hash(ordered_record(record) if name == "P6" else record, job_dir)
            for name, record in report["tasks"].items()
        },
        "report_rest": canonical_hash({k: v for k, v in report.items() if k != "tasks"}, job_dir),
        "status_keys": sorted(status),
        "status_counts": status["counts"],
        "report_files": sorted(
            str(p.relative_to(job_dir)) for p in (job_dir / "report").rglob("*")
        ),
        "top_files": sorted(p.name for p in job_dir.iterdir()),
        "telemetry_header": (job_dir / "telemetry.csv").read_text().splitlines()[0],
    }


def scoring_arrays():
    """Return the fixed prediction arrays of tests.training.test_s2job (60 episodes x 200 ticks)."""
    rng = np.random.default_rng(0)
    episode_count, tick_count = 60, 200
    row_count = episode_count * tick_count
    truth = rng.normal(size=row_count)
    sigma = 0.5
    mean = truth + rng.normal(size=row_count) * sigma
    truth_binary = (rng.random(row_count) < 0.3).astype(float)
    time_s = np.tile(np.arange(tick_count) * 0.1, episode_count)
    events = np.stack(
        [time_s, (time_s > 10).astype(float), np.zeros(row_count), np.full(row_count, np.nan)], 1
    )
    return {
        "guesses": ["vx", "push_recent"],
        "kinds": ["gauss", "bern"],
        "Y": np.stack([truth, truth_binary], 1),
        "mu": mean[:, None],
        "sigma": np.full((row_count, 1), sigma),
        "p": np.full((row_count, 1), 0.31),
        "epi": np.repeat(np.arange(episode_count), tick_count),
        "t": time_s,
        "events": events,
        "event_names": ["t_since_start", "slip_seen", "sat_seen", "t_to_fall"],
    }


def scoring_section(output_dir):
    """Return score_pred, block_se, group_gain, win_rule, complete_rounds, LR rule (fixed input)."""
    rules = rules_loader.load_rules(override={"cells_min_episodes": 50})
    prior = {"vx": {"mu": 0.0, "sd": 1.0}, "push_recent": {"p": 0.3}}
    score = scoring.score_pred(scoring_arrays(), prior, rules)
    blocks = scoring.block_se(
        np.r_[np.ones(10), -np.ones(10), 0.5 * np.ones(7)],
        np.r_[np.zeros(10), np.ones(10), 2 * np.ones(7)],
        bootstrap_count=500,
        seed=3,
    )
    wins = [
        scoring.win_rule({"a": (1.0, 0.1), "b": (0.5, 0.1)}),
        scoring.win_rule({"a": (1.0, 0.1), "b": (0.9, 0.1), "c": (0.1, 0.1)}),
        scoring.win_rule({"a": (None, None)}),
        scoring.win_rule({"a": (0.2, None), "b": (0.3, 0.05)}, z=1.0),
    ]
    graph_context = context.GraphContext(
        rules_loader.load_rules(override={"ex": {"rounds": 1}}), output_dir / "scoring", gpus=(0,)
    )
    arms = list(graph_context.rules["arms"])[:3]
    for seed in range(int(graph_context.rules["rounds"]) + 1):
        for arm in arms:
            run_id = "E1" if seed < int(graph_context.rules["rounds"]) else "EX"
            if (arm, seed) != (arms[1], 1):
                graph_context.state[f"{run_id}[{arm}/s{seed}]"] = "PASS"
                graph_context.state[f"SC[{run_id}:{arm}/s{seed}]"] = "PASS"
    graph_context.state[f"S1A[{arms[0]}]"] = "PASS"
    graph_context.results[f"S1A[{arms[0]}]"] = {
        "lr_loss": {0.001: 1.2, 0.003: 1.1},
        "precision": "bf16",
    }
    family = rules_loader.family_of(graph_context.rules, arms[0])
    return {
        "score": canonical_hash(score),
        "block_se": canonical_hash(blocks),
        "group_gain": canonical_hash(scoring.group_gain(score, ["vx", "push_recent", "absent"])),
        "group_gain_before": canonical_hash(scoring.group_gain(score, ["vx"], cell="before")),
        "win_rule": canonical_hash(wins),
        "complete_rounds": scoring.complete_rounds(graph_context, arms),
        "lr_of_family": training_runs.lr_of_family(graph_context, family),
        "train_config": canonical_hash(
            training_runs.train_config(graph_context, arms[0], 2, "e1", note="golden")
        ),
        "top_arms": gates.top_arms(graph_context),
    }


def telemetry_section(output_dir):
    """Return the nvidia-smi parse of a stored text and one sample row written to telemetry.csv."""
    completed = SimpleNamespace(returncode=0, stdout=NVIDIA_SMI_TEXT, stderr="")
    with mock.patch("subprocess.run", return_value=completed):
        parsed = telemetry.nvidia_smi()
    with mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=9, stdout="")):
        failed = telemetry.nvidia_smi()
    sampler = telemetry.Telemetry(
        output_dir / "telemetry",
        gpus=(0, 1),
        progress=lambda: {"ups": 3.5, "pending": 4},
        settings=telemetry.TelemetrySettings(smi=lambda: None),
    )
    rows = sampler.sample()
    read_back = telemetry.read(output_dir / "telemetry" / "telemetry.csv")
    masked = {"time", "t_s", "load1", "ram_used_gb"}
    return {
        "parsed": canonical_hash(parsed),
        "failed": failed,
        "rows": canonical_hash([{k: v for k, v in row.items() if k not in masked} for row in rows]),
        "read_back": canonical_hash(
            [{k: v for k, v in r.items() if k not in masked} for r in read_back]
        ),
        "fields": telemetry.FIELDS,
    }


class _FinishingPool:
    """Stand-in for ProcessPoolExecutor: every run of seed 0 and 2 is done, seed 1 fails."""

    submitted = []

    def __init__(self, *arguments, **options):
        del arguments, options

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        return False

    def submit(self, function, config, device, data):
        del function
        _FinishingPool.submitted.append([config["name"], device])
        future = mock.Mock()
        is_done = not config["name"].endswith("_s1")
        run_dir = str(Path(data.out) / "runs" / config["name"])
        future.result.return_value = (run_dir, None) if is_done else (None, "planted failure")
        return future


def screen_section(output_dir):
    """Return the screen's submitted runs (name, device) and its summary JSON."""
    _FinishingPool.submitted = []
    screen_dir = output_dir / "screen"
    fake_source = mock.Mock(data_id="golden-data")

    def fake_compare(run_dir, reference_dir, split):
        return {
            "tallies": {"run": Path(run_dir).name, "ref": Path(reference_dir).name, "split": split}
        }

    with (
        mock.patch.object(screen.sources, "PackedSource", return_value=fake_source),
        mock.patch.object(screen, "ProcessPoolExecutor", _FinishingPool),
        mock.patch.object(screen.experiments, "compare", fake_compare),
    ):
        exit_code = screen.main(
            [
                "--pack",
                "pack",
                "--split",
                "split.json",
                "--out",
                str(screen_dir),
                "--arms",
                "h1,tcn,lru",
                "--seeds",
                "3",
                "--updates",
                "7",
                "--devices",
                "cpu,cuda:1",
            ]
        )
    summary = json.loads((screen_dir / "screen_summary.json").read_text())
    return {
        "exit": exit_code,
        "submitted": _FinishingPool.submitted,
        "summary": canonical_hash(summary, screen_dir),
    }


def cli_section():
    """Return the hash of the --help text of each cluster CLI entry."""
    hashes = {}
    for module in ("deep.training.job.run", "deep.training.job.screen"):
        result = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
            env={"COLUMNS": "100", "PATH": "/usr/bin:/bin"},
        )
        hashes[module] = hashlib.sha256(result.stdout.encode()).hexdigest()
    subprocess.run([sys.executable, "-m", "deep.training.job.dry"], cwd=REPO_ROOT, check=True)
    return hashes


def capture(output_dir):
    """Return every golden section for one scratch directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "graph": graph_section(output_dir),
        "dry_job": dry_job_section(output_dir),
        "scoring": scoring_section(output_dir),
        "telemetry": telemetry_section(output_dir),
        "screen": screen_section(output_dir),
        "cli": cli_section(),
    }


def run(output_dir):
    """Compare each golden section with the stored hashes."""
    expected = json.loads(GOLDEN_PATH.read_text())
    actual = json.loads(json.dumps(capture(Path(output_dir)), sort_keys=True, default=str))
    results = []
    for name in sorted(expected.keys() | actual.keys()):
        if actual.get(name) == expected.get(name):
            results.append((name, "pass", ""))
            continue
        changed = sorted(
            part
            for part in (expected.get(name) or {})
            if actual.get(name, {}).get(part) != expected[name][part]
        )
        results.append((name, "FAIL", f"section {name} changed: {changed}"))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--write", action="store_true", help="store the hashes (old code only)")
    arguments = parser.parse_args()
    if arguments.write:
        GOLDEN_PATH.write_text(
            json.dumps(capture(arguments.out), indent=1, sort_keys=True, default=str) + "\n"
        )
        return 0
    results = run(arguments.out)
    for name, status, note in results:
        print(status, name, note)
    return int(any(status == "FAIL" for _, status, _ in results))


if __name__ == "__main__":
    sys.exit(main())

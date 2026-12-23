"""Verify the cleaned pack, Slurm CUDA devices, MPS, and the W2 fused kernel."""

import importlib.util
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path

from deep.data.split import SETS, load_split
from deep.jobs.round2.preflight import PreflightError, _gpu_problems
from deep.jobs.round3.settings import JobSettings, affinity_command
from deep.training.checkpoint_io import atomic_json
from deep.training.hashing import sha_file

SURPRISE_CHECK = "deep.s2.networks.surprise_check"
MAX_W2_ERROR = 1e-6


def _pack_counts(settings: JobSettings) -> dict:
    from deep.data.pack import open_packed  # noqa: PLC0415 - load data only in preflight

    worker = settings.workers
    split = load_split(worker.split)
    view = open_packed(worker.pack)
    manifest = view.manifest
    if manifest.get("split_hash") != split["split_hash"]:
        raise PreflightError(f"{worker.pack} split hash differs from {worker.split}")
    measured = Counter(view.set_of(index) for index in view.episode_indices)
    counts = {name: measured[name] for name in SETS}
    counts["test"] = manifest["counts"]["test"]["episodes"]
    expected_split = {name: len(split["sets"][name]) for name in SETS}
    expected_split["test"] = split["test"]["n"]
    if counts != expected_split:
        raise PreflightError(f"pack counts {counts} differ from split counts {expected_split}")
    for name, record in manifest["counts"].items():
        if name == "excluded":
            counts[name] = record["episodes"]
        if name in counts and counts[name] != record["episodes"]:
            raise PreflightError(f"pack manifest episode count differs for {name}")
    return dict(
        sets=counts,
        split_hash=split["split_hash"],
        label_fix_sha256=manifest.get("label_fix", {}).get("sha256"),
        pack_sha256=sha_file(worker.pack / "manifest.json"),
    )


def _check_counts(counts: dict, expected: dict) -> None:
    if missing := (set(SETS) | {"test"}) - expected.keys():
        raise PreflightError(f"expected episode counts missing for {sorted(missing)}")
    for name, value in expected.items():
        if isinstance(value, dict):
            value = value.get("episodes")
        if type(value) is not int or counts.get(name) != value:
            raise PreflightError(f"{name}: pack has {counts.get(name)} episodes, expected {value}")


def _check_gpu_services(settings: JobSettings) -> None:
    import torch  # noqa: PLC0415 - no CUDA import on CPU dry runs

    devices = settings.workers.devices
    problems = _gpu_problems(settings.workers)
    for device in devices:
        match = re.fullmatch(r"cuda:(\d+)", device)
        if match is None or int(match[1]) >= torch.cuda.device_count():
            problems.append(f"{device} is not a visible CUDA device")
    if problems:
        raise PreflightError("; ".join(problems))
    try:
        status = subprocess.run(
            ["nvidia-cuda-mps-control"],
            input="get_default_active_thread_percentage\n",
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        # The daemon prints e.g. "100.0" (814195 failed on "isdecimal"); any number in (0, 100].
        try:
            percentage = float(status.stdout.strip())
        except ValueError:
            percentage = math.nan
        if not 0 < percentage <= 100:
            raise PreflightError(
                f"MPS control did not return its active percentage: {status.stdout!r} "
                f"{status.stderr!r}"
            )
    except (OSError, subprocess.SubprocessError) as error:
        raise PreflightError(f"MPS control is unavailable: {error}") from error


def _mismatch_fields(record: dict) -> list[float]:
    errors = []
    for name, value in record.items():
        if isinstance(value, dict):
            errors.extend(_mismatch_fields(value))
        elif (
            type(value) in (int, float)
            and any(token in name for token in ("mismatch", "max_error", "max_abs", "max_diff"))
            and not name.endswith(("count", "tolerance"))
        ):
            errors.append(float(value))
    return errors


def _check_w2(settings: JobSettings, path: Path) -> dict:
    if importlib.util.find_spec(SURPRISE_CHECK) is None:
        record = {"status": "module_unavailable"}
        atomic_json(path, record)
        return record
    command = [settings.workers.python, "-m", SURPRISE_CHECK]
    try:
        result = subprocess.run(
            affinity_command(settings.training_cores, command),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        atomic_json(path, {"status": "error", "error": str(error)})
        raise PreflightError(f"W2 self-check did not run: {error}") from error
    try:
        output = json.loads(result.stdout)
    except json.JSONDecodeError:
        output = None
    record = dict(
        exit_code=result.returncode, output=output, stdout=result.stdout, stderr=result.stderr
    )
    atomic_json(path, record)
    if not isinstance(output, dict) or result.returncode:
        raise PreflightError(f"W2 self-check failed; see {path}")
    errors = _mismatch_fields(output)
    if any(not math.isfinite(value) or abs(value) > MAX_W2_ERROR for value in errors) or any(
        output.get(name) is False for name in ("passed", "ok", "is_match")
    ):
        raise PreflightError(f"W2 mismatch above {MAX_W2_ERROR:g}; see {path}")
    return record


def check_inputs(settings: JobSettings) -> dict:
    """Return pre-flight provenance, raising if the required inputs disagree."""
    record = _pack_counts(settings)
    if settings.expected_counts:
        _check_counts(record["sets"], settings.expected_counts)
    if settings.workers.is_dry:
        return record
    if not re.fullmatch(r"[0-9a-fA-F]{64}", record["label_fix_sha256"] or ""):
        raise PreflightError("pack manifest needs a valid label_fix.sha256 from D53")
    _check_gpu_services(settings)
    try:
        _check_w2(settings, settings.workers.out / "w2_self_check.json")
    except PreflightError as error:
        # Only N3 uses W2: a failed self-check skips N3 (job.py), the rest still runs.
        record["w2_self_check_failed"] = str(error)
    return record

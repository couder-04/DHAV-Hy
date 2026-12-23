"""Pre-flight adapters: B0, SP, FRZ, STG records, P0 node check, TEL, C1S suites, G0 kernels.

Every adapter has the graph signature fn(call, task) -> result dict. Heavy or optional modules
(torch, the data split) are imported when the task runs, so building the graph loads neither.
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from deep.jobs.graph.context import GraphContext
from deep.jobs.graph.rules_loader import rules_relative_path, sha256_file
from deep.jobs.graph.task_model import NotWired, Task
from deep.jobs.scheduling.call import Call

PIPE = Path(__file__).resolve().parents[3]  # the repo root: code hash, test commands
CODE_FOLDERS = ("deep", "tests", "param", "garuda", "kaggle")
SUITE_MODULE = {
    "test_compare": "tests.s2.test_compare",
    "test_dataset_p1": "tests.data.test_dataset_p1",
    "test_features": "tests.s2.test_features",
    "test_guesser_p1": "tests.s2.test_guesser_p1",
    "test_nets": "tests.s2.test_nets",
    "test_s2data": "tests.data.test_s2data",
    "test_s2job": "tests.training.test_s2job",
    "test_train_p1": "tests.training.test_train_p1",
    "test_trainer": "tests.training.test_trainer",
}
BAD_FILES_SHOWN = 20
SCAN_TOLERANCE = 1e-4
KIB_PER_GIB = 2**20


def read_json(path: str | Path) -> dict[str, Any]:
    """Return the JSON content of one file."""
    with open(path) as file:
        return json.load(file)


def pre_b0(call: Call, task: Task) -> dict[str, Any]:
    """B0: the before-submission record (tests, reviews, synthetic dry run) says pass."""
    record_path = call.ctx.rules.get("pre", {}).get("b0_record")
    if not record_path:
        raise NotWired("rules.pre.b0_record not set (B0 runs before submission)")
    record = read_json(rules_relative_path(call.ctx, record_path))
    return {"ok": record.get("status") == "pass", "record": record}


def pre_sp(call: Call, task: Task) -> dict[str, Any]:
    """SP: split.json loads, its hash matches, and the test set holds hashes only."""
    from deep.data import split  # noqa: PLC0415 - loaded when SP runs

    if call.ctx.split is None:
        raise NotWired("no split.json given (--split)")
    split_record = split.load_split(call.ctx.split)
    plain_fields = [name for name in split_record.get("test", {}) if name != "sha256"]
    return {
        "ok": not plain_fields,
        "split_hash": split_record["split_hash"],
        "heldout_driver": split_record.get("heldout_driver"),
        "sets": {name: len(episodes) for name, episodes in split_record["sets"].items()},
        "test_plain_fields": plain_fields,
    }


def pre_frz(call: Call, task: Task) -> dict[str, Any]:
    """FRZ: every frozen file (theory cards, rules, score spec, contract) has its SHA-256."""
    frozen = call.ctx.rules.get("frozen", {})
    if not frozen:
        raise NotWired("rules.frozen is empty (FRZ writes the hashes before submission)")
    bad = {name: "missing" for name in frozen if not rules_relative_path(call.ctx, name).exists()}
    for name, digest in frozen.items():
        if name not in bad and sha256_file(rules_relative_path(call.ctx, name)) != digest:
            bad[name] = "changed"
    return {"ok": not bad, "files": len(frozen), "bad": bad}


def read_manifest(path: str | Path) -> dict[str, str]:
    """Return {relative path: hex digest} of a sha256sum file ('<hex>  <relative path>' lines)."""
    digests = {}
    with open(path) as file:
        for raw_line in file:
            line = raw_line.strip()
            if line:
                digest, relative_path = line.split(None, 1)
                digests[relative_path.lstrip("*")] = digest
    return digests


def pre_stg(call: Call, task: Task) -> dict[str, Any]:
    """STG: every staged file matches the garuda SHA-256 manifest (hashed on the spare cores)."""
    manifest_path = call.ctx.rules.get("pre", {}).get("staged_manifest")
    staged_root = call.ctx.rules.get("pre", {}).get("staged_root")
    if not manifest_path or not staged_root:
        raise NotWired("rules.pre.staged_manifest / staged_root not set")
    wanted = read_manifest(rules_relative_path(call.ctx, manifest_path))
    root = Path(staged_root)

    def digest_of(relative_path: str) -> str:
        path = root / relative_path
        return sha256_file(path) if path.exists() else "missing"

    with ThreadPoolExecutor(max(1, call.cpus)) as executor:
        found = dict(zip(wanted, executor.map(digest_of, wanted), strict=True))
    bad = {name: found[name] for name in wanted if found[name] != wanted[name]}
    return {
        "ok": not bad,
        "files": len(wanted),
        "bad": dict(list(bad.items())[:BAD_FILES_SHOWN]),
        "n_bad": len(bad),
    }


def code_hash() -> str:
    """Return the SHA-256 over every .py file of the pipeline (sorted paths): the code snapshot."""
    digest = hashlib.sha256()
    paths = (path for folder in CODE_FOLDERS for path in (PIPE / folder).rglob("*.py"))
    for path in sorted(paths):
        if "__pycache__" in path.parts:
            continue
        digest.update(str(path.relative_to(PIPE)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def gpu_list() -> list[str] | None:
    """Return the cards nvidia-smi -L lists (None when there is no nvidia-smi)."""
    try:
        listing = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [line for line in listing.splitlines() if line.startswith("GPU ")]


def library_versions() -> dict[str, Any]:
    """Return the python, numpy, torch and CUDA versions (torch None when it is missing)."""
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    try:
        import torch  # noqa: PLC0415 - optional here: P0 reports when it is missing

        versions["torch"] = torch.__version__
        versions["cuda"] = torch.version.cuda
    except ImportError:
        versions["torch"] = None
    return versions


def memory_gib() -> dict[str, float]:
    """Return MemTotal and MemAvailable of /proc/meminfo in GiB ({} when unreadable)."""
    memory = {}
    try:
        with open("/proc/meminfo") as file:
            for line in file:
                name, value = line.split(":", 1)
                if name in ("MemTotal", "MemAvailable"):
                    memory[name] = round(int(value.split()[0]) / KIB_PER_GIB, 1)
    except OSError:
        pass
    return memory


def node_problems(ctx: GraphContext, cards: list[str] | None) -> list[str]:
    """Return what P0 finds wrong: too few GPUs, unverified hashes, readable test ids, no trap."""
    wanted_gpus = int(ctx.rules.get("expect_gpus", len(ctx.gpus)))
    problems = []
    if cards is not None and len(cards) < wanted_gpus:
        problems.append(f"{len(cards)} GPUs, need {wanted_gpus}")
    if cards is None and wanted_gpus > 0 and not ctx.rules.get("allow_no_gpu"):
        problems.append("no nvidia-smi")
    if ctx.state.get("FRZ") != "PASS":
        problems.append("frozen hashes not verified")
    if ctx.result("SP").get("test_plain_fields"):
        problems.append("test ids readable in split.json")
    manifest_path = ctx.packed / "manifest.json"
    if manifest_path.exists() and "test" in str(read_json(manifest_path).get("sets", "")):
        problems.append("packed main shard lists test episodes")
    if not ctx.trap:
        problems.append("no SIGTERM trap")
    return problems


def p0(call: Call, task: Task) -> dict[str, Any]:
    """P0: library versions, GPUs, cores and RAM, hashes, sealed test ids, SIGTERM trap."""
    ctx = call.ctx
    cards = gpu_list()
    problems = node_problems(ctx, cards)
    return {
        "ok": not problems,
        "problems": problems,
        "env": library_versions(),
        "gpus": cards,
        "cores": len(os.sched_getaffinity(0)),
        "ram_gb": memory_gib(),
        "code_sha256": code_hash(),
        "rules_sha256": ctx.rules["_sha256"],
        "rules_file_sha256": ctx.rules.get("_file_sha256"),
    }


def tel(call: Call, task: Task) -> dict[str, Any]:
    """TEL: start the telemetry sampler (when the job has one)."""
    if call.ctx.telemetry is not None:
        call.ctx.telemetry.start()
    return {"ok": True, "every_s": call.ctx.rules["telemetry_s"]}


def c1s(call: Call, task: Task) -> dict[str, Any]:
    """C1S: tests.run_tests and the rules' c1s_suites, each in its own process with a log."""
    python = sys.executable
    out_dir = Path(call.dir)
    commands = [[python, "-m", "tests.run_tests", str(out_dir / "rt")]]
    commands += [
        [python, "-m", SUITE_MODULE.get(suite, f"tests.{suite}"), str(out_dir / suite)]
        for suite in call.ctx.rules.get("c1s_suites", [])
    ]
    suites = []
    for command in commands:
        process = subprocess.run(
            command, capture_output=True, text=True, cwd=str(PIPE), check=False
        )
        suite = command[2].rsplit(".", 1)[-1]
        (out_dir / (suite + ".log")).write_text(process.stdout + process.stderr)
        suites.append({"suite": suite, "exit": process.returncode})
    return {"ok": all(suite["exit"] == 0 for suite in suites), "suites": suites}


def g0(call: Call, task: Task) -> dict[str, Any]:
    """G0: kernels run on the card; the parallel linear scan equals the loop (else FALLBACK)."""
    import torch  # noqa: PLC0415 - loaded when G0 runs on its card

    from deep.s2.networks.blocks import linear_scan, linear_scan_loop  # noqa: PLC0415

    device = call.device()
    torch.manual_seed(0)
    decay = torch.rand(4, 700, 16, device=device) * 0.2 + 0.79
    drive = torch.randn(4, 700, 16, device=device)
    square = torch.randn(256, 256, device=device)
    _ = (square @ square).sum().item()  # kernels run
    try:
        scan_error = float((linear_scan(decay, drive) - linear_scan_loop(decay, drive)).abs().max())
    except Exception as error:  # a failing scan falls back to the loop, it does not stop the job
        return {"ok": False, "scope": "FALLBACK", "fallback": {"scan": False}, "error": repr(error)}
    if scan_error > SCAN_TOLERANCE:
        return {
            "ok": False, "scope": "FALLBACK", "fallback": {"scan": False}, "scan_err": scan_error
        }  # fmt: skip
    return {"ok": True, "scan_err": scan_error, "device": str(device)}
